#!/usr/bin/env python3
"""Export normalized GT layout JSON files to canonical scoreable Markdown.

Implements the specification in vlm_layout_pipeline/data/markdown/markdown_spec.md
and the strategy in plan.md.

Text extraction uses the Google Cloud Vision API (--engine googlevision, default)
operating on page-render PNG crops, authenticated via Application Default
Credentials. PaddleOCR (--engine paddleocr) and PyMuPDF (--engine pymupdf) remain
available for verification; see plan.md for the engine comparison.

Usage:
  # Export using Google Vision API (default)
  python scripts/export_markdown.py vlm_layout_pipeline/data/json_normalized --engine googlevision --target-page page_0008

  # Export using PaddleOCR GPU engine (verification only)
  python scripts/export_markdown.py vlm_layout_pipeline/data/json_normalized --engine paddleocr --target-page page_0008

  # Export using PyMuPDF native PDF clipping (verification only)
  python scripts/export_markdown.py vlm_layout_pipeline/data/json_normalized --engine pymupdf --target-page page_0008
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Pre-load PyTorch on Windows to resolve DLL search order for PaddleX / PaddleOCR
try:
    import torch
except ImportError:
    pass

import fitz  # PyMuPDF

# Global OCR Engine singletons
_PADDLE_OCR_ENGINE = None
_GOOGLE_VISION_CLIENT = None


def _get_google_vision_client():
    """Lazy-initialize Google Cloud Vision client singleton (uses ADC)."""
    global _GOOGLE_VISION_CLIENT
    if _GOOGLE_VISION_CLIENT is None:
        from google.cloud import vision

        _GOOGLE_VISION_CLIENT = vision.ImageAnnotatorClient()
    return _GOOGLE_VISION_CLIENT


def _get_paddle_ocr(ocr_version: str = "PP-OCRv6"):
    """Lazy-initialize PaddleOCR engine singleton on GPU."""
    global _PADDLE_OCR_ENGINE
    if _PADDLE_OCR_ENGINE is None:
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        import paddle
        from paddleocr import PaddleOCR

        paddle.set_device("gpu")
        _PADDLE_OCR_ENGINE = PaddleOCR(ocr_version=ocr_version, lang="en")
    return _PADDLE_OCR_ENGINE


# Labels that are page furniture per WCAG — dropped silently from the content stream.
# inline_formula is also dropped: its bbox overlaps parent chart/table/image/formula
# regions and produces duplicate/artifacted text if extracted independently.
# vision_footnote is dropped: it is a caption bound to media that is itself excluded.
ARTIFACT_LABELS = frozenset({"header", "footer", "number", "inline_formula", "vision_footnote"})

# Non-text media and structural labels that emit an opaque role marker (Decision 1: Option B).
# figure_title emits [CAPTION]: preserves reading-order position without conflating
# caption text into body-text scoring. Paired with adjacent [IMAGE]/[CHART] in GT.
NON_TEXT_LABELS = {
    "image": "[IMAGE]",
    "chart": "[CHART]",
    "header_image": "[IMAGE]",
    "table": "[TABLE]",
    "display_formula": "[FORMULA]",
    "figure_title": "[CAPTION]",
}

# Filename pattern: <sample_id>__page_<NNNN>.gt.json
# sample_id includes the full chapter/hash suffix, e.g.:
#   A_Abnormal_Psychology_13th_PDF__Ch_01_Abnormal_Psych_3rd__a5c05c394e
_GT_FILENAME_RE = re.compile(r"^(.+)__page_(\d+)\.gt\.json$")


def _parse_gt_filename(filename: str) -> tuple[str, int]:
    """Return (sample_id, page_index) from a GT JSON filename.

    Raises ValueError if the filename does not match the expected pattern.
    """
    m = _GT_FILENAME_RE.match(filename)
    if not m:
        raise ValueError(
            f"GT filename does not match expected pattern "
            f"'<sample_id>__page_<NNNN>.gt.json': {filename!r}"
        )
    return m.group(1), int(m.group(2))


def _extract_fragment_pymupdf(page: fitz.Page, bbox_pixel: list[float], scale: float) -> str:
    """Extract text snippet from PyMuPDF page given pixel bbox [x0, y0, x1, y1]."""
    rect = fitz.Rect(
        bbox_pixel[0] * scale,
        bbox_pixel[1] * scale,
        bbox_pixel[2] * scale,
        bbox_pixel[3] * scale,
    )
    extracted = page.get_text("text", clip=rect)
    return extracted.strip()


def _count_text_lines(img_pil: Image.Image) -> int:
    """Determine the number of text lines in a crop using a horizontal projection profile."""
    gray = np.array(img_pil.convert("L"))
    inverted = 1.0 - (gray / 255.0)
    row_sums = np.sum(inverted, axis=1)
    
    max_sum = np.max(row_sums)
    if max_sum == 0:
        return 0
    row_sums_norm = row_sums / max_sum
    
    # Rows with normalized sum > 0.05 are considered to contain text pixels
    has_text = row_sums_norm > 0.05
    
    lines = 0
    in_block = False
    for val in has_text:
        if val and not in_block:
            lines += 1
            in_block = True
        elif not val:
            in_block = False
    return lines


def _extract_fragment_paddleocr(
    img_pil: Image.Image,
    bbox_pixel: list[float],
    padding: int = 4,
    label: str = "text",
) -> str:
    """Extract text snippet from PNG image crop using PaddleOCR GPU engine.

    Adds padding around bbox to prevent character ascender/descender clipping.
    """
    w_img, h_img = img_pil.size
    x0 = max(0, int(bbox_pixel[0]) - padding)
    y0 = max(0, int(bbox_pixel[1]) - padding)
    x1 = min(w_img, int(bbox_pixel[2]) + padding)
    y1 = min(h_img, int(bbox_pixel[3]) + padding)

    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return ""

    crop = img_pil.crop((x0, y0, x1, y1))
    crop_np = np.array(crop)

    ocr = _get_paddle_ocr()
    try:
        num_lines = _count_text_lines(crop)
        is_single_line = num_lines <= 1

        if is_single_line:
            # For single-line text (headers, page numbers, titles), bypass the detector (DBNet)
            # to avoid clipping near borders and resolution issues.
            res = list(ocr.paddlex_pipeline.text_rec_model([crop_np]))
            if not res or not isinstance(res, list) or len(res) == 0:
                return ""
            item0 = res[0]
            if isinstance(item0, dict) and "rec_text" in item0:
                txt = item0["rec_text"]
                return txt.strip() if isinstance(txt, str) else ""
        else:
            # For multi-line paragraphs/blocks, use the standard prediction pipeline
            # to allow DBNet to segment individual text lines.
            res = list(ocr.predict(crop_np))
            if not res or not isinstance(res, list) or len(res) == 0:
                return ""
            item0 = res[0]
            if isinstance(item0, dict) and "rec_texts" in item0:
                rec_list = item0.get("rec_texts", [])
                return " ".join(rec_list).strip()

        # Fallback for alternative result formats
        texts = []
        for line in res:
            if isinstance(line, dict) and "text" in line:
                texts.append(line["text"])
            elif isinstance(line, (list, tuple)):
                for item in line:
                    if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (list, tuple)):
                        texts.append(item[1][0])
                    elif isinstance(item, str):
                        texts.append(item)

        return " ".join(texts).strip()
    except Exception:
        return ""

def _extract_fragment_googlevision(
    img_pil: Image.Image,
    bbox_pixel: list[float],
    padding: int = 4,
    label: str = "text",
) -> str:
    """Extract text snippet from PNG image crop using the Google Cloud Vision API.

    Adds padding around bbox to prevent character ascender/descender clipping.
    Requires Application Default Credentials (`gcloud auth application-default login`).
    """
    import io
    import sys

    w_img, h_img = img_pil.size
    x0 = max(0, int(bbox_pixel[0]) - padding)
    y0 = max(0, int(bbox_pixel[1]) - padding)
    x1 = min(w_img, int(bbox_pixel[2]) + padding)
    y1 = min(h_img, int(bbox_pixel[3]) + padding)

    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return ""

    crop = img_pil.crop((x0, y0, x1, y1))

    from google.cloud import vision

    client = _get_google_vision_client()
    try:
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        image = vision.Image(content=buf.getvalue())
        response = client.text_detection(image=image)
        if response.error.message:
            print(f"Google Vision error: {response.error.message}", file=sys.stderr)
            return ""
        texts = response.text_annotations
        return texts[0].description.strip() if texts else ""
    except Exception as e:
        print(f"Error in Google Vision extraction: {e}", file=sys.stderr)
        return ""



def _compute_pymupdf_scale(
    doc: fitz.Document,
    page_num: int,
    image_width: int | None,
    image_height: int | None,
) -> float:
    """Compute pixel-to-PDF-point scale from JSON image dimensions vs page rect.

    Falls back to 0.5 (144 DPI render → 72 pt PDF) with a warning if dimensions
    are unavailable. Warns if x/y scales differ by more than 1%.
    """
    if not (image_width and image_height and page_num < len(doc)):
        warnings.warn(
            f"Cannot compute scale for page {page_num}: missing image_width/height or PDF page. "
            "Falling back to scale=0.5.",
            stacklevel=3,
        )
        return 0.5

    rect = doc[page_num].rect
    scale_x = rect.width / image_width
    scale_y = rect.height / image_height

    if abs(scale_x - scale_y) > 0.01:
        warnings.warn(
            f"Non-uniform scale on page {page_num}: x={scale_x:.4f}, y={scale_y:.4f}. "
            "Using mean; bbox clipping may be imprecise.",
            stacklevel=3,
        )

    return (scale_x + scale_y) / 2


def _extract_region_text(
    doc: fitz.Document | None,
    img_pil: Image.Image | None,
    page_num: int,
    region: dict[str, Any],
    engine: str = "googlevision",
    scale: float = 0.5,
) -> str:
    """Extract and concatenate text for all fragments in a logical region."""
    fragments = sorted(region.get("fragments", []), key=lambda f: f.get("order", 0))

    parts = []
    for frag in fragments:
        bbox = frag.get("bbox")
        if not bbox:
            continue

        if engine == "googlevision" and img_pil:
            txt = _extract_fragment_googlevision(img_pil, bbox, label=region.get("label", "text"))
        elif engine == "paddleocr" and img_pil:
            txt = _extract_fragment_paddleocr(img_pil, bbox, label=region.get("label", "text"))
        elif engine == "pymupdf" and doc and page_num < len(doc):
            txt = _extract_fragment_pymupdf(doc[page_num], bbox, scale=scale)
        else:
            txt = ""

        if txt:
            parts.append(txt)

    raw_text = " ".join(parts)
    return re.sub(r"\s+", " ", raw_text).strip()


def _extract_aside_title_text(
    doc: fitz.Document | None,
    img_pil: Image.Image | None,
    page_num: int,
    region: dict[str, Any],
    engine: str = "googlevision",
    scale: float = 0.5,
) -> tuple[str | None, str]:
    """Extract aside title (eop=97 fragment) separately from body fragments.

    Returns (aside_title, body_text). aside_title is None if no eop=97 fragment exists.
    Fragments are sorted by order; the eop=97 fragment is extracted individually so the
    renderer can bold it on its own line without relying on splitlines() of a pre-joined string.
    """
    fragments = sorted(region.get("fragments", []), key=lambda f: f.get("order", 0))

    title_parts: list[str] = []
    body_parts: list[str] = []

    for frag in fragments:
        bbox = frag.get("bbox")
        if not bbox:
            continue

        if engine == "googlevision" and img_pil:
            txt = _extract_fragment_googlevision(img_pil, bbox, label=region.get("label", "aside_text"))
        elif engine == "paddleocr" and img_pil:
            txt = _extract_fragment_paddleocr(img_pil, bbox, label=region.get("label", "aside_text"))
        elif engine == "pymupdf" and doc and page_num < len(doc):
            txt = _extract_fragment_pymupdf(doc[page_num], bbox, scale=scale)
        else:
            txt = ""

        if frag.get("eop") == 97:
            if txt:
                title_parts.append(txt)
        else:
            if txt:
                body_parts.append(txt)

    aside_title = re.sub(r"\s+", " ", " ".join(title_parts)).strip() or None
    body_text = re.sub(r"\s+", " ", " ".join(body_parts)).strip()
    return aside_title, body_text


def _render_region_markdown(
    region: dict[str, Any],
    extracted_text: str,
    marker_style: str = "opaque",
    aside_title: str | None = None,
) -> str | None:
    """Render a single region dictionary into its canonical Markdown construct."""
    label = region.get("label", "text")

    # Artifacts drop silently per WCAG or scope decision
    if label in ARTIFACT_LABELS:
        return None

    # Non-text media and structural labels emit opaque role markers (Decision 1: Option B)
    if label in NON_TEXT_LABELS:
        if marker_style == "opaque":
            return NON_TEXT_LABELS[label]
        elif marker_style == "comment":
            return f"<!-- {label} -->"
        elif marker_style == "drop":
            return None

    if not extracted_text:
        return None

    if label == "doc_title":
        return f"# {extracted_text}"

    elif label == "paragraph_title":
        return f"## {extracted_text}"

    elif label == "aside_text":
        if aside_title:
            # Compound aside (eop=97): title bolded on first line, body below
            lines = [f"**{aside_title}**"]
            if extracted_text:
                lines.append(extracted_text)
        else:
            lines = [extracted_text]
        quoted = "\n> ".join(lines)
        return f"> {quoted}"

    else:
        # text, footnote, content, abstract, reference,
        # reference_content, algorithm, vertical_text — plain paragraph
        return extracted_text


def export_page_markdown(
    gt_json_path: Path,
    pdf_dir: Path,
    png_dir: Path,
    engine: str = "googlevision",
    marker_style: str = "opaque",
    ocr_version: str = "PP-OCRv6",
) -> tuple[dict[str, Any], str]:
    """Export a single GT page JSON file to formatted Markdown."""
    gt_data = json.loads(gt_json_path.read_text(encoding="utf-8"))

    sample_id, page_index = _parse_gt_filename(gt_json_path.name)

    image_width: int | None = gt_data.get("image_width")
    image_height: int | None = gt_data.get("image_height")

    # Locate source PDF — filename matches sample_id exactly
    pdf_path = pdf_dir / f"{sample_id}.pdf"
    doc = fitz.open(str(pdf_path)) if pdf_path.exists() else None

    # Compute scale from JSON image dimensions vs PDF page rect (PyMuPDF path only)
    scale = _compute_pymupdf_scale(doc, page_index, image_width, image_height) if doc else 0.5

    # Locate page render PNG
    png_stem = gt_json_path.name.replace(".gt.json", ".png")
    png_path = png_dir / png_stem
    img_pil = Image.open(png_path) if png_path.exists() else None

    rendered_blocks: list[str] = [f"<!-- page {page_index:04d} -->"]

    regions = sorted(gt_data.get("regions", []), key=lambda r: r.get("reading_order", 0))

    for r in regions:
        label = r.get("label", "text")
        has_aside_title = label == "aside_text" and any(
            f.get("eop") == 97 for f in r.get("fragments", [])
        )

        if has_aside_title:
            aside_title, txt = _extract_aside_title_text(
                doc, img_pil, page_index, r, engine=engine, scale=scale
            )
        else:
            aside_title = None
            txt = _extract_region_text(doc, img_pil, page_index, r, engine=engine, scale=scale)

        md = _render_region_markdown(r, txt, marker_style=marker_style, aside_title=aside_title)
        if md is not None:
            rendered_blocks.append(md)

    if doc:
        doc.close()

    full_md = "\n\n".join(rendered_blocks)

    # Cross-page continuation: scan all regions for the flag rather than
    # only checking regions[-1]/regions[0]. The continuation region is the
    # last of its label in reading order, but other labels (figure_title,
    # table, dropped vision_footnote etc.) may follow it on the same page.
    trailing_region = next(
        (r for r in reversed(regions) if r.get("continues_to_next_page")), None
    )
    leading_region = next(
        (r for r in regions if r.get("continued_from_prev_page")), None
    )
    trailing_continues = trailing_region is not None
    trailing_label = trailing_region.get("label", "") if trailing_region else ""
    leading_continued = leading_region is not None
    leading_label = leading_region.get("label", "") if leading_region else ""

    return {
        "sample_id": sample_id,
        "page_index": page_index,
        "region_count": len(regions),
        "gt_json_path": str(gt_json_path),
        "pdf_found": pdf_path.exists(),
        "png_found": png_path.exists() if png_path else False,
        "trailing_continues": trailing_continues,
        "trailing_label": trailing_label,
        "leading_continued": leading_continued,
        "leading_label": leading_label,
    }, full_md


def main() -> int:
    parser = argparse.ArgumentParser(description="Export GT layout JSON to scoreable Markdown.")
    parser.add_argument("paths", nargs="+", help="GT JSON file(s) or directory.")
    parser.add_argument(
        "--output-dir",
        default="vlm_layout_pipeline/data/markdown/out",
        help="Directory for output Markdown files.",
    )
    parser.add_argument(
        "--pdf-dir",
        default="samples/chapter_excerpts/pdfs",
        help="Directory containing source PDF files.",
    )
    parser.add_argument(
        "--png-dir",
        default="vlm_layout_pipeline/data/annotation/labelme_dataset",
        help="Directory containing page render PNG files.",
    )
    parser.add_argument(
        "--engine",
        choices=["pymupdf", "paddleocr", "googlevision"],
        default="googlevision",
        help="Text extraction engine (googlevision, paddleocr, or pymupdf). googlevision (Google Cloud "
             "Vision API, requires Application Default Credentials) is the default; pymupdf and paddleocr "
             "are available for verification only.",
    )
    parser.add_argument(
        "--ocr-version",
        choices=["PP-OCRv6", "PP-OCRv5", "PP-OCRv4", "PP-OCRv3"],
        default="PP-OCRv6",
        help="PaddleOCR model version (default: PP-OCRv6).",
    )
    parser.add_argument(
        "--target-page",
        help="Target a specific page filename substring for fast inspection.",
    )
    parser.add_argument(
        "--marker-style",
        choices=["opaque", "comment", "drop"],
        default="opaque",
        help="Role marker style for non-text regions (opaque, comment, or drop). "
             "Decision 1 resolved: default is opaque (Option B).",
    )

    args = parser.parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = Path(args.pdf_dir).resolve()
    png_dir = Path(args.png_dir).resolve()

    all_files: list[Path] = []
    for raw in args.paths:
        p = Path(raw).resolve()
        if p.is_dir():
            found = sorted(p.glob("*.gt.json"))
            if not found:
                print(f"No *.gt.json files found in {p}", file=sys.stderr)
                return 1
            all_files.extend(found)
        else:
            all_files.append(p)

    if args.target_page:
        all_files = [f for f in all_files if args.target_page in f.name]
        print(f"Target filter '{args.target_page}': matched {len(all_files)} file(s).")

    if not all_files:
        print("No matching GT JSON files found.", file=sys.stderr)
        return 1

    # Group pages by sample_id using the canonical filename parser
    grouped: dict[str, list[Path]] = defaultdict(list)
    for f in all_files:
        try:
            sid, _ = _parse_gt_filename(f.name)
        except ValueError as exc:
            print(f"Skipping {f.name}: {exc}", file=sys.stderr)
            continue
        grouped[sid].append(f)

    for sid, files in grouped.items():
        files_sorted = sorted(files)
        book_md_blocks: list[str] = []
        prev_meta: dict[str, Any] | None = None

        for f in files_sorted:
            meta, md_text = export_page_markdown(
                f,
                pdf_dir,
                png_dir,
                engine=args.engine,
                marker_style=args.marker_style,
                ocr_version=args.ocr_version,
            )

            if prev_meta and prev_meta.get("trailing_continues") and meta.get("leading_continued"):
                if prev_meta.get("trailing_label") == meta.get("leading_label"):
                    # Cross-page paragraph continuation: stitch seamlessly
                    if book_md_blocks:
                        last_block = book_md_blocks[-1]
                        if last_block.endswith("-"):
                            # De-hyphenate across page boundary
                            last_block = last_block[:-1]
                        book_md_blocks[-1] = last_block + " " + md_text.lstrip()
                else:
                    warnings.warn(
                        f"Cross-page label mismatch at page {meta['page_index']}: "
                        f"trailing={prev_meta['trailing_label']!r}, "
                        f"leading={meta['leading_label']!r}. Emitting separately.",
                        stacklevel=1,
                    )
                    book_md_blocks.append(md_text)
            else:
                book_md_blocks.append(md_text)

            prev_meta = meta
            print(
                f"[{meta['sample_id']}] Page {meta['page_index']:04d}: "
                f"{meta['region_count']} regions (engine={args.engine}) -> "
                f"PDF: {meta['pdf_found']}, PNG: {meta['png_found']}"
            )

        # Pages join with double newline; page HTML comments already delimit boundaries.
        # A --- separator is not in the spec and would render as <hr> in parsers.
        full_book_md = "\n\n".join(book_md_blocks)
        out_file = out_dir / f"{sid}.md"
        out_file.write_text(full_book_md, encoding="utf-8")
        print(f"\nWrote Markdown ({len(files_sorted)} pages) to: {out_file}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
