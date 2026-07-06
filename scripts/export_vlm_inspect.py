#!/usr/bin/env python3
"""Export VLM-corrected layout regions as LabelMe inspect pairs.

Reads run_vlm_eval.py or run_vlm_prelayout.py output, renders clean page images
from excerpt PDFs, and writes LabelMe JSON with VLM label corrections, removals,
and reading order applied to the original PP-DocLayoutV3 bboxes.

Usage:
    .venv\\Scripts\\python scripts\\export_vlm_inspect.py
    .venv\\Scripts\\python scripts\\export_vlm_inspect.py --input-dir data/vlm_prelayout
    .venv\\Scripts\\python scripts\\export_vlm_inspect.py \\
        --input-dir data/vlm_chapter_excerpts_textbook \\
        --input-dir data/vlm_chapter_excerpts_textbook_gemini_direct \\
        --input-dir data/vlm_chapter_excerpts_textbook_gemini_vertex \\
        --layouts-dir data/ppdoc_v3_layouts_textbook_samples \\
        --recursive --output-dir data/annotation/labelme_vlm_inspect
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from json_io import load_json_file


DEFAULT_DPI = 144
DEFAULT_LABELME_VERSION = "6.0.0"


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _load_layouts_index(layouts_dir: Path) -> dict[str, str]:
    index_path = layouts_dir / "index.json"
    if not index_path.exists():
        return {}
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        return {}
    return {
        str(row["sample_id"]): str(row["path"])
        for row in entries
        if row.get("status") == "ok" and row.get("path")
    }


def _resolve_pdf(
    sample_id: str,
    *,
    pdf_dir: Path | None,
    layouts_dir: Path,
    index_cache: dict[str, str],
) -> Path | None:
    if pdf_dir is not None:
        candidate = pdf_dir / f"{sample_id}.pdf"
        if candidate.exists():
            return candidate

    indexed = index_cache.get(sample_id)
    if indexed:
        candidate = Path(indexed)
        if candidate.exists():
            return candidate
    return None


def _resolve_v3_raw(layouts_dir: Path, sample_id: str) -> Path:
    return layouts_dir / sample_id / f"{sample_id}_v3_raw.json"


def _load_page_meta(
    layouts_dir: Path,
    sample_id: str,
    page_index: int,
) -> dict | None:
    raw_path = _resolve_v3_raw(layouts_dir, sample_id)
    if not raw_path.exists():
        return None
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    pages = payload.get("pages", {})
    page = pages.get(str(page_index)) or pages.get(page_index)
    return page


def _render_clean_page(
    pdf_path: Path,
    page_index: int,
    output_path: Path,
    *,
    dpi: int,
) -> tuple[int, int]:
    doc = fitz.open(str(pdf_path))
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise IndexError(
                f"page {page_index} not in {pdf_path.name} ({doc.page_count} pages)"
            )
        page = doc[page_index]
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(output_path))
        return int(pix.width), int(pix.height)
    finally:
        doc.close()


def _bbox_to_points(
    bbox: list[float],
    *,
    pdf_width: float,
    pdf_height: float,
    render_width: int,
    render_height: int,
) -> tuple[float, float, float, float] | None:
    if len(bbox) < 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    scale_x = render_width / max(pdf_width, 1.0)
    scale_y = render_height / max(pdf_height, 1.0)
    left = _clamp(min(x0, x1) * scale_x, 0.0, float(render_width))
    top = _clamp(min(y0, y1) * scale_y, 0.0, float(render_height))
    right = _clamp(max(x0, x1) * scale_x, 0.0, float(render_width))
    bottom = _clamp(max(y0, y1) * scale_y, 0.0, float(render_height))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _vlm_labels_and_ranks(vlm_output: dict) -> tuple[dict[int, str], dict[int, int], set[int]]:
    from vlm_output import _labels_from_regions, _ranks_from_vlm_output

    if "regions" in vlm_output:
        removed = {int(rid) for rid in vlm_output.get("removed_ids", [])}
        labels = _labels_from_regions(vlm_output)
        ranks = _ranks_from_vlm_output(vlm_output)
        return labels, ranks, removed

    corrections = vlm_output.get("corrections", {})
    removed = {int(rid) for rid in vlm_output.get("removed_ids", [])}
    reading_order = [int(rid) for rid in vlm_output.get("reading_order", [])]
    ranks = {rid: rank for rank, rid in enumerate(reading_order, start=1)}
    labels = {rid: str(corrections.get(str(rid), corrections.get(rid, ""))) for rid in ranks}
    return labels, ranks, removed


def _build_shapes(
    full_regions: list[dict],
    vlm_output: dict,
    *,
    sample_id: str,
    page_index: int,
    pdf_width: float,
    pdf_height: float,
    render_width: int,
    render_height: int,
) -> list[dict]:
    vlm_labels, rank_map, removed_ids = _vlm_labels_and_ranks(vlm_output)

    shapes: list[dict] = []
    for region in full_regions:
        region_id = region.get("reading_order")
        if region_id is None:
            continue
        if int(region_id) in removed_ids:
            continue

        raw_label = str(region.get("label", "text"))
        final_label = vlm_labels.get(int(region_id), raw_label)
        group_id = rank_map.get(int(region_id), int(region_id))

        points = _bbox_to_points(
            region.get("bbox", []),
            pdf_width=pdf_width,
            pdf_height=pdf_height,
            render_width=render_width,
            render_height=render_height,
        )
        if points is None:
            continue
        left, top, right, bottom = points

        description = {
            "source_label": raw_label,
            "vlm_label": final_label,
            "reading_order": int(region_id),
            "vlm_reading_rank": group_id,
            "confidence": round(float(region.get("confidence", 0.0)), 6),
        }
        shapes.append({
            "label": final_label,
            "points": [[left, top], [right, bottom]],
            "group_id": group_id,
            "shape_type": "rectangle",
            "flags": {},
            "description": json.dumps(description, ensure_ascii=False, sort_keys=True),
            "pdlay_source_label": raw_label,
            "pdlay_reading_order": int(region_id),
            "pdlay_vlm_reading_rank": group_id,
            "pdlay_raw_bbox_pdf": list(region.get("bbox", [])),
        })

    shapes.sort(key=lambda shape: (shape.get("group_id") or 0, shape.get("pdlay_reading_order") or 0))
    return shapes


def _stem(sample_id: str, page_index: int) -> str:
    return f"{sample_id}__page_{page_index:04d}"


def _vlm_result_key(path: Path) -> tuple[str, int] | None:
    flat = re.match(r"^(.+)__page_(\d{4})_vlm_(?:prelayout|eval)\.json$", path.name)
    if flat:
        return flat.group(1), int(flat.group(2))
    chapter = re.match(r"^page_(\d{4})_vlm_(?:prelayout|eval)\.json$", path.name)
    if chapter and path.parent.name != "logs":
        return path.parent.name, int(chapter.group(1))
    return None


def _discover_vlm_result_files(input_dir: Path, *, recursive: bool = False) -> list[Path]:
    if recursive:
        eval_files = sorted(input_dir.rglob("*_vlm_eval.json"))
        prelayout_files = sorted(input_dir.rglob("*_vlm_prelayout.json"))
    else:
        eval_files = sorted(input_dir.glob("*_vlm_eval.json"))
        prelayout_files = sorted(input_dir.glob("*_vlm_prelayout.json"))
    combined = eval_files + [p for p in prelayout_files if p not in eval_files]
    return combined


def _discover_vlm_result_files_merged(
    input_dirs: list[Path],
    *,
    recursive: bool = False,
) -> tuple[list[Path], int]:
    """Discover VLM JSON across trees; later input dirs override earlier for same page."""
    merged: dict[tuple[str, int], Path] = {}
    duplicate_count = 0
    for input_dir in input_dirs:
        for path in _discover_vlm_result_files(input_dir, recursive=recursive):
            key = _vlm_result_key(path)
            if key is None:
                continue
            if key in merged:
                duplicate_count += 1
            merged[key] = path
    files = [merged[k] for k in sorted(merged)]
    return files, duplicate_count


def create_vlm_labelme(
    input_dirs: list[Path],
    layouts_dir: Path,
    output_dir: Path,
    *,
    pdf_dir: Path | None = None,
    dpi: int = DEFAULT_DPI,
    limit: int | None = None,
    recursive: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_cache = _load_layouts_index(layouts_dir)

    if len(input_dirs) == 1:
        vlm_files = _discover_vlm_result_files(input_dirs[0], recursive=recursive)
        duplicate_count = 0
    else:
        vlm_files, duplicate_count = _discover_vlm_result_files_merged(
            input_dirs,
            recursive=recursive,
        )
    if not vlm_files:
        roots = ", ".join(str(p) for p in input_dirs)
        print(f"No VLM result files found in: {roots}")
        return
    if len(input_dirs) > 1:
        print(
            f"Merged {len(input_dirs)} input dir(s): {len(vlm_files)} unique page(s)"
            + (f" ({duplicate_count} duplicate(s); later --input-dir wins)" if duplicate_count else "")
        )
    if limit is not None:
        vlm_files = vlm_files[:limit]

    print(f"Found {len(vlm_files)} VLM result file(s).")

    ok_count = 0
    skip_count = 0
    for vlm_path in vlm_files:
        print(f"Processing: {vlm_path.name}")
        vlm_data = load_json_file(vlm_path)

        sample_id = str(vlm_data["sample_id"])
        page_index = int(vlm_data["page_index"])
        full_regions = vlm_data.get("kept_regions") or vlm_data.get("full_regions", [])
        vlm_output = vlm_data.get("vlm_output", {})

        if not full_regions:
            print("  -> SKIP: no kept_regions/full_regions")
            skip_count += 1
            continue

        pdf_path = _resolve_pdf(
            sample_id,
            pdf_dir=pdf_dir,
            layouts_dir=layouts_dir,
            index_cache=index_cache,
        )
        if pdf_path is None:
            print(f"  -> SKIP: missing PDF for {sample_id}")
            skip_count += 1
            continue

        page_meta = _load_page_meta(layouts_dir, sample_id, page_index)
        if page_meta is None:
            print(f"  -> SKIP: missing page metadata in layouts dir for page {page_index}")
            skip_count += 1
            continue

        pdf_width = float(page_meta.get("pdf_width") or 1.0)
        pdf_height = float(page_meta.get("pdf_height") or 1.0)

        stem = _stem(sample_id, page_index)
        img_filename = f"{stem}.png"
        json_filename = f"{stem}.json"
        img_path = output_dir / img_filename
        json_path = output_dir / json_filename

        try:
            render_width, render_height = _render_clean_page(
                pdf_path,
                page_index,
                img_path,
                dpi=dpi,
            )
        except IndexError as exc:
            print(f"  -> SKIP: {exc}")
            skip_count += 1
            continue

        # Prefer actual rendered dimensions; fall back to cached V3 metadata.
        meta_render_w = int(page_meta.get("render_width") or render_width)
        meta_render_h = int(page_meta.get("render_height") or render_height)
        if (render_width, render_height) != (meta_render_w, meta_render_h):
            print(
                f"  -> WARN: rendered {render_width}x{render_height}px "
                f"differs from v3_raw {meta_render_w}x{meta_render_h}px; using rendered size"
            )

        shapes = _build_shapes(
            full_regions,
            vlm_output,
            sample_id=sample_id,
            page_index=page_index,
            pdf_width=pdf_width,
            pdf_height=pdf_height,
            render_width=render_width,
            render_height=render_height,
        )
        if not shapes:
            print("  -> SKIP: no shapes after applying VLM removals")
            skip_count += 1
            continue

        labelme_json = {
            "version": DEFAULT_LABELME_VERSION,
            "flags": {},
            "shapes": shapes,
            "imagePath": img_filename,
            "imageData": None,
            "imageHeight": render_height,
            "imageWidth": render_width,
            "sample_id": sample_id,
            "page_index": page_index,
            "vlm_source": str(vlm_path),
            "vlm_pass_kind": vlm_data.get("pass_kind", "eval"),
        }
        json_path.write_text(json.dumps(labelme_json, indent=2), encoding="utf-8")
        print(f"  -> Wrote {img_filename} + {json_filename} ({len(shapes)} shapes)")
        ok_count += 1

    print(f"\nDone. pages_ok={ok_count} pages_skipped={skip_count}")
    print(f"Open in LabelMe: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export VLM-corrected regions as LabelMe inspect pairs."
    )
    parser.add_argument(
        "--input-dir",
        "--eval-dir",
        type=Path,
        dest="input_dirs",
        action="append",
        default=[],
        help=(
            "Directory with *_vlm_eval.json or *_vlm_prelayout.json results. "
            "Repeat to merge multiple trees (later dirs override earlier for the same page)."
        ),
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=None,
        help=(
            "Optional PDF directory (<sample_id>.pdf). "
            "If omitted, PDF paths are resolved from <layouts-dir>/index.json."
        ),
    )
    parser.add_argument(
        "--layouts-dir",
        type=Path,
        default=Path("data/ppdoc_v3_layouts_low"),
        help="Per-sample *_v3_raw.json tree (must match the VLM eval source).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/annotation/labelme_vlm_inspect"),
    )
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Find *_vlm_prelayout.json under subfolders (chapter-excerpt layout)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Export at most N VLM pages.")
    args = parser.parse_args()

    input_dirs = args.input_dirs or [Path("data/vlm_eval_results")]
    for input_dir in input_dirs:
        if not input_dir.is_dir():
            print(f"Error: input dir not found: {input_dir}", file=sys.stderr)
            sys.exit(1)
    if args.pdf_dir is not None and not args.pdf_dir.is_dir():
        print(f"Error: pdf dir not found: {args.pdf_dir}", file=sys.stderr)
        sys.exit(1)
    if not args.layouts_dir.is_dir():
        print(f"Error: layouts dir not found: {args.layouts_dir}", file=sys.stderr)
        sys.exit(1)

    create_vlm_labelme(
        [p.resolve() for p in input_dirs],
        args.layouts_dir.resolve(),
        args.output_dir.resolve(),
        pdf_dir=args.pdf_dir.resolve() if args.pdf_dir is not None else None,
        dpi=max(36, int(args.dpi)),
        limit=args.limit,
        recursive=bool(args.recursive),
    )


if __name__ == "__main__":
    main()
