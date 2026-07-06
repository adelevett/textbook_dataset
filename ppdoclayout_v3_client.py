from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, asdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import fitz
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModelForObjectDetection, AutoProcessor

try:
    from transformers import PPDocLayoutV3ForObjectDetection
except ImportError:  # pragma: no cover - fallback for older transformers builds
    PPDocLayoutV3ForObjectDetection = None

from layout_model_client import LayoutModelResult, RawBbox
from region_dedupe import select_overlay_regions


MODEL_ID = "PaddlePaddle/PP-DocLayoutV3_safetensors"
DEFAULT_DPI = 144
DEFAULT_SCORE_THRESHOLD = 0.3

# The PaddlePaddle→HuggingFace conversion script truncated compound label names
# (e.g. "footer_image" → "footer") for IDs 5, 9, 13, 15, 23.  This table is
# authoritative and overrides whatever model.config.id2label returns.
_CORRECTED_ID2LABEL: Dict[int, str] = {
    0:  "abstract",
    1:  "algorithm",
    2:  "aside_text",
    3:  "chart",
    4:  "content",
    5:  "display_formula",
    6:  "doc_title",
    7:  "figure_title",
    8:  "footer",
    9:  "footer_image",
    10: "footnote",
    11: "formula_number",
    12: "header",
    13: "header_image",
    14: "image",
    15: "inline_formula",
    16: "number",
    17: "paragraph_title",
    18: "reference",
    19: "reference_content",
    20: "seal",
    21: "table",
    22: "text",
    23: "vertical_text",
    24: "vision_footnote",
}

# Official PP-DocLayoutV3 per-class NMS strategy (PaddleOCR-VL-1.5 pipeline config).
# "large": containment suppression — when two same-class boxes overlap
#           (inter/smaller-area > threshold), discard the smaller.
# "union": fragment merging — merge overlapping same-class boxes into their
#           bounding union.
_LAYOUT_MERGE_BBOXES_MODE: Dict[str, str] = {
    "abstract":          "union",
    "algorithm":         "union",
    "aside_text":        "union",
    "chart":             "large",
    "content":           "union",
    "display_formula":   "large",
    "doc_title":         "large",
    "figure_title":      "union",
    "footer":            "union",
    "footer_image":      "union",
    "footnote":          "union",
    "formula_number":    "union",
    "header":            "union",
    "header_image":      "union",
    "image":             "union",
    "inline_formula":    "large",
    "number":            "union",
    "paragraph_title":   "large",
    "reference":         "union",
    "reference_content": "union",
    "seal":              "union",
    "table":             "union",
    "text":              "union",
    "vertical_text":     "union",
    "vision_footnote":   "union",
}


@dataclass(frozen=True)
class V3Region:
    page_index: int
    reading_order: int
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    polygon: Tuple[Tuple[float, float], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class V3PageResult:
    page_index: int
    pdf_width: float
    pdf_height: float
    render_width: int
    render_height: int
    regions: Tuple[V3Region, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class V3LayoutResult:
    pages: Dict[int, V3PageResult] = field(default_factory=dict)


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _processor_uses_fast_backend(processor: object) -> bool:
    for candidate in (getattr(processor, "image_processor", processor), processor):
        use_fast = getattr(candidate, "use_fast", None)
        if isinstance(use_fast, bool):
            return use_fast
        if type(candidate).__name__.lower().endswith("fast"):
            return True
    return False


def _load_fast_processor(model_id: str):
    processor_error: Exception | None = None
    try:
        try:
            processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
        except TypeError:
            processor = AutoProcessor.from_pretrained(model_id)
    except Exception as exc:
        processor_error = exc
    else:
        if _processor_uses_fast_backend(processor):
            return processor
        processor_error = RuntimeError("AutoProcessor resolved a slow processor backend")

    try:
        try:
            processor = AutoImageProcessor.from_pretrained(model_id, use_fast=True)
        except TypeError:
            processor = AutoImageProcessor.from_pretrained(model_id)
    except Exception as exc:
        message = "PP-DocLayoutV3 requires the fast image processor."
        if processor_error is not None:
            raise RuntimeError(message) from processor_error
        raise RuntimeError(message) from exc

    if not _processor_uses_fast_backend(processor):
        message = "PP-DocLayoutV3 requires the fast image processor."
        if processor_error is not None:
            raise RuntimeError(message) from processor_error
        raise RuntimeError(message)

    return processor


@lru_cache(maxsize=4)
def _load_model(model_id: str, device: str):
    resolved_device = _resolve_device(device)
    model_cls = PPDocLayoutV3ForObjectDetection or AutoModelForObjectDetection
    model = model_cls.from_pretrained(model_id)
    processor = _load_fast_processor(model_id)
    model.to(resolved_device)
    model.eval()
    return model, processor, resolved_device


def _render_pdf_page(doc: fitz.Document, page_index: int, dpi: int) -> tuple[Image.Image, float, float, int, int]:
    page = doc[page_index]
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return img, float(page.rect.width), float(page.rect.height), pix.width, pix.height


def _flatten_polygon_points(points: object) -> List[Tuple[float, float]]:
    if points is None:
        return []

    raw = points.tolist() if hasattr(points, "tolist") else points
    if raw is None:
        return []

    flattened: List[Tuple[float, float]] = []
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (int, float)):
        coords = [float(v) for v in raw]
        for i in range(0, len(coords) - 1, 2):
            flattened.append((coords[i], coords[i + 1]))
        return flattened

    for item in raw or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            flattened.append((float(item[0]), float(item[1])))
    return flattened


def _scale_points(
    points: Iterable[Tuple[float, float]],
    scale_x: float,
    scale_y: float,
) -> Tuple[Tuple[float, float], ...]:
    return tuple((float(x) * scale_x, float(y) * scale_y) for x, y in points)


def _scale_bbox(
    bbox: Sequence[float],
    scale_x: float,
    scale_y: float,
) -> Tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    return (
        float(x0) * scale_x,
        float(y0) * scale_y,
        float(x1) * scale_x,
        float(y1) * scale_y,
    )


def _box_to_polygon(bbox: Sequence[float]) -> Tuple[Tuple[float, float], ...]:
    x0, y0, x1, y1 = bbox
    return (
        (float(x0), float(y0)),
        (float(x1), float(y0)),
        (float(x1), float(y1)),
        (float(x0), float(y1)),
    )


def _overlap_ratio(
    bbox_a: Sequence[float],
    bbox_b: Sequence[float],
) -> float:
    """Intersection area divided by the area of the smaller box."""
    ax0, ay0, ax1, ay1 = [float(v) for v in bbox_a]
    bx0, by0, bx1, by1 = [float(v) for v in bbox_b]
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    min_area = min(area_a, area_b)
    if min_area <= 0.0:
        return 0.0
    return inter_area / min_area


def _bbox_area(bbox: Sequence[float]) -> float:
    x0, y0, x1, y1 = bbox
    return max(0.0, float(x1) - float(x0)) * max(0.0, float(y1) - float(y0))


def _merge_region_cluster(regions: List["V3Region"]) -> "V3Region":
    """Merge a list of same-class regions into their bounding union."""
    x0 = min(r.bbox[0] for r in regions)
    y0 = min(r.bbox[1] for r in regions)
    x1 = max(r.bbox[2] for r in regions)
    y1 = max(r.bbox[3] for r in regions)
    union_bbox = (x0, y0, x1, y1)
    best = max(regions, key=lambda r: r.confidence)
    return V3Region(
        page_index=best.page_index,
        reading_order=best.reading_order,
        label=best.label,
        confidence=best.confidence,
        bbox=union_bbox,
        polygon=_box_to_polygon(union_bbox),
    )


def _uf_find(parent: List[int], i: int) -> int:
    """Path-halving union-find root lookup (mutates parent in place)."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _apply_large_nms(regions: List["V3Region"], *, threshold: float) -> List["V3Region"]:
    """Containment suppression: discard smaller boxes overlapping > threshold."""
    if len(regions) <= 1:
        return list(regions)
    sorted_by_area = sorted(regions, key=lambda r: _bbox_area(r.bbox), reverse=True)
    suppressed: set[int] = set()
    for i, larger in enumerate(sorted_by_area):
        if i in suppressed:
            continue
        for j in range(i + 1, len(sorted_by_area)):
            if j not in suppressed and _overlap_ratio(larger.bbox, sorted_by_area[j].bbox) > threshold:
                suppressed.add(j)
    return [r for i, r in enumerate(sorted_by_area) if i not in suppressed]


def _apply_union_nms(regions: List["V3Region"], *, threshold: float) -> List["V3Region"]:
    """Fragment merging: merge overlapping same-class boxes, iterating until stable."""
    if len(regions) <= 1:
        return list(regions)
    current = list(regions)
    changed = True
    while changed:
        changed = False
        n = len(current)
        parent = list(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                if _overlap_ratio(current[i].bbox, current[j].bbox) > threshold:
                    ri, rj = _uf_find(parent, i), _uf_find(parent, j)
                    if ri != rj:
                        parent[ri] = rj
                        changed = True
        groups: Dict[int, List["V3Region"]] = {}
        for i, region in enumerate(current):
            groups.setdefault(_uf_find(parent, i), []).append(region)
        current = [
            _merge_region_cluster(group) if len(group) > 1 else group[0]
            for group in groups.values()
        ]
    return current


def layout_nms(
    page_result: "V3PageResult",
    *,
    threshold: float = 0.8,
) -> "V3PageResult":
    """
    Apply the official PP-DocLayoutV3 per-class NMS (layout_merge_bboxes_mode).

    Each label class is resolved independently:
      "large" — containment suppression (chart, display_formula, doc_title,
                 inline_formula, paragraph_title).
      "union" — fragment merging (all other classes).

    Reading order is reassigned by top-to-bottom, left-to-right sort after merging.
    """
    by_label: Dict[str, List[V3Region]] = {}
    for region in page_result.regions:
        by_label.setdefault(region.label, []).append(region)

    merged: List[V3Region] = []
    for label, label_regions in by_label.items():
        mode = _LAYOUT_MERGE_BBOXES_MODE.get(label, "union")
        if mode == "large":
            merged.extend(_apply_large_nms(label_regions, threshold=threshold))
        else:
            merged.extend(_apply_union_nms(label_regions, threshold=threshold))

    merged.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
    renumbered = tuple(
        V3Region(
            page_index=r.page_index,
            reading_order=idx + 1,
            label=r.label,
            confidence=r.confidence,
            bbox=r.bbox,
            polygon=r.polygon,
        )
        for idx, r in enumerate(merged)
    )
    return V3PageResult(
        page_index=page_result.page_index,
        pdf_width=page_result.pdf_width,
        pdf_height=page_result.pdf_height,
        render_width=page_result.render_width,
        render_height=page_result.render_height,
        regions=renumbered,
    )


def _normalize_page_result(
    page_index: int,
    page_pdf_width: float,
    page_pdf_height: float,
    render_width: int,
    render_height: int,
    post_result: dict,
    model,
    score_threshold: float,
) -> V3PageResult:
    scale_x = page_pdf_width / max(render_width, 1)
    scale_y = page_pdf_height / max(render_height, 1)

    scores = post_result.get("scores", [])
    labels = post_result.get("labels", [])
    boxes = post_result.get("boxes", [])
    polygon_points = post_result.get("polygon_points")

    regions: List[V3Region] = []
    for idx, (score, label_id, box) in enumerate(zip(scores, labels, boxes)):
        score_value = float(score.item() if hasattr(score, "item") else score)
        if score_value < score_threshold:
            continue

        label_idx = int(label_id.item() if hasattr(label_id, "item") else label_id)
        label = _CORRECTED_ID2LABEL.get(label_idx) or model.config.id2label.get(label_idx, str(label_idx))
        box_tuple = box.tolist() if hasattr(box, "tolist") else list(box)
        bbox = _scale_bbox(box_tuple, scale_x, scale_y)

        poly_raw = None
        if polygon_points is not None and idx < len(polygon_points):
            poly_raw = polygon_points[idx]
        poly_points = _flatten_polygon_points(poly_raw) if poly_raw is not None else []
        if not poly_points:
            poly_points = list(_box_to_polygon(bbox))
        polygon = _scale_points(poly_points, scale_x, scale_y)

        regions.append(
            V3Region(
                page_index=page_index,
                reading_order=len(regions) + 1,
                label=str(label),
                confidence=round(score_value, 6),
                bbox=bbox,
                polygon=polygon,
            )
        )

    return V3PageResult(
        page_index=page_index,
        pdf_width=page_pdf_width,
        pdf_height=page_pdf_height,
        render_width=render_width,
        render_height=render_height,
        regions=tuple(regions),
    )


def call_ppdoclayout_v3(
    pdf_path: Path | str,
    pages: Optional[Sequence[int]] = None,
    device: str = "cuda",
    dpi: int = DEFAULT_DPI,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    batch_size: int = 1,
    apply_layout_nms: bool = True,
) -> V3LayoutResult:
    """
    Run PP-DocLayoutV3 on a PDF and return structured page results.

    apply_layout_nms: apply the official per-class layout_nms before returning
        (default True). Pass False to get raw detector output for diagnostics.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF missing: {pdf_path}")

    model, processor, resolved_device = _load_model(MODEL_ID, device)

    doc = fitz.open(str(pdf_path))
    try:
        if pages is None:
            selected_pages = list(range(len(doc)))
        else:
            selected_pages = sorted({p for p in pages if 0 <= int(p) < len(doc)})

        if not selected_pages:
            return V3LayoutResult()

        pages_out: Dict[int, V3PageResult] = {}
        batch_stride = max(1, int(batch_size))
        for start in range(0, len(selected_pages), batch_stride):
            batch_pages = selected_pages[start : start + batch_stride]
            rendered_pages = []
            images: List[Image.Image] = []
            for page_index in batch_pages:
                img, page_pdf_width, page_pdf_height, render_width, render_height = _render_pdf_page(doc, page_index, dpi)
                rendered_pages.append(
                    {
                        "page_index": page_index,
                        "page_pdf_width": page_pdf_width,
                        "page_pdf_height": page_pdf_height,
                        "render_width": render_width,
                        "render_height": render_height,
                    }
                )
                images.append(img)

            inputs = processor(images=images, return_tensors="pt")
            inputs = {k: v.to(resolved_device) if hasattr(v, "to") else v for k, v in inputs.items()}

            with torch.inference_mode():
                outputs = model(**inputs)

            target_sizes = [
                (meta["render_height"], meta["render_width"])
                for meta in rendered_pages
            ]

            try:
                post_results = processor.post_process_object_detection(
                    outputs,
                    target_sizes=target_sizes,
                    threshold=score_threshold,
                )
            except TypeError:
                post_results = processor.post_process_object_detection(
                    outputs,
                    target_sizes=target_sizes,
                )

            for meta, post_result in zip(rendered_pages, post_results):
                page_result = _normalize_page_result(
                    page_index=meta["page_index"],
                    page_pdf_width=meta["page_pdf_width"],
                    page_pdf_height=meta["page_pdf_height"],
                    render_width=meta["render_width"],
                    render_height=meta["render_height"],
                    post_result=post_result,
                    model=model,
                    score_threshold=score_threshold,
                )
                if apply_layout_nms:
                    page_result = layout_nms(page_result)
                pages_out[page_result.page_index] = page_result

            del inputs
            del outputs
            del post_results
            del images
            if resolved_device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return V3LayoutResult(pages=pages_out)
    finally:
        doc.close()


def v3_to_layout_model_result(v3_result: V3LayoutResult) -> LayoutModelResult:
    """
    Adapt the V3 page result contract into the existing RawBbox-based model contract.
    """
    pages: Dict[int, List[RawBbox]] = {}
    for page_index, page_result in v3_result.pages.items():
        pages[page_index] = [
            RawBbox(
                bbox=region.bbox,
                label=region.label,
                confidence=region.confidence,
            )
            for region in sorted(page_result.regions, key=lambda r: r.reading_order)
        ]
    return LayoutModelResult(pages=pages)


def summarize_v3_labels(v3_result: V3LayoutResult, pages: Optional[Sequence[int]] = None) -> Counter:
    """
    Count labels in the V3 result for the requested pages.
    """
    selected = set(pages) if pages is not None else None
    counts: Counter = Counter()
    for page_index, page_result in v3_result.pages.items():
        if selected is not None and page_index not in selected:
            continue
        counts.update(region.label for region in page_result.regions)
    return counts


def draw_v3_overlay(
    pdf_path: Path | str,
    page_result: V3PageResult,
    output_path: Path | str,
    dpi: int = DEFAULT_DPI,
    min_confidence: float = 0.2,
    include_text: bool = True,
) -> None:
    """
    Render a page and draw a filtered V3 region overlay for review.
    """
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_result.page_index]
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    finally:
        doc.close()

    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    scale_x = pix.width / max(page_result.pdf_width, 1.0)
    scale_y = pix.height / max(page_result.pdf_height, 1.0)

    render_regions, _ = select_overlay_regions(
        page_result.regions,
        min_confidence=min_confidence,
        include_text=include_text,
    )

    for region in sorted(render_regions, key=lambda r: r.reading_order):
        x0 = region.bbox[0] * scale_x
        y0 = region.bbox[1] * scale_y
        x1 = region.bbox[2] * scale_x
        y1 = region.bbox[3] * scale_y
        draw.rectangle([x0, y0, x1, y1], outline=(46, 204, 113, 230), width=3)
        label = f"{region.reading_order} {region.label} {region.confidence:.2f}"
        tag_w = max(80, len(label) * 7)
        tag_y = max(0, y0 - 18)
        draw.rectangle([x0, tag_y, x0 + tag_w, tag_y + 16], fill=(46, 204, 113, 210))
        draw.text((x0 + 3, tag_y + 2), label, fill="white", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, quality=92)


def v3_result_to_dict(v3_result: V3LayoutResult) -> dict:
    return asdict(v3_result)
