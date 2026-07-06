"""IoU-based region deduplication shared by overlays, LabelMe export, and VLM eval."""

from __future__ import annotations

from typing import Any, Sequence, TypeVar

DEFAULT_OVERLAY_IOU_THRESHOLD = 0.85
DEFAULT_OVERLAY_MAX_REGIONS = 75
DEFAULT_OVERLAY_MIN_CONFIDENCE = 0.3

T = TypeVar("T")


def _region_value(region: T, key: str) -> Any:
    if isinstance(region, dict):
        return region[key]
    return getattr(region, key)


def bbox_iou(bbox_a: Sequence[float], bbox_b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in bbox_a[:4])
    bx0, by0, bx1, by1 = (float(v) for v in bbox_b[:4])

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
    denom = area_a + area_b - inter_area
    if denom <= 0.0:
        return 0.0
    return inter_area / denom


def dedupe_regions_by_iou(
    regions: Sequence[T],
    *,
    max_regions: int = DEFAULT_OVERLAY_MAX_REGIONS,
    iou_threshold: float = DEFAULT_OVERLAY_IOU_THRESHOLD,
) -> tuple[list[T], list[int]]:
    """Drop lower-confidence regions that overlap a kept region (IoU >= threshold).

    Returns (kept regions sorted by reading_order, stripped reading_order ids).
    When *max_regions* is 0, only IoU deduplication is applied (no count cap).
    """
    if not regions:
        return [], []

    ordered = sorted(regions, key=lambda region: _region_value(region, "confidence"), reverse=True)
    selected: list[T] = []
    stripped_ids: list[int] = []

    for region in ordered:
        bbox = _region_value(region, "bbox")
        if any(bbox_iou(bbox, _region_value(kept, "bbox")) >= iou_threshold for kept in selected):
            stripped_ids.append(int(_region_value(region, "reading_order")))
            continue
        selected.append(region)
        if max_regions > 0 and len(selected) >= max_regions:
            break

    if max_regions > 0 and len(selected) >= max_regions:
        kept_ids = {_region_value(region, "reading_order") for region in selected}
        for region in ordered:
            reading_order = int(_region_value(region, "reading_order"))
            if reading_order not in kept_ids and reading_order not in stripped_ids:
                stripped_ids.append(reading_order)

    stripped_ids = sorted(set(stripped_ids))
    kept = sorted(selected, key=lambda region: _region_value(region, "reading_order"))
    return kept, stripped_ids


def select_overlay_regions(
    regions: Sequence[T],
    *,
    min_confidence: float = DEFAULT_OVERLAY_MIN_CONFIDENCE,
    include_text: bool = True,
    max_regions: int = DEFAULT_OVERLAY_MAX_REGIONS,
    iou_threshold: float = DEFAULT_OVERLAY_IOU_THRESHOLD,
) -> tuple[list[T], list[int]]:
    """Mirror ppdoclayout_v3_client.draw_v3_overlay region filtering."""
    candidates = [
        region
        for region in regions
        if float(_region_value(region, "confidence")) >= min_confidence
        and (include_text or str(_region_value(region, "label")) != "text")
    ]
    kept, stripped = dedupe_regions_by_iou(
        candidates,
        max_regions=max_regions,
        iou_threshold=iou_threshold,
    )
    if kept:
        kept_ids = {int(_region_value(region, "reading_order")) for region in kept}
        auto_stripped = [
            int(_region_value(region, "reading_order"))
            for region in regions
            if int(_region_value(region, "reading_order")) not in kept_ids
        ]
        return kept, sorted(set(auto_stripped))

    fallback_candidates = [
        region
        for region in regions
        if include_text or str(_region_value(region, "label")) != "text"
    ]
    kept, stripped = dedupe_regions_by_iou(
        fallback_candidates,
        max_regions=25,
        iou_threshold=0.9,
    )
    kept_ids = {int(_region_value(region, "reading_order")) for region in kept}
    auto_stripped = [
        int(_region_value(region, "reading_order"))
        for region in regions
        if int(_region_value(region, "reading_order")) not in kept_ids
    ]
    return kept, sorted(set(auto_stripped))
