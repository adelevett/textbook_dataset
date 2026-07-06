"""PyMuPDF text snippets for VLM layout eval (no OCR)."""

from __future__ import annotations

import re
from typing import Any

import fitz

TEXT_ELIGIBLE_LABELS = frozenset(
    {
        "text",
        "paragraph_title",
        "doc_title",
        "header",
        "footer",
        "aside_text",
        "abstract",
        "reference",
        "reference_content",
        "content",
        "figure_title",
        "footnote",
        "vision_footnote",
        "vertical_text",
        "algorithm",
    }
)

SNIPPET_MAX_FULL = 50
SNIPPET_HEAD = 25
SNIPPET_TAIL = 25


def normalize_bbox(
    bbox: list[float] | tuple[float, ...],
    pdf_width: float,
    pdf_height: float,
) -> list[float]:
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    width = max(pdf_width, 1.0)
    height = max(pdf_height, 1.0)
    return [
        round(min(x0, x1) / width, 6),
        round(min(y0, y1) / height, 6),
        round(max(x0, x1) / width, 6),
        round(max(y0, y1) / height, 6),
    ]


def extract_region_text(page: fitz.Page, bbox: list[float] | tuple[float, ...]) -> str:
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    rect = fitz.Rect(x0 - 1, y0 - 1, x1 + 1, y1 + 1)
    return page.get_text("text", clip=rect).strip()


def split_text_snippets(
    text: str,
    *,
    max_full: int = SNIPPET_MAX_FULL,
    head: int = SNIPPET_HEAD,
    tail: int = SNIPPET_TAIL,
) -> dict[str, str]:
    collapsed = re.sub(r"\s+", " ", (text or "").strip())
    if not collapsed:
        return {}
    if len(collapsed) <= max_full:
        return {"text_start": collapsed}
    return {"text_start": collapsed[:head], "text_end": collapsed[-tail:]}


def text_fields_for_region(
    page: fitz.Page,
    region: dict[str, Any],
) -> dict[str, str]:
    label = str(region.get("label", ""))
    if label not in TEXT_ELIGIBLE_LABELS:
        return {}
    raw = extract_region_text(page, region.get("bbox") or [])
    return split_text_snippets(raw)


def build_region_payload(
    page: fitz.Page,
    region: dict[str, Any],
    *,
    pdf_width: float,
    pdf_height: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": int(region["reading_order"]),
        "bbox_norm": normalize_bbox(region.get("bbox") or [], pdf_width, pdf_height),
    }
    payload.update(text_fields_for_region(page, region))
    return payload
