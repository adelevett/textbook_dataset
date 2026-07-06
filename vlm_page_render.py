"""Render GT-aligned page images with bbox outlines only (no labels)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Sequence

import fitz
from PIL import Image, ImageDraw

DEFAULT_VLM_DPI = 144
BBOX_OUTLINE_RGBA = (220, 53, 69, 220)


def render_page_bbox_overlay_png(
    pdf_path: Path | str,
    page_index: int,
    regions: Sequence[dict[str, Any]],
    *,
    pdf_width: float,
    pdf_height: float,
    dpi: int = DEFAULT_VLM_DPI,
) -> bytes:
    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise IndexError(f"page {page_index} not in {pdf_path.name} ({doc.page_count} pages)")
        page = doc[page_index]
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    finally:
        doc.close()

    draw = ImageDraw.Draw(img, "RGBA")
    scale_x = pix.width / max(pdf_width, 1.0)
    scale_y = pix.height / max(pdf_height, 1.0)

    for region in regions:
        bbox = region.get("bbox") or []
        if len(bbox) < 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in bbox[:4])
        left = min(x0, x1) * scale_x
        top = min(y0, y1) * scale_y
        right = max(x0, x1) * scale_x
        bottom = max(y0, y1) * scale_y
        draw.rectangle(
            [left, top, right, bottom],
            outline=BBOX_OUTLINE_RGBA,
            width=2,
        )

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def render_page_clean_png(
    pdf_path: Path | str,
    page_index: int,
    output_path: Path | str,
    *,
    dpi: int = DEFAULT_VLM_DPI,
) -> None:
    """Render a clean page image (no bbox overlays) to a PNG file."""
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    doc = fitz.open(str(pdf_path))
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise IndexError(f"page {page_index} not in {pdf_path.name} ({doc.page_count} pages)")
        page = doc[page_index]
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(output_path))
    finally:
        doc.close()
