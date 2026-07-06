#!/usr/bin/env python3
"""Third pass: continuation-only group_id re-encoding via VLM.

Reads LabelMe inspect JSON (pass-2 export + optional hand edits), sends the same
style of input as run_vlm_prelayout.py — bbox-only page PNG plus a structured
JSON array of per-box snippets — and writes JSON where ONLY group_id may change.

Does NOT split boxes, relabel regions, or change reading order ranks.
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import fitz

_ROOT = Path(__file__).resolve().parents[2]
_3RDPASS = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_3RDPASS))

from continuation_codec import Code, base_of, validate_codes
from json_io import dump_json_file
from region_text import build_region_payload
from vlm_layout_pass import (
    DEFAULT_VLM_DPI,
    DEFAULT_VERTEX_LOCATION,
    DEFAULT_VERTEX_MODEL,
    MODEL,
    PageRunResult,
    _call_google_generate_content,
    _is_rate_limited_error,
    build_vertex_generate_content_endpoint,
    get_openrouter_client,
    load_layouts_index,
)
from vlm_output import parse_chat_completion_vlm
from vlm_page_render import render_page_bbox_overlay_png, render_page_clean_png

# Body stream eligible for continuation fragments. Sidebars/titles/figures excluded.
BODY_LABELS = frozenset({"text"})

FROZEN_FIELDS = (
    "points",
    "label",
    "shape_type",
    "description",
    "pdlay_source_label",
    "pdlay_reading_order",
    "pdlay_vlm_reading_rank",
    "pdlay_raw_bbox_pdf",
)

SNIPPET_CHARS = 60

CONTINUATION_SCHEMA = {
    "name": "continuation_blocks",
    "schema": {
        "type": "object",
        "properties": {
            "blocks": {
                "type": "array",
                "description": (
                    "Multi-fragment logical paragraphs among body text boxes. "
                    "Omit single self-contained paragraphs (they keep a bare base)."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "base": {
                            "type": "integer",
                            "description": (
                                "Reading-order anchor (1-99). Do NOT renumber; "
                                "use the base of the first fragment in this block."
                            ),
                        },
                        "members": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": (
                                "shape_index values from the input JSON array "
                                "(body text boxes only), in reading order within the block."
                            ),
                        },
                        "from_prev": {
                            "type": "boolean",
                            "description": "First fragment continues from previous page.",
                        },
                        "to_next": {
                            "type": "boolean",
                            "description": "Last fragment continues onto next page.",
                        },
                    },
                    "required": ["base", "members", "from_prev", "to_next"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["blocks"],
        "additionalProperties": False,
    },
    "strict": True,
}

CONTINUATION_SYSTEM_PROMPT = """You are tagging paragraph CONTINUATIONS across bbox, column, and page breaks.

You receive:
1. A page image with bounding boxes (all layout regions).
2. A JSON array of BODY TEXT boxes only, sorted by pass-2 VLM reading order. Each entry has:
   - shape_index: stable index into this array — use these in members arrays
   - id: pdlay_vlm_reading_rank from the layout pass (1..N, may have gaps)
   - base: current group_id anchor (bare rank or encoded fragment base)
   - label: always "text" for this pass
   - bbox_norm: [x0, y0, x1, y1] normalized 0..1
   - text_start / text_end: PDF text snippets from inside the box

Your ONLY task: group body boxes that are ONE logical paragraph continued across
a column break or page edge. Do NOT change labels, bboxes, or reading order.

Rules:
- Array order is pass-2 reading order (vlm_reading_rank). Successor = next shape_index.
- A box ending without terminal punctuation whose successor begins mid-sentence
  is usually a continuation of the same paragraph.
- from_prev=true when the first fragment clearly continues from the previous page.
- to_next=true when the last fragment clearly runs onto the next page.
- Single self-contained paragraphs: omit from blocks (they keep a bare base).
- base MUST be the group_id anchor of the block (do not invent new bases).
- members lists shape_index values in reading order within the block.
- Ignore headers, footers, figures, asides, titles — only body text indices appear.

Output: a JSON object with top-level key "blocks" (array). Even one block must be
{"blocks": [{...}]}. Always include from_prev and to_next booleans on each block.
"""

LABELME_STEM_RE = re.compile(r"^(.+)__page_(\d{4})$")


def shape_identity(shape: dict) -> tuple:
    pts = tuple(round(c, 2) for pt in shape["points"] for c in pt)
    return (shape.get("label"), shape.get("shape_type"), pts)


def _resolve_pdf(sample_id: str, layouts_dir: Path, index_cache: dict[str, str]) -> Path | None:
    indexed = index_cache.get(sample_id)
    if indexed:
        candidate = Path(indexed)
        if candidate.is_file():
            return candidate
    return None


def _page_key_from_labelme(path: Path, data: dict) -> tuple[str, int] | None:
    sample_id = data.get("sample_id")
    page_index = data.get("page_index")
    if sample_id is not None and page_index is not None:
        return str(sample_id), int(page_index)
    m = LABELME_STEM_RE.match(path.stem)
    if m:
        return m.group(1), int(m.group(2))
    return None


def discover_labelme_pages(before_dir: Path) -> list[dict]:
    pages: list[dict] = []
    for json_path in sorted(before_dir.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        key = _page_key_from_labelme(json_path, data)
        if key is None:
            continue
        sample_id, page_index = key
        pages.append(
            {
                "sample_id": sample_id,
                "page_index": page_index,
                "json_path": json_path,
                "labelme": data,
            }
        )
    return pages


def _vlm_reading_rank(shape: dict) -> int:
    """Pass-2 reading sequence (export_vlm_inspect pdlay_vlm_reading_rank)."""
    rank = shape.get("pdlay_vlm_reading_rank")
    if rank is not None:
        return int(rank)
    gid = shape.get("group_id")
    if gid is not None:
        return int(gid)
    return int(shape.get("pdlay_reading_order", 0))


def _overlay_regions(labelme: dict) -> list[dict]:
    regions: list[dict] = []
    for shape in labelme.get("shapes", []):
        bbox = shape.get("pdlay_raw_bbox_pdf")
        if not bbox:
            continue
        rank = shape.get("pdlay_vlm_reading_rank")
        if rank is None and shape.get("pdlay_reading_order") is None:
            continue
        regions.append(
            {
                "reading_order": _vlm_reading_rank(shape),
                "bbox": list(bbox),
                "label": str(shape.get("label", "text")),
            }
        )
    return regions


def _body_shapes(labelme: dict) -> list[dict]:
    shapes = [
        sh
        for sh in labelme.get("shapes", [])
        if sh.get("label") in BODY_LABELS and sh.get("group_id") is not None
    ]
    shapes.sort(key=lambda sh: (_vlm_reading_rank(sh), int(sh.get("group_id", 0))))
    return shapes


def _body_shape_indices(labelme: dict) -> list[int]:
    """Global shape indices for body text, in pass-2 vlm_reading_rank order."""
    indexed: list[tuple[int, int, int]] = []
    for i, sh in enumerate(labelme.get("shapes", [])):
        if sh.get("label") not in BODY_LABELS or sh.get("group_id") is None:
            continue
        indexed.append((_vlm_reading_rank(sh), int(sh.get("group_id", 0)), i))
    indexed.sort(key=lambda row: (row[0], row[1]))
    return [i for _, _, i in indexed]


def _write_review_assets(
    *,
    before: dict,
    json_path: Path,
    before_dir: Path,
    image_dir: Path | None,
    pdf_path: Path | None,
    page_index: int,
    out_json: Path,
    vlm_input_png: bytes | None,
    dpi: int,
) -> Path:
    """Write clean page PNG + optional VLM input overlay so LabelMe can open the result folder."""
    image_name = str(before.get("imagePath") or f"{json_path.stem}.png")
    out_png = out_json.with_suffix(".png")
    candidates = [
        json_path.with_suffix(".png"),
        before_dir / image_name,
        before_dir / json_path.name.replace(".json", ".png"),
    ]
    if image_dir is not None:
        candidates.append(image_dir / image_name)
        candidates.append(image_dir / json_path.name.replace(".json", ".png"))
    copied = False
    for candidate in candidates:
        if candidate.is_file():
            shutil.copy2(candidate, out_png)
            copied = True
            break
    if not copied and pdf_path is not None:
        render_page_clean_png(pdf_path, page_index, out_png, dpi=dpi)

    if vlm_input_png:
        overlay_dir = out_json.parent / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = overlay_dir / f"{json_path.stem}_vlm_input.png"
        overlay_path.write_bytes(vlm_input_png)
    return out_png


def _emit_output_page(
    *,
    before: dict,
    after: dict,
    json_path: Path,
    before_dir: Path,
    image_dir: Path | None,
    pdf_path: Path | None,
    page_index: int,
    out_path: Path,
    overlay_png: bytes | None,
    dpi: int,
    pass_kind: str,
) -> Path:
    after["vlm_pass_kind"] = pass_kind
    after["vlm_continuation_source"] = str(json_path)
    review_png = _write_review_assets(
        before=before,
        json_path=json_path,
        before_dir=before_dir,
        image_dir=image_dir,
        pdf_path=pdf_path,
        page_index=page_index,
        out_json=out_path,
        vlm_input_png=overlay_png,
        dpi=dpi,
    )
    after["imagePath"] = review_png.name
    if before.get("imageHeight") is not None:
        after["imageHeight"] = before["imageHeight"]
    if before.get("imageWidth") is not None:
        after["imageWidth"] = before["imageWidth"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(after, indent=2), encoding="utf-8")
    return review_png


def _render_overlay_png(
    pdf_path: Path,
    page_index: int,
    overlay_regions: list[dict],
    *,
    dpi: int,
) -> bytes | None:
    if not overlay_regions:
        return None
    doc = fitz.open(str(pdf_path))
    try:
        fitz_page = doc[page_index]
        pdf_width = float(fitz_page.rect.width)
        pdf_height = float(fitz_page.rect.height)
    finally:
        doc.close()
    return render_page_bbox_overlay_png(
        pdf_path,
        page_index,
        overlay_regions,
        pdf_width=pdf_width,
        pdf_height=pdf_height,
        dpi=dpi,
    )


def _passthrough_page(
    *,
    before: dict,
    json_path: Path,
    before_dir: Path,
    image_dir: Path | None,
    pdf_path: Path | None,
    page_index: int,
    out_path: Path,
    overlay_regions: list[dict],
    dpi: int,
    reason: str,
    log_dir: Path,
) -> PageRunResult:
    """Copy page unchanged for LabelMe review when continuation tagging does not apply."""
    after = copy.deepcopy(before)
    after["vlm_continuation_reason"] = reason
    overlay_png = None
    if pdf_path is not None:
        overlay_png = _render_overlay_png(
            pdf_path, page_index, overlay_regions, dpi=dpi
        )
    review_png = _emit_output_page(
        before=before,
        after=after,
        json_path=json_path,
        before_dir=before_dir,
        image_dir=image_dir,
        pdf_path=pdf_path,
        page_index=page_index,
        out_path=out_path,
        overlay_png=overlay_png,
        dpi=dpi,
        pass_kind="continuation_passthrough",
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    dump_json_file(
        log_dir / f"{json_path.stem}_passthrough.json",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "source_labelme": str(json_path),
        },
    )
    print(f"  passthrough {json_path.name} + {review_png.name} ({reason})")
    return "success"


def build_body_payload(
    fitz_page: fitz.Page,
    body_shapes: list[dict],
    *,
    pdf_width: float,
    pdf_height: float,
) -> list[dict[str, Any]]:
    """Structured JSON array for the VLM (mirrors prelayout region payloads)."""
    payloads: list[dict[str, Any]] = []
    for shape_index, shape in enumerate(body_shapes):
        bbox = shape.get("pdlay_raw_bbox_pdf") or []
        region = {
            "reading_order": _vlm_reading_rank(shape),
            "bbox": bbox,
            "label": str(shape.get("label", "text")),
        }
        payload = build_region_payload(
            fitz_page,
            region,
            pdf_width=pdf_width,
            pdf_height=pdf_height,
        )
        payload["shape_index"] = shape_index
        payload["base"] = base_of(int(shape["group_id"]))
        payload["current_group_id"] = int(shape["group_id"])
        payloads.append(payload)
    return payloads


def _normalize_block(blk: dict[str, Any]) -> dict[str, Any]:
    """Coerce model block variants (e.g. id instead of base) into apply_blocks shape."""
    out = dict(blk)
    if "base" not in out and "id" in out:
        out["base"] = out["id"]
    out.setdefault("from_prev", False)
    out.setdefault("to_next", False)
    return out


def _normalize_blocks(vlm_output: dict[str, Any]) -> list[dict[str, Any]]:
    """Accept {blocks:[...]} or a single bare block object from the model."""
    blocks = vlm_output.get("blocks")
    if isinstance(blocks, list):
        return [_normalize_block(b) for b in blocks if isinstance(b, dict)]
    if isinstance(vlm_output, dict) and "members" in vlm_output and (
        "base" in vlm_output or "id" in vlm_output
    ):
        return [_normalize_block(vlm_output)]
    return []


def apply_blocks(shapes: list[dict], body_idx: list[int], blocks: list[dict]) -> dict[int, int]:
    """Return {global_shape_index: new_group_id}."""
    out: dict[int, int] = {}

    for blk in blocks:
        base = int(blk["base"])
        members = [int(m) for m in blk["members"]]
        from_prev = bool(blk.get("from_prev"))
        to_next = bool(blk.get("to_next"))

        if len(members) == 1 and not (from_prev or to_next):
            continue

        for order, member_idx in enumerate(members, start=1):
            if member_idx < 0 or member_idx >= len(body_idx):
                raise ValueError(f"block member out of range: {member_idx}")
            shp_i = body_idx[member_idx]
            eop = None
            if order == 1 and from_prev:
                eop = 99
            if order == len(members) and to_next:
                eop = 98
            out[shp_i] = Code(base=base, group=1, order=order, eop=eop).encode()
    return out


def reencode_page(before: dict, blocks: list[dict]) -> dict:
    after = copy.deepcopy(before)
    shapes = after["shapes"]
    body_idx = _body_shape_indices(before)
    new_ids = apply_blocks(shapes, body_idx, blocks)
    for i, gid in new_ids.items():
        shapes[i]["group_id"] = gid
    return after


def verify_only_group_id_changed(before: dict, after: dict) -> list[str]:
    errs: list[str] = []
    b_shapes, a_shapes = before["shapes"], after["shapes"]
    if len(b_shapes) != len(a_shapes):
        return [f"shape count changed: {len(b_shapes)} -> {len(a_shapes)}"]

    b_by_id: dict[tuple, list[dict]] = {}
    for sh in b_shapes:
        b_by_id.setdefault(shape_identity(sh), []).append(sh)

    for a in a_shapes:
        key = shape_identity(a)
        if key not in b_by_id or not b_by_id[key]:
            errs.append(f"unmatched shape after pass: label={a.get('label')}")
            continue
        b = b_by_id[key].pop()
        for field in FROZEN_FIELDS:
            if b.get(field) != a.get(field):
                errs.append(f"frozen field changed ({field}) on label={a.get('label')}")

    errs.extend(validate_codes([s["group_id"] for s in a_shapes if "group_id" in s]))
    return errs


def _call_continuation_vlm(
    *,
    client: Any,
    provider: str,
    png_bytes: bytes,
    body_payload: list[dict[str, Any]],
    google_api_key: str | None,
    google_adc_credentials: Any | None,
    google_endpoint: str,
    google_thinking_level: str,
    google_max_retries: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    layout_payload = json.dumps(body_payload, ensure_ascii=False)
    user_text = (
        "Body text boxes for continuation tagging. Use shape_index, base, "
        "bbox_norm, and text_start/text_end together with the image:\n"
        f"{layout_payload}"
    )
    base64_image = base64.b64encode(png_bytes).decode("utf-8")

    if provider in ("google_direct", "vertexai_adc"):
        vlm_output, _reasoning, usage = _call_google_generate_content(
            endpoint=google_endpoint,
            api_key=google_api_key or "",
            adc_credentials=google_adc_credentials,
            system_prompt=CONTINUATION_SYSTEM_PROMPT,
            layout_payload=layout_payload,
            image_b64_png=base64_image,
            thinking_level=google_thinking_level,
            max_retries=google_max_retries,
        )
        return vlm_output, usage

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": CONTINUATION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    },
                ],
            },
        ],
        temperature=0.0,
        response_format={"type": "json_schema", "json_schema": CONTINUATION_SCHEMA},
        extra_headers={
            "HTTP-Referer": "https://github.com/textbook-layout-dataset",
            "X-Title": "Textbook VLM Continuation Pass",
        },
        extra_body={"reasoning": {"effort": "high"}},
    )
    vlm_output, _reasoning, usage = parse_chat_completion_vlm(response)
    return vlm_output, usage


def process_page(
    page: dict,
    *,
    layouts_dir: Path,
    index_cache: dict[str, str],
    output_dir: Path,
    log_dir: Path,
    client: Any,
    provider: str,
    dpi: int,
    dry_run: bool,
    before_dir: Path,
    image_dir: Path | None,
    vertex_model: str,
    google_api_key: str | None,
    google_adc_credentials: Any | None,
    google_endpoint: str,
    google_thinking_level: str,
    google_max_retries: int,
    provider_sleep_s: float,
) -> PageRunResult:
    json_path: Path = page["json_path"]
    before = page["labelme"]
    sample_id = page["sample_id"]
    page_index = page["page_index"]
    out_path = output_dir / json_path.name

    if out_path.exists():
        return "skipped"

    pdf_path = _resolve_pdf(sample_id, layouts_dir, index_cache)
    overlay_regions = _overlay_regions(before)
    body_shapes = _body_shapes(before)

    if not body_shapes:
        if dry_run:
            print(f"--- DRY RUN passthrough {json_path.name} (no body text) ---")
            return "success"
        return _passthrough_page(
            before=before,
            json_path=json_path,
            before_dir=before_dir,
            image_dir=image_dir,
            pdf_path=pdf_path,
            page_index=page_index,
            out_path=out_path,
            overlay_regions=overlay_regions,
            dpi=dpi,
            reason="no_body_text",
            log_dir=log_dir,
        )

    if pdf_path is None:
        print(f"  ERROR missing PDF for {sample_id}")
        return "error"

    if not overlay_regions:
        print(f"  ERROR no overlay regions: {json_path.name}")
        return "error"

    doc = fitz.open(str(pdf_path))
    try:
        fitz_page = doc[page_index]
        pdf_width = float(fitz_page.rect.width)
        pdf_height = float(fitz_page.rect.height)
        body_payload = build_body_payload(
            fitz_page,
            body_shapes,
            pdf_width=pdf_width,
            pdf_height=pdf_height,
        )
    finally:
        doc.close()

    png_bytes = render_page_bbox_overlay_png(
        pdf_path,
        page_index,
        overlay_regions,
        pdf_width=pdf_width,
        pdf_height=pdf_height,
        dpi=dpi,
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    log_stem = json_path.stem
    request_log = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pass_kind": "continuation",
        "sample_id": sample_id,
        "page_index": page_index,
        "model": vertex_model if provider == "vertexai_adc" else MODEL,
        "pdf_path": str(pdf_path),
        "system_prompt": CONTINUATION_SYSTEM_PROMPT,
        "body_payload": body_payload,
        "overlay_region_count": len(overlay_regions),
        "body_region_count": len(body_payload),
        "vlm_input_overlay": f"overlays/{json_path.stem}_vlm_input.png",
        "render_dpi": dpi,
        "source_labelme": str(json_path),
    }
    dump_json_file(log_dir / f"{log_stem}_request.json", request_log)

    if dry_run:
        print(f"--- DRY RUN {json_path.name} ---")
        print(f"  body boxes: {len(body_payload)}  overlay regions: {len(overlay_regions)}")
        print(f"  payload sample: {json.dumps(body_payload[:2], ensure_ascii=False)[:400]}...")
        return "success"

    try:
        if provider_sleep_s > 0:
            time.sleep(provider_sleep_s)

        vlm_output, usage = _call_continuation_vlm(
            client=client,
            provider=provider,
            png_bytes=png_bytes,
            body_payload=body_payload,
            google_api_key=google_api_key,
            google_adc_credentials=google_adc_credentials,
            google_endpoint=google_endpoint,
            google_thinking_level=google_thinking_level,
            google_max_retries=google_max_retries,
        )
        blocks = _normalize_blocks(vlm_output)
        if not blocks and vlm_output:
            print(f"  WARN unexpected VLM shape keys: {list(vlm_output.keys())}")

        after = reencode_page(before, blocks)
        errs = verify_only_group_id_changed(before, after)
        if errs:
            dump_json_file(
                log_dir / f"{log_stem}_reject.json",
                {"errors": errs, "vlm_output": vlm_output},
            )
            print(f"  REJECTED {json_path.name}: {len(errs)} violation(s)")
            for err in errs[:6]:
                print(f"     - {err}")
            return "error"

        after["vlm_pass_kind"] = "continuation"
        review_png = _emit_output_page(
            before=before,
            after=after,
            json_path=json_path,
            before_dir=before_dir,
            image_dir=image_dir,
            pdf_path=pdf_path,
            page_index=page_index,
            out_path=out_path,
            overlay_png=png_bytes,
            dpi=dpi,
            pass_kind="continuation",
        )
        dump_json_file(
            log_dir / f"{log_stem}_response.json",
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "vlm_output": vlm_output,
                "usage": usage,
            },
        )
        print(f"  wrote {out_path.name} + {review_png.name} ({len(blocks)} block(s))")
        return "success"

    except Exception as exc:
        dump_json_file(
            log_dir / f"{log_stem}_error.json",
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "rate_limited": _is_rate_limited_error(exc),
                "vlm_output": locals().get("vlm_output"),
            },
        )
        print(f"  ERROR {json_path.name}: {exc}")
        if _is_rate_limited_error(exc):
            return "rate_limited"
        return "error"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Third pass: continuation-only group_id tagging via VLM"
    )
    parser.add_argument(
        "--before-dir",
        type=Path,
        default=Path("data/annotation/labeled_data"),
        help="LabelMe inspect JSON dir (pass-2 export and/or hand edits)",
    )
    parser.add_argument(
        "--layouts-dir",
        type=Path,
        default=Path("data/ppdoc_v3_layouts_textbook_samples"),
        help="Layouts tree for PDF + page metadata (must match VLM source)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/annotation/labelme_vlm_continuation"),
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/annotation/labelme_vlm_inspect_final"),
        help="Fallback dir for review PNGs when --before-dir has JSON only",
    )
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--page-index", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Max successes (0 = all)")
    parser.add_argument("--dpi", type=int, default=DEFAULT_VLM_DPI)
    parser.add_argument("--provider", choices=("openrouter", "google_direct", "vertexai_adc"), default="openrouter")
    parser.add_argument("--google-key-env", choices=("GEMINI_API_KEY", "GEMINI_API_KEY_ALT"), default="GEMINI_API_KEY")
    parser.add_argument(
        "--gcp-project",
        type=str,
        default=None,
        help="GCP project ID (vertexai_adc; defaults to gcloud ADC quota project)",
    )
    parser.add_argument(
        "--gcp-location",
        type=str,
        default=DEFAULT_VERTEX_LOCATION,
        help="Vertex AI region (vertexai_adc; gemini-3.5-flash requires global)",
    )
    parser.add_argument(
        "--vertex-model",
        type=str,
        default=DEFAULT_VERTEX_MODEL,
        help="Vertex publisher model id (vertexai_adc)",
    )
    parser.add_argument(
        "--google-endpoint",
        default="https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent",
    )
    parser.add_argument(
        "--google-thinking-level",
        choices=("minimal", "low", "medium", "high"),
        default="high",
    )
    parser.add_argument("--google-max-retries", type=int, default=3)
    parser.add_argument("--request-sleep-s", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    before_dir = args.before_dir.resolve()
    if not before_dir.is_dir():
        raise SystemExit(f"before dir not found: {before_dir}")

    layouts_dir = args.layouts_dir.resolve()
    index_cache = load_layouts_index(layouts_dir)
    output_dir = args.output_dir.resolve()
    log_dir = (args.log_dir or output_dir / "logs").resolve()
    image_dir = args.image_dir.resolve() if args.image_dir else None
    output_dir.mkdir(parents=True, exist_ok=True)

    pages = discover_labelme_pages(before_dir)
    if args.sample_id:
        pages = [p for p in pages if p["sample_id"] == args.sample_id]
    if args.page_index is not None:
        pages = [p for p in pages if p["page_index"] == args.page_index]

    print(f"Found {len(pages)} LabelMe page(s) in {before_dir}")

    client = get_openrouter_client() if args.provider == "openrouter" else None
    google_api_key = os.getenv(args.google_key_env) if args.provider == "google_direct" else None
    google_adc_credentials = None
    google_endpoint = args.google_endpoint
    if args.provider == "google_direct" and not google_api_key:
        raise SystemExit(f"env var not set: {args.google_key_env}")
    if args.provider == "vertexai_adc":
        import google.auth

        google_adc_credentials, adc_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        project_id = args.gcp_project or adc_project
        if not project_id:
            raise SystemExit(
                "vertexai_adc requires --gcp-project or gcloud config set project"
            )
        google_endpoint = build_vertex_generate_content_endpoint(
            project=project_id,
            location=args.gcp_location,
            model=args.vertex_model,
        )

    successes = errors = rate_limits = 0
    for page in pages:
        if args.limit and successes >= args.limit:
            break
        print(f"Processing: {page['sample_id']}  page {page['page_index']}")
        result = process_page(
            page,
            layouts_dir=layouts_dir,
            index_cache=index_cache,
            output_dir=output_dir,
            log_dir=log_dir,
            client=client,
            provider=args.provider,
            dpi=int(args.dpi),
            dry_run=bool(args.dry_run),
            before_dir=before_dir,
            image_dir=image_dir,
            vertex_model=args.vertex_model,
            google_api_key=google_api_key,
            google_adc_credentials=google_adc_credentials,
            google_endpoint=google_endpoint,
            google_thinking_level=args.google_thinking_level,
            google_max_retries=int(args.google_max_retries),
            provider_sleep_s=float(args.request_sleep_s),
        )
        if result == "success":
            successes += 1
        elif result == "rate_limited":
            errors += 1
            rate_limits += 1
        elif result == "error":
            errors += 1

    print(f"\nDone. {successes} ok, {errors} error(s) ({rate_limits} rate limited).")
    print(f"Output: {output_dir}")
    print(f"Logs:   {log_dir}")
    print(f"Review in LabelMe: labelme {output_dir}")
    print("  Each page: *.json + *.png; VLM bbox input in overlays/*_vlm_input.png")


if __name__ == "__main__":
    main()
