"""Shared VLM layout annotation pass (eval and pre-annotation)."""

from __future__ import annotations

import base64
import json
import os
import random
import re
import shutil
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import fitz
from dotenv import load_dotenv
from openai import OpenAI

from json_io import dump_json_file
from region_dedupe import (
    DEFAULT_OVERLAY_IOU_THRESHOLD,
    DEFAULT_OVERLAY_MAX_REGIONS,
    DEFAULT_OVERLAY_MIN_CONFIDENCE,
    select_overlay_regions,
)
from region_text import build_region_payload
from vlm_output import parse_chat_completion_vlm
from vlm_page_render import (
    DEFAULT_VLM_DPI,
    render_page_bbox_overlay_png,
    render_page_clean_png,
)

load_dotenv()

MODEL = "google/gemini-3.5-flash"
DEFAULT_VERTEX_MODEL = "gemini-3.5-flash"
DEFAULT_VERTEX_LOCATION = "global"
PASS_VERSION = "v2_bbox_snippets_ro_array"

PageRunResult = Literal["skipped", "success", "error", "rate_limited"]

LABEL_ENUM = [
    "text", "aside_text", "paragraph_title", "number", "header",
    "figure_title", "image", "vision_footnote", "footer",
    "inline_formula", "footnote", "table", "algorithm",
    "chart", "doc_title", "display_formula", "header_image",
    "abstract", "reference", "reference_content", "content",
]

SCHEMA = {
    "name": "layout_annotation",
    "schema": {
        "type": "object",
        "properties": {
            "regions": {
                "type": "array",
                "description": "One entry per kept input region with its assigned label.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "label": {"type": "string", "enum": LABEL_ENUM},
                    },
                    "required": ["id", "label"],
                    "additionalProperties": False,
                },
            },
            "reading_order": {
                "type": "array",
                "items": {"type": "integer"},
                "description": (
                    "All kept region IDs in human reading sequence. "
                    "Do not include removed_ids."
                ),
            },
            "removed_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Input region IDs to drop (duplicate, empty, or hallucinated).",
            },
        },
        "required": ["regions", "reading_order", "removed_ids"],
        "additionalProperties": False,
    },
    "strict": True,
}

_LABEL_LIST = ", ".join(LABEL_ENUM)

SYSTEM_PROMPT = f"""You are an expert document layout annotator with a focus on coherent reading order.

You receive:
1. A page image with bounding boxes corresponding to
2. A JSON array of regions. Each has:
   - id: stable region identifier — use these ids in your output
   - bbox_norm: [x0, y0, x1, y1] normalized to page width/height (0..1)
   - text_start: PDF text from inside the box (always present when extraction succeeded)
   - text_end: trailing snippet when the box text exceeds 50 characters (present with text_start)

When text_start is present, use it together with bbox_norm and the image to assign labels and reading order. text_end supplements long passages.

Your task: assign each kept region a semantic label and output reading order as an ordered array of region ids.

Allowed labels (use only these): {_LABEL_LIST}

## aside_text

"aside_text" encompasses elements complementary to main body "text" and "paragraph_title" that do not match another semantic label.

Avoid labeling "figure_title", "vision_footnote", "header", "footer", "footnote", etc. as "aside_text" unless you have compelling visual evidence such as:
- It is placed in a narrow margin column separated from the main body column.
- It is enclosed in a shaded or colored background box (e.g., a "Case study" or summary box).
- It is enclosed in a ruled border.
- It is a margin gloss (a bold keyword followed by a short definition) outside the main narrative flow.
- It is a callout or pull-quote set in distinct, larger/italic type outside the main body paragraphs.
- It is not associated with an "image", "figure", "table", "algorithm", or "chart".

## figure_title vs. vision_footnote

- "figure_title" labels text describing or captioning "image", "chart", "table", or "algorithm" elements.
- There may be more than one "figure_title" per visual element.
- Do not rely exclusively on text clues such as "FIGURE 13.12" or "Table 4" immediately adjacent to an image.
- Keep "vision_footnote" ONLY for image credits or text that is an embedded label, legend, or annotation completely inside the visual boundary of the image itself.

## paragraph_title vs. doc_title vs. header

- "paragraph_title" denotes headings. There may be multiple "paragraph_title" regions on a page.
- Use "paragraph_title" instead of "doc_title" when the text is a section heading within a chapter, not the title of the entire document.
- "header" is strictly for running text at the very top edge of the page.
- "paragraph_title" is appropriate for heading-like elements inside an "aside_text" grouping.

## READING ORDER RULES

Based on the derived semantic labels and their visual features, develop a coherent reading order map.

- Priorititze contiguous groups of visually and semantically coherent elements, minimizing interruptions from visually distinct elements.
- Output reading_order as an array of ALL kept region ids in optimally mapped sequence

## DELETING BOXES

If boxes are exact duplicates, heavily overlapping duplicates, or empty hallucinations, add their ids to removed_ids. Do not include removed ids in regions or reading_order.

### EXAMPLE

```json
{{
  "regions": [
    {{"id": 1, "label": "number"}},
    {{"id": 2, "label": "header"}},
    {{"id": 3, "label": "text"}},
    {{"id": 5, "label": "paragraph_title"}}
  ],
  "reading_order": [1, 2, 3, 5],
  "removed_ids": [4]
}}
```
"""

PagePickStrategy = Literal["random", "first"]


def get_openrouter_client() -> OpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in .env")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def _common_prefix_len(a: str, b: str) -> int:
    n = 0
    for c1, c2 in zip(a, b):
        if c1 == c2:
            n += 1
        else:
            break
    return n


def load_layouts_index(layouts_dir: Path) -> dict[str, str]:
    index_path = layouts_dir / "index.json"
    if not index_path.is_file():
        return {}
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        return {}
    return {
        str(row["sample_id"]): str(row["path"])
        for row in entries
        if str(row.get("status", "")).lower() == "ok" and row.get("path")
    }


def discover_pages(layouts_dir: Path, index_cache: dict[str, str]) -> list[dict]:
    pages: list[dict] = []
    for sample_dir in sorted(layouts_dir.iterdir()):
        if not sample_dir.is_dir():
            continue
        sample_id = sample_dir.name
        raw_jsons = list(sample_dir.glob("*_v3_raw.json"))
        if not raw_jsons:
            continue
        raw_json_path = raw_jsons[0]
        pdf_path = index_cache.get(sample_id)
        if not pdf_path:
            continue

        raw_data = json.loads(raw_json_path.read_text(encoding="utf-8"))
        for page_key in raw_data.get("pages", {}):
            page_idx = int(page_key)
            pages.append(
                {
                    "sample_id": sample_id,
                    "page_index": page_idx,
                    "raw_json_path": raw_json_path,
                    "pdf_path": Path(pdf_path),
                }
            )
    return pages


def _gt_lookup(gt_dir: Path) -> dict[str, set[int]]:
    lookup: dict[str, set[int]] = {}
    for f in gt_dir.glob("*.gt.json"):
        m = re.match(r"^(.+)__page_(\d+)\.gt\.json$", f.name)
        if m:
            lookup.setdefault(m.group(1), set()).add(int(m.group(2)))
    return lookup


def _resolve_gt_book(sample_id: str, gt_lookup: dict[str, set[int]], cache: dict[str, str | None]) -> str | None:
    if sample_id in cache:
        return cache[sample_id]
    best, best_len = None, 0
    for gb in gt_lookup:
        plen = _common_prefix_len(sample_id, gb)
        if plen > best_len:
            best_len, best = plen, gb
    result = best if best_len >= 30 else None
    cache[sample_id] = result
    return result


def filter_to_gt(pages: list[dict], gt_dir: Path) -> list[dict]:
    gt_lookup = _gt_lookup(gt_dir)
    sample_to_gt: dict[str, str | None] = {}
    filtered: list[dict] = []
    for page in pages:
        gt_book = _resolve_gt_book(page["sample_id"], gt_lookup, sample_to_gt)
        if gt_book and page["page_index"] in gt_lookup.get(gt_book, set()):
            page = dict(page)
            page["gt_book_prefix"] = gt_book
            filtered.append(page)
    return filtered


def filter_exclude_gt(pages: list[dict], gt_dir: Path) -> list[dict]:
    gt_lookup = _gt_lookup(gt_dir)
    sample_to_gt: dict[str, str | None] = {}
    kept: list[dict] = []
    for page in pages:
        gt_book = _resolve_gt_book(page["sample_id"], gt_lookup, sample_to_gt)
        if gt_book and page["page_index"] in gt_lookup.get(gt_book, set()):
            continue
        kept.append(page)
    return kept


PageTarget = tuple[str, int]


def parse_page_target(spec: str) -> PageTarget:
    """Parse ``sample_id:page_index`` (page index is after the last colon)."""
    spec = spec.strip()
    if not spec:
        raise ValueError("empty page target")
    if ":" not in spec:
        raise ValueError(f"expected sample_id:page_index, got {spec!r}")
    sample_id, page_s = spec.rsplit(":", 1)
    sample_id = sample_id.strip()
    if not sample_id:
        raise ValueError(f"empty sample_id in {spec!r}")
    try:
        page_index = int(page_s.strip())
    except ValueError as exc:
        raise ValueError(f"invalid page index in {spec!r}") from exc
    return sample_id, page_index


def load_page_targets_from_file(path: Path) -> list[PageTarget]:
    """Load targets from JSON (list of objects or strings) or ``sample_id:page_index`` lines."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"{path}: expected a JSON array")
        targets: list[PageTarget] = []
        for item in payload:
            if isinstance(item, str):
                targets.append(parse_page_target(item))
            elif isinstance(item, dict):
                targets.append((str(item["sample_id"]), int(item["page_index"])))
            else:
                raise ValueError(f"{path}: unsupported target entry {item!r}")
        return targets

    targets = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            targets.append(parse_page_target(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return targets


def filter_to_page_targets(
    pages: list[dict],
    targets: list[PageTarget],
) -> tuple[list[dict], list[PageTarget]]:
    """Keep only explicit (sample_id, page_index) pairs, in target order."""
    lookup = {(p["sample_id"], p["page_index"]): p for p in pages}
    selected: list[dict] = []
    missing: list[PageTarget] = []
    for sample_id, page_index in targets:
        page = lookup.get((sample_id, page_index))
        if page is None:
            missing.append((sample_id, page_index))
        else:
            selected.append(page)
    return selected, missing


def select_one_page_per_book(
    pages: list[dict],
    *,
    seed: int,
    strategy: PagePickStrategy = "random",
) -> list[dict]:
    """Keep a single page per book excerpt (sample_id)."""
    by_book: dict[str, list[dict]] = {}
    for page in pages:
        by_book.setdefault(page["sample_id"], []).append(page)

    rng = random.Random(seed)
    selected: list[dict] = []
    for sample_id in sorted(by_book):
        book_pages = sorted(by_book[sample_id], key=lambda p: p["page_index"])
        if strategy == "first":
            selected.append(book_pages[0])
        else:
            selected.append(rng.choice(book_pages))
    return selected


def output_stem(sample_id: str, page_index: int, pass_kind: Literal["eval", "prelayout"]) -> str:
    suffix = "vlm_eval" if pass_kind == "eval" else "vlm_prelayout"
    return f"{sample_id}__page_{page_index:04d}_{suffix}"


@dataclass(frozen=True)
class PageOutputPaths:
    result_json: Path
    log_dir: Path
    log_stem: str
    bbox_overlay_png: Path | None = None
    clean_page_png: Path | None = None
    pdf_copy: Path | None = None


def flat_page_output_paths(
    output_dir: Path,
    sample_id: str,
    page_index: int,
    pass_kind: Literal["eval", "prelayout"],
) -> PageOutputPaths:
    stem = output_stem(sample_id, page_index, pass_kind)
    return PageOutputPaths(
        result_json=output_dir / f"{stem}.json",
        log_dir=output_dir / "logs",
        log_stem=stem,
    )


def chapter_excerpt_page_output_paths(
    output_dir: Path,
    sample_id: str,
    page_index: int,
    *,
    pdf_path: Path,
    pass_kind: Literal["eval", "prelayout"] = "prelayout",
) -> PageOutputPaths:
    """Mirror input layout: one folder per excerpt with PDF, overlays/, and VLM JSON."""
    sample_dir = output_dir / sample_id
    overlays_dir = sample_dir / "overlays"
    return PageOutputPaths(
        result_json=sample_dir / f"page_{page_index:04d}_vlm_prelayout.json",
        log_dir=sample_dir / "logs",
        log_stem=f"page_{page_index:04d}",
        bbox_overlay_png=overlays_dir / f"page_{page_index:04d}_vlm_input.png",
        clean_page_png=overlays_dir / f"page_{page_index:04d}.png",
        pdf_copy=sample_dir / pdf_path.name,
    )


def ensure_chapter_excerpt_pdf(pdf_path: Path, pdf_copy: Path) -> None:
    if pdf_copy.is_file():
        return
    pdf_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf_path, pdf_copy)


def collect_done_page_pairs(root: Path) -> set[tuple[str, int]]:
    """Return (sample_id, page_index) pairs that already have a prelayout result JSON."""
    done: set[tuple[str, int]] = set()
    if not root.is_dir():
        return done
    flat_re = re.compile(r"^(.+)__page_(\d{4})_vlm_prelayout\.json$")
    chapter_re = re.compile(r"^page_(\d{4})_vlm_prelayout\.json$")
    for p in root.rglob("*_vlm_prelayout.json"):
        m_flat = flat_re.match(p.name)
        if m_flat:
            done.add((m_flat.group(1), int(m_flat.group(2))))
            continue
        m_ch = chapter_re.match(p.name)
        if m_ch and p.parent.name != "logs":
            done.add((p.parent.name, int(m_ch.group(1))))
    return done


def _provider_http_status(exc: BaseException) -> int | None:
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code)
    msg = str(exc).lower()
    m = re.search(r"http error (\d{3})", msg)
    if m:
        return int(m.group(1))
    return None


def _is_rate_limited_error(exc: BaseException) -> bool:
    return _provider_http_status(exc) == 429


def _is_retryable_provider_error(exc: BaseException) -> bool:
    if _is_rate_limited_error(exc):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (500, 502, 503, 504)
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, TimeoutError):
            return True
        if reason is not None and "timed out" in str(reason).lower():
            return True
    if isinstance(exc, TimeoutError):
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "service unavailable" in msg or "http error 503" in msg


def build_vertex_generate_content_endpoint(
    *,
    project: str,
    location: str = DEFAULT_VERTEX_LOCATION,
    model: str = DEFAULT_VERTEX_MODEL,
) -> str:
    """Vertex AI generateContent URL (ADC / service-account auth)."""
    loc = location.strip()
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    return (
        f"https://{host}/v1/projects/{project}/locations/{loc}/"
        f"publishers/google/models/{model}:generateContent"
    )


def _call_google_generate_content(
    *,
    endpoint: str,
    system_prompt: str,
    layout_payload: str,
    image_b64_png: str,
    thinking_level: str,
    api_key: str | None = None,
    adc_credentials: Any | None = None,
    timeout_s: int = 120,
    max_retries: int = 3,
    retry_base_sleep_s: float = 5.0,
) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
    def _parse_model_json(text: str) -> dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        start = cleaned.find("{")
        if start >= 0:
            try:
                obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
                return obj
            except json.JSONDecodeError:
                pass
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise ValueError(f"Could not parse JSON from model text: {text[:300]!r}")

    payload: dict[str, Any] = {
        "contents": [
            {"role": "user", "parts": [{"text": system_prompt}]},
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Regions for this page. Use id, bbox_norm, and text_start/text_end "
                            f"(when provided) together with the image:\n{layout_payload}"
                        )
                    },
                    {"inlineData": {"mimeType": "image/png", "data": image_b64_png}},
                ],
            },
        ],
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": str(thinking_level).upper()},
        },
    }
    if not api_key and adc_credentials is None:
        raise ValueError("api_key or adc_credentials is required")
    if api_key and adc_credentials is not None:
        raise ValueError("Pass only one of api_key or adc_credentials")

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def _request_headers() -> dict[str, str]:
        if adc_credentials is not None:
            import google.auth.transport.requests as google_requests

            adc_credentials.refresh(google_requests.Request())
            return {
                "Authorization": f"Bearer {adc_credentials.token}",
                "Content-Type": "application/json",
            }
        assert api_key is not None
        return {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    last_exc: BaseException | None = None
    attempts = max(1, int(max_retries))
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(
            endpoint,
            data=body,
            method="POST",
            headers=_request_headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # nosec - local dev tool
                raw = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts or not _is_retryable_provider_error(exc):
                raise
            sleep_s = retry_base_sleep_s * (2 ** (attempt - 1))
            print(f"  -> Transient error (attempt {attempt}/{attempts}): {exc!s}; retry in {sleep_s:.0f}s")
            time.sleep(sleep_s)
    else:
        assert last_exc is not None
        raise last_exc

    candidates = raw.get("candidates") or []
    if not candidates:
        raise ValueError(f"Google response has no candidates: {raw}")
    parts = (((candidates[0] or {}).get("content") or {}).get("parts") or [])
    text_part = next((p.get("text") for p in parts if isinstance(p, dict) and p.get("text")), None)
    if not text_part:
        raise ValueError(f"Google candidate has no text part: {raw}")
    vlm_output = _parse_model_json(text_part)
    usage_meta = raw.get("usageMetadata") or {}
    usage = {
        "prompt_tokens": int(usage_meta.get("promptTokenCount") or 0),
        "completion_tokens": int(usage_meta.get("candidatesTokenCount") or 0),
        "total_tokens": int(usage_meta.get("totalTokenCount") or 0),
        "completion_tokens_details": {
            "reasoning_tokens": int(usage_meta.get("thoughtsTokenCount") or 0),
        },
        "raw_usage_metadata": usage_meta,
    }
    reasoning: str | None = None
    return vlm_output, reasoning, usage


def process_page(
    page: dict,
    output_dir: Path,
    log_dir: Path,
    client: OpenAI,
    *,
    pass_kind: Literal["eval", "prelayout"],
    min_confidence: float,
    max_regions: int,
    dedupe_iou: float,
    dpi: int,
    output_paths: PageOutputPaths | None = None,
    provider: Literal["openrouter", "google_direct", "vertexai_adc"] = "openrouter",
    google_api_key: str | None = None,
    google_adc_credentials: Any | None = None,
    google_endpoint: str = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent",
    google_thinking_level: str = "high",
    google_max_retries: int = 3,
    provider_sleep_s: float = 0.0,
) -> PageRunResult:
    """Run VLM on one page. Returns skipped, success, or error."""
    sample_id = page["sample_id"]
    page_idx = page["page_index"]
    raw_json_path = page["raw_json_path"]
    pdf_path = page["pdf_path"]

    paths = output_paths or flat_page_output_paths(output_dir, sample_id, page_idx, pass_kind)
    out_file = paths.result_json
    log_dir = paths.log_dir
    log_stem = paths.log_stem
    if out_file.exists():
        return "skipped"

    out_file.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing: {sample_id}  page {page_idx}")

    if paths.pdf_copy is not None:
        ensure_chapter_excerpt_pdf(pdf_path, paths.pdf_copy)

    if not pdf_path.is_file():
        print(f"  -> ERROR: missing PDF {pdf_path}")
        return "error"

    raw_data = json.loads(raw_json_path.read_text(encoding="utf-8"))
    page_data = raw_data.get("pages", {}).get(str(page_idx))
    if not page_data:
        print(f"  -> ERROR: no page data for index {page_idx}")
        return "error"

    full_regions = page_data.get("regions", [])
    if not full_regions:
        print(f"  -> ERROR: no regions on page {page_idx}")
        return "error"

    pdf_width = float(page_data.get("pdf_width", 1.0))
    pdf_height = float(page_data.get("pdf_height", 1.0))

    kept_regions, auto_stripped_ids = select_overlay_regions(
        full_regions,
        min_confidence=min_confidence,
        max_regions=max_regions,
        iou_threshold=dedupe_iou,
    )
    if not kept_regions:
        print("  -> ERROR: no regions after dedupe")
        return "error"

    if auto_stripped_ids:
        print(f"  -> Auto-stripped {len(auto_stripped_ids)} region(s): {auto_stripped_ids}")

    doc = fitz.open(str(pdf_path))
    try:
        fitz_page = doc[page_idx]
        regions_sent = [
            build_region_payload(fitz_page, region, pdf_width=pdf_width, pdf_height=pdf_height)
            for region in kept_regions
        ]
    finally:
        doc.close()

    png_bytes = render_page_bbox_overlay_png(
        pdf_path,
        page_idx,
        kept_regions,
        pdf_width=pdf_width,
        pdf_height=pdf_height,
        dpi=dpi,
    )
    if paths.bbox_overlay_png is not None:
        paths.bbox_overlay_png.parent.mkdir(parents=True, exist_ok=True)
        paths.bbox_overlay_png.write_bytes(png_bytes)
    if paths.clean_page_png is not None and not paths.clean_page_png.exists():
        render_page_clean_png(pdf_path, page_idx, paths.clean_page_png, dpi=dpi)
    base64_image = base64.b64encode(png_bytes).decode("utf-8")
    layout_payload = json.dumps(regions_sent, ensure_ascii=False)

    user_content = [
        {
            "type": "text",
            "text": (
                "Regions for this page. Use id, bbox_norm, and text_start/text_end "
                f"(when provided) together with the image:\n{layout_payload}"
            ),
        },
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}},
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    request_log = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pass_version": PASS_VERSION,
        "pass_kind": pass_kind,
        "sample_id": sample_id,
        "page_index": page_idx,
        "model": MODEL,
        "pdf_path": str(pdf_path),
        "system_prompt": SYSTEM_PROMPT,
        "regions_sent": regions_sent,
        "kept_regions": kept_regions,
        "full_regions": full_regions,
        "auto_stripped_ids": auto_stripped_ids,
        "dedupe_config": {
            "min_confidence": min_confidence,
            "max_regions": max_regions,
            "iou_threshold": dedupe_iou,
        },
        "render_dpi": dpi,
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    dump_json_file(log_dir / f"{log_stem}_request.json", request_log)

    title = "Textbook Layout Annotator Eval" if pass_kind == "eval" else "Textbook VLM Pre-annotation"
    try:
        if provider_sleep_s > 0:
            time.sleep(float(provider_sleep_s))

        if provider in ("google_direct", "vertexai_adc"):
            if provider == "google_direct":
                if not google_api_key:
                    raise ValueError("google_api_key is required for provider=google_direct")
                call_api_key = google_api_key
                call_adc_credentials = None
            else:
                if google_adc_credentials is None:
                    raise ValueError("google_adc_credentials is required for provider=vertexai_adc")
                call_api_key = None
                call_adc_credentials = google_adc_credentials
            vlm_output, reasoning, usage = _call_google_generate_content(
                endpoint=google_endpoint,
                api_key=call_api_key,
                adc_credentials=call_adc_credentials,
                system_prompt=SYSTEM_PROMPT,
                layout_payload=layout_payload,
                image_b64_png=base64_image,
                thinking_level=google_thinking_level,
                max_retries=google_max_retries,
            )
        else:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.0,
                response_format={"type": "json_schema", "json_schema": SCHEMA},
                extra_headers={
                    "HTTP-Referer": "https://github.com/textbook-layout-dataset",
                    "X-Title": title,
                },
                extra_body={"reasoning": {"effort": "high"}},
            )
            vlm_output, reasoning, usage = parse_chat_completion_vlm(response)
        content = json.dumps(vlm_output, ensure_ascii=False)

        out_data = {
            "pass_version": PASS_VERSION,
            "pass_kind": pass_kind,
            "sample_id": sample_id,
            "page_index": page_idx,
            "pdf_path": str(pdf_path),
            "regions_sent": regions_sent,
            "kept_regions": kept_regions,
            "full_regions": full_regions,
            "auto_stripped_ids": auto_stripped_ids,
            "dedupe_config": {
                "min_confidence": min_confidence,
                "max_regions": max_regions,
                "iou_threshold": dedupe_iou,
            },
            "vlm_output": vlm_output,
        }
        dump_json_file(out_file, out_data)

        response_log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sample_id": sample_id,
            "page_index": page_idx,
            "model": MODEL,
            "raw_content": content,
            "vlm_output": vlm_output,
            "reasoning": reasoning,
            "usage": usage,
        }
        dump_json_file(log_dir / f"{log_stem}_response.json", response_log)

        saved = [out_file.name]
        if paths.bbox_overlay_png is not None:
            saved.append(f"overlays/{paths.bbox_overlay_png.name}")
        print(f"  -> Saved: {', '.join(saved)}")
        return "success"

    except Exception as exc:
        is_rate_limited = _is_rate_limited_error(exc)
        err_log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sample_id": sample_id,
            "page_index": page_idx,
            "error": str(exc),
            "error_kind": "rate_limited" if is_rate_limited else "error",
            "http_status": _provider_http_status(exc),
            "traceback": traceback.format_exc(),
        }
        dump_json_file(log_dir / f"{log_stem}_error.json", err_log)
        if is_rate_limited:
            print(f"  -> RATE LIMITED (429): {exc}")
            return "rate_limited"
        print(f"  -> ERROR: {exc}")
        return "error"


__all__ = [
    "DEFAULT_OVERLAY_IOU_THRESHOLD",
    "DEFAULT_OVERLAY_MAX_REGIONS",
    "DEFAULT_OVERLAY_MIN_CONFIDENCE",
    "DEFAULT_VERTEX_LOCATION",
    "DEFAULT_VERTEX_MODEL",
    "DEFAULT_VLM_DPI",
    "MODEL",
    "build_vertex_generate_content_endpoint",
    "PASS_VERSION",
    "PagePickStrategy",
    "PageOutputPaths",
    "PageRunResult",
    "PageTarget",
    "chapter_excerpt_page_output_paths",
    "collect_done_page_pairs",
    "discover_pages",
    "ensure_chapter_excerpt_pdf",
    "flat_page_output_paths",
    "filter_exclude_gt",
    "filter_to_gt",
    "filter_to_page_targets",
    "get_openrouter_client",
    "load_layouts_index",
    "load_page_targets_from_file",
    "parse_page_target",
    "process_page",
    "select_one_page_per_book",
]
