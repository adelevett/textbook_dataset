#!/usr/bin/env python3
"""Export PP-DocLayoutV3 artifacts with optional excerpt sampling.

This script reproduces the PP-DocLayoutV3-only path used by the full
export_sample_v3_xregime_artifacts pipeline:
- page selection (manual or sampled excerpts)
- PP-DocLayoutV3 inference
- optional per-class layout NMS (enabled by default)
- raw V3 JSON and index output for downstream tooling

Use --source-existing-pdf when the manifest already points at excerpted PDFs.
In that mode, omitting --pages defaults to all pages.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import fitz
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ppdoclayout_v3_client import (
    DEFAULT_SCORE_THRESHOLD,
    call_ppdoclayout_v3,
    summarize_v3_labels,
    v3_result_to_dict,
    draw_v3_overlay,
)


DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "ppdoclayoutv3"
    / "chapter_excerpts"
    / "chapter_excerpts.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "v3_raw"
DEFAULT_DPI = 144
DEFAULT_DEVICE = "auto"
DEFAULT_PAGES = "sample_8_12_middle66"
DEFAULT_MIN_EXCERPT_PAGES = 8
DEFAULT_MAX_EXCERPT_PAGES = 12
DEFAULT_MIDDLE_FRACTION = 2.0 / 3.0
DEFAULT_SEED = 12345

CSV_COLUMNS = [
    "sample_id",
    "role",
    "path",
    "expected_pages",
    "observed_pages",
    "selected_pages",
    "selected_page_count",
    "page_selection_mode",
    "page_selection_reason",
    "middle_band_start_page",
    "middle_band_end_page",
    "middle_band_page_count",
    "excerpt_start_page",
    "excerpt_end_page",
    "excerpt_page_count",
    "layout_nms_applied",
    "raw_v3_label_count",
    "raw_v3_label_counts",
    "raw_v3_json_path",
    "status",
    "error_type",
    "error_message",
]


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and "rows" in data:
        data = data["rows"]
    if not isinstance(data, list):
        raise ValueError(f"Manifest must be a JSON array or object with rows: {path}")
    return [dict(row) for row in data]


def _apply_sample_limit(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None:
        return rows
    return rows[: max(0, int(limit))]


def _resolve_export_device(device: str, *, require_cuda: bool) -> str:
    requested = device.strip().lower()
    resolved = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if require_cuda and not resolved.startswith("cuda"):
        raise RuntimeError(
            f"CUDA is required but the selected device resolved to {resolved!r}. "
            "Use --device cuda or run in an environment with CUDA available."
        )
    return resolved


def _resolve_pdf_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _entry_pdf_path(entry: dict[str, Any], *, source_existing_pdf: bool) -> str:
    """Resolve PDF path across original excerpt and rescored manifest shapes."""
    if source_existing_pdf:
        candidates = (
            "path",
            "rescored_pdf_path",
            "excerpt_pdf_path",
            "output_pdf_path",
        )
    else:
        candidates = (
            "path",
            "source_pdf_path",
            "excerpt_pdf_path",
            "output_pdf_path",
        )
    for key in candidates:
        value = entry.get(key)
        if value:
            return str(value)
    raise KeyError("path")


def _page_count(pdf_path: Path) -> int:
    doc = fitz.open(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def _parse_pages_arg(pages: str, page_count: int) -> list[int]:
    raw = pages.strip().lower()
    if raw in {"", "all", "*"}:
        return list(range(page_count))

    selected: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                start, end = end, start
            for idx in range(start, end + 1):
                if 0 <= idx < page_count:
                    selected.add(idx)
        else:
            idx = int(token)
            if 0 <= idx < page_count:
                selected.add(idx)

    return sorted(selected)


def _middle_band(page_count: int, middle_fraction: float) -> tuple[int, int] | None:
    if page_count <= 0:
        return None
    half_trim = (1.0 - middle_fraction) * page_count / 2.0
    start_page = int(math.floor(half_trim))
    end_page = int(math.ceil(page_count - half_trim)) - 1
    if end_page < start_page:
        return None
    return start_page, end_page


def _sample_rng(seed: int, sample_id: str) -> random.Random:
    digest = hashlib.sha1(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _select_sample_pages(
    *,
    sample_id: str,
    observed_pages: int,
    seed: int,
    min_excerpt_pages: int,
    max_excerpt_pages: int,
    middle_fraction: float,
) -> tuple[list[int], dict[str, Any]]:
    if observed_pages <= max_excerpt_pages:
        return list(range(observed_pages)), {
            "page_selection_mode": "full_source",
            "page_selection_reason": "source_page_count_at_or_below_cap",
            "selected_page_count": observed_pages,
            "middle_band_start_page": None,
            "middle_band_end_page": None,
            "middle_band_page_count": None,
            "excerpt_start_page": 0 if observed_pages else None,
            "excerpt_end_page": max(0, observed_pages - 1) if observed_pages else None,
            "excerpt_page_count": observed_pages,
        }

    band = _middle_band(observed_pages, middle_fraction)
    if band is None:
        return list(range(observed_pages)), {
            "page_selection_mode": "full_source",
            "page_selection_reason": "cannot_compute_middle_band",
            "selected_page_count": observed_pages,
            "middle_band_start_page": None,
            "middle_band_end_page": None,
            "middle_band_page_count": None,
            "excerpt_start_page": 0 if observed_pages else None,
            "excerpt_end_page": max(0, observed_pages - 1) if observed_pages else None,
            "excerpt_page_count": observed_pages,
        }

    band_start, band_end = band
    band_len = band_end - band_start + 1
    if band_len < min_excerpt_pages:
        return list(range(observed_pages)), {
            "page_selection_mode": "full_source",
            "page_selection_reason": "middle_band_too_short_for_min_excerpt",
            "selected_page_count": observed_pages,
            "middle_band_start_page": band_start,
            "middle_band_end_page": band_end,
            "middle_band_page_count": band_len,
            "excerpt_start_page": 0 if observed_pages else None,
            "excerpt_end_page": max(0, observed_pages - 1) if observed_pages else None,
            "excerpt_page_count": observed_pages,
        }

    rng = _sample_rng(seed, sample_id)
    excerpt_len = rng.randint(min_excerpt_pages, min(max_excerpt_pages, band_len))
    start_page = rng.randint(band_start, band_end - excerpt_len + 1)
    end_page = start_page + excerpt_len - 1
    selected_pages = list(range(start_page, end_page + 1))
    return selected_pages, {
        "page_selection_mode": "middle_66pct_excerpt",
        "page_selection_reason": "source_page_count_above_cap",
        "selected_page_count": len(selected_pages),
        "middle_band_start_page": band_start,
        "middle_band_end_page": band_end,
        "middle_band_page_count": band_len,
        "excerpt_start_page": start_page,
        "excerpt_end_page": end_page,
        "excerpt_page_count": excerpt_len,
    }


def _effective_pages_mode(
    explicit_pages: str | None,
    *,
    source_existing_pdf: bool,
) -> tuple[str, str]:
    if explicit_pages is not None:
        return explicit_pages, "all_pages_argument"
    if source_existing_pdf:
        return "all", "source_existing_pdf_default_all_pages"
    return DEFAULT_PAGES, "default_excerpt_sampling"


def _select_pages(
    *,
    sample_id: str,
    observed_pages: int,
    pages_mode: str,
    seed: int,
    all_pages_reason: str,
) -> tuple[list[int], dict[str, Any]]:
    normalized = pages_mode.strip().lower()
    if normalized in {"", "all", "*"}:
        selected_pages = list(range(observed_pages))
        return selected_pages, {
            "page_selection_mode": "full_source",
            "page_selection_reason": all_pages_reason,
            "selected_page_count": len(selected_pages),
            "middle_band_start_page": None,
            "middle_band_end_page": None,
            "middle_band_page_count": None,
            "excerpt_start_page": 0 if selected_pages else None,
            "excerpt_end_page": selected_pages[-1] if selected_pages else None,
            "excerpt_page_count": len(selected_pages),
        }

    if normalized in {"sample", "sample_8_12", "sample_8_12_middle66"}:
        return _select_sample_pages(
            sample_id=sample_id,
            observed_pages=observed_pages,
            seed=seed,
            min_excerpt_pages=DEFAULT_MIN_EXCERPT_PAGES,
            max_excerpt_pages=DEFAULT_MAX_EXCERPT_PAGES,
            middle_fraction=DEFAULT_MIDDLE_FRACTION,
        )

    selected_pages = _parse_pages_arg(pages_mode, observed_pages)
    return selected_pages, {
        "page_selection_mode": "manual",
        "page_selection_reason": "explicit_pages_argument",
        "selected_page_count": len(selected_pages),
        "middle_band_start_page": None,
        "middle_band_end_page": None,
        "middle_band_page_count": None,
        "excerpt_start_page": selected_pages[0] if selected_pages else None,
        "excerpt_end_page": selected_pages[-1] if selected_pages else None,
        "excerpt_page_count": len(selected_pages),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)


def _csv_cell(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_cell(row.get(column)) for column in CSV_COLUMNS})


def _expected_pages_or_observed(entry: dict[str, Any], observed_pages: int) -> int:
    raw_expected = entry.get("expected_pages")
    if raw_expected in {None, ""}:
        return observed_pages
    expected_pages = int(raw_expected)
    if expected_pages != observed_pages:
        raise ValueError(
            f"page-count mismatch for {entry.get('sample_id', '<unknown>')}: "
            f"expected {expected_pages}, observed {observed_pages}"
        )
    return expected_pages


def _process_sample(
    entry: dict[str, Any],
    *,
    output_dir: Path,
    pages_mode: str,
    seed: int,
    device: str,
    dpi: int,
    apply_layout_nms: bool,
    score_threshold: float,
    batch_size: int,
    all_pages_reason: str,
    source_existing_pdf: bool,
    overlays: bool = False,
) -> dict[str, Any]:
    sample_id = str(entry["sample_id"])
    role = str(entry.get("role", ""))
    pdf_path = _resolve_pdf_path(_entry_pdf_path(entry, source_existing_pdf=source_existing_pdf))
    if not pdf_path.exists():
        raise FileNotFoundError(f"missing sample PDF: {pdf_path}")

    observed_pages = _page_count(pdf_path)
    expected_pages = _expected_pages_or_observed(entry, observed_pages)
    selected_pages, page_selection_info = _select_pages(
        sample_id=sample_id,
        observed_pages=observed_pages,
        pages_mode=pages_mode,
        seed=seed,
        all_pages_reason=all_pages_reason,
    )
    if not selected_pages:
        raise ValueError(f"no pages selected for {sample_id}")

    v3_result = call_ppdoclayout_v3(
        pdf_path,
        pages=selected_pages,
        device=device,
        dpi=dpi,
        score_threshold=score_threshold,
        batch_size=batch_size,
        apply_layout_nms=apply_layout_nms,
    )

    sample_dir = output_dir / sample_id
    raw_v3_json_path = sample_dir / f"{sample_id}_v3_raw.json"
    _write_json(raw_v3_json_path, v3_result_to_dict(v3_result))

    overlay_paths: list[dict[str, Any]] = []
    if overlays:
        overlays_dir = sample_dir / "overlays"
        overlays_dir.mkdir(parents=True, exist_ok=True)
        for page_idx in selected_pages:
            page_result = v3_result.pages.get(page_idx)
            if page_result is None:
                continue
            overlay_path = overlays_dir / f"page_{page_idx:04d}.png"
            draw_v3_overlay(
                pdf_path,
                page_result,
                overlay_path,
                dpi=dpi,
                min_confidence=score_threshold,
                include_text=True,
            )
            overlay_paths.append({
                "page_index": page_idx,
                "path": str(overlay_path),
            })

    raw_v3_label_counts = summarize_v3_labels(v3_result)
    raw_v3_label_count = int(sum(raw_v3_label_counts.values()))

    return {
        "sample_id": sample_id,
        "role": role,
        "path": str(pdf_path),
        "expected_pages": expected_pages,
        "observed_pages": observed_pages,
        "selected_pages": selected_pages,
        "selected_page_count": len(selected_pages),
        "page_selection_mode": page_selection_info.get("page_selection_mode"),
        "page_selection_reason": page_selection_info.get("page_selection_reason"),
        "middle_band_start_page": page_selection_info.get("middle_band_start_page"),
        "middle_band_end_page": page_selection_info.get("middle_band_end_page"),
        "middle_band_page_count": page_selection_info.get("middle_band_page_count"),
        "excerpt_start_page": page_selection_info.get("excerpt_start_page"),
        "excerpt_end_page": page_selection_info.get("excerpt_end_page"),
        "excerpt_page_count": page_selection_info.get("excerpt_page_count"),
        "layout_nms_applied": bool(apply_layout_nms),
        "raw_v3_label_count": raw_v3_label_count,
        "raw_v3_label_counts": dict(raw_v3_label_counts),
        "raw_v3_json_path": str(raw_v3_json_path),
        "status": "ok",
        "error_type": None,
        "overlay_paths": overlay_paths,
        "error_message": None,
    }


def _error_row(entry: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "sample_id": str(entry.get("sample_id", "")),
        "role": str(entry.get("role", "")),
        "path": str(
            entry.get("path")
            or entry.get("rescored_pdf_path")
            or entry.get("excerpt_pdf_path")
            or entry.get("output_pdf_path")
            or entry.get("source_pdf_path")
            or ""
        ),
        "expected_pages": entry.get("expected_pages"),
        "observed_pages": None,
        "selected_pages": [],
        "selected_page_count": 0,
        "page_selection_mode": None,
        "page_selection_reason": None,
        "middle_band_start_page": None,
        "middle_band_end_page": None,
        "middle_band_page_count": None,
        "excerpt_start_page": None,
        "excerpt_end_page": None,
        "excerpt_page_count": None,
        "layout_nms_applied": None,
        "raw_v3_label_count": None,
        "raw_v3_label_counts": None,
        "raw_v3_json_path": None,
        "status": "error",
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }


def _build_runtime_record(
    *,
    manifest_path: Path,
    output_dir: Path,
    rows: list[dict[str, Any]],
    pages_mode: str,
    source_existing_pdf: bool,
    seed: int,
    device: str,
    requested_device: str,
    resolved_device: str,
    dpi: int,
    apply_layout_nms: bool,
    score_threshold: float,
    batch_size: int,
) -> dict[str, Any]:
    success_rows = [row for row in rows if row.get("status") == "ok"]
    selected_page_counts = [int(row["selected_page_count"]) for row in success_rows]
    label_counts = [int(row["raw_v3_label_count"]) for row in success_rows]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "cwd": str(Path.cwd()),
        "manifest_path": str(manifest_path),
        "output_dir": str(output_dir),
        "pages_mode": pages_mode,
        "source_existing_pdf": source_existing_pdf,
        "seed": seed,
        "device": device,
        "requested_device": requested_device,
        "resolved_device": resolved_device,
        "dpi": dpi,
        "apply_layout_nms": apply_layout_nms,
        "score_threshold": score_threshold,
        "batch_size": batch_size,
        "sample_count": len(rows),
        "successful_sample_count": len(success_rows),
        "failed_sample_count": len(rows) - len(success_rows),
        "median_selected_page_count": median(selected_page_counts) if selected_page_counts else None,
        "median_raw_v3_label_count": median(label_counts) if label_counts else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export PP-DocLayoutV3 raw artifacts from chapter manifests."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to chapter manifest JSON (array or object with rows).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for per-sample raw V3 JSON and index files.",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help=(
            "Page selection mode: all, sample_8_12_middle66, 0, 0,5, 0-3. "
            "If omitted and --source-existing-pdf is set, defaults to all."
        ),
    )
    parser.add_argument(
        "--source-existing-pdf",
        action="store_true",
        default=False,
        help="Treat manifest paths as already excerpted PDFs; omitted --pages defaults to all.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--score-threshold", type=float, default=DEFAULT_SCORE_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--max-pdfs",
        "--limit",
        dest="limit",
        type=int,
        default=None,
        help="Process at most N PDFs for a smoke run or partial export.",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        default=False,
        help="Fail fast unless the selected device resolves to CUDA.",
    )
    parser.add_argument(
        "--no-layout-nms",
        action="store_true",
        default=False,
        help="Disable official per-class layout NMS and export raw detector boxes.",
    )
    parser.add_argument(
        "--overlays",
        action="store_true",
        default=False,
        help="Render per-page overlay images with bounding boxes for visual review.",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_manifest(manifest_path)
    rows = _apply_sample_limit(rows, args.limit)

    pages_mode, all_pages_reason = _effective_pages_mode(
        args.pages,
        source_existing_pdf=bool(args.source_existing_pdf),
    )
    apply_layout_nms = not bool(args.no_layout_nms)
    resolved_device = _resolve_export_device(str(args.device), require_cuda=bool(args.require_cuda))

    summaries: list[dict[str, Any]] = []
    print(f"Manifest: {manifest_path}")
    print(f"Output dir: {output_dir}")
    print(f"Samples: {len(rows)}")
    print(f"Pages mode: {pages_mode}")
    print(f"Source existing PDF: {bool(args.source_existing_pdf)}")
    print(f"Layout NMS applied: {apply_layout_nms}")
    print(f"Score threshold: {float(args.score_threshold)}")
    print(f"Requested device: {args.device}")
    print(f"Resolved device: {resolved_device}")

    for entry in rows:
        sample_id = str(entry.get("sample_id", "<unknown>"))
        print(f"Processing {sample_id}...")
        try:
            row = _process_sample(
                entry,
                output_dir=output_dir,
                pages_mode=pages_mode,
                seed=int(args.seed),
                device=resolved_device,
                dpi=max(36, int(args.dpi)),
                apply_layout_nms=apply_layout_nms,
                score_threshold=float(args.score_threshold),
                batch_size=max(1, int(args.batch_size)),
                all_pages_reason=all_pages_reason,
                source_existing_pdf=bool(args.source_existing_pdf),
                overlays=bool(args.overlays),
            )
        except Exception as exc:
            row = _error_row(entry, exc)
            print(f"  ERROR {row['error_type']}: {row['error_message']}")
        else:
            print(
                f"  pages={row['selected_page_count']} "
                f"regions={row['raw_v3_label_count']}"
            )
        summaries.append(row)

    index_json_path = output_dir / "index.json"
    index_csv_path = output_dir / "index.csv"
    runtime_path = output_dir / "runtime.json"

    _write_json(index_json_path, summaries)
    _write_csv(index_csv_path, summaries)
    _write_json(
        runtime_path,
        _build_runtime_record(
            manifest_path=manifest_path,
            output_dir=output_dir,
            rows=summaries,
            pages_mode=pages_mode,
            source_existing_pdf=bool(args.source_existing_pdf),
            seed=int(args.seed),
            device=resolved_device,
            requested_device=str(args.device),
            resolved_device=resolved_device,
            dpi=max(36, int(args.dpi)),
            apply_layout_nms=apply_layout_nms,
            score_threshold=float(args.score_threshold),
            batch_size=max(1, int(args.batch_size)),
        ),
    )

    print(f"Wrote {index_json_path}")
    print(f"Wrote {index_csv_path}")
    print(f"Wrote {runtime_path}")

    if any(row.get("status") != "ok" for row in summaries):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
