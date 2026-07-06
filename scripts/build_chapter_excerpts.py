#!/usr/bin/env python3
"""Build randomized chapter excerpts from the extended chapter candidate set.

Selection policy
----------------
- Sample unique folders without replacement.
- For each selected folder, choose one chapter candidate PDF at random.
- Extract a page window of 8-12 pages from the middle 66% of that chapter.
- Skip chapters that are too short to satisfy the 8-page minimum inside the
  middle band.

Output
------
- One PDF excerpt per selected folder.
- A JSON manifest and CSV index in data/ppdoclayoutv3/chapter_excerpts/.

The output key is based on the folder path and chapter file name, with a short
hash suffix to keep paths stable and collision-resistant.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import random
import re
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import fitz


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


DEFAULT_SOURCE_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "ppdoclayoutv3"
    / "chapter_candidates_no_code"
    / "chapter_candidates_no_code.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "ppdoclayoutv3" / "chapter_excerpts"
DEFAULT_PDF_DIR = DEFAULT_OUTPUT_DIR / "pdfs"
DEFAULT_JSON = DEFAULT_OUTPUT_DIR / "chapter_excerpts.json"
DEFAULT_CSV = DEFAULT_OUTPUT_DIR / "chapter_excerpts.csv"
DEFAULT_RUNTIME_JSON = DEFAULT_OUTPUT_DIR / "runtime.json"

DEFAULT_SAMPLE_COUNT = 250
DEFAULT_MIN_EXCERPT_PAGES = 8
DEFAULT_MAX_EXCERPT_PAGES = 12
DEFAULT_MIDDLE_FRACTION = 2.0 / 3.0
DEFAULT_SEED = 12345


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _slugify(value: str, *, max_len: int = 64) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", value.replace("\\", "/"))
    text = re.sub(r"_+", "_", text).strip("._-")
    if len(text) > max_len:
        text = text[:max_len].rstrip("._-")
    return text or "pdf"


def _resolve_pdf_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _group_key(row: dict[str, Any], grouping: str) -> str:
    rel = Path(str(row.get("relative_path", row.get("parent_dir", ""))))
    if grouping == "book_dir":
        parts = rel.parts
        if len(parts) >= 2:
            return str(Path(*parts[:2]))
        return str(rel.parent)
    parent_dir = str(row.get("parent_dir", "")).strip()
    if parent_dir:
        return parent_dir
    return str(rel.parent if rel.suffix else rel)


def _folder_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    parent_dirs = set()
    book_dirs = set()
    for row in rows:
        rel = Path(str(row.get("relative_path", row.get("parent_dir", ""))))
        parent_dirs.add(str(rel.parent))
        parts = rel.parts
        if len(parts) >= 2:
            book_dirs.add(str(Path(*parts[:2])))
    return {
        "unique_parent_dirs": len(parent_dirs),
        "unique_book_dirs": len(book_dirs),
    }


def _middle_band(page_count: int, middle_fraction: float) -> tuple[int, int] | None:
    if page_count <= 0:
        return None
    half_trim = (1.0 - middle_fraction) * page_count / 2.0
    start_page = int(math.floor(half_trim)) + 1
    end_page = int(math.ceil(page_count - half_trim))
    if end_page < start_page:
        return None
    return (start_page, end_page)


def _page_count(pdf_path: Path) -> int:
    doc = fitz.open(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def _extract_excerpt(
    source_pdf: Path,
    output_pdf: Path,
    start_page: int,
    end_page: int,
) -> None:
    doc = fitz.open(str(source_pdf))
    try:
        doc.select(list(range(start_page - 1, end_page)))
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_pdf), garbage=4, deflate=True)
    finally:
        doc.close()


def _sample_key(folder_key: str, chapter_file_name: str, source_path: str) -> str:
    folder_slug = _slugify(folder_key, max_len=72)
    chapter_slug = _slugify(Path(chapter_file_name).stem, max_len=72)
    digest = hashlib.sha1(source_path.encode("utf-8")).hexdigest()[:10]
    return f"{folder_slug}__{chapter_slug}__{digest}"


def _write_manifest(
    output_dir: Path,
    rows: list[dict[str, Any]],
    runtime: dict[str, Any],
) -> tuple[Path, Path, Path]:
    json_path = output_dir / "chapter_excerpts.json"
    csv_path = output_dir / "chapter_excerpts.csv"
    runtime_path = output_dir / "runtime.json"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "runtime": runtime,
                "rows": rows,
            },
            handle,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    fieldnames = [
        # canonical export-schema fields (consumed by export_sample_v3_xregime_artifacts.py)
        "sample_id",
        "path",
        "expected_pages",
        # builder-specific fields
        "sample_key",
        "folder_key",
        "relative_path",
        "source_path",
        "file_name",
        "chapter_match_type",
        "source_page_count",
        "middle_band_start_page",
        "middle_band_end_page",
        "middle_band_page_count",
        "excerpt_start_page",
        "excerpt_end_page",
        "excerpt_page_count",
        "output_pdf_path",
        "status",
        "error_type",
        "error_message",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with runtime_path.open("w", encoding="utf-8") as handle:
        json.dump(runtime, handle, indent=2, ensure_ascii=False, default=str)

    return json_path, csv_path, runtime_path


def _build_runtime(
    *,
    source_manifest: Path,
    output_dir: Path,
    rows: list[dict[str, Any]],
    source_row_count: int,
    eligible_folder_count: int,
    selected_folder_count: int,
    failed_count: int,
    skipped_short_count: int,
    seed: int,
    grouping: str,
    min_excerpt_pages: int,
    max_excerpt_pages: int,
    middle_fraction: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    success_rows = [row for row in rows if row["status"] == "ok"]
    excerpt_pages = [
        int(row["excerpt_page_count"])
        for row in success_rows
        if row.get("excerpt_page_count") is not None
    ]
    source_pages = [
        int(row["source_page_count"])
        for row in success_rows
        if row.get("source_page_count") is not None
    ]

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "cwd": str(Path.cwd()),
        "source_manifest": str(source_manifest),
        "output_dir": str(output_dir),
        "seed": seed,
        "grouping": grouping,
        "min_excerpt_pages": min_excerpt_pages,
        "max_excerpt_pages": max_excerpt_pages,
        "middle_fraction": middle_fraction,
        "source_row_count": source_row_count,
        "eligible_folder_count": eligible_folder_count,
        "selected_folder_count": selected_folder_count,
        "selected_excerpt_count": len(success_rows),
        "failed_count": failed_count,
        "skipped_short_count": skipped_short_count,
        "elapsed_seconds": round(elapsed_seconds, 6),
        "excerpt_page_count_median": median(excerpt_pages) if excerpt_pages else None,
        "source_page_count_median": median(source_pages) if source_pages else None,
        "folder_counts": _folder_counts([row for row in rows if row.get("status") == "ok"]),
        "dependencies": {
            "fitz": _package_version("PyMuPDF"),
        },
    }


def _select_excerpt_for_row(
    row: dict[str, Any],
    *,
    rng: random.Random,
    min_excerpt_pages: int,
    max_excerpt_pages: int,
    middle_fraction: float,
    output_pdf: Path,
) -> dict[str, Any]:
    pdf_path = _resolve_pdf_path(str(row["path"]))
    page_count = _page_count(pdf_path)
    band = _middle_band(page_count, middle_fraction)
    if band is None:
        raise ValueError(f"cannot compute middle band for page_count={page_count}")
    band_start, band_end = band
    band_len = band_end - band_start + 1
    if band_len < min_excerpt_pages:
        raise ValueError(
            f"middle band too short for excerpt: page_count={page_count}, band_len={band_len}"
        )

    max_len = min(max_excerpt_pages, band_len)
    excerpt_len = rng.randint(min_excerpt_pages, max_len)
    start_page = rng.randint(band_start, band_end - excerpt_len + 1)
    end_page = start_page + excerpt_len - 1
    _extract_excerpt(pdf_path, output_pdf, start_page, end_page)

    folder_key = str(row["folder_key"])
    sample_key = _sample_key(folder_key, row["file_name"], str(pdf_path))
    return {
        # --- canonical export-schema fields ---
        "sample_id": sample_key,
        "path": str(output_pdf),        # excerpt PDF (not the full source)
        "expected_pages": excerpt_len,
        # --- builder-specific fields (preserved for CSV / runtime) ---
        "sample_key": sample_key,
        "folder_key": folder_key,
        "relative_path": row.get("relative_path", row.get("parent_dir", "")),
        "source_path": str(pdf_path),
        "file_name": row["file_name"],
        "chapter_match_type": row.get("chapter_match_type"),
        "source_page_count": page_count,
        "middle_band_start_page": band_start,
        "middle_band_end_page": band_end,
        "middle_band_page_count": band_len,
        "excerpt_start_page": start_page,
        "excerpt_end_page": end_page,
        "excerpt_page_count": excerpt_len,
        "output_pdf_path": str(output_pdf),
        "status": "ok",
        "error_type": None,
        "error_message": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build randomized chapter excerpts from a candidate manifest."
    )
    parser.add_argument("--source-manifest", default=str(DEFAULT_SOURCE_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--sample-count", type=int, default=DEFAULT_SAMPLE_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-pages", type=int, default=DEFAULT_MIN_EXCERPT_PAGES)
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_EXCERPT_PAGES)
    parser.add_argument(
        "--middle-fraction",
        type=float,
        default=DEFAULT_MIDDLE_FRACTION,
        help="Fraction of the chapter to treat as the centered middle band.",
    )
    parser.add_argument(
        "--group-by",
        choices=("parent_dir", "book_dir"),
        default="parent_dir",
        help="Folder grouping key used for random selection.",
    )
    parser.add_argument(
        "--target-per-stratum",
        type=int,
        default=4,
        help="Number of excerpts to select per subject stratum.",
    )
    args = parser.parse_args()

    if args.min_pages <= 0 or args.max_pages <= 0:
        raise ValueError("min-pages and max-pages must be positive")
    if args.min_pages > args.max_pages:
        raise ValueError("min-pages cannot exceed max-pages")
    if not (0.0 < args.middle_fraction <= 1.0):
        raise ValueError("middle-fraction must be in the range (0, 1]")
    if args.sample_count <= 0:
        raise ValueError("sample-count must be positive")

    source_manifest = Path(args.source_manifest).resolve()
    if not source_manifest.exists():
        raise FileNotFoundError(f"source manifest does not exist: {source_manifest}")

    output_dir = Path(args.output_dir).resolve()
    output_pdf_dir = DEFAULT_PDF_DIR if output_dir == DEFAULT_OUTPUT_DIR.resolve() else output_dir / "pdfs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_pdf_dir.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    rng = random.Random(args.seed)

    source_rows = _load_manifest(source_manifest)
    
    # Stratify by subject
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        rel_path = str(row.get("relative_path", row.get("parent_dir", "")))
        folder_key = _group_key(row, args.group_by)
        row = dict(row)
        row["folder_key"] = folder_key
        subject = str(row.get("subject", "other"))
        by_subject[subject].append(row)

    selected_rows_to_process = []
    for subject, rows_in_subject in by_subject.items():
        rng.shuffle(rows_in_subject)
        selected_rows_to_process.extend(rows_in_subject[:args.target_per_stratum])
    
    rng.shuffle(selected_rows_to_process)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected_rows_to_process:
        grouped[row["folder_key"]].append(row)

    folder_keys = list(grouped.keys())
    rng.shuffle(folder_keys)

    # The effective target is the size of the stratified pool, not the
    # legacy --sample-count ceiling (which was unreachable with --target-per-stratum).
    target_excerpts = len(folder_keys)

    rows: list[dict[str, Any]] = []
    failed_count = 0
    skipped_short_count = 0
    selected_folder_count = 0
    selected_excerpt_count = 0

    print(f"Source manifest: {source_manifest}")
    print(f"Output dir: {output_dir}")
    print(f"Group by: {args.group_by}")
    print(f"Subjects: {len(by_subject)}  ×  target-per-stratum: {args.target_per_stratum}")
    print(f"Target excerpts: {target_excerpts}  (folders in stratified pool)")

    for folder_index, folder_key in enumerate(folder_keys, start=1):

        candidates = list(grouped[folder_key])
        rng.shuffle(candidates)
        selected_row: dict[str, Any] | None = None
        last_error: Exception | None = None

        for candidate in candidates:
            sample_key = _sample_key(folder_key, candidate["file_name"], candidate["path"])
            output_pdf = output_pdf_dir / f"{sample_key}.pdf"
            try:
                selected_row = _select_excerpt_for_row(
                    candidate,
                    rng=rng,
                    min_excerpt_pages=args.min_pages,
                    max_excerpt_pages=args.max_pages,
                    middle_fraction=args.middle_fraction,
                    output_pdf=output_pdf,
                )
                selected_folder_count += 1
                selected_excerpt_count += 1
                print(
                    f"[{selected_excerpt_count}/{args.sample_count}] {folder_key} -> "
                    f"{candidate['file_name']} pages={selected_row['source_page_count']} "
                    f"excerpt={selected_row['excerpt_start_page']}-{selected_row['excerpt_end_page']}"
                )
                break
            except Exception as exc:
                last_error = exc
                if "middle band too short" in str(exc):
                    skipped_short_count += 1
                continue

        if selected_row is None:
            failed_count += 1
            _sk = _sample_key(folder_key, candidates[0]["file_name"], candidates[0]["path"])
            rows.append(
                {
                    # --- canonical export-schema fields ---
                    "sample_id": _sk,
                    "path": None,           # no excerpt PDF was produced
                    "expected_pages": None,
                    # --- builder-specific fields ---
                    "sample_key": _sk,
                    "folder_key": folder_key,
                    "relative_path": candidates[0].get("relative_path", candidates[0].get("parent_dir", "")),
                    "source_path": candidates[0]["path"],
                    "file_name": candidates[0]["file_name"],
                    "chapter_match_type": candidates[0].get("chapter_match_type"),
                    "source_page_count": None,
                    "middle_band_start_page": None,
                    "middle_band_end_page": None,
                    "middle_band_page_count": None,
                    "excerpt_start_page": None,
                    "excerpt_end_page": None,
                    "excerpt_page_count": None,
                    "output_pdf_path": None,
                    "status": "error",
                    "error_type": type(last_error).__name__ if last_error else "NoValidCandidate",
                    "error_message": str(last_error) if last_error else "no valid chapter candidate",
                }
            )
            continue

        rows.append(selected_row)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()

    runtime = _build_runtime(
        source_manifest=source_manifest,
        output_dir=output_dir,
        rows=rows,
        source_row_count=len(source_rows),
        eligible_folder_count=len(folder_keys),
        selected_folder_count=selected_folder_count,
        failed_count=failed_count,
        skipped_short_count=skipped_short_count,
        seed=args.seed,
        grouping=args.group_by,
        min_excerpt_pages=args.min_pages,
        max_excerpt_pages=args.max_pages,
        middle_fraction=args.middle_fraction,
        elapsed_seconds=elapsed,
    )

    json_path, csv_path, runtime_path = _write_manifest(output_dir, rows, runtime)
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {runtime_path}")

    if len([row for row in rows if row["status"] == "ok"]) < target_excerpts:
        print(f"Completed with fewer valid excerpts than targeted ({target_excerpts}).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
