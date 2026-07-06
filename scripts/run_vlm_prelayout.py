#!/usr/bin/env python3
"""Run VLM layout pre-annotation on ppdoc layout corpora without GT.

Uses the same bbox-only image + snippet JSON input as run_vlm_eval.py, but
targets samples/high (or any layouts tree) and writes proposals for human review.

By default processes every page in the corpus. Use --one-page-per-book to run
one page per book excerpt (useful for breadth sampling across many books).

Use --chapter-excerpts for a final export: sequential folder-by-folder processing,
mirrored output tree (PDF + overlays + VLM JSON per excerpt), no shuffle.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from region_dedupe import (
    DEFAULT_OVERLAY_IOU_THRESHOLD,
    DEFAULT_OVERLAY_MAX_REGIONS,
    DEFAULT_OVERLAY_MIN_CONFIDENCE,
)
from vlm_layout_pass import (
    DEFAULT_VLM_DPI,
    DEFAULT_VERTEX_LOCATION,
    DEFAULT_VERTEX_MODEL,
    chapter_excerpt_page_output_paths,
    collect_done_page_pairs,
    discover_pages,
    filter_exclude_gt,
    filter_to_page_targets,
    get_openrouter_client,
    load_layouts_index,
    load_page_targets_from_file,
    parse_page_target,
    process_page,
    select_one_page_per_book,
    build_vertex_generate_content_endpoint,
)

DEFAULT_GOOGLE_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent"


def _merge_skip_done_pairs(output_dir: Path, skip_dirs: list[Path]) -> tuple[set[tuple[str, int]], list[str]]:
    done: set[tuple[str, int]] = set()
    sources: list[str] = []
    seen_roots: set[Path] = set()
    for root in [output_dir, *skip_dirs]:
        resolved = root.resolve()
        if resolved in seen_roots:
            continue
        seen_roots.add(resolved)
        pairs = collect_done_page_pairs(root)
        if pairs:
            done.update(pairs)
            sources.append(str(root))
    return done, sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run VLM layout pre-annotation (no GT required)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max successful pages to process (0 = no limit; default 20 flat, unlimited with --chapter-excerpts)",
    )
    parser.add_argument("--seed", type=int, default=4, help="Random seed when shuffling")
    parser.add_argument(
        "--layouts-dir",
        type=str,
        default="data/ppdoc_v3_layouts_samples",
        help="Layouts directory (index.json + *_v3_raw.json per sample)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: data/vlm_prelayout or data/vlm_chapter_excerpts)",
    )
    parser.add_argument(
        "--chapter-excerpts",
        "--process-chapter-excerpts",
        action="store_true",
        dest="chapter_excerpts",
        help=(
            "Mirror input folder layout: {sample_id}/ with PDF copy, overlays/, "
            "VLM JSON; process sequentially by folder (no shuffle)"
        ),
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Process in sample_id + page_index order (default with --chapter-excerpts)",
    )
    parser.add_argument(
        "--exclude-gt",
        action="store_true",
        help="Skip pages that already have labelme_normalized GT",
    )
    parser.add_argument("--gt-dir", type=str, default="data/annotation/labelme_normalized")
    parser.add_argument(
        "--one-page-per-book",
        action="store_true",
        help="Process at most one page per book excerpt (sample_id)",
    )
    parser.add_argument(
        "--page-pick",
        choices=("random", "first"),
        default="random",
        help="When --one-page-per-book, which page to pick per excerpt (default: random)",
    )
    parser.add_argument("--sample-id", type=str, default=None, help="Restrict to one sample_id")
    parser.add_argument(
        "--page-index",
        type=int,
        default=None,
        help="With --sample-id, restrict to a single page index (0-based)",
    )
    parser.add_argument(
        "--page",
        action="append",
        default=[],
        metavar="SAMPLE_ID:PAGE_INDEX",
        help="Explicit page target; repeat for multiple books/pages (0-based page index)",
    )
    parser.add_argument(
        "--pages-file",
        type=str,
        default=None,
        help="File of page targets (sample_id:page_index lines or JSON array)",
    )
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_OVERLAY_MIN_CONFIDENCE)
    parser.add_argument("--max-regions", type=int, default=DEFAULT_OVERLAY_MAX_REGIONS)
    parser.add_argument("--dedupe-iou", type=float, default=DEFAULT_OVERLAY_IOU_THRESHOLD)
    parser.add_argument("--dpi", type=int, default=DEFAULT_VLM_DPI)
    parser.add_argument(
        "--provider",
        choices=("openrouter", "google_direct", "vertexai_adc"),
        default="openrouter",
    )
    parser.add_argument("--google-key-env", choices=("GEMINI_API_KEY", "GEMINI_API_KEY_ALT"), default="GEMINI_API_KEY")
    parser.add_argument("--google-endpoint", type=str, default=DEFAULT_GOOGLE_ENDPOINT)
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
        help=(
            "Vertex AI region (vertexai_adc). gemini-3.5-flash requires global, "
            "not a compute zone like us-west1-a."
        ),
    )
    parser.add_argument(
        "--vertex-model",
        type=str,
        default=DEFAULT_VERTEX_MODEL,
        help="Vertex publisher model id (vertexai_adc; default gemini-3.5-flash)",
    )
    parser.add_argument("--google-thinking-level", choices=("minimal", "low", "medium", "high"), default="high")
    parser.add_argument("--request-sleep-s", type=float, default=0.0, help="Sleep before each API request")
    parser.add_argument(
        "--skip-existing-dir",
        action="append",
        default=[],
        metavar="DIR",
        help=(
            "Skip pages already done in another output dir (repeat for each prior run). "
            "Example: --skip-existing-dir data/vlm_chapter_excerpts_textbook "
            "--skip-existing-dir data/vlm_chapter_excerpts_textbook_gemini_direct. "
            "Pages with *_vlm_prelayout.json in --output-dir are always skipped too."
        ),
    )
    parser.add_argument(
        "--google-max-retries",
        type=int,
        default=3,
        help="Retries for transient Google API errors (503, timeout, etc.; 429 is never retried)",
    )
    parser.add_argument(
        "--stop-after-consecutive-429",
        type=int,
        default=2,
        help="Stop the batch after this many consecutive HTTP 429 pages (0 = never stop)",
    )
    args = parser.parse_args()

    chapter_mode = bool(args.chapter_excerpts)
    sequential = chapter_mode or args.no_shuffle or bool(args.page) or args.pages_file

    if args.limit is None:
        page_limit = 0 if chapter_mode else 20
    else:
        page_limit = int(args.limit)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif chapter_mode:
        output_dir = Path("data/vlm_chapter_excerpts")
    else:
        output_dir = Path("data/vlm_prelayout")

    log_dir = output_dir / "logs" if not chapter_mode else None
    output_dir.mkdir(parents=True, exist_ok=True)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)

    layouts_dir = Path(args.layouts_dir)
    index_cache = load_layouts_index(layouts_dir)
    if not index_cache:
        print(f"No index.json entries in {layouts_dir}")
        return

    all_pages = discover_pages(layouts_dir, index_cache)
    if not all_pages:
        print(f"No pages discovered in {layouts_dir}")
        return

    total_discovered = len(all_pages)
    print(f"Discovered {total_discovered} layout pages in {layouts_dir.name}.")

    explicit_targets: list[tuple[str, int]] = []
    if args.pages_file:
        explicit_targets.extend(load_page_targets_from_file(Path(args.pages_file)))
    for page_spec in args.page:
        explicit_targets.append(parse_page_target(page_spec))
    if args.sample_id and args.page_index is not None:
        explicit_targets.append((args.sample_id, int(args.page_index)))
    elif args.sample_id:
        all_pages = [p for p in all_pages if p["sample_id"] == args.sample_id]
        if not all_pages:
            print(f"No pages for sample_id={args.sample_id!r}")
            return
        print(f"Filtered to sample_id={args.sample_id!r}: {len(all_pages)} page(s).")
    elif args.page_index is not None:
        print("Error: --page-index requires --sample-id (or use --page SAMPLE_ID:PAGE_INDEX).")
        return

    if explicit_targets:
        all_pages, missing = filter_to_page_targets(all_pages, explicit_targets)
        print(f"Explicit page targets: {len(explicit_targets)} requested, {len(all_pages)} found.")
        for sample_id, page_index in missing:
            print(f"  -> MISSING: {sample_id} page {page_index}")
        if not all_pages:
            return

    if args.exclude_gt:
        before = len(all_pages)
        all_pages = filter_exclude_gt(all_pages, Path(args.gt_dir))
        print(f"Excluded GT pages: {before} -> {len(all_pages)} remaining.")

    if args.one_page_per_book:
        if explicit_targets:
            print("Note: --one-page-per-book ignored when explicit page targets are set.")
        else:
            before = len(all_pages)
            all_pages = select_one_page_per_book(
                all_pages,
                seed=int(args.seed),
                strategy=args.page_pick,
            )
            print(
                f"One page per book ({args.page_pick}): {before} pages -> "
                f"{len(all_pages)} book excerpt(s)."
            )

    skip_dirs = [Path(p) for p in args.skip_existing_dir]
    skip_done, skip_sources = _merge_skip_done_pairs(output_dir, skip_dirs)
    if skip_done:
        before = len(all_pages)
        all_pages = [p for p in all_pages if (p["sample_id"], p["page_index"]) not in skip_done]
        print(
            f"Skip-existing filter: {before} -> {len(all_pages)} pages "
            f"({len(skip_done)} done across {len(skip_sources)} dir(s))"
        )
        for src in skip_sources:
            print(f"  -> {src}")

    all_pages.sort(key=lambda p: (p["sample_id"], p["page_index"]))
    if not sequential:
        random.seed(args.seed)
        random.shuffle(all_pages)
        print(f"Shuffled page order (seed={args.seed}).")
    else:
        print("Sequential order: sample_id, then page_index (no shuffle).")

    if chapter_mode:
        print(f"Chapter-excerpt layout -> {output_dir.resolve()}")
        print("  per excerpt: PDF copy, overlays/page_NNNN.png, page_NNNN_vlm_input.png, *_vlm_prelayout.json")

    limit_label = "no limit" if page_limit <= 0 else str(page_limit)
    print(f"Targeting {limit_label} successful pages (errors do not count).\n")

    client = get_openrouter_client() if args.provider == "openrouter" else None
    google_api_key: str | None = None
    google_adc_credentials = None
    google_endpoint = args.google_endpoint

    if args.provider == "google_direct":
        google_api_key = os.getenv(args.google_key_env)
        if not google_api_key:
            print(f"Error: env var not set: {args.google_key_env}")
            return
    elif args.provider == "vertexai_adc":
        import google.auth

        google_adc_credentials, adc_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        project_id = args.gcp_project or adc_project
        if not project_id:
            print(
                "Error: --gcp-project required (or run: gcloud config set project YOUR_PROJECT_ID)"
            )
            return
        if args.vertex_model == DEFAULT_VERTEX_MODEL and args.gcp_location != DEFAULT_VERTEX_LOCATION:
            print(
                f"Warning: {DEFAULT_VERTEX_MODEL} on Vertex AI uses location=global, "
                f"not {args.gcp_location!r}. Regional endpoints return 404 for this model."
            )
        google_endpoint = build_vertex_generate_content_endpoint(
            project=project_id,
            location=args.gcp_location,
            model=args.vertex_model,
        )
        print(f"Vertex AI ADC endpoint: {google_endpoint}")
    successes = 0
    errors = 0
    consecutive_429 = 0
    stop_429 = int(args.stop_after_consecutive_429)
    for page in all_pages:
        if page_limit > 0 and successes >= page_limit:
            break

        if chapter_mode:
            paths = chapter_excerpt_page_output_paths(
                output_dir,
                page["sample_id"],
                page["page_index"],
                pdf_path=page["pdf_path"],
            )
            page_log_dir = paths.log_dir
        else:
            paths = None
            page_log_dir = log_dir or output_dir / "logs"

        result = process_page(
            page,
            output_dir,
            page_log_dir,
            client,
            pass_kind="prelayout",
            min_confidence=float(args.min_confidence),
            max_regions=int(args.max_regions),
            dedupe_iou=float(args.dedupe_iou),
            dpi=int(args.dpi),
            output_paths=paths,
            provider=args.provider,
            google_api_key=google_api_key,
            google_adc_credentials=google_adc_credentials,
            google_endpoint=google_endpoint,
            google_thinking_level=args.google_thinking_level,
            google_max_retries=int(args.google_max_retries),
            provider_sleep_s=float(args.request_sleep_s),
        )
        if result == "success":
            successes += 1
            consecutive_429 = 0
            if page_limit > 0:
                print(f"  [{successes}/{page_limit} successes; {errors} errors]\n")
            else:
                print(f"  [{successes} successes; {errors} errors]\n")
            time.sleep(1.5)
        elif result == "rate_limited":
            errors += 1
            consecutive_429 += 1
            if page_limit > 0:
                print(f"  [{successes}/{page_limit} successes; {errors} errors]\n")
            else:
                print(f"  [{successes} successes; {errors} errors]\n")
            if stop_429 > 0 and consecutive_429 >= stop_429:
                print(
                    f"\nStopping early: {consecutive_429} consecutive HTTP 429 responses. "
                    "Rate limit likely reached; resume later with the same command."
                )
                break
        elif result == "error":
            errors += 1
            consecutive_429 = 0
            if page_limit > 0:
                print(f"  [{successes}/{page_limit} successes; {errors} errors]\n")
            else:
                print(f"  [{successes} successes; {errors} errors]\n")

    print(
        f"\nDone. {successes} success(es), {errors} error(s). "
        f"Results in: {output_dir.resolve()}"
    )
    if chapter_mode:
        print(
            "Export LabelMe (recursive): "
            f"python scripts/export_vlm_inspect.py --input-dir {output_dir} "
            f"--layouts-dir {layouts_dir} --recursive"
        )
    else:
        print(f"Logs in: {(log_dir or output_dir / 'logs').resolve()}")
        print(
            "Export LabelMe tasks: "
            f"python scripts/export_vlm_inspect.py --input-dir {output_dir} "
            f"--layouts-dir {layouts_dir}"
        )


if __name__ == "__main__":
    main()
