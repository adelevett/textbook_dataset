#!/usr/bin/env python3
"""Normalize LabelMe pages into canonical, scorable ground-truth regions.

Pipeline per page:
  1. parse each shape's group_id into (base, group, order, eop) - see
     validate_reading_order.py for the code grammar;
  2. merge shapes that share (base, group) into one logical region, keeping each
     fragment (ordered by `order`) plus a union bounding box;
  3. assign a dense reading-order rank by sorting logical regions on (base, group);
  4. carry cross-page stitch flags from the `eop` field (99 = continued from the
     previous page, 98 = continues to the next page).

The output is the layer a scorer consumes: one entry per logical region with its
label, reading-order rank, union bbox, member fragments, and stitch flags.

Validation runs first; by default a page with errors is skipped (use
--ignore-errors to emit anyway). Duplicate codes and mixed-label regions are
errors raised by the validator, so normalization never silently fuses them.
Same-bbox overlaps across different logical regions are warnings only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_reading_order import parse_code, validate_page  # noqa: E402


def _shape_bbox(shape: dict[str, Any]) -> list[float]:
    pts = shape.get("points") or [[0.0, 0.0], [0.0, 0.0]]
    xs = [float(pts[0][0]), float(pts[1][0])]
    ys = [float(pts[0][1]), float(pts[1][1])]
    return [min(xs), min(ys), max(xs), max(ys)]


def _union(boxes: list[list[float]]) -> list[float]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def normalize_page(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))

    groups: dict[tuple[int, int], dict[str, Any]] = {}
    for shape in data.get("shapes", []):
        code = shape.get("group_id")
        if code is None:
            continue
        base, group, order, eop = parse_code(code)
        key = (base, group)
        bucket = groups.setdefault(
            key,
            {"base": base, "group": group, "label": str(shape.get("label")), "fragments": []},
        )
        bucket["fragments"].append(
            {"order": order, "eop": eop, "label": str(shape.get("label")), "bbox": _shape_bbox(shape), "code": int(code)}
        )

    regions: list[dict[str, Any]] = []
    for rank, key in enumerate(sorted(groups), start=1):
        bucket = groups[key]
        fragments = sorted(bucket["fragments"], key=lambda f: (f["order"], f["bbox"][1], f["bbox"][0]))
        boxes = [f["bbox"] for f in fragments]
        eops = {f["eop"] for f in fragments}
        # Compound aside: eop=97 marks the paragraph_title as the aside heading.
        # The region label is aside_text regardless of which shape setdefault captured.
        label = "aside_text" if 97 in eops else bucket["label"]
        regions.append(
            {
                "reading_order": rank,
                "base": bucket["base"],
                "group": bucket["group"],
                "label": label,
                "bbox": _union(boxes),
                "fragment_count": len(fragments),
                "fragments": fragments,
                "continued_from_prev_page": 99 in eops,
                "continues_to_next_page": 98 in eops,
            }
        )

    return {
        "source_labelme": str(path),
        "image_path": data.get("imagePath"),
        "image_width": data.get("imageWidth"),
        "image_height": data.get("imageHeight"),
        "region_count": len(regions),
        "regions": regions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize LabelMe pages to canonical GT regions.")
    parser.add_argument("paths", nargs="+", help="LabelMe JSON files to normalize.")
    parser.add_argument(
        "--output-dir",
        help="Directory for *.gt.json outputs. If omitted, prints a summary only.",
    )
    parser.add_argument(
        "--ignore-errors",
        action="store_true",
        help="Normalize even pages that fail validation (default: skip them).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    all_paths = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            all_paths.extend(path.glob("*.json"))
        else:
            all_paths.append(path)

    for path in all_paths:
        errors, warnings = validate_page(path)
        if errors and not args.ignore_errors:
            print(f"{path.name}: SKIPPED ({len(errors)} error(s))")
            for e in errors:
                print(f"   ERR  {e}")
            skipped += 1
            continue

        normalized = normalize_page(path)
        for w in warnings:
            print(f"{path.name}: warn {w}")
        if output_dir:
            out_path = output_dir / f"{path.stem}.gt.json"
            out_path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False), encoding="utf-8")
            written += 1
            print(f"{path.name}: {normalized['region_count']} region(s) -> {out_path.name}")
        else:
            print(f"{path.name}: {normalized['region_count']} region(s)")

    print(f"\n{len(args.paths)} file(s); {written} written, {skipped} skipped.")
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
