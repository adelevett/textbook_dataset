#!/usr/bin/env python3
"""Validate LabelMe reading-order codes against the dual-suffix + EOP spec.

Code grammar (decimal `group_id`, base capped at 2 digits so length is unambiguous):

    len 1-2  base                       e.g. 8        -> (8, 00, 00, --)
    len 3-4  base.group                 e.g. 701      -> (7, 01, 00, --)
    len 5-6  base.group.order           e.g. 50101    -> (5, 01, 01, --)
    len 7-8  base.group.order.eop       e.g. 5010199  -> (5, 01, 01, 99)

Semantics:
    base   primary reading-order rank (>=1, <=99)
    group  00 = primary region; 01.. = additional region inserted after `base`
    order  00 = unfragmented; 01.. = fragment index within (base, group)
    eop    cross-page stitch marker only (99 = continued from previous page,
           98 = continues to next page). Never affects within-page ordering.

Logical regions merge on (base, group). Reading order sorts on
(base, group, order). `eop` is metadata for document-level stitching.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

# Main-column reading stream. An EOP continuation must bookend THIS stream, not
# the raw pixel column: figures, footers, page numbers, and page-anchored
# footnotes (footnote/vision_footnote) may sit above/below the continuing text.
FLOW_LABELS = frozenset(
    {
        "text",
        "paragraph_title",
        "aside_text",
        "abstract",
        "reference",
        "reference_content",
        "content",
        "table",
    }
)


def parse_code(code: int) -> tuple[int, int, int, int]:
    s = str(int(code))
    n = len(s)
    if n > 8:
        raise ValueError("code longer than 8 digits")
    if n <= 2:
        base, group, order, eop = int(s), 0, 0, 0
    elif n <= 4:
        base, group, order, eop = int(s[:-2]), int(s[-2:]), 0, 0
    elif n <= 6:
        base, group, order, eop = int(s[:-4]), int(s[-4:-2]), int(s[-2:]), 0
    else:
        base, group, order, eop = int(s[:-6]), int(s[-6:-4]), int(s[-4:-2]), int(s[-2:])
    if base < 1 or base > 99:
        raise ValueError(f"base {base} out of range 1..99")
    if eop not in (0, 97, 98, 99):
        raise ValueError(f"eop {eop} must be 97 (aside heading), 98, 99, or absent")
    return base, group, order, eop


def _shape_box(shape: dict[str, Any]) -> tuple[float, float]:
    pts = shape.get("points") or [[0.0, 0.0], [0.0, 0.0]]
    y0 = min(float(pts[0][1]), float(pts[1][1]))
    x0 = min(float(pts[0][0]), float(pts[1][0]))
    return y0, x0


def _shape_bbox_key(shape: dict[str, Any]) -> tuple[float, float, float, float]:
    pts = shape.get("points") or [[0.0, 0.0], [0.0, 0.0]]
    xs = [float(pts[0][0]), float(pts[1][0])]
    ys = [float(pts[0][1]), float(pts[1][1])]
    return (
        round(min(xs), 1),
        round(min(ys), 1),
        round(max(xs), 1),
        round(max(ys), 1),
    )


def validate_page(path: Path) -> tuple[list[str], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []

    full_codes: dict[tuple[int, int, int, int], list[tuple[int, str]]] = defaultdict(list)
    regions: dict[tuple[int, int], list[tuple[int, str, float]]] = defaultdict(list)
    bbox_regions: dict[tuple[float, float, float, float], list[tuple[int, int, int, str]]] = defaultdict(list)
    flow_keys: list[tuple[int, int, int, str]] = []
    eop_shapes: list[tuple[int, int, int, int, int, str]] = []

    for shape in data.get("shapes", []):
        label = str(shape.get("label"))
        code = shape.get("group_id")
        y0, _ = _shape_box(shape)
        if code is None:
            errors.append(f"missing group_id on {label!r} (y0={round(y0)})")
            continue
        try:
            base, group, order, eop = parse_code(code)
        except Exception as exc:  # noqa: BLE001 - report any parse failure
            errors.append(f"bad code {code} on {label!r}: {exc}")
            continue
        full_codes[(base, group, order, eop)].append((int(code), label))
        regions[(base, group)].append((order, label, y0, eop))
        bbox_regions[_shape_bbox_key(shape)].append((base, group, int(code), label))
        if label in FLOW_LABELS:
            flow_keys.append((base, group, order, label))
        if eop in (98, 99):
            eop_shapes.append((base, group, order, eop, int(code), label))

    # EOP continuations must bookend the reading-order stream for their label type:
    # eop=99 must be the first flow region of that label, eop=98 the last.
    # Comparing within label avoids false positives when other flow labels (e.g. a
    # paragraph_title margin note) are coded after the continuing text block.
    if flow_keys:
        first_by_label: dict[str, tuple[int, int, int]] = {}
        last_by_label: dict[str, tuple[int, int, int]] = {}
        for base, group, order, lbl in flow_keys:
            key = (base, group, order)
            if lbl not in first_by_label or key < first_by_label[lbl]:
                first_by_label[lbl] = key
            if lbl not in last_by_label or key > last_by_label[lbl]:
                last_by_label[lbl] = key
        for base, group, order, eop, code, label in eop_shapes:
            key = (base, group, order)
            # Only check position for labels that appear in FLOW_LABELS; labels
            # outside that set (table, image, etc.) are not tracked in first/last_by_label
            # so the comparison would always fire as a false positive.
            if eop == 99 and label in first_by_label and key != first_by_label[label]:
                warnings.append(
                    f"eop=99 (from prev page) is not the first {label!r} region: code {code}"
                )
            if eop == 98 and label in last_by_label and key != last_by_label[label]:
                warnings.append(
                    f"eop=98 (to next page) is not the last {label!r} region: code {code}"
                )

    for key, members in full_codes.items():
        if len(members) > 1:
            codes = {c for c, _ in members}
            labels = [lbl for _, lbl in members]
            errors.append(
                f"duplicate code {sorted(codes)} reused on {len(members)} shapes "
                f"(base={key[0]}, group={key[1]:02d}, order={key[2]:02d}, eop={key[3]:02d}); labels={labels}"
            )

    for (base, group), members in regions.items():
        labels = {lbl for _, lbl, _, _eop in members}
        if len(members) > 1 and len(labels) > 1:
            # Allow intentional compound: exactly one paragraph_title with eop=97,
            # all remaining fragments aside_text. Any other mix is an error.
            eop97 = [(o, lbl) for o, lbl, _y, ep in members if ep == 97]
            non97_labels = {lbl for _, lbl, _, ep in members if ep != 97}
            if (
                group != 0
                and len(eop97) == 1
                and eop97[0][1] == "paragraph_title"
                and non97_labels == {"aside_text"}
            ):
                pass  # valid titled-aside compound
            else:
                errors.append(
                    f"logical region (base={base}, group={group:02d}) has mixed labels {sorted(labels)} "
                    f"- fragments of one region must share a label"
                )

    for bbox, members in bbox_regions.items():
        region_keys = {(base, group) for base, group, _, _ in members}
        if len(region_keys) <= 1:
            continue
        detail = ", ".join(
            f"code {code} (base={base}, group={group:02d}, {label!r})"
            for base, group, code, label in sorted(members, key=lambda m: m[2])
        )
        warnings.append(
            f"same bbox {bbox} on {len(members)} shapes with different logical regions: {detail}"
        )

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate LabelMe reading-order codes.")
    parser.add_argument("paths", nargs="+", help="LabelMe JSON files to validate.")
    args = parser.parse_args()

    total_err = 0
    all_paths = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            all_paths.extend(path.glob("*.json"))
        else:
            all_paths.append(path)

    for path in all_paths:
        errors, warnings = validate_page(path)
        status = "OK" if not errors else f"{len(errors)} ERROR(S)"
        print(f"{path.name}: {status}")
        for e in errors:
            print(f"   ERR  {e}")
        for w in warnings:
            print(f"   warn {w}")
        total_err += len(errors)

    print(f"\n{len(args.paths)} file(s) checked, {total_err} error(s).")
    return 1 if total_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
