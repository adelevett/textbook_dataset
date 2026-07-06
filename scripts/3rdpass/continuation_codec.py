#!/usr/bin/env python3
"""group_id continuation codec for the third (continuation-only) VLM pass.

Schema (verified against the hand-coded sample):
    code = base[group][order][eop]   each suffix exactly 2 digits, base 1-99
    parse by length: 1-2 base | 3-4 +group | 5-6 +order | 7-8 +eop
        base   reading-order anchor (NOT renumbered; gaps are expected)
        group  00 primary region; 01,02.. inserted region after base
        order  00 single box; 01,02.. fragment index within (base,group)
        eop    99 continued from prev page; 98 continues to next page
Rules:
    - bare-integer base for lone, un-fragmented boxes (no group/order/eop)
    - fragments of one block share base+group + SAME label, distinct order 01..
    - eop is metadata only; never alters within-page order
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Code:
    base: int
    group: Optional[int] = None   # None => bare base
    order: Optional[int] = None
    eop: Optional[int] = None     # 99 = from prev page, 98 = to next page

    def encode(self) -> int:
        s = f"{self.base:d}"
        if self.group is None:
            return int(s)
        s += f"{self.group:02d}"
        if self.order is None:
            return int(s)
        s += f"{self.order:02d}"
        if self.eop is None:
            return int(s)
        s += f"{self.eop:02d}"
        return int(s)


def parse(code: int) -> Code:
    """Length-based parse. base may be 1-2 digits, so we peel suffixes from the right."""
    s = str(int(code))
    n = len(s)
    if n <= 2:
        return Code(base=int(s))
    if n <= 4:
        return Code(base=int(s[:-2]), group=int(s[-2:]))
    if n <= 6:
        return Code(base=int(s[:-4]), group=int(s[-4:-2]), order=int(s[-2:]))
    if n <= 8:
        return Code(
            base=int(s[:-6]),
            group=int(s[-6:-4]),
            order=int(s[-4:-2]),
            eop=int(s[-2:]),
        )
    raise ValueError(f"group_id too long (>8 digits): {code}")


def base_of(code: int) -> int:
    return parse(code).base


def validate_codes(codes: list[int]) -> list[str]:
    """Return a list of human-readable errors (empty == valid)."""
    errors: list[str] = []
    seen: set[int] = set()
    for c in codes:
        if c in seen:
            errors.append(f"duplicate group_id: {c}")
        seen.add(c)
        try:
            p = parse(c)
        except ValueError as e:
            errors.append(str(e))
            continue
        if not (1 <= p.base <= 99):
            errors.append(f"base out of range 1-99: {c} (base={p.base})")
        if p.eop is not None and p.eop not in (98, 99):
            errors.append(f"eop must be 98 or 99: {c} (eop={p.eop})")
        if p.eop is not None and (p.group is None or p.order is None):
            errors.append(f"eop set without group+order: {c}")
    return errors