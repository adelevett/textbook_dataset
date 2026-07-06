"""Parse VLM eval outputs (v2 assignment or legacy correction format)."""

from __future__ import annotations

import json
from typing import Any


def _labels_from_regions(vlm_output: dict[str, Any]) -> dict[int, str]:
    return {
        int(entry["id"]): str(entry["label"])
        for entry in vlm_output.get("regions", [])
    }


def _ranks_from_vlm_output(vlm_output: dict[str, Any]) -> dict[int, int]:
    if "reading_order" in vlm_output:
        return {
            int(rid): rank
            for rank, rid in enumerate(vlm_output.get("reading_order", []), start=1)
        }

    rank_by_id: dict[int, int] = {}
    for entry in vlm_output.get("regions", []):
        if "rank" in entry:
            rank_by_id[int(entry["id"])] = int(entry["rank"])
    return rank_by_id


def parse_vlm_predictions(
    vlm_output: dict[str, Any],
    regions_sent: list[dict[str, Any]],
    *,
    auto_stripped_ids: list[int] | None = None,
) -> tuple[dict[int, str], dict[int, int], set[int], set[int], list[int]]:
    """Return label_by_id, rank_by_id, removed_ids, scored_ids, reading_order."""
    stripped = set(auto_stripped_ids or [])
    sent_ids = {int(r["id"]) for r in regions_sent}
    scored_ids = sent_ids - stripped

    if "regions" in vlm_output:
        removed = {int(rid) for rid in vlm_output.get("removed_ids", [])}
        label_by_id = _labels_from_regions(vlm_output)
        rank_by_id = _ranks_from_vlm_output(vlm_output)
        reading_order = [int(rid) for rid in vlm_output.get("reading_order", [])]
        if not reading_order and rank_by_id:
            reading_order = [
                rid for rid, _ in sorted(rank_by_id.items(), key=lambda item: item[1])
            ]
        return label_by_id, rank_by_id, removed, scored_ids, reading_order

    corrections = vlm_output.get("corrections", {})
    removed = {int(rid) for rid in vlm_output.get("removed_ids", [])}
    reading_order = [int(rid) for rid in vlm_output.get("reading_order", [])]
    rank_by_id = {rid: rank for rank, rid in enumerate(reading_order, start=1)}

    label_by_id: dict[int, str] = {}
    for region in regions_sent:
        rid = int(region["id"])
        if rid in removed:
            continue
        raw = str(region.get("label", "text"))
        label_by_id[rid] = str(corrections.get(str(rid), corrections.get(rid, raw)))

    return label_by_id, rank_by_id, removed, scored_ids, reading_order


def parse_chat_completion_vlm(response: Any) -> tuple[dict[str, Any], str | None, Any]:
    """Extract vlm_output JSON, reasoning text, and usage dict from an OpenAI-style response."""
    raw_dict = response.model_dump() if hasattr(response, "model_dump") else dict(response)
    choices = response.choices if getattr(response, "choices", None) else raw_dict.get("choices")
    if not choices:
        raise ValueError(f"API response has no choices: {raw_dict}")

    first = choices[0]
    message = first.message if hasattr(first, "message") else first.get("message")
    if message is None:
        raise ValueError(f"API choice has no message: {raw_dict}")

    if hasattr(message, "content"):
        content = message.content
        reasoning = getattr(message, "reasoning", None)
    else:
        content = message.get("content")
        reasoning = message.get("reasoning")

    if not content:
        raise ValueError(f"API message has empty content: {raw_dict}")

    vlm_output = json.loads(content)
    usage = raw_dict.get("usage", {})
    return vlm_output, reasoning, usage
