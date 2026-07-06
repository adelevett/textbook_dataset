"""
layout_model_client.py - Unified client for layout models
=========================================================

PUBLIC API
----------
    from layout_model_client import call_layout_model, LayoutModelResult
    from pathlib import Path
    
    result = call_layout_model(Path("document.pdf"), model_type="standard")
    
This module acts as the isolated integration layer for ML layout models.
It handles subprocess execution, environment configuration, and JSON parsing.
Crucially, it normalises the raw model output into the strict `LayoutModelResult`
dataclass contract, shielding downstream coordinators from model-specific schemas.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from layout_router import ModelChoice

@dataclass(frozen=True)
class RawBbox:
    """
    A unified, model-agnostic bounding box definition.
    Coordinates are absolute PyMuPDF points [x0, y0, x1, y1].
    """
    bbox: Tuple[float, float, float, float]
    label: str
    confidence: float

@dataclass(frozen=True)
class LayoutModelResult:
    """
    Contract representing the document's layout model output.
    Keys are 0-indexed page indices.
    """
    pages: Dict[int, List[RawBbox]] = field(default_factory=dict)
    # Pages that were processed by the VL model. Empty set = all pages used
    # the standard model. Used downstream to scope the succession index.
    vl_page_set: frozenset = field(default_factory=frozenset)

class LayoutModelError(Exception):
    """Raised when the layout model fails to execute or parse."""
    pass

def call_layout_model(
    pdf_path: Path | str,
    model_type: str = "standard",
    pages: Optional[List[int]] = None,
    routing_map: Optional[Dict[str, List[int]]] = None
) -> LayoutModelResult:
    """
    Invoke the configured layout model and return a unified LayoutModelResult.
    
    Parameters
    ----------
    pdf_path    : Path to the PDF file.
    model_type  : "standard" | "vl". Dictates which model backend is used if routing_map is absent.
    pages       : Optional list of specific 0-indexed pages to process. If None, process all.
    routing_map : Optional explicit dict mapping model names to page int lists. 
                  If provided, model_type and pages are ignored.
    """
    path_str = str(pdf_path)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"PDF missing: {path_str}")

    # Determine paths for the layout service script
    project_root = Path(__file__).parent.resolve()
    script = project_root / "paddle_layout_service.py"
    
    if not script.exists():
        raise LayoutModelError("Layout service script not found.")

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_json_file = tmp.name

    try:
        # Determine the absolute path to the current python executable
        import sys
        python_exe = sys.executable
            
        cmd = [
            python_exe,
            str(script),
            path_str,
            "--output_json", out_json_file
        ]
        
        if routing_map:
            cmd.extend(["--routing_map", json.dumps(routing_map)])
        else:
            cmd.extend(["--model", model_type])
            if pages:
                cmd.extend(["--pages"] + [str(p) for p in pages])
            
        env = os.environ.copy()
        # Bypass paddle hub/model checks to speed up startup
        env["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        # Do not allow silent CPU fallback when GPU initialisation fails.
        env["PADDLE_PDX_DISABLE_DEVICE_FALLBACK"] = "True"
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True
        )
        
        if result.returncode != 0:
            raise LayoutModelError(
                f"Layout model failed with code {result.returncode}.\n"
                f"Stderr: {result.stderr}"
            )
            
        if not os.path.exists(out_json_file):
            raise LayoutModelError("Layout model did not produce JSON output.")
            
        with open(out_json_file, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
            
    except json.JSONDecodeError as e:
        raise LayoutModelError(f"Failed to parse model layout output: {str(e)}")
    finally:
        if os.path.exists(out_json_file):
            os.remove(out_json_file)

    # Normalise into the established contract
    return _normalise_payload(raw_data)

def get_routed_layout(
    pdf_path: Path | str,
    routing: 'ModelChoice',
    total_pages: int
) -> LayoutModelResult:
    """
    Execute page-level routing, combining VL and standard models per the routing decision.
    """
    if routing.model == "vl" or len(routing.heavy_pages) == total_pages:
        vl_pages = list(range(total_pages))
        result = call_layout_model(pdf_path, routing_map={"vl": vl_pages})
        return LayoutModelResult(pages=result.pages, vl_page_set=frozenset(vl_pages))

    if not routing.heavy_pages:
        return call_layout_model(pdf_path, routing_map={"standard": list(range(total_pages))})

    vl_pages = routing.heavy_pages
    std_pages = [p for p in range(total_pages) if p not in vl_pages]

    routing_map = {
        "vl": vl_pages,
        "standard": std_pages
    }

    # Process slices simultaneously in a single subprocess
    result = call_layout_model(pdf_path, routing_map=routing_map)
    return LayoutModelResult(pages=result.pages, vl_page_set=frozenset(vl_pages))

def _normalise_payload(raw_data: List[dict]) -> LayoutModelResult:
    """Convert the raw JSON list into the frozen Dataclass dictionary format."""
    parsed_pages: Dict[int, List[RawBbox]] = {}
    
    # Label Normalisation mapping
    # Unifies the model-specific vocabularies (PP-DocLayout-L 23-class and VL 25-class)
    # into our strict internal ontology.
    label_map = {
        # ── Core body ────────────────────────────────────────────────
        "text":                 "text",
        "content":              "text",
        "abstract":             "text",        # treat abstract as body prose for TTS
        "reference_content":    "text",
        "table_of_contents":    "text",

        # ── Structural headings (inside regime, section-level) ───────
        "title":                "heading",
        "doc_title":            "heading",
        "paragraph_title":      "heading",     # section heading within the body flow

        # ── Asides (semantic unit: skip for TTS) ─────────────────────
        "aside_text":           "aside",         # out-of-flow sidebar/callout body
        "vertical_text":        "aside",         # rotated margin/sidebar text
        "figure_title":         "aside_heading", # title of an aside, not a section heading

        # ── Headers / footers ────────────────────────────────────────
        "header":               "header",

        "footer":               "footer",
        "footnote":             "footer",
        "vision_footnote":      "footer",
        "page_number":          "footer",

        # ── Non-text blocks ──────────────────────────────────────────
        "image":                "image",
        "figure":               "image",
        "chart":                "image",
        "header_image":         "image",
        "footer_image":         "image",
        "seal":                 "image",

        "table":                "table",

        "list":                 "list",

        "equation":             "equation",
        "formula":              "equation",
        "display_formula":      "equation",
        "inline_formula":       "equation",
        "algorithm":            "equation",
        "formula_number":       "equation",

        "figure_caption":       "caption",
        "table_caption":        "caption",

        "reference":            "reference",
        "references":           "reference",
        "number":               "number",
    }
    
    for page_dict in raw_data:
        page_idx = page_dict.get("page_index")
        if page_idx is None:
            continue
            
        if "error" in page_dict:
            # We skip pages that failed explicitly
            parsed_pages[page_idx] = []
            continue
            
        bboxes = []
        for box_item in page_dict.get("layout", []):
            try:
                raw_bbox = box_item["bbox"]
                bbox_tuple = (
                    float(raw_bbox[0]), float(raw_bbox[1]),
                    float(raw_bbox[2]), float(raw_bbox[3])
                )
                
                raw_label = str(box_item.get("type", "text")).lower()
                clean_label = label_map.get(raw_label, raw_label)
                
                bboxes.append(RawBbox(
                    bbox=bbox_tuple,
                    label=clean_label,
                    confidence=float(box_item.get("score", 1.0))
                ))
            except (KeyError, ValueError, TypeError):
                continue
                
        parsed_pages[page_idx] = bboxes
        
    return LayoutModelResult(pages=parsed_pages)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python layout_model_client.py <file.pdf> [--vl]")
        sys.exit(1)
        
    model = "vl" if "--vl" in sys.argv else "standard"
    res = call_layout_model(sys.argv[1], model_type=model, pages=[0])
    
    for p_idx, boxes in res.pages.items():
        print(f"Page {p_idx}: {len(boxes)} boxes")
        for b in boxes[:5]:
            print(f"  {b}")
        if len(boxes) > 5:
            print("  ...")
