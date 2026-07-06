"""
sample_chapters.py
------------------
Produces a stratified sample of chapter PDFs from the chapter inventory,
one chapter per deduplicated book, balanced across subject areas.

Outputs:
  sample_manifest.csv   – the selected chapters with metadata
  sampling_report.txt   – diagnostics on subject/format distribution
"""

import argparse
import json
import csv
import re
import random
import collections
import statistics
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Config ────────────────────────────────────────────────────────────────────

_ap = argparse.ArgumentParser(description="Stratified chapter sampler.")
_ap.add_argument("--input-json", required=True, help="Path to chapter_inventory.json")
_ap.add_argument("--output-csv", default="sample_manifest.csv", help="Output CSV path")
_ap.add_argument("--output-report", default="sampling_report.txt", help="Output report path")
_args = _ap.parse_args()

INPUT_JSON    = _args.input_json
OUTPUT_CSV    = _args.output_csv
OUTPUT_REPORT = _args.output_report

RANDOM_SEED  = 42
TARGET_PER_SUBJECT = 10   # chapters per subject stratum; adjust as needed
MIN_EXTRACT_PAGES  = 6    # exclude extracts shorter than this

# ── Subject taxonomy ──────────────────────────────────────────────────────────

SUBJECT_KEYWORDS = {
    "mathematics":    ["algebra", "calculus", "statistics", "trigonometry", "mathematics",
                       " math", "arithmetic", "prealgebra", "precalculus", "discrete math",
                       "finite math", "differential equation", "statistics"],
    "biology":        ["biology", "anatomy", "physiology", "microbiology", "genetics",
                       "botany", "zoology", "ecology", "marine bio", "plant bio",
                       "campbell", "cell bio"],
    "psychology":     ["psychology", "psych", "cognitive", "abnormal", "behavioral",
                       "behaviour", "neuroscience", "biological psych", "positive psych",
                       "appreciative view"],
    "nursing_health": ["nursing", "nurse", "pharmacology", "maternal", "pediatric",
                       "med surg", "gerontological", "psychiatric nurs", "prehospital",
                       "clinical manual", "delmar"],
    "sociology":      ["sociology", "social psych", "social science", "intercultural",
                       "anthropology", "demography", "landscapes of race", "cultural anthro",
                       "essentials of cultural"],
    "business":       ["accounting", "finance", "business", "economics", "macroeconomics",
                       "microeconomics", "management", "marketing", "busn", "managerial",
                       "auditing", "financial acct", "horngren"],
    "cs_technology":  ["computing", "python", "java", "programming", "algorithm",
                       "database", "computer", "object-oriented", "data mining",
                       "software", "adobe", "lightroom", "photoshop", "dreamweaver",
                       "logic pro", "apple pro", "internet", "digital media"],
    "history_polsci": ["history", "civilization", "american horizons", "western civ",
                       "american gov", "political", "african american hist",
                       "democracy", "american democracy", "comparative politics",
                       "government", "peoples and nation", "making of west",
                       "american yawp", "african-american odyssey"],
    "english_writing":["writing", "reader", "literature", "composition", "rhetoric",
                       "nonfiction", "fiction", "frankenstein", "film", "communication",
                       "public speaking", "bedford", "longman", "academic writing",
                       "literary", "communicating lit", "interpreter", "oscar wao",
                       "huckleberry", "matched", "house of spirits", "night pdf",
                       "signs preceding", "bridging the gap", "on course",
                       "how to study", "story paradox", "power of meaning",
                       "beauty in breaking", "belonging", "gordo", "fierce femmes",
                       "off the edge", "where i come from", "checklist"],
    "health_wellness":["health", "nutrition", "substance abuse", "addiction",
                       "criminal conduct", "sport nutrition", "wellness", "loosening",
                       "invitation to health", "treating addiction",
                       "fundamentals of substance"],
    "natural_science":["chemistry", "physics", "geology", "geosystem", "earth through",
                       "astronomy", "cosmic", "environment", "oceanography",
                       "general organic", "earth science", "historical geology",
                       "horizons exploring", "materials science"],
    "vocational":     ["cosmetology", "milady", "dental", "fire", "emt", "welding",
                       "real estate", "criminal law", "juvenile", "legal aspect",
                       "california real", "california criminal", "appraisal",
                       "code enforcement", "code admin", "building construction",
                       "practice management", "trail guide", "transition topics",
                       "advanced applications of law", "advanced app law"],
    "arts_music":     ["music", "art history", "art and arch", "jazz", "creative approach",
                       "film studies", "neo noir", "looking at movies", "looking at film",
                       "rudiments of music", "video field", "modern art",
                       "culture and values", "looking at philosophy"],
    "social_work":    ["counseling", "group counseling", "issues and ethics",
                       "helping professions", "human dev", "lifespan", "child dev",
                       "development thr", "exploring lifespan", "human mosaic",
                       "mastering world of psych"],
    "other": []  # catch-all – populated automatically
}

def infer_subject(text: str) -> str:
    t = text.lower()
    for subject, keywords in SUBJECT_KEYWORDS.items():
        if subject == "other":
            continue
        if any(k in t for k in keywords):
            return subject
    return "other"

def infer_format(text: str) -> str:
    t = text.lower()
    if "scanned" in t or "image only" in t or "image_only" in t:
        return "scanned"
    if "openstax" in t:
        return "openstax_pdf"
    return "born_digital"

def normalise_title(parent_dir: str) -> str:
    """
    Strip edition numbers, file-size qualifiers, format tags, and trailing
    hashes so near-duplicate directories collapse to the same key.

    Examples:
      'P\\Psychology 3rd Feist Very Sm Pdf SCANNED'
      'P\\Psychology 4th Feist sm PDF'          → same base title
    """
    # take just the last path component
    name = parent_dir.split("\\")[-1]
    # lowercase
    name = name.lower()
    # remove edition markers (1st/2nd/… or Nth ed/edition)
    name = re.sub(r"\b\d+(?:st|nd|rd|th)\b", "", name)
    name = re.sub(r"\bed(?:ition)?\b", "", name)
    # remove year-like tokens and semester tags (f14, s15)
    name = re.sub(r"\b(19|20)\d{2}\b", "", name)
    name = re.sub(r"\b[fs]\d{2}\b", "", name)
    # remove 'chapter NN' if the folder is just a chapter
    name = re.sub(r"\b(?:ch|chapter)\s*\d+\b", "", name)
    # remove 'volume N'
    name = re.sub(r"\bvol(?:ume)?\s*\d*\b", "", name)
    # remove author names or known noisy words
    name = re.sub(r"\b(johnson|feist|gardner|halleck|horngren|zill|chall)\b", "", name)
    # remove size/format qualifiers
    name = re.sub(r"\b(very\s+sm|v\s*sm|sm|lg|large|small|scanned|pdf|image|openstax|"
                  r"checked|divided|custom|wrkbk|workbook|study\s+guide|sg|ssm|solution"
                  r"|answer|instructor|irayda|danny|brian|kesi|atpc|"
                  r"nikki|mac|pc|web\.optimized|very)\b", "", name)
    # remove ISBN-like numbers
    name = re.sub(r"\b\d{10,13}\b", "", name)
    # collapse whitespace, strip, and take just the first 3 words to aggressively cluster
    name = re.sub(r"\s+", " ", name).strip()
    name = " ".join(name.split()[:3])
    return name


# ── Load data ─────────────────────────────────────────────────────────────────

with open(INPUT_JSON, encoding="utf-8") as f:
    data = json.load(f)

candidates = [
    r for r in data["rows"]
    if r["is_chapter_candidate"]
    and r["status"] == "ok"
    and (r["extract_page_count"] or 0) >= MIN_EXTRACT_PAGES
]

print(f"Candidates after page-count filter: {len(candidates)}")

# ── Annotate each row ──────────────────────────────────────────────────────────

for r in candidates:
    r["_subject"] = infer_subject(r["parent_dir"])
    r["_format"]  = infer_format(r["parent_dir"])
    r["_norm_title"] = normalise_title(r["parent_dir"])

# ── Deduplicate books ─────────────────────────────────────────────────────────
# Group chapters by normalised title.  Within each title group, prefer
# born_digital over scanned, then pick the directory with the most chapters
# (most complete version of that book).

from collections import defaultdict

title_groups = defaultdict(list)
for r in candidates:
    title_groups[r["_norm_title"]].append(r)

# For each title group, decide the canonical parent_dir
canonical_dir = {}
for title, rows in title_groups.items():
    dir_counts = collections.Counter(r["parent_dir"] for r in rows)
    # prefer born_digital dirs
    bd_dirs = [d for d in dir_counts if infer_format(d) == "born_digital"]
    pool = bd_dirs if bd_dirs else list(dir_counts)
    best = max(pool, key=lambda d: dir_counts[d])
    canonical_dir[title] = best

# Keep only chapters from canonical dirs
canonical_candidates = [
    r for r in candidates
    if r["parent_dir"] == canonical_dir[r["_norm_title"]]
]

unique_books = set(r["parent_dir"] for r in canonical_candidates)
print(f"Unique books after deduplication: {len(unique_books)}")
print(f"Chapters in canonical dirs: {len(canonical_candidates)}")

# ── Group canonical chapters by book, then by subject ────────────────────────

books_by_subject = defaultdict(list)   # subject → list of (parent_dir, [chapters])
book_chapters    = defaultdict(list)   # parent_dir → chapters

for r in canonical_candidates:
    book_chapters[r["parent_dir"]].append(r)

for parent_dir, chapters in book_chapters.items():
    subj = chapters[0]["_subject"]
    books_by_subject[subj].append((parent_dir, chapters))

print("\nBooks per subject (after deduplication):")
for subj in sorted(books_by_subject):
    print(f"  {len(books_by_subject[subj]):4d}  {subj}")

# ── Stratified sampling ───────────────────────────────────────────────────────
# One chapter per book; up to TARGET_PER_SUBJECT books per subject.
# Within each subject stratum, sample books randomly.
# Within each book, prefer middle-of-book chapters (avoid ch1/last ch if enough).

random.seed(RANDOM_SEED)

def pick_chapter(chapters):
    """Pick one chapter from a book, mildly preferring middle chapters."""
    if len(chapters) == 1:
        return chapters[0]
    # sort by numeric prefix if available, else by filename
    def sort_key(r):
        m = re.search(r"(\d+)", r["file_name"])
        return int(m.group(1)) if m else 0
    sorted_ch = sorted(chapters, key=sort_key)
    n = len(sorted_ch)
    # weight: middle 60% of chapters get 3x weight vs first/last 20%
    lo = int(n * 0.2)
    hi = int(n * 0.8)
    weights = []
    for i in range(n):
        weights.append(3 if lo <= i < hi else 1)
    return random.choices(sorted_ch, weights=weights, k=1)[0]

selected = []
for subj in sorted(books_by_subject):
    book_pool = books_by_subject[subj]
    random.shuffle(book_pool)
    chosen_books = book_pool[:TARGET_PER_SUBJECT]
    for parent_dir, chapters in chosen_books:
        ch = pick_chapter(chapters)
        ch["_sampled_subject"] = subj
        selected.append(ch)

print(f"\nTotal selected chapters: {len(selected)}")
subject_dist = collections.Counter(r["_sampled_subject"] for r in selected)
print("Selected per subject:")
for s, c in sorted(subject_dist.items(), key=lambda x: -x[1]):
    print(f"  {c:4d}  {s}")

format_dist = collections.Counter(r["_format"] for r in selected)
print("\nSelected per format:")
for f, c in sorted(format_dist.items(), key=lambda x: -x[1]):
    print(f"  {c:4d}  {f}")

# ── Write outputs ─────────────────────────────────────────────────────────────

fieldnames = [
    "sample_id", "subject", "format", "norm_title",
    "parent_dir", "file_name", "path",
    "page_count", "extract_page_count",
    "extract_start_page", "extract_end_page", "extract_page_range",
    "file_size_bytes",
]

Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for r in sorted(selected, key=lambda x: x["_sampled_subject"]):
        writer.writerow({
            "sample_id":          r["sample_id"],
            "subject":            r["_sampled_subject"],
            "format":             r["_format"],
            "norm_title":         r["_norm_title"],
            "parent_dir":         r["parent_dir"],
            "file_name":          r["file_name"],
            "path":               r["path"],
            "page_count":         r["page_count"],
            "extract_page_count": r["extract_page_count"],
            "extract_start_page": r["extract_start_page"],
            "extract_end_page":   r["extract_end_page"],
            "extract_page_range": r["extract_page_range"],
            "file_size_bytes":    r["file_size_bytes"],
        })

# ── Write report ──────────────────────────────────────────────────────────────

lines = []
lines.append("=== SAMPLING REPORT ===\n")
lines.append(f"Input candidates (≥{MIN_EXTRACT_PAGES} extract pages): {len(candidates)}")
lines.append(f"Unique books after deduplication:                       {len(unique_books)}")
lines.append(f"Target per subject stratum:                             {TARGET_PER_SUBJECT}")
lines.append(f"Total selected chapters:                                {len(selected)}")
lines.append("")
lines.append("Subject distribution:")
for s, c in sorted(subject_dist.items(), key=lambda x: -x[1]):
    pool_size = len(books_by_subject[s])
    lines.append(f"  {c:4d} selected / {pool_size:4d} available   {s}")
lines.append("")
lines.append("Format distribution in sample:")
for f, c in sorted(format_dist.items(), key=lambda x: -x[1]):
    lines.append(f"  {c:4d}  {f}")
lines.append("")
lines.append("Extract page count in sample:")
pg = [r["extract_page_count"] for r in selected]
lines.append(f"  min={min(pg)}  median={statistics.median(pg):.0f}  max={max(pg)}")
lines.append("")
lines.append("Known limitations:")
lines.append("  - Extracts cover middle two-thirds of each chapter file;")
lines.append("    chapter-opening and closing pages are excluded.")
lines.append("  - Subject labels are heuristic (keyword-based on directory names);")
lines.append("    ~367 books classified as 'other' may warrant manual review.")
lines.append("  - Deduplication is normalised-title-based; manual verification")
lines.append("    recommended for the 'other' stratum.")
lines.append("  - One chapter per book; within-book layout variance not captured.")

report = "\n".join(lines)
print("\n" + report)

Path(OUTPUT_REPORT).parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
    f.write(report)

print(f"\nOutputs written: {OUTPUT_CSV}, {OUTPUT_REPORT}")
