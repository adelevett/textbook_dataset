# Ground-truth markdown workstream — strategy and hand-off

Companion to `markdown_spec.md` (the label→construct mapping) and to the
proposal in `docs/Textbook Dataset.md`. This document captures the state of
the ground-truth (GT) markdown exporter workstream, the ecosystem
investigation that shaped it, the methodology review from an external model
(Fable), the design choices already locked in, and the open decisions the
next agent should resolve before implementation continues.

## Project context

EDTECH-640 research project: labeled ground-truth dataset of 675 higher-ed
textbook pages (71 chapter excerpts across 15 subject strata) for
benchmarking three PDF processing pipelines — Docling PP-DocLayout,
Opendataloader-PDF, DAISY FIDO — against annotator-validated layout and
reading-order labels. Motivation is accessibility remediation for
community-college students; downstream framing is WCAG 2.2 / PDF-UA
compliance. The evaluation focuses on "semantic role classification and
reading order identification," measured as text-block presence/absence,
classification-label agreement, and reading-order distance.

The GT deliverable named in the proposal is "labeled bounding boxes in
json format along with parallel markdown." The bounding-box artifact
already exists in `data/json_normalized/` (produced by
`scripts/normalize_reading_order.py`). This workstream builds the parallel
markdown.

## Dataset survey (completed)

Across 675 pages / 11,032 regions:

- **`text` = 37%** (4,045 regions); **`aside_text` = 16%** (1,749 regions) —
  #2 by frequency, confirming aside as a first-class category in
  textbook layouts.
- Other significant labels: `paragraph_title` (1,675), `figure_title`
  (827), `image` (733), `number` (621), `header` (566), `footer` (280),
  `vision_footnote` (194), `table` (139), `display_formula` (66),
  `footnote` (62), `chart` (25), `inline_formula` (19), `content` (13),
  `doc_title` (12), `header_image` (6).
- **Cross-page continuation is real but modest**: 305 regions carry
  `eop=98` (continues to next page), 318 carry `eop=99` (continued from
  prior). Small mismatch (13) reflects book-boundary edge cases.
- **Compound aside (`eop=97`) is rare**: 18 regions total. The
  paragraph_title-as-aside-heading pattern is explicitly encoded but
  uncommonly used. Many more visually-similar `paragraph_title` →
  `aside_text` adjacencies (542 in reading order) are NOT compounded via
  `eop=97`, suggesting the pattern is annotator-triggered on specific
  visual cues (bordered/boxed sidebars).
- **Multi-fragment regions are the exception**: 92% of regions have a
  single fragment; 6% have two; 0.7% have three or more. Multi-fragment
  cases are typically text wrapping across columns or around figures.
- **Layout is 2-column dominant**: 58% of `text` regions span 30–45% of
  image width (single column of a 2-column page). Multi-column handling
  matters for the exporter.
- `doc_title` is very rare (12 across 675 pages) — chapter openers only.

Detailed survey script and raw output preserved in the scratchpad; can be
re-run via `scripts/survey_normalized.py`-style code if needed.

## Pipeline ecosystem investigation

### Docling PP-DocLayout (`C:/Users/delevetta/docling-pp-doc-layout`)

- The **PP-DocLayout-v3 model natively detects `aside_text` as one of ~23
  ML classes** (confirmed in `tests/test_label_mapping.py` and
  `tests/test_model.py`).
- The wrapper's `src/docling_pp_doc_layout/label_mapping.py:15`
  **collapses `aside_text → DocItemLabel.TEXT`** at the moment the raw
  detection enters Docling's document model. Confirmed at
  `src/docling_pp_doc_layout/model.py:114-115`: the raw string label is
  discarded on the same line the mapping is applied. **Downstream
  intermediates (DocTags, JSON) never see the string `aside_text`.**
- Other collapses in the same table: `abstract`, `content`, `reference`,
  `reference_content`, `number`, `formula_number` all map to `TEXT`.
  **`number → TEXT` means page numbers appear as body text in Docling
  markdown output** — a second accessibility issue.
- `docling-core`'s `DocItemLabel` enum has **no aside/callout/sidebar
  option** (verified: `CAPTION, CHART, FOOTNOTE, FORMULA, LIST_ITEM,
  PAGE_FOOTER, PAGE_HEADER, PICTURE, SECTION_HEADER, TABLE, TEXT, TITLE,
  DOCUMENT_INDEX, CODE, CHECKBOX_*, FORM, KEY_VALUE_REGION,
  GRADING_SCALE, HANDWRITTEN_TEXT, EMPTY_VALUE, PARAGRAPH, REFERENCE`).
  So the wrapper's `TEXT` choice reflects a genuine absence in the target
  taxonomy, not a stylistic decision.
- **Consequence**: modifying `label_mapping.py` alone cannot preserve
  asides through Docling's MD backend — the document model has no place
  to put them.

### Opendataloader-PDF (`C:/Users/delevetta/opendataloader-pdf`)

- Its structured output schema (`schema.json`) enumerates content types
  as `paragraph, heading, caption, table, textBlock, list, image,
  headerFooter`. **No aside / sidebar / callout element type.**
- However, its Tagged PDF pipeline **does emit `<Aside>` (PDF 2.0) or
  `<Art>` (PDF 1.x)** for bordered narrative-text rectangles. See
  `java/opendataloader-pdf-core/src/main/java/org/opendataloader/pdf/processors/AutoTaggingProcessor.java:639-645`
  and `:840-849`. Routing: a detected `TableBorder` is classified via
  `isTextBlock()`; if it's a text-block-in-a-border, it's tagged
  `<Aside>`; otherwise it's a real grid table and gets `<Table>`.
- **Caveats**: only bordered/boxed asides are caught (unbordered sidebar
  columns flow through as body); and the `<Aside>` tag surfaces only in
  Tagged PDF output, not in the JSON/markdown streams.
- README explicitly notes XY-Cut++ handles sidebar reading order across
  multi-column layouts, but structural tagging is not surfaced downstream
  of Tagged PDF.

### DAISY FIDO (closed source)

- Downloadable from daisy.org/activities/software/fido/. Version 0.9.5
  as of 2026. Windows/macOS app + Word add-in.
- **Native outputs**: DOCX, EPUB, HTML. **Does not emit markdown.**
  Convert to MD via Pandoc for scoring against this dataset.
- No layout-intermediate access (closed binary). Detection-layer
  evaluation is not possible on FIDO without vendor cooperation.

### Broader landscape (research findings, Sonnet 5 subagent)

Surveyed open-source (Marker, MinerU, unstructured.io, PyMuPDF4LLM,
Nougat, GROBID), commercial APIs (LlamaParse, Adobe PDF Extract API,
Google Document AI, AWS Textract, Azure AI Document Intelligence, IBM
Watson, Mathpix, ABBYY FineReader, DocParser, Reducto), and VLM file
APIs (Claude, GPT-4V, Gemini) for aside preservation in default
structured output.

**One clear positive example**:

- **Adobe PDF Extract API** — `structuredData.json` has a first-class
  `"Aside"` element type, defined as content "not part of regular
  content flow of the document," sitting alongside `P`, `H1-H6`,
  `Table`, `Figure`. **Default output, not opt-in.**
  https://github.com/AdobeDocs/pdfservices-api-documentation

**Near miss**:

- **MinerU** — VLM backend has an internal `aside_text` concept; the
  label is dropped before default markdown/`content_list` output.
  Reproduces the Docling/Opendataloader pattern exactly.

**Deliberate design gaps** (small enumerated taxonomies, aside
conspicuously absent alongside otherwise-exhaustive page-furniture
roles):

- AWS Textract — 10 fixed `LAYOUT_*` types, no sidebar/aside.
- Azure Document Intelligence — paragraph `role` covers
  pageHeader/pageFooter/pageNumber/title/sectionHeading only.

**Uniformly negative on aside** across Marker, PyMuPDF4LLM, Nougat,
GROBID — flat block taxonomies of Text/Title/Table/Figure/Caption with
no boxed-content category.

**Architecturally out of scope**: VLM file APIs (Claude, GPT-4V, Gemini)
have no fixed default document schema; behavior depends entirely on the
JSON schema the caller supplies.

**Ecosystem-level finding**: the "detect internally, discard at
serializer" pattern is close to universal in open-source and most
cloud-API tools. Adobe's `Aside` type demonstrates end-to-end preservation
is technically feasible and shippable. The paper's framing therefore
shifts from "the ecosystem has this blindspot" to "the open-source
ecosystem and most cloud APIs discard asides; Adobe demonstrates the
distinction is preservable in a commercial pipeline that ships today."

## Methodology review (Fable second opinion)

Independent read from `claude-fable-5` on the evaluation-methodology
question. Key corrections and additions:

### Corrections to earlier framing

1. **A "canonical markdown adapter" over Docling intermediates cannot
   recover asides.** The collapse happens at
   `docling_pp_doc_layout/label_mapping.py:15` — upstream of DocTags /
   JSON. By the time any adapter sees an intermediate, the label has
   already been rewritten to `TEXT`. An adapter attempting to recover
   asides from Docling JSON has no signal to work with. Modifying the
   wrapper puts the project in "benchmarking a fork" territory.

2. **Reading-order edit distance / Kendall's Tau over token streams that
   collapse asides into body text is the wrong instrument.** A pipeline
   that mixes aside content into the body stream still produces a
   token-order comparable to GT but delivers a semantically-different
   reading experience — the accessibility-critical property of skippable
   side content is destroyed even when token positions match. Aggregate
   sequence metrics conflate this failure with body-only reading errors.

### Recommended structure

1. **Headline evaluation = as-shipped markdown comparison against GT MD.**
   This is the accessibility question the proposal motivates: what
   community-college students actually receive from these tools. GT MD
   preserves the aside distinction (blockquote or equivalent construct);
   pipelines that discard asides show up as a real diff. The score gap
   is the substance.

2. **Explanatory evaluation = detection-layer scoring in layout-JSON
   space, not markdown.** Match each pipeline's raw layout intermediate
   (PP-DocLayout's raw detection output before the wrapper; Opendataloader's
   JSON with element types + bboxes) against GT bboxes+labels via IoU +
   per-class F1. **This directly measures "semantic role classification"
   as the proposal names it**, without any markdown round trip. The
   finding it produces: "detection F1 for aside_text is X.XX; the
   pipeline discards it at a one-line label mapping." That is a specific
   and quotable causal story of exactly where in the pipeline the
   failure occurs.

3. **Reading order stratified.** Report body-only Kendall's Tau
   (asides excluded from both GT and pipeline sequences) plus a separate
   aside-placement/announcement accuracy. Directly operationalizes
   "skippable side content" as a distinct metric rather than burying it
   in aggregate averages.

4. **FIDO asymmetry disclosed.** Detection-layer eval works for Docling
   (raw PP-DocLayout output) and Opendataloader (its JSON with element
   types + bboxes). It does not work for FIDO (no layout-intermediate
   access). FIDO should either be defined out of the detection-layer
   eval with explicit justification, or the detection-layer eval should
   be redefined so it applies symmetrically. Silently uneven treatment
   is the first thing a reviewer attacks.

### Validity gaps to flag in the writeup

1. **FIDO asymmetry** on detection-layer eval — as above.
2. **Region-count vs. token-count for asides.** 16% of regions is not
   necessarily 16% of tokens; asides tend to be short. Per-class stratified
   reporting eliminates any "asides dominate aggregates" concern regardless,
   but the token-share number is worth computing and stating explicitly.
3. **GT taxonomy circularity.** The GT `aside_text` label matches
   PP-DocLayout's native class exactly by construction — PP-DocLayout was
   the first-pass bbox/label generator during annotation (documented in
   the README sampling methodology). This is defensible: the finding is
   about serializer-layer discarding of a signal that PP-DocLayout
   demonstrably produces, not about who is best at detection. Disclose
   the annotation-pipeline provenance in one paragraph and the concern
   is neutralized.

## Decisions locked in

### GT MD scope (per `markdown_spec.md`)

- Four scoreable properties: text-block presence, semantic role,
  reading order, artifact separation.
- Explicit non-goals: formula format fidelity, table cell structure,
  blockquote fidelity for unlabeled italics, inline-heading detection,
  heading-level inference beyond `doc_title` vs `paragraph_title`.
- Principle: **labels are ground truth**. No geometric post-processing
  invents structure the annotators did not label. One MD construct per
  label.
- Artifacts (`header`, `footer`, `number`) drop from the GT MD content
  stream per WCAG conventions. Docling's `number → TEXT` collapse
  therefore shows up as a legitimate diff, not a spec disagreement.
- Compound aside (`eop=97`) merges into a single blockquote with title
  bolded on first line.
- Cross-page continuation (`eop=98/99`) stitches by matching label at
  page boundary; validator invariant guarantees unambiguous pairing.

### Text extraction: Google Cloud Vision is the chosen engine

- **PyMuPDF was tested and rejected** for text extraction. Two problems
  surfaced during smoke testing on Cosmic Perspective p.0, p.1, p.5:
  1. Multi-fragment regions using union-bbox clipping pull in text from
     neighboring regions (documented as a spec bug; per-fragment clipping
     fixes it).
  2. Per-fragment clipping still leaves residual artifacts: control
     characters in super/subscripts, hyphenation not stitched,
     character-spaced ligature bleedthrough, occasional stray characters
     at fragment seams. Compounding: PyMuPDF's text extraction depends
     on PDF content-stream order, which does not always correspond to
     visual reading order within a bbox.
- **Google Cloud Vision (`text_detection` via ADC) is the chosen engine and
  the CLI default (`--engine googlevision`).** Reasons: near-instant per-crop
  latency (~0.4s/crop measured, vs. seconds/crop for local GPU engines),
  no local model weights or GPU dependency, and clean output on the
  13-region sample benchmarked (no garbling, correct punctuation and
  paragraph reconstruction).
- **GOT-OCR-2.0** (local, GPU-hosted generative OCR) was benchmarked as an
  alternative but is not usable as shipped: its `trust_remote_code` modeling
  code targets an old `transformers` release and errors on every crop under
  the current environment's `transformers==5.1.0`. Not pursued further given
  Vision's simplicity and speed advantage.
- **PaddleOCR (PP-OCRv6)** remains available (`--engine paddleocr`) as a
  local-GPU verification path but is no longer the default.
- **Chandra 2 (or equivalent doc-VLM) considered for table/formula
  routing** but deferred: 224 formula+table regions across 675 pages is
  under 2% of the corpus, and the current scope reduction (see next
  section) is likely to remove these categories entirely.

### Scope reduction for text-only focus

Per user direction, images / charts / tables / formulas are **not
germane** to the aside-preservation and reading-order research
questions. The exporter can drop these categories from active text
extraction. See open decisions below for the specific mechanism.

Remaining in scope for text extraction (~7,560 regions, 68% of total):

- `doc_title` (12) → `#`
- `paragraph_title` (1,675) → `##`
- `text` (4,045) → paragraph
- `aside_text` (1,749) → blockquote (see open decision on rendering)
- `footnote` (62) → paragraph
- `content` (13) → paragraph
- `abstract` / `reference` / `reference_content` / `algorithm` /
  `vertical_text` — 0 seen in dataset but mapping defined for
  robustness.

Excluded from text extraction, mechanism TBD:

- `image` (733), `chart` (25), `header_image` (6)
- `figure_title` (827), `vision_footnote` (194) — bound to media
- `table` (139), `display_formula` (66), `inline_formula` (19)
- (Already excluded as artifacts): `header` (566), `footer` (280),
  `number` (621)

## Open decisions for the next agent

### Decision 1: drop vs. structural marker for excluded region types — CLOSED

**Resolved: Option B (opaque role markers).** Excluded non-text regions emit
role-only lines (`[IMAGE]`, `[CHART]`, `[TABLE]`, `[FORMULA]`) at their
reading-order position. This preserves absolute sequence anchors for scoring
without requiring the scoring adapter to know each pipeline's taxonomy.

The `--marker-style` CLI flag remains available (`opaque` / `comment` / `drop`)
for downstream flexibility, but `opaque` is the canonical GT default.

`figure_title` and `vision_footnote` sub-decision also resolved:
- `figure_title` (827 regions): emits `[CAPTION]` opaque marker at its reading-order
  position, no text extracted. Preserves reading-order anchoring (a pipeline that
  reorders a caption relative to its image will diff) without conflating caption text
  into body-text scoring. Consistent with the existing `[IMAGE]`/`[TABLE]`/`[FORMULA]`
  marker pattern. Using italic or plain paragraph would conflate caption-classification
  accuracy with body-text accuracy.
- `vision_footnote` (194 regions): dropped silently. Bound to excluded media;
  content is typically a short attribution string without independent value.
- `inline_formula` (19 regions): dropped silently. Its bbox overlaps the parent
  `chart` / `table` / `image` / `display_formula` region; independent extraction
  produces duplicate or artifacted text.



### Decision 2: text extraction engine — CLOSED

Google Cloud Vision (`text_detection`) is installed (`google-cloud-vision` in
`requirements.txt`), authenticated via Application Default Credentials, and
is the exporter's default engine. See "Text extraction: Google Cloud Vision
is the chosen engine" above for the comparison against PaddleOCR, GOT-OCR-2.0,
and PyMuPDF.

### Decision 3: as-shipped MD experiment scope

The proposal names three pipelines (Docling, Opendataloader, FIDO). The
research finding on Adobe PDF Extract API suggests a fourth
comparator is available: a tool that demonstrably preserves asides
end-to-end.

Options:

- **Stay with the three named.** Simpler, matches proposal scope,
  finding is "these three all discard asides."
- **Add Adobe as a positive-control reference.** Enables the "capability
  gap between what ships in the ecosystem" story. Requires Adobe API
  access (paid) and adjusts the scoring adapter to consume Adobe's
  `structuredData.json`.
- **Add Adobe as a documented reference point but not a scoring target.**
  Cite the schema evidence without running the tool.

Recommend surfacing this to the user before scope changes.

### Decision 4: aside_text rendering in GT MD

Currently specified as blockquote (`> body`). Two considerations:

- **In as-shipped MD comparison**: the current spec (blockquote for
  aside) preserves the classification signal; every pipeline that
  collapses asides diffs against it. This is the desired behavior —
  the diff is the finding.
- **In canonical-form comparison**: some scoring adapters may prefer
  a role-attribute marker (`<aside>body</aside>` HTML, or a Pandoc-style
  fenced-div `::: aside\nbody\n:::`) over blockquote, which is semantically
  ambiguous (blockquote is also used for actual quotations). The
  Cosmic Perspective p.1 Kant quote (labeled plain `text` in GT because
  the annotators did not distinguish it) is an example: a scoring
  pipeline that treats every blockquote as an aside will incorrectly
  categorize genuine block quotes.
- Dataset only labels aside_text distinctly; genuine block quotations
  are not labeled at all. Blockquote-as-aside works as long as the
  scoring adapter and readers understand `>` = "labeled aside" in this
  GT, not "quotation."

The spec-drafted default is blockquote. The next agent should confirm
this against the scoring spec before finalizing.

## Reference artifacts and paths

### In-repo

- `vlm_layout_pipeline/data/markdown/markdown_spec.md` — label→construct
  mapping, decisions locked in, known limitations. Companion to this
  plan.
- `vlm_layout_pipeline/data/markdown/plan.md` — this document.
- `vlm_layout_pipeline/data/json_normalized/*.gt.json` — 675 normalized
  ground-truth region files. Produced by
  `scripts/normalize_reading_order.py`.
- `vlm_layout_pipeline/scripts/normalize_reading_order.py` — normalizer.
- `vlm_layout_pipeline/scripts/validate_reading_order.py` — validator
  and canonical code-grammar reference.
- `vlm_layout_pipeline/region_text.py` — PyMuPDF-based extraction
  (rejected for GT MD text; still used elsewhere in the pipeline for
  snippet fields).
- `vlm_layout_pipeline/manifests/sample_manifest.csv` — sample metadata.
- `data/vlm_chapter_excerpts_textbook_gemini_direct/<sample_key>/<sample_key>.pdf`
  — excerpted source PDFs. Not all samples are present; Cosmic
  Perspective is available, American Gov Politics is not.
- `data/annotation/labelme_dataset/<sample_key>__page_NNNN.png` —
  labelme page renders (144 DPI = 2× PDF-point coordinates).
- `docs/Textbook Dataset.md` — original research proposal.

### External references cited

- Kumar, Padath, Wang. "Benchmarking PDF Accessibility Evaluation."
  ASSETS '25. arXiv:2509.18965. WCAG-aligned criteria framework.
- Li et al. "READoc: A Unified Benchmark for Realistic Document
  Structured Extraction." Findings of ACL 2025. arXiv:2409.05137.
  Nougat-flavored MD grammar; not directly applicable but informs
  metric choices (EDS, KTDS, TEDS).
- DAISY FIDO. https://daisy.org/activities/software/fido/
- Adobe PDF Extract API `Aside` element type.
  https://github.com/AdobeDocs/pdfservices-api-documentation

## Recommended immediate next steps

1. **Resolve Decision 1 (drop vs. marker).** Do this by drafting the
   scoring spec first — even a short sketch — since the drop/marker
   choice hinges on how the metric consumes the artifact. If in doubt,
   Option B (opaque markers) is the more conservative choice: it
   preserves optionality.
2. **Text extraction engine** (Decision 2) — closed: Google Cloud Vision
   is installed and is the exporter default.
3. **Locate the American Gov Politics Today Ch 11 excerpted PDF**
   (present in `annotation/labelme_dataset/` but absent from
   `vlm_chapter_excerpts_textbook_gemini_direct/`). Needed to exercise
   the compound-aside case (`eop=97`, page 1). If unrecoverable,
   substitute another sample_key with `eop=97` regions; the survey code
   in `.../scratchpad/pick_eyeball_pages.py` can locate one.
4. **Implement the exporter** at
   `vlm_layout_pipeline/scripts/export_markdown.py`. Target Cosmic
   Perspective as MVP; F_Fundamentals_of_Management_10th as secondary
   verification. Follow `markdown_spec.md`; incorporate the
   drop-vs-marker decision from step 1.
5. **Update `markdown_spec.md`** to reflect any changes from
   Decision 1 and any scope changes.
6. **Surface Decision 3 to the user** — Adobe as reference vs. scoring
   target vs. omitted — before extending eval scope.

## Task-list state at hand-off

Tasks maintained via the harness `TaskCreate` / `TaskUpdate` tools:

- **Completed**: dataset survey, page eyeball, READoc/FIDO research,
  markdown_spec draft, Docling aside investigation, Opendataloader
  aside investigation, ecosystem survey for aside preservation,
  MVP exporter (`export_markdown.py`) including all label routing,
  cross-page continuation, compound-aside title rendering, filename
  parsing, scale computation, and document sync.
- **Pending**: detection-layer eval design (#13), stratified reading-order
  metric design (#14), aside token-share for report (#15).

Task IDs may not persist across restarts. State is recoverable from
this document.

## Guiding principles for future work on this workstream

- **Labels are truth**. If the annotators did not distinguish two things,
  the exporter does not invent a distinction. Applies to inline vs.
  standalone headings, italic block quotations vs. body text, and any
  other visual-but-unlabeled distinction.
- **Evaluation alignment is a design constraint, not a downstream
  concern**. Every choice in the exporter should be justified by how it
  affects a specific measurement in the scoring pass. Options that
  preserve optionality (markers over silent drops, comments over
  removal) are preferred when a measurement's cost is small and its
  future value uncertain.
- **Disclose validity gaps in the writeup rather than hide them.** The
  taxonomy-provenance concern, the FIDO asymmetry, and the aside token
  share are all worth stating in a Limitations section before a
  reviewer surfaces them.
- **Neutral third-person voice** in all documentation (per user
  convention). No self-narration; state findings and decisions
  directly.
