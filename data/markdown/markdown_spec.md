# Ground-truth Markdown export specification

Companion to the normalized ground-truth regions in `data/json_normalized/`.
Defines how each labeled region is emitted as markdown so pipeline outputs
(Docling PP-DocLayout, Opendataloader-PDF, DAISY FIDO after HTML→MD conversion,
etc.) can be scored against a shared reference.

## Scope

The exported markdown is a scoreable ground-truth artifact for four properties:

1. **Text-block presence.** Every scoreable region contributes its text to the
   markdown; missing text is a pipeline error, extra text is a pipeline error.
2. **Semantic role.** Each region's markdown construct encodes its accessibility
   role (heading, paragraph, aside, caption, figure, footnote, table cell).
3. **Reading order.** Emission order matches the annotated reading order; a
   pipeline's reading-order error is measurable as edit distance / Kendall's tau
   between its markdown block sequence and the ground truth's.
4. **Artifact separation.** Running headers, footers, and page numbers are
   dropped from the main content stream, matching WCAG / PDF/UA conventions for
   accessible content extraction.

**Explicit non-goals**: content fidelity of formulas, table cell structure,
blockquote fidelity for unlabeled italics, inline-heading detection, and
heading-level inference beyond `doc_title` vs `paragraph_title`. Every one of
these would require either a heuristic or an annotation the dataset does not
carry.

## Guiding principles

- **Labels are ground truth.** If the annotators did not distinguish two things
  (e.g. h2 vs h3 subheadings, inline vs standalone headings, italic quotations
  vs body text), the exporter does not invent a distinction. Fabricated
  structure biases scoring toward pipelines that share our fabrication.
- **One construct per label.** Every occurrence of a label emits the same
  markdown construct. No conditional rendering based on geometry.
- **Text comes from image-space Google Cloud Vision crops, not the PDF text
  stream.** The Vision API `text_detection` runs on per-fragment bbox crops of
  the 144-DPI page render PNG, authenticated via Application Default
  Credentials. PaddleOCR and PyMuPDF PDF clipping remain available as
  verification paths but were not selected as the primary engine (see
  `plan.md` — PyMuPDF: residual control characters, un-stitched hyphenation,
  content-stream-order mismatches). Scale for PyMuPDF is computed per-file
  from `image_width` / `image_height` vs `page.rect`.
- **The unit of stitching is the region, not the page.** Cross-page
  continuations are detected via the region-level `continues_to_next_page` /
  `continued_from_prev_page` boolean flags written by `normalize_reading_order.py`.
  Fragments within a region concatenate in `order`.

## Label → Markdown mapping

Counts are from the survey across all 675 normalized pages
(`data/json_normalized/*.gt.json`).

**Scope note**: this spec targets text-only extraction for the aside-preservation
and reading-order research questions. Image crops, LaTeX formula formatting, and
table cell structure are outside scope (see `plan.md` — Scope reduction). Labels
that previously called for media links or LaTeX delimiters now emit opaque role
markers or are dropped per the decisions recorded below.

| Label              | Count | Markdown construct                    | Content stream? |
|--------------------|------:|---------------------------------------|:---------------:|
| `doc_title`        |    12 | `# Title`                             | yes             |
| `paragraph_title`  |  1675 | `## Title`                            | yes             |
| `text`             |  4045 | Paragraph (blank-line separated)      | yes             |
| `aside_text`       |  1749 | Blockquote (`> body`)                 | yes             |
| `figure_title`     |   827 | `[CAPTION]` marker, no text extracted | yes (marker)    |
| `footnote`         |    62 | Paragraph at reading-order position   | yes             |
| `content`          |    13 | Paragraph                             | yes             |
| `abstract`         |     0 | Paragraph                             | yes             |
| `reference`        |     0 | Paragraph per entry                   | yes             |
| `reference_content`|     0 | Paragraph                             | yes             |
| `algorithm`        |     0 | Paragraph                             | yes             |
| `vertical_text`    |     0 | Paragraph                             | yes             |
| `image`            |   733 | `[IMAGE]` marker, no crop             | yes (marker)    |
| `chart`            |    25 | `[CHART]` marker, no crop             | yes (marker)    |
| `header_image`     |     6 | `[IMAGE]` marker, no crop             | yes (marker)    |
| `table`            |   139 | `[TABLE]` marker, no text extracted   | yes (marker)    |
| `display_formula`  |    66 | `[FORMULA]` marker, no LaTeX          | yes (marker)    |
| `header`           |   566 | *(dropped — WCAG artifact)*           | no              |
| `footer`           |   280 | *(dropped — WCAG artifact)*           | no              |
| `number`           |   621 | *(dropped — page number, WCAG artifact)* | no           |
| `vision_footnote`  |   194 | *(dropped — caption bound to excluded media)* | no      |
| `inline_formula`   |    19 | *(dropped — bbox overlaps parent region, artifacts extraction)* | no |

Labels with count 0 appear in `region_text.TEXT_ELIGIBLE_LABELS` but were not
observed in this dataset; the mapping is provided so the exporter never faces
an unmapped label.

## Special constructs

### Compound aside (fragment `eop=97`)

The paragraph_title fragment marked `eop=97` is the aside's heading. Emit the
whole region as a blockquote with the title bolded on the first line:

```
> **Government in the Sunshine Act**
> A law that requires all committee-directed federal agencies to conduct their
> business regularly in public sessions.
```

18 regions across the dataset. Detected via the region normalizer, which
already merges these into a single `aside_text` logical region and preserves the
title fragment; the exporter reads the fragment with `eop=97` for the title text.

### Cross-page continuation (`eop=98` / `eop=99`)

The book-level exporter walks pages in filename order. When a region on page N
has `continues_to_next_page: true`, its text is buffered; the first region on
page N+1 with `continued_from_prev_page: true` **and the same label** appends
its text to the buffer, and the joined block emits as a single markdown
paragraph. If the labels do not match at the boundary, both regions emit
separately and a warning is logged.

By construction (per `validate_reading_order.py`) `eop=98` is the last flow
region of its label on its page and `eop=99` is the first — pairing by label at
the page boundary is unambiguous.

### Multi-fragment regions

Within a region, fragments concatenate in ascending `order`. Their extracted
text is joined with a single space, then normalized (`re.sub(r"\s+", " ")`).
Trivial for 92% of regions (single fragment); matters for the 6% with column
wraps and the 0.7% with 3+ fragments.

### Media directory

Media cropping is out of scope for this text-only artifact. `[IMAGE]`, `[CHART]`,
`[TABLE]`, and `[FORMULA]` markers occupy the reading-order position of their
region but contain no extracted content. The `media/` directory described in
earlier versions of this spec is not produced.

### Page boundary markers

Each source page starts with an HTML comment `<!-- page NNNN -->` on its own
line. The comment does not affect text-presence or reading-order scoring
(comments are stripped by any downstream parser) but preserves diagnostic
information about which page each block came from.

## Output layout

For each `sample_id` in the manifest:

```
data/markdown/
  <sample_id>.md
  media/<sample_id>/
    p0000_r05.png
    p0000_r11.png
    p0001_r01.png
    ...
```

One markdown file per book (chapter excerpt). Media in a per-book subdirectory
of `data/markdown/media/` so paths in the markdown are stable
(`media/<sample_id>/pNNNN_rNN.png`, relative to the markdown file).

## Known limitations

- **Heading levels are flat.** All `paragraph_title` regions emit as `##`,
  regardless of visual size. The dataset does not distinguish section from
  subsection headings. Pipelines that emit correct h3/h4 nesting from font-size
  cues will diff against our flat h2 GT; this is a dataset limitation, not a
  pipeline error, and should be reported separately at analysis time.
- **Inline headings are not distinguished.** A `paragraph_title` that visually
  reads as `**Lead.** body...` inline is emitted as `## Lead.` on its own line,
  identical to a standalone heading. See survey: 542 title→aside_text and 944
  title→text adjacencies where inline treatment might be visually appropriate
  but was not labeled as such.
- **Blockquotes for uncoded italics.** Genuine block quotations set as
  indented italic (e.g. the Kant quote on Cosmic Perspective p.1) are labeled
  plain `text` by the annotators. They emit as body paragraphs, not
  blockquotes. `>` is reserved for `aside_text`.
- **Table internal structure is not represented.** `table` regions emit a
  `[TABLE]` marker; no text is extracted. Row/cell semantics are not
  recovered. 139 regions across the dataset. Table structure evaluation, per
  Kumar et al. (ASSETS '25), should be a separate criterion.
- **Media not cropped.** `image`, `chart`, `header_image` emit role markers only;
  no image files are written. Alt-text generation is out of scope for this artifact.
- **Cross-page pairing assumes label match.** If a page N region says
  `continues_to_next_page` but page N+1's leading region of the same label is
  missing (e.g. a validator warning was ignored), both emit as separate blocks
  and a warning is logged. This has not been observed in the 305/318
  continuation pairs but the exporter handles the case defensively.
