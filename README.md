# Textbook layout dataset

The repository of textbooks relied on for this analysis consists of 12,726
chapter PDFs across 559 deduplicated titles. Stratified sampling across 15
subject strata selected N = 150 chapter excerpts, of which N = 147 met the
minimum page requirement after excerpting. All 147 were run through
PPDocLayout-v3 machine layout detection (1,414 pages total), after which
human review narrowed the set to N = 72 books / 684 pages matching the
targeted textbook layout style.

To assist with annotating the remaining 684 pages, a VLM (Gemini 3.5 Flash)
was tasked with label & reading order corrections before export to LabelMe 
format; 9 pages (1 whole book) were dropped at export for
having no detected regions, leaving 675 pages / 71 books for human
annotation. The labeled dataset of LabelMe JSON + PNG is available in
`data/annotation/labelme_dataset/` and normalized json for markdown export
in `data/json_normalized`

Final export to markdown relied on Google Vision API to process the individual bounding box crops after experiencing issues using local OCR models which require adjustments to accommodate a mix of single and multiline crops.