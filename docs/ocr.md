# OCR architecture and preprocessing (Sprint 6)

The OCR stage turns page images into normalized `OcrDocument` lines
(`app/ingestion/ocr/`). Tesseract is the only engine. It runs on CPU and is
configured separately from extraction.

## Pipeline

1. `ingest_document` validates the image/PDF and renders pages.
2. `run_ocr` opens each page as RGB and calls `engine.ocr_page`.
3. `TesseractOcrEngine` optionally preprocesses the page with
   `app/ingestion/ocr/preprocess.py`, then calls `pytesseract.image_to_data`.
4. TSV word rows are grouped into lines with pixel boxes and 0..1 confidence.
5. The extractor consumes the `OcrDocument`; preprocessing is never mixed
   into extraction rules.

## Configurable preprocessing

`PreprocessConfig` applies stages in order. Stages are independent and can be
combined:

| Stage | Operation | Notes |
|---|---|---|
| `grayscale` | RGB to 8-bit luminance | Usually needed before contrast/threshold |
| `autocontrast` | 1% cutoff contrast stretch | Best CER/WER in the development sweep |
| `denoise` | 3x3 median filter | Reduced text availability on CORD |
| `upscale` | LANCZOS resize (`upscale_factor`) | More lines, not better accuracy |
| `threshold` | Adaptive local-mean threshold via NumPy integral image | Recovered text on all 24 dev docs, but more garbage characters |
| `deskew` | Small-angle rotation by row-projection sharpness | Hurt CORD dev results; not recommended as a default |

`TesseractConfig` accepts `preprocess_stages`, `upscale_factor`,
`threshold_block`, `threshold_offset`, `deskew_limit_deg`,
`deskew_step_deg`, `tessdata_dir`, `lang` and `psm`. The run record stores
these settings in `engine_config`.

Perspective correction is **not** implemented. Reliable receipt-corner
detection without a learned model was not justified by the Sprint 5 failure
analysis; a caller with reliable corners can rectify the image before OCR.

### Language data

Tesseract ships with `eng` and `osd` on the development machine. Indonesian
`ind.traineddata` (tessdata_fast) was downloaded to the local, gitignored
`data/tessdata/` directory together with copied `eng.traineddata` and
`osd.traineddata`. The engine passes the directory through `TESSDATA_PREFIX`
because pytesseract keeps quotes literally on Windows when given
`--tessdata-dir`. The language data is not committed.

## Development-only CORD sweep (24 documents)

Data: only the pre-registered 24-document development subset from
`reports/sprint5_cord/cord_split_manifest.json` (official CORD train shard 0).
The frozen 30-document held-out subset was not accessed. CER/WER use CORD
`valid_line` word text; text is casefolded and whitespace-normalized.
Money fields are subtotal/tax/total only (48 GT-present slots). CORD does not
annotate dates, so date accuracy is not available; produced dates are
reported in the JSON artifact.

| Variant | Lang | Stages | Text docs | CER | WER | Money fields | Total | Latency mean (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| original_eng | eng | original | 18/24 | 0.7912 | 1.1232 | 6/48 | 3/24 | 843.0 |
| grayscale_eng | eng | grayscale | 18/24 | 0.7270 | 0.9247 | 4/48 | 2/24 | 596.1 |
| autocontrast_eng | eng | grayscale, autocontrast | 19/24 | 0.7091 | 0.9048 | 3/48 | 2/24 | 598.4 |
| denoise_eng | eng | grayscale, denoise | 17/24 | 0.7338 | 0.9734 | 3/48 | 1/24 | 877.7 |
| upscale_eng | eng | grayscale, upscale | 21/24 | 0.7798 | 1.1553 | 3/48 | 2/24 | 1166.0 |
| threshold_eng | eng | grayscale, threshold | 24/24 | 1.1131 | 1.8970 | 7/48 | 4/24 | 1361.5 |
| deskew_eng | eng | grayscale, deskew | 12/24 | 0.8091 | 0.9517 | 1/48 | 0/24 | 440.9 |
| contrast_upscale_eng | eng | grayscale, autocontrast, upscale | 18/24 | 0.7776 | 1.1031 | 3/48 | 2/24 | 1058.8 |
| original_eng_ind | eng+ind | original | 18/24 | 0.7928 | 1.1368 | 7/48 | 4/24 | 1069.8 |
| contrast_upscale_eng_ind | eng+ind | grayscale, autocontrast, upscale | 18/24 | 0.8013 | 1.1486 | 4/48 | 2/24 | 1131.8 |
| original_ind | ind | original | 18/24 | 0.8172 | 1.1823 | 6/48 | 4/24 | 937.0 |
| threshold_eng_ind | eng+ind | grayscale, threshold | 24/24 | 1.0708 | 1.9160 | 8/48 | 5/24 | 1156.9 |
| autocontrast_eng_ind | eng+ind | grayscale, autocontrast | 19/24 | 0.7032 | 0.9094 | 4/48 | 2/24 | 636.3 |

### What the numbers say

- **No method improves both text quality and field accuracy.** Autocontrast
  gives the best CER/WER (0.7032/0.9094 with `eng+ind`) but fewer correct
  money fields than the original. Adaptive threshold recovers text on all 24
  documents and gives the highest money-field and total counts (8/48, 5/24),
  but CER/WER get worse because it also produces more false characters.
- **Grayscale alone improves CER/WER** at lower latency, but does not improve
  field extraction. Upscaling recovers text on more documents but is not more
  accurate. Denoise and deskew hurt.
- **Indonesian data gives a small field-level gain** on the original image
  (7/48 and 4/24 vs 6/48 and 3/24 with `eng`), with similar CER/WER. It is
  useful as an available language option, not a proven improvement.
- The sweep is small (24 documents). A single field difference is one
  document. These are development observations, not generalization results.

Artifacts: `reports/sprint6_ocr/ocr_preprocess_dev.json` and
`ocr_preprocess_dev_extra.json`. Reproduce with
`python scripts/eval_ocr_preprocess_dev.py --out ...`.

## Known limitations

- Tesseract still misreads many CORD thermal/photographed receipts; cleaner
  pixels do not guarantee correct characters.
- Coordinates from a preprocessed page refer to the preprocessed image; OCR
  evidence uses text, not pixel boxes, for grounding.
- Language data must be provisioned locally and is not shipped in Git.

## Sprint 7: runtime-selected preprocessing, line cleanup and provenance

`app/ingestion/ocr/preprocess.py` now supports `orientation` (landscape to
portrait rotation) and `crop_receipt` (heuristic receipt-region detection with
a configurable margin) in addition to the earlier stages. Uniform or
unreliable images fall back to no crop or no rotation; arbitrary upside-down
text and perspective correction are not handled. Each preprocessing result
records `input_size`, `output_size`, `crop_box`, `rotation_deg`,
`deskew_angle_deg` and `coordinate_mapping`. `map_box_to_source` maps a box
back through the recorded scale, crop and rotation. In `OcrPage`, boxes are
in the coordinate space of the chosen candidate; the stored mapping lets a
caller convert them to source-image coordinates.

### Candidate selection (runtime only)

With `TesseractConfig(candidate_selection=True)`, the engine runs four
candidate inputs one at a time and keeps the highest-scoring page:

| Candidate | Stages |
|---|---|
| `original` | none |
| `autocontrast` | grayscale, autocontrast |
| `threshold` | grayscale, threshold |
| `upscale` | grayscale, upscale (factor 1.5) |

Denoise and deskew are excluded from the default candidates because Sprint 6
dev results showed they hurt. The engine records every candidate's signals,
score, stages and preprocessing metadata in `page.preprocess`, and records
the winner name and candidate duration. Ties keep the simpler, earlier
variant. `ocr_preprocess`, `deterministic`, `ocr_smolvlm`, `ocr_qwen3_vl`
and `fusion` evaluator backends enable candidate selection by default; the
original `ocr` baseline leaves it off unless `--ocr-candidate-selection` is
passed. When candidate selection chooses a processed page, the original-image
OCR page is kept in `OcrDocument.original_pages` for comparison during
fusion. `original_pages` is runtime-only and excluded from serialization
(`exclude=True`), so saved OCR documents do not contain duplicate original
OCR text.

Runtime quality signals (`ocr_quality_signals`, `quality_score`):

- mean word confidence when Tesseract provides it;
- meaningful line count;
- alphanumeric ratio and noise-character ratio;
- amount-like and date-like token counts;
- duplicate-line ratio;
- explicit empty-output flag.

**Limitations.** The quality score is a heuristic ranking signal for choosing
among candidate images. It is not a probability of extraction correctness,
and it is not calibrated. Selection never uses ground-truth text. Lower OCR
character error does not guarantee better financial extraction, as the
Sprint 6 sweep and the Sprint 7 dev runs both show. Only a small candidate
set is run, and the pipeline does not keep multiple full-size candidate
images after scoring; peak RSS for candidate selection on the dev set was
about 588 MB versus 164 MB for the original OCR run.

### Line cleanup and boxes

TSV rows are still grouped by `(block_num, par_num, line_num)` into lines
with pixel boxes and words. After grouping, `sort_reading_order` orders lines
by top coordinate then left coordinate, and `dedupe_lines` removes
near-duplicate lines with overlapping boxes while keeping separate repeated
lines. Both are in `app/ingestion/ocr/base.py`; `assemble_lines` in the
Tesseract adapter preserves word text, box and `0..1` confidence (or `None`
when Tesseract reports `-1`). Text and boxes are carried into OCR evidence and
deterministic extraction provenance.

Reproduce the Sprint 7 OCR-only dev runs: see `docs/sprint7.md` and
`reports/sprint7/README.md`. Those runs used Tesseract 5.4.0 on CPU and the
24-document dev subset only.
