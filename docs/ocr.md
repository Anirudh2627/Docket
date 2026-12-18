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
