# Sprint 7 — OCR-first extraction and Qwen3-VL-2B integration

All new development experiments use **only the 24-document CORD development
subset** (official train shard 0, `dev` in
`reports/sprint5_cord/cord_split_manifest.json`). The frozen 30-document
held-out subset was not prepared, read or evaluated. The sealed CORD test
split and the SROIE test split were not accessed. Sprint 5 and Sprint 6
artifacts are unchanged.

These are development results on a small split, not generalization results.

## 1. Runs in this folder

All three runs were executed from clean commit
`bc556041b22045baa5108ec49228cd18bd34d2a2` (`dirty=False`), CPU Tesseract
5.4.0, Python 3.11.15, torch 2.14.1+xpu, transformers 5.15.0. Outputs were
staged in the gitignored `data/raw/cord-dev-runs/` directory and copied here;
`run_config.json` records that staging `out_dir`.

| Run | Backend | OCR configuration | Documents |
|---|---|---|---:|
| `runs/dev_ocr` | `ocr` (rule_based) | Original image, `eng`, candidate selection off | 24 dev |
| `runs/dev_ocr_preprocess` | `ocr_preprocess` (rule_based) | Runtime candidate selection, `eng+ind`, `data/tessdata` | 24 dev |
| `runs/dev_deterministic` | `deterministic` (new extractor) | Runtime candidate selection, `eng+ind`, `data/tessdata` | 24 dev |

Each run contains `run_config.json`, `summary.json`, `metrics.json`,
`environment.json`, `predictions.jsonl` and `report.md`. Console logs are in
`logs/`. To rerun the commands, use a new `--out-dir`; the evaluator refuses
to overwrite these existing non-empty directories unless `--overwrite` is
given.

No model-backend run exists for Sprint 7. `qwen3_vl`, `ocr_qwen3_vl`,
`smolvlm` and `ocr_smolvlm` are implemented and unit-tested with fake models,
but Qwen3-VL-2B was not downloaded or executed. No Qwen accuracy or XPU
compatibility claim is made.

## 2. Development metrics (denominators explicit)

Common denominators: 24 documents (all 24 exact-match scoreable); 52
GT-present CORD-annotated fields (subtotal 14, tax 10, total 24, plus 4 other
money fields); 142 all-slot outcomes including GT-absent slots.

| Metric | `dev_ocr` | `dev_ocr_preprocess` | `dev_deterministic` |
|---|---:|---:|---:|
| Exact-document accuracy | 3/24 = 0.1250 | 5/24 = 0.2083 | 6/24 = 0.2500 |
| GT-present field accuracy (micro) | 6/52 = 0.1154 | 9/52 = 0.1731 | 10/52 = 0.1923 |
| GT-present field recall (micro) | 6/52 = 0.1154 | 9/52 = 0.1731 | 10/52 = 0.1923 |
| Field precision (micro) | 6/7 = 0.8571 | 9/15 = 0.6000 | 10/19 = 0.5263 |
| Missing GT-present fields | 45 | 38 | 35 |
| Incorrect fields | 1 | 5 | 7 |
| False positives (GT-absent values produced) | 0 | 1 | 2 |
| All-slot accuracy (see warning below) | 96/142 = 0.6761 | 98/142 = 0.6901 | 98/142 = 0.6901 |
| Schema-valid documents | 24/24 | 23/24 | 24/24 |

All-slot accuracy counts GT-absent slots that stayed absent as correct. A
system that produces nothing can look good on this number (a zero-field
system scores 90/142 = 0.6338). Use GT-present accuracy/recall as the primary
extraction metrics.

### Per-field results (subtotal, tax, total)

| Field | Run | GT-present | Correct | Incorrect | Missed | False positive | GT-present accuracy | Precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| subtotal | `dev_ocr` | 14 | 3 | 0 | 11 | 0 | 0.2143 | 1.0000 |
| subtotal | `dev_ocr_preprocess` | 14 | 3 | 3 | 8 | 0 | 0.2143 | 0.5000 |
| subtotal | `dev_deterministic` | 14 | 3 | 3 | 8 | 0 | 0.2143 | 0.5000 |
| tax | `dev_ocr` | 10 | 0 | 0 | 10 | 0 | 0.0000 | n/a |
| tax | `dev_ocr_preprocess` | 10 | 0 | 0 | 10 | 0 | 0.0000 | n/a |
| tax | `dev_deterministic` | 10 | 0 | 2 | 8 | 0 | 0.0000 | 0.0000 |
| total | `dev_ocr` | 24 | 3 | 1 | 20 | 0 | 0.1250 | 0.7500 |
| total | `dev_ocr_preprocess` | 24 | 6 | 1 | 17 | 0 | 0.2500 | 0.8571 |
| total | `dev_deterministic` | 24 | 7 | 1 | 16 | 0 | 0.2917 | 0.8750 |

`n/a` means no value was produced for that field, so precision has no
denominator. It is not zero.

### Evidence and selective automation

| Metric | `dev_ocr` | `dev_ocr_preprocess` | `dev_deterministic` |
|---|---:|---:|---:|
| Produced fields | 8 | 16 | 20 |
| Evidence-supported candidates | 8 | 16 | 20 |
| Unsupported candidates | 0 | 0 | 0 |
| Unresolved candidates | 0 | 0 | 0 |
| Evidence match rate (checked fields) | 8/8 = 1.0000 | 16/16 = 1.0000 | 20/20 = 1.0000 |
| Accepted fields | 4 | 4 | 3 |
| Accepted-field precision | 4/4 = 1.0000 | 4/4 = 1.0000 | 3/3 = 1.0000 |
| GT-present field coverage | 4/52 = 0.0769 | 4/52 = 0.0769 | 3/52 = 0.0577 |
| Human-review rate | 22/24 = 0.9167 | 22/24 = 0.9167 | 23/24 = 0.9583 |
| Auto-approved documents | 2 | 2 | 1 |
| Auto-approved documents with error | 0 | 0 | 0 |
| Auto-approved document error rate | 0/2 = 0.0000 | 0/2 = 0.0000 | 0/1 = 0.0000 |

Evidence counts include every produced field (8, 16, 20); the summary's
`produced_fields` extraction count is one lower (7, 15, 19) because a
GT-unparseable field is excluded from that extraction denominator. This is
an existing reporting difference; both numbers are kept explicit in
`metrics.json`.

### Performance (CPU, Tesseract 5.4.0)

| Metric | `dev_ocr` | `dev_ocr_preprocess` | `dev_deterministic` |
|---|---:|---:|---:|
| Mean pipeline latency (ms) | 1215.46 | 4567.89 | 4458.29 |
| Median latency (ms) | 865.60 | 3105.73 | 3047.56 |
| P95 latency (ms) | 3041.12 | 14129.22 | 14706.91 |
| Model load time | n/a (no model) | n/a (no model) | n/a (no model) |
| Peak process RSS (MB) | 163.8 | 588.4 | 587.8 |
| Wall time, 24 docs (s) | 29.29 | 109.73 | 107.14 |
| Peak accelerator memory | n/a (CPU) | n/a (CPU) | n/a (CPU) |

Latency varies by machine load. The candidate-selection runs take roughly
3.5x longer because each image runs four OCR variants and keeps the
best-scoring one at runtime.

## 3. What the development numbers show

- Runtime-selected OCR preprocessing improved total correctness from 3/24 to
  6/24 and exact documents from 3/24 to 5/24 versus the original `eng` OCR
  baseline. It also produced more wrong values (5 incorrect, 1 false
  positive) and one schema-invalid document. More recovered text did not mean
  more reliable fields.
- The deterministic extractor improved total correctness to 7/24 and exact
  documents to 6/24. It also produced 7 incorrect and 2 false-positive
  values, so precision fell from 0.8571 to 0.5263. Better recall came with
  less reliable candidates.
- Conservative routing accepted only 3-4 fields per run at precision 1.000
  and auto-approved 1-2 error-free documents. It did not turn higher raw
  field counts into unsafe automation. Coverage remains very low (5.8-7.7%
  of GT-present fields).
- No run produced a correct tax value. OCR and the deterministic extractor
  still miss or misread most tax lines on these photographed receipts.

## 4. Not executed / not claimed

- Qwen3-VL-2B was not downloaded. No pretrained Qwen inference was run on
  XPU or CPU. XPU compatibility is unverified.
- No SmolVLM Sprint 7 run was executed. The existing SmolVLM backend remains
  in place and unit-tested.
- The held-out 30-document evaluation was not run. Its command is documented
  in `docs/sprint7.md`.
- The sealed CORD test split and SROIE test split were not accessed.
