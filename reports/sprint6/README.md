# Sprint 6 — OCR reliability, VLM schema adherence and numeric validation

All new experiments use **only the 24-document development subset** (official
CORD train shard 0). The frozen 30-document held-out comparison subset was not
used, and the official CORD test split remains sealed. Sprint 5 results in
`reports/sprint5_cord/` are unchanged. These are development results, not
generalization results.

## Runs in this folder

| Run | Purpose | Documents |
|---|---|---:|
| `runs/dev_rule_based_numeric_v2` | Original OCR + new numeric validation/gating, default routing policy | 24 dev |
| `runs/dev_rule_based_threshold_eng_ind_v2` | Threshold OCR + `eng+ind` + new numeric validation + warning-blocking policy | 24 dev |
| `runs/dev_vlm_json_strict_flat` | Image-only SmolVLM-500M with short strict-flat prompt | 24 dev |
| `runs/dev_vlm_ocr_assisted_threshold_eng_ind` | OCR-assisted SmolVLM-500M with threshold OCR + `eng+ind` | 24 dev |

Each run has `summary.json`, `predictions.jsonl`, `run_config.json`,
`environment.json` and `report.md`.

## 1. OCR preprocessing and language data (dev, 24 docs)

Full table and discussion: `docs/ocr.md`;
artifacts: `reports/sprint6_ocr/ocr_preprocess_dev*.json`.

- Original `eng`: 18/24 docs with text, CER 0.7912, WER 1.1232, money fields
  6/48, total 3/24, mean OCR latency 843 ms.
- Best character quality: `autocontrast_eng_ind` — 19/24 docs, CER 0.7032,
  WER 0.9094, but only 4/48 money fields and 2/24 totals.
- Best field yield: `threshold_eng_ind` — 24/24 docs with text, CER 1.0708,
  WER 1.9160, 8/48 money fields and 5/24 totals. It also produced 3 wrong
  subtotals, so more text did **not** mean better reliability.
- Deskew hurt (12/24 docs with text, 1/48 money fields). Denoise and upscale
  did not improve field accuracy.
- Indonesian language data (`eng+ind` on original image) gave 7/48 money and
  4/24 totals vs 6/48 and 3/24 for `eng`, with similar CER/WER. It is
  available via `TesseractConfig(lang="eng+ind", tessdata_dir=...)`; data is
  local and gitignored.

## 2. VLM schema adherence (dev)

Probe artifact: `reports/sprint6_vlm/schema_probe_dev.json` (2 dev docs).

- Baseline prompt on `cord_train_s0_00000` produced truncated CORD-style
  `menu` JSON. `cord_train_s0_00008` produced valid `menu` JSON with no Docket
  fields.
- Short `strict_flat` prompt stopped `menu` output on doc 00000 (returned
  `sub_total`, `service`, `tax`, `total`) but doc 00008 still returned a
  `menu` object. Total-only JSON prompt still returned `menu` on doc 00000.
- Plain text total-only prompt returned the printed totals on both docs
  (`1,591,600.` and `36.000.`) in ~4–5 s. This is a field-by-field signal, not
  a full extractor.
- Full dev run with `strict_flat`: **0/24 exact**, 10/24 pipeline failures
  (vs 5/24 for baseline prompt in Sprint 5), schema-valid 1/24, 4 produced
  fields (1 correct tax, 1 correct total, 1 wrong total, 1 false-positive
  subtotal), accepted fields 0. The prompt change alone did not fix schema
  adherence; malformed keys and truncated/non-JSON outputs increased.
- OCR-assisted VLM with threshold OCR + `eng+ind`: **0/24 exact**, 4/24
  pipeline failures, schema-valid 20/24, but **0 produced fields** (52/52
  GT-present fields missed) and 0 accepted fields. The OCR text did not stop
  the model from returning menu-shaped or empty outputs.

## 3. Numeric validation

Implemented `assess_numeric_validation` with explicit `valid`, `invalid`,
`uncertain`, `insufficient_evidence` outcomes, plus zero-total, negative,
ambiguous-raw-value, date-plausibility, tolerance and arithmetic checks. Fixed
IDR parsing so `123,00` is rejected instead of silently becoming `123`.
Details: `docs/numeric_validation.md`. Regression tests cover Indonesian
formatting, commas/dots, conflicting totals, zero totals, ambiguous values,
date plausibility and routing gates.

## 4. Development metrics (denominators explicit)

| Run | Exact docs | Micro field acc. | GT-present money fields | Missing (GT-present) | Produced fields | Schema valid |
|---|---:|---:|---:|---:|---:|---:|
| Sprint 5 dev rule_based (old gate) | 3/24 | 0.6761 | — | 45/52 | 8 | 24/24 |
| Original OCR + new numeric gate | 3/24 | 0.6761 | 6/48 subtotal/tax/total | 45/52 (all fields) | 8 | 24/24 |
| Threshold + eng+ind + new gate | 4/24 | 0.6831 | 8/48 subtotal/tax/total | 39/52 (all fields) | 15 | 24/24 |
| Image-only VLM strict_flat | 0/24 | 0.6408 | 2/49 | 49/52 (all fields) | 4 | 1/24 |
| OCR-assisted VLM + threshold OCR | 0/24 | 0.6338 | 0/48 | 52/52 (all fields) | 0 | 20/24 |

Note: micro field accuracy includes `correct_absent` outcomes; the VLM table
is not directly comparable to the OCR-only micro score because most VLM fields
are missing. Per-field counts for the VLM runs are in `summary.json` and the
final table below.

### Per-field counts (dev)

Original OCR + new numeric gate:

| Field | GT-present slots | Correct | Incorrect | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| subtotal | 14 | 3 | 0 | 11 | 1.0000 | 0.2143 | 0.3529 |
| tax | 10 | 0 | 0 | 10 | n/a | 0.0000 | n/a |
| total | 24 | 3 | 1 | 20 | 0.7500 | 0.1250 | 0.2143 |

Threshold + `eng+ind` + new gate:

| Field | GT-present slots | Correct | Incorrect | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| subtotal | 14 | 3 | 3 | 8 | 0.5000 | 0.2143 | 0.3000 |
| tax | 10 | 0 | 0 | 10 | n/a | 0.0000 | n/a |
| total | 24 | 5 | 1 | 18 | 0.8333 | 0.2083 | 0.3333 |

Image-only VLM strict_flat: subtotal 0 correct, 1 false positive, 14 missed
(1 GT-unparseable); tax 1 correct, 9 missed (1 GT-unparseable); total 1
correct, 1 incorrect, 22 missed. Total denominator 24; subtotal/tax denominator
23 scoreable. Exact-doc denominator 24 (2 docs have GT-unparseable fields).

## 5. Selective automation and routing (dev only)

Policy: accept a field only when its status is acceptable, evidence is
grounded (`require_evidence=True`), and no blocking error/warning applies.
Money fields are promoted to `VALIDATED` only when arithmetic is valid; a
missing subtotal/total-comparison leaves `insufficient_evidence`.

| Run | Accepted fields | Correct | Precision | Auto-approved docs | Auto-approved docs with error | Human-review rate |
|---|---:|---:|---:|---:|---:|---:|
| Sprint 5 dev rule_based (old) | 5 | 5 | 1.000 | 3 | 0 | 0.875 |
| Original OCR + new numeric gate | 4 | 4 | 1.000 | 2 | 0 | 0.917 |
| Threshold + eng+ind + new gate | 0 | 0 | n/a | 0 | n/a | 1.000 |
| Image-only VLM strict_flat | 0 | 0 | n/a | 0 | n/a | 0.583 (10 failed + 14 review) |
| OCR-assisted VLM + threshold OCR | 0 | 0 | n/a | 0 | n/a | 0.833 (4 failed + 20 review) |

Interpretation:

- The new gate removed the one total-only dev acceptance (`00058`) and the
  wrong `0` total on `00108` was already blocked by `zero_total`; precision
  stayed 1.000 while coverage fell from 5 to 4 accepted fields.
- Threshold OCR produced more fields (15) but 4 of the 8 money/serious fields
  were wrong; with numeric support absent, all 15 fields stayed unaccepted
  (coverage 0). This is the honest outcome: OCR detection + evidence match +
  parser success were not enough to auto-accept.
- Heuristic risk-coverage tiers in `summary.json` order all produced fields
  from safest to riskiest; they are **not** the routing gate and not a
  calibrated correctness probability. Under the actual gate, threshold OCR has
  zero accepted fields.

## 6. Latency and memory (dev)

| Run | Mean / median / P95 latency (ms) | Peak RSS (MB) | Peak XPU (MB) |
|---|---|---:|---:|
| Original OCR + new gate | 1105.6 / 694.8 / 3074.1 | 162.8 | n/a |
| Threshold + eng+ind + new gate | 1523.6 / 910.1 / 2957.4 | 577.7 | n/a |
| Image-only VLM strict_flat | 11796.7 / 15713.0 / 28363.0 | 8598.3 | 2966.7 |
| OCR-assisted VLM + threshold OCR | 26103.3 / 26076.3 / 56981.0 | 7548.6 | 2968.8 |

VLM model load was 24.3 s for both VLM runs. Latency includes ingest, OCR
(where used), extraction and validation; model load is separate. VLM numbers
include failed generations (10 on strict_flat, 4 on OCR-assisted); failure
handling still consumed generation time. OCR-assisted stage means: OCR
1594.3 ms, extract 29388.4 ms (n=20 completed).

## 7. Alternative model comparison

Metadata checked against the Hugging Face API on 2026-12-18; no new model was
downloaded. Full table: `docs/models.md`.

| Candidate | Params | License | Weights size | XPU status | Decision |
|---|---:|---|---:|---|---|
| SmolVLM-500M-Instruct | 507 M | Apache-2.0 | 1.02 GB BF16 | Verified (~2.97 GB peak XPU) | Keep baseline |
| SmolVLM2-2.2B-Instruct | 2.25 B | Apache-2.0 | 8.99 GB | Not run | Too large for observed XPU budget without quantization |
| Qwen3-VL-2B-Instruct | 2.13 B | Apache-2.0 | 4.26 GB BF16 | Not verified | Best pilot candidate, but bf16 weights alone are near the 4.29 GB adapter budget |
| Qwen2.5-VL-3B-Instruct | 3.75 B | Qwen Research (non-commercial) | 7.51 GB BF16 | Not verified | Rejected: license and size |
| Moondream2 | 1.93 B | Apache-2.0 | 3.85 GB BF16 | Not verified | Needs a new runtime adapter; schema adherence untested |

No additional candidate was selected for a controlled pilot because none was
verified to fit the local XPU budget with its runtime overhead.

## 8. Remaining blockers

1. **SmolVLM-500M schema adherence remains the main blocker.** Short prompts
   and flat schemas reduce `menu` output on some documents but not reliably.
   A larger document-capable model or constrained decoding is needed; no new
   model was downloaded because no candidate was verified to fit the XPU
   budget.
2. **OCR quality is still low on CORD photos.** Threshold recovers text but
   produces wrong characters/amounts. Preprocessing alone did not solve this.
3. **Most CORD receipts lack subtotal/tax**, so arithmetic cannot verify the
   total. Conservative routing correctly sends them to review, leaving
   automation coverage at or near zero on the threshold run.
4. **No calibrated correctness model for VLM/OCR outputs on CORD.** Confidence
   scores remain heuristics and are kept distinct from calibrated probability.
