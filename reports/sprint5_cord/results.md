# Sprint 5 CORD v2 results

All numbers below come from `scripts/eval_real_split.py` and the machine-readable
files in `reports/sprint5_cord/runs/<run>/` (`summary.json`, `predictions.jsonl`,
`run_config.json`, `environment.json`). This is an exploratory real-dataset
evaluation, not a production benchmark.

## Runs and document counts

| Run | Official split | Documents | Sampling | Model / device |
|---|---|---|---|---|
| `dev_*` | CORD train (shard 0) | 24 | deterministic stride `floor(i*200/24)` | rule-based CPU; SmolVLM-500M XPU |
| `eval_*` | CORD validation | 30 | deterministic stride `floor(i*100/30)`, frozen before runs | rule-based CPU; SmolVLM-500M XPU |
| `validation_full_rule_based` | CORD validation | 100 | full official validation, OCR-only supplement | rule-based CPU |

The official CORD test split was not downloaded or accessed. The 300 prepared
documents are 200 official train + 100 official validation.

Common settings: Tesseract `eng`, PSM 3; IDR zero-decimal money policy;
`max_new_tokens=256`; greedy decoding; cached SmolVLM-500M-Instruct on Intel
Arc XPU (`torch 2.14.1+xpu`, `transformers 5.15.0`, Python 3.11.15); evidence-
gated routing policy with `required_fields=("total",)` and
`require_evidence=True`.

## Extraction

| Run | Exact docs | Micro field acc. | Macro field acc. | Missing (GT-present) | Hallucination (GT-absent) | Schema-valid |
|---|---|---|---|---|---|---|
| dev rule_based | 3/24 (0.125) | 0.6761 | 0.6742 | 45/52 (0.8654) | 0/90 (0.0000) | 24/24 |
| dev vlm_json | 0/24 | 0.6268 | 0.6244 | 51/52 (0.9808) | 1/90 (0.0111) | 1/24 |
| dev vlm_ocr_assisted | 0/24 | 0.6338 | 0.6316 | 52/52 (1.0000) | 0/90 (0.0000) | 19/24 |
| eval rule_based | 1/30 (0.0333) | 0.7000 | 0.7000 | 52/58 (0.8966) | 0/122 (0.0000) | 30/30 |
| eval vlm_json | 0/30 | 0.6778 | 0.6778 | 52/58 (0.8966) | 3/122 (0.0246) | 7/30 |
| eval vlm_ocr_assisted | 0/30 | 0.6889 | 0.6889 | 55/58 (0.9483) | 0/122 (0.0000) | 28/30 |
| validation_full rule_based | 6/100 (0.0600) | 0.6582 | — | 193/226 (0.8540) | 1/368 (0.0027) | 99/100 |

Notes:
- Micro/macro field accuracy includes `correct_absent` outcomes. Most CORD
  documents do not annotate tax/service/discount, so accuracy is high while
  recall is low. Precision/recall/F1 and missing rate are the better signals.
- `line_items` is mapped but skipped by the comparison harness.
- `currency` is skipped because CORD does not annotate it per document.

### Per-field results (held-out `eval`, 30 documents)

OCR-only (rule_based):

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 30 | 0.6000 | 1.0000 | 0.0769 | 0.1429 |
| tax | 30 | 0.6667 | 1.0000 | 0.0909 | 0.1667 |
| service_charge | 30 | 0.9333 | n/a | 0.0000 | n/a |
| discount_total | 30 | 0.9333 | n/a | 0.0000 | n/a |
| other_adjustments | 30 | 1.0000 | n/a | n/a | n/a |
| total | 30 | 0.0667 | 0.5000 | 0.0667 | 0.1176 |

Image-only VLM (`vlm_json`):

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 30 | 0.5000 | 0.0000 | 0.0000 | n/a |
| tax | 30 | 0.6000 | 0.0000 | 0.0000 | n/a |
| service_charge | 30 | 0.9333 | n/a | 0.0000 | n/a |
| discount_total | 30 | 0.9333 | n/a | 0.0000 | n/a |
| other_adjustments | 30 | 1.0000 | n/a | n/a | n/a |
| total | 30 | 0.1000 | 1.0000 | 0.1000 | 0.1818 |

OCR-assisted VLM (`vlm_ocr_assisted`):

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 30 | 0.5667 | 0.0000 | 0.0000 | n/a |
| tax | 30 | 0.6667 | 1.0000 | 0.0909 | 0.1667 |
| service_charge | 30 | 0.9333 | n/a | 0.0000 | n/a |
| discount_total | 30 | 0.9333 | n/a | 0.0000 | n/a |
| other_adjustments | 30 | 1.0000 | n/a | n/a | n/a |
| total | 30 | 0.0333 | 1.0000 | 0.0333 | 0.0645 |

## Evidence quality

| Run | Produced fields | Checked | Evidence match | Unsupported prediction rate | Assignment errors | OCR/VLM conflicts |
|---|---|---|---|---|---|---|
| dev rule_based | 8 | 8 | 1.0000 (8/8) | 0.0000 (0/8) | 0/8 | 0/8 |
| dev vlm_json | 2 | 0 | n/a (unchecked) | 0.0000 (0/2) | 0/2 | 0/2 |
| dev vlm_ocr_assisted | 0 | 0 | n/a | n/a | n/a | n/a |
| eval rule_based | 6 | 6 | 1.0000 (6/6) | 0.0000 (0/6) | 0/6 | 0/6 |
| eval vlm_json | 9 | 0 | n/a (unchecked) | 0.0000 (0/9) | 0/9 | 0/9 |
| eval vlm_ocr_assisted | 3 | 3 | 0.0000 (0/3) | 1.0000 (3/3) | 0/3 | 0/3 |
| validation_full rule_based | 35 | 35 | 1.0000 (35/35) | 0.0000 (0/35) | 0/35 | 0/35 |

"Produced fields" excludes skipped fields (`line_items`, unannotated fields)
and GT-unparseable fields. Image-only VLM values have `evidence_found=None`
(unchecked), which is never counted as verified. `evidence_match_rate` uses
only checked fields.

## Selective automation

Policy: accept a produced field only when validation status is acceptable and
`evidence_found=True`; `total` is required for document auto-approval.

| Run | Accepted fields | Precision | Error rate | Coverage of produced | Coverage of GT-present | Auto-approved docs | Auto-approved doc error rate |
|---|---|---|---|---|---|---|---|
| dev rule_based | 5 | 1.0000 | 0.0000 | 0.6250 | 0.7143 | 3 | 0.0000 (0/3) |
| dev vlm_json | 0 | n/a | n/a | 0.0000 | 0.0000 | 0 | n/a |
| dev vlm_ocr_assisted | 0 | n/a | n/a | 0.0000 | 0.0000 | 0 | n/a |
| eval rule_based | 6 | 0.6667 | 0.3333 | 1.0000 | 1.0000 | 4 | 0.7500 (3/4) |
| eval vlm_json | 0 | n/a | n/a | 0.0000 | 0.0000 | 0 | n/a |
| eval vlm_ocr_assisted | 0 | n/a | n/a | 0.0000 | 0.0000 | 0 | n/a |
| validation_full rule_based | 32 | 0.7188 | 0.2813 | 0.9143 | 0.9697 | 14 | 0.6429 (9/14) |

Risk-coverage curves (heuristic serving-time tiers, not calibrated) are in each
`summary.json` under `risk_coverage`. Example, eval rule_based: first 6 accepted
fields at 0.75 coverage and 1.0 risk 0; all 8 produced fields at 1.0 coverage
have risk 0.125. This curve does not use ground truth to order fields.

## Performance

| Run | Model load (s) | Latency mean / median / P95 (ms) | Peak RSS (MB) | Peak XPU (MB) |
|---|---|---|---|---|
| dev rule_based | n/a | 1215.77 / 875.87 / 3051.23 | 168.1 | n/a |
| dev vlm_json | 31.04 | 13489.18 / 15712.04 / 22386.64 | 7421.9 | 2967.7 |
| dev vlm_ocr_assisted | 26.48 | 20268.27 / 21973.90 / 35543.50 | 8119.4 | 2968.7 |
| eval rule_based | n/a | 1077.96 / 834.47 / 2872.81 | 172.7 | n/a |
| eval vlm_json | 30.95 | 15404.16 / 14970.93 / 24905.38 | 7040.9 | 2967.7 |
| eval vlm_ocr_assisted | 31.19 | 16180.28 / 16342.45 / 24892.68 | 8253.4 | 2968.8 |
| validation_full rule_based | n/a | 868.43 / 638.37 / 2646.81 | 173.3 | n/a |

Latency is wall-clock per document, including ingest, OCR (where applicable),
extraction, and validation. Peak RSS is process-wide for the run; peak XPU is
`torch.xpu.max_memory_allocated(0)` after model loading was reset. Model loading
is measured separately and excluded from per-document latency.

## Interpretation

1. **OCR-only is weak on real CORD photos.** Tesseract `eng` returned 0 lines
   on 6/24 development documents. On 30 eval documents it produced only 6 field
   values; total recall was 2/30.
2. **Both VLM approaches fail schema adherence.** SmolVLM-500M returned
   CORD-style `menu` JSON instead of Docket's eight-field schema for most
   documents. 5/24 dev and 2/30 eval documents failed on truncated/invalid JSON.
   On eval, image-only VLM had 9 produced fields (3 correct totals); OCR-assisted
   had only 3 scored produced fields, all unsupported by OCR evidence.
3. **Evidence grounding is not correctness.** OCR-only evidence match was 1.0,
   but 3/4 auto-approved eval documents had errors (e.g. OCR read `123,00` for
   `123,000` and `00` for `70000.00`). The evidence gate checks that a value is
   in the OCR text, not that the OCR text is right.
4. **The 30-document held-out subset is small.** It was fixed before runs and
   is reported exactly; it is not a full-dataset benchmark. The full validation
   OCR-only supplement (100 documents) shows the same low recall pattern.
