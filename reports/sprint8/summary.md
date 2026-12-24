# Sprint 8 calibration experiment — summary

Full report: `reports/sprint8/calibration_experiment.md`.

## Verdict

The CORD-trained estimator ranks field correctness better than all three baselines on validation and better than status/SROIE on eval. It is **not** an automation-safe gate at the 5% accepted-error target. The frozen threshold (0.64) gave 11.6% accepted-field error on validation (86 accepted fields) and 33.3% on eval (27 accepted fields). No acceptable operating point at 5% was demonstrated: the target was also missed on calibration cross-fitted scores (28.6% at 21 accepted). ECE10 is 0.088 (validation) and 0.105 (eval), so the score is a risk score, not a demonstrated calibrated probability.

## Partitions (5 pooled backends, 12 field slots per document-run)

| Partition | Documents | Rows | Eligible rows | Eligible docs | Positive labels | Negative labels |
|---|---:|---:|---:|---:|---:|---:|
| train | 123 | 7,380 | 900 | 123 | 580 | 320 |
| calibration | 53 | 3,180 | 359 | 53 | 211 | 148 |
| validation | 70 | 4,200 | 509 | 69 | 330 | 179 |
| eval | 30 | 1,800 | 209 | 30 | 113 | 96 |

Eligible rows split by outcome: validation 330 correct / 95 incorrect / 84 false positive; eval 113 / 38 / 58; training dataset 791 correct / 241 incorrect / 227 false positive (train 580/320 positive/negative labels; calibration 211/148). `extracted_invalid` is retained (validation 2, eval 6) with automation-safe 0.

## Discrimination and calibration (same eligible rows)

| Partition | Source | Brier | ECE10 | Bins | AUROC | AP |
|---|---|---:|---:|---:|---:|---:|
| calibration (cross-fitted) | estimator | 0.199 | 0.083 | 10 | 0.718 | 0.755 |
| calibration | ocr_confidence | 0.293 | 0.217 | 8 | 0.433 | 0.575 |
| calibration | status_validated | 0.493 | 0.493 | 2 | 0.552 | 0.614 |
| calibration | sroie_model | 0.553 | 0.534 | 9 | 0.390 | 0.525 |
| validation | estimator | 0.154 | 0.088 | 10 | 0.825 | 0.881 |
| validation | ocr_confidence | 0.241 | 0.161 | 7 | 0.561 | 0.711 |
| validation | status_validated | 0.448 | 0.448 | 2 | 0.616 | 0.773 |
| validation | sroie_model | 0.494 | 0.470 | 9 | 0.519 | 0.676 |
| eval | estimator | 0.220 | 0.105 | 10 | 0.733 | 0.767 |
| eval | ocr_confidence | 0.257 | 0.091 | 6 | 0.562 | 0.611 |
| eval | status_validated | 0.450 | 0.450 | 2 | 0.570 | 0.648 |
| eval | sroie_model | 0.426 | 0.406 | 9 | 0.554 | 0.590 |

Paired document-level bootstrap (2000 resamples, seed 20261212):
- Validation: estimator minus baseline 95% CIs exclude 0 on all four metrics against all three baselines.
- Eval: CIs exclude 0 against status_validated (4/4) and sroie_model (4/4); against ocr_confidence only AUROC (+0.171 [0.023, 0.345]) and AP (+0.156 [0.019, 0.358]) exclude 0 (Brier -0.037 [-0.096, 0.025], ECE +0.014 [-0.088, 0.106] do not). OCR confidence has lower ECE on eval (0.091 vs 0.105) but worse Brier and discrimination.

## Selective automation (frozen thresholds, `require_evidence=True`)

| Partition | Source | Threshold | Accepted fields | Coverage | Accepted error (95% CI) | Auto docs | Auto doc error |
|---|---|---:|---:|---:|---|---:|---|
| validation | estimator | 0.64 | 86 | 0.169 | 0.116 [0.026, 0.246] | 13/350 | 0.231 |
| validation | ocr_confidence | 0.90 | 73 | 0.143 | 0.151 [0.038, 0.341] | 7/350 | 0.571 |
| validation | status_validated | 0.00 | 158 | 0.310 | 0.323 [0.192, 0.475] | 48/350 | 0.458 |
| validation | sroie_model | 0.61 | 46 | 0.090 | 0.239 [0.067, 0.465] | 1/350 | 0.000 |
| eval | estimator | 0.64 | 27 | 0.129 | 0.333 [0.105, 0.600] | 8/150 | 0.625 |
| eval | ocr_confidence | 0.90 | 28 | 0.134 | 0.286 [0.045, 0.875] | 2/150 | 1.000 |
| eval | status_validated | 0.00 | 51 | 0.244 | 0.353 [0.163, 0.630] | 26/150 | 0.692 |
| eval | sroie_model | 0.61 | 18 | 0.086 | 0.444 [0.083, 1.000] | 2/150 | 1.000 |

All accepted eligible fields in validation are evidence-grounded; 75 of the 86 come from rule-based/OCR backends (eval: 26 of 27). Accepted-field counts cover annotated rows only; 72 validation and 29 eval approved fields have no CORD label. The evidence gate was never relaxed and no threshold was tuned on validation or eval.

## Reliability and risk-coverage

- Estimator ECE10 is 0.088 on validation (10 populated bins, all bins populated) and 0.105 on eval (10 bins). The reliability bin tables and gaps are in the report, with plots at `reports/sprint8/{validation,eval}/plots/reliability_diagram_*.png`.
- Risk-coverage plots (score order) are at `reports/sprint8/{validation,eval}/plots/risk_coverage_*.png`; full curves and requested-coverage points are in each `metrics.json`.

## Failures and runtime

- Extraction failures: 8 validation document-runs (4 documents × 2 VLM backends) and 2 eval document-runs (1 document × 2 VLM backends), all `VlmOutputParseError` JSON truncation at 512 tokens. No train_remaining failures. Failed runs are kept out of eligibility and route to review.
- Estimator scoring: 0.00524 ms/field mean (p95 0.0074 ms), 0.0629 ms per document-run. Extraction wall times are in the report table (validation 67–1633 s per backend; eval 29–585 s).

## Changed files in this continuation

- `scripts/fit_cord_calibration_model.py` (fixed feature-dict bug before freeze; already part of frozen code fingerprint).
- `scripts/export_cord_fit_predictions.py` (new; train/calibration predictions export, not in frozen code fingerprint).
- `scripts/render_cord_calibration_report.py` (added failure table, target verdict, improvement and next-step sections).
- `reports/sprint8/frozen/{model.json,config.json,calibration_metrics.json}` (frozen artifacts).
- `reports/sprint8/fit/{predictions.jsonl,metrics.json}`.
- `reports/sprint8/validation/{metrics.json,predictions.jsonl,validation_freeze.json,plots/*}`.
- `reports/sprint8/eval/{metrics.json,predictions.jsonl,eval_once.json,plots/*}`.
- `reports/sprint8/calibration_experiment.md`, `reports/sprint8/summary.md`.
- `reports/sprint8/cord_train_calibration_split_manifest.json` (earlier in this task).
- `app/calibration/experiment.py`, `scripts/make_cord_train_calibration_split.py`, `scripts/build_cord_calibration_dataset.py`, `scripts/evaluate_cord_calibration.py`, `tests/unit/test_cord_calibration_experiment.py` (earlier in this task).
- Generated datasets/runs stay in gitignored `data/sprint8/`.
