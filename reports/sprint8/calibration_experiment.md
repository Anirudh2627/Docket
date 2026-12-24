# Sprint 8 — CORD field-level reliability calibration experiment

Status: frozen model trained, validated and evaluated once on the sealed eval split.

## 1. Objective and scope

Build a field-level reliability estimator for Docket that predicts whether a produced CORD field value is correct, compare it with three existing baselines on exactly the same eligible rows and document partitions, and measure selective automation with the independent evidence-grounding routing gate enforced.

Two targets stay separate: `label_value_correct` (value correctness) and `label_automation_safe` (correctness plus extraction/validation eligibility). Evidence grounding is not part of the estimator target. It stays a mandatory, independent routing gate (`require_evidence=True`): a model score can never approve an ungrounded value.

## 2. Data policy and partitions

- Source: the already downloaded, provenance-verified CORD v2 local data (`data/raw/cord-v2-local`, 200 official-train + 100 official-validation documents).
- Frozen Sprint 5 manifest `reports/sprint5_cord/cord_split_manifest.json` was read, never modified.
- Official CORD test split was never downloaded, accessed or evaluated.
- `dev` (24 documents) was not used for fitting, calibration or threshold selection.
- New versioned manifest: `reports/sprint8/cord_train_calibration_split_manifest.json` (seed 20261223, seeded shuffle of sorted `train_remaining` document IDs, 70/30: 123 train / 53 calibration). All rows of one document stay in one partition.
- `validation_remaining` (70 documents) was evaluated once after the model, thresholds, configuration, code hashes and split hashes were frozen.
- `eval` (30 documents) was evaluated exactly once after the validation decision was frozen and is write-once.

| Partition | Role | Documents | All rows | Eligible rows | Eligible docs | Positive labels | Negative labels | Backends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| train | fit base estimator | 123 | 7380 | 900 | 123 | 580 | 320 | 5 |
| calibration | temperature + threshold selection | 53 | 3180 | 359 | 53 | 211 | 148 | 5 |
| validation | single independent validation | 70 | 4200 | 509 | 69 | 330 | 179 | 5 |
| eval | single frozen evaluation | 30 | 1800 | 209 | 30 | 113 | 96 | 5 |

Backends (pooled in one model, no per-backend models): `deterministic`, `ocr`, `ocr_preprocess`, `ocr_qwen3_vl`, `qwen3_vl`.

### Outcome and exclusion counts per partition

Counts cover all field slots (12 fields per document-run). Eligible outcomes are value correctness: correct, incorrect, false positive. Missed, correct-absent, skipped and gt_unparseable are excluded rows kept in the dataset. `extracted_invalid` is counted separately; it keeps `label_value_correct = null`, exclusion `no_typed_value`, and `label_automation_safe = 0`.

| Partition | Docs | Rows | Eligible | Correct | Incorrect | False positive | Missed | Correct-absent | Skipped | GT unparseable | Extracted-invalid | Excl. no_produced_value | Excl. no_typed_value | Excl. field_not_scored | Excl. gt_unparseable | Evidence grounded | Evidence unsupported | Evidence unchecked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 123 | 7380 | 900 | 580 | 163 | 157 | 702 | 2053 | 3690 | 35 | 12 | 2751 | 12 | 3682 | 35 | 323 | 245 | 332 |
| calibration | 53 | 3180 | 359 | 211 | 78 | 70 | 326 | 905 | 1590 | 0 | 2 | 1229 | 2 | 1590 | 0 | 106 | 109 | 144 |
| validation | 70 | 4200 | 509 | 330 | 95 | 84 | 415 | 1146 | 2100 | 30 | 2 | 1559 | 2 | 2100 | 30 | 195 | 133 | 181 |
| eval | 30 | 1800 | 209 | 113 | 38 | 58 | 139 | 552 | 900 | 0 | 6 | 687 | 6 | 898 | 0 | 69 | 60 | 80 |

Evidence columns are counts among eligible rows. `extracted_invalid` rows are never automation safe and never eligible.

## 3. Method

### Features (35, strict allowlist)

The model uses only the serving-time contract features: `ocr_conf`, `has_conf`, `status_validated`, `status_extracted`, `status_needs_review`, `field_ambiguous`, `doc_arith_error`, `doc_issue_count`, `doc_error_issue_count`, `raw_len`, `is_money`, the three evidence tri-state flags (`evidence_grounded`, `evidence_unsupported`, `evidence_unchecked`), source one-hots (`source_ocr`, `source_deterministic`, `source_vlm`, `source_ocr_assisted_vlm`), `preprocess_applied`, four evidence-quality code flags (`ocr_vlm_conflict`, `field_assignment_mismatch`, `vlm_only_unverified`, `ocr_preprocess_unconfirmed`), and 12 field one-hots. `backend` is a subgroup key, not a feature.

Strict validation rejects forbidden columns (labels, outcomes, ground truth, predictions, evidence text, identifiers), unknown columns, wrong types and non-finite values. Feature construction never sees evaluation-only columns.

### Model, calibration and thresholds

- Pooled logistic regression (single model across all backends), L2=3.0 selected by document-grouped 5-fold CV inside the train split (metric: out-of-fold log loss).
- Temperature scaling: T=1.3 fitted on the full calibration split; honest calibration uses document-level 5-fold cross-fitted temperatures inside calibration.
- Operating thresholds were selected on calibration cross-fitted scores only. Rule: target accepted-field error rate <= 0.05, at least 20 accepted fields, maximum accepted fields; baselines get their own thresholds by the same rule.
- Selective automation uses `app.routing.policy.route()` with `require_evidence=True`: a produced value is approved only when its evidence is grounded (`evidence_found is True`) and its score reaches the threshold. `needs_review`, `extracted_invalid`, ungrounded and unchecked values go to review regardless of score.

| Source | Selected threshold | Calibration accepted fields | Calibration accepted error rate | Target met | Reason |
|---|---:|---:|---:|---|---|
| estimator | 0.64 | 21 | 0.286 | no | no threshold met the target; lowest error rate with enough accepted |
| ocr_confidence | 0.90 | 24 | 0.375 | no | no threshold met the target; lowest error rate with enough accepted |
| status_validated | 0.00 | 68 | 0.544 | no | no threshold met the target; lowest error rate with enough accepted |
| sroie_model | 0.61 | 20 | 0.400 | no | no threshold met the target; lowest error rate with enough accepted |

Baselines:

- `ocr_confidence`: raw OCR confidence; 0.5 when the engine gave none.
- `status_validated`: existing validation/status rule, 1 when status is `validated`, else 0.
- `sroie_model`: existing SROIE reliability model (`reports/reliability_crossfit_v1/model.json`, sha256 `633fd20f8b3e0054...`), applied without retraining using the shared SROIE feature definitions.

### Calibration-partition reference (honest cross-fitted)

| Source | n | Brier (95% CI) | ECE10 (95% CI) | Populated bins | AUROC (95% CI) | Average precision (95% CI) |
|---|---:|---|---|---:|---|---|
| estimator | 359 | 0.199 [0.177, 0.220] | 0.083 [0.056, 0.145] | 10 | 0.718 [0.645, 0.789] | 0.755 [0.689, 0.824] |
| ocr_confidence | 359 | 0.293 [0.259, 0.333] | 0.217 [0.151, 0.310] | 8 | 0.433 [0.338, 0.520] | 0.575 [0.448, 0.679] |
| status_validated | 359 | 0.493 [0.426, 0.562] | 0.493 [0.426, 0.562] | 2 | 0.552 [0.509, 0.599] | 0.614 [0.549, 0.735] |
| sroie_model | 359 | 0.553 [0.488, 0.625] | 0.534 [0.462, 0.624] | 9 | 0.390 [0.296, 0.489] | 0.525 [0.421, 0.640] |

These calibration numbers are cross-fitted inside calibration and are not the held-out result.

## Validation results

Partition: `validation`; source manifest split `validation_remaining`; documents 70 / expected 70; eligible rows 509; eligible documents 69.

Reporting floor (overall: 100 eligible rows, 30 documents, 20 positive, 20 negative): **met**. A reporting floor is not statistical power.

### Discrimination and calibration (same eligible rows)

| Score source | n | Brier (95% CI) | ECE10 (95% CI) | Populated bins | AUROC (95% CI) | Average precision (95% CI) |
|---|---:|---|---|---:|---|---|
| estimator | 509 | 0.154 [0.134, 0.176] | 0.088 [0.056, 0.141] | 10 | 0.825 [0.768, 0.873] | 0.881 [0.819, 0.931] |
| ocr_confidence | 509 | 0.241 [0.208, 0.275] | 0.161 [0.101, 0.233] | 7 | 0.561 [0.462, 0.652] | 0.711 [0.591, 0.821] |
| status_validated | 509 | 0.448 [0.382, 0.515] | 0.448 [0.382, 0.515] | 2 | 0.616 [0.560, 0.669] | 0.773 [0.658, 0.827] |
| sroie_model | 509 | 0.494 [0.436, 0.555] | 0.470 [0.421, 0.546] | 9 | 0.519 [0.428, 0.613] | 0.676 [0.571, 0.786] |

Bootstrap intervals: document-level percentile bootstrap, 2000 resamples, seed 20261212. Discrimination = AUROC / average precision; calibration = Brier / ECE10. Low ECE alone does not prove calibrated probabilities.

### Paired difference: estimator minus baseline (same documents, paired bootstrap)

| Comparison | Brier diff (95% CI) | ECE10 diff (95% CI) | AUROC diff (95% CI) | AP diff (95% CI) |
|---|---|---|---|---|
| vs ocr_confidence | -0.087 [-0.120, -0.055], p=0.000 | -0.072 [-0.138, -0.005], p=0.033 | +0.263 [+0.163, +0.368], p=0.000 | +0.170 [+0.081, +0.269], p=0.000 |
| vs status_validated | -0.293 [-0.363, -0.228], p=0.000 | -0.360 [-0.424, -0.283], p=0.000 | +0.208 [+0.147, +0.272], p=0.000 | +0.108 [+0.068, +0.204], p=0.000 |
| vs sroie_model | -0.339 [-0.408, -0.274], p=0.000 | -0.382 [-0.433, -0.337], p=0.000 | +0.305 [+0.199, +0.401], p=0.000 | +0.205 [+0.109, +0.290], p=0.000 |

Negative Brier/ECE difference or positive AUROC/AP difference favours the estimator. Differences are prediction-quality comparisons on the same rows, not extraction improvements.

### Estimator reliability diagram data (10 equal-width bins)

| Bin | n | Mean score | Observed positive rate | Gap (observed - score) |
|---|---:|---:|---:|---:|
| [0.0, 0.1) | 12 | 0.070 | 0.000 | -0.070 |
| [0.1, 0.2) | 37 | 0.152 | 0.000 | -0.152 |
| [0.2, 0.3) | 20 | 0.237 | 0.050 | -0.187 |
| [0.3, 0.4) | 18 | 0.370 | 0.333 | -0.037 |
| [0.4, 0.5) | 56 | 0.461 | 0.536 | 0.074 |
| [0.5, 0.6) | 69 | 0.559 | 0.696 | 0.137 |
| [0.6, 0.7) | 77 | 0.645 | 0.727 | 0.083 |
| [0.7, 0.8) | 123 | 0.746 | 0.805 | 0.059 |
| [0.8, 0.9) | 79 | 0.844 | 0.924 | 0.080 |
| [0.9, 1.0) | 18 | 0.916 | 0.944 | 0.028 |

Plot: `reports/sprint8/validation/plots/reliability_diagram_validation.png`

### Risk-coverage (score order, accuracy among accepted rows)

| Source | coverage:accuracy at 0.05 / 0.10 / 0.20 / 0.30 / 0.50 / 0.70 / 0.90 / 1.00 |
|---|---|
| estimator | 0.05:0.960 | 0.10:0.961 | 0.20:0.931 | 0.30:0.895 | 0.50:0.846 | 0.70:0.801 | 0.90:0.721 | 1.00:0.648 |
| ocr_confidence | 0.05:0.720 | 0.10:0.843 | 0.20:0.784 | 0.30:0.712 | 0.50:0.657 | 0.70:0.683 | 0.90:0.664 | 1.00:0.648 |
| status_validated | 0.05:1.000 | 0.10:0.902 | 0.20:0.833 | 0.30:0.804 | 0.50:0.713 | 0.70:0.674 | 0.90:0.653 | 1.00:0.648 |
| sroie_model | 0.05:0.720 | 0.10:0.725 | 0.20:0.755 | 0.30:0.706 | 0.50:0.650 | 0.70:0.643 | 0.90:0.664 | 1.00:0.648 |

Plot: `reports/sprint8/validation/plots/risk_coverage_validation.png`

### Selective automation with the independent evidence-grounding gate

Every source uses the same routing policy: `require_evidence=True`, `required_fields=('total',)`, error-severity validation gate on, operating warning codes from `evaluate_cord.py`. Thresholds were selected on calibration only.

| Source | Threshold | Accepted fields | Coverage of eligible | Accepted error rate (95% CI) | Accepted precision (95% CI) | Recall of correct | Auto-approved doc-runs | Doc auto-approval rate (95% CI) | Auto docs with error | Auto doc error rate (95% CI) |
|---|---:|---:|---:|---|---|---:|---:|---|---:|---|
| estimator | 0.64 | 86 | 0.169 | 0.116 [0.026, 0.246] | 0.884 [0.754, 0.974] | 0.230 | 13 | 0.037 [0.017, 0.060] | 3 | 0.231 [0.000, 0.530] |
| ocr_confidence | 0.90 | 73 | 0.143 | 0.151 [0.038, 0.341] | 0.849 [0.659, 0.962] | 0.188 | 7 | 0.020 [0.006, 0.040] | 4 | 0.571 [0.000, 1.000] |
| status_validated | 0.00 | 158 | 0.310 | 0.323 [0.192, 0.475] | 0.677 [0.525, 0.808] | 0.324 | 48 | 0.137 [0.089, 0.189] | 22 | 0.458 [0.244, 0.694] |
| sroie_model | 0.61 | 46 | 0.090 | 0.239 [0.067, 0.465] | 0.761 [0.535, 0.933] | 0.106 | 1 | 0.003 [0.000, 0.009] | 0 | 0.000 [0.000, 0.000] |

Field coverage is accepted eligible fields / eligible fields. Document auto-approval is counted per (document, extraction run). 'Accepted' uses the per-field routing decision, which is independent of the document decision.

Only labelled eligible fields are counted as accepted fields in this table. The same routing policy also approved 72 grounded fields that have no CORD label; those are not counted in coverage, accepted precision or accepted error rate and have no correctness label.

### Subgroups: by backend

| Backend | Rows | Docs | Pos | Neg | Meets subgroup floor | Estimator Brier | Estimator ECE10 | Estimator AUROC | Estimator AP | OCR AUROC | SROIE AUROC |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| deterministic | 62 | 40 | 36 | 26 | yes | 0.129 | 0.156 | 0.904 | 0.932 | 0.751 | 0.738 |
| ocr | 28 | 18 | 20 | 8 | no | 0.148 | 0.152 | 0.825 | 0.922 | 0.688 | 0.675 |
| ocr_preprocess | 51 | 31 | 35 | 16 | yes | 0.127 | 0.188 | 0.884 | 0.945 | 0.738 | 0.732 |
| ocr_qwen3_vl | 187 | 66 | 112 | 75 | yes | 0.161 | 0.087 | 0.823 | 0.845 | 0.544 | 0.570 |
| qwen3_vl | 181 | 66 | 127 | 54 | yes | 0.165 | 0.091 | 0.752 | 0.853 | 0.500 | 0.664 |

Subgroup floor: 30 eligible rows, 20 documents, 10 positive, 10 negative. Subgroup metrics are descriptive; when the floor is not met they are not relied on for conclusions.

### Subgroups: by evidence state

| Evidence state | Rows | Docs | Pos | Neg | Meets subgroup floor | Estimator Brier | Estimator ECE10 | Estimator AUROC | Estimator AP | OCR AUROC | SROIE AUROC |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| evidence_grounded | 195 | 40 | 121 | 74 | yes | 0.122 | 0.133 | 0.907 | 0.937 | 0.743 | 0.692 |
| evidence_unchecked | 181 | 66 | 127 | 54 | yes | 0.165 | 0.091 | 0.752 | 0.853 | 0.500 | 0.664 |
| evidence_unsupported | 133 | 59 | 82 | 51 | yes | 0.187 | 0.101 | 0.747 | 0.790 | 0.500 | 0.658 |

## Frozen eval results

Partition: `eval`; source manifest split `eval`; documents 30 / expected 30; eligible rows 209; eligible documents 30.

Reporting floor (overall: 100 eligible rows, 30 documents, 20 positive, 20 negative): **met**. A reporting floor is not statistical power.

### Discrimination and calibration (same eligible rows)

| Score source | n | Brier (95% CI) | ECE10 (95% CI) | Populated bins | AUROC (95% CI) | Average precision (95% CI) |
|---|---:|---|---|---:|---|---|
| estimator | 209 | 0.220 [0.185, 0.252] | 0.105 [0.062, 0.216] | 10 | 0.733 [0.643, 0.840] | 0.767 [0.679, 0.868] |
| ocr_confidence | 209 | 0.257 [0.208, 0.307] | 0.091 [0.051, 0.195] | 6 | 0.562 [0.451, 0.660] | 0.611 [0.390, 0.785] |
| status_validated | 209 | 0.450 [0.368, 0.525] | 0.450 [0.368, 0.525] | 2 | 0.570 [0.521, 0.619] | 0.648 [0.468, 0.760] |
| sroie_model | 209 | 0.426 [0.353, 0.513] | 0.406 [0.340, 0.523] | 9 | 0.554 [0.451, 0.650] | 0.590 [0.392, 0.777] |

Bootstrap intervals: document-level percentile bootstrap, 2000 resamples, seed 20261212. Discrimination = AUROC / average precision; calibration = Brier / ECE10. Low ECE alone does not prove calibrated probabilities.

### Paired difference: estimator minus baseline (same documents, paired bootstrap)

| Comparison | Brier diff (95% CI) | ECE10 diff (95% CI) | AUROC diff (95% CI) | AP diff (95% CI) |
|---|---|---|---|---|
| vs ocr_confidence | -0.037 [-0.096, +0.025], p=0.242 | +0.014 [-0.088, +0.106], p=0.722 | +0.171 [+0.023, +0.345], p=0.025 | +0.156 [+0.019, +0.358], p=0.023 |
| vs status_validated | -0.230 [-0.315, -0.143], p=0.000 | -0.345 [-0.437, -0.171], p=0.000 | +0.163 [+0.070, +0.280], p=0.002 | +0.119 [+0.027, +0.310], p=0.015 |
| vs sroie_model | -0.207 [-0.318, -0.114], p=0.000 | -0.301 [-0.433, -0.148], p=0.000 | +0.179 [+0.030, +0.341], p=0.016 | +0.177 [+0.018, +0.364], p=0.022 |

Negative Brier/ECE difference or positive AUROC/AP difference favours the estimator. Differences are prediction-quality comparisons on the same rows, not extraction improvements.

### Estimator reliability diagram data (10 equal-width bins)

| Bin | n | Mean score | Observed positive rate | Gap (observed - score) |
|---|---:|---:|---:|---:|
| [0.0, 0.1) | 3 | 0.072 | 0.000 | -0.072 |
| [0.1, 0.2) | 14 | 0.162 | 0.357 | 0.195 |
| [0.2, 0.3) | 6 | 0.262 | 0.500 | 0.238 |
| [0.3, 0.4) | 8 | 0.379 | 0.125 | -0.254 |
| [0.4, 0.5) | 29 | 0.463 | 0.276 | -0.187 |
| [0.5, 0.6) | 31 | 0.567 | 0.419 | -0.148 |
| [0.6, 0.7) | 29 | 0.648 | 0.621 | -0.027 |
| [0.7, 0.8) | 57 | 0.743 | 0.684 | -0.059 |
| [0.8, 0.9) | 30 | 0.839 | 0.800 | -0.039 |
| [0.9, 1.0) | 2 | 0.903 | 1.000 | 0.097 |

Plot: `reports/sprint8/eval/plots/reliability_diagram_eval.png`

### Risk-coverage (score order, accuracy among accepted rows)

| Source | coverage:accuracy at 0.05 / 0.10 / 0.20 / 0.30 / 0.50 / 0.70 / 0.90 / 1.00 |
|---|---|
| estimator | 0.05:0.900 | 0.10:0.905 | 0.20:0.833 | 0.30:0.810 | 0.50:0.702 | 0.70:0.658 | 0.90:0.559 | 1.00:0.541 |
| ocr_confidence | 0.05:0.500 | 0.10:0.571 | 0.20:0.714 | 0.30:0.619 | 0.50:0.635 | 0.70:0.589 | 0.90:0.559 | 1.00:0.541 |
| status_validated | 0.05:0.800 | 0.10:0.714 | 0.20:0.690 | 0.30:0.698 | 0.50:0.615 | 0.70:0.575 | 0.90:0.543 | 1.00:0.541 |
| sroie_model | 0.05:0.600 | 0.10:0.619 | 0.20:0.690 | 0.30:0.635 | 0.50:0.577 | 0.70:0.555 | 0.90:0.564 | 1.00:0.541 |

Plot: `reports/sprint8/eval/plots/risk_coverage_eval.png`

### Selective automation with the independent evidence-grounding gate

Every source uses the same routing policy: `require_evidence=True`, `required_fields=('total',)`, error-severity validation gate on, operating warning codes from `evaluate_cord.py`. Thresholds were selected on calibration only.

| Source | Threshold | Accepted fields | Coverage of eligible | Accepted error rate (95% CI) | Accepted precision (95% CI) | Recall of correct | Auto-approved doc-runs | Doc auto-approval rate (95% CI) | Auto docs with error | Auto doc error rate (95% CI) |
|---|---:|---:|---:|---|---|---:|---:|---|---:|---|
| estimator | 0.64 | 27 | 0.129 | 0.333 [0.105, 0.600] | 0.667 [0.400, 0.895] | 0.159 | 8 | 0.053 [0.027, 0.080] | 5 | 0.625 [0.250, 1.000] |
| ocr_confidence | 0.90 | 28 | 0.134 | 0.286 [0.045, 0.875] | 0.714 [0.125, 0.955] | 0.177 | 2 | 0.013 [0.000, 0.033] | 2 | 1.000 [1.000, 1.000] |
| status_validated | 0.00 | 51 | 0.244 | 0.353 [0.163, 0.630] | 0.647 [0.370, 0.837] | 0.292 | 26 | 0.173 [0.100, 0.247] | 18 | 0.692 [0.417, 0.947] |
| sroie_model | 0.61 | 18 | 0.086 | 0.444 [0.083, 1.000] | 0.556 [0.000, 0.917] | 0.088 | 2 | 0.013 [0.000, 0.033] | 2 | 1.000 [1.000, 1.000] |

Field coverage is accepted eligible fields / eligible fields. Document auto-approval is counted per (document, extraction run). 'Accepted' uses the per-field routing decision, which is independent of the document decision.

Only labelled eligible fields are counted as accepted fields in this table. The same routing policy also approved 29 grounded fields that have no CORD label; those are not counted in coverage, accepted precision or accepted error rate and have no correctness label.

### Subgroups: by backend

| Backend | Rows | Docs | Pos | Neg | Meets subgroup floor | Estimator Brier | Estimator ECE10 | Estimator AUROC | Estimator AP | OCR AUROC | SROIE AUROC |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| deterministic | 24 | 16 | 15 | 9 | no | 0.244 | 0.259 | 0.600 | 0.729 | 0.552 | 0.481 |
| ocr | 5 | 4 | 4 | 1 | no | 0.125 | 0.337 | 1.000 | 1.000 | 0.500 | 0.250 |
| ocr_preprocess | 18 | 12 | 10 | 8 | no | 0.270 | 0.246 | 0.562 | 0.617 | 0.613 | 0.613 |
| ocr_qwen3_vl | 82 | 29 | 39 | 43 | yes | 0.220 | 0.226 | 0.747 | 0.733 | 0.570 | 0.625 |
| qwen3_vl | 80 | 29 | 45 | 35 | yes | 0.207 | 0.188 | 0.760 | 0.828 | 0.500 | 0.661 |

Subgroup floor: 30 eligible rows, 20 documents, 10 positive, 10 negative. Subgroup metrics are descriptive; when the floor is not met they are not relied on for conclusions.

### Subgroups: by evidence state

| Evidence state | Rows | Docs | Pos | Neg | Meets subgroup floor | Estimator Brier | Estimator ECE10 | Estimator AUROC | Estimator AP | OCR AUROC | SROIE AUROC |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| evidence_grounded | 69 | 16 | 42 | 27 | no | 0.223 | 0.161 | 0.675 | 0.729 | 0.567 | 0.563 |
| evidence_unchecked | 80 | 29 | 45 | 35 | yes | 0.207 | 0.188 | 0.760 | 0.828 | 0.500 | 0.661 |
| evidence_unsupported | 60 | 27 | 26 | 34 | yes | 0.233 | 0.284 | 0.752 | 0.706 | 0.500 | 0.615 |

## 5. Runtime and inference latency

Estimator scoring is a pure-Python dot product over 35 features (no model server, no pickle): feature build 0.016823 ms/row, scoring mean 0.005240 ms/field (p95 0.007400 ms), about 0.0629 ms per document-run (12 fields).

Extraction run latency (measured by the extraction runner, per document):

| Partition | Backend | Mean total latency ms | p95 ms | Wall time s | Device |
|---|---|---:|---:|---:|---|
| validation | deterministic | 3200.110 | 11162.610 | 224.210 | cpu |
| validation | ocr | 953.520 | 2867.370 | 66.970 | cpu |
| validation | ocr_preprocess | 4415.240 | 18460.500 | 309.250 | cpu |
| validation | ocr_qwen3_vl | 18325.180 | 31581.710 | 1632.600 | xpu |
| validation | qwen3_vl | 12168.590 | 17931.240 | 1145.440 | xpu |
| eval | deterministic | 3384.630 | 13600.690 | 101.650 | cpu |
| eval | ocr | 973.830 | 3143.360 | 29.430 | cpu |
| eval | ocr_preprocess | 3487.750 | 13704.150 | 104.740 | cpu |
| eval | ocr_qwen3_vl | 17367.340 | 27261.460 | 584.590 | xpu |
| eval | qwen3_vl | 14552.300 | 25109.580 | 545.360 | xpu |

### Extraction failures

Failed document-runs are kept in the dataset with their rows excluded from eligibility (no produced value). They produce no approved fields and go to human review through the missing required `total` field. Failures are listed in each run's `summary.json` and in the dataset `.summary.json`.

| Partition | Backend | Document | Stage | Failure reason |
|---|---|---|---|---|
| validation | qwen3_vl | `cord:cord_valid_s0_00017` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "Budweiser",\n  ... |
| validation | qwen3_vl | `cord:cord_valid_s0_00067` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "PIZZA NUT",\n  ... |
| validation | qwen3_vl | `cord:cord_valid_s0_00085` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "D. D. D. D. D. ... |
| validation | qwen3_vl | `cord:cord_valid_s0_00088` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "PIZZA HUT",\n  ... |
| validation | ocr_qwen3_vl | `cord:cord_valid_s0_00017` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "Budweiser",\n  ... |
| validation | ocr_qwen3_vl | `cord:cord_valid_s0_00067` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "PIZZA NUT",\n  ... |
| validation | ocr_qwen3_vl | `cord:cord_valid_s0_00085` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "D. D. D. D. D. ... |
| validation | ocr_qwen3_vl | `cord:cord_valid_s0_00088` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "PIZZA HUT",\n  ... |
| eval | qwen3_vl | `cord:cord_valid_s0_00056` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "The Golden T",\... |
| eval | ocr_qwen3_vl | `cord:cord_valid_s0_00056` | extract | VlmOutputParseError:unbalanced_json_possibly_truncated (raw prefix: '{\n  "supplier_name": "The Golden T",\... |

All recorded failures are VLM JSON truncation errors (`VlmOutputParseError:unbalanced_json_possibly_truncated` at the 512-token limit). They occur on documents where the model loops on address text.

## 6. Discrimination versus calibration

- **Discrimination** asks whether the score ranks correct values above incorrect ones (AUROC, average precision, risk-coverage).
- **Calibration** asks whether the predicted probability matches the observed positive rate (Brier score, ECE10, reliability bins).
- A low ECE with few populated bins can look good by accident; the table reports the populated-bin count, and the pre-registered calibration bar (ECE10 < 0.05 on clean data with the reporting floor met) is evaluated explicitly below.
- These scores are reliability scores for produced field values, not a claim about whether a field exists on the receipt, and not a claim of statistical significance when intervals are wide.

## 7. Limitations

- Small held-out samples: 70 validation documents and 30 eval documents; document-level bootstrap intervals are wide and subgroup conclusions are descriptive.
- CORD annotates only a subset of Docket fields (money fields; not supplier, address, date or receipt number). Six field one-hot features never see an eligible positive row and carry no signal in this experiment.
- CORD currency is a dataset-level hint and `line_items` has no fair matcher; both are excluded or skipped by the frozen evaluation policy.
- `preprocess_applied` is null for image-only VLM runs and is encoded as 0; the feature cannot distinguish 'not applied' from 'not recorded' for those rows. Image-only VLM rows also have `evidence_found = null` (unchecked).
- Single OCR engine/language (`tesseract`, `eng`) and one VLM (Qwen3-VL-2B via OCR-assisted fusion and image-only); results are tied to these extractors and this hardware session.
- Threshold selection targeted a 5% accepted-field error rate; when the calibration data cannot reach that target the chosen operating point is the lowest observed error rate with enough accepted fields, and this is stated in the threshold table.
- Labels inherit ground-truth quality; annotation errors can make a correct prediction look incorrect.
- The estimator predicts value correctness. It does not improve extraction accuracy and does not replace the mandatory evidence-grounding gate.

## 8. Reproduce

```bash
# 1) Versioned 70/30 split of train_remaining (seed 20261223)
python scripts/make_cord_train_calibration_split.py

# 2) Extraction runs (all backends; 5 per split; eval only after freeze)
for b in ocr ocr_preprocess deterministic; do
  python scripts/evaluate_cord.py --split train_remaining --backend $b \
    --out-dir data/sprint8/runs/train_remaining_$b
done
export HF_HOME="$PWD/models/hf" HF_HUB_OFFLINE=1
for b in qwen3_vl ocr_qwen3_vl; do
  python scripts/evaluate_cord.py --split train_remaining --backend $b \
    --vlm-device xpu --vlm-dtype bfloat16 --vlm-max-image-edge 768 \
    --vlm-max-new-tokens 512 --out-dir data/sprint8/runs/train_remaining_$b
done

# 3) Calibration dataset (all rows, exclusions retained)
python scripts/build_cord_calibration_dataset.py --source-split train_remaining \
  --backends ocr,ocr_preprocess,deterministic,qwen3_vl,ocr_qwen3_vl \
  --out data/sprint8/datasets/cord_train_remaining_rows.jsonl

# 4) Fit, calibrate, select thresholds, freeze
python scripts/fit_cord_calibration_model.py \
  --dataset data/sprint8/datasets/cord_train_remaining_rows.jsonl \
  --out-dir reports/sprint8/frozen

# 5) Same extraction + dataset for validation_remaining, evaluate once
python scripts/build_cord_calibration_dataset.py --source-split validation_remaining \
  --out data/sprint8/datasets/cord_validation_remaining_rows.jsonl
python scripts/evaluate_cord_calibration.py --partition validation \
  --dataset data/sprint8/datasets/cord_validation_remaining_rows.jsonl \
  --out-dir reports/sprint8/validation

# 6) Same for eval, strictly once, after validation_freeze.json exists
python scripts/build_cord_calibration_dataset.py --source-split eval \
  --out data/sprint8/datasets/cord_eval_rows.jsonl
python scripts/evaluate_cord_calibration.py --partition eval \
  --dataset data/sprint8/datasets/cord_eval_rows.jsonl \
  --out-dir reports/sprint8/eval \
  --validation-freeze reports/sprint8/validation/validation_freeze.json \
  --confirm-eval-once

# 7) Export train/calibration fit-partition predictions (audit only)
python scripts/export_cord_fit_predictions.py

# 8) Regenerate this report
python scripts/render_cord_calibration_report.py
```

## 9. Artifacts and hashes

- Summary: `reports/sprint8/summary.md`
- Fit-partition predictions (train in-sample, calibration cross-fitted): `reports/sprint8/fit/{predictions.jsonl, metrics.json}`
- Frozen model: `reports/sprint8/frozen/model.json`
- Frozen config: `reports/sprint8/frozen/config.json` (fingerprint `240e23d86c618e93bd24d62ffc08ee8a1bb702306da204dbf9a686ccd8519674`)
- Code fingerprint: `7d5fd70bceed1bb5a812b2a2b3daacbc3b77e079702a8983a33377dc4477caf0`
- Train/calibration manifest: `reports/sprint8/cord_train_calibration_split_manifest.json` (sha256 `f9752fd68613eb71...`)
- Source manifest sha256: `6aab2d5f20e9e992...` (unchanged)
- Frozen SROIE baseline sha256: `633fd20f8b3e0054...` (unchanged)
- Training dataset sha256: `a31e281e547b7539...`
- Machine-readable outputs: `reports/sprint8/frozen/calibration_metrics.json`, `reports/sprint8/validation/{metrics.json, predictions.jsonl, validation_freeze.json, plots/*.png}`, `reports/sprint8/eval/{metrics.json, predictions.jsonl, eval_once.json, plots/*.png}`.

## 10. Conclusion

### Does the estimator add value?

Validation (70 documents, single run after freeze):

- Estimator: Brier 0.154, ECE10 0.088 (10 populated bins), AUROC 0.825, average precision 0.881.
- vs ocr_confidence: Brier 0.241, ECE10 0.161, AUROC 0.561; paired differences: Brier -0.087 [-0.120, -0.055], p=0.000, AUROC +0.263 [+0.163, +0.368], p=0.000.
- vs status_validated: Brier 0.448, ECE10 0.448, AUROC 0.616; paired differences: Brier -0.293 [-0.363, -0.228], p=0.000, AUROC +0.208 [+0.147, +0.272], p=0.000.
- vs sroie_model: Brier 0.494, ECE10 0.470, AUROC 0.519; paired differences: Brier -0.339 [-0.408, -0.274], p=0.000, AUROC +0.305 [+0.199, +0.401], p=0.000.
- Selective automation (estimator): threshold 0.64, accepted 86 fields (0.169 of eligible), accepted-field error rate 0.116, document auto-approval 13/350 with error rate 0.231.

Frozen eval (30 documents, run exactly once):

- Estimator: Brier 0.220, ECE10 0.105 (10 populated bins), AUROC 0.733, average precision 0.767.
- vs ocr_confidence: Brier 0.257, ECE10 0.091, AUROC 0.562; paired differences: Brier -0.037 [-0.096, +0.025], p=0.242, AUROC +0.171 [+0.023, +0.345], p=0.025.
- vs status_validated: Brier 0.450, ECE10 0.450, AUROC 0.570; paired differences: Brier -0.230 [-0.315, -0.143], p=0.000, AUROC +0.163 [+0.070, +0.280], p=0.002.
- vs sroie_model: Brier 0.426, ECE10 0.406, AUROC 0.554; paired differences: Brier -0.207 [-0.318, -0.114], p=0.000, AUROC +0.179 [+0.030, +0.341], p=0.016.
- Selective automation (estimator): threshold 0.64, accepted 27 fields (0.129 of eligible), accepted-field error rate 0.333, document auto-approval 8/150 with error rate 0.625.

Calibration bar: the pre-registered rule requires ECE10 < 0.05 on clean held-out data with the reporting floor met before calling a score a calibrated probability. Validation ECE10 = 0.088; eval ECE10 = 0.105. The bar is not met on both held-out partitions, so the score is a reliability/risk score rather than a demonstrated calibrated probability.

### Accepted-field error target and improvement over baselines

Target: accepted-field error <= 0.050 with at least 20 accepted fields, selected on calibration only.

- calibration (cross-fitted): 21 accepted fields, error 0.286 -> target NOT met.
- validation: 86 accepted fields, error 0.116 -> target NOT met.
- eval: 27 accepted fields, error 0.333 -> target NOT met.

No acceptable operating point at the 5% accepted-error target was demonstrated: the target was not met on calibration (cross-fitted), and the frozen thresholds were not re-selected on validation or eval. The frozen operating point is the pre-registered fallback (lowest calibration error with enough accepted fields), not a target-meeting safe automation point.

Scope of accepted-field counts: they cover eligible (CORD-annotated) rows only. The routing policy also approved grounded fields with no CORD label (unscoreable): 72 on validation and 29 on eval. Those fields have no correctness label and are not part of the error-rate denominator.

Estimator minus baseline paired differences (same documents; negative Brier/ECE difference or positive AUROC/AP difference means the estimator is better):

- validation: vs ocr_confidence: 4/4 paired 95% CIs exclude 0 (brier -0.087, ece10 -0.072, auroc +0.263, average_precision +0.170); vs status_validated: 4/4 paired 95% CIs exclude 0 (brier -0.293, ece10 -0.360, auroc +0.208, average_precision +0.108); vs sroie_model: 4/4 paired 95% CIs exclude 0 (brier -0.339, ece10 -0.382, auroc +0.305, average_precision +0.205).
- eval: vs ocr_confidence: 2/4 paired 95% CIs exclude 0 (brier -0.037, ece10 +0.014, auroc +0.171, average_precision +0.156); vs status_validated: 4/4 paired 95% CIs exclude 0 (brier -0.230, ece10 -0.345, auroc +0.163, average_precision +0.119); vs sroie_model: 4/4 paired 95% CIs exclude 0 (brier -0.207, ece10 -0.301, auroc +0.179, average_precision +0.177).

## 11. Limitations of the conclusion

- The estimator is a better ranking score than the three baselines, but that does not make it an automation-safe gate at a 5% error rate. The evidence gate leaves a small accepted pool (86 validation fields, 13 auto-approved document-runs), and most accepted fields come from rule-based/OCR backends (75 of 86 on validation, 26 of 27 on eval).
- Calibration is imperfect: ECE10 is about 0.09 on validation; the temperature is fitted on 359 calibration rows, and the training labels are value-correctness labels pooled across five extraction backends.
- Five backends are pooled into one model, so backend-specific behaviour is only visible in descriptive subgroups; per-backend models were not justified by sample size.
- Eight validation document-runs failed (4 documents in each VLM backend, truncated JSON). Failed runs produce no fields, are kept out of eligibility, and route to review, but they reduce the effective VLM sample.
- Bootstrap intervals use 2000 document-level resamples with a fixed seed; they describe this CORD sample and do not cover dataset shift, new extractors, or the sealed official CORD test split.

## 12. Next research direction

1. Measure the estimator only on the evidence-grounded production subset (where automation is actually allowed) and collect more labelled examples from that subset; the current accepted pool is too small and too error-prone for a 5% target.
2. Improve the extractors on grounded fields (OCR confidence is anti-informative on CORD: AUROC 0.43 on calibration, 0.56 on validation), because a routing score cannot create correct extracted values.
3. Constrain VLM JSON output (stop reasons, retry, schema-constrained decoding) to remove the truncation failures, and record the failure flag in serving metadata so failed runs cannot look like empty extractions.
4. Evaluate per-backend or per-source reliability only after each subgroup meets a pre-registered sample floor; the fixed SROIE model does not transfer to CORD features (AUROC 0.39 calibration, 0.52 validation).
5. Revisit the operating rule with a cost-weighted review budget and a target that the accepted pool can actually support.

The estimator is compared with the existing baselines on the same eligible rows and same documents; gains are prediction-quality gains only. The evidence-grounding routing gate was never relaxed, and the official CORD test split was not accessed.

