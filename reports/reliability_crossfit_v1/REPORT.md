# Leakage-free reliability evaluation

The base estimator is fit on the TRAIN split only. The calibration split
is never used to fit the base model. Calibration is measured with
document-level cross-fitting: each fold's temperature comes from the other
folds, so no document is scored by a calibrator that saw its label. The
deployment temperature is then fit on the full calibration split (T = 0.95). The validation split is evaluated
once with the frozen deployment model. The test split was not loaded.

- base fit split: `train`
- calibrator fit split: `calibration`
- folds: 5, cross-fit seed: 20261212, base seed: 42
- bootstrap: 2000 document-level resamples, seed 20261212
- manifest assignment hash: `613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2`
- model sha256: `633fd20f8b3e0054bfda5c092a303b9dcffab5e6ea72cf92e307584f6784471d`
- code commit: `1ec64178410afe90241b74d0531e154e4c7b5717` (dirty: False)

## Metric families (the distinction matters)

| family | meaning |
|---|---|
| calibration_cross_fitted | held-out-fold temperatures only; no document scored by a calibrator fitted on its own label (honest) |
| calibration_in_sample | deployment temperature fitted and scored on the same calibration rows (optimistic) |
| train_in_sample | base model scored on its own training rows (optimistic) |
| validation | frozen deployment model, one evaluation on the validation split (honest, held out) |

| family | rows | docs | Brier | ECE10 | AUROC | AvgPrec |
|---|---|---|---|---|---|---|
| calibration_cross_fitted | 306 | 90 | 0.1611 | 0.0837 | 0.8468 | 0.8778 |
| calibration_in_sample | 306 | 90 | 0.1610 | 0.0827 | 0.8468 | 0.8776 |
| train_in_sample | 1261 | 367 | 0.1548 | 0.0481 | 0.8526 | 0.8318 |
| validation | 212 | 60 | 0.1746 | 0.0810 | 0.8183 | 0.8104 |

### 95% intervals for the honest families

| family | Brier | ECE10 | AUROC | AvgPrec |
|---|---|---|---|---|
| calibration_cross_fitted | [0.1422, 0.1803] | [0.0655, 0.1326] | [0.8088, 0.8844] | [0.8456, 0.9097] |
| validation | [0.1466, 0.2029] | [0.0661, 0.1546] | [0.7631, 0.8702] | [0.7379, 0.8723] |

## Raw OCR confidence baseline and paired differences

| rows | Brier | ECE10 | AUROC | AvgPrec |
|---|---|---|---|---|
| calibration_cross_fitted_rows | 0.3392 | 0.3011 | 0.5879 | 0.5867 |
| validation_rows | 0.3530 | 0.3459 | 0.6484 | 0.6456 |

Paired document-level differences (model minus OCR confidence):

| split | metric | difference | 95% CI |
|---|---|---|---|
| calibration_cross_fitted | auroc | +0.2589 | [+0.2026, +0.3164] |
| calibration_cross_fitted | average_precision | +0.2911 | [+0.2159, +0.3543] |
| calibration_cross_fitted | brier | -0.1781 | [-0.2244, -0.1321] |
| calibration_cross_fitted | ece10 | -0.2173 | [-0.2733, -0.1352] |
| validation | auroc | +0.1699 | [+0.0953, +0.2509] |
| validation | average_precision | +0.1648 | [+0.0583, +0.2611] |
| validation | brier | -0.1784 | [-0.2310, -0.1240] |
| validation | ece10 | -0.2649 | [-0.3181, -0.1555] |

## Per field

| field | crossfit rows | crossfit Brier | crossfit ECE | crossfit AUROC | validation rows | validation Brier | validation ECE | validation AUROC |
|---|---|---|---|---|---|---|---|---|
| document_date | 72 | 0.0261 | 0.0769 | 0.9286 | 48 | 0.1212 | 0.0556 | 0.6934 |
| supplier_address | 69 | 0.1717 | 0.1404 | 0.7477 | 50 | 0.1721 | 0.1277 | 0.7083 |
| supplier_name | 89 | 0.1781 | 0.1390 | 0.8454 | 60 | 0.1759 | 0.1143 | 0.8222 |
| total | 76 | 0.2595 | 0.1289 | 0.6201 | 54 | 0.2230 | 0.1880 | 0.7102 |

## Calibration vs validation feature distributions (largest shifts)

| feature | calibration mean (sd) | validation mean (sd) | standardized difference |
|---|---|---|---|
| ocr_conf | 0.812 (0.157) | 0.798 (0.160) | -0.086 |
| status_validated | 0.951 (0.216) | 0.962 (0.191) | +0.055 |
| doc_arith_error | 0.160 (0.367) | 0.142 (0.349) | -0.052 |
| doc_issue_count | 1.275 (0.913) | 1.231 (0.835) | -0.050 |
| field_ambiguous | 0.118 (0.322) | 0.132 (0.339) | +0.044 |
| f_supplier_address | 0.225 (0.418) | 0.236 (0.425) | +0.025 |

## Feature importance (standardized coefficients, base model)

| feature | coefficient | train sd | standardized | direction |
|---|---|---|---|---|
| f_document_date | +2.927 | 0.421 | +1.2334 | higher means more likely correct |
| f_supplier_address | -2.711 | 0.424 | -1.1503 | lower means more likely correct |
| ocr_conf | +4.498 | 0.166 | +0.7483 | higher means more likely correct |
| raw_len | +0.026 | 23.642 | +0.6155 | higher means more likely correct |
| doc_arith_error | -0.672 | 0.309 | -0.2078 | lower means more likely correct |
| f_supplier_name | -0.320 | 0.454 | -0.1452 | lower means more likely correct |
| doc_issue_count | +0.158 | 0.848 | +0.1339 | higher means more likely correct |
| field_ambiguous | +0.166 | 0.323 | +0.0537 | higher means more likely correct |
| status_validated | -0.303 | 0.171 | -0.0519 | lower means more likely correct |
| is_money | +0.102 | 0.430 | +0.0440 | higher means more likely correct |

Every feature is built from serving-time information (OCR confidence,
validation status, issue codes, value length, field identity). No
ground-truth outcome or label-derived value enters the feature builder;
`tests/unit/test_calibration.py` exercises that builder.

## Overfitting and sample size

| diagnostic | value |
|---|---|
| train AUROC | 0.8526 |
| calibration cross-fitted AUROC | 0.8468 |
| validation AUROC | 0.8183 |
| train → crossfit AUROC gap | +0.0058 |
| in-sample minus crossfit calibration Brier | -0.0000 |
| in-sample minus crossfit calibration ECE | -0.0010 |

Calibration has 306 produced values from 90 documents (positive rate 0.516). Validation has 212 values from 60 documents. Intervals are wide;
per-field comparisons rest on small counts and should not be over-read.

## Files

- `model.json` — deployment model (base coefficients + calibration temperature)
- `metrics.json` — every number in this report, with provenance
- `predictions.jsonl` — cross-fitted calibration rows and validation rows
- `fold_assignment.json` — document-to-fold assignment and fold temperatures
