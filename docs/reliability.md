# Field-level reliability estimation (Milestone 5)

Estimates how likely a *produced* field value is to be correct, from evidence
the pipeline already has. Trained on real SROIE runs of the rule_based
backend; everything below is measured, reproducible, and pinned to the
`sroie_v1` split manifest.

## What the estimand is

- One example = one field value the system actually produced on one document.
- Label: 1 iff the normalized value exactly matches normalized ground truth
  (the M3 `correct` outcome). `incorrect` and `false_positive` → 0.
- Fields with no produced value (missed), unscoreable fields, and fields the
  dataset doesn't annotate are out of scope — there is nothing to accept.
- This is explicitly **not** a claim about whether the field exists on the
  document; it is P(value correct | value produced).

## Features (all from pipeline evidence, no new inference)

`ocr_conf` (line confidence, −1 when absent), `has_conf`,
`status_validated` (business validation promoted the field),
`field_ambiguous` (ambiguity warning on the field), `doc_arith_error`,
`doc_issue_count`, `raw_len`, `is_money`, plus one-hot field identity.
No fabricated confidence: nothing here exists unless the engine or the
validator actually produced it.

## Correction: leakage-free cross-fitted protocol (2026-12-12)

The earlier run below fit the base estimator **and** the temperature on the
calibration split, then selected routing thresholds on scores from that same
fit. That is in-sample policy selection and it is optimistic. The current
protocol removes that leak:

1. Base logistic model fit on the **train** split only (1261 values, 367
documents).
2. Calibration split scored with that base model (306 values, 90 documents).
No calibration label touches the base fit.
3. **Document-level 5-fold cross-fitting** of the temperature inside
calibration: each fold is scored by a temperature fitted on the other folds.
No document is evaluated by a calibrator that saw its label.
4. Deployment temperature fitted on the full calibration split (T = 0.95) for
the frozen model.
5. Routing thresholds selected from the **cross-fitted** calibration scores
(see docs/routing.md).
6. Validation evaluated once with the frozen model and policy; test sealed.

All numbers below come from `reports/reliability_crossfit_v1/`:

| family | rows | docs | Brier | ECE10 | AUROC | AvgPrec |
|---|---|---|---|---|---|---|
| validation (frozen deployment) | 212 | 60 | 0.1746 | 0.0810 | 0.8183 | 0.8104 |
| calibration, cross-fitted | 306 | 90 | 0.1611 | 0.0837 | 0.8468 | 0.8778 |
| calibration, in-sample | 306 | 90 | 0.1610 | 0.0827 | 0.8468 | 0.8776 |
| train, in-sample | 1261 | 367 | 0.1548 | 0.0481 | 0.8526 | 0.8318 |

Validation intervals (document bootstrap, 2000 resamples, seed 20261212):
Brier [0.1466, 0.2029], ECE10 [0.0661, 0.1546], AUROC [0.7631, 0.8702],
average precision [0.7379, 0.8723]. Cross-fitted calibration intervals:
Brier [0.1422, 0.1803], ECE10 [0.0655, 0.1326], AUROC [0.8088, 0.8844],
average precision [0.8456, 0.9097].

The distinction matters: in-sample calibration looks almost identical here
(Brier 0.1610 vs cross-fitted 0.1611, ECE 0.0827 vs 0.0837) because the
calibrator is a single temperature and the folds agree (0.90–1.00). The
honest statement is therefore narrow: on this data, in-sample calibration
was not much optimistic, but the corrected protocol is what the numbers now
rest on, and threshold selection uses only cross-fitted scores.

Against raw OCR confidence on validation: Brier −0.1784 [−0.2310, −0.1240],
ECE −0.2649 [−0.3181, −0.1555], AUROC +0.1699 [0.0953, 0.2509], average
precision +0.1648 [0.0583, 0.2611]. The estimator is clearly better than OCR
confidence under the corrected protocol.

Per field (validation): date Brier 0.1212, ECE 0.0556, AUROC 0.6934;
name 0.1759 / 0.1143 / 0.8222; address 0.1721 / 0.1277 / 0.7083;
total 0.2230 / 0.1880 / 0.7102. Date improved over the earlier run; total is
still the hardest field.

Overfitting: train→calibration cross-fitted AUROC gap is 0.0058, and the
in-sample minus cross-fitted calibration Brier gap is −0.00005. The model is
not visibly overfit; the small feature set and L2 penalty help. The largest
standardized coefficients are field identity (`f_document_date` +1.23,
`f_supplier_address` −1.15), OCR confidence (+0.75), and raw value length
(+0.62). Every feature is serving-time information; no label-derived value
enters the feature builder.

The honest verdict does not change: ECE10 = 0.081 on validation is above the
pre-registered 0.05 bar, so the score is a **risk score, not a calibrated
probability**. It ranks correctness well (AUROC 0.818) but routing must use
it with the validation-side caution recorded in docs/routing.md.

Limitations: 90 calibration documents (306 values) support one temperature,
not per-field calibrators; intervals remain wide; feature distribution
shifts between calibration and validation are reported in REPORT.md, and the
largest are small. Fewer than 30 validation documents have an accepted total
under the frozen policy, so field-level calibration judgments for `total`
rest on thin data.

Artifacts: `reports/reliability_crossfit_v1/{model.json, metrics.json,
REPORT.md, predictions.jsonl, fold_assignment.json}`. Reproduce with
`scripts/fit_crossfit_reliability.py` and render `REPORT.md` with
`scripts/render_crossfit_report.py`.

## Historical: calibration-only in-sample run (superseded)

The section below records the earlier calibration-only run. Its model was fit
on calibration labels and its thresholds were selected on scores from that
same fit, so treat it as in-sample and superseded by the corrected protocol
above. It is kept for provenance, not as a current result.

## Model & training discipline

Logistic regression (scikit-learn at train time; inference is a pure-Python
dot product). Saved as **JSON coefficients — no pickle** anywhere.
Deterministic (seed 42). Temperature scaling is fit by a NLL grid search.

This milestone uses `--calibration-only`: the model AND the temperature are
fit on the calibration split only (93 documents, 306 produced field values).
No train, validation, or test label is used for fitting, feature selection,
calibration, or thresholds. Split roles are enforced by document-id sets from
the manifest, with a hard disjointness check (`assert_disjoint`) and the
sealed-test-split friction flag. Unit-tested.

Evaluation uses the existing 62-document validation run. 60 of those 62
documents produced at least one scored field value; the other 2 produced
none, so they carry no reliability row. Bootstrap intervals resample whole
documents.

## Results (validation split; 212 scored field values, 60 documents)

Run `reliability_calibration_v1`, from commit `847e2c7`, 2026-12-12.

| Score | Brier ↓ (95% CI) | ECE10 ↓ (95% CI) | AUROC ↑ (95% CI) | AvgPrec ↑ (95% CI) |
|---|---|---|---|---|
| **learned logistic** | **0.1789** [0.1507, 0.2078] | **0.1002** [0.0712, 0.1563] | **0.8092** [0.7533, 0.8628] | **0.7757** [0.6891, 0.8561] |
| OCR confidence | 0.3530 | 0.3459 | 0.6484 | 0.6456 |
| fixed rule (validated) | 0.5000 | 0.5000 | 0.5351 | 0.4701 |

Paired document-level comparison with OCR confidence: Brier difference
**-0.1741** (95% CI [-0.2272, -0.1204], no replicate crossed zero), AUROC
difference **+0.1608** (95% CI [0.0790, 0.2474]). These are prediction-quality
differences; they are not extraction improvements.

Selective accuracy (learned model, validation):

| coverage | 10% | 20% | 30% | 40% | 50% | 100% |
|---|---|---|---|---|---|---|
| field accuracy | 0.818 | 0.767 | 0.688 | 0.624 | 0.557 | 0.462 |

Per-field (validation):

| Field | n | Brier | ECE10 | AUROC |
|---|---|---|---|---|
| supplier_name | 60 | 0.1882 | 0.0655 | 0.7760 |
| supplier_address | 50 | 0.1664 | 0.1277 | 0.7171 |
| total | 54 | 0.2154 | 0.1475 | 0.7184 |
| document_date | 48 | 0.1394 | 0.1257 | 0.4390 |

`document_date` is at or below chance in this small sample despite its high
accuracy: most dates are correct, and OCR confidence does not distinguish
the wrong ones. Per-field intervals are in `metrics.json`.

## Honest verdict

Per the pre-registered rule (ECE10 < 0.05 to claim calibration), the output
is a **risk score, not a calibrated probability** (ECE10 = 0.100). It
separates correct from incorrect produced values much better than raw OCR
confidence (AUROC 0.81 vs 0.65; Brier about half), and the ranking is usable:
the top 10% of field values are 82% correct versus 46% for accepting all.
That is still far from a 95% auto-approval bar. The estimator predicts
correctness; it does not improve extraction accuracy.

Caveats, stated plainly:
- n=212 eval field values is small; the confidence intervals above are wide.
- Evaluated on ONE dataset (SROIE), ONE backend (rule_based), ONE document
  type (receipts). No calibration or ranking claim transfers to CORD,
  invoices, VLM outputs, or other domains.
- Labels inherit GT quality: some "incorrect" labels may be GT errors, so
  measured reliability is a lower bound.
- Temperature (T=0.75) was fit on 306 calibration rows with a 0.05 grid.

## Reproduce

```bash
# 1) predictions for the calibration and validation splits
python scripts/run_evaluation.py --dataset sroie \
    --root data/raw/sroie-mirror/ICDAR-2019-SROIE-27be4271b251c256f695acbade9a801bffe85994/data \
    --split-manifest experiments/splits/sroie_v1.manifest.json \
    --split calibration --out-dir experiments/runs/sroie_cal_rule_based_tess540
python scripts/run_evaluation.py ... --split validation \
    --out-dir experiments/runs/sroie_val_rule_based_tess540

# 2) fit on calibration only and evaluate on validation
python scripts/train_estimator.py \
  --manifest experiments/splits/sroie_v1.manifest.json \
  --calib-split calibration --eval-split validation \
  --calib-pred experiments/runs/sroie_cal_rule_based_tess540/predictions.jsonl \
  --eval-pred  experiments/runs/sroie_val_rule_based_tess540/predictions.jsonl \
  --calibration-only --out-dir reports/reliability_calibration_v1
```

Artifacts: `reports/reliability_calibration_v1/{model.json, metrics.json,
reliability_predictions.jsonl}`. `metrics.json` contains point metrics,
document-level bootstrap intervals, reliability bins (reliability-diagram
data), the risk-coverage curve, per-field metrics, the paired comparison
with OCR confidence, and provenance (split hashes, feature definitions,
seed, model hash, git commit, environment). The `test` split was not touched.
