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
