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
Deterministic (seeded). Temperature scaling fit on the calibration split
(grid search on NLL; result T=0.95, i.e. essentially no correction needed).

Split roles enforced by document-id sets from the manifest, with a hard
disjointness check (`assert_disjoint`) and the sealed-test-split friction
flag. Unit-tested. Train=1258 rows / calib=304 / eval(validation)=214.

## Results (validation split, 62 docs, 214 scored field values)

| Score | Brier ↓ | ECE10 ↓ | AvgPrec ↑ | risk@cov50 ↓ |
|---|---|---|---|---|
| **learned logistic** | **0.170** | **0.068** | **0.803** | **0.308** |
| OCR confidence baseline | 0.348 | 0.330 | 0.659 | 0.430 |
| fixed rule (accept if validated) | 0.505 | 0.505 | 0.455 | 0.542 |

Selective risk (learned model, validation):

| coverage | 10% | 20% | 30% | 40% | 50% | 100% |
|---|---|---|---|---|---|---|
| field precision | 0.857 | 0.860 | 0.859 | 0.756 | 0.692 | 0.467 |

Per-field (eval): document_date base rate 0.86 vs supplier_address 0.24 —
field identity carries real signal because the baseline's competence varies
strongly by field; ECE per field 0.10–0.17.

## Honest verdict

Per the pre-registered rule (ECE10 < 0.05 to claim calibration), the output
is a **risk score, not a calibrated probability** (ECE10 = 0.068). It
discriminates clearly better than OCR confidence alone (Brier ~2× better,
AP 0.80 vs 0.66) and produces a usable ranking: accepting the top ~30% of
field values runs at ~86% field precision vs 47% for accept-everything.
That is nowhere near a 95%+ auto-approval bar — the underlying baseline is
weak, and no estimator can rank garbage-first into accuracy. What it does
give Milestone 6: a monotone, auditable score to threshold, plus per-field
base rates that justify per-field thresholds.

Caveats, stated plainly:
- n=214 eval rows is small; treat all numbers above as ±few-points estimates.
- Evaluated on ONE dataset (SROIE), ONE backend (rule_based), ONE document
  type (receipts). **No calibration or ranking claim transfers to CORD,
  invoices, VLM outputs, or other domains** — dataset shift was only lightly
  probed (positive rates: train 0.46, calib 0.52, eval 0.47).
- Labels inherit GT quality: SROIE transcription quirks mean some "incorrect"
  labels are arguably GT errors (see docs/evaluation.md) — measured
  reliability is a lower bound.
- Temperature was fit on 304 rows; coarse grid (0.05 steps). Fine.

## Reproduce

```bash
# 1) prediction runs (rule_based + tesseract, identical config each time)
python scripts/run_evaluation.py ... --split train --offset 0 --limit 190 --out-dir experiments/runs/sroie_train_rulebased_v1_a
python scripts/run_evaluation.py ... --split train --offset 190       --out-dir experiments/runs/sroie_train_rulebased_v1_b
python scripts/run_evaluation.py ... --split calibration              --out-dir experiments/runs/sroie_cal_rulebased_v1
python scripts/run_evaluation.py ... --split validation               --out-dir experiments/runs/sroie_val_rulebased_v2
# (full flags in docs/evaluation.md; ~35 min CPU total)

# 2) fit + evaluate
python scripts/train_estimator.py \
  --manifest experiments/splits/sroie_v1.manifest.json \
  --train-pred experiments/runs/sroie_train_rulebased_v1_a/predictions.jsonl \
  --train-pred experiments/runs/sroie_train_rulebased_v1_b/predictions.jsonl \
  --calib-pred experiments/runs/sroie_cal_rulebased_v1/predictions.jsonl \
  --eval-pred  experiments/runs/sroie_val_rulebased_v2/predictions.jsonl \
  --out-dir reports/reliability_v1
```

Artifacts: `reports/reliability_v1/{model.json, metrics.json,
reliability.png, coverage_risk.png}` (plots are written locally when
matplotlib is installed; they are not committed). The `test` split was not touched by
anything in this milestone.
