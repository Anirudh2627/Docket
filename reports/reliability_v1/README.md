# reliability_v1 — REAL results (SROIE validation split)

Produced 2026-10-16 by `scripts/train_estimator.py` on rule_based +
tesseract 5.3.0 predictions over the `sroie_v1` manifest splits
(train 1258 rows / calibration 304 / validation 214 scored field values).

- `model.json` — logistic reliability model (JSON coefficients, no pickle),
  temperature 0.95 fit on the calibration split.
- `metrics.json` — Brier/ECE10/reliability bins/coverage-risk/PR, per-field
  breakdown, and the two baselines (OCR confidence, fixed rule).
- `reliability.png`, `coverage_risk.png` — evaluation plots. They are
  generated locally by `scripts/train_estimator.py` when matplotlib is
  installed and are **not committed** (they do not exist in this directory).

Headline (honest): the learned score beats both baselines (Brier 0.170 vs
0.348/0.505; AP 0.803) but ECE10=0.068 ≥ 0.05 → it is a **risk score, not a
calibrated probability**. Top-30% coverage runs at ~86% field precision vs
47% accept-everything. Details and caveats: `docs/reliability.md`.

Reproduction commands: `docs/reliability.md`. The sealed `test` split was
not used.
