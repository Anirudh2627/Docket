# Field-level partial automation (validation)

- split: `validation` (62 documents); sealed; not loaded
- model: `reports\reliability_crossfit_v1\model.json` sha256 `633fd20f8b3e0054…`
- policy: `configs\routing\sroie_crossfit_p95.json` sha256 `7d1cfe14d96d7e61…`
- policy selected on `calibration` via `cross_fitted`
- business config: `configs\business\sroie_fields.json` sha256 `e1d1e19d37cec42b…`
- mandatory fields: total; document gates: total
- bootstrap: 2000 document-level resamples, seed 20261212
- code commit: `003de123ec311b97f7dd7fda89b3f4715c45dd3b` (dirty: False)

A field can be accepted without accepting the whole document. Document
approval requires only the business-configured mandatory fields. Routing
changes which values are accepted, not the extractor's accuracy.

## Aggregate (validation)

| metric | value | 95% CI | counts |
|---|---|---|---|
| accepted-field precision | 0.831 | [0.742, 0.912] | 59 correct / 71 scored accepted |
| coverage over produced values | 0.335 | [0.278, 0.402] | 71 / 212 produced |
| coverage over expected fields | 0.286 | [0.234, 0.347] | 71 / 248 GT-present |
| human-review rate (fields) | 0.665 | [0.597, 0.722] | 141 reviewed |
| rejection rate (fields) | 0.000 | [0.000, 0.000] | 0 invalid |
| missing-field rate | 0.145 | [0.093, 0.206] | 36 missing |
| document completion | 0.871 | [0.774, 0.952] | 54 / 62 |
| mandatory-field satisfaction | 0.145 | [0.065, 0.242] | 9 / 62 |
| document auto-approval | 0.145 | [0.065, 0.242] | 9 documents |
| document human review | 0.855 | [0.758, 0.935] | 53 documents |

## 95% accepted-field precision target

Demonstrated: **no**.

- point precision 0.831 is below 0.95
- 95% CI lower bound 0.742 is below 0.95

## Per field

| field | precision | 95% CI | accepted | produced | expected | coverage/produced | review | rejected | missing |
|---|---|---|---|---|---|---|---|---|---|
| supplier_name | 0.750 | [0.500, 1.000] | 12 | 60 | 62 | 0.200 | 48 | 0 | 2 |
| supplier_address | 1.000 | [1.000, 1.000] | 2 | 50 | 62 | 0.040 | 48 | 0 | 12 |
| document_date | 0.854 | [0.745, 0.955] | 48 | 48 | 62 | 1.000 | 0 | 0 | 14 |
| total | 0.778 | [0.455, 1.000] | 9 | 54 | 62 | 0.167 | 45 | 0 | 8 |

Per-field 95% target checks:

- `supplier_name`: not demonstrated (point 0.750, CI low 0.500, n=12)
- `supplier_address`: not demonstrated (point 1.000, CI low 1.000, n=2)
- `document_date`: not demonstrated (point 0.854, CI low 0.745, n=48)
- `total`: not demonstrated (point 0.778, CI low 0.455, n=9)

## Comparison with baselines

| policy | accepted precision | field coverage/produced | doc auto |
|---|---|---|---|
| frozen | 0.831 | 0.335 | 0.145 |
| accept_all (no router) | 0.462 | 1.000 | 0.871 |
| accept_validated (status rule) | 0.480 | 0.962 | 0.742 |

## Risk-coverage curve (validation, uniform threshold)

| threshold | precision | coverage/produced | coverage/expected | accepted | doc auto | mandatory satisfied |
|---|---|---|---|---|---|---|
| 0.05 | 0.473 | 0.976 | 0.835 | 207 | 0.742 | 0.871 |
| 0.10 | 0.513 | 0.882 | 0.754 | 187 | 0.742 | 0.839 |
| 0.15 | 0.534 | 0.821 | 0.702 | 174 | 0.726 | 0.823 |
| 0.20 | 0.552 | 0.769 | 0.657 | 163 | 0.694 | 0.790 |
| 0.25 | 0.574 | 0.698 | 0.597 | 148 | 0.694 | 0.790 |
| 0.30 | 0.615 | 0.637 | 0.544 | 135 | 0.629 | 0.694 |
| 0.35 | 0.661 | 0.585 | 0.500 | 124 | 0.597 | 0.661 |
| 0.40 | 0.714 | 0.528 | 0.452 | 112 | 0.484 | 0.532 |
| 0.45 | 0.747 | 0.448 | 0.383 | 95 | 0.419 | 0.452 |
| 0.50 | 0.773 | 0.354 | 0.302 | 75 | 0.323 | 0.355 |
| 0.55 | 0.800 | 0.307 | 0.262 | 65 | 0.274 | 0.274 |
| 0.60 | 0.845 | 0.274 | 0.234 | 58 | 0.161 | 0.161 |
| 0.65 | 0.870 | 0.255 | 0.218 | 54 | 0.097 | 0.097 |
| 0.70 | 0.878 | 0.231 | 0.198 | 49 | 0.048 | 0.048 |
| 0.75 | 0.864 | 0.208 | 0.177 | 44 | 0.000 | 0.000 |
| 0.80 | 0.881 | 0.198 | 0.169 | 42 | 0.000 | 0.000 |
| 0.85 | 0.895 | 0.179 | 0.153 | 38 | 0.000 | 0.000 |
| 0.90 | 0.889 | 0.170 | 0.145 | 36 | 0.000 | 0.000 |
| 0.95 | 0.952 | 0.099 | 0.085 | 21 | 0.000 | 0.000 |
