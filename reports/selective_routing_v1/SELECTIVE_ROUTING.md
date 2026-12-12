# Selective routing with the calibration-trained reliability model

- split: `validation` (62 documents); test split sealed
- policy: `configs\routing\sroie_rulebased_calonly_p95.json` selected on `calibration`
- model: `reports\reliability_calibration_v1\model.json` (sha256 `9312981547747615…`)
- policy sha256: `6fe16e6780c604be…`
- manifest assignment hash: `613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2`
- code commit: `431e11dbecbb2dc30f92a8e9d88f7585f85cff27` (dirty: False)
- bootstrap: 2000 document-level resamples, seed 20261212

Routing controls which produced values are accepted. It does not change
the extractor, so these numbers are acceptance behaviour, not accuracy.

## Selected policy (frozen before evaluation)

| field | threshold | calibration precision | cal accepted | target reachable |
|---|---|---|---|---|
| document_date | 0.05 | 0.972 | 72 | yes |
| supplier_address | 0.48 | 1.000 | 1 | no |
| supplier_name | 0.43 | 1.000 | 13 | yes |
| total | 0.61 | 0.818 | 22 | no |
| default | 0.88 | 0.959 | 74 | yes |

## Aggregate result (validation)

| metric | value | 95% CI | count |
|---|---|---|---|
| accepted-field precision | 0.800 | [0.714, 0.882] | 75 accepted scoreable |
| field automation coverage | 0.302 | [0.250, 0.363] | 75 / 248 scoreable fields |
| field review rate | 0.659 | [0.593, 0.716] | 145 / 220 considered fields |
| field rejection rate | 0.036 | [0.013, 0.065] | 8 / 220 considered fields |
| document auto-approval coverage | 0.000 | [0.000, 0.000] | 0 / 62 documents |
| document review rate | 1.000 | [1.000, 1.000] | 62 documents |
| document rejection (failed) rate | 0.000 | [0.000, 0.000] | 0 documents |

## Per-field result (validation)

| field | accepted precision | 95% CI | accepted | scoreable | coverage | review | rejected |
|---|---|---|---|---|---|---|---|
| supplier_name | 0.692 | [0.417, 0.929] | 13 | 62 | 0.210 | 47 | 0 |
| supplier_address | n/a | n/a | 0 | 62 | 0.000 | 50 | 0 |
| document_date | 0.854 | [0.745, 0.955] | 48 | 62 | 0.774 | 0 | 0 |
| total | 0.714 | [0.429, 0.929] | 14 | 62 | 0.226 | 48 | 8 |

## 95% accepted-field precision target

Demonstrated: **no**.

- point precision 0.800 is below 0.95
- 95% CI lower bound 0.714 is below 0.95

The target counts as demonstrated only when the point estimate AND the
95% interval lower bound reach 0.95 with at least 30 accepted scoreable fields.

## Comparison with the current routing policy

| policy | doc auto | doc review | accepted-field precision | field coverage | accepted n |
|---|---|---|---|---|---|
| selected | 0.000 | 1.000 | 0.800 | 0.302 | 75 |
| selected_total_gates | 0.177 | 0.823 | 0.800 | 0.302 | 75 |
| accept_validated (current gate) | 0.742 | 0.258 | 0.480 | 0.823 | 204 |
| accept_all | 1.000 | 0.000 | 0.462 | 0.855 | 212 |
| previous_p95_policy (reference) | 0.016 | 0.984 | 0.855 | 0.250 | 62 |

## Why fields were routed where they were (validation)

| reason | count |
|---|---|
| optional_field_not_produced | 28 |
| required_field_missing | 8 |
| score_at_or_above_threshold | 75 |
| score_below_threshold | 137 |

## Risk-coverage curve (validation, uniform threshold)

| threshold | field coverage | accepted precision | accepted fields | doc auto | doc review |
|---|---|---|---|---|---|
| 0.05 | 0.847 | 0.467 | 210 | 0.565 | 0.435 |
| 0.10 | 0.827 | 0.473 | 205 | 0.532 | 0.468 |
| 0.15 | 0.758 | 0.511 | 188 | 0.435 | 0.565 |
| 0.20 | 0.706 | 0.537 | 175 | 0.387 | 0.613 |
| 0.25 | 0.637 | 0.563 | 158 | 0.339 | 0.661 |
| 0.30 | 0.560 | 0.597 | 139 | 0.194 | 0.806 |
| 0.35 | 0.512 | 0.654 | 127 | 0.177 | 0.823 |
| 0.40 | 0.435 | 0.704 | 108 | 0.129 | 0.871 |
| 0.45 | 0.347 | 0.756 | 86 | 0.032 | 0.968 |
| 0.50 | 0.294 | 0.795 | 73 | 0.016 | 0.984 |
| 0.55 | 0.266 | 0.803 | 66 | 0.000 | 1.000 |
| 0.60 | 0.254 | 0.810 | 63 | 0.000 | 1.000 |
| 0.65 | 0.242 | 0.833 | 60 | 0.000 | 1.000 |
| 0.70 | 0.238 | 0.847 | 59 | 0.000 | 1.000 |
| 0.75 | 0.234 | 0.862 | 58 | 0.000 | 1.000 |
| 0.80 | 0.234 | 0.862 | 58 | 0.000 | 1.000 |
| 0.85 | 0.214 | 0.868 | 53 | 0.000 | 1.000 |
| 0.90 | 0.185 | 0.848 | 46 | 0.000 | 1.000 |
| 0.95 | 0.149 | 0.865 | 37 | 0.000 | 1.000 |
