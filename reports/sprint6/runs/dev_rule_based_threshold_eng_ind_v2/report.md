# Real-split evaluation

- Dataset: `cord` 2.0.0
- Split: `dev` (24 documents)
- Extractor: `rule_based` v0.1.0
- Device: `cpu`

## Extraction

- Exact-document accuracy: 4/24
- Micro field accuracy: 0.6830985915492958
- Macro field accuracy: 0.681159420289855
- Missing-field rate: 0.75 (39/52)
- Hallucination rate: 0.011111111111111112 (1/90)
- Schema-valid documents: 24/24

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 23 | 0.5217391304347826 | 0.5 | 0.21428571428571427 | 0.3 |
| tax | 23 | 0.5652173913043478 | None | 0.0 | None |
| service_charge | 24 | 0.9166666666666666 | 0.0 | 0.0 | None |
| discount_total | 24 | 0.9583333333333334 | 0.0 | None | None |
| other_adjustments | 24 | 0.9166666666666666 | None | 0.0 | None |
| total | 24 | 0.20833333333333334 | 0.8333333333333334 | 0.20833333333333334 | 0.33333333333333337 |

## Evidence

- Evidence checked: 15/15 produced fields
- Evidence match rate: 1.0 (15/15)
- Unsupported prediction rate: 0.0 (0/15)
- Incorrect field-assignment rate: 0.0 (0/15)
- OCR/VLM disagreement rate: 0.0 (0/15)

## Selective automation

- Accepted fields: 0 (precision None, error rate None)
- Field coverage of produced values: 0.0
- Field coverage of GT-present fields: 0.0
- Document decisions: {'auto_approve': 0, 'human_review': 24, 'retry_with_stronger_model': 0, 'failed': 0}
- Human-review rate: 1.0
- Auto-approved document error rate: None (0/0)

## Performance

- Model load: None s
- Total latency mean/median/P95: 1523.56 / 910.12 / 2957.39 ms
- Peak process RSS: 577.7 MB
- Peak accelerator memory: None MB

## Notes

- This is a real dataset split, not a production benchmark.
- Evidence match uses only checked fields; image-only VLM values are unchecked, not verified.
- Risk-coverage ordering is heuristic, not a calibrated probability.
- The official CORD test split was not downloaded or accessed.
