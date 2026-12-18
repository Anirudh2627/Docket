# Real-split evaluation

- Dataset: `cord` 2.0.0
- Split: `dev` (24 documents)
- Extractor: `rule_based` v0.1.0
- Device: `cpu`

## Extraction

- Exact-document accuracy: 3/24
- Micro field accuracy: 0.676056338028169
- Macro field accuracy: 0.6742149758454107
- Missing-field rate: 0.8653846153846154 (45/52)
- Hallucination rate: 0.0 (0/90)
- Schema-valid documents: 24/24

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 23 | 0.5217391304347826 | 1.0 | 0.21428571428571427 | 0.35294117647058826 |
| tax | 23 | 0.5652173913043478 | None | 0.0 | None |
| service_charge | 24 | 0.9166666666666666 | None | 0.0 | None |
| discount_total | 24 | 1.0 | None | None | None |
| other_adjustments | 24 | 0.9166666666666666 | None | 0.0 | None |
| total | 24 | 0.125 | 0.75 | 0.125 | 0.21428571428571427 |

## Evidence

- Evidence checked: 8/8 produced fields
- Evidence match rate: 1.0 (8/8)
- Unsupported prediction rate: 0.0 (0/8)
- Incorrect field-assignment rate: 0.0 (0/8)
- OCR/VLM disagreement rate: 0.0 (0/8)

## Selective automation

- Accepted fields: 4 (precision 1.0, error rate 0.0)
- Field coverage of produced values: 0.5
- Field coverage of GT-present fields: 0.5714285714285714
- Document decisions: {'auto_approve': 2, 'human_review': 22, 'retry_with_stronger_model': 0, 'failed': 0}
- Human-review rate: 0.9166666666666666
- Auto-approved document error rate: 0.0 (0/2)

## Performance

- Model load: None s
- Total latency mean/median/P95: 1105.62 / 694.76 / 3074.09 ms
- Peak process RSS: 162.8 MB
- Peak accelerator memory: None MB

## Notes

- This is a real dataset split, not a production benchmark.
- Evidence match uses only checked fields; image-only VLM values are unchecked, not verified.
- Risk-coverage ordering is heuristic, not a calibrated probability.
- The official CORD test split was not downloaded or accessed.
