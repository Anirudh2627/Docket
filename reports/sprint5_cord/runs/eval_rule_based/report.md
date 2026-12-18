# Real-split evaluation

- Dataset: `cord` 2.0.0
- Split: `eval` (30 documents)
- Extractor: `rule_based` v0.1.0
- Device: `cpu`

## Extraction

- Exact-document accuracy: 1/30
- Micro field accuracy: 0.7
- Macro field accuracy: 0.7000000000000001
- Missing-field rate: 0.896551724137931 (52/58)
- Hallucination rate: 0.0 (0/122)
- Schema-valid documents: 30/30

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 30 | 0.6 | 1.0 | 0.07692307692307693 | 0.14285714285714288 |
| tax | 30 | 0.6666666666666666 | 1.0 | 0.09090909090909091 | 0.16666666666666669 |
| service_charge | 30 | 0.9333333333333333 | None | 0.0 | None |
| discount_total | 30 | 0.9333333333333333 | None | 0.0 | None |
| other_adjustments | 30 | 1.0 | None | None | None |
| total | 30 | 0.06666666666666667 | 0.5 | 0.06666666666666667 | 0.11764705882352941 |

## Evidence

- Evidence checked: 6/6 produced fields
- Evidence match rate: 1.0 (6/6)
- Unsupported prediction rate: 0.0 (0/6)
- Incorrect field-assignment rate: 0.0 (0/6)
- OCR/VLM disagreement rate: 0.0 (0/6)

## Selective automation

- Accepted fields: 6 (precision 0.6666666666666666, error rate 0.3333333333333333)
- Field coverage of produced values: 1.0
- Field coverage of GT-present fields: 1.0
- Document decisions: {'auto_approve': 4, 'human_review': 26, 'retry_with_stronger_model': 0, 'failed': 0}
- Human-review rate: 0.8666666666666667
- Auto-approved document error rate: 0.75 (3/4)

## Performance

- Model load: None s
- Total latency mean/median/P95: 1077.96 / 834.47 / 2872.81 ms
- Peak process RSS: 172.7 MB
- Peak accelerator memory: None MB

## Notes

- This is a real dataset split, not a production benchmark.
- Evidence match uses only checked fields; image-only VLM values are unchecked, not verified.
- Risk-coverage ordering is heuristic, not a calibrated probability.
- The official CORD test split was not downloaded or accessed.
