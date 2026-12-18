# Real-split evaluation

- Dataset: `cord` 2.0.0
- Split: `validation` (100 documents)
- Extractor: `rule_based` v0.1.0
- Device: `cpu`

## Extraction

- Exact-document accuracy: 6/100
- Micro field accuracy: 0.6582491582491582
- Macro field accuracy: 0.6590771662200233
- Missing-field rate: 0.8539823008849557 (193/226)
- Hallucination rate: 0.002717391304347826 (1/368)
- Schema-valid documents: 99/100

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 99 | 0.4444444444444444 | 0.9166666666666666 | 0.16666666666666666 | 0.28205128205128205 |
| tax | 98 | 0.5918367346938775 | 0.8333333333333334 | 0.1111111111111111 | 0.19607843137254902 |
| service_charge | 99 | 0.8787878787878788 | None | 0.0 | None |
| discount_total | 99 | 0.9393939393939394 | 0.0 | 0.0 | None |
| other_adjustments | 99 | 1.0 | None | None | None |
| total | 100 | 0.1 | 0.5333333333333333 | 0.08163265306122448 | 0.1415929203539823 |

## Evidence

- Evidence checked: 35/35 produced fields
- Evidence match rate: 1.0 (35/35)
- Unsupported prediction rate: 0.0 (0/35)
- Incorrect field-assignment rate: 0.0 (0/35)
- OCR/VLM disagreement rate: 0.0 (0/35)

## Selective automation

- Accepted fields: 32 (precision 0.71875, error rate 0.28125)
- Field coverage of produced values: 0.9142857142857143
- Field coverage of GT-present fields: 0.9696969696969697
- Document decisions: {'auto_approve': 14, 'human_review': 86, 'retry_with_stronger_model': 0, 'failed': 0}
- Human-review rate: 0.86
- Auto-approved document error rate: 0.6428571428571429 (9/14)

## Performance

- Model load: None s
- Total latency mean/median/P95: 868.43 / 638.37 / 2646.81 ms
- Peak process RSS: 173.3 MB
- Peak accelerator memory: None MB

## Notes

- This is a real dataset split, not a production benchmark.
- Evidence match uses only checked fields; image-only VLM values are unchecked, not verified.
- Risk-coverage ordering is heuristic, not a calibrated probability.
- The official CORD test split was not downloaded or accessed.
