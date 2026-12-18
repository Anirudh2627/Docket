# Real-split evaluation

- Dataset: `cord` 2.0.0
- Split: `dev` (24 documents)
- Extractor: `vlm_ocr_assisted` v0.1.0
- Device: `xpu`

## Extraction

- Exact-document accuracy: 0/24
- Micro field accuracy: 0.6338028169014085
- Macro field accuracy: 0.6316425120772947
- Missing-field rate: 1.0 (52/52)
- Hallucination rate: 0.0 (0/90)
- Schema-valid documents: 19/24

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 23 | 0.391304347826087 | None | 0.0 | None |
| tax | 23 | 0.5652173913043478 | None | 0.0 | None |
| service_charge | 24 | 0.9166666666666666 | None | 0.0 | None |
| discount_total | 24 | 1.0 | None | None | None |
| other_adjustments | 24 | 0.9166666666666666 | None | 0.0 | None |
| total | 24 | 0.0 | None | 0.0 | None |

## Evidence

- Evidence checked: 0/0 produced fields
- Evidence match rate: None (0/0)
- Unsupported prediction rate: None (0/0)
- Incorrect field-assignment rate: None (0/0)
- OCR/VLM disagreement rate: None (0/0)

## Selective automation

- Accepted fields: 0 (precision None, error rate None)
- Field coverage of produced values: None
- Field coverage of GT-present fields: None
- Document decisions: {'auto_approve': 0, 'human_review': 19, 'retry_with_stronger_model': 0, 'failed': 5}
- Human-review rate: 0.7916666666666666
- Auto-approved document error rate: None (0/0)

## Performance

- Model load: 26.48 s
- Total latency mean/median/P95: 20268.27 / 21973.9 / 35543.5 ms
- Peak process RSS: 8119.4 MB
- Peak accelerator memory: 2968.7 MB

## Notes

- This is a real dataset split, not a production benchmark.
- Evidence match uses only checked fields; image-only VLM values are unchecked, not verified.
- Risk-coverage ordering is heuristic, not a calibrated probability.
- The official CORD test split was not downloaded or accessed.
