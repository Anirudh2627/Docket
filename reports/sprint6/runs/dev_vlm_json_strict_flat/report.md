# Real-split evaluation

- Dataset: `cord` 2.0.0
- Split: `dev` (24 documents)
- Extractor: `vlm_json` v0.1.0
- Device: `xpu`

## Extraction

- Exact-document accuracy: 0/24
- Micro field accuracy: 0.6408450704225352
- Macro field accuracy: 0.6385869565217391
- Missing-field rate: 0.9423076923076923 (49/52)
- Hallucination rate: 0.011111111111111112 (1/90)
- Schema-valid documents: 1/24

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 23 | 0.34782608695652173 | 0.0 | 0.0 | None |
| tax | 23 | 0.6086956521739131 | 1.0 | 0.1 | 0.18181818181818182 |
| service_charge | 24 | 0.9166666666666666 | None | 0.0 | None |
| discount_total | 24 | 1.0 | None | None | None |
| other_adjustments | 24 | 0.9166666666666666 | None | 0.0 | None |
| total | 24 | 0.041666666666666664 | 0.5 | 0.041666666666666664 | 0.07692307692307693 |

## Evidence

- Evidence checked: 0/4 produced fields
- Evidence match rate: None (0/0)
- Unsupported prediction rate: 0.0 (0/4)
- Incorrect field-assignment rate: 0.0 (0/4)
- OCR/VLM disagreement rate: 0.0 (0/4)

## Selective automation

- Accepted fields: 0 (precision None, error rate None)
- Field coverage of produced values: 0.0
- Field coverage of GT-present fields: 0.0
- Document decisions: {'auto_approve': 0, 'human_review': 14, 'retry_with_stronger_model': 0, 'failed': 10}
- Human-review rate: 0.5833333333333334
- Auto-approved document error rate: None (0/0)

## Performance

- Model load: 24.3 s
- Total latency mean/median/P95: 11796.71 / 15713.03 / 28363.0 ms
- Peak process RSS: 8598.3 MB
- Peak accelerator memory: 2966.7 MB

## Notes

- This is a real dataset split, not a production benchmark.
- Evidence match uses only checked fields; image-only VLM values are unchecked, not verified.
- Risk-coverage ordering is heuristic, not a calibrated probability.
- The official CORD test split was not downloaded or accessed.
