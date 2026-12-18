# Real-split evaluation

- Dataset: `cord` 2.0.0
- Split: `eval` (30 documents)
- Extractor: `vlm_ocr_assisted` v0.1.0
- Device: `xpu`

## Extraction

- Exact-document accuracy: 0/30
- Micro field accuracy: 0.6888888888888889
- Macro field accuracy: 0.688888888888889
- Missing-field rate: 0.9482758620689655 (55/58)
- Hallucination rate: 0.0 (0/122)
- Schema-valid documents: 28/30

| Field | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| subtotal | 30 | 0.5666666666666667 | 0.0 | 0.0 | None |
| tax | 30 | 0.6666666666666666 | 1.0 | 0.09090909090909091 | 0.16666666666666669 |
| service_charge | 30 | 0.9333333333333333 | None | 0.0 | None |
| discount_total | 30 | 0.9333333333333333 | None | 0.0 | None |
| other_adjustments | 30 | 1.0 | None | None | None |
| total | 30 | 0.03333333333333333 | 1.0 | 0.03333333333333333 | 0.06451612903225806 |

## Evidence

- Evidence checked: 3/3 produced fields
- Evidence match rate: 0.0 (0/3)
- Unsupported prediction rate: 1.0 (3/3)
- Incorrect field-assignment rate: 0.0 (0/3)
- OCR/VLM disagreement rate: 0.0 (0/3)

## Selective automation

- Accepted fields: 0 (precision None, error rate None)
- Field coverage of produced values: 0.0
- Field coverage of GT-present fields: 0.0
- Document decisions: {'auto_approve': 0, 'human_review': 28, 'retry_with_stronger_model': 0, 'failed': 2}
- Human-review rate: 0.9333333333333333
- Auto-approved document error rate: None (0/0)

## Performance

- Model load: 31.19 s
- Total latency mean/median/P95: 16180.28 / 16342.45 / 24892.68 ms
- Peak process RSS: 8253.4 MB
- Peak accelerator memory: 2968.8 MB

## Notes

- This is a real dataset split, not a production benchmark.
- Evidence match uses only checked fields; image-only VLM values are unchecked, not verified.
- Risk-coverage ordering is heuristic, not a calibrated probability.
- The official CORD test split was not downloaded or accessed.
