# CORD evaluation (Sprint 7)

- Backend: `ocr_preprocess` (rule_based v0.1.0)
- Dataset: `cord` 2.0.0
- Split: `dev` — denominator 24 documents
- Device: `cpu`
- Git commit: `bc556041b22045baa5108ec49228cd18bd34d2a2` (dirty=False)

## Extraction

- Exact-document accuracy: 0.2083 (5/24)
- GT-present field accuracy: 0.1731 (52 GT-present fields)
- GT-present field recall: 0.1731
- Field precision (micro): 0.6000 (15 produced fields)
- All-slot accuracy: 0.6901 (denominator 142; includes correct-absent — see note)
- Missing fields: 38
- False positives: 1 (rate of GT-absent: 0.0111)
- Incorrect fields: 5
- Schema-valid documents: 23/24

All-slot accuracy note: All-slot accuracy includes GT-absent slots scored as correct_absent. A system that produces nothing can look high on this number; use gt_present_accuracy and recall as the primary extraction metrics.

| Field | n scored | GT-present | Accuracy (all slots) | GT-present accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| subtotal | 23 | 14 | 0.5217 | 0.2143 | 0.5000 | 0.2143 | 0.3000 |
| tax | 23 | 10 | 0.5652 | 0.0000 | n/a | 0.0000 | n/a |
| total | 24 | 24 | 0.2500 | 0.2500 | 0.8571 | 0.2500 | 0.3871 |
| service_charge | 24 | 2 | 0.9167 | 0.0000 | 0.0000 | 0.0000 | n/a |
| discount_total | 24 | 0 | 0.9583 | n/a | 0.0000 | n/a | n/a |
| other_adjustments | 24 | 2 | 0.9167 | 0.0000 | n/a | 0.0000 | n/a |

## Evidence

- Produced fields: 16
- Evidence-supported candidates: 16
- Unsupported candidates: 0
- Evidence match rate: 1.0000 (denominator 16)
- Unresolved candidates: 0 (denominator 16)
- OCR/VLM disagreements: 0 (rate 0.0000)

## Selective automation

- Accepted fields: 4
- Accepted-field precision: 1.0000 (denominator 4)
- Accepted-field error rate: 0.0000
- GT-present coverage: 0.0769 (denominator 52)
- Human-review rate: 0.9167 (denominator 24)
- Document decisions: {'auto_approve': 2, 'human_review': 22, 'retry_with_stronger_model': 0, 'failed': 0}
- Auto-approved documents: 2
- Auto-approved documents with error: 0
- Auto-approved document error rate: 0.0000 (denominator 2)

## Performance

- Model load: n/a s
- Total latency mean/median/P95: 4567.8900 / 3105.7300 / 14129.2200 ms (n=24)
- Peak process RSS: 588.4000 MB
- Peak accelerator memory: n/a MB
- Wall time: 109.7300 s

## Notes

- Development boundary: only the 24-document dev subset is used during development.
- Evidence match uses checked fields only; image-only VLM values are unchecked.
- Heuristic risk ordering is not a calibrated correctness probability.
- The 30-document held-out subset and the sealed CORD test split were not accessed.
