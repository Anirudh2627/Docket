# Development-set evaluation (SYNTHETIC)

- Extractor: `vlm_ocr_assisted` v0.1.0
- Documents: 5 (invented receipts, not a benchmark)
- Document exact match: 1/5
- Field accuracy (compared fields only): 0.862
- Schema-valid documents: 5/5
- Hallucination rate (unprinted slots): 0.818 (9/11)
- Missing-field rate (printed fields): 0.103 (3/29)
- Latency mean/max ms: 22888.8 / 34969.1
- Memory: peak RSS 7284.2 MB, accelerator 2658.8 MB (xpu)

| Field | Compared | Correct | Accuracy | False positive | Invalid | Missing | Needs review |
|---|---|---|---|---|---|---|---|
| supplier_name | 5 | 5 | 1.0 | 0 | 0 | 0 | 0 |
| supplier_address | 4 | 4 | 1.0 | 1 | 0 | 0 | 1 |
| invoice_or_receipt_number | 3 | 3 | 1.0 | 2 | 0 | 0 | 2 |
| document_date | 5 | 4 | 0.8 | 0 | 0 | 0 | 1 |
| currency | 1 | 0 | 0.0 | 2 | 0 | 3 | 2 |
| subtotal | 3 | 3 | 1.0 | 2 | 0 | 0 | 2 |
| tax | 3 | 2 | 0.667 | 2 | 1 | 0 | 2 |
| total | 5 | 4 | 0.8 | 0 | 1 | 0 | 0 |

## Evidence-gated routing (no reliability model)

- Policy: `{"approval_fields": null, "blocking_warning_codes": [], "field_thresholds": {"default": 0.5}, "honor_validation_gates": true, "max_retries": 1, "require_evidence": true, "required_fields": ["total"], "retry_floor": null, "retry_on_validation_error": false}`
- Documents: {"auto_approve": 2, "failed": 0, "human_review": 3, "retry_with_stronger_model": 0}
- Accepted fields: 25 (correct 25, wrong 0, unprinted 0)
- Accepted-field precision: 1.0
