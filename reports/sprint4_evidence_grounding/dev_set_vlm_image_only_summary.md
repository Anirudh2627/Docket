# Development-set evaluation (SYNTHETIC)

- Extractor: `vlm_json` v0.1.0
- Documents: 5 (invented receipts, not a benchmark)
- Document exact match: 0/5
- Field accuracy (compared fields only): 0.862
- Schema-valid documents: 4/5
- Hallucination rate (unprinted slots): 0.909 (10/11)
- Missing-field rate (printed fields): 0.069 (2/29)
- Latency mean/max ms: 20758.9 / 33669.3
- Memory: peak RSS 4738.4 MB, accelerator 2657.7 MB (xpu)

| Field | Compared | Correct | Accuracy | False positive | Invalid | Missing | Needs review |
|---|---|---|---|---|---|---|---|
| supplier_name | 5 | 5 | 1.0 | 0 | 0 | 0 | 0 |
| supplier_address | 4 | 4 | 1.0 | 1 | 0 | 0 | 0 |
| invoice_or_receipt_number | 3 | 3 | 1.0 | 2 | 0 | 0 | 0 |
| document_date | 5 | 4 | 0.8 | 0 | 0 | 0 | 0 |
| currency | 1 | 0 | 0.0 | 3 | 1 | 0 | 0 |
| subtotal | 3 | 3 | 1.0 | 2 | 0 | 0 | 0 |
| tax | 3 | 2 | 0.667 | 2 | 1 | 0 | 0 |
| total | 5 | 4 | 0.8 | 0 | 1 | 0 | 0 |

## Evidence-gated routing (no reliability model)

- Policy: `{"approval_fields": null, "blocking_warning_codes": [], "field_thresholds": {"default": 0.5}, "honor_validation_gates": true, "max_retries": 1, "require_evidence": true, "required_fields": ["total"], "retry_floor": null, "retry_on_validation_error": false}`
- Documents: {"auto_approve": 0, "failed": 0, "human_review": 5, "retry_with_stronger_model": 0}
- Accepted fields: 0 (correct 0, wrong 0, unprinted 0)
- Accepted-field precision: None
