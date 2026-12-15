# Development-set evaluation (SYNTHETIC)

- Extractor: `vlm_ocr_assisted` v0.1.0
- Documents: 5 (invented receipts, not a benchmark)
- Document exact match: 0/5
- Field accuracy (compared fields only): 0.345
- Schema-valid documents: 2/5
- Hallucination rate (unprinted slots): 0.273 (3/11)
- Missing-field rate (printed fields): 0.414 (12/29)
- Latency mean/max ms: 119003.6 / 234952.2
- Memory: peak RSS 5658.2 MB, accelerator 2659.5 MB (xpu)

| Field | Compared | Correct | Accuracy | False positive | Invalid | Missing | Needs review |
|---|---|---|---|---|---|---|---|
| supplier_name | 5 | 3 | 0.6 | 0 | 0 | 0 | 2 |
| supplier_address | 4 | 1 | 0.25 | 0 | 0 | 1 | 3 |
| invoice_or_receipt_number | 3 | 1 | 0.333 | 1 | 0 | 1 | 3 |
| document_date | 5 | 2 | 0.4 | 0 | 2 | 1 | 0 |
| currency | 1 | 1 | 1.0 | 0 | 3 | 1 | 0 |
| subtotal | 3 | 1 | 0.333 | 1 | 2 | 1 | 1 |
| tax | 3 | 0 | 0.0 | 1 | 2 | 2 | 1 |
| total | 5 | 1 | 0.2 | 0 | 2 | 2 | 0 |

## Evidence-gated routing (no reliability model)

- Policy: `{"approval_fields": null, "blocking_warning_codes": [], "field_thresholds": {"default": 0.5}, "honor_validation_gates": true, "max_retries": 1, "require_evidence": true, "required_fields": ["total"], "retry_floor": null, "retry_on_validation_error": false}`
- Documents: {"auto_approve": 1, "failed": 0, "human_review": 4, "retry_with_stronger_model": 0}
- Accepted fields: 10 (correct 10, wrong 0, unprinted 0)
- Accepted-field precision: 1.0
