# Development-set evaluation (SYNTHETIC)

- Extractor: `rule_based` v0.1.0
- Documents: 5 (invented receipts, not a benchmark)
- Document exact match: 3/5
- Field accuracy (compared fields only): 1.0
- Schema-valid documents: 5/5
- Hallucination rate (unprinted slots): 0.182 (2/11)
- Missing-field rate (printed fields): 0.0 (0/29)
- Latency mean/max ms: 313.0 / 773.9
- Memory: peak RSS 93.1 MB, accelerator None MB (cpu)

| Field | Compared | Correct | Accuracy | False positive | Invalid | Missing | Needs review |
|---|---|---|---|---|---|---|---|
| supplier_name | 5 | 5 | 1.0 | 0 | 0 | 0 | 0 |
| supplier_address | 4 | 4 | 1.0 | 0 | 0 | 1 | 0 |
| invoice_or_receipt_number | 3 | 3 | 1.0 | 0 | 0 | 2 | 0 |
| document_date | 5 | 5 | 1.0 | 0 | 0 | 0 | 0 |
| currency | 1 | 1 | 1.0 | 2 | 0 | 2 | 0 |
| subtotal | 3 | 3 | 1.0 | 0 | 0 | 2 | 0 |
| tax | 3 | 3 | 1.0 | 0 | 0 | 2 | 0 |
| total | 5 | 5 | 1.0 | 0 | 0 | 0 | 0 |

## Evidence-gated routing (no reliability model)

- Policy: `{"approval_fields": null, "blocking_warning_codes": [], "field_thresholds": {"default": 0.5}, "honor_validation_gates": true, "max_retries": 1, "require_evidence": true, "required_fields": ["total"], "retry_floor": null, "retry_on_validation_error": false}`
- Documents: {"auto_approve": 5, "failed": 0, "human_review": 0, "retry_with_stronger_model": 0}
- Accepted fields: 31 (correct 29, wrong 2, unprinted 2)
- Accepted-field precision: 0.935
