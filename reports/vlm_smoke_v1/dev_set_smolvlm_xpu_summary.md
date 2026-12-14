# Development-set evaluation (SYNTHETIC)

- Extractor: `vlm_json` v0.1.0
- Documents: 5 (invented receipts, not a benchmark)
- Document exact match: 0/5
- Field accuracy (compared fields only): 0.862
- Latency mean/max ms: 34988.2 / 117658.8

| Field | Compared | Correct | Accuracy | False positive | Invalid | Missing |
|---|---|---|---|---|---|---|
| supplier_name | 5 | 5 | 1.0 | 0 | 0 | 0 |
| supplier_address | 4 | 4 | 1.0 | 1 | 0 | 0 |
| invoice_or_receipt_number | 3 | 3 | 1.0 | 2 | 0 | 0 |
| document_date | 5 | 4 | 0.8 | 0 | 0 | 0 |
| currency | 1 | 0 | 0.0 | 3 | 1 | 0 |
| subtotal | 3 | 3 | 1.0 | 2 | 0 | 0 |
| tax | 3 | 2 | 0.667 | 2 | 1 | 0 |
| total | 5 | 4 | 0.8 | 0 | 1 | 0 |
