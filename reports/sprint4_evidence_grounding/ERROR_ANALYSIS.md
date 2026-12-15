# Field-level error analysis (SYNTHETIC development set)

Exploratory analysis of the five invented receipts in
`examples/dev_set/cases.json`. OCR = `rule_based` baseline; VLM =
pretrained SmolVLM-500M image-only run (`reports/vlm_smoke_v1/`).
This is not a benchmark and does not represent real receipts.

## Field summary

| Field | Fields | OCR correct | VLM correct | VLM wrong | Hallucinated | Copied | GT present | OCR saw GT text |
|---|---|---|---|---|---|---|---|---|
| supplier_name | 5 | 5 | 5 | 0 | 0 | 1 | 5 | 5 |
| supplier_address | 5 | 5 | 4 | 1 | 1 | 1 | 4 | 4 |
| invoice_or_receipt_number | 5 | 5 | 3 | 2 | 2 | 2 | 3 | 3 |
| document_date | 5 | 5 | 4 | 1 | 1 | 0 | 5 | 5 |
| currency | 5 | 3 | 1 | 4 | 4 | 0 | 1 | 1 |
| subtotal | 5 | 5 | 3 | 2 | 2 | 2 | 3 | 3 |
| tax | 5 | 5 | 2 | 3 | 2 | 2 | 3 | 3 |
| total | 5 | 5 | 4 | 1 | 0 | 2 | 5 | 5 |

## Per-document field table

### dev_clean_market

| Field | GT | OCR | VLM | OCR correct | VLM correct | Hallucinated | Copied from / present in doc |
|---|---|---|---|---|---|---|---|
| supplier_name | SYNTHETIC TEST MART SDN BHD | SYNTHETIC TEST MART SDN BHD | SYNTHETIC TEST MART SDN BHD | True | True | False | - |
| supplier_address | NO.1, JALAN UJIAN 1 | NO.1, JALAN UJIAN 1 | NO.1, JALAN UJIAN 1 | True | True | False | - |
| invoice_or_receipt_number | ST-2026-000123 | ST-2026-000123 | ST-2026-000123 | True | True | False | - |
| document_date | 2026-03-15 | 2026-03-15 | 2026-03-15 | True | True | False | - |
| currency | None | MYR | None | False | True | False | - |
| subtotal | 37.70 | 37.70 | 37.70 | True | True | False | - |
| tax | 2.26 | 2.26 | None | True | False | False | - |
| total | 39.96 | 39.96 | None | True | False | False | - |

### dev_total_only

| Field | GT | OCR | VLM | OCR correct | VLM correct | Hallucinated | Copied from / present in doc |
|---|---|---|---|---|---|---|---|
| supplier_name | KEDAI KOPI SENTOSA | KEDAI KOPI SENTOSA | KEDAI KOPI SENTOSA | True | True | False | same_as_vlm_field:supplier_address |
| supplier_address | None | None | KEDAI KOPI SENTOSA | True | False | True | field:supplier_name; same_as_vlm_field:supplier_name |
| invoice_or_receipt_number | None | None | 2026 | True | False | True | line_of_field:document_date |
| document_date | 2026-01-02 | 2026-01-02 | 2026-02-01 | True | False | True | - |
| currency | None | MYR | MYR | False | False | True | - |
| subtotal | None | None | 12.50 | True | False | True | line_of_field:total; field:total; same_as_vlm_field:tax; same_as_vlm_field:total |
| tax | None | None | 12.50 | True | False | True | line_of_field:total; field:total; same_as_vlm_field:subtotal; same_as_vlm_field:total |
| total | 12.50 | 12.50 | 12.50 | True | True | False | same_as_vlm_field:subtotal; same_as_vlm_field:tax |

### dev_invoice_form

| Field | GT | OCR | VLM | OCR correct | VLM correct | Hallucinated | Copied from / present in doc |
|---|---|---|---|---|---|---|---|
| supplier_name | SENTOSA SUPPLIES PTE LTD | SENTOSA SUPPLIES PTE LTD | SENTOSA SUPPLIES PTE LTD | True | True | False | - |
| supplier_address | 88 UJIAN ROAD, SINGAPORE | 88 UJIAN ROAD, SINGAPORE | 88 UJIAN ROAD, SINGAPORE | True | True | False | - |
| invoice_or_receipt_number | INV-2026-0042 | INV-2026-0042 | INV-2026-0042 | True | True | False | - |
| document_date | 2026-01-31 | 2026-01-31 | 2026-01-31 | True | True | False | - |
| currency | USD | USD | MYR | True | False | True | - |
| subtotal | 1000.00 | 1000.00 | 1000.00 | True | True | False | - |
| tax | 50.00 | 50.00 | 50.00 | True | True | False | - |
| total | 1050.00 | 1050.00 | 1050.00 | True | True | False | - |

### dev_missing_number

| Field | GT | OCR | VLM | OCR correct | VLM correct | Hallucinated | Copied from / present in doc |
|---|---|---|---|---|---|---|---|
| supplier_name | HARDWARE SHOP UJIAN | HARDWARE SHOP UJIAN | HARDWARE SHOP UJIAN | True | True | False | - |
| supplier_address | 12 JALAN KEDAI | 12 JALAN KEDAI | 12 JALAN KEDAI | True | True | False | - |
| invoice_or_receipt_number | None | None | 28/02/2026 | True | False | True | line_of_field:document_date |
| document_date | 2026-02-28 | 2026-02-28 | 2026-02-28 | True | True | False | - |
| currency | None | None | MYR | True | False | True | - |
| subtotal | None | None | 4.80 | True | False | True | line_of_field:total; field:total; same_as_vlm_field:tax; same_as_vlm_field:total |
| tax | None | None | 4.80 | True | False | True | line_of_field:total; field:total; same_as_vlm_field:subtotal; same_as_vlm_field:total |
| total | 4.80 | 4.80 | 4.80 | True | True | False | same_as_vlm_field:subtotal; same_as_vlm_field:tax |

### dev_thousands

| Field | GT | OCR | VLM | OCR correct | VLM correct | Hallucinated | Copied from / present in doc |
|---|---|---|---|---|---|---|---|
| supplier_name | BULK TRADING BHD | BULK TRADING BHD | BULK TRADING BHD | True | True | False | - |
| supplier_address | LOT 9, JALAN GUDANG | LOT 9, JALAN GUDANG | LOT 9, JALAN GUDANG | True | True | False | - |
| invoice_or_receipt_number | BT-2026-777 | BT-2026-777 | BT-2026-777 | True | True | False | - |
| document_date | 2026-12-10 | 2026-12-10 | 2026-12-10 | True | True | False | - |
| currency | None | None | MYR | True | False | True | - |
| subtotal | 1200.00 | 1200.00 | 1200.00 | True | True | False | - |
| tax | 34.50 | 34.50 | 34.50 | True | True | False | - |
| total | 1234.50 | 1234.50 | 1234.50 | True | True | False | - |

## Failure patterns (most common first)

- `currency:vlm_wrong`: 4 field(s) in dev_invoice_form, dev_missing_number, dev_thousands, dev_total_only
- `currency:unprinted_field_filled`: 3 field(s) in dev_missing_number, dev_thousands, dev_total_only
- `currency:ocr_false_positive_on_unprinted`: 2 field(s) in dev_clean_market, dev_total_only
- `invoice_or_receipt_number:unprinted_field_filled`: 2 field(s) in dev_missing_number, dev_total_only
- `invoice_or_receipt_number:copied_from_other_field`: 2 field(s) in dev_missing_number, dev_total_only
- `invoice_or_receipt_number:vlm_wrong`: 2 field(s) in dev_missing_number, dev_total_only
- `subtotal:unprinted_field_filled`: 2 field(s) in dev_missing_number, dev_total_only
- `subtotal:same_value_repeated_across_fields`: 2 field(s) in dev_missing_number, dev_total_only
- `subtotal:copied_from_other_field`: 2 field(s) in dev_missing_number, dev_total_only
- `subtotal:vlm_wrong`: 2 field(s) in dev_missing_number, dev_total_only
- `tax:unprinted_field_filled`: 2 field(s) in dev_missing_number, dev_total_only
- `tax:same_value_repeated_across_fields`: 2 field(s) in dev_missing_number, dev_total_only
- `tax:copied_from_other_field`: 2 field(s) in dev_missing_number, dev_total_only
- `tax:vlm_wrong`: 2 field(s) in dev_missing_number, dev_total_only
- `currency:invalid_value`: 1 field(s) in dev_clean_market
- `tax:invalid_value`: 1 field(s) in dev_clean_market
- `total:invalid_value`: 1 field(s) in dev_clean_market
- `supplier_address:unprinted_field_filled`: 1 field(s) in dev_total_only
- `supplier_address:same_value_repeated_across_fields`: 1 field(s) in dev_total_only
- `supplier_address:copied_from_other_field`: 1 field(s) in dev_total_only
- `supplier_address:vlm_wrong`: 1 field(s) in dev_total_only
- `document_date:value_not_in_document`: 1 field(s) in dev_total_only
- `document_date:vlm_wrong`: 1 field(s) in dev_total_only
- `currency:value_not_in_document`: 1 field(s) in dev_invoice_form
