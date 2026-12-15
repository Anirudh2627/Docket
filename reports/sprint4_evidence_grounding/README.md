# Sprint 4 — evidence-grounded extraction results (SYNTHETIC, exploratory)

Measured on 2026-12-15 on the Lenovo Yoga Slim 7 (Intel Arc 130V, PyTorch XPU).
Model: `HuggingFaceTB/SmolVLM-500M-Instruct`, revision
`753c1752602b5e739af7a7fa6947a635051897a3`, float32, greedy decoding,
`max_new_tokens=256`, offline from the existing model cache.

**Warning:** the five documents in `examples/dev_set/cases.json` are invented
receipts. This is an exploratory development evaluation, not a benchmark, and
it does not show real-world performance. Prompt revisions and guards were
changed after looking at these same five documents. The sealed SROIE test split
was not touched. Existing baseline artifacts in `reports/vlm_smoke_v1/` are
unchanged.

## 1. Three approaches on the same five documents

| Approach | Extractor | Doc exact | Field accuracy | Schema valid | Hallucination rate (unprinted slots) | Missing-field rate (printed fields) | Latency mean / max |
|---|---|---|---|---|---|---|---|
| A. OCR-only | `rule_based` (CPU tesseract) | 3/5 | 1.000 | 5/5 | 0.182 (2/11) | 0.000 (0/29) | 0.31 s / 0.77 s |
| B. Image-only VLM | `vlm_json` (XPU fp32) | 0/5 | 0.862 | 4/5 | 0.909 (10/11) | 0.069 (2/29) | 20.8 s / 33.7 s |
| C. OCR-assisted VLM | `vlm_ocr_assisted` (XPU fp32) | 1/5 | 0.862 | 5/5 | 0.818 (9/11) | 0.103 (3/29) | 22.9 s / 35.0 s |

Definitions used in the artifacts:
- **Hallucination rate** = predicted non-null values for ground-truth-null fields
  divided by all ground-truth-null field slots (11 slots across the 5 docs).
  It counts all predicted candidate values, including `needs_review` candidates.
- **Missing-field rate** = printed (ground-truth non-null) fields predicted null
  divided by all printed field slots (29 slots).
- **Schema validity** = completed pipeline and no `schema_validation` issue.
- Field accuracy counts only ground-truth-present fields.

### Per-field accuracy / false positives

| Field | A acc (fp) | B acc (fp) | C acc (fp) |
|---|---|---|---|
| supplier_name | 1.0 (0) | 1.0 (0) | 1.0 (0) |
| supplier_address | 1.0 (0) | 1.0 (1) | 1.0 (1) |
| invoice_or_receipt_number | 1.0 (0) | 1.0 (2) | 1.0 (2) |
| document_date | 1.0 (0) | 0.8 (0) | 0.8 (0) |
| currency | 1.0 (2) | 0.0 (3) | 0.0 (2) |
| subtotal | 1.0 (0) | 1.0 (2) | 1.0 (2) |
| tax | 1.0 (0) | 0.667 (2) | 0.667 (2) |
| total | 1.0 (0) | 0.8 (0) | 0.8 (0) |

The 100M-lineage 500M model's reading quality did not improve on this tiny set:
approach C still makes reading mistakes (clean market `tax`/`total` returned as
whole lines -> `extracted_invalid`; total-only/it date misread). What changed is
that unsupported values are now marked uncertain and blocked from auto-approval.
All 9 unprinted-field predictions and the one wrong date in approach C carry
status `needs_review` with issue codes; none was accepted automatically.

Grounding counts in approach C (from `dev_set_vlm_ocr_assisted.json`):
- 25 fields grounded (`evidence_found=True`) and validated/emitted.
- 10 fields marked `needs_review`: 9 unprinted false positives + 1 wrong date.
  Of these, 4 had no supporting OCR text (`evidence_not_found`: 2 currency,
  1 invoice number, 1 date) and 6 existed in OCR but failed a field-assignment
  guard (`field_assignment_mismatch`: 1 supplier_address duplicated the
  merchant line, 1 date token as receipt number, 2 subtotal + 2 tax copied
  from the TOTAL line).
- Measured routing counts are in section 3.

## 2. Selective routing with evidence (no reliability model)

Policy used for all three approaches: threshold 0.5 (scores absent => only
`validated` fields pass), required field `total`, `require_evidence=true`.
`needs_review` fields always route to review. The existing reliability model is
trained on `rule_based` SROIE features and is not calibrated for VLM output, so
it was not applied; `mean_token_logprob` is not used as a correctness score.

| Approach | Auto-approved docs | Human review docs | Accepted fields | Accepted correct | Accepted wrong / unprinted | Accepted precision |
|---|---|---|---|---|---|---|
| A. OCR-only | 5 | 0 | 31 | 29 | 2 / 2 | 0.935 |
| B. Image-only VLM | 0 | 5 | 0 | 0 | 0 / 0 | n/a (nothing accepted) |
| C. OCR-assisted VLM | 2 | 3 | 25 | 25 | 0 / 0 | 1.000 |

Notes:
- Approach B has `evidence_found=null` for every field (image-only has no OCR
  to check), so under `require_evidence=true` nothing can be auto-accepted.
- One of the two auto-approved C documents (`dev_invoice_form`) is still not an
  exact match: its optional `currency` field is missing. Auto-approval means
  every produced gating field is validated and grounded; it does not prove a
  document is complete.
- Approach A's two accepted wrong fields are the `MYR` currency on two receipts
  whose ground truth is null (the printed `RM` token is present, so OCR derives
  MYR). This is an annotation-convention difference; it is reported, not hidden.

## 3. Field-level error analysis (Task 1)

`ERROR_ANALYSIS.md` / `error_analysis.json` compare ground truth, OCR baseline
and the original image-only VLM run per field. Key patterns:
- Unprinted fields filled by the VLM: `currency` on 3 receipts without a printed
  code, `subtotal`/`tax` copied from the `TOTAL` line on 2 receipts,
  `supplier_address` copied from the supplier line on 1 receipt,
  `invoice_or_receipt_number` filled with a date fragment (`2026`) or a full
  date (`28/02/2026`) on 2 receipts.
- Dates: 1 wrong date; 4 dates copied from the printed date line correctly in
  the original run, plus 1 field that returned the whole line instead of the
  date (`extracted_invalid`).
- OCR baseline saw the correct ground-truth text on all printed text/date/money
  fields (29/29) and made 2 currency false positives on `RM` symbols.
- OCR-only failures were entirely the currency-false-positive convention; the
  OCR extractor read every printed field correctly on this crisp synthetic
  layout.

## 4. Revisions made while developing on this dev set (honest record)

- Prompt `docket-vlm-ocr-assisted-prompt/1.0` asked for `{value, evidence}`
  objects with line ids. SmolVLM-500M echoed `L0`, `L1` as values; that run
  (0/5 exact, field accuracy 0.345, missing 0.414, 2/5 schema-valid) is kept in
  `v10_nested_schema/`.
- Version `1.1` uses the flat schema and backend-side OCR evidence matching.
  One run before adding the supplier-address hint guard is kept in
  `v11_before_address_guard/` (accepted fields 26, 1 wrong/unprinted).
- The address guard was added after that run. The final artifact is
  `dev_set_vlm_ocr_assisted.json`.
- Because of these revisions, the final score is **development-set exploratory**
  and is not an unbiased generalization estimate.

## 5. Latency and memory

Single runs, process-wide peaks on the same laptop (XPU, fp32):

| Approach | Latency mean / max | Peak process RSS | Peak accelerator allocation |
|---|---|---|---|
| A. OCR-only | 0.31 s / 0.77 s | 93 MB | n/a (CPU) |
| B. Image-only VLM | 20.8 s / 33.7 s | 4,738 MB | 2,658 MB |
| C. OCR-assisted VLM | 22.9 s / 35.0 s | 7,284 MB | 2,659 MB |

Latency varies with clock/thermal state (the earlier Dec 14 image-only run on
the same model measured 35.0 s mean). Process RSS is a peak measurement from
one process per approach and includes the model and Python runtime.

## 6. Artifacts

- `error_analysis.json`, `ERROR_ANALYSIS.md` — Task 1 field-level analysis.
- `dev_set_rule_based.json`, `dev_set_rule_based_summary.md` — approach A.
- `dev_set_vlm_image_only.json`, `dev_set_vlm_image_only_summary.md` — approach B.
- `dev_set_vlm_ocr_assisted.json`, `dev_set_vlm_ocr_assisted_summary.md` — approach C final.
- `v10_nested_schema/`, `v11_before_address_guard/` — earlier development runs.
- Existing baselines in `reports/vlm_smoke_v1/` are untouched.

## 7. Remaining limitations

- Five synthetic crisp receipts only; no real-dataset VLM accuracy exists.
  SROIE raw data is still not downloaded; no same-split VLM run was made.
- The 500M model still misreads and over-fills many fields; evidence grounding
  catches unsupported values but cannot correct wrong values that happen to
  appear in OCR (e.g. a misread date on a date line).
- `evidence_found=True` means the value/evidence exists in OCR text, not that
  the field assignment is correct in every case; the structural guards cover
  the known failure modes (line items, dates as numbers, total into subtotal/tax,
  currency token, address hint) but are heuristics.
- Routing decisions here use synthetic GT only for post-hoc evaluation; no
  reliability model was fitted or validated for VLM features. The existing
  reliability model is not calibrated for VLM outputs.
- Memory is single-run process peak; run-to-run variation is not measured.
