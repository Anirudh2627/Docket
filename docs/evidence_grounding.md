# Evidence-grounded extraction (Sprint 4)

Goal: improve extraction correctness and stop unsupported fields from being
accepted automatically. The approach adds an OCR-assisted VLM backend
(`vlm_ocr_assisted`) and field-level evidence that downstream validation and
routing can check.

All results in this document are an **exploratory development evaluation** on
five synthetic receipts (`examples/dev_set/cases.json`, invented content). They
are not a benchmark and do not represent real-world accuracy. The sealed SROIE
test split was not touched.

## Three approaches compared

| Approach | Backend | How it works |
|---|---|---|
| A. OCR-only | `rule_based` | Tesseract OCR lines -> deterministic keyword/regex rules |
| B. Image-only VLM | `vlm_json` | Original image -> SmolVLM schema prompt -> defensive JSON parse |
| C. OCR-assisted VLM | `vlm_ocr_assisted` | OCR runs first; field-relevant OCR lines + image go to the VLM; each returned value is checked against the OCR text and field guards |

### Approach C in detail (`app/extraction/vlm/ocr_assisted.py`)

1. The pipeline's normal OCR stage produces `OcrDocument`.
2. `_select_evidence_lines` picks a small set of relevant OCR lines per field
   using the same keyword/structure rules as the baseline (top text lines for
   supplier name/address, number/date/currency/amount label lines). The whole
   OCR output is never pasted into the prompt; the cap is 24 lines.
3. The VLM receives the original page image plus the compact evidence block.
   The prompt (version `docket-vlm-ocr-assisted-prompt/1.1`) asks for one flat
   JSON object with the eight schema keys, says the document/OCR text is
   untrusted data, requires null for absent fields, and forbids copying line
   items or labels across fields.
   Prompt revision note: version `1.0` asked the model to return
   `{"value", "evidence"}` objects with line ids. The 500M model echoed line
   ids (`L0`, `L1`) as values. That one exploratory run is kept in
   `reports/sprint4_evidence_grounding/v10_nested_schema/`; version 1.1 keeps
   the flat schema and lets the backend locate evidence in OCR text itself.
4. Parsing reuses the defensive parser (`parse_field`). Both flat values and
   `{"value", "evidence"}` objects are accepted, so larger models can still
   supply evidence text.
5. `locate_evidence` checks independently whether the claimed evidence (or the
   value itself) actually appears in the OCR lines (casefold/NFKC/whitespace
   normalized). It never trusts the model's explanation.
6. `check_field_assignment` enforces structural guards:
   - line-item text cannot be `supplier_name`, `supplier_address` or
     `invoice_or_receipt_number`;
   - `invoice_or_receipt_number` needs a digit, must not be a date, and must
     come from a number-labelled line;
   - `document_date` must come from a line containing a date shape;
   - `currency` must match a printed currency token on the matched line;
   - `subtotal`/`tax`/`total` must come from a line with that field's own label
     and contain the exact amount (so `TOTAL` cannot fill `subtotal` or `tax`).
7. A deterministic `rule_based` extraction runs on the same OCR. If OCR and the
   VLM both produce a value for a field and they disagree, the field is marked
   `needs_review` with an `ocr_vlm_conflict` issue.
8. Grounded values become `EXTRACTED`; ungrounded, mismatched or conflicting
   values keep the candidate value but get status `NEEDS_REVIEW` with an issue
   code (`evidence_not_found`, `field_assignment_mismatch`, `ocr_vlm_conflict`).
   Missing fields stay `MISSING` (distinct from uncertain values).

## Sprint 6 schema-adherence probe (SmolVLM-500M)

On two development documents (`cord_train_s0_00000`, `00008`), the baseline
prompt returned CORD-style `menu` JSON and truncated at 256 tokens on 1/2
docs. A short flat-schema prompt (`prompt_style="strict_flat"`, version
`docket-vlm-strict-prompt/1.0`) stopped `menu` output on doc 00000 and produced
parseable `tax`/`total` values, but doc 00008 still returned a full `menu`
object. Plain text total-only prompts returned the printed total on both docs
("1,591,600." and "36.000.") in about 4–5 s each; a JSON total-only prompt
still emitted `menu` on doc 00000. This shows the model has a strong
CORD-format prior; prompt wording helps but does not guarantee Docket schema.
The full probe is in `reports/sprint6_vlm/schema_probe_dev.json`.

Regression tests cover CORD-style `menu` output, nested `total_price`,
truncated menu JSON, missing fields and the strict prompt selection. Invalid
or CORD-shaped JSON is never silently mapped to Docket values.

## Field-level evidence in the schema

`FieldEvidence` (in `app/common/contracts.py`) gained two optional fields:

- `source_type`: `"ocr"`, `"vlm"` or `"ocr_assisted_vlm"`
- `evidence_found`: `True` when the value was grounded in OCR text, `False`
  when a VLM value could not be found in OCR, `None` when not checked
  (image-only VLM output is never labeled verified).

Existing fields (`method`, `source_text`, `locator`, `ocr_confidence`,
`bounding_boxes`) are unchanged; old documents without the new fields still
validate and serialize.

## Routing link

- `needs_review` fields always get a `review` field decision, even with a high
  score.
- `RoutingPolicy.require_evidence` (default `true`) gates acceptance on
  `evidence_found=True`; explicit baseline policies can opt out with `false`.
- `mean_token_logprob` stays a raw generation signal, not a correctness
  probability. The existing reliability model is trained on `rule_based` SROIE
  calibration features and is **not calibrated for VLM outputs**, so the
  dev-set routing comparison uses no reliability model.

## Results (synthetic, exploratory)

| Approach | Doc exact | Field accuracy | Schema valid | Hallucination rate | Missing-field rate | Latency mean/max | Auto-approved docs | Accepted fields (precision) |
|---|---|---|---|---|---|---|---|---|
| A. OCR-only | 3/5 | 1.000 | 5/5 | 0.182 (2/11) | 0.000 (0/29) | 0.31/0.77 s | 5 | 31 (0.935) |
| B. Image-only VLM | 0/5 | 0.862 | 4/5 | 0.909 (10/11) | 0.069 (2/29) | 20.8/33.7 s | 0 | 0 (n/a) |
| C. OCR-assisted VLM | 1/5 | 0.862 | 5/5 | 0.818 (9/11) | 0.103 (3/29) | 22.9/35.0 s | 2 | 25 (1.000) |

Approach C marked all 10 unsupported/wrong candidate fields `needs_review`
(none auto-accepted). Full tables, per-field breakdown, prompt-revision history
and limitations: `reports/sprint4_evidence_grounding/README.md`; raw artifacts
and the Task 1 error analysis (`error_analysis.json`, `ERROR_ANALYSIS.md`) are
in the same folder. Existing `reports/vlm_smoke_v1/` baselines are unchanged.

## Reproduce

```bash
python scripts/eval_dev_set.py --extractor rule_based \
    --out artifacts/sprint4_dev_set/rule_based
HF_HOME=models/hf python scripts/eval_dev_set.py --extractor vlm_json \
    --device xpu --out artifacts/sprint4_dev_set/vlm_image_only
HF_HOME=models/hf python scripts/eval_dev_set.py --extractor vlm_ocr_assisted \
    --device xpu --out artifacts/sprint4_dev_set/vlm_ocr_assisted
python scripts/analyze_dev_errors.py \
    --ocr reports/vlm_smoke_v1/dev_set_rule_based.json \
    --vlm reports/vlm_smoke_v1/dev_set_smolvlm_xpu.json \
    --out reports/sprint4_evidence_grounding/error_analysis.json
```
