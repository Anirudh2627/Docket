# Numeric and cross-field validation (Sprint 6)

`app/validation/rules.py` runs deterministic checks and returns an explicit
result. Values are never changed to make totals match.

## Explicit outcomes

`assess_numeric_validation(document, config, today=...)` returns a
`NumericValidationResult` with:

- `arithmetic_status`: `valid`, `invalid`, `uncertain`, or
  `insufficient_evidence`;
- `overall_status`: the same four values after all numeric/date checks;
- `residual` and `tolerance` when arithmetic was checkable;
- `findings`, each with field, issue code, severity and status.

`validate_extraction` attaches findings as validation issues and promotes
fields to `VALIDATED` only when the checks support it.

## Checks

| Check | Result |
|---|---|
| `total ≈ subtotal + tax + service_charge + other_adjustments - discount_total` | `valid` within tolerance; `invalid` with `arithmetic_mismatch` error when known components conflict |
| Missing tax/fees with positive residual | `insufficient_evidence` with `arithmetic_unverified` warning, not an error |
| Unmapped CORD components (e.g. `othersvc_price`) | `insufficient_evidence` with `arithmetic_unverified` warning |
| Total present without subtotal, or subtotal without total | `insufficient_evidence`; no invented issue |
| Zero total with positive other money field | `invalid`, `zero_total` error |
| Zero total alone | `uncertain`, `zero_total` warning |
| Negative subtotal/tax/total | `uncertain`, `negative_amount` warning |
| Raw value with more than one amount token | `uncertain`, `ambiguous_amount` warning |
| Future date beyond grace period | `uncertain`, `future_date` warning |
| Date year outside plausible range (1900–2100) | `uncertain`, `date_implausible` warning |

Tolerance is configurable (`arithmetic_tolerance_abs`, default `0.01`;
`arithmetic_tolerance_rel`, default `0`). A currency's arithmetic convention
is not assumed: Indonesian zero-decimal parsing is configured by
`MoneyParsePolicy.zero_decimal("IDR")`.

## Money parsing fix

`123,00` under IDR is rejected as a malformed thousands group. Previously a
trailing `,00` was treated like explicit zero minor units, so OCR text
`123,00` could become `123` instead of the ground truth `123000`. Only a dot
form such as `58000.00` is accepted as explicit zero minor units.

## Routing link

Money fields are **not** promoted from `EXTRACTED` to `VALIDATED` unless the
arithmetic check succeeded and the field has no non-valid finding. A
total-only receipt has `insufficient_evidence`, so baseline routing (score
`None`) does not accept its total. Policies can also list warnings in
`blocking_warning_codes` (`zero_total`, `ambiguous_amount`,
`arithmetic_unverified`, `negative_amount`, etc.) to block document
auto-approval. Scores from a calibrated model remain separate from these
heuristic gates.

## Known limitations

- Many CORD receipts print only a total, so arithmetic cannot be checked;
  conservative routing sends them to review. This lowers coverage honestly.
- Evidence matching proves only that a value appears in OCR text. Wrong OCR
  text that passes arithmetic can still be accepted unless another field
  contradicts it.
- No calibration is claimed for the new heuristic checks.

## Sprint 7: deterministic extraction, fusion and validation

`assess_numeric_validation` is unchanged in behaviour. Sprint 7 adds explicit
checks and tests around how candidates reach it:

- **Deterministic extractor** (`app/extraction/deterministic.py`) parses
  amounts with `MoneyParsePolicy` and keeps raw text. Ambiguous comma-only
  values become `needs_review` with `ambiguous_amount`. Unparseable total
  lines are recorded as `extracted_invalid`/missing with `unparseable_amount`;
  no value is invented. Cash and change lines are excluded from total
  candidates. Conflicting candidates keep alternatives in evidence.
- **Fusion** (`app/extraction/fusion.py`): when OCR and VLM agree on a value
  and OCR evidence supports it, the field stays `extracted` and goes through
  the normal validation step. Disagreement (`ocr_vlm_conflict`), an ambiguous
  OCR candidate, or a VLM-only value (`evidence_not_found` or
  `vlm_only_unverified`) becomes `needs_review`. A VLM-only value found in OCR
  text is still unverified because no OCR field candidate was accepted.
- **No overwriting:** fusion and validation never change an extracted value to
  make arithmetic pass. Agreement only makes a value eligible for the
  existing validation rules; the arithmetic gate still decides promotion to
  `validated`.
- **Total-only receipts:** remain `insufficient_evidence`, so their money
  fields are not promoted and baseline evidence-gated routing sends them to
  review. This lowers coverage honestly.
- **Routing:** the evaluator's policy keeps `require_evidence=True` and lists
  `ocr_vlm_conflict`, `ocr_preprocess_unconfirmed`, `vlm_only_unverified`,
  `evidence_not_found`, `ambiguous_amount`, `ambiguous_date` and
  `arithmetic_unverified` as blocking warnings. Heuristic scores are
  risk-ordering signals, not calibrated probabilities, and syntactically
  valid VLM JSON is not enough for auto-approval.

Dev evidence (24 docs, CPU): see `reports/sprint7/README.md`. The three OCR
runs accepted 3-4 fields at precision 1.000 and auto-approved 1-2 documents
with no error, while accepted coverage stayed below 8% of GT-present fields.
