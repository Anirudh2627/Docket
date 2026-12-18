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
