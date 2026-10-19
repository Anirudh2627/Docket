"""Deterministic business validation for extracted documents.

Responsibilities (Milestone 2, step 8):

- Cross-field arithmetic consistency with configurable tolerances,
  explicitly modeling the components Docket's schema supports:
  ``total ≈ subtotal + tax + service_charge + other_adjustments − discount_total``
  (the identity was verified on real CORD data during reconnaissance).
- Honest handling of *incomplete* information: when tax/fees were not
  extracted, a nonzero residual yields an ``ARITHMETIC_UNVERIFIED`` warning —
  the system does not claim an error it cannot prove, and does not claim
  consistency it did not check.
- Promotion of field statuses ``EXTRACTED -> VALIDATED`` for fields that pass
  every check. Error-severity issues block promotion of the fields they
  reference; warnings do not block (routing policies in M6 decide what
  warnings mean for automation).
- This module NEVER modifies a value to force a match. Totals are not
  "fixed"; disagreements are recorded as issues.

``validate_extraction`` is pure: it returns a new document and leaves the
input untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from app.common.contracts import (
    FIELD_NAMES,
    ExtractedDocument,
    FieldStatus,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)

__all__ = ["ValidationConfig", "validate_extraction"]

#: Money-typed fields in the arithmetic identity and their sign.
_ARITHMETIC_COMPONENTS: tuple[tuple[str, int], ...] = (
    ("subtotal", +1),
    ("tax", +1),
    ("service_charge", +1),
    ("other_adjustments", +1),  # signed as annotated (e.g. CORD etc "-45")
    ("discount_total", -1),  # documented convention: discounts deduct
)
_MONEY_FIELDS = (
    "subtotal", "tax", "service_charge", "discount_total", "other_adjustments", "total",
)
#: Fields where a negative value is suspicious enough to warn.
_NEGATIVE_SUSPECT_FIELDS = ("subtotal", "tax", "total")


@dataclass(frozen=True)
class ValidationConfig:
    """Business-rule configuration (inference-time; separate from training)."""

    arithmetic_tolerance_abs: Decimal = Decimal("0.01")
    #: Relative tolerance w.r.t. |total| (e.g. 0.001 = 0.1%). Default 0: only
    #: the absolute tolerance applies.
    arithmetic_tolerance_rel: Decimal = Decimal("0")
    flag_negative_amounts: bool = True
    flag_future_dates: bool = True
    future_date_grace_days: int = 30

    def validate(self) -> None:
        if self.arithmetic_tolerance_abs < 0 or self.arithmetic_tolerance_rel < 0:
            raise ValueError("tolerances must be >= 0")
        if self.future_date_grace_days < 0:
            raise ValueError("future_date_grace_days must be >= 0")


def _present(doc: ExtractedDocument, name: str) -> Decimal | None:
    fv: FieldValue[Any] = getattr(doc, name)
    if fv.status in (FieldStatus.EXTRACTED, FieldStatus.VALIDATED) and fv.value is not None:
        return Decimal(fv.value)
    return None


def validate_extraction(
    doc: ExtractedDocument,
    config: ValidationConfig | None = None,
    *,
    today: date | None = None,
) -> ExtractedDocument:
    """Run business rules; return a NEW document with updated statuses/issues.

    ``today`` is injectable for deterministic tests (defaults to today's date).
    """
    config = config or ValidationConfig()
    config.validate()
    today = today or date.today()

    issues: list[ValidationIssue] = list(doc.validation_issues)
    blocked: set[str] = {
        i.field for i in issues if i.severity is IssueSeverity.ERROR and i.field
    }

    # -- arithmetic consistency ---------------------------------------------
    total = _present(doc, "total")
    subtotal = _present(doc, "subtotal")
    if total is not None and subtotal is not None:
        expected = subtotal
        components: dict[str, Decimal] = {"subtotal": subtotal}
        for name, sign in _ARITHMETIC_COMPONENTS:
            if name == "subtotal":
                continue
            val = _present(doc, name)
            if val is not None:
                expected += sign * val
                components[name] = val
        residual = total - expected
        tolerance = config.arithmetic_tolerance_abs + config.arithmetic_tolerance_rel * abs(total)
        involved = sorted({"total", *components})
        unmapped_components = bool(doc.metadata.extra.get("unmapped_sub_total"))
        if abs(residual) > tolerance:
            if len(components) == 1 and residual > 0:
                # Only subtotal known: the residual may be un-extracted tax or
                # fees. Warning, not error — we cannot prove a mistake.
                issues.append(
                    ValidationIssue(
                        code=IssueCodes.ARITHMETIC_UNVERIFIED,
                        message=(
                            f"total exceeds subtotal by {residual} but tax/fees were not "
                            "extracted; consistency unverified"
                        ),
                        severity=IssueSeverity.WARNING,
                    )
                )
            elif unmapped_components:
                # e.g. CORD othersvc_price preserved in extra: the identity is
                # known-incomplete, so a mismatch is not proof of an error.
                issues.append(
                    ValidationIssue(
                        code=IssueCodes.ARITHMETIC_UNVERIFIED,
                        message=(
                            f"residual {residual} with unmapped arithmetic components "
                            f"({sorted(doc.metadata.extra['unmapped_sub_total'])}); "
                            "consistency unverified"
                        ),
                        severity=IssueSeverity.WARNING,
                    )
                )
            else:
                comp_repr = " + ".join(f"{k}={v}" for k, v in components.items())
                issues.append(
                    ValidationIssue(
                        code=IssueCodes.ARITHMETIC_MISMATCH,
                        message=(
                            f"total={total} != {comp_repr} (residual {residual}, "
                            f"tolerance {tolerance})"
                        ),
                        severity=IssueSeverity.ERROR,
                    )
                )
                blocked.update(involved)

    # -- negative amounts -----------------------------------------------------
    if config.flag_negative_amounts:
        for name in _NEGATIVE_SUSPECT_FIELDS:
            val = _present(doc, name)
            if val is not None and val < 0:
                issues.append(
                    ValidationIssue(
                        field=name,
                        code=IssueCodes.NEGATIVE_AMOUNT,
                        message=f"{name}={val} is negative (credit note/refund?)",
                        severity=IssueSeverity.WARNING,
                    )
                )

    # -- future dates ----------------------------------------------------------
    if config.flag_future_dates:
        date_val = _present_date(doc)
        if date_val is not None and date_val > today + timedelta(
            days=config.future_date_grace_days
        ):
            issues.append(
                ValidationIssue(
                    field="document_date",
                    code=IssueCodes.FUTURE_DATE,
                    message=f"document_date {date_val.isoformat()} is in the future",
                    severity=IssueSeverity.WARNING,
                )
            )

    # -- promotion -------------------------------------------------------------
    updates: dict[str, Any] = {"validation_issues": issues}
    for name in FIELD_NAMES:
        fv: FieldValue[Any] = getattr(doc, name)
        if fv.status is FieldStatus.EXTRACTED and name not in blocked:
            updates[name] = FieldValue(
                status=FieldStatus.VALIDATED,
                value=fv.value,
                raw_value=fv.raw_value,
                evidence=fv.evidence,
            )
    return doc.model_copy(update=updates)


def _present_date(doc: ExtractedDocument) -> date | None:
    fv = doc.document_date
    if fv.status in (FieldStatus.EXTRACTED, FieldStatus.VALIDATED):
        return fv.value
    return None
