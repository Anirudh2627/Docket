"""Deterministic business validation for extracted documents.

The rules produce an explicit numeric outcome: ``valid``, ``invalid``,
``uncertain`` or ``insufficient_evidence``. They never modify an extracted
value to force agreement. Issues are attached for downstream routing.

Cross-field identity:
``total ≈ subtotal + tax + service_charge + other_adjustments - discount_total``
The identity is verified on CORD receipts, but a missing component is not
proof of an error: when tax/fees were not extracted, a positive residual is
``arithmetic_unverified`` (insufficient evidence), not a mismatch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Literal

from app.common.contracts import (
    FIELD_NAMES,
    ExtractedDocument,
    FieldStatus,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)

__all__ = [
    "NumericFinding",
    "NumericValidationResult",
    "ValidationConfig",
    "assess_numeric_validation",
    "validate_extraction",
]

_ARITHMETIC_COMPONENTS: tuple[tuple[str, int], ...] = (
    ("subtotal", +1),
    ("tax", +1),
    ("service_charge", +1),
    ("other_adjustments", +1),
    ("discount_total", -1),
)
_MONEY_FIELDS = (
    "subtotal", "tax", "service_charge", "discount_total", "other_adjustments", "total",
)
_NEGATIVE_SUSPECT_FIELDS = ("subtotal", "tax", "total")
_AMOUNT_TOKEN = re.compile(r"-?\d[\d.,]*", re.ASCII)

NumericStatus = Literal["valid", "invalid", "uncertain", "insufficient_evidence"]


@dataclass(frozen=True)
class ValidationConfig:
    """Business-rule configuration (inference-time; separate from training)."""

    arithmetic_tolerance_abs: Decimal = Decimal("0.01")
    arithmetic_tolerance_rel: Decimal = Decimal("0")
    flag_negative_amounts: bool = True
    flag_future_dates: bool = True
    future_date_grace_days: int = 30
    min_plausible_year: int = 1900
    max_plausible_year: int = 2100

    def validate(self) -> None:
        if self.arithmetic_tolerance_abs < 0 or self.arithmetic_tolerance_rel < 0:
            raise ValueError("tolerances must be >= 0")
        if self.future_date_grace_days < 0:
            raise ValueError("future_date_grace_days must be >= 0")
        if self.min_plausible_year < 1 or self.max_plausible_year < self.min_plausible_year:
            raise ValueError("invalid plausible year range")


@dataclass(frozen=True)
class NumericFinding:
    status: NumericStatus
    code: str
    message: str
    severity: IssueSeverity
    field: str | None = None
    blocks_promotion: bool = False


@dataclass(frozen=True)
class NumericValidationResult:
    arithmetic_status: NumericStatus
    overall_status: NumericStatus
    residual: Decimal | None = None
    tolerance: Decimal | None = None
    findings: tuple[NumericFinding, ...] = ()


def _present(doc: ExtractedDocument, name: str) -> Any | None:
    fv: FieldValue[Any] = getattr(doc, name)
    if fv.status in (FieldStatus.EXTRACTED, FieldStatus.VALIDATED) and fv.value is not None:
        return fv.value
    return None


def _money(doc: ExtractedDocument, name: str) -> Decimal | None:
    val = _present(doc, name)
    return Decimal(val) if val is not None else None


def _present_date(doc: ExtractedDocument) -> date | None:
    return _present(doc, "document_date")


def assess_numeric_validation(
    doc: ExtractedDocument,
    config: ValidationConfig | None = None,
    *,
    today: date | None = None,
) -> NumericValidationResult:
    """Assess arithmetic, amount sanity and date plausibility without edits."""
    config = config or ValidationConfig()
    config.validate()
    today = today or date.today()
    findings: list[NumericFinding] = []
    arithmetic_status: NumericStatus = "insufficient_evidence"
    residual: Decimal | None = None
    tolerance: Decimal | None = None

    total = _money(doc, "total")
    subtotal = _money(doc, "subtotal")

    if total is not None and subtotal is not None:
        expected = subtotal
        components: dict[str, Decimal] = {"subtotal": subtotal}
        for name, sign in _ARITHMETIC_COMPONENTS:
            if name == "subtotal":
                continue
            val = _money(doc, name)
            if val is not None:
                expected += sign * val
                components[name] = val
        residual = total - expected
        tolerance = config.arithmetic_tolerance_abs + config.arithmetic_tolerance_rel * abs(total)
        unmapped_components = bool(doc.metadata.extra.get("unmapped_sub_total"))
        if abs(residual) <= tolerance:
            arithmetic_status = "valid"
        elif len(components) == 1 and residual > 0:
            arithmetic_status = "insufficient_evidence"
            findings.append(
                NumericFinding(
                    status="insufficient_evidence",
                    code=IssueCodes.ARITHMETIC_UNVERIFIED,
                    message=(
                        f"total exceeds subtotal by {residual} but tax/fees were not "
                        "extracted; consistency unverified"
                    ),
                    severity=IssueSeverity.WARNING,
                )
            )
        elif unmapped_components:
            arithmetic_status = "insufficient_evidence"
            findings.append(
                NumericFinding(
                    status="insufficient_evidence",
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
            arithmetic_status = "invalid"
            comp_repr = " + ".join(f"{k}={v}" for k, v in components.items())
            findings.append(
                NumericFinding(
                    status="invalid",
                    code=IssueCodes.ARITHMETIC_MISMATCH,
                    message=(
                        f"total={total} != {comp_repr} (residual {residual}, "
                        f"tolerance {tolerance})"
                    ),
                    severity=IssueSeverity.ERROR,
                    blocks_promotion=True,
                )
            )
    elif total is not None or subtotal is not None:
        arithmetic_status = "insufficient_evidence"

    # A zero total with positive other money fields is contradictory.
    if total is not None and total == 0:
        others = [v for name in _MONEY_FIELDS if name != "total" and (v := _money(doc, name))]
        if any(v > 0 for v in others):
            findings.append(
                NumericFinding(
                    status="invalid",
                    code=IssueCodes.ZERO_TOTAL,
                    message="total is zero while other money fields are positive",
                    severity=IssueSeverity.ERROR,
                    field="total",
                    blocks_promotion=True,
                )
            )
        else:
            findings.append(
                NumericFinding(
                    status="uncertain",
                    code=IssueCodes.ZERO_TOTAL,
                    message="total is zero; verify whether a free receipt or an OCR error",
                    severity=IssueSeverity.WARNING,
                    field="total",
                )
            )

    if config.flag_negative_amounts:
        for name in _NEGATIVE_SUSPECT_FIELDS:
            val = _money(doc, name)
            if val is not None and val < 0:
                findings.append(
                    NumericFinding(
                        status="uncertain",
                        code=IssueCodes.NEGATIVE_AMOUNT,
                        message=f"{name}={val} is negative (credit note/refund?)",
                        severity=IssueSeverity.WARNING,
                        field=name,
                    )
                )

    # A raw value containing more than one amount token is ambiguous.
    existing_codes = {(i.code, i.field) for i in doc.validation_issues}
    for name in _MONEY_FIELDS:
        fv: FieldValue[Any] = getattr(doc, name)
        raw = fv.raw_value
        if raw is None or (IssueCodes.AMBIGUOUS_AMOUNT, name) in existing_codes:
            continue
        if len(_AMOUNT_TOKEN.findall(str(raw))) > 1:
            findings.append(
                NumericFinding(
                    status="uncertain",
                    code=IssueCodes.AMBIGUOUS_AMOUNT,
                    message=f"{name} raw value contains multiple amount candidates: {raw!r}",
                    severity=IssueSeverity.WARNING,
                    field=name,
                )
            )

    date_val = _present_date(doc)
    if date_val is not None:
        if config.flag_future_dates and date_val > today + timedelta(
            days=config.future_date_grace_days
        ):
            findings.append(
                NumericFinding(
                    status="uncertain",
                    code=IssueCodes.FUTURE_DATE,
                    message=f"document_date {date_val.isoformat()} is in the future",
                    severity=IssueSeverity.WARNING,
                    field="document_date",
                )
            )
        if not (config.min_plausible_year <= date_val.year <= config.max_plausible_year):
            findings.append(
                NumericFinding(
                    status="uncertain",
                    code=IssueCodes.DATE_IMPLAUSIBLE,
                    message=f"document_date {date_val.isoformat()} has an implausible year",
                    severity=IssueSeverity.WARNING,
                    field="document_date",
                )
            )

    statuses = {f.status for f in findings}
    if "invalid" in statuses or arithmetic_status == "invalid":
        overall: NumericStatus = "invalid"
    elif "uncertain" in statuses:
        overall = "uncertain"
    elif arithmetic_status == "valid":
        overall = "valid"
    else:
        overall = "insufficient_evidence"
    return NumericValidationResult(
        arithmetic_status=arithmetic_status,
        overall_status=overall,
        residual=residual,
        tolerance=tolerance,
        findings=tuple(findings),
    )


def validate_extraction(
    doc: ExtractedDocument,
    config: ValidationConfig | None = None,
    *,
    today: date | None = None,
) -> ExtractedDocument:
    """Run business rules; return a NEW document with updated statuses/issues."""
    config = config or ValidationConfig()
    result = assess_numeric_validation(doc, config, today=today)

    issues: list[ValidationIssue] = list(doc.validation_issues)
    blocked: set[str] = {
        i.field for i in issues if i.severity is IssueSeverity.ERROR and i.field
    }
    seen = {(i.code, i.field) for i in issues}
    for finding in result.findings:
        key = (finding.code, finding.field)
        if key in seen:
            continue
        seen.add(key)
        issues.append(
            ValidationIssue(
                field=finding.field,
                code=finding.code,
                message=finding.message,
                severity=finding.severity,
            )
        )
        if finding.blocks_promotion:
            if finding.field:
                blocked.add(finding.field)
            if finding.code == IssueCodes.ARITHMETIC_MISMATCH:
                blocked.update(_MONEY_FIELDS)
            if finding.code == IssueCodes.ZERO_TOTAL:
                blocked.add("total")

    updates: dict[str, Any] = {"validation_issues": issues}
    for name in FIELD_NAMES:
        fv: FieldValue[Any] = getattr(doc, name)
        if fv.status is not FieldStatus.EXTRACTED or name in blocked:
            continue
        if name in _MONEY_FIELDS:
            # A money value is not "validated" just because it parsed and
            # evidence matched. Promotion needs a successful arithmetic check;
            # a missing total/subtotal leaves it EXTRACTED (insufficient
            # evidence) so routing sends it to review unless a calibrated score
            # or explicit policy says otherwise.
            if result.arithmetic_status != "valid":
                continue
            if any(
                f.field == name and f.status != "valid" for f in result.findings
            ):
                continue
        updates[name] = FieldValue(
            status=FieldStatus.VALIDATED,
            value=fv.value,
            raw_value=fv.raw_value,
            evidence=fv.evidence,
        )
    return doc.model_copy(update=updates)
