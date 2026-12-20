"""Defensive parsing of VLM output into typed, evidenced field values.

Handled failure modes (each unit-tested): markdown fences, prose around the
JSON, truncated/unbalanced JSON, non-object JSON, invalid JSON syntax, extra
keys (dropped + recorded), missing keys (MISSING), null-ish strings
("null", "n/a" -> MISSING), wrong-typed values (bool/dict/list ->
EXTRACTED_INVALID with the raw fragment preserved), floats in JSON
(converted via str() to keep the printed representation exact).

A whole-output parse failure raises :class:`VlmOutputParseError` — the
pipeline turns it into an explicit FAILED result; it is never downgraded to
an "empty but successful" extraction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from app.common.contracts import (
    FieldEvidence,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)
from app.common.normalization import (
    DEFAULT_DATE_FORMATS,
    MoneyParsePolicy,
    normalize_currency,
    normalize_whitespace,
    parse_date,
    parse_money,
)

__all__ = [
    "ParsedVlmOutput",
    "VlmOutputParseError",
    "VlmRawOutput",
    "extract_json_object",
    "parse_vlm_output",
]

_MONEY_FIELDS = ("subtotal", "tax", "total")
_TEXT_FIELDS = ("supplier_name", "supplier_address", "invoice_or_receipt_number")

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_NULLISH = frozenset({"null", "none", "n/a", "na", "nil", "unknown", "-", "--", "?"})


class VlmOutputParseError(RuntimeError):
    """Whole-output parse failure (no JSON object / invalid JSON / not an object).

    ``category`` separates truncation from other schema/parse failures so
    evaluation can count them separately. ``truncated`` is True only for an
    unbalanced/partial JSON object; no value is ever repaired or invented.
    """

    def __init__(
        self,
        reason: str,
        raw_prefix: str = "",
        *,
        category: str | None = None,
        truncated: bool | None = None,
    ):
        self.reason = reason
        self.raw_prefix = raw_prefix[:200]
        self.truncated = (
            reason.startswith("unbalanced_json") if truncated is None else truncated
        )
        self.category = category or (
            "truncation"
            if self.truncated
            else ("no_json_object" if reason == "no_json_object" else "invalid_json")
        )
        self.schema_errors: list[str] = [reason]
        super().__init__(f"{reason} (raw prefix: {self.raw_prefix!r})")


class VlmRawOutput(BaseModel):
    """Structural (loose) Pydantic validation of the model's JSON object.

    Values are deliberately ``Any``: per-field typed parsing happens next and
    records EXTRACTED_INVALID per field instead of rejecting the whole
    document. Extra keys are captured (not forbidden) so they can be reported
    as ignored instead of silently dropped.
    """

    model_config = ConfigDict(extra="allow")

    supplier_name: Any = None
    supplier_address: Any = None
    invoice_or_receipt_number: Any = None
    document_date: Any = None
    currency: Any = None
    subtotal: Any = None
    tax: Any = None
    total: Any = None


@dataclass
class ParsedVlmOutput:
    fields: dict[str, FieldValue[Any]]
    issues: list[ValidationIssue] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def extract_json_object(text: str) -> tuple[str, bool]:
    """Locate the first balanced top-level JSON object in ``text``.

    Returns ``(json_text, was_fenced)``. String-aware brace matching so
    braces inside string values ("A {weird} name") do not break extraction.
    Documented leniency: the FIRST balanced object wins — including one
    nested inside a JSON array; structural non-compliance stays visible via
    diagnostics (ignored_keys / fenced). Raises
    :class:`VlmOutputParseError` when no balanced object exists (e.g.
    truncated generation).
    """
    stripped = text.strip()
    fenced = False
    m = _FENCE_RE.search(stripped)
    if m:
        stripped = m.group(1).strip()
        fenced = True

    start = stripped.find("{")
    if start < 0:
        raise VlmOutputParseError("no_json_object", stripped)

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : i + 1], fenced
    raise VlmOutputParseError("unbalanced_json_possibly_truncated", stripped[start:])


def _field_evidence(field_name: str, model_id: str) -> FieldEvidence:
    return FieldEvidence(
        method=f"vlm_json:{model_id}",
        locator=f"json:{field_name}",
        source_text=None,  # image-native backend: no OCR span exists
        source_type="vlm",
        evidence_found=None,  # no OCR text to check against; not "verified"
        ocr_confidence=None,  # never fabricated from a model lacking it
    )


def _invalid_fragment(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)[:200]
    except (TypeError, ValueError):
        return repr(value)[:200]


def parse_field(
    name: str,
    raw: Any,
    *,
    model_id: str,
    money_policy: MoneyParsePolicy,
    date_formats: tuple[str, ...],
) -> tuple[FieldValue[Any], list[ValidationIssue]]:
    """Parse one JSON value into a FieldValue + issues. Never raises."""
    evidence = _field_evidence(name, model_id)
    issues: list[ValidationIssue] = []

    if raw is None:
        return FieldValue.missing(evidence=evidence), issues

    if isinstance(raw, bool):
        issues.append(
            ValidationIssue(
                field=name,
                code=IssueCodes.SCHEMA_VALIDATION,
                message=f"model returned boolean for {name}; expected string/number/null",
            )
        )
        return FieldValue.invalid(_invalid_fragment(raw), evidence=evidence), issues

    if isinstance(raw, (dict, list)):
        issues.append(
            ValidationIssue(
                field=name,
                code=IssueCodes.SCHEMA_VALIDATION,
                message=f"model returned structured value for {name}; expected scalar/null",
            )
        )
        return FieldValue.invalid(_invalid_fragment(raw), evidence=evidence), issues

    # Numbers: JSON floats go through str() to preserve the printed form.
    if isinstance(raw, (int, float)):
        text = str(raw)
    else:
        text = normalize_whitespace(str(raw))

    if not text or text.casefold() in _NULLISH:
        # Model's ways of saying "not present" -> MISSING, documented.
        return FieldValue.missing(raw_value=text or None, evidence=evidence), issues

    if name in _TEXT_FIELDS:
        return FieldValue.extracted(text, raw_value=text, evidence=evidence), issues

    if name == "document_date":
        result = parse_date(text, preferred_formats=date_formats)
        if result.ok:
            if result.ambiguous:
                issues.append(
                    ValidationIssue(
                        field=name,
                        code=IssueCodes.AMBIGUOUS_DATE,
                        message=f"{text!r} resolved via format preference; alternatives exist",
                        severity=IssueSeverity.WARNING,
                    )
                )
            return FieldValue.extracted(result.value, raw_value=text, evidence=evidence), issues
        issues.append(
            ValidationIssue(
                field=name,
                code=IssueCodes.UNPARSEABLE_DATE,
                message=f"model returned unparseable date {text!r}: {result.error}",
            )
        )
        return FieldValue.invalid(text, evidence=evidence), issues

    if name == "currency":
        result = normalize_currency(text)
        if result.ok and not result.ambiguous:
            return FieldValue.extracted(result.code, raw_value=text, evidence=evidence), issues
        if result.ambiguous:
            issues.append(
                ValidationIssue(
                    field=name,
                    code=IssueCodes.AMBIGUOUS_CURRENCY,
                    message=f"model returned ambiguous currency {text!r}; left MISSING",
                    severity=IssueSeverity.WARNING,
                )
            )
            return FieldValue.missing(raw_value=text, evidence=evidence), issues
        issues.append(
            ValidationIssue(
                field=name,
                code=IssueCodes.SCHEMA_VALIDATION,
                message=f"model returned unrecognized currency {text!r}",
            )
        )
        return FieldValue.invalid(text, evidence=evidence), issues

    if name in _MONEY_FIELDS:
        result = parse_money(text, policy=money_policy)
        if result.ok:
            if result.ambiguous:
                issues.append(
                    ValidationIssue(
                        field=name,
                        code=IssueCodes.AMBIGUOUS_AMOUNT,
                        message=f"amount {text!r} parsed under policy but shape is ambiguous",
                        severity=IssueSeverity.WARNING,
                    )
                )
            return FieldValue.extracted(result.amount, raw_value=text, evidence=evidence), issues
        issues.append(
            ValidationIssue(
                field=name,
                code=IssueCodes.UNPARSEABLE_AMOUNT,
                message=f"model returned unparseable amount {text!r}: {result.error}",
            )
        )
        return FieldValue.invalid(text, evidence=evidence), issues

    raise ValueError(f"parse_field: unsupported field name {name!r}")


def parse_vlm_output(
    text: str,
    *,
    model_id: str,
    money_policy: MoneyParsePolicy | None = None,
    date_formats: tuple[str, ...] = DEFAULT_DATE_FORMATS,
) -> ParsedVlmOutput:
    """Parse a full model generation into typed fields.

    Raises :class:`VlmOutputParseError` when no usable JSON object exists;
    per-field problems become EXTRACTED_INVALID/MISSING + issues instead.
    """
    money_policy = money_policy or MoneyParsePolicy()
    json_text, fenced = extract_json_object(text)
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as e:
        raise VlmOutputParseError(f"invalid_json:{e.msg}", json_text) from e
    if not isinstance(data, dict):
        raise VlmOutputParseError("json_not_object", json_text)

    try:
        raw_output = VlmRawOutput.model_validate(data)
    except ValidationError as e:  # structurally impossible with Any fields, defensive
        raise VlmOutputParseError(f"pydantic_validation:{e.error_count()}", json_text) from e

    known = {
        name: getattr(raw_output, name)
        for name in (
            "supplier_name", "supplier_address", "invoice_or_receipt_number",
            "document_date", "currency", "subtotal", "tax", "total",
        )
    }
    ignored_keys = sorted((raw_output.__pydantic_extra__ or {}).keys())

    fields: dict[str, FieldValue[Any]] = {}
    issues: list[ValidationIssue] = []
    for name, value in known.items():
        fv, more = parse_field(
            name, value, model_id=model_id, money_policy=money_policy,
            date_formats=date_formats,
        )
        fields[name] = fv
        issues.extend(more)

    diagnostics = {
        "fenced": fenced,
        "json_chars": len(json_text),
        "raw_output_chars": len(text),
        "ignored_keys": ignored_keys,
        "schema_errors": [
            {"field": issue.field, "code": issue.code, "severity": issue.severity.value}
            for issue in issues
        ],
    }
    return ParsedVlmOutput(fields=fields, issues=issues, diagnostics=diagnostics)
