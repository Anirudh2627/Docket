"""Human review semantics: what accepting/correcting a field means.

Kept separate from HTTP and from the UI so both share one implementation.
The golden rule here: a correction REPLACES the value for downstream use but
the original prediction is preserved forever in the audit trail — model
output and reviewer output are never conflated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal

from app.common.contracts import (
    FIELD_NAMES,
    ExtractedDocument,
    FieldEvidence,
    FieldStatus,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)
from app.common.normalization import parse_date, parse_money

ReviewAction = Literal["accept", "correct"]


@dataclass(frozen=True)
class ReviewEntry:
    """One field-level review decision, as stored in the audit trail."""

    document_id: str
    field: str
    action: str  # accept | correct
    original_status: str
    original_value: str | None  # stringified prediction, for the trail
    original_raw: str | None
    corrected_value: str | None  # what the reviewer typed (correct only)
    reviewer: str
    comment: str | None
    created_at: str
    #: Extraction run identifier (documents.job_id) at review time. None for
    #: legacy or unbound reviews; those never authorize routing.
    extraction_version: str | None = None
    #: Canonical JSON of the field state after this decision. Routing trusts
    #: the review only while the current field state is still identical.
    reviewed_state: str | None = None


class ReviewError(ValueError):
    """A review decision we refuse to apply (bad field, bad value, ...)."""


def _stringify(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _field_state(fv: FieldValue[Any]) -> str:
    """Canonical snapshot of the resulting reviewed field state."""
    return fv.model_dump_json()


def parse_correction(field: str, text: str) -> Any:
    """Turn reviewer input into the field's typed value, or raise ReviewError.

    We never store a correction we could not parse — a typo'd date must not
    become a silently wrong value.
    """
    text = text.strip()
    if not text:
        raise ReviewError(f"{field}: corrected value is empty")

    if field == "document_date":
        res = parse_date(text)  # ISO and the usual receipt shapes
        if not res.ok:
            raise ReviewError(f"{field}: cannot parse {text!r} as a date ({res.error})")
        return res.value

    money_fields = {
        "subtotal", "tax", "service_charge", "discount_total", "other_adjustments", "total",
    }
    if field in money_fields:
        res = parse_money(text)
        if not res.ok:
            raise ReviewError(f"{field}: cannot parse {text!r} as an amount ({res.error})")
        return res.amount

    if field == "currency":
        from app.common.normalization import normalize_currency

        res = normalize_currency(text)
        if not res.ok:
            raise ReviewError(f"{field}: unrecognized currency {text!r}")
        if res.ambiguous:
            raise ReviewError(f"{field}: ambiguous currency {text!r}; use an ISO code")
        return res.code

    if field == "line_items":
        raise ReviewError("line_items cannot be corrected through review in this milestone")

    # plain text fields
    return text


def apply_reviews(
    doc: ExtractedDocument,
    decisions: list[dict[str, Any]],
    *,
    reviewer: str,
    extraction_version: str | None = None,
) -> tuple[ExtractedDocument, list[ReviewEntry]]:
    """Apply field decisions to a document; returns (updated doc, audit trail).

    - accept: field keeps its predicted value; status becomes VALIDATED if it
      had a value (a human vouched for it).
    - correct: value is replaced with the parsed correction, status VALIDATED,
      evidence marked human_review. The prediction lives on in the entry.
    """
    if not reviewer.strip():
        raise ReviewError("reviewer name is required")

    entries: list[ReviewEntry] = []
    updates: dict[str, Any] = {}
    new_issues = list(doc.validation_issues)
    now = datetime.now(UTC).isoformat(timespec="seconds")

    for dec in decisions:
        field = dec.get("field")
        action = dec.get("action")
        if field not in FIELD_NAMES:
            raise ReviewError(f"unknown field {field!r}")
        if action not in ("accept", "correct"):
            raise ReviewError(f"action must be accept|correct, got {action!r}")

        fv: FieldValue[Any] = getattr(doc, field)
        if field in updates:
            raise ReviewError(f"duplicate decision for field {field!r}")

        corrected_text = dec.get("corrected_value")
        if action == "correct":
            if corrected_text is None:
                raise ReviewError(f"{field}: correct requires corrected_value")
            typed = parse_correction(field, str(corrected_text))
            updates[field] = FieldValue(
                status=FieldStatus.VALIDATED,
                value=typed,
                raw_value=fv.raw_value,
                evidence=FieldEvidence(
                    method="human_review",
                    source_text=str(corrected_text),
                    locator=f"review:{reviewer}:{now}",
                ),
            )
        else:
            if fv.value is None:
                # accepting a field with no value means "confirmed absent"
                updates[field] = FieldValue(
                    status=FieldStatus.MISSING,
                    raw_value=fv.raw_value,
                    evidence=FieldEvidence(
                        method="human_review", locator=f"review:{reviewer}:{now}"
                    ),
                )
            else:
                updates[field] = FieldValue(
                    status=FieldStatus.VALIDATED,
                    value=fv.value,
                    raw_value=fv.raw_value,
                    evidence=(
                        fv.evidence.model_copy(update={"method": "human_review:accepted"})
                        if fv.evidence
                        else FieldEvidence(method="human_review:accepted")
                    ),
                )

        entries.append(
            ReviewEntry(
                document_id=doc.document_id,
                field=field,
                action=action,
                original_status=fv.status.value,
                original_value=_stringify(fv.value),
                original_raw=fv.raw_value,
                corrected_value=str(corrected_text) if action == "correct" else None,
                reviewer=reviewer,
                comment=dec.get("comment"),
                created_at=now,
                extraction_version=extraction_version,
                reviewed_state=_field_state(updates[field]),
            )
        )

    # note in the document itself that a human touched it
    new_issues.append(
        ValidationIssue(
            code=IssueCodes.HUMAN_REVIEW_APPLIED,
            message=f"human review applied by {reviewer!r}: "
            f"{sorted(e.field for e in entries)}",
            severity=IssueSeverity.WARNING,
        )
    )
    updates["validation_issues"] = new_issues
    return doc.model_copy(update=updates), entries


def _review_attr(review: ReviewEntry | Mapping[str, Any], key: str) -> Any:
    if isinstance(review, Mapping):
        return review.get(key)
    return getattr(review, key, None)


def authoritative_reviewed_fields(
    doc: ExtractedDocument,
    reviews: Iterable[ReviewEntry | Mapping[str, Any]],
    *,
    extraction_version: str | None,
) -> set[str]:
    """Fields with a review bound to this extraction and exact field state.

    Legacy rows without version/state metadata, rows from other extraction
    runs, and rows whose reviewed field changed (value, status, evidence, or
    raw value) are ignored.
    """
    if not extraction_version:
        return set()
    matched: set[str] = set()
    for review in reviews:
        if _review_attr(review, "extraction_version") != extraction_version:
            continue
        field = _review_attr(review, "field")
        if field not in FIELD_NAMES:
            continue
        snapshot = _review_attr(review, "reviewed_state")
        if not snapshot:
            continue
        if _field_state(getattr(doc, field)) == snapshot:
            matched.add(field)
    return matched
