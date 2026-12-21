"""Docket data contracts: the normalized document extraction schema.

Every extracted field is wrapped in a :class:`FieldValue` that keeps the typed
value, the raw string a backend produced, the field lifecycle status, and the
evidence linking the value back to the document. Unknown values are never
replaced with plausible guesses: a field that could not be read stays
``MISSING``/``UNREADABLE``/``EXTRACTED_INVALID`` with its raw text preserved.

Monetary values use :class:`decimal.Decimal` end to end. Pydantic v2
serializes Decimal losslessly as a JSON string (verified in tests).

Status lifecycle
----------------
- ``MISSING``           no value present (or not annotated by the dataset —
                        see ``ExtractionMetadata.annotated_fields``)
- ``UNREADABLE``        something is there but could not be read
- ``EXTRACTED``         parsed to a typed value, business validation not run
- ``EXTRACTED_INVALID`` a raw value exists but failed parsing/validation;
                        ``raw_value`` is mandatory, typed value must be None
- ``VALIDATED``         passed schema + business validation
- ``NEEDS_REVIEW``      flagged for human review (value may be absent)
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, ClassVar, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "FIELD_NAMES",
    "SCHEMA_VERSION",
    "BoundingBox",
    "DocumentType",
    "ExtractedDocument",
    "ExtractionMetadata",
    "FieldEvidence",
    "FieldStatus",
    "FieldValue",
    "IssueCodes",
    "IssueSeverity",
    "LineItem",
    "ValidationIssue",
    "field_names",
]

SCHEMA_VERSION = "1.0.0"

T = TypeVar("T")


class DocumentType(StrEnum):
    RECEIPT = "receipt"
    INVOICE = "invoice"
    UNKNOWN = "unknown"


class FieldStatus(StrEnum):
    MISSING = "missing"
    UNREADABLE = "unreadable"
    EXTRACTED = "extracted"
    EXTRACTED_INVALID = "extracted_invalid"
    VALIDATED = "validated"
    NEEDS_REVIEW = "needs_review"


class IssueSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class IssueCodes:
    """Stable machine-readable codes for validation issues (snake_case)."""

    UNPARSEABLE_AMOUNT = "unparseable_amount"
    AMBIGUOUS_AMOUNT = "ambiguous_amount"
    UNPARSEABLE_DATE = "unparseable_date"
    AMBIGUOUS_DATE = "ambiguous_date"
    AMBIGUOUS_CURRENCY = "ambiguous_currency"
    UNPARSEABLE_QUANTITY = "unparseable_quantity"
    ARITHMETIC_MISMATCH = "arithmetic_mismatch"
    ARITHMETIC_UNVERIFIED = "arithmetic_unverified"
    SCHEMA_VALIDATION = "schema_validation"
    MISSING_SOURCE_FILE = "missing_source_file"
    MALFORMED_ANNOTATION = "malformed_annotation"
    EXTRA_ANNOTATION_CONTENT = "extra_annotation_content"
    UNMAPPED_ANNOTATION = "unmapped_annotation"
    EMPTY_OCR_OUTPUT = "empty_ocr_output"
    HUMAN_REVIEW_APPLIED = "human_review_applied"
    NEGATIVE_AMOUNT = "negative_amount"
    FUTURE_DATE = "future_date"
    DATE_IMPLAUSIBLE = "date_implausible"
    ZERO_TOTAL = "zero_total"
    EVIDENCE_NOT_FOUND = "evidence_not_found"
    FIELD_ASSIGNMENT_MISMATCH = "field_assignment_mismatch"
    OCR_VLM_CONFLICT = "ocr_vlm_conflict"
    OCR_PREPROCESS_UNCONFIRMED = "ocr_preprocess_unconfirmed"
    VLM_ONLY_UNVERIFIED = "vlm_only_unverified"


_ISSUE_CODE_PATTERN = r"^[a-z][a-z0-9_]*$"


class ValidationIssue(BaseModel):
    """A single validation finding attached to a document (or one field)."""

    model_config = ConfigDict(extra="forbid")

    field: str | None = None
    code: str = Field(pattern=_ISSUE_CODE_PATTERN)
    message: str
    severity: IssueSeverity = IssueSeverity.ERROR


class BoundingBox(BaseModel):
    """Axis-aligned box in pixels (or normalized 0..1 coords) on one page."""

    model_config = ConfigDict(extra="forbid")

    left: float
    top: float
    right: float
    bottom: float
    page: int = Field(default=0, ge=0)
    space: Literal["pixel", "normalized"] = "pixel"

    @model_validator(mode="after")
    def _check_order(self) -> BoundingBox:
        if self.right < self.left or self.bottom < self.top:
            raise ValueError("bounding box right/bottom must be >= left/top")
        if self.space == "normalized" and not (
            0.0 <= self.left <= 1.0
            and 0.0 <= self.top <= 1.0
            and 0.0 <= self.right <= 1.0
            and 0.0 <= self.bottom <= 1.0
        ):
            raise ValueError("normalized coordinates must lie in [0, 1]")
        return self


class FieldEvidence(BaseModel):
    """Provenance for a field value. Never contains whole-document text."""

    model_config = ConfigDict(extra="forbid")

    method: str | None = None  # e.g. "gt_annotation", "regex", "vlm_json"
    source_text: str | None = None  # the OCR/annotation span backing the value
    locator: str | None = None  # e.g. "gt_parse.total.total_price" or "p0:l12"
    #: Which kind of source produced the value: "ocr", "vlm" or
    #: "ocr_assisted_vlm". Optional for backward compatibility with older
    #: documents that did not record it.
    source_type: Literal["ocr", "deterministic", "vlm", "ocr_assisted_vlm"] | None = None
    #: True when the evidence was actually found in OCR text (or was read
    #: directly from an OCR span). False when a VLM value could not be
    #: grounded in OCR text. None means not checked (image-only VLM output),
    #: never "verified".
    evidence_found: bool | None = None
    #: Mean OCR-engine confidence for the supporting line, in [0, 1].
    #: This is *recognition* confidence, NOT a correctness probability
    #: (field-level reliability estimation is Milestone 5).
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    #: Other plausible candidates preserved for review (value/raw/locator/
    #: score/source). Never used to silently replace the chosen value.
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    #: Why a field was routed to review by a fusion/validation stage.
    review_reason: str | None = None


class FieldValue(BaseModel, Generic[T]):
    """One extracted field: lifecycle status + typed value + provenance."""

    model_config = ConfigDict(extra="forbid")

    status: FieldStatus
    value: T | None = None
    raw_value: str | None = None
    evidence: FieldEvidence | None = None

    @model_validator(mode="after")
    def _status_value_coherence(self) -> FieldValue[T]:
        if self.status in (FieldStatus.MISSING, FieldStatus.UNREADABLE) and (
            self.value is not None
        ):
            raise ValueError(f"status={self.status.value} must not carry a typed value")
        if self.status is FieldStatus.EXTRACTED_INVALID:
            if self.value is not None:
                raise ValueError("status=extracted_invalid must not carry a typed value")
            if self.raw_value is None:
                raise ValueError("status=extracted_invalid requires the rejected raw_value")
        if self.status in (FieldStatus.EXTRACTED, FieldStatus.VALIDATED) and (
            self.value is None
        ):
            raise ValueError(f"status={self.status.value} requires a typed value")
        return self

    # Convenience constructors (return loosely-typed FieldValue; callers assign
    # them to concretely parameterized document fields).
    @classmethod
    def missing(
        cls,
        *,
        raw_value: str | None = None,
        evidence: FieldEvidence | None = None,
    ) -> FieldValue[T]:
        return cls(status=FieldStatus.MISSING, raw_value=raw_value, evidence=evidence)

    @classmethod
    def unreadable(
        cls, raw_value: str, *, evidence: FieldEvidence | None = None
    ) -> FieldValue[T]:
        return cls(status=FieldStatus.UNREADABLE, raw_value=raw_value, evidence=evidence)

    @classmethod
    def invalid(
        cls, raw_value: str, *, evidence: FieldEvidence | None = None
    ) -> FieldValue[T]:
        return cls(status=FieldStatus.EXTRACTED_INVALID, raw_value=raw_value, evidence=evidence)

    @classmethod
    def extracted(
        cls,
        value: T,
        *,
        raw_value: str | None = None,
        evidence: FieldEvidence | None = None,
    ) -> FieldValue[T]:
        return cls(
            status=FieldStatus.EXTRACTED, value=value, raw_value=raw_value, evidence=evidence
        )

    @classmethod
    def validated(
        cls,
        value: T,
        *,
        raw_value: str | None = None,
        evidence: FieldEvidence | None = None,
    ) -> FieldValue[T]:
        return cls(
            status=FieldStatus.VALIDATED, value=value, raw_value=raw_value, evidence=evidence
        )

    @classmethod
    def needs_review(
        cls,
        *,
        value: T | None = None,
        raw_value: str | None = None,
        evidence: FieldEvidence | None = None,
    ) -> FieldValue[T]:
        return cls(
            status=FieldStatus.NEEDS_REVIEW,
            value=value,
            raw_value=raw_value,
            evidence=evidence,
        )


class LineItem(BaseModel):
    """One receipt/invoice line. All components optional: datasets differ in
    what they annotate. ``raw`` preserves original annotation strings."""

    model_config = ConfigDict(extra="forbid")

    description: str | None = None
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    line_total: Decimal | None = None
    raw: dict[str, str] = Field(default_factory=dict)

    @field_validator("description")
    @classmethod
    def _non_empty_description(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("description must be non-empty when present")
        return v


class ExtractionMetadata(BaseModel):
    """Provenance and runtime metadata. Deliberately excludes document
    content (privacy): URIs/paths only, never text dumps by default."""

    model_config = ConfigDict(extra="forbid")

    backend: str = Field(min_length=1)
    backend_version: str | None = None
    is_ground_truth: bool = False
    dataset: str | None = None
    dataset_version: str | None = None
    dataset_record_id: str | None = None
    #: Fields the dataset actually annotates. A field outside this list with
    #: status MISSING means "unknown", not "absent" — evaluation must skip it.
    annotated_fields: list[str] | None = None
    source_uris: list[str] = Field(default_factory=list)
    duration_ms: float | None = Field(default=None, ge=0)
    created_at: datetime | None = None
    #: Prompts, decoding config, image sizes, unmapped annotation keys, ...
    extra: dict[str, Any] = Field(default_factory=dict)


#: Canonical field order for extraction fields. Single source of truth for
#: evaluation, routing and review tooling.
FIELD_NAMES: tuple[str, ...] = (
    "supplier_name",
    "supplier_address",
    "invoice_or_receipt_number",
    "document_date",
    "currency",
    "subtotal",
    "tax",
    "service_charge",
    "discount_total",
    "other_adjustments",
    "total",
    "line_items",
)


class ExtractedDocument(BaseModel):
    """Normalized structured representation of one invoice/receipt."""

    model_config = ConfigDict(extra="forbid")

    #: Canonical extraction field names (class-level constant, not a field).
    FIELD_NAMES: ClassVar[tuple[str, ...]] = FIELD_NAMES

    schema_version: str = Field(default=SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    document_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.:\-]+$")
    document_type: DocumentType = DocumentType.UNKNOWN

    supplier_name: FieldValue[str] = Field(default_factory=lambda: FieldValue.missing())
    supplier_address: FieldValue[str] = Field(default_factory=lambda: FieldValue.missing())
    invoice_or_receipt_number: FieldValue[str] = Field(
        default_factory=lambda: FieldValue.missing()
    )
    document_date: FieldValue[date] = Field(default_factory=lambda: FieldValue.missing())
    currency: FieldValue[str] = Field(default_factory=lambda: FieldValue.missing())

    subtotal: FieldValue[Decimal] = Field(default_factory=lambda: FieldValue.missing())
    tax: FieldValue[Decimal] = Field(default_factory=lambda: FieldValue.missing())
    #: Service charge (annotated by CORD as sub_total.service_price).
    service_charge: FieldValue[Decimal] = Field(default_factory=lambda: FieldValue.missing())
    #: Aggregate discount (annotated by CORD as sub_total.discount_price).
    discount_total: FieldValue[Decimal] = Field(default_factory=lambda: FieldValue.missing())
    #: Signed catch-all adjustment (annotated by CORD as sub_total.etc).
    other_adjustments: FieldValue[Decimal] = Field(default_factory=lambda: FieldValue.missing())
    total: FieldValue[Decimal] = Field(default_factory=lambda: FieldValue.missing())

    line_items: FieldValue[list[LineItem]] = Field(default_factory=lambda: FieldValue.missing())

    metadata: ExtractionMetadata
    validation_issues: list[ValidationIssue] = Field(default_factory=list)

    def named_fields(self) -> list[tuple[str, FieldValue[Any]]]:
        """(field_name, FieldValue) pairs in canonical order."""
        return [(name, getattr(self, name)) for name in FIELD_NAMES]


def field_names() -> tuple[str, ...]:
    """Public accessor for the canonical extraction field names."""
    return FIELD_NAMES
