"""Unit tests for app.common.contracts (data contracts / schema)."""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.common.contracts import (
    FIELD_NAMES,
    SCHEMA_VERSION,
    BoundingBox,
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldEvidence,
    FieldStatus,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    LineItem,
    ValidationIssue,
    field_names,
)


def make_doc(**overrides) -> ExtractedDocument:
    base = {
        "document_id": "sroie:X51005204001",
        "document_type": DocumentType.RECEIPT,
        "metadata": ExtractionMetadata(backend="test"),
    }
    base.update(overrides)
    return ExtractedDocument(**base)


class TestFieldValueCoherence:
    def test_missing_rejects_typed_value(self):
        with pytest.raises(ValidationError, match="must not carry a typed value"):
            FieldValue[str](status=FieldStatus.MISSING, value="x")

    def test_unreadable_rejects_typed_value(self):
        with pytest.raises(ValidationError):
            FieldValue[str](status=FieldStatus.UNREADABLE, value="x", raw_value="??")

    def test_extracted_requires_value(self):
        with pytest.raises(ValidationError, match="requires a typed value"):
            FieldValue[str](status=FieldStatus.EXTRACTED)

    def test_validated_requires_value(self):
        with pytest.raises(ValidationError):
            FieldValue[Decimal](status=FieldStatus.VALIDATED)

    def test_extracted_invalid_requires_raw_value(self):
        with pytest.raises(ValidationError, match="requires the rejected raw_value"):
            FieldValue[date](status=FieldStatus.EXTRACTED_INVALID)

    def test_extracted_invalid_rejects_typed_value(self):
        with pytest.raises(ValidationError):
            FieldValue[Decimal](
                status=FieldStatus.EXTRACTED_INVALID, value=Decimal(1), raw_value="x"
            )

    def test_needs_review_allows_value_absent(self):
        fv = FieldValue[str].needs_review(raw_value="maybe")
        assert fv.status is FieldStatus.NEEDS_REVIEW and fv.value is None

    def test_missing_allows_raw_evidence(self):
        # e.g. GT annotated the field as empty string on the document.
        fv = FieldValue[str].missing(
            evidence=FieldEvidence(method="gt_annotation", locator="company")
        )
        assert fv.status is FieldStatus.MISSING

    def test_extra_keys_forbidden(self):
        with pytest.raises(ValidationError):
            FieldValue[str](status=FieldStatus.MISSING, confidence=0.9)  # type: ignore[call-arg]


class TestSerialization:
    def test_decimal_is_exact_through_json_roundtrip(self):
        doc = make_doc(
            total=FieldValue[Decimal].validated(Decimal("9.00"), raw_value="9.00"),
            subtotal=FieldValue[Decimal].validated(Decimal("1234.56")),
        )
        j = doc.model_dump_json()
        assert '"9.00"' in j  # serialized as exact string, not 9.0 float
        doc2 = ExtractedDocument.model_validate_json(j)
        assert doc2 == doc
        assert isinstance(doc2.total.value, Decimal)
        assert doc2.total.value.as_tuple() == Decimal("9.00").as_tuple()

    def test_date_serializes_iso(self):
        doc = make_doc(document_date=FieldValue[date].validated(date(2018, 12, 25)))
        assert '"2018-12-25"' in doc.model_dump_json()

    def test_line_items_roundtrip(self):
        items = [
            LineItem(
                description="Ice Tea",
                quantity=Decimal("2"),
                line_total=Decimal("36000"),
                raw={"nm": "Ice Tea", "cnt": "2 x", "price": "36,000"},
            )
        ]
        doc = make_doc(line_items=FieldValue[list[LineItem]].validated(items))
        doc2 = ExtractedDocument.model_validate_json(doc.model_dump_json())
        assert doc2 == doc
        assert doc2.line_items.value is not None
        assert doc2.line_items.value[0].quantity == Decimal("2")

    def test_schema_version_recorded(self):
        assert make_doc().schema_version == SCHEMA_VERSION

    def test_extra_document_keys_forbidden(self):
        with pytest.raises(ValidationError):
            make_doc(surprise="nope")

    def test_bad_document_id_pattern(self):
        with pytest.raises(ValidationError):
            make_doc(document_id="bad id with spaces")

    def test_validation_issue_roundtrip(self):
        issue = ValidationIssue(
            field="total",
            code=IssueCodes.AMBIGUOUS_AMOUNT,
            message="separator role inferred",
            severity=IssueSeverity.WARNING,
        )
        doc = make_doc(validation_issues=[issue])
        doc2 = ExtractedDocument.model_validate_json(doc.model_dump_json())
        assert doc2.validation_issues == [issue]

    def test_issue_code_pattern_enforced(self):
        with pytest.raises(ValidationError):
            ValidationIssue(code="Bad Code", message="x")


class TestDocumentStructure:
    def test_defaults_are_missing(self):
        doc = make_doc()
        for name in FIELD_NAMES:
            fv = getattr(doc, name)
            assert fv.status is FieldStatus.MISSING, name
            assert fv.value is None, name

    def test_field_names_consistency(self):
        # FIELD_NAMES must exactly match the FieldValue-typed model fields.
        fv_fields = {
            name
            for name, f in ExtractedDocument.model_fields.items()
            if "FieldValue" in str(f.annotation)
        }
        assert set(FIELD_NAMES) == fv_fields
        assert field_names() == FIELD_NAMES

    def test_named_fields_order(self):
        doc = make_doc()
        assert [name for name, _ in doc.named_fields()] == list(FIELD_NAMES)

    def test_bounding_box_validation(self):
        with pytest.raises(ValidationError):
            BoundingBox(left=10, top=0, right=5, bottom=5)
        with pytest.raises(ValidationError):
            BoundingBox(left=0, top=0, right=1.5, bottom=0.5, space="normalized")
        box = BoundingBox(left=1, top=2, right=3, bottom=4)
        assert box.page == 0 and box.space == "pixel"

    def test_metadata_rejects_negative_duration(self):
        with pytest.raises(ValidationError):
            ExtractionMetadata(backend="test", duration_ms=-1)

    def test_metadata_defaults(self):
        m = ExtractionMetadata(backend="test")
        assert m.is_ground_truth is False
        assert m.annotated_fields is None
        assert m.extra == {}

    def test_empty_description_rejected(self):
        with pytest.raises(ValidationError):
            LineItem(description="   ")

    def test_jsonl_dump_is_single_line(self):
        line = make_doc().model_dump_json()
        assert "\n" not in line


class TestMissingWithRaw:
    def test_missing_may_record_empty_raw(self):
        # GT annotated the field as an empty string: MISSING + raw preserved.
        fv = FieldValue[str].missing(raw_value="")
        assert fv.status is FieldStatus.MISSING and fv.raw_value == "" and fv.value is None
