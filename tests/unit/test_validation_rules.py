"""Unit tests for business validation rules (app/validation/rules.py)."""

from datetime import date
from decimal import Decimal

import pytest

from app.common.contracts import (
    DocumentType,
    ExtractedDocument,
    ExtractionMetadata,
    FieldStatus,
    FieldValue,
    IssueCodes,
    IssueSeverity,
    ValidationIssue,
)
from app.validation.rules import ValidationConfig, validate_extraction

TODAY = date(2026, 10, 16)


def make_doc(**fields) -> ExtractedDocument:
    base = {
        "document_id": "file:t:000000000000",
        "document_type": DocumentType.RECEIPT,
        "metadata": ExtractionMetadata(backend="test"),
    }
    base.update(fields)
    return ExtractedDocument(**base)


def money(v: str) -> FieldValue[Decimal]:
    return FieldValue[Decimal].extracted(Decimal(v), raw_value=v)


def codes(doc: ExtractedDocument) -> list[str]:
    return [i.code for i in doc.validation_issues]


def severities(doc: ExtractedDocument, code: str) -> list[IssueSeverity]:
    return [i.severity for i in doc.validation_issues if i.code == code]


class TestArithmetic:
    def test_consistent_receipt_promotes_to_validated(self):
        doc = make_doc(subtotal=money("37.70"), tax=money("2.26"), total=money("39.96"))
        out = validate_extraction(doc, today=TODAY)
        assert out.subtotal.status is FieldStatus.VALIDATED
        assert out.tax.status is FieldStatus.VALIDATED
        assert out.total.status is FieldStatus.VALIDATED
        assert IssueCodes.ARITHMETIC_MISMATCH not in codes(out)

    def test_cord_identity_with_service_and_adjustments(self):
        # Verified real-sample identity: subtotal + service + tax + etc == total
        doc = make_doc(
            subtotal=money("1346000"),
            service_charge=money("100950"),
            tax=money("144695"),
            other_adjustments=money("-45"),
            total=money("1591600"),
        )
        out = validate_extraction(doc, ValidationConfig(), today=TODAY)
        assert out.total.status is FieldStatus.VALIDATED
        assert IssueCodes.ARITHMETIC_MISMATCH not in codes(out)

    def test_discount_deducts(self):
        doc = make_doc(
            subtotal=money("100.00"),
            discount_total=money("10.00"),
            tax=money("5.00"),
            total=money("95.00"),
        )
        out = validate_extraction(doc, today=TODAY)
        assert out.total.status is FieldStatus.VALIDATED

    def test_mismatch_blocks_promotion_and_flags_error(self):
        doc = make_doc(subtotal=money("37.70"), tax=money("2.26"), total=money("45.00"))
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.ARITHMETIC_MISMATCH in codes(out)
        assert IssueSeverity.ERROR in severities(out, IssueCodes.ARITHMETIC_MISMATCH)
        # Involved money fields stay EXTRACTED (blocked); unrelated promote.
        assert out.total.status is FieldStatus.EXTRACTED
        assert out.subtotal.status is FieldStatus.EXTRACTED
        assert out.tax.status is FieldStatus.EXTRACTED

    def test_unrelated_field_still_promotes_on_mismatch(self):
        doc = make_doc(
            supplier_name=FieldValue[str].extracted("SHOP"),
            subtotal=money("10.00"),
            tax=money("1.00"),
            total=money("99.00"),
        )
        out = validate_extraction(doc, today=TODAY)
        assert out.supplier_name.status is FieldStatus.VALIDATED
        assert out.total.status is FieldStatus.EXTRACTED

    def test_absolute_tolerance_configurable(self):
        doc = make_doc(subtotal=money("10.00"), tax=money("1.00"), total=money("11.05"))
        # residual 0.05: fails default tolerance (0.01) ...
        strict = validate_extraction(doc, ValidationConfig(), today=TODAY)
        assert IssueCodes.ARITHMETIC_MISMATCH in codes(strict)
        # ... passes an explicitly looser tolerance (0.10).
        lenient = validate_extraction(
            doc, ValidationConfig(arithmetic_tolerance_abs=Decimal("0.10")), today=TODAY
        )
        assert IssueCodes.ARITHMETIC_MISMATCH not in codes(lenient)
        # A tiny residual passes the default tolerance.
        tiny = make_doc(subtotal=money("10.00"), tax=money("1.00"), total=money("11.005"))
        out = validate_extraction(tiny, ValidationConfig(), today=TODAY)
        assert IssueCodes.ARITHMETIC_MISMATCH not in codes(out)

    def test_relative_tolerance(self):
        doc = make_doc(subtotal=money("1000.00"), total=money("1002.00"))
        # residual 2.00 > 0.01 abs but < 0.5% of total
        out = validate_extraction(
            doc,
            ValidationConfig(arithmetic_tolerance_rel=Decimal("0.005")),
            today=TODAY,
        )
        # Only subtotal known and residual positive -> UNVERIFIED warning path
        assert IssueCodes.ARITHMETIC_MISMATCH not in codes(out)

    def test_subtotal_only_residual_is_unverified_warning(self):
        # Tax was not extracted: a positive residual is NOT proof of error.
        doc = make_doc(subtotal=money("37.70"), total=money("39.96"))
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.ARITHMETIC_UNVERIFIED in codes(out)
        assert severities(out, IssueCodes.ARITHMETIC_UNVERIFIED) == [IssueSeverity.WARNING]
        assert IssueCodes.ARITHMETIC_MISMATCH not in codes(out)
        # Warning does not block promotion (routing decides on warnings).
        assert out.total.status is FieldStatus.VALIDATED

    def test_subtotal_only_negative_residual_is_error(self):
        # total < subtotal with nothing to explain it: that IS inconsistent.
        doc = make_doc(subtotal=money("50.00"), total=money("39.96"))
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.ARITHMETIC_MISMATCH in codes(out)

    def test_unmapped_components_downgrade_to_unverified(self):
        # CORD documents carrying othersvc_price: identity known-incomplete.
        doc = make_doc(
            subtotal=money("50000"),
            tax=money("5000"),
            total=money("60000"),
            metadata=ExtractionMetadata(
                backend="cord_gt_adapter",
                extra={"unmapped_sub_total": {"othersvc_price": "5,000"}},
            ),
        )
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.ARITHMETIC_MISMATCH not in codes(out)
        assert IssueCodes.ARITHMETIC_UNVERIFIED in codes(out)

    def test_total_only_no_check_invented(self):
        doc = make_doc(total=money("39.96"))
        out = validate_extraction(doc, today=TODAY)
        assert out.total.status is FieldStatus.VALIDATED
        assert codes(out) == []


class TestWarnings:
    def test_negative_total_warns(self):
        doc = make_doc(total=money("-5.00"))
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.NEGATIVE_AMOUNT in codes(out)
        assert severities(out, IssueCodes.NEGATIVE_AMOUNT) == [IssueSeverity.WARNING]

    def test_negative_other_adjustments_are_legitimate(self):
        doc = make_doc(other_adjustments=money("-45"))
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.NEGATIVE_AMOUNT not in codes(out)

    def test_future_date_warns(self):
        doc = make_doc(
            document_date=FieldValue[date].extracted(date(2027, 1, 1)),
        )
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.FUTURE_DATE in codes(out)

    def test_future_within_grace_ok(self):
        doc = make_doc(document_date=FieldValue[date].extracted(TODAY))
        out = validate_extraction(doc, today=TODAY)
        assert IssueCodes.FUTURE_DATE not in codes(out)
        doc2 = make_doc(
            document_date=FieldValue[date].extracted(date(2026, 11, 1)),
        )
        out2 = validate_extraction(doc2, ValidationConfig(future_date_grace_days=30), today=TODAY)
        assert IssueCodes.FUTURE_DATE not in codes(out2)

    def test_warnings_disableable(self):
        doc = make_doc(
            total=money("-5.00"),
            document_date=FieldValue[date].extracted(date(2030, 1, 1)),
        )
        cfg = ValidationConfig(flag_negative_amounts=False, flag_future_dates=False)
        out = validate_extraction(doc, cfg, today=TODAY)
        assert codes(out) == []


class TestInvariants:
    def test_values_never_modified(self):
        doc = make_doc(
            subtotal=money("37.70"), tax=money("2.26"), total=money("99.99")  # mismatch
        )
        out = validate_extraction(doc, today=TODAY)
        # Even on mismatch the total is NOT rewritten to force agreement.
        assert out.total.value == Decimal("99.99")
        assert out.total.raw_value == "99.99"
        assert out.subtotal.value == Decimal("37.70")

    def test_input_document_untouched(self):
        doc = make_doc(subtotal=money("37.70"), tax=money("2.26"), total=money("39.96"))
        before = doc.model_dump_json()
        validate_extraction(doc, today=TODAY)
        assert doc.model_dump_json() == before

    def test_missing_and_invalid_fields_untouched(self):
        doc = make_doc(
            supplier_name=FieldValue[str].missing(),
            document_date=FieldValue[date].invalid("99/99/9999"),
        )
        out = validate_extraction(doc, today=TODAY)
        assert out.supplier_name.status is FieldStatus.MISSING
        assert out.document_date.status is FieldStatus.EXTRACTED_INVALID
        assert out.document_date.raw_value == "99/99/9999"

    def test_existing_issues_preserved_and_blocking(self):
        pre = ValidationIssue(
            field="total",
            code=IssueCodes.UNPARSEABLE_AMOUNT,
            message="from extractor",
            severity=IssueSeverity.ERROR,
        )
        doc = make_doc(total=money("39.96"), validation_issues=[pre])
        out = validate_extraction(doc, today=TODAY)
        assert out.validation_issues[0] is not None
        assert IssueCodes.UNPARSEABLE_AMOUNT in codes(out)
        # The pre-existing error issue on 'total' blocks promotion.
        assert out.total.status is FieldStatus.EXTRACTED

    def test_idempotent_on_validated_documents(self):
        doc = make_doc(
            total=FieldValue[Decimal].validated(Decimal("39.96")),
            metadata=ExtractionMetadata(backend="gt", is_ground_truth=True),
        )
        out = validate_extraction(doc, today=TODAY)
        assert out.total.status is FieldStatus.VALIDATED
        assert out.model_dump() == doc.model_dump()

    def test_bad_config_rejected(self):
        with pytest.raises(ValueError):
            validate_extraction(
                make_doc(), ValidationConfig(arithmetic_tolerance_abs=Decimal("-1")), today=TODAY
            )
