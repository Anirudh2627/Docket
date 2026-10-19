"""Unit tests for the rule-based extractor.

OCR input is hand-built via the deterministic StubOcrEngine — no binary, no
network, no model. Assertions cover the documented selection rules, the
documented traps, evidence preservation, and honest MISSING behavior.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from app.common.contracts import DocumentType, FieldStatus, IssueCodes, IssueSeverity
from app.common.normalization import MoneyParsePolicy
from app.extraction.base import get_extractor
from app.extraction.rule_based import RuleBasedConfig, RuleBasedExtractor
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument, run_ocr
from tests.conftest import StubOcrEngine

FULL_RECEIPT = [
    ("SYNTHETIC TEST MART SDN BHD", 0.97),
    ("NO.1, JALAN UJIAN 1, TAMAN SINTETIK", 0.95),
    ("81100 JOHOR BAHRU, JOHOR.", 0.93),
    ("RECEIPT NO: ST-2026-000123", 0.96),
    ("DATE: 15/03/2026", 0.98),
    ("CASHIER: ALIA", 0.90),
    ("2 x NASI GORENG 24.00", 0.88),
    ("1 x ICE LEMON TEA 8.50", 0.87),
    ("1 x ROTI BAKAR 5.20", 0.85),
    ("SUBTOTAL 37.70", 0.96),
    ("GST 6% 2.26", 0.94),
    ("TOTAL RM 39.96", 0.97),
    ("CASH 50.00", 0.92),
    ("CHANGE 10.04", 0.92),
    ("TERIMA KASIH", 0.80),
]


def make_ingested(tmp_path: Path, doc_id: str = "file:t:000000000000") -> IngestedDocument:
    src = tmp_path / "doc.png"
    if not src.exists():
        src.write_bytes(b"fake")
    return IngestedDocument(
        document_id=doc_id,
        source_path=src,
        source_sha256="0" * 64,
        kind="image",
        file_size_bytes=4,
        page_count=1,
        page_image_paths=(src,),
        page_sizes=((800, 1600),),
        warnings=(),
        ingest_duration_ms=1.0,
    )


def ocr_of(lines: list[tuple[str, float | None]], tmp_path: Path) -> OcrDocument:
    from PIL import Image

    img = tmp_path / "stub_page.png"
    if not img.exists():
        Image.new("RGB", (800, 1600), "white").save(img, format="PNG")
    engine = StubOcrEngine(pages=[lines])
    return run_ocr(
        engine, document_id="file:t:0", source_path=img, page_image_paths=[img]
    )


def extract(lines: list[tuple[str, float | None]], tmp_path: Path, **cfg):
    ocr = ocr_of(lines, tmp_path)
    ing = make_ingested(tmp_path)
    extractor = RuleBasedExtractor(RuleBasedConfig(**cfg) if cfg else None)
    return extractor.extract(ing, ocr)


class TestHappyPath:
    def test_all_core_fields(self, tmp_path: Path):
        out = extract(FULL_RECEIPT, tmp_path)
        doc = out.document
        assert doc.supplier_name.value == "SYNTHETIC TEST MART SDN BHD"
        assert doc.supplier_name.status is FieldStatus.EXTRACTED  # not yet validated
        assert doc.supplier_address.value == (
            "NO.1, JALAN UJIAN 1, TAMAN SINTETIK 81100 JOHOR BAHRU, JOHOR."
        )
        assert doc.invoice_or_receipt_number.value == "ST-2026-000123"
        assert doc.document_date.value == date(2026, 3, 15)
        assert doc.subtotal.value == Decimal("37.70")
        assert doc.tax.value == Decimal("2.26")  # percent token skipped
        assert doc.total.value == Decimal("39.96")
        assert doc.currency.value == "MYR"  # from "RM" on the total line
        assert doc.document_type is DocumentType.RECEIPT

    def test_arithmetic_is_consistent_in_fixture(self, tmp_path: Path):
        doc = extract(FULL_RECEIPT, tmp_path).document
        assert doc.subtotal.value + doc.tax.value == doc.total.value

    def test_line_items_not_attempted(self, tmp_path: Path):
        # Documented baseline limitation: stays MISSING, never guessed.
        doc = extract(FULL_RECEIPT, tmp_path).document
        assert doc.line_items.status is FieldStatus.MISSING

    def test_evidence_preserved(self, tmp_path: Path):
        doc = extract(FULL_RECEIPT, tmp_path).document
        ev = doc.total.evidence
        assert ev is not None
        assert ev.method == "rule_based:v0.1.0"
        assert ev.source_text == "39.96"  # the amount slice of the line
        assert ev.locator == "p0:l11"
        assert ev.ocr_confidence == pytest.approx(0.97)
        assert len(ev.bounding_boxes) == 1 and ev.bounding_boxes[0].page == 0
        assert doc.total.raw_value == "39.96"

    def test_diagnostics_candidates(self, tmp_path: Path):
        out = extract(FULL_RECEIPT, tmp_path)
        cands = out.diagnostics["candidates"]["total"]
        assert any(c["raw"] == "39.96" and c["ok"] for c in cands)
        # The subtotal line must NOT appear as a total candidate.
        assert all("37.70" not in c["raw"] for c in cands)

    def test_metadata(self, tmp_path: Path):
        doc = extract(FULL_RECEIPT, tmp_path).document
        m = doc.metadata
        assert m.backend == "rule_based" and m.backend_version == "0.1.0"
        assert m.is_ground_truth is False
        assert m.duration_ms is not None and m.duration_ms >= 0
        assert m.extra["ocr_engine"] == "stub"
        assert m.extra["money_policy"]["decimal_separator"] is None  # auto policy default


class TestTraps:
    def test_tax_invoice_is_not_a_tax_amount(self, tmp_path: Path):
        lines = [
            ("SHOP NAME LLC", 0.9),
            ("TAX INVOICE #123", 0.9),
            ("TOTAL 45.00", 0.9),
        ]
        doc = extract(lines, tmp_path).document
        assert doc.tax.status is FieldStatus.MISSING
        assert doc.invoice_or_receipt_number.value == "123"
        assert doc.total.value == Decimal("45.00")

    def test_percent_only_tax_line_yields_missing(self, tmp_path: Path):
        lines = [("TOTAL 106.00", 0.9), ("GST 6%", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.tax.status is FieldStatus.MISSING

    def test_sub_total_line_is_not_total(self, tmp_path: Path):
        lines = [("SUB TOTAL 37.70", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.subtotal.value == Decimal("37.70")
        assert doc.total.status is FieldStatus.MISSING

    def test_strong_total_keyword_wins_over_earlier_plain(self, tmp_path: Path):
        lines = [
            ("TOTAL 100.00", 0.9),
            ("GRAND TOTAL 120.00", 0.9),
        ]
        doc = extract(lines, tmp_path).document
        assert doc.total.value == Decimal("120.00")

    def test_strong_total_wins_even_when_plain_comes_later(self, tmp_path: Path):
        # Documented rule: last STRONG candidate beats last plain candidate.
        lines = [
            ("GRAND TOTAL 120.00", 0.9),
            ("TOTAL 100.00", 0.9),
        ]
        doc = extract(lines, tmp_path).document
        assert doc.total.value == Decimal("120.00")

    def test_last_total_line_wins(self, tmp_path: Path):
        # Common receipt layout: interim "TOTAL" then final "TOTAL DUE".
        lines = [("TOTAL 10.00", 0.9), ("ROUNDING", 0.9), ("TOTAL DUE 10.05", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.total.value == Decimal("10.05")

    def test_unparseable_amount_kept_as_invalid(self, tmp_path: Path):
        lines = [("TOTAL 12.34.56", 0.4)]
        doc = extract(lines, tmp_path).document
        assert doc.total.status is FieldStatus.EXTRACTED_INVALID
        assert doc.total.raw_value == "12.34.56"
        assert doc.total.value is None
        codes = {(i.field, i.code) for i in doc.validation_issues}
        assert ("total", IssueCodes.UNPARSEABLE_AMOUNT) in codes

    def test_keyword_without_amount_is_not_a_candidate(self, tmp_path: Path):
        doc = extract([("TOTAL", 0.9), ("THANK YOU", 0.9)], tmp_path).document
        assert doc.total.status is FieldStatus.MISSING

    def test_receipt_number_needs_digit(self, tmp_path: Path):
        lines = [("RECEIPT NO: ABCDEF", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.invoice_or_receipt_number.status is FieldStatus.MISSING
        warns = [i for i in doc.validation_issues if i.code == IssueCodes.SCHEMA_VALIDATION]
        assert len(warns) == 1 and warns[0].severity is IssueSeverity.WARNING


class TestDates:
    def test_keyword_line_preferred(self, tmp_path: Path):
        lines = [
            ("WELCOME", 0.9),
            ("2026-01-02", 0.9),          # first date in reading order
            ("DATE: 15/03/2026", 0.9),     # keyword line wins
        ]
        doc = extract(lines, tmp_path).document
        assert doc.document_date.value == date(2026, 3, 15)
        # Two distinct dates -> ambiguity warning recorded.
        amb = [i for i in doc.validation_issues if i.code == IssueCodes.AMBIGUOUS_DATE]
        assert len(amb) >= 1

    def test_no_dates_at_all(self, tmp_path: Path):
        doc = extract([("JUST TEXT", 0.9)], tmp_path).document
        assert doc.document_date.status is FieldStatus.MISSING
        assert not [i for i in doc.validation_issues if i.field == "document_date"]

    def test_date_shaped_but_unparseable(self, tmp_path: Path):
        lines = [("DATE: 99/99/9999", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.document_date.status is FieldStatus.MISSING
        warns = [i for i in doc.validation_issues if i.code == IssueCodes.UNPARSEABLE_DATE]
        assert len(warns) == 1 and warns[0].severity is IssueSeverity.WARNING


class TestCurrency:
    def test_dollar_ambiguous_never_guessed(self, tmp_path: Path):
        lines = [("TOTAL $45.00", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.total.value == Decimal("45.00")
        assert doc.currency.status is FieldStatus.MISSING
        warns = [i for i in doc.validation_issues if i.code == IssueCodes.AMBIGUOUS_CURRENCY]
        assert len(warns) == 1

    def test_rp_resolves_to_idr(self, tmp_path: Path):
        lines = [("TOTAL Rp 45.000", 0.9)]
        doc = extract(
            lines, tmp_path, money_policy=MoneyParsePolicy.zero_decimal("IDR")
        ).document
        assert doc.total.value == Decimal("45000")
        assert doc.currency.value == "IDR"

    def test_conflicting_symbols_stay_missing(self, tmp_path: Path):
        # Both amounts parse under the default (auto) policy; the conflict is
        # between the detected currency symbols Rp (IDR) and RM (MYR).
        lines = [("SUBTOTAL Rp 40.00", 0.9), ("TOTAL RM 45.00", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.currency.status is FieldStatus.MISSING
        warns = [i for i in doc.validation_issues if i.code == IssueCodes.AMBIGUOUS_CURRENCY]
        assert len(warns) == 1


class TestSupplierFallbacks:
    def test_fallback_to_alphabetic_first_line(self, tmp_path: Path):
        lines = [
            ("KEDAI MAKAN SEDAP", 0.9),  # no company suffix
            ("123 456", 0.9),
        ]
        doc = extract(lines, tmp_path).document
        assert doc.supplier_name.value == "KEDAI MAKAN SEDAP"

    def test_numeric_first_lines_rejected(self, tmp_path: Path):
        lines = [("123456", 0.9), ("99.99 88.88", 0.9)]
        doc = extract(lines, tmp_path).document
        assert doc.supplier_name.status is FieldStatus.MISSING

    def test_keyword_lines_not_chosen_as_supplier(self, tmp_path: Path):
        lines = [
            ("DATE: 15/03/2026", 0.9),
            ("INVOICE NO: AB-1", 0.9),
            ("CAFE EXAMPLE", 0.9),
        ]
        doc = extract(lines, tmp_path).document
        assert doc.supplier_name.value == "CAFE EXAMPLE"


class TestAddressBlock:
    def test_contact_line_breaks_address_block(self, tmp_path: Path):
        lines = [
            ("SYNTHETIC MART SDN BHD", 0.95),
            ("NO.1, JALAN UJIAN 1, TAMAN SINTETIK", 0.95),
            ("81100 JOHOR BAHRU, JOHOR.", 0.93),
            ("TEL: 07-123 4567", 0.95),
        ]
        doc = extract(lines, tmp_path).document
        assert doc.supplier_address.value == (
            "NO.1, JALAN UJIAN 1, TAMAN SINTETIK 81100 JOHOR BAHRU, JOHOR."
        )

    def test_currency_token_keeps_original_case(self, tmp_path: Path):
        lines = [("TOTAL RM 39.96", 0.97)]
        doc = extract(lines, tmp_path).document
        assert doc.currency.value == "MYR"
        assert doc.currency.raw_value == "RM"
        assert doc.currency.evidence.source_text == "RM"


class TestEmptyAndApi:
    def test_empty_ocr(self, tmp_path: Path):
        out = extract([], tmp_path)
        doc = out.document
        for name in doc.FIELD_NAMES:
            assert getattr(doc, name).status is FieldStatus.MISSING, name
        codes = [i.code for i in doc.validation_issues]
        assert IssueCodes.EMPTY_OCR_OUTPUT in codes

    def test_requires_ocr(self, tmp_path: Path):
        with pytest.raises(ValueError, match="requires an OCR document"):
            RuleBasedExtractor().extract(make_ingested(tmp_path), None)

    def test_registry(self):
        e = get_extractor("rule_based")
        assert isinstance(e, RuleBasedExtractor)
        with pytest.raises(ValueError, match="unknown extractor"):
            get_extractor("gpt-magic")
