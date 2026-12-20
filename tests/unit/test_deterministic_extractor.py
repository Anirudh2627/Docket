"""Unit tests for the deterministic financial extraction backend."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from app.common.contracts import BoundingBox, IssueCodes
from app.common.normalization import MoneyParsePolicy
from app.extraction.deterministic import (
    DeterministicConfig,
    DeterministicFinancialExtractor,
)
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument, OcrLine, OcrPage, OcrWord


def make_ingested(tmp_path: Path) -> IngestedDocument:
    img = tmp_path / "page.png"
    if not img.exists():
        img.write_bytes(b"fake")
    return IngestedDocument(
        document_id="file:page:test",
        source_path=img,
        source_sha256="0" * 64,
        kind="image",
        file_size_bytes=4,
        page_count=1,
        page_image_paths=(img,),
        page_sizes=((800.0, 1600.0),),
        warnings=(),
        ingest_duration_ms=1.0,
    )


def make_ocr(lines: list[tuple[str, float | None]]) -> OcrDocument:
    out_lines: list[OcrLine] = []
    y = 20.0
    for text, conf in lines:
        if not text.strip():
            y += 30.0
            continue
        x = 20.0
        words: list[OcrWord] = []
        for token in text.split():
            width = max(10.0, len(token) * 9.0)
            box = BoundingBox(left=x, top=y, right=x + width, bottom=y + 22.0)
            words.append(OcrWord(text=token, confidence=conf, box=box))
            x += width + 8.0
        out_lines.append(
            OcrLine(
                text=text,
                confidence=conf,
                box=BoundingBox(left=20.0, top=y, right=x, bottom=y + 22.0),
                words=words,
            )
        )
        y += 34.0
    page = OcrPage(page_number=0, width=800.0, height=1600.0, lines=out_lines)
    return OcrDocument(
        document_id="file:page:test",
        source_uri="page.png",
        engine="stub",
        engine_version="0.0.0",
        pages=[page],
    )


RECEIPT_LINES = [
    ("SYNTHETIC TEST MART SDN BHD", 0.95),
    ("NO.1, JALAN UJIAN 1, TAMAN SINTETIK", 0.9),
    ("81100 JOHOR BAHRU, JOHOR.", 0.9),
    ("RECEIPT NO: ST-2026-000123", 0.9),
    ("DATE: 15/03/2026", 0.92),
    ("SUBTOTAL 37.70", 0.9),
    ("GST 6% 2.26", 0.88),
    ("TOTAL RM 39.96", 0.93),
    ("CASH 50.00", 0.9),
    ("CHANGE 10.04", 0.9),
]


def extract(lines, tmp_path, *, config=None):
    ex = DeterministicFinancialExtractor(config)
    return ex.extract(make_ingested(tmp_path), make_ocr(lines))


def test_standard_receipt_fields_and_provenance(tmp_path: Path):
    out = extract(RECEIPT_LINES, tmp_path)
    doc = out.document
    assert doc.supplier_name.value == "SYNTHETIC TEST MART SDN BHD"
    assert "JALAN UJIAN" in (doc.supplier_address.value or "")
    assert doc.invoice_or_receipt_number.value == "ST-2026-000123"
    assert doc.document_date.value == date(2026, 3, 15)
    assert doc.subtotal.value == Decimal("37.70")
    assert doc.tax.value == Decimal("2.26")
    assert doc.total.value == Decimal("39.96")
    assert doc.currency.value == "MYR"
    ev = doc.total.evidence
    assert ev is not None
    assert ev.source_type == "deterministic"
    assert ev.evidence_found is True
    assert ev.bounding_boxes
    assert ev.ocr_confidence == 0.93
    assert doc.metadata.backend == "deterministic"
    assert out.diagnostics["candidates"]["total"]


def test_cash_and_change_are_excluded_from_total(tmp_path: Path):
    lines = [
        ("SHOP", 0.9),
        ("TOTAL 50.000", 0.9),
        ("CASH 100.000", 0.9),
        ("CHANGE 50.000", 0.9),
    ]
    cfg = DeterministicConfig(money_policy=MoneyParsePolicy.zero_decimal("IDR"))
    out = extract(lines, tmp_path, config=cfg)
    assert out.document.total.value == Decimal("50000")
    assert out.document.currency.value is None
    kinds = {item["kind"] for item in out.diagnostics["excluded_amount_lines"]}
    assert kinds == {"cash", "change"}


def test_idr_separators_and_currency(tmp_path: Path):
    lines = [("SHOP", 0.9), ("TOTAL Rp 58.000", 0.9)]
    cfg = DeterministicConfig(money_policy=MoneyParsePolicy.zero_decimal("IDR"))
    out = extract(lines, tmp_path, config=cfg)
    assert out.document.total.value == Decimal("58000")
    assert out.document.currency.value == "IDR"
    assert out.document.total.raw_value == "58.000"


def test_negative_discount_and_negative_total(tmp_path: Path):
    lines = [
        ("SUBTOTAL 100.00", 0.9),
        ("DISCOUNT -5.00", 0.9),
        ("TOTAL -10.00", 0.9),
    ]
    out = extract(lines, tmp_path)
    assert out.document.discount_total.value == Decimal("-5.00")
    assert out.document.total.value == Decimal("-10.00")


def test_ambiguous_currency_is_not_guessed(tmp_path: Path):
    lines = [("SHOP", 0.9), ("TOTAL $ 10.00", 0.9)]
    out = extract(lines, tmp_path)
    assert out.document.total.value == Decimal("10.00")
    assert out.document.currency.status.value == "missing"
    assert IssueCodes.AMBIGUOUS_CURRENCY in {i.code for i in out.document.validation_issues}


def test_conflicting_currency_tokens_leave_currency_missing(tmp_path: Path):
    lines = [("TOTAL RM 10.00", 0.9), ("PAID USD 5.00", 0.9)]
    out = extract(lines, tmp_path)
    assert out.document.currency.status.value == "missing"
    assert any(
        i.code == IssueCodes.AMBIGUOUS_CURRENCY and i.severity.value == "warning"
        for i in out.document.validation_issues
    )


def test_label_and_amount_on_next_line_preserves_both_boxes(tmp_path: Path):
    lines = [("SHOP", 0.9), ("TOTAL", 0.9), ("39.96", 0.9)]
    out = extract(lines, tmp_path)
    assert out.document.total.value == Decimal("39.96")
    ev = out.document.total.evidence
    assert ev is not None
    assert "->" in (ev.locator or "")
    assert len(ev.bounding_boxes) == 2
    assert "TOTAL" in (ev.source_text or "") and "39.96" in (ev.source_text or "")


def test_ambiguous_amount_goes_to_needs_review(tmp_path: Path):
    lines = [("SHOP", 0.9), ("TOTAL 12,34", 0.9)]
    out = extract(lines, tmp_path)
    assert out.document.total.status.value == "needs_review"
    assert out.document.total.value == Decimal("12.34")
    assert IssueCodes.AMBIGUOUS_AMOUNT in {i.code for i in out.document.validation_issues}
    assert out.document.total.evidence is not None
    assert out.document.total.evidence.review_reason == "ambiguous_amount"


def test_conflicting_totals_keep_best_and_alternatives(tmp_path: Path):
    lines = [("TOTAL 10.00", 0.9), ("TOTAL 20.00", 0.9)]
    out = extract(lines, tmp_path)
    total = out.document.total
    assert total.value in (Decimal("10.00"), Decimal("20.00"))
    assert total.evidence is not None
    assert total.evidence.alternatives
    alt_values = {a["value"] for a in total.evidence.alternatives}
    assert {str(total.value), next(iter(alt_values))} == {"10.00", "20.00"}


def test_unparseable_total_is_flagged_not_guessed(tmp_path: Path):
    lines = [("SHOP", 0.9), ("TOTAL 39.96.00", 0.9)]
    out = extract(lines, tmp_path)
    assert out.document.total.status.value == "missing"
    assert any(
        i.field == "total"
        and i.code == IssueCodes.UNPARSEABLE_AMOUNT
        and i.severity.value == "error"
        for i in out.document.validation_issues
    )


def test_no_evidence_means_missing_fields(tmp_path: Path):
    out = extract([("HELLO WORLD", 0.9)], tmp_path)
    doc = out.document
    for name in (
        "subtotal",
        "tax",
        "total",
        "currency",
        "invoice_or_receipt_number",
        "document_date",
    ):
        assert getattr(doc, name).status.value == "missing"
    assert doc.supplier_name.value == "HELLO WORLD"


def test_empty_ocr_emits_warning(tmp_path: Path):
    out = extract([], tmp_path)
    codes = [i.code for i in out.document.validation_issues]
    assert IssueCodes.EMPTY_OCR_OUTPUT in codes
    assert out.document.total.status.value == "missing"


def test_date_ambiguity_warning_and_alternatives(tmp_path: Path):
    lines = [("DATE 03/08/2026", 0.9), ("DATE 04/09/2026", 0.9)]
    out = extract(lines, tmp_path)
    assert out.document.document_date.status.value == "needs_review"
    assert IssueCodes.AMBIGUOUS_DATE in {i.code for i in out.document.validation_issues}
    assert out.document.document_date.evidence is not None
    assert out.document.document_date.evidence.alternatives


def test_config_validation():
    import pytest

    with pytest.raises(ValueError):
        DeterministicConfig(supplier_top_lines=0).validate()
    with pytest.raises(ValueError):
        DeterministicConfig(address_window=-1).validate()
