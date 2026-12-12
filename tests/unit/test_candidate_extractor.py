"""Candidate extractor: scoring, selection, and honest empty results."""

from __future__ import annotations

from pathlib import Path

from app.common.contracts import BoundingBox
from app.extraction.candidate import CandidateExtractor
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument, OcrLine, OcrPage


def _line(text: str, y: float, conf: float | None = 0.9, width: int = 600) -> OcrLine:
    w = min(10.0 * len(text), width - 20)
    return OcrLine(
        text=text,
        confidence=conf,
        box=BoundingBox(left=20.0, top=y, right=20.0 + w, bottom=y + 20.0,
                        page=0, space="pixel"),
    )


def _ocr(lines: list[OcrLine], width: int = 600, height: int = 800) -> OcrDocument:
    return OcrDocument(
        document_id="doc:1",
        source_uri="doc.jpg",
        engine="stub",
        engine_version="0.0.0",
        pages=[OcrPage(page_number=0, width=float(width), height=float(height), lines=lines)],
    )


def _ingested() -> IngestedDocument:
    return IngestedDocument(
        document_id="doc:1",
        source_path=Path("doc.jpg"),
        source_sha256="0" * 64,
        kind="image",
        file_size_bytes=1,
        page_count=1,
        page_image_paths=(Path("doc.jpg"),),
        page_sizes=((600, 800),),
        warnings=(),
        ingest_duration_ms=0.0,
    )


def _extract(lines: list[OcrLine]):
    return CandidateExtractor().extract(_ingested(), _ocr(lines))


class TestAmountSelection:
    def test_total_prefers_strong_keyword_over_later_plain_amount(self) -> None:
        out = _extract(
            [
                _line("SHOP SDN BHD", 20),
                _line("GRAND TOTAL RM 55.10", 400),
                _line("CASH 100.00", 700),
            ]
        )
        doc = out.document
        assert doc.total.raw_value == "55.10"
        assert doc.currency.value == "MYR"
        assert doc.total.evidence is not None
        assert "55.10" in (doc.total.evidence.source_text or "")

    def test_keyword_required_for_tax(self) -> None:
        out = _extract([_line("SERVICE FEE 2.00", 300), _line("GRAND TOTAL 10.00", 500)])
        assert out.document.tax.value is None
        assert out.document.total.value is not None

    def test_percentage_token_is_not_a_tax_value(self) -> None:
        out = _extract([_line("GST 6% 2.26", 300), _line("TOTAL 39.96", 500)])
        assert str(out.document.tax.value) == "2.26"

    def test_receipt_number_line_is_not_an_amount(self) -> None:
        out = _extract([_line("TAX INVOICE #12345", 100), _line("GRAND TOTAL 10.00", 500)])
        assert out.document.total.value is not None
        assert str(out.document.total.value) == "10.00"

    def test_candidates_and_scores_are_recorded(self) -> None:
        out = _extract([_line("TOTAL 10.00", 500)])
        diag = out.diagnostics["candidates"]["total"]
        assert diag and diag[0]["raw"] == "10.00"
        assert set(diag[0]["features"]) == {"keyword", "bottom", "right_aligned", "confidence"}


class TestTextFields:
    def test_supplier_and_address(self) -> None:
        out = _extract(
            [
                _line("IKANO HANDEL SDN BHD", 30),
                _line("NO. 3, JALAN BESAR, 45600 BATANG BERJUNTAI", 60),
                _line("TEL: 03-1234 5678", 90),
                _line("TOTAL 10.00", 500),
            ]
        )
        doc = out.document
        assert str(doc.supplier_name.value) == "IKANO HANDEL SDN BHD"
        assert "JALAN BESAR" in str(doc.supplier_address.value)
        assert "TEL" not in str(doc.supplier_address.value)

    def test_date_prefers_keyword_line(self) -> None:
        out = _extract(
            [
                _line("RECEIPT 2020-01-01", 40),
                _line("DATE: 15/03/2021", 80),
            ]
        )
        assert str(out.document.document_date.value) == "2021-03-15"

    def test_receipt_number_requires_a_digit(self) -> None:
        out = _extract([_line("INVOICE NO: AB-1234", 60)])
        assert str(out.document.invoice_or_receipt_number.value).casefold() == "ab-1234"


class TestEmptyDocuments:
    def test_no_lines_leaves_everything_missing(self) -> None:
        out = _extract([])
        doc = out.document
        for field in ("supplier_name", "supplier_address", "document_date",
                      "invoice_or_receipt_number", "total", "currency"):
            assert getattr(doc, field).value is None, field
        assert any(i.code == "empty_ocr_output" for i in doc.validation_issues)

    def test_unparseable_keyword_amount_is_invalid_not_guessed(self) -> None:
        out = _extract([_line("TOTAL ~~~", 500)])
        assert out.document.total.value is None
        assert out.document.total.status.value in ("extracted_invalid", "missing")


def test_extractor_is_deterministic() -> None:
    lines = [_line("SHOP SDN BHD", 20), _line("TOTAL RM 12.30", 500)]
    a = _extract(lines).document.model_dump(mode="json")
    b = _extract(lines).document.model_dump(mode="json")
    a["metadata"].pop("duration_ms", None)
    b["metadata"].pop("duration_ms", None)
    assert a == b
