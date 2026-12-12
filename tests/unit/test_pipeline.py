"""Unit tests for the end-to-end pipeline orchestration (app/pipeline.py).

Uses the deterministic StubOcrEngine and small generated files: no network,
no OCR binary, no models. Verifies the central promise: failures stay
failures — they are never converted into empty-but-successful documents.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

from PIL import Image

from app.common.contracts import FieldStatus, IssueCodes
from app.extraction.base import ExtractionBackend, ExtractionOutput
from app.pipeline import (
    PipelineConfig,
    PipelineStatus,
    ProcessingResult,
    process_batch,
    process_document,
)
from tests.conftest import RECEIPT_LINES, StubOcrEngine, make_receipt_pdf, make_text_image

STUB_PAGES = [[(ln, 0.95) for ln in RECEIPT_LINES]]


def cfg_with_stub(**kwargs) -> PipelineConfig:
    return PipelineConfig(
        ocr_engine=StubOcrEngine(pages=STUB_PAGES),
        today=date(2026, 10, 16),
        **kwargs,
    )


class TestCompletedRuns:
    def test_image_end_to_end(self, tmp_path: Path):
        img = make_text_image(tmp_path / "receipt.png", RECEIPT_LINES)
        res = process_document(img, tmp_path / "work", config=cfg_with_stub())
        assert res.status is PipelineStatus.COMPLETED
        assert res.failure_stage is None and res.failure_reason is None
        doc = res.document
        assert doc is not None
        assert doc.total.value == Decimal("39.96")
        assert doc.total.status is FieldStatus.VALIDATED  # arithmetic checks out
        assert doc.subtotal.status is FieldStatus.VALIDATED
        assert doc.document_date.value == date(2026, 3, 15)
        assert doc.currency.value == "MYR"
        assert set(res.timings_ms) >= {"ingest", "ocr", "extract", "validate"}
        assert all(v >= 0 for v in res.timings_ms.values())

    def test_pdf_end_to_end_and_render_cleanup(self, tmp_path: Path):
        pdf = make_receipt_pdf(tmp_path / "receipt.pdf")
        work = tmp_path / "work"
        res = process_document(pdf, work, config=cfg_with_stub())
        assert res.status is PipelineStatus.COMPLETED
        assert res.ingested is not None and res.ingested.kind == "pdf"
        # Rendered pages existed during processing but are cleaned up after.
        assert res.document is not None and res.document.total.value == Decimal("39.96")
        for p in res.ingested.page_image_paths:
            assert not p.exists()
        # The source file is NEVER deleted.
        assert pdf.exists()

    def test_keep_work_preserves_renders(self, tmp_path: Path):
        pdf = make_receipt_pdf(tmp_path / "receipt.pdf")
        res = process_document(
            pdf, tmp_path / "work", config=cfg_with_stub(keep_work=True)
        )
        assert res.status is PipelineStatus.COMPLETED
        assert all(p.exists() for p in res.ingested.page_image_paths)

    def test_deterministic_document_id(self, tmp_path: Path):
        img = make_text_image(tmp_path / "r.png", ["A"])
        r1 = process_document(img, tmp_path / "w1", config=cfg_with_stub())
        r2 = process_document(img, tmp_path / "w2", config=cfg_with_stub())
        assert r1.document_id == r2.document_id
        assert r1.document_id.startswith("file:r:")

    def test_empty_ocr_completes_with_warning(self, tmp_path: Path):
        # A blank page is a legitimate document: completed, all MISSING,
        # explicit EMPTY_OCR_OUTPUT warning — never a silent success.
        img = tmp_path / "blank.png"
        Image.new("RGB", (200, 200), "white").save(img)
        cfg = PipelineConfig(ocr_engine=StubOcrEngine(pages=[[]]), today=date(2026, 10, 16))
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.COMPLETED
        doc = res.document
        assert all(getattr(doc, n).status is FieldStatus.MISSING for n in doc.FIELD_NAMES)
        assert IssueCodes.EMPTY_OCR_OUTPUT in [i.code for i in doc.validation_issues]

    def test_validation_blocks_bad_arithmetic(self, tmp_path: Path):
        lines = [
            ("SHOP LLC", 0.9), ("SUBTOTAL 10.00", 0.9),
            ("TAX 1.00", 0.9), ("TOTAL 99.00", 0.9),
        ]
        cfg = PipelineConfig(
            ocr_engine=StubOcrEngine(pages=[lines]), today=date(2026, 10, 16)
        )
        img = make_text_image(tmp_path / "bad.png", ["x"])
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.COMPLETED
        doc = res.document
        assert doc.total.status is FieldStatus.EXTRACTED  # blocked, not validated
        assert IssueCodes.ARITHMETIC_MISMATCH in [i.code for i in doc.validation_issues]
        assert doc.total.value == Decimal("99.00")  # never silently modified


class TestFailurePaths:
    def test_unsupported_file_fails_at_ingest(self, tmp_path: Path):
        p = tmp_path / "evil.exe"
        p.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
        res = process_document(p, tmp_path / "work", config=cfg_with_stub())
        assert res.status is PipelineStatus.FAILED
        assert res.failure_stage == "ingest"
        assert res.failure_reason == "unsupported_or_unreadable_file"
        assert res.document is None and res.ocr is None  # nothing fabricated

    def test_corrupt_pdf_fails_at_ingest(self, tmp_path: Path):
        p = tmp_path / "broken.pdf"
        p.write_bytes(b"%PDF-1.4\ngarbage")
        res = process_document(p, tmp_path / "work", config=cfg_with_stub())
        assert res.status is PipelineStatus.FAILED and res.failure_stage == "ingest"
        assert res.failure_reason == "corrupt_or_unreadable_pdf"

    def test_engine_unavailable_fails_at_ocr(self, tmp_path: Path):
        img = make_text_image(tmp_path / "r.png", ["A"])
        cfg = PipelineConfig(
            ocr_engine=StubOcrEngine(available=False, reason="tesseract not installed"),
            today=date(2026, 10, 16),
        )
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.FAILED
        assert res.failure_stage == "ocr"
        assert "engine_unavailable" in res.failure_reason
        assert res.ingested is not None  # partial progress preserved for audit
        assert res.document is None

    def test_engine_crash_fails_at_ocr(self, tmp_path: Path):
        img = make_text_image(tmp_path / "r.png", ["A"])
        cfg = PipelineConfig(
            ocr_engine=StubOcrEngine(error=TimeoutError("engine timed out")),
            today=date(2026, 10, 16),
        )
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.FAILED
        assert res.failure_stage == "ocr"
        assert "TimeoutError" in res.failure_reason
        assert res.document is None

    def test_pdf_render_failure_fails_and_cleans_pages(self, tmp_path: Path, monkeypatch):
        """A render error is an explicit ingest failure, and no partial pages
        are left behind (BUG-05)."""
        import pypdfium2 as pdfium

        pdf = make_receipt_pdf(tmp_path / "multi.pdf", lines=RECEIPT_LINES * 3)
        original_render = pdfium.PdfPage.render
        calls = {"n": 0}

        def flaky_render(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise RuntimeError("synthetic render failure")
            return original_render(self, *args, **kwargs)

        monkeypatch.setattr(pdfium.PdfPage, "render", flaky_render)
        work = tmp_path / "work"
        res = process_document(pdf, work, config=cfg_with_stub())

        assert res.status is PipelineStatus.FAILED
        assert res.failure_stage == "ingest"
        assert "pdf_render_failed" in res.failure_reason
        assert res.document is None
        assert pdf.exists()  # the source is never deleted
        assert not any(work.iterdir())  # already-rendered pages are removed

    def test_unknown_extractor_name_fails_not_raises(self, tmp_path: Path):
        """Bad extractor configuration returns FAILED instead of crashing."""
        img = make_text_image(tmp_path / "r.png", ["A"])
        cfg = PipelineConfig(
            ocr_engine=StubOcrEngine(pages=STUB_PAGES),
            extractor_name="nope",
            today=date(2026, 10, 16),
        )
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.FAILED
        assert res.failure_stage == "extract"
        assert "configuration_error" in res.failure_reason
        assert "nope" in res.failure_reason
        assert res.document is None

    def test_unknown_ocr_engine_name_fails_not_raises(self, tmp_path: Path):
        """Bad OCR-engine configuration returns FAILED at the OCR stage."""
        img = make_text_image(tmp_path / "r.png", ["A"])
        cfg = PipelineConfig(ocr_engine_name="nope", today=date(2026, 10, 16))
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.FAILED
        assert res.failure_stage == "ocr"
        assert "configuration_error" in res.failure_reason
        assert "nope" in res.failure_reason
        assert res.document is None

    def test_extractor_crash_fails_at_extract(self, tmp_path: Path):
        class BoomBackend(ExtractionBackend):
            name = "boom"
            version = "0.0.0"
            requires_ocr = True

            def extract(self, ingested, ocr):
                raise RuntimeError("extractor exploded")

        img = make_text_image(tmp_path / "r.png", ["A"])
        cfg = PipelineConfig(
            ocr_engine=StubOcrEngine(pages=[[("A", 0.9)]]),
            extractor=BoomBackend(),
            today=date(2026, 10, 16),
        )
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.FAILED
        assert res.failure_stage == "extract"
        assert "extractor exploded" in res.failure_reason
        assert res.ocr is not None  # stages before the failure are preserved


class TestImageNativeBackends:
    def test_ocr_stage_skipped_when_not_required(self, tmp_path: Path):
        """A requires_ocr=False backend (like an M4 VLM) skips OCR entirely."""

        class NoOcrBackend(ExtractionBackend):
            name = "no_ocr"
            version = "0.0.0"
            requires_ocr = False

            def __init__(self):
                self.saw_ocr = "unset"

            def extract(self, ingested, ocr):
                self.saw_ocr = ocr
                from app.common.contracts import DocumentType, ExtractedDocument, ExtractionMetadata

                return ExtractionOutput(
                    document=ExtractedDocument(
                        document_id=ingested.document_id,
                        document_type=DocumentType.RECEIPT,
                        metadata=ExtractionMetadata(backend=self.name),
                    )
                )

        backend = NoOcrBackend()
        img = make_text_image(tmp_path / "r.png", ["A"])
        # No OCR engine configured at all — must still complete.
        cfg = PipelineConfig(extractor=backend, today=date(2026, 10, 16))
        res = process_document(img, tmp_path / "work", config=cfg)
        assert res.status is PipelineStatus.COMPLETED
        assert backend.saw_ocr is None
        assert res.ocr is None
        assert "ocr" not in res.timings_ms


class TestBatch:
    def test_mixed_batch_one_failure_does_not_abort(self, tmp_path: Path):
        good = make_text_image(tmp_path / "good.png", RECEIPT_LINES)
        bad = tmp_path / "bad.exe"
        bad.write_bytes(b"MZ\x90\x00" + b"\x00" * 32)
        also_good = make_receipt_pdf(tmp_path / "good.pdf")
        results = process_batch(
            [good, bad, also_good], tmp_path / "work", config=cfg_with_stub()
        )
        assert len(results) == 3
        assert [r.status for r in results] == [
            PipelineStatus.COMPLETED,
            PipelineStatus.FAILED,
            PipelineStatus.COMPLETED,
        ]
        assert results[1].failure_stage == "ingest"
        # Batch work root cleaned up (keep_work False by default).
        assert not (tmp_path / "work").exists()

    def test_result_type(self, tmp_path: Path):
        img = make_text_image(tmp_path / "r.png", ["A"])
        res = process_document(img, tmp_path / "work", config=cfg_with_stub())
        assert isinstance(res, ProcessingResult)
        assert isinstance(res.status, PipelineStatus)
