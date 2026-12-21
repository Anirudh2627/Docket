"""Unit tests for the OCR layer: models, line assembly, tesseract engine.

The tesseract binary is NEVER required here: engine internals are tested via
a canned TSV dict and mocked pytesseract calls. Real-engine smoke tests are
skipped when no binary is installed.
"""

from pathlib import Path

import pytest

from app.ingestion.ocr import get_ocr_engine
from app.ingestion.ocr.base import (
    OcrDocument,
    OcrEngineUnavailableError,
    OcrPage,
    WordRow,
    assemble_lines,
    run_ocr,
)
from app.ingestion.ocr.preprocess import DEFAULT_CANDIDATES
from app.ingestion.ocr.tesseract import TesseractConfig, TesseractOcrEngine
from tests.conftest import StubOcrEngine, make_receipt_pdf, requires_tesseract


def tsv(texts, confs, boxes, groups):
    """Build a tesseract image_to_data-style DICT."""
    n = len(texts)
    return {
        "level": [5] * n,
        "page_num": [1] * n,
        "block_num": [g[0] for g in groups],
        "par_num": [g[1] for g in groups],
        "line_num": [g[2] for g in groups],
        "word_num": list(range(1, n + 1)),
        "left": [b[0] for b in boxes],
        "top": [b[1] for b in boxes],
        "width": [b[2] for b in boxes],
        "height": [b[3] for b in boxes],
        "conf": confs,
        "text": texts,
    }


class TestAssembleLines:
    def test_grouping_and_aggregation(self):
        rows = [
            WordRow("TOTAL", 0.95, 10, 100, 60, 120, (1, 1, 1)),
            WordRow("45.00", 0.85, 70, 100, 120, 120, (1, 1, 1)),
            WordRow("THANK", 0.90, 10, 140, 60, 160, (1, 1, 2)),
            WordRow("YOU", None, 70, 140, 100, 160, (1, 1, 2)),
        ]
        lines = assemble_lines(rows, page_number=0, width=200, height=300)
        assert len(lines) == 2
        assert lines[0].text == "TOTAL 45.00"
        assert lines[0].confidence == pytest.approx(0.90)  # mean of words
        assert lines[0].box.left == 10 and lines[0].box.right == 120
        assert lines[1].text == "THANK YOU"
        assert lines[1].confidence == pytest.approx(0.90)  # None skipped in mean
        assert len(lines[1].words) == 2

    def test_empty_texts_dropped(self):
        rows = [
            WordRow("   ", 0.9, 0, 0, 5, 5, (1, 1, 1)),
            WordRow("A", 0.9, 0, 0, 5, 5, (1, 1, 2)),
        ]
        lines = assemble_lines(rows, page_number=0, width=10, height=10)
        assert len(lines) == 1 and lines[0].text == "A"

    def test_whitespace_collapsed(self):
        rows = [WordRow(" A\tB ", 0.5, 0, 0, 5, 5, (1, 1, 1))]
        lines = assemble_lines(rows, page_number=0, width=10, height=10)
        assert lines[0].text == "A B"


class TestTesseractPageConversion:
    def test_tsv_to_page(self):
        data = tsv(
            texts=["SUBTOTAL", "37.70", "", "TOTAL"],
            confs=["92.5", "88.0", "-1", "-1.00"],
            boxes=[(10, 100, 80, 20), (100, 100, 50, 20), (0, 0, 0, 0), (10, 130, 60, 20)],
            groups=[(1, 1, 1), (1, 1, 1), (1, 1, 2), (1, 1, 3)],
        )
        page = TesseractOcrEngine._page_from_tsv(data, page_number=2, width=640, height=1200)
        assert isinstance(page, OcrPage)
        assert page.page_number == 2
        assert len(page.lines) == 2  # empty text row dropped
        assert page.lines[0].text == "SUBTOTAL 37.70"
        assert page.lines[0].confidence == pytest.approx((0.925 + 0.88) / 2)
        assert page.lines[0].words[0].confidence == pytest.approx(0.925)
        # conf -1 -> None, line confidence None when no word has confidence
        assert page.lines[1].confidence is None
        assert page.lines[1].words[0].confidence is None
        assert page.width == 640.0 and page.height == 1200.0

    def test_confidence_clamped(self):
        data = tsv(["X"], ["150"], [(0, 0, 5, 5)], [(1, 1, 1)])
        page = TesseractOcrEngine._page_from_tsv(data, 0, 100, 100)
        assert page.lines[0].words[0].confidence == 1.0

    def test_boxes_offset_correctly(self):
        data = tsv(
            ["A", "B"], ["90", "90"],
            [(10, 20, 30, 40), (45, 20, 30, 40)],
            [(1, 1, 1), (1, 1, 1)],
        )
        page = TesseractOcrEngine._page_from_tsv(data, 0, 100, 100)
        box = page.lines[0].box
        assert (box.left, box.top, box.right, box.bottom) == (10, 20, 75, 60)


class TestTesseractAvailability:
    def test_unavailable_without_binary(self, monkeypatch):
        import app.ingestion.ocr.tesseract as module

        monkeypatch.setattr(module, "find_tesseract_binary", lambda: None)
        ok, reason = TesseractOcrEngine.availability()
        assert not ok and "not found" in reason

    def test_available_with_binary(self, monkeypatch):
        import pytesseract

        import app.ingestion.ocr.tesseract as module

        monkeypatch.setattr(module, "find_tesseract_binary", lambda: "/usr/bin/tesseract")
        monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.0")
        ok, reason = TesseractOcrEngine.availability()
        assert ok and reason is None

    def test_broken_binary_reports_reason(self, monkeypatch):
        import pytesseract

        import app.ingestion.ocr.tesseract as module

        monkeypatch.setattr(module, "find_tesseract_binary", lambda: "/usr/bin/tesseract")

        def boom():
            raise OSError("exec failed")

        monkeypatch.setattr(pytesseract, "get_tesseract_version", boom)
        ok, reason = TesseractOcrEngine.availability()
        assert not ok and "failed to run" in reason


class TestEngineMockedRun:
    def test_ocr_page_calls_pytesseract(self, monkeypatch):
        import pytesseract

        captured = {}

        def fake_image_to_data(image, lang=None, config=None, output_type=None):
            captured.update({"lang": lang, "config": config, "output_type": output_type})
            return tsv(
                ["HELLO", "WORLD"], ["99", "98"],
                [(5, 5, 40, 10), (50, 5, 40, 10)],
                [(1, 1, 1), (1, 1, 1)],
            )

        monkeypatch.setattr(pytesseract, "image_to_data", fake_image_to_data)
        monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.0")

        from PIL import Image

        engine = TesseractOcrEngine(TesseractConfig(lang="eng", psm=6))
        page = engine.ocr_page(Image.new("RGB", (640, 480)), page_number=0)
        assert captured["lang"] == "eng" and captured["config"] == "--psm 6"
        assert page.lines[0].text == "HELLO WORLD"


    def test_tessdata_dir_uses_environment_and_restores(self, monkeypatch):
        import os

        import pytesseract

        captured = {}

        def fake_image_to_data(image, lang=None, config=None, output_type=None):
            captured["prefix"] = os.environ.get("TESSDATA_PREFIX")
            captured["lang"] = lang
            return tsv(["X"], ["90"], [(0, 0, 5, 5)], [(1, 1, 1)])

        monkeypatch.delenv("TESSDATA_PREFIX", raising=False)
        monkeypatch.setattr(pytesseract, "image_to_data", fake_image_to_data)
        monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.0")
        from PIL import Image

        engine = TesseractOcrEngine(
            TesseractConfig(lang="eng+ind", tessdata_dir="data/tessdata")
        )
        engine.ocr_page(Image.new("RGB", (40, 20)), page_number=0)
        assert captured["prefix"].endswith("data" + os.sep + "tessdata") or captured[
            "prefix"
        ].endswith("data/tessdata")
        assert captured["lang"] == "eng+ind"
        assert "TESSDATA_PREFIX" not in os.environ

    def test_preprocessing_stage_runs_before_tesseract(self, monkeypatch):
        import pytesseract

        captured = {}

        def fake_image_to_data(image, lang=None, config=None, output_type=None):
            captured["mode"] = image.mode
            captured["size"] = image.size
            return tsv(
                ["TOTAL", "10"],
                ["90", "90"],
                [(0, 0, 20, 10), (25, 0, 10, 10)],
                [(1, 1, 1), (1, 1, 1)],
            )

        monkeypatch.setattr(pytesseract, "image_to_data", fake_image_to_data)
        monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.0")
        from PIL import Image

        engine = TesseractOcrEngine(
            TesseractConfig(
                preprocess_stages=("grayscale", "upscale"), upscale_factor=2.0
            )
        )
        page = engine.ocr_page(Image.new("RGB", (40, 20)), page_number=0)
        assert captured == {"mode": "L", "size": (80, 40)}
        assert page.lines[0].text == "TOTAL 10"
        assert page.width == 80 and page.height == 40

    def test_candidate_selection_retains_original_ocr_in_document(
        self, monkeypatch, tmp_path: Path
    ):
        import pytesseract

        import app.ingestion.ocr.tesseract as tesseract_module
        from tests.conftest import make_text_image

        calls = {"ocr": 0, "binary_lookups": 0}

        def fake_find_binary():
            calls["binary_lookups"] += 1
            return "/nonexistent/mocked-tesseract"

        def fake_image_to_data(image, lang=None, config=None, output_type=None):
            calls["ocr"] += 1
            if image.mode == "RGB":
                # Original image output is noisy and low confidence.
                return tsv(
                    ["T0TAL", "1O.OO"],
                    ["15", "10"],
                    [(0, 0, 20, 10), (25, 0, 20, 10)],
                    [(1, 1, 1), (1, 1, 1)],
                )
            return tsv(
                ["TOTAL", "10.00"],
                ["95", "95"],
                [(0, 0, 20, 10), (25, 0, 20, 10)],
                [(1, 1, 1), (1, 1, 1)],
            )

        monkeypatch.setattr(tesseract_module, "find_tesseract_binary", fake_find_binary)
        monkeypatch.setattr(pytesseract, "image_to_data", fake_image_to_data)
        monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.0")
        image_path = make_text_image(tmp_path / "receipt.png", ["TOTAL 10.00"])
        engine = TesseractOcrEngine(
            TesseractConfig(binary="mocked-tesseract", candidate_selection=True)
        )

        doc = run_ocr(
            engine,
            document_id="file:receipt:test",
            source_path=image_path,
            page_image_paths=[image_path],
        )

        # Only mocked OCR ran; no real tesseract binary was resolved.
        assert calls["ocr"] == len(DEFAULT_CANDIDATES)
        assert calls["binary_lookups"] >= 1
        # A processed candidate won selection.
        selected = doc.pages[0]
        assert selected.preprocess["candidate"] == "autocontrast"
        assert selected.preprocess["candidate_selection"] is True
        assert selected.lines[0].text == "TOTAL 10.00"
        # The original-image OCR page is retained alongside the winner.
        assert doc.original_pages is not None
        assert doc.original_pages[0].preprocess["candidate"] == "original"
        assert doc.original_pages[0].lines[0].text == "T0TAL 1O.OO"
        assert doc.engine_version == "5.3.0"
        assert "original_pages" not in doc.model_dump()


class TestRunOcrAndRegistry:
    def test_registry(self):
        engine = get_ocr_engine("tesseract")
        assert isinstance(engine, TesseractOcrEngine)
        with pytest.raises(ValueError, match="unknown OCR engine"):
            get_ocr_engine("nope")

    def test_run_ocr_assembles_document(self, tmp_path: Path):
        from tests.conftest import make_text_image

        img = make_text_image(tmp_path / "p0.png", ["A"])
        engine = StubOcrEngine(pages=[[("TOTAL 45.00", 0.9), ("THANK YOU", None)]])
        doc = run_ocr(
            engine, document_id="file:x:1", source_path=img, page_image_paths=[img]
        )
        assert isinstance(doc, OcrDocument)
        assert doc.engine == "stub" and doc.engine_version == "0.0.0-test"
        assert len(doc.pages) == 1 and doc.line_count == 2
        assert doc.duration_ms is not None and doc.duration_ms >= 0
        assert [(p, i, ln.text) for p, i, ln in doc.iter_lines()][0] == (0, 0, "TOTAL 45.00")

    def test_unavailable_engine_raises(self, tmp_path: Path):
        from tests.conftest import make_text_image

        img = make_text_image(tmp_path / "p0.png", ["A"])
        engine = StubOcrEngine(available=False, reason="not installed here")
        with pytest.raises(OcrEngineUnavailableError, match="not installed here"):
            run_ocr(engine, document_id="d", source_path=img, page_image_paths=[img])

    def test_engine_failure_propagates(self, tmp_path: Path):
        from tests.conftest import make_text_image

        img = make_text_image(tmp_path / "p0.png", ["A"])
        engine = StubOcrEngine(error=TimeoutError("engine timed out"))
        with pytest.raises(TimeoutError):
            run_ocr(engine, document_id="d", source_path=img, page_image_paths=[img])


@requires_tesseract
class TestRealTesseractSmoke:
    """Runs a REAL tesseract binary on a synthetic receipt PDF render.

    Smoke assertions only (engine actually produced readable lines). These
    are not accuracy benchmarks and the document is synthetic.
    """

    def test_real_ocr_reads_synthetic_receipt(self, tmp_path: Path):
        from app.ingestion.documents import IngestionLimits, ingest_document

        pdf = make_receipt_pdf(tmp_path / "receipt.pdf")
        ing = ingest_document(pdf, tmp_path / "work", limits=IngestionLimits(render_dpi=300))
        engine = TesseractOcrEngine(TesseractConfig(psm=6))
        doc = run_ocr(
            engine,
            document_id=ing.document_id,
            source_path=ing.source_path,
            page_image_paths=ing.page_image_paths,
        )
        assert doc.engine == "tesseract"
        assert doc.engine_version  # real version string
        assert doc.line_count >= 5
        joined = " ".join(ln.text.upper() for _, _, ln in doc.iter_lines())
        # Loose content checks: OCR output on clean vector text should contain
        # the merchant name and the total keyword. Not an accuracy claim.
        assert "SYNTHETIC" in joined
        assert "TOTAL" in joined
        confs = [ln.confidence for _, _, ln in doc.iter_lines() if ln.confidence]
        assert confs and sum(confs) / len(confs) > 0.5
