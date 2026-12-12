"""Unit tests for document ingestion (validation + PDF rendering)."""

from pathlib import Path

import pytest
from PIL import Image

from app.ingestion.documents import (
    IngestedDocument,
    IngestionError,
    IngestionLimits,
    ingest_document,
    make_file_document_id,
)
from tests.conftest import make_receipt_pdf, make_text_image


class TestImageIngestion:
    def test_png_passthrough(self, tmp_path: Path):
        img = make_text_image(tmp_path / "r.png", ["HELLO"])
        d = ingest_document(img, tmp_path / "work")
        assert isinstance(d, IngestedDocument)
        assert d.kind == "image"
        assert d.page_count == 1
        assert d.page_image_paths == (img,)  # referenced, not copied
        assert d.page_sizes[0][0] > 0
        assert len(d.source_sha256) == 64
        assert d.document_id.startswith("file:r:")

    def test_jpeg_supported(self, tmp_path: Path):
        p = tmp_path / "r.jpg"
        Image.new("RGB", (50, 40), "white").save(p, format="JPEG")
        d = ingest_document(p, tmp_path / "work")
        assert d.kind == "image" and d.page_sizes == ((50, 40),)

    def test_id_is_deterministic_and_pattern_safe(self, tmp_path: Path):
        img = make_text_image(tmp_path / "my receipt (final)!.png", ["X"])
        d1 = ingest_document(img, tmp_path / "w1")
        d2 = ingest_document(img, tmp_path / "w2")
        assert d1.document_id == d2.document_id
        import re

        assert re.fullmatch(r"[A-Za-z0-9_.:\-]+", d1.document_id)

    def test_extension_lies_content_wins_pdf(self, tmp_path: Path):
        # PDF bytes inside a .png file must be treated as a PDF.
        p = tmp_path / "fake.png"
        make_receipt_pdf(p, ["TEST"])
        d = ingest_document(p, tmp_path / "work")
        assert d.kind == "pdf" and d.page_count == 1

    def test_extension_lies_content_wins_image(self, tmp_path: Path):
        p = tmp_path / "fake.pdf"
        Image.new("RGB", (30, 30), "white").save(p, format="PNG")
        d = ingest_document(p, tmp_path / "work")
        assert d.kind == "image"


class TestRejections:
    def test_missing_file(self, tmp_path: Path):
        with pytest.raises(IngestionError) as e:
            ingest_document(tmp_path / "nope.png", tmp_path / "work")
        assert e.value.reason == "not_found"

    def test_directory_rejected(self, tmp_path: Path):
        (tmp_path / "adir").mkdir()
        with pytest.raises(IngestionError) as e:
            ingest_document(tmp_path / "adir", tmp_path / "work")
        assert e.value.reason == "not_a_file"

    def test_empty_file(self, tmp_path: Path):
        p = tmp_path / "e.png"
        p.write_bytes(b"")
        with pytest.raises(IngestionError) as e:
            ingest_document(p, tmp_path / "work")
        assert e.value.reason == "empty_file"

    def test_oversized_file(self, tmp_path: Path):
        img = make_text_image(tmp_path / "r.png", ["X"])
        with pytest.raises(IngestionError) as e:
            ingest_document(
                img, tmp_path / "work", limits=IngestionLimits(max_file_size_bytes=16)
            )
        assert e.value.reason.startswith("file_too_large")

    def test_unsupported_binary(self, tmp_path: Path):
        p = tmp_path / "evil.exe"
        p.write_bytes(b"MZ\x90\x00\x03\x00\x00\x00" + b"\x00" * 64)
        with pytest.raises(IngestionError) as e:
            ingest_document(p, tmp_path / "work")
        assert e.value.reason == "unsupported_or_unreadable_file"

    def test_corrupt_image(self, tmp_path: Path):
        p = tmp_path / "broken.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage-not-a-real-png" * 5)
        with pytest.raises(IngestionError) as e:
            ingest_document(p, tmp_path / "work")
        assert e.value.reason in {"corrupt_image", "unsupported_or_unreadable_file"}

    def test_corrupt_pdf(self, tmp_path: Path):
        p = tmp_path / "broken.pdf"
        p.write_bytes(b"%PDF-1.4\nthis is not a valid pdf body")
        with pytest.raises(IngestionError) as e:
            ingest_document(p, tmp_path / "work")
        assert e.value.reason == "corrupt_or_unreadable_pdf"

    def test_page_limit(self, tmp_path: Path):
        # Two pages via small page height forcing overflow in make_receipt_pdf.
        p = make_receipt_pdf(tmp_path / "two.pdf", ["A"] * 60, page_size=(320, 200))
        with pytest.raises(IngestionError) as e:
            ingest_document(p, tmp_path / "work", limits=IngestionLimits(max_pages=1))
        assert e.value.reason.startswith("page_limit_exceeded")

    def test_limits_validation(self):
        with pytest.raises(ValueError):
            IngestionLimits(max_pages=0).validate()
        with pytest.raises(ValueError):
            IngestionLimits(render_dpi=10).validate()


class TestPdfRendering:
    def test_renders_pages_to_png(self, tmp_path: Path):
        p = make_receipt_pdf(
            tmp_path / "r.pdf",
            ["PAGE ONE CONTENT", "PAGE TWO CONTENT", "---", "MORE"],
            page_size=(320, 100),
        )
        work = tmp_path / "work"
        d = ingest_document(p, work, limits=IngestionLimits(render_dpi=144))
        assert d.kind == "pdf"
        assert d.page_count >= 1
        assert len(d.page_image_paths) == d.page_count
        # Page filenames use a filesystem-safe form of the document id:
        # ':' is illegal in Windows filenames.
        safe_id = d.document_id.replace(":", "_")
        assert safe_id.isascii() and not any(c in safe_id for c in '<>:"/\\|?*')
        for out in d.page_image_paths:
            assert out.exists() and out.parent == work
            assert out.name.startswith(safe_id)
            with Image.open(out) as im:
                assert im.format == "PNG"
                # 320pt at 144dpi -> 320/72*144 = 640 px wide
                assert im.width == 640
        assert d.ingest_duration_ms >= 0

    def test_single_page_receipt(self, tmp_path: Path):
        p = make_receipt_pdf(tmp_path / "receipt.pdf")
        d = ingest_document(p, tmp_path / "work")
        assert d.page_count == 1
        assert d.page_sizes[0] == (d.page_sizes[0][0], d.page_sizes[0][1])
        with Image.open(d.page_image_paths[0]) as im:
            assert abs(im.width - 320 / 72 * 200) <= 1


class TestDocumentId:
    def test_sanitization(self):
        from pathlib import Path as P

        did = make_file_document_id(P("weird name#ç™¶.pdf"), "a" * 64)
        import re

        assert re.fullmatch(r"file:[A-Za-z0-9_.\-]+:a{12}", did)

    def test_dotfile_stem_is_pattern_safe(self):
        from pathlib import Path as P

        # Path(".pdf").stem == ".pdf" (leading dot is not a suffix separator);
        # the id must still match the schema pattern.
        did = make_file_document_id(P(".pdf"), "b" * 64)
        assert did == "file:.pdf:" + "b" * 12
        import re

        assert re.fullmatch(r"[A-Za-z0-9_.:\-]+", did)
