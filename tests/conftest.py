"""Shared pytest fixtures and helpers.

Fixture *data* directories are copied from ``tests/fixtures`` into pytest
``tmp_path`` and small deterministic PNG images are generated at test time
(same seed -> byte-identical PNG, used to exercise duplicate detection).
Synthetic receipt documents (PDF via reportlab, images via Pillow) are also
generated here. No network access, no dataset downloads, no model weights.
External OCR binaries are never required: the stub engine below and mocked
pytesseract calls cover the logic deterministically; tests that exercise a
real tesseract binary are explicitly skipped when it is unavailable.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.common.contracts import BoundingBox
from app.ingestion.ocr.base import OcrEngine, OcrLine, OcrPage

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "datasets"


def _make_png(path: Path, seed: int) -> None:
    """Write a small deterministic RGB PNG derived from ``seed``."""
    img = Image.new("RGB", (16, 16))
    px = img.load()
    assert px is not None
    for y in range(16):
        for x in range(16):
            v = (x * 7 + y * 13 + seed * 29) % 256
            px[x, y] = (v, (v * 2) % 256, (v * 3) % 256)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


@pytest.fixture()
def sroie_fixture_dir(tmp_path: Path) -> Path:
    """SROIE-shaped fixture root with GT files + generated images.

    - X51005204002 and X51005204003 images are byte-identical (seed 2) so
      they share a duplicate_key.
    - X51005204004 deliberately has NO image.
    """
    root = tmp_path / "sroie"
    shutil.copytree(FIXTURE_ROOT / "sroie_sample", root)
    image_seeds = {
        "X51005204001": 1,
        "X51005204002": 2,
        "X51005204003": 2,  # duplicate of 002 by design
        "X51005204005": 5,
        "X51005204006": 6,
    }
    for stem, seed in image_seeds.items():
        _make_png(root / "img" / f"{stem}.png", seed)
    return root


@pytest.fixture()
def cord_fixture_dir(tmp_path: Path) -> Path:
    """CORD-shaped fixture root; receipt_9001 has an image, 9002 does not."""
    root = tmp_path / "cord"
    shutil.copytree(FIXTURE_ROOT / "cord_sample", root)
    _make_png(root / "train" / "images" / "receipt_9001.png", 9001)
    return root


# ---------------------------------------------------------------------------
# Synthetic receipt document generators (reportlab / Pillow). Documents are
# invented for tests/examples; they are NOT real dataset content and results
# on them are never benchmarks.
# ---------------------------------------------------------------------------

RECEIPT_LINES: list[str] = [
    "SYNTHETIC TEST MART SDN BHD",
    "NO.1, JALAN UJIAN 1, TAMAN SINTETIK",
    "81100 JOHOR BAHRU, JOHOR.",
    "RECEIPT NO: ST-2026-000123",
    "DATE: 15/03/2026",
    "CASHIER: ALIA",
    "",
    "2 x NASI GORENG          24.00",
    "1 x ICE LEMON TEA         8.50",
    "1 x ROTI BAKAR            5.20",
    "",
    "SUBTOTAL                 37.70",
    "GST 6%                    2.26",
    "TOTAL RM                 39.96",
    "CASH                     50.00",
    "CHANGE                   10.04",
    "TERIMA KASIH",
]


def make_receipt_pdf(
    path: Path,
    lines: list[str] | None = None,
    *,
    page_size: tuple[float, float] = (320.0, 620.0),
    font_size: float = 11.0,
) -> Path:
    """Render a synthetic receipt-like PDF (vector text, crisp for OCR)."""
    from reportlab.pdfgen import canvas

    lines = RECEIPT_LINES if lines is None else lines
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=page_size)
    y = page_size[1] - 30
    for line in lines:
        if y < 20:
            c.showPage()
            y = page_size[1] - 30
        if line:
            c.setFont("Helvetica", font_size)
            c.drawString(20, y, line)
        y -= font_size + 6
    c.save()
    return path


def make_text_image(path: Path, lines: list[str], *, font_size: int = 28) -> Path:
    """Render text lines to a PNG using Pillow's built-in font."""
    path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=font_size)
    width = max(400, max((len(ln) for ln in lines), default=10) * font_size // 2 + 40)
    height = (font_size + 10) * max(len(lines), 1) + 20
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    y = 10
    for ln in lines:
        draw.text((15, y), ln, fill="black", font=font)
        y += font_size + 10
    img.save(path, format="PNG")
    return path


def tesseract_available() -> bool:
    """True when a real tesseract binary can run in this environment."""
    try:
        from app.ingestion.ocr.tesseract import TesseractOcrEngine

        ok, _ = TesseractOcrEngine.availability()
        return ok
    except Exception:
        return False


requires_tesseract = pytest.mark.skipif(
    not tesseract_available(), reason="tesseract binary not available"
)


# ---------------------------------------------------------------------------
# Deterministic stub OCR engine (tests only; lives outside the app package so
# it can never be mistaken for a production engine).
# ---------------------------------------------------------------------------


class StubOcrEngine(OcrEngine):
    """Canned OCR output, optionally failing, for deterministic tests.

    ``pages`` is a list (per page) of lists of (text, confidence) tuples.
    Boxes are synthesized top-to-bottom; word boxes are split on spaces.
    """

    name = "stub"

    def __init__(
        self,
        pages: list[list[tuple[str, float | None]]] | None = None,
        *,
        available: bool = True,
        reason: str | None = None,
        error: Exception | None = None,
        page_size: tuple[float, float] = (800.0, 1600.0),
    ):
        self.pages = pages or []
        self._available = available
        self._reason = reason
        self._error = error
        self._page_size = page_size
        self.calls: list[int] = []

    def availability(self) -> tuple[bool, str | None]:  # type: ignore[override]
        return self._available, self._reason

    def describe(self) -> dict[str, Any]:
        return {"engine": "stub", "engine_version": "0.0.0-test", "engine_config": {}}

    def ocr_page(self, image: Any, page_number: int) -> OcrPage:
        self.calls.append(page_number)
        if self._error is not None:
            raise self._error
        spec = self.pages[page_number] if page_number < len(self.pages) else []
        lines: list[OcrLine] = []
        y = 20.0
        for text, conf in spec:
            if not text.strip():
                y += 30.0
                continue
            words = []
            x = 20.0
            for w in text.split():
                width = 10.0 * len(w)
                words.append((w, x, width))
                x += width + 8.0
            ocr_words = [
                {
                    "text": w,
                    "confidence": conf,
                    "box": BoundingBox(
                        left=wx, top=y, right=wx + ww, bottom=y + 22.0,
                        page=page_number, space="pixel",
                    ),
                }
                for w, wx, ww in words
            ]
            from app.ingestion.ocr.base import OcrWord

            lines.append(
                OcrLine(
                    text=text,
                    confidence=conf,
                    box=BoundingBox(
                        left=20.0, top=y, right=x, bottom=y + 22.0,
                        page=page_number, space="pixel",
                    ),
                    words=[OcrWord(**w) for w in ocr_words],
                )
            )
            y += 30.0
        return OcrPage(
            page_number=page_number,
            width=self._page_size[0],
            height=self._page_size[1],
            lines=lines,
        )
