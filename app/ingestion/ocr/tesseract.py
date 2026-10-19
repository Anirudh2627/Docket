"""Tesseract OCR engine (via pytesseract).

The tesseract binary is a *system* dependency (not pip-installable):

- Windows: installer from https://github.com/UB-Mannheim/tesseract/wiki
- Debian/Ubuntu: ``sudo apt install tesseract-ocr``
- Colab: ``!apt-get install tesseract-ocr``

Everything is lazy-imported; importing this module never requires tesseract
to be present. ``availability()`` reports the concrete reason when it is not.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Any, ClassVar

from app.ingestion.ocr.base import OcrEngine, OcrPage, WordRow, assemble_lines

__all__ = ["TesseractOcrEngine"]


def _import_pytesseract():
    try:
        import pytesseract  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - env dependent
        raise RuntimeError("pytesseract is not installed") from e
    return pytesseract


@dataclass
class TesseractConfig:
    """Inference-time OCR configuration (kept separate from training)."""

    lang: str = "eng"
    #: Tesseract page segmentation mode; 3 = fully automatic (default).
    psm: int = 3
    #: Optional explicit path to the tesseract binary.
    binary: str | None = None


class TesseractOcrEngine(OcrEngine):
    name: ClassVar[str] = "tesseract"

    def __init__(self, config: TesseractConfig | None = None):
        self.config = config or TesseractConfig()

    @classmethod
    def availability(cls, binary: str | None = None) -> tuple[bool, str | None]:
        try:
            pytesseract = _import_pytesseract()
        except RuntimeError as e:
            return False, str(e)
        exe = binary or shutil.which("tesseract")
        if exe is None:
            return False, (
                "tesseract binary not found on PATH; install it "
                "(Windows: UB-Mannheim installer; Debian: apt install "
                "tesseract-ocr; see README)"
            )
        if binary:
            pytesseract.pytesseract.tesseract_cmd = binary
        try:
            version = pytesseract.get_tesseract_version()
        except Exception as e:
            return False, f"tesseract binary failed to run: {e}"
        if not str(version):
            return False, "could not determine tesseract version"
        return True, None

    def describe(self) -> dict[str, Any]:
        version = None
        ok, _ = self.availability(self.config.binary)
        if ok:
            try:
                version = str(_import_pytesseract().get_tesseract_version())
            except Exception:
                version = None
        return {
            "engine": self.name,
            "engine_version": version,
            "engine_config": {"lang": self.config.lang, "psm": self.config.psm},
        }

    def ocr_page(self, image: Any, page_number: int) -> OcrPage:
        pytesseract = _import_pytesseract()
        if self.config.binary:
            pytesseract.pytesseract.tesseract_cmd = self.config.binary
        data = pytesseract.image_to_data(
            image,
            lang=self.config.lang,
            config=f"--psm {self.config.psm}",
            output_type=pytesseract.Output.DICT,
        )
        return self._page_from_tsv(data, page_number, image.width, image.height)

    @staticmethod
    def _page_from_tsv(
        data: dict[str, list], page_number: int, width: int, height: int
    ) -> OcrPage:
        """Convert tesseract TSV/DICT output into a normalized OcrPage.

        Confidences arrive as 0..100 floats (or -1 for structural rows);
        they are normalized to 0..1 or None. Grouping key is
        (block, paragraph, line) preserving first-appearance order.
        """
        rows: list[WordRow] = []
        n = len(data.get("text", []))
        for i in range(n):
            text = str(data["text"][i] or "")
            if not text.strip():
                continue
            try:
                conf_raw = float(data["conf"][i])
            except (TypeError, ValueError):
                conf_raw = -1.0
            conf = (conf_raw / 100.0) if conf_raw >= 0 else None
            if conf is not None:
                conf = min(max(conf, 0.0), 1.0)
            left = float(data["left"][i])
            top = float(data["top"][i])
            rows.append(
                WordRow(
                    text=text,
                    confidence=conf,
                    left=left,
                    top=top,
                    right=left + float(data["width"][i]),
                    bottom=top + float(data["height"][i]),
                    group_key=(
                        data["block_num"][i],
                        data["par_num"][i],
                        data["line_num"][i],
                    ),
                )
            )
        lines = assemble_lines(rows, page_number=page_number, width=width, height=height)
        return OcrPage(
            page_number=page_number, width=float(width), height=float(height), lines=lines
        )
