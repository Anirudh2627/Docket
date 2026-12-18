"""Tesseract OCR engine (via pytesseract).

The tesseract binary is a *system* dependency (not pip-installable):

- Windows: installer from https://github.com/UB-Mannheim/tesseract/wiki
- Debian/Ubuntu: ``sudo apt install tesseract-ocr``
- Colab: ``!apt-get install tesseract-ocr``

Everything is lazy-imported; importing this module never requires tesseract
to be present. ``availability()`` reports the concrete reason when it is not.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from app.ingestion.ocr.base import OcrEngine, OcrPage, WordRow, assemble_lines
from app.ingestion.ocr.preprocess import PreprocessConfig, preprocess_image

__all__ = ["TesseractOcrEngine", "find_tesseract_binary"]


#: Installers do not always update the PATH of already-running processes (and
#: pytest may run from a shell opened before the install). Look in the usual
#: install locations as a fallback so a correctly installed engine is used.
def _candidate_binary_paths() -> list[str]:
    paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        paths.insert(2, os.path.join(local, "Programs", "Tesseract-OCR", "tesseract.exe"))
    return paths


def find_tesseract_binary() -> str | None:
    """Binary on PATH, else the first existing default install location."""
    found = shutil.which("tesseract")
    if found:
        return found
    if sys.platform == "win32" or sys.platform.startswith("linux") or sys.platform == "darwin":
        for candidate in _candidate_binary_paths():
            if os.path.isfile(candidate):
                return candidate
    return None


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
    #: Optional directory containing <lang>.traineddata files.
    tessdata_dir: str | None = None
    #: Ordered OCR preprocessing stages (empty = original image).
    preprocess_stages: tuple[str, ...] = ()
    upscale_factor: float = 1.5
    threshold_block: int = 31
    threshold_offset: int = 10
    deskew_limit_deg: float = 6.0
    deskew_step_deg: float = 2.0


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
        exe = binary or find_tesseract_binary()
        if exe is None:
            return False, (
                "tesseract binary not found on PATH or in a default install "
                "location; install it (Windows: UB-Mannheim installer; Debian: "
                "apt install tesseract-ocr; see README)"
            )
        # Keep pytesseract pointed at the resolved binary (PATH of a long-
        # running process may predate the install).
        pytesseract.pytesseract.tesseract_cmd = exe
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
            "engine_config": {
                "lang": self.config.lang,
                "psm": self.config.psm,
                "tessdata_dir": self.config.tessdata_dir,
                "preprocess_stages": list(self.config.preprocess_stages),
                "upscale_factor": self.config.upscale_factor,
            },
        }

    def ocr_page(self, image: Any, page_number: int) -> OcrPage:
        pytesseract = _import_pytesseract()
        binary = self.config.binary or find_tesseract_binary()
        if binary:
            pytesseract.pytesseract.tesseract_cmd = binary
        cfg = self.config
        if cfg.preprocess_stages:
            image, _meta = preprocess_image(
                image,
                PreprocessConfig(
                    stages=tuple(cfg.preprocess_stages),
                    upscale_factor=cfg.upscale_factor,
                    threshold_block=cfg.threshold_block,
                    threshold_offset=cfg.threshold_offset,
                    deskew_limit_deg=cfg.deskew_limit_deg,
                    deskew_step_deg=cfg.deskew_step_deg,
                ),
            )
        # Pass the data directory through TESSDATA_PREFIX instead of a quoted
        # CLI argument: pytesseract keeps quotes literally on Windows, which
        # breaks both relative and space-containing paths.
        previous_prefix = os.environ.get("TESSDATA_PREFIX")
        if cfg.tessdata_dir:
            os.environ["TESSDATA_PREFIX"] = str(Path(cfg.tessdata_dir).resolve())
        try:
            data = pytesseract.image_to_data(
                image,
                lang=cfg.lang,
                config=f"--psm {cfg.psm}",
                output_type=pytesseract.Output.DICT,
            )
        finally:
            if cfg.tessdata_dir:
                if previous_prefix is None:
                    os.environ.pop("TESSDATA_PREFIX", None)
                else:
                    os.environ["TESSDATA_PREFIX"] = previous_prefix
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
