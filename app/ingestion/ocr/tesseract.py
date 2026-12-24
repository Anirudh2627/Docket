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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from app.ingestion.ocr.base import (
    OcrEngine,
    OcrPage,
    WordRow,
    assemble_lines,
    dedupe_lines,
    sort_reading_order,
)
from app.ingestion.ocr.preprocess import (
    DEFAULT_CANDIDATES,
    PreprocessConfig,
    ocr_quality_signals,
    preprocess_image,
)

__all__ = ["TesseractOcrEngine", "find_tesseract_binary"]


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
    #: Run several candidate inputs and pick one with runtime-only signals.
    candidate_selection: bool = False
    #: Remove exact duplicate OCR lines with overlapping boxes.
    deduplicate_lines: bool = True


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
                "candidate_selection": self.config.candidate_selection,
                "deduplicate_lines": self.config.deduplicate_lines,
            },
        }

    def _image_to_data(self, image: Any) -> dict[str, list]:
        pytesseract = _import_pytesseract()
        binary = self.config.binary or find_tesseract_binary()
        if binary:
            pytesseract.pytesseract.tesseract_cmd = binary
        cfg = self.config
        # Pass the data directory through TESSDATA_PREFIX instead of a quoted
        # CLI argument: pytesseract keeps quotes literally on Windows, which
        # breaks both relative and space-containing paths.
        previous_prefix = os.environ.get("TESSDATA_PREFIX")
        if cfg.tessdata_dir:
            os.environ["TESSDATA_PREFIX"] = str(Path(cfg.tessdata_dir).resolve())
        try:
            return pytesseract.image_to_data(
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

    def _run_variant(
        self, variant_image: Any, page_number: int, meta: dict[str, Any]
    ) -> tuple[OcrPage, dict[str, Any]]:
        data = self._image_to_data(variant_image)
        preprocess = dict(meta)
        page = self._page_from_tsv(
            data,
            page_number,
            variant_image.width,
            variant_image.height,
            deduplicate=self.config.deduplicate_lines,
            preprocess=preprocess,
        )
        signals = ocr_quality_signals(page)
        page.preprocess["quality_signals"] = signals
        return page, signals

    def ocr_page(self, image: Any, page_number: int) -> OcrPage:
        page, _original = self.ocr_page_with_original(image, page_number)
        return page

    def ocr_page_with_original(
        self, image: Any, page_number: int
    ) -> tuple[OcrPage, OcrPage | None]:
        cfg = self.config
        t0 = time.perf_counter()
        if cfg.candidate_selection:
            candidates: list[dict[str, Any]] = []
            best: tuple[float, int, OcrPage] | None = None
            original_page: OcrPage | None = None
            for index, variant in enumerate(DEFAULT_CANDIDATES):
                variant_image, meta = preprocess_image(image, variant.config)
                page, signals = self._run_variant(variant_image, page_number, meta)
                meta["candidate"] = variant.name
                page.preprocess["candidate"] = variant.name
                if variant.name == "original":
                    original_page = page
                score = float(signals["quality_score"])
                candidates.append(
                    {
                        "candidate": variant.name,
                        "stages": list(variant.config.stages),
                        "quality_score": score,
                        "signals": signals,
                        "preprocess": {
                            "input_size": meta["input_size"],
                            "output_size": meta["output_size"],
                            "crop_box": meta["crop_box"],
                            "rotation_deg": meta["rotation_deg"],
                            "deskew_angle_deg": meta["deskew_angle_deg"],
                            "coordinate_mapping": meta["coordinate_mapping"],
                        },
                    }
                )
                # Higher score wins; ties keep the earlier (simpler) variant.
                if best is None or score > best[0]:
                    best = (score, index, page)
            assert best is not None
            selected = best[2]
            selected.preprocess["candidate_selection"] = True
            selected.preprocess["candidate_candidates"] = candidates
            selected.preprocess["candidate_duration_ms"] = round(
                (time.perf_counter() - t0) * 1000, 2
            )
            if original_page is None:
                raise RuntimeError("OCR candidate set did not include original input")
            return selected, original_page

        if cfg.preprocess_stages:
            variant_image, meta = preprocess_image(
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
        else:
            variant_image, meta = image, preprocess_image(image, PreprocessConfig())[1]
        page, _signals = self._run_variant(variant_image, page_number, meta)
        page.preprocess["candidate_selection"] = False
        page.preprocess["candidate_duration_ms"] = round(
            (time.perf_counter() - t0) * 1000, 2
        )
        return page, None

    @staticmethod
    def _page_from_tsv(
        data: dict[str, list],
        page_number: int,
        width: int,
        height: int,
        *,
        deduplicate: bool = True,
        preprocess: dict[str, Any] | None = None,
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
        lines = sort_reading_order(lines)
        if deduplicate:
            lines = dedupe_lines(lines)
        return OcrPage(
            page_number=page_number,
            width=float(width),
            height=float(height),
            lines=lines,
            preprocess=preprocess or {},
        )
