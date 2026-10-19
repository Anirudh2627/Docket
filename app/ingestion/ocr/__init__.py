"""OCR engine registry (lazy imports; engines are optional at runtime)."""

from __future__ import annotations

from typing import Any

from app.ingestion.ocr.base import (
    OcrDocument,
    OcrEngine,
    OcrEngineUnavailableError,
    OcrLine,
    OcrPage,
    OcrWord,
    run_ocr,
)

__all__ = [
    "OcrDocument",
    "OcrEngine",
    "OcrEngineUnavailableError",
    "OcrLine",
    "OcrPage",
    "OcrWord",
    "get_ocr_engine",
    "run_ocr",
]

#: Registry of engine name -> (module path, class name). Import happens on
#: request so that missing optional dependencies never break unrelated code.
_ENGINE_SPECS: dict[str, tuple[str, str]] = {
    "tesseract": ("app.ingestion.ocr.tesseract", "TesseractOcrEngine"),
}


def get_ocr_engine(name: str, **kwargs: Any) -> OcrEngine:
    """Instantiate a registered OCR engine by name."""
    import importlib

    key = name.strip().lower()
    if key not in _ENGINE_SPECS:
        available = ", ".join(sorted(_ENGINE_SPECS))
        raise ValueError(f"unknown OCR engine {name!r}; available: {available}")
    module_name, class_name = _ENGINE_SPECS[key]
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(**kwargs)
