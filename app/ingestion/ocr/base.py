"""OCR result models, engine interface, and engine registry.

OCR is kept strictly separate from structured field extraction: engines
produce normalized :class:`OcrDocument` trees (pages -> lines -> words with
pixel boxes and 0..1 confidences when the engine provides them); extractors
consume them. Engines are lazy-imported and replaceable (Milestone 4 adds
model-based backends behind ``ExtractionBackend``, not here).

Confidence honesty rule: ``confidence`` is *OCR engine* confidence about
text recognition, normalized to 0..1, or ``None`` when the engine does not
provide it. It is never presented as field-correctness probability.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from app.common.contracts import BoundingBox

__all__ = [
    "OcrDocument",
    "OcrEngine",
    "OcrEngineUnavailableError",
    "OcrLine",
    "OcrPage",
    "OcrWord",
    "WordRow",
    "assemble_lines",
    "run_ocr",
]


class OcrEngineUnavailableError(RuntimeError):
    """Raised when a requested engine cannot run in this environment."""


class OcrWord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    #: Engine confidence in [0, 1], or None when unavailable.
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    box: BoundingBox


class OcrLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    #: Mean of word confidences (documented aggregation), None if no word
    #: carried a confidence.
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    box: BoundingBox
    words: list[OcrWord] = Field(default_factory=list)


class OcrPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    lines: list[OcrLine] = Field(default_factory=list)


class OcrDocument(BaseModel):
    """Normalized OCR output for one document (all pages)."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    source_uri: str
    engine: str
    engine_version: str | None = None
    pages: list[OcrPage] = Field(default_factory=list)
    duration_ms: float | None = Field(default=None, ge=0)
    #: Engine config actually used (lang, psm, ...) — part of the experiment
    #: record. Never contains document text.
    engine_config: dict[str, Any] = Field(default_factory=dict)

    def iter_lines(self) -> Iterable[tuple[int, int, OcrLine]]:
        """(page_number, line_index, line) in reading order."""
        for page in self.pages:
            for idx, line in enumerate(page.lines):
                yield page.page_number, idx, line

    @property
    def line_count(self) -> int:
        return sum(len(p.lines) for p in self.pages)


@dataclass(frozen=True)
class WordRow:
    """Engine-agnostic word record used to assemble lines deterministically."""

    text: str
    confidence: float | None
    left: float
    top: float
    right: float
    bottom: float
    group_key: tuple  # e.g. (block_num, par_num, line_num)


def assemble_lines(
    rows: list[WordRow], *, page_number: int, width: float, height: float
) -> list[OcrLine]:
    """Group word rows into lines by ``group_key`` (first-appearance order).

    Line text is the space-joined word texts (whitespace-normalized); the
    line box is the union of word boxes; the line confidence is the mean of
    available word confidences.
    """
    from app.common.normalization import normalize_whitespace

    grouped: dict[tuple, list[WordRow]] = {}
    for row in rows:
        text = normalize_whitespace(row.text)
        if not text:
            continue
        grouped.setdefault(row.group_key, []).append(row)

    lines: list[OcrLine] = []
    for _key, words in grouped.items():
        ocr_words = [
            OcrWord(
                text=normalize_whitespace(w.text),
                confidence=w.confidence,
                box=BoundingBox(
                    left=w.left, top=w.top, right=w.right, bottom=w.bottom,
                    page=page_number, space="pixel",
                ),
            )
            for w in words
        ]
        confs = [w.confidence for w in ocr_words if w.confidence is not None]
        box = BoundingBox(
            left=min(w.box.left for w in ocr_words),
            top=min(w.box.top for w in ocr_words),
            right=max(w.box.right for w in ocr_words),
            bottom=max(w.box.bottom for w in ocr_words),
            page=page_number,
            space="pixel",
        )
        lines.append(
            OcrLine(
                text=" ".join(w.text for w in ocr_words),
                confidence=(sum(confs) / len(confs)) if confs else None,
                box=box,
                words=ocr_words,
            )
        )
    assert width > 0 and height > 0
    return lines


class OcrEngine(ABC):
    """Replaceable OCR engine interface."""

    name: ClassVar[str]

    @classmethod
    @abstractmethod
    def availability(cls) -> tuple[bool, str | None]:
        """(available, reason_if_not). Must not raise or download anything."""

    @abstractmethod
    def ocr_page(self, image: Any, page_number: int) -> OcrPage:
        """OCR one PIL image into a normalized page."""

    def describe(self) -> dict[str, Any]:
        return {"engine": self.name}


def run_ocr(
    engine: OcrEngine,
    *,
    document_id: str,
    source_path: Path,
    page_image_paths: Iterable[Path],
) -> OcrDocument:
    """OCR all pages of an ingested document, one page at a time (RAM)."""
    from PIL import Image

    available, reason = engine.availability()
    if not available:
        raise OcrEngineUnavailableError(f"{engine.name}: {reason}")

    t0 = time.perf_counter()
    pages: list[OcrPage] = []
    for page_number, img_path in enumerate(page_image_paths):
        with Image.open(img_path) as im:
            pages.append(engine.ocr_page(im.convert("RGB"), page_number))
    duration_ms = (time.perf_counter() - t0) * 1000
    description = engine.describe()
    return OcrDocument(
        document_id=document_id,
        source_uri=str(source_path),
        engine=description.get("engine", engine.name),
        engine_version=description.get("engine_version"),
        pages=pages,
        duration_ms=duration_ms,
        engine_config=description.get("engine_config", {}),
    )
