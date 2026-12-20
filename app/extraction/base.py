"""Extraction backend interface.

Backends turn ingested documents (page images + optional normalized OCR)
into :class:`~app.common.contracts.ExtractedDocument` records. Milestone 2
ships a deterministic rule-based backend; Milestone 4 adds model backends
(layout-aware document model, compact VLM) behind this same interface so
ingestion and evaluation never change.

Contract:
- Field values a backend could not determine stay MISSING (or
  EXTRACTED_INVALID with the rejected raw text) — never guessed.
- Backends emit EXTRACTED / EXTRACTED_INVALID statuses; promotion to
  VALIDATED happens only in the validation stage (app/validation).
- Diagnostics (candidates, prompts, decoding config, timings) are returned
  alongside the document and recorded in experiment metadata.
- Backends must not load model weights at import time (M4 rule, stated here
  so the interface stays honest as backends are added).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from app.common.contracts import ExtractedDocument
from app.ingestion.documents import IngestedDocument
from app.ingestion.ocr.base import OcrDocument

__all__ = ["ExtractionBackend", "ExtractionOutput", "get_extractor"]


@dataclass
class ExtractionOutput:
    """Result of one backend run: the document plus audit diagnostics."""

    document: ExtractedDocument
    #: Candidate lists, selection reasons, engine/model config, prompts (M4).
    #: Must not contain full document text dumps.
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ExtractionBackend(ABC):
    """Replaceable structured-field extractor."""

    name: ClassVar[str]
    version: ClassVar[str]
    #: False for image-native backends (VLMs) that do not need an OCR stage.
    requires_ocr: ClassVar[bool] = True

    @abstractmethod
    def extract(
        self, ingested: IngestedDocument, ocr: OcrDocument | None
    ) -> ExtractionOutput:
        """Extract fields. Implementations time themselves and record the
        duration in ``document.metadata.duration_ms``."""


def get_extractor(name: str, **kwargs: Any) -> ExtractionBackend:
    """Registry lookup with lazy imports (no heavy deps at module load)."""
    import importlib

    key = name.strip().lower()
    specs = {
        "rule_based": ("app.extraction.rule_based", "RuleBasedExtractor"),
        "candidate": ("app.extraction.candidate", "CandidateExtractor"),
        "vlm_json": ("app.extraction.vlm", "VlmJsonExtractor"),
        "vlm_ocr_assisted": ("app.extraction.vlm", "VlmOcrAssistedExtractor"),
        "deterministic": ("app.extraction.deterministic", "DeterministicFinancialExtractor"),
        "ocr_vlm_fusion": ("app.extraction.fusion", "OcrVlmFusionExtractor"),
    }
    if key not in specs:
        raise ValueError(f"unknown extractor {name!r}; available: {', '.join(sorted(specs))}")
    module_name, class_name = specs[key]
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(**kwargs)
