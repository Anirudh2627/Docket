"""VLM JSON extraction backend (lazy: no weights load on import)."""

from __future__ import annotations

from typing import Any

from app.extraction.vlm.backend import (
    HuggingFaceVlm,
    VlmConfig,
    VlmGeneration,
    VlmJsonExtractor,
    VlmModel,
)
from app.extraction.vlm.ocr_assisted import VlmOcrAssistedExtractor
from app.extraction.vlm.parsing import VlmOutputParseError, parse_vlm_output
from app.extraction.vlm.prompts import (
    OCR_ASSISTED_PROMPT_VERSION,
    PROMPT_VERSION,
    build_extraction_prompt,
)

__all__ = [
    "OCR_ASSISTED_PROMPT_VERSION",
    "PROMPT_VERSION",
    "HuggingFaceVlm",
    "VlmConfig",
    "VlmGeneration",
    "VlmJsonExtractor",
    "VlmModel",
    "VlmOcrAssistedExtractor",
    "VlmOutputParseError",
    "build_extraction_prompt",
    "parse_vlm_output",
    "vlm_config_from_dict",
]


def vlm_config_from_dict(data: dict[str, Any]) -> VlmConfig:
    """Build a VlmConfig from plain CLI/JSON-safe data (validates keys)."""
    known = {f for f in VlmConfig.__dataclass_fields__}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown VLM config keys: {unknown}; known: {sorted(known)}")
    return VlmConfig(**data)
