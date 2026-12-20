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
from app.extraction.vlm.presets import (
    QWEN3_VL_MODEL_ID,
    QWEN3_VL_REVISION,
    SMOLVLM_MODEL_ID,
    SMOLVLM_REVISION,
    preset_config,
)
from app.extraction.vlm.prompts import (
    DOCKET_FLAT_PROMPT_VERSION,
    OCR_ASSISTED_PROMPT_VERSION,
    PROMPT_VERSION,
    STRICT_PROMPT_VERSION,
    build_docket_flat_prompt,
    build_extraction_prompt,
)

__all__ = [
    "DOCKET_FLAT_PROMPT_VERSION",
    "OCR_ASSISTED_PROMPT_VERSION",
    "PROMPT_VERSION",
    "QWEN3_VL_MODEL_ID",
    "QWEN3_VL_REVISION",
    "SMOLVLM_MODEL_ID",
    "SMOLVLM_REVISION",
    "STRICT_PROMPT_VERSION",
    "HuggingFaceVlm",
    "VlmConfig",
    "VlmGeneration",
    "VlmJsonExtractor",
    "VlmModel",
    "VlmOcrAssistedExtractor",
    "VlmOutputParseError",
    "build_docket_flat_prompt",
    "build_extraction_prompt",
    "parse_vlm_output",
    "preset_config",
    "vlm_config_from_dict",
]


def vlm_config_from_dict(data: dict[str, Any]) -> VlmConfig:
    """Build a VlmConfig from plain CLI/JSON-safe data (validates keys)."""
    known = {f for f in VlmConfig.__dataclass_fields__}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown VLM config keys: {unknown}; known: {sorted(known)}")
    return VlmConfig(**data)
