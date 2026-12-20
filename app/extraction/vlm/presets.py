"""Model presets for Docket VLM backends.

Presets only set configuration values. They never download weights and never
claim that a model works on a device. Installation and verification are
manual and documented in ``docs/models.md`` and ``docs/sprint7.md``.
"""

from __future__ import annotations

from typing import Any

from app.extraction.vlm.backend import VlmConfig

__all__ = [
    "QWEN3_VL_MODEL_ID",
    "QWEN3_VL_REVISION",
    "SMOLVLM_MODEL_ID",
    "SMOLVLM_REVISION",
    "preset_config",
]

SMOLVLM_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
#: Revision verified from the Hugging Face API on 2026-12-18. Existing local
#: caches may hold an earlier revision; pass --vlm-revision explicitly to pin.
SMOLVLM_REVISION = "753c1752602b5e739af7a7fa6947a635051897a3"

QWEN3_VL_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
#: Revision checked on the Hugging Face API (model card, Apache-2.0, 2.13B
#: parameters, 4.26 GB BF16 weights). XPU execution is NOT verified here.
QWEN3_VL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"


def preset_config(name: str, **overrides: Any) -> VlmConfig:
    """Return a validated config for a named backend preset.

    ``name`` is ``"smolvlm"`` or ``"qwen3_vl"``. Unknown keys in overrides
    raise ``TypeError`` (normal dataclass behavior).
    """
    key = name.strip().lower()
    if key in ("smolvlm", "smolvlm-500m", "smolvlm_500m"):
        base: dict[str, Any] = {
            "model_id": SMOLVLM_MODEL_ID,
            "model_revision": None,  # keep existing caches working by default
            "model_family": "smolvlm",
            "device": "auto",
            "dtype": "float32",
            "max_new_tokens": 256,
            "prompt_style": "strict_flat",
            "max_image_edge": 1024,
        }
    elif key in ("qwen3_vl", "qwen3-vl", "qwen3_vl_2b"):
        base = {
            "model_id": QWEN3_VL_MODEL_ID,
            "model_revision": QWEN3_VL_REVISION,
            "model_family": "qwen3_vl",
            "device": "auto",
            # BF16 weights are ~4.26 GB; fp32 would be ~8.5 GB and does not
            # fit the laptop's shared GPU budget. CPU fallback may require
            # float32; callers can override.
            "dtype": "bfloat16",
            "max_new_tokens": 256,
            "prompt_style": "docket_flat",
            "max_image_edge": 1280,
        }
    else:
        raise ValueError(
            f"unknown VLM preset {name!r}; available: smolvlm, qwen3_vl"
        )
    base.update(overrides)
    cfg = VlmConfig(**base)
    cfg.validate()
    return cfg
