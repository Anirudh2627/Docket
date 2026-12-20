"""uvicorn entry point: `uvicorn app.api.app:app`

Configuration via environment (documented in docs/service.md):
    DOCKET_DATA                 artifacts root (default: artifacts/api)
    DOCKET_ROUTING_POLICY       path to a policy JSON from select_thresholds.py
    DOCKET_RELIABILITY_MODEL    path to reports/reliability_v1/model.json
    DOCKET_MAX_UPLOAD_MB        upload cap (default 25)
    DOCKET_EXTRACTOR            "rule_based" (default), "deterministic",
                                "vlm_json", "vlm_ocr_assisted" or
                                "ocr_vlm_fusion"
    DOCKET_VLM_PRESET           smolvlm or qwen3_vl (VLM/fusion extractors)
    DOCKET_VLM_MODEL_ID         HF model id or local path (overrides preset)
    DOCKET_VLM_REVISION         HF revision pin (overrides preset)
    DOCKET_VLM_DEVICE           cpu, xpu, cuda, or auto
    DOCKET_VLM_DTYPE            float32, bfloat16 or float16
    DOCKET_VLM_PROMPT_STYLE     baseline, strict_flat or docket_flat
    DOCKET_VLM_MAX_NEW_TOKENS   generation cap (1..4096)
    DOCKET_VLM_MAX_IMAGE_EDGE   longest image edge in pixels; 0 disables resize
    DOCKET_VLM_CPU_FALLBACK     "1" allows CPU when xpu/cuda is unavailable
    DOCKET_VLM_ALLOW_DOWNLOAD   "1" permits an explicit weight download
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.api.routes import create_app
from app.api.service import DocketService, ServiceConfig
from app.routing.policy import RoutingPolicy


def vlm_config_from_env():
    """Build the VLM config from environment variables without loading weights."""
    from app.extraction.vlm import preset_config, vlm_config_from_dict

    cfg = {"allow_download": os.environ.get("DOCKET_VLM_ALLOW_DOWNLOAD") == "1"}
    for env_name, key in (
        ("DOCKET_VLM_MODEL_ID", "model_id"),
        ("DOCKET_VLM_REVISION", "model_revision"),
        ("DOCKET_VLM_DEVICE", "device"),
        ("DOCKET_VLM_DTYPE", "dtype"),
        ("DOCKET_VLM_PROMPT_STYLE", "prompt_style"),
        ("DOCKET_VLM_FAMILY", "model_family"),
    ):
        if value := os.environ.get(env_name):
            cfg[key] = value
    if value := os.environ.get("DOCKET_VLM_MAX_NEW_TOKENS"):
        cfg["max_new_tokens"] = int(value)
    if value := os.environ.get("DOCKET_VLM_MAX_IMAGE_EDGE"):
        edge = int(value)
        cfg["max_image_edge"] = None if edge == 0 else edge
    cfg["cpu_fallback"] = os.environ.get("DOCKET_VLM_CPU_FALLBACK") == "1"
    preset = os.environ.get("DOCKET_VLM_PRESET", "").strip().lower()
    if preset:
        return preset_config(preset, **cfg)
    return vlm_config_from_dict(cfg)


def service_from_env() -> DocketService:
    root = Path(os.environ.get("DOCKET_DATA", "artifacts/api"))

    policy = None
    policy_path = os.environ.get("DOCKET_ROUTING_POLICY")
    if policy_path:
        data = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        policy = RoutingPolicy.from_dict(data.get("policy", data))

    model_path = os.environ.get("DOCKET_RELIABILITY_MODEL")
    max_mb = float(os.environ.get("DOCKET_MAX_UPLOAD_MB", "25"))

    from app.pipeline import PipelineConfig

    keep_work = os.environ.get("DOCKET_KEEP_WORK", "") == "1"
    extractor_name = os.environ.get("DOCKET_EXTRACTOR", "rule_based").strip().lower()
    extractor = None
    if extractor_name != "rule_based":
        from app.extraction.base import get_extractor

        if extractor_name in ("vlm_json", "vlm_ocr_assisted"):
            extractor = get_extractor(
                extractor_name, config=vlm_config_from_env()
            )
        elif extractor_name == "ocr_vlm_fusion":
            vlm = get_extractor("vlm_json", config=vlm_config_from_env())
            extractor = get_extractor(
                "ocr_vlm_fusion", vlm_extractor=vlm
            )
        else:
            extractor = get_extractor(extractor_name)
        # One instance per process: the model loads once on the first job and
        # is reused, instead of reloading weights for every upload.
    return DocketService(
        ServiceConfig(
            db_path=root / "docket.sqlite3",
            uploads_dir=root / "uploads",
            work_dir=root / "work",
            max_upload_bytes=int(max_mb * 1024 * 1024),
            pipeline=PipelineConfig(
                keep_work=keep_work, extractor=extractor, extractor_name=extractor_name
            ),
            policy=policy,
            model_path=Path(model_path) if model_path else None,
        )
    )


app = create_app(service_from_env())
