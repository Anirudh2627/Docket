"""uvicorn entry point: `uvicorn app.api.app:app`

Configuration via environment (documented in docs/service.md):
    DOCKET_DATA                 artifacts root (default: artifacts/api)
    DOCKET_ROUTING_POLICY       path to a policy JSON from select_thresholds.py
    DOCKET_RELIABILITY_MODEL    path to reports/reliability_v1/model.json
    DOCKET_MAX_UPLOAD_MB        upload cap (default 25)
    DOCKET_EXTRACTOR            "rule_based" (default), "vlm_json" or
                                "vlm_ocr_assisted"
    DOCKET_VLM_MODEL_ID         HF model id or local path (VLM extractors)
    DOCKET_VLM_DEVICE           cpu (default), xpu, cuda, or auto
    DOCKET_VLM_DTYPE            float32 (default), bfloat16, float16
    DOCKET_VLM_ALLOW_DOWNLOAD   "1" permits an explicit weight download
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.api.routes import create_app
from app.api.service import DocketService, ServiceConfig
from app.routing.policy import RoutingPolicy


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

        kwargs = {}
        if extractor_name in ("vlm_json", "vlm_ocr_assisted"):
            from app.extraction.vlm import vlm_config_from_dict

            cfg = {
                "allow_download": os.environ.get("DOCKET_VLM_ALLOW_DOWNLOAD") == "1",
            }
            for env_name, key in (
                ("DOCKET_VLM_MODEL_ID", "model_id"),
                ("DOCKET_VLM_DEVICE", "device"),
                ("DOCKET_VLM_DTYPE", "dtype"),
            ):
                if value := os.environ.get(env_name):
                    cfg[key] = value
            kwargs["config"] = vlm_config_from_dict(cfg)
        # One instance per process: the model loads once on the first job and
        # is reused, instead of reloading weights for every upload.
        extractor = get_extractor(extractor_name, **kwargs)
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
