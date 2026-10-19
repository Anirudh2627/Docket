"""uvicorn entry point: `uvicorn app.api.app:app`

Configuration via environment (documented in docs/service.md):
    DOCKET_DATA                 artifacts root (default: artifacts/api)
    DOCKET_ROUTING_POLICY       path to a policy JSON from select_thresholds.py
    DOCKET_RELIABILITY_MODEL    path to reports/reliability_v1/model.json
    DOCKET_MAX_UPLOAD_MB        upload cap (default 25)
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
    return DocketService(
        ServiceConfig(
            db_path=root / "docket.sqlite3",
            uploads_dir=root / "uploads",
            work_dir=root / "work",
            max_upload_bytes=int(max_mb * 1024 * 1024),
            pipeline=PipelineConfig(keep_work=keep_work),
            policy=policy,
            model_path=Path(model_path) if model_path else None,
        )
    )


app = create_app(service_from_env())
