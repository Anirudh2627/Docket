"""HTTP API: thin typed layer over DocketService.

Request/response bodies are Pydantic models (FastAPI validates both ends).
Document processing runs as a background task after the upload response —
adequate for a local demo; a real queue is deliberately NOT added until a
demonstrated need (spec rule).

Security notes (see docs/service.md for the full policy):
- uploads are size-capped and magic-sniffed before being stored
- stored files are renamed to the job id (user filenames never touch the FS)
- responses are JSON only; no uploaded content is ever rendered as HTML
- document text is not logged
"""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, FastAPI, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.api.service import DocketService, ServiceError
from app.common.contracts import FIELD_NAMES

router = APIRouter()

# set by create_app(); one app per process keeps this boring and testable
_service: DocketService | None = None


def svc() -> DocketService:
    if _service is None:
        raise RuntimeError("service not bound; call create_app() first")
    return _service


class SubmitResponse(BaseModel):
    job_id: str
    status: str
    filename: str


class JobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    filename: str | None = None
    document_id: str | None = None
    failure_stage: str | None = None
    failure_reason: str | None = None
    timings: dict[str, float] | None = None


class ReviewDecisionIn(BaseModel):
    field: str = Field(pattern=r"^[a-z_]+$")
    action: Literal["accept", "correct"]
    corrected_value: str | None = Field(default=None, max_length=2000)
    comment: str | None = Field(default=None, max_length=2000)


class ReviewSubmitIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=120)
    decisions: list[ReviewDecisionIn] = Field(min_length=1)


class ReviewEntryOut(BaseModel):
    document_id: str
    field: str
    action: str
    original_status: str | None
    original_value: str | None
    original_raw: str | None
    corrected_value: str | None
    reviewer: str
    comment: str | None
    created_at: str


class QueueItem(BaseModel):
    document_id: str
    job_id: str
    reasons: list[str]
    created_at: str
    has_reviews: bool = False


@router.get("/health")
def health() -> dict[str, Any]:
    service = svc()
    engine_ok, engine_reason = (True, None)
    try:
        ocr_engine = service._pipeline.ocr_engine  # noqa: SLF001 - health probe
        if ocr_engine is not None:
            engine_ok, engine_reason = ocr_engine.availability()
    except Exception as e:  # pragma: no cover
        engine_ok, engine_reason = False, str(e)
    return {
        "status": "ok",
        "version": "0.1.0",
        "ocr_engine_available": engine_ok,
        "ocr_engine_detail": engine_reason,
        "routing_model_loaded": service._model is not None,  # noqa: SLF001
    }


@router.post("/documents", response_model=SubmitResponse, status_code=202)
async def submit_document(file: UploadFile, background: BackgroundTasks) -> Any:
    content = await file.read()
    try:
        info = svc().submit(content, file.filename or "")
    except ServiceError as e:
        return JSONResponse(status_code=e.status_hint, content={"detail": e.message})
    background.add_task(_run_job, info["job_id"])
    return SubmitResponse(**info)


def _run_job(job_id: str) -> None:
    try:
        svc().process_job(job_id)
    except ServiceError:
        pass  # unknown job: nothing to do in the background


@router.get("/jobs/{job_id}", response_model=JobResponse)
def job_status(job_id: str) -> Any:
    job = svc().store.get_job(job_id)
    if job is None:
        return JSONResponse(status_code=404, content={"detail": f"unknown job {job_id!r}"})
    return JobResponse(
        job_id=job["job_id"],
        status=job["status"],
        filename=job["filename"],
        document_id=job["document_id"],
        failure_stage=job["failure_stage"],
        failure_reason=job["failure_reason"],
        timings=json.loads(job["timings_json"]) if job["timings_json"] else None,
    )


@router.get("/documents/{document_id}/extraction")
def extraction(document_id: str) -> Any:
    try:
        return svc().get_extraction(document_id)
    except ServiceError as e:
        return JSONResponse(status_code=e.status_hint, content={"detail": e.message})


@router.get("/review/queue", response_model=list[QueueItem])
def review_queue() -> Any:
    return [QueueItem(**item) for item in svc().review_queue()]


@router.post(
    "/review/{document_id}/decisions", response_model=list[ReviewEntryOut]
)
def submit_review(document_id: str, body: ReviewSubmitIn) -> Any:
    if any(d.field not in FIELD_NAMES for d in body.decisions):
        bad = [d.field for d in body.decisions if d.field not in FIELD_NAMES]
        return JSONResponse(
            status_code=422, content={"detail": f"unknown field(s): {bad}"}
        )
    try:
        entries = svc().submit_review(
            document_id, [d.model_dump() for d in body.decisions], body.reviewer
        )
    except ServiceError as e:
        return JSONResponse(status_code=e.status_hint, content={"detail": e.message})
    return [ReviewEntryOut(**e) for e in entries]


def create_app(service: DocketService) -> FastAPI:
    app = FastAPI(
        title="Docket",
        version="0.1.0",
        description="Receipt/invoice extraction with validation, reliability scoring and routing",
    )
    global _service
    _service = service
    app.include_router(router)
    return app
