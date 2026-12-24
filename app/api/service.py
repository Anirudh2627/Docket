"""Service layer: jobs, processing, routing, review — no HTTP in here.

The API routes and the Streamlit UI both drive this same object, so there is
one implementation of "what happens to a document".
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.api.store import JobStore
from app.calibration.estimator import ReliabilityModel
from app.common.contracts import ExtractedDocument
from app.pipeline import PipelineConfig, PipelineStatus, process_document
from app.review.core import (
    ReviewEntry,
    ReviewError,
    apply_reviews,
    authoritative_reviewed_fields,
)
from app.routing.policy import RoutingPolicy, route
from app.routing.scoring import view_from_document

log = logging.getLogger("docket.service")

MAX_UPLOAD_BYTES_DEFAULT = 25 * 1024 * 1024
_SAFE_EXT = re.compile(r"^\.(pdf|png|jpe?g|tif?f|bmp|webp)$", re.IGNORECASE)


class ServiceError(Exception):
    """Client-facing failure (bad upload, unknown id, ...)."""

    def __init__(self, message: str, *, status_hint: int = 400):
        self.message = message
        self.status_hint = status_hint
        super().__init__(message)


@dataclass
class ServiceConfig:
    db_path: Path
    uploads_dir: Path
    work_dir: Path
    max_upload_bytes: int = MAX_UPLOAD_BYTES_DEFAULT
    pipeline: PipelineConfig | None = None       # default: tesseract + rule_based
    policy: RoutingPolicy | None = None           # None -> strict runtime policy
    model_path: Path | None = None                # reliability model for scored routing
    save_ocr: bool = True


class DocketService:
    def __init__(self, config: ServiceConfig):
        self.config = config
        self.store = JobStore(config.db_path)
        config.uploads_dir.mkdir(parents=True, exist_ok=True)
        config.work_dir.mkdir(parents=True, exist_ok=True)
        # one document at a time: OCR + models are the RAM-heavy parts, and
        # the target hardware is a 16 GB laptop — never run them concurrently
        self._process_lock = threading.Lock()
        self._model: ReliabilityModel | None = None
        if config.model_path:
            self._model = ReliabilityModel.load(config.model_path)
        self._pipeline = config.pipeline or PipelineConfig()

    # -- submission ------------------------------------------------------------

    def submit(self, content: bytes, filename: str) -> dict[str, Any]:
        """Validate + park an upload, create a queued job. Returns job info.

        The stored file is named after the job id — the user-supplied name is
        kept for display only (no path traversal, no extension trust).
        """
        if not content:
            raise ServiceError("empty upload")
        if len(content) > self.config.max_upload_bytes:
            raise ServiceError(
                f"file too large: {len(content)} > {self.config.max_upload_bytes} bytes",
                status_hint=413,
            )
        ext = Path(filename or "").suffix.lower()
        if not _SAFE_EXT.match(ext or ""):
            raise ServiceError(
                f"unsupported file type {ext or '(none)'}; allowed: pdf/png/jpg/tiff/bmp/webp",
                status_hint=415,
            )
        # cheap magic sniff now for a fast 415; full validation happens in ingest
        if ext == ".pdf":
            if not content.startswith(b"%PDF-"):
                raise ServiceError("file content does not match .pdf", status_hint=415)
        else:
            head = content[:12]
            known = (
                head.startswith(b"\x89PNG\r\n\x1a\n")
                or head.startswith(b"\xff\xd8\xff")           # jpeg
                or head[:2] in (b"BM",)                        # bmp
                or head.startswith(b"II*\x00") or head.startswith(b"MM\x00*")  # tiff
            )
            if not known and not (head[:4] == b"RIFF" and content[8:12] == b"WEBP"):
                raise ServiceError("file content is not a recognized image", status_hint=415)

        job_id = uuid.uuid4().hex
        # store under a content-hash name: same bytes -> same stored file ->
        # same document_id at ingest (resubmissions dedupe naturally)
        content_sha = hashlib.sha256(content).hexdigest()
        stored = self.config.uploads_dir / f"{content_sha[:24]}{ext}"
        if not stored.exists():
            stored.write_bytes(content)
        display_name = re.sub(r"[^\w.\- ]", "_", Path(filename).name)[:120]
        self.store.create_job(job_id, display_name, str(stored))
        log.info("job %s queued (%d bytes)", job_id, len(content))
        return {"job_id": job_id, "status": "queued", "filename": display_name}

    # -- processing ----------------------------------------------------------

    def process_job(self, job_id: str) -> dict[str, Any]:
        """Run the pipeline + routing for one queued job (blocking)."""
        job = self.store.get_job(job_id)
        if job is None:
            raise ServiceError(f"unknown job {job_id!r}", status_hint=404)
        if job["status"] not in ("queued", "processing"):
            return job

        self.store.set_job_status(job_id, "processing")
        t0 = time.perf_counter()
        try:
            with self._process_lock:
                result = process_document(
                    Path(job["stored_path"]),
                    self.config.work_dir / job_id,
                    config=self._pipeline,
                )
        except Exception as e:  # pipeline is already defensive; belt and braces
            log.exception("job %s crashed", job_id)
            self.store.set_job_status(
                job_id, "failed", failure_stage="internal", failure_reason=f"{type(e).__name__}"
            )
            return self.store.get_job(job_id)

        if result.status is PipelineStatus.FAILED:
            self.store.set_job_status(
                job_id, "failed",
                failure_stage=result.failure_stage,
                failure_reason=result.failure_reason,
                timings=result.timings_ms,
            )
            return self.store.get_job(job_id)

        doc = result.document
        t_route = time.perf_counter()
        routing = self.route_document(doc)
        ocr_json = (
            result.ocr.model_dump_json() if (self.config.save_ocr and result.ocr) else None
        )
        self.store.save_document(
            doc.document_id, job_id, doc.model_dump_json(), routing, ocr_json
        )
        timings = dict(result.timings_ms)
        timings["route_and_save"] = round((time.perf_counter() - t_route) * 1000, 3)
        timings["total"] = round((time.perf_counter() - t0) * 1000, 3)
        self.store.set_job_status(
            job_id, "completed",
            document_id=doc.document_id,
            timings=timings,
        )
        log.info("job %s completed -> %s (%s)", job_id, doc.document_id, routing["decision"])
        return self.store.get_job(job_id)

    def route_document(
        self,
        doc: ExtractedDocument,
        *,
        extraction_version: str | None = None,
        reviews: Iterable[ReviewEntry | Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        policy = self.config.policy or RoutingPolicy(
            field_thresholds={"default": 0.5},  # status rule when no model is set
            required_fields=("total",),
            require_evidence=True,
        )
        reviewed_fields = authoritative_reviewed_fields(
            doc, reviews, extraction_version=extraction_version
        )
        view = view_from_document(
            doc, self._model, human_reviewed_fields=reviewed_fields
        )
        return route(view, policy).to_dict()

    # -- reads -----------------------------------------------------------------

    def get_extraction(self, document_id: str) -> dict[str, Any]:
        row = self.store.get_document(document_id)
        if row is None:
            raise ServiceError(f"unknown document {document_id!r}", status_hint=404)
        return {
            "document_id": document_id,
            "extraction": json.loads(row["extraction_json"]),
            "routing": json.loads(row["routing_json"]) if row["routing_json"] else None,
            "created_at": row["created_at"],
            "reviews": self.store.get_reviews(document_id),
        }

    def review_queue(self) -> list[dict[str, Any]]:
        queue = self.store.documents_by_decision("human_review")
        reviewed = self.store.reviewed_document_ids()
        for item in queue:
            item["has_reviews"] = item["document_id"] in reviewed
        return queue

    def page_image_path(self, document_id: str) -> Path | None:
        """Best-effort page image for the UI: rendered page if kept, else the
        uploaded file itself (single-image uploads)."""
        row = self.store.get_document(document_id)
        if row is None:
            return None
        doc = ExtractedDocument.model_validate_json(row["extraction_json"])
        for uri in doc.metadata.source_uris[1:]:
            p = Path(uri)
            if p.exists():
                return p
        job = self.store.get_job(row["job_id"])
        if job and job["stored_path"]:
            p = Path(job["stored_path"])
            if p.exists():
                return p
        return None

    # -- review ------------------------------------------------------------------

    def submit_review(
        self, document_id: str, decisions: list[dict[str, Any]], reviewer: str
    ) -> list[dict[str, Any]]:
        row = self.store.get_document(document_id)
        if row is None:
            raise ServiceError(f"unknown document {document_id!r}", status_hint=404)
        if not decisions:
            raise ServiceError("no decisions submitted")
        doc = ExtractedDocument.model_validate_json(row["extraction_json"])
        extraction_version = row["job_id"]
        try:
            updated, entries = apply_reviews(
                doc,
                decisions,
                reviewer=reviewer,
                extraction_version=extraction_version,
            )
        except ReviewError as e:
            raise ServiceError(str(e), status_hint=422) from e
        self.store.update_extraction(document_id, updated.model_dump_json())
        self.store.add_reviews(entries)
        # only reviews bound to this extraction and exact field state count
        reviews = self.store.reviews_for_extraction(document_id, extraction_version)
        routing = self.route_document(
            updated,
            extraction_version=extraction_version,
            reviews=reviews,
        )
        self.store.save_document(
            document_id, row["job_id"], updated.model_dump_json(), routing, row["ocr_json"]
        )
        return self.store.get_reviews(document_id)
