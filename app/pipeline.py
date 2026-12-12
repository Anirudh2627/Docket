"""End-to-end processing pipeline (Milestone 2 orchestrator).

Stages, each timed and each able to fail explicitly:

    ingest -> ocr -> extract -> validate

A failed stage produces ``ProcessingResult.status == FAILED`` with the stage
name and a reason; a failure is NEVER converted into an empty-but-successful
document. Rendered PDF pages are cleaned up unless ``keep_work`` is set;
source files are never modified or deleted.

RAM discipline for constrained hardware: pages are OCR'd one at a time and
engines/extractors are instantiated once per config and reused across a batch.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from app.common.contracts import ExtractedDocument
from app.extraction.base import ExtractionBackend, ExtractionOutput, get_extractor
from app.ingestion.documents import (
    IngestedDocument,
    IngestionError,
    IngestionLimits,
    ingest_document,
)
from app.ingestion.ocr import OcrDocument, get_ocr_engine
from app.ingestion.ocr.base import OcrEngine, OcrEngineUnavailableError, run_ocr
from app.validation.rules import ValidationConfig, validate_extraction

__all__ = [
    "PipelineConfig",
    "PipelineStatus",
    "ProcessingResult",
    "process_batch",
    "process_document",
]

FailureStage = Literal["ingest", "ocr", "extract", "validate"]


class PipelineStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PipelineConfig:
    limits: IngestionLimits = field(default_factory=IngestionLimits)
    #: Engine/extractor instances take precedence over names (useful for
    #: tests and for reusing loaded models across a batch).
    ocr_engine: OcrEngine | None = None
    ocr_engine_name: str = "tesseract"
    ocr_engine_kwargs: dict[str, Any] = field(default_factory=dict)
    extractor: ExtractionBackend | None = None
    extractor_name: str = "rule_based"
    extractor_kwargs: dict[str, Any] = field(default_factory=dict)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    #: Delete rendered PDF page images after processing (source files are
    #: never touched). Temp-file retention policy, documented in README.
    keep_work: bool = False
    #: Injectable 'today' for deterministic future-date checks in tests.
    today: date | None = None


@dataclass
class ProcessingResult:
    status: PipelineStatus
    source_path: Path
    document_id: str | None = None
    failure_stage: FailureStage | None = None
    failure_reason: str | None = None
    ingested: IngestedDocument | None = None
    ocr: OcrDocument | None = None
    extraction: ExtractionOutput | None = None
    #: Final validated document (None iff status == FAILED).
    document: ExtractedDocument | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


def _failure(
    path: Path,
    stage: FailureStage,
    reason: str,
    timings: dict[str, float],
    partial: dict[str, Any] | None = None,
) -> ProcessingResult:
    return ProcessingResult(
        status=PipelineStatus.FAILED,
        source_path=path,
        failure_stage=stage,
        failure_reason=reason[:500],  # reasons never contain document text
        timings_ms=timings,
        **(partial or {}),
    )


def process_document(
    path: Path | str,
    work_dir: Path | str,
    *,
    config: PipelineConfig | None = None,
) -> ProcessingResult:
    """Run the full pipeline on one file."""
    config = config or PipelineConfig()
    path = Path(path).expanduser()
    work_dir = Path(work_dir)
    timings: dict[str, float] = {}

    # -- stage 1: ingest ------------------------------------------------------
    t0 = time.perf_counter()
    try:
        ingested = ingest_document(path, work_dir, limits=config.limits)
    except IngestionError as e:
        return _failure(path, "ingest", e.reason, timings)
    except OSError as e:
        return _failure(path, "ingest", f"os_error:{type(e).__name__}", timings)
    timings["ingest"] = (time.perf_counter() - t0) * 1000

    try:
        # Configuration errors (unknown names, bad kwargs) are failures, not
        # exceptions: the documented contract is a FAILED result with a
        # reason, so a batch caller never crashes on one bad config.
        try:
            extractor = config.extractor or get_extractor(
                config.extractor_name, **config.extractor_kwargs
            )
        except Exception as e:
            return _failure(
                path, "extract", f"configuration_error:{type(e).__name__}:{e}", timings,
                {"document_id": ingested.document_id, "ingested": ingested},
            )

        # -- stage 2: OCR (skipped for image-native backends) -----------------
        ocr: OcrDocument | None = None
        if extractor.requires_ocr:
            try:
                engine = config.ocr_engine or get_ocr_engine(
                    config.ocr_engine_name, **config.ocr_engine_kwargs
                )
            except Exception as e:
                return _failure(
                    path, "ocr", f"configuration_error:{type(e).__name__}:{e}", timings,
                    {"document_id": ingested.document_id, "ingested": ingested},
                )
            t0 = time.perf_counter()
            try:
                ocr = run_ocr(
                    engine,
                    document_id=ingested.document_id,
                    source_path=ingested.source_path,
                    page_image_paths=ingested.page_image_paths,
                )
            except OcrEngineUnavailableError as e:
                return _failure(
                    path, "ocr", f"engine_unavailable:{e}", timings,
                    {"document_id": ingested.document_id, "ingested": ingested},
                )
            except Exception as e:  # engine crashes/timeouts: explicit failure
                return _failure(
                    path, "ocr", f"{type(e).__name__}:{e}", timings,
                    {"document_id": ingested.document_id, "ingested": ingested},
                )
            timings["ocr"] = (time.perf_counter() - t0) * 1000

        # -- stage 3: extract --------------------------------------------------
        t0 = time.perf_counter()
        try:
            output = extractor.extract(ingested, ocr)
        except Exception as e:
            return _failure(
                path, "extract", f"{type(e).__name__}:{e}", timings,
                {"document_id": ingested.document_id, "ingested": ingested, "ocr": ocr},
            )
        timings["extract"] = (time.perf_counter() - t0) * 1000

        # -- stage 4: validate ---------------------------------------------------
        t0 = time.perf_counter()
        try:
            validated = validate_extraction(
                output.document, config.validation, today=config.today
            )
        except Exception as e:
            return _failure(
                path, "validate", f"{type(e).__name__}:{e}", timings,
                {
                    "document_id": ingested.document_id,
                    "ingested": ingested,
                    "ocr": ocr,
                    "extraction": output,
                },
            )
        timings["validate"] = (time.perf_counter() - t0) * 1000
    finally:
        _cleanup(ingested, work_dir, keep=config.keep_work)

    return ProcessingResult(
        status=PipelineStatus.COMPLETED,
        source_path=path,
        document_id=ingested.document_id,
        ingested=ingested,
        ocr=ocr,
        extraction=output,
        document=validated,
        timings_ms=timings,
    )


def _cleanup(ingested: IngestedDocument, work_dir: Path, *, keep: bool) -> None:
    """Remove rendered page images (never the source file)."""
    if keep:
        return
    source = ingested.source_path.resolve()
    for p in ingested.page_image_paths:
        try:
            if p.resolve() != source and p.exists():
                p.unlink()
        except OSError:
            pass  # best-effort cleanup; documented
    # Remove the work dir when empty (renders only).
    try:
        if work_dir.exists() and not any(work_dir.iterdir()):
            work_dir.rmdir()
    except OSError:
        pass


def process_batch(
    paths: list[Path] | tuple[Path, ...],
    work_root: Path | str,
    *,
    config: PipelineConfig | None = None,
) -> list[ProcessingResult]:
    """Process many files; one failure never aborts the batch.

    Each document gets its own work subdirectory under ``work_root``.
    """
    config = config or PipelineConfig()
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    results: list[ProcessingResult] = []
    for i, path in enumerate(paths):
        results.append(process_document(path, work_root / f"doc_{i:05d}", config=config))
    if not config.keep_work:
        shutil.rmtree(work_root, ignore_errors=True)
    return results
