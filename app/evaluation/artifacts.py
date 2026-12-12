"""Experiment artifact writer.

Every experiment directory must contain six files produced by ONE execution:

    run_config.json      what ran (dataset/split/manifest, backend, policy)
    predictions.jsonl    one record per document (inference + evaluation)
    summary.json         aggregate extraction metrics
    metrics.json         all supported metrics, with explicit denominators
    failure_analysis.json categorised failures
    environment.json     machine, dependency, engine, model, and git identity

Rules enforced here:

- Atomic writes: each file is written to a temporary sibling and `os.replace`d,
  so a crash never leaves a half-written artifact.
- Deterministic serialization: JSON keys are sorted and JSONL uses a compact,
  stable separator, so identical inputs produce byte-identical files.
- Schema checks: a required section missing from any artifact raises
  :class:`ArtifactError` before anything is written.
- No fabrication: values that were not measured are ``None`` with a ``reason``.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "ARTIFACT_FILES",
    "SCHEMA_VERSION",
    "ArtifactError",
    "build_failure_analysis",
    "build_metrics",
    "collect_environment",
    "git_info",
    "validate_artifact",
    "write_experiment",
]

SCHEMA_VERSION = "docket-experiment/1.0"

ARTIFACT_FILES = (
    "run_config.json",
    "predictions.jsonl",
    "summary.json",
    "metrics.json",
    "failure_analysis.json",
    "environment.json",
)

_REQUIRED_KEYS: dict[str, set[str]] = {
    "run_config": {
        "schema_version",
        "experiment_id",
        "dataset",
        "split",
        "manifest_assignment_hash",
        "backend",
        "evaluation",
        "seed",
        "thresholds",
        "git",
    },
    "summary": {"documents", "fields", "latency_ms", "comparison_policy"},
    "metrics": {"schema_version", "denominators", "extraction", "reliability", "routing"},
    "failure_analysis": {
        "schema_version",
        "categories",
        "pipeline_failures",
        "missing_fields",
        "incorrect_fields",
        "normalization_mismatches",
        "ocr_failures",
        "routing_errors",
    },
    "environment": {
        "schema_version",
        "python",
        "os",
        "dependencies",
        "ocr",
        "model",
        "hardware",
        "device",
        "git",
    },
}

_PREDICTION_KEYS = {"document_id", "pipeline", "inference", "ground_truth", "fields"}

_DEPENDENCIES = (
    "docket",
    "pydantic",
    "pillow",
    "pypdfium2",
    "pytesseract",
    "scikit-learn",
    "numpy",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class ArtifactError(ValueError):
    """Raised when an experiment artifact is incomplete or invalid."""


# ---------------------------------------------------------------------------
# Atomic, deterministic serialization
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _json_text(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _jsonl_text(rows: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    )


def validate_artifact(kind: str, obj: Any) -> None:
    """Check required top-level keys for one artifact type."""
    if kind not in _REQUIRED_KEYS:
        raise ArtifactError(f"unknown artifact kind: {kind!r}")
    if not isinstance(obj, dict):
        raise ArtifactError(f"{kind} must be a JSON object")
    missing = sorted(_REQUIRED_KEYS[kind] - set(obj))
    if missing:
        raise ArtifactError(f"{kind} is missing required keys: {missing}")


def _validate_predictions(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ArtifactError("predictions.jsonl must contain at least one record")
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ArtifactError(f"prediction record {i} is not an object")
        missing = sorted(_PREDICTION_KEYS - set(row))
        if missing:
            raise ArtifactError(f"prediction record {i} is missing keys: {missing}")
        inference = row["inference"]
        if not isinstance(inference, dict) or "fields" not in inference:
            raise ArtifactError(f"prediction record {i} has no inference.fields")


# ---------------------------------------------------------------------------
# Environment and git
# ---------------------------------------------------------------------------


def _run_git(args: list[str]) -> tuple[str | None, str | None]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as e:  # git not installed
        return None, f"git unavailable: {type(e).__name__}"
    if proc.returncode != 0:
        return None, (proc.stderr.strip() or f"git exited {proc.returncode}")
    return proc.stdout.strip(), None


def git_info() -> dict[str, Any]:
    """Commit, branch, and dirty state; explicit reason when unavailable."""
    commit, commit_err = _run_git(["rev-parse", "HEAD"])
    branch, branch_err = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status, status_err = _run_git(["status", "--porcelain"])
    dirty: bool | None = None
    reason = commit_err or branch_err or status_err
    if status_err is None and status is not None:
        dirty = bool(status)
    return {
        "commit": commit,
        "branch": branch,
        "dirty": dirty,
        "reason": reason,
    }


def _total_ram_bytes() -> int | None:
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        except (OSError, AttributeError):
            return None
        return None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
    return None


def _dependencies() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _DEPENDENCIES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def collect_environment(
    *,
    git: dict[str, Any] | None = None,
    ocr: dict[str, Any] | None = None,
    model: dict[str, Any] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Build environment.json. Unmeasured values stay None with a reason."""
    ram = _total_ram_bytes()
    return {
        "schema_version": SCHEMA_VERSION,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "os": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "dependencies": _dependencies(),
        "ocr": ocr or {
            "engine": None,
            "version": None,
            "reason": "no OCR engine was constructed for this run",
        },
        "model": model or {
            "id": None,
            "revision": None,
            "reason": "backend does not use pretrained weights",
        },
        "hardware": {
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
            "ram_bytes": ram,
            "ram_gb": (round(ram / (1024**3), 2) if ram else None),
            "ram_reason": None if ram else "total physical memory could not be read",
        },
        "device": device or "cpu",
        "git": git or git_info(),
    }


# ---------------------------------------------------------------------------
# Metric and failure aggregation
# ---------------------------------------------------------------------------


def build_metrics(
    summary: dict[str, Any],
    *,
    reliability: dict[str, Any] | None = None,
    routing: dict[str, Any] | None = None,
    statistics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """metrics.json from the run summary plus optional reliability/routing.

    A section that was not computed is present with ``available: false`` and an
    explicit reason; it is never omitted and never filled with a placeholder
    number.
    """
    fields = summary.get("fields", {})
    denominators = {
        "documents": summary.get("documents", {}).get("n_documents"),
        "documents_em_scoreable": summary.get("documents", {}).get("n_em_scoreable"),
        "fields": {
            name: {
                "n_scored": fm.get("n_scored"),
                "precision_denominator": fm.get("precision_denominator"),
                "recall_denominator": fm.get("recall_denominator"),
                "coverage_denominator": fm.get("coverage_denominator"),
            }
            for name, fm in fields.items()
        },
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "denominators": denominators,
        "extraction": {
            "available": True,
            "documents": summary.get("documents", {}),
            "fields": fields,
            "latency_ms": summary.get("latency_ms", {}),
            "cost_per_document": summary.get("cost_per_document", {}),
            "comparison_policy": summary.get("comparison_policy", {}),
        },
        "reliability": reliability
        or {
            "available": False,
            "reason": (
                "no reliability model was supplied to this extraction run; "
                "run scripts/train_estimator.py for Brier/ECE/AP on these predictions"
            ),
        },
        "routing": routing
        or {
            "available": False,
            "reason": (
                "no routing policy was supplied to this extraction run; "
                "run scripts/evaluate_routing.py on these predictions"
            ),
        },
        "statistics": statistics
        or {
            "available": False,
            "reason": "statistical evaluation was not computed for this run",
        },
    }


def build_failure_analysis(
    predictions: list[dict[str, Any]], summary: dict[str, Any]
) -> dict[str, Any]:
    """Categorise failures from per-document records (no hand entries)."""
    categories: dict[str, int] = {
        "pipeline_failures": 0,
        "field_misses": 0,
        "field_incorrect": 0,
        "field_false_positive": 0,
        "normalization_mismatches": 0,
        "gt_unparseable": 0,
    }
    pipeline_failures: list[dict[str, Any]] = []
    missing_fields: dict[str, dict[str, Any]] = {}
    incorrect_fields: dict[str, dict[str, Any]] = {}
    false_positives: dict[str, dict[str, Any]] = {}
    normalization_mismatches: list[dict[str, Any]] = []
    by_stage: dict[str, int] = {}

    for row in predictions:
        doc_id = row.get("document_id")
        pipeline = row.get("pipeline", {})
        if pipeline.get("status") != "completed":
            categories["pipeline_failures"] += 1
            stage = pipeline.get("failure_stage") or "unknown"
            by_stage[stage] = by_stage.get(stage, 0) + 1
            pipeline_failures.append(
                {
                    "document_id": doc_id,
                    "failure_stage": pipeline.get("failure_stage"),
                    "failure_reason": pipeline.get("failure_reason"),
                }
            )
        for name, rec in row.get("fields", {}).items():
            outcome = rec.get("outcome")
            if outcome == "missed":
                categories["field_misses"] += 1
                entry = missing_fields.setdefault(
                    name, {"count": 0, "by_reason": {}, "documents": []}
                )
                entry["count"] += 1
                reason = rec.get("miss_reason") or "unknown"
                entry["by_reason"][reason] = entry["by_reason"].get(reason, 0) + 1
                entry["documents"].append(doc_id)
            elif outcome == "incorrect":
                categories["field_incorrect"] += 1
                entry = incorrect_fields.setdefault(name, {"count": 0, "documents": []})
                entry["count"] += 1
                entry["documents"].append(doc_id)
                if (
                    rec.get("pred_raw") is not None
                    and rec.get("pred_raw") == rec.get("gt_raw")
                ):
                    categories["normalization_mismatches"] += 1
                    normalization_mismatches.append(
                        {
                            "document_id": doc_id,
                            "field": name,
                            "pred_raw": rec.get("pred_raw"),
                            "gt_raw": rec.get("gt_raw"),
                            "pred_normalized": rec.get("pred_normalized"),
                            "gt_normalized": rec.get("gt_normalized"),
                        }
                    )
            elif outcome == "false_positive":
                categories["field_false_positive"] += 1
                entry = false_positives.setdefault(name, {"count": 0, "documents": []})
                entry["count"] += 1
                entry["documents"].append(doc_id)
            elif outcome == "gt_unparseable":
                categories["gt_unparseable"] += 1

    documents = summary.get("documents", {})
    return {
        "schema_version": SCHEMA_VERSION,
        "categories": categories,
        "denominators": {
            "documents": documents.get("n_documents"),
            "documents_with_pipeline_failure": documents.get("n_pipeline_failures"),
        },
        "pipeline_failures": pipeline_failures,
        "pipeline_failures_by_stage": by_stage,
        "missing_fields": missing_fields,
        "incorrect_fields": incorrect_fields,
        "false_positive_fields": false_positives,
        "normalization_mismatches": normalization_mismatches,
        "ocr_failures": {
            "pipeline_stage_ocr": by_stage.get("ocr", 0),
            "not_extracted_misses": sum(
                entry["by_reason"].get("not_extracted", 0)
                for entry in missing_fields.values()
            ),
            "note": (
                "an OCR failure is only claimed when the pipeline failed at the "
                "OCR stage; not_extracted misses are counted separately because "
                "their cause is not proven"
            ),
        },
        "extraction_failures": {
            "pipeline_stage_extract": by_stage.get("extract", 0),
            "invalid_field_values": sum(
                1 for row in predictions for rec in row.get("fields", {}).values()
                if rec.get("pred_status") == "extracted_invalid"
            ),
        },
        "routing_errors": {
            "available": False,
            "reason": "routing was not evaluated in this extraction run",
        },
    }


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def write_experiment(
    out_dir: Path | str,
    *,
    run_config: dict[str, Any],
    predictions: list[dict[str, Any]],
    summary: dict[str, Any],
    metrics: dict[str, Any],
    failure_analysis: dict[str, Any],
    environment: dict[str, Any],
) -> Path:
    """Validate and atomically write all six artifacts into ``out_dir``."""
    out_dir = Path(out_dir)
    run_config.setdefault("schema_version", SCHEMA_VERSION)
    summary = {"schema_version": SCHEMA_VERSION, **summary}

    validate_artifact("run_config", run_config)
    validate_artifact("summary", summary)
    validate_artifact("metrics", metrics)
    validate_artifact("failure_analysis", failure_analysis)
    validate_artifact("environment", environment)
    _validate_predictions(predictions)

    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_dir / "predictions.jsonl", _jsonl_text(predictions))
    _atomic_write_text(out_dir / "summary.json", _json_text(summary))
    _atomic_write_text(out_dir / "metrics.json", _json_text(metrics))
    _atomic_write_text(
        out_dir / "failure_analysis.json", _json_text(failure_analysis)
    )
    _atomic_write_text(out_dir / "environment.json", _json_text(environment))
    _atomic_write_text(out_dir / "run_config.json", _json_text(run_config))
    return out_dir
