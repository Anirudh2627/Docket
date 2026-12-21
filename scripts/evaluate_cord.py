"""Unified CORD v2 evaluation runner for Sprint 7.

Backends (selected explicitly, never all models by default):

    ocr            original OCR + rule_based
    ocr_preprocess runtime-selected OCR preprocessing + rule_based
    deterministic  deterministic financial extractor over OCR
    smolvlm        image-only SmolVLM-500M (strict_flat prompt)
    qwen3_vl       image-only Qwen3-VL-2B (docket_flat prompt)
    ocr_smolvlm    OCR + SmolVLM fusion (deterministic OCR candidates + VLM)
    ocr_qwen3_vl   OCR + Qwen3-VL evidence-aware fusion
    fusion         same fusion implementation, VLM selected by --fusion-vlm
    all            fast CPU-only backends; add --include-models for VLM runs

Safety rules:
- The sealed ``test`` split is refused.
- The frozen ``eval`` split is refused unless ``--confirm-held-out`` is passed.
- Model downloads happen only with explicit ``--vlm-allow-download``.
- Ground truth is never passed into extraction code.
- Existing run directories are not overwritten unless ``--overwrite`` is set.

Examples:
    python scripts/evaluate_cord.py --split dev --backend ocr
    python scripts/evaluate_cord.py --split dev --backend ocr_preprocess \\
        --lang eng+ind --ocr-tessdata-dir data/tessdata
    python scripts/evaluate_cord.py --split dev --backend qwen3_vl --vlm-device xpu
    python scripts/evaluate_cord.py --split dev --backend ocr_qwen3_vl --vlm-device xpu
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.common.hashing import file_sha256  # noqa: E402
from app.common.normalization import MoneyParsePolicy  # noqa: E402
from app.evaluation.artifacts import collect_environment, git_info  # noqa: E402
from app.evaluation.evidence_metrics import (  # noqa: E402
    DocEval,
    FieldEval,
    risk_coverage_curve,
    summarize_evidence,
    summarize_selective,
)
from app.evaluation.normalizers import ComparisonPolicy  # noqa: E402
from app.evaluation.runner import (  # noqa: E402
    PredictionInput,
    evaluate_pairs,
    latency_stats,
)
from app.evaluation.selection import select_split_records  # noqa: E402
from app.extraction.base import ExtractionBackend  # noqa: E402
from app.extraction.deterministic import (  # noqa: E402
    DeterministicConfig,
    DeterministicFinancialExtractor,
)
from app.extraction.fusion import OcrVlmFusionExtractor  # noqa: E402
from app.extraction.rule_based import RuleBasedConfig, RuleBasedExtractor  # noqa: E402
from app.ingestion.datasets import get_adapter  # noqa: E402
from app.ingestion.documents import IngestionLimits  # noqa: E402
from app.ingestion.ocr import get_ocr_engine  # noqa: E402
from app.ingestion.splits import load_manifest  # noqa: E402
from app.pipeline import PipelineConfig, process_document  # noqa: E402
from app.routing.policy import RoutingPolicy, route  # noqa: E402
from app.routing.scoring import view_from_document  # noqa: E402
from app.validation.rules import ValidationConfig  # noqa: E402

BACKENDS = (
    "ocr",
    "ocr_preprocess",
    "deterministic",
    "smolvlm",
    "qwen3_vl",
    "ocr_smolvlm",
    "ocr_qwen3_vl",
    "fusion",
    "all",
)
FAST_BACKENDS = ("ocr", "ocr_preprocess", "deterministic")
MODEL_BACKENDS = ("smolvlm", "qwen3_vl", "ocr_smolvlm", "ocr_qwen3_vl")
OCR_CANDIDATE_BACKENDS = frozenset(
    {"ocr_preprocess", "deterministic", "ocr_smolvlm", "ocr_qwen3_vl", "fusion"}
)
DEFAULT_BLOCKING_WARNINGS = (
    "ocr_vlm_conflict",
    "ocr_preprocess_unconfirmed",
    "vlm_only_unverified",
    "evidence_not_found",
    "ambiguous_amount",
    "ambiguous_date",
    "arithmetic_unverified",
)
_VALUE_STATUSES = frozenset({"extracted", "validated", "needs_review"})


def _rate(num: int, den: int) -> float | None:
    return (num / den) if den else None


def _n_a(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _uses_ocr_candidates(backend: str, explicitly_enabled: bool) -> bool:
    return explicitly_enabled or backend in OCR_CANDIDATE_BACKENDS


def make_routing_policy(
    blocking_warning_codes: tuple[str, ...] = DEFAULT_BLOCKING_WARNINGS,
) -> RoutingPolicy:
    return RoutingPolicy(
        field_thresholds={"default": 0.5},
        required_fields=("total",),
        require_evidence=True,
        blocking_warning_codes=blocking_warning_codes,
    )


def _money_policy(name: str) -> MoneyParsePolicy:
    return MoneyParsePolicy.zero_decimal("IDR") if name == "idr" else MoneyParsePolicy()


def _extractor_model(extractor: ExtractionBackend) -> Any | None:
    if hasattr(extractor, "model"):
        return extractor.model
    inner = getattr(extractor, "vlm_extractor", None)
    if inner is not None and hasattr(inner, "model"):
        return inner.model
    return None


def _device_of(extractor: ExtractionBackend) -> str:
    model = _extractor_model(extractor)
    return getattr(model, "_device", None) or "cpu"


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in (
        "pydantic",
        "pypdfium2",
        "pytesseract",
        "pillow",
        "numpy",
        "torch",
        "transformers",
        "pyarrow",
    ):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def peak_rss_mb() -> float | None:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return counters.PeakWorkingSetSize / (1024 * 1024)
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage / 1024 if sys.platform != "darwin" else usage / (1024 * 1024)
    except Exception:
        return None


def _accelerator_peak_mb(device: str) -> float | None:
    if device not in ("xpu", "cuda"):
        return None
    try:
        import torch

        if device == "xpu":
            return torch.xpu.max_memory_allocated(0) / (1024 * 1024)
        return torch.cuda.max_memory_allocated(0) / (1024 * 1024)
    except Exception:
        return None


def _reset_accelerator_peak(device: str) -> None:
    if device not in ("xpu", "cuda"):
        return
    try:
        import torch

        if device == "xpu":
            torch.xpu.reset_peak_memory_stats()
        else:
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _total_latency_stats(timings: list[dict[str, float]]) -> dict[str, Any]:
    totals = sorted(sum(t.values()) for t in timings)
    if not totals:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    return {
        "n": len(totals),
        "mean_ms": round(statistics.fmean(totals), 2),
        "p50_ms": round(statistics.median(totals), 2),
        "p95_ms": round(totals[max(0, int(round(0.95 * (len(totals) - 1))))], 2),
    }


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _vlm_overrides(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if args.vlm_model_id:
        out["model_id"] = args.vlm_model_id
    if args.vlm_revision:
        out["model_revision"] = args.vlm_revision
    if args.vlm_family:
        out["model_family"] = args.vlm_family
    if args.vlm_device:
        out["device"] = args.vlm_device
    if args.vlm_dtype:
        out["dtype"] = args.vlm_dtype
    if args.vlm_max_new_tokens is not None:
        out["max_new_tokens"] = args.vlm_max_new_tokens
    if args.vlm_prompt_style:
        out["prompt_style"] = args.vlm_prompt_style
    if args.vlm_max_image_edge is not None:
        out["max_image_edge"] = None if args.vlm_max_image_edge == 0 else args.vlm_max_image_edge
    proc_kwargs: dict[str, Any] = {}
    for item in args.vlm_processor_kwarg:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--vlm-processor-kwarg expects KEY=JSON, got {item!r}")
        proc_kwargs[key.strip()] = json.loads(value)
    if proc_kwargs:
        out["processor_kwargs"] = proc_kwargs
    out["allow_download"] = bool(args.vlm_allow_download)
    out["capture_logprobs"] = bool(args.vlm_capture_logprobs)
    out["cpu_fallback"] = bool(args.vlm_cpu_fallback)
    return out


def build_extractor(
    backend: str,
    args: argparse.Namespace,
    money_policy: MoneyParsePolicy,
) -> ExtractionBackend:
    """Build one backend without loading weights."""
    if backend in ("ocr", "ocr_preprocess"):
        return RuleBasedExtractor(RuleBasedConfig(money_policy=money_policy))
    if backend == "deterministic":
        return DeterministicFinancialExtractor(
            DeterministicConfig(money_policy=money_policy)
        )
    # Model/fusion backends import lazily so OCR-only runs work without torch.
    from app.extraction.vlm import VlmJsonExtractor, preset_config

    overrides = _vlm_overrides(args)
    if backend == "smolvlm":
        cfg = preset_config("smolvlm", **overrides)
        return VlmJsonExtractor(cfg)
    if backend == "qwen3_vl":
        cfg = preset_config("qwen3_vl", **overrides)
        return VlmJsonExtractor(cfg)
    if backend in ("ocr_smolvlm", "ocr_qwen3_vl", "fusion"):
        if backend == "ocr_smolvlm":
            model_name = "smolvlm"
        elif backend == "ocr_qwen3_vl":
            model_name = "qwen3_vl"
        else:
            model_name = args.fusion_vlm
        cfg = preset_config(model_name, **overrides)
        vlm = VlmJsonExtractor(cfg)
        ocr_extractor = DeterministicFinancialExtractor(
            DeterministicConfig(money_policy=money_policy)
        )
        return OcrVlmFusionExtractor(vlm, ocr_extractor=ocr_extractor)
    raise ValueError(f"unknown backend: {backend!r}")


def _field_eval(
    rec: dict[str, Any], routing: dict[str, Any] | None
) -> dict[str, FieldEval]:
    out: dict[str, FieldEval] = {}
    routing_fields = (routing or {}).get("fields", {})
    for name, f in rec["fields"].items():
        if name == "line_items":
            continue
        inf = rec["inference"]["fields"][name]
        gt = rec["ground_truth"]["fields"][name]
        ev = f.get("pred_evidence") or {}
        pred_has_value = (
            inf.get("status") in _VALUE_STATUSES and inf.get("value") is not None
        )
        gt_present = gt.get("status") in _VALUE_STATUSES and gt.get("value") is not None
        out[name] = FieldEval(
            field=name,
            outcome=f["outcome"],
            pred_status=inf.get("status"),
            pred_has_value=pred_has_value,
            evidence_found=ev.get("evidence_found"),
            source_type=ev.get("source_type"),
            issue_codes=tuple(f.get("field_issue_codes") or []),
            gt_present=gt_present,
            accepted=(routing_fields.get(name) or {}).get("decision") == "approve",
            routing_decision=(routing_fields.get(name) or {}).get("decision"),
        )
    return out


def _extraction_summary(
    result_summary: dict[str, Any], docs: list[DocEval]
) -> dict[str, Any]:
    fields = result_summary["fields"]
    counts_sum = {
        key: sum(fm["counts"][key] for fm in fields.values())
        for key in (
            "correct",
            "correct_absent",
            "incorrect",
            "missed",
            "false_positive",
            "gt_unparseable",
            "skipped",
        )
    }
    n_scored = sum(fm["n_scored"] for fm in fields.values())
    gt_present = counts_sum["correct"] + counts_sum["incorrect"] + counts_sum["missed"]
    gt_absent = counts_sum["correct_absent"] + counts_sum["false_positive"]
    produced = counts_sum["correct"] + counts_sum["incorrect"] + counts_sum["false_positive"]
    precision_den = counts_sum["correct"] + counts_sum["incorrect"] + counts_sum["false_positive"]
    docs_meta = result_summary["documents"]
    for _name, fm in fields.items():
        c = fm["counts"]
        fm["gt_present_count"] = c["correct"] + c["incorrect"] + c["missed"]
        fm["gt_present_accuracy"] = _rate(c["correct"], fm["gt_present_count"])
        fm["all_slot_accuracy_note"] = (
            "accuracy includes correct_absent (GT-annotated absent) slots; "
            "read with gt_present_accuracy and recall"
        )
        fm["gt_absent_count"] = c["correct_absent"] + c["false_positive"]
    return {
        "documents": docs_meta,
        "fields": fields,
        "exact_document_accuracy": _rate(
            docs_meta["n_exact_match"], docs_meta["n_em_scoreable"]
        ),
        "exact_document_accuracy_denominator": docs_meta["n_em_scoreable"],
        "micro_field_accuracy_all_slots": _rate(
            counts_sum["correct"] + counts_sum["correct_absent"], n_scored
        ),
        "micro_field_accuracy_all_slots_denominator": n_scored,
        "all_slot_accuracy_note": (
            "All-slot accuracy includes GT-absent slots scored as correct_absent. "
            "A system that produces nothing can look high on this number; use "
            "gt_present_accuracy and recall as the primary extraction metrics."
        ),
        "field_precision_micro": _rate(
            counts_sum["correct"],
            counts_sum["correct"] + counts_sum["incorrect"] + counts_sum["false_positive"],
        ),
        "field_precision_micro_denominator": precision_den,
        "gt_present_field_recall_micro": _rate(counts_sum["correct"], gt_present),
        "gt_present_field_recall_micro_denominator": gt_present,
        "gt_present_field_accuracy_micro": _rate(counts_sum["correct"], gt_present),
        "gt_present_field_accuracy_micro_denominator": gt_present,
        "gt_present_fields": gt_present,
        "gt_absent_fields": gt_absent,
        "produced_fields": produced,
        "missing_field_count": counts_sum["missed"],
        "false_positive_count": counts_sum["false_positive"],
        "incorrect_field_count": counts_sum["incorrect"],
        "hallucination_count": counts_sum["false_positive"],
        "hallucination_rate_of_gt_absent": _rate(
            counts_sum["false_positive"], gt_absent
        ),
        "hallucination_denominator": gt_absent,
        # Backward-friendly aliases used by earlier summaries.
        "micro_field_accuracy": _rate(
            counts_sum["correct"] + counts_sum["correct_absent"], n_scored
        ),
        "gt_present_field_recall": _rate(counts_sum["correct"], gt_present),
        "missing_fields": counts_sum["missed"],
        "missing_field_rate": _rate(counts_sum["missed"], gt_present),
        "false_positive_fields": counts_sum["false_positive"],
        "hallucination_rate": _rate(counts_sum["false_positive"], gt_absent),
        "schema_valid_documents": sum(d.schema_valid for d in docs),
        "schema_valid_denominator": len(docs),
    }


def _report(summary: dict[str, Any]) -> str:
    ex = summary["extraction"]
    ev = summary["evidence"]
    sel = summary["selective"]
    perf = summary["performance"]
    backend = summary["backend"]
    extractor_info = backend["extractor"]
    git = summary["environment"]["git"]
    lines = [
        "# CORD evaluation (Sprint 7)",
        "",
        f"- Backend selection: `{backend['name']}`",
        f"- Extractor implementation: `{extractor_info['name']}` "
        f"v{extractor_info['version']}",
        f"- Dataset: `{summary['dataset']['name']}` {summary['dataset']['version']}",
        f"- Split: `{summary['split']['name']}` — "
        f"denominator {summary['split']['n_documents']} documents",
        f"- Device: `{perf['device']}`",
        f"- Git commit: `{git.get('commit')}` (dirty={git.get('dirty')})",
        "",
        "## Extraction",
        "",
        f"- Exact-document accuracy: {_n_a(ex['exact_document_accuracy'])} "
        f"({ex['documents']['n_exact_match']}/{ex['exact_document_accuracy_denominator']})",
        f"- GT-present field accuracy: {_n_a(ex['gt_present_field_accuracy_micro'])} "
        f"({ex['gt_present_field_accuracy_micro_denominator']} GT-present fields)",
        f"- GT-present field recall: {_n_a(ex['gt_present_field_recall_micro'])}",
        f"- Field precision (micro): {_n_a(ex['field_precision_micro'])} "
        f"({ex['field_precision_micro_denominator']} produced fields)",
        f"- All-slot accuracy: {_n_a(ex['micro_field_accuracy_all_slots'])} "
        f"(denominator {ex['micro_field_accuracy_all_slots_denominator']}; "
        "includes correct-absent — see note)",
        f"- Missing fields: {ex['missing_field_count']}",
        f"- False positives: {ex['false_positive_count']} "
        f"(rate of GT-absent: {_n_a(ex['hallucination_rate_of_gt_absent'])})",
        f"- Incorrect fields: {ex['incorrect_field_count']}",
        f"- Schema-valid documents: {ex['schema_valid_documents']}/"
        f"{ex['schema_valid_denominator']}",
        "",
        "All-slot accuracy note: " + ex["all_slot_accuracy_note"],
        "",
        "| Field | n scored | GT-present | Accuracy (all slots) | "
        "GT-present accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = ["subtotal", "tax", "total"] + [
        n for n in ex["fields"] if n not in ("subtotal", "tax", "total")
    ]
    for name in ordered:
        fm = ex["fields"].get(name)
        if not fm:
            continue
        if fm["n_scored"] == 0 and fm["counts"]["skipped"]:
            continue
        lines.append(
            f"| {name} | {fm['n_scored']} | {fm['gt_present_count']} | "
            f"{_n_a(fm['accuracy'])} | {_n_a(fm['gt_present_accuracy'])} | "
            f"{_n_a(fm['precision'])} | {_n_a(fm['recall'])} | {_n_a(fm['f1'])} |"
        )
    lines += [
        "",
        "## Evidence",
        "",
        f"- Produced fields: {ev['produced_fields']}",
        f"- Evidence-supported candidates: {ev['supported_candidate_count']}",
        f"- Unsupported candidates: {ev['unsupported_candidate_count']}",
        f"- Evidence match rate: {_n_a(ev['evidence_match_rate'])} "
        f"(denominator {ev['evidence_match_denominator']})",
        f"- Unresolved candidates: {ev['unresolved_candidate_count']} "
        f"(denominator {ev['unresolved_candidate_denominator']})",
        f"- OCR/VLM disagreements: {ev['ocr_vlm_disagreement_count']} "
        f"(rate {_n_a(ev['ocr_vlm_disagreement_rate'])})",
        "",
        "## Selective automation",
        "",
        f"- Accepted fields: {sel['accepted_fields']}",
        f"- Accepted-field precision: {_n_a(sel['accepted_field_precision'])} "
        f"(denominator {sel['accepted_field_precision_denominator']})",
        f"- Accepted-field error rate: {_n_a(sel['accepted_field_error_rate'])}",
        f"- GT-present coverage: {_n_a(sel['field_automation_coverage_of_gt_present'])} "
        f"(denominator {sel['field_coverage_denominator_gt_present']})",
        f"- Human-review rate: {_n_a(sel['human_review_rate'])} "
        f"(denominator {sel['documents']})",
        f"- Document decisions: {sel['document_decisions']}",
        f"- Auto-approved documents: {sel['auto_approved_documents']}",
        f"- Auto-approved documents with error: "
        f"{sel['auto_approved_documents_with_error']}",
        f"- Auto-approved document error rate: "
        f"{_n_a(sel['auto_approved_document_error_rate'])} "
        f"(denominator {sel['auto_approved_documents']})",
        "",
        "## Performance",
        "",
        f"- Model load: {_n_a(perf['model_load_s'])} s",
        f"- Total latency mean/median/P95: "
        f"{_n_a(perf['total_latency_ms']['mean_ms'])} / "
        f"{_n_a(perf['total_latency_ms']['p50_ms'])} / "
        f"{_n_a(perf['total_latency_ms']['p95_ms'])} ms "
        f"(n={perf['total_latency_ms']['n']})",
        f"- Peak process RSS: {_n_a(perf['peak_process_rss_mb'])} MB",
        f"- Peak accelerator memory: {_n_a(perf['accelerator_peak_mb'])} MB",
        f"- Wall time: {_n_a(perf['wall_time_s'])} s",
        "",
        "## Notes",
        "",
        "- Development boundary: only the 24-document dev subset is used "
        "during development.",
        "- Evidence match uses checked fields only; image-only VLM values are unchecked.",
        "- Heuristic risk ordering is not a calibrated correctness probability.",
        "- The 30-document held-out subset and the sealed CORD test split were not accessed.",
    ]
    return "\n".join(lines) + "\n"


def run_one(
    backend: str,
    args: argparse.Namespace,
    *,
    manifest: dict[str, Any],
    selected: list[Any],
    adapter: Any,
    out_dir: Path,
) -> dict[str, Any]:
    policy = _money_policy(args.money_policy)
    extractor = build_extractor(backend, args, policy)

    engine = None
    if extractor.requires_ocr:
        stages = tuple(s.strip() for s in args.ocr_preprocess_stages.split(",") if s.strip())
        candidate_selection = _uses_ocr_candidates(
            backend, bool(args.ocr_candidate_selection)
        )
        from app.ingestion.ocr.tesseract import TesseractConfig

        engine = get_ocr_engine(
            "tesseract",
            config=TesseractConfig(
                lang=args.lang,
                psm=args.psm,
                tessdata_dir=args.ocr_tessdata_dir,
                preprocess_stages=stages,
                upscale_factor=args.ocr_upscale_factor,
                candidate_selection=candidate_selection,
            ),
        )
        ok, reason = engine.availability()
        if not ok:
            raise RuntimeError(f"OCR engine unavailable: {reason}")

    model_load_s: float | None = None
    model = _extractor_model(extractor)
    if model is not None:
        t0 = time.perf_counter()
        model.load()
        model_load_s = round(time.perf_counter() - t0, 2)
        _reset_accelerator_peak(_device_of(extractor))

    routing_policy = make_routing_policy(tuple(args.block_warning))
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir / "work"
    config = PipelineConfig(
        limits=IngestionLimits(render_dpi=args.dpi),
        ocr_engine=engine,
        extractor=extractor,
        validation=ValidationConfig(arithmetic_tolerance_abs=Decimal("0.01")),
        keep_work=False,
    )
    comparison_policy = ComparisonPolicy(
        normalization="casefold_whitespace", amount_tolerance=Decimal("0")
    )

    pairs: list[PredictionInput] = []
    routing_by_id: dict[str, dict[str, Any]] = {}
    schema_valid_by_id: dict[str, bool] = {}
    timings: list[dict[str, float]] = []
    t_start = time.perf_counter()
    for i, rec in enumerate(selected):
        if rec.image_path is None:
            pairs.append(
                PredictionInput(
                    ground_truth=rec.ground_truth,
                    prediction=None,
                    pipeline_status="failed",
                    failure_stage="ingest",
                    failure_reason="no_image_for_record",
                )
            )
            routing_by_id[rec.document_id] = {
                "decision": "failed",
                "reasons": ["no_image_for_record"],
                "fields": {},
            }
            schema_valid_by_id[rec.document_id] = False
            continue
        res = process_document(rec.image_path, work_root / f"d{i:05d}", config=config)
        pairs.append(
            PredictionInput(
                ground_truth=rec.ground_truth,
                prediction=res.document,
                pipeline_status=res.status.value,
                failure_stage=res.failure_stage,
                failure_reason=res.failure_reason,
                pipeline_document_id=res.document_id,
                timings_ms=dict(res.timings_ms),
            )
        )
        timings.append(dict(res.timings_ms))
        if res.document is None:
            routing_by_id[rec.document_id] = {
                "decision": "failed",
                "reasons": [res.failure_reason or "pipeline_failed"],
                "fields": {},
            }
            schema_valid_by_id[rec.document_id] = False
        else:
            routed = route(view_from_document(res.document, None), routing_policy)
            routing_by_id[rec.document_id] = routed.to_dict()
            schema_valid_by_id[rec.document_id] = not any(
                issue.code == "schema_validation"
                for issue in res.document.validation_issues
            )
        if (i + 1) % 10 == 0:
            print(f"  [{backend}] processed {i + 1}/{len(selected)}", flush=True)

    run_meta = {
        "tool": "docket.evaluate_cord",
        "schema": "docket.cord_eval_config/1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "experiment_id": args.experiment_id or f"cord_{args.split}_{backend}",
        "backend": backend,
        "dataset": {
            "name": adapter.info.name,
            "version": adapter.info.version,
            "license": adapter.info.license,
            "source_revision": manifest.get("source_revision"),
            "root": str(args.root),
        },
        "split": args.split,
        "split_manifest": str(args.split_manifest),
        "split_manifest_sha256": file_sha256(args.split_manifest),
        "manifest_assignment_hash": manifest.get("assignment_hash"),
        "manifest_candidate_ids_hash": manifest.get("candidate_ids_hash"),
        "n_selected": len(selected),
        "document_ids": [r.document_id for r in selected],
        "extractor": {"name": extractor.name, "version": extractor.version},
        "ocr_engine": engine.describe() if engine is not None else None,
        "ocr_candidate_selection": bool(
            engine is not None and getattr(engine.config, "candidate_selection", False)
        ),
        "money_policy": args.money_policy,
        "routing_policy": routing_policy.to_dict(),
        "model": (
            model.describe() if model is not None and hasattr(model, "describe") else None
        ),
        "vlm_prompt": (
            extractor.prompt_info() if hasattr(extractor, "prompt_info") else None
        ),
        "package_versions": _package_versions(),
        "python": sys.version.split()[0],
        "arguments": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "func"
        },
    }
    result = evaluate_pairs(pairs, policy=comparison_policy, run_meta=run_meta)

    docs: list[DocEval] = []
    for rec in result.per_document:
        doc_id = rec["document_id"]
        routing = routing_by_id.get(doc_id)
        docs.append(
            DocEval(
                document_id=doc_id,
                pipeline_status=rec["pipeline"]["status"],
                exact_match=rec["exact_match"],
                fields=_field_eval(rec, routing),
                routing_decision=(routing or {}).get("decision"),
                routing_reasons=list((routing or {}).get("reasons", [])),
                schema_valid=schema_valid_by_id.get(doc_id, False),
            )
        )
        rec["routing"] = routing
        rec["schema_valid"] = schema_valid_by_id.get(doc_id, False)

    extraction = _extraction_summary(result.summary, docs)
    evidence = summarize_evidence(docs)
    selective = summarize_selective(docs)
    device = _device_of(extractor)
    performance = {
        "device": device,
        "model_load_s": model_load_s,
        "total_latency_ms": _total_latency_stats(timings),
        "stage_latency_ms": latency_stats(timings),
        "peak_process_rss_mb": (
            round(peak_rss_mb(), 1) if peak_rss_mb() is not None else None
        ),
        "accelerator_peak_mb": (
            round(_accelerator_peak_mb(device), 1)
            if _accelerator_peak_mb(device) is not None
            else None
        ),
        "wall_time_s": round(time.perf_counter() - t_start, 2),
    }
    provenance_path = args.root / "provenance.json"
    dataset_provenance = (
        json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance_path.exists()
        else None
    )
    environment = collect_environment(
        git=git_info(),
        ocr=engine.describe() if engine is not None else None,
        model=(
            model.describe()
            if model is not None and hasattr(model, "describe")
            else None
        ),
        device=device,
    )
    summary = {
        "schema": "docket.cord_eval/1",
        "dataset": {
            "name": adapter.info.name,
            "version": adapter.info.version,
            "license": adapter.info.license,
            "provenance": dataset_provenance,
        },
        "split": {
            "name": args.split,
            "n_documents": len(selected),
            "document_ids": [r.document_id for r in selected],
            "manifest": str(args.split_manifest),
            "manifest_sha256": file_sha256(args.split_manifest),
        },
        "backend": {
            "name": backend,
            "extractor": {"name": extractor.name, "version": extractor.version},
            "config": {
                "money_policy": args.money_policy,
                "ocr_candidate_selection": run_meta["ocr_candidate_selection"],
                "vlm_prompt": run_meta["vlm_prompt"],
                "model": run_meta["model"],
            },
        },
        "extraction": extraction,
        "evidence": evidence,
        "selective": selective,
        "risk_coverage": risk_coverage_curve(docs),
        "performance": performance,
        "environment": environment,
        "limitations": [
            "Real dataset split, not a production benchmark.",
            "CORD does not annotate supplier, address, date, or receipt number; "
            "those fields are excluded from scoring.",
            "CORD currency is a dataset-level hint, not per-document ground truth.",
            "The official CORD test split was not downloaded or accessed.",
            "A metric with no denominator is reported as null/n/a, never as zero.",
        ],
    }
    metrics = {
        "schema": "docket.cord_eval_metrics/1",
        "denominators": {
            "documents": len(selected),
            "exact_match_documents": extraction["exact_document_accuracy_denominator"],
            "gt_present_fields": extraction["gt_present_fields"],
            "gt_absent_fields": extraction["gt_absent_fields"],
            "produced_fields": extraction["produced_fields"],
            "evidence_checked_fields": evidence["evidence_match_denominator"],
            "accepted_fields": selective["accepted_field_precision_denominator"],
            "auto_approved_documents": selective["auto_approved_documents"],
        },
        "extraction": extraction,
        "evidence": evidence,
        "selective": selective,
        "performance": performance,
    }
    _write_json(out_dir / "run_config.json", run_meta)
    _write_json(out_dir / "summary.json", summary)
    _write_json(out_dir / "metrics.json", metrics)
    _write_json(out_dir / "environment.json", environment)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for rec in result.per_document:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(_report(summary), encoding="utf-8", newline="\n")
    print(_report(summary))
    print(f"outputs: {out_dir}")
    # Release weights explicitly so an "all --include-models" run never keeps
    # two large models in memory at the same time.
    if model is not None and hasattr(model, "unload"):
        model.unload()
    return summary


def validate_split_request(split: str, confirm_held_out: bool) -> str | None:
    """Return an error message when a split may not be run, else None."""
    if split == "test":
        return "the sealed test split is not available for evaluation."
    if split == "eval" and not confirm_held_out:
        return (
            "the eval split is the frozen 30-document held-out set. Run it only "
            "after the implementation is frozen, and pass --confirm-held-out."
        )
    return None


def ensure_output_dir_available(path: Path, overwrite: bool) -> str | None:
    """Protect earlier artifacts from accidental overwrite."""
    if path.exists() and any(path.iterdir()) and not overwrite:
        return (
            f"output directory {path} already exists; pass --overwrite or choose "
            "a new --out-dir"
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="cord")
    ap.add_argument("--root", type=Path, default=Path("data/raw/cord-v2-local"))
    ap.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("reports/sprint5_cord/cord_split_manifest.json"),
    )
    ap.add_argument("--split", default="dev")
    ap.add_argument("--backend", default="ocr", choices=BACKENDS)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--include-models", action="store_true")
    ap.add_argument("--confirm-held-out", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--experiment-id", default=None)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--money-policy", default="idr", choices=["idr", "auto"])
    # OCR
    ap.add_argument("--ocr-engine", default="tesseract", choices=["tesseract"])
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--psm", type=int, default=3)
    ap.add_argument(
        "--ocr-preprocess-stages",
        default="",
        help=(
            "comma-separated stages: grayscale,autocontrast,denoise,upscale,"
            "threshold,deskew,orientation,crop_receipt"
        ),
    )
    ap.add_argument("--ocr-upscale-factor", type=float, default=1.5)
    ap.add_argument("--ocr-tessdata-dir", default=None)
    ap.add_argument(
        "--ocr-candidate-selection",
        action="store_true",
        help=(
            "force runtime-selected OCR preprocessing candidates; enabled "
            "by default for ocr_preprocess, deterministic, ocr_smolvlm, "
            "ocr_qwen3_vl and fusion (the ocr baseline leaves it off)"
        ),
    )
    ap.add_argument(
        "--block-warning",
        action="append",
        default=list(DEFAULT_BLOCKING_WARNINGS),
        help="warning issue code that blocks auto-approval (repeatable)",
    )
    # VLM (all override presets; nothing downloads unless --vlm-allow-download)
    ap.add_argument("--vlm-model-id", default=None)
    ap.add_argument("--vlm-revision", default=None)
    ap.add_argument("--vlm-family", default=None, choices=["auto", "smolvlm", "qwen3_vl"])
    ap.add_argument("--vlm-device", default=None, choices=["cpu", "xpu", "cuda", "auto"])
    ap.add_argument("--vlm-dtype", default=None, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--vlm-max-new-tokens", type=int, default=None)
    ap.add_argument(
        "--vlm-prompt-style",
        default=None,
        choices=["baseline", "strict_flat", "docket_flat"],
    )
    ap.add_argument("--vlm-processor-kwarg", action="append", default=[], metavar="KEY=JSON")
    ap.add_argument("--vlm-allow-download", action="store_true")
    ap.add_argument("--vlm-capture-logprobs", action="store_true")
    ap.add_argument("--vlm-cpu-fallback", action="store_true")
    ap.add_argument(
        "--vlm-max-image-edge",
        type=int,
        default=None,
        help="override preset max image edge (0 disables resizing)",
    )
    ap.add_argument("--fusion-vlm", default="qwen3_vl", choices=["smolvlm", "qwen3_vl"])
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    split_error = validate_split_request(args.split, args.confirm_held_out)
    if split_error:
        print(f"ERROR: {split_error}", file=sys.stderr)
        return 2

    try:
        manifest = load_manifest(args.split_manifest)
    except (ValueError, OSError) as e:
        print(f"ERROR: cannot load split manifest: {e}", file=sys.stderr)
        return 2
    if args.split not in manifest["splits"]:
        print(
            f"ERROR: split {args.split!r} not in manifest "
            f"(available: {sorted(manifest['splits'])})",
            file=sys.stderr,
        )
        return 2
    split_ids = list(manifest["splits"][args.split])
    if args.limit is not None:
        split_ids = split_ids[: args.limit]
    if not split_ids:
        print(f"ERROR: split {args.split!r} is empty", file=sys.stderr)
        return 2

    adapter = get_adapter(args.dataset)
    records = {r.document_id: r for r in adapter.load_all(args.root)}
    selection = select_split_records(split_ids, records, manifest=manifest)
    if selection.missing_document_ids:
        print(
            "ERROR: manifest documents missing from adapter output: "
            f"{list(selection.missing_document_ids)}",
            file=sys.stderr,
        )
        return 2
    if selection.unexpected_document_ids:
        print(
            "ERROR: adapter output has image-backed documents absent from the "
            f"manifest: {list(selection.unexpected_document_ids)}",
            file=sys.stderr,
        )
        return 2
    selected = list(selection.selected)
    if not selected:
        print("ERROR: no documents selected", file=sys.stderr)
        return 2

    if args.backend == "all":
        backends = list(FAST_BACKENDS)
        if args.include_models:
            backends.extend(MODEL_BACKENDS)
    else:
        backends = [args.backend]

    if args.out_dir is None:
        base_out = Path("reports/sprint7/runs")
        if args.backend != "all":
            # One default directory per split+backend so runs never collide
            # and earlier artifacts are not overwritten by accident.
            base_out = base_out / f"{args.split}_{args.backend}"
    else:
        base_out = args.out_dir
    if args.backend == "all":
        base_out = base_out / args.split

    summaries: dict[str, Any] = {}
    for backend in backends:
        target = base_out if args.backend != "all" else base_out / backend
        dir_error = ensure_output_dir_available(target, args.overwrite)
        if dir_error:
            print(f"ERROR: {dir_error}", file=sys.stderr)
            return 2
        try:
            summaries[backend] = run_one(
                backend,
                args,
                manifest=manifest,
                selected=selected,
                adapter=adapter,
                out_dir=target,
            )
        except (RuntimeError, ValueError, OSError) as e:
            print(f"ERROR [{backend}]: {e}", file=sys.stderr)
            return 2
    if args.backend == "all":
        _write_json(base_out / "all_summary.json", summaries)
        print(f"combined summary: {base_out / 'all_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
