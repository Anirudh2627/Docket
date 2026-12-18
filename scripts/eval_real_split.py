"""Evaluate one real dataset split with extraction, evidence and routing metrics.

This driver is for real-world datasets (Sprint 5: CORD v2). It uses the same
pipeline and comparison harness as ``scripts/run_evaluation.py`` but adds the
metrics that a real evaluation needs:

- extraction: exact-document accuracy, per-field P/R/F1, missing,
  hallucination, schema-valid rates;
- evidence: checked/grounded/unsupported rates, field-assignment errors,
  OCR/VLM disagreements;
- selective automation: field coverage, accepted-field precision and error
  rate, document review/auto-approval rates, risk-coverage curve;
- performance: per-stage mean/median/P95 latency, model load time, peak RSS
  and peak XPU memory.

It never downloads weights unless ``--vlm-allow-download`` is passed, and it
refuses the sealed ``test`` split. The split manifest is the authority for
which documents run.

Usage:
    python scripts/eval_real_split.py --dataset cord \
        --root data/raw/cord-v2-local \
        --split-manifest reports/sprint5_cord/cord_split_manifest.json \
        --split dev --extractor rule_based \
        --out-dir reports/sprint5_cord/runs/dev_rule_based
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
from app.evaluation.artifacts import (  # noqa: E402
    collect_environment,
    git_info,
)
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
from app.extraction.base import get_extractor  # noqa: E402
from app.extraction.rule_based import RuleBasedConfig, RuleBasedExtractor  # noqa: E402
from app.ingestion.datasets import get_adapter  # noqa: E402
from app.ingestion.documents import IngestionLimits  # noqa: E402
from app.ingestion.ocr import get_ocr_engine  # noqa: E402
from app.ingestion.splits import load_manifest  # noqa: E402
from app.pipeline import PipelineConfig, process_document  # noqa: E402
from app.routing.policy import RoutingPolicy, route  # noqa: E402
from app.routing.scoring import view_from_document  # noqa: E402
from app.validation.rules import ValidationConfig  # noqa: E402


def make_routing_policy(blocking_warning_codes: tuple[str, ...] = ()) -> RoutingPolicy:
    return RoutingPolicy(
        field_thresholds={"default": 0.5},
        required_fields=("total",),
        require_evidence=True,
        blocking_warning_codes=blocking_warning_codes,
    )


ROUTING_POLICY = make_routing_policy()
_VALUE_STATUSES = frozenset({"extracted", "validated", "needs_review"})


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in (
        "pydantic",
        "pypdfium2",
        "pytesseract",
        "pillow",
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
    """Peak resident set size of this process, cross-platform best effort."""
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


def _device_of(extractor: Any) -> str:
    model = getattr(extractor, "model", None)
    return getattr(model, "_device", None) or "cpu"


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


def _money_policy(name: str) -> MoneyParsePolicy:
    if name == "idr":
        return MoneyParsePolicy.zero_decimal("IDR")
    return MoneyParsePolicy()


def _build_extractor(args: argparse.Namespace, policy: MoneyParsePolicy):
    if args.extractor == "rule_based":
        return RuleBasedExtractor(RuleBasedConfig(money_policy=policy))
    if args.extractor == "candidate":
        return get_extractor("candidate")
    from app.extraction.vlm import (
        VlmConfig,
        VlmJsonExtractor,
        VlmOcrAssistedExtractor,
    )

    proc_kwargs: dict[str, Any] = {}
    for item in args.vlm_processor_kwarg:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--vlm-processor-kwarg expects KEY=JSON, got {item!r}")
        proc_kwargs[key.strip()] = json.loads(value)
    cfg = VlmConfig(
        model_id=args.vlm_model_id,
        model_revision=args.vlm_revision,
        device=args.vlm_device,
        dtype=args.vlm_dtype,
        max_new_tokens=args.vlm_max_new_tokens,
        allow_download=args.vlm_allow_download,
        processor_kwargs=proc_kwargs,
        capture_logprobs=args.vlm_capture_logprobs,
        money_policy=policy,
        prompt_style=args.vlm_prompt_style,
    )
    if args.extractor == "vlm_json":
        return VlmJsonExtractor(cfg)
    return VlmOcrAssistedExtractor(
        cfg,
        rule_based=RuleBasedExtractor(RuleBasedConfig(money_policy=policy)),
    )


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
        gt_present = (
            gt.get("status") in _VALUE_STATUSES and gt.get("value") is not None
        )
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


def _total_latency_stats(timings: list[dict[str, float]]) -> dict[str, Any]:
    totals = sorted(sum(t.values()) for t in timings)
    if not totals:
        return {"n": 0}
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


def _report(summary: dict[str, Any]) -> str:
    ex = summary["extraction"]
    ev = summary["evidence"]
    sel = summary["selective"]
    perf = summary["performance"]
    lines = [
        "# Real-split evaluation",
        "",
        f"- Dataset: `{summary['dataset']['name']}` {summary['dataset']['version']}",
        f"- Split: `{summary['split']['name']}` ({summary['split']['n_documents']} documents)",
        f"- Extractor: `{summary['extractor']['name']}` v{summary['extractor']['version']}",
        f"- Device: `{summary['performance']['device']}`",
        "",
        "## Extraction",
        "",
        f"- Exact-document accuracy: {ex['documents']['n_exact_match']}/"
        f"{ex['documents']['n_em_scoreable']}",
        f"- Micro field accuracy: {ex['micro_field_accuracy']}",
        f"- Macro field accuracy: {ex['macro_field_accuracy']}",
        f"- Missing-field rate: {ex['missing_field_rate']} "
        f"({ex['missing_fields']}/{ex['gt_present_fields']})",
        f"- Hallucination rate: {ex['hallucination_rate']} "
        f"({ex['false_positive_fields']}/{ex['gt_absent_fields']})",
        f"- Schema-valid documents: {ex['schema_valid_documents']}/"
        f"{ex['documents']['n_documents']}",
        "",
        "| Field | n | Accuracy | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for name, fm in ex["fields"].items():
        if fm["n_scored"] == 0:
            continue
        lines.append(
            f"| {name} | {fm['n_scored']} | {fm['accuracy']} | {fm['precision']} | "
            f"{fm['recall']} | {fm['f1']} |"
        )
    lines += [
        "",
        "## Evidence",
        "",
        f"- Evidence checked: {ev['evidence_checked_fields']}/"
        f"{ev['produced_fields']} produced fields",
        f"- Evidence match rate: {ev['evidence_match_rate']} "
        f"({ev['evidence_grounded_fields']}/{ev['evidence_checked_fields']})",
        f"- Unsupported prediction rate: {ev['unsupported_prediction_rate']} "
        f"({ev['evidence_unsupported_fields']}/{ev['produced_fields']})",
        f"- Incorrect field-assignment rate: "
        f"{ev['incorrect_field_assignment_rate']} "
        f"({ev['field_assignment_error_fields']}/{ev['field_assignment_denominator']})",
        f"- OCR/VLM disagreement rate: {ev['ocr_vlm_disagreement_rate']} "
        f"({ev['ocr_vlm_conflict_fields']}/{ev['ocr_vlm_disagreement_denominator']})",
        "",
        "## Selective automation",
        "",
        f"- Accepted fields: {sel['accepted_fields']} "
        f"(precision {sel['accepted_field_precision']}, "
        f"error rate {sel['accepted_field_error_rate']})",
        f"- Field coverage of produced values: "
        f"{sel['field_automation_coverage_of_produced']}",
        f"- Field coverage of GT-present fields: "
        f"{sel['field_automation_coverage_of_gt_present']}",
        f"- Document decisions: {sel['document_decisions']}",
        f"- Human-review rate: {sel['human_review_rate']}",
        f"- Auto-approved document error rate: "
        f"{sel['auto_approved_document_error_rate']} "
        f"({sel['auto_approved_documents_with_error']}/"
        f"{sel['auto_approved_documents']})",
        "",
        "## Performance",
        "",
        f"- Model load: {perf['model_load_s']} s",
        f"- Total latency mean/median/P95: {perf['total_latency_ms']['mean_ms']} / "
        f"{perf['total_latency_ms']['p50_ms']} / {perf['total_latency_ms']['p95_ms']} ms",
        f"- Peak process RSS: {perf['peak_process_rss_mb']} MB",
        f"- Peak accelerator memory: {perf['accelerator_peak_mb']} MB",
        "",
        "## Notes",
        "",
        "- This is a real dataset split, not a production benchmark.",
        "- Evidence match uses only checked fields; image-only VLM values are "
        "unchecked, not verified.",
        "- Risk-coverage ordering is heuristic, not a calibrated probability.",
        "- The official CORD test split was not downloaded or accessed.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="cord")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--extractor",
        default="rule_based",
        choices=["rule_based", "candidate", "vlm_json", "vlm_ocr_assisted"],
    )
    ap.add_argument("--ocr-engine", default="tesseract")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--psm", type=int, default=3)
    ap.add_argument(
        "--ocr-preprocess-stages",
        default="",
        help="comma-separated stages: grayscale,autocontrast,denoise,upscale,threshold,deskew",
    )
    ap.add_argument("--ocr-upscale-factor", type=float, default=1.5)
    ap.add_argument("--ocr-tessdata-dir", default=None)
    ap.add_argument(
        "--block-warning",
        action="append",
        default=[],
        help="warning issue code that blocks auto-approval (repeatable)",
    )
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--money-policy", default="idr", choices=["idr", "auto"])
    ap.add_argument("--vlm-model-id", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--vlm-revision", default=None)
    ap.add_argument(
        "--vlm-device", default="auto", choices=["cpu", "xpu", "cuda", "auto"]
    )
    ap.add_argument(
        "--vlm-dtype", default="float32", choices=["float32", "bfloat16", "float16"]
    )
    ap.add_argument("--vlm-max-new-tokens", type=int, default=256)
    ap.add_argument(
        "--vlm-processor-kwarg", action="append", default=[], metavar="KEY=JSON"
    )
    ap.add_argument("--vlm-allow-download", action="store_true")
    ap.add_argument("--vlm-capture-logprobs", action="store_true")
    ap.add_argument(
        "--vlm-prompt-style",
        default="baseline",
        choices=["baseline", "strict_flat"],
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--experiment-id", default=None)
    args = ap.parse_args(argv)

    if args.split == "test":
        print(
            "ERROR: the sealed test split is not available for evaluation.",
            file=sys.stderr,
        )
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

    policy = _money_policy(args.money_policy)
    try:
        extractor = _build_extractor(args, policy)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    engine = None
    if extractor.requires_ocr:
        try:
            if args.ocr_engine == "tesseract":
                from app.ingestion.ocr.tesseract import TesseractConfig

                stages = tuple(
                    s.strip() for s in args.ocr_preprocess_stages.split(",") if s.strip()
                )
                engine = get_ocr_engine(
                    "tesseract",
                    config=TesseractConfig(
                        lang=args.lang,
                        psm=args.psm,
                        tessdata_dir=args.ocr_tessdata_dir,
                        preprocess_stages=stages,
                        upscale_factor=args.ocr_upscale_factor,
                    ),
                )
            else:
                engine = get_ocr_engine(args.ocr_engine)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        ok, reason = engine.availability()
        if not ok:
            print(f"ERROR: OCR engine unavailable: {reason}", file=sys.stderr)
            return 2

    model_load_s: float | None = None
    if args.extractor in ("vlm_json", "vlm_ocr_assisted"):
        t0 = time.perf_counter()
        try:
            extractor.model.load()  # type: ignore[attr-defined]
        except Exception as e:
            print(f"ERROR: VLM model cannot load: {e}", file=sys.stderr)
            return 2
        model_load_s = round(time.perf_counter() - t0, 2)
        _reset_accelerator_peak(_device_of(extractor))

    routing_policy = make_routing_policy(tuple(args.block_warning))
    out_dir = args.out_dir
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
            routing = route(view_from_document(res.document, None), routing_policy)
            routing_by_id[rec.document_id] = routing.to_dict()
            schema_valid_by_id[rec.document_id] = not any(
                issue.code == "schema_validation"
                for issue in res.document.validation_issues
            )
        if (i + 1) % 10 == 0:
            print(f"  processed {i + 1}/{len(selected)}", flush=True)

    run_meta = {
        "tool": "docket.eval_real_split",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": adapter.info.name,
        "dataset_version": adapter.info.version,
        "dataset_license": adapter.info.license,
        "dataset_root": str(args.root),
        "split": args.split,
        "split_manifest": str(args.split_manifest),
        "split_manifest_sha256": file_sha256(args.split_manifest),
        "manifest_assignment_hash": manifest.get("assignment_hash"),
        "manifest_candidate_ids_hash": manifest.get("candidate_ids_hash"),
        "n_selected": len(selected),
        "document_ids": [r.document_id for r in selected],
        "extractor": {"name": extractor.name, "version": extractor.version},
        "ocr_engine": engine.describe() if engine is not None else None,
        "money_policy": args.money_policy,
        "routing_policy": routing_policy.to_dict(),
        "vlm": (
            {
                "model_id": args.vlm_model_id,
                "revision": args.vlm_revision,
                "device": args.vlm_device,
                "dtype": args.vlm_dtype,
                "max_new_tokens": args.vlm_max_new_tokens,
                "processor_kwargs": args.vlm_processor_kwarg,
                "allow_download": args.vlm_allow_download,
                "prompt": (
                    extractor.prompt_info()
                    if hasattr(extractor, "prompt_info")
                    else None
                ),
            }
            if args.extractor in ("vlm_json", "vlm_ocr_assisted")
            else None
        ),
        "package_versions": _package_versions(),
        "python": sys.version.split()[0],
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

    fields = result.summary["fields"]
    micro_correct = sum(
        fm["counts"]["correct"] + fm["counts"]["correct_absent"]
        for fm in fields.values()
    )
    micro_scored = sum(fm["n_scored"] for fm in fields.values())
    macro_values = [fm["accuracy"] for fm in fields.values() if fm["accuracy"] is not None]
    gt_present = sum(
        fm["counts"]["correct"] + fm["counts"]["incorrect"] + fm["counts"]["missed"]
        for fm in fields.values()
    )
    gt_absent = sum(
        fm["counts"]["correct_absent"] + fm["counts"]["false_positive"]
        for fm in fields.values()
    )
    missing = sum(fm["counts"]["missed"] for fm in fields.values())
    false_positive = sum(fm["counts"]["false_positive"] for fm in fields.values())
    extraction = {
        "documents": result.summary["documents"],
        "fields": fields,
        "micro_field_accuracy": (micro_correct / micro_scored) if micro_scored else None,
        "macro_field_accuracy": (
            statistics.fmean(macro_values) if macro_values else None
        ),
        "gt_present_fields": gt_present,
        "gt_absent_fields": gt_absent,
        "missing_fields": missing,
        "missing_field_rate": (missing / gt_present) if gt_present else None,
        "false_positive_fields": false_positive,
        "hallucination_rate": (false_positive / gt_absent) if gt_absent else None,
        "schema_valid_documents": sum(d.schema_valid for d in docs),
    }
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
            extractor.model.describe()
            if args.extractor in ("vlm_json", "vlm_ocr_assisted")
            else None
        ),
        device=device,
    )
    summary = {
        "schema": "docket.real_split_eval/1",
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
        "extractor": {
            "name": extractor.name,
            "version": extractor.version,
            "config": run_meta["vlm"],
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
        ],
    }
    _write_json(out_dir / "run_config.json", run_meta)
    _write_json(out_dir / "summary.json", summary)
    _write_json(out_dir / "environment.json", environment)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for rec in result.per_document:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(_report(summary), encoding="utf-8", newline="\n")

    print(_report(summary))
    print(f"outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
