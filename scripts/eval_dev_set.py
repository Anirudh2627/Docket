"""Evaluate an extractor on the small synthetic development set.

This is a DEVELOPMENT set, not a benchmark: the five receipts in
``examples/dev_set/cases.json`` are invented, so the numbers below measure
plumbing and obvious regressions, not real-world accuracy. The sealed SROIE
test split is never touched.

Approaches:
    rule_based         A) OCR-only deterministic baseline
    vlm_json           B) image-only VLM
    vlm_ocr_assisted   C) OCR-assisted VLM with evidence grounding

For every document it records: identifier, ground truth, prediction, exact
match per field, evidence metadata, validation status, extraction latency, a
selective-routing decision under an evidence-gated policy, and process /
accelerator peak memory for the run.

Examples:
    python scripts/eval_dev_set.py --extractor rule_based \\
        --out artifacts/dev_set/rule_based
    python scripts/eval_dev_set.py --extractor vlm_json --device auto \\
        --out artifacts/dev_set/smolvlm_xpu
    python scripts/eval_dev_set.py --extractor vlm_ocr_assisted \\
        --device xpu --out artifacts/dev_set/smolvlm_ocr_xpu
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.evaluation.normalizers import ComparisonPolicy, values_match  # noqa: E402
from app.extraction.base import get_extractor  # noqa: E402
from app.pipeline import PipelineConfig, process_document  # noqa: E402
from app.routing.policy import RoutingPolicy, route  # noqa: E402
from app.routing.scoring import view_from_document  # noqa: E402

FIELDS = (
    "supplier_name",
    "supplier_address",
    "invoice_or_receipt_number",
    "document_date",
    "currency",
    "subtotal",
    "tax",
    "total",
)
DATE_FIELDS = {"document_date"}
MONEY_FIELDS = {"subtotal", "tax"}

CASES_PATH = REPO_ROOT / "examples" / "dev_set" / "cases.json"

#: Evidence-gated selective-routing policy used for the comparison. Scores
#: are absent (no reliability model is applied to the VLM outputs), so the
#: score rule accepts only VALIDATED values; the evidence gate additionally
#: requires evidence_found=True. NEEDS_REVIEW values always go to review.
ROUTING_POLICY = RoutingPolicy(
    field_thresholds={"default": 0.5},
    required_fields=("total",),
    require_evidence=True,
)


def render_case(case: dict[str, Any], out_dir: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    path = out_dir / f"{case['id']}.png"
    if path.exists():
        return path
    font = ImageFont.load_default(size=30)
    img = Image.new("RGB", (900, 60 + 52 * len(case["lines"])), "white")
    draw = ImageDraw.Draw(img)
    y = 20
    for line in case["lines"]:
        draw.text((20, y), line, fill="black", font=font)
        y += 52
    out_dir.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def typed_gt(field: str, raw: str | None) -> Any:
    if raw is None:
        return None
    if field in DATE_FIELDS:
        return date.fromisoformat(raw)
    if field in MONEY_FIELDS or field in ("total",):
        return Decimal(raw)
    return raw


def build_extractor(args: argparse.Namespace):
    if args.extractor not in ("vlm_json", "vlm_ocr_assisted"):
        return get_extractor(args.extractor)
    from app.extraction.vlm import (
        VlmConfig,
        VlmJsonExtractor,
        VlmOcrAssistedExtractor,
    )

    processor_kwargs: dict[str, Any] = {}
    if args.processor_longest_edge:
        processor_kwargs["size"] = {"longest_edge": args.processor_longest_edge}
    config = VlmConfig(
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        allow_download=args.allow_download,
        processor_kwargs=processor_kwargs,
    )
    if args.extractor == "vlm_json":
        return VlmJsonExtractor(config)
    return VlmOcrAssistedExtractor(config)


def peak_rss_mb() -> float | None:
    """Peak resident set size of this process, cross-platform best effort."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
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


def accelerator_peak_mb(device: str) -> float | None:
    if device not in ("xpu", "cuda"):
        return None
    try:
        import torch

        if device == "xpu":
            return torch.xpu.max_memory_allocated(0) / (1024 * 1024)
        return torch.cuda.max_memory_allocated(0) / (1024 * 1024)
    except Exception:
        return None


def _route_record(document: Any) -> dict[str, Any]:
    view = view_from_document(document, None)
    result = route(view, ROUTING_POLICY)
    return result.to_dict()


def summarize_fields(results: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Field metrics with one explicit denominator per rate.

    ``accuracy_all_slots`` counts GT-absent slots (correct when no value was
    predicted, wrong when a value was predicted). This is the same taxonomy
    as ``app.evaluation.metrics``. ``accuracy_present_only`` is kept for
    comparison with the Sprint 4 report, but it is not the headline metric:
    it silently excludes false positives on GT-null fields.
    """
    field_stats: dict[str, Any] = {}
    for field in FIELDS:
        compared = correct = invalid = missing = false_positive = 0
        gt_absent = gt_absent_correct = missing_gt_present = 0
        needs_review = ev_true = ev_false = ev_none = 0
        for r in results:
            f = r["fields"].get(field)
            if not f:
                continue
            if f["match"] in (True, False):
                compared += 1
                correct += int(f["match"] is True)
            if f["match"] == "false_positive":
                false_positive += 1
                gt_absent += 1
            elif f["match"] == "not_printed":
                gt_absent += 1
                gt_absent_correct += 1
            if f["ground_truth"] is not None and f["predicted"] is None:
                missing_gt_present += 1
            if f["status"] == "extracted_invalid":
                invalid += 1
            elif f["status"] == "missing":
                missing += 1
            if f["status"] == "needs_review":
                needs_review += 1
            ev = f.get("evidence") or {}
            ef = ev.get("evidence_found")
            if ef is True:
                ev_true += 1
            elif ef is False:
                ev_false += 1
            else:
                ev_none += 1
        scored = compared + gt_absent
        precision_den = compared + false_positive
        field_stats[field] = {
            "compared_gt_present": compared,
            "gt_absent_slots": gt_absent,
            "scored_slots": scored,
            "correct": correct,
            "accuracy": round((correct + gt_absent_correct) / scored, 3) if scored else None,
            "accuracy_present_only": round(correct / compared, 3) if compared else None,
            "precision": round(correct / precision_den, 3) if precision_den else None,
            "precision_denominator": precision_den,
            "recall": round(correct / compared, 3) if compared else None,
            "recall_denominator": compared,
            "false_positive_on_unprinted": false_positive,
            "invalid": invalid,
            "missing": missing,
            "missing_gt_present": missing_gt_present,
            "needs_review": needs_review,
            "evidence_found_true": ev_true,
            "evidence_found_false": ev_false,
            "evidence_not_checked": ev_none,
        }

    gt_present = sum(s["compared_gt_present"] for s in field_stats.values())
    gt_absent = sum(s["gt_absent_slots"] for s in field_stats.values())
    correct = sum(s["correct"] for s in field_stats.values())
    false_positive = sum(s["false_positive_on_unprinted"] for s in field_stats.values())
    missing = sum(s["missing_gt_present"] for s in field_stats.values())
    scored = gt_present + gt_absent
    overall = {
        "gt_present_slots": gt_present,
        "gt_absent_slots": gt_absent,
        "scored_slots": scored,
        "correct": correct,
        "false_positive_on_unprinted": false_positive,
        "missing_predictions": missing,
        "accuracy_all_slots": (
            round((correct + gt_absent - false_positive) / scored, 3) if scored else None
        ),
        "accuracy_present_only": round(correct / gt_present, 3) if gt_present else None,
        "precision": (
            round(correct / (gt_present + false_positive), 3)
            if (gt_present + false_positive)
            else None
        ),
        "precision_denominator": gt_present + false_positive,
        "recall": round(correct / gt_present, 3) if gt_present else None,
        "recall_denominator": gt_present,
    }
    return field_stats, overall


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cases", type=Path, default=CASES_PATH)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--extractor", default="rule_based",
        choices=["rule_based", "candidate", "vlm_json", "vlm_ocr_assisted"],
    )
    ap.add_argument("--model-id", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--device", default="auto", choices=["cpu", "xpu", "cuda", "auto"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--processor-longest-edge", type=int, default=None)
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args(argv)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    args.out.mkdir(parents=True, exist_ok=True)
    images = args.out / "images"
    extractor = build_extractor(args)
    if args.extractor in ("vlm_json", "vlm_ocr_assisted"):
        print(f"loading {args.model_id} on device={args.device} ...")
        extractor.model.load()

    results = []
    for case in cases:
        image = render_case(case, images)
        result = process_document(
            image,
            args.out / "work",
            config=PipelineConfig(extractor=extractor, keep_work=False),
        )
        record: dict[str, Any] = {
            "document_id": case["id"],
            "status": result.status.value,
            "failure": result.failure_reason,
            "latency_ms": round(sum(result.timings_ms.values()), 1),
            "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()},
            "fields": {},
        }
        if result.document is None:
            record["document_exact_match"] = False
            record["schema_valid"] = False
            results.append(record)
            print(f"{case['id']}: FAILED ({result.failure_reason})")
            continue
        doc = result.document
        record["schema_valid"] = not any(
            i.code == "schema_validation" for i in doc.validation_issues
        )
        record["validation_issue_codes"] = sorted(
            {i.code for i in doc.validation_issues}
        )
        record["needs_review_fields"] = []
        record["unsupported_fields"] = []
        gt = case["ground_truth"]
        all_match, false_positive = True, False
        for field in FIELDS:
            fv = getattr(doc, field)
            pred = fv.value
            ev = fv.evidence
            record["fields"][field] = {
                "ground_truth": gt[field],
                "predicted": str(pred) if pred is not None else None,
                "status": fv.status.value,
                "raw_value": fv.raw_value,
                "evidence": (
                    {
                        "method": ev.method,
                        "source_type": ev.source_type,
                        "evidence_found": ev.evidence_found,
                        "source_text": ev.source_text,
                        "locator": ev.locator,
                        "ocr_confidence": ev.ocr_confidence,
                    }
                    if ev is not None
                    else None
                ),
            }
            if fv.status.value == "needs_review":
                record["needs_review_fields"].append(field)
            if ev is not None and ev.evidence_found is False:
                record["unsupported_fields"].append(field)
            if gt[field] is None:
                if pred is not None:
                    record["fields"][field]["match"] = "false_positive"
                    false_positive = True
                else:
                    record["fields"][field]["match"] = "not_printed"
                continue
            match = values_match(field, pred, typed_gt(field, gt[field]), ComparisonPolicy())
            record["fields"][field]["match"] = bool(match)
            all_match = all_match and bool(match)
        record["document_exact_match"] = bool(all_match and not false_positive)
        record["routing"] = _route_record(doc)
        results.append(record)
        print(
            f"{case['id']}: {'EXACT' if record['document_exact_match'] else 'MISMATCH'} "
            f"({record['latency_ms']:.0f} ms, status={record['status']}, "
            f"route={record['routing']['decision']})"
        )

    field_stats, overall = summarize_fields(results)
    gt_null_slots = overall["gt_absent_slots"]
    gt_present_slots = overall["gt_present_slots"]
    false_positives = overall["false_positive_on_unprinted"]
    missing_predictions = overall["missing_predictions"]

    routing_docs = {
        "auto_approve": 0,
        "human_review": 0,
        "retry_with_stronger_model": 0,
        "failed": 0,
    }
    accepted_fields = accepted_correct = accepted_wrong = accepted_unprinted = 0
    auto_approved_exact = 0
    for r in results:
        routing = r.get("routing")
        if not routing:
            routing_docs["failed"] += 1
            continue
        routing_docs[routing["decision"]] = routing_docs.get(routing["decision"], 0) + 1
        if routing["decision"] == "auto_approve" and r["document_exact_match"]:
            auto_approved_exact += 1
        for field, fd in routing["fields"].items():
            if fd["decision"] != "approve":
                continue
            accepted_fields += 1
            f = r["fields"].get(field, {})
            if f.get("ground_truth") is None:
                accepted_unprinted += 1
                accepted_wrong += 1
            elif f.get("match") is True:
                accepted_correct += 1
            else:
                accepted_wrong += 1

    latencies = [r["latency_ms"] for r in results if r["status"] == "completed"]
    device = _device_of(extractor)
    rss = peak_rss_mb()
    accel = accelerator_peak_mb(device)
    summary = {
        "schema": "docket.dev_set_eval/2",
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "docket synthetic dev set",
            "path": str(args.cases),
            "documents": len(results),
            "synthetic": True,
            "warning": "Invented receipts. Development plumbing check, not a benchmark.",
        },
        "extractor": {
            "name": extractor.name,
            "version": extractor.version,
            "config": {
                "model_id": getattr(args, "model_id", None),
                "device_requested": args.device,
                "device_used": device,
                "dtype": getattr(args, "dtype", None),
                "max_new_tokens": getattr(args, "max_new_tokens", None),
                "processor_longest_edge": getattr(args, "processor_longest_edge", None),
            },
        },
        "documents_exact_match": sum(r["document_exact_match"] for r in results),
        "documents": len(results),
        "schema_valid_documents": sum(bool(r.get("schema_valid")) for r in results),
        "field_level": field_stats,
        "field_accuracy_overall": overall["accuracy_all_slots"],
        "field_accuracy_present_only": overall["accuracy_present_only"],
        "field_precision_overall": overall["precision"],
        "field_recall_overall": overall["recall"],
        "field_denominators": overall,
        "hallucination": {
            "false_positive_on_unprinted": false_positives,
            "unprinted_gt_slots": gt_null_slots,
            "rate": round(false_positives / max(1, gt_null_slots), 3),
            "definition": (
                "a predicted value for a field whose ground truth is null, "
                "divided by all ground-truth-null field slots"
            ),
        },
        "missing_fields": {
            "missing_predictions": missing_predictions,
            "gt_present_slots": gt_present_slots,
            "rate": round(missing_predictions / max(1, gt_present_slots), 3),
        },
        "routing": {
            "policy": ROUTING_POLICY.to_dict(),
            "documents": routing_docs,
            "accepted_fields": accepted_fields,
            "accepted_correct": accepted_correct,
            "accepted_wrong": accepted_wrong,
            "accepted_unprinted": accepted_unprinted,
            "accepted_field_precision": (
                round(accepted_correct / accepted_fields, 3) if accepted_fields else None
            ),
            "auto_approved_documents_exact": auto_approved_exact,
            "note": (
                "No reliability model is applied to VLM outputs (scores absent); "
                "the policy accepts validated values only when evidence_found=True."
            ),
        },
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 1) if latencies else None,
            "max": round(max(latencies), 1) if latencies else None,
        },
        "memory": {
            "device_used": device,
            "peak_process_rss_mb": round(rss, 1) if rss is not None else None,
            "accelerator_peak_mb": round(accel, 1) if accel is not None else None,
            "note": "Process-wide peak for this evaluation run.",
        },
        "results": results,
    }
    (args.out / "results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# Development-set evaluation (SYNTHETIC)",
        "",
        f"- Extractor: `{extractor.name}` v{extractor.version}",
        f"- Documents: {summary['documents']} (invented receipts, not a benchmark)",
        f"- Document exact match: {summary['documents_exact_match']}/{summary['documents']}",
        f"- Field accuracy (all annotated slots): {summary['field_accuracy_overall']}",
        f"- Field accuracy (GT-present slots only, Sprint 4 convention): "
        f"{summary['field_accuracy_present_only']}",
        f"- Field precision (all produced values): {summary['field_precision_overall']}",
        f"- Schema-valid documents: {summary['schema_valid_documents']}/{summary['documents']}",
        f"- Hallucination rate (unprinted slots): {summary['hallucination']['rate']} "
        f"({false_positives}/{gt_null_slots})",
        f"- Missing-field rate (printed fields): {summary['missing_fields']['rate']} "
        f"({missing_predictions}/{gt_present_slots})",
        f"- Latency mean/max ms: {summary['latency_ms']['mean']} / {summary['latency_ms']['max']}",
        f"- Memory: peak RSS {summary['memory']['peak_process_rss_mb']} MB, "
        f"accelerator {summary['memory']['accelerator_peak_mb']} MB ({device})",
        "",
        "| Field | GT present | GT absent | Correct | Accuracy (all) "
        "| Accuracy (present) | Precision | False positive | Invalid | Missing "
        "| Needs review |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in field_stats.items():
        lines.append(
            f"| {name} | {s['compared_gt_present']} | {s['gt_absent_slots']} | "
            f"{s['correct']} | {s['accuracy']} | {s['accuracy_present_only']} | "
            f"{s['precision']} | {s['false_positive_on_unprinted']} | {s['invalid']} | "
            f"{s['missing']} | {s['needs_review']} |"
        )
    lines += [
        "",
        "## Evidence-gated routing (no reliability model)",
        "",
        f"- Policy: `{json.dumps(ROUTING_POLICY.to_dict(), sort_keys=True)}`",
        f"- Documents: {json.dumps(routing_docs, sort_keys=True)}",
        f"- Accepted fields: {accepted_fields} "
        f"(correct {accepted_correct}, wrong {accepted_wrong}, unprinted {accepted_unprinted})",
        f"- Accepted-field precision: {summary['routing']['accepted_field_precision']}",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
