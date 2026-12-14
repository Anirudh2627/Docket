"""Evaluate an extractor on the small synthetic development set.

This is a DEVELOPMENT set, not a benchmark: the five receipts in
``examples/dev_set/cases.json`` are invented, so the numbers below measure
plumbing and obvious regressions, not real-world accuracy. The sealed SROIE
test split is never touched.

For every document it records: identifier, ground truth, prediction, exact
match per field, invalid/missing fields, and extraction latency. Field-level
and document-level metrics are reported separately.

Examples:
    python scripts/eval_dev_set.py --out artifacts/dev_set/rule_based
    python scripts/eval_dev_set.py --extractor vlm_json --device auto \\
        --out artifacts/dev_set/smolvlm_xpu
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
    if args.extractor != "vlm_json":
        return get_extractor(args.extractor)
    from app.extraction.vlm import VlmConfig, VlmJsonExtractor

    return VlmJsonExtractor(
        VlmConfig(
            model_id=args.model_id,
            device=args.device,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            allow_download=args.allow_download,
        )
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, default=CASES_PATH)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extractor", default="rule_based")
    ap.add_argument("--model-id", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--device", default="auto", choices=["cpu", "xpu", "cuda", "auto"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args(argv)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    args.out.mkdir(parents=True, exist_ok=True)
    images = args.out / "images"
    extractor = build_extractor(args)
    if args.extractor == "vlm_json":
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
            "fields": {},
        }
        if result.document is None:
            record["document_exact_match"] = False
            results.append(record)
            continue
        gt = case["ground_truth"]
        all_match, false_positive = True, False
        for field in FIELDS:
            fv = getattr(result.document, field)
            pred = fv.value
            record["fields"][field] = {
                "ground_truth": gt[field],
                "predicted": str(pred) if pred is not None else None,
                "status": fv.status.value,
                "raw_value": fv.raw_value,
            }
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
        results.append(record)
        print(f"{case['id']}: {'EXACT' if record['document_exact_match'] else 'MISMATCH'} "
              f"({record['latency_ms']:.0f} ms, status={record['status']})")

    field_stats = {}
    for field in FIELDS:
        compared = correct = invalid = missing = false_positive = 0
        for r in results:
            f = r["fields"].get(field)
            if not f:
                continue
            if f["match"] in (True, False):
                compared += 1
                correct += int(f["match"] is True)
            if f["match"] == "false_positive":
                false_positive += 1
            if f["status"] == "extracted_invalid":
                invalid += 1
            elif f["status"] == "missing":
                missing += 1
        field_stats[field] = {
            "compared": compared,
            "correct": correct,
            "accuracy": round(correct / compared, 3) if compared else None,
            "false_positive_on_unprinted": false_positive,
            "invalid": invalid,
            "missing": missing,
        }

    latencies = [r["latency_ms"] for r in results if r["status"] == "completed"]
    summary = {
        "schema": "docket.dev_set_eval/1",
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "docket synthetic dev set",
            "path": str(args.cases),
            "documents": len(results),
            "synthetic": True,
            "warning": "Invented receipts. Development plumbing check, not a benchmark.",
        },
        "extractor": {"name": extractor.name, "version": extractor.version},
        "documents_exact_match": sum(r["document_exact_match"] for r in results),
        "documents": len(results),
        "field_level": field_stats,
        "field_accuracy_overall": (
            round(
                sum(s["correct"] for s in field_stats.values())
                / max(1, sum(s["compared"] for s in field_stats.values())),
                3,
            )
        ),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 1) if latencies else None,
            "max": round(max(latencies), 1) if latencies else None,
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
        f"- Field accuracy (compared fields only): {summary['field_accuracy_overall']}",
        f"- Latency mean/max ms: {summary['latency_ms']['mean']} / {summary['latency_ms']['max']}",
        "",
        "| Field | Compared | Correct | Accuracy | False positive | Invalid | Missing |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in field_stats.items():
        lines.append(
            f"| {name} | {s['compared']} | {s['correct']} | {s['accuracy']} | "
            f"{s['false_positive_on_unprinted']} | {s['invalid']} | {s['missing']} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
