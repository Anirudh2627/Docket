"""Field-level error analysis for the five synthetic development examples.

Compares, for every field of every development document:
- ground truth,
- OCR-only prediction (rule_based artifact),
- image-only VLM prediction (vlm_json artifact),
- correctness, hallucination, copy source, presence in the document,
- whether OCR detected the correct text (from a fresh OCR pass on the rendered
  case image when tesseract is available; otherwise from the baseline artifact).

The output is a JSON artifact plus a Markdown report. This is an exploratory
error analysis on SYNTHETIC documents; it is not a benchmark.

Example:
    python scripts/analyze_dev_errors.py \\
        --ocr reports/vlm_smoke_v1/dev_set_rule_based.json \\
        --vlm reports/vlm_smoke_v1/dev_set_smolvlm_xpu.json \\
        --out reports/sprint4_evidence_grounding/error_analysis.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_dev_set import FIELDS, render_case, typed_gt  # noqa: E402

from app.evaluation.normalizers import ComparisonPolicy, values_match  # noqa: E402

CASES_PATH = REPO_ROOT / "examples" / "dev_set" / "cases.json"

_DATE_SHAPE_RE = re.compile(
    r"\d{4}[./-]\d{1,2}[./-]\d{1,2}"
    r"|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{1,2}\s+[a-z]{3,9}\.?,?\s+\d{2,4}"
    r"|[a-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"
)


def norm(text: str | None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    s = s.replace("-", " ").replace("/", " ").replace(".", " ")
    return re.sub(r"\s+", " ", s).strip()


def _ocr_lines(case: dict[str, Any], work: Path) -> list[str]:
    """Run real OCR on the rendered case image when tesseract is available."""
    try:
        from app.ingestion.documents import ingest_document
        from app.ingestion.ocr import get_ocr_engine
        from app.ingestion.ocr.base import run_ocr

        image = render_case(case, work / "images")
        engine = get_ocr_engine("tesseract")
        ok, _ = engine.availability()
        if not ok:
            return []
        ingested = ingest_document(image, work / f"ingest_{case['id']}")
        ocr = run_ocr(
            engine,
            document_id=ingested.document_id,
            source_path=ingested.source_path,
            page_image_paths=ingested.page_image_paths,
        )
        return [line.text for _, _, line in ocr.iter_lines()]
    except Exception:
        return []


def _value_in_text(field: str, value: str | None, text: str) -> bool:
    if value is None:
        return False
    if field in ("subtotal", "tax", "total"):
        try:
            amount = Decimal(value)
        except Exception:
            return False
        for tok in re.findall(r"\d[\d.,]*\d|\d+", text):
            try:
                if Decimal(tok.replace(",", "")) == amount:
                    return True
            except Exception:
                pass
        return False
    if field == "document_date":
        try:
            from app.common.normalization import parse_date

            for m in _DATE_SHAPE_RE.finditer(text.casefold()):
                res = parse_date(m.group(0))
                if res.ok and res.value.isoformat() == str(value):
                    return True
        except Exception:
            pass
        return False
    if field == "currency":
        token = re.escape(str(value).casefold())
        return bool(re.search(rf"(?<![a-z]){token}(?![a-z])", norm(text)))
    v = norm(value)
    return bool(v) and v in norm(text)


def _line_owner(line: str) -> str | None:
    low = line.casefold()
    if re.match(r"\s*\d+\s*[x*×]\s+\S", low):
        return "line_item"
    if re.search(r"\b(invoice|receipt|bill)\b\s*(no|number|#)|#", low):
        return "invoice_or_receipt_number"
    if re.search(r"\bdate\b", low):
        return "document_date"
    if re.search(r"sub\s*-?\s*total", low):
        return "subtotal"
    if re.search(r"\b(tax|vat|gst|sst)\b", low):
        return "tax"
    if re.search(r"\btotal\b", low):
        return "total"
    return None


def _typed_pred(field: str, pred: str | None) -> Any:
    if pred is None:
        return None
    if field == "document_date":
        try:
            return date.fromisoformat(pred)
        except ValueError:
            return pred
    if field in ("subtotal", "tax", "total"):
        try:
            return Decimal(pred)
        except Exception:
            return pred
    return pred


def _copy_source(
    field: str,
    pred: str | None,
    case: dict[str, Any],
    vlm_fields: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Return (source_lines, copied_from) for one VLM prediction."""
    if pred is None:
        return [], []
    sources: list[str] = []
    n_pred = norm(pred)
    source_lines = [
        line for line in case["lines"] if _value_in_text(field, pred, line)
    ]
    for line in source_lines:
        owner = _line_owner(line)
        if owner is not None and owner != field:
            sources.append(f"line_of_field:{owner}")
    for other, gt in case["ground_truth"].items():
        if other == field or gt is None:
            continue
        if _value_in_text(other, pred, gt):
            sources.append(f"field:{other}")
    for other, f in vlm_fields.items():
        if other == field:
            continue
        other_pred = f.get("predicted")
        if other_pred is not None and norm(other_pred) == n_pred:
            sources.append(f"same_as_vlm_field:{other}")
    return source_lines, sources


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cases", type=Path, default=CASES_PATH)
    ap.add_argument("--ocr", type=Path, required=True)
    ap.add_argument("--vlm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--md", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args(argv)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    ocr_art = json.loads(args.ocr.read_text(encoding="utf-8"))
    vlm_art = json.loads(args.vlm.read_text(encoding="utf-8"))
    ocr_by_id = {r["document_id"]: r for r in ocr_art["results"]}
    vlm_by_id = {r["document_id"]: r for r in vlm_art["results"]}
    work = args.work or (args.out.parent / "_analysis_work")

    documents: list[dict[str, Any]] = []
    pattern_counter: Counter[str] = Counter()
    pattern_examples: dict[str, list[str]] = {}
    field_summary: dict[str, dict[str, int]] = {
        f: {
            "fields": 0,
            "ocr_correct": 0,
            "vlm_correct": 0,
            "vlm_wrong": 0,
            "hallucinated": 0,
            "copied_from_other": 0,
            "gt_present": 0,
            "ocr_detected_gt": 0,
        }
        for f in FIELDS
    }

    for case in cases:
        cid = case["id"]
        ocr_rec = ocr_by_id.get(cid, {})
        vlm_rec = vlm_by_id.get(cid, {})
        ocr_texts = _ocr_lines(case, work)
        ocr_joined = " ".join(ocr_texts)
        doc_lines = "\n".join(case["lines"])
        doc_report: dict[str, Any] = {
            "document_id": cid,
            "document_type": case["document_type"],
            "lines": case["lines"],
            "ocr_line_count": len(ocr_texts),
            "fields": {},
        }
        for field in FIELDS:
            gt_raw = case["ground_truth"][field]
            ocr_f = (ocr_rec.get("fields") or {}).get(field, {})
            vlm_f = (vlm_rec.get("fields") or {}).get(field, {})
            ocr_pred = ocr_f.get("predicted")
            vlm_pred = vlm_f.get("predicted")
            gt_typed = typed_gt(field, gt_raw)

            if gt_raw is None:
                ocr_correct = ocr_pred is None
                vlm_correct = vlm_pred is None
            else:
                ocr_correct = bool(
                    values_match(
                        field, _typed_pred(field, ocr_pred), gt_typed, ComparisonPolicy()
                    )
                )
                vlm_correct = bool(
                    values_match(
                        field, _typed_pred(field, vlm_pred), gt_typed, ComparisonPolicy()
                    )
                )

            false_positive = gt_raw is None and vlm_pred is not None
            vlm_in_doc = (
                any(_value_in_text(field, vlm_pred, line) for line in case["lines"])
                if vlm_pred is not None
                else None
            )
            hallucinated = bool(
                vlm_pred is not None and (false_positive or not vlm_in_doc)
            )
            source_lines, copied = _copy_source(
                field, vlm_pred, case, vlm_rec.get("fields", {})
            )
            gt_present = (
                _value_in_text(field, gt_raw, doc_lines) if gt_raw is not None else None
            )
            ocr_detected_gt = (
                _value_in_text(field, gt_raw, ocr_joined or doc_lines)
                if gt_raw is not None
                else None
            )

            patterns: list[str] = []
            if vlm_pred is not None and not vlm_correct:
                if false_positive:
                    patterns.append(f"{field}:unprinted_field_filled")
                if hallucinated and not false_positive:
                    patterns.append(f"{field}:value_not_in_document")
                if copied:
                    if any(s.startswith("same_as_vlm_field:") for s in copied):
                        patterns.append(f"{field}:same_value_repeated_across_fields")
                    if any(
                        s.startswith("line_of_field:") or s.startswith("field:")
                        for s in copied
                    ):
                        patterns.append(f"{field}:copied_from_other_field")
                patterns.append(f"{field}:vlm_wrong")
            if vlm_f.get("status") == "extracted_invalid":
                patterns.append(f"{field}:invalid_value")
            if ocr_pred is not None and not ocr_correct and gt_raw is None:
                patterns.append(f"{field}:ocr_false_positive_on_unprinted")

            for pat in patterns:
                pattern_counter[pat] += 1
                pattern_examples.setdefault(pat, []).append(cid)

            doc_report["fields"][field] = {
                "ground_truth": gt_raw,
                "ocr_prediction": ocr_pred,
                "vlm_prediction": vlm_pred,
                "ocr_correct": ocr_correct,
                "vlm_correct": vlm_correct,
                "hallucinated": hallucinated,
                "false_positive_on_unprinted": false_positive,
                "copied_from": copied,
                "source_lines": source_lines,
                "value_present_in_document": vlm_in_doc,
                "ground_truth_present_in_document": gt_present,
                "ocr_detected_ground_truth_text": ocr_detected_gt,
                "ocr_raw_value": ocr_f.get("raw_value"),
                "vlm_status": vlm_f.get("status"),
                "vlm_raw_value": vlm_f.get("raw_value"),
                "patterns": patterns,
            }

            fs = field_summary[field]
            fs["fields"] += 1
            fs["ocr_correct"] += int(ocr_correct)
            fs["vlm_correct"] += int(vlm_correct)
            fs["vlm_wrong"] += int(not vlm_correct)
            fs["hallucinated"] += int(hallucinated)
            fs["copied_from_other"] += int(bool(copied))
            if gt_raw is not None:
                fs["gt_present"] += 1
                fs["ocr_detected_gt"] += int(bool(ocr_detected_gt))
        documents.append(doc_report)

    patterns = [
        {"pattern": k, "count": v, "documents": sorted(set(pattern_examples[k]))}
        for k, v in pattern_counter.most_common()
    ]
    artifact = {
        "schema": "docket.dev_error_analysis/1",
        "sources": {"cases": str(args.cases), "ocr": str(args.ocr), "vlm": str(args.vlm)},
        "warning": "SYNTHETIC development documents; exploratory, not a benchmark.",
        "field_summary": field_summary,
        "failure_patterns": patterns,
        "documents": documents,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2, default=str), encoding="utf-8")

    md_path = args.md or args.out.with_name("ERROR_ANALYSIS.md")
    lines = [
        "# Field-level error analysis (SYNTHETIC development set)",
        "",
        "Exploratory analysis of the five invented receipts in",
        "`examples/dev_set/cases.json`. OCR = `rule_based` baseline; VLM =",
        "pretrained SmolVLM-500M image-only run (`reports/vlm_smoke_v1/`).",
        "This is not a benchmark and does not represent real receipts.",
        "",
        "## Field summary",
        "",
        "| Field | Fields | OCR correct | VLM correct | VLM wrong | Hallucinated "
        "| Copied | GT present | OCR saw GT text |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for field in FIELDS:
        s = field_summary[field]
        lines.append(
            f"| {field} | {s['fields']} | {s['ocr_correct']} | {s['vlm_correct']} | "
            f"{s['vlm_wrong']} | {s['hallucinated']} | {s['copied_from_other']} | "
            f"{s['gt_present']} | {s['ocr_detected_gt']} |"
        )
    lines += ["", "## Per-document field table", ""]
    for doc in documents:
        lines += [
            f"### {doc['document_id']}",
            "",
            "| Field | GT | OCR | VLM | OCR correct | VLM correct | Hallucinated "
            "| Copied from / present in doc |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for field in FIELDS:
            f = doc["fields"][field]
            copied = "; ".join(f["copied_from"]) or "-"
            lines.append(
                f"| {field} | {f['ground_truth']} | {f['ocr_prediction']} | "
                f"{f['vlm_prediction']} | {f['ocr_correct']} | {f['vlm_correct']} | "
                f"{f['hallucinated']} | {copied} |"
            )
        lines.append("")
    lines += ["## Failure patterns (most common first)", ""]
    for p in patterns:
        lines.append(
            f"- `{p['pattern']}`: {p['count']} field(s) in "
            f"{', '.join(p['documents'])}"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
