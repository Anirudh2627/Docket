"""Development-only OCR preprocessing sweep on CORD v2.

Uses ONLY the 24-document development subset from the Sprint 5 manifest.
Never reads the validation split or the frozen 30-document held-out subset.

Metrics per variant:
- OCR text availability (documents with >=1 line, mean lines)
- CER / WER against CORD ``valid_line`` ground-truth text
- money-field exact accuracy on GT-present slots, total accuracy and date
  production rate (CORD does not annotate dates, so date accuracy is n/a)
- OCR latency

Usage:
    PYTHONPATH=. python scripts/eval_ocr_preprocess_dev.py \
        --out reports/sprint6_ocr/ocr_preprocess_dev.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.common.normalization import MoneyParsePolicy  # noqa: E402
from app.extraction.rule_based import RuleBasedConfig, RuleBasedExtractor  # noqa: E402
from app.ingestion.datasets import get_adapter  # noqa: E402
from app.ingestion.documents import ingest_document  # noqa: E402
from app.ingestion.ocr.base import run_ocr  # noqa: E402
from app.ingestion.ocr.tesseract import TesseractConfig, TesseractOcrEngine  # noqa: E402
from app.ingestion.splits import load_manifest  # noqa: E402
from app.validation.rules import ValidationConfig, validate_extraction  # noqa: E402

FIELDS = ("subtotal", "tax", "total")


def _norm_text(text: str) -> str:
    return " ".join(text.casefold().split())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance with rolling rows (no external dependency)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float | None:
    return edit_distance(ref, hyp) / len(ref) if ref else None


def wer(ref: str, hyp: str) -> float | None:
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h) / len(r) if r else None


def _gt_text_from_parquet(parquet: Path, dev_indices: list[int]) -> dict[int, str]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["ground_truth"])
    out: dict[int, str] = {}
    for idx in dev_indices:
        gt = json.loads(table.slice(idx, 1).to_pylist()[0]["ground_truth"])
        words: list[str] = []
        for line in gt.get("valid_line") or []:
            for word in line.get("words") or []:
                txt = str(word.get("text", "")).strip()
                if txt:
                    words.append(txt)
        out[idx] = _norm_text(" ".join(words))
    return out


DEFAULT_VARIANTS: list[dict[str, Any]] = [
    {"name": "original_eng", "lang": "eng", "stages": ()},
    {"name": "grayscale_eng", "lang": "eng", "stages": ("grayscale",)},
    {"name": "autocontrast_eng", "lang": "eng", "stages": ("grayscale", "autocontrast")},
    {"name": "denoise_eng", "lang": "eng", "stages": ("grayscale", "denoise")},
    {"name": "upscale_eng", "lang": "eng", "stages": ("grayscale", "upscale")},
    {"name": "threshold_eng", "lang": "eng", "stages": ("grayscale", "threshold")},
    {"name": "deskew_eng", "lang": "eng", "stages": ("grayscale", "deskew")},
    {
        "name": "contrast_upscale_eng",
        "lang": "eng",
        "stages": ("grayscale", "autocontrast", "upscale"),
    },
    {"name": "original_eng_ind", "lang": "eng+ind", "stages": ()},
    {
        "name": "contrast_upscale_eng_ind",
        "lang": "eng+ind",
        "stages": ("grayscale", "autocontrast", "upscale"),
    },
    {"name": "original_ind", "lang": "ind", "stages": ()},
    {
        "name": "threshold_eng_ind",
        "lang": "eng+ind",
        "stages": ("grayscale", "threshold"),
    },
    {
        "name": "autocontrast_eng_ind",
        "lang": "eng+ind",
        "stages": ("grayscale", "autocontrast"),
    },
]


def evaluate_variant(
    variant: dict[str, Any],
    records: list[Any],
    dev_indices: list[int],
    gt_text: dict[int, str],
    *,
    tessdata_dir: str | None,
    upscale: float,
) -> dict[str, Any]:
    policy = MoneyParsePolicy.zero_decimal("IDR")
    engine = TesseractOcrEngine(
        TesseractConfig(
            lang=variant["lang"],
            psm=3,
            tessdata_dir=tessdata_dir,
            preprocess_stages=tuple(variant["stages"]),
            upscale_factor=upscale,
        )
    )
    available, reason = engine.availability()
    if not available:
        raise RuntimeError(f"tesseract unavailable: {reason}")
    extractor = RuleBasedExtractor(RuleBasedConfig(money_policy=policy))
    validation = ValidationConfig()

    per_doc: list[dict[str, Any]] = []
    for rec, idx in zip(records, dev_indices, strict=True):
        assert rec.image_path is not None
        ingested = ingest_document(rec.image_path, REPO_ROOT / "data" / "_tmp_ocr_eval")
        t0 = time.perf_counter()
        ocr = run_ocr(
            engine,
            document_id=ingested.document_id,
            source_path=ingested.source_path,
            page_image_paths=ingested.page_image_paths,
        )
        ocr_ms = (time.perf_counter() - t0) * 1000
        hyp = _norm_text(
            "\n".join(line.text for _, _, line in ocr.iter_lines())
        )
        ref = gt_text[idx]
        out = extractor.extract(ingested, ocr)
        doc = validate_extraction(out.document, validation)

        gt_doc = rec.ground_truth
        field_results: dict[str, dict[str, Any]] = {}
        for name in FIELDS:
            gt_fv = getattr(gt_doc, name)
            pred_fv = getattr(doc, name)
            has_gt = gt_fv.value is not None and gt_fv.status.value in ("validated", "extracted")
            has_pred = pred_fv.value is not None and pred_fv.status.value in (
                "extracted", "validated", "needs_review"
            )
            correct = bool(has_gt and has_pred and Decimal(pred_fv.value) == Decimal(gt_fv.value))
            field_results[name] = {
                "has_gt": has_gt,
                "gt": str(gt_fv.value) if has_gt else None,
                "pred": str(pred_fv.value) if has_pred else None,
                "pred_status": pred_fv.status.value,
                "correct": correct,
            }
        per_doc.append(
            {
                "document_id": rec.document_id,
                "ocr_lines": ocr.line_count,
                "ocr_ms": round(ocr_ms, 2),
                "ocr_characters": len(hyp),
                "cer": cer(ref, hyp),
                "wer": wer(ref, hyp),
                "fields": field_results,
                "document_date_status": doc.document_date.status.value,
            }
        )

    n = len(per_doc)
    cers = [d["cer"] for d in per_doc if d["cer"] is not None]
    wers = [d["wer"] for d in per_doc if d["wer"] is not None]
    slot_total = 0
    slot_correct = 0
    total_slots = 0
    total_correct = 0
    per_field = {}
    for name in FIELDS:
        n_gt = sum(1 for d in per_doc if d["fields"][name]["has_gt"])
        n_correct = sum(1 for d in per_doc if d["fields"][name]["correct"])
        n_pred = sum(
            1 for d in per_doc if d["fields"][name]["pred_status"] in (
                "extracted", "validated", "needs_review"
            )
        )
        per_field[name] = {
            "gt_present": n_gt,
            "correct": n_correct,
            "predicted": n_pred,
            "accuracy_on_gt_present": (n_correct / n_gt) if n_gt else None,
        }
        slot_total += n_gt
        slot_correct += n_correct
        if name == "total":
            total_slots, total_correct = n_gt, n_correct
    latencies = [d["ocr_ms"] for d in per_doc]
    return {
        "name": variant["name"],
        "lang": variant["lang"],
        "stages": list(variant["stages"]),
        "upscale_factor": upscale if "upscale" in variant["stages"] else None,
        "documents": n,
        "docs_with_text": sum(1 for d in per_doc if d["ocr_lines"] > 0),
        "docs_with_zero_text": sum(1 for d in per_doc if d["ocr_lines"] == 0),
        "mean_lines": round(statistics.mean(d["ocr_lines"] for d in per_doc), 2),
        "mean_cer": round(statistics.mean(cers), 4) if cers else None,
        "mean_wer": round(statistics.mean(wers), 4) if wers else None,
        "money_slots": slot_total,
        "money_correct": slot_correct,
        "money_accuracy": round(slot_correct / slot_total, 4) if slot_total else None,
        "total_slots": total_slots,
        "total_correct": total_correct,
        "total_accuracy": round(total_correct / total_slots, 4) if total_slots else None,
        "date_produced_docs": sum(
            1 for d in per_doc if d["document_date_status"] in ("extracted", "validated")
        ),
        "date_accuracy": None,
        "latency_mean_ms": round(statistics.mean(latencies), 2),
        "latency_median_ms": round(statistics.median(latencies), 2),
        "per_field": per_field,
        "per_document": per_doc,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/raw/cord-v2-local"))
    ap.add_argument(
        "--manifest", type=Path, default=Path("reports/sprint5_cord/cord_split_manifest.json")
    )
    ap.add_argument(
        "--parquet",
        type=Path,
        default=Path(
            "data/raw/cord-v2-parquet/data/train-00000-of-00004-b4aaeceff1d90ecb.parquet"
        ),
    )
    ap.add_argument("--tessdata-dir", default="data/tessdata")
    ap.add_argument("--upscale", type=float, default=1.5)
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    dev_ids: list[str] = list(manifest["splits"]["dev"])
    if any(not i.startswith("cord:cord_train_s0_") for i in dev_ids):
        raise SystemExit("development split must contain only train shard 0 documents")
    dev_indices = [int(i.rsplit("_", 1)[1]) for i in dev_ids]
    gt_text = _gt_text_from_parquet(args.parquet, dev_indices)
    adapter = get_adapter("cord")
    all_records = {r.document_id: r for r in adapter.load_all(args.root)}
    records = [all_records[i] for i in dev_ids]

    variants = DEFAULT_VARIANTS
    if args.variant:
        wanted = set(args.variant)
        variants = [v for v in DEFAULT_VARIANTS if v["name"] in wanted]

    results = []
    for variant in variants:
        res = evaluate_variant(
            variant,
            records,
            dev_indices,
            gt_text,
            tessdata_dir=args.tessdata_dir,
            upscale=args.upscale,
        )
        results.append(res)
        print(
            f"{res['name']}: text={res['docs_with_text']}/{res['documents']} "
            f"CER={res['mean_cer']} WER={res['mean_wer']} "
            f"money={res['money_correct']}/{res['money_slots']} "
            f"total={res['total_correct']}/{res['total_slots']} "
            f"lat={res['latency_mean_ms']}ms",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "split": "dev",
                "n_documents": len(records),
                "document_ids": dev_ids,
                "note": "Development-only sweep; held-out eval subset not accessed.",
                "variants": results,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
