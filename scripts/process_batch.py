"""Batch-process receipts/invoices through the Docket pipeline.

Usage (from the repository root):

    python scripts/process_batch.py --input path/to/receipt.pdf --out-dir artifacts/run1
    python scripts/process_batch.py --input data/raw/docs/ --out-dir artifacts/run1 --dpi 300

Outputs (under --out-dir):
    results.jsonl                 one line per input file (status, field
                                  statuses, issue codes, timings; no full
                                  document text)
    summary.json                  run-level counts, engine info, config echo
    documents/<doc_id>.extraction.json   validated ExtractedDocument
    documents/<doc_id>.ocr.json          normalized OCR (unless --no-save-ocr)
    documents/<doc_id>.diagnostics.json  candidates, timings, ingest facts

Privacy: extraction outputs DO contain extracted values and field-level text
evidence; keep --out-dir out of version control (artifacts/ is gitignored).
Document bodies are never copied into summary/results files.

Exit codes: 0 = all documents completed; 1 = at least one failed (recorded);
2 = usage/environment error (bad input path, OCR engine unavailable, ...).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.extraction.base import get_extractor  # noqa: E402
from app.ingestion.documents import IngestionLimits  # noqa: E402
from app.ingestion.ocr import get_ocr_engine  # noqa: E402
from app.pipeline import (  # noqa: E402
    PipelineConfig,
    PipelineStatus,
    ProcessingResult,
    process_batch,
)
from app.validation.rules import ValidationConfig  # noqa: E402

DOCUMENT_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

_UNSAFE = re.compile(r"[^A-Za-z0-9_.\-]")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--input", type=Path, required=True, help="file or directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--pattern", default=None,
        help="glob for directory inputs (default: known document extensions)",
    )
    ap.add_argument("--ocr-engine", default="tesseract")
    ap.add_argument("--lang", default="eng", help="tesseract language")
    ap.add_argument("--psm", type=int, default=3, help="tesseract page segmentation mode")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-file-size-mb", type=float, default=25.0)
    ap.add_argument("--max-pages", type=int, default=10)
    ap.add_argument("--extractor", default="rule_based")
    ap.add_argument("--tolerance-abs", default="0.01", help="arithmetic tolerance (decimal)")
    ap.add_argument("--save-ocr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keep-work", action=argparse.BooleanOptionalAction, default=False)
    return ap


def collect_inputs(input_path: Path, pattern: str | None) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"input does not exist: {input_path}")
    if pattern:
        return sorted(p for p in input_path.rglob(pattern) if p.is_file())
    return sorted(
        p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in DOCUMENT_SUFFIXES
    )


def result_line(res: ProcessingResult) -> dict[str, Any]:
    line: dict[str, Any] = {
        "source": str(res.source_path),
        "document_id": res.document_id,
        "status": res.status.value,
        "failure_stage": res.failure_stage,
        "failure_reason": res.failure_reason,
        "timings_ms": {k: round(v, 1) for k, v in res.timings_ms.items()},
    }
    if res.document is not None:
        line["field_statuses"] = {
            name: fv.status.value for name, fv in res.document.named_fields()
        }
        line["issue_codes"] = [i.code for i in res.document.validation_issues]
    return line


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.perf_counter()

    try:
        inputs = collect_inputs(args.input, args.pattern)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if not inputs:
        print(f"ERROR: no input documents found under {args.input}", file=sys.stderr)
        return 2

    try:
        extractor = get_extractor(args.extractor)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    engine = None
    if extractor.requires_ocr:
        try:
            if args.ocr_engine == "tesseract":
                from app.ingestion.ocr.tesseract import TesseractConfig

                engine = get_ocr_engine(
                    "tesseract", config=TesseractConfig(lang=args.lang, psm=args.psm)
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

    try:
        tolerance = Decimal(args.tolerance_abs)
    except Exception:
        print("ERROR: --tolerance-abs must be a decimal string", file=sys.stderr)
        return 2

    config = PipelineConfig(
        limits=IngestionLimits(
            max_file_size_bytes=int(args.max_file_size_mb * 1024 * 1024),
            max_pages=args.max_pages,
            render_dpi=args.dpi,
        ),
        ocr_engine=engine,
        extractor=extractor,
        validation=ValidationConfig(arithmetic_tolerance_abs=tolerance),
        keep_work=args.keep_work,
    )

    out_dir: Path = args.out_dir
    docs_dir = out_dir / "documents"
    work_dir = out_dir / "work"
    docs_dir.mkdir(parents=True, exist_ok=True)

    results = process_batch(inputs, work_dir, config=config)

    # -- write outputs -------------------------------------------------------
    n_completed = n_failed = 0
    failures_by_stage: dict[str, int] = {}
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for i, res in enumerate(results):
            fh.write(json.dumps(result_line(res)) + "\n")
            if res.status is PipelineStatus.COMPLETED:
                n_completed += 1
            else:
                n_failed += 1
                stage = res.failure_stage or "?"
                failures_by_stage[stage] = failures_by_stage.get(stage, 0) + 1
            # Document ids contain ':' (file:<stem>:<sha12>), which is not a
            # legal Windows filename character. The JSON keeps the true id.
            key = _UNSAFE.sub(
                "_",
                res.document_id
                or f"FAILED_{i:04d}_{res.source_path.stem[:40]}",
            )
            if res.document is not None:
                (docs_dir / f"{key}.extraction.json").write_text(
                    res.document.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
            if args.save_ocr and res.ocr is not None:
                (docs_dir / f"{key}.ocr.json").write_text(
                    res.ocr.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
            diagnostics = {
                "status": res.status.value,
                "failure_stage": res.failure_stage,
                "failure_reason": res.failure_reason,
                "timings_ms": res.timings_ms,
                "ingested": (
                    {
                        "kind": res.ingested.kind,
                        "page_count": res.ingested.page_count,
                        "file_size_bytes": res.ingested.file_size_bytes,
                        "source_sha256": res.ingested.source_sha256,
                    }
                    if res.ingested
                    else None
                ),
                "extraction_diagnostics": (
                    res.extraction.diagnostics if res.extraction else None
                ),
            }
            (docs_dir / f"{key}.diagnostics.json").write_text(
                json.dumps(diagnostics, indent=2, default=str) + "\n", encoding="utf-8"
            )

    engine_desc = engine.describe() if engine is not None else None
    summary = {
        "tool": "docket.process_batch",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "input": str(args.input),
        "counts": {"total": len(results), "completed": n_completed, "failed": n_failed},
        "failures_by_stage": failures_by_stage,
        "ocr_engine": engine_desc,
        "extractor": {"name": extractor.name, "version": extractor.version},
        "config": {
            "dpi": args.dpi,
            "max_file_size_mb": args.max_file_size_mb,
            "max_pages": args.max_pages,
            "tolerance_abs": str(tolerance),
            "save_ocr": args.save_ocr,
            "keep_work": args.keep_work,
        },
        "wall_time_ms": round((time.perf_counter() - t_start) * 1000, 1),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"processed {len(results)} document(s): {n_completed} completed, {n_failed} failed"
    )
    if failures_by_stage:
        print(f"failures by stage: {failures_by_stage}")
    print(f"outputs: {out_dir}")
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
