"""Build the Sprint 8 CORD field-calibration dataset from extraction runs.

One row is ``(document_id, extraction_run_id, field)`` following the contract
in ``configs/calibration/cord_field_calibration_v1.json``. Every annotated
field slot is present, including missing and extracted-invalid cases, so
exclusions remain countable.

The script reads only local, provenance-verified CORD prediction runs under
``data/sprint8/runs``. It never touches the official CORD test split. The
frozen Sprint 5 manifest is read for partition membership, never modified.

Usage:
    python scripts/build_cord_calibration_dataset.py \
        --source-split train_remaining \
        --backends ocr,ocr_preprocess,deterministic,qwen3_vl,ocr_qwen3_vl \
        --out data/sprint8/datasets/cord_train_remaining_rows.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.experiment import (  # noqa: E402
    build_calibration_row,
    extraction_version,
    run_fingerprint,
    summarize_rows,
)
from app.common.contracts import FIELD_NAMES  # noqa: E402

DEFAULT_BACKENDS = (
    "ocr",
    "ocr_preprocess",
    "deterministic",
    "qwen3_vl",
    "ocr_qwen3_vl",
)
SOURCE_TO_SPLIT = {
    "validation_remaining": "validation",
    "eval": "eval",
    "dev": "dev",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_assignment(
    source_split: str,
    source_manifest: dict[str, Any],
    train_cal_manifest: dict[str, Any],
    source_manifest_path: Path,
) -> dict[str, str]:
    """Map every allowed document_id to its experiment split."""
    if source_split == "train_remaining":
        recorded = train_cal_manifest.get("source_manifest") or {}
        if recorded.get("sha256") != sha256_file(source_manifest_path):
            raise ValueError(
                "train/calibration manifest was built from a different source "
                "manifest; rebuild it before generating rows"
            )
        mapping: dict[str, str] = {}
        for split_name in ("train", "calibration"):
            for doc_id in train_cal_manifest["splits"][split_name]:
                if doc_id in mapping:
                    raise ValueError(f"document in two splits: {doc_id}")
                mapping[doc_id] = split_name
        allowed = set(source_manifest["splits"]["train_remaining"])
        if set(mapping) != allowed:
            raise ValueError(
                "train/calibration manifest does not cover train_remaining exactly"
            )
        return mapping
    if source_split not in SOURCE_TO_SPLIT:
        raise ValueError(f"unsupported source split: {source_split!r}")
    split_name = SOURCE_TO_SPLIT[source_split]
    allowed = set(source_manifest["splits"][source_split])
    return {doc_id: split_name for doc_id in allowed}


def build_dataset(
    *,
    runs_dir: Path,
    source_split: str,
    backends: tuple[str, ...],
    source_manifest_path: Path,
    train_cal_manifest_path: Path,
    out_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    train_cal_manifest = json.loads(
        train_cal_manifest_path.read_text(encoding="utf-8")
    )
    assignment = split_assignment(
        source_split, source_manifest, train_cal_manifest, source_manifest_path
    )
    rows: list[dict[str, Any]] = []
    run_summaries: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []

    for backend in backends:
        run_dir = runs_dir / f"{source_split}_{backend}"
        pred_path = run_dir / "predictions.jsonl"
        config_path = run_dir / "run_config.json"
        summary_path = run_dir / "summary.json"
        for path in (pred_path, config_path, summary_path):
            if not path.exists():
                raise FileNotFoundError(f"missing run artifact: {path}")
        run_config = json.loads(config_path.read_text(encoding="utf-8"))
        run_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if run_config.get("backends", run_config.get("backend")) not in (
            backend,
            None,
        ):
            raise ValueError(f"{run_dir}: backend mismatch in run_config.json")
        if run_summary.get("split", {}).get("name") != source_split:
            raise ValueError(
                f"{run_dir}: split mismatch in summary.json "
                f"({run_summary.get('split', {}).get('name')!r})"
            )
        fingerprint = run_fingerprint(run_config)
        run_id = f"run:{backend}:{source_split}:{fingerprint}"
        version = extraction_version(run_config)
        policy = run_summary.get("comparison_policy") or {
            "normalization": "unknown",
            "amount_tolerance": "unknown",
        }

        seen_docs: set[str] = set()
        records = 0
        with pred_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                doc_id = record.get("document_id")
                if doc_id not in assignment:
                    raise ValueError(
                        f"{run_dir}: document {doc_id!r} is not in the "
                        f"{source_split!r} split assignment"
                    )
                if doc_id in seen_docs:
                    raise ValueError(f"{run_dir}: duplicate document {doc_id!r}")
                seen_docs.add(doc_id)
                records += 1
                if (record.get("pipeline") or {}).get("status") != "completed":
                    pipeline = record.get("pipeline") or {}
                    failures.append(
                        {
                            "document_id": doc_id,
                            "backend": backend,
                            "failure_stage": pipeline.get("failure_stage"),
                            "failure_reason": pipeline.get("failure_reason"),
                        }
                    )
                for field in FIELD_NAMES:
                    rows.append(
                        build_calibration_row(
                            record,
                            field=field,
                            backend=backend,
                            split=assignment[doc_id],
                            extraction_run_id=run_id,
                            version=version,
                            comparison_policy=policy,
                        )
                    )
        if seen_docs != set(assignment):
            missing = sorted(set(assignment) - seen_docs)
            extra = sorted(seen_docs - set(assignment))
            raise ValueError(
                f"{run_dir}: document coverage mismatch (missing={missing[:3]}, "
                f"extra={extra[:3]})"
            )
        perf = run_summary.get("performance") or {}
        run_summaries[backend] = {
            "run_dir": str(run_dir).replace("\\", "/"),
            "extraction_run_id": run_id,
            "extraction_version": version,
            "predictions_sha256": sha256_file(pred_path),
            "run_config_sha256": sha256_file(config_path),
            "records": records,
            "failed_documents": sum(1 for f in failures if f["backend"] == backend),
            "total_latency_ms": perf.get("total_latency_ms"),
            "wall_time_s": perf.get("wall_time_s"),
            "device": perf.get("device"),
        }

    keys = [(r["document_id"], r["extraction_run_id"], r["field"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise AssertionError("duplicate calibration row keys")
    if any(r["document_id"] not in assignment for r in rows):
        raise AssertionError("row outside the assigned split")

    summary = summarize_rows(rows)
    summary.update(
        {
            "source_split": source_split,
            "backends": list(backends),
            "splits": dict(
                sorted(Counter(row["split"] for row in rows).items())
            ),
            "documents_by_split": {
                split: len(
                    {r["document_id"] for r in rows if r["split"] == split}
                )
                for split in sorted({r["split"] for r in rows})
            },
            "runs": run_summaries,
            "failures": failures,
            "source_manifest": {
                "path": str(source_manifest_path).replace("\\", "/"),
                "sha256": sha256_file(source_manifest_path),
            },
            "train_cal_manifest": {
                "path": str(train_cal_manifest_path).replace("\\", "/"),
                "sha256": sha256_file(train_cal_manifest_path),
            },
            "schema_version": "docket-field-calibration/1.0",
            "serving_metadata_version": "docket-serving-metadata/1.0",
            "row_grain": ["document_id", "extraction_run_id", "field"],
        }
    )
    summary["exclusions_by_split"] = {}
    for split in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == split]
        summary["exclusions_by_split"][split] = summarize_rows(part)[
            "exclusion_reasons"
        ]
    return rows, summary


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            clean = {k: v for k, v in row.items() if not k.startswith("_")}
            fh.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=Path("data/sprint8/runs"))
    ap.add_argument(
        "--source-split",
        default="train_remaining",
        choices=["train_remaining", "validation_remaining", "eval", "dev"],
    )
    ap.add_argument("--backends", default=",".join(DEFAULT_BACKENDS))
    ap.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("reports/sprint5_cord/cord_split_manifest.json"),
    )
    ap.add_argument(
        "--train-cal-manifest",
        type=Path,
        default=Path("reports/sprint8/cord_train_calibration_split_manifest.json"),
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    if args.out.exists() and not args.overwrite:
        print(f"ERROR: {args.out} exists; pass --overwrite", file=sys.stderr)
        return 2
    backends = tuple(b.strip() for b in args.backends.split(",") if b.strip())
    rows, summary = build_dataset(
        runs_dir=args.runs_dir,
        source_split=args.source_split,
        backends=backends,
        source_manifest_path=args.source_manifest,
        train_cal_manifest_path=args.train_cal_manifest,
        out_path=args.out,
    )
    write_jsonl(args.out, rows)
    summary["dataset_path"] = str(args.out).replace("\\", "/")
    summary["dataset_sha256"] = sha256_file(args.out)
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {args.out}: rows={summary['rows']} eligible={summary['eligible_rows']} "
        f"docs={summary['documents']} documents_by_split={summary['documents_by_split']}"
    )
    print(f"summary: {summary_path}")
    print(f"sha256: {summary['dataset_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
