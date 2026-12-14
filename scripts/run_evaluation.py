"""Run the extraction pipeline over a dataset split and evaluate it.

This is the M3 experiment driver. It (1) loads ground truth via the dataset
adapter, (2) selects the documents of one split from a split manifest
produced by scripts/make_splits.py, (3) runs the full pipeline on each
document image, (4) evaluates predictions against GT, and (5) writes:

    <out-dir>/run_config.json          full experiment record (versions,
                                       configs, manifest hashes, timestamp)
    <out-dir>/predictions.jsonl        one record per document: inference,
                                       evidence, ground truth, outcomes
    <out-dir>/summary.json             aggregate metrics with denominators
    <out-dir>/metrics.json             extraction + reliability/routing
                                       sections (unavailable ones say why)
    <out-dir>/failure_analysis.json    categorised failures
    <out-dir>/environment.json         machine, dependencies, engine, model,
                                       git identity

Split hygiene: the final ``test`` split is reserved for final comparisons.
Evaluating on it requires the explicit --allow-test-split flag, so accidental
test-set tuning is friction-marked and visible in the run config.

Usage:
    python scripts/run_evaluation.py --dataset sroie --root data/raw/sroie-mirror/data \
        --split-manifest experiments/splits/sroie_v1.manifest.json \
        --split validation --out-dir experiments/runs/run1 --dpi 200
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.evaluation.artifacts import (  # noqa: E402
    SCHEMA_VERSION,
    build_failure_analysis,
    build_metrics,
    collect_environment,
    git_info,
    write_experiment,
)
from app.evaluation.normalizers import ComparisonPolicy  # noqa: E402
from app.evaluation.runner import PredictionInput, evaluate_pairs  # noqa: E402
from app.evaluation.selection import select_split_records  # noqa: E402
from app.evaluation.statistics import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    compute_statistics,
)
from app.extraction.base import get_extractor  # noqa: E402
from app.ingestion.datasets import get_adapter  # noqa: E402
from app.ingestion.documents import IngestionLimits  # noqa: E402
from app.ingestion.ocr import get_ocr_engine  # noqa: E402
from app.ingestion.splits import load_manifest  # noqa: E402
from app.pipeline import PipelineConfig, process_document  # noqa: E402
from app.validation.rules import ValidationConfig  # noqa: E402

DOCKET_VERSION = "0.1.0"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", type=Path, required=True, help="dataset root directory")
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--split", required=True, help="split name inside the manifest")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--limit", type=int, default=None,
        help="process only first N documents (smoke runs)",
    )
    ap.add_argument(
        "--offset", type=int, default=0,
        help="skip first N split documents (chunked runs)",
    )
    ap.add_argument("--ocr-engine", default="tesseract")
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--psm", type=int, default=3)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--extractor", default="rule_based")
    # VLM backend options (used only when --extractor vlm_json).
    ap.add_argument(
        "--vlm-model-id", default=None,
        help="HF model id (default: SmolVLM-500M-Instruct)",
    )
    ap.add_argument("--vlm-revision", default=None, help="pin exact model revision")
    ap.add_argument(
        "--vlm-device", default="cpu", choices=["cpu", "xpu", "cuda", "auto"],
        help="execution device; 'auto' prefers xpu > cuda > cpu",
    )
    ap.add_argument("--vlm-dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--vlm-max-new-tokens", type=int, default=512)
    ap.add_argument(
        "--vlm-allow-download", action="store_true",
        help="permit explicit weight download (default: cached weights only)",
    )
    ap.add_argument(
        "--vlm-processor-kwarg", action="append", default=[], metavar="KEY=JSON",
        help='processor kwargs, repeatable, e.g. \'size={"longest_edge": 1024}\'',
    )
    ap.add_argument("--vlm-capture-logprobs", action="store_true")
    ap.add_argument("--tolerance-abs", default="0.01", help="arithmetic validation tolerance")
    ap.add_argument(
        "--amount-tolerance", default="0",
        help="evaluation money epsilon (default: exact)",
    )
    ap.add_argument(
        "--normalization", default="casefold_whitespace",
        choices=["exact", "casefold_whitespace", "casefold_nopunct"],
    )
    ap.add_argument(
        "--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="document-level bootstrap resamples for confidence intervals",
    )
    ap.add_argument(
        "--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED,
        help="seed for the deterministic bootstrap",
    )
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--allow-test-split", action="store_true",
                    help="required to evaluate on the reserved 'test' split")
    ap.add_argument(
        "--experiment-id", default=None,
        help="identifier recorded in run_config.json (default: generated)",
    )
    return ap


def _package_versions() -> dict[str, str]:
    out = {}
    for pkg in ("pydantic", "pypdfium2", "pytesseract", "pillow"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _build_extractor(args: argparse.Namespace):
    """Construct the extractor, wiring VLM flags when applicable."""
    if args.extractor != "vlm_json":
        return get_extractor(args.extractor)

    from app.extraction.vlm import VlmJsonExtractor, vlm_config_from_dict

    proc_kwargs: dict[str, Any] = {}
    for item in args.vlm_processor_kwarg:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--vlm-processor-kwarg expects KEY=JSON, got {item!r}")
        proc_kwargs[key.strip()] = json.loads(value)
    cfg_dict: dict[str, Any] = {
        "device": args.vlm_device,
        "dtype": args.vlm_dtype,
        "max_new_tokens": args.vlm_max_new_tokens,
        "allow_download": args.vlm_allow_download,
        "processor_kwargs": proc_kwargs,
        "capture_logprobs": args.vlm_capture_logprobs,
    }
    if args.vlm_model_id:
        cfg_dict["model_id"] = args.vlm_model_id
    if args.vlm_revision:
        cfg_dict["model_revision"] = args.vlm_revision
    return VlmJsonExtractor(vlm_config_from_dict(cfg_dict))


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.perf_counter()

    if args.split == "test" and not args.allow_test_split:
        print(
            "ERROR: 'test' is the reserved final split (no tuning/model selection). "
            "Re-run with --allow-test-split ONLY for final reported comparisons.",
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
    split_ids: list[str] = list(manifest["splits"][args.split])
    if args.offset:
        split_ids = split_ids[args.offset :]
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
            "ERROR: split manifest documents missing from adapter output: "
            f"{list(selection.missing_document_ids)}",
            file=sys.stderr,
        )
        return 2
    if selection.unexpected_document_ids:
        print(
            "ERROR: adapter output has image-backed documents absent from the "
            f"split manifest: {list(selection.unexpected_document_ids)}",
            file=sys.stderr,
        )
        return 2
    selected = list(selection.selected)
    missing_image_records = list(selection.missing_image_ids)
    if not selected:
        print("ERROR: no documents selected", file=sys.stderr)
        return 2

    try:
        extractor = _build_extractor(args)
    except (ValueError, json.JSONDecodeError) as e:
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

    # Fail fast for VLM backends: one load attempt with an actionable error,
    # instead of N identical per-document failures.
    if args.extractor == "vlm_json":
        try:
            extractor.model.load()  # type: ignore[attr-defined]
        except Exception as e:
            print(f"ERROR: VLM model cannot load: {e}", file=sys.stderr)
            return 2

    git = git_info()
    ocr_description = engine.describe() if engine is not None else None
    if args.extractor == "vlm_json":
        vlm_cfg = getattr(extractor, "config", None)
        model_info = {
            "id": getattr(vlm_cfg, "model_id", args.vlm_model_id),
            "revision": getattr(vlm_cfg, "model_revision", args.vlm_revision),
            "reason": None,
        }
        described = getattr(extractor, "model", None)
        described = described.describe() if described is not None else {}
        device = described.get("device") or args.vlm_device
    else:
        model_info = {
            "id": None,
            "revision": None,
            "reason": "rule_based backend uses no pretrained weights",
        }
        device = "cpu"
    experiment_id = args.experiment_id or (
        f"{adapter.info.name}_{args.split}_{extractor.name}_"
        f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir / "work"

    config = PipelineConfig(
        limits=IngestionLimits(render_dpi=args.dpi),
        ocr_engine=engine,
        extractor=extractor,
        validation=ValidationConfig(
            arithmetic_tolerance_abs=Decimal(args.tolerance_abs)
        ),
        keep_work=args.keep_work,
    )
    policy = ComparisonPolicy(
        normalization=args.normalization,
        amount_tolerance=Decimal(args.amount_tolerance),
    )

    pairs: list[PredictionInput] = []
    n_processed = 0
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
            continue
        res = process_document(rec.image_path, work_root / f"d{i:05d}", config=config)
        n_processed += 1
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
        if (i + 1) % 25 == 0:
            print(f"  processed {i + 1}/{len(selected)}", flush=True)

    run_meta: dict[str, Any] = {
        "tool": "docket.run_evaluation",
        "docket_version": DOCKET_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": adapter.info.name,
        "dataset_version": adapter.info.version,
        "dataset_root": str(args.root),
        "split": args.split,
        "split_manifest": str(args.split_manifest),
        "manifest_assignment_hash": manifest.get("assignment_hash"),
        "manifest_candidate_ids_hash": manifest.get("candidate_ids_hash"),
        "manifest_seed": manifest.get("seed"),
        "allow_test_split_used": args.split == "test",
        "n_selected": len(selected),
        "offset": args.offset,
        "limit": args.limit,
        "n_processed": n_processed,
        "missing_records": list(selection.missing_document_ids),
        "missing_image_records": missing_image_records,
        "unexpected_records": list(selection.unexpected_document_ids),
        "backend": {
            "extractor": {"name": extractor.name, "version": extractor.version},
            "ocr_engine": engine.describe() if engine is not None else None,
            **(
                {
                    "vlm": {
                        "prompt": extractor.prompt_info(),
                        "config": {
                            k: v for k, v in vars(args).items() if k.startswith("vlm")
                        },
                    }
                }
                if args.extractor == "vlm_json"
                else {}
            ),
        },
        "pipeline_config": {
            "dpi": args.dpi, "psm": args.psm, "lang": args.lang,
            "validation_tolerance_abs": args.tolerance_abs,
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "package_versions": _package_versions(),
        "python": sys.version.split()[0],
        "wall_time_s": None,  # filled below
    }
    run_meta.update(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": experiment_id,
            "seed": {
                "split": manifest.get("seed"),
                "decoding": None,
                "reason": "the rule-based backend is deterministic and uses no seed",
            },
            "evaluation": {
                "normalization": args.normalization,
                "amount_tolerance": args.amount_tolerance,
            },
            "thresholds": {
                "available": False,
                "reason": "no routing policy was supplied to run_evaluation",
            },
            "git": git,
            "split_is_test": args.split == "test",
            # The documented field must mean the FLAG, not inferred from split.
            "allow_test_split_used": args.allow_test_split,
            "allow_test_split_flag": args.allow_test_split,
        }
    )

    result = evaluate_pairs(pairs, policy=policy, run_meta=run_meta)

    run_meta["wall_time_s"] = round(time.perf_counter() - t_start, 2)
    result.summary["run"]["wall_time_s"] = run_meta["wall_time_s"]

    statistics = compute_statistics(
        result.per_document,
        n_resamples=args.bootstrap_resamples,
        seed=args.bootstrap_seed,
    )
    metrics = build_metrics(result.summary, statistics=statistics)
    failure_analysis = build_failure_analysis(result.per_document, result.summary)
    environment = collect_environment(
        git=git, ocr=ocr_description, model=model_info, device=device
    )
    write_experiment(
        out_dir,
        run_config=run_meta,
        predictions=result.per_document,
        summary=result.summary,
        metrics=metrics,
        failure_analysis=failure_analysis,
        environment=environment,
    )
    if not args.keep_work and work_root.exists():
        import shutil

        shutil.rmtree(work_root, ignore_errors=True)

    # Console summary (honest, with denominators).
    docs = result.summary["documents"]
    print(
        f"\ndocuments: {docs['n_input']} input | {docs['n_pipeline_failures']} pipeline failures | "
        f"{docs['n_exact_match']}/{docs['n_em_scoreable']} exact match"
    )
    for name, fm in result.summary["fields"].items():
        if fm["n_scored"] == 0 and fm["counts"]["skipped"] and not fm["counts"]["gt_unparseable"]:
            continue
        acc = fm["accuracy"]
        print(
            f"  {name:<26} n={fm['n_scored']:<4} acc={acc if acc is None else round(acc, 4):<7} "
            f"P={_fmt(fm['precision'])} R={_fmt(fm['recall'])} cov={_fmt(fm['coverage'])} "
            f"gt_unparseable={fm['counts']['gt_unparseable']}"
        )
    print(f"outputs: {out_dir}")
    return 0


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else str(round(x, 4))


if __name__ == "__main__":
    raise SystemExit(main())
