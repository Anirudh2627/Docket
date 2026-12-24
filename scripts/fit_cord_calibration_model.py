"""Fit, calibrate and freeze the CORD field reliability estimator.

Protocol (fixed before validation/eval are touched):

1. Load the CORD train_remaining dataset and the versioned 70/30 manifest.
   Only rows with ``split == "train"`` train the base model.
2. Select L2 strength by document-grouped 5-fold CV inside the train split
   (all backends of one document stay in the same fold). The selection
   metric is out-of-fold log loss.
3. Refit the base logistic model on the full train split.
4. On the calibration split: document-level 5-fold cross-fitting of
   temperature scaling gives honest out-of-fold scores. The deployment
   temperature is fit on the full calibration split.
5. Select operating thresholds on calibration cross-fitted scores only,
   using the evidence-gated routing policy (``require_evidence=True``).
   Baselines get their own thresholds by the same rule.
6. Freeze the model, configuration, hashes and thresholds to
   ``reports/sprint8/frozen/``. Validation and eval must use only this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.crossfit import (  # noqa: E402
    assign_folds,
    cross_fitted_probabilities,
    fit_temperature,
)
from app.calibration.estimator import (  # noqa: E402
    ReliabilityModel,
    train_logistic,
)
from app.calibration.evaluation import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    average_precision,
)
from app.calibration.experiment import (  # noqa: E402
    BASELINE_NAMES,
    DEFAULT_THRESHOLD_GRID,
    OPERATING_BLOCKING_WARNINGS,
    build_feature_matrix,
    evaluate_score_source,
    paired_difference,
    score_ocr_confidence,
    score_sroie_model,
    score_status_validated,
    select_operating_threshold,
    summarize_rows,
)
from app.calibration.metrics import brier, ece  # noqa: E402
from app.calibration.schema import (  # noqa: E402
    CALIBRATION_SCHEMA_VERSION,
    FEATURE_ALLOWLIST,
)
from app.evaluation.artifacts import git_info  # noqa: E402
from app.evaluation.serving_metadata import SERVING_METADATA_VERSION  # noqa: E402
from app.evaluation.statistics import auroc  # noqa: E402

CODE_FILES = (
    "app/calibration/schema.py",
    "app/calibration/experiment.py",
    "app/calibration/estimator.py",
    "app/calibration/crossfit.py",
    "app/calibration/features.py",
    "app/calibration/metrics.py",
    "app/calibration/evaluation.py",
    "app/evaluation/serving_metadata.py",
    "app/routing/policy.py",
    "configs/calibration/cord_field_calibration_v1.json",
    "scripts/make_cord_train_calibration_split.py",
    "scripts/build_cord_calibration_dataset.py",
    "scripts/fit_cord_calibration_model.py",
    "scripts/evaluate_cord_calibration.py",
)

DEFAULT_L2_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
DEFAULT_SEED = 20261223
DEFAULT_FOLDS = 5


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def code_provenance() -> dict[str, Any]:
    files = {}
    for rel in CODE_FILES:
        path = REPO_ROOT / rel
        if not path.exists():
            raise FileNotFoundError(f"frozen code file missing: {rel}")
        files[rel] = sha256_file(path)
    return {
        "files": files,
        "fingerprint": sha256_json(files),
        "git": git_info(),
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _log_loss(probs: list[float], labels: list[int]) -> float:
    eps = 1e-12
    total = 0.0
    for p, y in zip(probs, labels, strict=True):
        p = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / len(probs)


def grouped_cv_select_l2(
    rows: list[dict[str, Any]],
    matrix: list[list[float]],
    labels: list[int],
    docs: list[str],
    *,
    l2_grid: tuple[float, ...],
    n_folds: int,
    seed: int,
) -> tuple[float, dict[str, Any]]:
    folds = assign_folds(docs, n_folds=n_folds, seed=seed)
    results = []
    for l2 in l2_grid:
        oof = [0.0] * len(rows)
        per_fold = {}
        for fold in range(n_folds):
            held = [
                i for i, doc in enumerate(docs) if folds.doc_to_fold[doc] == fold
            ]
            fit = [
                i for i, doc in enumerate(docs) if folds.doc_to_fold[doc] != fold
            ]
            model = train_logistic(
                [matrix[i] for i in fit],
                [labels[i] for i in fit],
                list(FEATURE_ALLOWLIST),
                l2=l2,
                seed=seed,
            )
            fold_scores = []
            for i in held:
                score = model.score(
                    {
                        name: value
                        for name, value in zip(
                            FEATURE_ALLOWLIST, matrix[i], strict=True
                        )
                    }
                )
                oof[i] = score
                fold_scores.append(score)
            per_fold[str(fold)] = {
                "n_fit_rows": len(fit),
                "n_fit_documents": len({docs[i] for i in fit}),
                "n_held_out_rows": len(held),
                "log_loss": round(
                    _log_loss(fold_scores, [labels[i] for i in held]), 6
                ),
                "brier": round(brier(fold_scores, [labels[i] for i in held]), 6),
            }
        results.append(
            {
                "l2": l2,
                "oof_log_loss": round(_log_loss(oof, labels), 6),
                "oof_brier": round(brier(oof, labels), 6),
                "oof_ece10": round(ece(oof, labels, bins=10), 6),
                "oof_auroc": None
                if auroc(oof, labels) is None
                else round(auroc(oof, labels), 6),
                "oof_average_precision": None
                if average_precision(oof, labels) is None
                else round(average_precision(oof, labels), 6),
                "folds": per_fold,
            }
        )
    best = min(results, key=lambda item: (item["oof_log_loss"], item["l2"]))
    info = {
        "method": "document-grouped K-fold CV within the train split",
        "n_folds": n_folds,
        "seed": seed,
        "fold_assignment": folds.to_dict(),
        "candidates": results,
        "selected_l2": best["l2"],
        "selection_metric": "out-of-fold log loss",
    }
    return float(best["l2"]), info


def all_scores(
    rows: list[dict[str, Any]],
    estimator_model: ReliabilityModel,
    sroie_model: ReliabilityModel,
) -> dict[str, list[float]]:
    matrix, _ = build_feature_matrix(rows)
    estimator = [
        estimator_model.score(
            {
                name: value
                for name, value in zip(FEATURE_ALLOWLIST, values, strict=True)
            }
        )
        for values in matrix
    ]
    return {
        "estimator": estimator,
        "ocr_confidence": score_ocr_confidence(rows),
        "status_validated": score_status_validated(rows),
        "sroie_model": score_sroie_model(rows, sroie_model),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/sprint8/datasets/cord_train_remaining_rows.jsonl"),
    )
    ap.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("reports/sprint8/cord_train_calibration_split_manifest.json"),
    )
    ap.add_argument(
        "--sroie-model",
        type=Path,
        default=Path("reports/reliability_crossfit_v1/model.json"),
    )
    ap.add_argument(
        "--out-dir", type=Path, default=Path("reports/sprint8/frozen")
    )
    ap.add_argument("--l2-grid", default="0.1,0.3,1.0,3.0,10.0")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    ap.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    ap.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    ap.add_argument("--target-error-rate", type=float, default=0.05)
    ap.add_argument("--min-accepted", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        print(f"ERROR: {args.out_dir} is not empty; frozen output is write-once", file=sys.stderr)
        return 2

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    train_manifest_ids = set(manifest["splits"]["train"])
    calib_manifest_ids = set(manifest["splits"]["calibration"])
    if train_manifest_ids & calib_manifest_ids:
        print("ERROR: split manifest train/calibration overlap", file=sys.stderr)
        return 2

    rows = load_rows(args.dataset)
    doc_split: dict[str, str] = {}
    for row in rows:
        doc = row["document_id"]
        if doc in doc_split and doc_split[doc] != row["split"]:
            print(f"ERROR: document {doc} appears in two splits", file=sys.stderr)
            return 2
        doc_split[doc] = row["split"]
    if not rows:
        print("ERROR: empty dataset", file=sys.stderr)
        return 2
    if set(doc for doc, s in doc_split.items() if s == "train") != train_manifest_ids:
        print("ERROR: train rows do not match the manifest train split", file=sys.stderr)
        return 2
    if set(doc for doc, s in doc_split.items() if s == "calibration") != calib_manifest_ids:
        print("ERROR: calibration rows do not match the manifest split", file=sys.stderr)
        return 2
    if set(doc_split.values()) - {"train", "calibration"}:
        print("ERROR: dataset contains splits other than train/calibration", file=sys.stderr)
        return 2

    sroie_model = ReliabilityModel.load(args.sroie_model)

    train_rows = [r for r in rows if r["split"] == "train"]
    calib_rows = [r for r in rows if r["split"] == "calibration"]
    train_fit = [r for r in train_rows if r["estimator_eligible"]]
    calib_fit = [r for r in calib_rows if r["estimator_eligible"]]
    if not train_fit or not calib_fit:
        print("ERROR: no eligible rows in a fit partition", file=sys.stderr)
        return 2

    # Strict feature build over EVERY row of both fit partitions.
    all_fit_rows = train_rows + calib_rows
    _, feature_names = build_feature_matrix(all_fit_rows)
    if list(feature_names) != list(FEATURE_ALLOWLIST):
        print("ERROR: feature allowlist drift", file=sys.stderr)
        return 2

    train_matrix, _ = build_feature_matrix(train_fit)
    calib_matrix, _ = build_feature_matrix(calib_fit)
    train_labels = [int(r["label_value_correct"]) for r in train_fit]
    calib_labels = [int(r["label_value_correct"]) for r in calib_fit]
    train_docs = [str(r["document_id"]) for r in train_fit]
    calib_docs = [str(r["document_id"]) for r in calib_fit]
    if len(set(train_labels)) < 2 or len(set(calib_labels)) < 2:
        print("ERROR: a fit partition has a single class", file=sys.stderr)
        return 2

    l2_grid = tuple(float(v) for v in args.l2_grid.split(",") if v.strip())
    best_l2, cv_info = grouped_cv_select_l2(
        train_fit,
        train_matrix,
        train_labels,
        train_docs,
        l2_grid=l2_grid,
        n_folds=args.folds,
        seed=args.seed,
    )
    print(f"train: {len(train_fit)} rows / {len(set(train_docs))} docs; selected l2={best_l2}")

    base = train_logistic(
        train_matrix,
        train_labels,
        list(FEATURE_ALLOWLIST),
        l2=best_l2,
        seed=args.seed,
    )

    # Honest calibration scores via document-level cross-fitting.
    calib_feature_rows = [
        {name: value for name, value in zip(FEATURE_ALLOWLIST, values, strict=True)}
        for values in calib_matrix
    ]
    calib_logits = [base.raw_logit(r) for r in calib_feature_rows]
    oof_scores, crossfit_info = cross_fitted_probabilities(
        base,
        calib_feature_rows,
        calib_labels,
        calib_docs,
        n_folds=args.folds,
        seed=args.seed,
    )
    deployment_temperature = fit_temperature(calib_logits, calib_labels)
    deployment = ReliabilityModel(
        feature_names=list(FEATURE_ALLOWLIST),
        coef=list(base.coef),
        intercept=base.intercept,
        temperature=deployment_temperature,
        meta={},
    )

    # Scores for ALL rows (automation needs every field), then eligible subset.
    calib_all_scores = all_scores(calib_rows, deployment, sroie_model)
    # Cross-fitted estimator scores aligned to all calibration rows.
    eligible_indices = [
        index for index, row in enumerate(calib_rows) if row["estimator_eligible"]
    ]
    if len(eligible_indices) != len(oof_scores):
        print("ERROR: calibration eligible index mismatch", file=sys.stderr)
        return 2
    estimator_all = list(calib_all_scores["estimator"])
    for index, score in zip(eligible_indices, oof_scores, strict=True):
        estimator_all[index] = score
    calib_all_scores["estimator"] = estimator_all

    # Metrics on calibration (honest cross-fitted + in-sample optimistic).
    calib_eligible_scores = {
        name: [scores[i] for i in eligible_indices]
        for name, scores in calib_all_scores.items()
    }
    in_sample_estimator = [deployment.score(r) for r in calib_feature_rows]
    calib_metrics = {
        "estimator_cross_fitted": evaluate_score_source(
            calib_docs,
            calib_eligible_scores["estimator"],
            calib_labels,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        ),
        "estimator_in_sample": evaluate_score_source(
            calib_docs,
            in_sample_estimator,
            calib_labels,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        ),
    }
    for name in BASELINE_NAMES:
        calib_metrics[name] = evaluate_score_source(
            calib_docs,
            calib_eligible_scores[name],
            calib_labels,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
    point = calib_metrics["estimator_cross_fitted"]["point"]
    baselines_point = {n: calib_metrics[n]["point"] for n in BASELINE_NAMES}
    calib_comparison = {
        name: paired_difference(
            calib_docs,
            calib_eligible_scores["estimator"],
            calib_eligible_scores[name],
            calib_labels,
            point_a=point,
            point_b=baselines_point[name],
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        for name in BASELINE_NAMES
    }

    # Operating thresholds: selected on calibration only.
    thresholds: dict[str, Any] = {}
    for source in ("estimator", *BASELINE_NAMES):
        selection = select_operating_threshold(
            calib_rows,
            calib_all_scores[source],
            threshold_grid=DEFAULT_THRESHOLD_GRID,
            target_error_rate=args.target_error_rate,
            min_accepted=args.min_accepted,
        )
        thresholds[source] = {
            "selected_threshold": selection["selected"]["threshold"],
            "target_error_rate": selection["target_error_rate"],
            "min_accepted": selection["min_accepted"],
            "target_met": selection["target_met"],
            "reason": selection["reason"],
            "calibration_automation": selection["selected"],
        }
        print(
            f"threshold[{source}] = {selection['selected']['threshold']:.2f} "
            f"(accepted={selection['selected']['accepted_fields']}, "
            f"error={selection['selected']['accepted_field_error_rate']}, "
            f"target_met={selection['target_met']})"
        )

    code = code_provenance()
    frozen_config: dict[str, Any] = {
        "config_version": "docket-cord-calibration-experiment/1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
        "serving_metadata_version": SERVING_METADATA_VERSION,
        "model_format": "docket-reliability/1.0",
        "estimator": {
            "type": "pooled logistic regression (single model across backends)",
            "feature_names": list(FEATURE_ALLOWLIST),
            "n_features": len(FEATURE_ALLOWLIST),
            "l2": best_l2,
            "fit_seed": args.seed,
            "calibration_method": (
                "temperature scaling (document-level cross-fitted for "
                "honest calibration)"
            ),
            "temperature": deployment_temperature,
            "temperature_fit_split": "calibration",
            "crossfit": {
                "n_folds": args.folds,
                "seed": args.seed,
                "fold_temperatures": {
                    k: v["temperature"] for k, v in crossfit_info["folds"].items()
                },
                "fold_assignment_sha256": crossfit_info["assignment"][
                    "document_folds_sha256"
                ],
            },
            "grouped_cv": cv_info,
        },
        "threshold_selection": {
            "rule": (
                "On calibration cross-fitted scores only: keep thresholds with at "
                "least min_accepted accepted fields and accepted-field error rate "
                "<= target_error_rate; pick the one with the most accepted fields. "
                "If none meets the target, pick the lowest error rate among "
                "candidates with enough accepted fields."
            ),
            "target_error_rate": args.target_error_rate,
            "min_accepted": args.min_accepted,
            "threshold_grid": list(DEFAULT_THRESHOLD_GRID),
            "operating_blocking_warnings": list(OPERATING_BLOCKING_WARNINGS),
            "required_fields": ["total"],
            "require_evidence": True,
            "sources": thresholds,
        },
        "baselines": {
            "ocr_confidence": "raw OCR confidence; 0.5 when the engine gave none",
            "status_validated": "1 when status is validated, else 0 (fixed rule)",
            "sroie_model": {
                "path": str(args.sroie_model).replace("\\", "/"),
                "sha256": sha256_file(args.sroie_model),
                "format": sroie_model.meta.get("format", "docket-reliability/1.0"),
                "application": "applied without retraining; shared SROIE features",
            },
        },
        "protocol": {
            "fit_split": "train (123 documents from train_remaining)",
            "calibration_split": "calibration (53 documents from train_remaining)",
            "validation_split": "validation_remaining (70 documents)",
            "eval_split": "eval (30 documents, run exactly once after freeze)",
            "dev_split": "not used for fitting, calibration or threshold selection",
            "official_test": "permanently sealed; never downloaded or accessed",
            "row_grain": ["document_id", "extraction_run_id", "field"],
            "label_target": "label_value_correct",
            "document_level_splits": True,
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "data": {
            "source_manifest": "reports/sprint5_cord/cord_split_manifest.json",
            "source_manifest_sha256": sha256_file(
                Path("reports/sprint5_cord/cord_split_manifest.json")
            ),
            "split_manifest": str(args.split_manifest).replace("\\", "/"),
            "split_manifest_sha256": sha256_file(args.split_manifest),
            "dataset": str(args.dataset).replace("\\", "/"),
            "dataset_sha256": sha256_file(args.dataset),
            "train_rows": len(train_fit),
            "train_documents": len(set(train_docs)),
            "calibration_rows": len(calib_fit),
            "calibration_documents": len(set(calib_docs)),
            "train_summary": summarize_rows(train_rows),
            "calibration_summary": summarize_rows(calib_rows),
            "backends": sorted({str(row["backend"]) for row in rows}),
        },
        "code": code,
    }
    frozen_config["config_fingerprint"] = sha256_json(frozen_config)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    deployment.meta = {
        "model_version": "docket-cord-reliability/1.0",
        "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
        "feature_definitions": {
            name: _feature_definition(name) for name in FEATURE_ALLOWLIST
        },
        "l2": best_l2,
        "seed": args.seed,
        "temperature": deployment_temperature,
        "fit_split": "train",
        "calibration_split": "calibration",
        "train_rows": len(train_fit),
        "train_documents": len(set(train_docs)),
        "calibration_rows": len(calib_fit),
        "calibration_documents": len(set(calib_docs)),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "dataset_sha256": sha256_file(args.dataset),
        "config_fingerprint": frozen_config["config_fingerprint"],
        "serving_metadata_version": SERVING_METADATA_VERSION,
    }
    deployment.save(args.out_dir / "model.json")
    (args.out_dir / "config.json").write_text(
        json.dumps(frozen_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "calibration_metrics.json").write_text(
        json.dumps(
            {
                "calibration_metrics": calib_metrics,
                "comparison_vs_baselines": calib_comparison,
                "thresholds": thresholds,
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"frozen model: {args.out_dir / 'model.json'}")
    print(f"frozen config fingerprint: {frozen_config['config_fingerprint']}")
    print(f"code fingerprint: {code['fingerprint']}")
    return 0


def _feature_definition(name: str) -> str:
    if name.startswith("f_"):
        return "one-hot indicator for the field being scored"
    from app.calibration.schema import load_schema

    return str(load_schema()["feature_definitions"].get(name, name))


if __name__ == "__main__":
    raise SystemExit(main())
