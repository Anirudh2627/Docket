"""Fit the reliability estimator LEAKAGE-FREE and evaluate calibration honestly.

Protocol (fixed, no validation labels anywhere):
1. Fit the base logistic model on the TRAIN split only.
2. Score the calibration split with that base model. No calibration label is
   used to fit the base model.
3. Document-level K-fold cross-fitting inside calibration: for each fold, fit
   the temperature on the other folds and score the held-out fold. These
   out-of-fold scores are what measure calibration and what threshold
   selection must consume — no document is scored by a calibrator fitted on
   its own label.
4. Fit the FINAL deployment temperature on the full calibration split.
5. Report three clearly separated metric families: in-sample calibration
   (optimistic), cross-fitted calibration (honest), and validation (the one
   frozen evaluation).
6. Only the validation split is used for evaluation. The test split is never
   loaded.

Outputs into --out-dir: model.json (deployment), metrics.json,
predictions.jsonl (per-row cross-fitted calibration scores + validation
scores), fold_assignment.json.

Usage:
    python scripts/fit_crossfit_reliability.py \
        --manifest experiments/splits/sroie_v1.manifest.json \
        --train-pred experiments/runs/sroie_train_rule_based_tess540/predictions.jsonl \
        --calib-pred experiments/runs/sroie_cal_rule_based_tess540/predictions.jsonl \
        --eval-pred experiments/runs/sroie_val_rule_based_tess540/predictions.jsonl \
        --out-dir reports/reliability_crossfit_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.crossfit import (  # noqa: E402
    DEFAULT_FOLDS,
    DEFAULT_SEED,
    cross_fitted_probabilities,
    fit_temperature,
)
from app.calibration.estimator import MODEL_FORMAT, train_logistic  # noqa: E402
from app.calibration.evaluation import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    average_precision,
    bootstrap_difference,
    bootstrap_metric,
    evaluate_scores,
    prediction_sha256,
)
from app.calibration.features import (  # noqa: E402
    FEATURE_DEFINITIONS,
    FEATURE_NAMES,
    assert_disjoint,
    iter_rows,
    load_split_ids,
    rows_to_matrix,
)
from app.calibration.metrics import brier, ece  # noqa: E402
from app.evaluation.artifacts import collect_environment, git_info  # noqa: E402
from app.evaluation.statistics import auroc  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(
    rows: list[dict[str, float]],
    labels: list[int],
    docs: list[str],
    fields: list[str],
) -> dict:
    return {"rows": rows, "labels": labels, "docs": docs, "fields": fields}


def load_split(path: Path, ids: set[str]) -> dict:
    rows, labels, docs, fields = [], [], [], []
    for row, label, doc, field in iter_rows([path], allowed_ids=ids):
        rows.append(row)
        labels.append(label)
        docs.append(doc)
        fields.append(field)
    return collect(rows, labels, docs, fields)


def metrics_bundle(
    scores: list[float],
    labels: list[int],
    docs: list[str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    bundle = bootstrap_metric(docs, scores, labels, n_resamples=resamples, seed=seed)
    point = bundle.pop("point")
    detail = evaluate_scores(scores, labels)
    return {
        **point,
        "bootstrap": bundle,
        "reliability_bins": detail["reliability_bins"],
        "base_rate": detail["base_rate"],
        "n_rows": len(scores),
        "n_documents": len(set(docs)),
    }


def per_field(
    scores: list[float],
    labels: list[int],
    docs: list[str],
    fields: list[str],
    *,
    resamples: int,
    seed: int,
    min_rows: int = 5,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in sorted(set(fields)):
        idx = [i for i, f in enumerate(fields) if f == name]
        if len(idx) < min_rows:
            continue
        s = [scores[i] for i in idx]
        y = [labels[i] for i in idx]
        d = [docs[i] for i in idx]
        bundle = bootstrap_metric(d, s, y, n_resamples=resamples, seed=seed)
        point = bundle.pop("point")
        out[name] = {
            **point,
            "bootstrap": bundle,
            "n_rows": len(idx),
            "n_documents": len(set(d)),
        }
    return out


def feature_distributions(
    calib: dict, validation: dict, feature_names: tuple[str, ...]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in feature_names:
        c = [r[name] for r in calib["rows"]]
        v = [r[name] for r in validation["rows"]]
        cmean, vmean = statistics.fmean(c), statistics.fmean(v)
        cstd = statistics.pstdev(c) or 1e-9
        vstd = statistics.pstdev(v) or 1e-9
        pooled = ((cstd**2 + vstd**2) / 2) ** 0.5 or 1e-9
        out[name] = {
            "calibration_mean": cmean,
            "calibration_std": cstd,
            "calibration_median": statistics.median(c),
            "validation_mean": vmean,
            "validation_std": vstd,
            "validation_median": statistics.median(v),
            "standardized_mean_difference": (vmean - cmean) / pooled,
        }
    return out


def feature_importance(model, train: dict) -> list[dict[str, Any]]:
    rows = []
    for i, name in enumerate(model.feature_names):
        values = [r[name] for r in train["rows"]]
        std = statistics.pstdev(values) if len(values) > 1 else 0.0
        coef = model.coef[i]
        rows.append(
            {
                "feature": name,
                "coefficient": coef,
                "train_std": std,
                "standardized_coefficient": coef * std,
                "direction": "higher means more likely correct" if coef > 0
                else ("lower means more likely correct" if coef < 0 else "no effect"),
            }
        )
    rows.sort(key=lambda r: abs(r["standardized_coefficient"]), reverse=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--calib-split", default="calibration")
    ap.add_argument("--eval-split", default="validation")
    ap.add_argument("--train-pred", type=Path, required=True)
    ap.add_argument("--calib-pred", type=Path, required=True)
    ap.add_argument("--eval-pred", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42, help="base-model fit seed")
    ap.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    ap.add_argument("--crossfit-seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    ap.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    ap.add_argument("--allow-test-split", action="store_true")
    args = ap.parse_args(argv)

    git = git_info()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for split in (args.train_split, args.calib_split, args.eval_split):
        if split == "test" and not args.allow_test_split:
            print("ERROR: test split is sealed; use validation.", file=sys.stderr)
            return 2

    try:
        id_sets = {
            "train": load_split_ids(args.manifest, args.train_split),
            "calibration": load_split_ids(args.manifest, args.calib_split),
            "validation": load_split_ids(args.manifest, args.eval_split),
        }
        assert_disjoint(id_sets)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    train = load_split(args.train_pred, id_sets["train"])
    calib = load_split(args.calib_pred, id_sets["calibration"])
    validation = load_split(args.eval_pred, id_sets["validation"])
    for name, part in (("train", train), ("calibration", calib), ("validation", validation)):
        if not part["rows"]:
            print(f"ERROR: no scored rows for {name}", file=sys.stderr)
            return 2
        rows_docs = set(part["docs"])
        if not rows_docs <= id_sets[name]:
            print(f"ERROR: {name} rows contain documents outside the split",
                  file=sys.stderr)
            return 2

    print(
        f"rows: train={len(train['rows'])} ({len(set(train['docs']))} docs) "
        f"calib={len(calib['rows'])} ({len(set(calib['docs']))} docs) "
        f"eval={len(validation['rows'])} ({len(set(validation['docs']))} docs)"
    )

    # 1) base model: TRAIN ONLY
    base = train_logistic(
        rows_to_matrix(train["rows"]), train["labels"], list(FEATURE_NAMES),
        l2=args.l2, seed=args.seed,
    )
    base.meta.update(
        {
            "protocol": "crossfit/1.0",
            "fit_split": args.train_split,
            "fit_rows": len(train["rows"]),
            "fit_documents": len(set(train["docs"])),
            "calibration_split_used_for_fit": False,
            "manifest": str(args.manifest),
            "feature_definitions": FEATURE_DEFINITIONS,
        }
    )

    # 2+3) base scores on calibration, then document-level cross-fitting
    calib_logits = [base.raw_logit(r) for r in calib["rows"]]
    oof_scores, crossfit_info = cross_fitted_probabilities(
        base,
        calib["rows"],
        calib["labels"],
        calib["docs"],
        n_folds=args.folds,
        seed=args.crossfit_seed,
    )

    # 4) final deployment calibrator on the FULL calibration split
    deployment_temperature = fit_temperature(calib_logits, calib["labels"])
    deployment = type(base)(**{**base.__dict__, "temperature": deployment_temperature})
    deployment.meta = {
        **base.meta,
        "calibrator": "temperature scaling",
        "calibrator_fit_split": args.calib_split,
        "calibrator_fit_on_crossfit": False,
        "deployment_temperature": deployment_temperature,
        "crossfit": {
            "folds": args.folds,
            "seed": args.crossfit_seed,
            "fold_temperatures": {
                k: v["temperature"] for k, v in crossfit_info["folds"].items()
            },
        },
    }
    in_sample_scores = [deployment.score(r) for r in calib["rows"]]
    validation_scores = [deployment.score(r) for r in validation["rows"]]
    train_scores = [base.score(r) for r in train["rows"]]

    common = {"resamples": args.bootstrap_resamples, "seed": args.bootstrap_seed}
    families = {
        "train_in_sample": metrics_bundle(
            train_scores, train["labels"], train["docs"], **common
        ),
        "calibration_cross_fitted": metrics_bundle(
            oof_scores, calib["labels"], calib["docs"], **common
        ),
        "calibration_in_sample": metrics_bundle(
            in_sample_scores, calib["labels"], calib["docs"], **common
        ),
        "validation": metrics_bundle(
            validation_scores, validation["labels"], validation["docs"], **common
        ),
    }

    def ocr_scores(part: dict) -> list[float]:
        return [r["ocr_conf"] if r["has_conf"] else 0.5 for r in part["rows"]]

    ocr_calib = ocr_scores(calib)
    ocr_validation = ocr_scores(validation)
    baseline = {
        "calibration_cross_fitted_rows": metrics_bundle(
            ocr_calib, calib["labels"], calib["docs"], **common
        ),
        "validation_rows": metrics_bundle(
            ocr_validation, validation["labels"], validation["docs"], **common
        ),
    }

    def paired(model_scores, ocr, labels, docs, point_model, point_ocr):
        return {
            metric: bootstrap_difference(
                docs, model_scores, ocr, labels, fn,
                point_a=point_model[key], point_b=point_ocr[key],
                n_resamples=args.bootstrap_resamples, seed=args.bootstrap_seed,
            )
            for metric, key, fn in (
                ("brier", "brier", brier),
                ("ece10", "ece10", lambda s, y: ece(s, y, bins=10)),
                ("auroc", "auroc", auroc),
                ("average_precision", "average_precision", average_precision),
            )
        }

    comparisons = {
        "calibration_cross_fitted": paired(
            oof_scores, ocr_calib, calib["labels"], calib["docs"],
            families["calibration_cross_fitted"],
            baseline["calibration_cross_fitted_rows"],
        ),
        "validation": paired(
            validation_scores, ocr_validation, validation["labels"], validation["docs"],
            families["validation"], baseline["validation_rows"],
        ),
    }

    result: dict[str, Any] = {
        "protocol": {
            "name": "leakage-free cross-fitted reliability evaluation",
            "base_fit_split": args.train_split,
            "calibrator_fit_split": args.calib_split,
            "calibration_method": "temperature scaling, document-level K-fold cross-fitting",
            "folds": args.folds,
            "crossfit_seed": args.crossfit_seed,
            "base_seed": args.seed,
            "l2": args.l2,
            "eval_split": args.eval_split,
            "deployment_temperature": deployment_temperature,
            "crossfit": crossfit_info,
            "metric_families": {
                "train_in_sample": "base model scored on its own training rows (optimistic)",
                "calibration_in_sample": (
                    "deployment temperature fitted and scored on the same "
                    "calibration rows (optimistic)"
                ),
                "calibration_cross_fitted": (
                    "held-out-fold temperatures only; no document scored by a "
                    "calibrator fitted on its own label (honest)"
                ),
                "validation": (
                    "frozen deployment model, one evaluation on the validation "
                    "split (honest, held out)"
                ),
            },
        },
        "metrics": families,
        "baselines": baseline,
        "comparison_vs_ocr_confidence": comparisons,
        "per_field": {
            "calibration_cross_fitted": per_field(
                oof_scores, calib["labels"], calib["docs"], calib["fields"], **common
            ),
            "validation": per_field(
                validation_scores, validation["labels"], validation["docs"],
                validation["fields"], **common,
            ),
        },
        "feature_distributions_calibration_vs_validation": feature_distributions(
            calib, validation, FEATURE_NAMES
        ),
        "feature_importance": feature_importance(base, train),
        "overfitting": {
            "train_in_sample_auroc": families["train_in_sample"]["auroc"],
            "calibration_cross_fitted_auroc": families["calibration_cross_fitted"]["auroc"],
            "validation_auroc": families["validation"]["auroc"],
            "train_to_calibration_auroc_gap": (
                (families["train_in_sample"]["auroc"] or 0)
                - (families["calibration_cross_fitted"]["auroc"] or 0)
            ),
            "brier_in_sample_vs_crossfit_calibration": (
                families["calibration_in_sample"]["brier"]
                - families["calibration_cross_fitted"]["brier"]
            ),
            "ece_in_sample_vs_crossfit_calibration": (
                families["calibration_in_sample"]["ece10"]
                - families["calibration_cross_fitted"]["ece10"]
            ),
        },
        "sample_sizes": {
            "train_rows": len(train["rows"]),
            "train_documents": len(set(train["docs"])),
            "calibration_rows": len(calib["rows"]),
            "calibration_documents": len(set(calib["docs"])),
            "validation_rows": len(validation["rows"]),
            "validation_documents": len(set(validation["docs"])),
            "calibration_positive_rate": statistics.fmean(calib["labels"]),
            "validation_positive_rate": statistics.fmean(validation["labels"]),
        },
        "metadata": {
            "manifest": {
                "path": str(args.manifest),
                "assignment_hash": manifest.get("assignment_hash"),
                "candidate_ids_hash": manifest.get("candidate_ids_hash"),
                "sha256": sha256_file(args.manifest),
            },
            "predictions": prediction_sha256(
                [args.train_pred, args.calib_pred, args.eval_pred]
            ),
            "feature_names": list(FEATURE_NAMES),
            "bootstrap": {
                "resamples": args.bootstrap_resamples,
                "seed": args.bootstrap_seed,
                "unit": "document",
                "confidence_level": 0.95,
            },
            "seed": args.seed,
            "l2": args.l2,
            "git": git,
            "environment": collect_environment(
                model={
                    "id": "docket-logistic-reliability",
                    "revision": None,
                    "reason": "locally fitted logistic model, no pretrained weights",
                },
                device="cpu",
            ),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "model.json"
    deployment.save(model_path)
    result["model"] = {
        "format": MODEL_FORMAT,
        "feature_names": list(deployment.feature_names),
        "coef": list(deployment.coef),
        "intercept": deployment.intercept,
        "temperature": deployment.temperature,
        "meta": deployment.meta,
        "sha256": sha256_file(model_path),
    }

    with open(args.out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for split, part, scores in (
            ("calibration", calib, oof_scores),
            ("validation", validation, validation_scores),
        ):
            for i, score in enumerate(scores):
                fh.write(json.dumps({
                    "split": split,
                    "document_id": part["docs"][i],
                    "field": part["fields"][i],
                    "score": score,  # full precision: artifacts must reproduce metrics
                    "label_correct": part["labels"][i],
                    "ocr_confidence": (
                        part["rows"][i]["ocr_conf"] if part["rows"][i]["has_conf"] else None
                    ),
                    "status_validated": part["rows"][i]["status_validated"],
                }, sort_keys=True) + "\n")

    (args.out_dir / "fold_assignment.json").write_text(
        json.dumps(crossfit_info, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\nfamily                     brier    ece10   auroc   ap")
    for name, m in families.items():
        auroc_v = m["auroc"] if m["auroc"] is not None else float("nan")
        ap_v = m["average_precision"] if m["average_precision"] is not None else float("nan")
        print(
            f"{name:<26} {m['brier']:.4f}  {m['ece10']:.4f}  "
            f"{auroc_v:.4f}  {ap_v:.4f}"
        )
    print(f"\ndeployment temperature: {deployment_temperature}")
    print(f"outputs: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
