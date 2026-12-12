"""Train the field-reliability estimator and evaluate it honestly.

Split roles are enforced by document-id sets from the split manifest (not by
which file you point at):

    --train-pred  rows the logistic model is fit on        (train split)
    --calib-pred  rows used to fit temperature scaling     (calibration split)
    --eval-pred   rows used for reported metrics           (validation split)

``--calibration-only`` fits the logistic model AND the temperature on the
calibration split only. No validation or test label is used for fitting,
feature selection, calibration, or thresholds.

The eval split may not be 'test' without --allow-test-split (same friction
as run_evaluation.py). All split id sets must be disjoint or the script
refuses to run.

Outputs (into --out-dir): model.json (JSON coefficients, no pickle),
metrics.json (point metrics, document-level bootstrap intervals, reliability
bins, risk-coverage grid, per-field metrics, and provenance), plus optional
PNGs when matplotlib is installed.

Usage:
    python scripts/train_estimator.py \\
        --manifest experiments/splits/sroie_v1.manifest.json \\
        --calib-split calibration --eval-split validation \\
        --calib-pred experiments/runs/sroie_cal_rule_based_tess540/predictions.jsonl \\
        --eval-pred experiments/runs/sroie_val_rule_based_tess540/predictions.jsonl \\
        --calibration-only --out-dir reports/reliability_calibration_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.estimator import (  # noqa: E402
    MODEL_FORMAT,
    fit_temperature,
    train_logistic,
)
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
from app.calibration.metrics import (  # noqa: E402
    brier,
    coverage_risk,
    ece,
    risk_at_coverage,
)
from app.evaluation.artifacts import collect_environment, git_info  # noqa: E402
from app.evaluation.statistics import auroc  # noqa: E402

COVERAGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def collect(
    pred_paths: list[Path] | Path, ids: set[str]
) -> tuple[list[dict[str, float]], list[int], list[str], list[str]]:
    if isinstance(pred_paths, Path):
        pred_paths = [pred_paths]
    rows, labels, fields, docs = [], [], [], []
    for row, label, doc, field in iter_rows(pred_paths, allowed_ids=ids):
        rows.append(row)
        labels.append(label)
        fields.append(field)
        docs.append(doc)
    return rows, labels, fields, docs


def manifest_hashes(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "assignment_hash": data.get("assignment_hash"),
        "candidate_ids_hash": data.get("candidate_ids_hash"),
        "seed": data.get("seed"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--calib-split", default="calibration")
    ap.add_argument("--eval-split", default="validation")
    ap.add_argument("--train-pred", type=Path, action="append", default=[])
    ap.add_argument("--calib-pred", type=Path, default=None)
    ap.add_argument("--eval-pred", type=Path, action="append", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None,
                    help="frozen model to load (required with --eval-only)")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42, help="training random seed")
    ap.add_argument(
        "--calibration-only", action="store_true",
        help="fit the model and temperature on the calibration split only",
    )
    ap.add_argument(
        "--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="document-level bootstrap resamples for confidence intervals",
    )
    ap.add_argument(
        "--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED,
        help="seed for the deterministic bootstrap",
    )
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training; evaluate the given --model as-is "
                         "(final reporting on a sealed split)")
    ap.add_argument("--allow-test-split", action="store_true")
    args = ap.parse_args(argv)
    # Capture git state BEFORE writing any output: outputs live in tracked
    # directories, so a post-write check would always report the tree dirty.
    git = git_info()

    for role in ("train", "calib", "eval"):
        split = getattr(args, f"{role}_split")
        if split == "test" and not args.allow_test_split:
            print(
                f"ERROR: {role} split is 'test' — sealed. Use validation for "
                "development; --allow-test-split only for final reporting.",
                file=sys.stderr,
            )
            return 2

    try:
        # Only load the splits this mode uses: calibration-only fitting never
        # reads the train split, and eval-only never fits anything.
        id_sets = {
            args.calib_split: load_split_ids(args.manifest, args.calib_split),
            args.eval_split: load_split_ids(args.manifest, args.eval_split),
        }
        if not args.calibration_only and not args.eval_only:
            id_sets[args.train_split] = load_split_ids(args.manifest, args.train_split)
        assert_disjoint(id_sets)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    fit_split = args.calib_split if args.calibration_only else args.train_split
    pred_paths: list[Path] = list(args.eval_pred)
    if args.calib_pred is not None:
        pred_paths.append(args.calib_pred)
    if not args.eval_only:
        pred_paths.extend(args.train_pred)

    if args.eval_only:
        from app.calibration.estimator import ReliabilityModel as _RM

        if args.model is None:
            print("ERROR: --eval-only requires --model", file=sys.stderr)
            return 2
        model = _RM.load(args.model)
        eval_rows, eval_y, eval_fields, eval_docs = collect(
            args.eval_pred, id_sets[args.eval_split]
        )
        if not eval_rows:
            print("ERROR: no eval rows", file=sys.stderr)
            return 2
        print(f"eval-only mode: frozen model {args.model} "
              f"(T={model.temperature}); eval rows={len(eval_rows)} "
              f"positive rate={sum(eval_y)/len(eval_y):.3f}")
    else:
        if args.calib_pred is None:
            print("ERROR: training mode requires --calib-pred", file=sys.stderr)
            return 2
        if not args.calibration_only and not args.train_pred:
            print(
                "ERROR: training mode requires --train-pred "
                "(or use --calibration-only)",
                file=sys.stderr,
            )
            return 2
        if args.calibration_only:
            fit_rows, fit_y, _, fit_docs = collect(
                args.calib_pred, id_sets[args.calib_split]
            )
        else:
            fit_rows, fit_y, _, fit_docs = collect(
                args.train_pred, id_sets[args.train_split]
            )
        calib_rows, calib_y, _, _ = collect(args.calib_pred, id_sets[args.calib_split])
        eval_rows, eval_y, eval_fields, eval_docs = collect(
            args.eval_pred, id_sets[args.eval_split]
        )
        if not fit_rows or not calib_rows or not eval_rows:
            print(
                f"ERROR: empty row sets (fit={len(fit_rows)} "
                f"calib={len(calib_rows)} eval={len(eval_rows)}); run "
                "run_evaluation.py on those splits first",
                file=sys.stderr,
            )
            return 2

        print(
            f"rows: fit={len(fit_rows)} ({fit_split}) "
            f"calib={len(calib_rows)} eval={len(eval_rows)}"
        )
        for name, y in (("fit", fit_y), ("calib", calib_y), ("eval", eval_y)):
            print(f"  {name} positive rate: {sum(y)/len(y):.3f}")

        model = train_logistic(
            rows_to_matrix(fit_rows),
            fit_y,
            list(FEATURE_NAMES),
            l2=args.l2,
            seed=args.seed,
        )
        model.meta.update(
            {
                "train_split": args.train_split,
                "calib_split": args.calib_split,
                "eval_split": args.eval_split,
                "fit_split": fit_split,
                "fit_on_calibration_only": bool(args.calibration_only),
                "manifest": str(args.manifest),
                "n_fit": len(fit_rows),
                "n_fit_documents": len(set(fit_docs)),
                "n_calib": len(calib_rows),
                "n_eval": len(eval_rows),
                "feature_definitions": FEATURE_DEFINITIONS,
            }
        )

        # temperature on the calibration split only
        model.temperature = fit_temperature(model, calib_rows, calib_y)
        print(f"temperature: {model.temperature} (fit on {args.calib_split} split)")

    def _flatten(scores_: list[float]) -> dict[str, Any]:
        """Point metrics at the top level, bootstrap intervals under it."""
        bundle = bootstrap_metric(
            eval_docs,
            scores_,
            eval_y,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        point = bundle.pop("point")
        return {**point, "bootstrap": bundle}

    scores = [model.score(r) for r in eval_rows]
    result: dict[str, Any] = _flatten(scores)

    # baselines on the same eval rows
    ocr_scores = [r["ocr_conf"] if r["has_conf"] else 0.5 for r in eval_rows]
    fixed_scores = [r["status_validated"] for r in eval_rows]
    result["baselines"] = {
        "ocr_confidence": _flatten(ocr_scores),
        "fixed_rule_validated": _flatten(fixed_scores),
    }

    # Paired document-level comparison with raw OCR confidence: same rows,
    # same resamples, difference = model minus baseline.
    ocr = result["baselines"]["ocr_confidence"]
    result["comparison_vs_ocr_confidence"] = {
        "brier": bootstrap_difference(
            eval_docs, scores, ocr_scores, eval_y, brier,
            point_a=result["brier"], point_b=ocr["brier"],
            n_resamples=args.bootstrap_resamples, seed=args.bootstrap_seed,
        ),
        "ece10": bootstrap_difference(
            eval_docs, scores, ocr_scores, eval_y, lambda s, y: ece(s, y, bins=10),
            point_a=result["ece10"], point_b=ocr["ece10"],
            n_resamples=args.bootstrap_resamples, seed=args.bootstrap_seed,
        ),
        "auroc": bootstrap_difference(
            eval_docs, scores, ocr_scores, eval_y, auroc,
            point_a=result["auroc"], point_b=ocr["auroc"],
            n_resamples=args.bootstrap_resamples, seed=args.bootstrap_seed,
        ),
        "average_precision": bootstrap_difference(
            eval_docs, scores, ocr_scores, eval_y, average_precision,
            point_a=result["average_precision"], point_b=ocr["average_precision"],
            n_resamples=args.bootstrap_resamples, seed=args.bootstrap_seed,
        ),
    }

    # per-field breakdown; intervals resample documents
    by_field: dict[str, Any] = {}
    for fname in sorted(set(eval_fields)):
        idx = [i for i, f in enumerate(eval_fields) if f == fname]
        if len(idx) < 5:
            continue
        fs = [scores[i] for i in idx]
        fy = [eval_y[i] for i in idx]
        fdocs = [eval_docs[i] for i in idx]
        bundle = bootstrap_metric(
            fdocs,
            fs,
            fy,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        point = bundle.pop("point")
        by_field[fname] = {**point, "bootstrap": bundle}
        by_field[fname]["risk_at_cov80"] = risk_at_coverage(fs, fy, 0.8)
    result["per_field"] = by_field

    at_coverage: dict[str, Any] = {}
    for c in COVERAGES:
        at_coverage[str(c)] = risk_at_coverage(scores, eval_y, c)
    result["at_coverage"] = at_coverage

    # honest verdict, with a documented rule rather than vibes
    ece10 = result["ece10"]
    verdict = (
        "reasonably calibrated (ECE10 < 0.05 on eval split)"
        if ece10 is not None and ece10 < 0.05
        else "NOT well calibrated — treat outputs as a risk score, not a probability"
    )
    result["verdict"] = verdict
    print(
        f"eval brier={result['brier']:.4f} "
        f"ece10={result['ece10']:.4f} "
        f"auroc={result['auroc']}"
    )
    print(f"verdict: {verdict}")
    for c in COVERAGES:
        pt = at_coverage[str(c)]
        if pt:
            print(
                f"  coverage {c:.0%}: risk={pt['risk']:.3f} "
                f"precision={pt['precision']:.3f} n={pt['n']}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "model.json"
    if not args.eval_only:
        model.save(model_path)

    result["model"] = {
        "format": MODEL_FORMAT,
        "feature_names": list(model.feature_names),
        "coef": list(model.coef),
        "intercept": model.intercept,
        "temperature": model.temperature,
        "meta": model.meta,
        "sha256": (
            hashlib.sha256(model_path.read_bytes()).hexdigest()
            if model_path.exists()
            else None
        ),
    }
    result["metadata"] = {
        "manifest": manifest_hashes(args.manifest),
        "splits": {
            "fit": fit_split,
            "calibration": args.calib_split,
            "eval": args.eval_split,
        },
        "predictions": prediction_sha256(pred_paths),
        "feature_names": list(FEATURE_NAMES),
        "feature_definitions": FEATURE_DEFINITIONS,
        "seed": args.seed,
        "l2": args.l2,
        "bootstrap": {
            "resamples": args.bootstrap_resamples,
            "seed": args.bootstrap_seed,
            "unit": "document",
            "confidence_level": 0.95,
        },
        "eval_mode": "eval_only" if args.eval_only else "train",
        "git": git,
        "environment": collect_environment(
            model={
                "id": "docket-logistic-reliability",
                "revision": None,
                "reason": "locally fitted logistic model, no pretrained weights",
            },
            device="cpu",
        ),
    }
    result["reliability_bins"] = evaluate_scores(scores, eval_y)["reliability_bins"]
    result["risk_coverage_curve"] = coverage_risk(scores, eval_y)

    # Per-row predictions for audit: one line per scored field value.
    with open(
        args.out_dir / "reliability_predictions.jsonl", "w", encoding="utf-8"
    ) as fh:
        for i, row in enumerate(eval_rows):
            fh.write(
                json.dumps(
                    {
                        "document_id": eval_docs[i],
                        "field": eval_fields[i],
                        "score": round(scores[i], 6),
                        "label_correct": eval_y[i],
                        "ocr_confidence": row["ocr_conf"] if row["has_conf"] else None,
                        "status_validated": row["status_validated"],
                        "field_ambiguous": row["field_ambiguous"],
                        "doc_issue_count": row["doc_issue_count"],
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    (args.out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if not args.no_plots:
        try:
            make_plots(scores, eval_y, result, args.out_dir)
        except ImportError:
            print("matplotlib not installed — skipping plots")

    print(f"outputs: {args.out_dir}")
    return 0


def make_plots(
    scores: list[float], y: list[int], result: dict[str, Any], out_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for b in result["reliability_bins"]:
        if b["n"]:
            ax.scatter(b["mean_score"], b["mean_label"], s=10 + b["n"] / 2, alpha=0.7)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("predicted score")
    ax.set_ylabel("observed correctness")
    ax.set_title(f"Reliability (ECE10={result['ece10']:.3f})")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=150)
    plt.close(fig)

    curve = result["risk_coverage_curve"]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([p["coverage"] for p in curve], [p["risk"] for p in curve], lw=1.5)
    base = result["base_rate"]
    if base is not None:
        ax.axhline(1 - base, color="grey", ls="--", lw=1, label="accept-everything risk")
    ax.set_xlabel("coverage (fraction auto-accepted)")
    ax.set_ylabel("risk (error rate among accepted)")
    ax.set_title("Selective risk vs coverage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "coverage_risk.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
