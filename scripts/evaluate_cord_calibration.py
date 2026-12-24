"""Evaluate the frozen CORD reliability estimator on one held-out partition.

The script refuses a partition unless the frozen configuration, model and
code hashes match. ``validation`` may run once after the freeze; ``eval``
requires the frozen validation record, needs ``--confirm-eval-once``, and is
strictly write-once (its output directory must not exist).

It reports, on exactly the same eligible rows:

- raw OCR confidence baseline;
- validation/status-based baseline;
- the existing SROIE reliability model, applied without retraining;
- the new CORD-trained estimator;
- selective automation for every score source through the existing routing
  policy with the independent evidence-grounding gate (``require_evidence``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.estimator import ReliabilityModel  # noqa: E402
from app.calibration.evaluation import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
)
from app.calibration.experiment import (  # noqa: E402
    BASELINE_NAMES,
    EVIDENCE_STATES,
    automation_decisions,
    basic_metrics,
    bootstrap_ratio,
    build_feature_matrix,
    evaluate_score_source,
    paired_difference,
    score_ocr_confidence,
    score_sroie_model,
    score_status_validated,
    summarize_automation,
    summarize_rows,
)
from app.calibration.metrics import coverage_risk  # noqa: E402
from app.calibration.schema import (  # noqa: E402
    FEATURE_ALLOWLIST,
    check_reporting_sufficiency,
)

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

SOURCE_DEFINITIONS = {
    "estimator": "new CORD-trained pooled logistic reliability estimator (frozen)",
    "ocr_confidence": "raw OCR confidence baseline; 0.5 when absent",
    "status_validated": "validation/status baseline: 1 when validated, else 0",
    "sroie_model": "existing SROIE reliability model, applied without retraining",
}
SCORE_SOURCES = ("estimator", *BASELINE_NAMES)
PARTITION_SOURCE_SPLIT = {
    "validation": "validation_remaining",
    "eval": "eval",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def code_fingerprint() -> tuple[dict[str, str], str]:
    files = {}
    for rel in CODE_FILES:
        path = REPO_ROOT / rel
        if not path.exists():
            raise FileNotFoundError(f"frozen code file missing: {rel}")
        files[rel] = sha256_file(path)
    return files, sha256_json(files)


def verify_frozen(frozen_dir: Path) -> tuple[dict[str, Any], ReliabilityModel, dict[str, Any]]:
    config_path = frozen_dir / "config.json"
    model_path = frozen_dir / "model.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    fingerprint = config.pop("config_fingerprint", None)
    if fingerprint is None or sha256_json(config) != fingerprint:
        raise ValueError("frozen config fingerprint mismatch")
    config["config_fingerprint"] = fingerprint
    files, current_code = code_fingerprint()
    if current_code != config["code"]["fingerprint"] or files != config["code"]["files"]:
        raise ValueError(
            "code revision differs from the frozen configuration; the experiment "
            "is frozen and must not change before validation/eval"
        )
    model = ReliabilityModel.load(model_path)
    if list(model.feature_names) != list(FEATURE_ALLOWLIST):
        raise ValueError("frozen model feature list differs from the schema allowlist")
    if model.meta.get("config_fingerprint") != fingerprint:
        raise ValueError("model/config fingerprint mismatch")
    frozen = {
        "config_path": str(config_path).replace("\\", "/"),
        "config_sha256": sha256_file(config_path),
        "config_fingerprint": fingerprint,
        "model_path": str(model_path).replace("\\", "/"),
        "model_sha256": sha256_file(model_path),
        "code_fingerprint": current_code,
        "code_files": files,
    }
    return config, model, frozen


def full_risk_coverage(scores: list[float], labels: list[int]) -> list[dict[str, Any]]:
    curve = coverage_risk(scores, labels)
    step = max(1, len(curve) // 200)
    sampled = curve[::step]
    if sampled[-1] != curve[-1]:
        sampled.append(curve[-1])
    return [
        {
            "coverage": round(point["coverage"], 6),
            "risk": round(point["risk"], 6),
            "accuracy": round(1 - point["risk"], 6),
            "n": point["n"],
        }
        for point in sampled
    ]


def reliability_bins_with_gap(bins: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for entry in bins:
        item = dict(entry)
        if entry["n"] and entry["mean_score"] is not None and entry["mean_label"] is not None:
            item["gap"] = round(entry["mean_label"] - entry["mean_score"], 6)
        else:
            item["gap"] = None
        out.append(item)
    return out


def automation_bootstrap(
    rows: list[dict[str, Any]],
    decisions: dict[str, Any],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    field_decisions = decisions["field_decisions"]
    document_decisions = decisions["document_decisions"]
    eligible = [row for row in rows if row["estimator_eligible"]]
    accepted_flags = []
    correct_flags = []
    wrong_flags = []
    for row in eligible:
        key = (row["document_id"], row["extraction_run_id"], row["field"])
        accepted = field_decisions.get(key) == "approve"
        accepted_flags.append(1.0 if accepted else 0.0)
        correct_flags.append(1.0 if accepted and row["label_value_correct"] == 1 else 0.0)
        wrong_flags.append(1.0 if accepted and row["label_value_correct"] == 0 else 0.0)
    eligible_docs = [row["document_id"] for row in eligible]
    ones = [1.0] * len(eligible)
    correct_eligible = [1.0 if row["label_value_correct"] == 1 else 0.0 for row in eligible]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["document_id"], row["extraction_run_id"])].append(row)
    doc_keys = sorted(document_decisions)
    auto_flags = [
        1.0 if document_decisions[key] == "auto_approve" else 0.0 for key in doc_keys
    ]
    bad = {"incorrect", "missed", "false_positive"}
    auto_error_flags = [
        1.0
        if document_decisions[key] == "auto_approve"
        and ({str(r.get("outcome")) for r in grouped[key]} & bad)
        else 0.0
        for key in doc_keys
    ]
    doc_ids = [key[0] for key in doc_keys]
    doc_ones = [1.0] * len(doc_keys)
    return {
        "accepted_field_error_rate": bootstrap_ratio(
            eligible_docs,
            wrong_flags,
            accepted_flags,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "accepted_field_precision": bootstrap_ratio(
            eligible_docs,
            correct_flags,
            accepted_flags,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "field_coverage_of_eligible": bootstrap_ratio(
            eligible_docs,
            accepted_flags,
            ones,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "field_recall_of_correct": bootstrap_ratio(
            eligible_docs,
            correct_flags,
            correct_eligible,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "document_auto_approval_rate": bootstrap_ratio(
            doc_ids,
            auto_flags,
            doc_ones,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "auto_approved_document_error_rate": bootstrap_ratio(
            doc_ids,
            auto_error_flags,
            auto_flags,
            n_resamples=n_resamples,
            seed=seed,
        ),
    }


def subgroup_report(
    eligible: list[dict[str, Any]],
    all_scores: dict[str, list[float]],
    row_indices: list[int],
) -> dict[str, Any]:
    labels = [int(eligible[i]["label_value_correct"]) for i in row_indices]
    docs = [str(eligible[i]["document_id"]) for i in row_indices]
    positives = sum(labels)
    negatives = len(labels) - positives
    sufficiency = check_reporting_sufficiency(
        eligible_rows=len(labels),
        documents=len(set(docs)),
        positive_labels=positives,
        negative_labels=negatives,
        scope="subgroup",
    )
    sources = {}
    for source in SCORE_SOURCES:
        scores = [all_scores[source][i] for i in row_indices]
        point = basic_metrics(scores, labels) if labels else {"n": 0, "reason": "no rows"}
        sources[source] = {
            "brier": point.get("brier"),
            "ece10": point.get("ece10"),
            "populated_bins": point.get("populated_bins"),
            "auroc": point.get("auroc"),
            "average_precision": point.get("average_precision"),
        }
    return {
        "rows": len(row_indices),
        "documents": len(set(docs)),
        "positive_labels": positives,
        "negative_labels": negatives,
        "reporting_sufficiency": sufficiency,
        "sources": sources,
    }


def make_plots(
    out_dir: Path,
    partition: str,
    eligible: list[dict[str, Any]],
    eligible_scores: dict[str, list[float]],
    labels: list[int],
    metrics: dict[str, Any],
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # Reliability diagram: estimator with populated bins and the diagonal.
    bins = metrics["score_sources"]["estimator"]["metrics"]["point"]["reliability_bins"]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect")
    populated = [b for b in bins if b["n"] > 0]
    if populated:
        xs = [b["mean_score"] for b in populated]
        ys = [b["mean_label"] for b in populated]
        sizes = [max(30.0, 14.0 * (b["n"] ** 0.5)) for b in populated]
        ax.plot(xs, ys, marker="o", linewidth=1.5, color="#1f77b4", label="estimator")
        ax.scatter(xs, ys, s=sizes, color="#1f77b4", alpha=0.35)
        for b in populated:
            ax.annotate(
                f"n={b['n']}",
                (b["mean_score"], b["mean_label"]),
                textcoords="offset points",
                xytext=(4, 6),
                fontsize=7,
                color="#333333",
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted probability (10 equal-width bins)")
    ax.set_ylabel("observed positive rate")
    ece_value = metrics["score_sources"]["estimator"]["metrics"]["point"]["ece10"]
    ax.set_title(f"Reliability diagram - {partition} (estimator ECE10={ece_value:.3f})")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path = plot_dir / f"reliability_diagram_{partition}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths["reliability_diagram"] = str(path).replace("\\", "/")

    # Risk-coverage curves based on estimator and baseline scores.
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for source in SCORE_SOURCES:
        curve = full_risk_coverage(eligible_scores[source], labels)
        ax.plot(
            [c["coverage"] for c in curve],
            [c["accuracy"] for c in curve],
            label=source,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("coverage (fraction of eligible field rows accepted by score order)")
    ax.set_ylabel("accuracy among accepted rows")
    ax.set_title(f"Risk-coverage curves - {partition}")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    path = plot_dir / f"risk_coverage_{partition}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths["risk_coverage"] = str(path).replace("\\", "/")
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partition", required=True, choices=["validation", "eval"])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--frozen-dir", type=Path, default=Path("reports/sprint8/frozen"))
    ap.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("reports/sprint5_cord/cord_split_manifest.json"),
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--validation-freeze", type=Path, default=None)
    ap.add_argument("--confirm-eval-once", action="store_true")
    ap.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    ap.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = ap.parse_args(argv)

    if args.partition == "eval" and not args.confirm_eval_once:
        print(
            "ERROR: eval is write-once after freeze; pass --confirm-eval-once",
            file=sys.stderr,
        )
        return 2
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        print(
            f"ERROR: {args.out_dir} already exists; a held-out evaluation is write-once",
            file=sys.stderr,
        )
        return 2

    try:
        config, model, frozen = verify_frozen(args.frozen_dir)
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if args.partition == "eval":
        if args.validation_freeze is None or not args.validation_freeze.exists():
            print("ERROR: eval requires the frozen validation record", file=sys.stderr)
            return 2
        validation_freeze = json.loads(
            args.validation_freeze.read_text(encoding="utf-8")
        )
        if validation_freeze.get("config_fingerprint") != frozen["config_fingerprint"]:
            print("ERROR: validation record used a different frozen config", file=sys.stderr)
            return 2
        if validation_freeze.get("code_fingerprint") != frozen["code_fingerprint"]:
            print("ERROR: validation record used a different code revision", file=sys.stderr)
            return 2

    rows = load_rows(args.dataset)
    if not rows:
        print("ERROR: empty dataset", file=sys.stderr)
        return 2
    source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    expected_docs = set(source_manifest["splits"][PARTITION_SOURCE_SPLIT[args.partition]])
    row_docs = {row["document_id"] for row in rows}
    if row_docs != expected_docs:
        print(
            f"ERROR: dataset documents do not match {PARTITION_SOURCE_SPLIT[args.partition]}",
            file=sys.stderr,
        )
        return 2
    if {row["split"] for row in rows} != {args.partition}:
        print("ERROR: dataset rows carry an unexpected split value", file=sys.stderr)
        return 2
    backends = sorted({str(row["backend"]) for row in rows})
    if backends != config["data"].get("backends"):
        print(
            f"ERROR: dataset backends {backends} differ from frozen "
            f"{config['data'].get('backends')}",
            file=sys.stderr,
        )
        return 2
    if any(r["estimator_eligible"] != (r["label_value_correct"] is not None) for r in rows):
        print("ERROR: eligibility flag disagrees with label_value_correct", file=sys.stderr)
        return 2

    sroie_path = REPO_ROOT / config["baselines"]["sroie_model"]["path"]
    if sha256_file(sroie_path) != config["baselines"]["sroie_model"]["sha256"]:
        print("ERROR: SROIE baseline model hash changed", file=sys.stderr)
        return 2
    sroie_model = ReliabilityModel.load(sroie_path)

    # Score every row (automation needs every field), measuring latency.
    t0 = time.perf_counter()
    matrix, feature_names = build_feature_matrix(rows)
    feature_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
    t1 = time.perf_counter()
    estimator_scores = []
    scoring_ms: list[float] = []
    for values in matrix:
        start = time.perf_counter()
        estimator_scores.append(
            model.score(
                {name: value for name, value in zip(feature_names, values, strict=True)}
            )
        )
        scoring_ms.append((time.perf_counter() - start) * 1000.0)
    t2 = time.perf_counter()
    all_scores: dict[str, list[float]] = {
        "estimator": estimator_scores,
        "ocr_confidence": score_ocr_confidence(rows),
        "status_validated": score_status_validated(rows),
        "sroie_model": score_sroie_model(rows, sroie_model),
    }
    score_keys = set(all_scores)
    if score_keys != set(SCORE_SOURCES):
        print(f"ERROR: unexpected score sources: {sorted(score_keys)}", file=sys.stderr)
        return 2

    eligible_indices = [i for i, row in enumerate(rows) if row["estimator_eligible"]]
    eligible = [rows[i] for i in eligible_indices]
    labels = [int(row["label_value_correct"]) for row in eligible]
    eligible_docs = [str(row["document_id"]) for row in eligible]
    eligible_scores = {
        source: [scores[i] for i in eligible_indices]
        for source, scores in all_scores.items()
    }

    counts = summarize_rows(rows)
    counts["partition_documents"] = len(row_docs)
    counts["matched_manifest_documents"] = len(expected_docs)
    positives = sum(labels)
    negatives = len(labels) - positives
    counts["reporting_sufficiency_overall"] = check_reporting_sufficiency(
        eligible_rows=len(labels),
        documents=len(set(eligible_docs)),
        positive_labels=positives,
        negative_labels=negatives,
        scope="overall",
    )

    # Score-source metrics with document-level bootstrap CIs.
    score_sources: dict[str, Any] = {}
    for source in SCORE_SOURCES:
        threshold = config["threshold_selection"]["sources"][source][
            "selected_threshold"
        ]
        metrics = evaluate_score_source(
            eligible_docs,
            eligible_scores[source],
            labels,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        metrics["point"]["reliability_bins"] = reliability_bins_with_gap(
            metrics["point"]["reliability_bins"]
        )
        metrics["full_risk_coverage"] = full_risk_coverage(
            eligible_scores[source], labels
        )
        decisions = automation_decisions(rows, all_scores[source], threshold)
        automation = summarize_automation(rows, decisions)
        automation["threshold"] = threshold
        automation["bootstrap"] = automation_bootstrap(
            rows,
            decisions,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        score_sources[source] = {
            "definition": SOURCE_DEFINITIONS[source],
            "metrics": metrics,
            "automation": automation,
        }

    estimator_point = score_sources["estimator"]["metrics"]["point"]
    paired = {
        name: paired_difference(
            eligible_docs,
            eligible_scores["estimator"],
            eligible_scores[name],
            labels,
            point_a=estimator_point,
            point_b=score_sources[name]["metrics"]["point"],
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        for name in BASELINE_NAMES
    }

    # Subgroups: backend and evidence state.
    by_backend: dict[str, Any] = {}
    for backend in backends:
        indices = [i for i, row in enumerate(eligible) if row["backend"] == backend]
        by_backend[backend] = subgroup_report(eligible, eligible_scores, indices)
        by_backend[backend]["rows_total"] = sum(1 for row in rows if row["backend"] == backend)
    by_evidence: dict[str, Any] = {}
    for state in EVIDENCE_STATES:
        indices = [
            i for i, row in enumerate(eligible) if _evidence_state(row) == state
        ]
        by_evidence[state] = subgroup_report(eligible, eligible_scores, indices)
    by_field: dict[str, Any] = {}
    for field_name in sorted({row["field"] for row in eligible}):
        indices = [i for i, row in enumerate(eligible) if row["field"] == field_name]
        by_field[field_name] = subgroup_report(eligible, eligible_scores, indices)

    dataset_summary_path = args.dataset.with_suffix(".summary.json")
    run_latency = {}
    if dataset_summary_path.exists():
        dataset_summary = json.loads(dataset_summary_path.read_text(encoding="utf-8"))
        for backend, info in (dataset_summary.get("runs") or {}).items():
            run_latency[backend] = {
                "total_latency_ms": info.get("total_latency_ms"),
                "wall_time_s": info.get("wall_time_s"),
                "device": info.get("device"),
            }
    latency = {
        "estimator_feature_build_ms_per_row": round(feature_ms, 6),
        "estimator_scoring_ms_per_field": {
            "mean": round(statistics.fmean(scoring_ms), 6) if scoring_ms else None,
            "p50": round(statistics.median(scoring_ms), 6) if scoring_ms else None,
            "p95": (
                round(
                    sorted(scoring_ms)[
                        max(0, int(round(0.95 * (len(scoring_ms) - 1))))
                    ],
                    6,
                )
                if scoring_ms
                else None
            ),
        },
        "estimator_scoring_ms_per_document_run": (
            round(statistics.fmean(scoring_ms) * 12, 6) if scoring_ms else None
        ),
        "estimator_total_scoring_seconds": round(t2 - t1, 4),
        "extraction_runs": run_latency,
    }

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "schema": "docket.cord_calibration_eval/1.0",
        "partition": args.partition,
        "frozen": frozen,
        "dataset": {
            "path": str(args.dataset).replace("\\", "/"),
            "sha256": sha256_file(args.dataset),
        },
        "manifest": {
            "source_split": PARTITION_SOURCE_SPLIT[args.partition],
            "expected_documents": len(expected_docs),
            "dataset_documents": len(row_docs),
            "matched": row_docs == expected_docs,
        },
        "counts": counts,
        "score_sources": score_sources,
        "paired_comparisons_vs_estimator": paired,
        "subgroups": {
            "by_backend": by_backend,
            "by_evidence_state": by_evidence,
            "by_field": by_field,
        },
        "latency": latency,
        "notes": [
            "Discrimination (AUROC, average precision) and calibration (Brier, "
            "ECE10) are distinct; low ECE does not prove calibrated probabilities.",
            "Every score source is evaluated on the same eligible rows and "
            "document partitions.",
            "Selective automation enforces the independent evidence-grounding "
            "routing gate (require_evidence=True).",
            "Bootstrap resamples whole documents with a fixed seed; backends of "
            "one document stay together.",
            "The official CORD test split was never downloaded or accessed.",
        ],
    }
    plot_paths = make_plots(
        out_dir, args.partition, eligible, eligible_scores, labels, metrics_payload
    )
    metrics_payload["plots"] = plot_paths
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Machine-readable per-row predictions (no ground-truth or evidence text).
    prediction_rows = []
    decision_maps = {}
    for source in SCORE_SOURCES:
        threshold = config["threshold_selection"]["sources"][source][
            "selected_threshold"
        ]
        decision_maps[source] = (
            automation_decisions(rows, all_scores[source], threshold),
            threshold,
        )
    for index in eligible_indices:
        row = rows[index]
        key = (row["document_id"], row["extraction_run_id"], row["field"])
        record = {
            "document_id": row["document_id"],
            "extraction_run_id": row["extraction_run_id"],
            "backend": row["backend"],
            "field": row["field"],
            "split": row["split"],
            "status": row["status"],
            "evidence_found": row["evidence_found"],
            "source_type": row["source_type"],
            "preprocess_applied": row["preprocess_applied"],
            "ocr_conf": row["ocr_conf"],
            "outcome": row["outcome"],
            "label_value_correct": row["label_value_correct"],
            "label_automation_safe": row["label_automation_safe"],
        }
        for source in SCORE_SOURCES:
            decisions, threshold = decision_maps[source]
            record[f"score_{source}"] = round(float(all_scores[source][index]), 6)
            record[f"accepted_{source}"] = (
                decisions["field_decisions"].get(key) == "approve"
            )
            record[f"document_auto_approve_{source}"] = (
                decisions["document_decisions"].get(
                    (row["document_id"], row["extraction_run_id"])
                )
                == "auto_approve"
            )
            record[f"threshold_{source}"] = threshold
        prediction_rows.append(record)
    predictions_path = out_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in prediction_rows:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    # Print a compact summary.
    print(
        f"partition={args.partition} docs={len(row_docs)} rows={counts['rows']} "
        f"eligible={counts['eligible_rows']}"
    )
    for source in SCORE_SOURCES:
        point = score_sources[source]["metrics"]["point"]
        auto = score_sources[source]["automation"]
        print(
            f"  {source}: brier={point.get('brier')} ece10={point.get('ece10')} "
            f"auroc={point.get('auroc')} ap={point.get('average_precision')} "
            f"| thr={auto['threshold']} accepted={auto['accepted_fields']} "
            f"err={auto['accepted_field_error_rate']} "
            f"doc_auto={auto['auto_approved_documents']} "
            f"doc_err={auto['auto_approved_document_error_rate']}"
        )
    print(f"metrics: {metrics_path}")
    print(f"predictions: {predictions_path}")
    print(f"plots: {plot_paths}")

    if args.partition == "validation":
        freeze_record = {
            "record_version": "docket-cord-calibration-validation-freeze/1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "partition": "validation",
            "config_fingerprint": frozen["config_fingerprint"],
            "code_fingerprint": frozen["code_fingerprint"],
            "model_sha256": frozen["model_sha256"],
            "dataset_sha256": sha256_file(args.dataset),
            "thresholds": {
                source: config["threshold_selection"]["sources"][source][
                    "selected_threshold"
                ]
                for source in SCORE_SOURCES
            },
            "validation_metrics_sha256": sha256_file(metrics_path),
            "validation_predictions_sha256": sha256_file(predictions_path),
            "decision": "validation decisions frozen; eval may run once",
        }
        freeze_path = out_dir / "validation_freeze.json"
        freeze_path.write_text(
            json.dumps(freeze_record, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        print(f"validation freeze: {freeze_path}")
    else:
        eval_record = {
            "record_version": "docket-cord-calibration-eval-once/1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "partition": "eval",
            "config_fingerprint": frozen["config_fingerprint"],
            "code_fingerprint": frozen["code_fingerprint"],
            "dataset_sha256": sha256_file(args.dataset),
            "validation_freeze": str(args.validation_freeze).replace("\\", "/"),
            "validation_freeze_sha256": sha256_file(args.validation_freeze),
            "eval_metrics_sha256": sha256_file(metrics_path),
            "eval_predictions_sha256": sha256_file(predictions_path),
        }
        (out_dir / "eval_once.json").write_text(
            json.dumps(eval_record, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
    return 0


def _evidence_state(row: dict[str, Any]) -> str:
    if row["evidence_found"] is True:
        return "evidence_grounded"
    if row["evidence_found"] is False:
        return "evidence_unsupported"
    return "evidence_unchecked"


if __name__ == "__main__":
    raise SystemExit(main())
