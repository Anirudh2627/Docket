"""Export machine-readable train/calibration predictions from the frozen model.

Train rows use the in-sample deployment score (optimistic; for audit only).
Calibration rows use the document-level cross-fitted score with the same folds
and seed recorded in the frozen config. No held-out data is read.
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

from app.calibration.crossfit import cross_fitted_probabilities  # noqa: E402
from app.calibration.estimator import ReliabilityModel  # noqa: E402
from app.calibration.evaluation import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
)
from app.calibration.experiment import (  # noqa: E402
    BASELINE_NAMES,
    automation_decisions,
    build_feature_matrix,
    evaluate_score_source,
    score_ocr_confidence,
    score_sroie_model,
    score_status_validated,
)
from app.calibration.schema import FEATURE_ALLOWLIST  # noqa: E402

SCORE_SOURCES = ("estimator", *BASELINE_NAMES)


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/sprint8/datasets/cord_train_remaining_rows.jsonl"),
    )
    ap.add_argument("--frozen-dir", type=Path, default=Path("reports/sprint8/frozen"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/sprint8/fit"))
    args = ap.parse_args(argv)

    config = json.loads((args.frozen_dir / "config.json").read_text(encoding="utf-8"))
    fingerprint = config.pop("config_fingerprint", None)
    if fingerprint is None or sha256_json(config) != fingerprint:
        print("ERROR: frozen config fingerprint mismatch", file=sys.stderr)
        return 2
    config["config_fingerprint"] = fingerprint
    for rel, digest in config["code"]["files"].items():
        if sha256_file(REPO_ROOT / rel) != digest:
            print(f"ERROR: code file changed since freeze: {rel}", file=sys.stderr)
            return 2
    model = ReliabilityModel.load(args.frozen_dir / "model.json")
    if list(model.feature_names) != list(FEATURE_ALLOWLIST):
        print("ERROR: model feature list mismatch", file=sys.stderr)
        return 2
    sroie_path = REPO_ROOT / config["baselines"]["sroie_model"]["path"]
    if sha256_file(sroie_path) != config["baselines"]["sroie_model"]["sha256"]:
        print("ERROR: SROIE baseline hash mismatch", file=sys.stderr)
        return 2
    sroie_model = ReliabilityModel.load(sroie_path)

    rows = load_rows(args.dataset)
    matrix, feature_names = build_feature_matrix(rows)
    estimator_scores = [
        model.score(
            {name: value for name, value in zip(feature_names, values, strict=True)}
        )
        for values in matrix
    ]
    scores = {
        "estimator": estimator_scores,
        "ocr_confidence": score_ocr_confidence(rows),
        "status_validated": score_status_validated(rows),
        "sroie_model": score_sroie_model(rows, sroie_model),
    }
    calib_indices = [
        i
        for i, row in enumerate(rows)
        if row["split"] == "calibration" and row["estimator_eligible"]
    ]
    calib_feature_rows = [
        {
            name: value
            for name, value in zip(feature_names, matrix[i], strict=True)
        }
        for i in calib_indices
    ]
    calib_labels = [int(rows[i]["label_value_correct"]) for i in calib_indices]
    calib_docs = [str(rows[i]["document_id"]) for i in calib_indices]
    oof, crossfit_info = cross_fitted_probabilities(
        model,
        calib_feature_rows,
        calib_labels,
        calib_docs,
        n_folds=config["estimator"]["crossfit"]["n_folds"],
        seed=config["estimator"]["crossfit"]["seed"],
    )
    if crossfit_info["assignment"]["document_folds_sha256"] != config["estimator"][
        "crossfit"
    ]["fold_assignment_sha256"]:
        print("ERROR: cross-fit fold assignment changed", file=sys.stderr)
        return 2
    estimator_final = list(estimator_scores)
    for index, score in zip(calib_indices, oof, strict=True):
        estimator_final[index] = score
    scores["estimator"] = estimator_final

    threshold_map = {
        source: config["threshold_selection"]["sources"][source]["selected_threshold"]
        for source in SCORE_SOURCES
    }
    decisions = {
        source: automation_decisions(rows, scores[source], threshold_map[source])
        for source in SCORE_SOURCES
    }
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as fh:
        for index, row in enumerate(rows):
            if not row["estimator_eligible"]:
                continue
            key = (row["document_id"], row["extraction_run_id"], row["field"])
            doc_key = (row["document_id"], row["extraction_run_id"])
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
                "score_mode": (
                    "calibration_cross_fitted"
                    if row["split"] == "calibration"
                    else "train_in_sample"
                ),
            }
            for source in SCORE_SOURCES:
                record[f"score_{source}"] = round(float(scores[source][index]), 6)
                record[f"accepted_{source}"] = (
                    decisions[source]["field_decisions"].get(key) == "approve"
                )
                record[f"document_auto_approve_{source}"] = (
                    decisions[source]["document_decisions"].get(doc_key)
                    == "auto_approve"
                )
                record[f"threshold_{source}"] = threshold_map[source]
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    train_indices = [
        i
        for i, row in enumerate(rows)
        if row["split"] == "train" and row["estimator_eligible"]
    ]
    train_docs = [str(rows[i]["document_id"]) for i in train_indices]
    train_labels = [int(rows[i]["label_value_correct"]) for i in train_indices]
    train_metrics = {}
    for source in SCORE_SOURCES:
        subset = [scores[source][i] for i in train_indices]
        train_metrics[source] = {
            "definition": f"{source} on train eligible rows (in-sample for the estimator)",
            "metrics": evaluate_score_source(
                train_docs,
                subset,
                train_labels,
                n_resamples=DEFAULT_BOOTSTRAP_RESAMPLES,
                seed=DEFAULT_BOOTSTRAP_SEED,
            ),
        }
    payload = {
        "schema": "docket.cord_calibration_fit_predictions/1.0",
        "frozen": {
            "config_fingerprint": fingerprint,
            "model_sha256": sha256_file(args.frozen_dir / "model.json"),
            "code_fingerprint": config["code"]["fingerprint"],
        },
        "dataset_sha256": sha256_file(args.dataset),
        "score_modes": {
            "train": "in-sample deployment score (optimistic, audit only)",
            "calibration": "document-level cross-fitted score (honest)",
        },
        "thresholds": threshold_map,
        "train_in_sample_metrics": train_metrics,
        "calibration_metrics_file": "reports/sprint8/frozen/calibration_metrics.json",
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_dir / 'predictions.jsonl'} and {out_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
