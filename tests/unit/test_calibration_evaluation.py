"""Reliability evaluation: metric math, bootstrap, and leakage guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.calibration.evaluation import (
    bootstrap_difference,
    bootstrap_metric,
    bootstrap_metric_ci,
    evaluate_scores,
    prediction_sha256,
)
from app.calibration.metrics import brier
from scripts.train_estimator import main


class TestEvaluateScores:
    def test_known_metrics(self) -> None:
        out = evaluate_scores([0.9, 0.1], [1, 0])
        assert out["n"] == 2
        assert out["brier"] == pytest.approx(0.01)
        assert out["ece10"] == pytest.approx(0.1)
        assert out["auroc"] == 1.0
        assert out["average_precision"] == 1.0

    def test_perfectly_wrong_ranking(self) -> None:
        out = evaluate_scores([0.1, 0.9], [1, 0])
        assert out["auroc"] == 0.0
        # Descending scores 0.9 (wrong) then 0.1 (right): precision 1/2.
        assert out["average_precision"] == pytest.approx(0.5)

    def test_one_class_leaves_ranking_undefined(self) -> None:
        out = evaluate_scores([0.9, 0.8], [0, 0])
        assert out["brier"] is not None
        assert out["auroc"] is None
        assert out["average_precision"] is None

    def test_empty_input_is_explicit(self) -> None:
        out = evaluate_scores([], [])
        assert out["n"] == 0
        assert out["brier"] is None
        assert out["reason"]

    def test_risk_coverage_grid(self) -> None:
        out = evaluate_scores([0.9, 0.4, 0.3], [1, 0, 0])
        grid = out["risk_coverage"]
        assert grid[0]["n_accepted"] == 1
        assert grid[0]["accuracy"] == 1.0
        assert grid[-1]["n_accepted"] == 3
        assert grid[-1]["accuracy"] == pytest.approx(1 / 3)


class TestBootstrap:
    def test_deterministic_and_brackets_point(self) -> None:
        docs = ["d1", "d2", "d1", "d2"]
        scores = [0.9, 0.2, 0.8, 0.1]
        labels = [1, 0, 1, 0]
        point = brier(scores, labels)
        a = bootstrap_metric_ci(docs, scores, labels, brier, point=point, n_resamples=200, seed=7)
        b = bootstrap_metric_ci(docs, scores, labels, brier, point=point, n_resamples=200, seed=7)
        assert a == b
        assert a["ci_low"] <= point + 1e-9 and point - 1e-9 <= a["ci_high"]

    def test_documents_are_the_resampling_unit(self) -> None:
        # Two documents with opposite, internally consistent labels: every
        # replicate pools whole documents, so accuracy can only be 0, 0.5, 1.
        docs = ["a", "a", "b", "b"]
        scores = [1.0, 1.0, 0.0, 0.0]
        labels = [1, 1, 0, 0]
        out = bootstrap_metric_ci(
            docs, scores, labels, lambda s, y: sum(y) / len(y), point=0.5, n_resamples=300, seed=3
        )
        assert out["ci_low"] == 0.0
        assert out["ci_high"] == 1.0
        assert out["n_usable_resamples"] == 300

    def test_undefined_metric_reports_reason(self) -> None:
        from app.evaluation.statistics import auroc

        out = bootstrap_metric_ci(
            ["d1", "d2"], [0.5, 0.6], [0, 0], auroc, point=None, n_resamples=50, seed=1
        )
        assert out["point"] is None
        assert out["ci_low"] is None
        assert out["n_usable_resamples"] == 0
        assert out["reason"]

    def test_headline_bundle_has_all_metrics(self) -> None:
        out = bootstrap_metric(
            ["d1", "d2", "d3"], [0.9, 0.4, 0.1], [1, 0, 1], n_resamples=50, seed=2
        )
        assert set(out) == {"point", "brier", "ece10", "auroc", "average_precision"}
        for key in ("brier", "ece10", "auroc", "average_precision"):
            assert out[key]["point"] == out["point"][key]

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError):
            bootstrap_metric_ci(["d1"], [0.5], [1, 0], brier, point=0.1)

    def test_identical_scores_have_zero_difference(self) -> None:
        docs = ["d1", "d2", "d3"]
        scores = [0.9, 0.4, 0.1]
        labels = [1, 0, 0]
        out = bootstrap_difference(
            docs, scores, scores, labels, brier,
            point_a=brier(scores, labels), point_b=brier(scores, labels),
            n_resamples=100, seed=4,
        )
        assert out["point"] == 0.0
        assert out["ci_low"] == out["ci_high"] == 0.0
        assert out["p_two_sided"] == 1.0

    def test_better_scores_have_negative_brier_difference(self) -> None:
        docs = ["d1", "d2", "d3", "d4"]
        labels = [1, 0, 1, 0]
        good = [0.9, 0.1, 0.8, 0.2]
        bad = [0.5, 0.5, 0.5, 0.5]
        out = bootstrap_difference(
            docs, good, bad, labels, brier,
            point_a=brier(good, labels), point_b=brier(bad, labels),
            n_resamples=100, seed=5,
        )
        assert out["point"] < 0
        assert out["ci_high"] <= 0


def test_prediction_sha256(tmp_path: Path) -> None:
    p = tmp_path / "predictions.jsonl"
    p.write_text('{"document_id":"d1"}\n', encoding="utf-8")
    out = prediction_sha256([p])
    assert out[0]["path"].endswith("predictions.jsonl")
    assert len(out[0]["sha256"]) == 64


def _pred_record(doc_id: str, confidence: float, outcome: str) -> dict:
    return {
        "document_id": doc_id,
        "pred_issue_codes": [],
        "fields": {
            "total": {
                "outcome": outcome,
                "pred_status": "validated",
                "pred_raw": "10.00",
                "pred_evidence": {"ocr_confidence": confidence, "has_source_text": True},
                "field_issue_codes": [],
            }
        },
    }


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    return path


class TestCalibrationOnlyFitting:
    def _manifest(self, path: Path) -> Path:
        path.write_text(
            json.dumps(
                {
                    "assignment_hash": "a" * 64,
                    "candidate_ids_hash": "b" * 64,
                    "seed": 42,
                    "splits": {
                        "calibration": [f"c{i}" for i in range(6)],
                        "validation": ["v1", "v2"],
                    },
                }
            ),
            encoding="utf-8",
        )
        return path

    def _calib(self, path: Path) -> Path:
        records = [
            _pred_record(f"c{i}", 0.9 if i % 2 else 0.2, "correct" if i % 2 else "incorrect")
            for i in range(6)
        ]
        return _write_jsonl(path, records)

    def test_model_is_fit_on_calibration_only(self, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path / "m.json")
        calib = self._calib(tmp_path / "cal.jsonl")
        val = _write_jsonl(
            tmp_path / "val.jsonl",
            [_pred_record("v1", 0.8, "correct"), _pred_record("v2", 0.3, "incorrect")],
        )
        out = tmp_path / "out"
        rc = main([
            "--manifest", str(manifest), "--calib-pred", str(calib),
            "--eval-pred", str(val), "--calibration-only",
            "--out-dir", str(out), "--no-plots", "--bootstrap-resamples", "50",
        ])
        assert rc == 0
        model = json.loads((out / "model.json").read_text(encoding="utf-8"))
        assert model["meta"]["fit_on_calibration_only"] is True
        assert model["meta"]["fit_split"] == "calibration"
        assert model["meta"]["n_fit"] == 6  # calibration rows only
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["metadata"]["manifest"]["assignment_hash"] == "a" * 64
        assert metrics["metadata"]["splits"]["eval"] == "validation"
        assert metrics["metadata"]["bootstrap"]["unit"] == "document"
        assert metrics["bootstrap"]["brier"]["point"] is not None
        assert metrics["comparison_vs_ocr_confidence"]["brier"]["point"] is not None
        lines = (out / "reliability_predictions.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["document_id"] in {"v1", "v2"}

    def test_validation_labels_do_not_change_coefficients(self, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path / "m.json")
        calib = self._calib(tmp_path / "cal.jsonl")
        val_a = _write_jsonl(
            tmp_path / "val_a.jsonl",
            [_pred_record("v1", 0.8, "correct"), _pred_record("v2", 0.3, "incorrect")],
        )
        val_b = _write_jsonl(
            tmp_path / "val_b.jsonl",
            [_pred_record("v1", 0.2, "incorrect"), _pred_record("v2", 0.9, "correct")],
        )
        coefs = []
        for i, val in enumerate((val_a, val_b)):
            out = tmp_path / f"out{i}"
            rc = main([
                "--manifest", str(manifest), "--calib-pred", str(calib),
                "--eval-pred", str(val), "--calibration-only",
                "--out-dir", str(out), "--no-plots", "--bootstrap-resamples", "20",
            ])
            assert rc == 0
            model = json.loads((out / "model.json").read_text(encoding="utf-8"))
            coefs.append((model["coef"], model["intercept"]))
        assert coefs[0] == coefs[1]

    def test_eval_rows_are_filtered_to_the_eval_split(self, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path / "m.json")
        calib = self._calib(tmp_path / "cal.jsonl")
        # A validation-split file that also contains calibration ids: those
        # rows must not enter the eval set.
        val = _write_jsonl(
            tmp_path / "val.jsonl",
            [
                _pred_record("v1", 0.8, "correct"),
                _pred_record("c0", 0.1, "incorrect"),  # not in validation split
            ],
        )
        out = tmp_path / "out"
        rc = main([
            "--manifest", str(manifest), "--calib-pred", str(calib),
            "--eval-pred", str(val), "--calibration-only",
            "--out-dir", str(out), "--no-plots", "--bootstrap-resamples", "20",
        ])
        assert rc == 0
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["n"] == 1
