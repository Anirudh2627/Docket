"""Tests for calibration: features, estimator, metrics, leakage guards."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from app.calibration.estimator import ReliabilityModel, fit_temperature, train_logistic
from app.calibration.features import (
    FEATURE_NAMES,
    assert_disjoint,
    iter_rows,
    load_split_ids,
    rows_to_matrix,
)
from app.calibration.metrics import (
    brier,
    coverage_risk,
    ece,
    pr_points,
    reliability_bins,
    risk_at_coverage,
)


def write_preds(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def make_record(doc_id: str, total_outcome: str, **total_overrides) -> dict:
    field = {
        "outcome": total_outcome,
        "pred_status": total_overrides.pop("pred_status", "validated"),
        "pred_raw": total_overrides.pop("pred_raw", "39.96"),
        "pred_evidence": total_overrides.pop(
            "pred_evidence", {"ocr_confidence": 0.9, "has_source_text": True}
        ),
        "field_issue_codes": total_overrides.pop("field_issue_codes", []),
    }
    field.update(total_overrides)
    return {
        "document_id": doc_id,
        "pred_issue_codes": [],
        "fields": {"total": field},
    }


class TestFeatures:
    def test_row_shapes_and_labels(self, tmp_path: Path):
        p = write_preds(
            tmp_path / "p.jsonl",
            [
                make_record("d1", "correct"),
                make_record("d2", "incorrect"),
                make_record("d3", "false_positive", pred_status="extracted"),
                make_record("d4", "missed"),          # no value produced -> no row
                make_record("d5", "gt_unparseable"),  # not scoreable -> no row
                make_record("d6", "skipped"),         # -> no row
            ],
        )
        rows = list(iter_rows([p]))
        assert [r[2] for r in rows] == ["d1", "d2", "d3"]
        assert [r[1] for r in rows] == [1, 0, 0]
        feats = rows[0][0]
        assert set(feats) == set(FEATURE_NAMES)
        assert feats["ocr_conf"] == 0.9 and feats["has_conf"] == 1.0
        assert feats["status_validated"] == 1.0
        assert feats["is_money"] == 1.0 and feats["f_total"] == 1.0 and feats["f_tax"] == 0.0

    def test_missing_confidence_encoded(self, tmp_path: Path):
        p = write_preds(
            tmp_path / "p.jsonl",
            [make_record("d1", "correct", pred_evidence={"ocr_confidence": None})],
        )
        row = next(iter(iter_rows([p])))[0]
        assert row["ocr_conf"] == -1.0 and row["has_conf"] == 0.0

    def test_ambiguity_and_doc_issues(self, tmp_path: Path):
        rec = make_record("d1", "incorrect", field_issue_codes=["ambiguous_amount"])
        rec["pred_issue_codes"] = ["arithmetic_mismatch", "ambiguous_date"]
        p = write_preds(tmp_path / "p.jsonl", [rec])
        row = next(iter(iter_rows([p])))[0]
        assert row["field_ambiguous"] == 1.0
        assert row["doc_arith_error"] == 1.0
        assert row["doc_issue_count"] == 2.0

    def test_allowed_ids_filter(self, tmp_path: Path):
        p = write_preds(
            tmp_path / "p.jsonl",
            [make_record("d1", "correct"), make_record("d2", "correct")],
        )
        rows = list(iter_rows([p], allowed_ids={"d2"}))
        assert [r[2] for r in rows] == ["d2"]

    def test_rows_to_matrix(self):
        rows = [{n: 1.0 for n in FEATURE_NAMES}]
        m = rows_to_matrix(rows)
        assert m == [[1.0] * len(FEATURE_NAMES)]

    def test_assert_disjoint(self):
        assert_disjoint({"a": {"x"}, "b": {"y"}})  # ok
        with pytest.raises(ValueError, match="leakage"):
            assert_disjoint({"a": {"x", "z"}, "b": {"z"}})

    def test_load_split_ids(self, tmp_path: Path):
        m = tmp_path / "m.json"
        m.write_text(json.dumps({"splits": {"train": ["a"], "test": ["b"]}}))
        assert load_split_ids(m, "train") == {"a"}
        with pytest.raises(ValueError):
            load_split_ids(m, "nope")


class TestMetrics:
    def test_brier_hand_computed(self):
        # (0.5-1)^2 + (1-1)^2 + (0-0)^2 = 0.25 -> /3
        assert brier([0.5, 1.0, 0.0], [1, 1, 0]) == pytest.approx(0.25 / 3)

    def test_ece_single_bin(self):
        # both scores in [0.8, 0.9): |0.8 - 0.5| = 0.3
        assert ece([0.8, 0.8], [1, 0], bins=10) == pytest.approx(0.3)

    def test_ece_perfect_calibration(self):
        scores = [0.5] * 100
        y = [1] * 50 + [0] * 50
        assert ece(scores, y) == pytest.approx(0.0)

    def test_coverage_risk_order(self):
        # accept order: 0.9 (wrong), 0.8 (right), 0.1 (right)
        curve = coverage_risk([0.9, 0.8, 0.1], [0, 1, 1])
        assert [p["risk"] for p in curve] == pytest.approx([1.0, 0.5, 1 / 3])
        pt = risk_at_coverage([0.9, 0.8, 0.1], [0, 1, 1], 2 / 3)
        assert pt["precision"] == pytest.approx(0.5)

    def test_risk_at_coverage_out_of_range(self):
        assert risk_at_coverage([0.5], [1], 2.0) is None

    def test_pr_points(self):
        pts = pr_points([0.9, 0.4], [1, 0])
        assert pts[0]["precision"] == 1.0 and pts[0]["recall"] == 1.0
        assert pts[1]["precision"] == 0.5

    def test_reliability_bins_edge_inclusive(self):
        bins = reliability_bins([1.0, 0.0], [1, 0], bins=10)
        assert bins[-1]["n"] == 1 and bins[0]["n"] == 1

    @pytest.mark.parametrize(
        "scores,y",
        [
            ([0.5], [1, 0]),          # length mismatch
            ([], []),                  # empty
            ([1.5], [1]),              # score out of range
            ([0.5], [2]),              # bad label
        ],
    )
    def test_validation(self, scores, y):
        with pytest.raises(ValueError):
            brier(scores, y)


class TestEstimator:
    def test_score_math(self):
        m = ReliabilityModel(feature_names=["x"], coef=[2.0], intercept=-1.0)
        # z = -1 + 2*1 = 1 -> sigmoid(1)
        assert m.score({"x": 1.0}) == pytest.approx(1 / (1 + math.exp(-1)))
        assert m.score({}) == pytest.approx(1 / (1 + math.exp(1)))  # missing feature = 0

    def test_temperature_scales(self):
        m = ReliabilityModel(feature_names=["x"], coef=[4.0], intercept=0.0, temperature=2.0)
        assert m.score({"x": 1.0}) == pytest.approx(1 / (1 + math.exp(-2)))

    def test_save_load_roundtrip_no_pickle(self, tmp_path: Path):
        m = ReliabilityModel(feature_names=["a", "b"], coef=[0.5, -0.25], intercept=0.1,
                             temperature=1.2, meta={"n_train": 10})
        p = m.save(tmp_path / "model.json")
        assert p.read_text(encoding="utf-8").startswith("{")  # plain JSON, not pickle
        m2 = ReliabilityModel.load(p)
        assert m2.coef == m.coef and m2.temperature == 1.2
        assert m2.score({"a": 1, "b": 2}) == pytest.approx(m.score({"a": 1, "b": 2}))

    def test_load_rejects_foreign_json(self, tmp_path: Path):
        p = tmp_path / "x.json"
        p.write_text('{"hello": 1}')
        with pytest.raises(ValueError):
            ReliabilityModel.load(p)

    def test_load_rejects_corrupt_dims(self, tmp_path: Path):
        p = tmp_path / "x.json"
        p.write_text(json.dumps({
            "format": "docket-reliability/1.0",
            "feature_names": ["a", "b"], "coef": [1.0], "intercept": 0.0,
        }))
        with pytest.raises(ValueError, match="corrupt"):
            ReliabilityModel.load(p)

    def test_fit_temperature_overconfident(self):
        # scores at T=1 are overconfident and wrong half the time -> T should grow
        rows = [{}] * 20
        m2 = ReliabilityModel(feature_names=["x"], coef=[8.0], intercept=-4.0)
        # alternating labels regardless of identical features: max entropy is best
        y = [1, 0] * 10
        t = fit_temperature(m2, rows, y)
        assert t > 1.0

    def test_train_and_determinism(self):
        sklearn = pytest.importorskip("sklearn")  # noqa: F841
        # separable-ish synthetic data: feature x predicts the label
        rows = [{"x": float(i % 2)} for i in range(40)]
        y = [i % 2 for i in range(40)]
        m1 = train_logistic(rows_to_matrix(rows, ["x"]), y, ["x"])
        m2 = train_logistic(rows_to_matrix(rows, ["x"]), y, ["x"])
        assert m1.coef == m2.coef  # seeded
        assert m1.coef[0] > 0  # learned the right direction
        assert m1.score({"x": 1.0}) > 0.5 > m1.score({"x": 0.0})

    def test_train_single_class_refused(self):
        pytest.importorskip("sklearn")
        with pytest.raises(ValueError, match="single class"):
            train_logistic([[0.0], [1.0]], [1, 1], ["x"])
