"""Two-run comparison reads artifacts and refuses unpaired inputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation.artifacts import build_metrics, write_experiment
from scripts.compare_runs import build_comparison, render_markdown
from tests.unit.test_artifacts import _minimal_artifacts


def _write_run(tmp_path: Path, name: str, *, exact_match: bool) -> Path:
    artifacts = _minimal_artifacts()
    run = tmp_path / name
    prediction = artifacts["predictions"][0]
    prediction["exact_match"] = exact_match
    prediction["fields"]["total"]["outcome"] = "correct" if exact_match else "incorrect"
    summary = artifacts["summary"]
    summary["documents"]["n_exact_match"] = 1 if exact_match else 0
    summary["documents"]["exact_match_rate"] = 1.0 if exact_match else 0.0
    summary["fields"]["total"]["accuracy"] = 1.0 if exact_match else 0.0
    artifacts["metrics"] = build_metrics(summary)
    write_experiment(run, **artifacts)
    return run


def test_paired_comparison_from_artifacts(tmp_path: Path) -> None:
    a = _write_run(tmp_path, "a", exact_match=True)
    b = _write_run(tmp_path, "b", exact_match=False)
    data = build_comparison(
        a, b, label_a="good", label_b="bad", n_resamples=50, seed=1
    )
    paired = data["paired_documents"]
    assert paired["n_paired_documents"] == 1
    assert paired["exact_match_rate"] == {"a": 1.0, "b": 0.0}
    assert paired["difference_a_minus_b"]["point"] == 1.0
    assert paired["tests"]["mcnemar_exact"]["a_only"] == 1
    assert data["fields"]["total"]["delta_accuracy"] == 1.0

    text = render_markdown(data, "good", "bad")
    assert "# Run comparison: good vs bad" in text
    assert "McNemar exact p" in text
    assert "| total |" in text


def test_identical_runs_show_no_difference(tmp_path: Path) -> None:
    a = _write_run(tmp_path, "a", exact_match=True)
    b = _write_run(tmp_path, "b", exact_match=True)
    data = build_comparison(a, b, label_a="a", label_b="b", n_resamples=20, seed=1)
    assert data["paired_documents"]["difference_a_minus_b"]["point"] == 0.0
    assert data["paired_documents"]["tests"]["bootstrap"]["p_value"] == 1.0


def test_different_splits_are_rejected(tmp_path: Path) -> None:
    a = _write_run(tmp_path, "a", exact_match=True)
    b = _write_run(tmp_path, "b", exact_match=True)
    config = (b / "run_config.json").read_text(encoding="utf-8").replace(
        '"split": "validation"', '"split": "test"'
    )
    (b / "run_config.json").write_text(config, encoding="utf-8")
    with pytest.raises(ValueError, match="different splits"):
        build_comparison(a, b, label_a="a", label_b="b", n_resamples=10, seed=1)
