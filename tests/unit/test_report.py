"""Report rendering must read artifacts only and be deterministic."""

from __future__ import annotations

from pathlib import Path

from app.evaluation.artifacts import write_experiment
from app.evaluation.report import load_experiment, render_report
from tests.unit.test_artifacts import _minimal_artifacts


def test_report_is_generated_from_artifacts_only(tmp_path: Path) -> None:
    run = tmp_path / "run"
    write_experiment(run, **_minimal_artifacts())
    text = render_report(run, title="Test report")
    assert text.startswith("# Test report")
    assert "test_exp" in text
    assert "| total | 1 | 1.0000 |" in text
    assert "Not available:" in text
    # Deterministic: the run's created_at is quoted, not the current time.
    assert render_report(run, title="Test report") == text


def test_missing_artifact_is_an_explicit_error(tmp_path: Path) -> None:
    run = tmp_path / "incomplete"
    run.mkdir()
    try:
        load_experiment(run)
    except ValueError as e:
        assert "missing artifacts" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected an ArtifactError")
