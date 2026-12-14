"""Integration tests for scripts/run_evaluation.py (subprocess, real engine).

Structure-only assertions on real-tesseract runs (OCR output varies across
engine versions); the fixture images are abstract patterns, so extraction
quality is intentionally meaningless here — the harness mechanics are what's
under test. Skipped entirely when no tesseract binary is present.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.ingestion.datasets import get_adapter
from app.ingestion.splits import (
    SplitCandidate,
    SplitConfig,
    assign_splits,
    write_manifest,
)
from tests.conftest import requires_tesseract

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "run_evaluation.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=600,
    )


@pytest.fixture()
def fixture_manifest(sroie_fixture_dir: Path, tmp_path: Path) -> Path:
    """Split manifest over the synthetic SROIE fixture (seed 42)."""
    adapter = get_adapter("sroie")
    records = adapter.load_all(sroie_fixture_dir)
    cands = [
        SplitCandidate(document_id=r.document_id, duplicate_key=r.duplicate_key)
        for r in records
        if r.image_path is not None
    ]
    assignment = assign_splits(cands, SplitConfig(seed=42))
    return write_manifest(
        assignment,
        tmp_path / "manifest.json",
        dataset="sroie",
        dataset_version="icdar2019-fixture",
    )


class TestGuards:
    def test_test_split_requires_explicit_flag(self, sroie_fixture_dir, fixture_manifest, tmp_path):
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(fixture_manifest), "--split", "test",
            "--out-dir", str(tmp_path / "out"),
        )
        assert p.returncode == 2
        assert "reserved" in p.stderr
        assert not (tmp_path / "out" / "summary.json").exists()

    def test_unknown_split(self, sroie_fixture_dir, fixture_manifest, tmp_path):
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(fixture_manifest), "--split", "nope",
            "--out-dir", str(tmp_path / "out"),
        )
        assert p.returncode == 2 and "not in manifest" in p.stderr

    def test_empty_split(self, sroie_fixture_dir, fixture_manifest, tmp_path):
        # Seed-42 fixture split: 'validation' receives 0 documents.
        manifest = json.loads(fixture_manifest.read_text(encoding="utf-8"))
        assert manifest["splits"]["validation"] == []
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(fixture_manifest), "--split", "validation",
            "--out-dir", str(tmp_path / "out"),
        )
        assert p.returncode == 2 and "empty" in p.stderr

    def test_bad_manifest_path(self, sroie_fixture_dir, tmp_path):
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(tmp_path / "missing.json"), "--split", "train",
            "--out-dir", str(tmp_path / "out"),
        )
        assert p.returncode == 2

    def test_missing_adapter_document_fails(
        self, sroie_fixture_dir, fixture_manifest, tmp_path
    ):
        manifest = json.loads(fixture_manifest.read_text(encoding="utf-8"))
        manifest["splits"]["train"].append("sroie:MISSING")
        bad_manifest = tmp_path / "missing_document_manifest.json"
        bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(bad_manifest), "--split", "train",
            "--out-dir", str(tmp_path / "out"),
        )
        assert p.returncode == 2
        assert "missing from adapter output" in p.stderr
        assert "sroie:MISSING" in p.stderr

    def test_unexpected_adapter_document_fails(
        self, sroie_fixture_dir, fixture_manifest, tmp_path
    ):
        extra_json = sroie_fixture_dir / "key" / "X_EXTRA.json"
        extra_json.write_text(
            json.dumps(
                {
                    "company": "EXTRA STORE",
                    "date": "01/01/2019",
                    "address": "EXTRA ADDRESS",
                    "total": "1.00",
                }
            ),
            encoding="utf-8",
        )
        shutil.copyfile(
            sroie_fixture_dir / "img" / "X51005204001.png",
            sroie_fixture_dir / "img" / "X_EXTRA.png",
        )
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(fixture_manifest), "--split", "train",
            "--out-dir", str(tmp_path / "out"),
        )
        assert p.returncode == 2
        assert "absent from the split manifest" in p.stderr
        assert "sroie:X_EXTRA" in p.stderr


@requires_tesseract
class TestRealRun:
    def test_structure_of_full_run(self, sroie_fixture_dir, fixture_manifest, tmp_path):
        out = tmp_path / "out"
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(fixture_manifest), "--split", "train",
            "--out-dir", str(out), "--dpi", "150",
        )
        assert p.returncode == 0, p.stderr + p.stdout

        manifest = json.loads(fixture_manifest.read_text(encoding="utf-8"))
        train_ids = set(manifest["splits"]["train"])
        assert train_ids, "fixture train split must be non-empty"

        # predictions.jsonl: one record per split document, ids match manifest
        lines = [
            json.loads(x)
            for x in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert {rec["document_id"] for rec in lines} == train_ids
        for rec in lines:
            assert rec["pipeline"]["status"] in {"completed", "failed"}
            assert "fields" in rec and "total" in rec["fields"]
            assert rec["fields"]["total"]["outcome"] in {
                "correct", "incorrect", "missed", "false_positive",
                "correct_absent", "gt_unparseable", "skipped",
            }
            # currency is not annotated by SROIE -> always skipped
            assert rec["fields"]["currency"]["outcome"] == "skipped"

        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["documents"]["n_input"] == len(train_ids)
        assert summary["fields"]["total"]["n_scored"] >= 0
        assert "precision_denominator" in summary["fields"]["total"]
        assert summary["cost_per_document"]["usd"] is None
        assert summary["comparison_policy"]["normalization"] == "casefold_whitespace"

        run_config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
        assert run_config["dataset"] == "sroie"
        assert run_config["split"] == "train"
        assert run_config["manifest_assignment_hash"] == manifest["assignment_hash"]
        assert run_config["backend"]["extractor"]["name"] == "rule_based"
        assert run_config["backend"]["ocr_engine"]["engine"] == "tesseract"
        assert run_config["allow_test_split_used"] is False
        assert run_config["package_versions"]["pydantic"]

        # work directory cleaned up by default
        assert not (out / "work").exists()

    def test_limit_flag(self, sroie_fixture_dir, fixture_manifest, tmp_path):
        out = tmp_path / "out"
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(fixture_manifest), "--split", "train",
            "--out-dir", str(out), "--limit", "1", "--dpi", "100",
        )
        assert p.returncode == 0, p.stderr
        lines = (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1

    def test_allow_test_split_runs_when_explicit(
        self, sroie_fixture_dir, fixture_manifest, tmp_path
    ):
        out = tmp_path / "out"
        p = run_cli(
            "--dataset", "sroie", "--root", str(sroie_fixture_dir),
            "--split-manifest", str(fixture_manifest), "--split", "test",
            "--out-dir", str(out), "--allow-test-split", "--dpi", "100",
        )
        assert p.returncode == 0, p.stderr
        run_config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
        assert run_config["allow_test_split_used"] is True  # visible in the record
