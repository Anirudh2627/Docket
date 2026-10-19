"""Integration test: run scripts/make_splits.py end-to-end as a subprocess.

Uses the synthetic SROIE fixture tree (6 GT records; 1 without image; a
byte-identical image pair exercising dedup). No network, no real dataset.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "make_splits.py"


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )


class TestMakeSplitsScript:
    def test_end_to_end_deterministic(self, sroie_fixture_dir: Path, tmp_path: Path):
        out1 = tmp_path / "m1.json"
        out2 = tmp_path / "m2.json"
        common = ["--dataset", "sroie", "--root", str(sroie_fixture_dir), "--seed", "42"]
        p1 = run_script(*common, "--out", str(out1))
        p2 = run_script(*common, "--out", str(out2))
        assert p1.returncode == 0, p1.stderr
        assert p2.returncode == 0, p2.stderr

        m1 = json.loads(out1.read_text(encoding="utf-8"))
        m2 = json.loads(out2.read_text(encoding="utf-8"))

        # Fixture accounting: 6 records, 1 without image, 1 duplicate image.
        assert m1["extra"]["records_loaded"] == 6
        assert m1["extra"]["excluded_missing_image"] == ["sroie:X51005204004"]
        assert m1["n_excluded"] == 1
        assert m1["excluded"][0]["reason"] == "duplicate_content"
        assert m1["excluded"][0]["document_id"] == "sroie:X51005204003"
        assert m1["excluded"][0]["duplicate_of"] == "sroie:X51005204002"

        # 4 kept documents split across the four splits, disjoint + complete.
        flat = [i for ids in m1["splits"].values() for i in ids]
        assert len(flat) == len(set(flat)) == 4
        assert set(flat) == {
            "sroie:X51005204001",
            "sroie:X51005204002",
            "sroie:X51005204005",
            "sroie:X51005204006",
        }
        assert m1["dataset"] == "sroie"
        assert m1["seed"] == 42

        # Deterministic content (created_at may differ).
        assert m1["assignment_hash"] == m2["assignment_hash"]
        assert m1["splits"] == m2["splits"]
        assert m1["candidate_ids_hash"] == m2["candidate_ids_hash"]

    def test_no_require_image_keeps_imageless_record(self, sroie_fixture_dir: Path, tmp_path: Path):
        out = tmp_path / "m.json"
        p = run_script(
            "--dataset", "sroie",
            "--root", str(sroie_fixture_dir),
            "--out", str(out),
            "--no-require-image",
            "--seed", "42",
        )
        assert p.returncode == 0, p.stderr
        m = json.loads(out.read_text(encoding="utf-8"))
        flat = [i for ids in m["splits"].values() for i in ids]
        assert "sroie:X51005204004" in flat
        assert len(flat) == 5  # 6 records - 1 duplicate

    def test_config_file_and_proportions_override(self, sroie_fixture_dir: Path, tmp_path: Path):
        cfg = tmp_path / "cfg.json"
        cfg.write_text(
            json.dumps({"dataset": "sroie", "seed": 7, "require_image": False}),
            encoding="utf-8",
        )
        out = tmp_path / "m.json"
        p = run_script(
            "--config", str(cfg),
            "--root", str(sroie_fixture_dir),
            "--out", str(out),
            "--proportions", "train=0.5,test=0.5",
        )
        assert p.returncode == 0, p.stderr
        m = json.loads(out.read_text(encoding="utf-8"))
        assert m["seed"] == 7
        assert set(m["proportions"]) == {"train", "test"}
        assert sum(m["counts"].values()) == 5

    def test_missing_root_exits_nonzero(self, tmp_path: Path):
        p = run_script(
            "--dataset", "sroie",
            "--root", str(tmp_path / "nope"),
            "--out", str(tmp_path / "m.json"),
        )
        assert p.returncode != 0
        assert "does not exist" in (p.stderr + p.stdout)

    def test_unknown_dataset_exits_nonzero(self, sroie_fixture_dir: Path, tmp_path: Path):
        p = run_script(
            "--dataset", "nonexistent",
            "--root", str(sroie_fixture_dir),
            "--out", str(tmp_path / "m.json"),
        )
        assert p.returncode != 0

    def test_cord_fixtures_end_to_end(self, cord_fixture_dir: Path, tmp_path: Path):
        out = tmp_path / "cord.json"
        p = run_script(
            "--dataset", "cord",
            "--root", str(cord_fixture_dir),
            "--out", str(out),
            "--no-require-image",
        )
        assert p.returncode == 0, p.stderr
        m = json.loads(out.read_text(encoding="utf-8"))
        assert m["dataset"] == "cord"
        flat = [i for ids in m["splits"].values() for i in ids]
        assert sorted(flat) == ["cord:receipt_9001", "cord:receipt_9002"]
