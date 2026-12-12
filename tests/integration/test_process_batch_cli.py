"""Integration tests for scripts/process_batch.py (run as a subprocess).

Structural assertions only for real-tesseract runs: OCR output varies across
engine versions/platforms, so exact value assertions live in the deterministic
stub-based unit tests (spec rule: deterministic tests, mocked model calls).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.conftest import make_receipt_pdf, make_text_image, requires_tesseract

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "process_batch.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=300,
    )


class TestCliUsage:
    def test_help(self):
        p = run_cli("--help")
        assert p.returncode == 0 and "process_batch" in p.stdout

    def test_missing_input_exits_2(self, tmp_path: Path):
        p = run_cli("--input", str(tmp_path / "nope"), "--out-dir", str(tmp_path / "out"))
        assert p.returncode == 2
        assert "does not exist" in p.stderr

    def test_unknown_extractor_exits_2(self, tmp_path: Path):
        img = make_text_image(tmp_path / "r.png", ["A"])
        p = run_cli(
            "--input", str(img), "--out-dir", str(tmp_path / "out"),
            "--extractor", "magic-llm",
        )
        assert p.returncode == 2


@requires_tesseract
class TestCliRealEngine:
    def test_explicit_junk_file_fails_at_ingest(self, tmp_path: Path):
        # Single-file mode accepts anything -> ingestion must reject it.
        junk = tmp_path / "junk.exe"
        junk.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
        out = tmp_path / "out"
        p = run_cli("--input", str(junk), "--out-dir", str(out))
        assert p.returncode == 1, p.stderr
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["counts"] == {"total": 1, "completed": 0, "failed": 1}
        assert summary["failures_by_stage"] == {"ingest": 1}
        lines = [
            json.loads(x)
            for x in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert lines[0]["failure_reason"] == "unsupported_or_unreadable_file"
        assert lines[0]["document_id"] is None

    def test_directory_mode_filters_non_documents(self, tmp_path: Path):
        src = tmp_path / "in"
        src.mkdir()
        make_receipt_pdf(src / "receipt.pdf")
        (src / "junk.exe").write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
        (src / "notes.md").write_text("not a document")
        out = tmp_path / "out"

        p = run_cli("--input", str(src), "--out-dir", str(out), "--dpi", "300")
        # Only the PDF is a known document extension -> 1 processed, exit 0.
        assert p.returncode == 0, p.stderr

        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["counts"] == {"total": 1, "completed": 1, "failed": 0}
        assert summary["failures_by_stage"] == {}
        assert summary["ocr_engine"]["engine"] == "tesseract"
        assert summary["ocr_engine"]["engine_version"]
        assert summary["extractor"] == {"name": "rule_based", "version": "0.1.0"}

        lines = [
            json.loads(x)
            for x in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(lines) == 1
        completed = lines[0]
        assert completed["status"] == "completed"
        assert completed["document_id"].startswith("file:receipt:")
        assert "field_statuses" in completed and "total" in completed["field_statuses"]
        assert set(completed["timings_ms"]) >= {"ingest", "ocr", "extract", "validate"}

        docs = {q.name for q in (out / "documents").iterdir()}
        key = completed["document_id"]
        # Output filenames are Windows-safe: ':' from the id becomes '_'.
        file_key = key.replace(":", "_")
        assert f"{file_key}.extraction.json" in docs
        assert f"{file_key}.ocr.json" in docs  # --save-ocr defaults to true
        assert f"{file_key}.diagnostics.json" in docs

        extraction = json.loads(
            (out / "documents" / f"{file_key}.extraction.json").read_text(encoding="utf-8")
        )
        # Structural checks only (values vary with engine/platform).
        assert extraction["document_id"] == key
        assert extraction["document_type"] == "receipt"
        assert extraction["metadata"]["backend"] == "rule_based"
        assert extraction["metadata"]["is_ground_truth"] is False
        # Rendered work files cleaned up by default.
        assert not (out / "work").exists()

    def test_no_save_ocr(self, tmp_path: Path):
        src = tmp_path / "in"
        src.mkdir()
        make_receipt_pdf(src / "receipt.pdf")
        out = tmp_path / "out"
        p = run_cli(
            "--input", str(src), "--out-dir", str(out), "--no-save-ocr", "--dpi", "200"
        )
        assert p.returncode == 0, p.stderr
        docs = {q.name for q in (out / "documents").iterdir()}
        assert not any(name.endswith(".ocr.json") for name in docs)

    def test_results_contain_no_full_page_text(self, tmp_path: Path):
        # Privacy contract: results.jsonl / summary.json carry statuses and
        # codes, never OCR text dumps.
        src = tmp_path / "in"
        src.mkdir()
        make_receipt_pdf(src / "receipt.pdf")
        out = tmp_path / "out"
        p = run_cli("--input", str(src), "--out-dir", str(out), "--dpi", "200")
        assert p.returncode == 0, p.stderr
        for name in ("results.jsonl", "summary.json"):
            content = (out / name).read_text(encoding="utf-8")
            assert "SYNTHETIC TEST MART" not in content
            assert "NASI GORENG" not in content

    def test_keep_work_preserves_renders(self, tmp_path: Path):
        src = tmp_path / "in"
        src.mkdir()
        make_receipt_pdf(src / "receipt.pdf")
        out = tmp_path / "out"
        p = run_cli(
            "--input", str(src), "--out-dir", str(out), "--keep-work", "--dpi", "200"
        )
        assert p.returncode == 0, p.stderr
        pngs = list((out / "work").rglob("*.png"))
        assert pngs, "rendered pages should be kept with --keep-work"
