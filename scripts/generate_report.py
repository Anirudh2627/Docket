"""Generate a Markdown report from one experiment's six artifact files.

Usage:
    python scripts/generate_report.py --run-dir experiments/runs/<experiment_id>
    python scripts/generate_report.py --run-dir <dir> --out report.md

No number is typed by hand: the renderer reads run_config.json,
predictions.jsonl, summary.json, metrics.json, failure_analysis.json, and
environment.json. Unavailable metrics are printed as unavailable with the
reason recorded in metrics.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.evaluation.artifacts import ArtifactError  # noqa: E402
from app.evaluation.report import render_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: <run-dir>/REPORT.md")
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)

    try:
        text = render_report(args.run_dir, title=args.title)
    except (ArtifactError, ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    out = args.out or (args.run_dir / "REPORT.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
