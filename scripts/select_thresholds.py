"""Select routing thresholds on the CALIBRATION split.

Reads prediction records, scores produced field values with the reliability
model, and picks per-field thresholds: the lowest score whose accepted
precision meets --target-precision. Fields where the target is unreachable
are flagged as such in the output — the policy file then documents reality
instead of pretending.

Usage:
    python scripts/select_thresholds.py \
        --manifest experiments/splits/sroie_v1.manifest.json \
        --split calibration \
        --pred experiments/runs/sroie_cal_rulebased_v1/predictions.jsonl \
        --model reports/reliability_v1/model.json \
        --target-precision 0.95 \
        --out configs/routing/sroie_rulebased_p95.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.calibration.estimator import ReliabilityModel  # noqa: E402
from app.calibration.features import iter_rows, load_split_ids  # noqa: E402
from app.routing.thresholds import select_field_thresholds  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--pred", type=Path, action="append", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--min-accepted", type=int, default=5)
    ap.add_argument("--required-fields", default="total",
                    help="comma-separated fields required for document approval")
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--retry-floor", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-test-split", action="store_true")
    args = ap.parse_args(argv)

    if args.split == "test" and not args.allow_test_split:
        print("ERROR: thresholds must not be selected on the sealed test split.",
              file=sys.stderr)
        return 2

    ids = load_split_ids(args.manifest, args.split)
    model = ReliabilityModel.load(args.model)

    rows: list[tuple[str, float, int]] = []
    for feats, label, _doc_id, field in iter_rows(args.pred, allowed_ids=ids):
        rows.append((field, model.score(feats), label))
    if not rows:
        print(f"ERROR: no scored rows for split {args.split!r}", file=sys.stderr)
        return 2

    selections = select_field_thresholds(
        rows, args.target_precision, min_accepted=args.min_accepted
    )

    print(f"split={args.split} rows={len(rows)} "
          f"base_rate={sum(r[2] for r in rows)/len(rows):.3f} "
          f"target_precision={args.target_precision}")
    for name, sel in selections.items():
        flag = "  [TARGET UNREACHABLE]" if sel.target_unreachable else ""
        prec = "n/a" if sel.precision_at_threshold is None else f"{sel.precision_at_threshold:.3f}"
        print(f"  {name:<26} t={sel.threshold:.2f} prec@t={prec} n_accepted={sel.n_accepted}{flag}")

    policy = {
        "field_thresholds": {name: sel.threshold for name, sel in selections.items()},
        "required_fields": [f.strip() for f in args.required_fields.split(",") if f.strip()],
        "blocking_warning_codes": [],
        "max_retries": args.max_retries,
        "retry_floor": args.retry_floor,
        "retry_on_validation_error": False,
        "honor_validation_gates": True,
    }
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out = {
        "policy": policy,
        "selected_on": {
            "split": args.split,
            "manifest": str(args.manifest),
            "manifest_assignment_hash": manifest.get("assignment_hash"),
            "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
            "n_rows": len(rows),
            "target_precision": args.target_precision,
            "min_accepted": args.min_accepted,
            "model": str(args.model),
            "model_meta": model.meta,
            "per_field": {name: sel.to_dict() for name, sel in selections.items()},
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"policy written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
