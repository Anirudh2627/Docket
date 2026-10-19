"""Generate a reproducible dataset split manifest.

Usage (from the repository root):

    python scripts/make_splits.py --dataset sroie --root data/raw/sroie \
        --out experiments/splits/sroie_v1.manifest.json

    python scripts/make_splits.py --config configs/splits/sroie_default.json \
        --root data/raw/sroie --out experiments/splits/sroie_v1.manifest.json

Raw datasets (``--root``) live OUTSIDE Git (see .gitignore, docs/datasets.md).
The manifest is deterministic for a fixed (dataset, seed, proportions); only
``created_at`` varies between runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ingestion.datasets import get_adapter  # noqa: E402
from app.ingestion.splits import (  # noqa: E402
    DEFAULT_PROPORTIONS,
    DEFAULT_SEED,
    SplitCandidate,
    SplitConfig,
    assign_splits,
    write_manifest,
)


def parse_proportions(spec: str) -> dict[str, float]:
    """Parse 'train=0.6,test=0.4' into a proportions dict."""
    out: dict[str, float] = {}
    for part in spec.split(","):
        name, sep, val = part.partition("=")
        if not sep:
            raise ValueError(f"bad proportion item {part!r}; expected name=value")
        out[name.strip()] = float(val)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", help="registered dataset name (e.g. sroie, cord)")
    ap.add_argument("--root", type=Path, required=True, help="local dataset root directory")
    ap.add_argument("--out", type=Path, required=True, help="manifest JSON output path")
    ap.add_argument(
        "--config", type=Path, default=None,
        help="JSON config: dataset/seed/proportions/require_image",
    )
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--proportions", default=None,
        help="e.g. train=0.6,calibration=0.15,validation=0.1,test=0.15",
    )
    ap.add_argument(
        "--require-image",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="exclude records without an image file (default: true)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    file_cfg: dict[str, Any] = {}
    if args.config is not None:
        file_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    dataset = args.dataset or file_cfg.get("dataset")
    if not dataset:
        print("ERROR: --dataset (or --config containing 'dataset') is required", file=sys.stderr)
        return 2
    seed = args.seed if args.seed is not None else int(file_cfg.get("seed", DEFAULT_SEED))
    proportions = (
        parse_proportions(args.proportions)
        if args.proportions
        else dict(file_cfg.get("proportions", DEFAULT_PROPORTIONS))
    )
    require_image = (
        args.require_image
        if args.require_image is not None
        else bool(file_cfg.get("require_image", True))
    )

    try:
        adapter = get_adapter(dataset)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    try:
        records = adapter.load_all(args.root)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if not records:
        print(f"ERROR: adapter {dataset!r} found 0 records under {args.root}", file=sys.stderr)
        return 2

    candidates: list[SplitCandidate] = []
    excluded_missing_image: list[str] = []
    for r in records:
        if require_image and r.image_path is None:
            excluded_missing_image.append(r.document_id)
            continue
        candidates.append(
            SplitCandidate(
                document_id=r.document_id,
                group_id=r.group_id,
                duplicate_key=r.duplicate_key,
            )
        )
    if not candidates:
        print("ERROR: no candidates left after exclusions", file=sys.stderr)
        return 2

    try:
        assignment = assign_splits(candidates, SplitConfig(seed=seed, proportions=proportions))
    except ValueError as e:
        print(f"ERROR: invalid split configuration: {e}", file=sys.stderr)
        return 2
    write_manifest(
        assignment,
        args.out,
        dataset=adapter.info.name,
        dataset_version=adapter.info.version,
        dataset_license=adapter.info.license,
        extra={
            "adapter": type(adapter).__name__,
            "require_image": require_image,
            "records_loaded": len(records),
            "excluded_missing_image": excluded_missing_image,
        },
    )

    print(f"dataset={adapter.info.name} version={adapter.info.version}")
    print(f"records loaded      : {len(records)}")
    print(f"split candidates    : {len(candidates)}")
    print(f"excluded duplicates : {len(assignment.excluded)}")
    print(f"excluded no image   : {len(excluded_missing_image)}")
    for name, ids in assignment.splits.items():
        print(f"  {name:<12}: {len(ids):>5}")
    print(f"assignment_hash     : {assignment.assignment_hash}")
    print(f"manifest            : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
