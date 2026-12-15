"""Build a CORD v2 manifest that preserves the official splits.

CORD v2 ships 800 train / 100 validation / 100 test receipts. This project
does not download or touch the official test split. The manifest records:

- ``train`` / ``validation``: every downloaded document in its official split;
- ``dev``: a deterministic stride subset of official train, used for error
  analysis and improvement decisions;
- ``eval``: a deterministic stride subset of official validation, frozen
  before evaluation and used as the held-out comparison set;
- ``train_remaining`` / ``validation_remaining``: the rest, kept explicit so
  no document silently disappears.

The stride is ``index = floor(i * n / k)`` over sorted document IDs. It is
deterministic, covers the whole official split, and is recorded here before
any model result is inspected.

Usage:
    python scripts/make_cord_official_manifest.py \
        --root data/raw/cord-v2-local \
        --out reports/sprint5_cord/cord_split_manifest.json \
        --dev-size 24 --eval-size 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ingestion.datasets import get_adapter  # noqa: E402
from app.ingestion.splits import MANIFEST_SCHEMA_VERSION  # noqa: E402

SOURCE_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"


def _sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def _stride_indices(n: int, k: int) -> list[int]:
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    return sorted({int(i * n / k) for i in range(k)})


def build_manifest(
    root: Path,
    *,
    dev_size: int,
    eval_size: int,
    source_revision: str = SOURCE_REVISION,
) -> dict[str, Any]:
    adapter = get_adapter("cord")
    records = adapter.load_all(root)
    by_split: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        official = rec.ground_truth.metadata.extra.get("original_split")
        if official not in ("train", "valid"):
            raise ValueError(
                f"{rec.document_id}: unexpected official split {official!r}; "
                "only downloaded train/validation documents are allowed"
            )
        by_split[official].append(rec.document_id)
    for split in by_split:
        by_split[split].sort()
    train = by_split["train"]
    valid = by_split["valid"]
    if not train or not valid:
        raise ValueError("both official train and validation documents are required")

    dev_idx = _stride_indices(len(train), dev_size)
    eval_idx = _stride_indices(len(valid), eval_size)
    dev = [train[i] for i in dev_idx]
    eval_ids = [valid[i] for i in eval_idx]
    dev_set, eval_set = set(dev), set(eval_ids)
    train_remaining = [d for d in train if d not in dev_set]
    validation_remaining = [d for d in valid if d not in eval_set]
    all_ids = train + valid
    return {
        "manifest_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": "cord",
        "dataset_version": "2.0.0",
        "dataset_license": "CC BY 4.0",
        "source": "https://huggingface.co/datasets/naver-clova-ix/cord-v2",
        "source_revision": source_revision,
        "seed": None,
        "proportions": None,
        "method": (
            "official CORD v2 split membership; dev/eval are deterministic "
            "stride subsets (index = floor(i*n/k) over sorted IDs)"
        ),
        "counts": {
            "train": len(train),
            "validation": len(valid),
            "dev": len(dev),
            "eval": len(eval_ids),
            "train_remaining": len(train_remaining),
            "validation_remaining": len(validation_remaining),
        },
        "n_groups": len(all_ids),
        "n_excluded": 0,
        "candidate_ids_hash": _sha256_lines(all_ids),
        "assignment_hash": _sha256_lines(all_ids),
        "excluded": [],
        "splits": {
            "train": train,
            "validation": valid,
            "dev": dev,
            "eval": eval_ids,
            "train_remaining": train_remaining,
            "validation_remaining": validation_remaining,
        },
        "extra": {
            "official_splits": {"train": len(train), "validation": len(valid)},
            "official_test": "sealed; not downloaded or accessed",
            "dev_indices": dev_idx,
            "eval_indices": eval_idx,
            "dev_sampling": f"floor(i*{len(train)}/{dev_size})",
            "eval_sampling": f"floor(i*{len(valid)}/{eval_size})",
            "note": (
                "dev/eval are subsets of train/validation respectively; "
                "train/validation are convenience aliases for full official "
                "splits and overlap with the subsets by design."
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-size", type=int, default=24)
    ap.add_argument("--eval-size", type=int, default=30)
    ap.add_argument("--source-revision", default=SOURCE_REVISION)
    args = ap.parse_args(argv)
    manifest = build_manifest(
        args.root,
        dev_size=args.dev_size,
        eval_size=args.eval_size,
        source_revision=args.source_revision,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(manifest["counts"], indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
