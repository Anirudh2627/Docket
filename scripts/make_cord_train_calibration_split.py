"""Create the versioned Sprint 8 train/calibration split manifest.

The frozen Sprint 5 manifest (``reports/sprint5_cord/cord_split_manifest.json``)
is the source of truth for dataset partitions. This script reads
``train_remaining`` (176 documents) and makes a deterministic, document-level
70/30 split:

- ``train``       : 123 documents used to fit the base estimator;
- ``calibration`` : 53 documents used for temperature calibration and
  operating-threshold selection.

The algorithm is a seeded shuffle of sorted document IDs. Every document
lands in exactly one split; fields of one document never cross partitions.
The original manifest is never modified.

Usage:
    python scripts/make_cord_train_calibration_split.py \
        --source-manifest reports/sprint5_cord/cord_split_manifest.json \
        --out reports/sprint8/cord_train_calibration_split_manifest.json \
        --seed 20261223
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ingestion.splits import MANIFEST_SCHEMA_VERSION  # noqa: E402

DEFAULT_SEED = 20261223
DEFAULT_PROPORTIONS = {"train": 0.70, "calibration": 0.30}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def assign_train_calibration(
    document_ids: list[str], *, seed: int, proportions: dict[str, float]
) -> dict[str, list[str]]:
    """Deterministic document-level 70/30 split of sorted IDs."""
    unique = sorted(set(document_ids))
    if len(unique) != len(document_ids):
        raise ValueError("duplicate document IDs in train_remaining")
    if not unique:
        raise ValueError("train_remaining is empty")
    if abs(sum(proportions.values()) - 1.0) > 1e-9:
        raise ValueError("proportions must sum to 1")
    n_train = int(round(proportions["train"] * len(unique)))
    rng = random.Random(seed)
    shuffled = list(unique)
    rng.shuffle(shuffled)
    train = sorted(shuffled[:n_train])
    calibration = sorted(shuffled[n_train:])
    if set(train) & set(calibration):
        raise AssertionError("train/calibration overlap")
    if sorted(train + calibration) != unique:
        raise AssertionError("split does not cover train_remaining")
    return {"train": train, "calibration": calibration}


def build_manifest(
    source_manifest: Path, *, seed: int, proportions: dict[str, float]
) -> dict[str, Any]:
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    if "train_remaining" not in source.get("splits", {}):
        raise ValueError("source manifest has no train_remaining split")
    source_ids = list(source["splits"]["train_remaining"])
    splits = assign_train_calibration(
        source_ids, seed=seed, proportions=proportions
    )
    # Hard guards: never touch dev, validation_remaining or eval, and never
    # use train_remaining documents from another source split.
    forbidden = set()
    for name in ("dev", "validation_remaining", "eval"):
        forbidden |= set(source["splits"].get(name, []))
    used = set(splits["train"]) | set(splits["calibration"])
    if used & forbidden:
        raise AssertionError("split overlaps a protected partition")
    if used != set(source_ids):
        raise AssertionError("split does not equal train_remaining")

    flat = splits["train"] + splits["calibration"]
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": source.get("dataset", "cord"),
        "dataset_version": source.get("dataset_version"),
        "dataset_license": source.get("dataset_license"),
        "seed": seed,
        "proportions": dict(proportions),
        "method": (
            "document-level seeded shuffle (random.Random(seed).shuffle) of "
            "sorted train_remaining document IDs; first round(0.70*n) are "
            "train, the rest calibration"
        ),
        "counts": {name: len(ids) for name, ids in splits.items()},
        "n_groups": len(flat),
        "n_excluded": 0,
        "candidate_ids_hash": sha256_lines(source_ids),
        "assignment_hash": sha256_lines(flat),
        "source_manifest": {
            "path": str(source_manifest).replace("\\", "/"),
            "sha256": sha256_file(source_manifest),
            "assignment_hash": source.get("assignment_hash"),
            "candidate_ids_hash": source.get("candidate_ids_hash"),
            "source_split": "train_remaining",
            "source_split_count": len(source_ids),
        },
        "protected_splits": {
            "dev": len(source["splits"].get("dev", [])),
            "validation_remaining": len(
                source["splits"].get("validation_remaining", [])
            ),
            "eval": len(source["splits"].get("eval", [])),
            "official_test": "sealed; never downloaded or accessed",
        },
        "excluded": [],
        "splits": {name: list(ids) for name, ids in splits.items()},
        "extra": {
            "purpose": (
                "Sprint 8 CORD field-calibration experiment: fit partition "
                "and calibration/threshold partition"
            ),
            "row_grain": ["document_id", "extraction_run_id", "field"],
            "document_level": True,
        },
    }
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("reports/sprint5_cord/cord_split_manifest.json"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("reports/sprint8/cord_train_calibration_split_manifest.json"),
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    manifest = build_manifest(
        args.source_manifest, seed=args.seed, proportions=DEFAULT_PROPORTIONS
    )
    if args.out.exists():
        print(f"ERROR: {args.out} already exists; not overwriting", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {args.out}: "
        + ", ".join(f"{k}={v}" for k, v in manifest["counts"].items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
