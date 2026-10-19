"""Reproducible dataset split generation.

Guarantees (all unit-tested in tests/unit/test_splits.py):

1. **Determinism**: identical (candidates, seed, proportions) -> identical
   assignment. Group keys are sorted before the seeded shuffle, so input
   ordering never matters.
2. **No leakage**: every document lands in exactly one split; documents
   sharing a ``group_id`` (multi-page docs) always land together; documents
   sharing a ``duplicate_key`` (byte-identical content) are deduplicated —
   only the first by sorted document_id is kept, the rest are recorded as
   exclusions with ``duplicate_of`` pointing at the kept document.
3. **Auditability**: the manifest records the seed, proportions, dataset
   identity, exclusion list, and a sha256 over the full id list, so an
   evaluator can verify *which* documents a result was computed on.

The final test split must never be used to train the confidence estimator or
tune routing thresholds (Milestone 5/6 enforce this separately; the split
identifiers recorded here are what makes that enforceable).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_PROPORTIONS",
    "MANIFEST_SCHEMA_VERSION",
    "SplitAssignment",
    "SplitCandidate",
    "SplitConfig",
    "assign_splits",
    "load_manifest",
    "write_manifest",
]

MANIFEST_SCHEMA_VERSION = "docket-split-manifest/1.0"

DEFAULT_PROPORTIONS: dict[str, float] = {
    "train": 0.60,
    "calibration": 0.15,
    "validation": 0.10,
    "test": 0.15,
}

DEFAULT_SEED = 42

_SPLIT_NAME_PATTERN_CHARS = set("abcdefghijklmnopqrstuvwxyz_")


@dataclass(frozen=True)
class SplitCandidate:
    """One document offered to the split generator."""

    document_id: str
    #: Documents in the same group are always assigned to the same split.
    group_id: str | None = None
    #: Content hash for duplicate detection (e.g. sha256 of image bytes).
    duplicate_key: str | None = None


@dataclass(frozen=True)
class ExcludedRecord:
    document_id: str
    reason: str
    duplicate_of: str | None = None


@dataclass(frozen=True)
class SplitConfig:
    seed: int = DEFAULT_SEED
    proportions: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PROPORTIONS))

    def validate(self) -> None:
        if not self.proportions:
            raise ValueError("proportions must not be empty")
        for name, p in self.proportions.items():
            if not name or not set(name) <= _SPLIT_NAME_PATTERN_CHARS:
                raise ValueError(f"invalid split name: {name!r}")
            if p <= 0:
                raise ValueError(f"proportion for {name!r} must be > 0, got {p}")
        total = sum(self.proportions.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"proportions must sum to 1.0, got {total}")
        if "train" not in self.proportions or "test" not in self.proportions:
            raise ValueError("splits must include at least 'train' and 'test'")


@dataclass(frozen=True)
class SplitAssignment:
    splits: dict[str, list[str]]
    excluded: list[ExcludedRecord]
    config: SplitConfig
    #: sha256 over all candidate ids considered (kept + excluded), sorted.
    candidate_ids_hash: str
    #: sha256 over the kept ids, sorted — identifies the assignment content.
    assignment_hash: str
    n_groups: int

    def to_manifest_dict(
        self,
        *,
        dataset: str,
        dataset_version: str | None = None,
        dataset_license: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        counts = {name: len(ids) for name, ids in self.splits.items()}
        return {
            "manifest_version": MANIFEST_SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "dataset": dataset,
            "dataset_version": dataset_version,
            "dataset_license": dataset_license,
            "seed": self.config.seed,
            "proportions": dict(self.config.proportions),
            "method": "sorted-group-keys + random.Random(seed).sample, contiguous slices",
            "counts": counts,
            "n_groups": self.n_groups,
            "n_excluded": len(self.excluded),
            "candidate_ids_hash": self.candidate_ids_hash,
            "assignment_hash": self.assignment_hash,
            "excluded": [
                {
                    "document_id": e.document_id,
                    "reason": e.reason,
                    "duplicate_of": e.duplicate_of,
                }
                for e in self.excluded
            ],
            "splits": {name: list(ids) for name, ids in self.splits.items()},
            "extra": extra or {},
        }


def _sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def _largest_remainder_counts(proportions: dict[str, float], n: int) -> dict[str, int]:
    """Integer counts per split summing exactly to n (largest remainder)."""
    raw = {name: p * n for name, p in proportions.items()}
    floors = {name: int(v) for name, v in raw.items()}
    remainder = n - sum(floors.values())
    # Deterministic tie-break: split name order as listed in proportions.
    order = sorted(proportions, key=lambda name: (-(raw[name] - floors[name]), name))
    for name in order[:remainder]:
        floors[name] += 1
    return floors


def assign_splits(
    candidates: list[SplitCandidate] | tuple[SplitCandidate, ...],
    config: SplitConfig | None = None,
) -> SplitAssignment:
    """Deterministically assign candidates to splits (see module docstring)."""
    config = config or SplitConfig()
    config.validate()
    if not candidates:
        raise ValueError("no split candidates provided")

    all_ids = [c.document_id for c in candidates]
    if len(set(all_ids)) != len(all_ids):
        dupes = sorted({i for i in all_ids if all_ids.count(i) > 1})
        raise ValueError(f"duplicate document_id among candidates: {dupes[:5]}")

    # 1. Deduplicate by content key (deterministic: sorted by document_id).
    ordered = sorted(candidates, key=lambda c: c.document_id)
    kept: list[SplitCandidate] = []
    excluded: list[ExcludedRecord] = []
    seen_keys: dict[str, str] = {}
    for cand in ordered:
        if cand.duplicate_key is not None:
            previous = seen_keys.get(cand.duplicate_key)
            if previous is not None:
                excluded.append(
                    ExcludedRecord(
                        document_id=cand.document_id,
                        reason="duplicate_content",
                        duplicate_of=previous,
                    )
                )
                continue
            seen_keys[cand.duplicate_key] = cand.document_id
        kept.append(cand)

    # 2. Group (multi-page documents stay together).
    groups: dict[str, list[str]] = defaultdict(list)
    for cand in kept:
        groups[cand.group_id or cand.document_id].append(cand.document_id)
    group_keys = sorted(groups)

    # 3. Seeded shuffle of group keys, contiguous slices per split.
    rng = random.Random(config.seed)
    shuffled = rng.sample(group_keys, len(group_keys))
    counts = _largest_remainder_counts(config.proportions, len(shuffled))

    splits: dict[str, list[str]] = {}
    cursor = 0
    for name in config.proportions:  # declaration order = slice order
        take = counts[name]
        chunk = shuffled[cursor : cursor + take]
        cursor += take
        ids = sorted(doc_id for gk in chunk for doc_id in groups[gk])
        splits[name] = ids
    assert cursor == len(shuffled)

    # 4. Invariants (defensive; also directly unit-tested).
    flat = [i for ids in splits.values() for i in ids]
    if len(flat) != len(set(flat)):
        raise AssertionError("split leakage detected: document in multiple splits")
    if set(flat) != {c.document_id for c in kept}:
        raise AssertionError("not every kept candidate was assigned")

    return SplitAssignment(
        splits=splits,
        excluded=excluded,
        config=config,
        candidate_ids_hash=_sha256_lines(all_ids),
        assignment_hash=_sha256_lines(flat),
        n_groups=len(group_keys),
    )


def write_manifest(assignment: SplitAssignment, path: Path | str, **manifest_kwargs: Any) -> Path:
    """Write the manifest JSON (creating parent directories)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = assignment.to_manifest_dict(**manifest_kwargs)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def load_manifest(path: Path | str) -> dict[str, Any]:
    """Load and minimally validate a split manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("manifest_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"not a {MANIFEST_SCHEMA_VERSION} manifest: {path}")
    for key in ("splits", "seed", "proportions", "assignment_hash", "dataset"):
        if key not in data:
            raise ValueError(f"manifest missing required key {key!r}: {path}")
    return data
