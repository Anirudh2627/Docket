"""Integrity checks for the committed historical SROIE split manifest.

These tests need no dataset: the manifest stores ids and hashes only. They
guard the canonical serialization (sorted ids joined by newlines) and fail if
anyone edits a split, a count, or an exclusion silently.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "experiments" / "splits" / "sroie_v1.manifest.json"

HISTORICAL_ASSIGNMENT_HASH = (
    "613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2"
)
HISTORICAL_CANDIDATE_HASH = (
    "2fbeb2436013169b08c4e822bd0bfc46ba0ff28410b11f8522d2c8b72a6b9bd6"
)
HISTORICAL_COUNTS = {
    "train": 373,
    "calibration": 93,
    "validation": 62,
    "test": 93,
}


def _load() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _sha256_lines(ids: list[str]) -> str:
    """The canonical serialization used by app.ingestion.splits."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def test_manifest_is_committed_and_well_formed() -> None:
    m = _load()
    assert m["manifest_version"] == "docket-split-manifest/1.0"
    assert m["dataset"] == "sroie"
    assert m["dataset_version"] == "icdar2019"
    assert m["seed"] == 42
    assert m["proportions"] == {
        "train": 0.6,
        "calibration": 0.15,
        "validation": 0.1,
        "test": 0.15,
    }
    assert m["extra"]["adapter"] == "SroieAdapter"
    assert m["extra"]["records_loaded"] == 626
    assert m["extra"]["excluded_missing_image"] == []


def test_counts_match_the_historical_manifest() -> None:
    m = _load()
    assert m["counts"] == HISTORICAL_COUNTS
    assert {name: len(ids) for name, ids in m["splits"].items()} == HISTORICAL_COUNTS
    assert sum(HISTORICAL_COUNTS.values()) == 621
    assert m["n_groups"] == 621
    assert m["n_excluded"] == 5


def test_assignment_hash_recomputes_to_the_historical_value() -> None:
    m = _load()
    kept = sorted(doc_id for ids in m["splits"].values() for doc_id in ids)
    assert m["assignment_hash"] == HISTORICAL_ASSIGNMENT_HASH
    assert _sha256_lines(kept) == HISTORICAL_ASSIGNMENT_HASH


def test_candidate_hash_recomputes_from_kept_plus_excluded() -> None:
    m = _load()
    kept = [doc_id for ids in m["splits"].values() for doc_id in ids]
    excluded = [entry["document_id"] for entry in m["excluded"]]
    assert m["candidate_ids_hash"] == HISTORICAL_CANDIDATE_HASH
    assert _sha256_lines(kept + excluded) == HISTORICAL_CANDIDATE_HASH


def test_splits_are_disjoint_and_complete() -> None:
    m = _load()
    flat = [doc_id for ids in m["splits"].values() for doc_id in ids]
    assert len(flat) == len(set(flat)) == 621
    kept = set(flat)
    # Excluded documents never appear in a split, so no test leakage.
    for entry in m["excluded"]:
        assert entry["document_id"] not in kept
    # Every split is non-empty and the required four splits exist.
    assert set(m["splits"]) == set(HISTORICAL_COUNTS)
    assert all(m["splits"][name] for name in HISTORICAL_COUNTS)


def test_duplicate_exclusions_point_at_a_kept_document() -> None:
    m = _load()
    kept = {doc_id for ids in m["splits"].values() for doc_id in ids}
    assert m["n_excluded"] == len(m["excluded"]) == 5
    for entry in m["excluded"]:
        assert entry["reason"] == "duplicate_content"
        assert entry["duplicate_of"] in kept
        assert entry["duplicate_of"] != entry["document_id"]


def test_regeneration_is_deterministic_for_the_recorded_inputs() -> None:
    """Same candidates + seed + proportions must give the same assignment."""
    from app.ingestion.splits import SplitCandidate, SplitConfig, assign_splits

    m = _load()
    kept = [doc_id for ids in m["splits"].values() for doc_id in ids]
    assignment = assign_splits(
        [SplitCandidate(document_id=doc_id) for doc_id in kept],
        SplitConfig(seed=m["seed"], proportions=dict(m["proportions"])),
    )
    # With duplicate_key=None every document is its own group; ids sort the same,
    # so the assignment is a pure function of (ids, seed, proportions).
    assert assignment.assignment_hash == m["assignment_hash"]
    assert assignment.splits == m["splits"]
