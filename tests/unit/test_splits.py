"""Unit tests for split generation: determinism, dedup, leakage, manifests."""

import json

import pytest

from app.ingestion.splits import (
    DEFAULT_PROPORTIONS,
    DEFAULT_SEED,
    MANIFEST_SCHEMA_VERSION,
    SplitCandidate,
    SplitConfig,
    assign_splits,
    load_manifest,
    write_manifest,
)


def make_candidates(n: int) -> list[SplitCandidate]:
    return [SplitCandidate(document_id=f"doc:{i:04d}") for i in range(n)]


class TestDeterminism:
    def test_same_seed_same_result(self):
        cands = make_candidates(100)
        a1 = assign_splits(cands, SplitConfig(seed=7))
        a2 = assign_splits(cands, SplitConfig(seed=7))
        assert a1.splits == a2.splits
        assert a1.assignment_hash == a2.assignment_hash

    def test_input_order_does_not_matter(self):
        cands = make_candidates(50)
        a1 = assign_splits(cands, SplitConfig(seed=3))
        a2 = assign_splits(list(reversed(cands)), SplitConfig(seed=3))
        assert a1.splits == a2.splits

    def test_different_seed_differs(self):
        cands = make_candidates(200)
        a1 = assign_splits(cands, SplitConfig(seed=1))
        a2 = assign_splits(cands, SplitConfig(seed=2))
        assert a1.splits != a2.splits

    def test_hashes_stable(self):
        cands = make_candidates(20)
        a = assign_splits(cands, SplitConfig(seed=DEFAULT_SEED))
        assert len(a.candidate_ids_hash) == 64 and len(a.assignment_hash) == 64
        b = assign_splits(list(reversed(cands)), SplitConfig(seed=DEFAULT_SEED))
        assert a.candidate_ids_hash == b.candidate_ids_hash


class TestSplitProperties:
    def test_proportions_respected(self):
        cands = make_candidates(100)
        a = assign_splits(cands, SplitConfig(seed=5, proportions=dict(DEFAULT_PROPORTIONS)))
        assert {k: len(v) for k, v in a.splits.items()} == {
            "train": 60, "calibration": 15, "validation": 10, "test": 15,
        }

    def test_uneven_sizes_largest_remainder(self):
        cands = make_candidates(10)  # 0.15*10 = 1.5 etc.
        a = assign_splits(cands, SplitConfig(seed=5))
        assert sum(len(v) for v in a.splits.values()) == 10

    def test_disjoint_and_complete(self):
        cands = make_candidates(77)
        a = assign_splits(cands, SplitConfig(seed=9))
        flat = [i for ids in a.splits.values() for i in ids]
        assert len(flat) == len(set(flat)) == 77
        assert set(flat) == {c.document_id for c in cands}

    def test_test_split_nonempty_for_small_inputs(self):
        a = assign_splits(make_candidates(4), SplitConfig(seed=1))
        assert a.splits["test"] and a.splits["train"]

    def test_ids_sorted_within_splits(self):
        a = assign_splits(make_candidates(30), SplitConfig(seed=2))
        for ids in a.splits.values():
            assert ids == sorted(ids)


class TestDeduplication:
    def test_identical_content_kept_once(self):
        cands = [
            SplitCandidate(document_id="doc:b", duplicate_key="samehash"),
            SplitCandidate(document_id="doc:a", duplicate_key="samehash"),
            SplitCandidate(document_id="doc:c", duplicate_key="other"),
        ]
        a = assign_splits(cands, SplitConfig(seed=1))
        flat = [i for ids in a.splits.values() for i in ids]
        # sorted-by-id first wins: doc:a kept, doc:b excluded.
        assert flat == sorted(["doc:a", "doc:c"])
        assert len(a.excluded) == 1
        e = a.excluded[0]
        assert e.document_id == "doc:b" and e.reason == "duplicate_content"
        assert e.duplicate_of == "doc:a"

    def test_no_duplicate_key_no_dedup(self):
        cands = [SplitCandidate(document_id="doc:a"), SplitCandidate(document_id="doc:b")]
        a = assign_splits(cands, SplitConfig(seed=1))
        assert a.excluded == []

    def test_excluded_still_in_candidate_hash(self):
        cands = [
            SplitCandidate(document_id="doc:a", duplicate_key="k"),
            SplitCandidate(document_id="doc:b", duplicate_key="k"),
        ]
        a = assign_splits(cands, SplitConfig(seed=1))
        assert a.candidate_ids_hash != a.assignment_hash


class TestGroups:
    def test_group_members_stay_together(self):
        cands = [
            SplitCandidate(document_id=f"doc:{i}", group_id=f"g{i % 10}") for i in range(40)
        ]
        a = assign_splits(cands, SplitConfig(seed=4))
        assert a.n_groups == 10
        loc = {}
        for name, ids in a.splits.items():
            for i in ids:
                loc[i] = name
        for i in range(40):
            assert loc[f"doc:{i}"] == loc[f"doc:{i % 10}"]

    def test_group_proportions_count_groups_not_docs(self):
        # 10 groups of 4 docs: train gets 6 groups = 24 docs.
        cands = [
            SplitCandidate(document_id=f"doc:{i}", group_id=f"g{i % 10}") for i in range(40)
        ]
        a = assign_splits(cands, SplitConfig(seed=4))
        assert len(a.splits["train"]) == 24


class TestConfigValidation:
    def test_empty_candidates_rejected(self):
        with pytest.raises(ValueError, match="no split candidates"):
            assign_splits([], SplitConfig())

    def test_duplicate_ids_rejected(self):
        with pytest.raises(ValueError, match="duplicate document_id"):
            assign_splits(
                [SplitCandidate(document_id="x"), SplitCandidate(document_id="x")],
                SplitConfig(),
            )

    @pytest.mark.parametrize(
        "props",
        [
            {},
            {"train": 0.5, "test": 0.4},               # sums != 1
            {"train": 0.0, "test": 1.0},               # zero proportion
            {"train": -0.2, "test": 1.2},              # negative
            {"calibration": 0.5, "validation": 0.5},   # no train/test
            {"TRAIN": 0.5, "test": 0.5},               # bad name charset
        ],
    )
    def test_bad_proportions(self, props):
        with pytest.raises(ValueError):
            assign_splits(make_candidates(10), SplitConfig(proportions=props))


class TestManifest:
    def test_roundtrip(self, tmp_path):
        a = assign_splits(make_candidates(25), SplitConfig(seed=11))
        path = write_manifest(
            a,
            tmp_path / "nested" / "manifest.json",
            dataset="sroie",
            dataset_version="icdar2019",
            dataset_license="research use",
            extra={"adapter": "SroieAdapter@0.1.0", "require_image": True},
        )
        m = load_manifest(path)
        assert m["manifest_version"] == MANIFEST_SCHEMA_VERSION
        assert m["dataset"] == "sroie"
        assert m["seed"] == 11
        assert m["counts"] == {k: len(v) for k, v in a.splits.items()}
        assert m["splits"] == a.splits
        assert m["assignment_hash"] == a.assignment_hash
        assert m["candidate_ids_hash"] == a.candidate_ids_hash
        assert m["extra"]["require_image"] is True

    def test_manifest_is_valid_json_file(self, tmp_path):
        a = assign_splits(make_candidates(5), SplitConfig(seed=1))
        path = write_manifest(a, tmp_path / "m.json", dataset="cord")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["dataset"] == "cord"

    def test_load_rejects_foreign_json(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text(json.dumps({"hello": "world"}))
        with pytest.raises(ValueError, match="not a docket-split-manifest"):
            load_manifest(p)

    def test_manifest_excludes_recorded(self, tmp_path):
        cands = [
            SplitCandidate(document_id="doc:a", duplicate_key="k"),
            SplitCandidate(document_id="doc:b", duplicate_key="k"),
        ]
        a = assign_splits(cands, SplitConfig(seed=1))
        m = load_manifest(write_manifest(a, tmp_path / "m.json", dataset="sroie"))
        assert m["n_excluded"] == 1
        assert m["excluded"][0]["duplicate_of"] == "doc:a"
