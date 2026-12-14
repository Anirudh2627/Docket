"""Unit tests for split-manifest completeness checks (synthetic records)."""

from pathlib import Path
from types import SimpleNamespace

from app.evaluation.selection import select_split_records


def _record(document_id: str, *, image: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        document_id=document_id,
        image_path=Path(f"{document_id}.png") if image else None,
    )


def _manifest(*, train: list[str], calibration: list[str] | None = None) -> dict:
    return {
        "splits": {
            "train": train,
            "calibration": calibration or [],
        },
        "excluded": [],
    }


class TestSelectionCompleteness:
    def test_missing_manifest_document_is_reported(self) -> None:
        result = select_split_records(
            ["a", "b"],
            {"a": _record("a")},
            manifest=_manifest(train=["a", "b"]),
        )
        assert [r.document_id for r in result.selected] == ["a"]
        assert result.missing_document_ids == ("b",)
        assert result.unexpected_document_ids == ()

    def test_unexpected_adapter_document_is_reported(self) -> None:
        result = select_split_records(
            ["a"],
            {"a": _record("a"), "extra": _record("extra")},
            manifest=_manifest(train=["a"]),
        )
        assert result.missing_document_ids == ()
        assert result.unexpected_document_ids == ("extra",)

    def test_correctly_matched_documents_are_selected_in_manifest_order(self) -> None:
        result = select_split_records(
            ["b", "a"],
            {"a": _record("a"), "b": _record("b")},
            manifest=_manifest(train=["a", "b"]),
        )
        assert [r.document_id for r in result.selected] == ["b", "a"]
        assert result.missing_document_ids == ()
        assert result.missing_image_ids == ()
        assert result.unexpected_document_ids == ()

    def test_record_in_another_split_is_not_unexpected(self) -> None:
        result = select_split_records(
            ["a"],
            {"a": _record("a"), "b": _record("b")},
            manifest=_manifest(train=["a"], calibration=["b"]),
        )
        assert result.missing_document_ids == ()
        assert result.unexpected_document_ids == ()

    def test_missing_image_is_reported_separately(self) -> None:
        result = select_split_records(
            ["a", "b"],
            {"a": _record("a", image=False), "b": _record("b")},
            manifest=_manifest(train=["a", "b"]),
        )
        assert result.missing_document_ids == ()
        assert result.missing_image_ids == ("a",)
        assert result.unexpected_document_ids == ()

    def test_unlisted_image_less_record_is_not_unexpected(self) -> None:
        result = select_split_records(
            ["a"],
            {"a": _record("a"), "no_image": _record("no_image", image=False)},
            manifest=_manifest(train=["a"]),
        )
        assert result.unexpected_document_ids == ()
