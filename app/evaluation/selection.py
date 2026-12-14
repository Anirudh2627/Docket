"""Split-manifest completeness checks for evaluation runs.

The manifest is the authority for which documents a run must cover. The
adapter output is checked against it before any inference:

- a manifest document missing from adapter output is a hard error;
- an image-backed adapter document absent from the whole manifest is also a
  hard error;
- a present document without an image is reported separately and evaluated
  as a pipeline failure, so it is never silently discarded.

Records without images that are absent from the manifest are ignored: they
cannot be evaluated, and split generation excludes them from candidates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.ingestion.datasets.base import DatasetRecord

__all__ = ["SplitSelection", "select_split_records"]


@dataclass(frozen=True)
class SplitSelection:
    """One split's records plus explicit completeness problems."""

    selected: tuple[DatasetRecord, ...]
    missing_document_ids: tuple[str, ...]
    missing_image_ids: tuple[str, ...]
    unexpected_document_ids: tuple[str, ...]


def _manifest_document_ids(manifest: Mapping[str, Any]) -> set[str]:
    ids = {doc_id for ids in manifest["splits"].values() for doc_id in ids}
    for entry in manifest.get("excluded", []):
        doc_id = entry.get("document_id") if isinstance(entry, dict) else None
        if doc_id:
            ids.add(doc_id)
    return ids


def select_split_records(
    split_ids: list[str] | tuple[str, ...],
    records: Mapping[str, DatasetRecord],
    *,
    manifest: Mapping[str, Any],
) -> SplitSelection:
    """Select split records in manifest order and report integrity gaps."""
    ordered_ids = tuple(split_ids)
    missing = tuple(sorted(doc_id for doc_id in ordered_ids if doc_id not in records))
    selected = tuple(records[doc_id] for doc_id in ordered_ids if doc_id in records)
    missing_images = tuple(
        record.document_id for record in selected if record.image_path is None
    )
    known_ids = _manifest_document_ids(manifest)
    unexpected = tuple(
        sorted(
            doc_id
            for doc_id, record in records.items()
            if record.image_path is not None and doc_id not in known_ids
        )
    )
    return SplitSelection(
        selected=selected,
        missing_document_ids=missing,
        missing_image_ids=missing_images,
        unexpected_document_ids=unexpected,
    )
