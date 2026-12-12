"""Local dataset adapters (no network, no downloads).

Registered names are looked up case-insensitively. Raw datasets live outside
Git; these adapters only read a caller-provided local root.
"""

from __future__ import annotations

from app.ingestion.datasets.base import (
    DatasetAdapter,
    DatasetInfo,
    DatasetRecord,
    ScanReport,
    file_sha256,
)
from app.ingestion.datasets.cord import CordAdapter
from app.ingestion.datasets.sroie import SroieAdapter

__all__ = [
    "CordAdapter",
    "DatasetAdapter",
    "DatasetInfo",
    "DatasetRecord",
    "ScanReport",
    "SroieAdapter",
    "file_sha256",
    "get_adapter",
]

_ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "sroie": SroieAdapter,
    "cord": CordAdapter,
}


def get_adapter(name: str) -> DatasetAdapter:
    """Return a fresh adapter for a registered dataset name."""
    key = (name or "").strip().lower()
    try:
        cls = _ADAPTERS[key]
    except KeyError:
        raise ValueError(
            f"unknown dataset {name!r}; registered datasets: {sorted(_ADAPTERS)}"
        ) from None
    return cls()
