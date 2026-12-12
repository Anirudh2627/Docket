"""Shared dataset-adapter types.

Adapters turn a dataset's on-disk annotations into Docket's
:class:`~app.common.contracts.ExtractedDocument` ground truth. They never
download data and never touch the network: the caller passes a local root.

Every adapter reports what it scanned (:class:`ScanReport`) so that a run can
record how many annotation files were read, skipped, or left without an image.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from app.common.contracts import ExtractedDocument
from app.common.hashing import file_sha256

__all__ = [
    "IMAGE_SUFFIXES",
    "DatasetAdapter",
    "DatasetInfo",
    "DatasetRecord",
    "ScanReport",
    "file_sha256",
]

#: File suffixes treated as document images when pairing annotations.
IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)


@dataclass(frozen=True)
class DatasetInfo:
    """Identity of one dataset adaptation (recorded in split manifests)."""

    name: str
    version: str
    license: str
    description: str = ""


@dataclass
class DatasetRecord:
    """One annotation paired with its (optional) source image."""

    document_id: str
    ground_truth: ExtractedDocument
    image_path: Path | None
    source_paths: tuple[Path, ...] = ()
    #: Optional grouping key; documents in one group never split apart.
    group_id: str | None = None
    #: Content hash (image bytes) used for duplicate detection.
    duplicate_key: str | None = None


@dataclass
class ScanReport:
    """Counters describing one :meth:`DatasetAdapter.load_all` call."""

    json_gt_files: int = 0
    txt_gt_files: int = 0
    box_files_skipped: int = 0
    other_files_skipped: int = 0
    records: int = 0
    records_missing_image: int = 0
    warnings: list[str] = field(default_factory=list)


class DatasetAdapter(ABC):
    """Base class for dataset adapters."""

    info: DatasetInfo

    def __init__(self) -> None:
        self.last_scan_report: ScanReport | None = None

    @abstractmethod
    def load_all(self, root: Path | str) -> list[DatasetRecord]:
        """Load every annotated record under ``root`` (sorted by id)."""

    def _require_root(self, root: Path | str) -> Path:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"dataset root does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"dataset root is not a directory: {root}")
        return root

    @staticmethod
    def _discover_images(root: Path) -> dict[str, Path]:
        """Map lower-cased file stem -> image path (deterministic first match)."""
        images: dict[str, Path] = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                images.setdefault(path.stem.lower(), path)
        return images
