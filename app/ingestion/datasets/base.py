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
    def _discover_images_by_stem(root: Path) -> dict[str, tuple[Path, ...]]:
        """Map lower-cased image stem -> every matching image path (sorted)."""
        found: dict[str, list[Path]] = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                found.setdefault(path.stem.lower(), []).append(path)
        return {stem: tuple(paths) for stem, paths in found.items()}

    @staticmethod
    def _scope(path: Path, root: Path) -> str:
        """Top-level directory of ``path`` under ``root`` (``""`` at the top)."""
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            return ""
        return parts[0] if len(parts) > 1 else ""

    def _resolve_image(
        self,
        gt_path: Path,
        images: dict[str, tuple[Path, ...]],
        *,
        root: Path,
        report: ScanReport,
    ) -> Path | None:
        """Resolve one image for ``gt_path``; fail closed on ambiguity.

        Exactly one image in the annotation's top-level scope wins. If there
        is no same-scope image, exactly one image in the whole root wins. Any
        other case is ambiguous: no image is attached and the candidates are
        reported. Path order is never used to break a tie.
        """
        candidates = images.get(gt_path.stem.lower(), ())
        if not candidates:
            return None
        scope = self._scope(gt_path, root)
        same_scope = tuple(p for p in candidates if self._scope(p, root) == scope)
        if len(same_scope) == 1:
            return same_scope[0]
        if len(same_scope) > 1:
            report.warnings.append(
                f"ambiguous image stem {gt_path.stem!r}: {len(same_scope)} candidates "
                f"in scope {scope!r}; no image attached: "
                f"{', '.join(str(p) for p in same_scope)}"
            )
            return None
        if len(candidates) == 1:
            return candidates[0]
        report.warnings.append(
            f"ambiguous image stem {gt_path.stem!r}: {len(candidates)} candidates "
            f"with no image in scope {scope!r}; no image attached: "
            f"{', '.join(str(p) for p in candidates)}"
        )
        return None
