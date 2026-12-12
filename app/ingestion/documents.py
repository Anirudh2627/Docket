"""Document ingestion: validation and page-image rendering.

Responsibilities (Milestone 2 pipeline steps 1-3):

1. Validate the input file: existence, size limit, actual content type
   (magic bytes / Pillow format detection — never the file extension), and
   basic readability.
2. Render PDFs to page images with `pypdfium2` (Apache/BSD licensed, CPU
   only, no system binaries). Single images pass through by reference.
3. Produce an :class:`IngestedDocument` with a deterministic document id,
   content hash, page image paths and timings.

Pages are rendered one at a time and written to the caller-provided work
directory; nothing large is kept in memory (16 GB RAM budget). All failures
raise :class:`IngestionError` — an unreadable document is never converted
into an "empty but successful" result downstream.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.common.hashing import file_sha256

__all__ = [
    "IngestedDocument",
    "IngestionError",
    "IngestionLimits",
    "ingest_document",
    "make_file_document_id",
]

PDF_MAGIC = b"%PDF-"

#: Pillow format names accepted as single-image documents.
ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "TIFF", "BMP", "WEBP"})

_UNSAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_.\-]")


class IngestionError(Exception):
    """Raised for every rejected or unreadable input (explicit failures)."""

    def __init__(self, reason: str, path: Path | None = None):
        self.reason = reason
        self.path = path
        super().__init__(f"{reason}" + (f": {path}" if path else ""))


@dataclass(frozen=True)
class IngestionLimits:
    """Validation limits. Inference-time configuration, kept separate from
    anything model-related."""

    max_file_size_bytes: int = 25 * 1024 * 1024
    max_pages: int = 10
    render_dpi: int = 200

    def validate(self) -> None:
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be > 0")
        if self.max_pages <= 0:
            raise ValueError("max_pages must be > 0")
        if not (50 <= self.render_dpi <= 1200):
            raise ValueError("render_dpi must be within [50, 1200]")


@dataclass(frozen=True)
class IngestedDocument:
    document_id: str
    source_path: Path
    source_sha256: str
    kind: Literal["image", "pdf"]
    file_size_bytes: int
    page_count: int
    #: Rendered page PNGs (PDF) or the source file itself (single image).
    page_image_paths: tuple[Path, ...]
    #: (width, height) pixels per page.
    page_sizes: tuple[tuple[int, int], ...]
    warnings: tuple[str, ...]
    ingest_duration_ms: float


def make_file_document_id(path: Path, sha256: str) -> str:
    """Deterministic, pattern-safe id: file:<sanitized-stem>:<sha12>."""
    stem = _UNSAFE_ID_CHARS.sub("_", path.stem)[:40] or "document"
    return f"file:{stem}:{sha256[:12]}"


def _detect_kind(path: Path) -> Literal["image", "pdf"]:
    try:
        with open(path, "rb") as f:
            head = f.read(5)
    except OSError as e:
        raise IngestionError("unreadable_file", path) from e
    if head.startswith(PDF_MAGIC):
        return "pdf"
    # Let Pillow identify images by content, not extension.
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as im:
            fmt = im.format
    except (UnidentifiedImageError, OSError) as e:
        raise IngestionError("unsupported_or_unreadable_file", path) from e
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise IngestionError(f"unsupported_image_format:{fmt}", path)
    return "image"


def _ingest_image(
    path: Path, doc_id: str, sha: str, size_bytes: int, t0: float
) -> IngestedDocument:
    from PIL import Image

    # verify() catches truncation/corruption; it invalidates the object, so
    # the image is re-opened afterwards for metadata.
    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as im:
            width, height = im.size
    except Exception as e:  # PIL raises a variety of concrete exceptions
        raise IngestionError("corrupt_image", path) from e
    return IngestedDocument(
        document_id=doc_id,
        source_path=path,
        source_sha256=sha,
        kind="image",
        file_size_bytes=size_bytes,
        page_count=1,
        page_image_paths=(path,),
        page_sizes=((width, height),),
        warnings=(),
        ingest_duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _ingest_pdf(
    path: Path, doc_id: str, sha: str, size_bytes: int, limits: IngestionLimits,
    work_dir: Path, t0: float,
) -> IngestedDocument:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as e:
        raise IngestionError("corrupt_or_unreadable_pdf", path) from e
    try:
        n_pages = len(pdf)
        if n_pages == 0:
            raise IngestionError("pdf_has_no_pages", path)
        if n_pages > limits.max_pages:
            raise IngestionError(
                f"page_limit_exceeded:{n_pages}>{limits.max_pages}", path
            )
        work_dir.mkdir(parents=True, exist_ok=True)
        page_paths: list[Path] = []
        page_sizes: list[tuple[int, int]] = []
        scale = limits.render_dpi / 72.0
        try:
            for i in range(n_pages):
                page = pdf[i]
                try:
                    bitmap = None
                    try:
                        bitmap = page.render(scale=scale)
                        pil = bitmap.to_pil()
                        page_sizes.append((pil.width, pil.height))
                        # Document ids contain ':' (file:stem:sha12); that is not
                        # a legal filename character on Windows.
                        safe_stem = _UNSAFE_ID_CHARS.sub("_", doc_id)
                        out = work_dir / f"{safe_stem}_page{i:03d}.png"
                        pil.save(out, format="PNG")
                        page_paths.append(out)
                    except Exception as e:
                        # A render/save failure is an explicit ingestion error.
                        raise IngestionError(
                            f"pdf_render_failed:page{i}:{type(e).__name__}", path
                        ) from e
                    finally:
                        if bitmap is not None:
                            bitmap.close()
                finally:
                    page.close()
        except Exception:
            # Remove any pages already written; never leave partial artifacts.
            for p in page_paths:
                try:
                    p.unlink()
                except OSError:
                    pass
            raise
    finally:
        pdf.close()
    return IngestedDocument(
        document_id=doc_id,
        source_path=path,
        source_sha256=sha,
        kind="pdf",
        file_size_bytes=size_bytes,
        page_count=n_pages,
        page_image_paths=tuple(page_paths),
        page_sizes=tuple(page_sizes),
        warnings=(),
        ingest_duration_ms=(time.perf_counter() - t0) * 1000,
    )


def ingest_document(
    path: Path | str,
    work_dir: Path | str,
    *,
    limits: IngestionLimits | None = None,
) -> IngestedDocument:
    """Validate and render one input file into page images.

    ``work_dir`` receives rendered PDF pages; for single images the source
    file is referenced read-only (no copy). Raises :class:`IngestionError`
    with an explicit reason for every rejection.
    """
    t0 = time.perf_counter()
    limits = limits or IngestionLimits()
    limits.validate()
    path = Path(path).expanduser()
    if not path.exists():
        raise IngestionError("not_found", path)
    if not path.is_file():
        raise IngestionError("not_a_file", path)

    size_bytes = path.stat().st_size
    if size_bytes > limits.max_file_size_bytes:
        raise IngestionError(
            f"file_too_large:{size_bytes}>{limits.max_file_size_bytes}", path
        )
    if size_bytes == 0:
        raise IngestionError("empty_file", path)

    sha = file_sha256(path)
    doc_id = make_file_document_id(path, sha)
    kind = _detect_kind(path)
    if kind == "image":
        return _ingest_image(path, doc_id, sha, size_bytes, t0)
    return _ingest_pdf(path, doc_id, sha, size_bytes, limits, Path(work_dir), t0)
