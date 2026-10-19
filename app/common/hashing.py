"""Content hashing utilities."""

from __future__ import annotations

from pathlib import Path

__all__ = ["file_sha256"]


def file_sha256(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Streaming sha256 of a file (never loads whole files into RAM)."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()
