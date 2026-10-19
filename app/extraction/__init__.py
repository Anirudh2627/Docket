"""Structured field extraction backends (replaceable via ExtractionBackend)."""

from app.extraction.base import ExtractionBackend, ExtractionOutput, get_extractor

__all__ = ["ExtractionBackend", "ExtractionOutput", "get_extractor"]
