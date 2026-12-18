"""Configurable image preprocessing for OCR.

Stages are applied in the order given, so experiments can compare one stage at
a time or a small combination. The module only uses Pillow and NumPy; it does
not require OpenCV and never downloads a model.

Implemented stages:
    grayscale    RGB -> 8-bit luminance
    autocontrast stretch contrast with a 1% cutoff
    denoise      3x3 median filter (on the current image)
    upscale      resize by ``upscale_factor`` (LANCZOS)
    threshold    adaptive local-mean threshold (NumPy integral image)
    deskew       small-angle correction by row-projection sharpness

Perspective correction is deliberately not implemented here. Receipt corner
detection without a learned model is unreliable on patterned backgrounds, and
Sprint 5 showed no evidence that perspective was the primary failure. A caller
that has reliable corners can rectify the image before passing it to OCR.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageFilter, ImageOps

__all__ = [
    "PreprocessConfig",
    "STAGES",
    "estimate_skew_angle",
    "preprocess_image",
]

STAGES = frozenset(
    {"grayscale", "autocontrast", "denoise", "upscale", "threshold", "deskew"}
)


@dataclass(frozen=True)
class PreprocessConfig:
    stages: tuple[str, ...] = ()
    upscale_factor: float = 1.5
    threshold_block: int = 31
    threshold_offset: int = 10
    deskew_limit_deg: float = 6.0
    deskew_step_deg: float = 2.0

    def validate(self) -> None:
        unknown = sorted(set(self.stages) - STAGES)
        if unknown:
            raise ValueError(f"unknown preprocessing stages: {unknown}; allowed: {sorted(STAGES)}")
        if not (1.0 <= self.upscale_factor <= 4.0):
            raise ValueError("upscale_factor must be within [1.0, 4.0]")
        if self.threshold_block < 3 or self.threshold_block % 2 == 0:
            raise ValueError("threshold_block must be an odd integer >= 3")
        if self.threshold_offset < 0:
            raise ValueError("threshold_offset must be >= 0")
        if self.deskew_limit_deg < 0 or self.deskew_step_deg <= 0:
            raise ValueError("deskew angle settings must be positive")


def _ensure_gray(image: Image.Image) -> Image.Image:
    return image.convert("L") if image.mode != "L" else image


def _adaptive_threshold(image: Image.Image, block: int, offset: int) -> Image.Image:
    """Local-mean threshold using an integral image (no OpenCV)."""
    import numpy as np

    gray = np.asarray(_ensure_gray(image), dtype=np.int32)
    h, w = gray.shape
    integral = np.zeros((h + 1, w + 1), dtype=np.int64)
    integral[1:, 1:] = gray.cumsum(axis=0).cumsum(axis=1)
    r = block // 2
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - r, 0, h)
    y1 = np.clip(ys + r + 1, 0, h)
    x0 = np.clip(xs - r, 0, w)
    x1 = np.clip(xs + r + 1, 0, w)
    total = (
        integral[y1[:, None], x1[None, :]]
        - integral[y0[:, None], x1[None, :]]
        - integral[y1[:, None], x0[None, :]]
        + integral[y0[:, None], x0[None, :]]
    )
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    local_mean = total / np.maximum(area, 1)
    binary = np.where(gray > local_mean - offset, 255, 0).astype(np.uint8)
    return Image.fromarray(binary, mode="L")


def estimate_skew_angle(
    image: Image.Image,
    *,
    limit_deg: float = 6.0,
    step_deg: float = 2.0,
) -> float:
    """Estimate small skew by maximizing sharpness of horizontal ink projection.

    This is a classic projection-profile heuristic, not a learned model. It is
    only used when the caller explicitly requests the ``deskew`` stage.
    """
    import numpy as np

    gray = _ensure_gray(image)
    gray.thumbnail((700, 700))
    best_angle, best_score = 0.0, -1.0
    n = int(limit_deg / step_deg)
    for i in range(-n, n + 1):
        angle = i * step_deg
        rotated = gray.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        ink = 255 - np.asarray(rotated, dtype=np.float32)
        rows = ink.sum(axis=1)
        score = float(np.square(rows - rows.mean()).sum())
        if score > best_score:
            best_angle, best_score = angle, score
    return best_angle


def preprocess_image(
    image: Image.Image, config: PreprocessConfig | None = None
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply configured stages in order and return ``(image, metadata)``."""
    cfg = config or PreprocessConfig()
    cfg.validate()
    t0 = time.perf_counter()
    out = image
    applied: list[str] = []
    angle: float | None = None
    for stage in cfg.stages:
        if stage == "grayscale":
            out = _ensure_gray(out)
        elif stage == "autocontrast":
            out = ImageOps.autocontrast(_ensure_gray(out), cutoff=1)
        elif stage == "denoise":
            out = _ensure_gray(out).filter(ImageFilter.MedianFilter(size=3))
        elif stage == "upscale":
            w, h = out.size
            out = out.resize(
                (max(1, round(w * cfg.upscale_factor)), max(1, round(h * cfg.upscale_factor))),
                Image.Resampling.LANCZOS,
            )
        elif stage == "threshold":
            out = _adaptive_threshold(out, cfg.threshold_block, cfg.threshold_offset)
        elif stage == "deskew":
            angle = estimate_skew_angle(
                out, limit_deg=cfg.deskew_limit_deg, step_deg=cfg.deskew_step_deg
            )
            if angle:
                out = out.rotate(
                    angle,
                    resample=Image.Resampling.BICUBIC,
                    expand=False,
                    fillcolor=255 if _ensure_gray(out).mode == "L" else (255, 255, 255),
                )
        applied.append(stage)
    meta = {
        "stages": applied,
        "input_size": list(image.size),
        "output_size": list(out.size),
        "output_mode": out.mode,
        "deskew_angle_deg": angle,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    return out, meta
