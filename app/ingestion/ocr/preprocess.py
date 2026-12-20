"""Configurable image preprocessing and runtime-only OCR candidate selection.

Stages are applied in the order given, so experiments can compare one stage at
a time or a small combination. The module only uses Pillow and NumPy; it does
not require OpenCV and never downloads a model.

Implemented stages:
    grayscale     RGB -> 8-bit luminance
    autocontrast  stretch contrast with a 1% cutoff
    denoise       3x3 median filter (on the current image)
    upscale       resize by ``upscale_factor`` (LANCZOS)
    threshold     adaptive local-mean threshold (NumPy integral image)
    deskew        small-angle correction by row-projection sharpness
    orientation   90-degree correction only when the image is clearly landscape
    crop_receipt  crop a reliable dark-ink receipt region with a small margin

Candidate selection runs several preprocessing variants through OCR and picks
one from runtime-only signals (text confidence, meaningful lines, alphanumeric
ratio, amount/date-like tokens, duplicates, empty output). Ground-truth text is
never an input. The quality score is a heuristic, not a probability that an
extraction is correct.

Perspective correction is deliberately not implemented here. Receipt corner
detection without a learned model is unreliable on patterned backgrounds, and
Sprint 5 showed no evidence that perspective was the primary failure.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageFilter, ImageOps

__all__ = [
    "CandidateVariant",
    "DEFAULT_CANDIDATES",
    "PreprocessConfig",
    "STAGES",
    "candidate_variants",
    "detect_receipt_region",
    "estimate_orientation",
    "estimate_skew_angle",
    "map_box_to_source",
    "ocr_quality_signals",
    "preprocess_image",
    "quality_score",
]

STAGES = frozenset(
    {
        "grayscale",
        "autocontrast",
        "denoise",
        "upscale",
        "threshold",
        "deskew",
        "orientation",
        "crop_receipt",
    }
)

_AMOUNT_LIKE_RE = re.compile(r"\d[\d.,]*\d|\b\d+\b")
_DATE_LIKE_RE = re.compile(
    r"\d{4}[./-]\d{1,2}[./-]\d{1,2}"
    r"|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{1,2}\s+[a-z]{3,9}\.?\s+\d{2,4}"
    r"|(?<!\d)\d{8}(?!\d)",
    re.IGNORECASE,
)
_ALLOWED_NOISE_CHARS = frozenset(" .,:;/-+()[]{}%&=#*!?'\"")


@dataclass(frozen=True)
class PreprocessConfig:
    stages: tuple[str, ...] = ()
    upscale_factor: float = 1.5
    threshold_block: int = 31
    threshold_offset: int = 10
    deskew_limit_deg: float = 6.0
    deskew_step_deg: float = 2.0
    crop_margin_ratio: float = 0.02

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
        if not (0.0 <= self.crop_margin_ratio <= 0.25):
            raise ValueError("crop_margin_ratio must be within [0, 0.25]")


@dataclass(frozen=True)
class CandidateVariant:
    """One candidate OCR input: a name plus its preprocessing config."""

    name: str
    config: PreprocessConfig


def candidate_variants() -> tuple[CandidateVariant, ...]:
    """Small, fixed candidate set used by runtime selection.

    It deliberately excludes deskew (hurt CORD development results) and
    denoise (lost text). Order is the deterministic tie-break preference;
    the original image wins unless another candidate scores higher.
    """
    return (
        CandidateVariant("original", PreprocessConfig(stages=())),
        CandidateVariant(
            "autocontrast",
            PreprocessConfig(stages=("grayscale", "autocontrast")),
        ),
        CandidateVariant(
            "threshold",
            PreprocessConfig(stages=("grayscale", "threshold")),
        ),
        CandidateVariant(
            "upscale",
            PreprocessConfig(stages=("grayscale", "upscale"), upscale_factor=1.5),
        ),
    )


DEFAULT_CANDIDATES = candidate_variants()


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


def estimate_orientation(image: Image.Image) -> int:
    """Return 90 when the image is clearly landscape (likely rotated receipt).

    This is a conservative aspect-ratio heuristic only; it never guesses 180
    or 270 degrees because those cannot be detected reliably without text.
    """
    width, height = image.size
    if width > height * 1.15:
        return 90
    return 0


def detect_receipt_region(
    image: Image.Image, *, margin_ratio: float = 0.02
) -> tuple[int, int, int, int] | None:
    """Detect a reliable dark-ink receipt region as ``(left, top, right, bottom)``.

    Returns ``None`` when the image is already tightly framed, the ink mask is
    implausibly small/large, or cropping would cut a substantial part of the
    image. Only high-contrast foreground on a reasonably uniform border is
    considered reliable.
    """
    import numpy as np

    gray = np.asarray(_ensure_gray(image), dtype=np.int16)
    h, w = gray.shape
    if h < 20 or w < 20:
        return None
    border = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    )
    background = float(np.median(border))
    contrast = float(np.percentile(border, 90) - np.percentile(border, 10))
    if contrast > 45:  # border already busy: region detection is unreliable
        return None
    ink = np.abs(gray - background) > 25
    fraction = float(ink.mean())
    if fraction < 0.005 or fraction > 0.85:
        return None
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    margin_y = max(2, round(h * margin_ratio))
    margin_x = max(2, round(w * margin_ratio))
    left = max(0, int(cols[0]) - margin_x)
    right = min(w, int(cols[-1]) + 1 + margin_x)
    top = max(0, int(rows[0]) - margin_y)
    bottom = min(h, int(rows[-1]) + 1 + margin_y)
    if (right - left) < w * 0.3 or (bottom - top) < h * 0.3:
        return None
    removed = 1.0 - ((right - left) * (bottom - top)) / (w * h)
    if removed < 0.05:
        return None
    return left, top, right, bottom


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
    """Apply configured stages in order and return ``(image, metadata)``.

    ``metadata`` records the operations needed to map OCR boxes back to the
    source image. When ``deskew`` is applied, coordinate mapping is marked as
    processed-space only because a rotated crop cannot be inverted safely.
    """
    cfg = config or PreprocessConfig()
    cfg.validate()
    t0 = time.perf_counter()
    out = image
    applied: list[str] = []
    angle: float | None = None
    ops: list[dict[str, Any]] = []
    crop_box: tuple[int, int, int, int] | None = None
    rotation_deg = 0
    for stage in cfg.stages:
        if stage == "grayscale":
            out = _ensure_gray(out)
        elif stage == "autocontrast":
            out = ImageOps.autocontrast(_ensure_gray(out), cutoff=1)
        elif stage == "denoise":
            out = _ensure_gray(out).filter(ImageFilter.MedianFilter(size=3))
        elif stage == "upscale":
            w, h = out.size
            factor = cfg.upscale_factor
            out = out.resize(
                (max(1, round(w * factor)), max(1, round(h * factor))),
                Image.Resampling.LANCZOS,
            )
            ops.append({"op": "scale", "factor": factor})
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
        elif stage == "orientation":
            deg = estimate_orientation(out)
            if deg:
                old_w, old_h = out.size
                out = out.rotate(-deg, expand=True)
                rotation_deg = deg
                ops.append(
                    {
                        "op": "rotate90",
                        "clockwise": True,
                        "old_size": [old_w, old_h],
                        "new_size": list(out.size),
                    }
                )
        elif stage == "crop_receipt":
            box = detect_receipt_region(out, margin_ratio=cfg.crop_margin_ratio)
            if box is not None:
                crop_box = box
                ops.append({"op": "crop", "box": list(box)})
                out = out.crop(box)
        applied.append(stage)
    meta = {
        "stages": applied,
        "input_size": list(image.size),
        "output_size": list(out.size),
        "output_mode": out.mode,
        "deskew_angle_deg": angle,
        "rotation_deg": rotation_deg,
        "crop_box": list(crop_box) if crop_box else None,
        "ops": ops,
        "coordinate_mapping": "processed" if "deskew" in applied and angle else "source",
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    return out, meta


def map_box_to_source(
    box: tuple[float, float, float, float], meta: dict[str, Any]
) -> tuple[float, float, float, float]:
    """Map a pixel box in processed coordinates back to source coordinates.

    Supports crop, scale and 90-degree orientation stages. Deskew mapping is
    intentionally skipped (identity) and recorded via ``coordinate_mapping``.
    """
    left, top, right, bottom = box
    if meta.get("coordinate_mapping") == "processed":
        return box
    for op in reversed(meta.get("ops") or []):
        kind = op.get("op")
        if kind == "scale":
            factor = float(op.get("factor", 1.0)) or 1.0
            left, top, right, bottom = (v / factor for v in (left, top, right, bottom))
        elif kind == "crop":
            cx0, cy0, _cx1, _cy1 = op["box"]
            left, top, right, bottom = left + cx0, top + cy0, right + cx0, bottom + cy0
        elif kind == "rotate90":
            old_w, old_h = op["old_size"]
            # PIL rotate(-90, expand=True): old(x, y) -> new(old_h - 1 - y, x).
            x0, y0, x1, y1 = left, top, right, bottom
            left = y0
            top = old_h - x1
            right = y1
            bottom = old_h - x0
            left, top, right, bottom = (
                max(0.0, left),
                max(0.0, top),
                min(float(old_w), right),
                min(float(old_h), bottom),
            )
    return left, top, right, bottom


def ocr_quality_signals(page: Any) -> dict[str, Any]:
    """Runtime-only quality signals for one OCR page (no ground truth).

    Every value is measured from the OCR output itself. ``quality_score`` is
    a documented heuristic for choosing among candidate images; it is NOT a
    probability of extraction correctness.
    """
    lines = list(page.lines)
    texts = [str(line.text or "") for line in lines]
    joined = " ".join(texts)
    chars = len(joined)
    alnum = sum(ch.isalnum() for ch in joined)
    noise = 0
    for ch in joined:
        if ch.isalnum() or ch.isspace() or ch in _ALLOWED_NOISE_CHARS:
            continue
        noise += 1
    meaningful = sum(1 for text in texts if sum(ch.isalnum() for ch in text) >= 2)
    confs = [
        word.confidence
        for line in lines
        for word in line.words
        if word.confidence is not None
    ]
    mean_conf = (sum(confs) / len(confs)) if confs else None
    lowered = [re.sub(r"\s+", " ", text.casefold()).strip() for text in texts]
    nonempty = [text for text in lowered if text]
    duplicates = len(nonempty) - len(set(nonempty))
    duplicate_ratio = (duplicates / len(nonempty)) if nonempty else 0.0
    amount_tokens = len(_AMOUNT_LIKE_RE.findall(joined))
    date_tokens = len(_DATE_LIKE_RE.findall(joined))
    alnum_ratio = (alnum / chars) if chars else 0.0
    noise_ratio = (noise / chars) if chars else 1.0
    empty = meaningful == 0
    signals = {
        "line_count": len(lines),
        "meaningful_lines": meaningful,
        "characters": chars,
        "alnum_ratio": round(alnum_ratio, 6),
        "noise_ratio": round(noise_ratio, 6),
        "mean_confidence": round(mean_conf, 6) if mean_conf is not None else None,
        "amount_like_tokens": amount_tokens,
        "date_like_tokens": date_tokens,
        "duplicate_line_ratio": round(duplicate_ratio, 6),
        "empty": empty,
        "quality_score": quality_score(
            {
                "mean_confidence": mean_conf,
                "alnum_ratio": alnum_ratio,
                "noise_ratio": noise_ratio,
                "meaningful_lines": meaningful,
                "amount_like_tokens": amount_tokens,
                "date_like_tokens": date_tokens,
                "duplicate_line_ratio": duplicate_ratio,
                "empty": empty,
            }
        ),
    }
    return signals


def quality_score(signals: dict[str, Any]) -> float:
    """Heuristic ordering score for OCR candidate inputs (higher is better).

    Weights are fixed and documented. It is not calibrated and not a
    probability; it only ranks runtime OCR outputs.
    """
    if signals.get("empty"):
        return 0.0
    conf = signals.get("mean_confidence")
    conf = float(conf) if conf is not None else 0.35
    alnum = float(signals.get("alnum_ratio", 0.0))
    noise = float(signals.get("noise_ratio", 1.0))
    lines = float(signals.get("meaningful_lines", 0))
    amounts = float(signals.get("amount_like_tokens", 0))
    dates = float(signals.get("date_like_tokens", 0))
    dup = float(signals.get("duplicate_line_ratio", 0.0))
    score = (
        0.30 * max(0.0, min(conf, 1.0))
        + 0.20 * max(0.0, min(alnum, 1.0))
        + 0.15 * (1.0 - max(0.0, min(noise, 1.0)))
        + 0.15 * min(lines / 8.0, 1.0)
        + 0.10 * min(amounts / 4.0, 1.0)
        + 0.05 * min(dates / 1.0, 1.0)
        + 0.05 * (1.0 - max(0.0, min(dup, 1.0)))
    )
    return round(score, 6)
