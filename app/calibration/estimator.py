"""Logistic reliability model: sklearn to train, plain python to score.

The model file is JSON (coefficients + metadata). No pickle anywhere, so
loading a model can't execute anything.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODEL_FORMAT = "docket-reliability/1.0"


@dataclass
class ReliabilityModel:
    feature_names: list[str]
    coef: list[float]
    intercept: float
    temperature: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    def raw_logit(self, row: dict[str, float]) -> float:
        """Base-model logit, WITHOUT the temperature. Cross-fitting needs it."""
        z = self.intercept + sum(
            c * float(row.get(n, 0.0))
            for n, c in zip(self.feature_names, self.coef, strict=True)
        )
        # clamp so exp can't overflow on weird inputs
        return max(-35.0, min(35.0, z))

    def score_with_temperature(self, row: dict[str, float], temperature: float) -> float:
        """Probability after dividing the base logit by an explicit temperature."""
        z = self.raw_logit(row) / max(temperature, 1e-6)
        return 1.0 / (1.0 + math.exp(-z))

    def score(self, row: dict[str, float]) -> float:
        return self.score_with_temperature(row, self.temperature)

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format": MODEL_FORMAT,
            "feature_names": self.feature_names,
            "coef": self.coef,
            "intercept": self.intercept,
            "temperature": self.temperature,
            "meta": self.meta,
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> ReliabilityModel:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != MODEL_FORMAT:
            raise ValueError(f"not a {MODEL_FORMAT} file: {path}")
        if len(data["coef"]) != len(data["feature_names"]):
            raise ValueError("coef/feature_names length mismatch — corrupt model file")
        return cls(
            feature_names=list(data["feature_names"]),
            coef=[float(c) for c in data["coef"]],
            intercept=float(data["intercept"]),
            temperature=float(data.get("temperature", 1.0)),
            meta=data.get("meta", {}),
        )


def train_logistic(
    X: list[list[float]],
    y: list[int],
    feature_names: list[str],
    *,
    l2: float = 1.0,
    seed: int = 42,
) -> ReliabilityModel:
    from sklearn.linear_model import LogisticRegression

    if len(X) != len(y):
        raise ValueError("X/y length mismatch")
    if len(set(y)) < 2:
        # one class only — a fitted model would be meaningless
        raise ValueError(f"training labels contain a single class ({set(y)}); cannot fit")
    clf = LogisticRegression(C=1.0 / l2, max_iter=2000, random_state=seed)
    clf.fit(X, y)
    import sklearn

    return ReliabilityModel(
        feature_names=list(feature_names),
        coef=[float(c) for c in clf.coef_[0]],
        intercept=float(clf.intercept_[0]),
        meta={
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n_train": len(X),
            "positive_rate": sum(y) / len(y),
            "l2": l2,
            "seed": seed,
            "sklearn_version": sklearn.__version__,
        },
    )


def _nll(model: ReliabilityModel, scores: list[float], y: list[int], temperature: float) -> float:
    eps = 1e-12
    total = 0.0
    for s, label in zip(scores, y, strict=True):
        # recompute through temperature
        p = s  # scores were produced at T=1; re-scaling needs logits
        logit = math.log(max(p, eps) / max(1.0 - p, eps))
        p_t = 1.0 / (1.0 + math.exp(-logit / temperature))
        p_t = min(max(p_t, eps), 1.0 - eps)
        total += -(label * math.log(p_t) + (1 - label) * math.log(1 - p_t))
    return total / max(len(scores), 1)


def fit_temperature(
    model: ReliabilityModel, rows: list[dict[str, float]], y: list[int]
) -> float:
    """Pick a temperature on calibration data by grid-searching NLL.

    Crude but transparent, and it can only pick T=1.0 (no change) if scaling
    doesn't help.
    """
    scores = [model.score(r) for r in rows]
    best_t, best_nll = 1.0, _nll(model, scores, y, 1.0)
    t = 0.5
    while t <= 3.0 + 1e-9:
        nll = _nll(model, scores, y, t)
        if nll < best_nll - 1e-9:
            best_t, best_nll = t, nll
        t += 0.05
    return round(best_t, 3)
