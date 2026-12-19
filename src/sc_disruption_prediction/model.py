"""The prediction model: a logistic regression on three physical features.

For an earthquake near a supply chain site, the model estimates the
probability that the site will be disrupted from

* the earthquake's **magnitude**,
* the base-10 logarithm of its **distance** from the site, and
* its **depth**.

These are the quantities that govern how hard the ground shakes at the site,
and all three are published by seismic agencies within minutes of an event,
so a prediction can be made before any company statement exists.

A three-feature linear model is a deliberate choice. The record holds only a
few dozen positive examples, which cannot support anything more flexible
without memorising them, and a model this small can be read and checked by
hand. More flexible models are compared against it in ``evaluate.py``.

The fitted model is stored as a small JSON file, so predictions need neither
the training data nor a pickled object.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from .dataset import Row

FEATURES = ("magnitude", "log10_distance_km", "depth_km")

#: fixed alert thresholds on the predicted probability
LIKELY, POSSIBLE = 0.5, 0.15


def features(magnitude: float, distance_km: float, depth_km: float) -> list[float]:
    return [float(magnitude), math.log10(max(float(distance_km), 1.0)), float(depth_km)]


def matrix(rows: Iterable[Row]) -> tuple[np.ndarray, np.ndarray]:
    rows = list(rows)
    x = np.array([features(r.magnitude, r.distance_km, r.depth_km) for r in rows], dtype=float).reshape(-1, 3)
    y = np.array([r.label for r in rows], dtype=int)
    return x, y


def alert_level(probability: float) -> str:
    if probability >= LIKELY:
        return "likely"
    if probability >= POSSIBLE:
        return "possible"
    return "unlikely"


@dataclass(frozen=True)
class DisruptionModel:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]     # on standardised features
    intercept: float
    info: dict = field(default_factory=dict)

    # ------------------------------------------------------------- fitting

    @classmethod
    def fit(cls, rows: Sequence[Row], *, c: float = 1.0) -> "DisruptionModel":
        x, y = matrix(rows)
        if len(set(y.tolist())) < 2:
            raise ValueError("training data needs both disrupted and undisrupted examples")
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        fitted = LogisticRegression(C=c, max_iter=2000).fit((x - mean) / scale, y)
        positives = [r for r in rows if r.label]
        info = {
            "rows": len(rows), "positives": int(y.sum()),
            "first_earthquake": min(r.time_utc for r in rows).date().isoformat(),
            "last_earthquake": max(r.time_utc for r in rows).date().isoformat(),
            "magnitude_range": [float(x[:, 0].min()), float(x[:, 0].max())],
            "distance_km_range": [float(min(r.distance_km for r in rows)), float(max(r.distance_km for r in rows))],
            "positive_magnitude_range": [min(r.magnitude for r in positives), max(r.magnitude for r in positives)],
            "regularisation_c": c,
        }
        return cls(tuple(mean.tolist()), tuple(scale.tolist()), tuple(fitted.coef_[0].tolist()),
                   float(fitted.intercept_[0]), info)

    # ---------------------------------------------------------- prediction

    def predict_matrix(self, x: np.ndarray) -> np.ndarray:
        z = ((np.asarray(x, dtype=float) - np.array(self.mean)) / np.array(self.scale)) @ np.array(self.coefficients)
        return 1.0 / (1.0 + np.exp(-(z + self.intercept)))

    def predict(self, magnitude: float, distance_km: float, depth_km: float) -> float:
        """Probability that an earthquake with these properties disrupts a site at this distance."""
        return float(self.predict_matrix(np.array([features(magnitude, distance_km, depth_km)]))[0])

    def predict_rows(self, rows: Iterable[Row]) -> np.ndarray:
        return self.predict_matrix(matrix(rows)[0])

    # --------------------------------------------------------- explanation

    def odds_ratios(self) -> dict[str, float]:
        """How the odds of disruption change for a meaningful step in each input."""
        per_unit = [c / s for c, s in zip(self.coefficients, self.scale)]
        return {
            "per +0.5 magnitude": math.exp(per_unit[0] * 0.5),
            "per halving of distance": math.exp(per_unit[1] * math.log10(0.5)),
            "per +10 km depth": math.exp(per_unit[2] * 10.0),
        }

    # ------------------------------------------------------------ storage

    def to_json(self) -> str:
        return json.dumps({
            "model": "logistic_regression", "features": list(FEATURES),
            "mean": list(self.mean), "scale": list(self.scale),
            "coefficients": list(self.coefficients), "intercept": self.intercept,
            "alert_thresholds": {"likely": LIKELY, "possible": POSSIBLE},
            "trained_on": self.info,
        }, indent=2) + "\n"

    def save(self, path: str | Path) -> None:
        file = Path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(self.to_json(), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: str | Path) -> "DisruptionModel":
        file = Path(path)
        if not file.exists():
            raise FileNotFoundError(f"model file not found: {file} (run 'sc-predict train')")
        data = json.loads(file.read_text(encoding="utf-8"))
        if data.get("features") != list(FEATURES):
            raise ValueError(f"{file.name} was trained on different features: {data.get('features')}")
        return cls(tuple(data["mean"]), tuple(data["scale"]), tuple(data["coefficients"]),
                   float(data["intercept"]), dict(data.get("trained_on", {})))
