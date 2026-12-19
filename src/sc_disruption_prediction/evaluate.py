"""Honest evaluation: would the model have predicted disruptions it had not seen?

Two protocols, both of which keep every row of one earthquake on the same
side of the split, so a model is never tested on an earthquake it trained on.

* **Forward test.** Train on earthquakes before 2020, test on 2020 onward.
  This is the realistic case: predict the future from the past.
* **Leave-earthquakes-out.** Eight folds. Each disruption-causing earthquake
  sits in its own fold with a share of the others, and each fold is predicted
  by a model trained on the remaining seven.

Three models are compared with two baselines that need no learning. A model
that cannot beat "bigger earthquakes are worse" has learned nothing useful.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .dataset import Row
from .model import POSSIBLE, DisruptionModel, matrix

FORWARD_SPLIT = datetime(2020, 1, 1, tzinfo=timezone.utc)
FOLDS = 8


def _logistic(train: Sequence[Row], test: Sequence[Row]) -> np.ndarray:
    return DisruptionModel.fit(train).predict_rows(test)


def _forest(train: Sequence[Row], test: Sequence[Row]) -> np.ndarray:
    x, y = matrix(train)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=0).fit(x, y)
    return model.predict_proba(matrix(test)[0])[:, 1]


def _boosting(train: Sequence[Row], test: Sequence[Row]) -> np.ndarray:
    x, y = matrix(train)
    model = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=0).fit(x, y)
    return model.predict_proba(matrix(test)[0])[:, 1]


def _magnitude_only(train: Sequence[Row], test: Sequence[Row]) -> np.ndarray:
    return np.array([r.magnitude for r in test])


def _rule(train: Sequence[Row], test: Sequence[Row]) -> np.ndarray:
    return np.array([1.0 if r.magnitude >= 7.0 and r.distance_km <= 200 else 0.0 for r in test])


#: name -> (scoring function, gives probabilities?)
METHODS: dict[str, tuple[Callable, bool]] = {
    "logistic regression": (_logistic, True),
    "random forest": (_forest, True),
    "gradient boosting": (_boosting, True),
    "baseline: magnitude only": (_magnitude_only, False),
    "baseline: M7+ within 200 km": (_rule, False),
}


@dataclass(frozen=True)
class Scores:
    method: str
    roc_auc: float
    average_precision: float
    brier: float | None
    alerts: int | None           # rows at or above the "possible" threshold
    caught: int | None           # disruptions among those alerts
    false_alerts: int | None


def _score(method: str, y: np.ndarray, s: np.ndarray, probabilistic: bool) -> Scores:
    if probabilistic:
        flagged = s >= POSSIBLE
        alerts, caught = int(flagged.sum()), int((flagged & (y == 1)).sum())
        return Scores(method, float(roc_auc_score(y, s)), float(average_precision_score(y, s)),
                      float(brier_score_loss(y, s)), alerts, caught, alerts - caught)
    return Scores(method, float(roc_auc_score(y, s)), float(average_precision_score(y, s)), None, None, None, None)


def fold_of(rows: Sequence[Row]) -> dict[str, int]:
    """Assign every earthquake to a fold; disruption earthquakes are spread one per fold."""
    triggers = sorted({r.usgs_id for r in rows if r.label},
                      key=lambda u: min(r.time_utc for r in rows if r.usgs_id == u))
    assignment = {usgs_id: i % FOLDS for i, usgs_id in enumerate(triggers)}
    for row in rows:
        if row.usgs_id not in assignment:
            assignment[row.usgs_id] = zlib.crc32(row.usgs_id.encode()) % FOLDS   # stable across runs
    return assignment


def forward_test(rows: Sequence[Row]) -> dict:
    train = [r for r in rows if r.time_utc < FORWARD_SPLIT]
    test = [r for r in rows if r.time_utc >= FORWARD_SPLIT]
    if not any(r.label for r in train) or not any(r.label for r in test) or all(r.label for r in test):
        raise ValueError("the forward test needs disruptions on both sides of the split")
    y = np.array([r.label for r in test])
    return {
        "protocol": f"forward test: train before {FORWARD_SPLIT.year}, test from {FORWARD_SPLIT.year}",
        "train_rows": len(train), "train_positives": sum(r.label for r in train),
        "test_rows": len(test), "test_positives": int(y.sum()),
        "scores": [_score(name, y, fn(train, test), prob) for name, (fn, prob) in METHODS.items()],
    }


def leave_earthquakes_out(rows: Sequence[Row]) -> dict:
    folds = fold_of(rows)
    y = np.array([r.label for r in rows])
    results = []
    for name, (fn, prob) in METHODS.items():
        out = np.zeros(len(rows))
        for k in range(FOLDS):
            test_index = [i for i, r in enumerate(rows) if folds[r.usgs_id] == k]
            if not test_index:
                continue
            train = [r for r in rows if folds[r.usgs_id] != k]
            out[test_index] = fn(train, [rows[i] for i in test_index])
        results.append(_score(name, y, out, prob))
    return {
        "protocol": f"leave-earthquakes-out, {FOLDS} folds",
        "test_rows": len(rows), "test_positives": int(y.sum()),
        "scores": results,
    }


def per_event(rows: Sequence[Row]) -> list[dict]:
    """Out-of-fold probability for every documented site disruption (logistic regression)."""
    folds = fold_of(rows)
    out = []
    for k in range(FOLDS):
        held = [r for r in rows if folds[r.usgs_id] == k and r.label]
        if not held:
            continue
        model = DisruptionModel.fit([r for r in rows if folds[r.usgs_id] != k])
        for row, p in zip(held, model.predict_rows(held)):
            out.append({"event_id": row.event_id, "date": row.time_utc.date().isoformat(), "site_id": row.site_id,
                        "magnitude": row.magnitude, "distance_km": row.distance_km, "probability": float(p)})
    return sorted(out, key=lambda r: (r["date"], r["site_id"]))
