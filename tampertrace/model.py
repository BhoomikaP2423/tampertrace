"""ML layer: an Isolation Forest trained on clean logs, with simple explanations."""
from __future__ import annotations

from typing import Dict, List

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from .features import FEATURE_NAMES


class Detector:
    def __init__(self, n_estimators: int = 200, percentile: float = 99.0, seed: int = 0):
        self.iso = IsolationForest(n_estimators=n_estimators, random_state=seed)
        self.percentile = percentile
        self.threshold = None
        self.median = None
        self.mad = None

    def fit(self, X_clean: np.ndarray) -> "Detector":
        X = np.asarray(X_clean, dtype=float)
        self.iso.fit(X)
        scores = -self.iso.score_samples(X)
        self.threshold = float(np.percentile(scores, self.percentile))
        self.median = np.median(X, axis=0)
        self.mad = np.median(np.abs(X - self.median), axis=0)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.iso.score_samples(np.atleast_2d(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold

    def explain(self, x: np.ndarray, top: int = 3) -> List[Dict]:
        """Which features deviate most from what clean logs look like (robust z-score)."""
        scale = np.where(self.mad > 1e-9, self.mad * 1.4826, np.maximum(np.abs(self.median) * 0.1, 1e-3))
        z = np.clip((np.asarray(x, dtype=float) - self.median) / scale, -99, 99)
        order = np.argsort(-np.abs(z))[:top]
        return [{"feature": FEATURE_NAMES[i], "value": float(x[i]), "robust_z": float(z[i])} for i in order]

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "Detector":
        return joblib.load(path)
