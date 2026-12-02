"""Preprocessing and the three benign-only detectors.

Statistical baseline (Mahalanobis distance), Isolation Forest and a small
NumPy autoencoder. All three are fitted on benign data only; thresholds are
set afterwards on a separate benign validation set.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from .features import FEATURES, SKEWED

CLIP = 100.0
SCALE_FLOOR = 0.05


class Preprocessor:
    """log1p on heavy-tailed features, then z-scoring fitted on benign training rows."""

    def __init__(self, features=None):
        self.features = list(features or FEATURES)
        self.idx = [FEATURES.index(f) for f in self.features]

    def _log(self, X):
        Z = np.asarray(X, dtype=float)[:, self.idx].copy()
        for j, name in enumerate(self.features):
            if name in SKEWED:
                Z[:, j] = np.log1p(np.maximum(Z[:, j], 0.0))
        return Z

    def fit(self, X):
        Z = self._log(X)
        if np.isnan(Z).any():
            raise ValueError("NaN in selected features: this data source does not provide them; pick a feature subset")
        self.mean = Z.mean(axis=0)
        self.scale = np.maximum(Z.std(axis=0), SCALE_FLOOR)
        return self

    def transform(self, X):
        Z = (self._log(X) - self.mean) / self.scale
        return np.clip(np.nan_to_num(Z, nan=0.0), -CLIP, CLIP)


class Detector:
    name = "detector"
    threshold = None

    def calibrate(self, scores, rule="quantile", param=0.99):
        scores = np.asarray(scores, dtype=float)
        if rule == "quantile":
            self.threshold = float(np.quantile(scores, param))
        elif rule == "mean_std":
            self.threshold = float(scores.mean() + param * scores.std())
        elif rule == "max":
            self.threshold = float(scores.max() * param)
        else:
            raise ValueError(f"unknown threshold rule {rule}")
        self.rule = (rule, param)
        return self

    def predict(self, scores):
        if self.threshold is None:
            raise RuntimeError("calibrate before predict")
        return (np.asarray(scores) > self.threshold).astype(int)


class StatisticalDetector(Detector):
    name = "statistical_baseline"

    def fit(self, X):
        self.center = X.mean(axis=0)
        cov = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 1e-3
        self.inv_cov = np.linalg.pinv(cov)
        return self

    def score(self, X):
        d = X - self.center
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, self.inv_cov, d), 0.0))

    def explain(self, X):
        d = X - self.center
        return np.maximum(d * (d @ self.inv_cov), 0.0)   # per-feature share of the squared distance


class IsolationDetector(Detector):
    name = "isolation_forest"

    def __init__(self, seed=42, trees=100, max_samples="auto"):
        self.model = IsolationForest(n_estimators=trees, max_samples=max_samples, contamination="auto",
                                     random_state=seed, n_jobs=1)

    def fit(self, X):
        self.model.fit(X)
        self.reference = np.median(X, axis=0)
        return self

    def score(self, X):
        return -self.model.score_samples(X)

    def explain(self, X):
        """Occlusion attribution: score drop when one feature is replaced by its benign median."""
        base = self.score(X)
        out = np.zeros_like(X, dtype=float)
        for j in range(X.shape[1]):
            Xj = X.copy()
            Xj[:, j] = self.reference[j]
            out[:, j] = np.maximum(base - self.score(Xj), 0.0)
        return out


class NumpyAutoencoder(Detector):
    """One-hidden-layer autoencoder trained with Adam; small enough for a Pi 4 without TensorFlow."""
    name = "autoencoder"

    def __init__(self, seed=42, hidden=8, epochs=200, lr=0.01, batch=256):
        self.seed, self.hidden, self.epochs, self.lr, self.batch = seed, hidden, epochs, lr, batch

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        h = self.hidden
        self.W1 = rng.normal(0, 0.3, (d, h)); self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, 0.3, (h, d)); self.b2 = np.zeros(d)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch):
                xb = X[order[start:start + self.batch]]
                z = xb @ self.W1 + self.b1; a = np.maximum(z, 0); out = a @ self.W2 + self.b2
                go = 2 * (out - xb) / len(xb)
                gW2 = a.T @ go; gb2 = go.sum(0)
                gz = (go @ self.W2.T) * (z > 0)
                grads = [xb.T @ gz, gz.sum(0), gW2, gb2]
                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= self.lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        return self

    def reconstruct(self, X):
        return np.maximum(X @ self.W1 + self.b1, 0) @ self.W2 + self.b2

    def score(self, X):
        return np.mean((self.reconstruct(X) - X) ** 2, axis=1)

    def explain(self, X):
        return (self.reconstruct(X) - X) ** 2


def make_detectors(seed=42, trees=100, hidden=8, epochs=200):
    return [StatisticalDetector(), IsolationDetector(seed, trees), NumpyAutoencoder(seed, hidden, epochs)]
