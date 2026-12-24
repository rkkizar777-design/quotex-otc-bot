"""Pure-Python adaptive online logistic regression with online calibration.

No numpy / sklearn required. Every labeled candle window calls update(), so
weights change continuously. A Platt-style calibration layer fitted on the
last 500 (raw_logit, outcome) pairs keeps probabilities honest as the model
adapts; without it, online SGD becomes overconfident and floods the signal gate.
"""
from __future__ import annotations

import json
import math
import os
from typing import List, Sequence

from .features import FEATURE_NAMES


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class OnlineModel:
    def __init__(self, n_features: int = len(FEATURE_NAMES), lr: float = 0.02, l2: float = 0.001):
        self.n = n_features
        self.lr = lr
        self.l2 = l2
        self.w = [0.0] * (n_features + 1)   # w[0] = bias
        self.count = 0                       # standardized samples seen
        self.mean = [0.0] * n_features
        self.m2 = [0.0] * n_features
        self.updates = 0
        self.labeled_wins = 0
        self.recent: List[int] = []          # last 500 outcome labels (1=up)
        self.recent_cap = 500
        self.cal_a = 1.0
        self.cal_b = 0.0
        self.cal_pairs: List[tuple[float, int]] = []

    def _norm(self, x: Sequence[float]) -> List[float]:
        if self.count < 2:
            return [float(v) for v in x]
        return [(float(x[j]) - self.mean[j]) / (math.sqrt(self.m2[j] / self.count) + 1e-8)
                for j in range(self.n)]

    def raw_logit(self, x: Sequence[float]) -> float:
        if len(x) != self.n:
            raise ValueError(f"expected {self.n} features, got {len(x)}")
        xn = self._norm(x)
        return self.w[0] + sum(self.w[j + 1] * xn[j] for j in range(self.n))

    def predict(self, x: Sequence[float]) -> float:
        """Calibrated probability that the next expiry closes UP (0..1)."""
        return _sigmoid(self.cal_a * self.raw_logit(x) + self.cal_b)

    def _fit_calibration(self) -> None:
        pairs = self.cal_pairs[-500:]
        if len(pairs) < 80:
            return
        a, b = self.cal_a, self.cal_b
        n = len(pairs)
        for _ in range(12):
            ga = gb = 0.0
            for z, y in pairs:
                e = _sigmoid(a * z + b) - y
                ga += e * z
                gb += e
            a -= 0.05 * (ga / n + 0.002 * a)
            b -= 0.05 * (gb / n + 0.002 * b)
            a = max(0.0, min(3.0, a))
            b = max(-2.0, min(2.0, b))
        self.cal_a, self.cal_b = a, b

    def update(self, x: Sequence[float], y: int) -> None:
        """One online gradient step on a resolved outcome (y: 1=up, 0=down)."""
        if y not in (0, 1):
            raise ValueError("label must be 0 or 1")
        xn = self._norm(x)
        z = self.w[0] + sum(self.w[j + 1] * xn[j] for j in range(self.n))
        err = _sigmoid(z) - y
        self.w[0] -= self.lr * err
        for j in range(self.n):
            self.w[j + 1] -= self.lr * (err * xn[j] + self.l2 * self.w[j + 1])

        # Welford running variance update on raw features
        self.count += 1
        for j in range(self.n):
            v = float(x[j])
            d = v - self.mean[j]
            self.mean[j] += d / self.count
            self.m2[j] += d * (v - self.mean[j])

        self.updates += 1
        self.labeled_wins += y
        self.recent.append(y)
        if len(self.recent) > self.recent_cap:
            self.recent.pop(0)
        self.cal_pairs.append((z, y))
        if len(self.cal_pairs) > 600:
            self.cal_pairs.pop(0)
        if self.updates % 25 == 0:
            self._fit_calibration()

    def to_dict(self) -> dict:
        return {
            "version": 2, "features": FEATURE_NAMES, "n": self.n,
            "lr": self.lr, "l2": self.l2, "w": self.w,
            "count": self.count, "mean": self.mean, "m2": self.m2,
            "updates": self.updates, "labeled_wins": self.labeled_wins,
            "recent": self.recent, "cal_a": self.cal_a, "cal_b": self.cal_b,
            "cal_pairs": self.cal_pairs[-500:],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OnlineModel":
        m = cls(int(d.get("n", len(FEATURE_NAMES))), float(d.get("lr", 0.02)), float(d.get("l2", 0.001)))
        m.w = [float(v) for v in d["w"]]
        m.count = int(d.get("count", 0))
        m.mean = [float(v) for v in d.get("mean", m.mean)]
        m.m2 = [float(v) for v in d.get("m2", m.m2)]
        m.updates = int(d.get("updates", 0))
        m.labeled_wins = int(d.get("labeled_wins", 0))
        m.recent = [int(v) for v in d.get("recent", [])][-m.recent_cap:]
        m.cal_a = float(d.get("cal_a", 1.0))
        m.cal_b = float(d.get("cal_b", 0.0))
        m.cal_pairs = [(float(z), int(y)) for z, y in d.get("cal_pairs", [])][-500:]
        return m

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "OnlineModel":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
