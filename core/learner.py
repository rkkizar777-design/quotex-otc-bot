"""Continuous adaptive weight learner for 1m outcomes (pure Python).

Updates weights on EVERY completed 1m candle across all currency pairs using
online logistic regression with running standardization and online calibration.
Features encode the active strategy direction, time-of-day/week cycle, short
momentum, range position and the strategy's historical edge.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from typing import Dict, List, Sequence

from .candles import Candle, CandleStore
from .strategy import BarArrays, Strategy, signal_dirs

FEATURES = ("strategy_dir", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
            "mom_3", "range_pos", "strategy_edge")
MODEL_VERSION = 2  # v2: incremental history training, direction-aware probability


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def features_at(bars: Sequence[Candle], i: int, direction: int, edge: float) -> List[float]:
    """Causal feature vector for target bar i, using only bars[:i-1]."""
    j = max(0, i - 2)
    d = dt.datetime.fromtimestamp(bars[j].ts, tz=dt.timezone.utc)
    hour = d.hour + (d.minute / 60.0)
    wd = d.weekday()
    cl = [b.close for b in bars[:j + 1]]
    mom = (cl[-1] - cl[-4]) if len(cl) >= 4 else 0.0
    w = cl[-15:] if len(cl) >= 15 else cl
    lo, hi = min(w), max(w)
    rpos = (2.0 * (cl[-1] - lo) / (hi - lo) - 1.0) if hi > lo else 0.0
    return [float(direction),
            math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * wd / 7), math.cos(2 * math.pi * wd / 7),
            float(mom), float(rpos), float(edge)]


class AdaptiveWeights:
    def __init__(self, root: str, lr: float = 0.015, l2: float = 0.0005):
        self.root = root
        self.path = os.path.join(root, "weights", "live_weights.json")
        self.lr, self.l2 = lr, l2
        n = len(FEATURES)
        self.w = [0.0] * (n + 1)
        self.count = 0
        self.mean = [0.0] * n
        self.m2 = [0.0] * n
        self.updates = 0
        self.cal_a, self.cal_b = 1.0, 0.0
        self.cal_pairs: List[tuple] = []
        self.last_delta = 0.0
        self.pairs_seen: set[str] = set()
        self.history_cursor: Dict[str, int] = {}
        self.model_version = MODEL_VERSION
        if os.path.exists(self.path):
            self.load()

    def _norm(self, x: Sequence[float]) -> List[float]:
        """Robust standardization: floor std and clip so early narrow time windows never explode."""
        if self.count < 2:
            return [max(-4.0, min(4.0, float(v))) for v in x]
        out = []
        for j in range(len(FEATURES)):
            std = max(math.sqrt(max(0.0, self.m2[j] / self.count)), 0.05)
            z = (float(x[j]) - self.mean[j]) / std
            out.append(max(-4.0, min(4.0, z)))
        return out

    def predict(self, x: Sequence[float]) -> float:
        xn = self._norm(x)
        z = self.w[0] + sum(self.w[j + 1] * xn[j] for j in range(len(FEATURES)))
        return _sigmoid(self.cal_a * z + self.cal_b)

    def update(self, x: Sequence[float], y: int, pair: str = "") -> None:
        xn = self._norm(x)
        z = self.w[0] + sum(self.w[j + 1] * xn[j] for j in range(len(FEATURES)))
        err = _sigmoid(z) - y
        before = list(self.w)
        self.w[0] = max(-20.0, min(20.0, self.w[0] - self.lr * err))
        for j in range(len(FEATURES)):
            self.w[j + 1] = max(-20.0, min(20.0,
                self.w[j + 1] - self.lr * (err * xn[j] + self.l2 * self.w[j + 1])))
        self.last_delta = sum(abs(a - b) for a, b in zip(self.w, before))
        self.count += 1
        for j, v in enumerate(x):
            d = float(v) - self.mean[j]
            self.mean[j] += d / self.count
            self.m2[j] += d * (float(v) - self.mean[j])
        self.updates += 1
        if pair:
            self.pairs_seen.add(pair)
        self.cal_pairs.append((z, y))
        if len(self.cal_pairs) > 600:
            self.cal_pairs.pop(0)
        if self.updates % 50 == 0:
            self._fit_calibration()

    def _fit_calibration(self) -> None:
        if len(self.cal_pairs) < 80:
            return
        a, b = self.cal_a, self.cal_b
        n = len(self.cal_pairs)
        for _ in range(8):
            ga = gb = 0.0
            for z, y in self.cal_pairs:
                e = _sigmoid(a * z + b) - y
                ga += e * z
                gb += e
            a -= 0.05 * (ga / n + 0.002 * a)
            b -= 0.05 * (gb / n + 0.002 * b)
            a = max(0.0, min(1.5, a))
            b = max(-1.0, min(1.0, b))
        self.cal_a, self.cal_b = a, b

    def to_dict(self) -> dict:
        return {"model_version": MODEL_VERSION, "features": list(FEATURES), "w": self.w,
                "count": self.count, "mean": self.mean, "m2": self.m2, "updates": self.updates,
                "cal_a": self.cal_a, "cal_b": self.cal_b,
                "cal_pairs": self.cal_pairs[-500:], "pairs_seen": sorted(self.pairs_seen),
                "history_cursor": dict(self.history_cursor)}

    def save(self, snapshot: bool = False) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)
        os.replace(tmp, self.path)
        if snapshot:
            wdir = os.path.join(self.root, "weights")
            with open(os.path.join(wdir, f"v{self.updates:06d}.json"),
                      "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f)
            snaps = sorted(f for f in os.listdir(wdir) if f.startswith("v") and f.endswith(".json"))
            for old in snaps[:-40]:
                try:
                    os.remove(os.path.join(wdir, old))
                except OSError:
                    pass

    def load(self) -> None:
        with open(self.path, encoding="utf-8") as f:
            d = json.load(f)
        # Legacy v1 weights were corrupted by repeated history replay (millions of
        # duplicate updates, flat calibration). Start clean and learn incrementally.
        if int(d.get("model_version", 1)) < MODEL_VERSION:
            self.save()
            return
        self.w = [float(v) for v in d["w"]]
        self.count = int(d.get("count", 0))
        self.mean = [float(v) for v in d.get("mean", self.mean)]
        self.m2 = [float(v) for v in d.get("m2", self.m2)]
        self.updates = int(d.get("updates", 0))
        self.cal_a, self.cal_b = float(d.get("cal_a", 1.0)), float(d.get("cal_b", 0.0))
        self.cal_pairs = [(float(z), int(y)) for z, y in d.get("cal_pairs", [])][-500:]
        self.pairs_seen = set(d.get("pairs_seen", []))
        self.history_cursor = {str(k): int(v) for k, v in (d.get("history_cursor") or {}).items()}

    def summary(self) -> dict:
        return {"updates": self.updates, "pairs_covered": len(self.pairs_seen),
                "calibration_slope": round(self.cal_a, 3),
                "last_weight_delta": round(self.last_delta, 5),
                "weights": {k: round(v, 4) for k, v in zip(FEATURES, self.w[1:])},
                "bias": round(self.w[0], 4)}


def train_from_history(store: CandleStore, strategies: Dict[str, Strategy],
                       weights: AdaptiveWeights, max_bars: int = 2000) -> int:
    """Incremental causal training on NEW archived 1m candles only.

    Replaying the same archive every few minutes drowns out real live outcomes,
    flattens calibration and corrupts running standardization. Each pair is
    trained once up to its last seen candle timestamp, then only newly closed
    bars are fed in. Returns the number of new weight updates.
    """
    cursor = getattr(weights, "history_cursor", None)
    if cursor is None:
        cursor = weights.history_cursor = {}
    added = 0
    for pair, strat in strategies.items():
        bars = store.history(pair)[-max_bars:]
        if len(bars) < 60:
            continue
        last_ts = int(bars[-1].ts)
        # Restored pre-cursor model: do not replay already-learned history.
        if pair not in cursor:
            if weights.updates > 0:
                cursor[pair] = last_ts
                continue
            start = 0
        else:
            start = next((i for i, b in enumerate(bars) if int(b.ts) > int(cursor[pair])), len(bars))
            if start >= len(bars):
                continue
        dirs = signal_dirs(strat, BarArrays(bars))
        edge = strat.oos_win_rate - 0.5
        for i in range(max(2, start), len(bars)):
            d = dirs[i]
            if d == 0:
                continue
            x = features_at(bars, i, d, edge)
            y = 1 if bars[i].close > bars[i].open else 0
            weights.update(x, y, pair)
            added += 1
        cursor[pair] = last_ts
    weights.save(snapshot=added > 0)
    return added
