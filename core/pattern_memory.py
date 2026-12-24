"""Candle-pattern fingerprint memory.

Learns repeating short candle patterns (4-5 bars) and their next-candle outcome.
Used as an extra edge signal (not the only signal).
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence, Tuple

from .candles import Candle


def _bucket(v: float, step: float) -> int:
    if step <= 0:
        return 0
    return int(max(-3, min(3, round(v / step))))


def fingerprint(bars: Sequence[Candle], n: int = 5) -> str:
    """Compact fingerprint of the last n completed bars BEFORE the target candle.

    Call with `bars[:-1]` when recording the outcome of `bars[-1]`, and with the
    full closed history when scoring the next (not-yet-open) target candle.
    """
    if len(bars) < n:
        return ""
    w = bars[-n:]
    out = []
    for c in w:
        body = c.close - c.open
        rng = max(c.high - c.low, 1e-9)
        body_r = body / rng
        upper = (c.high - max(c.open, c.close)) / rng
        lower = (min(c.open, c.close) - c.low) / rng
        d = 1 if body > 0 else (-1 if body < 0 else 0)
        out.append(f"{d}:{_bucket(body_r,0.25)}:{_bucket(upper,0.25)}:{_bucket(lower,0.25)}")
    return "|".join(out)


class PatternMemory:
    def __init__(self, root: str, max_patterns: int = 20000):
        self.root = root
        self.path = os.path.join(root, "memory", "patterns.json")
        self.max_patterns = max_patterns
        self.data: Dict[str, Dict[str, Dict[str, int]]] = {}  # pair -> fp -> {up,down,total_up,total_down}
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                self.data = json.load(open(self.path, encoding="utf-8"))
            except Exception:
                self.data = {}

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        # prune if huge
        for pair, mp in list(self.data.items()):
            if len(mp) > self.max_patterns:
                # keep most seen
                items = sorted(mp.items(), key=lambda kv: -(kv[1].get("n", 0)))[:self.max_patterns]
                self.data[pair] = dict(items)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, separators=(",", ":"))
        os.replace(tmp, self.path)

    def record(self, pair: str, bars: Sequence[Candle], n: int = 5) -> None:
        """Record outcome of bars[-1] given pattern of bars[-(n+1):-1]."""
        if len(bars) < n + 2:
            return
        fp = fingerprint(bars[:-1], n=n)  # pattern before last bar
        if not fp:
            return
        last = bars[-1]
        up = 1 if last.close > last.open else 0
        down = 1 if last.close < last.open else 0
        mp = self.data.setdefault(pair, {}).setdefault(fp, {"n": 0, "up": 0, "down": 0})
        mp["n"] += 1
        mp["up"] += up
        mp["down"] += down

    def score(self, pair: str, bars: Sequence[Candle], n: int = 5) -> Tuple[int, float, int]:
        """Return (direction, confidence, n). direction +1=UP,-1=DOWN,0=none."""
        fp = fingerprint(bars, n=n)
        if not fp:
            return 0, 0.0, 0
        mp = self.data.get(pair, {}).get(fp)
        if not mp:
            return 0, 0.0, 0
        nobs = int(mp.get("n", 0))
        up = int(mp.get("up", 0))
        down = int(mp.get("down", 0))
        if nobs < 8:
            return 0, 0.0, nobs
        # Laplace smoothing
        p_up = (up + 1) / (nobs + 2)
        p_down = (down + 1) / (nobs + 2)
        if p_up >= p_down:
            return 1, p_up - 0.5, nobs
        return -1, p_down - 0.5, nobs
