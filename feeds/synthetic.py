"""Synthetic candle generator for LOCAL PIPELINE VERIFICATION ONLY.

Not real Quotex data. Two modes:
  - drift=0: pure random walk (no edge -> engine should emit few/no signals)
  - drift>0: weak causal momentum (used by tests to prove online learning works)
"""
from __future__ import annotations

import math
import random

from core.candles import Candle
from .base import IterableFeed


def generate(pairs: list[str], count: int = 600, expiry: int = 60,
             drift: float = 0.0, seed: int = 42, start_ts: int | None = None):
    rng = random.Random(seed)
    base_ts = start_ts or (int(__import__("time").time()) - count * expiry)
    out: list[Candle] = []
    for pi, pair in enumerate(pairs):
        price = 100.0 + pi
        mom = 0.0
        for i in range(count):
            ts = base_ts + i * expiry
            o = price
            shock = rng.gauss(0.0, 0.0007)
            mom = 0.35 * mom + drift * shock
            ret = shock + mom
            c = o * (1.0 + ret)
            hi = max(o, c) * (1.0 + abs(rng.gauss(0, 0.00025)))
            lo = min(o, c) * (1.0 - abs(rng.gauss(0, 0.00025)))
            out.append(Candle(pair, ts, o, hi, lo, c, expiry))
            price = c
    return out


class SyntheticFeed(IterableFeed):
    def __init__(self, pairs: list[str], count: int = 600, expiry: int = 60,
                 drift: float = 0.0, seed: int = 42):
        super().__init__(generate(pairs, count, expiry, drift, seed))
