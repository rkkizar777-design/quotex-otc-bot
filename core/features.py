"""Causal feature extraction.

feature_vector(window) ONLY sees the candles passed to it, ending at the
signal candle. It never receives future data, so lookahead is structurally
impossible. Call with hist[:i+1].
"""
from __future__ import annotations

import math
from typing import List, Sequence

from .candles import Candle

FEATURE_NAMES = (
    "ret1", "ret3", "ret5",
    "ema_gap", "rsi14", "mom10",
    "vol10", "body", "range_rel",
    "pos10", "slope8", "wick_up",
)
MIN_CANDLES = 30


def _ema(vals: Sequence[float], period: int) -> float:
    k = 2.0 / (period + 1)
    e = vals[0]
    for v in vals[1:]:
        e = v * k + e * (1 - k)
    return e


def _rsi(closes: Sequence[float], period: int = 14) -> float:
    gains = losses = 0.0
    for a, b in zip(closes[-period - 1:-1], closes[-period:]):
        d = b - a
        if d >= 0:
            gains += d
        else:
            losses -= d
    if losses <= 1e-12:
        return 1.0
    rs = gains / losses
    return 1.0 - 1.0 / (1.0 + rs)


def _slope(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(vals) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(vals))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / (den + 1e-12) / (abs(my) + 1e-12)


def feature_vector(window: Sequence[Candle]) -> List[float] | None:
    if len(window) < MIN_CANDLES:
        return None
    closes = [c.close for c in window]
    last = window[-1]
    if len(closes) < 11:
        return None

    def ret(n: int) -> float:
        return (closes[-1] - closes[-1 - n]) / (closes[-1 - n] + 1e-12)

    rets = [(closes[i] - closes[i - 1]) / (closes[i - 1] + 1e-12) for i in range(len(closes) - 9, len(closes))]
    mean = sum(rets) / len(rets)
    vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))

    hi10 = max(c.high for c in window[-10:])
    lo10 = min(c.low for c in window[-10:])
    span = last.high - last.low

    feats = [
        ret(1),
        ret(3),
        ret(5),
        (_ema(closes, 5) - _ema(closes, 15)) / (closes[-1] + 1e-12),
        _rsi(closes) - 0.5,
        ret(10),
        vol,
        (last.close - last.open) / (span + 1e-12),
        span / (last.close + 1e-12),
        (last.close - lo10) / (hi10 - lo10 + 1e-12) - 0.5,
        _slope(closes[-8:]),
        (last.high - max(last.open, last.close)) / (last.close + 1e-12),
    ]
    if any(not math.isfinite(v) for v in feats):
        return None
    return [max(-5.0, min(5.0, v)) for v in feats]
