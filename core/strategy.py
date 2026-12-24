"""Combinatorial 1m TA strategy search (pure Python, causal, per-currency-pair).

Timing model (strictly causal):
  * Target trade candle = bar i, which starts at start_i and closes at start_i + 60.
  * Signal is emitted 30s BEFORE start_i, i.e. at start_i - 30.
  * At that instant the last COMPLETED bar is i-2 (start start_i-120, close start_i-60).
    Bar i-1 (start start_i-60) is still forming, so features may only use bars[:i-1].
  * Outcome = direction of bar i itself: UP if close_i > open_i else DOWN.

All indicators are computed on completed bars only, so no lookahead is possible.
"""
from __future__ import annotations

import itertools
import json
import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from .candles import Candle


# --------------------------- basic TA primitives ---------------------------

def sma(vals: Sequence[float], p: int) -> List[float]:
    out, s = [], 0.0
    for i, v in enumerate(vals):
        s += v
        if i >= p:
            s -= vals[i - p]
        out.append(s / min(i + 1, p))
    return out


def ema(vals: Sequence[float], p: int) -> List[float]:
    k = 2.0 / (p + 1.0)
    out = []
    prev = vals[0] if vals else 0.0
    for v in vals:
        prev = v * k + prev * (1.0 - k)
        out.append(prev)
    return out


def rsi(vals: Sequence[float], p: int) -> List[float]:
    out = [50.0] * len(vals)
    if len(vals) < 2:
        return out
    gain = loss = 0.0
    for i in range(1, len(vals)):
        d = vals[i] - vals[i - 1]
        g, l = max(d, 0.0), max(-d, 0.0)
        if i <= p:
            gain += g
            loss += l
            ag, al = gain / i, loss / i
        else:
            gain = gain * (p - 1) / p + g
            loss = loss * (p - 1) / p + l
            ag, al = gain / p, loss / p
        out[i] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def atr(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], p: int) -> List[float]:
    trs = [highs[0] - lows[0]] + [
        max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        for i in range(1, len(closes))
    ]
    return sma(trs, p)


def macd_hist(vals: Sequence[float], f: int, s: int, sig: int) -> List[float]:
    ef, es = ema(vals, f), ema(vals, s)
    line = [a - b for a, b in zip(ef, es)]
    esig = ema(line, sig)
    return [a - b for a, b in zip(line, esig)]


def bollinger(vals: Sequence[float], p: int, k: float) -> Tuple[List[float], List[float], List[float]]:
    mid = sma(vals, p)
    upper, lower = [], []
    for i in range(len(vals)):
        lo = max(0, i - p + 1)
        win = vals[lo:i + 1]
        m = mid[i]
        sd = math.sqrt(sum((x - m) ** 2 for x in win) / len(win))
        upper.append(m + k * sd)
        lower.append(m - k * sd)
    return mid, upper, lower


def stoch_k(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float],
            p: int, smooth: int) -> List[float]:
    raw = []
    for i in range(len(closes)):
        lo = max(0, i - p + 1)
        hh, ll = max(highs[lo:i + 1]), min(lows[lo:i + 1])
        raw.append(50.0 if hh == ll else 100.0 * (closes[i] - ll) / (hh - ll))
    return sma(raw, smooth)


def slope_sign(vals: Sequence[float], p: int) -> float:
    if len(vals) < p:
        return 0.0
    w = vals[-p:]
    n = len(w)
    mx = (n - 1) / 2.0
    my = sum(w) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(w))
    return num  # sign only matters


# --------------------------- condition library -----------------------------

class BarArrays:
    def __init__(self, bars: Sequence[Candle]):
        self.bars = list(bars)
        self.opens = [c.open for c in self.bars]
        self.highs = [c.high for c in self.bars]
        self.lows = [c.low for c in self.bars]
        self.closes = [c.close for c in self.bars]
        self.labels = [1 if c.close > c.open else 0 for c in self.bars]
        self._cache: Dict[str, list] = {}

    def get(self, key: str) -> list:
        if key in self._cache:
            return self._cache[key]
        arr = _build_condition(key, self)
        self._cache[key] = arr
        return arr


def _build_condition(key: str, a: BarArrays) -> List[int]:
    """Return dirs[j] in {-1,0,1} computed from bars[:j+1] (causal at bar j)."""
    n = len(a.bars)
    parts = key.split("_")
    kind = parts[0]
    z = [0] * n

    def sign(x: float, eps: float = 0.0) -> int:
        return 1 if x > eps else (-1 if x < -eps else 0)

    if kind == "mom":
        lb = int(parts[1])
        for i in range(lb, n):
            z[i] = sign(a.closes[i] - a.closes[i - lb])
    elif kind == "ema":
        f, s = int(parts[1]), int(parts[2])
        ef, es = ema(a.closes, f), ema(a.closes, s)
        for i in range(n):
            z[i] = sign(ef[i] - es[i])
    elif kind == "emacross":
        f, s = int(parts[1]), int(parts[2])
        ef, es = ema(a.closes, f), ema(a.closes, s)
        for i in range(1, n):
            prev = ef[i - 1] - es[i - 1]
            cur = ef[i] - es[i]
            z[i] = 1 if prev <= 0 < cur else (-1 if prev >= 0 > cur else 0)
    elif kind == "sma":
        f, s = int(parts[1]), int(parts[2])
        mf, ms = sma(a.closes, f), sma(a.closes, s)
        for i in range(n):
            z[i] = sign(mf[i] - ms[i])
    elif kind == "rsi":
        p, lo, hi, mode = int(parts[1]), float(parts[2]), float(parts[3]), parts[4]
        r = rsi(a.closes, p)
        for i in range(n):
            if r[i] < lo:
                z[i] = 1 if mode == "rev" else -1
            elif r[i] > hi:
                z[i] = -1 if mode == "rev" else 1
    elif kind == "macd":
        f, s, sig = int(parts[1]), int(parts[2]), int(parts[3])
        h = macd_hist(a.closes, f, s, sig)
        for i in range(n):
            z[i] = sign(h[i])
    elif kind == "bb":
        p, k, mode = int(parts[1]), float(parts[2]), parts[3]
        mid, up, lo = bollinger(a.closes, p, k)
        for i in range(n):
            if mode == "rev":
                z[i] = 1 if a.closes[i] < lo[i] else (-1 if a.closes[i] > up[i] else 0)
            else:
                z[i] = 1 if a.closes[i] > up[i] else (-1 if a.closes[i] < lo[i] else 0)
    elif kind == "stoch":
        p, sm, lo, hi = int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])
        k = stoch_k(a.highs, a.lows, a.closes, p, sm)
        for i in range(n):
            if k[i] < lo:
                z[i] = 1
            elif k[i] > hi:
                z[i] = -1
    elif kind == "slope":
        p = int(parts[1])
        for i in range(p - 1, n):
            z[i] = sign(slope_sign(a.closes[i - p + 1:i + 1], p))
    elif kind == "range":
        p = int(parts[1])
        for i in range(p - 1, n):
            win = a.closes[i - p + 1:i + 1]
            lo, hi = min(win), max(win)
            if hi > lo:
                pos = (a.closes[i] - lo) / (hi - lo)
                z[i] = 1 if pos < 0.25 else (-1 if pos > 0.75 else 0)
    elif kind == "atrbrk":
        p, mult = int(parts[1]), float(parts[2])
        at = atr(a.highs, a.lows, a.closes, p)
        for i in range(1, n):
            d = a.closes[i] - a.closes[i - 1]
            if d > mult * at[i]:
                z[i] = 1
            elif d < -mult * at[i]:
                z[i] = -1
    elif kind == "streak":
        k = int(parts[1])
        for i in range(k, n):
            ups = all(a.closes[j] > a.closes[j - 1] for j in range(i - k + 1, i + 1))
            downs = all(a.closes[j] < a.closes[j - 1] for j in range(i - k + 1, i + 1))
            z[i] = 1 if ups else (-1 if downs else 0)
    elif kind == "engulf":
        for i in range(1, n):
            pb, pc = a.opens[i - 1], a.closes[i - 1]
            ob, oc = a.opens[i], a.closes[i]
            if pb > pc and ob < oc and ob <= pc and oc >= pb:
                z[i] = 1
            elif pb < pc and ob > oc and ob >= pc and oc <= pb:
                z[i] = -1
    elif kind == "hammer":
        for i in range(1, n):
            o, h, l, c = a.opens[i], a.highs[i], a.lows[i], a.closes[i]
            body, rng = abs(c - o), h - l
            if rng > 0 and body <= 0.35 * rng:
                if (c - o) > 0 and (l - min(o, c)) > 2 * body:
                    z[i] = 1
                elif (o - c) > 0 and (max(o, c) - h) > 2 * body:
                    z[i] = -1
    elif kind == "inside":
        for i in range(1, n):
            if a.highs[i] < a.highs[i - 1] and a.lows[i] > a.lows[i - 1]:
                z[i] = 1 if a.closes[i] > a.opens[i] else -1
    else:
        raise ValueError(f"unknown condition: {key}")
    return z


def all_conditions() -> List[str]:
    conds = []
    conds += [f"mom_{k}" for k in (1, 2, 3, 5, 8)]
    conds += [f"ema_{f}_{s}" for f, s in ((3, 8), (5, 13), (8, 21), (12, 26), (5, 20))]
    conds += [f"emacross_{f}_{s}" for f, s in ((3, 8), (5, 13), (8, 21))]
    conds += [f"sma_{f}_{s}" for f, s in ((5, 20), (10, 30))]
    conds += [f"rsi_{p}_{lo}_{hi}_{m}" for p in (7, 14)
              for lo, hi in ((30, 70), (40, 60)) for m in ("rev", "trend")]
    conds += [f"macd_{f}_{s}_{g}" for f, s, g in ((12, 26, 9), (8, 21, 5))]
    conds += [f"bb_{p}_{k}_{m}" for p in (10, 20) for k in (1.5, 2.0) for m in ("rev", "brk")]
    conds += ["stoch_14_3_20_80"]
    conds += [f"slope_{p}" for p in (5, 10, 20)]
    conds += ["range_15"]
    conds += ["atrbrk_14_0.5"]
    conds += ["streak_2", "streak_3", "engulf", "hammer", "inside"]
    return list(dict.fromkeys(conds))


# --------------------------- strategy spec + scoring -----------------------

@dataclass
class Strategy:
    spec: str                      # e.g. "rsi_7_30_70_rev AND mom_3"
    primary: str
    secondary: str = ""
    filt: str = ""
    win_rate: float = 0.0
    oos_win_rate: float = 0.0
    expectancy: float = 0.0
    oos_expectancy: float = 0.0
    oos_signals: int = 0
    score: float = -999.0

    def direction(self, arrs: BarArrays, j: int) -> int:
        """Direction at completed-bar index j (call with j = i-2 for target bar i)."""
        d = arrs.get(self.primary)[j]
        if self.secondary:
            d2 = arrs.get(self.secondary)[j]
            if d == 0 or d2 == 0 or d != d2:
                return 0
        if self.filt and arrs.get(self.filt)[j] == 0:
            return 0
        return d

    def to_dict(self) -> dict:
        return {
            "spec": self.spec, "primary": self.primary,
            "secondary": self.secondary, "filter": self.filt,
            "win_rate": round(self.win_rate, 4),
            "oos_win_rate": round(self.oos_win_rate, 4),
            "expectancy": round(self.expectancy, 4),
            "oos_expectancy": round(self.oos_expectancy, 4),
            "oos_signals": self.oos_signals,
            "score": round(self.score, 4),
        }

    @staticmethod
    def from_dict(d: dict) -> "Strategy":
        return Strategy(
            spec=d["spec"], primary=d["primary"],
            secondary=d.get("secondary", ""), filt=d.get("filter", ""),
            win_rate=float(d.get("win_rate", 0)), oos_win_rate=float(d.get("oos_win_rate", 0)),
            expectancy=float(d.get("expectancy", 0)), oos_expectancy=float(d.get("oos_expectancy", 0)),
            oos_signals=int(d.get("oos_signals", 0)), score=float(d.get("score", -999)),
        )


def _score_rule(dirs: List[int], labels: List[int], lo: int, hi: int,
                payout: float) -> Tuple[float, float, int]:
    """Expectancy and win rate over target indices [lo, hi)."""
    n = w = 0
    for i in range(lo, hi):
        d = dirs[i]
        if d == 0:
            continue
        n += 1
        if (1 if d > 0 else 0) == labels[i]:
            w += 1
    if not n:
        return 0.0, 0.0, 0
    wr = w / n
    return wr * payout - (1.0 - wr), wr, n


def signal_dirs(strat: Strategy, arrs: BarArrays) -> List[int]:
    """Direction for every target bar i; index i-2 is the last completed bar at decision time."""
    n = len(arrs.bars)
    p = arrs.get(strat.primary)
    q = arrs.get(strat.secondary) if strat.secondary else None
    f = arrs.get(strat.filt) if strat.filt else None
    out = [0] * n
    for i in range(2, n):
        d = p[i - 2]
        if d == 0:
            continue
        if q is not None:
            d2 = q[i - 2]
            if d2 == 0 or d2 != d:
                continue
        if f is not None and f[i - 2] == 0:
            continue
        out[i] = d
    return out


def optimize_pair(bars: Sequence[Candle], payout: float = 85.0,
                  min_train: int = 35, min_oos: int = 25) -> List[Strategy]:
    """All-combinations search over basic 1m TA, ranked by walk-forward robustness.

    Uses 4 walk-forward validation folds instead of a single holdout so a lucky
    15-signal streak cannot win. Penalizes train/OOS gaps and small samples.
    """
    arrs = BarArrays(bars)
    n = len(arrs.bars)
    if n < 200:
        return []
    conds = all_conditions()
    arrays = {k: arrs.get(k) for k in conds}
    labels = arrs.labels
    cut = int(n * 0.50)
    folds = [(int(n * a), int(n * b)) for a, b in
             ((0.50, 0.625), (0.625, 0.75), (0.75, 0.875), (0.875, 1.0))]
    p = payout / 100.0

    def build(primary: str, secondary: str = "", filt: str = "") -> Tuple[List[int], Strategy]:
        spec = primary + (f" AND {secondary}" if secondary else "") + (f" IF {filt}" if filt else "")
        a = arrays[primary]
        b = arrays[secondary] if secondary else None
        c = arrays[filt] if filt else None
        dirs = [0] * n
        for i in range(2, n):
            j = i - 2
            d = a[j]
            if d == 0:
                continue
            if b is not None and b[j] != d:
                continue
            if c is not None and c[j] == 0:
                continue
            dirs[i] = d
        return dirs, Strategy(spec, primary, secondary, filt)

    def rank(dirs: List[int], st: Strategy) -> Strategy | None:
        e1, w1, n1 = _score_rule(dirs, labels, 2, cut, p)
        e2, w2, n2 = _score_rule(dirs, labels, cut, n, p)
        if n1 < min_train or n2 < min_oos:
            return None
        fold_e = [_score_rule(dirs, labels, lo, hi, p)[0] for lo, hi in folds]
        fold_n = [_score_rule(dirs, labels, lo, hi, p)[2] for lo, hi in folds]
        # weight fold expectancy by sample size, penalize inconsistency & overfit gap
        total_fn = sum(fold_n)
        if total_fn < min_oos:
            return None
        wf = sum(e * k for e, k in zip(fold_e, fold_n)) / total_fn
        consistency = sum(e for e in fold_e) / len(fold_e)
        shrinkage = math.sqrt(n2 / (n2 + 40.0))
        complexity = 0.006 * (1 + bool(st.secondary) + bool(st.filt))
        overfit = 0.20 * max(0.0, e1 - e2)
        score = (0.30 * wf + 0.70 * consistency) * shrinkage - overfit - complexity
        st.win_rate, st.expectancy, st.oos_win_rate = w1, e1, w2
        st.oos_expectancy, st.oos_signals, st.score = e2, n2, score
        return st

    ranked: List[Strategy] = []
    # Stage 1: all single conditions and all 2-condition AND combinations
    candidates: List[Tuple[str, str]] = [(k, "") for k in conds]
    candidates += [(a, b) for a, b in itertools.combinations(conds, 2)]
    for primary, secondary in candidates:
        dirs, st = build(primary, secondary)
        s = rank(dirs, st)
        if s:
            ranked.append(s)
    ranked.sort(key=lambda x: x.score, reverse=True)

    # Stage 2: add a filter to the best stage-1 rules
    top = [s for s in ranked[:12] if not s.filt]
    best_map = {s.spec: s for s in ranked}
    for base in top:
        for f in conds:
            if f == base.primary or f == base.secondary:
                continue
            dirs, st = build(base.primary, base.secondary, f)
            s = rank(dirs, st)
            if s and (s.spec not in best_map or s.score > best_map[s.spec].score):
                best_map[s.spec] = s
    return sorted(best_map.values(), key=lambda x: x.score, reverse=True)[:20]


def save_strategies(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_strategies(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)
