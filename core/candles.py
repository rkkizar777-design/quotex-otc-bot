"""Validated candle model and append-only local CSV archive.

One file per pair per UTC day: data/candles/<pair>/<YYYY-MM-DD>.csv
Candles are never overwritten or deleted; duplicate timestamps are ignored.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import os
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

FIELDS = ("pair", "ts", "open", "high", "low", "close", "expiry")


@dataclass(frozen=True)
class Candle:
    pair: str
    ts: int            # epoch seconds of the candle CLOSE
    open: float
    high: float
    low: float
    close: float
    expiry: int = 60   # candle duration in seconds

    def validate(self) -> None:
        if not self.pair or not isinstance(self.pair, str):
            raise ValueError("candle pair is required")
        if self.ts <= 0:
            raise ValueError("candle ts must be positive epoch seconds")
        if any(v <= 0 or v != v or v == float("inf") for v in (self.open, self.high, self.low, self.close)):
            raise ValueError("candle prices must be finite positive numbers")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close) or self.low > self.high:
            raise ValueError(f"invalid OHLC: {self}")

    @property
    def utc_day(self) -> str:
        return dt.datetime.fromtimestamp(self.ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")

    def row(self) -> dict:
        return {
            "pair": self.pair, "ts": self.ts,
            "open": self.open, "high": self.high, "low": self.low,
            "close": self.close, "expiry": self.expiry,
        }

    @staticmethod
    def from_row(r: dict) -> "Candle":
        return Candle(
            pair=str(r["pair"]), ts=int(r["ts"]),
            open=float(r["open"]), high=float(r["high"]),
            low=float(r["low"]), close=float(r["close"]),
            expiry=int(r.get("expiry") or 60),
        )


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "unknown"


class CandleStore:
    """Append-only local archive with an in-memory rolling window per pair."""

    def __init__(self, root: str, window: int = 2000):
        self.root = root
        self.window = window
        os.makedirs(root, exist_ok=True)
        self._mem: dict[str, List[Candle]] = {}
        self._seen: dict[str, set[int]] = {}

    def _path(self, pair: str, day: str) -> str:
        d = os.path.join(self.root, safe_name(pair))
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{day}.csv")

    def _load_pair(self, pair: str) -> None:
        if pair in self._mem:
            return
        d = os.path.join(self.root, safe_name(pair))
        rows: List[Candle] = []
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                fp = os.path.join(d, fn)
                if fn.endswith(".csv.gz"):
                    opener = lambda p=fp: gzip.open(p, "rt", newline="", encoding="utf-8")
                elif fn.endswith(".csv"):
                    opener = lambda p=fp: open(p, newline="", encoding="utf-8")
                else:
                    continue
                with opener() as f:
                    for r in csv.DictReader(f):
                        try:
                            c = Candle.from_row(r)
                            if c.pair == pair:
                                c.validate()
                                rows.append(c)
                        except (ValueError, KeyError, TypeError):
                            continue
        rows.sort(key=lambda c: c.ts)
        rows = rows[-self.window:]
        self._mem[pair] = rows
        self._seen[pair] = {c.ts for c in rows}

    def append(self, candle: Candle) -> bool:
        """Persist a candle; returns False if it was a duplicate."""
        candle.validate()
        self._load_pair(candle.pair)
        if candle.ts in self._seen[candle.pair]:
            return False
        p = self._path(candle.pair, candle.utc_day)
        new = not os.path.exists(p)
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(candle.row())
        self._mem[candle.pair].append(candle)
        self._mem[candle.pair] = self._mem[candle.pair][-self.window:]
        self._seen[candle.pair].add(candle.ts)
        if len(self._seen[candle.pair]) > self.window * 2:
            self._seen[candle.pair] = {c.ts for c in self._mem[candle.pair]}
        return True

    def history(self, pair: str) -> List[Candle]:
        self._load_pair(pair)
        return list(self._mem[pair])

    def pairs(self) -> List[str]:
        if not os.path.isdir(self.root):
            return []
        return sorted(d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d)))

    def iter_all(self) -> Iterable[List[Candle]]:
        for pair in self.pairs():
            yield self.history(pair)

    def compact_old(self, keep_days: int = 14) -> int:
        """Gzip daily CSVs older than keep_days (keeps all data, shrinks disk ~8x)."""
        cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=keep_days)).strftime("%Y-%m-%d")
        count = 0
        for pair_dir in self.pairs():
            d = os.path.join(self.root, pair_dir)
            for fn in os.listdir(d):
                if not fn.endswith(".csv") or fn[:10] >= cutoff:
                    continue
                src, dst = os.path.join(d, fn), os.path.join(d, fn + ".gz")
                if os.path.exists(dst):
                    continue
                try:
                    with open(src, "rb") as fi, gzip.open(dst + ".tmp", "wb") as fo:
                        fo.write(fi.read())
                    os.replace(dst + ".tmp", dst)
                    os.remove(src)
                    count += 1
                except OSError:
                    continue
        return count
