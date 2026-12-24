"""Replay recorded candles from the local archive (backtest / dry run)."""
from __future__ import annotations

import os

from core.candles import Candle, CandleStore
from .base import IterableFeed


class ReplayFeed(IterableFeed):
    def __init__(self, store_root: str, pairs: list[str] | None = None, limit: int = 100000):
        store = CandleStore(store_root)
        names = pairs or store.pairs()
        candles: list[Candle] = []
        for pair in names:
            candles.extend(store.history(pair)[-limit:])
        candles.sort(key=lambda c: (c.ts, c.pair))
        super().__init__(candles)
