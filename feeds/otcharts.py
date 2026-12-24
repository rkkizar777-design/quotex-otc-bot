"""Optional free OTCharts REST candle feed (Quotex OTC, no Quotex session).

Free key: 5 instruments, 1,500 requests/week, no live stream (REST candles only).
Useful for bootstrapping historical candles or testing without an XCharts session.
Get a free key at https://otcharts.com/quotex-api and put it in
config/otcharts.local.json as {"api_key": "..."}.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, List

import requests

from core.candles import Candle
from .base import CandleFeed

BASE = "https://otcharts.com/v1"


def _headers(key: str) -> dict:
    return {"Authorization": f"Bearer {key}", "Accept": "application/json"}


def fetch_symbols(key: str) -> List[str]:
    r = requests.get(f"{BASE}/symbols", params={"venue": "quotex"}, headers=_headers(key), timeout=15)
    r.raise_for_status()
    d = r.json()
    items = d.get("symbols") or d.get("instruments") or d if isinstance(d, list) else d.get("symbols") or []
    return [str(s.get("symbol") if isinstance(s, dict) else s) for s in items]


def fetch_candles(key: str, symbol: str, tf: int = 60, limit: int = 100) -> List[Candle]:
    r = requests.get(f"{BASE}/candles", params={"venue": "quotex", "symbol": symbol, "tf": tf, "limit": limit},
                     headers=_headers(key), timeout=15)
    r.raise_for_status()
    out = []
    for b in (r.json().get("candles") or []):
        try:
            c = Candle(symbol, int(b["time"]), float(b["open"]), float(b["high"]),
                       float(b["low"]), float(b["close"]), tf)
            c.validate()
            out.append(c)
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(out, key=lambda c: c.ts)


class OTChartsFeed(CandleFeed):
    def __init__(self, config_path: str = "config/otcharts.local.json", tf: int = 60,
                 poll_seconds: int = 60, on_pair: Callable[[str], None] | None = None):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"{config_path} missing; create it with {{\"api_key\": \"...\"}}")
        with open(config_path, encoding="utf-8") as f:
            self.key = str(json.load(f).get("api_key") or "").strip()
        if not self.key:
            raise ValueError("api_key empty in otcharts.local.json")
        self.tf, self.poll_seconds, self.on_pair = tf, poll_seconds, on_pair
        self._pairs = fetch_symbols(self.key)
        if on_pair:
            for p in self._pairs:
                on_pair(p)

    def list_pairs(self) -> List[str]:
        return list(self._pairs)

    def run(self, on_candle: Callable[[Candle], None]) -> None:
        while True:
            cycle = time.time()
            for pair in self._pairs:
                try:
                    for c in fetch_candles(self.key, pair, self.tf, 10):
                        on_candle(c)
                except Exception as e:
                    print(f"[otcharts] {pair}: {e}", flush=True)
            wait = self.poll_seconds - (time.time() - cycle)
            if wait > 0:
                time.sleep(wait)
