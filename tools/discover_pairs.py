"""Discover which Quotex currency-pair symbols exist on xcharts.live chart API.

No login/session needed: only the public chart Referer header.
"""
from __future__ import annotations

import itertools
import json
import sys

import requests

ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.pairing import is_currency_pair

BASE = "https://xcharts.live/api/market/quotex/"
HEADERS = {
    "Referer": "https://xcharts.live/chart/",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}
MAJORS = ("EUR", "USD", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD")


def fetch(symbol: str, interval: str = "1m", limit: int = 3) -> dict:
    r = requests.get(BASE, params={"symbol": symbol, "interval": interval, "limit": limit},
                     headers=HEADERS, timeout=12)
    try:
        return r.json()
    except ValueError:
        return {"error": f"HTTP {r.status_code}"}


def main():
    candidates = [f"{a}{b}-OTCq" for a, b in itertools.permutations(MAJORS, 2)]
    found = []
    for s in candidates:
        if not is_currency_pair(s):
            continue
        d = fetch(s)
        n = len(d.get("candles") or [])
        if n:
            found.append(s)
            print(f"OK  {s:16s} candles={n} first={d['candles'][-1]['time']} close={d['candles'][-1]['close']}", flush=True)
    print(f"\nFOUND {len(found)} / {len(candidates)} currency pairs")
    with open(ROOT + "/config/discovered_pairs.json", "w", encoding="utf-8") as f:
        json.dump(found, f, indent=2)


if __name__ == "__main__":
    main()
