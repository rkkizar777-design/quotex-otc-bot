"""Import MAX 1m historical candles for every Quotex currency pair and optimize strategies.

Usage:
    python tools/import_history.py [--limit 2000] [--optimize]

Downloads from the public xcharts.live chart API (Referer header, no login), stores
append-only per pair per UTC day, then runs the all-combinations 1m TA search and
writes the best strategy FOR EACH PAIR to config/strategies.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.candles import Candle, CandleStore
from core.pairing import is_currency_pair, normalize_pair
from core.strategy import optimize_pair, save_strategies
from feeds.xcharts_live import REST_HEADERS, REST_URL, to_xcharts_symbol


def download(pair: str, limit: int, session: requests.Session) -> tuple[str, list[Candle]]:
    sym = to_xcharts_symbol(pair)
    r = session.get(REST_URL, params={"symbol": sym, "interval": "1m", "limit": limit}, timeout=30)
    r.raise_for_status()
    rows = r.json().get("candles") or []
    bars = []
    for c in rows:
        try:
            # XCharts 'time' = candle START; engine candle.ts = candle CLOSE
            bar = Candle(pair, int(c["time"]) + 60, float(c["open"]), float(c["high"]),
                         float(c["low"]), float(c["close"]), 60)
            bar.validate()
            bars.append(bar)
        except (ValueError, KeyError, TypeError):
            continue
    return pair, bars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--payout", type=float, default=85.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-optimize", action="store_true")
    a = ap.parse_args()

    with open(os.path.join(ROOT, "config", "pairs.json"), encoding="utf-8") as f:
        pairs = sorted({normalize_pair(p) for p in json.load(f)["pairs"] if is_currency_pair(p)})
    print(f"[import] {len(pairs)} currency pairs, requesting up to {a.limit} 1m candles each", flush=True)

    session = requests.Session()
    session.headers.update(REST_HEADERS)
    store = CandleStore(os.path.join(ROOT, "data", "candles"))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(lambda p: download(p, a.limit, session), pairs))

    total_new = 0
    for pair, bars in results:
        if not bars:
            print(f"[import] WARNING: no candles for {pair}", flush=True)
            continue
        # drop the currently forming candle (start + 60 > now)
        now = int(time.time())
        closed = [b for b in bars if b.ts <= now]
        new = sum(1 for b in closed if store.append(b))
        total_new += new
        print(f"[import] {pair:12s} fetched={len(bars):4d} new={new:4d} "
              f"range={closed[0].ts}..{closed[-1].ts}", flush=True)
    print(f"[import] done in {time.time()-t0:.1f}s, {total_new} new candles stored", flush=True)

    if a.no_optimize:
        return

    print(f"\n[optimize] all-combinations 1m TA search, payout={a.payout}%", flush=True)
    t1 = time.time()
    out = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "payout": a.payout, "expiry_seconds": 60, "signal_offset_seconds": -30,
           "max_signals_per_4min": 1, "pairs": {}}
    for pair in pairs:
        bars = store.history(pair)
        top = optimize_pair(bars, a.payout)
        if not top:
            print(f"[optimize] {pair}: insufficient history ({len(bars)} bars)", flush=True)
            continue
        best = top[0]
        out["pairs"][pair] = {"best": best.to_dict(), "top": [s.to_dict() for s in top[:5]],
                              "bars": len(bars)}
        print(f"[optimize] {pair:12s} bars={len(bars):4d} {best.spec:52s} "
              f"train={best.win_rate:.1%} oos={best.oos_win_rate:.1%} "
              f"n_oos={best.oos_signals:3d} score={best.score:+.3f}", flush=True)
    path = os.path.join(ROOT, "config", "strategies.json")
    save_strategies(path, out)
    n = len(out["pairs"])
    avg_oos = sum(v["best"]["oos_win_rate"] for v in out["pairs"].values()) / max(1, n)
    print(f"\n[optimize] saved {n} per-pair strategies -> {path} in {time.time()-t1:.1f}s "
          f"| mean OOS win rate {avg_oos:.1%}", flush=True)
    print("[note] OTC candle data is noisy; backtest win rates are historical estimates, not guarantees.", flush=True)


if __name__ == "__main__":
    main()
