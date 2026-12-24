"""Walk-forward backtest on recorded or synthetic candles (causal, no lookahead).

Usage:
  python tools/backtest.py --feed synthetic --pairs EURUSD_otc,GBPUSD_otc --count 1500 --drift 0.4
  python tools/backtest.py --feed replay
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.candles import Candle
from core.engine import SignalEngine
from feeds.replay import ReplayFeed
from feeds.synthetic import SyntheticFeed


def run(feed, cfg: dict, verbose: bool = False) -> dict:
    engine = SignalEngine(cfg)
    n = 0
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    payout = engine.pairs.default_payout / 100.0

    def on_signal(s):
        nonlocal equity, peak, max_dd
        if verbose:
            print(f"SIGNAL {s['pair']} {'UP' if s['direction'] else 'DOWN'} "
                  f"conf={s['confidence']:.3f} be={s['breakeven']:.3f} ts={s['ts']}", flush=True)

    engine.on_signal = on_signal
    for c in feed:
        engine.on_candle(c)
        n += 1
    # recompute equity from signal log (chronological by ts)
    rows = list(csv.DictReader(open(engine._signal_file, encoding="utf-8")))
    rows.sort(key=lambda r: int(r["ts"]))
    for r in rows:
        equity += payout if int(r["won"]) else -1.0
        peak = max(peak, equity)
        max_dd = min(max_dd, equity - peak)

    s = engine.stats()
    s["equity_units"] = round(equity, 2)
    s["max_drawdown_units"] = round(max_dd, 2)
    s["by_pair"] = {}
    for r in rows:
        d = s["by_pair"].setdefault(r["pair"], {"signals": 0, "won": 0})
        d["signals"] += 1
        d["won"] += int(r["won"])
    for p, d in s["by_pair"].items():
        d["win_rate"] = round(d["won"] / d["signals"], 4) if d["signals"] else 0
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feed", choices=["synthetic", "replay"], default="synthetic")
    ap.add_argument("--pairs", default="EURUSD_otc,GBPUSD_otc,USDJPY_otc,AUDUSD_otc")
    ap.add_argument("--count", type=int, default=1200)
    ap.add_argument("--drift", type=float, default=0.0)
    ap.add_argument("--expiry", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="qx-bt-")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    cfg["data_dir"] = os.path.join(tmp, "candles")
    cfg["signal_log"] = os.path.join(tmp, "signals.csv")
    cfg["outcome_log"] = os.path.join(tmp, "outcomes.csv")
    cfg["weights_dir"] = os.path.join(tmp, "weights")
    cfg["pairs_file"] = os.path.join(tmp, "pairs.json")
    cfg["expiry_seconds"] = a.expiry

    if a.feed == "synthetic":
        feed = SyntheticFeed(a.pairs.split(","), a.count, a.expiry, a.drift, a.seed)
    else:
        feed = ReplayFeed(os.path.join(ROOT, cfg["data_dir"]))
        if not feed._candles:
            print("No recorded candles in data/candles yet. Run --feed synthetic or connect a live feed first.")
            return

    res = run(feed, cfg, a.verbose)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
