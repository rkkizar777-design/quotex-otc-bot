"""Local bot runner: reads candles -> emits signals -> learns continuously.

Usage:
  python tools/run.py --feed synthetic --count 2000 --drift 0.4
  python tools/run.py --feed replay
  python tools/run.py --feed xcharts       # your signed-in xcharts.live session
  python tools/run.py --feed otcharts      # free OTCharts key (5 pairs, REST)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.engine import SignalEngine
from core.pairing import PairManager
from feeds.otcharts import OTChartsFeed
from feeds.replay import ReplayFeed
from feeds.synthetic import SyntheticFeed
from feeds.xcharts_live import XChartsLiveFeed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feed", choices=["synthetic", "replay", "xcharts", "otcharts"], default="synthetic")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--count", type=int, default=5000)
    ap.add_argument("--drift", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stats-every", type=int, default=100)
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    for k, v in list(cfg.items()):
        if isinstance(v, str) and not os.path.isabs(v):
            cfg[k] = os.path.join(ROOT, v)
    engine = SignalEngine(cfg)
    engine.load_weights()
    if not a.pairs:
        pm = PairManager(cfg["pairs_file"])
        engine.pairs.discover(pm.pairs)

    def on_pair(name: str):
        new = engine.pairs.discover([name])
        if new:
            print(f"[pairs] discovered currency pair: {new[0]} (total {len(engine.pairs.pairs)})", flush=True)

    def on_signal(s):
        print(f"[SIGNAL] {time.strftime('%H:%M:%S')} {s['pair']} "
              f"{'UP' if s['direction'] else 'DOWN'} conf={s['confidence']:.3f} "
              f"breakeven={s['breakeven']:.3f} payout={s['payout']}%", flush=True)

    engine.on_signal = on_signal
    print(f"Starting {a.feed} feed | pairs={len(engine.pairs.pairs)} | "
          f"model_updates={engine.model.updates}", flush=True)

    if a.feed == "synthetic":
        pairs = a.pairs.split(",") if a.pairs else engine.pairs.pairs
        feed = SyntheticFeed(pairs, a.count, engine.pairs.expiry(), a.drift, a.seed)
    elif a.feed == "replay":
        feed = ReplayFeed(cfg["data_dir"])
    elif a.feed == "xcharts":
        feed = XChartsLiveFeed(os.path.join(ROOT, "config", "xcharts.local.json"),
                               on_pair=on_pair, pairs=engine.pairs.pairs,
                               tick_log=os.path.join(ROOT, "logs", "ticks.csv"))
    else:
        feed = OTChartsFeed(os.path.join(ROOT, "config", "otcharts.local.json"),
                            engine.pairs.expiry(), on_pair=on_pair)
    engine.pairs.discover(feed.list_pairs())

    t0 = time.time()
    reporter = None
    if a.feed == "xcharts":
        import threading
        def _report():
            while True:
                time.sleep(60)
                print("[BOT LIVE]", json.dumps(engine.stats()), flush=True)
        reporter = threading.Thread(target=_report, daemon=True)
        reporter.start()
    try:
        feed.run(engine.on_candle)
    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)
    finally:
        engine.save_weights()
        print("Stats:", json.dumps(engine.stats()), f"elapsed={time.time()-t0:.1f}s", flush=True)
        feed.close()


if __name__ == "__main__":
    main()
