"""Crash-proof nonstop live runner for the 30s-before 1m OTC currency bot.

Starts:
  * XCharts live tick stream (28 currency pairs, continuous real-time candles)
  * PrecisionSignalEngine (30s-before decision, 1m real WIN/LOSS, per-pair algo)
  * AdaptiveWeights + TimeMemory (long-term learning, best/worst times with proof)
  * Local live website at http://localhost:8765
  * Optional minimal Supabase sync (1 tiny row / 4 min, never touches free limit)

Supervisor restarts any failed component forever, logs crashes to logs/crash.log,
and compacts old candle CSVs to gzip so years of 24/7 data stay small.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.live_engine import PrecisionSignalEngine
from feeds.xcharts_live import XChartsLiveFeed
from tools.dashboard import start_dashboard, ROOT as DASH_ROOT
from tools.supabase_minimal import MinimalSync
from tools.github_publish import GitHubStatusPublisher
from tools import telegram_notify

PORT = int(os.environ.get("PORT") or os.environ.get("BOT_DASH_PORT") or "8765")
CRASH_LOG = os.path.join(ROOT, "logs", "crash.log")
restarts = {"feed": 0, "scheduler": 0, "dashboard": 0}
engine_ref = {"obj": None}


def log_crash(component: str, exc: BaseException) -> None:
    restarts[component] = restarts.get(component, 0) + 1
    os.makedirs(os.path.dirname(CRASH_LOG), exist_ok=True)
    with open(CRASH_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {component} restart #{restarts[component]} ===\n")
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=f)
    try:
        if os.path.getsize(CRASH_LOG) > 2_000_000:
            with open(CRASH_LOG, "rb") as f:
                tail = f.read()[-1_000_000:]
            with open(CRASH_LOG, "wb") as f:
                f.write(tail)
    except OSError:
        pass
    print(f"[supervisor] {component} crashed ({type(exc).__name__}: {exc}); "
          f"restart #{restarts[component]}", flush=True)


def on_event(ev: dict) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    eng = engine_ref["obj"]
    stats = ({"wins": eng.wins, "losses": eng.signals - eng.wins,
              "win_rate": (eng.wins / eng.signals) if eng.signals else 0.0}
             if eng is not None else None)
    if ev["type"] == "signal":
        print(f"[SIGNAL {ts} UTC] {ev['pair']} {ev['direction']} | "
              f"decision {ev['decision_ts']} -> trade {ev['trade_start']}..{ev['trade_end']} | "
              f"{ev['strategy']}", flush=True)
    elif ev["type"] == "result":
        print(f"[RESULT {ts} UTC] {ev['pair']} {ev['direction']} {ev['result']} | "
              f"open {ev['open']} close {ev['close']}", flush=True)
    try:
        telegram_notify.on_engine_event(ev, stats)
    except Exception as e:
        print(f"[telegram] notify error: {type(e).__name__}: {e}", flush=True)


def _bootstrap_history(engine: PrecisionSignalEngine) -> None:
    """Fetch recent candles on startup so cloud/ephemeral runs have enough lookback."""
    try:
        from feeds.xcharts_live import XChartsLiveFeed
        need = [p for p in sorted(engine.strategies) if len(engine.store.history(p)) < 120]
        if not need:
            return
        print(f"[boot] bootstrapping recent history for {len(need)} pairs...", flush=True)
        feed = XChartsLiveFeed(
            os.path.join(ROOT, "config", "xcharts.local.json"),
            pairs=need,
            tick_log="",
        )
        feed.history_limit = 400
        def _save(c):
            engine.store.append(c)
            engine.last_update = int(time.time())
        feed._bootstrap(_save)
        feed.close()
        engine.last_update = int(time.time())
        print(f"[boot] history bootstrap done; candles stored={sum(len(h) for h in engine.store.iter_all())}", flush=True)
    except Exception as e:
        print(f"[boot] history bootstrap skipped: {type(e).__name__}: {e}", flush=True)


def main():
    stop = threading.Event()
    print("[boot] loading 28 per-pair strategies, long-term memory and adaptive weights…", flush=True)
    publisher = GitHubStatusPublisher(ROOT)
    try:
        if publisher.load_learned():
            print("[boot] restored learned state from GitHub", flush=True)
        if publisher.load_bundle():
            print("[boot] restored full learning bundle from GitHub", flush=True)
    except Exception as e:
        print(f"[boot] learned-state restore skipped: {e}", flush=True)
    # Optional seed for a brand-new bot: drop the downloaded backup file into
    # state/import.json (or candlemind_backup.json in the project root) before boot.
    try:
        from tools.learning_export import restore_bundle
        for cand in (os.path.join(ROOT, "state", "import.json"),
                     os.path.join(ROOT, "candlemind_backup.json")):
            if os.path.exists(cand):
                applied = restore_bundle(ROOT, path=cand)
                print(f"[boot] seeded from backup {os.path.basename(cand)}: {applied}", flush=True)
                break
    except Exception as e:
        print(f"[boot] backup seed skipped: {type(e).__name__}: {e}", flush=True)
    engine = PrecisionSignalEngine(ROOT, on_event=on_event)
    engine.sync = MinimalSync(ROOT)
    engine.publisher = publisher
    engine_ref["obj"] = engine
    _bootstrap_history(engine)
    # rebuild memory/weights after bootstrap so fresh cloud boots have context
    try:
        engine.time_memory.rebuild(engine.store, engine.strategies, optimize=False)
        if engine.weights.updates == 0:
            from core.learner import train_from_history
            train_from_history(engine.store, engine.strategies, engine.weights)
        engine._write_status()
    except Exception as e:
        print(f"[boot] post-bootstrap rebuild skipped: {e}", flush=True)
    print(f"[boot] ready: {len(engine.strategies)} pairs, {engine.weights.updates} weight updates, "
          f"{engine.time_memory.data['coverage'].get('pair_time_slots', 0)} time slots learned", flush=True)

    srv, _ = start_dashboard(DASH_ROOT, PORT)
    print(f"[web] live dashboard: http://localhost:{PORT}", flush=True)
    feed_ref = {"stale": False, "obj": None}

    def scheduler_loop():
        while not stop.is_set():
            try:
                engine.scheduler(stop)
            except Exception as e:
                if stop.is_set():
                    return
                log_crash("scheduler", e)
                stop.wait(3)

    def housekeeping_loop():
        last_ticks = -1
        stalled_since = 0
        boot = time.time()
        early_rebuild_done = False
        while not stop.is_set():
            stop.wait(15)
            try:
                if feed_ref["obj"] is not None:
                    engine.set_ticks(feed_ref["obj"].ticks_seen)
                engine._write_status()
                t = engine.ticks
                if t != last_ticks:
                    last_ticks, stalled_since = t, 0
                else:
                    stalled_since += 15
                if stalled_since >= 300:
                    print("[supervisor] feed stalled 5 min; forcing reconnect", flush=True)
                    stalled_since = 0
                    feed_ref["stale"] = True
                    if feed_ref["obj"] is not None:
                        feed_ref["obj"].close()
                # watchdog: if engine frozen too long, exit so host restarts us
                if time.time() - boot > 300 and (time.time() - engine.last_update) > 420:
                    print("[supervisor] engine frozen; exiting for restart", flush=True)
                    os._exit(1)
                if engine._needs_rebuild or (not early_rebuild_done and time.time() - boot >= 90):
                    early_rebuild_done = True
                    engine._needs_rebuild = False
                    try:
                        t0 = time.time()
                        engine.time_memory.rebuild(engine.store, engine.strategies, optimize=True)
                        engine.last_update = int(time.time())
                        engine._write_status()
                        slots = engine.time_memory.data["coverage"].get("pair_time_slots", 0)
                        print(f"[learn] rebuilt time/day proof memory and slot strategies "
                              f"({slots} slots, {time.time()-t0:.1f}s)", flush=True)
                    except Exception as e:
                        print(f"[learn] rebuild skipped: {e}", flush=True)
                engine.store.compact_old()
            except Exception as e:
                log_crash("housekeeping", e)

    def evolution_loop():
        """Continuous background learning: replay history and evolve strategies."""
        from core.strategy import optimize_pair, save_strategies
        from core.learner import train_from_history
        i = 0
        while not stop.is_set():
            stop.wait(30)  # continuous learning loop
            if stop.is_set():
                return
            try:
                pairs = sorted(engine.strategies.keys())
                if not pairs:
                    continue
                # fast replay training on all stored history (time/day-connected patterns)
                if i % 3 == 0:
                    train_from_history(engine.store, engine.strategies, engine.weights)
                    engine.weights.save(snapshot=True)
                # evolve one pair per cycle
                pair = pairs[i % len(pairs)]
                i += 1
                hist = engine.store.history(pair)
                if len(hist) < 260:
                    continue
                top = optimize_pair(hist, payout=engine.payout)
                if not top:
                    continue
                best = top[0]
                old = engine.strategies.get(pair)
                if old is None or best.score >= old.score - 0.01:
                    if old is not None and old.spec != best.spec:
                        engine.log_strategy_change(
                            pair, old.spec, best.spec, kind="evolution", slot="all",
                            why=(f"walk-forward OOS score {best.score:.3f} vs old {old.score:.3f}; "
                                 f"OOS win {best.oos_win_rate*100:.1f}%, {best.oos_signals} signals, {len(hist)} bars"),
                            detail={"old_score": round(old.score, 4),
                                    "new_score": round(best.score, 4),
                                    "oos_win_rate": round(best.oos_win_rate, 4),
                                    "oos_signals": best.oos_signals, "bars": len(hist)},
                        )
                    engine.strategies[pair] = best
                # persist full strategy set plus top alternatives for per-time-slot adaptation
                cfg_path = os.path.join(ROOT, "config", "strategies.json")
                try:
                    with open(cfg_path, encoding="utf-8") as f:
                        out = json.load(f)
                except (OSError, ValueError):
                    out = {}
                out.setdefault("market", "quotex-otc")
                out.setdefault("interval", "1m")
                out["payout"] = engine.payout
                out.setdefault("expiry_seconds", 60)
                out.setdefault("signal_offset_seconds", -30)
                out.setdefault("max_signals_per_4min", 1)
                pairs_out = dict(out.get("pairs") or {})
                for p2, st in engine.strategies.items():
                    d = dict(pairs_out.get(p2) or {})
                    d["best"] = st.to_dict()
                    if p2 == pair:
                        d["top"] = [s.to_dict() for s in top[:8]]
                        d["bars"] = len(hist)
                    pairs_out[p2] = d
                out["pairs"] = pairs_out
                save_strategies(cfg_path, out)
                # rebuild time memory periodically (learns time/day/month patterns)
                if i % max(1, len(pairs)) == 0:
                    engine.time_memory.rebuild(engine.store, engine.strategies, optimize=True)
                engine._write_status()
                print(f"[evolve] {pair} -> {best.spec} oos={best.oos_win_rate:.3f} n={best.oos_signals} score={best.score:.3f}", flush=True)
            except Exception as e:
                log_crash("evolution", e)
                stop.wait(30)

    def telegram_setup_loop():
        # If the user has not yet messaged the bot, keep checking getUpdates
        # until their chat is discovered; then confirm once and enable delivery.
        announced = False
        while not stop.is_set():
            if telegram_notify.is_configured():
                if not announced:
                    announced = True
                    telegram_notify.send("✅ OTC signal bot connected. Every signal and its real 1m result will arrive here in order.", silent=True)
                stop.wait(300)
            else:
                cid = telegram_notify.discover_chat()
                if cid:
                    continue
                stop.wait(30)

    threading.Thread(target=scheduler_loop, daemon=True).start()
    threading.Thread(target=housekeeping_loop, daemon=True).start()
    threading.Thread(target=telegram_setup_loop, daemon=True).start()
    threading.Thread(target=evolution_loop, daemon=True).start()

    try:
        while True:
            feed = XChartsLiveFeed(
                os.path.join(ROOT, "config", "xcharts.local.json"),
                pairs=sorted(engine.strategies),
                tick_log=os.path.join(ROOT, "logs", "ticks.csv"),
            )
            # On small/cloud VMs, disable raw tick CSV to save disk/IO: set env BOT_TICK_LOG=0
            if os.environ.get("BOT_TICK_LOG", "1") == "0":
                feed.tick_log = ""
            feed_ref["obj"] = feed
            feed_ref["stale"] = False
            try:
                print(f"[live] connected: {len(feed.list_pairs())} currency pairs | "
                      f"ticks={feed.ticks_seen} | mode={feed.mode}", flush=True)
                while not stop.is_set() and not feed_ref["stale"]:
                    feed.run(engine.on_candle)
                    # feed.run returns only on close(); recreate immediately
                    break
            except Exception as e:
                log_crash("feed", e)
            feed.close()
            engine.set_ticks(feed.ticks_seen)
            if stop.is_set():
                break
            stop.wait(5)
    except KeyboardInterrupt:
        print("\n[stop] saving state…", flush=True)
    finally:
        stop.set()
        try:
            engine.weights.save(snapshot=True)
            engine.time_memory.save()
            engine.patterns.save()
            engine._write_status()
            srv.shutdown()
        except Exception:
            pass
        print("[stop] clean shutdown.", flush=True)


if __name__ == "__main__":
    main()
