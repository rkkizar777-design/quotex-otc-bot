"""Self-test suite: verifies causal logic, online learning, gating and persistence."""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.candles import Candle, CandleStore
from core.engine import SignalEngine
from core.features import feature_vector
from core.model import OnlineModel
from core.pairing import PairManager
from feeds.synthetic import generate
from feeds.xcharts_live import XChartsLiveFeed, to_xcharts_symbol


def make_cfg(tmp: str) -> dict:
    cfg_path = os.path.join(ROOT, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {"market": "quotex-otc", "interval": "1m", "payout": 85, "expiry_seconds": 60,
               "signal_offset_seconds": -30, "max_signals_per_4min": 1, "pairs": {}}
    cfg["data_dir"] = os.path.join(tmp, "candles")
    cfg["signal_log"] = os.path.join(tmp, "signals.csv")
    cfg["outcome_log"] = os.path.join(tmp, "outcomes.csv")
    cfg["weights_dir"] = os.path.join(tmp, "weights")
    cfg["pairs_file"] = os.path.join(tmp, "pairs.json")
    return cfg


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qx-test-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_store_append_dedup_persistence(self):
        st = CandleStore(os.path.join(self.tmp, "c"))
        c = Candle("EURUSD_otc", 1788103260, 1.1, 1.2, 1.05, 1.15, 60)
        self.assertTrue(st.append(c))
        self.assertFalse(st.append(c))
        st2 = CandleStore(os.path.join(self.tmp, "c"))
        self.assertEqual(st2.history("EURUSD_otc"), [c])

    def test_features_never_look_ahead(self):
        cs = generate(["EURUSD_otc"], 40, 60, 0.4, 7)
        f1 = feature_vector(cs[:35])
        cs2 = [Candle(c.pair, c.ts, c.open * 9, c.high * 9, c.low * 9, c.close * 9, c.expiry) if i >= 35 else c
               for i, c in enumerate(cs)]
        f2 = feature_vector(cs2[:35])
        self.assertEqual(f1, f2, "future candles changed features -> lookahead bug")
        self.assertIsNone(feature_vector(cs[:10]))

    def test_signal_resolves_only_at_expiry(self):
        cfg = make_cfg(self.tmp)
        eng = SignalEngine(cfg)
        cs = generate(["EURUSD_otc"], 700, 60, 2.0, 3)
        emitted = []
        eng.on_signal = emitted.append
        for c in cs:
            eng.on_candle(c)
            for p in eng.pending:
                self.assertGreater(p.target_ts, c.ts, "pending signal resolved before its expiry")
        self.assertGreater(len(emitted), 0, "learnable data should produce signals after warmup")
        with open(eng._signal_file, encoding="utf-8") as f:
            logs = list(csv.DictReader(f))
        # the final signal(s) can still be waiting for expiry at end of feed
        self.assertGreaterEqual(len(logs), len(emitted) - 1)
        self.assertLessEqual(len(logs), len(emitted))
        self.assertTrue(all(r["won"] in ("0", "1") for r in logs))
        self.assertGreater(eng.outcomes, 0)
        self.assertEqual(eng.model.updates, eng.outcomes)

    def test_online_weights_change_and_persist(self):
        m = OnlineModel(lr=0.1)
        x = [0.01, -0.2, 0.3] + [0.0] * 9
        before = list(m.w)
        for _ in range(30):
            m.update(x, 1)
        self.assertNotEqual(before, m.w)
        self.assertGreater(m.predict(x), 0.5)
        p = os.path.join(self.tmp, "w.json")
        m.save(p)
        m2 = OnlineModel.load(p)
        self.assertEqual(m.w, m2.w)
        self.assertEqual(m.updates, m2.updates)
        self.assertEqual(m.cal_a, m2.cal_a)

    def test_adaptive_learning_and_honest_gate(self):
        # Learnable momentum -> model adapts and beats breakeven
        cfg = make_cfg(self.tmp)
        eng = SignalEngine(cfg)
        for c in generate(["EURUSD_otc"], 1800, 60, 2.0, 11):
            eng.on_candle(c)
        self.assertGreater(eng.model.updates, 1000)
        self.assertGreater(eng.stats()["win_rate"], 0.54,
                           "learnable data should produce an edge above breakeven")
        self.assertGreater(eng.stats()["expectancy_per_stake"], 0,
                           "expectancy should be positive on learnable data")
        # Pure noise -> gate shuts, calibration collapses, no fake edge
        cfg2 = make_cfg(self.tmp + "_rw")
        eng2 = SignalEngine(cfg2)
        for c in generate(["EURUSD_otc"], 1800, 60, 0.0, 11):
            eng2.on_candle(c)
        self.assertFalse(eng2.stats()["edge_gate_open"], "gate must shut on random walk")
        self.assertLess(eng2.stats()["signals_sent"], 300,
                        "noise must not flood the signal log")
        self.assertLess(eng2.model.cal_a, 0.15, "calibration must detect no edge")

    def test_pair_auto_discovery_currency_only(self):
        p = os.path.join(self.tmp, "pairs.json")
        pm = PairManager(p, 85, 60)
        pm.discover(["EURUSD_otc"])
        new = pm.discover([
            "EURUSD_otc", "GBPUSD (OTC)", "AUD/JPY-OTC",
            "BTCUSD_otc", "XAUUSD_otc", "US30_otc", "ETHUSD_otc",
        ])
        self.assertEqual(new, ["GBPUSD_otc", "AUDJPY_otc"])
        self.assertEqual(len(PairManager(p).pairs), 3)
        for bad in ("BTCUSD_otc", "XAUUSD_otc", "US30_otc", "NAS100_otc"):
            self.assertFalse(pm.is_currency_pair(bad), f"{bad} must be rejected")
        # engine ignores non-currency candles completely
        cfg = make_cfg(self.tmp)
        eng = SignalEngine(cfg)
        self.assertIsNone(eng.on_candle(Candle("BTCUSD_otc", 1788103260, 1, 2, 0.5, 1.5, 60)))
        self.assertEqual(eng.store.pairs(), [])

    def test_tick_by_tick_builds_closed_candles_only(self):
        cfgp = os.path.join(self.tmp, "xcharts.local.json")
        with open(cfgp, "w", encoding="utf-8") as f:
            json.dump({"ws_url": "wss://example.invalid", "mode": "tick", "expiry_seconds": 60,
                       "field_map": {"pair": "symbol", "ts": "time", "price": "p"}}, f)
        feed = XChartsLiveFeed(cfgp)
        emitted = []
        # ticks inside candle 1788103200..1788103260 (close ts = 1788103260)
        for t, p in [(1788103201, 1.10), (1788103210, 1.12), (1788103259, 1.09)]:
            feed._parse_ws_message(json.dumps({"symbol": "EURUSD_otc", "time": t, "p": p}), emitted.append)
        self.assertEqual(emitted, [], "must not emit an unclosed forming candle")
        # first tick of next candle closes the previous one immediately
        feed._parse_ws_message(json.dumps({"symbol": "EURUSD_otc", "time": 1788103261, "p": 1.11}), emitted.append)
        self.assertEqual(len(emitted), 1)
        c = emitted[0]
        self.assertEqual((c.open, c.high, c.low, c.close, c.ts), (1.10, 1.12, 1.09, 1.09, 1788103260))

    def test_xcharts_rest_live_timestamp_and_closed_only(self):
        """XCharts 'time' is candle START; emit only finished candles, count forming ticks."""
        cfgp = os.path.join(self.tmp, "absent.json")
        tick_log = os.path.join(self.tmp, "ticks.csv")
        feed = XChartsLiveFeed(cfgp, pairs=["EURUSD_otc", "BTCUSD_otc"], tick_log=tick_log)
        self.assertEqual(feed.mode, "rest_live")
        self.assertEqual(feed.list_pairs(), ["EURUSD_otc"])
        self.assertEqual(to_xcharts_symbol("EURUSD_otc"), "EURUSD-OTCq")
        # now = 02:31:31 UTC: start 1798079400 (02:30) closed at 1798079460 (02:31)
        now = 1798079491
        rows = [
            {"time": 1798079340, "open": 1.06, "high": 1.07, "low": 1.05, "close": 1.069},
            {"time": 1798079400, "open": 1.069, "high": 1.071, "low": 1.068, "close": 1.0684},
            {"time": 1798079460, "open": 1.0684, "high": 1.0688, "low": 1.0681, "close": 1.0686},
        ]
        out = []
        feed._process_rows("EURUSD_otc", rows, out.append, now=now)
        self.assertEqual([c.ts for c in out], [1798079400, 1798079460])
        self.assertEqual(out[-1].close, 1.0684)  # XCharts start -> engine close
        self.assertEqual(feed.ticks_seen, 1)     # forming candle counted as a live tick
        # next poll: forming price changed -> another tick, no duplicate closed candles
        rows[-1]["close"] = 1.0689
        feed._process_rows("EURUSD_otc", rows, out.append, now=now)
        self.assertEqual(len(out), 2)
        self.assertEqual(feed.ticks_seen, 2)
        with open(tick_log, encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_xcharts_message_parser(self):
        cfgp = os.path.join(self.tmp, "xcharts.local.json")
        with open(cfgp, "w", encoding="utf-8") as f:
            json.dump({"ws_url": "wss://example.invalid", "message_wrapper": "data.candle",
                       "field_map": {"pair": "symbol", "ts": "time", "open": "o", "high": "h",
                                     "low": "l", "close": "c"},
                       "ts_divisor": 1000}, f)
        found, emitted = [], []
        feed = XChartsLiveFeed(cfgp, on_pair=found.append)
        feed._parse_ws_message(json.dumps({"data": {"candle": {
            "symbol": "EURUSD_otc", "time": 1788103260,
            "o": 1.1, "h": 1.2, "l": 1.05, "c": 1.15}}}), emitted.append)
        self.assertEqual(found, ["EURUSD_otc"])
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].close, 1.15)
        self.assertEqual(feed.list_pairs(), ["EURUSD_otc"])


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qx-prec-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_decision_30s_before_and_4min_gap(self):
        from core.live_engine import PrecisionSignalEngine
        # now=02:34:30 -> decision D=02:34:30 for target candle T=02:35:00..02:36:00
        d, t = PrecisionSignalEngine.next_decision(1798079670)
        self.assertEqual((d, t), (1798079670, 1798079700))
        self.assertEqual(t - d, 30)
        d2, t2 = PrecisionSignalEngine.next_decision(1798079671)
        self.assertEqual((d2, t2), (1798079730, 1798079760))

    def test_real_result_and_learning(self):
        from core.live_engine import PrecisionSignalEngine
        from core.strategy import Strategy, save_strategies
        # build a tiny deterministic uptrend history so one strategy fires
        start = 1798000000
        bars = []
        p = 1.0
        for i in range(400):
            o = p
            c = round(p + 0.0002, 6)
            bars.append(Candle("EURUSD_otc", start + (i + 1) * 60, o, c + 0.0001, o - 0.0001, c, 60))
            p = c
        cfg = os.path.join(self.tmp, "config")
        os.makedirs(cfg, exist_ok=True)
        strat = Strategy("mom_1", "mom_1", win_rate=0.7, oos_win_rate=0.7,
                         expectancy=0.2, oos_expectancy=0.2, oos_signals=50, score=0.3)
        save_strategies(os.path.join(cfg, "strategies.json"),
                        {"payout": 85, "pairs": {"EURUSD_otc": {"best": strat.to_dict()}}})
        # redirect engine paths into tmp by creating root layout
        eng = PrecisionSignalEngine(self.tmp)
        eng.strategies = {"EURUSD_otc": strat}
        eng.store = CandleStore(os.path.join(self.tmp, "data", "candles"))
        for b in bars[:-1]:
            eng.store.append(b)
        eng.results_path = os.path.join(self.tmp, "logs", "live_signals.csv")
        eng.status_path = os.path.join(self.tmp, "status.json")
        os.makedirs(os.path.dirname(eng.results_path), exist_ok=True)
        from core.live_engine import SIGNAL_FIELDS
        with open(eng.results_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=SIGNAL_FIELDS).writeheader()
        eng.rows = []
        T = bars[-1].ts  # last completed candle closes at T
        decision = T + 30
        sig = eng.evaluate_at(decision, T + 60)
        self.assertIsNotNone(sig)
        self.assertEqual(sig["direction"], "UP")
        self.assertEqual(sig["trade_end"], T + 120)
        # second decision 60s later must be blocked by 4-min cap
        self.assertIsNone(eng.evaluate_at(decision + 60, T + 120))
        before = eng.weights.updates
        target = Candle("EURUSD_otc", T + 120, p, p + 0.0003, p, p + 0.0003, 60)
        eng.on_candle(target)   # real target candle [T+60, T+120) resolves pending
        self.assertEqual([r for r in eng.rows if r.get("result") in ("WIN", "LOSS")][0]["result"], "WIN")
        self.assertGreater(eng.weights.updates, before)
        self.assertTrue(os.path.exists(eng.status_path))


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cm_reg_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_two_consecutive_results_keep_csv_clean_and_chart_candles(self):
        from core.live_engine import PrecisionSignalEngine, SIGNAL_FIELDS, MIN_SIGNAL_GAP
        from core.strategy import Strategy, save_strategies
        self.assertEqual(MIN_SIGNAL_GAP, 180)
        pair = "USDARS_otc"
        start = 1798000000
        bars = []
        p = 100.0
        for i in range(120):
            o = round(p, 5)
            c = round(p + 0.02, 5)
            bars.append(Candle(pair, start + (i + 1) * 60, o, c + 0.01, o - 0.01, c, 60))
            p = c
        cfg = os.path.join(self.tmp, "config")
        os.makedirs(cfg, exist_ok=True)
        strat = Strategy("mom_1", "mom_1", win_rate=0.7, oos_win_rate=0.7,
                         expectancy=0.2, oos_expectancy=0.2, oos_signals=50, score=0.3)
        save_strategies(os.path.join(cfg, "strategies.json"),
                        {"payout": 85, "pairs": {pair: {"best": strat.to_dict()}}})
        events = []
        eng = PrecisionSignalEngine(self.tmp, on_event=events.append)
        eng.strategies = {pair: strat}
        eng.store = CandleStore(os.path.join(self.tmp, "data", "candles"))
        for b in bars:
            eng.store.append(b)
        eng.results_path = os.path.join(self.tmp, "logs", "live_signals.csv")
        eng.status_path = os.path.join(self.tmp, "status.json")
        os.makedirs(os.path.dirname(eng.results_path), exist_ok=True)
        with open(eng.results_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=SIGNAL_FIELDS, extrasaction="ignore").writeheader()
        eng.rows = []
        eng.signals = 0
        eng.wins = 0
        T = bars[-1].ts + 60
        s1 = eng.evaluate_at(T - 30, T)
        self.assertIsNotNone(s1)
        c1 = Candle(pair, T + 60, p, p + 0.05, p - 0.01, p + 0.04, 60)
        eng.on_candle(c1)
        r1 = [e for e in events if e["type"] == "result"][-1]
        self.assertEqual(r1["result"], "WIN")
        self.assertEqual(len(r1.get("chart_candles") or []), 18)
        self.assertEqual(int(r1["chart_candles"][-1]["ts"]), T + 60)
        # second signal after 4 minutes
        T2 = T + 240
        s2 = eng.evaluate_at(T2 - 30, T2)
        self.assertIsNotNone(s2)
        p2 = float(c1.close)
        c2 = Candle(pair, T2 + 60, p2, p2 + 0.01, p2 - 0.05, p2 - 0.04, 60)
        eng.on_candle(c2)
        r2 = [e for e in events if e["type"] == "result"][-1]
        self.assertEqual(r2["result"], "LOSS")
        self.assertEqual(len(r2.get("chart_candles") or []), 18)
        self.assertEqual(eng.signals, 2)
        self.assertEqual(eng.wins, 1)
        self.assertEqual(eng.last_chart_candles, 18)
        # CSV must contain exactly the declared fields and both resolved rows
        with open(eng.results_path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            self.assertEqual(list(rd.fieldnames), list(SIGNAL_FIELDS))
            rows = list(rd)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["result"] for r in rows], ["WIN", "LOSS"])
        lessons = eng.time_memory.data.get("loss_lessons", {})
        self.assertTrue(lessons)
        self.assertTrue(any(v.get("causes") for v in lessons.values()))

    def test_pattern_fingerprint_alignment(self):
        from core.pattern_memory import fingerprint, PatternMemory
        start = 1798000000
        bars = []
        for i in range(8):
            o = 10.0 + i
            bars.append(Candle("EURUSD_otc", start + (i + 1) * 60, o, o + 0.5, o - 0.5, o + 0.4, 60))
        # pattern of last 5 closed bars before target = bars[-5:]
        self.assertEqual(fingerprint(bars, n=5), fingerprint(bars[-5:], n=5))
        pm = PatternMemory(self.tmp)
        for _ in range(10):
            pm.record("EURUSD_otc", bars, n=5)  # outcome of bars[-1]
        d, conf, n = pm.score("EURUSD_otc", bars[:-1], n=5)  # next target after bars[:-1]
        self.assertEqual(d, 1)
        self.assertGreaterEqual(n, 8)
        self.assertGreaterEqual(conf, 0.0)

    def test_schedule_fails_closed_for_unknown_pair(self):
        from core.schedule import PairSchedule
        sc = PairSchedule(os.path.join(os.path.dirname(os.path.dirname(__file__)), "."))
        self.assertTrue(sc.cfg)
        self.assertFalse(sc.is_open("UNKNOWN_otc", 1798000000))

    def test_learning_export_restore_roundtrip_and_no_secrets(self):
        from tools.learning_export import build_bundle, restore_bundle, BUNDLE_VERSION
        import csv
        from core.candles import CandleStore, FIELDS
        pair = "USDCOP_otc"
        start = 1798000000
        bars = []
        p = 100.0
        for i in range(180):
            o = round(p, 5)
            c = round(p + (0.03 if i % 2 == 0 else -0.02), 5)
            bars.append(Candle(pair, start + (i + 1) * 60, o, max(o, c) + 0.01, min(o, c) - 0.01, c, 60))
            p = c
        store = CandleStore(os.path.join(self.tmp, "data", "candles"))
        for b in bars:
            store.append(b)
        from core.strategy import Strategy, save_strategies
        strat = Strategy("mom_1", "mom_1", win_rate=0.6, oos_win_rate=0.6,
                         expectancy=0.1, oos_expectancy=0.1, oos_signals=40, score=0.2)
        save_strategies(os.path.join(self.tmp, "config", "strategies.json"),
                        {"payout": 85, "pairs": {pair: {"best": strat.to_dict()}}})
        os.makedirs(os.path.join(self.tmp, "weights"), exist_ok=True)
        with open(os.path.join(self.tmp, "weights", "live_weights.json"), "w", encoding="utf-8") as f:
            json.dump({"updates": 1234, "pairs_seen": [pair], "rnd_secret": "rnd_SHOULD_NOT_APPEAR"}, f)
        sig = os.path.join(self.tmp, "logs", "live_signals.csv")
        os.makedirs(os.path.dirname(sig), exist_ok=True)
        with open(sig, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=("decision_ts", "trade_start", "trade_end", "pair",
                                              "direction", "strategy", "score", "oos_win_rate",
                                              "open", "close", "result"))
            w.writeheader()
            w.writerow({"decision_ts": start + 3000, "trade_start": start + 3030,
                        "trade_end": start + 3090, "pair": pair, "direction": "UP",
                        "strategy": "mom_1", "score": 0.2, "oos_win_rate": 0.6,
                        "open": 100.0, "close": 100.5, "result": "WIN"})
        bundle = build_bundle(self.tmp)
        self.assertEqual(bundle["format"], BUNDLE_VERSION)
        raw = json.dumps(bundle)
        self.assertNotIn("rnd_", raw)
        self.assertEqual(bundle["summary"]["signals"], 1)
        self.assertEqual(bundle["summary"]["learning_updates"], 1234)
        seed = tempfile.mkdtemp(prefix="cm_seed_")
        try:
            ap = restore_bundle(seed, bundle=bundle)
            self.assertEqual(ap["weights"], 1234)
            self.assertEqual(ap["candles"], len(bars))
            self.assertEqual(ap["strategies"], 1)
            self.assertGreaterEqual(ap["signals"], 1)
            b2 = build_bundle(seed)
            self.assertEqual(b2["summary"]["learning_updates"], 1234)
            self.assertEqual(b2["summary"]["signals"], 1)
            # idempotent second restore
            ap2 = restore_bundle(seed, bundle=bundle)
            self.assertEqual(ap2["weights"], 0)
            self.assertEqual(ap2["candles"], 0)
        finally:
            shutil.rmtree(seed, ignore_errors=True)

    def test_time_memory_fills_pair_time_slots_from_short_history(self):
        from core.candles import Candle, CandleStore
        from core.strategy import Strategy
        from core.time_memory import TimeMemory
        pair = "USDCOP_otc"
        start = 1798000000
        bars = []
        p = 100.0
        for i in range(300):
            o = round(p, 5)
            c = round(p + 0.02, 5)
            bars.append(Candle(pair, start + (i + 1) * 60, o, c + 0.01, o - 0.01, c, 60))
            p = c
        store = CandleStore(os.path.join(self.tmp, "data", "candles"))
        for b in bars:
            store.append(b)
        strat = Strategy("mom_1", "mom_1", win_rate=0.7, oos_win_rate=0.7,
                         expectancy=0.2, oos_expectancy=0.2, oos_signals=40, score=0.3)
        tm = TimeMemory(self.tmp)
        tm.rebuild(store, {pair: strat}, optimize=True)
        self.assertGreater(tm.data["coverage"]["pair_time_slots"], 0)
        self.assertTrue(tm.data.get("pair_slot_proofs"))

    def test_strategy_change_log_visible_in_state_and_engine_log(self):
        """Every pair strategy change records when/why and appears in /api/state."""
        from core.live_engine import PrecisionSignalEngine
        cfg = self.tmp
        os.makedirs(os.path.join(cfg, "config"), exist_ok=True)
        eng = PrecisionSignalEngine(cfg)
        why = "walk-forward OOS score 0.310 vs old 0.210; OOS win 62.5%, 40 signals, 300 bars"
        changed = eng.log_strategy_change("USDCOP_otc", "mom_1", "mom_5",
                                          kind="evolution", slot="all", why=why)
        self.assertTrue(changed)
        self.assertFalse(eng.log_strategy_change("USDCOP_otc", "mom_5", "mom_5",
                                                 kind="evolution", why=why))
        status = eng._status_dict()
        logs = status["strategy_changes"]
        self.assertEqual(len(logs), 1)
        entry = logs[0]
        self.assertEqual(entry["pair"], "USDCOP_otc")
        self.assertEqual(entry["kind"], "evolution")
        self.assertEqual(entry["old"], "mom_1")
        self.assertEqual(entry["new"], "mom_5")
        self.assertEqual(entry["why"], why)
        self.assertGreater(entry["ts"], 0)
        self.assertTrue(any(r.get("kind") == "strategy_change" and r.get("new") == "mom_5"
                            for r in status["engine_log"]))

    def test_repeat_loss_timing_block(self):
        from core.live_engine import PrecisionSignalEngine
        e = object.__new__(PrecisionSignalEngine)
        e.payout = 85.0
        e.rows = []
        e.time_memory = type('TM', (), {'data': {}})()
        now = 1_700_000_000
        # losses are learned (counts/causes) but do NOT hard-block trading
        e._record_timing_result('EURUSD_otc', 'DOWN', 's1', 5, 'LOSS', 'normal_market_noise', now)
        e._record_timing_result('EURUSD_otc', 'DOWN', 's1', 5, 'LOSS', 'against_5m_trend', now + 300)
        lessons = e.time_memory.data['loss_lessons']
        rec = lessons['EURUSD_otc|DOWN|s1|5']
        self.assertGreaterEqual(rec['losses'], 2)
        self.assertEqual(rec['last_cause'], 'against_5m_trend')
        tlm = e.time_memory.data['live_timing_memory']
        self.assertGreaterEqual(tlm['EURUSD_otc|DOWN|s1|5']['losses'], 2)
        # adaptive mode: no cooldown/block
        self.assertEqual(tlm['EURUSD_otc|DOWN|s1|5'].get('blocked_until', 0), 0)
        self.assertIsNone(e._timing_block('EURUSD_otc', 'DOWN', 's1', 5, now + 3600, 0.2))


    def test_ml_predict_signature_and_direction_aware_probability(self):
        """ML must be called with one arg and converted to P(chosen direction)."""
        from core.candles import Candle, CandleStore
        from core.live_engine import PrecisionSignalEngine, SIGNAL_FIELDS
        from core.strategy import Strategy, save_strategies

        class DirectionalWeights:
            updates = 0
            def __init__(self):
                self.calls = []
            def predict(self, x):
                self.calls.append(list(x))
                return 0.9 if float(x[0]) > 0 else 0.1  # P(UP)
            def summary(self):
                return {"updates": 0, "calibration_slope": 1.0}

        start = 1798000000
        pair_up, pair_dn = "EURUSD_otc", "USDJPY_otc"
        for pair, step in ((pair_up, 0.02), (pair_dn, -0.02)):
            cfg = os.path.join(self.tmp, pair)
            os.makedirs(os.path.join(cfg, "config"), exist_ok=True)
            strat = Strategy("mom_1", "mom_1", win_rate=0.6, oos_win_rate=0.6,
                             expectancy=0.1, oos_expectancy=0.1, oos_signals=40, score=0.2)
            save_strategies(os.path.join(cfg, "config", "strategies.json"),
                            {"payout": 85, "pairs": {pair: {"best": strat.to_dict()}}})
            store = CandleStore(os.path.join(cfg, "data", "candles"))
            p = 100.0
            for i in range(120):
                o = round(p, 5)
                c = round(p + step, 5)
                store.append(Candle(pair, start + (i + 1) * 60, o,
                                    max(o, c) + 0.001, min(o, c) - 0.001, c, 60))
                p = c
            eng = PrecisionSignalEngine(cfg)
            eng.weights = DirectionalWeights()
            eng.store = store
            eng.results_path = os.path.join(cfg, "logs", "live_signals.csv")
            eng.status_path = os.path.join(cfg, "status.json")
            os.makedirs(os.path.dirname(eng.results_path), exist_ok=True)
            eng.rows = []
            T = start + 121 * 60
            sig = eng.evaluate_at(T - 30, T)
            self.assertIsNotNone(sig)
            self.assertEqual(sig["direction"], "UP" if step > 0 else "DOWN")
            self.assertGreater(len(eng.weights.calls), 0, "weights.predict must be callable with one arg")
            calc = [r for r in eng.engine_log if r["kind"] == "calc" and r.get("pair") == pair]
            self.assertTrue(calc, "candidate must be logged by raw engine")
            # Direction-aware proof: P(UP)=0.9 -> 0.9 for UP, 1-0.1=0.9 for DOWN
            self.assertGreaterEqual(min(float(r["ml"]) for r in calc), 0.85)

    def test_train_from_history_is_incremental(self):
        """Repeated history replay must not drown out live learning."""
        from core.candles import Candle, CandleStore
        from core.learner import AdaptiveWeights, train_from_history
        from core.strategy import Strategy
        pair = "EURUSD_otc"
        start = 1798000000
        store = CandleStore(os.path.join(self.tmp, "data", "candles"))
        p = 100.0
        for i in range(120):
            o = round(p, 5)
            c = round(p + 0.02, 5)
            store.append(Candle(pair, start + (i + 1) * 60, o, c + 0.01, o - 0.01, c, 60))
            p = c
        strat = Strategy("mom_1", "mom_1", win_rate=0.6, oos_win_rate=0.6,
                         expectancy=0.1, oos_expectancy=0.1, oos_signals=40, score=0.2)
        w = AdaptiveWeights(self.tmp)
        first = train_from_history(store, {pair: strat}, w)
        self.assertGreater(first, 0)
        second = train_from_history(store, {pair: strat}, w)
        self.assertEqual(second, 0, "same archive must never be replayed twice")
        p = float(store.history(pair)[-1].close)
        for i in range(30):
            o = round(p, 5)
            c = round(p + 0.02, 5)
            store.append(Candle(pair, start + (151 + i) * 60, o, c + 0.01, o - 0.01, c, 60))
            p = c
        third = train_from_history(store, {pair: strat}, w)
        self.assertGreater(third, 0, "newly closed bars must be trained")
        w2 = AdaptiveWeights(self.tmp)
        self.assertEqual(w2.history_cursor.get(pair), int(store.history(pair)[-1].ts))

    def test_time_memory_breakeven_slot_threshold(self):
        """Slot selection must use payout breakeven (~54%), not 85%+winrate."""
        from core.candles import Candle, CandleStore
        from core.strategy import Strategy
        from core.time_memory import TimeMemory
        pair = "USDCOP_otc"
        start = 1798000000
        store = CandleStore(os.path.join(self.tmp, "data", "candles"))
        p = 100.0
        dirs = []
        for i in range(400):
            d = 1 if i < 2 else (dirs[i - 2] if (i % 5) in (0, 1, 2) else -dirs[i - 2])
            dirs.append(d)
            o = round(p, 5)
            c = round(p + 0.02 * d, 5)
            store.append(Candle(pair, start + (i + 1) * 60, o,
                                max(o, c) + 0.001, min(o, c) - 0.001, c, 60))
            p = c
        strat = Strategy("mom_1", "mom_1", win_rate=0.6, oos_win_rate=0.6,
                         expectancy=0.1, oos_expectancy=0.1, oos_signals=40, score=0.2)
        tm = TimeMemory(self.tmp)
        tm.rebuild(store, {pair: strat}, optimize=True)
        self.assertGreater(tm.data["coverage"]["pair_time_slots"], 0)
        self.assertTrue(tm.data.get("pair_slot_proofs"))
        # A non-optimizing boot rebuild must not wipe restored slot memory.
        slots = tm.data["slot_strategies"]
        proofs = tm.data["pair_slot_proofs"]
        changes = len(tm.data["strategy_changes"])
        tm2 = TimeMemory(self.tmp)
        tm2.rebuild(store, {pair: strat}, optimize=False)
        self.assertEqual(tm2.data["slot_strategies"], slots)
        self.assertEqual(tm2.data["pair_slot_proofs"], proofs)
        self.assertEqual(tm2.data["coverage"]["pair_time_slots"], sum(len(v) for v in slots.values()))
        self.assertEqual(len(tm2.data["strategy_changes"]), changes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
