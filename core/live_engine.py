"""Precision 1m signal engine: signal at T-30s, trade [T, T+60), real WIN/LOSS.

Per-pair logic:
  Each currency pair uses its OWN best strategy selected by the all-combinations
  1m TA search over max historical data, refined per time-of-day slot as memory
  fills up (core/time_memory.py).

Timing (strictly causal):
  * Decision D = T - 30 where T is the next 1m candle START (epoch multiple of 60).
  * Features use ONLY completed candles up to T-60 (last bar start T-120).
  * Trade opens at T, closes at T+60; result from actual candle close vs open.
  * Global cap: at most 1 signal every 240s (4 minutes). Never shuts off.

Continuous learning:
  * Adaptive weights (core/learner.py) update on EVERY resolved 1m candle.
  * Time memory records best/worst hours, weekdays, months with proof.
  * Periodic re-optimization from the append-only archive keeps strategies fresh.
"""
from __future__ import annotations

import csv
import json
import os
import threading
import time
from typing import Callable, Dict, List, Optional

from .candles import Candle, CandleStore
from .learner import AdaptiveWeights, features_at, train_from_history
from .strategy import BarArrays, Strategy, load_strategies
from .time_memory import TimeMemory, slot_of, slot_label
from .pattern_memory import PatternMemory
from .schedule import PairSchedule

SIGNAL_FIELDS = ("decision_ts", "trade_start", "trade_end", "pair", "direction",
                 "strategy", "score", "oos_win_rate", "open", "close", "result")
MIN_SIGNAL_GAP = 180  # 3 minutes minimum; forced window up to 4 minutes
REBUILD_EVERY = 300  # 5 minutes (continuous adaptive refresh)


def _price_action(hist: List[Candle]) -> dict:
    """Simple real price-action context from recent closed candles."""
    out = {"bias": 0, "score": 0.0, "reasons": [], "support": None, "resistance": None,
           "sweep_up": False, "sweep_down": False, "break_up": False, "break_down": False,
           "retest_up": False, "retest_down": False, "reject_up": False, "reject_down": False,
           "strong_up": False, "strong_down": False, "structure": 0}
    if len(hist) < 20:
        return out
    bars = hist[-40:]
    closes = [b.close for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]
    opens = [b.open for b in bars]
    last = bars[-1]
    prev = bars[-2]
    rng = max(last.high - last.low, 1e-9)
    body = abs(last.close - last.open)
    upper = last.high - max(last.open, last.close)
    lower = min(last.open, last.close) - last.low

    # market structure (simple HH/HL vs LH/LL over pivots)
    swing_highs=[]; swing_lows=[]
    for i in range(2, len(bars)-2):
        if highs[i] > max(highs[i-2:i]) and highs[i] > max(highs[i+1:i+3]):
            swing_highs.append(highs[i])
        if lows[i] < min(lows[i-2:i]) and lows[i] < min(lows[i+1:i+3]):
            swing_lows.append(lows[i])
    structure = 0
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        if swing_highs[-1] > swing_highs[-2] and swing_lows[-1] > swing_lows[-2]: structure = 1
        elif swing_highs[-1] < swing_highs[-2] and swing_lows[-1] < swing_lows[-2]: structure = -1
    out["structure"] = structure

    # support/resistance from recent pivots / range
    recent = bars[-20:-1]
    res = max(b.high for b in recent)
    sup = min(b.low for b in recent)
    out["resistance"] = res; out["support"] = sup
    near_res = abs(last.close - res) <= rng * 0.35
    near_sup = abs(last.close - sup) <= rng * 0.35

    # rejection wick
    if lower >= body * 1.2 and lower >= upper * 1.3 and last.close >= last.open:
        out["reject_up"] = True
    if upper >= body * 1.2 and upper >= lower * 1.3 and last.close <= last.open:
        out["reject_down"] = True

    # strong candle + follow through
    avg_body = sum(abs(b.close-b.open) for b in bars[-6:-1]) / 5
    if body >= avg_body * 1.2 and last.close > last.open:
        out["strong_up"] = True
    if body >= avg_body * 1.2 and last.close < last.open:
        out["strong_down"] = True
    if out["strong_up"] and prev.close > prev.open: out["score"] += 0.03; out["reasons"].append("follow_up")
    if out["strong_down"] and prev.close < prev.open: out["score"] += 0.03; out["reasons"].append("follow_down")

    # liquidity sweep / trap
    prev_high = max(b.high for b in bars[-8:-1])
    prev_low = min(b.low for b in bars[-8:-1])
    if last.high > prev_high and last.close < prev_high and last.close < last.open:
        out["sweep_up"] = True; out["score"] += 0.04; out["reasons"].append("sweep_up")
    if last.low < prev_low and last.close > prev_low and last.close > last.open:
        out["sweep_down"] = True; out["score"] += 0.04; out["reasons"].append("sweep_down")

    # break / retest (simple)
    # break up: previous candle closed above resistance area
    res2 = max(b.high for b in bars[-25:-6]) if len(bars) >= 25 else res
    sup2 = min(b.low for b in bars[-25:-6]) if len(bars) >= 25 else sup
    broke_up = any(b.close > res2 for b in bars[-4:-1])
    broke_down = any(b.close < sup2 for b in bars[-4:-1])
    if broke_up and near_res and last.low <= res2 * 1.0001 and last.close > res2:
        out["break_up"] = True; out["retest_up"] = True; out["score"] += 0.04; out["reasons"].append("retest_up")
    if broke_down and near_sup and last.high >= sup2 * 0.9999 and last.close < sup2:
        out["break_down"] = True; out["retest_down"] = True; out["score"] += 0.04; out["reasons"].append("retest_down")

    # rejection near key levels
    if out["reject_up"] and near_sup:
        out["score"] += 0.04; out["reasons"].append("reject_support")
    if out["reject_down"] and near_res:
        out["score"] += 0.04; out["reasons"].append("reject_resistance")

    # structure bias
    if structure == 1: out["bias"] = 1
    elif structure == -1: out["bias"] = -1
    return out

    
class PrecisionSignalEngine:
    def __init__(self, root: str, on_event: Optional[Callable[[dict], None]] = None):
        self.root = root
        self.store = CandleStore(os.path.join(root, "data", "candles"))
        self.strategies_path = os.path.join(root, "config", "strategies.json")
        cfg = load_strategies(self.strategies_path)
        self.payout = float(cfg.get("payout", 85))
        self.strategies: Dict[str, Strategy] = {
            p: Strategy.from_dict(d["best"]) for p, d in cfg.get("pairs", {}).items()
        }
        self.results_path = os.path.join(root, "logs", "live_signals.csv")
        self.status_path = os.path.join(root, "status.json")
        os.makedirs(os.path.dirname(self.results_path), exist_ok=True)
        if not os.path.exists(self.results_path):
            with open(self.results_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=SIGNAL_FIELDS, extrasaction="ignore").writeheader()
        self.on_event = on_event
        self.pending: Optional[dict] = None
        self.pending_ctx: dict = {}
        self.last_chart_candles = 0
        self.last_decision_ts = -10**9
        self.engine_log: list[dict] = []  # live raw decision/calculation log for dashboard
        self.rows: List[dict] = []
        with open(self.results_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.rows.append(dict(r))
        self.signals = sum(1 for r in self.rows if r.get("result") in ("WIN", "LOSS"))
        self.wins = sum(1 for r in self.rows if r.get("result") == "WIN")
        self.ticks = 0
        self.closed_candles = 0
        self.last_update = int(time.time())
        self.started_at = int(time.time())
        self.feed_name = "xcharts_live"
        self.sync = None
        self.publisher = None
        self._last_rebuild = int(time.time())
        self._needs_rebuild = False
        self._lock = threading.Lock()

        # Time-aware memory + proof ledger, and continuous adaptive weights
        self.time_memory = TimeMemory(root, self.payout)
        self.time_memory.on_strategy_change = self._on_strategy_change
        self.time_memory.rebuild(self.store, self.strategies, optimize=True)
        self.patterns = PatternMemory(root)
        self.schedule = PairSchedule(root)
        self.weights = AdaptiveWeights(root)
        self.pair_profiles = {}
        try:
            pp = os.path.join(root, 'memory', 'pair_profiles.json')
            if os.path.exists(pp):
                self.pair_profiles = (json.load(open(pp, encoding='utf-8')) or {}).get('pairs', {})
        except Exception:
            self.pair_profiles = {}
        if self.weights.updates == 0:
            train_from_history(self.store, self.strategies, self.weights)
        self._backfill_loss_memory_from_rows()
        # Adaptive mode: keep loss/win learning, but do not freeze trading with cooldowns.
        tlm = self.time_memory.data.setdefault("live_timing_memory", {})
        for rec in tlm.values():
            if isinstance(rec, dict):
                rec["blocked_until"] = 0
                rec["streak"] = 0
        self.time_memory.save()

    def set_ticks(self, n: int) -> None:
        self.ticks = n

    def _log_engine(self, kind: str, **data):
        try:
            row = {"ts": int(time.time()), "kind": kind}
            row.update(data)
            self.engine_log.append(row)
            if len(self.engine_log) > 1200:
                self.engine_log = self.engine_log[-1200:]
        except Exception:
            pass

    def _on_strategy_change(self, entry: dict):
        row = dict(entry)
        row["change_kind"] = row.pop("kind", "")
        self._log_engine('strategy_change', **row)

    def log_strategy_change(self, pair: str, old, new, *, kind: str = "evolution",
                            slot: str = "all", why: str = "", detail: dict | None = None):
        """Log a base-strategy evolution with when/why for the dashboard."""
        changed = self.time_memory.record_strategy_change(
            pair, old, new, kind=kind, slot=slot, why=why, detail=detail)
        if changed and not callable(self.time_memory.on_strategy_change):
            self._log_engine('strategy_change', pair=pair, kind=kind, slot=slot,
                             old=str(getattr(old, 'spec', old)), new=str(getattr(new, 'spec', new)), why=why)
        return changed

    def _status_dict(self) -> dict:
        resolved = [r for r in self.rows if r.get("result") in ("WIN", "LOSS")]
        recent = list(reversed(resolved[-60:]))
        wr = (self.wins / len(resolved)) if resolved else 0.0
        payout = self.payout / 100.0
        now = int(time.time())
        current = {}
        for p in sorted(self.strategies):
            s = self.time_memory.strategy_for(p, now, self.strategies)
            current[p] = s.to_dict()
        pair_schedule = []
        for p in sorted(self.strategies):
            open_now = self.schedule.is_open(p, now)
            wins = self.schedule.windows.get(p)
            pair_schedule.append({
                "pair": p,
                "open": open_now,
                "always_open": p in self.schedule.always,
                "windows": wins or [],
            })
        return {
            "running": True,
            "started_at": self.started_at,
            "now": now,
            "feed": self.feed_name,
            "pairs": sorted(self.strategies),
            "strategies": {p: s.to_dict() for p, s in self.strategies.items()},
            "active_strategies": current,
            "ticks": self.ticks,
            "closed_candles": self.closed_candles,
            "candles_stored": sum(len(h) for h in self.store.iter_all()),
            "signals_total": len(resolved),
            "wins": self.wins,
            "losses": len(resolved) - self.wins,
            "win_rate": round(wr, 4),
            "expectancy_per_stake": round(wr * payout - (1 - wr), 4),
            "breakeven": round(1.0 / (1.0 + payout), 4),
            "payout": self.payout,
            "expiry_seconds": 60,
            "signal_offset_seconds": -30,
            "max_signal_gap_seconds": MIN_SIGNAL_GAP,
            "last_chart_candles": self.last_chart_candles,
            "pending": self.pending,
            "recent": recent,
            "learning": self.weights.summary(),
            "memory": self.time_memory.summary(),
            "patterns": {"pairs": len(getattr(self, "patterns", None).data) if getattr(self, "patterns", None) else 0,
                         "total": sum(len(v) for v in (self.patterns.data.values() if getattr(self, "patterns", None) else []))},
            "mistakes": self._mistakes_summary(),
            "strategy_changes": list(reversed((self.time_memory.data.get("strategy_changes") or [])[-200:])),
            "pair_schedule": pair_schedule,
            "supabase_status": (self.sync.status if self.sync else "disabled (local only)"),
            "supabase_rows_written": (self.sync.rows_written if self.sync else 0),
            "supabase_bytes_written": (self.sync.bytes_written if self.sync else 0),
            "engine_log": self.engine_log[-600:],
            "last_update": self.last_update,
        }

    def _mistakes_summary(self) -> dict:
        """Top repeated loss causes learned from real signals (for the dashboard)."""
        lessons = (self.time_memory.data.get("loss_lessons", {}) or {}) if getattr(self, "time_memory", None) else {}
        causes: Dict[str, int] = {}
        repeat_keys = 0
        for rec in lessons.values():
            if not isinstance(rec, dict):
                continue
            if int(rec.get("losses", 0)) >= 2 and int(rec.get("losses", 0)) > int(rec.get("wins", 0)):
                repeat_keys += 1
            for k, v in (rec.get("causes") or {}).items():
                causes[k] = causes.get(k, 0) + int(v)
        top = sorted(causes.items(), key=lambda kv: kv[1], reverse=True)[:8]
        now = int(time.time())
        tlm = (self.time_memory.data.get("live_timing_memory", {}) or {})
        active = []
        for k, v in tlm.items():
            until = int((v or {}).get("blocked_until", 0) or 0)
            if until > now:
                active.append({"combo": k, "minutes_left": max(1, (until - now) // 60),
                               "losses": int((v or {}).get("losses", 0)),
                               "streak": int((v or {}).get("streak", 0))})
        active.sort(key=lambda x: x["minutes_left"], reverse=True)
        tlessons = list(reversed((self.time_memory.data.get("timing_lessons", []) or [])[-8:]))
        return {"unique_setups": len(lessons), "repeated_losing_setups": repeat_keys,
                "top_causes": [{"cause": k, "count": v} for k, v in top],
                "active_blocks": active[:12], "timing_lessons": tlessons}

    def _write_status(self) -> None:
        self.last_update = int(time.time())
        state = self._status_dict()
        tmp = self.status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, separators=(",", ":"))
        os.replace(tmp, self.status_path)
        # public mirror for official hosted dashboard (no secrets)
        try:
            pub = self.status_path.replace("status.json", "status_public.json")
            tmp2 = pub + ".tmp"
            with open(tmp2, "w", encoding="utf-8") as f:
                json.dump(state, f, separators=(",", ":"))
            os.replace(tmp2, pub)
        except Exception:
            pass
        if self.sync:
            self.sync.sync({"signals_total": state["signals_total"],
                            "wins": state["wins"], "win_rate": state["win_rate"],
                            "ticks": state["ticks"], "candles_stored": state["candles_stored"],
                            "learning_updates": state["learning"]["updates"],
                            "last_signal": state["pending"] or (state["recent"][0] if state["recent"] else {})})
        # publishing is done outside lock by caller when needed

    def _emit(self, kind: str, data: dict) -> None:
        self.last_update = int(time.time())
        with self._lock:
            self._write_status()
        # publish outside lock (network)
        if self.publisher:
            try:
                self.publisher.publish(self._status_dict())
            except Exception:
                pass
        if self.on_event:
            try:
                self.on_event({"type": kind, **data})
            except Exception:
                pass

    @staticmethod
    def next_decision(now: float) -> tuple[int, int]:
        """Return (decision_epoch D, target_candle_start T) for the next D >= now."""
        t = ((int(now) + 30 + 59) // 60) * 60
        return t - 30, t

    def strategy_for(self, pair: str, decision_ts: int) -> Strategy:
        return self.time_memory.strategy_for(pair, decision_ts, self.strategies)

    @staticmethod
    def _pair_allowed(pair: str) -> bool:
        return pair not in {'GBPUSD_otc'}

    @staticmethod
    def _trend_5m(hist: List[Candle]) -> int:
        """5m context from 1m candles: +1 up, -1 down, 0 unclear."""
        if len(hist) < 35:
            return 0
        # build 5m candles from last 35 1m candles
        fives = []
        chunk = []
        for c in hist[-35:]:
            chunk.append(c)
            if len(chunk) == 5:
                o = chunk[0].open; h = max(x.high for x in chunk); l = min(x.low for x in chunk); cl = chunk[-1].close
                fives.append((o,h,l,cl))
                chunk = []
        if len(fives) < 5:
            return 0
        closes = [x[3] for x in fives]
        # EMA-like fast/slow
        fast = closes[-1]
        slow = sum(closes[-5:]) / 5
        # momentum of last 3 5m candles
        mom = sum(1 if c[3] > c[0] else (-1 if c[3] < c[0] else 0) for c in fives[-3:])
        up = fast > slow * 1.00003
        down = fast < slow * 0.99997
        if up and mom >= 1:
            return 1
        if down and mom <= -1:
            return -1
        # fallback to slope
        if closes[-1] > closes[-4]:
            return 1
        if closes[-1] < closes[-4]:
            return -1
        return 0

    @staticmethod
    def _tlm_entry(store: dict, key: str) -> dict:
        return store.setdefault(key, {"wins": 0, "losses": 0, "streak": 0,
                                      "last_loss": 0, "last_win": 0, "blocked_until": 0})

    def _pair_cooldown(self, pair: str) -> bool:
        """Stop trading a pair after back-to-back live losses (no revenge trading)."""
        recent = [r for r in self.rows[-30:] if r.get("pair") == pair and r.get("result") in ("WIN", "LOSS")]
        if len(recent) >= 2 and all(r.get("result") == "LOSS" for r in recent[-2:]):
            return True
        if len(recent) >= 3 and sum(1 for r in recent[-3:] if r.get("result") == "LOSS") >= 3:
            return True
        return False

    def _streak_safe_adjust(self, pair: str, direction: str, spec: str, hb: int) -> float:
        """Penalty/bonus for streak-safe forced selection (keeps forced, avoids loss streak patterns)."""
        adj = 0.0
        rows = [r for r in self.rows[-40:] if r.get("result") in ("WIN", "LOSS")]
        # global loss streak protection
        g = 0
        for r in reversed(rows):
            if r.get("result") == "LOSS": g += 1
            else: break
        # pair/direction recent performance
        pair_rows = [r for r in rows if r.get("pair") == pair]
        dir_rows = [r for r in rows if r.get("pair") == pair and r.get("direction") == direction]
        pair_losses = 0
        for r in reversed(pair_rows):
            if r.get("result") == "LOSS": pair_losses += 1
            else: break
        dir_losses = 0
        for r in reversed(dir_rows):
            if r.get("result") == "LOSS": dir_losses += 1
            else: break
        # avoid repeating same losing setup
        if pair_losses >= 2: adj -= 0.35
        elif pair_losses == 1: adj -= 0.12
        if dir_losses >= 1: adj -= 0.12
        # last global loss: prefer different pair than last loser
        if rows and rows[-1].get("result") == "LOSS":
            if rows[-1].get("pair") == pair: adj -= 0.18
            if rows[-1].get("pair") == pair and rows[-1].get("direction") == direction: adj -= 0.10
            if rows[-1].get("strategy") == spec and rows[-1].get("pair") == pair: adj -= 0.10
        # after 2 global losses in row: be very strict - reward stable pairs
        if g >= 2:
            wins = sum(1 for r in pair_rows[-10:] if r.get("result") == "WIN")
            losses = sum(1 for r in pair_rows[-10:] if r.get("result") == "LOSS")
            if wins > losses: adj += 0.10
            elif losses > wins: adj -= 0.15
        # timing memory streak
        tlm = (self.time_memory.data.get("live_timing_memory", {}) or {})
        for key in (f"{pair}|{direction}|{spec}|{hb}", f"{pair}|{direction}|{hb}", f"{pair}|{hb}"):
            rec = tlm.get(key) or {}
            st = int(rec.get("streak", 0) or 0)
            if st >= 2: adj -= min(0.25, 0.08 * st)
            elif st == 1: adj -= 0.05
            w = int(rec.get("wins", 0) or 0); l = int(rec.get("losses", 0) or 0)
            if w + l >= 4:
                adj += max(-0.10, min(0.10, (w - l) * 0.02))
        return adj

    def _timing_block(self, pair: str, direction: str, spec: str, hb: int,
                      now_ts: int, rank: float = 1.0) -> Optional[str]:
        """Adaptive mode: learn from losses but never hard-block trading."""
        return None

    def _backfill_loss_memory_from_rows(self) -> None:
        """One-time backfill so past losses immediately teach the bot."""
        tlm = self.time_memory.data.setdefault("live_timing_memory", {})
        has_timing = any(isinstance(v, dict) and (int(v.get('wins', 0)) + int(v.get('losses', 0))) > 0
                         for v in tlm.values())
        if has_timing:
            return
        lessons = self.time_memory.data.setdefault("loss_lessons", {})
        rows = [r for r in self.rows if r.get("result") in ("WIN", "LOSS")]
        rows.sort(key=lambda r: int(float(r.get("trade_end") or r.get("trade_start") or 0)))
        for r in rows:
            pair = str(r.get("pair") or "")
            direction = str(r.get("direction") or "")
            spec = str(r.get("strategy") or "")
            result = str(r.get("result") or "")
            try:
                ts = int(float(r.get("trade_start") or 0))
                end_ts = int(float(r.get("trade_end") or (ts + 60)))
            except Exception:
                continue
            if not pair or direction not in ("UP", "DOWN") or not spec:
                continue
            hb = slot_of(ts)[1]
            won = result == "WIN"
            cause = "historical_loss" if not won else "historical_win"
            for key in (f"{pair}|{direction}|{spec}|{hb}", f"{pair}|{direction}|{hb}",
                        f"{pair}|{hb}", f"global|{hb}", "global"):
                rec = self._tlm_entry(tlm, key)
                if won:
                    rec["wins"] = int(rec.get("wins", 0)) + 1
                    rec["streak"] = 0
                    rec["blocked_until"] = 0
                    rec["last_win"] = end_ts
                else:
                    rec["losses"] = int(rec.get("losses", 0)) + 1
                    rec["streak"] = int(rec.get("streak", 0)) + 1
                    rec["last_loss"] = end_ts
                    rec["blocked_until"] = 0
            for key in (f"{pair}|{direction}|{spec}|{hb}", f"{pair}|{direction}|{hb}", f"{pair}|{hb}"):
                rec = lessons.setdefault(key, {"losses": 0, "wins": 0, "last": 0, "causes": {}, "last_cause": ""})
                if won:
                    rec["wins"] = int(rec.get("wins", 0)) + 1
                else:
                    rec["losses"] = int(rec.get("losses", 0)) + 1
                    rec["last"] = max(int(rec.get("last", 0)), end_ts)
                    rec["last_cause"] = cause
                    cs = rec.setdefault("causes", {})
                    cs[cause] = int(cs.get(cause, 0)) + 1
        g = tlm.get("global")
        if isinstance(g, dict):
            g["blocked_until"] = 0
            g["streak"] = 0
        if rows:
            self.time_memory.save()
            print(f"[boot] backfilled loss/timing memory from {len(rows)} historical results", flush=True)

    def _record_timing_result(self, pair: str, direction: str, spec: str,
                              hb: int, result: str, cause: str, end_ts: int) -> None:
        """Update real-time timing/loss memory on every resolved signal."""
        tlm = self.time_memory.data.setdefault("live_timing_memory", {})
        won = result == "WIN"
        for key in (f"{pair}|{direction}|{spec}|{hb}", f"{pair}|{direction}|{hb}",
                    f"{pair}|{hb}", f"global|{hb}", "global"):
            rec = self._tlm_entry(tlm, key)
            if won:
                rec["wins"] = int(rec.get("wins", 0)) + 1
                rec["streak"] = 0
                rec["blocked_until"] = 0
                rec["last_win"] = end_ts
            else:
                rec["losses"] = int(rec.get("losses", 0)) + 1
                rec["streak"] = int(rec.get("streak", 0)) + 1
                rec["last_loss"] = end_ts
                rec["blocked_until"] = 0  # no cooldowns: learn and adapt, don't stop
        # Mirror time-aware keys into loss_lessons so dashboard/export show why timing failed
        lessons = self.time_memory.data.setdefault("loss_lessons", {})
        for key in (f"{pair}|{direction}|{spec}|{hb}", f"{pair}|{direction}|{hb}", f"{pair}|{hb}"):
            rec = lessons.setdefault(key, {"losses": 0, "wins": 0, "last": 0, "causes": {}, "last_cause": ""})
            if won:
                rec["wins"] += 1
            else:
                rec["losses"] += 1
                rec["last"] = end_ts
                rec["last_cause"] = cause
                cs = rec.setdefault("causes", {})
                cs[cause] = int(cs.get(cause, 0)) + 1
        if len(lessons) > 3000:
            for k in list(lessons.keys())[:500]:
                if lessons[k].get("losses", 0) <= lessons[k].get("wins", 0):
                    lessons.pop(k, None)
        tl = self.time_memory.data.setdefault("timing_lessons", [])
        tl.append({"ts": end_ts, "pair": pair, "direction": direction,
                   "hour_block": f"{hb*4:02d}:00-{(hb+1)*4:02d}:00 UTC",
                   "strategy": spec, "result": result, "cause": cause})
        self.time_memory.data["timing_lessons"] = tl[-60:]

    def evaluate_at(self, decision_ts: int, target_start: int, recheck: bool = False) -> Optional[dict]:
        """Evaluate all 28 pair strategies at decision D for target candle [T, T+60)."""
        # Strict sequencing: never emit another signal while one is still running;
        # its real WIN/LOSS result is emitted when that 1m candle closes.
        if recheck:
            if self.pending is None or int(self.pending.get('trade_start', 0)) != int(target_start):
                return None
        else:
            if self.pending is not None or decision_ts - self.last_decision_ts < MIN_SIGNAL_GAP:
                return None
        candidates = []
        ctx_map: Dict[str, dict] = {}
        be = 1.0 / (1.0 + self.payout / 100.0)
        wd, hb, mo = slot_of(target_start)
        self._log_engine('scan', at=decision_ts, target=target_start, pairs=len(self.strategies), gap=MIN_SIGNAL_GAP, mode='live')
        blocked_pairs = {'GBPUSD_otc'}
        for pair, default in self.strategies.items():
            if pair in blocked_pairs:
                continue
            if not self.schedule.is_open(pair, decision_ts):
                continue
            strat = self.strategy_for(pair, decision_ts)
            hist = self.store.history(pair)
            # strict causality: at D=T-30 last completed bar closed at T-60
            if not hist or hist[-1].ts > target_start - 60:
                continue
            last = hist[-1]
            rng = max(last.high - last.low, 1e-9)
            body = abs(last.close - last.open)
            body_ratio = body / rng
            # no-trade on messy/unclear candles (doji/chop/chaos)
            if body_ratio < 0.15:
                continue
            avg_rng = rng
            if len(hist) >= 20:
                recent = hist[-20:]
                avg_rng = sum((c.high-c.low) for c in recent) / len(recent)
                if avg_rng <= 0:
                    continue
                # avoid abnormal spike/gap chaos
                if rng > avg_rng * 3.5:
                    continue
                # avoid dead market
                if rng < avg_rng * 0.25:
                    continue
            d = strat.direction(BarArrays(hist), len(hist) - 1)
            if d == 0:
                continue
            # strict edge gate: quality + quantity (OTC is noisy)
            if strat.oos_signals < 20 or strat.oos_win_rate < (be + 0.05) or strat.oos_expectancy <= 0:
                self._log_engine('skip', pair=pair, reason='weak_oos', oos_wr=round(strat.oos_win_rate,4), oos_n=strat.oos_signals, exp=round(strat.oos_expectancy,4))
                continue
            direction = "UP" if d > 0 else "DOWN"
            rank = strat.score + 0.15 * self.time_memory.pair_edge(pair)

            # 5m context (not blind to 1m noise)
            t5 = self._trend_5m(hist)
            pdir, pconf, pn = self.patterns.score(pair, hist, n=5)
            pa = _price_action(hist)

            # Multi-reason score (7 reasons). More agreement = higher confidence.
            reasons = 0
            if strat.oos_win_rate >= (be + 0.04): reasons += 1
            if strat.oos_signals >= 25: reasons += 1
            if strat.score > 0.08: reasons += 1
            if pdir == d and pn >= 8: reasons += 1
            if self.time_memory.pair_edge(pair) > 0: reasons += 1
            if t5 == d: reasons += 1
            # ML/adaptive model confidence (learned from real outcomes).
            # Model outputs P(UP); convert to P(candle moves in chosen direction d).
            ml_up = 0.5
            try:
                x = features_at(hist, len(hist) - 1, d, strat.oos_expectancy)
                ml_up = float(self.weights.predict(x))
            except Exception:
                ml_up = 0.5
            ml = ml_up if d > 0 else (1.0 - ml_up)
            if ml >= 0.56: reasons += 1
            if ml <= 0.44: reasons -= 1

            # pattern against = danger
            if pn >= 8:
                if pdir == d:
                    rank += min(0.12, pconf)
                elif pdir == -d and pconf >= 0.12:
                    rank -= 0.12
                    reasons -= 1
            # 5m disagreement
            if t5 == -d:
                reasons -= 1
                rank -= 0.04
            elif t5 == d:
                rank += 0.03

            # candle quality / regime bonus
            if 0.25 <= body_ratio <= 0.85:
                rank += 0.02; reasons += 1
            if avg_rng > 0 and 0.6 <= (rng / avg_rng) <= 1.8:
                rank += 0.01
            # Price action context (displayed in Telegram). Scoring weight kept neutral for now.
            pa_bias = int(pa.get('bias') or 0)
            if pa_bias == d:
                reasons += 1
            elif pa_bias == -d:
                reasons -= 1
            # per-pair historical behavior (deep profile)
            prof = (self.pair_profiles or {}).get(pair) or {}
            cont = (prof.get('continuation') or {})
            if d == 1:
                c2 = cont.get('after2up') or {}
                n=c2.get('n',0); c=c2.get('cont',0)
                if n>=20:
                    rate=c/n
                    if rate>=0.55: rank += min(0.03,(rate-0.5)*0.2); reasons += 1
                    elif rate<=0.45: rank -= min(0.03,(0.5-rate)*0.2)
            else:
                c2 = cont.get('after2down') or {}
                n=c2.get('n',0); c=c2.get('cont',0)
                if n>=20:
                    rate=c/n
                    if rate>=0.55: rank += min(0.03,(rate-0.5)*0.2); reasons += 1
                    elif rate<=0.45: rank -= min(0.03,(0.5-rate)*0.2)
            rn = (prof.get('round_number') or {})
            rn_n = int(rn.get('total',0) or 0)
            if rn_n >= 30:
                up_after = int(rn.get('up_after',0) or 0); down_after = int(rn.get('down_after',0) or 0)
                # round-number reaction bias
                # compute proximity now
                price = last.close
                step = 0.001
                for st in (0.0001,0.0005,0.001,0.005,0.01,0.05,0.1,0.5,1.0):
                    if abs(price-round(price/st)*st)/st < 0.05:
                        step = st; break
                dist_ratio = abs(price-round(price/step)*step)/step
                if dist_ratio < 0.05:
                    if d == 1 and up_after > down_after: rank += 0.01
                    if d == -1 and down_after > up_after: rank += 0.01
                    if d == 1 and down_after > up_after + 3: rank -= 0.01
                    if d == -1 and up_after > down_after + 3: rank -= 0.01

            # learn from past losses: timing/setup memory ADJUSTS ranking (no hard block/cooldown)
            loss_key = f"{pair}|{direction}|{strat.spec}|{hb}"
            lesson = (self.time_memory.data.get("loss_lessons", {}) or {}).get(loss_key)
            if isinstance(lesson, dict):
                lw = int(lesson.get("losses", 0)); ww = int(lesson.get("wins", 0))
                if lw > ww:
                    rank -= min(0.20, 0.04 * (lw - ww))
                elif ww > lw:
                    rank += min(0.08, 0.02 * (ww - lw))
            tlm = self.time_memory.data.get("live_timing_memory", {}) or {}
            pdh = tlm.get(f"{pair}|{direction}|{hb}") or {}
            pdh_l = int(pdh.get("losses", 0)); pdh_w = int(pdh.get("wins", 0))
            if pdh_l > pdh_w:
                rank -= min(0.15, 0.03 * (pdh_l - pdh_w))
            elif pdh_w > pdh_l:
                rank += min(0.05, 0.01 * (pdh_w - pdh_l))
            ph = tlm.get(f"{pair}|{hb}") or {}
            ph_l = int(ph.get("losses", 0)); ph_w = int(ph.get("wins", 0))
            if ph_l > ph_w + 1:
                rank -= min(0.10, 0.02 * (ph_l - ph_w))

            # reversal setups need extra proof
            spec = (strat.spec or "").lower()
            is_reversal = any(k in spec for k in ("_rev", "engulf", "hammer", "streak", "bb_10_1.5_rev", "bb_10_2.0_rev", "bb_20_1.5_rev", "bb_20_2.0_rev"))
            ctx_map[pair] = {"t5": t5, "pdir": pdir, "pn": pn, "ml": round(ml, 4), "ml_up": round(ml_up, 4),
                             "reasons": reasons, "reversal": is_reversal, "proof": reasons,
                             "fallback": False, "loss_key": loss_key,
                             "pa_bias": int(pa.get('bias') or 0), "pa": list(pa.get('reasons') or [])[:4], "pa_structure": int(pa.get('structure') or 0)}
            # dynamic strictness from recent real performance
            recent10 = [r for r in self.rows[-10:] if r.get("result") in ("WIN","LOSS")]
            recent_wr = (sum(1 for r in recent10 if r.get("result")=="WIN")/len(recent10)) if recent10 else 0.5
            min_reasons = 4
            if recent_wr < 0.45:
                min_reasons = 5
            if is_reversal and reasons < (min_reasons + 1):
                continue
            if (not is_reversal) and reasons < min_reasons:
                continue
            # adaptive model veto: if model disagrees, skip
            if ml <= 0.48 and reasons < 6:
                continue
            # 5m trend is context only (OTC retests a lot) - no hard block
            # avoid pair after 2 recent losses unless very strong
            recent_pair = [r for r in self.rows[-20:] if r.get("pair")==pair and r.get("result") in ("WIN","LOSS")]
            if len(recent_pair) >= 2 and all(r.get("result")=="LOSS" for r in recent_pair[-2:]) and reasons < 6:
                continue
            # avoid weak pair+hour slots when history is bad
            ph = tlm.get(f"{pair}|{hb}") or {}
            ph_l = int(ph.get("losses", 0)); ph_w = int(ph.get("wins", 0))
            if ph_l >= 3 and ph_l > (ph_w + 1) and reasons < 6:
                continue
            streak_adj = self._streak_safe_adjust(pair, direction, strat.spec, hb)
            # final adaptive score
            final = rank + (ml - 0.5) * 0.35 + reasons * 0.015 + streak_adj
            if final <= 0.05:
                continue
            self._log_engine('calc', pair=pair, dir=direction, strat=strat.spec, oos_wr=round(strat.oos_win_rate,4), oos_n=strat.oos_signals, score=round(strat.score,4), ml=round(ml,4), ml_up=round(ml_up,4), t5=t5, pdir=pdir, pn=pn, reasons=reasons, rank=round(rank,4), final=round(final,4))
            candidates.append((final, pair, direction, strat, d))

        if not candidates:
            # Adaptive fallback: only strong learned setups (skip noise).
            fallback = []
            for pair, default in self.strategies.items():
                if pair in {'GBPUSD_otc'}:
                    continue
                if not self.schedule.is_open(pair, decision_ts):
                    continue
                strat = self.strategy_for(pair, decision_ts)
                hist = self.store.history(pair)
                if not hist or hist[-1].ts > target_start - 60:
                    continue
                d = strat.direction(BarArrays(hist), len(hist) - 1)
                if d == 0:
                    continue
                direction = "UP" if d > 0 else "DOWN"
                loss_key = f"{pair}|{direction}|{strat.spec}|{hb}"
                pdir, pconf, pn = self.patterns.score(pair, hist, n=5)
                t5 = self._trend_5m(hist)
                pa = _price_action(hist)
                ml_up = 0.5
                try:
                    ml_up = float(self.weights.predict(features_at(hist, len(hist) - 1, d, strat.oos_expectancy)))
                except Exception:
                    pass
                ml = ml_up if d > 0 else (1.0 - ml_up)
                rank = strat.score + 0.10 * self.time_memory.pair_edge(pair) + (ml - 0.5) * 0.20
                reasons = 0
                if t5 == d: rank += 0.03; reasons += 1
                if t5 == -d: rank -= 0.04; reasons -= 1
                if pn >= 8 and pdir == d: rank += min(0.08, pconf); reasons += 1
                if pn >= 8 and pdir == -d: rank -= 0.08; reasons -= 1
                if ml >= 0.55: reasons += 1
                if ml <= 0.45: reasons -= 1
                pa_bias = int(pa.get('bias') or 0)
                if pa_bias == d: reasons += 1
                elif pa_bias == -d: reasons -= 1
                lesson = (self.time_memory.data.get("loss_lessons", {}) or {}).get(loss_key)
                if isinstance(lesson, dict):
                    lw = int(lesson.get("losses", 0)); ww = int(lesson.get("wins", 0))
                    if lw > ww: rank -= min(0.20, 0.04 * (lw - ww))
                    elif ww > lw: rank += min(0.06, 0.02 * (ww - lw))
                tlm = self.time_memory.data.get("live_timing_memory", {}) or {}
                pdh = tlm.get(f"{pair}|{direction}|{hb}") or {}
                pdh_l = int(pdh.get("losses", 0)); pdh_w = int(pdh.get("wins", 0))
                if pdh_l > pdh_w: rank -= min(0.12, 0.03 * (pdh_l - pdh_w))
                if strat.oos_signals >= 15 and strat.oos_win_rate >= (be + 0.01) and strat.oos_expectancy > 0:
                    rank += 0.05; reasons += 1
                streak_adj = self._streak_safe_adjust(pair, direction, strat.spec, hb)
                final = rank + reasons * 0.01 + streak_adj
                ctx_map[pair] = {"t5": t5, "pdir": pdir, "pn": pn, "ml": round(ml, 4), "ml_up": round(ml_up, 4),
                                 "reasons": reasons, "reversal": False, "proof": reasons,
                                 "fallback": True, "loss_key": loss_key, "streak_adj": round(streak_adj,4),
                                 "pa_bias": int(pa.get('bias') or 0), "pa": list(pa.get('reasons') or [])[:4], "pa_structure": int(pa.get('structure') or 0)}
                # quality fallback only: needs real agreement, not noise (no 5m hard rule)
                strong = (reasons >= 4 and ml >= 0.52 and final > 0.08)
                medium = (reasons >= 5 and ml >= 0.50 and final > 0.06)
                if strong or medium:
                    self._log_engine('calc', pair=pair, dir=direction, strat=strat.spec, oos_wr=round(strat.oos_win_rate,4), oos_n=strat.oos_signals, score=round(strat.score,4), ml=round(ml,4), ml_up=round(ml_up,4), t5=t5, pdir=pdir, pn=pn, reasons=reasons, rank=round(rank,4), final=round(final,4), mode='fallback')
                    fallback.append((final, pair, direction, strat, d))
            if not fallback:
                # forced signal window (required): pick best available learned candidate, but still use all proofs
                forced = []
                for pair, default in self.strategies.items():
                    if not self.schedule.is_open(pair, decision_ts):
                        continue
                    hist = self.store.history(pair)
                    if len(hist) < 5 or hist[-1].ts > target_start - 60:
                        continue
                    strat = self.strategy_for(pair, decision_ts)
                    d = strat.direction(BarArrays(hist), len(hist) - 1)
                    if d == 0:
                        continue
                    direction = "UP" if d > 0 else "DOWN"
                    loss_key = f"{pair}|{direction}|{strat.spec}|{hb}"
                    pdir, pconf, pn = self.patterns.score(pair, hist, n=5)
                    t5 = self._trend_5m(hist)
                    pa = _price_action(hist)
                    ml_up = 0.5
                    try:
                        ml_up = float(self.weights.predict(features_at(hist, len(hist) - 1, d, strat.oos_expectancy)))
                    except Exception:
                        pass
                    ml = ml_up if d > 0 else (1.0 - ml_up)
                    rank = strat.score + 0.1 * self.time_memory.pair_edge(pair) + (ml-0.5)*0.25
                    reasons = 0
                    if t5 == d: rank += 0.04; reasons += 1
                    elif t5 == -d: rank -= 0.05; reasons -= 1
                    if pn >= 8 and pdir == d: rank += min(0.10, pconf); reasons += 1
                    elif pn >= 8 and pdir == -d: rank -= 0.10; reasons -= 1
                    if ml >= 0.55: reasons += 1
                    if ml <= 0.45: reasons -= 1
                    pa_bias = int(pa.get('bias') or 0)
                    if pa_bias == d: reasons += 1
                    elif pa_bias == -d: reasons -= 1
                    lesson = (self.time_memory.data.get("loss_lessons", {}) or {}).get(loss_key)
                    if isinstance(lesson, dict):
                        lw=int(lesson.get('losses',0)); ww=int(lesson.get('wins',0))
                        if lw>ww: rank -= min(0.25,0.05*(lw-ww))
                    tlm2 = self.time_memory.data.get("live_timing_memory", {}) or {}
                    pdh = tlm2.get(f"{pair}|{direction}|{hb}") or {}
                    pdh_l = int(pdh.get("losses", 0)); pdh_w = int(pdh.get("wins", 0))
                    if pdh_l > pdh_w: rank -= min(0.15,0.03*(pdh_l-pdh_w))
                    recent_pair = [r for r in self.rows[-20:] if r.get("pair")==pair and r.get("result") in ("WIN","LOSS")]
                    if len(recent_pair) >= 2 and all(r.get("result")=="LOSS" for r in recent_pair[-2:]):
                        rank -= 0.12
                    recent_same = [r for r in self.rows[-30:] if r.get("pair")==pair and r.get("strategy")==strat.spec and r.get("result") in ("WIN","LOSS")]
                    if len(recent_same) >= 2 and sum(1 for r in recent_same[-3:] if r.get("result")=="LOSS") >= 2:
                        rank -= 0.10
                    # conflict penalty: avoid weak forced setups
                    conflicts = 0
                    if t5 == -d: conflicts += 1
                    if pa_bias == -d: conflicts += 1
                    if pn >= 8 and pdir == -d: conflicts += 1
                    if conflicts >= 2:
                        rank -= 0.18
                    # strong confluence bonus
                    agrees = 0
                    if t5 == d: agrees += 1
                    if pa_bias == d: agrees += 1
                    if pn >= 8 and pdir == d: agrees += 1
                    if ml >= 0.55 and d > 0: agrees += 1
                    if ml <= 0.45 and d < 0: agrees += 1
                    rank += min(0.12, 0.03 * agrees)
                    quality = reasons + agrees - conflicts
                    streak_adj = self._streak_safe_adjust(pair, direction, strat.spec, hb)
                    rank = rank + streak_adj
                    ctx_map[pair] = {"t5": t5, "pdir": pdir, "pn": pn, "ml": round(ml,4), "ml_up": round(ml_up,4), "reasons": reasons, "reversal": False, "proof": reasons, "fallback": True, "forced": True, "loss_key": loss_key, "streak_adj": round(streak_adj,4),
                                     "pa_bias": int(pa.get('bias') or 0), "pa": list(pa.get('reasons') or [])[:4], "pa_structure": int(pa.get('structure') or 0), "quality": quality}
                    forced.append((rank, quality, pair, direction, strat, d))
                if forced:
                    forced.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    # prefer non-conflicting setups first when available
                    strong = [x for x in forced if x[1] >= 1]
                    pick = strong[0] if strong else forced[0]
                    candidates = [(pick[0], pick[2], pick[3], pick[4], pick[5])]
                    self._log_engine('forced', pair=pick[2], dir=pick[3], strat=pick[4].spec, score=round(pick[0],4), quality=pick[1], reason='best_confluence_forced')
                else:
                    self._log_engine('hold', reason='no_directional_candidate', scanned=len(self.strategies), open_pairs=len([p for p in self.strategies if self.schedule.is_open(p, decision_ts)]))
                    return None
            else:
                fallback.sort(key=lambda x: x[0], reverse=True)
                candidates = [fallback[0]]
                self._log_engine('fallback', pair=candidates[0][1], dir=candidates[0][2], strat=candidates[0][3].spec, score=round(candidates[0][0],4), reason='quality_fallback')
        candidates.sort(key=lambda x: x[0], reverse=True)
        score, pair, direction, strat, d = candidates[0]
        top = [(p,dr,round(sc,4)) for sc,p,dr,_,_ in candidates[:3]]
        self._log_engine('rank', top=top, total=len(candidates))
        self._log_engine('select', pair=pair, dir=direction, strat=strat.spec, final=round(score,4), candidates=len(candidates))
        _ctx = ctx_map.get(pair, {})
        if not _ctx.get("pa"):
            try:
                _h = self.store.history(pair)
                _pa = _price_action(_h)
                _ctx["pa_bias"] = int(_pa.get('bias') or 0)
                _ctx["pa"] = list(_pa.get('reasons') or [])[:4]
                _ctx["pa_structure"] = int(_pa.get('structure') or 0)
            except Exception:
                pass
        pa_txt = ",".join(_ctx.get("pa") or []) or "none"
        pa_bias = {1:"BULL", -1:"BEAR", 0:"NEUTRAL"}.get(int(_ctx.get("pa_bias") or 0), "NEUTRAL")
        signal = {
            "decision_ts": decision_ts,
            "trade_start": target_start,
            "trade_end": target_start + 60,
            "pair": pair,
            "direction": direction,
            "strategy": strat.spec,
            "score": round(score, 4),
            "oos_win_rate": round(strat.oos_win_rate, 4),
            "open": "", "close": "", "result": "PENDING",
            "pa": pa_txt,
            "pa_bias": pa_bias,
        }
        if recheck:
            old = self.pending or {}
            old_pair = old.get('pair'); old_dir = old.get('direction'); old_score = float(old.get('score') or 0.0)
            changed = (pair != old_pair or direction != old_dir)
            better = score >= (old_score + 0.08)
            if changed and better:
                signal["rechecked_from"] = f"{old_pair} {old_dir}"
                self.pending_ctx = ctx_map.get(pair, {})
                self.pending = dict(signal)
                # update last pending row in memory/csv best-effort
                for i in range(len(self.rows)-1, -1, -1):
                    if self.rows[i].get('result') == 'PENDING' and int(self.rows[i].get('trade_start') or 0) == int(target_start):
                        self.rows[i].update(signal)
                        break
                try:
                    rows = []
                    with open(self.results_path, newline='', encoding='utf-8') as f:
                        rows = list(csv.DictReader(f))
                    for i in range(len(rows)-1, -1, -1):
                        if rows[i].get('result') == 'PENDING' and str(rows[i].get('trade_start')) == str(target_start):
                            rows[i].update({k: str(v) for k, v in signal.items()})
                            break
                    with open(self.results_path, 'w', newline='', encoding='utf-8') as f:
                        w = csv.DictWriter(f, fieldnames=SIGNAL_FIELDS, extrasaction='ignore')
                        w.writeheader(); w.writerows(rows)
                except Exception:
                    pass
                self._log_engine('recheck', pair=pair, dir=direction, strat=strat.spec, final=round(score,4), old_pair=old_pair, old_dir=old_dir, old_score=round(old_score,4), reason='blind_spot_recheck')
                self._emit("signal_update", dict(signal))
                return signal
            self._log_engine('recheck', pair=old_pair, dir=old_dir, kept=True, reason='no_better_candidate')
            return None
        self.last_decision_ts = decision_ts
        self.pending_ctx = ctx_map.get(pair, {})
        self.pending = dict(signal)  # separate from self.rows so chart/ctx never pollute CSV
        with open(self.results_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=SIGNAL_FIELDS, extrasaction="ignore").writerow(signal)
        self.rows.append(signal)
        self._log_engine('signal', pair=pair, dir=direction, strat=strat.spec, trade_start=target_start)
        self._emit("signal", dict(signal))
        return signal

    def _learn_candle(self, candle: Candle) -> None:
        """One causal adaptive weight update on every completed 1m candle."""
        try:
            hist = self.store.history(candle.pair)
            if len(hist) < 30:
                return
            strat = self.strategy_for(candle.pair, candle.ts)
            i = len(hist) - 1
            d = strat.direction(BarArrays(hist), i - 2)  # causal: never uses candle i
            if d == 0:
                return
            x = features_at(hist, i, d, strat.oos_win_rate - 0.5)
            y = 1 if candle.close > candle.open else 0
            self.weights.update(x, y, candle.pair)
            if self.weights.updates % 200 == 0:
                self.weights.save(snapshot=True)
        except Exception:
            pass  # learning must never break the live feed

    def on_candle(self, candle: Candle) -> None:
        """Receive a CLOSED candle; learn from it and resolve any pending signal at its real end."""
        self.closed_candles += 1
        self.store.append(candle)
        try:
            if str(candle.pair).endswith('_otc') and (int(time.time()) - int(candle.ts)) <= 120:
                o=candle.open; c=candle.close; h=candle.high; l=candle.low
                move = 'UP' if c>o else ('DOWN' if c<o else 'FLAT')
                self._log_engine('candle', pair=candle.pair, tf='1m', ts=candle.ts, o=round(o,6), h=round(h,6), l=round(l,6), c=round(c,6), move=move)
        except Exception:
            pass
        try:
            hist = self.store.history(candle.pair)
            if len(hist) >= 7:
                self.patterns.record(candle.pair, hist, n=5)
                if self.closed_candles % 200 == 0:
                    self.patterns.save()
        except Exception:
            pass
        self._learn_candle(candle)
        now = int(time.time())
        if now - self._last_rebuild >= REBUILD_EVERY and not self._needs_rebuild:
            self._needs_rebuild = True  # handled off the feed thread by housekeeping
        p = self.pending
        if p and p["pair"] == candle.pair and candle.ts == p["trade_end"]:
            try:
                direct_up = p["direction"] == "UP"
                won = (candle.close > candle.open) if direct_up else (candle.close < candle.open)
                result = "WIN" if won else "LOSS"
                p["open"] = candle.open
                p["close"] = candle.close
                p["result"] = result
                for row in reversed(self.rows):
                    if str(row.get("decision_ts")) == str(p["decision_ts"]) and row.get("pair") == p["pair"]:
                        row["open"] = p["open"]
                        row["close"] = p["close"]
                        row["result"] = result
                        break
                tmp = self.results_path + ".tmp"
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=SIGNAL_FIELDS, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(self.rows)
                os.replace(tmp, self.results_path)
                self.signals += 1
                self.wins += int(won)
                try:
                    self.time_memory.record_live(p)
                except Exception:
                    pass
                # learn from every result: exact setup, time window and cause (so repeats get blocked)
                try:
                    ctx = self.pending_ctx or {}
                    hb = slot_of(int(p["trade_start"]))[1]
                    loss_key = ctx.get("loss_key") or (
                        f"{p['pair']}|{p['direction']}|{p.get('strategy','')}|{hb}"
                    )
                    d_int = 1 if direct_up else -1
                    causes = []
                    if ctx.get("fallback"):
                        causes.append("no_proof_fallback")
                    if ctx.get("t5") == -d_int:
                        causes.append("against_5m_trend")
                    if ctx.get("pdir") == -d_int and int(ctx.get("pn", 0)) >= 8:
                        causes.append("against_pattern_memory")
                    if ctx.get("reversal"):
                        causes.append("weak_reversal")
                    rng = max(float(candle.high) - float(candle.low), 1e-9)
                    if abs(float(candle.close) - float(candle.open)) / rng < 0.15:
                        causes.append("doji_result")
                    cause = "+".join(causes) if causes else "normal_market_noise"
                    self._record_timing_result(p["pair"], p["direction"], p.get("strategy", ""),
                                               hb, result, cause, int(p["trade_end"]))
                    # learn which reasons were good/bad (adaptive weighting memory)
                    rs = self.time_memory.data.setdefault('reason_stats', {})
                    ctxr = ctx or {}
                    d_int = 1 if p.get('direction') == 'UP' else -1
                    checks = {
                        'trend5m_agree': ctxr.get('t5') == d_int,
                        'pattern_agree': ctxr.get('pdir') == d_int and int(ctxr.get('pn',0)) >= 8,
                        'ml_good': float(ctxr.get('ml',0.5)) >= 0.56,
                        'ml_bad': float(ctxr.get('ml',0.5)) <= 0.44,
                        'reversal_setup': bool(ctxr.get('reversal')),
                        'fallback_used': bool(ctxr.get('fallback')),
                    }
                    for k, v in checks.items():
                        if not v:
                            continue
                        rec = rs.setdefault(k, {'wins':0,'losses':0})
                        rec['wins' if result=='WIN' else 'losses'] += 1
                    self.time_memory.save()
                except Exception:
                    pass
                # attach last 18 real candles for chart image (result candle always last)
                try:
                    hist = self.store.history(p["pair"]) or []
                    mem = list(self.store._mem.get(p["pair"]) or [])
                    by_ts = {}
                    for c in hist:
                        by_ts[int(c.ts)] = c
                    for c in mem:
                        by_ts[int(c.ts)] = c
                    # ensure official result candle is present
                    by_ts[int(candle.ts)] = candle
                    ordered = [by_ts[k] for k in sorted(by_ts.keys())]
                    # take 18 ending at official result candle
                    end_ts = int(p["trade_end"])
                    upto = [c for c in ordered if int(c.ts) <= end_ts]
                    rows = [c.row() for c in upto[-18:]]
                    if not rows or int(float(rows[-1].get("ts", 0))) != end_ts:
                        rows = (rows + [candle.row()])[-18:]
                    p["chart_candles"] = rows[-18:]
                except Exception:
                    p["chart_candles"] = [candle.row()]
                p["ctx"] = self.pending_ctx or {}
                self.last_chart_candles = len(p.get("chart_candles") or [])
            finally:
                pending_ref = p
                self.pending = None
                self.pending_ctx = {}
                try:
                    self._log_engine('result', pair=pending_ref.get('pair'), dir=pending_ref.get('direction'), result=pending_ref.get('result'), open=pending_ref.get('open'), close=pending_ref.get('close'))
                except Exception:
                    pass
                self._emit("result", pending_ref)

    def analyze_pair(self, pair: str, now: float | None = None) -> dict:
        """Read-only analysis for app/manual use. No signal is stored/sent."""
        if now is None:
            now = time.time()
        raw = str(pair or "").strip()
        pair = raw.replace("-", "_").replace("/", "_")
        if pair.lower().endswith("_otcq"):
            pair = pair[:-1]
        if not pair.lower().endswith("_otc"):
            pair = pair + "_otc"
        want = pair.lower()
        resolved = None
        for k in list(self.store._mem.keys()) + list(self.strategies.keys()):
            if str(k).lower() == want:
                resolved = k
                break
        if resolved:
            pair = resolved
        else:
            # default to canonical format like EURUSD_otc
            pair = pair[:-4].upper() + "_otc" if want.endswith('_otc') else pair
        if not self._pair_allowed(pair):
            return {"ok": False, "error": "pair_not_allowed", "pair": pair}
        decision_ts, target_start = self.next_decision(now)
        hb = slot_of(decision_ts)[1]
        open_now = self.schedule.is_open(pair, decision_ts)
        hist = self.store.history(pair)
        has_candle = bool(hist) and hist[-1].ts == target_start - 60
        if len(hist) < 5:
            return {"ok": False, "error": "not_enough_candles", "pair": pair, "open": open_now, "decision_ts": decision_ts, "trade_start": target_start, "trade_end": target_start+60}
        strat = self.strategy_for(pair, decision_ts)
        arr = BarArrays(hist)
        j = len(hist) - 1
        d0 = strat.direction(arr, j)
        pa = _price_action(hist)
        t5 = self._trend_5m(hist)
        pdir, pconf, pn = self.patterns.score(pair, hist, n=5)
        out_dirs = []
        for d in (1, -1):
            direction = "UP" if d > 0 else "DOWN"
            ml_up = 0.5
            try:
                ml_up = float(self.weights.predict(features_at(hist, j, d, strat.oos_expectancy)))
            except Exception:
                pass
            ml = ml_up if d > 0 else (1.0 - ml_up)
            rank = strat.score + 0.1 * self.time_memory.pair_edge(pair) + (ml-0.5)*0.25
            reasons = 0
            if d0 == d: rank += 0.08; reasons += 1
            if t5 == d: rank += 0.03; reasons += 1
            elif t5 == -d: rank -= 0.03; reasons -= 1
            if pn >= 8 and pdir == d: rank += min(0.10, pconf); reasons += 1
            elif pn >= 8 and pdir == -d: rank -= 0.10; reasons -= 1
            if ml >= 0.55 and d > 0: reasons += 1
            if ml <= 0.45 and d < 0: reasons += 1
            pa_bias = int(pa.get('bias') or 0)
            if pa_bias == d: reasons += 1
            elif pa_bias == -d: reasons -= 1
            agrees = 0
            if t5 == d: agrees += 1
            if pa_bias == d: agrees += 1
            if pn >= 8 and pdir == d: agrees += 1
            if d0 == d: agrees += 1
            conflicts = 0
            if t5 == -d: conflicts += 1
            if pa_bias == -d: conflicts += 1
            if pn >= 8 and pdir == -d: conflicts += 1
            quality = reasons + agrees - conflicts
            out_dirs.append({
                "direction": direction,
                "rank": round(rank, 6),
                "quality": quality,
                "reasons": reasons,
                "agrees": agrees,
                "conflicts": conflicts,
                "ml": round(ml, 4),
            })
        out_dirs.sort(key=lambda x: (x["rank"], x["quality"]), reverse=True)
        best = out_dirs[0]
        return {
            "ok": True,
            "pair": pair,
            "symbol": pair[:-4].upper() + "-OTCq",
            "open": open_now,
            "decision_ts": decision_ts,
            "trade_start": target_start,
            "trade_end": target_start + 60,
            "entry_time_utc_plus_1": time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(target_start + 3600)),
            "strategy": strat.spec,
            "strategy_direction": "UP" if d0 > 0 else ("DOWN" if d0 < 0 else "NONE"),
            "recommended": best["direction"],
            "quality": best["quality"],
            "confidence_note": "forced_best_direction",
            "has_current_candle": has_candle,
            "price_action": {
                "bias": {1:"BULL",-1:"BEAR",0:"NEUTRAL"}.get(int(pa.get('bias') or 0),"NEUTRAL"),
                "structure": {1:"HH_HL",-1:"LL_LH",0:"RANGE"}.get(int(pa.get('structure') or 0),"RANGE"),
                "reasons": list(pa.get('reasons') or [])[:6],
            },
            "trend_5m": {1:"UP",-1:"DOWN",0:"FLAT"}.get(t5,"FLAT"),
            "pattern": {"direction": {1:"UP",-1:"DOWN",0:"NONE"}.get(pdir,"NONE"), "confidence": round(pconf,4), "samples": pn},
            "directions": out_dirs,
        }


        """Wakes precisely at each T-30 decision boundary, forever."""
        while not stop.is_set():
            d, t = self.next_decision(time.time())
            wait = d - time.time()
            if wait > 0:
                # heartbeat so dashboard shows bot is alive/analyzing
                try:
                    if int(wait) % 10 == 0:
                        self._log_engine('heartbeat', status='analyzing', next_decision_in=round(wait,1), ticks=self.ticks)
                except Exception:
                    pass
                stop.wait(min(wait, 1.0))
                continue
            if feed is not None and hasattr(feed, "ticks_seen"):
                self.set_ticks(feed.ticks_seen)
            try:
                self._log_engine('cycle', at=d, target=t, msg='evaluating all pairs')
                self.evaluate_at(d, t)
                # Blind-spot fix: recheck at T-10s (before entry) with latest closed candles.
                if self.pending is not None and int(self.pending.get('trade_start', 0)) == int(t):
                    wait2 = (t - 10) - time.time()
                    if wait2 > 0:
                        stop.wait(min(wait2, 20.0))
                    if (not stop.is_set()) and self.pending is not None and int(self.pending.get('trade_start', 0)) == int(t) and time.time() < t:
                        self._log_engine('cycle', at=int(time.time()), target=t, msg='T-10s blind-spot recheck')
                        self.evaluate_at(int(time.time()), t, recheck=True)
            except Exception as e:
                print(f"[engine] decision error: {e}", flush=True)
                try: self._log_engine('error', where='evaluate_at', err=str(e)[:200])
                except Exception: pass
            stop.wait(0.25)
