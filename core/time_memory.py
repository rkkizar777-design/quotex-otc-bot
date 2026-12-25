"""Time-aware memory + proof ledger for the 1m OTC bot.

Learns and remembers:
  * best / worst hours, weekdays, months (and 4h UTC blocks) with real proof
    (signals, wins, losses, win rate, expectancy, period covered)
  * best strategy FOR EACH (pair, time block) once enough history exists,
    falling back to the pair's overall best strategy until covered
  * live resolved signal results appended continuously

Everything is stored locally in memory/time_memory.json and grows with the
append-only candle archive. No Supabase storage is used for this.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from typing import Dict, List, Sequence

from .candles import Candle, CandleStore
from .strategy import BarArrays, Strategy, _score_rule, all_conditions, optimize_pair, signal_dirs

HOUR_BLOCK = 4  # 4-hour UTC blocks: 0=00-03 UTC ... 5=20-23 UTC
MIN_SLOT_BARS = 70
MIN_PROOF_SIGNALS = 12
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def slot_of(ts: int) -> tuple[int, int, int]:
    """Return (weekday 0..6, hour_block 0..5, month 1..12) in UTC."""
    d = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
    return d.weekday(), d.hour // HOUR_BLOCK, d.month


def slot_label(wd: int, hb: int, mo: int) -> str:
    return f"{WEEKDAYS[wd]} {hb*HOUR_BLOCK:02d}:00-{(hb+1)*HOUR_BLOCK:02d}:00 UTC · {MONTHS[mo-1]}"


class TimeMemory:
    def __init__(self, root: str, payout: float = 85.0):
        self.root = root
        self.path = os.path.join(root, "memory", "time_memory.json")
        self.payout = payout
        self.data: dict = {"live_results": [], "pair_stats": {}, "slot_strategies": {}, "proofs": {},
                           "coverage": {}, "best": {}, "worst": {}, "strategy_changes": [],
                           "updated_at": 0}
        self.on_strategy_change = None
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.data.update(json.load(f))

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.data["updated_at"] = int(__import__("time").time())
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp, self.path)

    def rebuild(self, store: CandleStore, pair_strategies: Dict[str, Strategy],
                optimize: bool = True) -> dict:
        """Rebuild slot strategies and best/worst proofs from all archived candles."""
        p = self.payout / 100.0
        slot_strats: Dict[str, dict] = {}
        proofs: Dict[str, list] = {"hour_block": [], "weekday": [], "month": []}
        coverage: dict = {}
        all_day_bars: Dict[tuple, list] = {}
        all_wd_bars: Dict[int, list] = {}
        all_mo_bars: Dict[int, list] = {}
        pair_slot_bars: Dict[tuple, list] = {}
        # optional top strategies discovered by the full all-combinations search
        top_by_pair: Dict[str, list] = {}
        cfg_path = os.path.join(self.root, "config", "strategies.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as f:
                    cfg = json.load(f)
                for pair, d in (cfg.get("pairs") or {}).items():
                    tops = []
                    for s in (d.get("top") or []):
                        try:
                            tops.append(Strategy.from_dict(s))
                        except (KeyError, TypeError, ValueError):
                            continue
                    top_by_pair[pair] = tops
            except (OSError, ValueError):
                pass
        single_conds = all_conditions()

        for pair, strat in pair_strategies.items():
            bars = store.history(pair)
            if len(bars) < 60:
                continue
            arrs = BarArrays(bars)
            base_dirs = signal_dirs(strat, arrs)
            for i, b in enumerate(bars):
                wd, hb, mo = slot_of(b.ts)
                all_day_bars.setdefault(hb, []).append((base_dirs[i], b))
                all_wd_bars.setdefault(wd, []).append((base_dirs[i], b))
                all_mo_bars.setdefault(mo, []).append((base_dirs[i], b))
                pair_slot_bars.setdefault((pair, wd, hb), []).append(b)

        def summarize(items: list, label: str) -> dict | None:
            n = w = 0
            for d, b in items:
                if d == 0:
                    continue
                n += 1
                if (1 if d > 0 else 0) == (1 if b.close > b.open else 0):
                    w += 1
            if n < MIN_PROOF_SIGNALS:
                return None
            wr = w / n
            return {"label": label, "signals": n, "wins": w, "losses": n - w,
                    "win_rate": round(wr, 4), "expectancy": round(wr * p - (1 - wr), 4)}

        for hb, items in sorted(all_day_bars.items()):
            r = summarize(items, f"{hb*HOUR_BLOCK:02d}:00-{(hb+1)*HOUR_BLOCK:02d} UTC")
            if r:
                proofs["hour_block"].append(r)
        for wd, items in sorted(all_wd_bars.items()):
            r = summarize(items, WEEKDAYS[wd])
            if r:
                proofs["weekday"].append(r)
        for mo, items in sorted(all_mo_bars.items()):
            r = summarize(items, MONTHS[mo - 1])
            if r:
                proofs["month"].append(r)

        # Per-(pair, weekday, 4h block) strategy selection as history permits.
        # Uses fast causal scoring of proven + single-condition rules so slots fill
        # even with a few hundred bars instead of requiring 200+ bars per month slot.
        pair_slot_proofs = []
        if optimize:
            for (pair, wd, hb), slot_bars in sorted(pair_slot_bars.items()):
                n_bars = len(slot_bars)
                if n_bars < MIN_SLOT_BARS:
                    continue
                arrs = BarArrays(slot_bars)
                labels = arrs.labels
                n = len(slot_bars)
                cands = [pair_strategies[pair]] + top_by_pair.get(pair, [])
                for cond in single_conds:
                    cands.append(Strategy(cond, cond))
                seen = set()
                best = None
                best_score = 0.01
                best_stats = None
                mid = max(20, n // 2)
                for cand in cands:
                    if cand.spec in seen:
                        continue
                    seen.add(cand.spec)
                    dirs = signal_dirs(cand, arrs)
                    tr_exp, tr_wr, tr_n = _score_rule(dirs, labels, 2, mid, p)
                    oos_exp, oos_wr, oos_n = _score_rule(dirs, labels, mid, n, p)
                    # Both halves must beat payout breakeven (~54.05% at 85%) + margin
                    be = 1.0 / (1.0 + p)
                    if tr_n < 4 or oos_n < 4 or tr_exp <= 0 or oos_exp <= 0:
                        continue
                    if tr_wr <= be + 0.02 or oos_wr <= be + 0.02:
                        continue
                    complexity = 0.003 * (1 + bool(cand.secondary) + bool(cand.filt))
                    sc = 0.5 * (tr_exp + oos_exp) * (oos_n / (oos_n + 15.0)) - complexity
                    if sc > best_score:
                        best_score = sc
                        best = cand
                        best_stats = (oos_exp, oos_wr, oos_n + tr_n)
                if best is not None:
                    old_entry = (self.data.get("slot_strategies", {}).get(pair, {}) or {}).get(f"{wd}:{hb}")
                    old_spec = (old_entry or {}).get("spec") or pair_strategies[pair].spec
                    if best.spec != old_spec:
                        self.record_strategy_change(
                            pair, old_spec, best.spec, kind="time_slot", slot=f"{wd}:{hb}",
                            why=(f"slot proof: OOS win {best_stats[1]*100:.1f}%, "
                                 f"edge {best_stats[0]:+.3f}, {best_stats[2]} signals, {n_bars} bars"),
                            detail={"oos_win_rate": round(best_stats[1], 4),
                                    "expectancy": round(best_stats[0], 4),
                                    "signals": best_stats[2], "bars": n_bars},
                        )
                    d = best.to_dict()
                    d["oos_win_rate"] = round(best_stats[1], 4)
                    d["oos_expectancy"] = round(best_stats[0], 4)
                    d["oos_signals"] = best_stats[2]
                    d["score"] = round(best_score, 4)
                    month_counts: Dict[int, int] = {}
                    for b in slot_bars:
                        mo_i = slot_of(b.ts)[2]
                        month_counts[mo_i] = month_counts.get(mo_i, 0) + 1
                    dom_mo = max(month_counts, key=month_counts.get)
                    slot_strats.setdefault(pair, {})[f"{wd}:{hb}"] = d
                    pair_slot_proofs.append({"pair": pair, "slot": f"{wd}:{hb}",
                                             "label": slot_label(wd, hb, dom_mo),
                                             "strategy": best.spec,
                                             "signals": best_stats[2],
                                             "win_rate": round(best_stats[1], 4),
                                             "expectancy": round(best_stats[0], 4),
                                             "bars": n_bars})
        self.data["proofs"] = proofs
        self.data["best"] = {k: sorted(v, key=lambda x: x["expectancy"], reverse=True)[:5]
                             for k, v in proofs.items()}
        self.data["worst"] = {k: sorted(v, key=lambda x: x["expectancy"])[:5]
                              for k, v in proofs.items()}
        total_slots = len(pair_strategies) * 7 * 6
        if optimize:
            pair_slot_proofs.sort(key=lambda x: (x["expectancy"], x["signals"]), reverse=True)
            self.data["pair_slot_proofs"] = pair_slot_proofs[:600]
            self.data["slot_strategies"] = slot_strats
            n_slots = sum(len(v) for v in slot_strats.values())
        else:
            # Preserve restored/learned slot strategies on non-optimizing rebuilds
            # (e.g. right after boot restore), only refreshing the coverage count.
            n_slots = sum(len(v) for v in (self.data.get("slot_strategies") or {}).values())
        coverage["pair_time_slots"] = n_slots
        coverage["pair_time_slots_total"] = total_slots
        coverage["coverage_pct"] = round(100.0 * n_slots / max(1, total_slots), 2)
        self.data["coverage"] = coverage
        self.save()
        return self.data

    def record_strategy_change(self, pair: str, old, new, *, kind: str, slot: str = "all",
                               why: str = "", detail: dict | None = None) -> bool:
        """Record when and why a pair's strategy changed (evolution or time slot)."""
        old_spec = str(getattr(old, "spec", old) or "—")
        new_spec = str(getattr(new, "spec", new) or "—")
        if old_spec == new_spec:
            return False
        entry = {"ts": int(time.time()), "pair": pair, "kind": kind, "slot": slot,
                 "old": old_spec, "new": new_spec, "why": why}
        if detail:
            entry.update(detail)
        lst = list(self.data.get("strategy_changes") or [])
        lst.append(entry)
        self.data["strategy_changes"] = lst[-400:]
        if callable(self.on_strategy_change):
            try:
                self.on_strategy_change(dict(entry))
            except Exception:
                pass
        return True

    def strategy_for(self, pair: str, ts: int, defaults: Dict[str, Strategy]) -> Strategy:
        wd, hb, mo = slot_of(ts)
        entry = self.data.get("slot_strategies", {}).get(pair, {}).get(f"{wd}:{hb}")
        if entry:
            return Strategy.from_dict(entry)
        return defaults[pair]

    def record_live(self, row: dict) -> None:
        """Append one real resolved signal result with its time signature."""
        if row.get("result") not in ("WIN", "LOSS"):
            return
        ts = int(row.get("trade_start") or 0)
        wd, hb, mo = slot_of(ts)
        entry = {"ts": ts, "pair": row.get("pair"), "direction": row.get("direction"),
                 "strategy": row.get("strategy"), "result": row["result"],
                 "weekday": WEEKDAYS[wd], "hour_block": f"{hb*HOUR_BLOCK:02d}:00",
                 "month": MONTHS[mo - 1], "open": row.get("open"), "close": row.get("close")}
        self.data.setdefault("live_results", []).append(entry)
        self.data["live_results"] = self.data["live_results"][-2000:]
        ps = self.data.setdefault("pair_stats", {}).setdefault(row.get("pair", ""),
                                                               {"wins": 0, "losses": 0})
        ps["wins" if row["result"] == "WIN" else "losses"] += 1
        self.save()

    def pair_edge(self, pair: str) -> float:
        """Bounded live performance edge for ranking candidate pairs (0 until proven)."""
        ps = self.data.get("pair_stats", {}).get(pair)
        if not ps:
            return 0.0
        n = ps["wins"] + ps["losses"]
        if n < 5:
            return 0.0
        wr = ps["wins"] / n
        p = self.payout / 100.0
        return max(-0.15, min(0.15, (wr * p - (1 - wr)) * (n / (n + 10.0))))

    def summary(self) -> dict:
        lr = self.data.get("live_results", [])
        p = self.payout / 100.0
        buckets: Dict[str, dict] = {}
        for r in lr:
            for key in ("weekday", "hour_block", "month"):
                b = buckets.setdefault(f"{key}:{r.get(key)}", {"label": f"{key}={r.get(key)}",
                                                               "signals": 0, "wins": 0})
                b["signals"] += 1
                b["wins"] += int(r["result"] == "WIN")
        for b in buckets.values():
            b["losses"] = b["signals"] - b["wins"]
            b["win_rate"] = round(b["wins"] / b["signals"], 4)
            b["expectancy"] = round(b["win_rate"] * p - (1 - b["win_rate"]), 4)
        live = sorted(buckets.values(), key=lambda x: x["expectancy"], reverse=True)
        return {
            "proofs": self.data.get("proofs", {}),
            "best": self.data.get("best", {}),
            "worst": self.data.get("worst", {}),
            "live_best": live[:5],
            "live_worst": list(reversed(live))[:5],
            "coverage": self.data.get("coverage", {}),
            "live_results_count": len(lr),
            "pair_slot_proofs": self.data.get("pair_slot_proofs", [])[:60],
        }
