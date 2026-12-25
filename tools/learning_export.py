"""Portable CandleMind learning backup (export / restore / merge).

One self-contained JSON file contains EVERYTHING the bot has learned:
  * adaptive online weights + calibration
  * time/day memory, proofs, best/worst hours/days/months, per-slot strategies
  * loss lessons (exact setups + classified causes) and live results
  * candle-pattern fingerprints and outcomes
  * per-pair strategies (best + top alternatives) with walk-forward stats
  * full resolved signal history
  * compact gzipped closed-candle archive

NO secrets, tokens, API keys, or local config are ever included.
Use the same file to seed a brand-new bot or to train an external AI model.
"""
from __future__ import annotations

import base64
import csv
import datetime as dt
import gzip
import json
import os
import re
from typing import Dict

from core.candles import FIELDS, Candle, CandleStore, safe_name

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_VERSION = "candlemind-learning-v1"
SIGNAL_FIELDS = ("decision_ts", "trade_start", "trade_end", "pair", "direction",
                 "strategy", "score", "oos_win_rate", "open", "close", "result")
READ_ME = (
    "CandleMind portable learning backup. weights=online adaptive brain; "
    "time_memory=best/worst times, per-pair-per-time strategies, loss lessons, "
    "live_timing_memory (active pair/direction/time cooldowns); "
    "patterns=4-5 candle fingerprint outcomes; strategies=per-pair walk-forward "
    "strategies; signal_history=all real WIN/LOSS signals; candles_gz_b64=gzip+base64 "
    "JSON of {pair: [[close_ts, open, high, low, close], ...]}; summary=human/AI-readable "
    "digest; human_report=plain-language explanation of what was learned. "
    "Import this file into a new CandleMind bot to preserve everything learned."
)


SECRET_KEY_PARTS = ("token", "secret", "password", "authorization",
                    "apikey", "api_key", "private_key", "chat_id", "rnd_")
SECRET_VALUE_RE = re.compile(
    r"(rnd_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{16,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"\b[0-9]{8,12}:[A-Za-z0-9_-]{30,})"
)


def _sanitize(obj):
    """Defense-in-depth scrub: never allow secrets into a portable backup."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(p in kl for p in SECRET_KEY_PARTS):
                continue
            out[k] = _sanitize(v)
        return out
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    if isinstance(obj, str):
        return "" if SECRET_VALUE_RE.search(obj) else obj
    return obj


def _load_json(path: str, default=None):
    if not os.path.exists(path):
        return default if default is not None else {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default if default is not None else {}


def _atomic_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, path)


def _read_signals(root: str) -> list[dict]:
    p = os.path.join(root, "logs", "live_signals.csv")
    if not os.path.exists(p):
        return []
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return [dict(r) for r in csv.DictReader(f)]
    except (OSError, csv.Error):
        return []


def _digest(bundle: dict) -> dict:
    tm = bundle.get("time_memory") or {}
    pats = bundle.get("patterns") or {}
    strats = (bundle.get("strategies") or {}).get("pairs") or {}
    sigs = bundle.get("signal_history") or []
    resolved = [r for r in sigs if r.get("result") in ("WIN", "LOSS")]
    wins = sum(1 for r in resolved if r["result"] == "WIN")
    w = bundle.get("weights") or {}
    pair_digest = []
    for pair, d in sorted(strats.items()):
        best = d.get("best") or {}
        pair_digest.append({
            "pair": pair,
            "best_strategy": best.get("spec", ""),
            "oos_win_rate": best.get("oos_win_rate", 0),
            "oos_signals": best.get("oos_signals", 0),
            "score": best.get("score", 0),
            "time_slots_learned": sorted((tm.get("slot_strategies") or {}).get(pair, {}).keys()),
            "patterns_known": sum(1 for _ in (pats.get(pair) or {})),
        })
    lessons = tm.get("loss_lessons") or {}
    causes: Dict[str, int] = {}
    for rec in lessons.values():
        if isinstance(rec, dict):
            for k, v in (rec.get("causes") or {}).items():
                causes[k] = causes.get(k, 0) + int(v)
    top_patterns = []
    for pair, mp in sorted(pats.items()):
        for fp, st in sorted(mp.items(), key=lambda kv: -int(kv[1].get("n", 0)))[:3]:
            if int(st.get("n", 0)) >= 8:
                top_patterns.append({"pair": pair, "fingerprint": fp, **st})
    return {
        "signals": len(resolved),
        "wins": wins,
        "losses": len(resolved) - wins,
        "win_rate": round(wins / len(resolved), 4) if resolved else 0.0,
        "learning_updates": int(w.get("updates", 0)),
        "pairs_learned": len(bundle.get("weights", {}).get("pairs_seen", [])),
        "time_slots_learned": sum(len(v) for v in (tm.get("slot_strategies") or {}).values()),
        "strategy_changes": len(tm.get("strategy_changes") or []),
        "pattern_fingerprints": sum(len(v) for v in pats.values()),
        "lesson_setups": len(lessons),
        "timing_blocks": sum(1 for v in (tm.get("live_timing_memory") or {}).values()
                             if isinstance(v, dict) and int(v.get("blocked_until", 0)) > 0),
        "timing_lessons": (tm.get("timing_lessons") or [])[-20:],
        "top_loss_causes": sorted(causes.items(), key=lambda kv: -kv[1])[:10],
        "best_times": {k: v[:5] for k, v in (tm.get("best") or {}).items()},
        "worst_times": {k: v[:5] for k, v in (tm.get("worst") or {}).items()},
        "pairs": pair_digest,
        "top_patterns": sorted(top_patterns, key=lambda x: -int(x.get("n", 0)))[:60],
    }


def _collect_source_code(root: str) -> dict:
    include = []
    for base in ("core", "feeds", "tools", "dashboard", "hosting/src", "hosting/public", ".github/workflows"):
        p = os.path.join(root, base)
        if not os.path.isdir(p):
            continue
        for dp, _, fns in os.walk(p):
            for fn in sorted(fns):
                rel = os.path.relpath(os.path.join(dp, fn), root).replace("\\", "/")
                if rel.endswith((".py", ".html", ".js", ".toml", ".yml", ".yaml", ".json", ".md", ".txt", ".bat")):
                    include.append(rel)
    for rel in ("README.md", "requirements.txt", "Procfile", "start.bat", "config/strategies.json",
                "config/schedule_utc_plus_1.json", "config/pairs.json", "config/discovered_pairs.json"):
        if os.path.exists(os.path.join(root, rel)):
            include.append(rel)
    out = {}
    for rel in sorted(set(include)):
        low = rel.lower()
        if any(x in low for x in ("telegram.local", "supabase.local", "github.local", ".local.json", "__pycache__")):
            continue
        try:
            with open(os.path.join(root, rel), encoding="utf-8", errors="ignore") as f:
                txt = f.read()
        except Exception:
            continue
        if SECRET_VALUE_RE.search(txt):
            txt = SECRET_VALUE_RE.sub("[REDACTED_SECRET]", txt)
        out[rel] = txt
    return out


def build_bundle(root: str = ROOT, candles_per_pair: int = 2000) -> dict:
    """Create one portable, secret-free JSON bundle of all learned state + code/spec."""
    weights = _load_json(os.path.join(root, "weights", "live_weights.json"))
    tm = _load_json(os.path.join(root, "memory", "time_memory.json"))
    patterns = _load_json(os.path.join(root, "memory", "patterns.json"))
    strategies = _load_json(os.path.join(root, "config", "strategies.json"))
    signals = _read_signals(root)

    store = CandleStore(os.path.join(root, "data", "candles"))
    snap = {}
    for pair in store.pairs():
        rows = [[int(c.ts), c.open, c.high, c.low, c.close]
                for c in store.history(pair)[-candles_per_pair:]]
        if rows:
            snap[pair] = rows
    packed = base64.b64encode(
        gzip.compress(json.dumps(snap, separators=(",", ":")).encode("utf-8"), compresslevel=6)
    ).decode("ascii")

    bundle = _sanitize({
        "format": BUNDLE_VERSION,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "readme": READ_ME,
        "bot_blueprint": {
            "name": "CandleMind",
            "goal": "OTC 1-minute currency signal bot (no auto-trading), adaptive learning from real results.",
            "data_source": {
                "primary": "XCharts (live OTC feed) for currency OTC pairs",
                "code": "feeds/xcharts_live.py and tools/check-xcharts.py",
                "how_it_works": [
                    "Discovers/uses OTC currency symbols (e.g. EURUSD-OTCq mapped to internal pair names like EURUSD_otc).",
                    "Receives live ticks/candles over websocket/HTTP as implemented in source_code.",
                    "Builds 1m candles from live ticks; emits only CLOSED candles for learning/decision safety.",
                    "Normalizes timestamps and validates OHLC before storing.",
                ],
                "notes": "This backup includes source code showing the exact XCharts integration. Keep secrets/config local; do not hardcode tokens.",
            },
            "market_rules": {
                "pairs": "Currency OTC pairs only (Quotex-style *-OTCq / *_otc), no crypto/gold/silver/indices.",
                "timeframe": "1m candles",
                "decision_time": "T-30 seconds before target candle start",
                "trade_window": "[T, T+60) UTC",
                "result_rule": "CALL/UP wins if close > open, PUT/DOWN wins if close < open",
                "max_gap_seconds": 240,
                "one_pending_signal": True,
                "no_lookahead": True,
                "schedule": "UTC+1 pair schedule in config/schedule_utc_plus_1.json; closed pairs never signal."
            },
            "main_algorithm": [
                "1) Ingest live XCharts ticks and build closed 1m candles.",
                "2) Save candles append-only and update rolling in-memory history.",
                "3) On each closed candle: update adaptive ML weights/features (real outcome learning).",
                "4) At T-30: evaluate all open scheduled pairs using only candles completed by T-60.",
                "5) For each candidate compute direction + reasons: strategy OOS edge, OOS signals, score, 5m trend, 5-candle pattern memory, pair/time learned edge, ML probability, candle quality/regime, loss-memory penalties.",
                "6) Reject weak/noisy setups (doji/chaos/dead/spike, weak proof, bad disagreement).",
                "7) Pick best combined score; emit signal (max 1 per 4 min, no pending overlap).",
                "8) At T+60 close: resolve WIN/LOSS from real OHLC, record lesson/cause, update memory/weights/stats, send Telegram result + chart photo.",
                "9) Background loops continuously retrain/replay, evolve strategies, rebuild time memory, and publish backups."
            ],
            "learning_system": [
                "Adaptive weights update on every closed candle (online learning).",
                "Loss/timing memory stores result, cause, pair, direction, time block, strategy.",
                "Pattern memory stores 5-candle fingerprint outcomes.",
                "Time memory rebuilds per-pair/time-slot strategies and best/worst time proofs.",
                "Background evolution optimizes strategies from history (walk-forward style).",
                "Portable backup/restore merges learning state safely (no secrets).",
            ],
            "runtime": {
                "backend": "Python (tools/run_live.py + core/live_engine.py) on Render web service",
                "dashboard": "Cloudflare Worker/static dashboard + /api/state/export/import",
                "state_backup": "GitHub state files + downloadable JSON export",
                "telegram": "Signal and result messages + real OHLC chart photo"
            },
            "important_files": {
                "core/live_engine.py": "Main decision engine, timing, scoring, result resolution, learning.",
                "core/strategy.py": "Strategy definitions, indicators, optimization/scoring.",
                "core/time_memory.py": "Time/day/month/pair-slot memory and proofs.",
                "core/learner.py": "Adaptive ML weights/features/training.",
                "core/pattern_memory.py": "5-candle pattern memory.",
                "feeds/xcharts_live.py": "XCharts live feed integration.",
                "tools/run_live.py": "Runtime startup, loops, publishing, restore.",
                "tools/telegram_notify.py": "Telegram signal/result formatting and chart sending.",
                "tools/chart_image.py": "Real OHLC result chart image.",
                "tools/learning_export.py": "Backup/export/import brain bundle.",
            },
            "important_env_vars": ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_TZ_OFFSET_HOURS", "GITHUB_TOKEN", "PYTHON_VERSION"],
        },
        "rebuild_instructions_for_ai": [
            "Read this JSON fully. Use bot_blueprint + source_code + learned_state to recreate the bot.",
            "Restore learned_state files first (weights, time_memory, patterns, strategies, signal_history, candles).",
            "Keep timing/causality rules exact; do not add lookahead.",
            "Keep OTC-only currency pairs and schedule enforcement.",
            "Use source_code as reference implementation; preserve secrets outside repo/env only.",
            "After rebuild, run tests and verify /api/state, Telegram signal/result, and /api/export.",
        ],
        "weights": weights,
        "time_memory": tm,
        "patterns": patterns,
        "pair_profiles": _load_json(os.path.join(root, 'memory', 'pair_profiles.json'), {}),
        "strategies": strategies,
        "signal_history": signals,
        "candles_gz_b64": packed,
        "source_code": _collect_source_code(root),
    })
    bundle["summary"] = _digest(bundle)
    s = bundle["summary"]
    tm = bundle.get("time_memory") or {}
    pair_lines = []
    for p in (s.get("pairs") or [])[:40]:
        slots = len(p.get("time_slots_learned") or [])
        pair_lines.append(f"- {p.get('pair')}: best strategy={p.get('best_strategy')} | OOS winrate={p.get('oos_win_rate')} | OOS signals={p.get('oos_signals')} | time slots learned={slots} | patterns={p.get('patterns_known')}")
    cause_lines = [f"- {k}: {v}" for k,v in (s.get('top_loss_causes') or [])[:10]]
    best_times = []
    for k,v in (s.get('best_times') or {}).items():
        for item in (v or [])[:3]:
            best_times.append(f"- {k}: {item.get('label')} winrate={item.get('win_rate')} expectancy={item.get('expectancy')} signals={item.get('signals')}")
    worst_times = []
    for k,v in (s.get('worst_times') or {}).items():
        for item in (v or [])[:3]:
            worst_times.append(f"- {k}: {item.get('label')} winrate={item.get('win_rate')} expectancy={item.get('expectancy')} signals={item.get('signals')}")
    bundle["human_report"] = {
        "what_this_file_is": "This is CandleMind's learned brain backup. It contains real learning, not only win/loss totals.",
        "learned_summary": {
            "total_real_signals": s.get("signals"),
            "wins": s.get("wins"),
            "losses": s.get("losses"),
            "win_rate": s.get("win_rate"),
            "learning_updates": s.get("learning_updates"),
            "pairs_learned": s.get("pairs_learned"),
            "time_slots_learned": s.get("time_slots_learned"),
            "pattern_fingerprints": s.get("pattern_fingerprints"),
            "lesson_setups_learned": s.get("lesson_setups"),
        },
        "what_bot_learned": [
            "Best strategy per pair (walk-forward tested).",
            "Which pair/time windows were better or worse.",
            "Loss causes (why losses happened) and which setups lost.",
            "5-candle pattern memory (which patterns often went UP/DOWN).",
            "Adaptive model weights updated from real candle outcomes.",
            "Per-pair/time learned strategy slots.",
        ],
        "top_loss_causes": s.get("top_loss_causes", []),
        "best_times": s.get("best_times", {}),
        "worst_times": s.get("worst_times", {}),
        "pair_lessons": s.get("pairs", [])[:80],
        "plain_text": "\n".join([
            "CANDLEMIND LEARNED BACKUP (HUMAN READABLE)",
            f"Signals: {s.get('signals')} | Wins: {s.get('wins')} | Losses: {s.get('losses')} | Win rate: {s.get('win_rate')}",
            f"Learning updates: {s.get('learning_updates')} | Pairs learned: {s.get('pairs_learned')} | Time slots learned: {s.get('time_slots_learned')}",
            f"Pattern fingerprints: {s.get('pattern_fingerprints')} | Loss lesson setups: {s.get('lesson_setups')}",
            "",
            "TOP LOSS CAUSES:",
            *(cause_lines or ["- none yet"]),
            "",
            "BEST TIMES:",
            *(best_times or ["- not enough data"]),
            "",
            "WORST TIMES:",
            *(worst_times or ["- not enough data"]),
            "",
            "PAIR STRATEGIES / LEARNED SLOTS:",
            *(pair_lines or ["- no pair data"]),
        ]),
    }
    return bundle


def save_bundle(root: str = ROOT, path: str | None = None) -> str:
    bundle = build_bundle(root)
    if path is None:
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        path = os.path.join(root, "state", f"candlemind-learning-{day}.json")
    _atomic_json(path, bundle)
    return path


def restore_bundle(root: str = ROOT, bundle: dict | None = None,
                   path: str | None = None) -> dict:
    """Merge a backup into this bot. Never deletes newer local knowledge."""
    if bundle is None:
        if not path or not os.path.exists(path):
            raise ValueError("backup file not found")
        with open(path, encoding="utf-8") as f:
            bundle = json.load(f)
    if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_VERSION:
        raise ValueError("not a CandleMind learning backup")
    applied = {"weights": 0, "time_slots": 0, "patterns": 0, "strategies": 0,
               "signals": 0, "candles": 0}

    # 1) adaptive weights: keep the one with more training
    imp_w = bundle.get("weights") or {}
    loc_w = _load_json(os.path.join(root, "weights", "live_weights.json"), {})
    if int(imp_w.get("updates", 0)) > int(loc_w.get("updates", 0)):
        _atomic_json(os.path.join(root, "weights", "live_weights.json"), imp_w)
        applied["weights"] = int(imp_w.get("updates", 0))

    # 2) time memory: merge by key, keeping max evidence (idempotent)
    imp_tm = bundle.get("time_memory") or {}
    loc_tm = _load_json(os.path.join(root, "memory", "time_memory.json"), {})
    merged = dict(loc_tm)
    slots = dict(loc_tm.get("slot_strategies") or {})
    for pair, sl in (imp_tm.get("slot_strategies") or {}).items():
        cur = dict(slots.get(pair) or {})
        for k, v in sl.items():
            old = cur.get(k)
            if old is None or float((v or {}).get("score", -999)) > float((old or {}).get("score", -999)):
                cur[k] = v
                applied["time_slots"] += 1
        slots[pair] = cur
    merged["slot_strategies"] = slots
    ps = dict(loc_tm.get("pair_stats") or {})
    for pair, st in (imp_tm.get("pair_stats") or {}).items():
        cur = dict(ps.get(pair) or {"wins": 0, "losses": 0})
        cur["wins"] = max(int(cur.get("wins", 0)), int(st.get("wins", 0)))
        cur["losses"] = max(int(cur.get("losses", 0)), int(st.get("losses", 0)))
        ps[pair] = cur
    merged["pair_stats"] = ps
    lessons = dict(loc_tm.get("loss_lessons") or {})
    for key, rec in (imp_tm.get("loss_lessons") or {}).items():
        if not isinstance(rec, dict):
            continue
        cur = dict(lessons.get(key) or {"losses": 0, "wins": 0, "last": 0, "causes": {}, "last_cause": ""})
        cur["losses"] = max(int(cur.get("losses", 0)), int(rec.get("losses", 0)))
        cur["wins"] = max(int(cur.get("wins", 0)), int(rec.get("wins", 0)))
        cur["last"] = max(int(cur.get("last", 0)), int(rec.get("last", 0)))
        if rec.get("last_cause"):
            cur["last_cause"] = rec["last_cause"]
        cs = dict(cur.get("causes") or {})
        for k, v in (rec.get("causes") or {}).items():
            cs[k] = max(int(cs.get(k, 0)), int(v))
        cur["causes"] = cs
        lessons[key] = cur
    merged["loss_lessons"] = lessons
    # timing/loss cooldown memory: keep strongest evidence and latest block window
    tlm = dict(loc_tm.get("live_timing_memory") or {})
    for key, rec in (imp_tm.get("live_timing_memory") or {}).items():
        if not isinstance(rec, dict):
            continue
        cur = dict(tlm.get(key) or {"wins": 0, "losses": 0, "streak": 0,
                                   "last_loss": 0, "last_win": 0, "blocked_until": 0})
        for f in ("wins", "losses", "streak", "last_loss", "last_win", "blocked_until"):
            cur[f] = max(int(cur.get(f, 0)), int(rec.get(f, 0)))
        tlm[key] = cur
    merged["live_timing_memory"] = tlm
    seen_tl = {(r.get("ts"), r.get("pair"), r.get("direction"), r.get("result"))
               for r in (loc_tm.get("timing_lessons") or []) if isinstance(r, dict)}
    tl = list(loc_tm.get("timing_lessons") or [])
    for r in (imp_tm.get("timing_lessons") or []):
        if not isinstance(r, dict):
            continue
        k = (r.get("ts"), r.get("pair"), r.get("direction"), r.get("result"))
        if k not in seen_tl:
            tl.append(r)
            seen_tl.add(k)
    merged["timing_lessons"] = sorted(tl, key=lambda x: int(x.get("ts", 0)))[-60:]
    seen_lr = {(str(r.get("ts")), r.get("pair"), r.get("direction"), r.get("strategy"))
               for r in (loc_tm.get("live_results") or []) if isinstance(r, dict)}
    lr = list(loc_tm.get("live_results") or [])
    for r in (imp_tm.get("live_results") or []):
        if not isinstance(r, dict):
            continue
        k = (str(r.get("ts")), r.get("pair"), r.get("direction"), r.get("strategy"))
        if k not in seen_lr:
            lr.append(r)
            seen_lr.add(k)
    merged["live_results"] = lr[-5000:]
    seen_sc = {(int(r.get("ts", 0)), r.get("pair"), r.get("kind"), r.get("slot"), r.get("new"))
               for r in (loc_tm.get("strategy_changes") or []) if isinstance(r, dict)}
    sc = list(loc_tm.get("strategy_changes") or [])
    for r in (imp_tm.get("strategy_changes") or []):
        if not isinstance(r, dict):
            continue
        k = (int(r.get("ts", 0)), r.get("pair"), r.get("kind"), r.get("slot"), r.get("new"))
        if k not in seen_sc:
            sc.append(r)
            seen_sc.add(k)
    merged["strategy_changes"] = sorted(sc, key=lambda x: int(x.get("ts", 0)))[-400:]
    for key in ("proofs", "best", "worst", "coverage", "pair_slot_proofs"):
        if not merged.get(key) and imp_tm.get(key):
            merged[key] = imp_tm[key]
    _atomic_json(os.path.join(root, "memory", "time_memory.json"), merged)

    # 3) pattern fingerprints: max counts per pair/fingerprint
    imp_p = bundle.get("patterns") or {}
    loc_p = _load_json(os.path.join(root, "memory", "patterns.json"), {})
    for pair, mp in imp_p.items():
        if not isinstance(mp, dict):
            continue
        cur = dict(loc_p.get(pair) or {})
        for fp, st in mp.items():
            old = cur.get(fp)
            if not isinstance(st, dict):
                continue
            if old is None:
                cur[fp] = st
                applied["patterns"] += 1
            else:
                cur[fp] = {"n": max(int(old.get("n", 0)), int(st.get("n", 0))),
                           "up": max(int(old.get("up", 0)), int(st.get("up", 0))),
                           "down": max(int(old.get("down", 0)), int(st.get("down", 0)))}
        loc_p[pair] = cur
    _atomic_json(os.path.join(root, "memory", "patterns.json"), loc_p)

    # 4) per-pair strategies: prefer better walk-forward score
    imp_s = (bundle.get("strategies") or {}).get("pairs") or {}
    loc_s = _load_json(os.path.join(root, "config", "strategies.json"), {})
    loc_pairs = dict(loc_s.get("pairs") or {})
    for pair, d in imp_s.items():
        old = loc_pairs.get(pair)
        new_score = float(((d or {}).get("best") or {}).get("score", -999))
        old_score = float((((old or {}).get("best") or {}).get("score", -999)))
        if old is None or new_score > old_score:
            loc_pairs[pair] = d
            applied["strategies"] += 1
    if loc_pairs:
        loc_s["pairs"] = loc_pairs
        loc_s.setdefault("market", "quotex-otc")
        loc_s.setdefault("interval", "1m")
        loc_s.setdefault("payout", 85)
        loc_s.setdefault("expiry_seconds", 60)
        loc_s.setdefault("signal_offset_seconds", -30)
        loc_s.setdefault("max_signals_per_4min", 1)
        _atomic_json(os.path.join(root, "config", "strategies.json"), loc_s)

    # 5) full signal history: union by (decision_ts, pair)
    imp_rows = bundle.get("signal_history") or []
    loc_rows = _read_signals(root)
    merged_rows = {}
    for r in loc_rows:
        merged_rows[(str(r.get("decision_ts")), r.get("pair"))] = r
    for r in imp_rows:
        if not isinstance(r, dict):
            continue
        k = (str(r.get("decision_ts")), r.get("pair"))
        old = merged_rows.get(k)
        if old is None or (old.get("result") not in ("WIN", "LOSS") and r.get("result") in ("WIN", "LOSS")):
            merged_rows[k] = r
            applied["signals"] += 1
    sig_path = os.path.join(root, "logs", "live_signals.csv")
    os.makedirs(os.path.dirname(sig_path), exist_ok=True)
    tmp = sig_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SIGNAL_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(merged_rows.values(), key=lambda x: str(x.get("decision_ts"))):
            w.writerow(r)
    os.replace(tmp, sig_path)

    # 6) compact candle archive: append only missing timestamps
    packed = bundle.get("candles_gz_b64")
    if packed:
        try:
            snap = json.loads(gzip.decompress(base64.b64decode(packed)).decode("utf-8"))
            root_c = os.path.join(root, "data", "candles")
            by_day: Dict[tuple[str, str], Dict[int, list]] = {}
            for pair, rows in snap.items():
                if not pair or not isinstance(rows, list):
                    continue
                for row in rows[-2000:]:
                    try:
                        ts, o, h, l, c = int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
                        if min(o, h, l, c) <= 0 or h < max(o, c) or l > min(o, c) or l > h:
                            continue
                        day = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
                        by_day.setdefault((pair, day), {})[ts] = [pair, ts, o, h, l, c, 60]
                    except (ValueError, TypeError, IndexError):
                        continue
            for (pair, day), rows in by_day.items():
                d = os.path.join(root_c, safe_name(pair))
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, f"{day}.csv")
                have = set()
                if os.path.exists(p):
                    with open(p, newline="", encoding="utf-8") as f:
                        for r in csv.DictReader(f):
                            try:
                                have.add(int(float(r["ts"])))
                            except (KeyError, ValueError, TypeError):
                                pass
                missing = [rows[ts] for ts in sorted(rows) if ts not in have]
                if not missing:
                    continue
                with open(p, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if not have:
                        w.writerow(FIELDS)
                    for row in missing:
                        w.writerow(row)
                applied["candles"] += len(missing)
        except Exception:
            pass
    return applied
