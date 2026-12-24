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
    "digest. Import this file into a new CandleMind bot to preserve everything learned."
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


def build_bundle(root: str = ROOT, candles_per_pair: int = 2000) -> dict:
    """Create one portable, secret-free JSON bundle of all learned state."""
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
        "weights": weights,
        "time_memory": tm,
        "patterns": patterns,
        "strategies": strategies,
        "signal_history": signals,
        "candles_gz_b64": packed,
    })
    bundle["summary"] = _digest(bundle)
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
