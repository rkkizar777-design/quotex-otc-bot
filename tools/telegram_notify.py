"""Telegram real-time notifications for every signal and its real 1m result.

Config lives ONLY in config/telegram.local.json (gitignored, never committed,
never printed, never exposed on the dashboard). If no chat_id is configured yet,
the module auto-discovers the most recent chat that messaged the bot via
getUpdates and saves it locally.

Any network/API failure is swallowed and logged so notifications can NEVER
crash or slow down the nonstop signal engine.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import queue
import threading
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config", "telegram.local.json")
LOG_PATH = os.path.join(ROOT, "logs", "telegram.log")
API = "https://api.telegram.org"

_lock = threading.Lock()
_cfg: dict | None = None
_seen: set[int] = set()
_last_send = 0.0
_q: "queue.Queue[tuple[str, str, dict | None]]" = queue.Queue(maxsize=500)
_worker_started = False


def _log(msg: str) -> None:
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        if os.path.getsize(LOG_PATH) > 500_000:
            with open(LOG_PATH, "rb") as f:
                tail = f.read()[-250_000:]
            with open(LOG_PATH, "wb") as f:
                f.write(tail)
    except OSError:
        pass


def load_cfg() -> dict:
    global _cfg
    if _cfg is not None:
        return _cfg
    try:
        with open(CFG_PATH, encoding="utf-8") as f:
            _cfg = json.load(f)
    except (OSError, ValueError):
        _cfg = {}
    # env overrides (for cloud hosts where config files are not persistent)
    env_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    env_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    env_tz = os.environ.get("TELEGRAM_TZ_OFFSET_HOURS", "").strip()
    if env_token:
        _cfg["bot_token"] = env_token
    if env_chat:
        _cfg["chat_id"] = env_chat
    if env_tz:
        try:
            _cfg["tz_offset_hours"] = float(env_tz)
        except ValueError:
            pass
    if env_token:
        _cfg.setdefault("enabled", True)
    return _cfg


def save_cfg(cfg: dict) -> None:
    global _cfg
    _cfg = cfg
    os.makedirs(os.path.dirname(CFG_PATH), exist_ok=True)
    tmp = CFG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, CFG_PATH)


def _api(method: str, payload: dict | None = None, timeout: float = 10.0) -> dict | None:
    cfg = load_cfg()
    token = str(cfg.get("bot_token", "")).strip()
    if not token or token.startswith("PASTE"):
        return None
    try:
        r = requests.post(f"{API}/bot{token}/{method}", json=payload or {}, timeout=timeout)
        d = r.json()
        if not d.get("ok"):
            _log(f"api {method} not ok: {d.get('description', '')[:120]}")
            return None
        return d
    except Exception as e:
        _log(f"api {method} error: {type(e).__name__}: {str(e)[:120]}")
        return None


def discover_chat() -> str:
    """Find latest real chat that contacted the bot; persist locally."""
    d = _api("getUpdates", {"limit": 100, "timeout": 0}, timeout=12)
    if not d:
        return ""
    best = None
    for u in d.get("result", []):
        m = u.get("message") or u.get("channel_post") or u.get("edited_message") or {}
        ch = m.get("chat") or {}
        cid = ch.get("id")
        if cid is None:
            continue
        # prefer private chats with a real user
        priority = 0 if ch.get("type") == "private" else 1
        cand = (priority, u.get("update_id", 0), str(cid), ch.get("type", ""))
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best:
        cfg = load_cfg()
        cfg["chat_id"] = best[2]
        save_cfg(cfg)
        _log(f"auto-discovered chat type={best[3]} updates={len(d.get('result', []))}")
        return best[2]
    return ""


def send(text: str, silent: bool = False) -> bool:
    """Send one message; never raises, never prints secrets."""
    global _last_send
    with _lock:
        cfg = load_cfg()
        if not cfg.get("enabled", True) or not cfg.get("bot_token"):
            return False
        chat_id = str(cfg.get("chat_id", "")).strip()
        if not chat_id:
            chat_id = discover_chat()
            if not chat_id:
                _log("no chat_id yet — send /start to the bot to enable delivery")
                return False
        ok = False
        for attempt in range(3):
            payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML",
                       "disable_web_page_preview": True}
            if silent:
                payload["disable_notification"] = True
            res = _api("sendMessage", payload, timeout=10)
            if res is not None:
                ok = True
                _last_send = time.time()
                break
            time.sleep(0.6 * (attempt + 1))
        if not ok:
            _log("delivery failed after 3 attempts")
        return ok


def send_photo_png(png_bytes: bytes, caption: str = "") -> bool:
    global _last_send
    with _lock:
        cfg = load_cfg()
        if not cfg.get("enabled", True) or not cfg.get("bot_token"):
            return False
        chat_id = str(cfg.get("chat_id", "")).strip()
        if not chat_id:
            chat_id = discover_chat()
            if not chat_id:
                return False
        token = str(cfg.get("bot_token", "")).strip()
        for attempt in range(3):
            try:
                r = requests.post(
                    f"{API}/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML"},
                    files={"photo": ("result.png", png_bytes, "image/png")},
                    timeout=20,
                )
                d = r.json()
                if d.get("ok"):
                    _last_send = time.time()
                    return True
                _log(f"sendPhoto not ok: {d.get('description','')[:120]}")
            except Exception as e:
                _log(f"sendPhoto error: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(0.6 * (attempt + 1))
        return False


def _symbol(pair: str) -> str:
    """Internal EURUSD_otc -> Quotex chart label EURUSD-OTCq."""
    p = str(pair or "").strip()
    if p.endswith("_otc"):
        return p[:-4] + "-OTCq"
    return p


def _tz_offset() -> dt.timedelta:
    cfg = load_cfg()
    try:
        # default +1 (user local time); configurable in telegram.local.json
        hours = float(cfg.get("tz_offset_hours", 1))
    except (TypeError, ValueError):
        hours = 1.0
    return dt.timedelta(hours=hours)


def _clock(epoch: int | str) -> str:
    try:
        t = dt.datetime.fromtimestamp(int(epoch), tz=dt.timezone.utc) + _tz_offset()
        return t.strftime("%H:%M:%S")
    except (ValueError, TypeError):
        return str(epoch)


def _header(ev: dict) -> list[str]:
    direction = "🔼 CALL " if ev.get("direction") == "UP" else "🔽 PUT "
    return [
        "🧠✨ CandleMind",
        f"💳 {_symbol(ev.get('pair', ''))}",
        "🔥 M1",
        f"⌛️ {_clock(ev.get('trade_start', ''))}",
        direction,
    ]


def format_signal(ev: dict, stats: dict | None = None) -> str:
    """Exact requested order: pair / M1 / entry time / direction."""
    lines = _header(ev)
    lines.append(f"🧠 Strategy: {ev.get('strategy', '')}")
    if stats:
        total = int(stats.get("wins", 0)) + int(stats.get("losses", 0))
        wr = float(stats.get("win_rate", 0)) * 100
        lines.append(f"📊 {stats.get('wins', 0)}W / {stats.get('losses', 0)}L ({total}) · {wr:.1f}%")
    lines.append("⏳ Wait for T-10s confirmation...")
    return "\n".join(lines)


def format_result(ev: dict, stats: dict | None = None) -> str:
    """Result is sent as a separate message after the 1m candle closes."""
    line = "✅ WIN" if ev.get("result") == "WIN" else "❌ LOSS"
    if stats:
        total = int(stats.get("wins", 0)) + int(stats.get("losses", 0))
        wr = float(stats.get("win_rate", 0)) * 100
        line += f"\n📊 {stats.get('wins', 0)}W / {stats.get('losses', 0)}L ({total}) · {wr:.1f}%"
    return line


def _worker() -> None:
    while True:
        item = _q.get()
        try:
            kind, text, ev = item
            if kind == "photo":
                png = None
                err = ""
                try:
                    from tools.chart_image import render_result_chart
                    from core.candles import Candle, CandleStore
                    rows = (ev or {}).get("chart_candles") or []
                    if not rows:
                        try:
                            store = CandleStore(os.path.join(ROOT, "data", "candles"))
                            hist = store.history((ev or {}).get("pair", ""))
                            rows = [c.row() for c in hist[-18:]]
                        except Exception:
                            rows = []
                    candles = []
                    for r in rows:
                        try:
                            if not r or not r.get("ts"):
                                continue
                            candles.append(Candle(
                                str(r["pair"]), int(float(r["ts"])),
                                float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]),
                                int(float(r.get("expiry", 60))),
                            ))
                        except (KeyError, TypeError, ValueError):
                            continue
                    if candles:
                        cfg = load_cfg()
                        tz = float(cfg.get("tz_offset_hours", 1))
                        png = render_result_chart(
                            (ev or {}).get("pair",""), candles, (ev or {}).get("result",""),
                            tz_offset_hours=tz,
                            direction=(ev or {}).get("direction",""),
                            trade_start=int(float((ev or {}).get("trade_start") or 0)),
                        )
                    else:
                        err = "no candles"
                except Exception as e:
                    err = f"{type(e).__name__}"
                    _log(f"chart render error: {type(e).__name__}: {str(e)[:120]}")
                if png:
                    ok = send_photo_png(png, caption=text or "")
                    if not ok:
                        send((text or "") + "\n(chart send failed)")
                else:
                    send((text or "") + f"\n(chart unavailable: {err})")
            else:
                send(text or "")
        except Exception as e:
            _log(f"worker error: {type(e).__name__}: {str(e)[:100]}")
        finally:
            _q.task_done()


def start_worker() -> None:
    global _worker_started
    if not _worker_started:
        _worker_started = True
        threading.Thread(target=_worker, daemon=True, name="telegram-notify").start()


def is_configured() -> bool:
    cfg = load_cfg()
    return bool(cfg.get("bot_token") and cfg.get("chat_id") and cfg.get("enabled", True))


def format_signal_update(ev: dict) -> str:
    pair = (ev.get("pair") or "").replace("_otc", "-OTCq")
    direction = "CALL  \U0001F53C" if ev.get("direction") == "UP" else "PUT  \U0001F53D"
    old = ev.get("rechecked_from") or "previous signal"
    return (f"\U0001F501 <b>T-10s CHECK: SIGNAL CHANGED</b> \u26A0\uFE0F\n"
            f"\u274C Old: {old}\n"
            f"\u2705 New: \U0001F4B3 <b>{pair}</b> | {direction}\n"
            f"\U0001F9E0 {ev.get('strategy','')}\n"
            f"\u23F3 Use this NEW confirmed signal.")


def on_engine_event(ev: dict, stats: dict | None = None) -> None:
    """Hook for PrecisionSignalEngine.on_event; non-blocking, fires immediately."""
    kind = ev.get("type")
    if kind not in ("signal", "result", "signal_update"):
        return
    decision = int(ev.get("decision_ts", 0) or 0)
    key = decision * 10 + (1 if kind == "result" else (2 if kind == "signal_update" else 0))
    with _lock:
        if key in _seen:
            return
        _seen.add(key)
        if len(_seen) > 4000:
            _seen.clear()
    if kind == "signal":
        text = format_signal(ev, stats)
    elif kind == "signal_update":
        text = format_signal_update(ev)
    else:
        text = format_result(ev, stats)
    start_worker()
    item = ("photo" if kind == "result" else "text", text, ev)
    try:
        _q.put_nowait(item)
    except queue.Full:
        _log("notify queue full; dropped oldest")
        try:
            _q.get_nowait(); _q.task_done()
        except queue.Empty:
            pass
        _q.put_nowait(item)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.discover:
        cid = discover_chat()
        print("chat_id configured:", bool(cid))
    if args.test:
        ok = send("✅ <b>OTC signal bot connected</b>\nEvery 30s-early signal and its real 1m WIN/LOSS result will arrive here in real time.")
        print("test message sent:", ok)
    if not args.discover and not args.test:
        print("configured:", bool(cfg.get("bot_token")), "chat_id:", bool(cfg.get("chat_id")))
