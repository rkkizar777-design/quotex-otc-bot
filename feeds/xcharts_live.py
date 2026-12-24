"""Live XCharts feed: tick-by-tick forming-candle updates + closed candle delivery.

Two transport modes:
  * REST-live (default, zero login): reads the public chart quote endpoint continuously
    for all discovered currency pairs. The server publishes each price change inside the
    forming 1m candle (~1-2s cadence); every distinct change is recorded as a live tick,
    and a candle is delivered to the engine ONLY when the next candle period starts
    (never emits an unfinished candle -> no lookahead).
  * WebSocket (optional): if config/xcharts.local.json provides ws_url, reads raw ticks
    over a persistent WebSocket instead.

XCharts API timestamps are candle START seconds; Candle.ts is candle CLOSE seconds,
so close_ts = start + interval_seconds everywhere.
"""
from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List

import requests
from websockets.sync.client import connect

from core.candles import Candle
from core.pairing import is_currency_pair, normalize_pair
from .base import CandleFeed

REST_URL = "https://xcharts.live/api/market/quotex/"
REST_HEADERS = {
    "Referer": "https://xcharts.live/chart/",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}
DEFAULT_FIELD_MAP = {
    "pair": "pair", "ts": "time", "price": "price",
    "open": "open", "high": "high", "low": "low", "close": "close",
}


def _dig(obj, path: str):
    if not path:
        return obj
    cur = obj
    for key in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(key)
        elif isinstance(cur, list) and key.isdigit():
            i = int(key)
            cur = cur[i] if i < len(cur) else None
        else:
            return None
        if cur is None:
            return None
    return cur


def to_xcharts_symbol(pair: str) -> str:
    """EURUSD_otc -> EURUSD-OTCq (the live Quotex OTC symbol on xcharts.live)."""
    core = normalize_pair(pair)
    return f"{core[:6]}-OTCq" if len(core) == 10 and core.endswith("_otc") else ""


class XChartsLiveFeed(CandleFeed):
    def __init__(self, config_path: str = "config/xcharts.local.json",
                 on_pair: Callable[[str], None] | None = None,
                 pairs: List[str] | None = None,
                 tick_log: str | None = None):
        self.config_path = config_path
        self.on_pair = on_pair
        self.tick_log = tick_log
        self.cfg: dict = {}
        if os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as f:
                self.cfg = json.load(f)
        self.mode = "websocket" if self.cfg.get("ws_url") else "rest_live"
        self.expiry = int(self.cfg.get("expiry_seconds") or 60)
        self.interval = str(self.cfg.get("interval") or "1m")
        # low-bandwidth defaults for free/cloud backends (egress-safe)
        self.poll_every = float(self.cfg.get("poll_every", 2.5))
        self.close_grace = float(self.cfg.get("close_grace", 2))
        self.workers = int(self.cfg.get("workers", 8))
        self.history_limit = int(self.cfg.get("history_limit", 120))
        self.poll_limit = int(self.cfg.get("poll_limit", 2))
        self.tick_log_enabled = bool(self.cfg.get("log_ticks", True))

        self.headers = dict(REST_HEADERS)
        headers_extra = dict(self.cfg.get("headers") or {})
        cookie = self.cfg.get("cookie")
        if not cookie and self.cfg.get("cookie_file"):
            with open(os.path.join(os.path.dirname(config_path), self.cfg["cookie_file"]),
                      encoding="utf-8") as f:
                cookie = f.read().strip()
        if cookie:
            headers_extra["Cookie"] = cookie
        self.headers.update(headers_extra)

        self.field_map = {**DEFAULT_FIELD_MAP, **(self.cfg.get("field_map") or {})}
        self.ts_divisor = float(self.cfg.get("ts_divisor") or 1)
        self.wrapper = self.cfg.get("message_wrapper") or ""

        start_pairs = list(pairs or self.cfg.get("pairs") or [])
        if not start_pairs:
            disc = os.path.join(os.path.dirname(config_path), "discovered_pairs.json")
            if os.path.exists(disc):
                with open(disc, encoding="utf-8") as f:
                    start_pairs = json.load(f)
        self._pairs: List[str] = list(dict.fromkeys(
            p for p in (normalize_pair(s) for s in start_pairs) if is_currency_pair(p)
        ))
        self._max_start: dict[str, int] = {}
        self._emitted: dict[str, set[int]] = {}
        self._forming_sig: dict[str, tuple] = {}
        self.ticks_seen = 0
        self.candles_emitted = 0
        self.errors = 0
        self._running = True
        self._session = requests.Session()
        self._session.headers.update(self.headers)
        if self.tick_log and self.tick_log_enabled:
            os.makedirs(os.path.dirname(self.tick_log) or ".", exist_ok=True)
            if not os.path.exists(self.tick_log):
                with open(self.tick_log, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(["ts", "pair", "price", "open", "high", "low", "close"])

    def list_pairs(self) -> List[str]:
        return list(self._pairs)

    def _add_pair(self, name: str) -> None:
        p = normalize_pair(name)
        if p and is_currency_pair(p) and p not in self._pairs:
            self._pairs.append(p)
            if self.on_pair:
                self.on_pair(p)

    def _log_tick(self, ts: int, pair: str, price: float, o: float, h: float, l: float, c: float) -> None:
        self.ticks_seen += 1
        if self.tick_log and self.tick_log_enabled:
            with open(self.tick_log, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([ts, pair, price, o, h, l, c])
            # bounded disk: rotate to gzip at 20 MB, keep last 8 files
            try:
                if os.path.getsize(self.tick_log) > 20_000_000:
                    import gzip
                    dst = f"{self.tick_log}.{ts}.gz"
                    with open(self.tick_log, "rb") as fi, gzip.open(dst, "wb") as fo:
                        fo.write(fi.read())
                    open(self.tick_log, "wb").close()
                    d = os.path.dirname(self.tick_log) or "."
                    old = sorted(x for x in os.listdir(d) if os.path.basename(x).startswith(os.path.basename(self.tick_log) + "."))
                    for x in old[:-8]:
                        os.remove(os.path.join(d, x))
            except OSError:
                pass

    def _closed_candle(self, pair: str, start: int, o: float, h: float, l: float, c: float) -> Candle:
        """XCharts start timestamp -> engine close timestamp."""
        candle = Candle(pair, int(start) + self.expiry, o, h, l, c, self.expiry)
        candle.validate()
        return candle

    def _process_rows(self, pair: str, rows: list, emit: Callable[[Candle], None],
                      now: int | None = None) -> None:
        """Ingest REST rows: emit ONLY closed candles; forming-candle price changes = live ticks."""
        parsed = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            try:
                start = int(float(r["time"]) / self.ts_divisor)
                o, h, l, c = (float(r[k]) for k in ("open", "high", "low", "close"))
                parsed.append((start, o, h, l, c))
            except (KeyError, ValueError, TypeError):
                continue
        if not parsed:
            return
        parsed.sort(key=lambda x: x[0])
        latest_start = parsed[-1][0]
        self._max_start[pair] = max(self._max_start.get(pair, -1), latest_start)
        seen = self._emitted.setdefault(pair, set())
        now = int(time.time()) if now is None else now
        closed_before = now - int(self.close_grace)

        for start, o, h, l, c in parsed:
            close_ts = start + self.expiry
            if close_ts <= closed_before:
                # candle period has ended: final OHLC, safe to emit to the causal engine
                if close_ts not in seen:
                    seen.add(close_ts)
                    if len(seen) > 4000:
                        keep = sorted(seen)[-2000:]
                        self._emitted[pair] = set(keep)
                        seen = self._emitted[pair]
                    self.candles_emitted += 1
                    emit(self._closed_candle(pair, start, o, h, l, c))
            elif start == latest_start:
                # still forming: a changed close/high/low is a fresh live price tick
                sig = (start, o, h, l, c)
                if self._forming_sig.get(pair) != sig:
                    self._forming_sig[pair] = sig
                    self._log_tick(now, pair, c, o, h, l, c)

    def _fetch(self, pair: str, limit: int) -> tuple[str, list]:
        sym = to_xcharts_symbol(pair)
        if not sym:
            return pair, []
        try:
            r = self._session.get(REST_URL, params={"symbol": sym, "interval": self.interval,
                                                    "limit": limit}, timeout=15)
            if r.status_code != 200:
                self.errors += 1
                return pair, []
            data = r.json()
            return pair, list(data.get("candles") or [])
        except Exception:
            self.errors += 1
            return pair, []

    def _bootstrap(self, emit: Callable[[Candle], None]) -> None:
        for pair in list(self._pairs):
            p, rows = self._fetch(pair, self.history_limit)
            self._process_rows(p, rows, emit)

    def _poll(self, emit: Callable[[Candle], None]) -> None:
        with ThreadPoolExecutor(max_workers=min(self.workers, max(1, len(self._pairs)))) as ex:
            for pair, rows in ex.map(lambda p: self._fetch(p, self.poll_limit), list(self._pairs)):
                self._process_rows(pair, rows, emit)

    def close(self) -> None:
        self._running = False

    def run(self, on_candle: Callable[[Candle], None]) -> None:
        self._bootstrap(on_candle)
        if self.mode == "rest_live":
            print(f"[xcharts] LIVE REST tick stream: {len(self._pairs)} currency pairs, "
                  f"interval={self.interval}, poll={self.poll_every}s", flush=True)
            t_status = time.time()
            while self._running:
                t0 = time.time()
                try:
                    self._poll(on_candle)
                except Exception as e:
                    self.errors += 1
                    print(f"[xcharts] poll error: {e}", flush=True)
                dt = time.time() - t0
                if dt < self.poll_every:
                    time.sleep(self.poll_every - dt)
                if time.time() - t_status >= 60:
                    print(f"[xcharts] live status: ticks={self.ticks_seen} "
                          f"closed_candles={self.candles_emitted} errors={self.errors} "
                          f"pairs={len(self._pairs)}", flush=True)
                    t_status = time.time()
            return

        # Optional raw WebSocket mode (when ws_url is supplied in local config)
        url = self.cfg["ws_url"]
        backoff = 2.0
        while self._running:
            try:
                with connect(url, additional_headers=self.headers,
                             open_timeout=15, ping_interval=20, ping_timeout=20) as ws:
                    for tpl in (self.cfg.get("subscribe_messages") or []):
                        if "{pair}" in tpl:
                            for pair in list(self._pairs):
                                ws.send(tpl.replace("{pair}", to_xcharts_symbol(pair)))
                        else:
                            ws.send(tpl)
                    backoff = 2.0
                    known = set(self._pairs)
                    for msg in ws:
                        if not self._running:
                            break
                        self._parse_ws_message(msg, on_candle)
                        for p in self._pairs:
                            if p not in known:
                                for tpl in (self.cfg.get("subscribe_messages") or []):
                                    if "{pair}" in tpl:
                                        ws.send(tpl.replace("{pair}", to_xcharts_symbol(p)))
                                known.add(p)
            except Exception as e:
                print(f"[xcharts] websocket error: {e}; retry in {backoff:.0f}s", flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 1.8, 60.0)

    def _parse_ws_message(self, msg, emit: Callable[[Candle], None]) -> None:
        try:
            data = json.loads(msg) if isinstance(msg, (str, bytes)) else msg
        except (ValueError, TypeError):
            return
        candidates = _dig(data, self.wrapper) if self.wrapper else data
        if candidates is None:
            return
        if isinstance(candidates, dict):
            candidates = [candidates]
        if not isinstance(candidates, list):
            return
        m = self.field_map
        for obj in candidates:
            if not isinstance(obj, dict):
                continue
            try:
                pair = normalize_pair(str(_dig(obj, m["pair"]) or ""))
                if not is_currency_pair(pair):
                    continue
                self._add_pair(pair)
                ts_raw = _dig(obj, m["ts"])
                price_raw = _dig(obj, m.get("price", "price"))
                o_raw, h_raw, l_raw, c_raw = (_dig(obj, m[k]) for k in ("open", "high", "low", "close"))
                ts = int(float(ts_raw) / self.ts_divisor)
                if None not in (o_raw, h_raw, l_raw, c_raw):
                    emit(self._closed_candle(pair, ts, float(o_raw), float(h_raw), float(l_raw), float(c_raw)))
                elif price_raw is not None:
                    p = float(price_raw)
                    self._log_tick(ts, pair, p, p, p, p, p)
                    self._on_ws_tick(Candle(pair, ts, p, p, p, p, self.expiry), emit)
            except (ValueError, KeyError, TypeError):
                continue

    def _on_ws_tick(self, tick: Candle, emit: Callable[[Candle], None]) -> None:
        """Raw WebSocket price ticks -> build forming candle, emit only when it closes."""
        close_ts = (tick.ts // self.expiry + 1) * self.expiry
        cur = self._forming_sig.get(tick.pair)
        if cur is None or cur[0] < close_ts:
            if cur is not None:
                emit(Candle(tick.pair, cur[0], cur[1], cur[2], cur[3], cur[4], self.expiry))
            self._forming_sig[tick.pair] = (close_ts, tick.open, tick.high, tick.low, tick.close)
        elif cur[0] == close_ts:
            self._forming_sig[tick.pair] = (close_ts, cur[1],
                                            max(cur[2], tick.high), min(cur[3], tick.low), tick.close)
