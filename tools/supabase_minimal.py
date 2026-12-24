"""Minimal Supabase state sync: at most ONE tiny row every 4 minutes.

Keeps Supabase free tier completely safe: no candle archive, no auth, no storage,
no bulk writes. Local disk + GitHub Actions handle the heavy work.
Config (local only, gitignored): config/supabase.local.json
  {"url": "https://xxxx.supabase.co", "key": "...", "table": "bot_status"}
"""
from __future__ import annotations

import json
import os
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MinimalSync:
    def __init__(self, root: str = ROOT):
        self.root = root
        p = os.path.join(root, "config", "supabase.local.json")
        self.cfg = {}
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                self.cfg = json.load(f)
        self.enabled = bool(self.cfg.get("url") and self.cfg.get("key"))
        self.table = str(self.cfg.get("table") or "bot_status")
        self.rows_written = 0
        self.bytes_written = 0
        self.last_write = 0
        self.status = "disabled (local only)" if not self.enabled else "ready"
        self.last_error = ""

    def sync(self, payload: dict, min_gap: int = 240) -> bool:
        if not self.enabled:
            return False
        now = time.time()
        if now - self.last_write < min_gap:
            return True
        tiny = {
            "id": 1,
            "updated_at": int(now),
            "signals_total": payload.get("signals_total", 0),
            "wins": payload.get("wins", 0),
            "win_rate": payload.get("win_rate", 0),
            "ticks": payload.get("ticks", 0),
            "candles_stored": payload.get("candles_stored", 0),
            "learning_updates": payload.get("learning_updates", 0),
            "last_signal": payload.get("last_signal", {}),
        }
        body = json.dumps(tiny, separators=(",", ":")).encode("utf-8")
        url = f"{self.cfg['url'].rstrip('/')}/rest/v1/{self.table}?on_conflict=id"
        headers = {
            "apikey": self.cfg["key"],
            "Authorization": f"Bearer {self.cfg['key']}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        }
        try:
            r = requests.post(url, data=body, headers=headers, timeout=10)
            if r.status_code in (200, 201, 204):
                self.rows_written += 1
                self.bytes_written += len(body)
                self.last_write = now
                self.status = "synced (1 tiny row / 4 min)"
                self.last_error = ""
                return True
            self.last_error = f"HTTP {r.status_code}"
            self.status = f"retrying ({self.last_error})"
        except Exception as e:
            self.last_error = str(e)[:80]
            self.status = f"retrying ({self.last_error})"
        return False
