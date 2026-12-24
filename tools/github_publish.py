"""Publish a tiny sanitized status_public.json to GitHub via Contents API.

Uses a local token (never committed, never printed). Default source is the
existing local secrets env copy on this machine. This is optional; failures are
swallowed so the trading engine never stops.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TOKEN_FILE = r"D:\my coding project\KIZAR-STREAM\secrets\env\cloudflare-deploy.env.copy"
API = "https://api.github.com"


def _load_token() -> str:
    # explicit env wins (for CI), then local secrets file
    t = os.environ.get("GITHUB_TOKEN", "").strip()
    if t:
        return t
    cfg_path = os.path.join(ROOT, "config", "github.local.json")
    try:
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        t = str(cfg.get("token", "")).strip()
        if t:
            return t
        tf = str(cfg.get("token_file", "")).strip()
        if tf and os.path.exists(tf):
            return _parse_token_file(tf)
    except (OSError, ValueError):
        pass
    if os.path.exists(DEFAULT_TOKEN_FILE):
        return _parse_token_file(DEFAULT_TOKEN_FILE)
    return ""


def _parse_token_file(path: str) -> str:
    raw = open(path, encoding="utf-8-sig").read()
    m = re.search(r'^GITHUB_TOKEN\s*=\s*"?([^"\r\n]+)', raw, re.M)
    if m:
        return m.group(1).strip().strip('"')
    # key=value or plain
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            if k.strip().lower() in ("token", "github_token"):
                return v.strip().strip('"')
        if line.startswith("gho_") or line.startswith("ghp_") or line.startswith("github_pat_"):
            return line
    return ""


class GitHubStatusPublisher:
    def __init__(self, root: str):
        self.root = root
        self.cfg_path = os.path.join(root, "config", "github.local.json")
        self.cfg = self._load_cfg()
        self.token = _load_token()
        self.repo = str(self.cfg.get("repo", "rkkizar777-design/quotex-otc-bot")).strip()
        self.branch = str(self.cfg.get("branch", "main")).strip()
        self.path = str(self.cfg.get("status_path", "status_public.json")).strip()
        self.interval = int(self.cfg.get("interval_seconds", 240))
        self.last = 0
        self.last_error = ""

    def _load_cfg(self) -> dict:
        try:
            return json.load(open(self.cfg_path, encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _headers(self):
        return {"Authorization": f"token {self.token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "quotex-otc-bot"}

    def _get_sha(self, path: str):
        url = f"{API}/repos/{self.repo}/contents/{path}"
        r = requests.get(url, headers=self._headers(), params={"ref": self.branch}, timeout=15)
        if r.status_code == 200:
            return r.json().get("sha")
        return None

    def _put_file(self, path: str, content: bytes, message: str) -> bool:
        url = f"{API}/repos/{self.repo}/contents/{path}"
        sha = self._get_sha(path)
        payload = {"message": message, "content": base64.b64encode(content).decode("ascii"), "branch": self.branch}
        if sha:
            payload["sha"] = sha
        put = requests.put(url, headers=self._headers(), json=payload, timeout=20)
        return put.status_code in (200, 201)

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.repo and self.cfg.get("enabled", True))

    def publish(self, state: dict, force: bool = False) -> bool:
        if not self.enabled:
            return False
        now = int(time.time())
        if not force and now - self.last < self.interval:
            return False
        try:
            content = json.dumps(state, separators=(",", ":")).encode("utf-8")
            ok = self._put_file(self.path, content, f"bot status {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
            if ok:
                self.last = now
                self.last_error = ""
                # also persist learned state so redeploys don't forget
                try:
                    self.publish_learned()
                except Exception:
                    pass
                return True
            self.last_error = "publish_failed"
            return False
        except Exception as e:
            self.last_error = type(e).__name__
            return False

    def publish_learned(self) -> bool:
        """Persist small learned state (weights + time memory) to GitHub."""
        if not self.enabled:
            return False
        learned = {}
        for name, rel in [("weights", "weights/live_weights.json"), ("time_memory", "memory/time_memory.json"), ("patterns", "memory/patterns.json")]:
            p = os.path.join(self.root, rel)
            if os.path.exists(p):
                try:
                    learned[name] = json.load(open(p, encoding="utf-8"))
                except Exception:
                    pass
        # avoid overwriting a better learned state with an empty one
        w = learned.get("weights") or {}
        if int(w.get("updates", 0)) <= 0 and not learned.get("signal_rows"):
            # still allow if there is time memory with content
            tm = learned.get("time_memory") or {}
            if not tm.get("slot_strategies") and not tm.get("pair_stats"):
                return False
        # include compact signal stats for continuity
        sig = os.path.join(self.root, "logs", "live_signals.csv")
        if os.path.exists(sig):
            try:
                import csv
                rows = list(csv.DictReader(open(sig, newline="", encoding="utf-8")))
                learned["signal_rows"] = rows[-200:]
            except Exception:
                pass
        if not learned:
            return False
        content = json.dumps(learned, separators=(",", ":")).encode("utf-8")
        if len(content) > 900_000:
            learned.pop("signal_rows", None)
            content = json.dumps(learned, separators=(",", ":")).encode("utf-8")
        return self._put_file("state/learned.json", content, "bot learned state")

    def load_learned(self) -> bool:
        """Restore learned state on fresh boot (e.g. Render redeploy)."""
        if not self.enabled:
            return False
        try:
            url = f"{API}/repos/{self.repo}/contents/state/learned.json"
            r = requests.get(url, headers=self._headers(), params={"ref": self.branch}, timeout=15)
            if r.status_code != 200:
                return False
            data = r.json()
            content = base64.b64decode(data.get("content", "")).decode("utf-8")
            learned = json.loads(content)
            # restore weights
            w = learned.get("weights")
            if w and not os.path.exists(os.path.join(self.root, "weights", "live_weights.json")):
                os.makedirs(os.path.join(self.root, "weights"), exist_ok=True)
                json.dump(w, open(os.path.join(self.root, "weights", "live_weights.json"), "w", encoding="utf-8"))
            # restore time memory
            tm = learned.get("time_memory")
            if tm and not os.path.exists(os.path.join(self.root, "memory", "time_memory.json")):
                os.makedirs(os.path.join(self.root, "memory"), exist_ok=True)
                json.dump(tm, open(os.path.join(self.root, "memory", "time_memory.json"), "w", encoding="utf-8"))
            # restore pattern fingerprints
            pm = learned.get("patterns")
            if pm and not os.path.exists(os.path.join(self.root, "memory", "patterns.json")):
                os.makedirs(os.path.join(self.root, "memory"), exist_ok=True)
                json.dump(pm, open(os.path.join(self.root, "memory", "patterns.json"), "w", encoding="utf-8"))
            # restore signal rows
            rows = learned.get("signal_rows")
            sig = os.path.join(self.root, "logs", "live_signals.csv")
            if rows and not os.path.exists(sig):
                os.makedirs(os.path.join(self.root, "logs"), exist_ok=True)
                import csv
                fields = ["decision_ts","trade_start","trade_end","pair","direction","strategy","score","oos_win_rate","open","close","result"]
                with open(sig, "w", newline="", encoding="utf-8") as f:
                    wri = csv.DictWriter(f, fieldnames=fields)
                    wri.writeheader()
                    for row in rows:
                        wri.writerow({k: row.get(k, "") for k in fields})
            return True
        except Exception:
            return False
