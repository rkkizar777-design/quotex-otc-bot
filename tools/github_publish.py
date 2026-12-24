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
            url = f"{API}/repos/{self.repo}/contents/{self.path}"
            headers = {"Authorization": f"token {self.token}",
                       "Accept": "application/vnd.github+json",
                       "User-Agent": "quotex-otc-bot"}
            # get existing sha
            sha = None
            r = requests.get(url, headers=headers, params={"ref": self.branch}, timeout=15)
            if r.status_code == 200:
                sha = r.json().get("sha")
            payload = {
                "message": f"bot status {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
                "content": base64.b64encode(content).decode("ascii"),
                "branch": self.branch,
            }
            if sha:
                payload["sha"] = sha
            put = requests.put(url, headers=headers, json=payload, timeout=20)
            if put.status_code in (200, 201):
                self.last = now
                self.last_error = ""
                return True
            self.last_error = f"http_{put.status_code}"
            return False
        except Exception as e:
            self.last_error = type(e).__name__
            return False
