"""Publish a tiny sanitized status_public.json to GitHub via Contents API.

Uses a local token (never committed, never printed). Default source is the
existing local secrets env copy on this machine. This is optional; failures are
swallowed so the trading engine never stops.
"""
from __future__ import annotations

import base64
import gzip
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
        self.candle_interval = int(self.cfg.get("candle_interval_seconds", 600))
        self.bundle_interval = int(self.cfg.get("bundle_interval_seconds", 1800))
        self.last = 0
        self.last_candles = 0
        self.last_bundle = 0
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
                # compact candle archive every ~15 min (protects history on ephemeral hosts)
                if now - self.last_candles >= self.candle_interval:
                    try:
                        if self.publish_candles():
                            self.last_candles = now
                    except Exception:
                        pass
                # full portable learning backup every ~30 min (survives bot deletion)
                if now - self.last_bundle >= self.bundle_interval:
                    try:
                        if self.publish_learning_bundle():
                            self.last_bundle = now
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
                learned["signal_rows"] = rows[-2000:]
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
            # Contents API omits content for files >1MB; use Git blobs API as fallback.
            content = ""
            url = f"{API}/repos/{self.repo}/contents/state/learned.json"
            r = requests.get(url, headers=self._headers(), params={"ref": self.branch}, timeout=15)
            if r.status_code == 200:
                data = r.json()
                if data.get("content"):
                    content = base64.b64decode("".join(data["content"].split())).decode("utf-8")
            if not content:
                tr = requests.get(f"{API}/repos/{self.repo}/git/trees/{self.branch}",
                                  headers=self._headers(), params={"recursive": "1"}, timeout=20)
                tr.raise_for_status()
                item = next((e for e in tr.json().get("tree", [])
                             if e.get("path") == "state/learned.json" and e.get("type") == "blob"), None)
                if not item:
                    return False
                blob = requests.get(f"{API}/repos/{self.repo}/git/blobs/{item['sha']}",
                                    headers=self._headers(), timeout=60)
                blob.raise_for_status()
                content = base64.b64decode("".join(blob.json().get("content", "").split())).decode("utf-8")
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
            # restore signal rows (full resolved history, not just last 200)
            rows = learned.get("signal_rows")
            sig = os.path.join(self.root, "logs", "live_signals.csv")
            if rows:
                os.makedirs(os.path.join(self.root, "logs"), exist_ok=True)
                import csv
                fields = ["decision_ts","trade_start","trade_end","pair","direction","strategy","score","oos_win_rate","open","close","result"]
                existing = set()
                if os.path.exists(sig):
                    with open(sig, newline="", encoding="utf-8") as f:
                        existing = {str(r.get("decision_ts")) for r in csv.DictReader(f)}
                missing = [r for r in rows if str(r.get("decision_ts")) not in existing]
                if missing:
                    tmp = sig + ".tmp"
                    with open(tmp, "w", newline="", encoding="utf-8") as f:
                        wri = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                        wri.writeheader()
                        for row in rows:
                            wri.writerow({k: row.get(k, "") for k in fields})
                    os.replace(tmp, sig)
            self.load_candles()
            return True
        except Exception:
            return False

    def load_bundle(self) -> bool:
        """Restore full portable learning bundle (weights, memory, signals, candles) via Git blobs API."""
        if not self.enabled:
            return False
        try:
            tr = requests.get(f"{API}/repos/{self.repo}/git/trees/{self.branch}",
                              headers=self._headers(), params={"recursive": "1"}, timeout=20)
            tr.raise_for_status()
            item = next((e for e in tr.json().get("tree", [])
                         if e.get("path") == "state/learning_export.json" and e.get("type") == "blob"), None)
            if not item:
                return False
            blob = requests.get(f"{API}/repos/{self.repo}/git/blobs/{item['sha']}",
                                headers=self._headers(), timeout=90)
            blob.raise_for_status()
            bundle = json.loads(base64.b64decode("".join(blob.json().get("content", "").split())).decode("utf-8"))
            if bundle.get("format") != "candlemind-learning-v1":
                return False
            from tools.learning_export import restore_bundle
            restore_bundle(self.root, bundle=bundle)
            return True
        except Exception:
            return False

    def publish_candles(self, per_pair: int = 600) -> bool:
        """Publish candle history: compact snapshot + full per-pair yearly archive."""
        if not self.enabled:
            return False
        from core.candles import CandleStore
        store = CandleStore(os.path.join(self.root, "data", "candles"))
        snap = {}
        for pair in store.pairs():
            rows = [[int(c.ts), c.open, c.high, c.low, c.close]
                    for c in store.history(pair)[-per_pair:]]
            if rows:
                snap[pair] = rows
        if not snap:
            return False
        raw = json.dumps(snap, separators=(",", ":")).encode("utf-8")
        content = base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")
        ok = self._put_file("state/candles.json.gz", content.encode("ascii"), "bot candle snapshot")
        try:
            self.publish_candles_full(store)
        except Exception as e:
            self.last_error = type(e).__name__
        return ok

    def publish_candles_full(self, store=None) -> int:
        """Publish ALL candles per pair, chunked by year, for long-term history."""
        if not self.enabled:
            return 0
        if store is None:
            from core.candles import CandleStore
            store = CandleStore(os.path.join(self.root, "data", "candles"))
        published = 0
        manifest = {}
        for pair in store.pairs():
            by_year = {}
            for c in store.history(pair):
                year = str(dt.datetime.fromtimestamp(int(c.ts), tz=dt.timezone.utc).year)
                by_year.setdefault(year, []).append([int(c.ts), float(c.open), float(c.high), float(c.low), float(c.close)])
            for year, rows in by_year.items():
                rows = sorted(rows, key=lambda r: int(r[0]))
                dedup = []
                seen = set()
                for r in rows:
                    ts = int(r[0])
                    if ts in seen:
                        continue
                    seen.add(ts)
                    dedup.append([ts, r[1], r[2], r[3], r[4]])
                payload = gzip.compress(json.dumps({"pair": pair, "year": year, "rows": dedup}, separators=(",", ":")).encode("utf-8"))
                b64 = base64.b64encode(payload).decode("ascii")
                path = f"state/candles/{pair}/{year}.json.gz"
                if self._put_file(path, b64.encode("ascii"), f"candles {pair} {year}"):
                    published += 1
                manifest.setdefault(pair, {})[year] = {"rows": len(dedup), "path": path}
        if manifest:
            self._put_file("state/candles/index.json", json.dumps(manifest, separators=(",", ":")).encode("utf-8"), "candles index")
        return published

    def load_candles(self) -> bool:
        """Restore candle history on fresh ephemeral boots (compact + full archive)."""
        if not self.enabled:
            return False
        try:
            from core.candles import FIELDS, safe_name
            url = f"{API}/repos/{self.repo}/contents/state/candles.json.gz"
            r = requests.get(url, headers=self._headers(), params={"ref": self.branch}, timeout=20)
            if r.status_code != 200:
                return False
            raw = base64.b64decode(r.json().get("content", ""))
            # _put_file base64-encodes content before upload, so the file stores
            # an ASCII base64 string of the gzip bytes; decode both layers safely.
            if not raw.startswith(b"\x1f\x8b"):
                raw = base64.b64decode(raw)
            snap = json.loads(gzip.decompress(raw).decode("utf-8"))
            root = os.path.join(self.root, "data", "candles")
            os.makedirs(root, exist_ok=True)
            import csv
            import datetime as dt
            by_day: dict[tuple[str, str], dict[int, list]] = {}
            for pair, rows in snap.items():
                if not pair or not isinstance(rows, list):
                    continue
                for row in rows[-600:]:
                    try:
                        ts, o, h, l, c = int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
                        if min(o, h, l, c) <= 0 or h < max(o, c) or l > min(o, c) or l > h:
                            continue
                        day = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
                        by_day.setdefault((pair, day), {})[ts] = [pair, ts, o, h, l, c, 60]
                    except (ValueError, TypeError, IndexError):
                        continue
            written = 0
            for (pair, day), rows in by_day.items():
                d = os.path.join(root, safe_name(pair))
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, f"{day}.csv")
                if os.path.exists(p):
                    continue  # never overwrite local fresh data
                tmp = p + ".tmp"
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(FIELDS)
                    for ts in sorted(rows):
                        w.writerow(rows[ts])
                os.replace(tmp, p)
                written += 1
            # also load full per-pair yearly archive (all history)
            try:
                full = self.load_candles_full()
                return written > 0 or full > 0
            except Exception:
                return written > 0
        except Exception:
            try:
                return self.load_candles_full() > 0
            except Exception:
                return False

    def load_candles_full(self) -> int:
        """Restore full per-pair yearly candle archives from GitHub."""
        if not self.enabled:
            return 0
        from core.candles import FIELDS, safe_name
        import csv
        url = f"{API}/repos/{self.repo}/contents/state/candles/index.json"
        r = requests.get(url, headers=self._headers(), params={"ref": self.branch}, timeout=20)
        if r.status_code != 200:
            return 0
        idx = json.loads(base64.b64decode(r.json().get("content", "")).decode("utf-8"))
        root = os.path.join(self.root, "data", "candles")
        os.makedirs(root, exist_ok=True)
        written = 0
        for pair, years in (idx or {}).items():
            if not isinstance(years, dict):
                continue
            by_day = {}
            for year, meta in years.items():
                path = (meta or {}).get("path") or f"state/candles/{pair}/{year}.json.gz"
                fr = requests.get(f"{API}/repos/{self.repo}/contents/{path}", headers=self._headers(), params={"ref": self.branch}, timeout=30)
                if fr.status_code != 200:
                    continue
                raw = base64.b64decode(fr.json().get("content", ""))
                if not raw.startswith(b"\x1f\x8b"):
                    raw = base64.b64decode(raw)
                obj = json.loads(gzip.decompress(raw).decode("utf-8"))
                rows = obj.get("rows") or []
                for row in rows:
                    try:
                        ts, o, h, l, c = int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
                        if min(o, h, l, c) <= 0 or h < max(o, c) or l > min(o, c) or l > h:
                            continue
                        day = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
                        by_day.setdefault(day, {})[ts] = [pair, ts, o, h, l, c, 60]
                    except Exception:
                        continue
            for day, rows in by_day.items():
                d = os.path.join(root, safe_name(pair))
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, f"{day}.csv")
                existing = {}
                if os.path.exists(p):
                    try:
                        with open(p, newline="", encoding="utf-8") as f:
                            for row in csv.DictReader(f):
                                try:
                                    ts = int(row["ts"])
                                    existing[ts] = [row.get("pair",pair), ts, float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]), int(row.get("expiry") or 60)]
                                except Exception:
                                    pass
                    except Exception:
                        pass
                merged = dict(existing)
                merged.update(rows)
                tmp = p + ".tmp"
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(FIELDS)
                    for ts in sorted(merged):
                        w.writerow(merged[ts])
                os.replace(tmp, p)
                written += 1
        return written

    def publish_learning_bundle(self, candles_per_pair: int = 600) -> bool:
        """Publish one complete portable learning backup to GitHub (secret-free)."""
        if not self.enabled:
            return False
        from tools.learning_export import build_bundle
        bundle = build_bundle(self.root, candles_per_pair=candles_per_pair)
        raw = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
        if len(raw) > 8_000_000:
            bundle.pop("candles_gz_b64", None)
            bundle["summary"]["candles_truncated"] = True
            raw = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
        return self._put_file("state/learning_export.json", raw, "bot full learning backup")
