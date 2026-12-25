"""Simple live website for the OTC currency bot (stdlib only, no dependencies).

Serves dashboard/index.html, /api/state, /api/export (full portable learning
backup) and /api/import (merge-safe restore). Run standalone:
    python tools/dashboard.py [--port 8765]
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.server
import json
import os
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_IMPORT_BYTES = 60 * 1024 * 1024
_export_cache: dict = {}


def make_handler(root: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, must-revalidate")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "OPTIONS":
                self.wfile.write(body)

        def do_OPTIONS(self):
            self._send(204, b"", "text/plain; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                p = os.path.join(root, "dashboard", "index.html")
                with open(p, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/api/state":
                p = os.path.join(root, "status.json")
                if not os.path.exists(p):
                    body = json.dumps({"running": False, "last_update": 0}).encode()
                else:
                    with open(p, "rb") as f:
                        body = f.read()
                self._send(200, body, "application/json; charset=utf-8")
            elif path in ("/api/export_history", "/api/export-history"):
                try:
                    import io, zipfile
                    buf = io.BytesIO()
                    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
                        def add_file(abs_path, arc):
                            if os.path.exists(abs_path):
                                z.write(abs_path, arc)
                        def add_tree(rel_dir, arc_prefix=None):
                            base = os.path.join(root, rel_dir)
                            if not os.path.isdir(base):
                                return
                            for dp, _, fns in os.walk(base):
                                for fn in sorted(fns):
                                    ap = os.path.join(dp, fn)
                                    rel = os.path.relpath(ap, root).replace('\\','/')
                                    low = rel.lower()
                                    if any(x in low for x in ('telegram.local', 'supabase.local', 'github.local', '.local.json', '__pycache__', '.wrangler')):
                                        continue
                                    z.write(ap, rel)
                        # organized history/data
                        add_tree('data/candles', 'data/candles')
                        add_tree('logs', 'logs')
                        add_tree('memory', 'memory')
                        add_tree('weights', 'weights')
                        add_tree('state', 'state')
                        add_tree('config', 'config')
                        add_file(os.path.join(root, 'status.json'), 'status.json')
                        add_file(os.path.join(root, 'status_public.json'), 'status_public.json')
                        # readable manifest
                        manifest = {
                            "name": "CandleMind history export",
                            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "includes": [
                                "data/candles/<pair>/<day>.csv (all saved OHLC candles by pair/day)",
                                "logs/live_signals.csv (signal/result history)",
                                "memory/time_memory.json (time/pattern/loss learning)",
                                "memory/patterns.json (candle pattern memory)",
                                "weights/live_weights.json (adaptive learned weights)",
                                "config/strategies.json and config/pairs/schedule",
                                "state/ (published backups if present)",
                            ],
                            "note": "No secrets included (.local.json excluded)."
                        }
                        z.writestr('README_HISTORY_EXPORT.json', json.dumps(manifest, indent=2))
                    body = buf.getvalue()
                    day = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')
                    self._send(200, body, "application/zip", {
                        "Content-Disposition": f'attachment; filename="candlemind-history-{day}.zip"'
                    })
                except Exception as e:
                    self._send(500, json.dumps({"error": type(e).__name__}).encode(), "application/json; charset=utf-8")
            elif path == "/api/export":
                try:
                    from tools.learning_export import build_bundle, BUNDLE_VERSION
                    now = time.time()
                    cached = _export_cache.get(root)
                    if not cached or now - cached["ts"] > 45:
                        bundle = build_bundle(root)
                        raw = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
                        _export_cache[root] = {"ts": now, "raw": raw}
                    else:
                        raw = cached["raw"]
                    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
                    self._send(200, raw, "application/json; charset=utf-8", {
                        "Content-Disposition": f'attachment; filename="candlemind-learning-{day}.json"',
                        "X-CandleMind-Format": BUNDLE_VERSION,
                    })
                except Exception as e:
                    body = json.dumps({"ok": False, "error": type(e).__name__}).encode()
                    self._send(500, body, "application/json; charset=utf-8")
            else:
                self._send(404, b"Not found", "text/plain; charset=utf-8")

        def do_POST(self):
            path = self.path.split("?")[0]
            if path != "/api/import":
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            try:
                n = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                n = 0
            if n <= 0 or n > MAX_IMPORT_BYTES:
                body = json.dumps({"ok": False, "error": "invalid backup size"}).encode()
                self._send(400, body, "application/json; charset=utf-8")
                return
            chunks = []
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1024 * 1024, left))
                if not chunk:
                    break
                chunks.append(chunk)
                left -= len(chunk)
            try:
                from tools.learning_export import restore_bundle
                bundle = json.loads(b"".join(chunks).decode("utf-8"))
                applied = restore_bundle(root, bundle=bundle)
                _export_cache.pop(root, None)
                body = json.dumps({"ok": True, "applied": applied}).encode()
                self._send(200, body, "application/json; charset=utf-8")
            except Exception as e:
                body = json.dumps({"ok": False, "error": str(e)[:200]}).encode()
                self._send(400, body, "application/json; charset=utf-8")
    return Handler


def start_dashboard(root: str = ROOT, port: int = 8765):
    class Server(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
    srv = Server(("0.0.0.0", port), make_handler(root))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv, _ = start_dashboard(ROOT, a.port)
    print(f"Dashboard live at http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
