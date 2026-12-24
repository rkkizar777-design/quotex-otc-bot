"""Simple live website for the OTC currency bot (stdlib only, no dependencies).

Serves dashboard/index.html and /api/state (read from status.json, no-store).
Run standalone:  python tools/dashboard.py [--port 8765]
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_handler(root: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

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
            else:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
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
