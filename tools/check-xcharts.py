"""Inspect YOUR OWN signed-in xcharts.live/chart/ page to discover the live feed.

1. Sign in to https://xcharts.live/chart/ in your browser.
2. Copy your xcharts.live cookie into config/xcharts.local.json ("cookie": "...").
3. Run: python tools/check-xcharts.py
It prints embedded config, script URLs and any websocket/API URLs found.
Your cookie stays on this PC; this script never uploads it.
"""
from __future__ import annotations

import json
import os
import re
import sys

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    p = os.path.join(ROOT, "config", "xcharts.local.json")
    if not os.path.exists(p):
        print("Create config/xcharts.local.json first (copy from xcharts.local.example.json).")
        return
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    cookie = cfg.get("cookie")
    if not cookie and cfg.get("cookie_file"):
        with open(os.path.join(ROOT, cfg["cookie_file"]), encoding="utf-8") as f:
            cookie = f.read().strip()
    if not cookie:
        print("No cookie in config/xcharts.local.json - sign in to xcharts.live first.")
        return
    headers = {"Cookie": cookie, "User-Agent": "Mozilla/5.0"}
    r = requests.get("https://xcharts.live/chart/", headers=headers, timeout=20, allow_redirects=True)
    print(f"status={r.status_code} final_url={r.url} bytes={len(r.text)}")
    if "/login" in r.url:
        print("Session not valid (redirected to login). Refresh your cookie.")
        return
    html = r.text
    print("\n-- script src --")
    for u in sorted(set(re.findall(r'<script[^>]+src="([^"]+)"', html))):
        print(" ", u)
    print("\n-- urls / ws endpoints in HTML --")
    for u in sorted(set(re.findall(r'(?:wss?://|/api/|/v1/)[A-Za-z0-9_./?=&%-]{3,120}', html)))[:40]:
        print(" ", u)
    print("\n-- currency symbols mentioned --")
    from core.pairing import is_currency_pair, normalize_pair
    syms = sorted({normalize_pair(s) for s in re.findall(r'[A-Z]{6}(?:_otc|-OTC|\(OTC\))', html, re.I)
                   if is_currency_pair(s)})
    print(" ", ", ".join(syms) if syms else "(none inline; check JS bundles above)")
    print("\n-- inline config keys --")
    for m in re.findall(r'(?:\b(?:ws|socket|api|asset|symbol|pair)[A-Za-z_]*\s*[:=]\s*["\'][^"\']{3,120}["\'])', html, re.I)[:30]:
        print(" ", m[:160])


if __name__ == "__main__":
    main()
