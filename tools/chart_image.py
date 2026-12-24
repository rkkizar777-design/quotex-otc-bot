from __future__ import annotations

import io
from datetime import datetime, timezone, timedelta
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from core.candles import Candle


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_result_chart(pair: str, candles: Sequence[Candle], result: str, tz_offset_hours: float = 1.0) -> bytes:
    xs = [c for c in list(candles)[-5:] if c and float(getattr(c, "high", 0) or 0) > 0 and float(getattr(c, "low", 0) or 0) > 0]
    W, H = 900, 500
    img = Image.new("RGB", (W, H), (14, 20, 40))
    d = ImageDraw.Draw(img)
    small = _font(16)
    big = _font(28)
    padL, padR, padT, padB = 80, 40, 70, 60
    symbol = pair[:-4].upper() + '-OTCq' if pair.endswith('_otc') else pair
    res_col = (74, 222, 128) if result == 'WIN' else (251, 113, 133)
    if not xs:
        d.text((20, 18), f"{symbol}  M1  Result", fill=(235, 242, 255), font=big)
        d.text((20, 90), "Waiting for live candle data...", fill=(251, 191, 36), font=big)
        d.rectangle((W - 170, 12, W - 30, 52), fill=res_col)
        d.text((W - 135 if result == 'WIN' else W - 145, 18), result, fill=(10, 15, 25), font=big)
        bio = io.BytesIO()
        img.save(bio, format='PNG')
        return bio.getvalue()
    lo = min(c.low for c in xs)
    hi = max(c.high for c in xs)
    rng = max(hi - lo, 1e-9)

    def y(v): return padT + (hi - v) / rng * (H - padT - padB)

    for i in range(5):
        yy = padT + i * (H - padT - padB) / 4
        d.line((padL, yy, W - padR, yy), fill=(35, 50, 80), width=1)
        val = hi - i * rng / 4
        d.text((8, yy - 8), f"{val:.5f}", fill=(150, 170, 200), font=small)

    n = len(xs)
    slot = (W - padL - padR) / max(1, n)
    body_w = slot * 0.45
    for i, c in enumerate(xs):
        cx = padL + slot * i + slot / 2
        col = (74, 222, 128) if c.close >= c.open else (251, 113, 133)
        d.line((cx, y(c.high), cx, y(c.low)), fill=col, width=2)
        y1 = y(max(c.open, c.close))
        y2 = y(min(c.open, c.close))
        if abs(y2 - y1) < 3:
            y2 = y1 + 3
        d.rectangle((cx - body_w, y1, cx + body_w, y2), fill=col, outline=col)
        tt = datetime.fromtimestamp(c.ts - 60, tz=timezone.utc) + timedelta(hours=tz_offset_hours)
        d.text((cx - 22, H - padB + 10), tt.strftime('%H:%M'), fill=(170, 185, 215), font=small)
        if i == n - 1:
            d.rectangle((cx - body_w - 6, padT - 5, cx + body_w + 6, H - padB + 5), outline=(251, 191, 36), width=2)
            d.text((cx - 28, padT - 28), 'RESULT', fill=(251, 191, 36), font=small)

    symbol = pair[:-4].upper() + '-OTCq' if pair.endswith('_otc') else pair
    d.text((20, 18), f"{symbol}  M1  Last 5 candles + result", fill=(235, 242, 255), font=big)
    res_col = (74, 222, 128) if result == 'WIN' else (251, 113, 133)
    d.rectangle((W - 170, 12, W - 30, 52), fill=res_col)
    d.text((W - 135 if result == 'WIN' else W - 145, 18), result, fill=(10, 15, 25), font=big)
    last = xs[-1]
    d.text((20, H - 28), f"Result candle: O {last.open:.5f}  H {last.high:.5f}  L {last.low:.5f}  C {last.close:.5f}", fill=(170, 185, 215), font=small)
    bio = io.BytesIO()
    img.save(bio, format='PNG')
    return bio.getvalue()
