from __future__ import annotations

import io
from datetime import datetime, timezone, timedelta
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from core.candles import Candle


def _font(size: int, bold: bool = False):
    names = ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"] if bold else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_result_chart(pair: str, candles: Sequence[Candle], result: str,
                        tz_offset_hours: float = 1.0, direction: str = "",
                        trade_start: int = 0) -> bytes:
    raw = [c for c in list(candles or []) if c and float(getattr(c, "high", 0) or 0) > 0 and float(getattr(c, "low", 0) or 0) > 0]
    by_ts = {}
    for c in raw:
        by_ts[int(getattr(c, "ts", 0) or 0)] = c
    xs = [by_ts[k] for k in sorted(by_ts.keys())][-18:]
    W, H = 1280, 720
    bg = (22, 27, 38)        # midnight slate
    panel = (28, 34, 48)
    grid = (35, 42, 59)      # thin grid
    txt = (238, 242, 248)
    mut = (160, 176, 202)
    good = (0, 208, 132)
    bad = (255, 82, 96)
    gold = (255, 196, 64)

    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    symbol = pair[:-4].upper() + "-OTCq" if str(pair).endswith("_otc") else str(pair)
    res = str(result or "").upper()
    res_col = good if res == "WIN" else (bad if res == "LOSS" else gold)
    dir_up = str(direction or "").upper() in ("UP", "CALL")
    dir_dn = str(direction or "").upper() in ("DOWN", "PUT")
    dir_txt = "CALL (UP)" if dir_up else ("PUT (DOWN)" if dir_dn else "")
    dir_col = good if dir_up else (bad if dir_dn else mut)

    # header
    d.rectangle((0, 0, W, 84), fill=panel)
    d.text((32, 20), symbol, fill=txt, font=_font(42, True))
    sym_w = d.textlength(symbol, font=_font(42, True))
    d.text((32 + sym_w + 34, 32), "M1  |  18 candles", fill=mut, font=_font(24))
    badge = res or "RESULT"
    d.text((W - 220, 24), badge, fill=res_col, font=_font(42, True))

    # info row
    d.text((32, 98), f"Direction: {dir_txt}" if dir_txt else "Direction: -", fill=dir_col, font=_font(24))
    if trade_start:
        tt = datetime.fromtimestamp(int(trade_start), tz=timezone.utc) + timedelta(hours=tz_offset_hours)
        tz_label = int(tz_offset_hours) if float(tz_offset_hours).is_integer() else tz_offset_hours
        d.text((340, 98), f"Trade time: {tt.strftime('%H:%M')} (UTC+{tz_label})", fill=txt, font=_font(24))
    d.text((760, 98), "Official result candle = last candle", fill=gold, font=_font(22))

    if not xs:
        d.text((32, 220), "Waiting for live candle data...", fill=gold, font=_font(34, True))
        bio = io.BytesIO()
        img.save(bio, format="PNG")
        return bio.getvalue()

    padL, padR, padT, padB = 105, 55, 170, 102
    lo = min(c.low for c in xs)
    hi = max(c.high for c in xs)
    rng = max(hi - lo, 1e-9)
    pad = rng * 0.05
    lo2, hi2 = lo - pad, hi + pad
    rng2 = max(hi2 - lo2, 1e-9)

    def y(v):
        return padT + (hi2 - v) / rng2 * (H - padT - padB)

    # grid / price labels
    for i in range(6):
        yy = padT + i * (H - padT - padB) / 5
        d.line((padL, yy, W - padR, yy), fill=grid, width=1)
        val = hi2 - i * rng2 / 5
        d.text((12, yy - 10), f"{val:.5f}", fill=mut, font=_font(18))

    n = len(xs)
    slot = (W - padL - padR) / max(1, n)
    body_w = slot * 0.72
    half = body_w / 2

    for i, c in enumerate(xs):
        cx = padL + slot * i + slot / 2
        col = good if c.close >= c.open else bad
        # wick: crisp centered vertical line (2px)
        xw = int(round(cx))
        d.line((xw, y(c.high), xw, y(c.low)), fill=col, width=2)
        # body: strictly open->close, no artificial minimum height
        y_open = y(c.open)
        y_close = y(c.close)
        y1 = min(y_open, y_close)
        y2 = max(y_open, y_close)
        if abs(c.close - c.open) < 1e-12:
            d.line((cx - half, y_open, cx + half, y_open), fill=col, width=1)
        else:
            d.rectangle((cx - half, y1, cx + half, y2), fill=col, outline=col)
        # time axis: every 4th candle + final candle
        if i % 4 == 0 or i == n - 1:
            t = datetime.fromtimestamp(c.ts - 60, tz=timezone.utc) + timedelta(hours=tz_offset_hours)
            label = t.strftime("%H:%M")
            tw = d.textlength(label, font=_font(18))
            d.text((cx - tw / 2, H - padB + 14), label, fill=mut, font=_font(18))
        # official result candle marker
        if i == n - 1:
            d.rectangle((cx - half - 10, padT - 6, cx + half + 10, H - padB + 4), outline=gold, width=3)
            label = "OFFICIAL RESULT"
            tw = d.textlength(label, font=_font(20, True))
            lx = max(padL, min(cx - tw / 2, W - padR - tw))
            d.rectangle((lx - 8, padT - 38, lx + tw + 8, padT - 14), fill=gold)
            d.text((lx, padT - 36), label, fill=(20, 20, 20), font=_font(20, True))

    # footer
    d.line((0, H - 66, W, H - 66), fill=grid, width=1)
    last = xs[-1]
    d.text((32, H - 46), f"Official candle OHLC:  O {last.open:.5f}   H {last.high:.5f}   L {last.low:.5f}   C {last.close:.5f}", fill=txt, font=_font(22))

    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()
