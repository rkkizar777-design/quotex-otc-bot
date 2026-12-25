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
    xs = [c for c in list(candles)[-7:] if c and float(getattr(c, "high", 0) or 0) > 0 and float(getattr(c, "low", 0) or 0) > 0]
    W, H = 1280, 720
    bg = (11, 17, 30)
    panel = (16, 24, 40)
    grid = (52, 66, 94)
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
    d.text((32 + sym_w + 34, 32), "M1  |  7 candles", fill=mut, font=_font(24))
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

    padL, padR, padT, padB = 120, 70, 170, 102
    # Tight Y-axis: strict visible high/low + small padding (4%), no huge fixed range.
    lo = min(float(c.low) for c in xs)
    hi = max(float(c.high) for c in xs)
    rng = hi - lo
    if rng <= 0:
        rng = max(abs(hi) * 0.0002, 1e-9)
    pad = rng * 0.04
    lo2, hi2 = lo - pad, hi + pad
    rng2 = max(hi2 - lo2, 1e-9)

    plot_h = H - padT - padB

    def y(v):
        # Real market proportion: linear price->pixel mapping from true visible range.
        return padT + (hi2 - float(v)) / rng2 * plot_h

    # grid / price labels (based on real visible range, no oversized auto-padding)
    for i in range(6):
        yy = padT + i * plot_h / 5
        d.line((padL, yy, W - padR, yy), fill=grid, width=1)
        val = hi2 - i * rng2 / 5
        d.text((12, yy - 10), f"{val:.5f}", fill=mut, font=_font(18))

    n = len(xs)
    slot = (W - padL - padR) / max(1, n)
    # Slim Quotex-like body with small gap (~12% of body width), even slot spacing.
    body_w = 36.0
    gap = body_w * 0.12
    bw = body_w / 2

    for i, c in enumerate(xs):
        cx = padL + slot * i + slot / 2
        o, h, l, cl = float(c.open), float(c.high), float(c.low), float(c.close)
        col = good if cl >= o else bad
        x0, x1 = cx - bw, cx + bw
        # True OHLC geometry: wick is exact high->low.
        wick_x = int(round(cx))
        d.line((wick_x, y(h), wick_x, y(l)), fill=col, width=2)
        # True OHLC geometry: body is exact open->close (no artificial min height).
        y_open = y(o)
        y_close = y(cl)
        y1, y2 = (y_open, y_close) if y_open <= y_close else (y_close, y_open)
        if abs(y2 - y1) < 0.5:
            # Doji: exact open==close level, no inflated fake body.
            dy = int(round(y_open))
            d.line((int(round(x0)), dy, int(round(x1)), dy), fill=col, width=2)
        else:
            d.rectangle((x0, y1, x1, y2), fill=col, outline=col)
        # time
        t = datetime.fromtimestamp(int(c.ts) - 60, tz=timezone.utc) + timedelta(hours=tz_offset_hours)
        d.text((cx - 28, H - padB + 14), t.strftime("%H:%M"), fill=mut, font=_font(20))
        # official result candle marker
        if i == n - 1:
            d.rectangle((cx - bw - 10, padT - 6, cx + bw + 10, H - padB + 4), outline=gold, width=3)
            label = "OFFICIAL RESULT"
            tw = d.textlength(label, font=_font(20, True))
            lx = max(padL, min(cx - tw / 2, W - padR - tw))
            d.rectangle((lx - 8, padT - 38, lx + tw + 8, padT - 14), fill=gold)
            d.text((lx, padT - 36), label, fill=(20, 20, 20), font=_font(20, True))

    # footer
    d.line((0, H - 66, W, H - 66), fill=grid, width=1)
    last = xs[-1]
    d.text((32, H - 46), f"Official candle OHLC:  O {float(last.open):.5f}   H {float(last.high):.5f}   L {float(last.low):.5f}   C {float(last.close):.5f}", fill=txt, font=_font(22))

    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()
