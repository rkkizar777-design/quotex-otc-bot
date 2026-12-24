"""All-currency-pairs manager: starter catalog + live auto-discovery, currency-only filter."""
from __future__ import annotations

import json
import os
import re
from typing import Iterable, List

FIAT = frozenset({
    "EUR", "USD", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD",
    "SEK", "NOK", "DKK", "PLN", "TRY", "ZAR", "MXN", "SGD",
    "HKD", "CNH", "CNY", "INR", "BRL", "ILS", "CZK", "HUF",
    "RON", "BGN", "HRK", "ISK", "PHP", "THB", "IDR", "MYR",
    "KRW", "TWD", "AED", "SAR", "EGP", "NGN", "KES", "ARS", "CLP", "COP", "PEN",
    "DZD", "BDT", "PKR",
})


def normalize_pair(raw: str) -> str:
    """Strip broker decorations, keep canonical CODE1CODE2_otc form."""
    s = str(raw).strip()
    otc = bool(re.search(r"otc", s, re.I))
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
    s = re.sub(r"[^A-Za-z]", "", s)
    s = re.sub(r"otcq?$", "", s, flags=re.I)   # handles -OTC, -OTCq, _otc
    if len(s) == 6:
        code = s.upper()
        return f"{code}_otc" if otc else code
    return ""


def is_currency_pair(raw: str) -> bool:
    """True only for fiat FX pairs; rejects crypto, gold/silver and indices."""
    s = str(raw).strip()
    if re.search(r"\b(BTC|ETH|LTC|XRP|BCH|ADA|DOGE|XAU|XAG|GOLD|SILVER|US30|NAS100|NASDAQ|SPX|GER40|UK100|DJI)\b", s, re.I):
        return False
    core = normalize_pair(s)
    if len(core) != 10 or not core.endswith("_otc"):
        return False
    code = core[:6]
    a, b = code[:3], code[3:]
    return a in FIAT and b in FIAT and a != b


class PairManager:
    is_currency_pair = staticmethod(is_currency_pair)

    def __init__(self, path: str, default_payout: float = 85, default_expiry: int = 60):
        self.path = path
        self.default_payout = float(default_payout)
        self.default_expiry = int(default_expiry)
        self.payouts: dict[str, float] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            self.default_payout = float(d.get("default_payout", self.default_payout))
            self.default_expiry = int(d.get("default_expiry_seconds", self.default_expiry))
            self.payouts = {str(k): float(v) for k, v in (d.get("payouts") or {}).items()}
            self.pairs: List[str] = [str(p) for p in (d.get("pairs") or [])]
        else:
            self.pairs = []
        self.pairs = list(dict.fromkeys(normalize_pair(p) for p in self.pairs if is_currency_pair(p)))

    def discover(self, names: Iterable[str]) -> List[str]:
        """Merge every CURRENCY pair published by the feed; returns NEW pairs."""
        new = []
        for raw in names:
            name = normalize_pair(raw)
            if not name or not is_currency_pair(name) or name in self.pairs:
                continue
            self.pairs.append(name)
            new.append(name)
        if new:
            self.save()
        return new

    def payout(self, pair: str) -> float:
        return self.payouts.get(pair, self.default_payout)

    def set_payout(self, pair: str, payout: float) -> None:
        self.payouts[pair] = float(payout)

    def expiry(self) -> int:
        return self.default_expiry

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        d = {
            "_note": "Currency pairs only. Auto-discovered from the authorized live feed.",
            "default_payout": self.default_payout,
            "default_expiry_seconds": self.default_expiry,
            "payouts": self.payouts,
            "pairs": self.pairs,
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
        os.replace(tmp, self.path)
