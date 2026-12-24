from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


class PairSchedule:
    def __init__(self, root: str):
        self.root = root
        path = os.path.join(root, "config", "schedule_utc_plus_1.json")
        self.cfg = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.cfg = json.load(f)
            except Exception:
                self.cfg = {}
        self.tz = timezone(timedelta(hours=1))  # UTC+1
        self.always = set(self.cfg.get("always_open", []))
        self.windows = self.cfg.get("windows", {})

    def is_open(self, pair: str, ts_utc: int) -> bool:
        if not self.cfg:
            return True
        if pair in self.always:
            return True
        wins = self.windows.get(pair)
        if not wins:
            # unknown pair: fail closed so only configured OTC pairs can ever signal
            return False
        dt = datetime.fromtimestamp(int(ts_utc), tz=timezone.utc).astimezone(self.tz)
        day = DAYS[dt.weekday()]
        minute = dt.hour * 60 + dt.minute
        for w in wins:
            days = w.get("days", [])
            if day not in days:
                continue
            start = _hm(w.get("start", "00:00"))
            end = _hm(w.get("end", "23:59"))
            if start <= end:
                if start <= minute <= end:
                    return True
            else:
                # overnight window
                if minute >= start or minute <= end:
                    return True
        return False
