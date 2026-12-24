"""Signal + adaptive learning engine.

Logic guarantees:
  - Causal: a signal is emitted at the CLOSE of candle t for expiry t+N.
  - No lookahead: features use hist[:i+1] only; outcomes are read at t+N.
  - Continuous learning: EVERY completed window is labeled and fed to the
    online model (not only emitted signals), so weights genuinely adapt.
  - Honest gating: a signal is emitted only if model confidence beats the
    payout breakeven 1/(1+payout/100) plus a safety margin.
  - No trade execution: this engine emits signals and logs outcomes only.
"""
from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .candles import Candle, CandleStore
from .features import MIN_CANDLES, feature_vector
from .model import OnlineModel
from .pairing import PairManager

SIGNAL_FIELDS = ("ts", "pair", "direction", "confidence", "breakeven", "payout", "expiry", "entry_close", "target_ts", "won", "model_updates")
OUTCOME_FIELDS = ("ts", "pair", "target_ts", "label", "entry_close", "exit_close", "was_signal")


@dataclass
class Pending:
    pair: str
    ts: int
    target_ts: int
    entry_close: float
    features: List[float]
    payout: float
    expiry: int
    is_signal: bool = False
    direction: int = 0          # 1=UP, 0=DOWN
    confidence: float = 0.0
    breakeven: float = 0.5


class SignalEngine:
    def __init__(self, cfg: dict, model: Optional[OnlineModel] = None):
        self.cfg = cfg
        self.store = CandleStore(cfg["data_dir"])
        self.pairs = PairManager(cfg["pairs_file"], cfg["default_payout"], cfg["expiry_seconds"])
        self.model = model or OnlineModel(lr=float(cfg["model_lr"]), l2=float(cfg["model_l2"]))
        self.min_history = int(cfg.get("min_history", MIN_CANDLES))
        self.edge_margin = float(cfg.get("edge_margin", 0.02))
        self.min_payout = float(cfg.get("min_payout", 80))
        self.pending: List[Pending] = []
        self.signals_sent = 0
        self.signals_won = 0
        self.recent_signal_results: List[int] = []
        self.warmup = int(cfg.get("warmup_updates", 400))
        self.guard_min = int(cfg.get("guard_min_signals", 60))
        self.guard_window = int(cfg.get("guard_window", 100))
        self.guard_margin = float(cfg.get("guard_margin", 0.0))
        self.probe_every = int(cfg.get("probe_every_updates", 150))
        self.last_probe_updates = 0
        self.gate_open = True
        self.outcomes = 0
        self.updates = 0
        self.last_weights_save = self.model.updates
        self._signal_file = cfg["signal_log"]
        self._outcome_file = cfg["outcome_log"]
        self._weights_path = os.path.join(cfg["weights_dir"], "weights.json")
        self.on_signal: Optional[Callable[[dict], None]] = None
        self._ensure_logs()

    def _ensure_logs(self) -> None:
        for path, fields in ((self._signal_file, SIGNAL_FIELDS), (self._outcome_file, OUTCOME_FIELDS)):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            if not os.path.exists(path):
                with open(path, "w", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=fields).writeheader()

    def _append_row(self, path: str, fields: tuple, row: dict) -> None:
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writerow({k: row.get(k, "") for k in fields})

    def _edge_ok(self, payout: float) -> bool:
        """Trailing-edge gate with periodic probing so a bad regime never locks it forever."""
        if self.model.updates < self.warmup:
            return False   # learn silently first; do not send untrained signals
        if len(self.recent_signal_results) < self.guard_min:
            self.gate_open = True
            return True
        recent = self.recent_signal_results[-self.guard_window:]
        win_rate = sum(recent) / len(recent)
        good = win_rate >= 1.0 / (1.0 + payout / 100.0) + self.guard_margin
        if good:
            self.gate_open = True
            return True
        if self.gate_open:
            self.last_probe_updates = self.model.updates   # start cooldown from closure
        self.gate_open = False
        # training NEVER stops; periodically allow a small probe batch to test for recovered edge
        if self.model.updates - self.last_probe_updates >= self.probe_every:
            self.last_probe_updates = self.model.updates
            self.gate_open = True
            return True
        return False

    def stats(self) -> dict:
        wr = self.signals_won / self.signals_sent if self.signals_sent else 0.0
        payout = self.pairs.default_payout
        breakeven = 1.0 / (1.0 + payout / 100.0)
        recent_wr = (sum(self.recent_signal_results[-self.guard_window:]) /
                     len(self.recent_signal_results[-self.guard_window:])) if self.recent_signal_results else 0.0
        return {
            "candles_stored": sum(len(h) for h in self.store.iter_all()),
            "pairs": len(self.pairs.pairs),
            "outcomes_learned": self.outcomes,
            "model_updates": self.model.updates,
            "signals_sent": self.signals_sent,
            "signals_won": self.signals_won,
            "win_rate": round(wr, 4),
            "recent_win_rate": round(recent_wr, 4),
            "edge_gate_open": self._edge_ok(payout),
            "calibration_slope": round(self.model.cal_a, 3),
            "breakeven": round(breakeven, 4),
            "expectancy_per_stake": round(wr * (payout / 100.0) - (1 - wr), 4),
        }

    def save_weights(self, snapshot: bool = False) -> None:
        self.model.save(self._weights_path)
        if snapshot:
            os.makedirs(self.cfg["weights_dir"], exist_ok=True)
            self.model.save(os.path.join(self.cfg["weights_dir"], f"v{self.model.updates:06d}.json"))
        self.last_weights_save = self.model.updates

    def load_weights(self) -> bool:
        if os.path.exists(self._weights_path):
            self.model = OnlineModel.load(self._weights_path)
            return True
        return False

    def _resolve(self, candle: Candle) -> None:
        remaining: List[Pending] = []
        for p in self.pending:
            if p.pair != candle.pair or candle.ts < p.target_ts:
                remaining.append(p)
                continue
            label = 1 if candle.close > p.entry_close else 0
            # Online learning on EVERY resolved window (causal, no lookahead)
            self.model.update(p.features, label)
            self.outcomes += 1
            self.updates += 1
            self._append_row(self._outcome_file, OUTCOME_FIELDS, {
                "ts": p.ts, "pair": p.pair, "target_ts": p.target_ts,
                "label": label, "entry_close": p.entry_close,
                "exit_close": candle.close, "was_signal": int(p.is_signal),
            })
            if p.is_signal:
                won = int(label == p.direction)
                self.signals_sent += 1
                self.signals_won += won
                self.recent_signal_results.append(won)
                if len(self.recent_signal_results) > self.guard_window * 2:
                    self.recent_signal_results = self.recent_signal_results[-self.guard_window:]
                self._append_row(self._signal_file, SIGNAL_FIELDS, {
                    "ts": p.ts, "pair": p.pair,
                    "direction": "UP" if p.direction else "DOWN",
                    "confidence": round(p.confidence, 4),
                    "breakeven": round(p.breakeven, 4),
                    "payout": p.payout, "expiry": p.expiry,
                    "entry_close": p.entry_close, "target_ts": p.target_ts,
                    "won": won, "model_updates": self.model.updates,
                })
            if self.model.updates - self.last_weights_save >= int(self.cfg.get("save_every_updates", 200)):
                self.save_weights(snapshot=True)
        self.pending = remaining

    def on_candle(self, candle: Candle) -> Optional[dict]:
        """Process one closed CURRENCY candle. Returns an emitted signal dict or None."""
        if not self.pairs.is_currency_pair(candle.pair):
            return None
        self.pairs.discover([candle.pair])
        self.store.append(candle)
        self._resolve(candle)

        hist = self.store.history(candle.pair)
        if len(hist) < self.min_history:
            return None
        x = feature_vector(hist)
        if x is None:
            return None

        payout = self.pairs.payout(candle.pair)
        expiry = self.pairs.expiry()
        p_up = self.model.predict(x)
        be = 1.0 / (1.0 + payout / 100.0)
        threshold = be + self.edge_margin

        emitted = None
        if payout >= self.min_payout and self._edge_ok(payout):
            if p_up >= threshold:
                emitted = {"ts": candle.ts, "pair": candle.pair, "direction": 1,
                           "confidence": p_up, "breakeven": be, "payout": payout, "expiry": expiry}
            elif (1.0 - p_up) >= threshold:
                emitted = {"ts": candle.ts, "pair": candle.pair, "direction": 0,
                           "confidence": 1.0 - p_up, "breakeven": be, "payout": payout, "expiry": expiry}

        self.pending.append(Pending(
            pair=candle.pair, ts=candle.ts, target_ts=candle.ts + expiry,
            entry_close=candle.close, features=x, payout=payout, expiry=expiry,
            is_signal=bool(emitted),
            direction=emitted["direction"] if emitted else 0,
            confidence=emitted["confidence"] if emitted else 0.0,
            breakeven=be,
        ))
        if emitted and self.on_signal:
            self.on_signal(emitted)
        return emitted
