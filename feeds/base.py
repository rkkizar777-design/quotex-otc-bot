"""Feed interface: anything that delivers Candle objects to the engine."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Iterable, List

from core.candles import Candle


class CandleFeed(ABC):
    @abstractmethod
    def list_pairs(self) -> List[str]:
        """All pairs this feed can provide."""

    @abstractmethod
    def run(self, on_candle: Callable[[Candle], None]) -> None:
        """Deliver candles until stopped."""

    def close(self) -> None:
        pass


class IterableFeed(CandleFeed):
    def __init__(self, candles: Iterable[Candle]):
        self._candles = list(candles)

    def list_pairs(self) -> List[str]:
        return sorted({c.pair for c in self._candles})

    def run(self, on_candle: Callable[[Candle], None]) -> None:
        for c in self._candles:
            on_candle(c)

    def __iter__(self):
        return iter(self._candles)
