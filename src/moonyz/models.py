from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .config import Tier

Direction = Literal["up", "down", "neutral"]
Side = Literal["buy", "sell", "short", "cover"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Article(Frozen):
    id: str
    source: str
    url: str
    title: str
    body: str = ""
    published: datetime
    symbols: tuple[str, ...] = ()
    cik: int | None = None  # EDGAR only


class Signal(Frozen):
    id: str
    article_id: str
    symbol: str
    direction: Direction
    confidence: float
    horizon_days: int
    quote: str
    reason: str
    published: datetime


class Quote(Frozen):
    symbol: str
    bid: float
    ask: float
    time: datetime
    halted: bool = False

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / ((self.ask + self.bid) / 2) * 100


class Position(Frozen):
    symbol: str
    side: Literal["long", "short"]
    tier: Tier
    qty: float
    entry_price: float
    opened: datetime


class Account(Frozen):
    equity: float
    settled_cash: float


class Order(Frozen):
    client_id: str
    symbol: str
    side: Side
    qty: float
    tier: Tier
    reason: str
    signal_id: str | None = None


class Fill(Frozen):
    client_id: str
    price: float
    qty: float
    fee: float
    time: datetime
