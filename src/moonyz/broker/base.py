from datetime import datetime
from typing import Protocol

from ..models import Account, Order, Position, Quote


class BrokerError(RuntimeError):
    """Anything that means the agent must not trade right now."""


class QuoteSource(Protocol):
    def quotes(self, symbols: list[str]) -> dict[str, Quote]: ...


class Broker(QuoteSource, Protocol):
    mode: str

    def reconcile(self, now: datetime) -> None:
        """Resolve orders with an unclear result, or raise BrokerError."""

    def positions(self) -> list[Position]: ...

    def account(self, quotes: dict[str, Quote], now: datetime) -> Account: ...

    def submit(self, order: Order, quote: Quote, now: datetime) -> str:
        """Place once and return the order's status. A repeated client_id does nothing."""
