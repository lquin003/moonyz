"""Real orders. Every check here repeats one made earlier, on purpose."""
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol

from ..config import Limits
from ..ledger import Ledger
from ..models import Account, Fill, Order, Position, Quote
from .base import BrokerError


class Wire(Protocol):
    def quotes(self, symbols: list[str]) -> dict[str, Quote]: ...
    def positions(self) -> dict[str, float]: ...
    def account(self) -> Account: ...
    def review(self, order: Order) -> str | None: ...  # a problem, or None
    def place(self, order: Order) -> str | None: ...  # Robinhood's order reference, if known
    def find(self, order: Order, ref: str | None) -> Fill | str: ...
    # find returns a Fill, or "open", "cancelled" or "missing"


class LiveBroker:
    mode = "live"

    def __init__(self, ledger: Ledger, wire: Wire, limits: Limits, folder: Path):
        self.ledger, self.wire, self.limits, self.folder = ledger, wire, limits, folder

    def _require_unlocked(self) -> None:
        if not (self.folder / "LIVE_UNLOCKED").exists():
            raise BrokerError("live trading is locked")
        if (self.folder / "STOP").exists():
            raise BrokerError("trading is stopped")

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        return self.wire.quotes(symbols)

    def account(self, quotes: dict[str, Quote], now: datetime) -> Account:
        return self.wire.account()

    def positions(self) -> list[Position]:
        ours = self.ledger.positions(self.mode)
        theirs = {s: q for s, q in self.wire.positions().items() if abs(q) > 1e-6}
        if {p.symbol for p in ours} != set(theirs) or any(
                abs(p.qty - theirs[p.symbol]) > 1e-4 for p in ours):
            raise BrokerError("Robinhood's positions do not match the ledger")
        return ours

    def reconcile(self, now: datetime) -> None:
        for row in self.ledger.unsettled_orders(self.mode):
            order = Order(**{k: row[k] for k in Order.model_fields})
            self._settle(order, row["broker_ref"], tries=1)

    def _settle(self, order: Order, ref: str | None, tries: int = 6) -> str:
        just_placed = tries > 1
        found = self.wire.find(order, ref)
        while tries > 1 and found in ("open", "missing"):  # a new order takes a moment
            time.sleep(1)
            tries -= 1
            found = self.wire.find(order, ref)
        if found == "missing" and just_placed:
            raise BrokerError(f"{order.symbol} order is not listed yet")
        if isinstance(found, Fill):
            if order.side == "sell" and abs(found.qty - order.qty) > 1e-6:
                raise BrokerError(f"partial sale of {order.symbol} needs a manual check")
            with self.ledger.atomic():
                self.ledger.add_fill(found)
            return "filled"
        if found in ("cancelled", "missing"):
            self.ledger.order_status(order.client_id, "rejected")
            return "rejected"
        raise BrokerError(f"order for {order.symbol} is still open")

    def submit(self, order: Order, quote: Quote, now: datetime) -> str:
        self._require_unlocked()
        if order.side not in ("buy", "sell"):
            raise BrokerError("real short selling is not allowed")
        if order.side == "sell" and order.qty > self.wire.positions().get(order.symbol, 0) + 1e-9:
            raise BrokerError(f"refusing to sell more {order.symbol} than is held")
        if order.side == "buy" and \
                order.qty * quote.ask > self.limits.position_usd[order.tier] * 1.01:
            raise BrokerError(f"{order.symbol} order is over the size limit")
        if not self.ledger.add_order(order, self.mode, now):
            return "duplicate"
        if problem := self.wire.review(order):
            self.ledger.order_status(order.client_id, "rejected")
            self.ledger.event(now, "review", f"{order.symbol}: {problem}")
            return "rejected"
        self._require_unlocked()
        try:
            ref = self.wire.place(order)
        except Exception as error:
            # It may or may not have gone through. Never retry; the next run looks it up.
            self.ledger.order_status(order.client_id, "unknown")
            raise BrokerError(f"unclear result for {order.symbol} order") from error
        self.ledger.order_status(order.client_id, "open", ref)
        return self._settle(order, ref)
