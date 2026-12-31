"""Real orders. Every check here repeats one made earlier, on purpose."""
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol

from ..config import Limits
from ..ledger import Ledger
from ..market import is_open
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
        """Ours, as long as Robinhood holds exactly the same."""
        ours = self.ledger.positions(self.mode)
        theirs = {symbol: qty for symbol, qty in self.wire.positions().items() if abs(qty) > 1e-6}
        if {position.symbol for position in ours} != set(theirs) or any(
                abs(position.qty - theirs[position.symbol]) > 1e-4 for position in ours):
            raise BrokerError("Robinhood's positions do not match the ledger")
        return ours

    def reconcile(self, now: datetime) -> None:
        for record in self.ledger.unsettled_orders(self.mode):
            order = Order(**{field: record[field] for field in Order.model_fields})
            self._settle(order, record["broker_ref"], tries=1)

    def _settle(self, order: Order, ref: str | None, tries: int = 6) -> str:
        """Look up what became of an order, and record it. More than one try means it is new."""
        # A new order takes a moment to show up.
        just_placed = tries > 1
        outcome = self.wire.find(order, ref)
        while tries > 1 and outcome in ("open", "missing"):
            time.sleep(1)
            tries -= 1
            outcome = self.wire.find(order, ref)
        if outcome == "missing" and just_placed:
            raise BrokerError(f"{order.symbol} order is not listed yet")

        # Filled: a sale must have sold everything, or the ledger would be wrong.
        if isinstance(outcome, Fill):
            if order.side == "sell" and abs(outcome.qty - order.qty) > 1e-6:
                raise BrokerError(f"partial sale of {order.symbol} needs a manual check")
            with self.ledger.atomic():
                self.ledger.add_fill(outcome)
            return "filled"

        # Never happened, or still undecided.
        if outcome in ("cancelled", "missing"):
            self.ledger.order_status(order.client_id, "rejected")
            return "rejected"
        raise BrokerError(f"order for {order.symbol} is still open")

    def submit(self, order: Order, quote: Quote, now: datetime) -> str:
        # Repeat the safety checks, against what Robinhood says right now.
        self._require_unlocked()
        if not is_open(now):
            raise BrokerError("real orders are sent only in regular market hours")
        if order.side not in ("buy", "sell"):
            raise BrokerError("real short selling is not allowed")
        if order.side == "sell" and order.qty > self.wire.positions().get(order.symbol, 0) + 1e-9:
            raise BrokerError(f"refusing to sell more {order.symbol} than is held")
        if order.side == "buy" and \
                order.qty * quote.ask > self.limits.position_usd[order.tier] * 1.01:
            raise BrokerError(f"{order.symbol} order is over the size limit")

        # Record the order before it is sent, then let Robinhood check it.
        if not self.ledger.add_order(order, self.mode, now):
            return "duplicate"
        if problem := self.wire.review(order):
            self.ledger.order_status(order.client_id, "rejected")
            self.ledger.event(now, "review", f"{order.symbol}: {problem}")
            return "rejected"

        # Place it once. The user may have stopped trading in the meantime, so check again.
        self._require_unlocked()
        try:
            ref = self.wire.place(order)
        except Exception as error:
            # It may or may not have gone through. Never retry; the next run looks it up.
            self.ledger.order_status(order.client_id, "unknown")
            raise BrokerError(f"unclear result for {order.symbol} order") from error
        self.ledger.order_status(order.client_id, "open", ref)
        return self._settle(order, ref)
