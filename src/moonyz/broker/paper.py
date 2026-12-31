"""Simulated orders against real quotes."""

from datetime import datetime

from ..config import Paper
from ..ledger import Ledger
from ..market import NY
from ..models import Account, Fill, Order, Position, Quote
from .base import BrokerError, QuoteSource


class PaperBroker:
    mode = "paper"

    def __init__(self, ledger: Ledger, source: QuoteSource, settings: Paper):
        self.ledger, self.source, self.settings = ledger, source, settings

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        return self.source.quotes(symbols)

    def reconcile(self, now: datetime) -> None:
        # Order and fill are written together, so there is never a half-finished paper order.
        if self.ledger.unsettled_orders(self.mode):
            raise BrokerError("paper ledger has an order without a result")

    def positions(self) -> list[Position]:
        return self.ledger.positions(self.mode)

    def account(self, quotes: dict[str, Quote], now: datetime) -> Account:
        """The long book only. Paper shorts are reported separately and never touch cash."""
        # Replay every fill to find the cash, and how much of it has settled.
        cash = settled = self.settings.starting_cash
        today = now.astimezone(NY).date()
        for fill in self.ledger.fills(self.mode):
            if fill["side"] == "buy":
                cash -= fill["price"] * fill["qty"] + fill["fee"]
                settled -= fill["price"] * fill["qty"] + fill["fee"]
            elif fill["side"] == "sell":
                proceeds = fill["price"] * fill["qty"] - fill["fee"]
                cash += proceeds
                if datetime.fromisoformat(fill["time"]).astimezone(NY).date() < today:
                    settled += proceeds  # sales settle the next trading day

        # Add what the open positions could be sold for.
        longs = [position for position in self.positions() if position.side == "long"]
        if missing := [held.symbol for held in longs if held.symbol not in quotes]:
            raise BrokerError(f"no quote for held positions: {', '.join(missing)}")
        value = sum(held.qty * quotes[held.symbol].bid for held in longs)
        return Account(equity=cash + value, settled_cash=max(settled, 0.0))

    def _borrow_fee(self, order: Order, now: datetime) -> float:
        """What borrowing the shares has cost by the time a short is closed."""
        shorts = (held for held in self.positions()
                  if held.symbol == order.symbol and held.side == "short")
        held = next(shorts, None)
        if held is None:
            return 0.0
        days = (now - held.opened).total_seconds() / 86400
        rate = self.settings.borrow_fee_annual_pct[order.tier] / 100
        return held.qty * held.entry_price * rate * days / 365

    def submit(self, order: Order, quote: Quote, now: datetime) -> str:
        # Fill at the worse side of the quote, plus some slippage.
        slippage = self.settings.slippage_pct / 100
        buying = order.side in ("buy", "cover")
        price = quote.ask * (1 + slippage) if buying else quote.bid * (1 - slippage)
        fee = self._borrow_fee(order, now) if order.side == "cover" else 0.0

        # The order and its fill are saved together.
        with self.ledger.atomic():
            if not self.ledger.add_order(order, self.mode, now):
                return "duplicate"
            self.ledger.add_fill(
                Fill(client_id=order.client_id, price=price, qty=order.qty, fee=fee, time=now)
            )
        return "filled"
