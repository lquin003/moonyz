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
        cash = settled = self.settings.starting_cash
        today = now.astimezone(NY).date()
        for f in self.ledger.fills(self.mode):
            if f["side"] == "buy":
                cash -= f["price"] * f["qty"] + f["fee"]
                settled -= f["price"] * f["qty"] + f["fee"]
            elif f["side"] == "sell":
                proceeds = f["price"] * f["qty"] - f["fee"]
                cash += proceeds
                if datetime.fromisoformat(f["time"]).astimezone(NY).date() < today:
                    settled += proceeds  # sales settle the next trading day
        longs = [p for p in self.positions() if p.side == "long"]
        if missing := [p.symbol for p in longs if p.symbol not in quotes]:
            raise BrokerError(f"no quote for held positions: {', '.join(missing)}")
        value = sum(p.qty * quotes[p.symbol].bid for p in longs)
        return Account(equity=cash + value, settled_cash=max(settled, 0.0))

    def submit(self, order: Order, quote: Quote, now: datetime) -> str:
        slip = self.settings.slippage_pct / 100
        buying = order.side in ("buy", "cover")
        price = quote.ask * (1 + slip) if buying else quote.bid * (1 - slip)
        fee = 0.0
        if order.side == "cover":
            held = next(
                (p for p in self.positions() if p.symbol == order.symbol and p.side == "short"),
                None,
            )
            if held:
                days = (now - held.opened).total_seconds() / 86400
                rate = self.settings.borrow_fee_annual_pct[order.tier] / 100
                fee = held.qty * held.entry_price * rate * days / 365
        with self.ledger.atomic():
            if not self.ledger.add_order(order, self.mode, now):
                return "duplicate"
            self.ledger.add_fill(
                Fill(client_id=order.client_id, price=price, qty=order.qty, fee=fee, time=now)
            )
        return "filled"
