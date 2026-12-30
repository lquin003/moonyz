"""One hourly cycle."""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType

from . import risk
from .analyst import AnalystError, Ask, Reply, ask_claude, build_prompt, validate
from .broker.base import Broker, BrokerError
from .condense import garbled, routine
from .config import Config
from .ledger import Ledger
from .market import NY, in_after_hours, is_open, news_is_fresh, utcnow
from .models import Article, Order, Position, Quote, Signal
from .sources import edgar, fda, trials, wires
from .sources.base import make_id
from .universe import candidates, universe

# Where news comes from. Each module has `pull` and `full_text`.
SOURCES: dict[str, ModuleType] = {"edgar": edgar, "wires": wires, "fda": fda, "trials": trials}


@dataclass
class Agent:
    config: Config
    ledger: Ledger
    broker: Broker
    folder: Path
    env: dict[str, str]
    sources: Mapping[str, ModuleType] = None
    ask: Ask = ask_claude
    clock: Callable[[], datetime] = utcnow

    def __post_init__(self):
        if self.sources is None:
            self.sources = SOURCES
        self.failed = False

    @property
    def mode(self) -> str:
        return self.broker.mode

    def problem(self, kind: str, detail: str) -> None:
        self.failed = True
        self.ledger.event(self.clock(), kind, detail[:500])

    # The cycle

    def cycle(self) -> bool:
        """Returns True if nothing went wrong. Exits run before news so a feed can't delay them."""
        self.failed = False
        self.trade(entries=False)
        self.gather()
        self.analyze()
        self.trade(entries=True)
        return not self.failed

    # News

    def gather(self) -> None:
        for name, source in self.sources.items():
            self._gather_from(name, source)

    def _gather_from(self, name: str, source: ModuleType) -> None:
        """Store what one source has that is new. A broken source does not stop the others."""
        # Only the SEC feed needs a list of company numbers.
        try:
            articles = source.pull(self.env)
            ciks = self._ciks(source) if name == "edgar" else None
        except Exception as error:
            self.problem("source", f"{name}: {type(error).__name__}: {error}")
            return

        # Everything new is saved, including what is ignored, so it is looked at only once.
        for article in articles:
            if not self.ledger.known(article.id):
                self._store(article, source, ciks)

    def _ciks(self, source: ModuleType) -> dict[int, str]:
        """SEC company numbers and their tickers, fetched once per run."""
        if not hasattr(self, "_cik_map"):
            self._cik_map = source.ticker_map(self.env)
        return self._cik_map

    def _store(self, article: Article, source: ModuleType, ciks: dict[int, str] | None) -> None:
        now = self.clock()
        symbols = candidates(article, ciks)

        # Only fresh news about a listed ticker is worth fetching in full.
        if not news_is_fresh(article.published, now, self.config.limits.max_news_age_hours):
            status = "stale"
        elif not symbols:
            status = "ignored"
        else:
            status = "matched"
            try:
                article = article.model_copy(update={"body": source.full_text(article, self.env)})
                symbols = candidates(article, ciks) or symbols

                # Leave out text that Claude could not use.
                if garbled(article.body):
                    status = "failed"
                    self.problem("article", f"{article.url}: the text looks garbled, so not used")
                elif routine(article.source, article.body):
                    status = "routine"
            except Exception as error:
                self.problem("article", f"{article.url}: {type(error).__name__}")
        self.ledger.add_article(article.model_copy(update={"symbols": symbols}), status, now)

    # Claude, at most once per cycle

    def _fresh_articles(self, now: datetime) -> list[Article]:
        """Articles waiting for Claude. Those that have become too old are marked and left out."""
        fresh = []
        for article in self.ledger.matched():
            if news_is_fresh(article.published, now, self.config.limits.max_news_age_hours):
                fresh.append(article)
            else:
                self.ledger.article_status(article.id, "stale")
        return fresh

    def analyze(self) -> None:
        now, settings = self.clock(), self.config.analyst
        batch = self._fresh_articles(now)[:settings.max_articles]
        if not batch:
            return

        # The one Claude call of this cycle.
        try:
            reply = self.ask(build_prompt(batch, settings), settings, self.env)
        except AnalystError as error:
            reply = Reply(error=str(error))
        self.ledger.add_usage(now, settings.model, reply.output is not None, reply.tokens_in,
                              reply.tokens_out, reply.cost)

        # Without an answer, the articles are tried again next hour, up to a limit.
        if reply.output is None:
            self.problem("analyst", reply.error or "no answer")
            for article in batch:
                self.ledger.article_failed(article.id)
            return

        # Save the signals that hold up, all together or not at all.
        signals, rejects = validate(reply.output, batch,
                                    self.config.limits.max_event_age_sessions)
        with self.ledger.atomic():
            for signal in signals:
                self.ledger.add_signal(signal, now)
            for article in batch:
                self.ledger.article_status(article.id, "analyzed")
            for reject in rejects:
                self.ledger.event(now, "signal rejected", reject)

    # Trading

    def trade(self, entries: bool) -> None:
        # Outside regular hours only simulated trades can be opened, and nothing is closed.
        regular = is_open(self.clock())
        if not regular and not (entries and self._after_hours()):
            return

        # Nothing happens while the user has stopped trading.
        if (self.folder / "STOP").exists():
            if entries:
                self.ledger.event(self.clock(), "stopped", "no orders, including exits")
            return

        # Any failure ends trading for this cycle.
        try:
            self.broker.reconcile(self.clock())
            if regular:
                self.exits()
            if entries:
                self.entries(regular)
        except BrokerError as error:
            self.problem("broker", str(error))
        except Exception as error:
            self.problem("broker", f"unexpected {type(error).__name__}: {error}")

    def _after_hours(self) -> bool:
        """Whether new trades may be considered now, outside regular hours."""
        return (self.config.after_hours.enabled and self.mode == "paper"
                and in_after_hours(self.clock()))

    def exits(self) -> None:
        positions = self.broker.positions()
        if not positions:
            return
        quotes = self.broker.quotes([position.symbol for position in positions])
        limits = self.config.limits
        for position in positions:
            now, quote = self.clock(), quotes.get(position.symbol)

            # Never act on a missing or old price. A wide spread does not block an exit.
            trouble = risk.quote_problem(quote, position.tier, limits, now, check_spread=False)
            if trouble:
                self.problem("exit check", f"{position.symbol}: {trouble}")
                continue

            why = risk.exit_reason(position, quote, self.ledger.signals(since=position.opened),
                                   limits, now)
            if why:
                self._close(position, quote, why)

    def _close(self, position: Position, quote: Quote, why: str) -> None:
        now, side = self.clock(), "sell" if position.side == "long" else "cover"
        order_key = f"{self.mode}|{position.symbol}|{position.opened}|{now}"
        order = Order(client_id=make_id("order", order_key), symbol=position.symbol, side=side,
                      qty=position.qty, tier=position.tier, reason=why)
        status = self.broker.submit(order, quote, now)
        self.ledger.decide(now, self.mode, position.symbol, side, status == "filled", why)

    def _day_start_equity(self, today: datetime) -> float | None:
        """The last value recorded before today, or today's first if there is none."""
        records = self.ledger.rows("SELECT * FROM equity WHERE mode=? ORDER BY time", self.mode)
        earlier = [record["value"] for record in records
                   if datetime.fromisoformat(record["time"]) < today]
        if earlier:
            return earlier[-1]
        return records[0]["value"] if records else None

    def _bought_since(self, today: datetime) -> float:
        """Dollars spent on buys so far today."""
        bought = 0.0
        for fill in self.ledger.fills(self.mode):
            if fill["side"] == "buy" and datetime.fromisoformat(fill["time"]) >= today:
                bought += fill["price"] * fill["qty"]
        return bought

    def _book(self, quotes: dict[str, Quote]) -> risk.Book:
        now = self.clock()
        account = self.broker.account(quotes, now)
        today = now.astimezone(NY).replace(hour=0, minute=0, second=0, microsecond=0)
        day_start = self._day_start_equity(today)

        # The highest value so far, which the drawdown limit is measured from. Prices outside regular
        # hours can be far off, so they never change it, set a lasting halt or enter the record.
        regular = is_open(now)
        peak = max(float(self.ledger.get(f"peak:{self.mode}") or 0), account.equity)
        if regular:
            self.ledger.set(f"peak:{self.mode}", str(peak))

        # A halt that was saved earlier outranks a new check.
        halt = self.ledger.get(f"halt:{self.mode}") or risk.halt_reason(
            account.equity, day_start or account.equity, peak, self.config.limits)
        if halt == "drawdown" and regular:
            self.ledger.set(f"halt:{self.mode}", halt)  # stays until `moonyz reset-halt`

        if regular:
            self.ledger.add_equity(now, self.mode, account.equity)
        return risk.Book(self.mode, account, self.broker.positions(), self._bought_since(today),
                         halt)

    def entries(self, regular: bool = True) -> None:
        # Look at the new signals, and at whether bad news is broad enough to buy an inverse fund.
        limits = self.config.limits
        pending = self.ledger.signals(status="pending")
        inverse = risk.broad_inverse(
            self.ledger.signals(since=self.clock() - timedelta(hours=24)), limits) \
            if regular else None

        # One request for every quote needed, including those for positions already held.
        wanted = {position.symbol for position in self.broker.positions()}
        wanted |= {signal.symbol for signal in pending}
        wanted |= {inverse} if inverse else set()
        quotes = self.broker.quotes(sorted(wanted)) if wanted else {}

        for signal in pending:
            self._act_on_signal(signal, quotes, regular)
        if inverse:
            self._buy_inverse(inverse, quotes)
        self._book(quotes)  # leaves an up-to-date equity record

    def _act_on_signal(self, signal: Signal, quotes: dict[str, Quote], regular: bool) -> None:
        now, settings = self.clock(), self.config
        facts = (signal, quotes.get(signal.symbol), self._book(quotes), settings.limits)
        verdict = risk.check_signal(*facts, now) if regular else risk.check_after_hours(
            *facts, settings.after_hours, settings.paper, now)
        self.ledger.decide(now, self.mode, signal.symbol, signal.direction, verdict.approved,
                           verdict.reason, signal.id)
        if verdict.approved:
            self._open(verdict, signal.symbol, quotes[signal.symbol], signal.reason, signal.id)
        # A signal is used once, unless only the quote stood in the way.
        if not verdict.retry:
            self.ledger.signal_status(signal.id, "used" if verdict.approved else "rejected")

    def _buy_inverse(self, symbol: str, quotes: dict[str, Quote]) -> None:
        now = self.clock()
        verdict = risk.check_entry(symbol, "buy", quotes.get(symbol), self._book(quotes),
                                   self.config.limits, now)
        self.ledger.decide(now, self.mode, symbol, "broad bad news", verdict.approved,
                           verdict.reason)
        if verdict.approved:
            # The key holds the date, so this can happen only once a day.
            self._open(verdict, symbol, quotes[symbol], "broad bad news",
                       f"inverse|{now.astimezone(NY).date()}")

    def _open(self, verdict: risk.Decision, symbol: str, quote: Quote, why: str,
              key: str) -> None:
        now = self.clock()

        # Turn dollars into shares at the price we expect to pay, rounded down.
        slippage = self.config.paper.slippage_pct / 100
        price = quote.ask * (1 + slippage) if verdict.side == "buy" else quote.bid
        qty = math.floor(verdict.usd / price * 1e4) / 1e4
        if qty <= 0:
            return

        # The order ID comes from the signal, so a repeated signal cannot trade twice.
        order = Order(client_id=make_id("order", f"{self.mode}|{key}|{symbol}|{verdict.side}"),
                      symbol=symbol, side=verdict.side, qty=qty, reason=why,
                      tier=universe()[symbol].tier,
                      signal_id=None if key.startswith("inverse|") else key)
        self.broker.submit(order, quote, now)
