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
from .market import NY, is_open, news_is_fresh, utcnow
from .models import Article, Order, Position, Quote
from .sources import edgar, fda, trials, wires
from .sources.base import make_id
from .universe import candidates, universe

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
            try:
                articles = source.pull(self.env)
                ciks = self._ciks(source) if name == "edgar" else None
            except Exception as error:
                self.problem("source", f"{name}: {type(error).__name__}: {error}")
                continue
            for article in articles:
                if not self.ledger.known(article.id):
                    self._store(article, source, ciks)

    def _ciks(self, source: ModuleType) -> dict[int, str]:
        if not hasattr(self, "_cik_map"):
            self._cik_map = source.ticker_map(self.env)
        return self._cik_map

    def _store(self, article: Article, source: ModuleType, ciks: dict[int, str] | None) -> None:
        now = self.clock()
        symbols = candidates(article, ciks)
        if not news_is_fresh(article.published, now, self.config.limits.max_news_age_hours):
            status = "stale"
        elif not symbols:
            status = "ignored"
        else:
            status = "matched"
            try:
                article = article.model_copy(update={"body": source.full_text(article, self.env)})
                symbols = candidates(article, ciks) or symbols
                if garbled(article.body):
                    status = "failed"
                    self.problem("article", f"{article.url}: the text looks garbled, so not used")
                elif routine(article.source, article.body):
                    status = "routine"
            except Exception as error:
                self.problem("article", f"{article.url}: {type(error).__name__}")
        self.ledger.add_article(article.model_copy(update={"symbols": symbols}), status, now)

    # Claude, at most once per cycle

    def analyze(self) -> None:
        now, settings = self.clock(), self.config.analyst
        fresh = []
        for article in self.ledger.matched():
            if news_is_fresh(article.published, now, self.config.limits.max_news_age_hours):
                fresh.append(article)
            else:
                self.ledger.article_status(article.id, "stale")
        batch = fresh[:settings.max_articles]
        if not batch:
            return
        try:
            reply = self.ask(build_prompt(batch, settings), settings, self.env)
        except AnalystError as error:
            reply = Reply(error=str(error))
        self.ledger.add_usage(now, settings.model, reply.output is not None, reply.tokens_in,
                              reply.tokens_out, reply.cost)
        if reply.output is None:
            self.problem("analyst", reply.error or "no answer")
            for article in batch:
                self.ledger.article_failed(article.id)
            return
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
        if not is_open(self.clock()):
            return
        if (self.folder / "STOP").exists():
            if entries:
                self.ledger.event(self.clock(), "stopped", "no orders, including exits")
            return
        try:
            self.broker.reconcile(self.clock())
            self.exits()
            if entries:
                self.entries()
        except BrokerError as error:
            self.problem("broker", str(error))
        except Exception as error:
            self.problem("broker", f"unexpected {type(error).__name__}: {error}")

    def exits(self) -> None:
        positions = self.broker.positions()
        if not positions:
            return
        quotes = self.broker.quotes([p.symbol for p in positions])
        limits = self.config.limits
        for p in positions:
            now, q = self.clock(), quotes.get(p.symbol)
            if trouble := risk.quote_problem(q, p.tier, limits, now, check_spread=False):
                self.problem("exit check", f"{p.symbol}: {trouble}")
                continue
            why = risk.exit_reason(p, q, self.ledger.signals(since=p.opened), limits, now)
            if why:
                self._close(p, q, why)

    def _close(self, p: Position, q: Quote, why: str) -> None:
        now, side = self.clock(), "sell" if p.side == "long" else "cover"
        order = Order(client_id=make_id("order", f"{self.mode}|{p.symbol}|{p.opened}|{now}"),
                      symbol=p.symbol, side=side, qty=p.qty, tier=p.tier, reason=why)
        status = self.broker.submit(order, q, now)
        self.ledger.decide(now, self.mode, p.symbol, side, status == "filled", why)

    def _book(self, quotes: dict[str, Quote]) -> risk.Book:
        now = self.clock()
        account = self.broker.account(quotes, now)
        today = now.astimezone(NY).replace(hour=0, minute=0, second=0, microsecond=0)
        day_start = None
        bought = 0.0
        for row in self.ledger.rows("SELECT * FROM equity WHERE mode=? ORDER BY time", self.mode):
            earlier = datetime.fromisoformat(row["time"]) < today
            if earlier or day_start is None:
                day_start = row["value"]
        for f in self.ledger.fills(self.mode):
            if f["side"] == "buy" and datetime.fromisoformat(f["time"]) >= today:
                bought += f["price"] * f["qty"]
        peak = max(float(self.ledger.get(f"peak:{self.mode}") or 0), account.equity)
        self.ledger.set(f"peak:{self.mode}", str(peak))
        halt = self.ledger.get(f"halt:{self.mode}") or risk.halt_reason(
            account.equity, day_start or account.equity, peak, self.config.limits)
        if halt == "drawdown":
            self.ledger.set(f"halt:{self.mode}", halt)  # stays until `moonyz reset-halt`
        self.ledger.add_equity(now, self.mode, account.equity)
        return risk.Book(self.mode, account, self.broker.positions(), bought, halt)

    def entries(self) -> None:
        limits = self.config.limits
        pending = self.ledger.signals(status="pending")
        inverse = risk.broad_inverse(
            self.ledger.signals(since=self.clock() - timedelta(hours=24)), limits)
        wanted = {p.symbol for p in self.broker.positions()} | {s.symbol for s in pending}
        wanted |= {inverse} if inverse else set()
        quotes = self.broker.quotes(sorted(wanted)) if wanted else {}
        for s in pending:
            now = self.clock()
            verdict = risk.check_signal(s, quotes.get(s.symbol), self._book(quotes), limits, now)
            self.ledger.decide(now, self.mode, s.symbol, s.direction, verdict.approved,
                               verdict.reason, s.id)
            if verdict.approved:
                self._open(verdict, s.symbol, quotes[s.symbol], s.reason, s.id)
            if not verdict.retry:
                self.ledger.signal_status(s.id, "used" if verdict.approved else "rejected")
        if inverse:
            now = self.clock()
            verdict = risk.check_entry(inverse, "buy", quotes.get(inverse), self._book(quotes),
                                       limits, now)
            self.ledger.decide(now, self.mode, inverse, "broad bad news", verdict.approved,
                               verdict.reason)
            if verdict.approved:
                self._open(verdict, inverse, quotes[inverse], "broad bad news",
                           f"inverse|{now.astimezone(NY).date()}")
        self._book(quotes)  # leaves an up-to-date equity record

    def _open(self, verdict: risk.Decision, symbol: str, q: Quote, why: str, key: str) -> None:
        now = self.clock()
        slip = self.config.paper.slippage_pct / 100
        price = q.ask * (1 + slip) if verdict.side == "buy" else q.bid
        qty = math.floor(verdict.usd / price * 1e4) / 1e4
        if qty <= 0:
            return
        order = Order(client_id=make_id("order", f"{self.mode}|{key}|{symbol}|{verdict.side}"),
                      symbol=symbol, side=verdict.side, qty=qty, reason=why,
                      tier=universe()[symbol].tier,
                      signal_id=None if key.startswith("inverse|") else key)
        self.broker.submit(order, q, now)
