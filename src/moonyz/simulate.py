"""Replays recommendations against hourly prices. Pure, and separate from the paper ledger."""
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import chain

from .market import NY, next_session, sessions_between
from .rubric import Bar, Profile, Recommendation, Rubric, refusal


@dataclass
class Trade:
    """One simulated trade, open or closed."""

    rec: Recommendation
    side: str
    usd: float
    qty: float
    entry_price: float
    opened: datetime
    target_pct: float
    closed: datetime | None = None
    exit_price: float | None = None  # the latest price while the trade is open
    why: str = "still open"
    fee: float = 0.0

    @property
    def sign(self) -> int:
        return 1 if self.side == "long" else -1

    @property
    def profit(self) -> float:
        return self.sign * (self.exit_price - self.entry_price) * self.qty - self.fee

    @property
    def change_pct(self) -> float:
        return self.sign * (self.exit_price / self.entry_price - 1) * 100


@dataclass
class Result:
    trades: list[Trade]
    skipped: dict[str, str]          # recommendation id -> reason
    equity: list[tuple[str, float]]  # day, account value at the close


def _exit(trade: Trade, now: datetime, change: float, profile: Profile,
          news: list[Recommendation]) -> str | None:
    """Why this trade should be closed now, if it should. `news` is all news about its ticker."""
    # The price has moved far enough, one way or the other.
    if change <= -profile.stop_pct[trade.rec.tier]:
        return "stop-loss"
    if change >= trade.target_pct:
        return "target reached"

    # Something newer contradicts the reason for the trade.
    contradicted = any(
        rec.sign != trade.sign and rec.direction != "neutral"
        and rec.confidence >= profile.min_confidence and trade.opened < rec.seen <= now
        for rec in news)
    if contradicted:
        return "news the other way"

    # The time in which the move was expected has passed.
    held = sessions_between(trade.opened.astimezone(NY).date(), now.astimezone(NY).date())
    if held >= min(profile.max_hold_days, trade.rec.horizon_days):
        return "time up"
    return None


def borrow_fee(usd: float, tier: str, start: datetime, end: datetime,
                borrow_pct: dict[str, float]) -> float:
    """What it costs to borrow the shares of a short, from a yearly rate in percent."""
    days = (end - start).total_seconds() / 86400
    return usd * borrow_pct.get(tier, 0) / 100 * days / 365


@dataclass
class _Account:
    """One profile's simulated money and trades, moved forward one hour at a time."""

    profile: Profile
    rubric: Rubric
    starting_cash: float
    borrow_pct: dict[str, float]
    prices: dict[str, dict[datetime, Bar]]  # ticker -> hour -> price
    news: dict[str, list[Recommendation]]   # ticker -> everything known about it
    trades: list[Trade] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)

    def _still_open(self) -> list[Trade]:
        return [trade for trade in self.trades if trade.closed is None]

    def _free_cash(self, today: date) -> float:
        """Cash not tied up in trades. Money from a sale is free from the next day on."""
        in_use = sum(trade.usd for trade in self._still_open())
        returned = sum(
            trade.profit if trade.closed.astimezone(NY).date() < today else -trade.usd
            for trade in self.trades if trade.closed)
        return self.starting_cash - in_use + returned

    def _obstacle(self, rec: Recommendation, today: date) -> str | None:
        """Why the account cannot make this trade right now, if it cannot."""
        still_open = self._still_open()
        if any(trade.rec.symbol == rec.symbol for trade in still_open):
            return "already holding this ticker"
        if len(still_open) >= self.profile.max_positions:
            return "position limit reached"
        if self._free_cash(today) < self.profile.position_usd[rec.tier]:
            return "not enough cash"
        return None

    def enter(self, rec: Recommendation, now: datetime) -> None:
        """Trade at the open of this hour, if the account has room for it."""
        if obstacle := self._obstacle(rec, now.astimezone(NY).date()):
            self.skipped[rec.id] = obstacle
            return

        # Costs make the entry price a little worse, whichever way the trade goes.
        usd = self.profile.position_usd[rec.tier]
        cost = self.rubric.costs.side_pct[rec.tier] / 100
        price = self.prices[rec.symbol][now].open * (1 + rec.sign * cost)
        self.trades.append(Trade(
            rec, "long" if rec.sign > 0 else "short", usd, usd / price, price, now,
            rec.target_pct(self.profile), exit_price=price))

    def update(self, trade: Trade, now: datetime) -> None:
        """Value an open trade at the close of this hour, and close it if it is time."""
        bar = self.prices[trade.rec.symbol].get(now)
        if trade.closed or bar is None:
            return

        # What closing now would really pay, after costs.
        cost = self.rubric.costs.side_pct[trade.rec.tier] / 100
        trade.exit_price = bar.close * (1 - trade.sign * cost)
        if trade.side == "short":
            trade.fee = borrow_fee(trade.usd, trade.rec.tier, trade.opened, bar.end,
                                    self.borrow_pct)

        why = _exit(trade, bar.end, trade.change_pct, self.profile, self.news[trade.rec.symbol])
        if why:
            trade.closed, trade.why = bar.end, why

    def value(self) -> float:
        return self.starting_cash + sum(trade.profit for trade in self.trades)


def simulate(recs: list[Recommendation], bars: dict[str, list[Bar]], profile: Profile,
             rubric: Rubric, starting_cash: float, borrow_pct: dict[str, float]) -> Result:
    """Buys at the open of an hour, checks exits at its close. Every fill pays the assumed cost.

    Shorts set aside their full value in cash. Money from a sale can be used the next day.
    """
    # Sort out what this profile wants, by the hour in which it can first be traded.
    skipped, waiting = {}, defaultdict(list)
    for rec in recs:
        if why := refusal(rec, profile):
            skipped[rec.id] = why
        elif rec.entry is None:
            skipped[rec.id] = "waiting for the market to open"
        else:
            waiting[rec.entry].append(rec)
    if not waiting:
        return Result([], skipped, [])

    # Arrange news by ticker, and prices by ticker and hour.
    news = defaultdict(list)
    for rec in recs:
        news[rec.symbol].append(rec)
    prices = {symbol: {bar.start: bar for bar in series} for symbol, series in bars.items()}
    account = _Account(profile, rubric, starting_cash, borrow_pct, prices, news, skipped=skipped)

    # Go through every hour from the first trade on: best recommendations first, then exits.
    first = min(waiting)
    hours = {bar.start for bar in chain.from_iterable(bars.values()) if bar.start >= first}
    equity: dict[str, float] = {}
    for now in sorted(hours):
        _run_hour(account, waiting.get(now, []), now)
        equity[str(now.astimezone(NY).date())] = account.value()
    return Result(account.trades, account.skipped, list(equity.items()))


def _run_hour(account: _Account, new: list[Recommendation], now: datetime) -> None:
    for rec in sorted(new, key=lambda rec: (-rec.score, rec.id)):
        account.enter(rec, now)
    for trade in account.trades:
        account.update(trade, now)


@dataclass(frozen=True)
class Outcome:
    """What happened after a recommendation, whether or not anyone traded it. Before costs."""

    move_pct: float     # in the predicted direction
    excess_pct: float   # the same, minus the market's move
    days: int
    complete: bool      # the full expected time has passed


def _held(rec: Recommendation, bars: list[Bar]) -> tuple[list[Bar], int]:
    """The hours from entry to the end of the expected time, and how many sessions that is."""
    # Find the last trading day of the expected time.
    start = end = rec.entry.astimezone(NY).date()
    for _ in range(rec.horizon_days):
        end = next_session(end)

    # Cut out those hours. There are fewer of them if the time is not over yet.
    first = bisect_left(bars, rec.entry, key=lambda bar: bar.start)
    last = bisect_right(bars, end, key=lambda bar: bar.start.astimezone(NY).date())
    held = bars[first:last]
    return held, sessions_between(start, held[-1].start.astimezone(NY).date()) if held else 0


def outcome(rec: Recommendation, bars: list[Bar], market: list[Bar]) -> Outcome | None:
    """What the price did, compared with the market over exactly the same hours."""
    if rec.entry is None or rec.blocked:
        return None
    held, days = _held(rec, bars)
    market_prices = {bar.start: bar for bar in market}
    if not held or held[0].start not in market_prices or held[-1].start not in market_prices:
        return None

    # Both moves run from the open of the first hour to the close of the last.
    move = (held[-1].close / held[0].open - 1) * 100
    first, last = market_prices[held[0].start], market_prices[held[-1].start]
    market_move = (last.close / first.open - 1) * 100
    return Outcome(rec.sign * move, rec.sign * (move - market_move), days,
                   days >= rec.horizon_days)


def _plain_trade(rec: Recommendation, bars: list[Bar], rubric: Rubric,
                 borrow_pct: dict[str, float], usd: float) -> Trade:
    """A trade that is simply held for the expected time."""
    # Costs apply on the way in and on the way out.
    held, days = _held(rec, bars)
    cost = rubric.costs.side_pct[rec.tier] / 100
    price = held[0].open * (1 + rec.sign * cost)
    done = days >= rec.horizon_days
    trade = Trade(
        rec, "long" if rec.sign > 0 else "short", usd, usd / price, price, rec.entry,
        target_pct=0.0, closed=held[-1].end if done else None,
        exit_price=held[-1].close * (1 - rec.sign * cost),
        why="time up" if done else "still open")
    if trade.side == "short":
        trade.fee = borrow_fee(usd, rec.tier, rec.entry, held[-1].end, borrow_pct)
    return trade


def every_call(recs: list[Recommendation], bars: dict[str, list[Bar]], rubric: Rubric,
               borrow_pct: dict[str, float], usd: float = 10_000.0) -> list[Trade]:
    """All directional calls in equal amounts for their expected time: no limits, stops, targets."""
    return [_plain_trade(rec, bars[rec.symbol], rubric, borrow_pct, usd) for rec in recs
            if rec.entry is not None and not rec.blocked]


def wilson(hits: int, count: int, spread: float = 1.96) -> tuple[float, float]:
    """95% interval for a hit rate, by Wilson's formula, which also holds for small numbers."""
    if not count:
        return 0.0, 1.0
    rate, scale = hits / count, 1 + spread * spread / count
    middle = (rate + spread * spread / (2 * count)) / scale
    half = spread * math.sqrt(
        rate * (1 - rate) / count + spread * spread / (4 * count * count)) / scale
    return max(0.0, middle - half), min(1.0, middle + half)
