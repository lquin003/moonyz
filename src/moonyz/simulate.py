"""Replays recommendations against hourly prices. Pure, and separate from the paper ledger."""
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime

from .market import NY, next_session, sessions_between
from .rubric import Bar, Profile, Recommendation, Rubric, refusal


@dataclass
class Trade:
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
    skipped: dict[str, str]                 # recommendation id -> reason
    equity: list[tuple[str, float]]         # day, account value at the close


def _exit(t: Trade, now: datetime, change: float, profile: Profile,
          news: list[Recommendation]) -> str | None:
    if change <= -profile.stop_pct[t.rec.tier]:
        return "stop-loss"
    if change >= t.target_pct:
        return "target reached"
    for r in news:
        if (r.sign != t.sign and r.direction != "neutral"
                and r.confidence >= profile.min_confidence and t.opened < r.seen <= now):
            return "news the other way"
    held = sessions_between(t.opened.astimezone(NY).date(), now.astimezone(NY).date())
    if held >= min(profile.max_hold_days, t.rec.horizon_days):
        return "time up"
    return None


def simulate(recs: list[Recommendation], bars: dict[str, list[Bar]], profile: Profile,
             rubric: Rubric, starting_cash: float, borrow_pct: dict[str, float]) -> Result:
    """Buys at the open of an hour, checks exits at its close. Every fill pays the assumed cost.

    Shorts set aside their full value in cash. Money from a sale can be used the next day.
    """
    skipped, waiting = {}, {}
    for r in recs:
        if why := refusal(r, profile):
            skipped[r.id] = why
        elif r.entry is None:
            skipped[r.id] = "waiting for the market to open"
        else:
            waiting.setdefault(r.entry, []).append(r)
    if not waiting:
        return Result([], skipped, [])
    trades: list[Trade] = []
    equity: dict[str, float] = {}
    first = min(waiting)
    news: dict[str, list[Recommendation]] = {}
    for r in recs:
        news.setdefault(r.symbol, []).append(r)
    index = {s: {b.start: b for b in series} for s, series in bars.items()}
    for now in sorted({b.start for series in bars.values() for b in series if b.start >= first}):
        today = now.astimezone(NY).date()
        for r in sorted(waiting.get(now, []), key=lambda r: (-r.score, r.id)):
            live = [t for t in trades if t.closed is None]
            free = starting_cash - sum(t.usd for t in live) + sum(
                t.profit if t.closed.astimezone(NY).date() < today else -t.usd
                for t in trades if t.closed)
            usd = profile.position_usd[r.tier]
            if any(t.rec.symbol == r.symbol for t in live):
                skipped[r.id] = "already holding this ticker"
            elif len(live) >= profile.max_positions:
                skipped[r.id] = "position limit reached"
            elif free < usd:
                skipped[r.id] = "not enough cash"
            else:
                cost = rubric.costs.side_pct[r.tier] / 100
                price = index[r.symbol][now].open * (1 + r.sign * cost)
                trades.append(Trade(r, "long" if r.sign > 0 else "short", usd, usd / price, price,
                                    now, r.target_pct(profile), exit_price=price))
        for t in trades:
            bar = index[t.rec.symbol].get(now)
            if t.closed or bar is None:
                continue
            cost = rubric.costs.side_pct[t.rec.tier] / 100
            t.exit_price = bar.close * (1 - t.sign * cost)  # what closing now would really pay
            if t.side == "short":
                days = (bar.end - t.opened).total_seconds() / 86400
                t.fee = t.usd * borrow_pct.get(t.rec.tier, 0) / 100 * days / 365
            if why := _exit(t, bar.end, t.change_pct, profile, news[t.rec.symbol]):
                t.closed, t.why = bar.end, why
        equity[str(today)] = starting_cash + sum(t.profit for t in trades)
    return Result(trades, skipped, list(equity.items()))


@dataclass(frozen=True)
class Outcome:
    """What happened after a recommendation, whether or not anyone traded it. Before costs."""

    move_pct: float     # in the predicted direction
    excess_pct: float   # the same, minus the market's move
    days: int
    complete: bool      # the full expected time has passed


def _held(rec: Recommendation, bars: list[Bar]) -> tuple[list[Bar], int]:
    """The hours from entry to the end of the expected time, and how many sessions that is."""
    start = end = rec.entry.astimezone(NY).date()
    for _ in range(rec.horizon_days):
        end = next_session(end)
    first = bisect_left(bars, rec.entry, key=lambda b: b.start)
    last = bisect_right(bars, end, key=lambda b: b.start.astimezone(NY).date())
    held = bars[first:last]
    return held, sessions_between(start, held[-1].start.astimezone(NY).date()) if held else 0


def outcome(rec: Recommendation, bars: list[Bar], market: list[Bar]) -> Outcome | None:
    if rec.entry is None or rec.blocked:
        return None
    held, days = _held(rec, bars)
    prices = {b.start: b for b in market}
    if not held or held[0].start not in prices or held[-1].start not in prices:
        return None
    move = (held[-1].close / held[0].open - 1) * 100
    base = (prices[held[-1].start].close / prices[held[0].start].open - 1) * 100
    return Outcome(rec.sign * move, rec.sign * (move - base), days, days >= rec.horizon_days)


def every_call(recs: list[Recommendation], bars: dict[str, list[Bar]], rubric: Rubric,
               borrow_pct: dict[str, float], usd: float = 10_000.0) -> list[Trade]:
    """All directional calls in equal amounts for their expected time: no limits, stops or targets."""
    trades = []
    for r in recs:
        if r.entry is None or r.blocked:
            continue
        held, days = _held(r, bars[r.symbol])
        cost = rubric.costs.side_pct[r.tier] / 100
        price = held[0].open * (1 + r.sign * cost)
        done = days >= r.horizon_days
        t = Trade(r, "long" if r.sign > 0 else "short", usd, usd / price, price, r.entry, 0.0,
                  held[-1].end if done else None, held[-1].close * (1 - r.sign * cost),
                  "time up" if done else "still open")
        if t.side == "short":
            days_held = (held[-1].end - r.entry).total_seconds() / 86400
            t.fee = usd * borrow_pct.get(r.tier, 0) / 100 * days_held / 365
        trades.append(t)
    return trades


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a hit rate."""
    if not n:
        return 0.0, 1.0
    p, d = hits / n, 1 + z * z / n
    middle = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, middle - half), min(1.0, middle + half)
