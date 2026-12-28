"""What luck alone would have earned: the same trades, in randomly chosen tickers. Pure."""
import random
from bisect import bisect_left, bisect_right
from datetime import datetime

from .history import MARKET
from .market import NY
from .rubric import Bar, Rubric
from .simulate import Trade
from .universe import universe

MAX_PERIODS = 40  # random days tried per trade and ticker


def swapped_profit(t: Trade, bars: list[Bar], start: datetime, end: datetime, rubric: Rubric,
                   borrow_pct: dict[str, float]) -> float | None:
    """The profit of trade `t` had it been in another ticker, with the same dollars and costs."""
    first = bisect_left(bars, start, key=lambda b: b.start)
    last = bisect_right(bars, end, key=lambda b: b.end) - 1
    if first >= len(bars) or bars[first].start != start or last < first:
        return None
    cost = rubric.costs.side_pct[t.rec.tier] / 100
    entry = bars[first].open * (1 + t.sign * cost)
    exit_price = bars[last].close * (1 - t.sign * cost)
    fee = 0.0
    if t.side == "short":
        days = (bars[last].end - start).total_seconds() / 86400
        fee = t.usd * borrow_pct.get(t.rec.tier, 0) / 100 * days / 365
    return t.sign * (exit_price - entry) * t.usd / entry - fee


def _periods(t: Trade, end: datetime, market: list[Bar], since: datetime,
             any_day: bool) -> list[tuple[datetime, datetime]]:
    """When the random trade may run: exactly as the real one did, or equally long on any day."""
    if not any_day:
        return [(t.opened, end)]
    calendar = [b for b in market if b.start >= since]
    length = sum(t.opened <= b.start and b.end <= end for b in calendar)
    hour = t.opened.astimezone(NY).hour
    return [(a.start, z.end) for a, z in zip(calendar, calendar[length - 1:], strict=False)
            if a.start.astimezone(NY).hour == hour]


def _draw(trades: list[Trade], bars: dict[str, list[Bar]], rubric: Rubric,
          borrow_pct: dict[str, float], any_day: bool) -> dict:
    since = min(t.opened for t in trades)
    rng, runs = random.Random(rubric.null.seed), rubric.null.runs
    totals = [0.0] * runs
    for t in trades:
        end = t.closed or bars[t.rec.symbol][-1].end
        periods = _periods(t, end, bars[MARKET], since, any_day)
        if len(periods) > MAX_PERIODS:
            periods = rng.sample(periods, MAX_PERIODS)
        profits, weights = [], []
        for symbol, listing in sorted(universe().items()):
            if listing.tier == t.rec.tier and symbol in bars:
                found = [p for a, z in periods if (p := swapped_profit(
                    t, bars[symbol], a, z, rubric, borrow_pct)) is not None]
                profits += found
                weights += [1 / len(found)] * len(found)  # every ticker is equally likely
        for i, profit in enumerate(rng.choices(profits, weights, k=runs)):
            totals[i] += profit
    totals.sort()
    actual = sum(t.profit for t in trades)
    below = bisect_left(totals, actual)
    return {"low": totals[int(runs * 0.05)], "median": totals[runs // 2],
            "high": totals[int(runs * 0.95)], "actual": actual, "beaten": below / runs,
            "p": (runs - below + 1) / (runs + 1)}  # the chance that luck does at least this well


def compare(trades: list[Trade], bars: dict[str, list[Bar]], rubric: Rubric,
            borrow_pct: dict[str, float]) -> dict | None:
    """Real profit against random picks: at the same times, and on random days as well."""
    if not trades or MARKET not in bars:
        return None
    return {"same_days": _draw(trades, bars, rubric, borrow_pct, any_day=False),
            "any_day": _draw(trades, bars, rubric, borrow_pct, any_day=True)}
