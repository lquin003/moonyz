"""What luck alone would have earned: the same trades, in randomly chosen tickers. Pure."""
import random
from bisect import bisect_left, bisect_right
from datetime import datetime

from .history import MARKET
from .market import NY
from .rubric import Bar, Rubric
from .simulate import Trade, borrow_fee
from .universe import universe

MAX_PERIODS = 40  # random days tried per trade and ticker


def swapped_profit(trade: Trade, bars: list[Bar], start: datetime, end: datetime, rubric: Rubric,
                   borrow_pct: dict[str, float]) -> float | None:
    """The profit of `trade` had it been in another ticker, with the same dollars and costs."""
    # The other ticker must have a price in the hour the trade starts.
    first = bisect_left(bars, start, key=lambda bar: bar.start)
    last = bisect_right(bars, end, key=lambda bar: bar.end) - 1
    if first >= len(bars) or bars[first].start != start or last < first:
        return None

    # Buy and sell with the costs of the original trade.
    cost = rubric.costs.side_pct[trade.rec.tier] / 100
    entry = bars[first].open * (1 + trade.sign * cost)
    exit_price = bars[last].close * (1 - trade.sign * cost)
    fee = 0.0
    if trade.side == "short":
        fee = borrow_fee(trade.usd, trade.rec.tier, start, bars[last].end, borrow_pct)
    return trade.sign * (exit_price - entry) * trade.usd / entry - fee


def _periods(trade: Trade, end: datetime, market: list[Bar], since: datetime,
             any_day: bool) -> list[tuple[datetime, datetime]]:
    """When the random trade may run: exactly as the real one did, or equally long on any day."""
    if not any_day:
        return [(trade.opened, end)]
    # Slide a window of the same length over the calendar, starting at the same hour of the day.
    calendar = [bar for bar in market if bar.start >= since]
    length = sum(trade.opened <= bar.start and bar.end <= end for bar in calendar)
    hour = trade.opened.astimezone(NY).hour
    windows = zip(calendar, calendar[length - 1:], strict=False)
    return [(first.start, last.end) for first, last in windows
            if first.start.astimezone(NY).hour == hour]


def _alternatives(trade: Trade, periods: list[tuple[datetime, datetime]],
                  bars: dict[str, list[Bar]], rubric: Rubric, borrow_pct: dict[str, float]
                  ) -> tuple[list[float], list[float]]:
    """The profits luck could have drawn instead of this trade, and how likely each one is."""
    similar = [symbol for symbol, listing in sorted(universe().items())
               if listing.tier == trade.rec.tier and symbol in bars]
    profits, weights = [], []
    for symbol in similar:
        swapped = [swapped_profit(trade, bars[symbol], start, end, rubric, borrow_pct)
                   for start, end in periods]
        usable = [profit for profit in swapped if profit is not None]
        profits += usable
        weights += [1 / len(usable)] * len(usable)  # every ticker is equally likely
    return profits, weights


def _draw(trades: list[Trade], bars: dict[str, list[Bar]], rubric: Rubric,
          borrow_pct: dict[str, float], any_day: bool) -> dict:
    """Swap every trade for a random one, thousands of times, and rank the real total among them."""
    since = min(trade.opened for trade in trades)
    rng, runs = random.Random(rubric.null.seed), rubric.null.runs
    totals = [0.0] * runs
    for trade in trades:
        # Work out every alternative once, then draw one of them for each run.
        end = trade.closed or bars[trade.rec.symbol][-1].end
        periods = _periods(trade, end, bars[MARKET], since, any_day)
        if len(periods) > MAX_PERIODS:
            periods = rng.sample(periods, MAX_PERIODS)
        profits, weights = _alternatives(trade, periods, bars, rubric, borrow_pct)
        drawn = rng.choices(profits, weights, k=runs)
        totals = [total + profit for total, profit in zip(totals, drawn, strict=True)]

    # Compare the real total with the sorted random ones.
    totals.sort()
    actual = sum(trade.profit for trade in trades)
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
