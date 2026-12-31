"""How much of a move is left when a trade starts later. Pure: no network, clock or files.

Every call is followed from a day before the news to ten trading days after our entry. All rows of
a table share the same calls and the same exit, so they differ only in when the trade starts:

    a day before the news     nobody could know yet; a gain here means the news was already out
    just before the news      the whole reaction, which nobody can catch in full
    first price after it      the first hourly price after the news, at most an hour later
    our entry                 when the hourly bot could really have traded
    1 hour, 3 hours ... later the same, after waiting longer. Only trading hours are counted

Moves are in the direction of the call and compared with the market. These settings were fixed before
any result was seen.

Most 8-Ks come out while the market is closed, when only trading outside market hours can be early.
`Early` measures that, and was added after the first results showed how common it is.
"""
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import product
from statistics import fmean, median

from moonyz.market import NY, is_open, next_session
from moonyz.rubric import Bar, Rubric
from moonyz.simulate import borrow_fee

HOLD = 10                   # trading days from our entry to the exit
DAY = 7                     # hourly prices in a normal trading day
WAITS = {"our entry": 0, "1 hour later": 1, "3 hours later": 3, "1 day later": DAY,
         "3 days later": 3 * DAY}
EARLY = ("a day before the news", "just before the news", "first price after it")
STARTS = (*EARLY, *WAITS)
SOON = timedelta(hours=1)   # how long after the news a price outside market hours still counts
BIG_JUMP = 1.0              # normal daily moves; what counts as a reaction worth following


@dataclass(frozen=True)
class Call:
    """One opinion about one stock, by any reader."""

    symbol: str
    tier: str
    direction: str
    published: datetime
    entry: datetime          # the hour in which the hourly bot could first have traded it

    @property
    def sign(self) -> int:
        return 1 if self.direction == "up" else -1


@dataclass(frozen=True)
class Path:
    """What was left of the move for each start, in percent."""

    call: Call
    left: dict[str, float]   # compared with the market, before costs
    costs: dict[str, float]  # trading costs both ways, and the fee for borrowing shares


@dataclass(frozen=True)
class Early:
    """News from outside market hours: how far the price had moved soon after, and by our entry."""

    call: Call
    minutes: float           # from the news to the first price after it
    soon: float              # move from the last close to that price, compared with the market
    by_entry: float          # move from the last close to our entry, compared with the market


@dataclass(frozen=True)
class Estimate:
    """An average and its 95% margin."""

    mean: float
    margin: float


@dataclass(frozen=True)
class Row:
    """One start time, averaged over many calls."""

    start: str
    left: Estimate
    after_costs: Estimate
    versus_ours: Estimate    # above zero: this start did better than our entry


def _starting_points(call: Call, bars: list[Bar]) -> dict[str, tuple[int, str]] | None:
    """The hour, and whether its open or close counts, for each start. None without enough data."""
    first_after = bisect_left(bars, call.published, key=lambda bar: bar.start)
    last_before = bisect_right(bars, call.published, key=lambda bar: bar.end) - 1
    entry = bisect_left(bars, call.entry, key=lambda bar: bar.start)
    if last_before < DAY or entry + max(WAITS.values()) >= len(bars):
        return None
    early = zip(EARLY, ((last_before - DAY, "close"), (last_before, "close"),
                        (first_after, "open")), strict=True)
    return dict(early) | {name: (entry + wait, "open") for name, wait in WAITS.items()}


def _exit(entry: datetime, bars: list[Bar]) -> Bar | None:
    """The last hour of the tenth trading day after entry, or None if it is not over yet."""
    day = entry.astimezone(NY).date()
    for _ in range(HOLD):
        day = next_session(day)
    position = bisect_right(bars, day, key=lambda bar: bar.start.astimezone(NY).date()) - 1
    last = bars[position]
    return last if last.start.astimezone(NY).date() == day else None


def path(call: Call, bars: list[Bar], market: dict[datetime, Bar], rubric: Rubric,
         borrow_pct: dict[str, float]) -> Path | None:
    """Follow one call, or None if any price is missing: every row must hold the same calls."""
    points = _starting_points(call, bars)
    last = _exit(call.entry, bars) if points else None
    if not last or last.start not in market:
        return None
    hours = {name: (bars[position], kind) for name, (position, kind) in points.items()}
    if any(bar.start not in market for bar, _ in hours.values()):
        return None

    # The move of the stock minus the move of the market, over exactly the same time.
    def left(bar: Bar, kind: str) -> float:
        own = last.close / getattr(bar, kind)
        others = market[last.start].close / getattr(market[bar.start], kind)
        return call.sign * (own - others) * 100

    # Costs on the way in and out. A short also pays to borrow the shares.
    def costs(bar: Bar) -> float:
        fee = borrow_fee(100, call.tier, bar.start, last.end, borrow_pct) if call.sign < 0 else 0
        return 2 * rubric.costs.side_pct[call.tier] + fee
    return Path(call, {name: left(*hour) for name, hour in hours.items()},
                {name: costs(bar) for name, (bar, _) in hours.items()})


def estimate(values: list[float], weeks: list) -> Estimate:
    """An average with a 95% margin. Calls from one week share market news, so they count together."""
    mean, by_week = fmean(values), defaultdict(float)
    for value, week in zip(values, weeks, strict=True):
        by_week[week] += value - mean
    groups = len(by_week)
    if groups < 2:
        return Estimate(mean, math.inf)
    variance = sum(total * total for total in by_week.values()) * groups / (groups - 1)
    return Estimate(mean, 1.96 * math.sqrt(variance) / len(values))


def table(paths: list[Path], starts: tuple[str, ...] = STARTS) -> list[Row]:
    """One row for each start time."""
    weeks = [path.call.entry.astimezone(NY).isocalendar()[:2] for path in paths]

    def average(value: Callable[[Path], float]) -> Estimate:
        return estimate([value(path) for path in paths], weeks)
    return [Row(start, average(lambda path, start=start: path.left[start]),
                average(lambda path, start=start: path.left[start] - path.costs[start]),
                average(lambda path, start=start: path.left[start] - path.left["our entry"]))
            for start in starts]


def early(call: Call, bars: list[Bar], outside: list[Bar], market: dict[datetime, Bar],
          market_outside: dict[datetime, Bar]) -> Early | None:
    """What a trade soon after the news could have caught, or None without a price that early."""
    if is_open(call.published):
        return None
    points = _starting_points(call, bars)
    position = bisect_left(outside, call.published, key=lambda bar: bar.start)
    if not points or position == len(outside):
        return None

    # The first price outside market hours has to come soon, and before our own entry.
    soon = outside[position]
    before, ours = bars[points["just before the news"][0]], bars[points["our entry"][0]]
    if soon.start - call.published > SOON or soon.start >= ours.start:
        return None
    if soon.start not in market_outside or not {before.start, ours.start} <= market.keys():
        return None

    # Both moves start at the last close before the news.
    def moved(price: float, others: float) -> float:
        return (price / before.close - others / market[before.start].close) * 100
    return Early(call, (soon.start - call.published).total_seconds() / 60,
                 moved(soon.open, market_outside[soon.start].open),
                 moved(ours.open, market[ours.start].open))


def share_done(moves: list[Early]) -> Estimate:
    """The part of the reaction by our entry that was already over soon after the news, in percent.

    Big reactions count for more. The margin treats news from one week as related.
    """
    def along(move: Early) -> float:
        return math.copysign(1, move.by_entry) * move.soon
    total = fmean(abs(move.by_entry) for move in moves)
    share = fmean(map(along, moves)) / total

    # A ratio of two averages: its margin follows from what each move adds to both.
    weeks = [move.call.entry.astimezone(NY).isocalendar()[:2] for move in moves]
    pulls = [(along(move) - share * abs(move.by_entry)) / total for move in moves]
    return Estimate(share * 100, estimate(pulls, weeks).margin * 100)


def early_gain(moves: list[Early]) -> Estimate:
    """What starting soon after the news added over our entry, in the direction of the calls."""
    weeks = [move.call.entry.astimezone(NY).isocalendar()[:2] for move in moves]
    return estimate([move.call.sign * (move.by_entry - move.soon) for move in moves], weeks)


def early_report(readers: dict[str, list[Early]]) -> list[dict]:
    """How fast prices react outside market hours, by reader and size of company."""
    sizes = {"all": ("large", "small"), "large companies": ("large",),
             "small companies": ("small",)}
    groups = [(reader, size, [move for move in readers[reader] if move.call.tier in sizes[size]])
              for reader, size in product(readers, sizes)]
    return [{"reader": reader, "group": size, "calls": len(moves),
             "minutes": median(move.minutes for move in moves),
             "reaction": fmean(abs(move.by_entry) for move in moves),
             "share_done": share_done(moves), "gain": early_gain(moves)}
            for reader, size, moves in groups if len(moves) > 1]


def describe_early(sections: list[dict]) -> str:
    lines = ["News from outside market hours, with a price outside market hours within an hour:"]
    lines += [(f"  {section['reader']}, {section['group']}: {section['calls']} calls, first price "
               f"{section['minutes']:.0f} minutes after the news (median). Average reaction by our "
               f"entry {section['reaction']:.2f}%, of which {_cell(section['share_done'])}% was "
               f"over by then. Trading then gained {_cell(section['gain'])}% over our entry")
              for section in sections]
    return "\n".join(lines)


# The ways in which each reader's calls are split up.
GROUPS: dict[str, Callable[[Call], bool]] = {
    "all": lambda call: True,
    "large companies": lambda call: call.tier == "large",
    "small companies": lambda call: call.tier == "small",
    "news while the market was open": lambda call: is_open(call.published),
    "news while it was closed": lambda call: not is_open(call.published)}


def report(readers: dict[str, tuple[list[Path], tuple[str, ...]]]) -> list[dict]:
    """Every reader and group as plain data, ready to save or print."""
    groups = [(reader, group, [path for path in readers[reader][0] if GROUPS[group](path.call)])
              for reader, group in product(readers, GROUPS)]
    return [{"reader": reader, "group": group, "calls": len(paths),
             "up": sum(path.call.sign > 0 for path in paths),
             "rows": table(paths, readers[reader][1])}
            for reader, group, paths in groups if paths]


def _cell(value: Estimate) -> str:
    return f"{value.mean:+6.2f} ±{value.margin:5.2f}"


def describe(sections: list[dict]) -> str:
    """The report as text."""
    lines = [(f"Percent per trade, compared with the market, held until {HOLD} trading days after "
              "our entry. ± is a 95% margin.")]
    for section in sections:
        lines += ["", (f"{section['reader']}, {section['group']}: {section['calls']} calls, "
                       f"{section['up']} up"),
                  f"  {'bought':<24}{'move left':>15}{'after costs':>16}{'vs our entry':>16}"]
        lines += [f"  {row.start:<24}{_cell(row.left):>15} {_cell(row.after_costs):>15} "
                  f"{_cell(row.versus_ours):>15}" for row in section["rows"]]
    return "\n".join(lines)
