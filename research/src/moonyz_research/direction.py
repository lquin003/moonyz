"""Did a reader call the direction of the reaction? Pure: no network, clock or files.

The reaction is the move from the last close before the news to the next open, minus the market's
move over the same time. It exists only for news from outside market hours.
"""
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from itertools import product
from math import copysign

from moonyz.market import NY, is_open, is_session, next_session, session
from moonyz.models import Article
from moonyz.universe import universe

from .delay import Estimate, estimate
from .textmodel import ranking

BIG = 2.0      # percent; a reaction large enough to be about the news and not only noise
LATER = date(2026, 2, 1)  # splits the period; a much better score before it suggests memory
SURE = 0.1     # how far from 50% a chance must be to count as a sure call
Days = dict[date, tuple[float, float]]  # day -> open and close


@dataclass(frozen=True)
class Reaction:
    """What a stock did after one article, in percent, compared with the market."""

    article: Article
    symbol: str
    tier: str
    move: float
    rest: float | None = None  # the part after the first after-hours price, if there was one
    soon: float | None = None  # the part up to that price, which is known before a trade
    minutes: float | None = None  # from the news to that price

    @property
    def week(self) -> tuple[int, int]:
        return self.article.published.astimezone(NY).isocalendar()[:2]


def around(published: datetime) -> tuple[date, date] | None:
    """The day of the last close before the news and the day of the next open. None if open."""
    if is_open(published):
        return None
    today = published.astimezone(NY).date()
    hours = session(today)
    if hours and published >= hours[1]:
        return today, next_session(today)

    # Before the open, or on a day without trading: look back for the last trading day.
    before = date.fromordinal(today.toordinal() - 1)
    while not is_session(before):
        before = date.fromordinal(before.toordinal() - 1)
    return before, today if hours else next_session(today)


def reaction(article: Article, prices: dict[str, Days], market: Days) -> Reaction | None:
    """The reaction to one article, or None if it cannot be measured."""
    symbol = article.symbols[0]
    listing, own, days = universe().get(symbol), prices.get(symbol, {}), around(article.published)
    if not listing or listing.tier not in ("large", "small") or not days:
        return None
    before, after = days
    if not {before, after} <= own.keys() & market.keys():
        return None

    # From the close of the first day to the open of the second.
    def gap(series: Days) -> float:
        return series[after][0] / series[before][1]
    return Reaction(article, symbol, listing.tier, (gap(own) - gap(market)) * 100)


# What each score measures for one call. A chance of exactly 50% is half right.
def right(chance: float, move: float) -> float:
    if chance == 0.5 or move == 0:
        return 0.5
    return float((chance > 0.5) == (move > 0))


def caught(chance: float, move: float) -> float:
    """The part of the move that a trade in the direction of the call would have earned."""
    return 0.0 if chance == 0.5 else copysign(1, chance - 0.5) * move


def _day(reaction: Reaction) -> date:
    return reaction.article.published.astimezone(NY).date()


GROUPS: dict[str, Callable[[Reaction, float], bool]] = {
    "all": lambda reaction, chance: True,
    "large companies": lambda reaction, chance: reaction.tier == "large",
    "small companies": lambda reaction, chance: reaction.tier == "small",
    "older half": lambda reaction, chance: _day(reaction) < LATER,
    "newer half": lambda reaction, chance: _day(reaction) >= LATER,
    f"reactions of {BIG:.0f}% or more": lambda reaction, chance: abs(reaction.move) >= BIG,
    "sure calls": lambda reaction, chance: abs(chance - 0.5) >= SURE}


@dataclass(frozen=True)
class Score:
    reader: str
    group: str
    calls: int
    up: float                 # share of the calls that said up, in percent
    accuracy: Estimate        # percent
    ranking: float            # 0.5 is guessing, 1 is perfect
    caught: Estimate          # percent per call, before costs
    rest_calls: int
    rest_accuracy: Estimate | None
    rest_caught: Estimate | None


def _average(pairs: list[tuple[Reaction, float]], value: Callable[[Reaction, float], float],
             factor: float = 1) -> Estimate:
    return estimate([value(reaction, chance) * factor for reaction, chance in pairs],
                    [reaction.week for reaction, _ in pairs])


def score(reader: str, group: str, pairs: list[tuple[Reaction, float]]) -> Score:
    """Grade the chances of a rise that one reader gave."""
    traded = [pair for pair in pairs if pair[0].rest is not None]
    return Score(
        reader, group, len(pairs), 100 * sum(chance > 0.5 for _, chance in pairs) / len(pairs),
        _average(pairs, lambda reaction, chance: right(chance, reaction.move), 100),
        ranking([(chance, reaction.move > 0) for reaction, chance in pairs]),
        _average(pairs, lambda reaction, chance: caught(chance, reaction.move)), len(traded),
        _average(traded, lambda reaction, chance: right(chance, reaction.rest), 100)
        if traded else None,
        _average(traded, lambda reaction, chance: caught(chance, reaction.rest))
        if traded else None)


def scores(reactions: list[Reaction], readers: dict[str, dict[str, float]]) -> list[Score]:
    """Every reader and group. All readers are graded on the articles that all of them read."""
    shared = [reaction for reaction in reactions
              if all(reaction.article.id in chances for chances in readers.values())]
    groups = [(reader, group, [(reaction, readers[reader][reaction.article.id])
                               for reaction in shared])
              for reader, group in product(readers, GROUPS)]
    chosen = [(reader, group, [pair for pair in pairs if GROUPS[group](*pair)])
              for reader, group, pairs in groups]
    return [score(reader, group, pairs) for reader, group, pairs in chosen if pairs]


def better(reactions: list[Reaction], one: dict[str, float], other: dict[str, float]) -> Estimate:
    """By how many points of accuracy the first reader beats the second, on the same articles."""
    shared = [reaction for reaction in reactions
              if reaction.article.id in one and reaction.article.id in other]
    return estimate([100 * (right(one[reaction.article.id], reaction.move)
                            - right(other[reaction.article.id], reaction.move))
                     for reaction in shared], [reaction.week for reaction in shared])


def _cell(value: Estimate | None, digits: int = 1) -> str:
    return f"{value.mean:.{digits}f} ±{value.margin:.{digits}f}" if value else "-"


def describe(results: list[Score]) -> str:
    """The scores as text."""
    lines = [("Accuracy in percent; caught in percent per call, before costs. "
              "'Rest' is the move from the first after-hours price to the open."),
             (f"{'reader':<34}{'group':<26}{'calls':>6}{'up':>5}{'accuracy':>13}{'ranking':>9}"
              f"{'caught':>14}{'rest':>6}{'accuracy':>13}{'caught':>14}")]
    lines += [(f"{one.reader:<34}{one.group:<26}{one.calls:>6}{one.up:>4.0f}%"
               f"{_cell(one.accuracy):>13}{one.ranking:>9.3f}{_cell(one.caught, 2):>14}"
               f"{one.rest_calls:>6}{_cell(one.rest_accuracy):>13}{_cell(one.rest_caught, 2):>14}")
              for one in results]
    return "\n".join(lines)
