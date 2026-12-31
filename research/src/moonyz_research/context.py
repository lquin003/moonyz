"""The situation around a filing, as variables for the no-AI model. Pure: no network or files.

Chosen on 2026-12-29, before any result was seen. Don't tune them to the results.

Everything was known when the filing came out. Stock prices run up to the last close before it. The
measures of the market and the world stop a day earlier, because they appear later in the day.

In the equations of context_lab.py, COMPANY is C, MARKET and WORLD together are W, and COMBINED is P.

COMPANY     how the stock moved before, how it reacted to its last results, and its sector
MARKET      the trend and swings of the whole market, and the trend of the sector
WORLD       interest rates, oil, the dollar, policy uncertainty and geopolitical risk
MOOD        short interest, news sentiment and how similar companies just reacted. M in the equations.
            Added on 2026-12-29 after the first result, and also fixed before its own result was seen
COMBINED    pairs that may only matter together, such as interest rates and a bank
"""
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise
from statistics import fmean, pstdev

from moonyz.universe import universe

from .direction import Days, Reaction, around
from .textmodel import LONGEST
from .world import Series

SWINGS = 60          # trading days used for a stock's normal daily swing
YEAR = 252           # trading days
RECENT = 30          # days in which earlier filings count as recent
SHORTS_LATE = timedelta(days=14)  # a report on short interest is public by then
SHORT_REPORTS = 24   # a year of reports, for what is normal
SPLIT = 60.0         # percent; a larger change in borrowed shares is a stock split, not a bet
PEER_DAYS = 14       # how long the reactions of similar companies count
GUIDANCE_DAYS = 200  # how long earlier guidance counts

# Variables that are multiplied with each other. Each needs both sides to be other than zero.
PAIRS = (
    ("interest rates rising", "sector: tech"),
    ("interest rates rising", "sector: financial"),
    ("oil rising", "sector: energy"),
    ("policy uncertainty", "sector: health"),
    ("geopolitical risk", "sector: industrial"),
    ("fear index", "daily swings"),
    ("fear index", "share of figures rising"),
    ("market trend 20 days", "share of figures rising"),
    ("trend 20 days", "share of figures rising"),   # good news after a rise may be expected
    ("last results reaction", "share of figures rising"),
)
VERSIONS = ("article", "company only", "world only", "article + company", "article + world",
            "everything", "mood only", "article + mood",
            "everything + mood")  # "world" includes the market


@dataclass(frozen=True)
class History:
    """The daily closes of one ticker, with its moves compared with the market, in percent."""

    days: list[date]
    closes: list[float]
    excess: list[float]


def _changes(closes: list[float]) -> list[float]:
    """The daily changes in percent. The first day has none."""
    return [0.0, *((now / before - 1) * 100
                   for before, now in pairwise(closes))]


def history(own: Days, market: Days) -> History:
    """Only days on which both traded. For the market itself, the moves are its own."""
    days = sorted(own.keys() & market.keys())
    closes = [own[day][1] for day in days]
    if own is market:
        return History(days, closes, _changes(closes))
    compared = _changes([market[day][1] for day in days])
    return History(days, closes, [change - other for change, other
                                  in zip(_changes(closes), compared, strict=True)])


def _clip(value: float, most: float = LONGEST) -> float:
    return max(-most, min(most, value))


def _trend(moves: list[float], days: int, swing: float) -> float:
    """The move over some days, in units of the normal swing over as many days."""
    return _clip(sum(moves[-days:]) / (swing * math.sqrt(days)))


def _moves(series: History, day: date) -> tuple[list[float], float] | None:
    """The moves up to and including a day, and the normal daily swing. None if too short."""
    moves = series.excess[1:bisect_right(series.days, day)]
    swing = pstdev(moves[-SWINGS:]) if len(moves) >= SWINGS else 0.0
    return (moves, swing) if swing > 0 else None


def _known(earlier: list[Reaction], day: date) -> list[Reaction]:
    """Earlier filings whose reaction was over by the close of a day."""
    return [one for one in earlier if around(one.article.published)[1] <= day]


def _is_results(reaction: Reaction) -> bool:
    return "2.02" in reaction.article.body[:400]


def company(reaction: Reaction, series: History, earlier: list[Reaction],
            texts: dict[str, dict[str, float]]) -> dict[str, float]:
    """What was known about the company.

    earlier  its earlier filings, oldest first
    texts    the variables from the text of each filing, by filing
    """
    # Its sector and size, which are always known.
    day, listing = around(reaction.article.published)[0], universe()[reaction.symbol]
    found = {f"sector: {listing.sector}": 1.0}
    if listing.tier == "small":
        found["small company"] = 1.0
    known = _moves(series, day)
    if not known:
        return found | {"short history": 1.0}

    # How the stock moved before the news, compared with the market.
    moves, swing = known
    closes = series.closes[:bisect_right(series.days, day)][-YEAR:]
    found |= {"last day": _trend(moves, 1, swing), "trend 5 days": _trend(moves, 5, swing),
              "trend 20 days": _trend(moves, 20, swing), "trend 60 days": _trend(moves, 60, swing),
              "daily swings": min(swing, 10.0) / 3,
              "below its yearly high": (closes[-1] / max(closes) - 1) / 0.2}

    # Its earlier filings: how many recently, and how the last results were received.
    past = _known(earlier, day)
    found["recent filings"] = sum(
        (day - around(one.article.published)[1]).days <= RECENT for one in past) / 3
    results = [one for one in past if _is_results(one)][-4:]
    if results:
        found["last results reaction"] = _clip(results[-1].move / swing)
        found["average results reaction"] = _clip(fmean(one.move for one in results) / swing)
        if (day - around(results[-1].article.published)[1]).days <= GUIDANCE_DAYS:
            said = texts[results[-1].article.id]
            found["raised guidance before"] = said.get("asks: guidance raised", 0.0)
            found["cut guidance before"] = said.get("asks: guidance cut", 0.0)
    return found


def _before(series: Series, day: date) -> list[float]:
    """The values from before a day, without the day itself."""
    return [value for _, value in series[:bisect_left(series, (day,))]]


def _unusual(values: list[float]) -> float:
    """The last week compared with the last year: 0 is normal, above 0 is more than usual."""
    return math.log(max(fmean(values[-7:]), 1.0) / max(fmean(values[-365:]), 1.0))


def _rise(values: list[float]) -> float:
    """The change over about a month, in percent. Oil was once below zero, so that is limited."""
    return _clip((values[-1] / max(values[-21], 1.0) - 1) * 100, 50.0)


def surroundings(day: date, market: History, peers: list[History],
                 world: dict[str, Series]) -> dict[str, float]:
    """The market, the sector and the world, as known at the close of a day."""
    # The market and the sector.
    found, known = {}, _moves(market, day)
    if known:
        moves, swing = known
        found = {"market trend 5 days": _trend(moves, 5, swing),
                 "market trend 20 days": _trend(moves, 20, swing),
                 "market swings": pstdev(moves[-20:])}
    peer_moves = [moved for peer in peers if (moved := _moves(peer, day))]
    if peer_moves:
        found["sector trend 20 days"] = fmean(
            _trend(moves, 20, swing) for moves, swing in peer_moves)

    # The world. Without a month of values, a measure is left out.
    values = {name: _before(series, day) for name, series in world.items()}
    values = {name: past for name, past in values.items() if len(past) > 21}
    if fear := values.get("fear index"):
        found["fear index"] = math.log(fear[-1] / 20)
        found["fear index rising"] = _rise(fear) / 25
    if rates := values.get("interest rate"):
        found["interest rates rising"] = _clip((rates[-1] - rates[-21]) / 0.25)
    if oil := values.get("oil"):
        found["oil rising"] = _rise(oil) / 10
    if dollar := values.get("dollar"):
        found["dollar rising"] = _rise(dollar) / 2
    return found | {name: _unusual(values[name])
                    for name in ("policy uncertainty", "geopolitical risk") if name in values}


def short_interest(rows: list[list], day: date) -> dict[str, float]:
    """How heavily investors bet on a fall, from reports that were public by the close of a day.

    rows  [day it describes, shares sold short, days of trading needed to buy them back]
    """
    public = [row for row in rows if date.fromisoformat(row[0]) + SHORTS_LATE <= day]
    if len(public) < 2 or not public[-1][2] or not public[-2][1]:
        return {}
    cover = max(public[-1][2], 0.1)
    usual = max(fmean(row[2] or 0 for row in public[-SHORT_REPORTS:]), 0.1)
    change = (public[-1][1] / public[-2][1] - 1) * 100
    return {"short interest": math.log(cover), "short interest unusual": math.log(cover / usual),
            "short interest rising": change / 20 if abs(change) < SPLIT else 0.0}


def news_sentiment(series: Series, day: date) -> dict[str, float]:
    """The tone of economic news before a day, and how it changed over a month."""
    values = _before(series, day)
    if len(values) < 31:
        return {}
    return {"news sentiment": values[-1] / 0.2,
            "news sentiment rising": (values[-1] - values[-31]) / 0.1}


def peers(results: list[Reaction], symbol: str, day: date) -> dict[str, float]:
    """How other companies of the sector just reacted to their own results.

    results  filings with results from the whole sector, oldest first
    """
    others = [one.move for one in _known(results, day) if one.symbol != symbol
              and (day - around(one.article.published)[1]).days <= PEER_DAYS]
    if not others:
        return {}
    return {"peers reaction": _clip(fmean(others) / 3), "peers reporting": len(others) / 5}


def combined(variables: dict[str, float]) -> dict[str, float]:
    """The pairs in which both sides are known."""
    return {f"{one} x {other}": variables[one] * variables[other]
            for one, other in PAIRS if variables.get(one) and variables.get(other)}


def versions(article: dict[str, float], about: dict[str, float], around_it: dict[str, float],
             mood: dict[str, float]) -> dict[str, dict[str, float]]:
    """The sets of variables that are compared."""
    everything = article | about | around_it
    everything |= combined(everything)
    return dict(zip(VERSIONS, (article, about, around_it, article | about,
                               article | around_it, everything, mood, article | mood,
                               everything | mood),
                    strict=True))
