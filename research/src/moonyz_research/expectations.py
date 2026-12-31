"""What analysts expected before company results, as variables for the no-AI model.

Fixed on 2026-12-29, before any result was seen. Don't tune them to the results.

The forecasts are saved by DoltHub (post-no-preference/earnings) every Sunday since October 2017, so each
filing is compared with what was expected at that time, not with a forecast that was revised later.

BEFORE     known before the news. Only these may be used to buy a straddle
    forecast rising          change of the average forecast in four weeks
    recent forecasts higher  the newest forecasts minus the average of all
    disagreement             the highest forecast minus the lowest
    analysts                 ln(1 + how many there are)
    last surprise            the surprise at the previous results, and the average of the last four
WITH       known from the filing itself
    surprise                 reported earnings per share minus the last average forecast
    surprise x ...           with guidance raised, guidance cut, and the trend of the last 20 days

Amounts are in percent of the stock's price, limited to LIMIT either way.

A SURPRISE COUNTS ONLY IF THE REPORTED NUMBER IS IN THE FILING. Some companies publish sales or charges
weeks before their results, and the final number would then come from the future.

Forecasts and results are saved as they were before later stock splits, while the daily prices are
adjusted for them. So amounts are divided by the splits that came after them.
"""
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean

from . import context, direction_lab
from .direction import Days, Reaction, around
from .dolthub import Ask, Key, Row, ask_all, ask_database
from .history import _load, research_folder
from .options import _ticker

FIRST = date(2017, 10, 29)        # the first Sunday with forecasts
EARLIER = timedelta(weeks=4)
LONGEST_WAIT = 100                # days from the end of a quarter to its results
SAME_SPLIT = timedelta(days=60)   # the source lists some splits twice, weeks apart
LIMIT = 2.0                       # percent of the stock's price
LAST_RESULTS = 4
FORECASTS_TOGETHER, COMPANIES_TOGETHER = 100, 15
GUIDANCE = {"guidance raised": "asks: guidance raised", "guidance cut": "asks: guidance cut"}
Variables = dict[str, float]


def _path(folder: Path) -> Path:
    return research_folder(folder) / "expectations.json"


# The download.
def ask_earnings(query: str) -> list[Row]:
    return ask_database(query, "earnings")


def ask_stocks(query: str) -> list[Row]:
    return ask_database(query, "stocks")


def sunday(day: date) -> date:
    """The last Sunday up to a day."""
    return day - timedelta(days=(day.weekday() + 1) % 7)


def _symbols(keys: list[Key]) -> str:
    return ", ".join(f"'{symbol}'" for symbol, in keys)


def forecast_query(keys: list[Key]) -> str:
    wanted = " OR ".join(f"(date = '{day}' AND act_symbol = '{symbol}')" for day, symbol in keys)
    return ("SELECT date, act_symbol, period, period_end_date, consensus, recent, count, high, low "
            f"FROM eps_estimate WHERE {wanted}")


def reported_query(keys: list[Key]) -> str:
    return ("SELECT act_symbol, period_end_date, reported FROM eps_history "
            f"WHERE act_symbol IN ({_symbols(keys)})")


def split_query(keys: list[Key]) -> str:
    return f"SELECT * FROM split WHERE act_symbol IN ({_symbols(keys)})"


def _by_symbol(keys: list[Key], rows: list[Row]) -> dict[str, list[Row]]:
    found = defaultdict(list)
    for row in rows:
        found[row["act_symbol"]].append(row)
    return {symbol: found[symbol] for symbol, in keys}


def _forecast_keys(reaction: Reaction) -> list[Key]:
    """The last forecasts before the news, and those from four weeks earlier."""
    last = sunday(around(reaction.article.published)[0])
    return [(day.isoformat(), _ticker(reaction.symbol, day)) for day in (last, last - EARLIER)
            if day >= FIRST]


def download(folder: Path, results: list[Reaction], earnings: Ask = ask_earnings,
             stocks: Ask = ask_stocks, sleep: Callable[[float], None] = time.sleep,
             say: Callable[[str], None] = print) -> list[str]:
    """Save the reported earnings, the splits and the dated forecasts. Returns the problems."""
    path = _path(folder)
    symbols = sorted({(one.symbol,) for one in results}
                     | {(symbol,) for one in results for _, symbol in _forecast_keys(one)})
    problems = ask_all(path, "reported", symbols, reported_query, earnings, COMPANIES_TOGETHER,
                       sleep, say, _by_symbol)
    problems += ask_all(path, "splits", symbols, split_query, stocks, len(symbols), sleep, say,
                        _by_symbol)
    return problems + ask_all(path, "forecasts", [key for one in results
                                                 for key in _forecast_keys(one)],
                              forecast_query, earnings, FORECASTS_TOGETHER, sleep, say)


# Reading what was saved.
def split_factor(splits: list[Row], day: date) -> float:
    """By how much one share from a day has been multiplied since."""
    factor, last = 1.0, None
    for row in sorted(splits, key=lambda row: row["ex_date"], reverse=True):
        when, size = date.fromisoformat(row["ex_date"]), (row["to_factor"], row["for_factor"])
        repeated = last and last[1] == size and last[0] - when <= SAME_SPLIT
        if when > day and not repeated:
            factor *= float(size[0]) / float(size[1])
        last = (when, size)
    return factor


def reported_in(reaction: Reaction, reported: list[Row]) -> tuple[str, float] | None:
    """The quarter and the earnings per share that a filing reports, if its text holds the number."""
    day = direction_lab._day(reaction.article)
    ended = [row for row in reported
             if 0 <= (day - date.fromisoformat(row["period_end_date"])).days <= LONGEST_WAIT]
    if not ended:
        return None
    last = max(ended, key=lambda row: row["period_end_date"])
    if last["reported"] is None:
        return None
    number = re.escape(f"{abs(float(last['reported'])):.2f}")
    if not re.search(rf"(?<![\d.]){number}(?!\d)", reaction.article.body):
        return None
    return last["period_end_date"], float(last["reported"])


def _forecast(rows: list[Row], quarter: str | None) -> Row | None:
    """The forecast for one quarter, or without one for the quarter that is reported next."""
    usable = [row for row in rows if row["consensus"] is not None and row["period_end_date"]
              and row["period"].endswith("Quarter")]
    if quarter:
        return next((row for row in usable if row["period_end_date"] == quarter), None)
    return min(usable, key=lambda row: row["period_end_date"], default=None)


def _limited(value: float) -> float:
    return max(-LIMIT, min(LIMIT, value))


def _before(now: Row, earlier: Row | None, percent: Callable[[Row, str], float]) -> Variables:
    """What the forecasts looked like before the news."""
    found = {"analysts": math.log1p(float(now["count"] or 0))}
    if now["recent"] is not None:
        found["recent forecasts higher"] = _limited(
            percent(now, "recent") - percent(now, "consensus"))
    if now["high"] is not None and now["low"] is not None:
        found["disagreement"] = _limited(percent(now, "high") - percent(now, "low"))
    if earlier:
        found["forecast rising"] = _limited(
            percent(now, "consensus") - percent(earlier, "consensus"))
    return found


def variables(results: list[Reaction], saved: dict, prices: dict[str, Days]
              ) -> tuple[dict[str, Variables], dict[str, Variables]]:
    """The variables from before the news, and the surprise, by filing. `results` are oldest first."""
    before, surprises, past = {}, {}, defaultdict(list)
    for one in results:
        close_day = around(one.article.published)[0]
        price = prices[one.symbol][close_day][1]
        splits = saved["splits"].get(one.symbol, [])

        def percent(row: Row, name: str, splits: list[Row] = splits, price: float = price) -> float:
            """An amount per share as a percentage of the price, both after all splits."""
            amount = float(row[name]) / split_factor(splits, date.fromisoformat(row["date"]))
            return amount / price * 100

        # The forecasts for the next quarter to be reported, now and four weeks earlier. The number
        # in the filing plays no part here: what is used before the news must not depend on it.
        rows = [saved["forecasts"].get(" ".join(key), []) for key in _forecast_keys(one)]
        ended = [row for row in (rows[0] if rows else [])
                 if row["period_end_date"] and (close_day - date.fromisoformat(
                     row["period_end_date"])).days <= LONGEST_WAIT]
        now = _forecast(ended, None)
        earlier = _forecast(rows[1], now["period_end_date"]) if now and len(rows) > 1 else None
        about = _before(now, earlier, percent) if now else {"no forecast": 1.0}

        # The surprises at earlier results that were over by the last close.
        known = [size for other, size in past[one.symbol] if context._known([other], close_day)]
        if known:
            about |= {"last surprise": known[-1],
                      "average surprise": fmean(known[-LAST_RESULTS:])}
        before[one.article.id] = about

        # The surprise in this filing.
        surprises[one.article.id] = {"no surprise known": 1.0}
        found = reported_in(one, saved["reported"].get(one.symbol, []))
        expected = _forecast(rows[0], found[0]) if found and rows else None
        if expected:
            day = direction_lab._day(one.article).isoformat()
            size = _limited(percent({"date": day, "reported": str(found[1])}, "reported")
                            - percent(expected, "consensus"))
            surprises[one.article.id] = {"surprise": size}
            past[one.symbol].append((one, size))
    return before, surprises


def with_products(surprise: Variables, article: Variables, about: Variables) -> Variables:
    """The surprise with what may change its meaning: guidance, and a rise before the news."""
    size = surprise.get("surprise")
    if not size:
        return surprise
    products = {f"surprise x {name}": size * article.get(asked, 0.0)
                for name, asked in GUIDANCE.items()}
    return surprise | products | {"surprise x trend 20 days": size * about.get("trend 20 days", 0.0)}


def load(folder: Path) -> dict:
    saved = _load(_path(folder))
    if not {"reported", "splits", "forecasts"} <= saved.keys():
        raise RuntimeError("no saved forecasts: run moonyz-research expectations --download")
    return saved


def coverage(results: list[Reaction], before: dict[str, Variables],
             surprises: dict[str, Variables]) -> str:
    """How many filings of each year have a forecast and a surprise. Nothing is left out silently."""
    years = defaultdict(list)
    for one in results:
        years[direction_lab._day(one.article).year].append(one.article.id)

    def line(year: int) -> str:
        keys = years[year]
        forecast = sum("no forecast" not in before[key] for key in keys)
        surprise = sum("surprise" in surprises[key] for key in keys)
        return f"{year:<8}{len(keys):>8}{forecast:>12}{surprise:>12}"
    return "\n".join([f"{'year':<8}{'filings':>8}{'forecast':>12}{'surprise':>12}",
                      *map(line, sorted(years))])
