"""Past option prices around company results: the download, and what a straddle earned.

A straddle is a call and a put with the same strike and expiry. It gains when the stock moves far,
whichever way, and loses when the stock moves less than the price of the two options allowed for.

It must be bought BEFORE the news, because options become cheaper once the results are out. So:

    bought    at the asking price, on the last day with prices up to the last close before the news
    sold      at the bid, on the first day with prices from the day of the next open
    return    = (call bid + put bid when sold) / (call ask + put ask when bought) - 1

The spread is therefore in the result, and no other costs are assumed. Commissions are left out.

The prices come from a free public database (DoltHub, post-no-preference/options). It has them only on
Mondays, Wednesdays and Fridays, for a few strikes, and for expiries from about two weeks away. So
some trades are bought a day early or sold a day late.
"""
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from moonyz.market import is_session

from .direction import Reaction, around
from .dolthub import Ask, Key, ask_all, ask_database
from .history import _load, research_folder

PRICE_DAYS = (0, 2, 4)      # Monday, Wednesday and Friday
TOGETHER = 25               # stocks and days in one request
NEAR = (0.3, 0.7)           # deltas close enough to 0.5 to be "at the money"
OLD_TICKERS = {"META": ("FB", date(2022, 6, 9)), "RTX": ("UTX", date(2020, 4, 3))}
Quote = dict[str, str]      # one row of the database


@dataclass(frozen=True)
class Straddle:
    """One straddle, bought before the news and sold after it. Prices are per share."""

    strike: float
    expiry: date
    paid: float       # both asking prices when bought
    middle: float     # halfway between bid and ask when bought
    received: float   # both bids when sold
    stock: float      # the price of the stock when bought, as the options imply it

    @property
    def gain(self) -> float:
        """What it earned, in percent of what was paid."""
        return (self.received / self.paid - 1) * 100

    @property
    def implied(self) -> float:
        """The move that the price allows for, in percent of the stock."""
        return self.middle / self.stock * 100


# The days on which there are prices.
def _has_prices(day: date) -> bool:
    return day.weekday() in PRICE_DAYS and is_session(day)


def _step(day: date, step: int) -> date:
    while not _has_prices(day):
        day += timedelta(days=step)
    return day


def trading_days(reaction: Reaction) -> tuple[date, date]:
    """The day to buy, before the news, and the day to sell, after the next open."""
    before, after = around(reaction.article.published)
    return _step(before, -1), _step(after, 1)


# The questions to the database. A key names what is saved: the day and ticker, and when selling also
# the strikes and expiries.
def buying_query(keys: list[Key]) -> str:
    """The options near the stock's price, for some days and tickers."""
    wanted = " OR ".join(f"(date = '{day}' AND act_symbol = '{symbol}')" for day, symbol in keys)
    return ("SELECT date, act_symbol, expiration, strike, call_put, bid, ask, delta "
            f"FROM option_chain WHERE ({wanted}) AND ABS(delta) BETWEEN {NEAR[0]} AND {NEAR[1]}")


def selling_query(keys: list[Key]) -> str:
    """Every option that may have been bought: some expiries, and a range of strikes."""
    wanted = " OR ".join(
        f"(date = '{day}' AND act_symbol = '{symbol}' AND strike BETWEEN {low} AND {high} "
        f"AND expiration IN ({', '.join(repr(expiry) for expiry in expiries)}))"
        for day, symbol, low, high, *expiries in keys)
    return ("SELECT date, act_symbol, expiration, strike, call_put, bid, ask "
            f"FROM option_chain WHERE {wanted}")


def ask_options(query: str) -> list[Quote]:
    return ask_database(query, "options")


# Picking the straddle.
def _number(quote: Quote, name: str) -> float:
    return float(quote[name] or 0)


def _both_sides(quotes: list[Quote]) -> dict[tuple[str, str], dict[str, Quote]]:
    """The call and the put of every expiry and strike that has both."""
    found = defaultdict(dict)
    for quote in quotes:
        found[quote["expiration"], quote["strike"]][quote["call_put"]] = quote
    return {key: pair for key, pair in found.items() if len(pair) == 2}


def _pairs(quotes: list[Quote]) -> dict[tuple[str, str], dict[str, Quote]]:
    """Only those that could be bought: with real prices on both sides."""
    return _both_sides([quote for quote in quotes
                        if 0 < _number(quote, "bid") <= _number(quote, "ask")])


def pick(bought: list[Quote], sold: list[Quote], sold_on: date) -> tuple[str, str] | None:
    """The shortest expiry listed on both days, then the strike closest to the stock's price.

    The database lists only three expiries a day, and which ones depends on the calendar. An expiry
    that it had dropped by the day of the sale cannot be used.
    """
    usable, listed = _pairs(bought), _both_sides(sold)
    return min((key for key in usable if key in listed and date.fromisoformat(key[0]) > sold_on),
               default=None,
               key=lambda key: (key[0], abs(_number(usable[key]["Call"], "delta") - 0.5)))


def straddle(bought: list[Quote], sold: list[Quote], sold_on: date) -> Straddle | None:
    """The straddle on one stock, or None if no option has prices on both days."""
    chosen = pick(bought, sold, sold_on)
    if not chosen:
        return None
    call, put = (_pairs(bought)[chosen][side] for side in ("Call", "Put"))
    middles = [(_number(one, "bid") + _number(one, "ask")) / 2 for one in (call, put)]
    strike = float(chosen[1])
    # A bid of zero when selling is a real result: the option had become worthless.
    return Straddle(strike, date.fromisoformat(chosen[0]),
                    _number(call, "ask") + _number(put, "ask"), sum(middles),
                    sum(_number(one, "bid") for one in _both_sides(sold)[chosen].values()),
                    strike + middles[0] - middles[1])


def _path(folder: Path) -> Path:
    return research_folder(folder) / "options.json"


def _ticker(symbol: str, day: date) -> str:
    """The ticker on a day, because the database keeps the old one."""
    old, until = OLD_TICKERS.get(symbol, (symbol, day))
    return old if day < until else symbol


def _buying_key(reaction: Reaction) -> Key:
    day = trading_days(reaction)[0]
    return day.isoformat(), _ticker(reaction.symbol, day)


def _selling_key(reaction: Reaction, bought: dict[str, list[Quote]]) -> Key | None:
    """The options to look up again, which are known only once the prices for buying are."""
    day = trading_days(reaction)[1]
    offered = [key for key in _pairs(bought.get(" ".join(_buying_key(reaction)), []))
               if date.fromisoformat(key[0]) > day]
    if not offered:
        return None
    strikes = sorted((strike for _, strike in offered), key=float)
    return (day.isoformat(), _ticker(reaction.symbol, day), strikes[0], strikes[-1],
            *sorted({expiry for expiry, _ in offered}))


def download(folder: Path, reactions: list[Reaction], ask: Ask = ask_options,
             sleep: Callable[[float], None] = time.sleep,
             say: Callable[[str], None] = print) -> list[str]:
    """Save the prices for buying, and then those for selling the same options."""
    path = _path(folder)
    problems = ask_all(path, "buying", [_buying_key(one) for one in reactions], buying_query,
                        ask, TOGETHER, sleep, say)
    bought = _load(path)["buying"]
    selling = [key for one in reactions if (key := _selling_key(one, bought))]
    return problems + ask_all(path, "selling", selling, selling_query, ask, TOGETHER, sleep, say)


def saved_straddles(folder: Path, reactions: list[Reaction]) -> dict[str, Straddle]:
    """The straddle around every filing for which all four prices were saved, by filing."""
    saved = _load(_path(folder))
    if not saved:
        raise RuntimeError("no saved option prices: run moonyz-research options")

    def one(reaction: Reaction) -> Straddle | None:
        key = _selling_key(reaction, saved["buying"])
        return straddle(saved["buying"][" ".join(_buying_key(reaction))],
                        saved.get("selling", {}).get(" ".join(key), []),
                        trading_days(reaction)[1]) if key else None
    found = {reaction.article.id: one(reaction) for reaction in reactions}
    return {key: trade for key, trade in found.items() if trade}
