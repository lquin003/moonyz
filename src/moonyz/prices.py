"""Past hourly prices from Yahoo. Only ticker symbols are sent."""
import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import partial

from .market import NY, session
from .rubric import Bar
from .sources.base import fetch
from .universe import universe

MARKET = "SPY"  # what "beat the market" is measured against
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"  # unofficial, and may stop working
HOUR = timedelta(hours=1)
Prices = tuple[dict[str, list[Bar]], list[str]]  # the hours of each ticker, and any problems


def _finished_hour(stamp: int, opened: float | None, closed: float | None,
                   now: datetime) -> Bar | None:
    """One hour of regular trading, or None if it is outside those hours, unfinished or empty."""
    start = datetime.fromtimestamp(stamp, UTC)
    hours = session(start.astimezone(NY).date())
    if not hours or not hours[0] <= start < hours[1] or start.minute != 30:
        return None
    end = min(start + HOUR, hours[1].astimezone(UTC))
    return Bar(start, end, opened, closed) if opened and closed and end <= now else None


def parse_bars(data: bytes, now: datetime) -> list[Bar]:
    """Finished regular-session hours only. Yahoo adds a partial row for the current moment."""
    # Yahoo sends each kind of price as a separate list, in the same order as the times.
    result = json.loads(data)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    prices = zip(result.get("timestamp", []), quote.get("open", []), quote.get("close", []),
                 strict=True)
    bars = [_finished_hour(stamp, opened, closed, now) for stamp, opened, closed in prices]
    return sorted((bar for bar in bars if bar), key=lambda bar: bar.start)


def _symbol_bars(symbol: str, now: datetime) -> tuple[str, list[Bar], str | None]:
    """Two years of hourly prices for one ticker, or the problem with getting them."""
    try:
        page = fetch(CHART + symbol, agent="Mozilla/5.0", params={"range": "2y", "interval": "1h"})
        return symbol, parse_bars(page, now), None
    except Exception as error:
        return symbol, [], f"no prices for {symbol}: {type(error).__name__}"


def fetch_bars(symbols: Iterable[str], now: datetime) -> Prices:
    """Hourly prices by ticker, and a list of problems. The market is always included."""
    # The market comes first. Without it nothing can be compared, and when the connection is down
    # this gives up after one wait instead of one for every ticker.
    market = _symbol_bars(MARKET, now)
    if not market[1]:
        return {}, [market[2] or f"no prices for {MARKET}"]

    # The rest, four at a time.
    others = sorted({*symbols} - {MARKET})
    with ThreadPoolExecutor(4) as pool:
        results = [market, *pool.map(partial(_symbol_bars, now=now), others)]
    return ({symbol: bars for symbol, bars, _ in results if bars},
            [problem for _, _, problem in results if problem])


def all_prices(now: datetime) -> Prices:
    """Hourly prices of every normal ticker, because the random picks draw from all of them."""
    symbols = [symbol for symbol, listing in universe().items() if listing.tier != "inverse"]
    bars, missing = fetch_bars(symbols, now)
    if not bars:
        raise RuntimeError(f"{missing[0]}. Is the connection down? Nothing was changed.")
    return bars, missing
