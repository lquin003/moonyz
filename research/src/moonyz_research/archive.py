"""Downloads years of SEC filings and daily prices to the private folder, for training models.

Slow on purpose: the SEC refuses requests that come too fast. Each filing is saved as it arrives, so
a stopped download continues where it left off.
"""
import json
import os
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from moonyz.market import NY, is_open
from moonyz.models import Article
from moonyz.prices import CHART, MARKET
from moonyz.rubric import Bar
from moonyz.sources import edgar
from moonyz.sources.base import fetch
from moonyz.sources.edgar import ENCODED
from moonyz.universe import universe

from .history import past_filings, research_folder

PAUSE = 0.3           # seconds between filings, on top of the wait in edgar._get
WAITS = (5, 30, 120)  # seconds before each new try
MAX_FAILURES = 5      # filings in a row; by then the connection is gone or the SEC is refusing us


def _filings(folder: Path) -> Path:
    return research_folder(folder) / "filings.jsonl"


def _filing(line: str) -> Article | None:
    """One saved line, or None if it has to be downloaded again."""
    try:
        filing = Article(**json.loads(line))
    except ValueError:
        return None
    # Some were saved before attached PDFs were left out of the text.
    return None if ENCODED.search(filing.body) else filing


def saved_filings(folder: Path) -> list[Article]:
    """Everything downloaded so far, oldest first. A line cut short by a crash is skipped."""
    path = _filings(folder)
    if not path.exists():
        return []
    with path.open() as lines:
        filings = {filing.id: filing for filing in map(_filing, lines) if filing}
    return sorted(filings.values(), key=lambda filing: (filing.published, filing.id))


def _text(article: Article, env: dict[str, str], sleep: Callable[[float], None]) -> str:
    """A filing's text. Waits longer after each failure, and the last try may fail for good."""
    for wait in WAITS:
        try:
            return edgar.full_text(article, env)
        except Exception:
            sleep(wait)
    return edgar.full_text(article, env)


def download_filings(folder: Path, env: dict[str, str], since: datetime,
                     say: Callable[[str], None] = print,
                     sleep: Callable[[float], None] = time.sleep) -> list[str]:
    """Save the text of every filing that is not saved yet. Returns the problems."""
    # Compare what exists with what is already here.
    have = {filing.id for filing in saved_filings(folder)}
    available = past_filings(env, since)
    missing = sorted((filing for filing in available if filing.id not in have),
                     key=lambda filing: filing.published, reverse=True)
    say(f"{len(available)} filings since {since:%Y-%m-%d}, {len(missing)} to download, "
        "newest first")

    problems, failures, path = [], 0, _filings(folder)
    path.touch(mode=0o600)
    with path.open("a") as file:
        if path.stat().st_size and not _ends_with_newline(path):
            file.write("\n")  # the last run was cut off in the middle of a line

        for number, filing in enumerate(missing, 1):
            # A few failures in a row mean that going on is pointless.
            try:
                body = _text(filing, env, sleep)
            except Exception as error:
                failures += 1
                problems.append(f"{filing.url}: {type(error).__name__}")
                if failures >= MAX_FAILURES:
                    problems.append("Stopped after repeated failures. Run it again to continue")
                    break
                continue
            failures = 0

            # Save each filing at once, so that nothing is lost if the run stops.
            complete = filing.model_copy(update={"body": body})
            file.write(json.dumps(complete.model_dump(mode="json")) + "\n")
            file.flush()
            if number % 100 == 0:
                say(f"{number} of {len(missing)}, back to {filing.published:%Y-%m-%d}, "
                    f"{path.stat().st_size / 1e6:.0f} MB, {len(problems)} problems")
            sleep(PAUSE)
    return problems


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as file:
        file.seek(-1, os.SEEK_END)
        return file.read() == b"\n"


def parse_daily(data: bytes, today: str) -> list[list]:
    """[day, open, close, close adjusted for dividends and splits] for each finished day."""
    # Yahoo sends each kind of price as a separate list, in the same order as the times.
    result = json.loads(data)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    adjusted_closes = result["indicators"]["adjclose"][0]["adjclose"]
    prices = zip(result["timestamp"], quote["open"], quote["close"], adjusted_closes, strict=True)

    # Leave out days with a missing price, and today, which is not over.
    days = [[datetime.fromtimestamp(stamp, UTC).astimezone(NY).date().isoformat(),
             opened, closed, adjusted]
            for stamp, opened, closed, adjusted in prices if opened and closed and adjusted]
    return [day for day in days if day[0] < today]


def download_prices(folder: Path, now: datetime, say: Callable[[str], None] = print) -> list[str]:
    """Save ten years of daily prices for every normal ticker. Returns the problems."""
    symbols = sorted({MARKET, *(symbol for symbol, listing in universe().items()
                                if listing.tier != "inverse")})
    today = now.astimezone(NY).date().isoformat()
    prices, problems = {}, []
    for symbol in symbols:
        try:
            page = fetch(CHART + symbol, agent="Mozilla/5.0",
                         params={"range": "10y", "interval": "1d"})
            prices[symbol] = parse_daily(page, today)
        except Exception as error:
            problems.append(f"no daily prices for {symbol}: {type(error).__name__}")

    # Written to a new file first, so a crash cannot damage the old one.
    path = research_folder(folder) / "daily-prices.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(prices))
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    say(f"Daily prices for {len(prices)} tickers, {sum(map(len, prices.values())):,} rows")
    return problems


def parse_outside(data: bytes) -> list[Bar]:
    """Hourly prices from before the market opens and after it closes. Few trades are behind them."""
    result = json.loads(data)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    prices = zip(result["timestamp"], quote["open"], quote["close"], strict=True)
    bars = [Bar(start := datetime.fromtimestamp(stamp, UTC), start + timedelta(hours=1), opened,
                closed) for stamp, opened, closed in prices if opened and closed]
    return [bar for bar in bars if not is_open(bar.start)]


def outside_prices(symbols: Iterable[str]) -> dict[str, list[Bar]]:
    """Two years of hourly prices from outside market hours, for each ticker that has them."""
    def one(symbol: str) -> list[Bar]:
        try:
            return parse_outside(fetch(CHART + symbol, agent="Mozilla/5.0", params={
                "range": "2y", "interval": "1h", "includePrePost": "true"}))
        except Exception:
            return []
    symbols = sorted(symbols)
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(symbols, pool.map(one, symbols), strict=True))


def download(folder: Path, env: dict[str, str], now: datetime, years: int) -> list[str]:
    since = now - timedelta(days=round(365.25 * years))
    return download_prices(folder, now) + download_filings(folder, env, since)
