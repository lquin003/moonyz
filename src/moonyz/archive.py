"""Downloads years of SEC filings and daily prices to the private folder, for training models.

Slow on purpose: the SEC refuses requests that come too fast. Each filing is saved as it arrives, so
a stopped download continues where it left off.
"""
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .history import CHART, MARKET, past_filings, research_folder
from .market import NY
from .models import Article
from .sources import edgar
from .sources.base import fetch
from .sources.edgar import ENCODED
from .universe import universe

PAUSE = 0.3           # seconds between filings, on top of the wait in edgar._get
WAITS = (5, 30, 120)  # seconds before each new try
MAX_FAILURES = 5      # filings in a row; by then the connection is gone or the SEC is refusing us


def _filings(folder: Path) -> Path:
    return research_folder(folder) / "filings.jsonl"


def saved_filings(folder: Path) -> list[Article]:
    """Everything downloaded so far, oldest first. A line cut short by a crash is skipped."""
    path, out = _filings(folder), {}
    if path.exists():
        with path.open() as lines:
            for line in lines:
                try:
                    article = Article(**json.loads(line))
                except ValueError:
                    continue
                if not ENCODED.search(article.body):  # saved before such files were left out
                    out[article.id] = article
    return sorted(out.values(), key=lambda a: (a.published, a.id))


def _text(article: Article, env: dict[str, str], sleep: Callable[[float], None]) -> str:
    for wait in (*WAITS, None):
        try:
            return edgar.full_text(article, env)
        except Exception:
            if wait is None:
                raise
            sleep(wait)
    raise AssertionError


def download_filings(folder: Path, env: dict[str, str], since: datetime,
                     say: Callable[[str], None] = print,
                     sleep: Callable[[float], None] = time.sleep) -> list[str]:
    have = {a.id for a in saved_filings(folder)}
    found = past_filings(env, since)
    todo = sorted((a for a in found if a.id not in have), key=lambda a: a.published, reverse=True)
    say(f"{len(found)} filings since {since:%Y-%m-%d}, {len(todo)} to download, newest first")
    problems, failures, path = [], 0, _filings(folder)
    path.touch(mode=0o600)
    with path.open("a") as out:
        if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            out.write("\n")  # the last run was cut off in the middle of a line
        for number, article in enumerate(todo, 1):
            try:
                body = _text(article, env, sleep)
            except Exception as error:
                failures += 1
                problems.append(f"{article.url}: {type(error).__name__}")
                if failures >= MAX_FAILURES:
                    problems.append("Stopped after repeated failures. Run it again to continue")
                    break
                continue
            failures = 0
            out.write(json.dumps(article.model_copy(update={"body": body}).model_dump(
                mode="json")) + "\n")
            out.flush()
            if number % 100 == 0:
                say(f"{number} of {len(todo)}, back to {article.published:%Y-%m-%d}, "
                    f"{path.stat().st_size / 1e6:.0f} MB, {len(problems)} problems")
            sleep(PAUSE)
    return problems


def parse_daily(data: bytes, today: str) -> list[list]:
    """[day, open, close, close adjusted for dividends and splits] for each finished day."""
    result = json.loads(data)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    rows = zip(result["timestamp"], quote["open"], quote["close"], adjusted, strict=True)
    days = [[datetime.fromtimestamp(t, UTC).astimezone(NY).date().isoformat(), o, c, a]
            for t, o, c, a in rows if o and c and a]
    return [d for d in days if d[0] < today]


def download_prices(folder: Path, now: datetime, say: Callable[[str], None] = print) -> list[str]:
    symbols = sorted({MARKET, *(s for s, x in universe().items() if x.tier != "inverse")})
    out, problems = {}, []
    for symbol in symbols:
        try:
            out[symbol] = parse_daily(fetch(
                CHART + symbol, agent="Mozilla/5.0", params={"range": "10y", "interval": "1d"}),
                now.astimezone(NY).date().isoformat())
        except Exception as error:
            problems.append(f"no daily prices for {symbol}: {type(error).__name__}")
    path = research_folder(folder) / "daily-prices.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(out))
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    say(f"Daily prices for {len(out)} tickers, {sum(map(len, out.values())):,} rows")
    return problems


def download(folder: Path, env: dict[str, str], now: datetime, years: int) -> list[str]:
    since = now - timedelta(days=round(365.25 * years))
    return download_prices(folder, now) + download_filings(folder, env, since)
