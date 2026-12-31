"""Downloads dated measures of what people thought before the news, to the private folder.

- company news: how positive the news about a company was, and how much there was (GDELT)
- news sentiment: the tone of economic news in US newspapers (Federal Reserve Bank of San Francisco)
- short interest: how many shares were borrowed to bet on a fall (FINRA, twice a month)
- world events: Wikipedia's page of each day's events, as it read the next afternoon

None of these asks investors what they think. They are stand-ins for it. Slow on purpose: GDELT
allows one request every five seconds. Every answer is saved, so a stopped download continues.
"""
import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from functools import partial
from io import BytesIO
from pathlib import Path

import httpx
import openpyxl

from moonyz.sources.base import fetch
from moonyz.universe import universe

from .history import _load, _save, research_folder

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
SENTIMENT = "https://www.frbsf.org/wp-content/uploads/news_sentiment_data.xlsx"
SHORTS = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
AGENT = "news-research/0.1"
FIRST = date(2017, 1, 1)         # GDELT's archive of articles starts here
MODES = {"tone": "timelinetone", "volume": "timelinevol"}
PAUSE = 8.0                      # seconds between requests to GDELT
EVENT_PAUSE = 2.5                # seconds between requests to Wikipedia
WAITS = (60, 180)                # seconds to wait when GDELT says it is too busy
MAX_FAILURES = 4                 # companies in a row; by then GDELT is refusing us
SHORT_ROWS = 1000

# The parts of a day's events that can move markets. Sports, arts and accidents are left out.
TOPICS = ("armed conflicts", "business and econom", "international relations", "politics and elect")


def parse_timeline(data: bytes) -> list[list]:
    """[day, value] from an answer by GDELT. Raises ValueError if it is a message instead."""
    timeline = json.loads(data).get("timeline") or [{"data": []}]
    return [[datetime.strptime(point["date"][:8], "%Y%m%d").date().isoformat(), point["value"]]
            for point in timeline[0]["data"]]


def company_query(symbol: str) -> str:
    """The company's names as listed in universe.csv, in English news."""
    pattern = universe()[symbol].pattern.pattern
    names = re.sub(r"\\(.)", r"\1", pattern[pattern.index("(?:") + 3:pattern.rindex(")(?!")])
    quoted = [f'"{name}"' for name in names.split("|")]
    joined = f"({' OR '.join(quoted)})" if len(quoted) > 1 else quoted[0]
    return f"{joined} sourcelang:english"


def _ask_gdelt(symbol: str, mode: str, until: date, sleep: Callable[[float], None]) -> list[list]:
    """One timeline. Waits and tries again when GDELT is busy."""
    params = {"query": company_query(symbol), "mode": MODES[mode], "format": "json",
              "startdatetime": f"{FIRST:%Y%m%d}000000", "enddatetime": f"{until:%Y%m%d}000000"}
    for wait in (*WAITS, None):
        sleep(PAUSE)
        try:
            return parse_timeline(fetch(GDELT, agent=AGENT, params=params))
        except (httpx.HTTPError, ValueError):
            if wait is None:
                raise
            sleep(wait)
    return []


def download_company_news(folder: Path, now: datetime, say: Callable[[str], None] = print,
                          sleep: Callable[[float], None] = time.sleep) -> list[str]:
    """The tone and amount of news about every company. Returns the problems."""
    path, problems, failures = research_folder(folder) / "company-news.json", [], 0
    saved = _load(path)
    companies = [symbol for symbol, listing in universe().items()
                 if listing.tier in ("large", "small")]
    missing = [(symbol, mode) for symbol in companies for mode in MODES
               if mode not in saved.get(symbol, {})]
    for number, (symbol, mode) in enumerate(missing, 1):
        # A few refusals in a row mean that going on is pointless, and impolite.
        try:
            found = _ask_gdelt(symbol, mode, now.date(), sleep)
        except (httpx.HTTPError, ValueError) as error:
            failures += 1
            problems.append(f"no {mode} for {symbol}: {type(error).__name__}")
            if failures >= MAX_FAILURES:
                return [*problems, "Stopped: GDELT keeps refusing. Run it again later to continue"]
            continue
        failures = 0
        saved.setdefault(symbol, {})[mode] = found
        _save(path, saved)
        say(f"{number} of {len(missing)}: {symbol} {mode}, {len(found)} points")
    return problems


def parse_sentiment(data: bytes) -> list[list]:
    """[day, value] from the San Francisco Fed's spreadsheet."""
    sheet = openpyxl.load_workbook(BytesIO(data), read_only=True)["Data"]
    return [[day.date().isoformat(), value] for day, value, *_ in sheet.iter_rows(values_only=True)
            if isinstance(day, datetime) and value is not None and day.date() >= FIRST]


def _shorts(symbol: str) -> list[list]:
    """[day, shares sold short, days of trading needed to buy them back], oldest first."""
    query = {"limit": SHORT_ROWS, "compareFilters": [
        {"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": symbol}]}
    response = httpx.post(SHORTS, json=query, timeout=30,
                          headers={"Accept": "application/json", "User-Agent": AGENT})
    response.raise_for_status()
    rows = response.json() if response.content else []
    return sorted([row["settlementDate"], row["currentShortPositionQuantity"],
                   row["daysToCoverQuantity"]] for row in rows)


def download_measures(folder: Path, say: Callable[[str], None] = print) -> None:
    """News sentiment and short interest."""
    found = {"news sentiment": parse_sentiment(fetch(SENTIMENT, agent=AGENT))}
    say(f"news sentiment: {len(found['news sentiment'])} days")
    companies = [symbol for symbol, listing in universe().items()
                 if listing.tier in ("large", "small")]
    with ThreadPoolExecutor(3) as pool:
        found["short interest"] = dict(zip(companies, pool.map(_shorts, companies), strict=True))
    rows = [len(row) for row in found["short interest"].values()]
    say(f"short interest: {len(rows)} companies, {min(rows)} to {max(rows)} reports each")
    _save(research_folder(folder) / "mood.json", found)


def plain(wikitext: str) -> list[str]:
    """The events of one day as plain sentences, only from the topics that can move markets."""
    # Leave out comments, sources and formatting. A link keeps the text that readers see.
    text = re.sub(r"<!--.*?-->|<ref.*?(?:/>|</ref>)", "", wikitext, flags=re.DOTALL)
    text = re.sub(r"\[https?://[^\]]*\]", "", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]|]*)\]\]", r"\1", text)

    # Headings are bold lines. Only the deepest bullets are sentences; the others name a subject.
    events, wanted = [], False
    for line in text.splitlines():
        if line.startswith(("'''", ";")):
            wanted = any(topic in line.lower() for topic in TOPICS)
        elif wanted and line.startswith("*"):
            sentence = re.sub(r"'{2,}", "", line.lstrip("*")).strip()
            if len(sentence.split()) >= 8:
                events.append(sentence)
    return events


def _events(day: date) -> list[str]:
    """One day's events, from the version of the page that existed the next day at 20:00 UTC."""
    until = datetime(day.year, day.month, day.day, 20, tzinfo=UTC) + timedelta(days=1)
    params = {"action": "query", "format": "json", "formatversion": "2", "prop": "revisions",
              "titles": f"Portal:Current events/{day.year} {day:%B} {day.day}", "rvlimit": "1",
              "rvstart": until.isoformat().replace("+00:00", "Z"), "rvprop": "timestamp|content",
              "rvslots": "main"}
    page = json.loads(fetch(WIKIPEDIA, agent=AGENT, params=params))["query"]["pages"][0]
    versions = page.get("revisions", [])
    return plain(versions[0]["slots"]["main"]["content"]) if versions else []


def _patiently(ask: Callable[[], list[str]], sleep: Callable[[float], None]) -> list[str]:
    """One request, with a pause before it, and longer waits when the site is too busy."""
    for wait in WAITS:
        sleep(EVENT_PAUSE)
        try:
            return ask()
        except httpx.HTTPError:
            sleep(wait)
    return ask()


def download_events(folder: Path, first: date, last: date, say: Callable[[str], None] = print,
                    sleep: Callable[[float], None] = time.sleep) -> None:
    """World events for every day of a period that is not saved yet."""
    path = research_folder(folder) / "world-events.json"
    saved = _load(path)
    days = [first + timedelta(days=number) for number in range((last - first).days + 1)]
    for day in [day for day in days if day.isoformat() not in saved]:
        saved[day.isoformat()] = _patiently(partial(_events, day), sleep)
        _save(path, saved)
    empty = [day.isoformat() for day in days if not saved[day.isoformat()]]
    say(f"world events: {len(days)} days, {len(empty)} without any {empty[:5]}")
