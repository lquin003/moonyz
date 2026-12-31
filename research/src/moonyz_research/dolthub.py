"""Slow, careful downloads from DoltHub, a host of free public databases.

Every request waits up to 50 seconds whatever it asks, so each asks for many things at once. Every
answer is saved, so a stopped download continues.
"""
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from .history import _load, _save

DATABASES = "https://www.dolthub.com/api/v1alpha1/post-no-preference/"
AGENT = "news-research/0.1"
AT_ONCE = 3                 # requests at the same time; the databases are free and slow
TRIES = 3
TIMEOUT = 70.0              # seconds; the database itself gives up after about 50
PAUSE = 5.0                 # seconds before trying again
MAX_FAILURES = 6            # requests in a row; by then the database is refusing us
MOST_ROWS = 1000            # an answer this long may have been cut off
Row = dict[str, str]
Key = tuple[str, ...]       # names what is saved, such as a day and a ticker
Ask = Callable[[str], list[Row]]
Sort = Callable[[list[Key], list[Row]], dict[str, list[Row]]]


def ask_database(query: str, database: str) -> list[Row]:
    """The rows of one answer. Raises ValueError if it is an error or may be incomplete."""
    response = httpx.get(DATABASES + database + "/master", params={"q": query}, timeout=TIMEOUT,
                         headers={"User-Agent": AGENT})
    response.raise_for_status()
    answer = response.json()
    if answer["query_execution_status"] != "Success" or len(answer["rows"]) >= MOST_ROWS:
        raise ValueError(answer["query_execution_message"] or "the answer may be cut off")
    return answer["rows"]


def _patiently(ask: Ask, query: str, sleep: Callable[[float], None]) -> list[Row] | None:
    """Try a few times. None if the database keeps failing."""
    for _ in range(TRIES):
        try:
            return ask(query)
        except (httpx.HTTPError, ValueError):
            sleep(PAUSE)
    return None


def sort_rows(keys: list[Key], rows: list[Row]) -> dict[str, list[Row]]:
    """The rows of each day and ticker. Without rows it is saved as empty: there was no data."""
    found = defaultdict(list)
    for row in rows:
        found[row["date"], row["act_symbol"]].append(row)
    return {" ".join(key): found[key[:2]] for key in keys}


def ask_all(path: Path, part: str, keys: list[Key], build: Callable[[list[Key]], str], ask: Ask,
            together: int, sleep: Callable[[float], None], say: Callable[[str], None],
            sort: Sort = sort_rows) -> list[str]:
    """Ask what is not saved yet, and keep every answer, so a stopped download continues."""
    saved, problems, failures = _load(path), [], 0
    done = saved.setdefault(part, {})
    missing = [key for key in dict.fromkeys(keys) if " ".join(key) not in done]
    groups = [missing[start:start + together] for start in range(0, len(missing), together)]
    for start in range(0, len(groups), AT_ONCE):
        now = groups[start:start + AT_ONCE]
        with ThreadPoolExecutor(AT_ONCE) as pool:
            answers = list(pool.map(lambda group: _patiently(ask, build(group), sleep), now))
        for group, rows in zip(now, answers, strict=True):
            if rows is not None:
                done |= sort(group, rows)
        _save(path, saved)
        problems += [f"no answer about {part} for {len(group)} stocks and days"
                     for group, rows in zip(now, answers, strict=True) if rows is None]

        # Stop when nothing gets through any more.
        failures = failures + len(now) if all(rows is None for rows in answers) else 0
        if failures >= MAX_FAILURES:
            return [*problems, "Stopped: the database keeps failing. Run it again to continue"]
        say(f"{part}: {start + len(now)} of {len(groups)} requests")
    return problems
