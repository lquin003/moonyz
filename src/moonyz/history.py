"""Past news, Claude's saved reading of it, and past prices. Never touches the trading ledger."""
import json
import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path

from .analyst import SYSTEM, AnalystError, Ask, Reply, ask_claude, build_prompt, validate
from .condense import garbled, routine
from .config import Config
from .ledger import Ledger
from .market import NY, session
from .models import Article, Signal
from .rubric import Bar
from .sources import edgar
from .sources.base import fetch, make_id, parse_time
from .universe import universe

MARKET = "SPY"  # what "beat the market" is measured against
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"  # unofficial, and may stop working
SUBMISSION_FILES = "https://data.sec.gov/submissions/"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{:010d}.json"
HOUR = timedelta(hours=1)
MAX_FAILURES = 3
# Companies that changed SEC registration number: the number they filed under before.
FORMER_CIKS = {"XOM": 34088, "DIS": 1001039, "AVGO": 1649338}
SEC = threading.Lock()
# The first day after each model's training data ends, from Anthropic's model pages.
TRAINED_BEFORE = {"claude-sonnet-5-6": date(2026, 11, 1), "claude-opus-5-6": date(2026, 11, 1),
                  "claude-fable-5-2": date(2026, 7, 1), "claude-haiku-5-5": date(2026, 7, 1),
                  "claude-sonnet-4-6": date(2026, 2, 1), "claude-opus-4-6": date(2025, 9, 1),
                  "claude-haiku-4-5": date(2025, 8, 1)}
# Claude can see today's date, and would otherwise treat every past article as old news.
REPLAY = SYSTEM + """

This is a replay of past news. Judge each article as if the current time were its "read_at" time, \
which is when it was first seen. Ignore any later date you have been given, including today's, and \
do not treat an article as old or priced in because of it. Use nothing you know from after "read_at"."""
REPLAY_VERSION = 2  # raise it when the text above changes, so past news is read again
Seen = tuple[Signal, Article, datetime]  # and when the agent saw, or would have seen, the news


def parse_bars(data: bytes, now: datetime) -> list[Bar]:
    """Finished regular-session hours only. Yahoo adds a partial row for the current moment."""
    result = json.loads(data)["chart"]["result"][0]
    quote, out = result["indicators"]["quote"][0], []
    rows = zip(result.get("timestamp", []), quote.get("open", []), quote.get("close", []),
               strict=True)
    for stamp, opened, closed in rows:
        start = datetime.fromtimestamp(stamp, UTC)
        hours = session(start.astimezone(NY).date())
        if not hours or not hours[0] <= start < hours[1] or start.minute != 30:
            continue
        end = min(start + HOUR, hours[1].astimezone(UTC))
        if opened and closed and end <= now:
            out.append(Bar(start, end, opened, closed))
    return sorted(out, key=lambda b: b.start)


def fetch_bars(symbols: Iterable[str], now: datetime) -> tuple[dict[str, list[Bar]], list[str]]:
    def one(symbol: str):
        try:
            return symbol, parse_bars(fetch(
                CHART + symbol, agent="Mozilla/5.0", params={"range": "2y", "interval": "1h"}),
                now), None
        except Exception as error:
            return symbol, [], f"no prices for {symbol}: {type(error).__name__}"

    # The market comes first. Without it nothing can be compared, and when the connection is down
    # this gives up after one wait instead of one for every ticker.
    market = one(MARKET)
    if not market[1]:
        return {}, [market[2] or f"no prices for {MARKET}"]
    with ThreadPoolExecutor(4) as pool:
        found = [market, *pool.map(one, sorted({*symbols} - {MARKET}))]
    return {s: b for s, b, _ in found if b}, [e for _, _, e in found if e]


def next_run(published: datetime) -> datetime:
    """The first hourly run, at :35, that would have seen it."""
    run = published.replace(minute=35, second=0, microsecond=0)
    return run if run >= published else run + HOUR


def past_filings(env: dict[str, str], since: datetime) -> list[Article]:
    """8-Ks from every company on the list, without their text."""
    out, numbers = [], set()
    listed = [(cik, s) for cik, s in edgar.ticker_map(env).items() if s in universe()]
    for cik, symbol in [*listed, *((cik, s) for s, cik in FORMER_CIKS.items())]:
        data = json.loads(edgar._get(SUBMISSIONS.format(cik), env))
        pages = [data["filings"]["recent"]]
        for older in data["filings"].get("files", []):  # busy filers spill into extra files
            if older["filingTo"] >= since.date().isoformat():
                pages.append(json.loads(edgar._get(SUBMISSION_FILES + older["name"], env)))
        for page in pages:
            for form, number, items, accepted in zip(
                    page["form"], page["accessionNumber"], page["items"],
                    page["acceptanceDateTime"], strict=True):
                published = parse_time(accepted)
                if form != "8-K" or published < since or number in numbers:
                    continue  # around a change of number, one filing can appear under both
                numbers.add(number)
                url = (f"https://www.sec.gov/Archives/edgar/data/{cik}/{number.replace('-', '')}/"
                       f"{number}-index.htm")
                out.append(Article(id=make_id("edgar", url), source="edgar", url=url, cik=cik,
                                   title=f"8-K - {data['name']} ({cik:010d}) (Filer)",
                                   body=f"Items: {items}", published=published,
                                   symbols=(symbol,)))
    return out


def ledger_news(ledger: Ledger, since: datetime) -> list[Article]:
    """Matched news from the other sources that the agent already collected."""
    rows = ledger.rows("SELECT * FROM articles WHERE source!='edgar' AND symbols!='[]'")
    found = [Article(**{k: r[k] for k in ("id", "source", "url", "title", "body", "published")},
                     symbols=json.loads(r["symbols"])) for r in rows]
    return [a for a in found if a.published >= since]


def batches(articles: list[Article], size: int) -> list[list[Article]]:
    """Never two articles about one ticker together: the later one could give away the outcome."""
    out: list[list[Article]] = []
    for a in sorted(articles, key=lambda a: (a.published, a.id)):
        for batch in out:
            if len(batch) < size and not any(set(a.symbols) & set(b.symbols) for b in batch):
                batch.append(a)
                break
        else:
            out.append([a])
    return out


def with_text(a: Article, env: dict[str, str]) -> Article:
    """One download at a time: the SEC refuses requests that come too fast."""
    if a.source != "edgar":
        return a
    with SEC:
        try:
            body = edgar.full_text(a, env)
        except Exception:
            time.sleep(5)
            body = edgar.full_text(a, env)
    return a.model_copy(update={"body": body})


def replay_prompt(batch: list[Article], config: Config) -> str:
    data = json.loads(build_prompt(batch, config.analyst))
    for row, article in zip(data["articles"], batch, strict=True):
        row["read_at"] = next_run(article.published).isoformat()
    return json.dumps(data)


def _save(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1))
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def research_folder(folder: Path) -> Path:
    path = folder / "research"
    path.mkdir(exist_ok=True, mode=0o700)
    return path


def check_model(model: str, since: datetime) -> None:
    """A model must not have been trained on the period it is tested on."""
    known = TRAINED_BEFORE.get(model)
    if known is None:
        raise RuntimeError(f"add the end of {model}'s training data to TRAINED_BEFORE first")
    if since.date() < known:
        raise RuntimeError(f"{model} may already know what happened before {known}. "
                           "Look back fewer days, or use an older --model")


def collect(folder: Path, ledger: Ledger, config: Config, env: dict[str, str], now: datetime,
            days: int, ask: Ask | None = None, say: Callable[[str], None] = print) -> list[str]:
    """Ask Claude about past news once and keep the answers, so scoring can be repeated exactly.

    Each model has its own file. A run that stops halfway picks up where it left off.
    """
    ask = ask or partial(ask_claude, system=REPLAY)
    since = now - timedelta(days=days)
    check_model(config.analyst.model, since)
    path = research_folder(folder) / f"{config.analyst.model}.json"
    saved, problems = _load(path), []
    found = {a.id: a for a in [*past_filings(env, since), *ledger_news(ledger, since)]}
    key = f"{config.analyst.model} replay {REPLAY_VERSION}"
    new = [a for a in found.values() if saved.get(a.id, {}).get("model") != key]
    groups = batches(new, config.analyst.max_articles)
    say(f"{len(found)} past articles about your tickers, {len(new)} not yet read by "
        f"{config.analyst.model}: {len(groups)} Claude calls")
    failures = 0  # in a row; a usage limit would otherwise fail every remaining call
    count = threading.Lock()

    def read(batch: list[Article]):
        nonlocal failures
        if failures >= MAX_FAILURES:
            return batch, None, [], []
        ready, missing, skipped = [], [], []
        for a in batch:
            try:
                a = with_text(a, env)
                if garbled(a.body):
                    raise ValueError("garbled text")
                (skipped if routine(a.source, a.body) else ready).append(a)
            except Exception as error:
                missing.append(f"{a.url}: {type(error).__name__}")
        if not ready:
            return ready, Reply(output={"signals": []}), missing, skipped
        try:
            reply = ask(replay_prompt(ready, config), config.analyst, env)
        except AnalystError as error:
            reply = Reply(error=str(error))
        with count:
            failures = failures + 1 if reply.output is None else 0
        return ready, reply, missing, skipped

    with ThreadPoolExecutor(4) as pool:
        for number, (batch, reply, missing, skipped) in enumerate(pool.map(read, groups), 1):
            problems += missing
            for a in skipped:  # kept, because the no-AI model learns from these too
                saved[a.id] = {"model": key, "article": a.model_dump(mode="json"), "signals": []}
            if reply is None:
                continue
            if reply.output is None:
                problems.append(f"Claude call {number}: {reply.error}")
                continue
            signals, rejects = validate(reply.output, batch, config.limits.max_event_age_sessions)
            say(f"Claude call {number} of {len(groups)}: {len(batch)} articles, "
                f"{len(signals)} signals, {len(rejects)} rejected, "
                f"{reply.tokens_in:,} tokens in, {reply.tokens_out:,} out")
            for a in batch:
                saved[a.id] = {"model": key, "article": a.model_dump(mode="json"), "signals": [
                    s.model_dump(mode="json") for s in signals if s.article_id == a.id]}
            if rejects:
                saved[batch[0].id]["rejects"] = rejects
            _save(path, saved)
    if failures >= MAX_FAILURES:
        problems.append("Stopped after repeated failures. Run it again to continue")
    return problems


def replays(folder: Path) -> list[str]:
    """Models with saved answers."""
    return sorted(p.stem for p in research_folder(folder).glob("claude-*.json"))


def past_signals(folder: Path, model: str) -> tuple[list[Seen], int]:
    """Saved signals, and how many articles they came from."""
    saved = _load(research_folder(folder) / f"{model}.json")
    out = []
    for row in saved.values():
        article = Article(**row["article"])
        out += [(Signal(**s), article, next_run(article.published)) for s in row["signals"]]
    return out, len(saved)


def past_articles(folder: Path, model: str) -> list[tuple[Article, datetime]]:
    """Everything a model was shown, whether or not it made a call."""
    saved = _load(research_folder(folder) / f"{model}.json")
    found = [Article(**row["article"]) for row in saved.values()]
    return [(a, next_run(a.published)) for a in found]


def ledger_articles(ledger: Ledger, since: datetime) -> list[tuple[Article, datetime]]:
    """Current news about listed companies that the bot itself collected after `since`."""
    out = []
    for r in ledger.rows("SELECT * FROM articles WHERE status IN "
                         "('matched','analyzed','failed','routine')"):
        article = Article(**{k: r[k] for k in ("id", "source", "url", "title", "body",
                                               "published")}, symbols=json.loads(r["symbols"]))
        if article.published > since:
            out.append((article, datetime.fromisoformat(r["seen"])))
    return out


def ledger_signals(ledger: Ledger) -> tuple[list[Seen], int]:
    """Signals from the agent's own hourly runs, timed from when it really saw them."""
    out = []
    for r in ledger.rows("SELECT * FROM signals ORDER BY created, id"):
        a = ledger.rows("SELECT * FROM articles WHERE id=?", r["article_id"])[0]
        article = Article(**{k: a[k] for k in ("id", "source", "url", "title", "body",
                                               "published")}, symbols=json.loads(a["symbols"]))
        out.append((Signal(**{k: r[k] for k in Signal.model_fields}), article,
                    datetime.fromisoformat(r["created"])))
    return out, ledger.rows("SELECT COUNT(*) n FROM articles WHERE status='analyzed'")[0]["n"]
