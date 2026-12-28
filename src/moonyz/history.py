"""Past news, Claude's saved reading of it, and past prices. Never touches the trading ledger."""
import json
import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import partial
from itertools import chain
from pathlib import Path

from .analyst import SYSTEM, AnalystError, Ask, Reply, ask_claude, build_prompt, validate
from .condense import garbled, routine
from .config import Config
from .ledger import Ledger, article_from, model_from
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


def fetch_bars(symbols: Iterable[str], now: datetime) -> tuple[dict[str, list[Bar]], list[str]]:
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


def next_run(published: datetime) -> datetime:
    """The first hourly run, at :35, that would have seen it."""
    run = published.replace(minute=35, second=0, microsecond=0)
    return run if run >= published else run + HOUR


def _filing_pages(company: dict, env: dict[str, str], since: datetime) -> list[dict]:
    """A company's lists of filings. Busy filers spill into extra files for older ones."""
    older = [file for file in company["filings"].get("files", [])
             if file["filingTo"] >= since.date().isoformat()]
    extra = [json.loads(edgar._get(SUBMISSION_FILES + file["name"], env)) for file in older]
    return [company["filings"]["recent"], *extra]


def _page_filings(page: dict, company: str, cik: int, symbol: str,
                  since: datetime) -> list[tuple[str, Article]]:
    """The 8-Ks on one page, each with its accession number: the SEC's own ID for a filing."""
    # The SEC sends each field as a separate list, all in the same order.
    fields = zip(page["form"], page["accessionNumber"], page["items"],
                 page["acceptanceDateTime"], strict=True)
    filings = [(number, items, parse_time(accepted)) for form, number, items, accepted in fields
               if form == "8-K"]
    return [(number, _filing(company, cik, symbol, number, items, published))
            for number, items, published in filings if published >= since]


def _filing(company: str, cik: int, symbol: str, number: str, items: str,
            published: datetime) -> Article:
    """A filing in the same form as the live feed gives it, still without its text."""
    url = (f"https://www.sec.gov/Archives/edgar/data/{cik}/{number.replace('-', '')}/"
           f"{number}-index.htm")
    return Article(id=make_id("edgar", url), source="edgar", url=url, cik=cik,
                   title=f"8-K - {company} ({cik:010d}) (Filer)", body=f"Items: {items}",
                   published=published, symbols=(symbol,))


def _company_filings(cik: int, symbol: str, env: dict[str, str],
                     since: datetime) -> list[tuple[str, Article]]:
    company = json.loads(edgar._get(SUBMISSIONS.format(cik), env))
    pages = [_page_filings(page, company["name"], cik, symbol, since)
             for page in _filing_pages(company, env, since)]
    return list(chain.from_iterable(pages))


def past_filings(env: dict[str, str], since: datetime) -> list[Article]:
    """8-Ks from every company on the list, without their text."""
    listed = [(cik, symbol) for cik, symbol in edgar.ticker_map(env).items()
              if symbol in universe()]
    former = [(cik, symbol) for symbol, cik in FORMER_CIKS.items()]

    # Around a change of number, one filing can appear under both. Keep the first.
    everything = chain.from_iterable(_company_filings(cik, symbol, env, since)
                                     for cik, symbol in [*listed, *former])
    filings: dict[str, Article] = {}
    for number, filing in everything:
        filings.setdefault(number, filing)
    return list(filings.values())


def ledger_news(ledger: Ledger, since: datetime) -> list[Article]:
    """Matched news from the other sources that the agent already collected."""
    matched = ledger.rows("SELECT * FROM articles WHERE source!='edgar' AND symbols!='[]'")
    articles = [article_from(record) for record in matched]
    return [article for article in articles if article.published >= since]


def _fits(article: Article, batch: list[Article], size: int) -> bool:
    """Whether the batch has room and holds nothing about the same tickers."""
    return len(batch) < size and all(
        set(article.symbols).isdisjoint(other.symbols) for other in batch)


def batches(articles: list[Article], size: int) -> list[list[Article]]:
    """Never two articles about one ticker together: the later one could give away the outcome."""
    groups: list[list[Article]] = []
    for article in sorted(articles, key=lambda article: (article.published, article.id)):
        # Use the first batch that fits, or start a new one.
        group = next((group for group in groups if _fits(article, group, size)), None)
        if group is None:
            groups.append([article])
        else:
            group.append(article)
    return groups


def with_text(article: Article, env: dict[str, str]) -> Article:
    """One download at a time: the SEC refuses requests that come too fast."""
    if article.source != "edgar":
        return article
    with SEC:
        # Try twice, because the SEC sometimes refuses a request for a moment.
        try:
            body = edgar.full_text(article, env)
        except Exception:
            time.sleep(5)
            body = edgar.full_text(article, env)
    return article.model_copy(update={"body": body})


def replay_prompt(batch: list[Article], config: Config) -> str:
    """The normal prompt, plus the time at which each article should be judged."""
    prompt = json.loads(build_prompt(batch, config.analyst))
    for entry, article in zip(prompt["articles"], batch, strict=True):
        entry["read_at"] = next_run(article.published).isoformat()
    return json.dumps(prompt)


def _save(path: Path, content: dict) -> None:
    """Private, and written to a new file first, so a crash cannot damage the old one."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=1))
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


@dataclass
class _Answer:
    """What came of one batch of articles."""

    articles: list[Article]                  # those shown to Claude
    reply: Reply | None                      # None if Claude was not asked, after too many failures
    missing: list[str] = field(default_factory=list)      # problems with getting the text
    skipped: list[Article] = field(default_factory=list)  # routine filings


class _ReplayReader:
    """Has Claude read batches of past news. Used by several threads at the same time."""

    def __init__(self, config: Config, env: dict[str, str], ask: Ask):
        self.config, self.env, self.ask = config, env, ask
        self.failures = 0  # in a row; a usage limit would otherwise fail every remaining call
        self.lock = threading.Lock()

    @property
    def gave_up(self) -> bool:
        return self.failures >= MAX_FAILURES

    def _prepare(self, batch: list[Article]) -> _Answer:
        """Fetch the text of each article, and set aside those that Claude should not see."""
        answer = _Answer([], None)
        for article in batch:
            try:
                article = with_text(article, self.env)
                if garbled(article.body):
                    raise ValueError("garbled text")
            except Exception as error:
                answer.missing.append(f"{article.url}: {type(error).__name__}")
                continue

            # What is left goes to Claude, except for routine filings.
            is_routine = routine(article.source, article.body)
            (answer.skipped if is_routine else answer.articles).append(article)
        return answer

    def read(self, batch: list[Article]) -> _Answer:
        if self.gave_up:
            return _Answer(batch, None)
        answer = self._prepare(batch)
        if not answer.articles:
            answer.reply = Reply(output={"signals": []})
            return answer

        # Ask Claude, and count failures in a row across all threads.
        try:
            answer.reply = self.ask(replay_prompt(answer.articles, self.config),
                                    self.config.analyst, self.env)
        except AnalystError as error:
            answer.reply = Reply(error=str(error))
        with self.lock:
            self.failures = self.failures + 1 if answer.reply.output is None else 0
        return answer


def _saved_answer(key: str, article: Article, signals: list[Signal]) -> dict:
    """One article with the signals Claude gave for it, as it is kept on disk."""
    return {"model": key, "article": article.model_dump(mode="json"),
            "signals": [signal.model_dump(mode="json") for signal in signals
                        if signal.article_id == article.id]}


def collect(folder: Path, ledger: Ledger, config: Config, env: dict[str, str], now: datetime,
            days: int, ask: Ask | None = None, say: Callable[[str], None] = print) -> list[str]:
    """Ask Claude about past news once and keep the answers, so scoring can be repeated exactly.

    Each model has its own file. A run that stops halfway picks up where it left off.
    """
    since = now - timedelta(days=days)
    check_model(config.analyst.model, since)

    # Find the news that this model has not read yet, and group it into calls.
    path = research_folder(folder) / f"{config.analyst.model}.json"
    saved, problems = _load(path), []
    key = f"{config.analyst.model} replay {REPLAY_VERSION}"
    available = {article.id: article
                 for article in [*past_filings(env, since), *ledger_news(ledger, since)]}
    unread = [article for article in available.values()
              if saved.get(article.id, {}).get("model") != key]
    groups = batches(unread, config.analyst.max_articles)
    say(f"{len(available)} past articles about your tickers, {len(unread)} not yet read by "
        f"{config.analyst.model}: {len(groups)} Claude calls")

    # Four calls at a time. Answers are saved as they come in.
    reader = _ReplayReader(config, env, ask or partial(ask_claude, system=REPLAY))
    with ThreadPoolExecutor(4) as pool:
        for number, answer in enumerate(pool.map(reader.read, groups), 1):
            # Routine filings are kept too, because the no-AI model learns from them.
            problems += answer.missing
            saved |= {article.id: _saved_answer(key, article, []) for article in answer.skipped}
            reply = answer.reply
            if reply is None:
                continue
            if reply.output is None:
                problems.append(f"Claude call {number}: {reply.error}")
                continue

            # Keep the signals that hold up, and the reasons why others did not.
            signals, rejects = validate(reply.output, answer.articles,
                                        config.limits.max_event_age_sessions)
            say(f"Claude call {number} of {len(groups)}: {len(answer.articles)} articles, "
                f"{len(signals)} signals, {len(rejects)} rejected, "
                f"{reply.tokens_in:,} tokens in, {reply.tokens_out:,} out")
            saved |= {article.id: _saved_answer(key, article, signals)
                      for article in answer.articles}
            if rejects:
                saved[answer.articles[0].id]["rejects"] = rejects
            _save(path, saved)
    if reader.gave_up:
        problems.append("Stopped after repeated failures. Run it again to continue")
    return problems


def replays(folder: Path) -> list[str]:
    """Models with saved answers."""
    return sorted(path.stem for path in research_folder(folder).glob("claude-*.json"))


def past_signals(folder: Path, model: str) -> tuple[list[Seen], int]:
    """Saved signals, and how many articles they came from."""
    saved = _load(research_folder(folder) / f"{model}.json")
    signals = []
    for answer in saved.values():
        article = Article(**answer["article"])
        signals += [(Signal(**signal), article, next_run(article.published))
                    for signal in answer["signals"]]
    return signals, len(saved)


def past_articles(folder: Path, model: str) -> list[tuple[Article, datetime]]:
    """Everything a model was shown, whether or not it made a call."""
    saved = _load(research_folder(folder) / f"{model}.json")
    articles = [Article(**answer["article"]) for answer in saved.values()]
    return [(article, next_run(article.published)) for article in articles]


def ledger_articles(ledger: Ledger, since: datetime) -> list[tuple[Article, datetime]]:
    """Current news about listed companies that the bot itself collected after `since`."""
    records = ledger.rows("SELECT * FROM articles WHERE status IN "
                          "('matched','analyzed','failed','routine')")
    collected = [(article_from(record), datetime.fromisoformat(record["seen"]))
                 for record in records]
    return [(article, seen) for article, seen in collected if article.published > since]


def ledger_signals(ledger: Ledger) -> tuple[list[Seen], int]:
    """Signals from the agent's own hourly runs, timed from when it really saw them."""
    # Each signal with the article it came from.
    signals = []
    for record in ledger.rows("SELECT * FROM signals ORDER BY created, id"):
        [article] = ledger.rows("SELECT * FROM articles WHERE id=?", record["article_id"])
        signals.append((model_from(Signal, record), article_from(article),
                        datetime.fromisoformat(record["created"])))

    [analyzed] = ledger.rows("SELECT COUNT(*) AS total FROM articles WHERE status='analyzed'")
    return signals, analyzed["total"]
