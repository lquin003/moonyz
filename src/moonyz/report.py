"""Daily Markdown files, kept in the private folder: a trading report and the news behind it."""
import json
from datetime import datetime
from itertools import chain
from pathlib import Path

from .ledger import Ledger
from .market import NY
from .models import Position
from .universe import FDA_ETFS

SOURCE_NAMES = {"edgar": "SEC filing", "wires": "PR Newswire", "fda": "FDA",
                "trials": "ClinicalTrials.gov"}
OUTCOMES = {"stale": "too old to trade on when moonyz first saw it",
            "ignored": "skipped: not about a ticker on the list, or a law firm ad",
            "matched": "waiting for Claude", "analyzed": "read by Claude, no usable signal",
            "routine": "skipped: a routine filing, such as a shareholder vote",
            "failed": "Claude could not read it"}
MAX_OTHER = 40      # headlines listed about companies that are not on the list
EXCERPT = 400       # characters shown from the start of an article


def _gain(position) -> float:
    """Profit or loss of a closed position, after fees."""
    sign = 1 if position["side"] == "long" else -1
    change = position["exit_price"] - position["entry_price"]
    return change * position["qty"] * sign - position["fee"]


def _results(ledger: Ledger, mode: str) -> list[str]:
    """A table of closed trades, by kind of trade."""
    lines = ["| Group | Closed trades | Wins | Profit or loss |", "|---|---|---|---|"]
    groups = {"Long": "side='long' AND tier!='inverse'", "Inverse ETFs": "tier='inverse'",
              "Paper shorts": "side='short'"}
    for name, condition in groups.items():
        # A gain after fees counts as a win.
        closed = ledger.rows(f"SELECT * FROM positions WHERE mode=? AND closed IS NOT NULL"
                             f" AND {condition}", mode)
        gains = [_gain(position) for position in closed]
        lines.append(f"| {name} | {len(gains)} | {sum(gain > 0 for gain in gains)} "
                     f"| ${sum(gains):+.2f} |")
    return lines


def _cell(text: str) -> str:
    """Text on one line, without the character that would split a table."""
    return " ".join(str(text).split()).replace("|", "/")


def _midnight(now: datetime) -> datetime:
    """The start of the current day in New York."""
    return now.astimezone(NY).replace(hour=0, minute=0, second=0, microsecond=0)


def _when(value: str) -> datetime:
    """A saved time, in New York time."""
    return datetime.fromisoformat(value).astimezone(NY)


def _position_line(position: Position) -> str:
    return (f"- {position.symbol} {position.side} {position.qty:g} at "
            f"${position.entry_price:.2f}, since {position.opened.astimezone(NY):%Y-%m-%d}")


def _decision_line(decision) -> str:
    return (f"- {_cell(decision['symbol'])} {decision['action']}: "
            f"{'yes' if decision['approved'] else 'no'}, {_cell(decision['reason'])}")


def _usage_line(calls: list) -> str:
    tokens_in = sum(call["input_tokens"] for call in calls)
    tokens_out = sum(call["output_tokens"] for call in calls)
    cost = sum(call["cost_usd"] for call in calls)
    return (f"{len(calls)} calls, {tokens_in:,} tokens in, {tokens_out:,} out "
            f"(${cost:.3f} at list price)")


def render(ledger: Ledger, mode: str, now: datetime) -> str:
    """The daily trading report."""
    midnight = _midnight(now)

    def today(table: str) -> list:
        return [record for record in ledger.rows(f"SELECT * FROM {table}")
                if datetime.fromisoformat(record["time"]) >= midnight]

    # The account: whether buying is halted, what it is worth and how trades have gone.
    lines = [f"# moonyz {midnight.date()} ({mode})", ""]
    if halt := ledger.get(f"halt:{mode}"):
        lines += [f"**New buys are halted: {halt}.** Clear with `moonyz reset-halt`.", ""]
    equity = ledger.rows("SELECT value FROM equity WHERE mode=? ORDER BY time DESC LIMIT 1", mode)
    value = f"${equity[0]['value']:.2f}" if equity else "not measured yet"
    lines += [f"Account value (excluding paper shorts): {value}", "",
              "## Results so far", *_results(ledger, mode), "",
              "Too few trades to show whether the strategy works; see docs/ARCHITECTURE.md.", ""]

    # What it holds, and what it decided today.
    positions = [_position_line(position) for position in ledger.positions(mode)]
    decisions = [_decision_line(decision) for decision in today("decisions")
                 if decision["mode"] == mode]
    lines += ["## Open positions", *(positions or ["None"]), "",
              "## Decisions today", *(decisions or ["None"]), ""]

    # What it cost, and what went wrong.
    problems = [f"- {_when(event['time']):%H:%M} {event['kind']}: {_cell(event['detail'])}"
                for event in today("events")]
    lines += ["## Claude usage today", _usage_line(today("usage")), "",
              "## Problems today", *(problems or ["None"])]
    return "\n".join(lines) + "\n"


def _source_name(record) -> str:
    return SOURCE_NAMES.get(record["source"], record["source"])


def _signal_lines(ledger: Ledger, signal) -> list[str]:
    """What Claude said, and the latest decision about it if there is one."""
    opinion = (f"{signal['symbol']} {signal['direction']}, {signal['confidence']:.0%} confident. "
               f"{_cell(signal['reason'])}")
    decisions = ledger.rows(
        "SELECT * FROM decisions WHERE signal_id=? ORDER BY id DESC LIMIT 1", signal["id"])
    trades = [f"- Trade: {'yes' if decision['approved'] else 'no'}, {_cell(decision['reason'])}"
              for decision in decisions]
    return [f"- Claude: {opinion}", *trades]


def _news_item(ledger: Ledger, record) -> list[str]:
    """One article: its headline, where it came from and what became of it."""
    title = _cell(record["title"]).replace("[", "(").replace("]", ")")
    tickers = ", ".join(json.loads(record["symbols"]))
    lines = [f"### {tickers + ': ' if tickers else ''}{title}", "",
             f"- {_source_name(record)}, {_when(record['published']):%b %d, %I:%M %p} New York",
             f"- Link: {record['url']}"]

    # Claude's signals, or the reason there are none.
    signals = ledger.rows("SELECT * FROM signals WHERE article_id=?", record["id"])
    lines += chain.from_iterable(_signal_lines(ledger, signal) for signal in signals)
    if not signals:
        lines.append(f"- Result: {OUTCOMES.get(record['status'], record['status'])}")

    # The start of the text.
    if text := _cell(record["body"]):
        lines += ["", f"> {text[:EXCERPT]}{'...' if len(text) > EXCERPT else ''}"]
    return [*lines, ""]


def _news_section(ledger: Ledger, heading: str, articles: list) -> list[str]:
    items = chain.from_iterable(_news_item(ledger, article) for article in articles)
    return [f"## {heading}", "", *(items if articles else ["None", ""])]


def _about_us(record) -> bool:
    """Whether an article is about a ticker on the list."""
    symbols = json.loads(record["symbols"])
    # FDA items that name no listed company fall back to funds; those count once Claude sees them.
    return bool(symbols) and (record["status"] in ("matched", "analyzed", "failed")
                              or tuple(symbols) != FDA_ETFS)


def render_news(ledger: Ledger, now: datetime) -> str:
    """Everything first seen today, with news about listed companies on top."""
    midnight = _midnight(now)
    articles = [record for record in ledger.rows("SELECT * FROM articles")
                if datetime.fromisoformat(record["seen"]) >= midnight]
    articles.sort(key=lambda record: datetime.fromisoformat(record["published"]), reverse=True)

    # Sort them into three groups.
    ours = [record for record in articles if _about_us(record)]
    other = [record for record in articles if not _about_us(record)]
    current = [record for record in ours if record["status"] != "stale"]
    old = [record for record in ours if record["status"] == "stale"]

    # News about our tickers in detail, then headlines only for the rest.
    counts = f"{len(articles)} items: {len(current)} current and {len(old)} old"
    lines = [f"# News moonyz collected on {midnight.date()}", "",
             f"{counts} about tickers on the list.", "",
             *_news_section(ledger, "Current news about your tickers", current),
             *_news_section(ledger, "Old news about your tickers (never used for trades)", old),
             f"## Everything else (newest {min(len(other), MAX_OTHER)} of {len(other)})", ""]
    lines += [f"- {_when(record['published']):%b %d}, {_source_name(record)}: "
              f"{_cell(record['title'])} ({record['url']})" for record in other[:MAX_OTHER]]
    return "\n".join(lines) + "\n"


def write(ledger: Ledger, mode: str, now: datetime, folder: Path) -> Path:
    """Save today's two files, replacing the versions from the last run."""
    reports = folder / "reports"
    reports.mkdir(exist_ok=True, mode=0o700)
    day = now.astimezone(NY).date()
    (reports / f"{day}-news.md").write_text(render_news(ledger, now))
    path = reports / f"{day}-{mode}.md"
    path.write_text(render(ledger, mode, now))
    return path
