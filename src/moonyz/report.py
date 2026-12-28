"""Daily Markdown files, kept in the private folder: a trading report and the news behind it."""
import json
from datetime import datetime
from pathlib import Path

from .ledger import Ledger
from .market import NY
from .universe import FDA_ETFS


def _results(ledger: Ledger, mode: str) -> list[str]:
    lines = ["| Group | Closed trades | Wins | Profit or loss |", "|---|---|---|---|"]
    groups = {"Long": "side='long' AND tier!='inverse'", "Inverse ETFs": "tier='inverse'",
              "Paper shorts": "side='short'"}
    for name, where in groups.items():
        rows = ledger.rows(f"SELECT * FROM positions WHERE mode=? AND closed IS NOT NULL"
                           f" AND {where}", mode)
        gains = [(r["exit_price"] - r["entry_price"]) * r["qty"]
                 * (1 if r["side"] == "long" else -1) - r["fee"] for r in rows]
        lines.append(f"| {name} | {len(gains)} | {sum(g > 0 for g in gains)} "
                     f"| ${sum(gains):+.2f} |")
    return lines


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "/")


def render(ledger: Ledger, mode: str, now: datetime) -> str:
    day = now.astimezone(NY).replace(hour=0, minute=0, second=0, microsecond=0)

    def today(table: str) -> list:
        return [r for r in ledger.rows(f"SELECT * FROM {table}")
                if datetime.fromisoformat(r["time"]) >= day]

    out = [f"# moonyz {day.date()} ({mode})", ""]
    if halt := ledger.get(f"halt:{mode}"):
        out += [f"**New buys are halted: {halt}.** Clear with `moonyz reset-halt`.", ""]
    equity = ledger.rows("SELECT value FROM equity WHERE mode=? ORDER BY time DESC LIMIT 1", mode)
    value = f"${equity[0]['value']:.2f}" if equity else "not measured yet"
    out += [f"Account value (excluding paper shorts): {value}", "",
            "## Results so far", *_results(ledger, mode), "",
            "Too few trades to show whether the strategy works; see docs/ARCHITECTURE.md.", "",
            "## Open positions"]
    out += [f"- {p.symbol} {p.side} {p.qty:g} at ${p.entry_price:.2f}, since "
            f"{p.opened.astimezone(NY):%Y-%m-%d}" for p in ledger.positions(mode)] or ["None"]
    out += ["", "## Decisions today"]
    out += [f"- {_cell(d['symbol'])} {d['action']}: {'yes' if d['approved'] else 'no'}, "
            f"{_cell(d['reason'])}" for d in today("decisions") if d["mode"] == mode] or ["None"]
    usage = today("usage")
    out += ["", "## Claude usage today",
            (f"{len(usage)} calls, {sum(u['input_tokens'] for u in usage):,} tokens in, "
             f"{sum(u['output_tokens'] for u in usage):,} out "
             f"(${sum(u['cost_usd'] for u in usage):.3f} at list price)"), "", "## Problems today"]
    out += [f"- {datetime.fromisoformat(e['time']).astimezone(NY):%H:%M} {e['kind']}: "
            f"{_cell(e['detail'])}" for e in today("events")] or ["None"]
    return "\n".join(out) + "\n"


SOURCE_NAMES = {"edgar": "SEC filing", "wires": "PR Newswire", "fda": "FDA",
                "trials": "ClinicalTrials.gov"}
OUTCOMES = {"stale": "too old to trade on when moonyz first saw it",
            "ignored": "skipped: not about a ticker on the list, or a law firm ad",
            "matched": "waiting for Claude", "analyzed": "read by Claude, no usable signal",
            "routine": "skipped: a routine filing, such as a shareholder vote",
            "failed": "Claude could not read it"}
MAX_OTHER = 40


def _news_item(ledger: Ledger, row) -> list[str]:
    title = _cell(row["title"]).replace("[", "(").replace("]", ")")
    when = datetime.fromisoformat(row["published"]).astimezone(NY)
    tickers = ", ".join(json.loads(row["symbols"]))
    out = [f"### {tickers + ': ' if tickers else ''}{title}", "",
           f"- {SOURCE_NAMES.get(row['source'], row['source'])}, {when:%b %d, %I:%M %p} New York",
           f"- Link: {row['url']}"]
    signals = ledger.rows("SELECT * FROM signals WHERE article_id=?", row["id"])
    for s in signals:
        out.append(f"- Claude: {s['symbol']} {s['direction']}, {s['confidence']:.0%} confident. "
                   f"{_cell(s['reason'])}")
        for d in ledger.rows("SELECT * FROM decisions WHERE signal_id=? ORDER BY id DESC LIMIT 1",
                             s["id"]):
            out.append(f"- Trade: {'yes' if d['approved'] else 'no'}, {_cell(d['reason'])}")
    if not signals:
        out.append(f"- Result: {OUTCOMES.get(row['status'], row['status'])}")
    if text := _cell(row["body"]):
        out += ["", f"> {text[:400]}{'...' if len(text) > 400 else ''}"]
    return [*out, ""]


def render_news(ledger: Ledger, now: datetime) -> str:
    """Everything first seen today, with news about listed companies on top."""
    day = now.astimezone(NY).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = [r for r in ledger.rows("SELECT * FROM articles")
            if datetime.fromisoformat(r["seen"]) >= day]
    rows.sort(key=lambda r: datetime.fromisoformat(r["published"]), reverse=True)

    def about_us(row) -> bool:
        symbols = json.loads(row["symbols"])
        # FDA items that name no listed company fall back to funds; those count once Claude sees them.
        return bool(symbols) and (row["status"] in ("matched", "analyzed", "failed")
                                  or tuple(symbols) != FDA_ETFS)

    ours = [r for r in rows if about_us(r)]
    other = [r for r in rows if not about_us(r)]
    current = [r for r in ours if r["status"] != "stale"]
    old = [r for r in ours if r["status"] == "stale"]
    out = [f"# News moonyz collected on {day.date()}", "",
           (f"{len(rows)} items: {len(current)} current and {len(old)} old about tickers on the "
            "list."), "", "## Current news about your tickers", ""]
    for row in current:
        out += _news_item(ledger, row)
    out += [] if current else ["None", ""]
    out += ["## Old news about your tickers (never used for trades)", ""]
    for row in old:
        out += _news_item(ledger, row)
    out += [] if old else ["None", ""]
    out += [f"## Everything else (newest {min(len(other), MAX_OTHER)} of {len(other)})", ""]
    for row in other[:MAX_OTHER]:
        when = datetime.fromisoformat(row["published"]).astimezone(NY)
        out.append(f"- {when:%b %d}, {SOURCE_NAMES.get(row['source'], row['source'])}: "
                   f"{_cell(row['title'])} ({row['url']})")
    return "\n".join(out) + "\n"


def write(ledger: Ledger, mode: str, now: datetime, folder: Path) -> Path:
    reports = folder / "reports"
    reports.mkdir(exist_ok=True, mode=0o700)
    day = now.astimezone(NY).date()
    (reports / f"{day}-news.md").write_text(render_news(ledger, now))
    path = reports / f"{day}-{mode}.md"
    path.write_text(render(ledger, mode, now))
    return path
