"""A daily Markdown report, kept in the private folder."""
from datetime import datetime
from pathlib import Path

from .ledger import Ledger
from .market import NY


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


def write(ledger: Ledger, mode: str, now: datetime, folder: Path) -> Path:
    reports = folder / "reports"
    reports.mkdir(exist_ok=True, mode=0o700)
    path = reports / f"{now.astimezone(NY).date()}-{mode}.md"
    path.write_text(render(ledger, mode, now))
    return path
