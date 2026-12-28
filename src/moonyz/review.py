"""Scores the bot's own signals and replays them.

Reads the ledger, and never writes to it or trades.
"""
from datetime import datetime
from pathlib import Path

from . import dashboard
from .config import load_config
from .ledger import Ledger, article_from, model_from
from .models import Signal
from .prices import Prices, all_prices
from .rubric import Seen, load_rubric

# A set of signals to compare: its label, the signals, and how many articles they came from.
SignalSet = tuple[str, list[Seen], int]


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


def own_signals(ledger: Ledger) -> dict[str, SignalSet]:
    return {"paper": ("Paper trading", *ledger_signals(ledger))}


def write_dashboard(folder: Path, sets: dict[str, SignalSet], prices: Prices,
                    problems: list[str], now: datetime) -> int:
    """Score and simulate each set of signals, and write one page about them all."""
    config, rubric, (bars, missing) = load_config(), load_rubric(), prices
    problems = problems + missing
    results = {name: dashboard.dataset(label, signals, count, bars, rubric, config)
               for name, (label, signals, count) in sets.items()}
    path = dashboard.write(folder, results, rubric, problems, now)
    print("\n".join([*problems, f"Dashboard: {path}"]))
    return 1 if problems else 0


def review(folder: Path, ledger: Ledger, now: datetime) -> int:
    return write_dashboard(folder, own_signals(ledger), all_prices(now), [], now)
