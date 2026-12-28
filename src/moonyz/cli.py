import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import archive, dashboard, history, lab, report, service
from .broker.live import LiveBroker
from .broker.paper import PaperBroker
from .config import load_config, load_env, state_dir
from .ledger import Ledger
from .market import utcnow
from .robinhood import Robinhood, RobinhoodWire
from .rubric import Bar, load_rubric
from .run import Agent
from .universe import universe


def run(folder: Path, ledger: Ledger) -> int:
    """One hourly cycle, and the reports about it."""
    with service.run_lock(folder):
        # Paper and live trading differ only in who fills the orders.
        config = load_config()
        wire = RobinhoodWire(Robinhood(folder))
        broker = (LiveBroker(ledger, wire, config.limits, folder) if config.mode == "live"
                  else PaperBroker(ledger, wire, config.paper))
        healthy = Agent(config, ledger, broker, folder, load_env()).cycle()
        path = report.write(ledger, config.mode, utcnow(), folder)
    print(f"{'Done' if healthy else 'Finished with problems'}. Report: {path}")
    return 0 if healthy else 1


def learn(folder: Path, ledger: Ledger, teacher: str) -> int:
    """Train the no-AI model on a saved replay, then review everything with it."""
    if teacher not in history.replays(folder):
        raise RuntimeError(f"no saved replay by {teacher}: run moonyz backtest --model {teacher}")
    now = utcnow()
    prices = all_prices(now)
    print(lab.describe(lab.learn(folder, teacher, prices[0], now)), flush=True)
    return review(folder, ledger, [], prices)


def all_prices(now: datetime) -> tuple[dict[str, list[Bar]], list[str]]:
    """Hourly prices of every normal ticker, because the random picks draw from all of them."""
    symbols = [symbol for symbol, listing in universe().items() if listing.tier != "inverse"]
    bars, missing = history.fetch_bars(symbols, now)
    if not bars:
        raise RuntimeError(f"{missing[0]}. Is the connection down? Nothing was changed.")
    return bars, missing


def review(folder: Path, ledger: Ledger, problems: list[str],
           prices: tuple[dict[str, list[Bar]], list[str]] | None = None) -> int:
    """Score everything and replay it. Reads the ledger, and never writes to it or trades."""
    config, rubric, now = load_config(), load_rubric(), utcnow()
    bars, missing = prices or all_prices(now)

    # The bot's own signals, then each replay of past news.
    sets = {"paper": ("Paper trading", *history.ledger_signals(ledger))}
    for model in history.replays(folder):
        signals, count = history.past_signals(folder, model)
        if signals:
            first = min(article.published for _, article, _ in signals)
            sets[model] = (f"Replay since {first:%b %Y}, read by {model}", signals, count)

    # The no-AI model, on months it had not seen and on news from after it was trained.
    for kind, (signals, count) in lab.tested_signals(folder).items():
        sets[f"tested-{kind}"] = (f"{lab.KINDS[kind]}, unseen months", signals, count)
    for kind, (signals, count) in lab.live_signals(folder, ledger, bars).items():
        if signals:
            sets[f"live-{kind}"] = (f"{lab.KINDS[kind]}, new news", signals, count)

    # Score and simulate each set, and write the page.
    problems = problems + missing
    results = {name: dashboard.dataset(label, signals, count, bars, rubric, config)
               for name, (label, signals, count) in sets.items()}
    path = dashboard.write(folder, results, rubric, problems, now)
    print("\n".join([*problems, f"Dashboard: {path}"]))
    return 1 if problems else 0


def backtest(folder: Path, ledger: Ledger, days: int, model: str | None) -> int:
    """Have Claude read past news, with another model than the bot's own if one is given."""
    config = load_config()
    if model:
        analyst = config.analyst.model_copy(update={"model": model})
        config = config.model_copy(update={"analyst": analyst})
    problems = history.collect(folder, ledger, config, load_env(), utcnow(), days)
    return review(folder, ledger, problems)


def download(folder: Path, years: int) -> int:
    problems = archive.download(folder, load_env(), utcnow(), years)
    print("\n".join([*problems, f"{len(archive.saved_filings(folder))} filings saved"]))
    return 1 if problems else 0


def connect(folder: Path, interactive: bool) -> int:
    """Check the Robinhood connection by fetching the list of tools, which holds no account data."""
    tools = Robinhood(folder).tools(interactive=interactive)
    path = folder / "robinhood-tools.json"
    path.write_text(json.dumps(tools, indent=2))
    print(f"Connected. {len(tools)} tool schemas saved to {path}")
    return 0


def show(text: str) -> int:
    print(text)
    return 0


def stop(folder: Path) -> int:
    (folder / "STOP").touch()
    return show("Stopped. No orders will be sent, so open positions have no stop-loss checks.")


def resume(folder: Path) -> int:
    (folder / "STOP").unlink(missing_ok=True)
    return show("Orders allowed again.")


def reset_halt(ledger: Ledger) -> int:
    mode = load_config().mode
    ledger.set(f"halt:{mode}", None)
    ledger.set(f"peak:{mode}", None)
    return show("Halt cleared. The peak is measured again from the next run.")


# What `moonyz --help` says. A percent sign has to be doubled.
COMMANDS = {
    "run": "run one cycle", "report": "print today's report",
    "news": "print the news collected today",
    "review": "score signals, simulate each approach and write the dashboard",
    "download": "save years of SEC filings and daily prices for training (takes hours)",
    "learn": "train and test the no-AI model on a saved replay",
    "backtest": "have Claude read past news once, then do a review (uses Claude)",
    "start": "run in the background, every hour", "kill": "end all moonyz runs now",
    "status": "show whether it is running",
    "stop": "keep running but block all orders, including exits",
    "resume": "allow orders again",
    "reset-halt": "clear the 10%% drawdown halt", "login": "sign in to Robinhood",
    "tools": "save Robinhood's tool schemas to the private folder"}


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="moonyz")
    commands = parser.add_subparsers(dest="command", required=True)
    options = {name: commands.add_parser(name, help=text) for name, text in COMMANDS.items()}

    # Options that only some commands have.
    options["run"].add_argument("--once", action="store_true", help="the default; for clarity")
    options["backtest"].add_argument("--days", type=int, default=30, help="how far back to look")
    options["backtest"].add_argument(
        "--model", help="read with this model instead of the bot's own; one trained before the "
                        "period starts")
    options["download"].add_argument("--years", type=int, default=10, help="how far back to go")
    options["learn"].add_argument("--teacher", default="claude-opus-4-6",
                                  help="whose saved replay to learn from")
    options["start"].add_argument("--always", action="store_true",
                                  help="also start whenever the computer starts")
    return parser.parse_args()


def carry_out(arguments: argparse.Namespace, folder: Path) -> int:
    """Run the chosen command. Each one opens only what it needs."""
    # Commands that work without the ledger, so a damaged one cannot get in their way.
    without_ledger = {
        "start": lambda: show(service.start(arguments.always)),
        "kill": lambda: show(service.kill(folder)),
        "status": lambda: show(service.status(folder)),
        "login": lambda: connect(folder, interactive=True),
        "tools": lambda: connect(folder, interactive=False)}
    if arguments.command in without_ledger:
        return without_ledger[arguments.command]()

    # Everything else reads or writes the ledger.
    ledger = Ledger(folder / "moonyz.db")
    return {
        "run": lambda: run(folder, ledger),
        "review": lambda: review(folder, ledger, []),
        "download": lambda: download(folder, arguments.years),
        "learn": lambda: learn(folder, ledger, arguments.teacher),
        "backtest": lambda: backtest(folder, ledger, arguments.days, arguments.model),
        "news": lambda: show(report.render_news(ledger, utcnow())),
        "report": lambda: show(report.render(ledger, load_config().mode, utcnow())),
        "reset-halt": lambda: reset_halt(ledger)}[arguments.command]()


def main() -> int:
    arguments, folder = read_arguments(), state_dir()

    # These come first, and touch nothing that could fail.
    if arguments.command == "stop":
        return stop(folder)
    if arguments.command == "resume":
        return resume(folder)

    # Expected problems are shown in one line, without a traceback.
    try:
        return carry_out(arguments, folder)
    except service.AlreadyRunning:
        print("Another run is still going.", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
