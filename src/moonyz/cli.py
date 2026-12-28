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
    with service.run_lock(folder):
        config = load_config()
        wire = RobinhoodWire(Robinhood(folder))
        broker = (LiveBroker(ledger, wire, config.limits, folder) if config.mode == "live"
                  else PaperBroker(ledger, wire, config.paper))
        healthy = Agent(config, ledger, broker, folder, load_env()).cycle()
        path = report.write(ledger, config.mode, utcnow(), folder)
    print(f"{'Done' if healthy else 'Finished with problems'}. Report: {path}")
    return 0 if healthy else 1


def learn(folder: Path, ledger: Ledger, teacher: str) -> int:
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
    sets = {"paper": ("Paper trading", *history.ledger_signals(ledger))}
    for model in history.replays(folder):
        signals, count = history.past_signals(folder, model)
        if signals:
            first = min(a.published for _, a, _ in signals)
            sets[model] = (f"Replay since {first:%b %Y}, read by {model}", signals, count)
    bars, missing = prices or all_prices(now)
    for kind, (signals, count) in lab.tested_signals(folder).items():
        sets[f"tested-{kind}"] = (f"{lab.KINDS[kind]}, unseen months", signals, count)
    for kind, (signals, count) in lab.live_signals(folder, ledger, bars).items():
        if signals:
            sets[f"live-{kind}"] = (f"{lab.KINDS[kind]}, new news", signals, count)
    problems = problems + missing
    path = dashboard.write(folder, {
        name: dashboard.dataset(label, signals, count, bars, rubric, config)
        for name, (label, signals, count) in sets.items()}, rubric, problems, now)
    print("\n".join([*problems, f"Dashboard: {path}"]))
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="moonyz")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in {
        "run": "run one cycle", "report": "print today's report",
        "news": "print the news collected today",
        "review": "score signals, simulate each approach and write the dashboard",
        "download": "save years of SEC filings and daily prices for training (takes hours)",
        "learn": "train and test the no-AI model on a saved replay",
        "backtest": "have Claude read past news once, then do a review (uses Claude)",
        "start": "run in the background, every hour", "kill": "end all moonyz runs now",
        "status": "show whether it is running",
        "stop": "keep running but block all orders, including exits", "resume": "allow orders again",
        "reset-halt": "clear the 10% drawdown halt", "login": "sign in to Robinhood",
        "tools": "save Robinhood's tool schemas to the private folder"}.items():
        command = commands.add_parser(name, help=text)
        if name == "run":
            command.add_argument("--once", action="store_true", help="the default; for clarity")
        if name == "backtest":
            command.add_argument("--days", type=int, default=30, help="how far back to look")
            command.add_argument("--model", help="read with this model instead of the bot's own; "
                                 "one trained before the period starts")
        if name == "download":
            command.add_argument("--years", type=int, default=10, help="how far back to go")
        if name == "learn":
            command.add_argument("--teacher", default="claude-opus-4-6",
                                 help="whose saved replay to learn from")
        if name == "start":
            command.add_argument("--always", action="store_true",
                                 help="also start whenever the computer starts")
    args = parser.parse_args()
    command = args.command
    folder = state_dir()
    stop = folder / "STOP"
    if command == "stop":  # first, and without touching anything that could fail
        stop.touch()
        print("Stopped. No orders will be sent, so open positions have no stop-loss checks.")
        return 0
    if command == "resume":
        stop.unlink(missing_ok=True)
        print("Orders allowed again.")
        return 0
    try:
        if command in ("start", "kill", "status"):
            print({"start": lambda: service.start(args.always),
                   "kill": lambda: service.kill(folder),
                   "status": lambda: service.status(folder)}[command]())
            return 0
        if command in ("login", "tools"):
            tools = Robinhood(folder).tools(interactive=command == "login")
            path = folder / "robinhood-tools.json"
            path.write_text(json.dumps(tools, indent=2))
            print(f"Connected. {len(tools)} tool schemas saved to {path}")
            return 0
        ledger = Ledger(folder / "moonyz.db")
        if command == "run":
            return run(folder, ledger)
        if command == "review":
            return review(folder, ledger, [])
        if command == "download":
            problems = archive.download(folder, load_env(), utcnow(), args.years)
            print("\n".join([*problems, f"{len(archive.saved_filings(folder))} filings saved"]))
            return 1 if problems else 0
        if command == "learn":
            return learn(folder, ledger, args.teacher)
        if command == "backtest":
            config = load_config()
            if args.model:
                config = config.model_copy(update={
                    "analyst": config.analyst.model_copy(update={"model": args.model})})
            return review(folder, ledger, history.collect(
                folder, ledger, config, load_env(), utcnow(), args.days))
        mode = load_config().mode
        if command == "news":
            print(report.render_news(ledger, utcnow()))
        elif command == "report":
            print(report.render(ledger, mode, utcnow()))
        else:
            ledger.set(f"halt:{mode}", None)
            ledger.set(f"peak:{mode}", None)
            print("Halt cleared. The peak is measured again from the next run.")
        return 0
    except service.AlreadyRunning:
        print("Another run is still going.", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
