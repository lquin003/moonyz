import argparse
import json
import sys
from pathlib import Path

from . import report, service
from .broker.live import LiveBroker
from .broker.paper import PaperBroker
from .config import load_config, load_env, state_dir
from .ledger import Ledger
from .market import utcnow
from .review import review
from .robinhood import Robinhood, RobinhoodWire
from .run import Agent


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
    "review": "score the bot's signals, simulate each approach and write the dashboard",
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
        "review": lambda: review(folder, ledger, utcnow()),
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
