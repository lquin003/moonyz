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
from .robinhood import Robinhood, RobinhoodWire
from .run import Agent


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


def main() -> int:
    parser = argparse.ArgumentParser(prog="moonyz")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in {
        "run": "run one cycle", "report": "print today's report",
        "news": "print the news collected today",
        "start": "run in the background, every hour", "kill": "end all moonyz runs now",
        "status": "show whether it is running",
        "stop": "keep running but block all orders, including exits", "resume": "allow orders again",
        "reset-halt": "clear the 10% drawdown halt", "login": "sign in to Robinhood",
        "tools": "save Robinhood's tool schemas to the private folder"}.items():
        command = commands.add_parser(name, help=text)
        if name == "run":
            command.add_argument("--once", action="store_true", help="the default; for clarity")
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
