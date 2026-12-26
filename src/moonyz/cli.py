import argparse
import fcntl
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import report
from .broker.base import BrokerError
from .broker.live import LiveBroker
from .broker.paper import PaperBroker
from .config import REPO, load_config, load_env, state_dir
from .ledger import Ledger
from .market import utcnow
from .robinhood import Robinhood, RobinhoodWire
from .run import Agent


def run(folder: Path, ledger: Ledger) -> int:
    with (folder / "run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another run is still going.")
            return 1
        config = load_config()
        wire = RobinhoodWire(Robinhood(folder))
        broker = (LiveBroker(ledger, wire, config.limits, folder) if config.mode == "live"
                  else PaperBroker(ledger, wire, config.paper))
        healthy = Agent(config, ledger, broker, folder, load_env()).cycle()
        path = report.write(ledger, config.mode, utcnow(), folder)
    print(f"{'Done' if healthy else 'Finished with problems'}. Report: {path}")
    return 0 if healthy else 1


def install_timer() -> int:
    units = Path("~/.config/systemd/user").expanduser()
    units.mkdir(parents=True, exist_ok=True)
    service = (REPO / "deploy/moonyz.service").read_text()
    claude = shutil.which("claude")
    if not claude:
        print("The claude command was not found, so the timer was not installed.")
        return 1
    service = service.replace("@REPO@", str(REPO)).replace("@CLAUDE@", str(Path(claude).parent))
    (units / "moonyz.service").write_text(service)
    shutil.copy(REPO / "deploy/moonyz.timer", units / "moonyz.timer")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    print("Installed but not started. Start hourly runs with:\n"
          "  systemctl --user enable --now moonyz.timer")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="moonyz")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in {
        "run": "run one cycle", "report": "print today's report",
        "stop": "stop all orders, including exits", "resume": "allow orders again",
        "reset-halt": "clear the 10% drawdown halt", "login": "sign in to Robinhood",
        "tools": "save Robinhood's tool schemas to the private folder",
        "install-timer": "install the hourly timer without starting it"}.items():
        command = commands.add_parser(name, help=text)
        if name == "run":
            command.add_argument("--once", action="store_true", help="the default; for clarity")
    command = parser.parse_args().command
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
    if command == "install-timer":
        return install_timer()
    try:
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
        if command == "report":
            print(report.render(ledger, mode, utcnow()))
        else:
            ledger.set(f"halt:{mode}", None)
            ledger.set(f"peak:{mode}", None)
            print("Halt cleared. The peak is measured again from the next run.")
        return 0
    except BrokerError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
