"""Starting, killing and checking the hourly background runs."""
import fcntl
import os
import shutil
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from .config import REPO

UNITS = Path("~/.config/systemd/user").expanduser()
TIMER, SERVICE = "moonyz.timer", "moonyz.service"


class AlreadyRunning(RuntimeError):
    pass


def systemctl(*args: str, check: bool = True) -> str:
    done = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True,
                          check=False)
    if check and done.returncode:
        raise RuntimeError(f"systemctl {args[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


@contextmanager
def run_lock(folder: Path):
    """One cycle at a time. The file holds the process ID so `kill` can find a manual run."""
    with (folder / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AlreadyRunning from None
        lock.truncate(0)
        lock.write(str(os.getpid()))
        lock.flush()
        yield


def running_pid(folder: Path) -> int | None:
    path = folder / "run.lock"
    if not path.exists():
        return None
    with path.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return int(lock.read().strip() or 0) or None
    return None  # nobody holds the lock, so any number in the file is out of date


def start(always: bool) -> str:
    claude = shutil.which("claude")
    if not claude:
        raise RuntimeError("the claude command was not found, so moonyz was not started")
    UNITS.mkdir(parents=True, exist_ok=True)
    text = (REPO / "deploy" / SERVICE).read_text()
    text = text.replace("@REPO@", str(REPO)).replace("@CLAUDE@", str(Path(claude).parent))
    (UNITS / SERVICE).write_text(text)
    shutil.copy(REPO / "deploy" / TIMER, UNITS / TIMER)
    systemctl("daemon-reload")
    systemctl("enable" if always else "disable", TIMER)
    systemctl("start", TIMER)
    systemctl("start", "--no-block", SERVICE)  # the first cycle, without waiting for :35
    return ("Started: one cycle now, then every hour at :35. "
            + ("It will also start with the computer." if always
               else "It will not come back after a restart until you run `moonyz start`."))


def kill(folder: Path) -> str:
    """End everything now. An interrupted order is looked up on the next run, never resent."""
    if (UNITS / TIMER).exists():
        systemctl("disable", "--now", TIMER)
        systemctl("stop", SERVICE)
    if pid := running_pid(folder):
        os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if running_pid(folder) != pid:
                break
            time.sleep(0.1)
        else:
            os.kill(pid, signal.SIGKILL)
    return "Killed. Nothing runs until you use `moonyz start`."


def status(folder: Path) -> str:
    on = systemctl("is-active", TIMER, check=False) == "active"
    lines = [f"Hourly runs: {'on' if on else 'off'}"]
    if on:
        always = systemctl("is-enabled", TIMER, check=False) == "enabled"
        lines.append(f"Starts with the computer: {'yes' if always else 'no'}")
        lines.append("Next run: " + systemctl(
            "show", TIMER, "--property=NextElapseUSecRealtime", "--value"))
    lines.append(f"Cycle in progress: {'yes' if running_pid(folder) else 'no'}")
    if (folder / "STOP").exists():
        lines.append("Orders: blocked (`moonyz resume` allows them)")
    return "\n".join(lines)
