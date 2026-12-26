import subprocess
import sys

import pytest

from moonyz import service


def test_lock_allows_one_run_and_ignores_leftover_pids(tmp_path):
    assert service.running_pid(tmp_path) is None
    with service.run_lock(tmp_path):
        assert service.running_pid(tmp_path)
        with pytest.raises(service.AlreadyRunning), service.run_lock(tmp_path):
            pass
        assert service.running_pid(tmp_path)
    assert (tmp_path / "run.lock").read_text() and service.running_pid(tmp_path) is None


def test_kill_ends_a_manual_run(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "UNITS", tmp_path / "none")  # leave the real timer alone
    code = ("import sys,time; from pathlib import Path; from moonyz.service import run_lock\n"
            "with run_lock(Path(sys.argv[1])): print('up', flush=True); time.sleep(60)")
    with subprocess.Popen([sys.executable, "-c", code, str(tmp_path)],
                          stdout=subprocess.PIPE) as child:
        child.stdout.readline()
        service.kill(tmp_path)
        assert child.wait(5) != 0
    assert service.running_pid(tmp_path) is None
