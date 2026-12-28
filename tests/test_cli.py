import sys

import pytest

from moonyz import cli


@pytest.mark.parametrize("arguments", [[], ["backtest"], ["start"]])
def test_help_can_be_shown(arguments, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["moonyz", *arguments, "--help"])
    with pytest.raises(SystemExit) as finished:
        cli.main()
    assert finished.value.code == 0
    assert "usage: moonyz" in capsys.readouterr().out


def test_stop_and_resume_block_and_allow_orders(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MOONYZ_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["moonyz", "stop"])
    assert cli.main() == 0 and (tmp_path / "STOP").exists()
    monkeypatch.setattr(sys, "argv", ["moonyz", "resume"])
    assert cli.main() == 0 and not (tmp_path / "STOP").exists()
