import pytest

from moonyz import cli, history
from moonyz.ledger import Ledger
from moonyz.market import utcnow


def test_a_dead_connection_is_tried_once_and_not_for_every_ticker(monkeypatch):
    requests = []

    def unreachable(url, **_):
        requests.append(url)
        raise ConnectionError

    monkeypatch.setattr(history, "fetch", unreachable)
    bars, problems = history.fetch_bars(["AAPL", "MSFT", "NVDA"], utcnow())
    assert bars == {} and len(requests) == 1 and "ConnectionError" in problems[0]


def test_without_prices_the_old_dashboard_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(history, "fetch_bars", lambda *_: ({}, ["no prices for SPY"]))
    dashboard = tmp_path / "dashboard.html"
    dashboard.write_text("old results")
    with pytest.raises(RuntimeError, match="Nothing was changed"):
        cli.review(tmp_path, Ledger(tmp_path / "test.db"), [])
    assert dashboard.read_text() == "old results"
