import json
from datetime import datetime, timedelta

import pytest

from moonyz import prices, review
from moonyz.ledger import Ledger
from moonyz.market import NY, utcnow


def test_a_dead_connection_is_tried_once_and_not_for_every_ticker(monkeypatch):
    requests = []

    def unreachable(url, **_):
        requests.append(url)
        raise ConnectionError

    monkeypatch.setattr(prices, "fetch", unreachable)
    bars, problems = prices.fetch_bars(["AAPL", "MSFT", "NVDA"], utcnow())
    assert bars == {} and len(requests) == 1 and "ConnectionError" in problems[0]


def test_without_prices_the_old_dashboard_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(prices, "fetch_bars", lambda *_: ({}, ["no prices for SPY"]))
    dashboard = tmp_path / "dashboard.html"
    dashboard.write_text("old results")
    with pytest.raises(RuntimeError, match="Nothing was changed"):
        review.review(tmp_path, Ledger(tmp_path / "test.db"), utcnow())
    assert dashboard.read_text() == "old results"


def test_parse_bars_keeps_only_finished_regular_hours():
    day = datetime(2026, 12, 24, 9, 30, tzinfo=NY)  # closes at 13:00
    starts = [day - timedelta(hours=1), day, day + timedelta(hours=1), day + timedelta(hours=3.5)]
    page = json.dumps({"chart": {"result": [{
        "timestamp": [int(start.timestamp()) for start in starts],
        "indicators": {"quote": [{"open": [1, 2, 3, 4], "close": [1, 2, 3, 4]}]}}]}}).encode()
    assert [bar.open for bar in prices.parse_bars(page, day + timedelta(hours=9))] == [2, 3]
    assert [bar.open for bar in prices.parse_bars(page, day + timedelta(minutes=70))] == [2]
