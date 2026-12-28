import json
from datetime import UTC, datetime, timedelta

from conftest import article

from moonyz import archive, history
from moonyz.sources import edgar

SINCE = datetime(2016, 12, 27, tzinfo=UTC)


def quiet(_):
    pass


def setup(monkeypatch, count, text):
    found = [article(key=str(i), hours=i) for i in range(count)]
    monkeypatch.setattr(archive, "past_filings", lambda env, since: found)
    monkeypatch.setattr(edgar, "full_text", text)
    return found


def test_download_continues_where_it_stopped(tmp_path, monkeypatch):
    asked = []

    def text(a, env):
        asked.append(a.id)
        return "body"
    found = setup(monkeypatch, 3, text)
    assert archive.download_filings(tmp_path, {}, SINCE, quiet, quiet) == []
    path = tmp_path / "research" / "filings.jsonl"
    assert path.stat().st_mode & 0o077 == 0  # private
    path.write_text(path.read_text()[:-40])  # cut off in the middle of the last filing
    assert len(archive.saved_filings(tmp_path)) == 2
    assert archive.download_filings(tmp_path, {}, SINCE, quiet, quiet) == []
    assert len(asked) == 4  # only the lost one again
    saved = archive.saved_filings(tmp_path)
    assert {a.id for a in saved} == {a.id for a in found}
    assert saved[0].published < saved[-1].published and saved[0].body == "body"


def test_refused_requests_wait_longer_each_time_then_stop(tmp_path, monkeypatch):
    waits = []

    def text(a, env):
        raise OSError("refused")
    setup(monkeypatch, 20, text)
    problems = archive.download_filings(tmp_path, {}, SINCE, quiet, waits.append)
    assert waits[:3] == [5, 30, 120]
    assert "Stopped" in problems[-1] and len(problems) == archive.MAX_FAILURES + 1


def test_daily_prices_leave_out_today():
    first = datetime(2026, 12, 22, 14, 30, tzinfo=UTC)
    data = json.dumps({"chart": {"result": [{
        "timestamp": [int((first + timedelta(days=i)).timestamp()) for i in range(3)],
        "indicators": {"quote": [{"open": [1, None, 3], "close": [1.5, 2, 3]}],
                       "adjclose": [{"adjclose": [1.4, 2, 3]}]}}]}}).encode()
    assert archive.parse_daily(data, "2026-12-24") == [["2026-12-22", 1, 1.5, 1.4]]
    assert len(archive.parse_daily(data, "2026-12-25")) == 2


def test_a_company_that_changed_number_keeps_its_older_filings(monkeypatch):
    def page(number, day):
        return {"form": ["8-K"], "accessionNumber": [number], "items": ["2.02"],
                "acceptanceDateTime": [f"{day}T21:00:00.000Z"]}
    pages = {2115436: page("0001-26-2", "2026-08-01"), 34088: page("0001-20-1", "2020-01-31"),
             1001039: page("0001-26-2", "2026-08-01")}  # the same filing under a second number

    def get(url, env, params=None):
        cik = int(url.rsplit("CIK", 1)[1].split(".")[0])
        empty = {"form": [], "accessionNumber": [], "items": [], "acceptanceDateTime": []}
        return json.dumps({"name": "X", "filings": {"recent": pages.get(cik, empty)}}).encode()
    monkeypatch.setattr(edgar, "_get", get)
    monkeypatch.setattr(edgar, "ticker_map", lambda env: {2115436: "XOM", 1: "NOTLISTED"})
    found = history.past_filings({}, SINCE)
    assert [(a.symbols, a.published.year) for a in found] == [(("XOM",), 2026), (("XOM",), 2020)]
