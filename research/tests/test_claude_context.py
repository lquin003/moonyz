import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
from moonyz_research import claude_context, context, mood
from test_context import EVENING, FLAT, SESSIONS, TODAY, daily, filing

from moonyz.prices import MARKET


def known(**changes):
    parts = {"series": {"AAPL": context.history(daily(), FLAT), "MSFT": context.history(daily(), FLAT),
                        MARKET: context.history(FLAT, FLAT)},
             "earlier": {"AAPL": [], "MSFT": []}, "world": {}, "shorts": {}, "events": {}}
    return claude_context.Known(**(parts | changes))


def priced(key="a", published=EVENING):
    return replace(filing(published, key, rest=77.77, move=88.88), soon=3.21, minutes=45.0)


def test_claude_never_sees_the_outcome(config):
    one = priced()
    prompt = claude_context.build([one.article], config.analyst, {one.article.id: one},
                                  known(earlier={"AAPL": [one]}))
    assert "77.7" not in prompt and "88.8" not in prompt and "3.2" in prompt
    assert "earlier_filings" not in prompt  # a filing is not its own past


def test_only_what_was_public_is_shown():
    world = {"oil": [(day, 50.0 if day < TODAY else 999.0) for day in SESSIONS]}
    events = {"2026-03-09": ["Before."], "2026-03-10": ["Same day."], "2026-03-11": ["After."]}
    shown = json.dumps(claude_context.situation(TODAY, known(world=world, events=events)))
    assert "Before." in shown and "999" not in shown
    assert "Same day." not in shown and "After." not in shown

    # A report on short interest is public two weeks later.
    rows = [["2026-01-30", 100, 1.0], ["2026-02-13", 110, 2.0], ["2026-02-27", 999, 9.0]]
    assert claude_context._shorts(rows, TODAY) == {"days_to_buy_back": 2.0, "change_percent": 10.0}


def test_filings_are_read_together_only_within_one_day():
    morning = filing(datetime(2026, 3, 11, 11, tzinfo=UTC), "b", symbol="MSFT")
    next_evening = filing(EVENING + timedelta(days=1), "c", symbol="MSFT")
    groups = claude_context.group([one.article for one in (filing(), morning, next_evening)], 10)
    assert [len(one) for one in groups] == [2, 1]


def test_the_estimate_skips_filings_without_a_first_price(config):
    usage = claude_context.estimate_usage([priced(), filing(key="b")], known(), config.analyst)
    assert (usage.filings, usage.calls) == (1, 1) and usage.tokens_in > claude_context.PER_CALL


def test_missing_context_stops_the_run(tmp_path):
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "daily-prices.json").write_text(json.dumps({MARKET: []}))
    with pytest.raises(RuntimeError, match="mood"):
        claude_context.load(tmp_path, [])


def test_events_keep_only_topics_that_move_markets():
    page = ("'''Armed conflicts and attacks'''\n*[[War]]\n**Troops of [[A|Country A]] cross the "
            "border into its neighbour today. [https://x.org (X)]\n'''Sports'''\n"
            "*A team wins the final of a very big tournament in style.\n")
    assert mood.plain(page) == ["Troops of Country A cross the border into its neighbour today."]


def test_company_queries_use_the_names_in_the_universe():
    assert mood.company_query("LOW") == '"Lowe\'s" sourcelang:english'
    assert mood.company_query("GOOGL") == '("Alphabet Inc" OR "Google") sourcelang:english'


def test_a_timeline_is_read_and_a_refusal_is_not():
    answer = {"timeline": [{"data": [{"date": "20250901T000000Z", "value": -2.8}]}]}
    assert mood.parse_timeline(json.dumps(answer).encode()) == [["2025-09-01", -2.8]]
    with pytest.raises(ValueError):
        mood.parse_timeline(b"Please limit requests")


def test_company_news_stops_when_it_keeps_being_refused(tmp_path, monkeypatch):
    (tmp_path / "research").mkdir()
    monkeypatch.setattr(mood, "fetch", lambda *args, **options: b"Please limit requests")
    problems = mood.download_company_news(tmp_path, datetime(2026, 1, 1, tzinfo=UTC),
                                          sleep=lambda seconds: None)
    assert len(problems) == mood.MAX_FAILURES + 1 and "Stopped" in problems[-1]


def test_the_days_of_the_tests_are_as_expected():
    assert TODAY == date(2026, 3, 10)


def test_saved_answers_are_graded_and_drawn(tmp_path):
    from moonyz_research import charts, context_lab, direction_lab
    assert charts.draw_claude(tmp_path, tmp_path / "charts") == []

    # Two weeks, and one filing that Claude has not read with everything.
    develop = [priced(key=key, published=EVENING + timedelta(days=days))
               for key, days in (("a", 0), ("b", 7), ("unread", 8))]
    chances = {one.article.id: 0.6 for one in develop}
    answers = {key: {"chance_up": chance} for key, chance in chances.items()}
    save = context_lab._save
    save(context_lab.research_folder(tmp_path) / "direction-context.json",
         {"chances": {"article": chances}})
    save(direction_lab.answers_path(tmp_path), answers)
    save(claude_context.answers_path(tmp_path),
         {one.article.id: {"chance_up": 0.5} for one in develop[:2]})

    # "Can't tell" is half right and costs nothing.
    assert "2 filings" in claude_context.grade(tmp_path, develop)
    saved = json.loads(claude_context.results_path(tmp_path).read_text())
    assert saved["tables"]["large"]["rows"]["Claude, everything"]["accuracy"]["mean"] == 50
    assert saved["tables"]["large"]["rows"]["Claude, everything"]["after costs"]["mean"] == 0
    paths = charts.draw_claude(tmp_path, tmp_path / "charts")
    assert len(paths) == 2 and all(path.stat().st_size > 1000 for path in paths)
