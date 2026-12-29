import json
from datetime import UTC, date, datetime, timedelta

import pytest
from moonyz_research import direction, direction_lab
from samples import article

from moonyz.analyst import Reply
from moonyz.prices import MARKET

EVENING = datetime(2026, 3, 10, 20, 30, tzinfo=UTC)  # a Tuesday, 16:30 in New York


def news(published=EVENING, key="a", symbol="AAPL"):
    return article(symbol, key).model_copy(update={"published": published})


def reaction(move, key="a", rest=None, week=0):
    return direction.Reaction(news(EVENING + timedelta(days=7 * week), key), "AAPL", "large", move,
                              rest)


@pytest.mark.parametrize(("published", "days"), [
    (EVENING, (10, 11)),                                    # after the close
    (datetime(2026, 3, 10, 11, 0, tzinfo=UTC), (9, 10)),    # before the open
    (datetime(2026, 3, 9, 11, 0, tzinfo=UTC), (6, 9)),      # before the open on a Monday
    (datetime(2026, 3, 14, 15, 0, tzinfo=UTC), (13, 16)),   # on a Saturday
    (datetime(2026, 3, 10, 20, 0, tzinfo=UTC), (10, 11)),   # at the close exactly
])
def test_the_days_around_the_news(published, days):
    assert direction.around(published) == tuple(date(2026, 3, day) for day in days)


def test_news_in_market_hours_has_no_reaction():
    assert direction.around(datetime(2026, 3, 10, 13, 30, tzinfo=UTC)) is None
    assert direction.around(datetime(2026, 3, 10, 19, 59, tzinfo=UTC)) is None


def test_the_reaction_leaves_out_the_market_and_later_prices():
    tuesday, wednesday = date(2026, 3, 10), date(2026, 3, 11)
    own = {tuesday: (90.0, 100.0), wednesday: (105.0, 500.0)}
    market = {tuesday: (100.0, 100.0), wednesday: (102.0, 100.0)}
    assert direction.reaction(news(), {"AAPL": own}, market).move == pytest.approx(3)
    assert direction.reaction(news(), {"AAPL": {tuesday: (1.0, 1.0)}}, market) is None


def test_scores():
    reactions = [reaction(4.0, "a", 1.0), reaction(-3.0, "b", 2.0, week=1),
                 reaction(1.0, "c", week=2)]
    chances = {"AAPL-a": 0.9, "AAPL-b": 0.2, "AAPL-c": 0.45}
    result = {one.group: one for one in direction.scores(reactions, {"m": chances})}
    assert result["all"].accuracy.mean == pytest.approx(200 / 3)
    assert result["all"].caught.mean == pytest.approx((4 + 3 - 1) / 3)
    assert result["sure calls"].calls == 2 and result["sure calls"].accuracy.mean == 100
    assert result["reactions of 2% or more"].calls == 2
    assert (result["all"].rest_calls, result["all"].rest_accuracy.mean) == (2, 50)
    assert result["all"].rest_caught.mean == pytest.approx(-0.5)


def test_readers_are_compared_on_the_same_articles():
    reactions = [reaction(1.0, "a"), reaction(1.0, "b", week=1), reaction(1.0, "c", week=2)]
    good, bad = {"AAPL-a": 0.8, "AAPL-b": 0.8}, {"AAPL-a": 0.8, "AAPL-b": 0.1, "AAPL-c": 0.1}
    assert direction.better(reactions, good, bad).mean == 50
    assert all(one.calls == 2 for one in direction.scores(reactions, {"x": good, "y": bad})
               if one.group == "all")


def test_a_call_of_half_is_half_right_and_earns_nothing():
    assert direction.right(0.5, 3.0) == 0.5 and direction.caught(0.5, 3.0) == 0
    assert direction.caught(0.4, 3.0) == -3


def test_answers_are_kept_and_not_asked_for_twice(tmp_path, config):
    prompts = []

    def ask(prompt, settings, env):
        prompts.append((json.loads(prompt), settings.model))
        return Reply(output={"answers": [{"article": 0, "chance_up": 0.7, "reason": "r"},
                                         {"article": 5, "chance_up": 0.7, "reason": "r"},
                                         {"article": 1, "chance_up": 7, "reason": "r"}]})
    path = tmp_path / "answers.json"
    articles = [news(key="a"), news(key="b", symbol="MSFT")]
    problems = direction_lab.ask_all(path, articles, config, {}, ask=ask, say=lambda text: None)
    assert list(json.loads(path.read_text())) == ["AAPL-a"] and len(problems) == 1
    assert prompts[0][1] == direction_lab.READER

    # Only the article without a usable answer is asked for again.
    direction_lab.ask_all(path, articles, config, {}, ask=ask, say=lambda text: None)
    assert [entry["candidates"] for entry in prompts[1][0]["articles"]] == [["MSFT"]]


def test_the_final_test_is_never_returned(tmp_path, monkeypatch):
    days = [date(2025, 8, 1), date(2025, 8, 29), date(2025, 9, 2), date(2026, 6, 30),
            date(2026, 7, 1)]
    found = [direction.Reaction(news(datetime(day.year, day.month, day.day, 21, tzinfo=UTC)),
                                "AAPL", "large", 1.0) for day in days]
    monkeypatch.setattr(direction_lab, "past_reactions", lambda folder: found)
    past, develop = direction_lab.periods(tmp_path)
    assert [direction_lab._day(one.article) for one in past] == days[:1]
    assert [direction_lab._day(one.article) for one in develop] == days[2:4]


def test_daily_prices_are_read_by_day(tmp_path):
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "daily-prices.json").write_text(
        json.dumps({MARKET: [["2026-03-10", 1.0, 2.0, 1.9]]}))
    assert direction_lab.daily_prices(tmp_path) == {MARKET: {date(2026, 3, 10): (1.0, 2.0)}}


def test_the_no_ai_weights_are_kept_until_the_filings_change(tmp_path, monkeypatch):
    fits = []
    real = direction_lab.fit
    monkeypatch.setattr(direction_lab, "fit", lambda *known: fits.append(1) or real(*known))
    past = [reaction(1.0 if number % 2 else -1.0, str(number), week=number) for number in range(8)]
    first = direction_lab.train_words(tmp_path, past)
    assert direction_lab.train_words(tmp_path, past) == first and len(fits) == 1
    direction_lab.train_words(tmp_path, past[:-1])
    assert len(fits) == 2
