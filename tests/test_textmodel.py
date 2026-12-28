import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from conftest import article
from test_rubric import SEEN, bars

from moonyz.textmodel import (
    QUESTIONS,
    Case,
    cases,
    fit,
    ranking,
    read,
    train,
    walk_forward,
)


def case(day, good, key="a", known=True):
    entry = datetime(2026, 1, 5, 15, 30, tzinfo=UTC) + timedelta(days=day)
    return Case(article(key=f"{key}{day}"), "AAPL", entry, entry,
                {"asks: guidance raised": 1.0} if good else {"asks: guidance cut": 1.0},
                entry + timedelta(days=15) if known else None, good if known else None)


@pytest.mark.parametrize(("text", "question"), [
    ("The company raised its full year revenue guidance.", "guidance raised"),
    ("We are lowering our 2026 outlook.", "guidance cut"),
    ("The study met its primary endpoint.", "trial succeeded"),
    ("The trial did not meet its goal.", "trial failed"),
    ("It received a complete response letter.", "refused or on hold"),
    ("Its chief financial officer will step down.", "executive leaves")])
def test_questions(text, question):
    assert f"asks: {question}" in read(article(text=text))
    assert f"asks: {question}" not in read(article(text="Nothing happened today."))


def test_figures_count_both_ways():
    answers = read(article(text="Revenue increased 10% while net income decreased 30%."))
    assert "share of figures rising" not in answers  # one each way is neither
    assert answers["typical change in figures"] < 0


def test_reading_is_repeatable_and_limited_to_what_claude_sees():
    text = "word " * 1600 + "raised its guidance"
    assert read(article(text=text)) == read(article(text=text))
    assert "asks: guidance raised" not in read(article(text=text))
    assert len(QUESTIONS) > 20


def test_fit_learns_and_shrinks():
    rows = [{"good": 1.0}] * 60 + [{"bad": 1.0}] * 60 + [{"noise": 1.0}] * 2
    labels = [True] * 60 + [False] * 60 + [True, False]
    weeks = list(range(122))
    weights = fit(rows, labels, weeks)
    assert weights == fit(rows, labels, weeks)
    assert weights.of["good"] > 0 > weights.of["bad"]
    assert abs(weights.of["noise"]) < 0.05
    assert abs(fit(rows, labels, weeks, shrink=1000).of["good"]) < weights.of["good"]


def test_cases_use_no_prices_from_after_entry():
    news = article()
    series, market = bars(first="2026-10-01"), bars(first="2026-10-01", wiggle=0)
    crash = bars(first="2026-10-01", after={datetime(2026, 12, 23, 14, 30, tzinfo=UTC): 50.0})
    calm, crashed = (cases([(news, SEEN)], {"AAPL": prices}, market)[0]
                     for prices in (series, crash))
    assert calm.answers == crashed.answers
    assert crashed.beat is None  # ten trading days are not over by the end of December

    # With prices until January, the result is known: the crash.
    longer = bars(first="2026-10-01", last="2027-01-15",
                  after={datetime(2026, 12, 23, 14, 30, tzinfo=UTC): 50.0})
    done = cases([(news, SEEN)], {"AAPL": longer}, bars("2026-10-01", "2027-01-15", wiggle=0))[0]
    assert done.beat is False and done.known > done.entry + timedelta(days=13)


def test_walk_forward_never_learns_from_unfinished_or_later_results():
    history = [case(day, day % 2 == 0) for day in range(200)]
    honest = walk_forward("market", history, {})
    first_test = min(example.entry for example, _, _ in honest)
    assert first_test >= datetime(2026, 5, 1, tzinfo=UTC)

    # Flipping every result from the last test month cannot change any call made before it ended.
    last = max(example.entry for example in history).strftime("%Y-%m")

    def flip(example):
        in_last_month = example.entry.strftime("%Y-%m") == last
        return replace(example, beat=not example.beat) if in_last_month else example
    flipped = [flip(example) for example in history]
    again = walk_forward("market", flipped, {})
    assert [chance for _, _, chance in again] == [chance for _, _, chance in honest]


def test_opus_version_copies_the_calls_it_was_shown():
    history = [case(day, day % 2 == 0) for day in range(100)]
    calls = {(example.article.id, "AAPL"): "up" if example.beat else "down" for example in history}
    reader = train("opus", history, calls)
    assert reader.call(case(300, True)).direction == "up"
    assert reader.call(case(301, False)).direction == "down"
    assert "guidance raised" in reader.call(case(300, True)).reason


def test_no_calls_to_copy_means_no_calls():
    history = [case(day, True) for day in range(30)]
    assert train("opus", history, {}).call(case(300, True)) is None


def test_ranking():
    assert ranking([(0.9, True), (0.1, False)]) == 1
    assert ranking([(0.1, True), (0.9, False)]) == 0
    assert ranking([(0.5, True), (0.5, False)]) == 0.5


def test_errors_match_the_textbook_for_a_single_yes_no_variable():
    # Without shrinkage or grouping, the error of a two-group comparison has a known formula.
    rows = [{"x": 1.0}] * 200 + [{}] * 200
    labels = [number < 140 for number in range(200)] + [number < 100 for number in range(200)]
    weights = fit(rows, labels, list(range(400)), shrink=1e-9)
    assert weights.of["x"] == pytest.approx(math.log(140 / 60), abs=1e-6)
    assert weights.errors["x"] == pytest.approx(
        math.sqrt(1 / 140 + 1 / 60 + 1 / 100 + 1 / 100), rel=0.01)


def test_related_articles_give_larger_errors():
    rows = [{"x": 1.0}] * 200 + [{}] * 200
    labels = [number // 20 % 2 == 0 for number in range(400)]  # whole weeks go the same way
    alone = fit(rows, labels, list(range(400)))
    weekly = fit(rows, labels, [number // 20 for number in range(400)])
    assert weekly.of == alone.of
    assert weekly.errors["x"] > 2 * alone.errors["x"]


def test_range_surrounds_the_chance_and_narrows_with_more_data():
    def width(copies):
        rows = ([{"x": 1.0}] * 6 + [{}] * 6) * copies
        labels = ([True] * 4 + [False] * 2 + [True] * 3 + [False] * 3) * copies
        weights = fit(rows, labels, list(range(len(rows))))
        low, high = weights.range({"x": 1.0})
        assert low < weights.chance({"x": 1.0}) < high
        return high - low
    assert width(100) < width(25)


def test_calls_state_their_margin():
    history = [case(day, day % 2 == 0) for day in range(100)]
    reason = train("market", history, {}).call(case(300, True)).reason
    assert "of beating the market: " in reason
