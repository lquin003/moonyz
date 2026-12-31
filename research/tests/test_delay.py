import json
import math
from datetime import UTC, datetime, timedelta

import pytest
from moonyz_research import delay
from moonyz_research.archive import parse_outside
from samples import bars

from moonyz.rubric import Bar, load_rubric

NEWS = datetime(2026, 3, 10, 15, 0, tzinfo=UTC)   # a Tuesday, 11:00 in New York
ENTRY = datetime(2026, 3, 10, 16, 30, tzinfo=UTC)  # after the run at 11:35
FEES = {"large": 0.0, "small": 0.0}


def call(direction="up", tier="large", published=NEWS, entry=ENTRY):
    return delay.Call("AAPL", tier, direction, published, entry)


def follow(one, changes, last="2026-04-30", market_changes=None, fees=FEES):
    stock = bars("2026-02-02", last, wiggle=0, after=changes)
    market = bars("2026-02-02", last, wiggle=0, after=market_changes)
    return delay.path(one, stock, {bar.start: bar for bar in market}, load_rubric(), fees)


def test_a_jump_is_lost_after_it_and_a_later_drift_is_not():
    # Up 10% in the first hour after the news, then to 121 two days later.
    left = follow(call(), {datetime(2026, 3, 10, 15, 30, tzinfo=UTC): 110.0,
                           datetime(2026, 3, 12, 13, 30, tzinfo=UTC): 121.0}).left
    assert left["just before the news"] == pytest.approx(21)
    assert left["first price after it"] == left["our entry"] == pytest.approx(10)
    assert left["1 day later"] == pytest.approx(10)
    assert left["3 days later"] == pytest.approx(0)


def test_a_call_down_earns_when_the_price_falls():
    crash = {datetime(2026, 3, 11, 13, 30, tzinfo=UTC): 90.0}
    assert follow(call("down"), crash).left["our entry"] == pytest.approx(10)
    assert follow(call("up"), crash).left["our entry"] == pytest.approx(-10)


def test_a_move_of_the_whole_market_does_not_count():
    rise = {datetime(2026, 3, 11, 13, 30, tzinfo=UTC): 105.0}
    assert follow(call(), rise, market_changes=rise).left["our entry"] == pytest.approx(0)


def test_prices_after_the_exit_change_nothing():
    # The tenth trading day after March 10 is March 24.
    after, inside = (datetime(2026, 3, day, 13, 30, tzinfo=UTC) for day in (25, 24))
    assert follow(call(), {after: 500.0}).left["our entry"] == pytest.approx(0)
    assert follow(call(), {inside: 150.0}).left["our entry"] == pytest.approx(50)


def test_a_call_that_is_not_over_is_left_out():
    assert follow(call(), {}, last="2026-03-24")
    assert follow(call(), {}, last="2026-03-23") is None


def test_costs_are_paid_twice_and_shorts_also_borrow():
    sides = load_rubric().costs.side_pct
    assert follow(call(tier="small"), {}).costs["our entry"] == pytest.approx(2 * sides["small"])
    short = follow(call("down"), {}, fees={"large": 36.5}).costs["our entry"]
    assert short == pytest.approx(2 * sides["large"] + 1.4, abs=0.05)  # 0.1% a day for 14 days


def test_news_overnight_starts_at_the_next_open():
    evening = datetime(2026, 3, 10, 21, 0, tzinfo=UTC)
    opening = datetime(2026, 3, 11, 13, 30, tzinfo=UTC)
    left = follow(call(published=evening, entry=opening), {opening: 120.0}).left
    assert left["just before the news"] == pytest.approx(20)
    assert left["first price after it"] == left["our entry"] == pytest.approx(0)


def test_calls_from_one_week_count_as_related():
    values = [1.0, 1.0, -1.0, -1.0]
    apart = delay.estimate(values, [1, 2, 3, 4])
    together = delay.estimate(values, [1, 1, 2, 2])
    assert apart.mean == together.mean == 0
    assert together.margin > apart.margin
    assert delay.estimate(values, [1, 1, 1, 1]).margin == math.inf


def test_the_report_splits_calls_and_hides_starts_a_reader_may_not_use():
    paths = [follow(call(published=NEWS + timedelta(days=7 * week), entry=ENTRY + timedelta(
        days=7 * week)), {}, last="2026-06-30") for week in range(3)]
    sections = delay.report({"m": (paths, tuple(delay.WAITS))})
    assert {section["group"] for section in sections} == {
        "all", "large companies", "news while the market was open"}
    assert [row.start for row in sections[0]["rows"]] == list(delay.WAITS)
    assert "3 days later" in delay.describe(sections)


EVENING = datetime(2026, 3, 10, 20, 40, tzinfo=UTC)  # 16:40 in New York, after the close
OPENING = datetime(2026, 3, 11, 13, 30, tzinfo=UTC)


def soon_after(published, price, start=datetime(2026, 3, 10, 21, 0, tzinfo=UTC), opening=120.0):
    """The stock closes at 100, trades at `price` in the evening and opens at `opening`."""
    stock = bars("2026-02-02", "2026-04-30", wiggle=0, after={OPENING: opening})
    market = bars("2026-02-02", "2026-04-30", wiggle=0)
    outside = [Bar(start, start + timedelta(hours=1), price, price)]
    flat = {start: Bar(start, start + timedelta(hours=1), 100.0, 100.0)}
    return delay.early(call(published=published, entry=OPENING), stock, outside,
                       {bar.start: bar for bar in market}, flat)


def test_a_reaction_after_hours_is_split_into_before_and_after_the_first_price():
    move = soon_after(EVENING, 115.0)
    assert (move.minutes, move.soon, move.by_entry) == pytest.approx((20, 15, 20))
    assert delay.share_done([move, move]).mean == pytest.approx(75)
    assert delay.early_gain([move, move]).mean == pytest.approx(5)


def test_a_fall_counts_like_a_rise():
    fall = soon_after(EVENING, 90.0, opening=80.0)
    assert delay.share_done([fall, soon_after(EVENING, 110.0)]).mean == pytest.approx(50)


def test_a_late_price_or_news_in_market_hours_is_left_out():
    assert soon_after(EVENING - timedelta(minutes=39), 115.0)
    assert soon_after(EVENING, 115.0, start=EVENING + timedelta(minutes=61)) is None
    assert soon_after(NEWS, 115.0) is None


def test_only_prices_from_outside_market_hours_are_kept():
    stamps = [int(moment.timestamp()) for moment in (EVENING, NEWS)]
    page = {"chart": {"result": [{"timestamp": stamps, "indicators": {
        "quote": [{"open": [1.0, 2.0], "close": [1.0, 2.0]}]}}]}}
    assert [bar.start for bar in parse_outside(json.dumps(page).encode())] == [EVENING]
