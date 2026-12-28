from dataclasses import replace
from datetime import UTC, datetime

import pytest
from samples import SEEN, article, bars, signal

from moonyz import dashboard
from moonyz.null import compare, swapped_profit
from moonyz.prices import MARKET
from moonyz.rubric import Rubric, event_type, load_rubric, refusal, score
from moonyz.simulate import every_call, outcome, simulate, wilson

BORROW = {"large": 3.0, "small": 20.0}


def rec(symbol="AAPL", series=None, seen=SEEN, **changes):
    """A scored recommendation. `changes` are passed on to the signal."""
    return score(signal(symbol, **changes), article(symbol), seen, series or bars(),
                 load_rubric(), 24)


def run(recs, series, name="aggressive", cash=50_000.0, **changes):
    """One profile's simulated trades. `changes` replace settings of the profile."""
    rubric = load_rubric()
    profile = rubric.profiles[name].model_copy(update=changes)
    return simulate(recs, series, profile, rubric, cash, BORROW)


def test_same_input_gives_same_score_within_range():
    assert rec() == rec()
    assert 0 <= rec().score <= 100
    assert rec().score == pytest.approx(sum(rec().points.values()))


def test_score_ignores_prices_after_entry():
    crash = bars(after={datetime(2026, 12, 23, 14, 30, tzinfo=UTC): 50.0})
    assert rec(series=crash) == rec()


def test_entry_is_the_first_hour_after_the_news_was_seen():
    assert rec().entry == datetime(2026, 12, 22, 17, 30, tzinfo=UTC)
    assert rec(series=bars(last="2026-12-21")).entry is None


def test_confidence_points_at_both_ends():
    assert rec(confidence=0.50).points["confidence"] == 0
    assert rec(confidence=0.80).points["confidence"] == 35


def test_a_move_already_made_costs_room():
    jumped = bars(after={datetime(2026, 12, 22, 17, 30, tzinfo=UTC): 110.0})
    assert rec().points["room"] == 20
    assert rec(series=jumped).points["room"] == 0


def test_too_little_history_or_no_direction_is_blocked():
    assert rec(series=bars(first="2026-12-18")).blocked == "not enough price history"
    assert rec(direction="neutral").blocked == "no direction"


def test_profile_limits_on_each_side():
    # Exactly at each limit is accepted, and just below it is refused.
    rubric = load_rubric()
    for profile in rubric.profiles.values():
        good = replace(rec(), score=profile.min_score, confidence=profile.min_confidence)
        assert refusal(good, profile) is None
        assert "score" in refusal(replace(good, score=profile.min_score - 0.1), profile)
        assert "confidence" in refusal(
            replace(good, confidence=profile.min_confidence - 0.01), profile)

    # A bet on a fall needs a profile that allows it.
    fall = replace(rec(direction="down"), score=100)
    longs_only = rubric.profiles["moderate"].model_copy(update={"shorts": False})
    assert refusal(fall, longs_only) == "does not bet on falls"
    assert refusal(fall, rubric.profiles["aggressive"]) is None


def test_weights_must_add_up():
    settings = load_rubric().model_dump()
    settings["weights"]["room"] += 1
    with pytest.raises(ValueError, match="add up to 100"):
        Rubric.model_validate(settings)


def test_event_type_prefers_the_quote():
    trial = signal().model_copy(update={"quote": "the primary endpoint was not met"})
    assert event_type(trial, article(text="An acquisition")) == "clinical"


@pytest.mark.parametrize(("price", "why"), [(90.5, "still open"), (89.0, "stop-loss")])
def test_stop_loss(price, why):
    series = bars(last="2026-12-22", wiggle=0.002,
                  after={datetime(2026, 12, 22, 18, 30, tzinfo=UTC): price})
    trade = run([rec(series=series)], {"AAPL": series}, stop_pct={"large": 10.0}).trades[0]
    assert trade.why == why


def test_target_and_costs():
    series = bars(after={datetime(2026, 12, 22, 18, 30, tzinfo=UTC): 120.0})
    trade = run([rec(series=series)], {"AAPL": series}).trades[0]
    assert trade.why == "target reached"
    assert trade.profit == pytest.approx((120 * 0.999 / (trade.entry_price) - 1) * trade.usd)


def test_short_gains_when_the_price_falls():
    series = bars(after={datetime(2026, 12, 22, 18, 30, tzinfo=UTC): 80.0})
    trade = run([rec(series=series, direction="down")], {"AAPL": series}).trades[0]
    assert trade.side == "short" and trade.profit > 0


def test_time_up_and_flat_price_loses_only_costs():
    series = bars(wiggle=0.0001)
    result = run([rec(series=series)], {"AAPL": series}, target_sigma=100)
    assert result.trades[0].why == "time up"
    assert -30 < result.equity[-1][1] - 50_000 < 0


def test_cash_and_position_limits():
    series = {"AAPL": bars(), "MSFT": bars()}
    both = [rec("AAPL"), rec("MSFT")]
    assert len(run(both, series, cash=20_000).trades) == 2
    assert "not enough cash" in run(both, series, cash=19_999).skipped.values()
    assert "position limit reached" in run(both, series, max_positions=1).skipped.values()


def test_outcome_is_measured_against_the_market():
    risen = bars(wiggle=0, after={datetime(2026, 12, 22, 18, 30, tzinfo=UTC): 110.0})
    recommendation = rec(series=bars())
    result = outcome(recommendation, risen, bars(wiggle=0))
    assert result.excess_pct == pytest.approx(10) and result.complete
    unfinished = bars(last="2026-12-23")
    assert not outcome(recommendation, unfinished, unfinished).complete


def test_wilson_is_wide_for_few_trades():
    low, high = wilson(3, 5)
    assert low < 0.5 < high


def test_every_call_matches_the_measured_outcome():
    series = bars(after={datetime(2026, 12, 23, 14, 30, tzinfo=UTC): 110.0})
    recommendation = rec(series=series)
    [trade] = every_call([recommendation, rec(direction="neutral")], {"AAPL": series},
                         load_rubric(), BORROW)
    moved = outcome(recommendation, series, bars(wiggle=0)).move_pct
    assert trade.change_pct == pytest.approx(moved, abs=0.25)  # apart from costs
    assert trade.why == "time up"


def test_page_cannot_be_broken_by_a_headline(config):
    bad = article().model_copy(update={"title": "</script><script>alert(1)</script>"})
    series = {"AAPL": bars(), MARKET: bars()}
    results = dashboard.dataset("Test", [(signal(), bad, SEEN)], 1, series, load_rubric(), config)
    buckets = results["buckets"]
    assert [(bucket["from"], bucket["to"]) for bucket in buckets] == [(0, 44), (45, 64), (65, 100)]
    assert sum(bucket["n"] for bucket in buckets) == results["all"]["n"] == 1
    html = dashboard.page({"sets": {"paper": results}})
    assert "alert(1)" in html and "<script>alert" not in html
    assert html.count("</script>") == 1


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("change", [80.0, 101.0, 120.0])  # a stop or target, and still open
def test_swapping_a_trade_for_itself_gives_its_own_profit(direction, change):
    series = bars(last="2026-12-23", after={datetime(2026, 12, 22, 18, 30, tzinfo=UTC): change})
    trade = run([rec(series=series, direction=direction)], {"AAPL": series}).trades[0]
    same = swapped_profit(trade, series, trade.opened, trade.closed or series[-1].end,
                          load_rubric(), BORROW)
    assert same == pytest.approx(trade.profit)


@pytest.mark.parametrize(("price", "winner"), [(120.0, True), (85.0, False)])
def test_null_ranks_a_winner_high_a_loser_low_and_repeats(price, winner):
    # Fewer random runs than usual, to keep the test quick.
    rubric = load_rubric()
    rubric = rubric.model_copy(update={"null": rubric.null.model_copy(update={"runs": 500})})

    # One ticker jumps after the trade starts, and the others stay where they are.
    jump = datetime(2026, 12, 22, 18, 30, tzinfo=UTC)
    series = {symbol: bars() for symbol in ("MSFT", "NVDA", "AMZN", "META", MARKET)}
    series["AAPL"] = bars(after={jump: price})
    trades = run([rec(series=series["AAPL"])], series).trades

    # Both comparisons agree on which side of luck the trade is, and give the same result twice.
    luck = compare(trades, series, rubric, BORROW)
    assert luck == compare(trades, series, rubric, BORROW)
    assert all(null["low"] <= null["median"] <= null["high"] for null in luck.values())
    assert all((null["beaten"] > 0.7) == winner for null in luck.values())
    assert all((null["p"] < 0.5) == winner for null in luck.values())


def test_null_needs_a_trade():
    assert compare([], {MARKET: bars()}, load_rubric(), BORROW) is None
