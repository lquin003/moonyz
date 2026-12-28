from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from conftest import article, signal

from moonyz import dashboard
from moonyz.analyst import Reply
from moonyz.history import MARKET, batches, check_model, next_run, parse_bars, past_signals
from moonyz.ledger import Ledger
from moonyz.market import NY, is_session, session
from moonyz.null import compare, swapped_profit
from moonyz.rubric import Bar, Rubric, event_type, load_rubric, refusal, score
from moonyz.simulate import every_call, outcome, simulate, wilson

SEEN = datetime(2026, 12, 22, 16, 35, tzinfo=UTC)
BORROW = {"large": 3.0, "small": 20.0}


def bars(first="2026-11-16", last="2026-12-31", price=100.0, wiggle=0.01, after=None):
    """Hourly bars that swing a little each day; `after` maps a start time to a new price."""
    out, day, level = [], datetime.fromisoformat(first).date(), price
    while day <= datetime.fromisoformat(last).date():
        if is_session(day):
            start, close = (t.astimezone(UTC) for t in session(day))
            base = level * (1 + (wiggle if day.toordinal() % 2 else 0))
            while start < close:
                value = base
                for since, new in (after or {}).items():
                    value = new if start >= since else value
                out.append(Bar(start, min(start + timedelta(hours=1), close), value, value))
                start += timedelta(hours=1)
        day += timedelta(days=1)
    return out


def rec(symbol="AAPL", series=None, seen=SEEN, **kw):
    return score(signal(symbol, **kw), article(symbol), seen, series or bars(), load_rubric(), 24)


def run(recs, series, name="aggressive", cash=50_000.0, **changes):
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
    rubric = load_rubric()
    for profile in rubric.profiles.values():
        good = replace(rec(), score=profile.min_score, confidence=profile.min_confidence)
        assert refusal(good, profile) is None
        assert "score" in refusal(replace(good, score=profile.min_score - 0.1), profile)
        assert "confidence" in refusal(
            replace(good, confidence=profile.min_confidence - 0.01), profile)
    fall = replace(rec(direction="down"), score=100)
    longs_only = rubric.profiles["moderate"].model_copy(update={"shorts": False})
    assert refusal(fall, longs_only) == "does not bet on falls"
    assert refusal(fall, rubric.profiles["aggressive"]) is None


def test_weights_must_add_up():
    data = load_rubric().model_dump()
    data["weights"]["room"] += 1
    with pytest.raises(ValueError, match="add up to 100"):
        Rubric.model_validate(data)


def test_event_type_prefers_the_quote():
    s = signal().model_copy(update={"quote": "the primary endpoint was not met"})
    assert event_type(s, article(text="An acquisition")) == "clinical"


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
    up = bars(wiggle=0, after={datetime(2026, 12, 22, 18, 30, tzinfo=UTC): 110.0})
    r = rec(series=bars())
    result = outcome(r, up, bars(wiggle=0))
    assert result.excess_pct == pytest.approx(10) and result.complete
    assert not outcome(r, bars(last="2026-12-23"), bars(last="2026-12-23")).complete


def test_wilson_is_wide_for_few_trades():
    low, high = wilson(3, 5)
    assert low < 0.5 < high


def test_next_run():
    at = datetime(2026, 12, 22, 16, 35, tzinfo=UTC)
    assert next_run(at) == at
    assert next_run(at + timedelta(seconds=1)) == at + timedelta(hours=1)


def test_batches_never_share_a_ticker():
    found = batches([article(key="a"), article(key="b", hours=2), article("MSFT")], 10)
    assert sorted(len(b) for b in found) == [1, 2]
    assert all(len({s for a in b for s in a.symbols}) == len(b) for b in found)


def test_parse_bars_keeps_only_finished_regular_hours():
    import json
    day = datetime(2026, 12, 24, 9, 30, tzinfo=NY)  # closes at 13:00
    starts = [day - timedelta(hours=1), day, day + timedelta(hours=1), day + timedelta(hours=3.5)]
    data = json.dumps({"chart": {"result": [{
        "timestamp": [int(t.timestamp()) for t in starts],
        "indicators": {"quote": [{"open": [1, 2, 3, 4], "close": [1, 2, 3, 4]}]}}]}}).encode()
    assert [b.open for b in parse_bars(data, day + timedelta(hours=9))] == [2, 3]
    assert [b.open for b in parse_bars(data, day + timedelta(minutes=70))] == [2]


def test_collect_saves_answers_and_asks_once(tmp_path, config, monkeypatch):
    from conftest import NOON, Claude, answer

    from moonyz import history
    monkeypatch.setattr(history, "past_filings", lambda env, since: [article()])
    claude, ledger = Claude(answer()), Ledger(tmp_path / "t.db")
    for _ in range(2):
        assert history.collect(tmp_path, ledger, config, {}, NOON, 30, claude, lambda _: None) == []
    assert claude.calls == 1
    assert '"read_at": "2026-12-22T16:35:00+00:00"' in claude.prompts[0]
    signals, articles = past_signals(tmp_path, config.analyst.model)
    assert len(signals) == articles == 1
    assert not ledger.rows("SELECT * FROM signals")
    other = config.model_copy(update={
        "analyst": config.analyst.model_copy(update={"model": "claude-opus-4-6"})})
    assert history.collect(tmp_path, ledger, other, {}, NOON, 365,
                           lambda *_: Reply(error="down"), lambda _: None)
    assert past_signals(tmp_path, "claude-opus-4-6")[1] == 0
    assert past_signals(tmp_path, config.analyst.model)[1] == 1  # the other model's are safe


def test_collect_stops_after_repeated_failures(tmp_path, config, monkeypatch):
    from moonyz import history
    many = [article(key=str(i)) for i in range(30)]  # one ticker, so one call each
    monkeypatch.setattr(history, "past_filings", lambda env, since: many)
    calls = []

    def down(*_):
        calls.append(1)
        return Reply(error="limit reached")
    problems = history.collect(tmp_path, Ledger(tmp_path / "t.db"), config, {}, SEEN, 30, down,
                               lambda _: None)
    assert "Stopped after repeated failures" in " ".join(problems)
    assert len(calls) < 15


def test_a_model_is_not_tested_on_its_own_training_period():
    check_model("claude-sonnet-5-6", datetime(2026, 11, 1, tzinfo=UTC))
    with pytest.raises(RuntimeError, match="may already know"):
        check_model("claude-sonnet-5-6", datetime(2026, 10, 31, tzinfo=UTC))
    with pytest.raises(RuntimeError, match="TRAINED_BEFORE"):
        check_model("unknown", SEEN)


def test_every_call_matches_the_measured_outcome():
    series = bars(after={datetime(2026, 12, 23, 14, 30, tzinfo=UTC): 110.0})
    r = rec(series=series)
    trade = every_call([r, rec(direction="neutral")], {"AAPL": series}, load_rubric(), BORROW)
    assert len(trade) == 1
    moved = outcome(r, series, bars(wiggle=0)).move_pct
    assert trade[0].change_pct == pytest.approx(moved, abs=0.25)  # apart from costs
    assert trade[0].why == "time up"


def test_page_cannot_be_broken_by_a_headline(config):
    bad = article().model_copy(update={"title": "</script><script>alert(1)</script>"})
    series = {"AAPL": bars(), MARKET: bars()}
    data = dashboard.dataset("Test", [(signal(), bad, SEEN)], 1, series, load_rubric(), config)
    assert [(b["from"], b["to"]) for b in data["buckets"]] == [(0, 44), (45, 64), (65, 100)]
    assert sum(b["n"] for b in data["buckets"]) == data["all"]["n"] == 1
    html = dashboard.page({"sets": {"paper": data}})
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


def test_null_ranks_a_winner_high_a_loser_low_and_repeats():
    rubric = load_rubric().model_copy(update={"null": load_rubric().null.model_copy(
        update={"runs": 500})})
    jump = datetime(2026, 12, 22, 18, 30, tzinfo=UTC)
    flat = {s: bars() for s in ("MSFT", "NVDA", "AMZN", "META", MARKET)}
    for price, winner in ((120.0, True), (85.0, False)):
        series = {**flat, "AAPL": bars(after={jump: price})}
        trades = run([rec(series=series["AAPL"])], series).trades
        found = compare(trades, series, rubric, BORROW)
        assert found == compare(trades, series, rubric, BORROW)
        for null in found.values():
            assert null["low"] <= null["median"] <= null["high"]
            assert (null["beaten"] > 0.7) == winner
            assert (null["p"] < 0.5) == winner


def test_null_needs_a_trade():
    assert compare([], {MARKET: bars()}, load_rubric(), BORROW) is None
