from datetime import UTC, datetime, timedelta

import pytest
from samples import NOON, Claude, answer, article, signal

from moonyz import risk
from moonyz.broker.base import BrokerError
from moonyz.broker.live import LiveBroker
from moonyz.market import NY, in_after_hours, next_open
from moonyz.models import Account, Order, Quote

EVENING = NOON + timedelta(hours=6)              # 18:00 in New York
MORNING = NOON + timedelta(hours=21, minutes=35)  # 9:35 the next day


def trusting(config, worth=1.0):
    """Settings under which confidence is worth something. The real ones say it is not."""
    after = config.after_hours.model_copy(update={"confidence_worth": worth})
    return config.model_copy(update={"after_hours": after})


@pytest.mark.parametrize("day,hour,minute,inside", [
    (22, 6, 59, False), (22, 7, 0, True), (22, 9, 29, True), (22, 9, 30, False),
    (22, 15, 59, False), (22, 16, 0, True), (22, 19, 59, True), (22, 20, 0, False),
    (24, 16, 59, True), (24, 17, 0, False),       # closes at 13:00
    (25, 12, 0, False), (26, 18, 0, False)])      # a holiday and a Saturday
def test_the_hours(day, hour, minute, inside):
    assert in_after_hours(datetime(2026, 12, day, hour, minute, tzinfo=NY)) is inside


def test_the_next_open_skips_weekends_and_holidays():
    assert next_open(EVENING).astimezone(UTC) == datetime(2026, 12, 23, 14, 30, tzinfo=UTC)
    assert next_open(datetime(2026, 12, 24, 20, tzinfo=UTC)) == datetime(
        2026, 12, 28, 14, 30, tzinfo=UTC)


def test_expected_return(config):
    settings = trusting(config).after_hours
    assert risk.expected_return(0.8, "large", settings) == pytest.approx(0.6 * 2.5)
    assert risk.expected_return(0.5, "large", settings) == 0
    assert risk.expected_return(0.8, "etf", settings) == 0
    # What was measured: confidence is worth nothing.
    assert risk.expected_return(0.99, "large", config.after_hours) == 0


def test_costs(config):
    quote = Quote(symbol="AAPL", bid=99.9, ask=100.1, time=EVENING)
    buying = risk.after_hours_costs("buy", "large", quote, config.paper, EVENING)
    assert buying == pytest.approx(0.2 + 2 * 0.05)
    assert risk.after_hours_costs("short", "large", quote, config.paper, EVENING) > buying


@pytest.mark.parametrize("move,approved", [(0.49, False), (0.51, True)])
def test_the_expected_return_must_beat_the_costs(config, move, approved):
    # 80% sure earns 0.6 of the move: 0.294% or 0.306%, against costs of 0.3%.
    after = trusting(config).after_hours.model_copy(update={"typical_move_pct": {"large": move}})
    quote = Quote(symbol="AAPL", bid=99.9, ask=100.1, time=EVENING)
    book = risk.Book("paper", Account(equity=500, settled_cash=500))
    verdict = risk.check_after_hours(signal(), quote, book, config.limits, after, config.paper,
                                     EVENING)
    assert verdict.approved is approved and verdict.retry is not approved
    assert "expected return" in verdict.reason


def evening_world(make, config, claude=None):
    world = make([article()], claude or Claude(answer()))
    world.agent.config = config
    world.market.prices, world.market.now = {"AAPL": 200.0}, EVENING
    return world


def test_nothing_is_bought_while_confidence_is_worth_nothing(make, config):
    world = evening_world(make, config, Claude(answer(confidence=0.95)))
    world.agent.cycle()
    assert not world.ledger.positions("paper") and world.ledger.signals("pending")


def test_bought_in_the_evening_and_closed_after_the_open(make, config):
    world = evening_world(make, trusting(config))
    world.agent.cycle()
    assert len(world.ledger.positions("paper")) == 1

    # Nothing is closed before the open, not even after a large fall.
    world.market.now, world.market.prices = MORNING - timedelta(hours=1), {"AAPL": 150.0}
    world.agent.cycle()
    assert len(world.ledger.positions("paper")) == 1
    world.market.now, world.market.prices = MORNING, {"AAPL": 201.0}
    world.agent.cycle()
    assert not world.ledger.positions("paper")


def test_switched_off_or_too_unsure_means_no_trade(make, config):
    off = trusting(config)
    off = off.model_copy(update={
        "after_hours": off.after_hours.model_copy(update={"enabled": False})})
    world = evening_world(make, off)
    world.agent.cycle()
    assert not world.ledger.positions("paper")


def test_low_confidence_is_refused_after_hours_too(make, config):
    world = evening_world(make, trusting(config, 1.5), Claude(answer(confidence=0.64)))
    world.agent.cycle()
    assert not world.ledger.positions("paper")


def test_evening_prices_never_set_a_lasting_halt(make, config):
    world = evening_world(make, trusting(config))
    world.ledger.set("peak:paper", "1000")
    world.agent.cycle()
    assert world.ledger.get("halt:paper") is None and world.ledger.get("peak:paper") == "1000"
    assert not world.ledger.positions("paper")
    assert not world.ledger.rows("SELECT * FROM equity")


def test_real_orders_are_refused_outside_regular_hours(make, config):
    world = make()
    (world.folder / "LIVE_UNLOCKED").touch()
    broker = LiveBroker(world.ledger, None, config.limits, world.folder)
    quote = Quote(symbol="AAPL", bid=99.9, ask=100.0, time=EVENING)
    order = Order(client_id="a", symbol="AAPL", side="buy", qty=0.1, tier="large", reason="r")
    with pytest.raises(BrokerError, match="regular market hours"):
        broker.submit(order, quote, EVENING)
    book = risk.Book("live", Account(equity=500, settled_cash=500))
    assert not risk.check_after_hours(signal(), quote, book, config.limits,
                                      trusting(config).after_hours, config.paper, EVENING).approved
