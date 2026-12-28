from datetime import timedelta

import pytest
from conftest import NOON, signal

from moonyz import risk
from moonyz.models import Account, Position, Quote
from moonyz.risk import Book


def quote(symbol="AAPL", bid=99.95, ask=100.05, age=0, halted=False):
    return Quote(symbol=symbol, bid=bid, ask=ask, time=NOON - timedelta(seconds=age), halted=halted)


def held(symbol, tier="large", side="long", price=100.0, days=0):
    return Position(symbol=symbol, side=side, tier=tier, qty=1, entry_price=price,
                    opened=NOON - timedelta(days=days))


def book(mode="paper", cash=500.0, positions=(), bought=0.0, halt=None):
    return Book(mode, Account(equity=500, settled_cash=cash), list(positions), bought, halt)


def entry(config, symbol="AAPL", side="buy", price=None, account=None):
    return risk.check_entry(symbol, side, price or quote(symbol), account or book(), config.limits,
                            NOON)


SIX = ("MSFT", "V", "MA", "KO", "PEP", "BA")  # as many positions as are allowed


@pytest.mark.parametrize("symbol,usd", [("AAPL", 50), ("XBI", 50), ("CRSP", 25), ("SH", 25)])
def test_sizes(config, symbol, usd):
    assert entry(config, symbol).usd == usd


@pytest.mark.parametrize("changes,word", [
    ({"symbol": "GME"}, "allowed list"),
    ({"account": book(halt="drawdown")}, "halted"),
    ({"price": quote(halted=True)}, "halted"),
    ({"price": quote(age=121)}, "old"),
    ({"price": quote(bid=99.7, ask=100.3)}, "spread"),
    ({"price": quote(bid=2.99, ask=2.995)}, "price"),
    ({"price": quote(bid=0, ask=1)}, "invalid"),
    ({"price": quote(bid=101, ask=100)}, "invalid"),
    ({"account": book(positions=[held("AAPL")])}, "already"),
    ({"account": book(positions=[held(symbol) for symbol in SIX])}, "limit"),
    ({"symbol": "CRSP", "account": book(positions=[held("BEAM", "small"), held("NTLA", "small")])},
     "small"),
    ({"symbol": "SH", "account": book(positions=[held("PSQ", "inverse")])}, "inverse"),
    ({"account": book(bought=100)}, "used up"),
    ({"account": book(cash=0)}, "used up"),
    ({"side": "short", "account": book("live")}, "not allowed"),
    ({"symbol": "XBI", "side": "short"}, "company"),
    ({"side": "short",
      "account": book(positions=[held(symbol, side="short") for symbol in ("V", "MA", "KO")])},
     "short limit")])
def test_refusals(config, changes, word):
    decision = entry(config, **changes)
    assert not decision.approved and word in decision.reason


def test_just_inside_each_limit(config):
    assert entry(config, price=quote(age=120)).approved
    assert entry(config, price=quote(bid=99.76, ask=100.25)).approved
    assert entry(config, price=quote(bid=3.0, ask=3.01)).approved
    five = [held(symbol) for symbol in ("MSFT", "V", "MA", "KO", "BA")]
    assert entry(config, account=book(positions=five)).approved
    assert entry(config, "CRSP", price=quote("CRSP", 99.3, 100.7), account=book(
        positions=[held("BEAM", "small")])).approved


def test_buy_shrinks_to_what_is_left(config):
    assert entry(config, account=book(bought=70)).usd == 30
    assert entry(config, account=book(cash=20)).usd == 20


def test_paper_shorts_do_not_use_up_long_slots(config):
    shorts = [held(symbol, side="short") for symbol in ("V", "MA", "KO")]
    longs = [held(symbol) for symbol in ("MSFT", "BA", "CAT", "GE", "HON")]
    assert entry(config, account=book(positions=shorts + longs)).approved


@pytest.mark.parametrize("news,approved", [
    (signal(confidence=0.65), True), (signal(confidence=0.64), False),
    (signal(direction="neutral"), False), (signal(hours=30), False)])
def test_signal_gate(config, news, approved):
    assert risk.check_signal(news, quote(), book(), config.limits, NOON).approved is approved


@pytest.mark.parametrize("position,bid,ask,signals,word", [
    (held("AAPL"), 92.01, 92.05, [], None),
    (held("AAPL"), 91.99, 92.05, [], "stop"),
    (held("CRSP", "small"), 85.1, 85.2, [], None),
    (held("CRSP", "small"), 84.9, 85.2, [], "stop"),
    (held("AAPL", side="short"), 107.8, 107.9, [], None),
    (held("AAPL", side="short"), 107.9, 108.1, [], "stop"),
    (held("AAPL", days=20), 100, 100.1, [], None),       # 14 trading days
    (held("AAPL", days=21), 100, 100.1, [], "held"),
    (held("SH", "inverse", days=6), 100, 100.1, [], None),
    (held("SH", "inverse", days=7), 100, 100.1, [], "held"),
    (held("AAPL"), 100, 100.1, [signal(direction="down")], "other way"),
    (held("AAPL"), 100, 100.1, [signal(direction="down", confidence=0.6)], None),
    (held("AAPL"), 100, 100.1, [signal("MSFT", "down")], None),
    (held("AAPL", side="short"), 100, 100.1, [signal(direction="up")], "other way")])
def test_exits(config, position, bid, ask, signals, word):
    why = risk.exit_reason(position, quote(position.symbol, bid, ask), signals, config.limits, NOON)
    assert why is None if word is None else word in why


def test_broad_inverse(config):
    def pick(names, direction="down"):
        return [signal(name, direction) for name in names]
    limits = config.limits

    # Five different companies are needed, and one company does not count twice.
    assert risk.broad_inverse(pick(["V", "MA", "KO", "BA"]), limits) is None
    assert risk.broad_inverse(pick(["V"] * 9), limits) is None

    # The fund depends on what kind of companies they are.
    assert risk.broad_inverse(pick(["V", "MA", "KO", "BA", "CAT"]), limits) == "SH"
    assert risk.broad_inverse(pick(["AMD", "MU", "CRM", "BA", "CAT"]), limits) == "PSQ"
    assert risk.broad_inverse(pick(["CRSP", "BEAM", "NTLA", "BA", "CAT"]), limits) == "RWM"

    # Too much good news at the same time.
    mixed = pick(["V", "MA", "KO", "BA", "CAT"]) + pick(["XOM", "CVX", "GE"], "up")
    assert risk.broad_inverse(mixed, limits) is None


@pytest.mark.parametrize("equity,start,peak,expected", [
    (485.1, 500, 500, None), (485, 500, 500, "daily loss"),
    (450.1, 451, 500, None), (450, 451, 500, "drawdown")])
def test_halts(config, equity, start, peak, expected):
    assert risk.halt_reason(equity, start, peak, config.limits) == expected
