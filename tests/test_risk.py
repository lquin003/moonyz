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


def entry(config, symbol="AAPL", side="buy", q=None, b=None):
    return risk.check_entry(symbol, side, q or quote(symbol), b or book(), config.limits, NOON)


@pytest.mark.parametrize("symbol,usd", [("AAPL", 50), ("XBI", 50), ("CRSP", 25), ("SH", 25)])
def test_sizes(config, symbol, usd):
    assert entry(config, symbol).usd == usd


@pytest.mark.parametrize("changes,word", [
    ({"symbol": "GME"}, "allowed list"),
    ({"b": book(halt="drawdown")}, "halted"),
    ({"q": quote(halted=True)}, "halted"),
    ({"q": quote(age=121)}, "old"),
    ({"q": quote(bid=99.7, ask=100.3)}, "spread"),
    ({"q": quote(bid=2.99, ask=2.995)}, "price"),
    ({"q": quote(bid=0, ask=1)}, "invalid"),
    ({"q": quote(bid=101, ask=100)}, "invalid"),
    ({"b": book(positions=[held("AAPL")])}, "already"),
    ({"b": book(positions=[held(s) for s in ("MSFT", "V", "MA", "KO", "PEP", "BA")])}, "limit"),
    ({"symbol": "CRSP", "b": book(positions=[held("BEAM", "small"), held("NTLA", "small")])},
     "small"),
    ({"symbol": "SH", "b": book(positions=[held("PSQ", "inverse")])}, "inverse"),
    ({"b": book(bought=100)}, "used up"),
    ({"b": book(cash=0)}, "used up"),
    ({"side": "short", "b": book("live")}, "not allowed"),
    ({"symbol": "XBI", "side": "short"}, "company"),
    ({"side": "short", "b": book(positions=[held(s, side="short") for s in ("V", "MA", "KO")])},
     "short limit")])
def test_refusals(config, changes, word):
    decision = entry(config, **changes)
    assert not decision.approved and word in decision.reason


def test_just_inside_each_limit(config):
    assert entry(config, q=quote(age=120)).approved
    assert entry(config, q=quote(bid=99.76, ask=100.25)).approved
    assert entry(config, q=quote(bid=3.0, ask=3.01)).approved
    assert entry(config, b=book(positions=[held(s) for s in ("MSFT", "V", "MA", "KO", "BA")])).approved
    assert entry(config, "CRSP", q=quote("CRSP", 99.3, 100.7), b=book(
        positions=[held("BEAM", "small")])).approved


def test_buy_shrinks_to_what_is_left(config):
    assert entry(config, b=book(bought=70)).usd == 30
    assert entry(config, b=book(cash=20)).usd == 20


def test_paper_shorts_do_not_use_up_long_slots(config):
    shorts = [held(s, side="short") for s in ("V", "MA", "KO")]
    longs = [held(s) for s in ("MSFT", "BA", "CAT", "GE", "HON")]
    assert entry(config, b=book(positions=shorts + longs)).approved


@pytest.mark.parametrize("s,approved", [
    (signal(confidence=0.65), True), (signal(confidence=0.64), False),
    (signal(direction="neutral"), False), (signal(hours=30), False)])
def test_signal_gate(config, s, approved):
    assert risk.check_signal(s, quote(), book(), config.limits, NOON).approved is approved


@pytest.mark.parametrize("p,bid,ask,signals,word", [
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
def test_exits(config, p, bid, ask, signals, word):
    why = risk.exit_reason(p, quote(p.symbol, bid, ask), signals, config.limits, NOON)
    assert why is None if word is None else word in why


def test_broad_inverse(config):
    def pick(names, direction="down"):
        return [signal(n, direction) for n in names]
    limits = config.limits
    assert risk.broad_inverse(pick(["V", "MA", "KO", "BA"]), limits) is None
    assert risk.broad_inverse(pick(["V"] * 9), limits) is None
    assert risk.broad_inverse(pick(["V", "MA", "KO", "BA", "CAT"]), limits) == "SH"
    assert risk.broad_inverse(pick(["AMD", "MU", "CRM", "BA", "CAT"]), limits) == "PSQ"
    assert risk.broad_inverse(pick(["CRSP", "BEAM", "NTLA", "BA", "CAT"]), limits) == "RWM"
    mixed = pick(["V", "MA", "KO", "BA", "CAT"]) + pick(["XOM", "CVX", "GE"], "up")
    assert risk.broad_inverse(mixed, limits) is None


@pytest.mark.parametrize("equity,start,peak,expected", [
    (485.1, 500, 500, None), (485, 500, 500, "daily loss"),
    (450.1, 451, 500, None), (450, 451, 500, "drawdown")])
def test_halts(config, equity, start, peak, expected):
    assert risk.halt_reason(equity, start, peak, config.limits) == expected
