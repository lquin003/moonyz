import json
import time

import httpx
import pytest
from conftest import NOON
from mcp.shared.auth import OAuthToken

from moonyz.broker.base import BrokerError
from moonyz.broker.live import LiveBroker
from moonyz.ledger import Ledger
from moonyz.models import Account, Fill, Order, Quote
from moonyz.robinhood import LoginNeeded, Robinhood, RobinhoodWire, Store, refresh_if_needed

Q = Quote(symbol="AAPL", bid=99.9, ask=100.0, time=NOON)


class FakeWire:
    """A pretend Robinhood. `lose_reply` places the order, then drops the connection."""

    def __init__(self):
        self.held, self.placed, self.problem, self.lose_reply = {}, {}, None, False

    def quotes(self, symbols):
        return {"AAPL": Q}

    def positions(self):
        return dict(self.held)

    def account(self):
        return Account(equity=500, settled_cash=500)

    def review(self, order):
        return self.problem

    def place(self, order):
        self.placed[order.client_id] = order
        change = order.qty if order.side == "buy" else -order.qty
        self.held[order.symbol] = self.held.get(order.symbol, 0) + change
        if self.lose_reply:
            raise TimeoutError
        return "ref"

    def find(self, order, ref):
        if order.client_id not in self.placed:
            return "missing"
        return Fill(client_id=order.client_id, price=100, qty=order.qty, fee=0, time=NOON)


def order(side="buy", qty=0.5, key="1"):
    return Order(client_id=key, symbol="AAPL", side=side, qty=qty, tier="large", reason="r")


@pytest.fixture
def live(config, tmp_path):
    (tmp_path / "LIVE_UNLOCKED").touch()
    wire = FakeWire()
    return LiveBroker(Ledger(tmp_path / "t.db"), wire, config.limits, tmp_path), wire, tmp_path


def test_locked_without_the_file(live):
    broker, wire, folder = live
    (folder / "LIVE_UNLOCKED").unlink()
    with pytest.raises(BrokerError, match="locked"):
        broker.submit(order(), Q, NOON)
    with pytest.raises(BrokerError, match="locked"):
        Robinhood(folder).call("place_equity_order", {})
    assert not wire.placed


def test_stop_file_blocks_live_orders(live):
    broker, wire, folder = live
    (folder / "STOP").touch()
    with pytest.raises(BrokerError, match="stopped"):
        broker.submit(order(), Q, NOON)
    with pytest.raises(BrokerError, match="stopped"):
        Robinhood(folder).call("place_equity_order", {})
    assert not wire.placed


@pytest.mark.parametrize("bad", [order("short"), order("cover"), order("sell"), order(qty=0.6)])
def test_shorts_oversells_and_oversized_buys_never_reach_robinhood(live, bad):
    broker, wire, _ = live
    with pytest.raises(BrokerError):
        broker.submit(bad, Q, NOON)
    assert not wire.placed


def test_buy_then_sell(live):
    broker, wire, _ = live
    assert broker.submit(order(), Q, NOON) == "filled"
    assert broker.submit(order(), Q, NOON) == "duplicate"
    assert len(wire.placed) == 1 and broker.positions()[0].qty == 0.5
    assert broker.submit(order("sell", key="2"), Q, NOON) == "filled"
    assert broker.positions() == []


def test_failed_review_places_nothing(live):
    broker, wire, _ = live
    wire.problem = "not tradable"
    assert broker.submit(order(), Q, NOON) == "rejected" and not wire.placed


def test_unclear_result_is_looked_up_not_retried(live):
    broker, wire, _ = live
    wire.lose_reply = True
    with pytest.raises(BrokerError, match="unclear"):
        broker.submit(order(), Q, NOON)
    broker.reconcile(NOON)
    assert broker.positions()[0].qty == 0.5 and len(wire.placed) == 1


def test_crash_before_placing_is_cleared(live):
    broker, wire, _ = live
    broker.ledger.add_order(order(), "live", NOON)
    broker.reconcile(NOON)
    assert not broker.ledger.unsettled_orders("live") and not wire.placed


def test_position_mismatch_stops_trading(live):
    broker, wire, _ = live
    wire.held = {"TSLA": 1}
    with pytest.raises(BrokerError, match="do not match"):
        broker.positions()


def test_other_tools_and_unmapped_calls_are_refused(tmp_path):
    client = Robinhood(tmp_path)
    for tool in ("get_bank_accounts", "place_option_order", "place_crypto_order", "nonsense"):
        with pytest.raises(BrokerError, match="not allowed"):
            client.call(tool, {})
    with pytest.raises(BrokerError, match="not mapped"):
        RobinhoodWire(client).quotes(["AAPL"])


def signed_in(folder, expires_in):
    store = Store(folder)
    store.save(OAuthToken(access_token="old", refresh_token="r1", expires_in=expires_in))
    store.client.write_text(json.dumps({"client_id": "c"}))
    return store


def reply(status, body=None):
    return httpx.MockTransport(lambda request: httpx.Response(status, json=body or {}))


def test_token_refresh(tmp_path):
    with pytest.raises(LoginNeeded):
        refresh_if_needed(Store(tmp_path))
    refresh_if_needed(signed_in(tmp_path, 5000), reply(500))  # still valid: no request made
    store = signed_in(tmp_path, 60)
    refresh_if_needed(store, reply(200, {"access_token": "new", "token_type": "Bearer",
                                         "expires_in": 3600}))
    saved = json.loads(store.tokens.read_text())
    assert saved["token"]["access_token"] == "new" and saved["token"]["refresh_token"] == "r1"
    assert saved["expires_at"] > time.time() + 3000
    assert store.tokens.stat().st_mode & 0o777 == 0o600
    with pytest.raises(LoginNeeded):
        refresh_if_needed(signed_in(tmp_path, 60), reply(401))
    with pytest.raises(BrokerError):
        refresh_if_needed(signed_in(tmp_path, 60), reply(503))
