import json
import socket
import threading
import time

import httpx
import pytest
from conftest import NOON
from mcp.shared.auth import OAuthToken

from moonyz.broker.base import BrokerError
from moonyz.broker.live import LiveBroker
from moonyz.ledger import Ledger
from moonyz.models import Account, Fill, Order, Quote
from moonyz.robinhood import (
    BrowserSignIn,
    LoginNeeded,
    Robinhood,
    RobinhoodWire,
    Store,
    refresh_if_needed,
)

QUOTE = Quote(symbol="AAPL", bid=99.9, ask=100.0, time=NOON)


class FakeWire:
    """A pretend Robinhood. `lose_reply` places the order, then drops the connection."""

    def __init__(self):
        self.held, self.placed, self.problem, self.lose_reply = {}, {}, None, False

    def quotes(self, symbols):
        return {"AAPL": QUOTE}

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
        broker.submit(order(), QUOTE, NOON)
    with pytest.raises(BrokerError, match="locked"):
        Robinhood(folder).call("place_equity_order", {})
    assert not wire.placed


def test_stop_file_blocks_live_orders(live):
    broker, wire, folder = live
    (folder / "STOP").touch()
    with pytest.raises(BrokerError, match="stopped"):
        broker.submit(order(), QUOTE, NOON)
    with pytest.raises(BrokerError, match="stopped"):
        Robinhood(folder).call("place_equity_order", {})
    assert not wire.placed


@pytest.mark.parametrize("bad", [order("short"), order("cover"), order("sell"), order(qty=0.6)])
def test_shorts_oversells_and_oversized_buys_never_reach_robinhood(live, bad):
    broker, wire, _ = live
    with pytest.raises(BrokerError):
        broker.submit(bad, QUOTE, NOON)
    assert not wire.placed


def test_buy_then_sell(live):
    broker, wire, _ = live
    assert broker.submit(order(), QUOTE, NOON) == "filled"
    assert broker.submit(order(), QUOTE, NOON) == "duplicate"
    assert len(wire.placed) == 1 and broker.positions()[0].qty == 0.5
    assert broker.submit(order("sell", key="2"), QUOTE, NOON) == "filled"
    assert broker.positions() == []


def test_failed_review_places_nothing(live):
    broker, wire, _ = live
    wire.problem = "not tradable"
    assert broker.submit(order(), QUOTE, NOON) == "rejected" and not wire.placed


def test_unclear_result_is_looked_up_not_retried(live):
    broker, wire, _ = live
    wire.lose_reply = True
    with pytest.raises(BrokerError, match="unclear"):
        broker.submit(order(), QUOTE, NOON)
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


def test_other_tools_are_refused(tmp_path):
    client = Robinhood(tmp_path)
    for tool in ("get_bank_accounts", "place_option_order", "place_crypto_order", "nonsense"):
        with pytest.raises(BrokerError, match="not allowed"):
            client.call(tool, {})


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


def test_sign_in_survives_idle_connections_and_old_tabs():
    # Find a free port, and wait there for the browser.
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    sign_in, answers = BrowserSignIn(port), []
    sign_in.state = "new"
    waiting = threading.Thread(target=lambda: answers.append(sign_in.wait()), daemon=True)
    waiting.start()

    # Open a connection that never says anything, as browsers do.
    for _ in range(50):
        try:
            idle = socket.create_connection(("127.0.0.1", port))
            break
        except ConnectionRefusedError:
            time.sleep(0.05)

    # An answer from an older tab is refused, and the right one is accepted.
    with idle:
        base = f"http://127.0.0.1:{port}/callback"
        assert "older" in httpx.get(base, params={"code": "a", "state": "old"}, timeout=3).text
        assert not answers
        assert "received" in httpx.get(base, params={"code": "b", "state": "new"}, timeout=3).text
        waiting.join(3)
    assert answers == [("b", "new")]


class FakeServer:
    """Answers in the shapes Robinhood's published schemas describe."""

    def __init__(self):
        self.calls, self.orders, self.checks, self.approval = [], [], {}, False
        self.accounts = [
            {"account_number": "main", "agentic_allowed": False, "state": "active",
             "deactivated": False},
            {"account_number": "agent", "agentic_allowed": True, "state": "active",
             "deactivated": False, "unsettled_funds": "40.00"}]

    def call(self, tool, args):
        self.calls.append((tool, args))
        return {"data": getattr(self, tool)(**args), "guide": ""}

    def get_accounts(self):
        return {"accounts": self.accounts}

    def get_portfolio(self, account_number):
        assert account_number == "agent"
        return {"total_value": "480.5", "cash": "300", "buying_power": {
            "buying_power": "900", "unleveraged_buying_power": "290"}}

    def get_equity_positions(self, account_number, cursor=None):
        entry = {"symbol": "KO" if cursor else "AAPL", "quantity": "0.5000"}
        return {"positions": [entry], "next": "" if cursor else "more"}

    def get_equity_quotes(self, symbols):
        assert len(symbols) <= 20
        return {"results": [{"symbol": symbol, "quote": self._quote(symbol)} for symbol in symbols]}

    def _quote(self, symbol):
        """NONE has no buyers or sellers, and DEAD is not trading."""
        return {"symbol": symbol, "bid_price": "99.9",
                "ask_price": None if symbol == "NONE" else "100.1",
                "venue_bid_time": "2026-12-22T17:00:00Z",
                "venue_ask_time": "2026-12-22T16:59:00Z",
                "state": "inactive" if symbol == "DEAD" else "active", "has_traded": True}

    def review_equity_order(self, **args):
        return {"order_checks": self.checks, "customer_approval_required": self.approval}

    def place_equity_order(self, **args):
        self.orders.append({"ref_id": args["ref_id"], "state": "filled",
                            "cumulative_quantity": args["quantity"], "average_price": "100.05",
                            "fees": "0.01", "last_transaction_at": "2026-12-22T17:00:01Z"})
        return {}

    def get_equity_orders(self, account_number, symbol):
        assert account_number == "agent"
        return {"orders": self.orders, "next": ""}


def test_wire_reads_quotes_and_account():
    wire = RobinhoodWire(FakeServer())
    quotes = wire.quotes(["AAPL", "NONE", "DEAD"] + [f"X{number}" for number in range(20)])
    assert quotes["AAPL"].bid == 99.9 and quotes["AAPL"].time.minute == 59
    assert "NONE" not in quotes and quotes["DEAD"].halted and len(quotes) == 22
    assert wire.positions() == {"AAPL": 0.5, "KO": 0.5}
    account = wire.account()
    assert account.equity == 480.5 and account.settled_cash == 250  # no margin, no unsettled money


def test_wire_places_in_the_agent_account_only(config, tmp_path):
    (tmp_path / "LIVE_UNLOCKED").touch()
    server = FakeServer()
    broker = LiveBroker(Ledger(tmp_path / "t.db"), RobinhoodWire(server), config.limits, tmp_path)
    assert broker.submit(order(key="abc"), QUOTE, NOON) == "filled"
    [sent] = [args for tool, args in server.calls if tool == "place_equity_order"]
    assert sent == {"account_number": "agent", "symbol": "AAPL", "side": "buy", "type": "market",
                    "quantity": "0.500000", "time_in_force": "gfd",
                    "market_hours": "regular_hours", "ref_id": "abc"}
    assert broker.ledger.positions("live")[0].entry_price == 100.05


@pytest.mark.parametrize("checks,approval", [({"alert_type": "HALTED"}, False), ({}, True)])
def test_review_warnings_block_the_order(config, tmp_path, checks, approval):
    (tmp_path / "LIVE_UNLOCKED").touch()
    server = FakeServer()
    server.checks, server.approval = checks, approval
    broker = LiveBroker(Ledger(tmp_path / "t.db"), RobinhoodWire(server), config.limits, tmp_path)
    assert broker.submit(order(), QUOTE, NOON) == "rejected" and not server.orders


def test_order_states():
    server = FakeServer()
    wire = RobinhoodWire(server)
    assert wire.find(order(), None) == "missing"
    entry = {"ref_id": "1", "state": "queued", "cumulative_quantity": "0", "average_price": None,
           "fees": "0", "last_transaction_at": None}
    server.orders = [entry]
    assert wire.find(order(), None) == "open"
    entry["state"] = "rejected"
    assert wire.find(order(), None) == "cancelled"


def test_no_agent_account_means_no_trading():
    server = FakeServer()
    server.accounts = server.accounts[:1]
    with pytest.raises(BrokerError, match="exactly one"):
        RobinhoodWire(server).positions()
