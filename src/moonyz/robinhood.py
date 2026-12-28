"""Sign-in to Robinhood's MCP server, and the only tools this program may call on it."""
import asyncio
import json
import logging
import os
import subprocess
import time
import webbrowser
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider, OAuthTokenError, TokenStorage
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken

from .broker.base import BrokerError
from .models import Account, Fill, Order, Quote

SERVER = "https://agent.robinhood.com/mcp/trading"
TOKEN_URL = "https://api.robinhood.com/oauth2/token/"  # from the server's published metadata
CALLBACK = "http://localhost:8765/callback"

# Everything this program may ask Robinhood for. Other tools are refused in `Robinhood.call`.
READ_TOOLS = frozenset({
    "get_accounts", "get_portfolio", "get_equity_positions", "get_equity_quotes",
    "get_equity_orders", "review_equity_order"})
ORDER_TOOLS = frozenset({"place_equity_order", "cancel_equity_order"})


# The library logs sign-in failures with a full traceback; this module reports them in one line.
logging.getLogger("mcp.client.auth").setLevel(logging.CRITICAL)


class LoginNeeded(BrokerError):
    pass


class Store(TokenStorage):
    """Tokens in a file only this user can read, with the time they expire."""

    def __init__(self, folder: Path):
        self.tokens, self.client = folder / "tokens.json", folder / "client.json"

    @staticmethod
    def _write(path: Path, content: dict) -> None:
        """Written to a new file first, so a crash cannot leave a half-written one."""
        temporary = path.with_suffix(".new")
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(handle, "w") as file:
            json.dump(content, file)
        temporary.replace(path)

    def save(self, tokens: OAuthToken) -> None:
        self._write(self.tokens, {"token": tokens.model_dump(mode="json"),
                                  "expires_at": time.time() + (tokens.expires_in or 0)})

    async def get_tokens(self) -> OAuthToken | None:
        if not self.tokens.exists():
            return None
        return OAuthToken.model_validate(json.loads(self.tokens.read_text())["token"])

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.save(tokens)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        if not self.client.exists():
            return None
        return OAuthClientInformationFull.model_validate_json(self.client.read_text())

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._write(self.client, client_info.model_dump(mode="json"))


def refresh_if_needed(store: Store, transport: httpx.BaseTransport | None = None) -> None:
    """The MCP library forgets expiry between runs and would ask for a browser, so refresh here."""
    if not store.tokens.exists() or not store.client.exists():
        raise LoginNeeded("not signed in to Robinhood: run `moonyz login`")
    # Nothing to do while the sign-in is good for another ten minutes.
    saved = json.loads(store.tokens.read_text())
    if saved["expires_at"] - time.time() > 600:
        return
    old = OAuthToken.model_validate(saved["token"])
    if not old.refresh_token:
        raise LoginNeeded("Robinhood sign-in expired: run `moonyz login`")

    # Ask for a new one. A refusal needs the user; any other failure may pass by itself.
    with httpx.Client(transport=transport, timeout=30) as client:
        response = client.post(TOKEN_URL, data={
            "grant_type": "refresh_token", "refresh_token": old.refresh_token,
            "client_id": json.loads(store.client.read_text())["client_id"], "resource": SERVER})
    if response.status_code in (400, 401, 403):
        raise LoginNeeded("Robinhood refused to renew the sign-in: run `moonyz login`")
    if response.status_code != 200:
        raise BrokerError(f"Robinhood sign-in renewal failed ({response.status_code})")

    # Robinhood may leave out the refresh token when it has not changed.
    new = OAuthToken.model_validate(response.json())
    store.save(new.model_copy(update={"refresh_token": new.refresh_token or old.refresh_token}))


async def _no_browser(url: str) -> None:
    raise LoginNeeded("Robinhood wants a new sign-in: run `moonyz login`")


class BrowserSignIn:
    """Opens Robinhood's approval page and waits for the browser to bring back the code."""

    def __init__(self, port: int = 8765):
        self.port, self.state = port, None

    async def open(self, url: str) -> None:
        # The state ties the browser's answer to this sign-in and not to an older one.
        self.state = parse_qs(urlparse(url).query)["state"][0]
        print("\nOpen this address in your browser to sign in to Robinhood:"
              f"\n\n{url}\n", flush=True)
        windows = Path("/mnt/c/Windows/System32/rundll32.exe")
        if windows.exists():  # under WSL, Linux has no browser to open
            command = [windows, "url.dll,FileProtocolHandler", url]
            await asyncio.to_thread(subprocess.run, command, check=False)
        else:
            webbrowser.open(url)

    async def callback(self) -> tuple[str, str | None]:
        return await asyncio.to_thread(self.wait)

    def wait(self) -> tuple[str, str | None]:
        """Run a small local web page until the browser arrives with an answer."""
        answer: dict[str, list[str]] = {}
        expected = self.state

        class Handler(BaseHTTPRequestHandler):
            timeout = 30

            def do_GET(self):
                # Accept only the answer to the newest sign-in.
                query = parse_qs(urlparse(self.path).query)
                text = b"moonyz: this tab is from an older sign-in. Use the newest one."
                if query.get("state") == [expected] and ("code" in query or "error" in query):
                    answer.update(query)
                    text = b"moonyz: approval received. You can close this tab."
                self.send_response(200)
                self.end_headers()
                self.wfile.write(text)

            def log_message(self, *args):
                pass  # the request line holds the sign-in code

        # Threads, because browsers also open idle connections that would block a single one.
        with ThreadingHTTPServer(("127.0.0.1", self.port), Handler) as server:
            server.timeout = 0.5
            while not answer:
                server.handle_request()
            time.sleep(0.5)  # let the browser receive its page
        if "code" not in answer:
            raise LoginNeeded("the Robinhood sign-in was declined")
        return answer["code"][0], expected


class Robinhood:
    """A connection to Robinhood that can call only the tools listed above."""

    def __init__(self, folder: Path):
        self.folder, self.store = folder, Store(folder)

    async def _session(self, action, interactive: bool = False):
        """Connect, run `action` and disconnect. Only `interactive` may open a browser."""
        # How to sign in. Saved tokens are used first.
        browser = BrowserSignIn()
        auth = OAuthClientProvider(
            server_url=SERVER, storage=self.store,
            client_metadata=OAuthClientMetadata(
                client_name="moonyz", redirect_uris=[CALLBACK], scope="internal",
                grant_types=["authorization_code", "refresh_token"], response_types=["code"],
                token_endpoint_auth_method="none"),
            redirect_handler=browser.open if interactive else _no_browser,
            callback_handler=browser.callback)

        # The connection itself.
        async with httpx.AsyncClient(auth=auth, timeout=60, follow_redirects=True) as http, \
                streamable_http_client(SERVER, http_client=http) as (read, write, _), \
                ClientSession(read, write) as session:
            await session.initialize()
            return await action(session)

    def _run(self, action, interactive: bool = False):
        if not interactive:
            refresh_if_needed(self.store)
        try:
            return asyncio.run(self._session(action, interactive))
        except BaseExceptionGroup as group:
            # The library wraps errors in groups. Unwrap them to find the first real one.
            error: BaseException = group
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]

            # Our own errors already say what is wrong. Everything else gets one line.
            if isinstance(error, BrokerError):
                raise error from None
            if interactive and isinstance(error, OAuthTokenError):
                raise LoginNeeded("Robinhood rejected the sign-in code. Run `moonyz login` again"
                                  " and approve it in the newest tab only.") from None
            raise BrokerError(f"Robinhood connection failed: {type(error).__name__}") from group

    def tools(self, interactive: bool = False) -> list[dict]:
        """Names and schemas only. Holds no account data."""
        async def action(session):
            listed = await session.list_tools()
            return [tool.model_dump(mode="json", exclude_none=True) for tool in listed.tools]
        return self._run(action, interactive)

    def call(self, tool: str, arguments: dict) -> dict:
        # The last gate before Robinhood: orders need the user's files, and nothing else is allowed.
        if tool in ORDER_TOOLS:
            if not (self.folder / "LIVE_UNLOCKED").exists():
                raise BrokerError("live trading is locked")
            if (self.folder / "STOP").exists():
                raise BrokerError("trading is stopped")
        elif tool not in READ_TOOLS:
            raise BrokerError(f"tool not allowed: {tool}")

        async def action(session):
            result = await session.call_tool(tool, arguments)
            if result.isError:
                raise BrokerError(f"Robinhood returned an error from {tool}")
            if result.structuredContent is not None:
                return result.structuredContent
            # Older servers send the same content as text.
            texts = [part.text for part in result.content if part.type == "text"]
            return json.loads("".join(texts))
        return self._run(action)


def _when(value: str) -> datetime:
    """A time from Robinhood, taken as UTC if it does not say."""
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _quote(entry: dict) -> Quote | None:
    """One quote, or None if either side of it is missing."""
    if not (entry["bid_price"] and entry["ask_price"] and entry["venue_bid_time"]
            and entry["venue_ask_time"]):
        return None
    # As old as its older side, and halted unless Robinhood says it is trading.
    return Quote(
        symbol=entry["symbol"], bid=float(entry["bid_price"]), ask=float(entry["ask_price"]),
        time=min(_when(entry["venue_bid_time"]), _when(entry["venue_ask_time"])),
        halted=entry["state"] != "active" or not entry["has_traded"])


class RobinhoodWire:
    """Translates between moonyz and Robinhood's tool arguments.

    A missing or surprising field raises, which stops trading for that run.
    """

    def __init__(self, client: Robinhood):
        self.client = client
        self._account: str | None = None

    def _data(self, tool: str, **arguments) -> dict:
        return self.client.call(tool, arguments)["data"]

    def _pages(self, tool: str, key: str, **arguments) -> list[dict]:
        """Every entry of a list that Robinhood sends in pages."""
        entries, cursor = [], None
        for _ in range(20):
            page = self._data(tool, **arguments, **({"cursor": cursor} if cursor else {}))
            entries += page.get(key) or []
            cursor = page.get("next")
            if not cursor:
                return entries
        raise BrokerError(f"{tool} returned too many pages")

    @property
    def account_number(self) -> str:
        """The one account this agent may trade in. Every other account is ignored."""
        if self._account is None:
            accounts = self._data("get_accounts").get("accounts") or []
            ours = [account for account in accounts if account["agentic_allowed"] is True]
            if len(ours) != 1 or ours[0]["state"] != "active" or ours[0]["deactivated"]:
                raise BrokerError("there is not exactly one active Robinhood agent account")
            self._account = ours[0]["account_number"]
        return self._account

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        # Robinhood accepts at most 20 symbols at a time.
        groups = [symbols[start:start + 20] for start in range(0, len(symbols), 20)]
        pages = [self._data("get_equity_quotes", symbols=group).get("results") or []
                 for group in groups]
        quotes = [_quote(entry["quote"]) for entry in chain.from_iterable(pages)]
        return {quote.symbol: quote for quote in quotes if quote}

    def positions(self) -> dict[str, float]:
        held = self._pages("get_equity_positions", "positions",
                           account_number=self.account_number)
        return {position["symbol"]: float(position["quantity"]) for position in held}

    def account(self) -> Account:
        """What the account is worth, and the cash that is settled and not borrowed."""
        number = self.account_number
        portfolio = self._data("get_portfolio", account_number=number)
        spendable = min(float(portfolio["cash"]),
                        float(portfolio["buying_power"]["unleveraged_buying_power"]))

        # Money from recent sales is not settled yet, so it cannot be spent.
        details = next(account for account in self._data("get_accounts")["accounts"]
                       if account["account_number"] == number)
        unsettled = float(details.get("unsettled_funds") or 0)
        return Account(equity=float(portfolio["total_value"]),
                       settled_cash=max(spendable - unsettled, 0.0))

    def _order(self, order: Order) -> dict:
        # Fractional shares are allowed only on market orders during regular hours.
        return {"account_number": self.account_number, "symbol": order.symbol,
                "side": order.side, "type": "market", "quantity": f"{order.qty:.6f}",
                "time_in_force": "gfd", "market_hours": "regular_hours"}

    def review(self, order: Order) -> str | None:
        """Have Robinhood check an order without placing it. Returns a problem, or None."""
        verdict = self._data("review_equity_order", **self._order(order))
        if checks := verdict["order_checks"]:
            return str(checks.get("alert_type", "unnamed alert"))
        if verdict.get("customer_approval_required"):
            return "Robinhood wants this order approved in its app"
        return None

    def place(self, order: Order) -> str | None:
        # Robinhood refuses a second order with the same ref_id, a backstop against duplicates.
        self.client.call("place_equity_order", {**self._order(order), "ref_id": order.client_id})
        return None  # find() looks the order up by ref_id, whatever the reply looked like

    def find(self, order: Order, ref: str | None) -> Fill | str:
        """What became of an order: a Fill, or "open", "cancelled" or "missing"."""
        orders = self._pages("get_equity_orders", "orders", account_number=self.account_number,
                             symbol=order.symbol)
        ours = next((entry for entry in orders if entry.get("ref_id") == order.client_id), None)
        if ours is None:
            return "missing"

        # Only these states are final. Part of a cancelled order may still have been filled.
        filled_qty = float(ours["cumulative_quantity"] or 0)
        if ours["state"] not in ("filled", "partially_filled_rest_cancelled", "cancelled",
                                 "rejected", "failed", "voided"):
            return "open"
        if filled_qty <= 0:
            return "cancelled"
        return Fill(client_id=order.client_id, price=float(ours["average_price"]), qty=filled_qty,
                    fee=float(ours["fees"] or 0), time=_when(ours["last_transaction_at"]))
