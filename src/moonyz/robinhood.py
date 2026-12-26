"""Sign-in to Robinhood's MCP server, and the only tools this program may call on it."""
import asyncio
import json
import os
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken

from .broker.base import BrokerError

SERVER = "https://agent.robinhood.com/mcp/trading"
TOKEN_URL = "https://api.robinhood.com/oauth2/token/"  # from the server's published metadata
CALLBACK = "http://localhost:8765/callback"

READ_TOOLS = frozenset({
    "get_accounts", "get_portfolio", "get_equity_positions", "get_equity_quotes",
    "get_equity_orders", "get_equity_tradability", "review_equity_order"})
ORDER_TOOLS = frozenset({"place_equity_order", "cancel_equity_order"})


class LoginNeeded(BrokerError):
    pass


class Store(TokenStorage):
    """Tokens in a file only this user can read, with the time they expire."""

    def __init__(self, folder: Path):
        self.tokens, self.client = folder / "tokens.json", folder / "client.json"

    @staticmethod
    def _write(path: Path, data: dict) -> None:
        temporary = path.with_suffix(".new")
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(handle, "w") as out:
            json.dump(data, out)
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
    saved = json.loads(store.tokens.read_text())
    if saved["expires_at"] - time.time() > 600:
        return
    old = OAuthToken.model_validate(saved["token"])
    if not old.refresh_token:
        raise LoginNeeded("Robinhood sign-in expired: run `moonyz login`")
    with httpx.Client(transport=transport, timeout=30) as client:
        response = client.post(TOKEN_URL, data={
            "grant_type": "refresh_token", "refresh_token": old.refresh_token,
            "client_id": json.loads(store.client.read_text())["client_id"], "resource": SERVER})
    if response.status_code in (400, 401, 403):
        raise LoginNeeded("Robinhood refused to renew the sign-in: run `moonyz login`")
    if response.status_code != 200:
        raise BrokerError(f"Robinhood sign-in renewal failed ({response.status_code})")
    new = OAuthToken.model_validate(response.json())
    store.save(new.model_copy(update={"refresh_token": new.refresh_token or old.refresh_token}))


async def _no_browser(url: str) -> None:
    raise LoginNeeded("Robinhood wants a new sign-in: run `moonyz login`")


async def _open_browser(url: str) -> None:
    print(f"\nOpen this address in your browser to sign in to Robinhood:\n\n{url}\n", flush=True)
    webbrowser.open(url)


def _wait_for_callback() -> tuple[str, str | None]:
    got: dict[str, list[str]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            query = parse_qs(urlparse(self.path).query)
            if self.path.startswith("/callback") and ("code" in query or "error" in query):
                got.update(query)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"moonyz: you can close this tab.")

        def log_message(self, *args):
            pass  # the request line holds the sign-in code

    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        while not got:
            server.handle_request()
    if "code" not in got:
        raise LoginNeeded("the Robinhood sign-in was declined")
    return got["code"][0], got.get("state", [None])[0]


async def _callback() -> tuple[str, str | None]:
    return await asyncio.to_thread(_wait_for_callback)


class Robinhood:
    def __init__(self, folder: Path):
        self.folder, self.store = folder, Store(folder)

    async def _session(self, action, interactive: bool = False):
        auth = OAuthClientProvider(
            server_url=SERVER, storage=self.store,
            client_metadata=OAuthClientMetadata(
                client_name="moonyz", redirect_uris=[CALLBACK], scope="internal",
                grant_types=["authorization_code", "refresh_token"], response_types=["code"],
                token_endpoint_auth_method="none"),
            redirect_handler=_open_browser if interactive else _no_browser,
            callback_handler=_callback)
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
            error: BaseException = group
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            if isinstance(error, BrokerError):
                raise error from None
            raise BrokerError(f"Robinhood connection failed: {type(error).__name__}") from group

    def tools(self, interactive: bool = False) -> list[dict]:
        """Names and schemas only. Holds no account data."""
        async def action(session):
            listed = await session.list_tools()
            return [t.model_dump(mode="json", exclude_none=True) for t in listed.tools]
        return self._run(action, interactive)

    def call(self, tool: str, arguments: dict) -> dict:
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
            return json.loads("".join(c.text for c in result.content if c.type == "text"))
        return self._run(action)


class RobinhoodWire:
    """Translates between moonyz and Robinhood's tool arguments.

    Robinhood does not publish the argument schemas; they are visible only after sign-in. Until they
    are recorded and mapped here, every method refuses, so nothing is ever sent on a guess.
    """

    def __init__(self, client: Robinhood):
        self.client = client

    def _unmapped(self, *args):
        raise BrokerError("Robinhood tools are not mapped yet: sign in with `moonyz login` first")

    quotes = positions = account = review = place = find = _unmapped
