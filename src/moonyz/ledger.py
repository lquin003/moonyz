"""SQLite record of everything the agent saw, decided and did."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .models import Article, Fill, Order, Position, Signal

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles(
  id TEXT PRIMARY KEY, source TEXT, url TEXT, title TEXT, body TEXT, published TEXT,
  symbols TEXT, status TEXT, attempts INTEGER DEFAULT 0, seen TEXT);
CREATE TABLE IF NOT EXISTS signals(
  id TEXT PRIMARY KEY, article_id TEXT REFERENCES articles(id), symbol TEXT, direction TEXT,
  confidence REAL, horizon_days INTEGER, quote TEXT, reason TEXT, published TEXT,
  created TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY, time TEXT, mode TEXT, signal_id TEXT, symbol TEXT, action TEXT,
  approved INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS orders(
  client_id TEXT PRIMARY KEY, mode TEXT, symbol TEXT, side TEXT, qty REAL, tier TEXT,
  reason TEXT, signal_id TEXT, status TEXT, broker_ref TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS fills(
  client_id TEXT PRIMARY KEY REFERENCES orders(client_id), price REAL, qty REAL, fee REAL,
  time TEXT);
CREATE TABLE IF NOT EXISTS positions(
  id INTEGER PRIMARY KEY, mode TEXT, symbol TEXT, side TEXT, tier TEXT, qty REAL,
  entry_price REAL, opened TEXT, closed TEXT, exit_price REAL, fee REAL DEFAULT 0);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_position
  ON positions(mode, symbol, side) WHERE closed IS NULL;
CREATE TABLE IF NOT EXISTS equity(time TEXT, mode TEXT, value REAL);
CREATE TABLE IF NOT EXISTS usage(
  time TEXT, model TEXT, ok INTEGER, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL);
CREATE TABLE IF NOT EXISTS events(time TEXT, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
"""


def model_from(model: type, record: sqlite3.Row):
    """A Signal or Position from the columns that carry the same names."""
    return model(**{field: record[field] for field in model.model_fields})


ARTICLE_COLUMNS = ("id", "source", "url", "title", "body", "published")


def article_from(record: sqlite3.Row) -> Article:
    """An article as it was saved. Its tickers are stored as JSON."""
    saved = {column: record[column] for column in ARTICLE_COLUMNS}
    return Article(**saved, symbols=json.loads(record["symbols"]))


class Ledger:
    """The agent's memory. Every table is in SCHEMA."""

    def __init__(self, path: Path | str):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    @contextmanager
    def atomic(self):
        """Everything inside is saved together, or not at all if anything fails."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def rows(self, sql: str, *args) -> list[sqlite3.Row]:
        return self.db.execute(sql, args).fetchall()

    # Settings and events

    def get(self, key: str) -> str | None:
        settings = self.rows("SELECT value FROM kv WHERE key=?", key)
        return settings[0]["value"] if settings else None

    def set(self, key: str, value: str | None) -> None:
        if value is None:
            self.db.execute("DELETE FROM kv WHERE key=?", (key,))
        else:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (key, value))

    def event(self, now: datetime, kind: str, detail: str) -> None:
        self.db.execute("INSERT INTO events VALUES(?,?,?)", (now.isoformat(), kind, detail))

    # News

    def known(self, article_id: str) -> bool:
        return bool(self.rows("SELECT 1 FROM articles WHERE id=?", article_id))

    def add_article(self, article: Article, status: str, now: datetime) -> bool:
        """Save an article once. False means it was already there."""
        # Tickers go in as JSON and times as text, because SQLite has no types for them.
        inserted = self.db.execute(
            "INSERT OR IGNORE INTO articles(id,source,url,title,body,published,symbols,status,seen)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (
                article.id,
                article.source,
                article.url,
                article.title,
                article.body,
                article.published.isoformat(),
                json.dumps(article.symbols),
                status,
                now.isoformat(),
            ),
        )
        return inserted.rowcount == 1

    def matched(self) -> list[Article]:
        """Articles waiting for Claude, newest first."""
        waiting = self.rows(
            "SELECT * FROM articles WHERE status='matched' ORDER BY published DESC"
        )
        return [article_from(record) for record in waiting]

    def article_status(self, article_id: str, status: str) -> None:
        self.db.execute("UPDATE articles SET status=? WHERE id=?", (status, article_id))

    def article_failed(self, article_id: str, max_attempts: int = 3) -> None:
        self.db.execute(
            "UPDATE articles SET attempts=attempts+1, status="
            "CASE WHEN attempts+1>=? THEN 'failed' ELSE status END WHERE id=?",
            (max_attempts, article_id),
        )

    # Signals and decisions

    def add_signal(self, signal: Signal, now: datetime) -> None:
        # Every signal starts as pending, until a trade is decided on.
        self.db.execute(
            "INSERT OR IGNORE INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,'pending')",
            (
                signal.id,
                signal.article_id,
                signal.symbol,
                signal.direction,
                signal.confidence,
                signal.horizon_days,
                signal.quote,
                signal.reason,
                signal.published.isoformat(),
                now.isoformat(),
            ),
        )

    def signals(self, status: str | None = None, since: datetime | None = None) -> list[Signal]:
        """Saved signals, surest first, optionally with one status or from a certain time on."""
        # A filter that is not given is NULL, which lets everything through.
        matching = self.rows(
            "SELECT * FROM signals WHERE (? IS NULL OR status=?) AND (? IS NULL OR created>=?)"
            " ORDER BY confidence DESC, id",
            status,
            status,
            since and since.isoformat(),
            since and since.isoformat(),
        )
        return [model_from(Signal, record) for record in matching]

    def signal_status(self, signal_id: str, status: str) -> None:
        self.db.execute("UPDATE signals SET status=? WHERE id=?", (status, signal_id))

    def decide(
        self,
        now: datetime,
        mode: str,
        symbol: str,
        action: str,
        approved: bool,
        reason: str,
        signal_id: str | None = None,
    ) -> None:
        # Refusals are recorded too, with the reason.
        self.db.execute(
            "INSERT INTO decisions(time,mode,signal_id,symbol,action,approved,reason)"
            " VALUES(?,?,?,?,?,?,?)",
            (now.isoformat(), mode, signal_id, symbol, action, int(approved), reason),
        )

    # Orders

    def add_order(self, order: Order, mode: str, now: datetime) -> bool:
        """Record intent before acting. False means this exact order was already handled."""
        # The ID comes from the signal, so a repeat finds the row already there.
        inserted = self.db.execute(
            "INSERT OR IGNORE INTO orders VALUES(?,?,?,?,?,?,?,?,'submitting',NULL,?)",
            (
                order.client_id,
                mode,
                order.symbol,
                order.side,
                order.qty,
                order.tier,
                order.reason,
                order.signal_id,
                now.isoformat(),
            ),
        )
        return inserted.rowcount == 1

    def order_status(self, client_id: str, status: str, ref: str | None = None) -> None:
        self.db.execute(
            "UPDATE orders SET status=?, broker_ref=COALESCE(?,broker_ref) WHERE client_id=?",
            (status, ref, client_id),
        )

    def unsettled_orders(self, mode: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM orders WHERE mode=? AND status IN ('submitting','unknown','open')", mode
        )

    def add_fill(self, fill: Fill) -> None:
        """Record a fill and update the position it opens or closes. Call inside atomic()."""
        # What was filled, and at what price.
        order = self.rows("SELECT * FROM orders WHERE client_id=?", fill.client_id)[0]
        self.db.execute(
            "INSERT INTO fills VALUES(?,?,?,?,?)",
            (fill.client_id, fill.price, fill.qty, fill.fee, fill.time.isoformat()),
        )

        # Buying and shorting open a position. Selling and covering close one.
        if order["side"] in ("buy", "short"):
            self._open_position(order, fill)
        else:
            self._close_position(order, fill)
        self.order_status(fill.client_id, "filled")

    def _open_position(self, order: sqlite3.Row, fill: Fill) -> None:
        # A short is a bet on a fall, so it is kept apart from shares that are owned.
        self.db.execute(
            "INSERT INTO positions(mode,symbol,side,tier,qty,entry_price,opened,fee)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (
                order["mode"],
                order["symbol"],
                "long" if order["side"] == "buy" else "short",
                order["tier"],
                fill.qty,
                fill.price,
                fill.time.isoformat(),
                fill.fee,
            ),
        )

    def _close_position(self, order: sqlite3.Row, fill: Fill) -> None:
        """Only an open position of exactly this size can be closed. Anything else is an error."""
        # The small allowance is for rounding in the number of shares.
        updated = self.db.execute(
            "UPDATE positions SET closed=?, exit_price=?, fee=fee+? WHERE mode=? AND symbol=?"
            " AND side=? AND closed IS NULL AND ABS(qty-?)<1e-6",
            (
                fill.time.isoformat(),
                fill.price,
                fill.fee,
                order["mode"],
                order["symbol"],
                "long" if order["side"] == "sell" else "short",
                fill.qty,
            ),
        )
        if updated.rowcount != 1:
            raise ValueError(
                f"{order['side']} {fill.qty} {order['symbol']} matches no open position"
            )

    def positions(self, mode: str) -> list[Position]:
        still_open = self.rows(
            "SELECT * FROM positions WHERE mode=? AND closed IS NULL ORDER BY id", mode
        )
        return [model_from(Position, record) for record in still_open]

    def fills(self, mode: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT o.symbol,o.side,f.* FROM fills f JOIN orders o"
            " USING(client_id) WHERE o.mode=? ORDER BY f.time",
            mode,
        )

    # Account value and Claude usage

    def add_equity(self, now: datetime, mode: str, value: float) -> None:
        self.db.execute("INSERT INTO equity VALUES(?,?,?)", (now.isoformat(), mode, value))

    def add_usage(
        self,
        now: datetime,
        model: str,
        answered: bool,
        tokens_in: int,
        tokens_out: int,
        cost: float,
    ) -> None:
        self.db.execute(
            "INSERT INTO usage VALUES(?,?,?,?,?,?)",
            (now.isoformat(), model, int(answered), tokens_in, tokens_out, cost),
        )
