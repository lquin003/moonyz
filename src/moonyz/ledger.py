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


class Ledger:
    def __init__(self, path: Path | str):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    @contextmanager
    def atomic(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def rows(self, sql: str, *args) -> list[sqlite3.Row]:
        return self.db.execute(sql, args).fetchall()

    # settings and events
    def get(self, key: str) -> str | None:
        found = self.rows("SELECT value FROM kv WHERE key=?", key)
        return found[0]["value"] if found else None

    def set(self, key: str, value: str | None) -> None:
        if value is None:
            self.db.execute("DELETE FROM kv WHERE key=?", (key,))
        else:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (key, value))

    def event(self, now: datetime, kind: str, detail: str) -> None:
        self.db.execute("INSERT INTO events VALUES(?,?,?)", (now.isoformat(), kind, detail))

    # news
    def known(self, article_id: str) -> bool:
        return bool(self.rows("SELECT 1 FROM articles WHERE id=?", article_id))

    def add_article(self, a: Article, status: str, now: datetime) -> bool:
        cur = self.db.execute(
            "INSERT OR IGNORE INTO articles(id,source,url,title,body,published,symbols,status,seen)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (
                a.id,
                a.source,
                a.url,
                a.title,
                a.body,
                a.published.isoformat(),
                json.dumps(a.symbols),
                status,
                now.isoformat(),
            ),
        )
        return cur.rowcount == 1

    def matched(self) -> list[Article]:
        return [
            Article(
                **{k: r[k] for k in ("id", "source", "url", "title", "body", "published")},
                symbols=json.loads(r["symbols"]),
            )
            for r in self.rows(
                "SELECT * FROM articles WHERE status='matched' ORDER BY published DESC"
            )
        ]

    def article_status(self, article_id: str, status: str) -> None:
        self.db.execute("UPDATE articles SET status=? WHERE id=?", (status, article_id))

    def article_failed(self, article_id: str, max_attempts: int = 3) -> None:
        self.db.execute(
            "UPDATE articles SET attempts=attempts+1, status="
            "CASE WHEN attempts+1>=? THEN 'failed' ELSE status END WHERE id=?",
            (max_attempts, article_id),
        )

    # signals and decisions
    def add_signal(self, s: Signal, now: datetime) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,'pending')",
            (
                s.id,
                s.article_id,
                s.symbol,
                s.direction,
                s.confidence,
                s.horizon_days,
                s.quote,
                s.reason,
                s.published.isoformat(),
                now.isoformat(),
            ),
        )

    def signals(self, status: str | None = None, since: datetime | None = None) -> list[Signal]:
        found = self.rows(
            "SELECT * FROM signals WHERE (? IS NULL OR status=?) AND (? IS NULL OR created>=?)"
            " ORDER BY confidence DESC, id",
            status,
            status,
            since and since.isoformat(),
            since and since.isoformat(),
        )
        return [Signal(**{k: r[k] for k in Signal.model_fields}) for r in found]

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
        self.db.execute(
            "INSERT INTO decisions(time,mode,signal_id,symbol,action,approved,reason)"
            " VALUES(?,?,?,?,?,?,?)",
            (now.isoformat(), mode, signal_id, symbol, action, int(approved), reason),
        )

    # orders
    def add_order(self, o: Order, mode: str, now: datetime) -> bool:
        """Record intent before acting. False means this exact order was already handled."""
        cur = self.db.execute(
            "INSERT OR IGNORE INTO orders VALUES(?,?,?,?,?,?,?,?,'submitting',NULL,?)",
            (
                o.client_id,
                mode,
                o.symbol,
                o.side,
                o.qty,
                o.tier,
                o.reason,
                o.signal_id,
                now.isoformat(),
            ),
        )
        return cur.rowcount == 1

    def order_status(self, client_id: str, status: str, ref: str | None = None) -> None:
        self.db.execute(
            "UPDATE orders SET status=?, broker_ref=COALESCE(?,broker_ref) WHERE client_id=?",
            (status, ref, client_id),
        )

    def unsettled_orders(self, mode: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM orders WHERE mode=? AND status IN ('submitting','unknown','open')", mode
        )

    def add_fill(self, f: Fill) -> None:
        """Record a fill and update the position it opens or closes. Call inside atomic()."""
        o = self.rows("SELECT * FROM orders WHERE client_id=?", f.client_id)[0]
        self.db.execute(
            "INSERT INTO fills VALUES(?,?,?,?,?)",
            (f.client_id, f.price, f.qty, f.fee, f.time.isoformat()),
        )
        side = "long" if o["side"] in ("buy", "sell") else "short"
        if o["side"] in ("buy", "short"):
            self.db.execute(
                "INSERT INTO positions(mode,symbol,side,tier,qty,entry_price,opened,fee)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (
                    o["mode"],
                    o["symbol"],
                    side,
                    o["tier"],
                    f.qty,
                    f.price,
                    f.time.isoformat(),
                    f.fee,
                ),
            )
        else:
            cur = self.db.execute(
                "UPDATE positions SET closed=?, exit_price=?, fee=fee+? WHERE mode=? AND symbol=?"
                " AND side=? AND closed IS NULL AND ABS(qty-?)<1e-6",
                (f.time.isoformat(), f.price, f.fee, o["mode"], o["symbol"], side, f.qty),
            )
            if cur.rowcount != 1:
                raise ValueError(f"{o['side']} {f.qty} {o['symbol']} matches no open position")
        self.order_status(f.client_id, "filled")

    def positions(self, mode: str) -> list[Position]:
        return [
            Position(**{k: r[k] for k in Position.model_fields})
            for r in self.rows(
                "SELECT * FROM positions WHERE mode=? AND closed IS NULL ORDER BY id", mode
            )
        ]

    def fills(self, mode: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT o.symbol,o.side,f.* FROM fills f JOIN orders o"
            " USING(client_id) WHERE o.mode=? ORDER BY f.time",
            mode,
        )

    def add_equity(self, now: datetime, mode: str, value: float) -> None:
        self.db.execute("INSERT INTO equity VALUES(?,?,?)", (now.isoformat(), mode, value))

    def add_usage(
        self, now: datetime, model: str, ok: bool, tokens_in: int, tokens_out: int, cost: float
    ) -> None:
        self.db.execute(
            "INSERT INTO usage VALUES(?,?,?,?,?,?)",
            (now.isoformat(), model, int(ok), tokens_in, tokens_out, cost),
        )
