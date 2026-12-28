from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from moonyz.analyst import Reply
from moonyz.broker.paper import PaperBroker
from moonyz.config import REPO, Config
from moonyz.ledger import Ledger
from moonyz.models import Article, Quote, Signal
from moonyz.run import Agent

NOON = datetime(2026, 12, 22, 17, 0, tzinfo=UTC)  # a Tuesday, 12:00 in New York


@pytest.fixture
def config():
    import tomllib
    return Config.model_validate(tomllib.loads((REPO / "config.toml").read_text()))


class Market:
    """Quotes a test can move, always fresh unless told otherwise."""

    def __init__(self):
        self.now, self.prices, self.age, self.spread = NOON, {}, 0, 0.001

    def quotes(self, symbols):
        return {symbol: self._quote(symbol) for symbol in symbols if symbol in self.prices}

    def _quote(self, symbol):
        half_spread = self.spread / 2
        return Quote(symbol=symbol, bid=self.prices[symbol] * (1 - half_spread),
                     ask=self.prices[symbol] * (1 + half_spread),
                     time=self.now - timedelta(seconds=self.age))


# Ready-made news, signals and Claude answers. Each test changes only what it is about.

def article(symbol="AAPL", key="a", text="Apple Inc raised its full year guidance today.", hours=1):
    return Article(id=f"{symbol}-{key}", source="wires", url="https://example.com/x",
                   title=f"News for {symbol} (NASDAQ: {symbol})", body=text,
                   published=NOON - timedelta(hours=hours), symbols=(symbol,))


def signal(symbol="AAPL", direction="up", confidence=0.8, key="a", hours=1):
    return Signal(id=f"s-{symbol}-{key}", article_id=f"{symbol}-{key}", symbol=symbol,
                  direction=direction, confidence=confidence, horizon_days=5, quote="q" * 20,
                  reason="r", published=NOON - timedelta(hours=hours))


class Claude:
    """Stands in for the model and counts calls."""

    def __init__(self, *signals):
        self.signals, self.calls, self.prompts, self.fail = list(signals), 0, [], False

    def __call__(self, prompt, settings, env):
        self.calls += 1
        self.prompts.append(prompt)
        return Reply(error="down") if self.fail else Reply(output={"signals": self.signals})


def answer(symbol="AAPL", direction="up", confidence=0.8, index=0,
           quote="raised its full year guidance", event="2026-12-22"):
    return {"article": index, "symbol": symbol, "direction": direction, "confidence": confidence,
            "horizon_days": 5, "event_date": event, "quote": quote, "reason": "r"}


@pytest.fixture
def make(config, tmp_path):
    """Builds a whole agent with a pretend market, news feed and Claude."""
    def build(articles=(), claude=None, broker=None):
        market = Market()
        ledger = Ledger(tmp_path / "test.db")

        # A feed that always holds the same articles.
        feed = SimpleNamespace(pull=lambda env: list(articles),
                               full_text=lambda article, env: article.body)
        agent = Agent(config, ledger, broker or PaperBroker(ledger, market, config.paper), tmp_path,
                      {}, {"wires": feed}, claude or Claude(), lambda: market.now)
        return SimpleNamespace(agent=agent, market=market, ledger=ledger, config=config,
                               claude=agent.ask, folder=tmp_path)
    return build
