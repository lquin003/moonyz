from datetime import timedelta
from types import SimpleNamespace

import pytest
from samples import NOON, Claude, default_config

from moonyz.broker.paper import PaperBroker
from moonyz.ledger import Ledger
from moonyz.models import Quote
from moonyz.run import Agent


@pytest.fixture
def config():
    return default_config()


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
