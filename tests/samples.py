"""Ready-made news, signals, prices and Claude answers. Each test changes only what it is about."""
import math
import tomllib
from datetime import UTC, date, datetime, timedelta
from itertools import chain

from moonyz.analyst import Reply
from moonyz.config import REPO, Config
from moonyz.market import is_session, session
from moonyz.models import Article, Signal
from moonyz.rubric import Bar

HOUR = timedelta(hours=1)
NOON = datetime(2026, 12, 22, 17, 0, tzinfo=UTC)  # a Tuesday, 12:00 in New York
SEEN = datetime(2026, 12, 22, 16, 35, tzinfo=UTC)  # when an hourly run would have read the news


def default_config():
    return Config.model_validate(tomllib.loads((REPO / "config.toml").read_text()))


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


def bars(first="2026-11-16", last="2026-12-31", price=100.0, wiggle=0.01, after=None):
    """Hourly bars that swing a little each day; `after` maps a start time to a new price."""
    first_day, last_day = date.fromisoformat(first), date.fromisoformat(last)
    days = [first_day + timedelta(days=offset) for offset in range((last_day - first_day).days + 1)]
    return list(chain.from_iterable(
        day_bars(day, price * (1 + (wiggle if day.toordinal() % 2 else 0)), after or {})
        for day in days if is_session(day)))


def day_bars(day, price, changes):
    """The hours of one day. The last change that has started sets the price."""
    # Every trading hour starts at half past, and the last one can be shorter.
    opening, close = (moment.astimezone(UTC) for moment in session(day))
    hours = math.ceil((close - opening) / HOUR)
    starts = [opening + HOUR * number for number in range(hours)]

    def price_at(start):
        return next((new for since, new in reversed(changes.items()) if start >= since), price)
    return [Bar(start, min(start + HOUR, close), price_at(start), price_at(start))
            for start in starts]
