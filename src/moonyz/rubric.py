"""Scores a signal from 0 to 100 with fixed rules. Pure: the same inputs always score the same."""
import itertools
import math
import re
import statistics
import tomllib
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cache
from typing import Literal

from pydantic import Field, model_validator

from .config import REPO, Strict
from .market import NY, news_is_fresh
from .models import Article, Signal
from .universe import universe

Seen = tuple[Signal, Article, datetime]  # and when the agent saw, or would have seen, the news

Risk = Literal["low", "medium", "high"]


class Weights(Strict):
    confidence: float
    event: float
    source: float
    freshness: float
    room: float

    @model_validator(mode="after")
    def _total(self):
        if abs(sum(self.model_dump().values()) - 100) > 1e-9:
            raise ValueError("rubric weights must add up to 100")
        return self


class Span(Strict):
    zero: float
    full: float


class Scales(Strict):
    stale_hours: float = Field(gt=0)
    room_free_sigma: float
    room_gone_sigma: float
    volatility_days: int
    min_volatility_days: int = Field(ge=2)
    medium_risk_pct: float
    high_risk_pct: float
    max_horizon_days: int = Field(gt=0)


class Profile(Strict):
    min_score: float
    min_confidence: float
    position_usd: dict[str, float]
    stop_pct: dict[str, float]
    target_sigma: float = Field(gt=0)
    max_hold_days: int = Field(gt=0)
    max_positions: int = Field(gt=0)
    shorts: bool
    high_risk: bool


class Costs(Strict):
    side_pct: dict[str, float]


class Null(Strict):
    runs: int = Field(ge=100)
    seed: int


class Rubric(Strict):
    version: int
    starting_cash: float = Field(gt=0)
    weights: Weights
    confidence: Span
    events: dict[str, float]
    sources: dict[str, float]
    scales: Scales
    profiles: dict[str, Profile]
    null: Null
    costs: Costs


@cache
def load_rubric() -> Rubric:
    return Rubric.model_validate(tomllib.loads((REPO / "rubric.toml").read_text()))


@dataclass(frozen=True)
class Bar:
    """One hour of regular trading."""

    start: datetime
    end: datetime
    open: float
    close: float


@dataclass(frozen=True)
class Recommendation:
    id: str
    symbol: str
    tier: str
    direction: str
    confidence: float
    event: str
    source: str
    title: str
    url: str
    reason: str
    published: datetime
    seen: datetime
    horizon_days: int
    points: dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    risk: Risk = "high"
    daily_vol_pct: float = 0.0
    entry: datetime | None = None    # first hour it could have been traded; None means not yet
    price: float | None = None       # at entry, or the latest known
    blocked: str | None = None       # why it can never be traded, whatever the score

    @property
    def sign(self) -> int:
        return 1 if self.direction == "up" else -1

    def target_pct(self, profile: Profile) -> float:
        return profile.target_sigma * self.daily_vol_pct * math.sqrt(self.horizon_days)


# The first match wins, so the order matters.
EVENTS = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in (
    ("offering", (r"public offering|registered direct|private placement"
                 r"|convertible (?:senior )?note|at-the-market|senior notes")),
    ("merger", r"\bmerger|\bacqui(?:re|res|red|sition)\b|tender offer|buyout|divest"),
    ("regulatory", (r"\bFDA\b|\bEMA\b|\bCHMP\b|complete response letter|\bPDUFA\b|\bBLA\b|\bNDA\b"
                   r"|marketing authori[sz]ation|clinical hold")),
    ("clinical", r"phase (?:[1-4]|I{1,3}V?)\b|clinical trial|topline|primary endpoint"),
    ("earnings", (r"\bguidance\b|\bearnings\b|\brevenue|results of operations|quarterly results"
                 r"|\boutlook\b|\bquarter\b")),
    ("legal", r"\blawsuit|\bsettle(?:s|d|ment)\b|\blitigation|\bverdict|\binvestigation|antitrust"),
    ("management", (r"chief (?:executive|financial|operating|medical) officer|\bCEO\b|\bCFO\b"
                   r"|board of directors|\bresign|\bappoint")))]


def _first_event(text: str) -> str | None:
    return next((name for name, pattern in EVENTS if pattern.search(text)), None)


def event_type(signal: Signal, article: Article) -> str:
    """From the quote and headline first: a filing's full text mentions nearly everything."""
    texts = (signal.quote, article.title, signal.reason)
    kinds = (_first_event(text) for text in texts)
    return next((kind for kind in kinds if kind), "other")


def between(value: float, zero: float, full: float) -> float:
    """How far a value is from `zero` (0) to `full` (1), and never outside that range."""
    return min(1.0, max(0.0, (value - zero) / (full - zero)))


def daily_volatility(bars: list[Bar], before: datetime, days: int) -> tuple[float, int]:
    """Standard deviation of daily close-to-close moves in percent, and how many moves went in."""
    # The last price of each day replaces the earlier ones, which leaves the close.
    closes = {bar.start.astimezone(NY).date(): bar.close for bar in bars if bar.end <= before}
    prices = list(closes.values())[-(days + 1):]
    moves = [math.log(today / yesterday) * 100 for yesterday, today in itertools.pairwise(prices)]
    return (statistics.stdev(moves) if len(moves) > 1 else 0.0), len(moves)


def room_share(moved_sigma: float, scales: Scales) -> float:
    """Loses points for a move already made, and equally for a market that went the other way."""
    return 1 - between(abs(moved_sigma), scales.room_free_sigma, scales.room_gone_sigma)


def _hours_since(published: datetime, bars: list[Bar]) -> float:
    """Hours the market has been open since the news, up to the end of `bars`."""
    return sum((bar.end - max(bar.start, published)) / timedelta(hours=1) for bar in bars
               if bar.end > published)


def _risk(volatility: float, tier: str, event: str, scales: Scales) -> Risk:
    # One biotech readout can move the price past any stop.
    biotech_readout = tier == "small" and event in ("clinical", "regulatory")
    if volatility >= scales.high_risk_pct or biotech_readout:
        return "high"
    return "medium" if volatility >= scales.medium_risk_pct or tier == "small" else "low"


def score(signal: Signal, article: Article, seen: datetime, bars: list[Bar], rubric: Rubric,
          max_news_age_hours: float) -> Recommendation:
    """Uses only prices from before the entry hour, plus the price at which it opens."""
    scales, tier = rubric.scales, universe()[signal.symbol].tier
    event = event_type(signal, article)
    details = {
        "id": signal.id, "symbol": signal.symbol, "tier": tier, "direction": signal.direction,
        "confidence": signal.confidence, "event": event, "source": article.source,
        "title": article.title, "url": article.url, "reason": signal.reason,
        "published": article.published, "seen": seen,
        "horizon_days": max(1, min(signal.horizon_days, scales.max_horizon_days))}

    # Without a normal daily swing to compare with, no move can be judged.
    volatility, count = daily_volatility(bars, article.published, scales.volatility_days)
    if count < scales.min_volatility_days or volatility <= 0:
        return Recommendation(**details, blocked="not enough price history")

    # The first hour that opened after the news was seen, or the latest price if there is none yet.
    position = bisect_left(bars, seen, key=lambda bar: bar.start)
    entry = bars[position].start if position < len(bars) else None
    price = bars[position].open if entry else bars[-1].close

    # How far the price has already moved in the predicted direction, in normal daily swings.
    price_before = [bar for bar in bars if bar.end <= article.published][-1].close
    sign = 1 if signal.direction == "up" else -1
    moved = sign * (price / price_before - 1) * 100 / volatility

    # The share of each part's points that it earns.
    age_hours = _hours_since(article.published, bars[:position])
    shares = {
        "confidence": between(signal.confidence, rubric.confidence.zero, rubric.confidence.full),
        "event": rubric.events[event],
        "source": rubric.sources.get(article.source, 0.0),
        "freshness": 1 - between(age_hours, 0, scales.stale_hours),
        "room": room_share(moved, scales)}
    points = {part: round(share * getattr(rubric.weights, part), 1)
              for part, share in shares.items()}

    # Reasons that rule it out whatever the score.
    blocked = None
    if signal.direction == "neutral":
        blocked = "no direction"
    elif not news_is_fresh(article.published, entry or seen, max_news_age_hours):
        blocked = "news too old by the time it could be traded"
    return Recommendation(
        **details, points=points, score=round(sum(points.values()), 1),
        risk=_risk(volatility, tier, event, scales), daily_vol_pct=round(volatility, 3),
        entry=entry, price=price, blocked=blocked)


def refusal(rec: Recommendation, profile: Profile) -> str | None:
    """Why this profile passes on it, or None if it is recommended."""
    if rec.blocked:
        return rec.blocked

    # Kinds of trade the profile does not make.
    if rec.tier not in profile.position_usd:
        return f"{rec.tier} is not traded"
    if rec.direction == "down" and not profile.shorts:
        return "does not bet on falls"
    if rec.direction == "down" and rec.tier == "etf":
        return "only company stocks are shorted"
    if rec.risk == "high" and not profile.high_risk:
        return "risk too high"

    # Not convincing enough for this profile.
    if rec.confidence < profile.min_confidence:
        return f"confidence {rec.confidence:.2f} below {profile.min_confidence:.2f}"
    if rec.score < profile.min_score:
        return f"score {rec.score:.0f} below {profile.min_score:.0f}"
    return None
