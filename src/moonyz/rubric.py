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
    ("offering", (r"public offering|registered direct|private placement|convertible (?:senior )?note"
                 r"|at-the-market|senior notes")),
    ("merger", r"\bmerger|\bacqui(?:re|res|red|sition)\b|tender offer|buyout|divest"),
    ("regulatory", (r"\bFDA\b|\bEMA\b|\bCHMP\b|complete response letter|\bPDUFA\b|\bBLA\b|\bNDA\b"
                   r"|marketing authori[sz]ation|clinical hold")),
    ("clinical", r"phase (?:[1-4]|I{1,3}V?)\b|clinical trial|topline|primary endpoint"),
    ("earnings", (r"\bguidance\b|\bearnings\b|\brevenue|results of operations|quarterly results"
                 r"|\boutlook\b|\bquarter\b")),
    ("legal", r"\blawsuit|\bsettle(?:s|d|ment)\b|\blitigation|\bverdict|\binvestigation|antitrust"),
    ("management", (r"chief (?:executive|financial|operating|medical) officer|\bCEO\b|\bCFO\b"
                   r"|board of directors|\bresign|\bappoint")))]


def event_type(signal: Signal, article: Article) -> str:
    """From the quote and headline first: a filing's full text mentions nearly everything."""
    for text in (signal.quote, article.title, signal.reason):
        for name, pattern in EVENTS:
            if pattern.search(text):
                return name
    return "other"


def between(value: float, zero: float, full: float) -> float:
    return min(1.0, max(0.0, (value - zero) / (full - zero)))


def daily_volatility(bars: list[Bar], before: datetime, days: int) -> tuple[float, int]:
    """Standard deviation of daily close-to-close moves in percent, and how many moves went in."""
    closes: dict = {}
    for bar in bars:
        if bar.end <= before:
            closes[bar.start.astimezone(NY).date()] = bar.close
    prices = list(closes.values())[-(days + 1):]
    moves = [math.log(b / a) * 100 for a, b in itertools.pairwise(prices)]
    return (statistics.stdev(moves) if len(moves) > 1 else 0.0), len(moves)


def room_share(moved_sigma: float, scales: Scales) -> float:
    """Loses points for a move already made, and equally for a market that went the other way."""
    return 1 - between(abs(moved_sigma), scales.room_free_sigma, scales.room_gone_sigma)


def score(signal: Signal, article: Article, seen: datetime, bars: list[Bar], rubric: Rubric,
          max_news_age_hours: float) -> Recommendation:
    """Uses only prices from before the entry hour, plus the price at which it opens."""
    scales, tier = rubric.scales, universe()[signal.symbol].tier
    event = event_type(signal, article)
    base = {"id": signal.id, "symbol": signal.symbol, "tier": tier, "direction": signal.direction,
            "confidence": signal.confidence, "event": event, "source": article.source,
            "title": article.title, "url": article.url, "reason": signal.reason,
            "published": article.published, "seen": seen,
            "horizon_days": max(1, min(signal.horizon_days, scales.max_horizon_days))}
    vol, count = daily_volatility(bars, article.published, scales.volatility_days)
    if count < scales.min_volatility_days or vol <= 0:
        return Recommendation(**base, blocked="not enough price history")
    at = bisect_left(bars, seen, key=lambda b: b.start)
    entry = bars[at].start if at < len(bars) else None
    price = bars[at].open if entry else bars[-1].close
    before = [b for b in bars if b.end <= article.published][-1].close
    sign = 1 if signal.direction == "up" else -1
    moved = sign * (price / before - 1) * 100 / vol
    hours = sum((b.end - max(b.start, article.published)) / timedelta(hours=1) for b in bars[:at]
                if b.end > article.published)
    share = {"confidence": between(signal.confidence, rubric.confidence.zero,
                                   rubric.confidence.full),
             "event": rubric.events[event],
             "source": rubric.sources.get(article.source, 0.0),
             "freshness": 1 - between(hours, 0, scales.stale_hours),
             "room": room_share(moved, scales)}
    points = {k: round(v * getattr(rubric.weights, k), 1) for k, v in share.items()}
    if vol >= scales.high_risk_pct or (tier == "small" and event in ("clinical", "regulatory")):
        risk = "high"  # one biotech readout can move the price past any stop
    else:
        risk = "medium" if vol >= scales.medium_risk_pct or tier == "small" else "low"
    blocked = None
    if signal.direction == "neutral":
        blocked = "no direction"
    elif not news_is_fresh(article.published, entry or seen, max_news_age_hours):
        blocked = "news too old by the time it could be traded"
    return Recommendation(**base, points=points, score=round(sum(points.values()), 1), risk=risk,
                          daily_vol_pct=round(vol, 3), entry=entry, price=price, blocked=blocked)


def refusal(rec: Recommendation, profile: Profile) -> str | None:
    """Why this profile passes on it, or None if it is recommended."""
    if rec.blocked:
        return rec.blocked
    if rec.tier not in profile.position_usd:
        return f"{rec.tier} is not traded"
    if rec.direction == "down" and not profile.shorts:
        return "does not bet on falls"
    if rec.direction == "down" and rec.tier == "etf":
        return "only company stocks are shorted"
    if rec.risk == "high" and not profile.high_risk:
        return "risk too high"
    if rec.confidence < profile.min_confidence:
        return f"confidence {rec.confidence:.2f} below {profile.min_confidence:.2f}"
    if rec.score < profile.min_score:
        return f"score {rec.score:.0f} below {profile.min_score:.0f}"
    return None
