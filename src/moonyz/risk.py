"""Every rule that decides whether money moves. Pure functions: no network, clock or database."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime

from .config import Limits, Tier
from .market import NY, news_is_fresh, sessions_between
from .models import Account, Position, Quote, Signal
from .universe import universe


@dataclass(frozen=True)
class Decision:
    approved: bool
    reason: str
    side: str | None = None
    usd: float = 0.0
    retry: bool = False  # the obstacle was the quote, so try again next hour


@dataclass(frozen=True)
class Book:
    """What the account looks like when a decision is made."""

    mode: str
    account: Account
    positions: list[Position] = field(default_factory=list)
    bought_today_usd: float = 0.0
    halt: str | None = None


def no(reason: str) -> Decision:
    return Decision(False, reason)


def quote_problem(q: Quote | None, tier: Tier, limits: Limits, now: datetime,
                  check_spread: bool = True) -> str | None:
    if q is None:
        return "no quote"
    if q.halted:
        return "trading halted"
    if not 0 < q.bid <= q.ask:
        return "invalid quote"
    age = (now - q.time).total_seconds()
    if age > limits.max_quote_age_seconds or age < -60:
        return f"quote is {age:.0f}s old"
    if check_spread and q.spread_pct > limits.max_spread_pct[tier]:
        return f"spread {q.spread_pct:.2f}% is too wide"
    return None


def check_entry(
    symbol: str, side: str, q: Quote | None, book: Book, limits: Limits, now: datetime
) -> Decision:
    listing = universe().get(symbol)
    if listing is None:
        return no("ticker not on the allowed list")
    if book.halt:
        return no(f"new trades halted: {book.halt}")
    if problem := quote_problem(q, listing.tier, limits, now):
        return Decision(False, problem, retry=True)
    if q.bid < limits.min_price:
        return no(f"price under ${limits.min_price:g}")
    if any(p.symbol == symbol for p in book.positions):
        return no("already holding this ticker")

    if side == "short":
        if book.mode != "paper":
            return no("real short selling is not allowed")
        if listing.tier in ("etf", "inverse"):
            return no("only company stocks are shorted")
        if sum(p.side == "short" for p in book.positions) >= limits.max_paper_shorts:
            return no("paper short limit reached")
        return Decision(True, "within limits", "short", limits.short_usd)

    longs = [p for p in book.positions if p.side == "long"]
    if len(longs) >= limits.max_positions:
        return no("position limit reached")
    for tier, cap in (("small", limits.max_small), ("inverse", limits.max_inverse)):
        if listing.tier == tier and sum(p.tier == tier for p in longs) >= cap:
            return no(f"{tier} position limit reached")
    usd = min(
        limits.position_usd[listing.tier],
        limits.max_daily_buys_usd - book.bought_today_usd,
        book.account.settled_cash,
    )
    if usd < min(10.0, limits.position_usd[listing.tier]):
        return no("daily buying limit or settled cash used up")
    return Decision(True, "within limits", "buy", round(usd, 2))


def check_signal(s: Signal, q: Quote | None, book: Book, limits: Limits, now: datetime) -> Decision:
    if s.direction == "neutral":
        return no("neutral")
    if s.confidence < limits.min_confidence:
        return no(f"confidence {s.confidence:.2f} below {limits.min_confidence:.2f}")
    if not news_is_fresh(s.published, now, limits.max_news_age_hours):
        return no("news too old")
    return check_entry(s.symbol, "buy" if s.direction == "up" else "short", q, book, limits, now)


def exit_reason(
    p: Position, q: Quote, signals: Iterable[Signal], limits: Limits, now: datetime
) -> str | None:
    """Why this position should be closed, if it should. `signals` are those since it opened."""
    if p.side == "long":
        change = (q.bid / p.entry_price - 1) * 100
        against = "down"
    else:
        change = (1 - q.ask / p.entry_price) * 100
        against = "up"
    if change <= -limits.stop_pct[p.tier]:
        return f"stop: {change:.1f}%"
    held = sessions_between(p.opened.astimezone(NY).date(), now.astimezone(NY).date())
    if held >= limits.max_hold_days[p.tier]:
        return f"held {held} trading days"
    for s in signals:
        if (
            s.symbol == p.symbol
            and s.direction == against
            and s.confidence >= limits.min_confidence
        ):
            return "new news points the other way"
    return None


def broad_inverse(signals: Iterable[Signal], limits: Limits) -> str | None:
    """An inverse ETF to buy when bad news is broad: enough companies, and twice as many as good."""
    seen: dict[str, set[str]] = {"up": set(), "down": set()}
    for s in signals:
        listing = universe().get(s.symbol)
        if (
            listing
            and listing.tier in ("large", "small")
            and s.direction in seen
            and s.confidence >= limits.min_confidence
        ):
            seen[s.direction].add(s.symbol)
    down = seen["down"]
    if len(down) < limits.broad_min_companies or len(down) < 2 * len(seen["up"]):
        return None
    listings = [universe()[s] for s in down]
    if sum(x.tier == "small" for x in listings) > len(down) / 2:
        return "RWM"
    if sum(x.sector == "tech" for x in listings) > len(down) / 2:
        return "PSQ"
    return "SH"


def halt_reason(equity: float, day_start: float, peak: float, limits: Limits) -> str | None:
    # The small allowance keeps rounding from hiding a loss of exactly the limit.
    if equity <= peak * (1 - limits.drawdown_halt_pct / 100) + 1e-9:
        return "drawdown"
    if equity <= day_start * (1 - limits.daily_loss_halt_pct / 100) + 1e-9:
        return "daily loss"
    return None
