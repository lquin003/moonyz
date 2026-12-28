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


def quote_problem(quote: Quote | None, tier: Tier, limits: Limits, now: datetime,
                  check_spread: bool = True) -> str | None:
    """Why this quote cannot be trusted for a trade, or None if it can."""
    if quote is None:
        return "no quote"
    if quote.halted:
        return "trading halted"
    if not 0 < quote.bid <= quote.ask:
        return "invalid quote"

    # A quote slightly from the future is only a clock difference; more than that is wrong.
    age = (now - quote.time).total_seconds()
    if age > limits.max_quote_age_seconds or age < -60:
        return f"quote is {age:.0f}s old"
    if check_spread and quote.spread_pct > limits.max_spread_pct[tier]:
        return f"spread {quote.spread_pct:.2f}% is too wide"
    return None


def _check_short(tier: Tier, book: Book, limits: Limits) -> Decision:
    """Shorts are simulated only, for company stocks only, and at a fixed size."""
    if book.mode != "paper":
        return no("real short selling is not allowed")
    if tier in ("etf", "inverse"):
        return no("only company stocks are shorted")
    if sum(position.side == "short" for position in book.positions) >= limits.max_paper_shorts:
        return no("paper short limit reached")
    return Decision(True, "within limits", "short", limits.short_usd)


def _check_buy(tier: Tier, book: Book, limits: Limits) -> Decision:
    # Limits on how many positions there are: in total, then for the riskier kinds.
    longs = [position for position in book.positions if position.side == "long"]
    if len(longs) >= limits.max_positions:
        return no("position limit reached")
    tier_limit = {"small": limits.max_small, "inverse": limits.max_inverse}.get(tier)
    if tier_limit is not None and sum(held.tier == tier for held in longs) >= tier_limit:
        return no(f"{tier} position limit reached")

    # The size is the smallest of three: the normal size, today's allowance and the cash.
    usd = min(
        limits.position_usd[tier],
        limits.max_daily_buys_usd - book.bought_today_usd,
        book.account.settled_cash,
    )
    if usd < min(10.0, limits.position_usd[tier]):
        return no("daily buying limit or settled cash used up")
    return Decision(True, "within limits", "buy", round(usd, 2))


def check_entry(
    symbol: str, side: str, quote: Quote | None, book: Book, limits: Limits, now: datetime
) -> Decision:
    # Rules for every new trade, whichever way it bets.
    listing = universe().get(symbol)
    if listing is None:
        return no("ticker not on the allowed list")
    if book.halt:
        return no(f"new trades halted: {book.halt}")
    if problem := quote_problem(quote, listing.tier, limits, now):
        return Decision(False, problem, retry=True)
    if quote.bid < limits.min_price:
        return no(f"price under ${limits.min_price:g}")
    if any(position.symbol == symbol for position in book.positions):
        return no("already holding this ticker")

    # Rules that differ between a short and a buy.
    if side == "short":
        return _check_short(listing.tier, book, limits)
    return _check_buy(listing.tier, book, limits)


def check_signal(
    signal: Signal, quote: Quote | None, book: Book, limits: Limits, now: datetime
) -> Decision:
    # The signal itself must be clear, convincing and recent.
    if signal.direction == "neutral":
        return no("neutral")
    if signal.confidence < limits.min_confidence:
        return no(f"confidence {signal.confidence:.2f} below {limits.min_confidence:.2f}")
    if not news_is_fresh(signal.published, now, limits.max_news_age_hours):
        return no("news too old")

    # Then the rules for any trade apply.
    side = "buy" if signal.direction == "up" else "short"
    return check_entry(signal.symbol, side, quote, book, limits, now)


def exit_reason(
    position: Position, quote: Quote, signals: Iterable[Signal], limits: Limits, now: datetime
) -> str | None:
    """Why this position should be closed, if it should. `signals` are those since it opened."""
    # The gain at the price we would really get: a long sells at the bid, a short buys at the ask.
    if position.side == "long":
        change = (quote.bid / position.entry_price - 1) * 100
        against = "down"
    else:
        change = (1 - quote.ask / position.entry_price) * 100
        against = "up"
    if change <= -limits.stop_pct[position.tier]:
        return f"stop: {change:.1f}%"

    # Held long enough, in trading days.
    held = sessions_between(position.opened.astimezone(NY).date(), now.astimezone(NY).date())
    if held >= limits.max_hold_days[position.tier]:
        return f"held {held} trading days"

    # Later news that contradicts the reason for the trade.
    contradicted = any(
        signal.symbol == position.symbol
        and signal.direction == against
        and signal.confidence >= limits.min_confidence
        for signal in signals
    )
    return "new news points the other way" if contradicted else None


def broad_inverse(signals: Iterable[Signal], limits: Limits) -> str | None:
    """An inverse ETF to buy when bad news is broad: enough companies, and twice as many as good."""
    # Count companies, not signals, so repeated news about one of them counts once.
    companies: dict[str, set[str]] = {"up": set(), "down": set()}
    for signal in signals:
        listing = universe().get(signal.symbol)
        if (
            listing
            and listing.tier in ("large", "small")
            and signal.direction in companies
            and signal.confidence >= limits.min_confidence
        ):
            companies[signal.direction].add(signal.symbol)
    falling = companies["down"]
    if len(falling) < limits.broad_min_companies or len(falling) < 2 * len(companies["up"]):
        return None

    # Pick the fund that matches most of them: small companies, technology, or the whole market.
    listings = [universe()[symbol] for symbol in falling]
    if sum(listing.tier == "small" for listing in listings) > len(falling) / 2:
        return "RWM"
    if sum(listing.sector == "tech" for listing in listings) > len(falling) / 2:
        return "PSQ"
    return "SH"


def halt_reason(equity: float, day_start: float, peak: float, limits: Limits) -> str | None:
    # The small allowance keeps rounding from hiding a loss of exactly the limit.
    if equity <= peak * (1 - limits.drawdown_halt_pct / 100) + 1e-9:
        return "drawdown"
    if equity <= day_start * (1 - limits.daily_loss_halt_pct / 100) + 1e-9:
        return "daily loss"
    return None
