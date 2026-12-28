"""Scores signals, runs the simulations and writes one self-contained private web page."""
import json
import os
from datetime import datetime
from pathlib import Path

from .config import REPO, Config
from .history import MARKET, Seen
from .market import NY
from .null import compare
from .rubric import Bar, Profile, Recommendation, Rubric, score
from .simulate import Result, Trade, every_call, outcome, simulate, wilson

# Score ranges shown separately. The end of each is not included.
BUCKETS = ((0, 45), (45, 65), (65, 101))


def recommend(signals: list[Seen], bars: dict[str, list[Bar]], rubric: Rubric,
              config: Config) -> list[Recommendation]:
    """Score every signal, newest first."""
    max_age = config.limits.max_news_age_hours
    recs = [score(signal, article, seen, bars.get(signal.symbol, []), rubric, max_age)
            for signal, article, seen in signals]
    return sorted(recs, key=lambda rec: (rec.seen, rec.id), reverse=True)


def _when(value: datetime | None) -> str | None:
    return value and value.astimezone(NY).strftime("%b %d, %H:%M")


def _hits(rows: list[dict]) -> dict:
    """How often these recommendations beat the market, and by how much on average."""
    outcomes = [row["outcome"] for row in rows if row["outcome"]]
    hits = sum(outcome["excess"] > 0 for outcome in outcomes)
    low, high = wilson(hits, len(outcomes))
    average = (sum(outcome["excess"] for outcome in outcomes) / len(outcomes)
               if outcomes else None)
    return {"n": len(outcomes), "hits": hits, "low": low, "high": high, "excess": average,
            "unfinished": sum(not outcome["complete"] for outcome in outcomes)}


def _bucket(rows: list[dict], start: int, end: int) -> dict:
    """The hit rate of recommendations with a score from `start` up to, but not including, `end`."""
    inside = [row for row in rows if start <= row["score"] < end]
    return {"from": start, "to": min(end - 1, 100), **_hits(inside)}


def _trade_row(trade: Trade) -> dict:
    return {"symbol": trade.rec.symbol, "side": trade.side, "usd": trade.usd,
            "opened": _when(trade.opened), "closed": _when(trade.closed),
            "entry": trade.entry_price, "exit": trade.exit_price, "change": trade.change_pct,
            "profit": trade.profit, "why": trade.why, "score": trade.rec.score}


def _account(result: Result, starting_cash: float, null: dict | None) -> dict:
    """One profile's simulated account, next to what random picks would have earned."""
    closed = [trade for trade in result.trades if trade.closed]
    return {"null": null, "equity": result.equity,
            "value": result.equity[-1][1] if result.equity else starting_cash,
            "closed": len(closed), "wins": sum(trade.profit > 0 for trade in closed),
            "open": len(result.trades) - len(closed),
            "trades": [_trade_row(trade) for trade in result.trades]}


def _plan(rec: Recommendation, profile: Profile, result: Result) -> dict:
    """What one profile would do with a recommendation."""
    return {"target": rec.target_pct(profile), "stop": profile.stop_pct.get(rec.tier),
            "days": min(rec.horizon_days, profile.max_hold_days),
            "skipped": result.skipped.get(rec.id)}


def _rec_row(rec: Recommendation, bars: dict[str, list[Bar]], rubric: Rubric,
             results: dict[str, Result]) -> dict:
    """Everything the page shows about one recommendation."""
    # The short names on the left are the ones the page's script uses.
    measured = outcome(rec, bars.get(rec.symbol, []), bars.get(MARKET, []))
    return {
        "symbol": rec.symbol, "direction": rec.direction, "score": rec.score,
        "points": rec.points, "confidence": rec.confidence, "risk": rec.risk,
        "vol": rec.daily_vol_pct, "event": rec.event, "days": rec.horizon_days,
        "price": rec.price, "entry": _when(rec.entry), "published": _when(rec.published),
        "title": rec.title, "url": rec.url, "reason": rec.reason, "source": rec.source,
        "blocked": rec.blocked,
        "plan": {name: _plan(rec, profile, results[name])
                 for name, profile in rubric.profiles.items()},
        "outcome": measured and {"move": measured.move_pct, "excess": measured.excess_pct,
                                 "days": measured.days, "complete": measured.complete}}


def dataset(label: str, signals: list[Seen], articles: int, bars: dict[str, list[Bar]],
            rubric: Rubric, config: Config) -> dict:
    """One tab of the page: a set of signals, scored, simulated and compared with luck."""
    # Score every signal, then let each profile trade on the scores.
    recs = recommend(signals, bars, rubric, config)
    starting_cash, borrow_pct = rubric.starting_cash, config.paper.borrow_fee_annual_pct
    results = {name: simulate(recs, bars, profile, rubric, starting_cash, borrow_pct)
               for name, profile in rubric.profiles.items()}

    # What happened after each recommendation, whether or not a profile traded it.
    rows = [_rec_row(rec, bars, rubric, results) for rec in recs]
    usable = [row for row in rows if not row["blocked"]]

    # The same comparison with luck for every call, and for each profile.
    calls = every_call(recs, bars, rubric, borrow_pct)
    accounts = {
        name: _account(result, starting_cash, compare(result.trades, bars, rubric, borrow_pct))
        for name, result in results.items()}
    return {"label": label,
            "calls": {"n": len(calls), "null": compare(calls, bars, rubric, borrow_pct)},
            "articles": articles, "recs": rows, "start": starting_cash, "accounts": accounts,
            "all": _hits(usable),
            "buckets": [_bucket(usable, start, end) for start, end in BUCKETS]}


def page(data: dict) -> str:
    """The finished web page, with its data inside."""
    # Headlines are untrusted, so nothing in them may end the script block.
    text = json.dumps(data, allow_nan=False)
    for char in "<>&\u2028\u2029":
        text = text.replace(char, f"\\u{ord(char):04x}")
    template = (REPO / "src/moonyz/dashboard.html").read_text()
    return template.replace("__DATA__", text)


def write(folder: Path, sets: dict[str, dict], rubric: Rubric, problems: list[str],
          now: datetime) -> Path:
    """Save the page where only this user can read it."""
    path = folder / "dashboard.html"
    path.write_text(page({"made": _when(now), "sets": sets, "problems": problems,
                          "rubric": rubric.model_dump()}))
    os.chmod(path, 0o600)
    return path
