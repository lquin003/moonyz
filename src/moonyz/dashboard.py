"""Scores signals, runs the simulations and writes one self-contained private web page."""
import json
import os
from datetime import datetime
from pathlib import Path

from .config import REPO, Config
from .history import MARKET, Seen
from .market import NY
from .null import compare
from .rubric import Bar, Recommendation, Rubric, score
from .simulate import Result, every_call, outcome, simulate, wilson

BUCKETS = ((0, 45), (45, 65), (65, 101))


def recommend(signals: list[Seen], bars: dict[str, list[Bar]], rubric: Rubric,
              config: Config) -> list[Recommendation]:
    recs = [score(s, a, seen, bars.get(s.symbol, []), rubric, config.limits.max_news_age_hours)
            for s, a, seen in signals]
    return sorted(recs, key=lambda r: (r.seen, r.id), reverse=True)


def _when(value: datetime | None) -> str | None:
    return value and value.astimezone(NY).strftime("%b %d, %H:%M")


def _hits(rows: list[dict]) -> dict:
    done = [r["outcome"] for r in rows if r["outcome"]]
    hits = sum(o["excess"] > 0 for o in done)
    low, high = wilson(hits, len(done))
    return {"n": len(done), "hits": hits, "low": low, "high": high,
            "excess": sum(o["excess"] for o in done) / len(done) if done else None,
            "unfinished": sum(not o["complete"] for o in done)}


def _account(result: Result, start: float, null: dict) -> dict:
    closed = [t for t in result.trades if t.closed]
    return {"null": null, "equity": result.equity, "value": result.equity[-1][1] if result.equity else start,
            "closed": len(closed), "wins": sum(t.profit > 0 for t in closed),
            "open": len(result.trades) - len(closed),
            "trades": [{"symbol": t.rec.symbol, "side": t.side, "usd": t.usd,
                        "opened": _when(t.opened), "closed": _when(t.closed),
                        "entry": t.entry_price, "exit": t.exit_price, "change": t.change_pct,
                        "profit": t.profit, "why": t.why, "score": t.rec.score}
                       for t in result.trades]}


def dataset(label: str, signals: list[Seen], articles: int, bars: dict[str, list[Bar]], rubric: Rubric,
            config: Config) -> dict:
    recs = recommend(signals, bars, rubric, config)
    start, borrow = rubric.starting_cash, config.paper.borrow_fee_annual_pct
    runs = {name: simulate(recs, bars, p, rubric, start, borrow)
            for name, p in rubric.profiles.items()}
    rows = []
    for r in recs:
        o = outcome(r, bars.get(r.symbol, []), bars.get(MARKET, []))
        rows.append({
            "symbol": r.symbol, "direction": r.direction, "score": r.score, "points": r.points,
            "confidence": r.confidence, "risk": r.risk, "vol": r.daily_vol_pct, "event": r.event,
            "days": r.horizon_days, "price": r.price, "entry": _when(r.entry),
            "published": _when(r.published), "title": r.title, "url": r.url, "reason": r.reason,
            "source": r.source, "blocked": r.blocked,
            "plan": {n: {"target": r.target_pct(p), "stop": p.stop_pct.get(r.tier),
                         "days": min(r.horizon_days, p.max_hold_days),
                         "skipped": runs[n].skipped.get(r.id)}
                     for n, p in rubric.profiles.items()},
            "outcome": o and {"move": o.move_pct, "excess": o.excess_pct, "days": o.days,
                              "complete": o.complete}})
    usable = [r for r in rows if not r["blocked"]]
    calls = every_call(recs, bars, rubric, borrow)
    return {"label": label, "calls": {"n": len(calls), "null": compare(calls, bars, rubric, borrow)},
            "articles": articles, "recs": rows, "start": start,
            "accounts": {
                n: _account(r, start, compare(r.trades, bars, rubric, borrow))
                for n, r in runs.items()},
            "all": _hits(usable),
            "buckets": [{"from": a, "to": min(b - 1, 100), **_hits(
                [r for r in usable if a <= r["score"] < b])} for a, b in BUCKETS]}


def page(data: dict) -> str:
    # Headlines are untrusted, so nothing in them may end the script block.
    text = json.dumps(data, allow_nan=False)
    for char in "<>&\u2028\u2029":
        text = text.replace(char, f"\\u{ord(char):04x}")
    template = (REPO / "src/moonyz/dashboard.html").read_text()
    return template.replace("__DATA__", text)


def write(folder: Path, sets: dict[str, dict], rubric: Rubric, problems: list[str],
          now: datetime) -> Path:
    path = folder / "dashboard.html"
    path.write_text(page({"made": _when(now), "sets": sets, "problems": problems,
                          "rubric": rubric.model_dump()}))
    os.chmod(path, 0o600)
    return path
