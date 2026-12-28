"""Trains the no-AI reader, tests it month by month, and keeps the finished weights."""
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .history import (
    MARKET,
    Seen,
    _load,
    _save,
    ledger_articles,
    past_articles,
    past_signals,
    research_folder,
)
from .ledger import Ledger
from .models import Signal
from .rubric import Bar
from .textmodel import (
    VERSION,
    Case,
    Reader,
    Weights,
    cases,
    ranking,
    train,
    walk_forward,
)

KINDS = {"opus": "No-AI model, copying Claude", "market": "No-AI model, learned from prices"}


def _path(folder: Path) -> Path:
    return research_folder(folder) / "textmodel.json"


def _seen(calls: list) -> list[Seen]:
    return [(s, c.article, c.seen) for c, s in calls if s]


def learn(folder: Path, teacher: str, bars: dict[str, list[Bar]], now: datetime) -> dict:
    """Test each version on months it had not seen, then train it on everything and save it."""
    found = cases(past_articles(folder, teacher), bars, bars[MARKET])
    signals, _ = past_signals(folder, teacher)
    said = {(s.article_id, s.symbol): s.direction for s, _, _ in signals if s.direction != "neutral"}
    report = {"version": VERSION, "teacher": teacher, "trained": now.isoformat(),
              "cases": len(found), "kinds": {}}
    for kind in KINDS:
        tested = walk_forward(kind, found, said)
        reader = train(kind, found, said)
        report["kinds"][kind] = {
            "reader": asdict(reader), "tested": len(tested),
            "signals": [{"signal": s.model_dump(mode="json"), "article": c.article.id}
                        for c, s, _ in tested if s],
            "checks": _checks(kind, tested, said)}
    _save(_path(folder), report)
    return report


def _checks(kind: str, tested: list, said: dict) -> dict:
    """How well it does what it was trained to do, on months it had not seen."""
    known = [(x, c.beat) for c, _, x in tested if c.beat is not None]
    out = {"price_ranking": ranking(known), "price_n": len(known)}
    if kind == "opus":
        both = [(s.direction, said[k]) for c, s, _ in tested
                if s and (k := (c.article.id, c.symbol)) in said]
        out |= {"claude_calls": sum((c.article.id, c.symbol) in said for c, _, _ in tested),
                "own_calls": sum(s is not None for _, s, _ in tested),
                "shared": len(both), "same_direction": sum(a == b for a, b in both),
                "up_ranking": ranking([(x, said.get((c.article.id, c.symbol)) == "up")
                                       for c, _, x in tested])}
    return out


def tested_signals(folder: Path) -> dict[str, tuple[list[Seen], int]]:
    """The calls made on unseen months, by version."""
    saved = _load(_path(folder))
    if not saved:
        return {}
    articles = {a.id: (a, seen) for a, seen in past_articles(folder, saved["teacher"])}
    out = {}
    for kind, row in saved["kinds"].items():
        out[kind] = ([(Signal(**x["signal"]), *articles[x["article"]]) for x in row["signals"]],
                     row["tested"])
    return out


def live_signals(folder: Path, ledger: Ledger, bars: dict[str, list[Bar]]
                 ) -> dict[str, tuple[list[Seen], int]]:
    """The saved weights applied to news from after they were trained: the only truly fair test."""
    saved = _load(_path(folder))
    if not saved or saved["version"] != VERSION or MARKET not in bars:
        return {}
    fresh = ledger_articles(ledger, datetime.fromisoformat(saved["trained"]))
    found: list[Case] = cases(fresh, bars, bars[MARKET])
    out = {}
    for kind, row in saved["kinds"].items():
        r = row["reader"]
        reader = Reader(r["kind"], Weights(**r["up"]), r["down"] and Weights(**r["down"]),
                        r["bar_up"], r["bar_down"])
        out[kind] = (_seen([(c, reader.call(c)) for c in found]), len(found))
    return out


def describe(report: dict) -> str:
    """The strongest weights in plain text."""
    lines = [f"{report['cases']} article and ticker pairs, read by {report['teacher']}"]
    for kind, row in report["kinds"].items():
        lines += ["", (f"{KINDS[kind]}: tested on {row['tested']} unseen, "
                      f"{len(row['signals'])} calls"), f"  {json.dumps(row['checks'])}"]
        for side in ("up", "down"):
            if weights := row["reader"][side]:
                ranked = sorted(weights["of"].items(), key=lambda kv: -abs(kv[1]))[:12]
                error = weights["errors"]
                lines += [f"  {side}, strongest weights and their standard errors:"]
                lines += [f"    {v:+.2f} (error {error[k]:.2f})  {k}" for k, v in ranked]
    return "\n".join(lines)
