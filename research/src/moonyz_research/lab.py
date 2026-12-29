"""Trains the no-AI reader, tests it month by month, and keeps the finished weights."""
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from moonyz.config import Config
from moonyz.ledger import Ledger
from moonyz.models import Signal
from moonyz.prices import MARKET
from moonyz.rubric import Bar, Rubric, Seen
from moonyz.universe import universe

from . import delay
from .archive import saved_filings
from .history import (
    _load,
    _save,
    ledger_articles,
    next_run,
    past_articles,
    past_signals,
    replays,
    research_folder,
)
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


def _claude_calls(folder: Path, teacher: str) -> dict[tuple[str, str], str]:
    """The direction Claude gave, by article and ticker."""
    signals, _ = past_signals(folder, teacher)
    return {(signal.article_id, signal.symbol): signal.direction for signal, _, _ in signals
            if signal.direction != "neutral"}


def _train_and_test(kind: str, history: list[Case], said: dict) -> dict:
    """Everything worth keeping about one version of the model."""
    tested = walk_forward(kind, history, said)
    reader = train(kind, history, said)
    signals = [{"signal": signal.model_dump(mode="json"), "article": case.article.id}
               for case, signal, _ in tested if signal]
    return {"reader": asdict(reader), "tested": len(tested), "signals": signals,
            "checks": _checks(kind, tested, said)}


def learn(folder: Path, teacher: str, bars: dict[str, list[Bar]], now: datetime) -> dict:
    """Test each version on months it had not seen, then train it on everything and save it."""
    history = cases(past_articles(folder, teacher), bars, bars[MARKET])
    said = _claude_calls(folder, teacher)
    report = {"version": VERSION, "teacher": teacher, "trained": now.isoformat(),
              "cases": len(history),
              "kinds": {kind: _train_and_test(kind, history, said) for kind in KINDS}}
    _save(_path(folder), report)
    return report


def _checks(kind: str, tested: list, said: dict) -> dict:
    """How well it does what it was trained to do, on months it had not seen."""
    # Does a higher chance really go with beating the market?
    known = [(chance, case.beat) for case, _, chance in tested if case.beat is not None]
    checks = {"price_ranking": ranking(known), "price_n": len(known)}
    if kind != "opus":
        return checks

    # For the version that copies Claude: how often do the two agree?
    keys = [(case.article.id, case.symbol) for case, _, _ in tested]
    both = [(signal.direction, said[key]) for key, (_, signal, _) in zip(keys, tested, strict=True)
            if signal and key in said]
    said_up = [(chance, said.get(key) == "up")
               for key, (_, _, chance) in zip(keys, tested, strict=True)]
    return checks | {
        "claude_calls": sum(key in said for key in keys),
        "own_calls": sum(signal is not None for _, signal, _ in tested),
        "shared": len(both), "same_direction": sum(own == claude for own, claude in both),
        "up_ranking": ranking(said_up)}


def tested_signals(folder: Path) -> dict[str, tuple[list[Seen], int]]:
    """The calls made on unseen months, by version."""
    saved = _load(_path(folder))
    if not saved:
        return {}
    # Only the article's ID was saved with each call, so look up the rest.
    articles = {article.id: (article, seen)
                for article, seen in past_articles(folder, saved["teacher"])}

    def calls(result: dict) -> list[Seen]:
        return [(Signal(**call["signal"]), *articles[call["article"]])
                for call in result["signals"]]
    return {kind: (calls(result), result["tested"]) for kind, result in saved["kinds"].items()}


def _reader(saved: dict) -> Reader:
    """A trained model as it was saved."""
    return Reader(saved["kind"], Weights(**saved["up"]), saved["down"] and Weights(**saved["down"]),
                  saved["bar_up"], saved["bar_down"])


def live_signals(folder: Path, ledger: Ledger, bars: dict[str, list[Bar]]
                 ) -> dict[str, tuple[list[Seen], int]]:
    """The saved weights applied to news from after they were trained: the only truly fair test."""
    saved = _load(_path(folder))
    if not saved or saved["version"] != VERSION or MARKET not in bars:
        return {}
    # Only news from after the training counts.
    fresh = ledger_articles(ledger, datetime.fromisoformat(saved["trained"]))
    new_cases = cases(fresh, bars, bars[MARKET])

    def calls(reader: Reader) -> list[Seen]:
        answers = [(reader.call(case), case.article, case.seen) for case in new_cases]
        return [answer for answer in answers if answer[0]]
    return {kind: (calls(_reader(result["reader"])), len(new_cases))
            for kind, result in saved["kinds"].items()}


def _weight_lines(side: str, weights: dict | None) -> list[str]:
    """The twelve variables that count most, for one side of a model."""
    if not weights:
        return []
    errors = weights["errors"]
    strongest = sorted(weights["of"].items(), key=lambda item: -abs(item[1]))[:12]
    return [f"  {side}, strongest weights and their standard errors:",
            *(f"    {weight:+.2f} (error {errors[name]:.2f})  {name}"
              for name, weight in strongest)]


def describe(report: dict) -> str:
    """The strongest weights in plain text."""
    lines = [f"{report['cases']} article and ticker pairs, read by {report['teacher']}"]
    for kind, result in report["kinds"].items():
        lines += ["", (f"{KINDS[kind]}: tested on {result['tested']} unseen, "
                      f"{len(result['signals'])} calls"), f"  {json.dumps(result['checks'])}",
                  *_weight_lines("up", result["reader"]["up"]),
                  *_weight_lines("down", result["reader"]["down"])]
    return "\n".join(lines)


def _call(signal: Signal, published: datetime, seen: datetime,
          bars: dict[str, list[Bar]]) -> delay.Call | None:
    """A reader's opinion with the hour it could first be traded, or None if it never could."""
    listing, series = universe().get(signal.symbol), bars.get(signal.symbol, [])
    entry = next((bar.start for bar in series if bar.start >= seen), None)
    if signal.direction == "neutral" or not entry or listing.tier not in ("large", "small"):
        return None
    return delay.Call(signal.symbol, listing.tier, signal.direction, published, entry)


def _claude_readers(folder: Path, bars: dict[str, list[Bar]]) -> dict[str, list[delay.Call]]:
    """The saved calls of every Claude model that has replayed past news."""
    readers = {}
    for model in replays(folder):
        calls = [_call(signal, article.published, seen, bars)
                 for signal, article, seen in past_signals(folder, model)[0]]
        readers[f"Claude ({model})"] = [call for call in calls if call]
    return readers


def _case_call(case: Case, direction: str) -> delay.Call:
    tier = "small" if "small company" in case.answers else "large"
    return delay.Call(case.symbol, tier, direction, case.article.published, case.entry)


def _tested_calls(kind: str, history: list[Case], said: dict) -> list[delay.Call]:
    """The calls of a no-AI model, each month by a version trained only on earlier months."""
    return [_case_call(case, signal.direction)
            for case, signal, _ in walk_forward(kind, history, said) if signal]


def _jump_calls(history: list[Case]) -> list[delay.Call]:
    """No reader at all: follow every big reaction, whichever way it went."""
    jumps = [(case, case.answers.get("price jump on the news", 0.0)) for case in history]
    return [_case_call(case, "up" if jump > 0 else "down") for case, jump in jumps
            if abs(jump) >= delay.BIG_JUMP]


def delay_report(folder: Path, teacher: str, bars: dict[str, list[Bar]],
                 outside: dict[str, list[Bar]], rubric: Rubric, config: Config
                 ) -> tuple[list[dict], list[dict]]:
    """How much of the move each reader would still catch after waiting longer."""
    # Every saved filing with hourly prices, for the readers that do not need Claude.
    first = min(bar.start for bar in bars[MARKET])
    filings = [(filing, next_run(filing.published)) for filing in saved_filings(folder)
               if filing.published >= first]
    history = cases(filings, bars, bars[MARKET])
    replayed = cases(past_articles(folder, teacher), bars, bars[MARKET])

    # Claude never sees prices, so its calls can be followed from before the news. The others use
    # the price up to our entry, and would get credit for a jump they had already seen.
    late = tuple(delay.WAITS)
    readers = {name: (calls, delay.STARTS) for name, calls in _claude_readers(folder, bars).items()}
    readers |= {
        KINDS["opus"]: (_tested_calls("opus", replayed, _claude_calls(folder, teacher)), late),
        KINDS["market"]: (_tested_calls("market", history, {}), late),
        "No reader, follow big jumps": (_jump_calls(history), late),
        "No reader, always buy": ([_case_call(case, "up") for case in history], delay.STARTS)}

    # Follow every call through the prices.
    market = {bar.start: bar for bar in bars[MARKET]}
    borrow = config.paper.borrow_fee_annual_pct

    def paths(calls: list[delay.Call]) -> list[delay.Path]:
        followed = [delay.path(call, bars[call.symbol], market, rubric, borrow) for call in calls]
        return [path for path in followed if path]
    sections = delay.report({name: (paths(calls), starts)
                             for name, (calls, starts) in readers.items()})

    # Only readers that did not use the price can be followed from soon after the news.
    market_outside = {bar.start: bar for bar in outside.get(MARKET, [])}

    def early(calls: list[delay.Call]) -> list[delay.Early]:
        moves = [delay.early(call, bars[call.symbol], outside.get(call.symbol, []), market,
                             market_outside) for call in calls]
        return [move for move in moves if move]
    early_sections = delay.early_report({name: early(calls) for name, (calls, starts)
                                         in readers.items() if starts == delay.STARTS})

    # Keep the numbers.
    saved = [section | {"rows": [asdict(row) for row in section["rows"]]} for section in sections]
    saved_early = [section | {name: asdict(section[name]) for name in ("share_done", "gain")}
                   for section in early_sections]
    _save(research_folder(folder) / "delay.json", {"sections": saved, "early": saved_early})
    return sections, early_sections
