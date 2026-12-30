"""Does the no-AI model earn more if it trades only some filings? See DIRECTION.md, steps 1 and 2.

Only filings from before the development period are used, and no Claude. The chances come from
`context`, where every year was judged by a model that learned from the years before it.

THE MODELS

    p     chance of beating the market, from the logistic regression in context_lab.py
    size  how far the stock is expected to move, in percent, whichever way

    size = k * (exp(a0 + sum(a*V)) - 1)      a ridge regression on ln(1 + |move|)

    V     the variables of the article and the company, and how far the stock usually moved on its
          last results
    k     makes the average predicted size equal the real one, on the filings learned from

    confidence     = |2p - 1|
    expected gain  = |2p - 1| * size         what a trade earns on average if p and size are right

THE RULES, fixed before the first run

    every filing
    surest 50%, 25%, 10%        the filings with the highest confidence
    best 50%, 25%, 10%          the filings with the highest expected gain
    gain above costs            expected gain above the assumed costs

A share needs a cutoff that is known on the day, so it comes from the filings of earlier years.
The rule is chosen on 2021 to 2023 and confirmed on 2024 to August 2025.
"""
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from moonyz.rubric import load_rubric

from . import context, context_lab, direction_lab
from .delay import Estimate, estimate
from .direction import Reaction, around
from .history import _load, _save, research_folder

VERSIONS = ("article", "article + mood", "article + three scores")
SHARES = (0.5, 0.25, 0.1)
CHOOSE, CONFIRM = range(2021, 2024), range(2024, 2026)
FEWEST = 100        # trades a rule needs before it can be chosen
SHRINK = 30.0       # as in textmodel.py
LAST_RESULTS = 4
BINS = 5            # groups of equal size, from least to most sure
EVERY, ABOVE_COSTS = "every filing", "gain above costs"


@dataclass(frozen=True)
class Judged:
    """One older filing with what the models said about it before it came out."""

    reaction: Reaction
    chance: float
    size: float

    @property
    def confidence(self) -> float:
        return abs(2 * self.chance - 1)

    @property
    def gain(self) -> float:
        return self.confidence * self.size

    @property
    def year(self) -> int:
        return direction_lab._day(self.reaction.article).year


# How far the stock will move.
def usual_sizes(reactions: list[Reaction]) -> dict[str, dict[str, float]]:
    """How far each stock moved on its last results that were known. `reactions` are oldest first."""
    earlier, found = defaultdict(list), {}
    for one in reactions:
        known = context._known(earlier[one.symbol], around(one.article.published)[0])
        sizes = [abs(past.move) for past in known[-LAST_RESULTS:]]
        found[one.article.id] = {"usual size on results": float(np.log1p(fmean(sizes)))} \
            if sizes else {"no known results": 1.0}
        if context._is_results(one):
            earlier[one.symbol].append(one)
    return found


def _matrix(rows: list[dict[str, float]], names: list[str]) -> np.ndarray:
    return np.array([[row.get(name, 0.0) for name in names] for row in rows])


def predict_sizes(rows: list[dict[str, float]], sizes: list[float],
                  judged: list[dict[str, float]]) -> list[float]:
    """Learn the size of the move from some filings, and predict it for others."""
    # Every variable is put on the same scale, so shrinkage treats them alike.
    names = sorted({name for row in rows for name in row})
    learned, target = _matrix(rows, names), np.log1p(np.array(sizes))
    middle, spread = learned.mean(axis=0), learned.std(axis=0)
    spread[spread == 0] = 1.0
    scaled = (learned - middle) / spread

    # The weights of a ridge regression, in one step.
    weights = np.linalg.solve(scaled.T @ scaled + SHRINK * np.eye(len(names)),
                              scaled.T @ (target - target.mean()))

    def raw(values: np.ndarray) -> np.ndarray:
        return np.expm1(np.clip(target.mean() + values @ weights, 0.0, target.max()))
    factor = np.sum(sizes) / np.sum(raw(scaled))
    return (factor * raw((_matrix(judged, names) - middle) / spread)).tolist()


def sizes_by_year(past: list[Reaction], rows: dict[str, dict[str, float]]) -> dict[str, float]:
    """The predicted size of every older filing, by a model that learned from earlier years only."""
    found = {}
    for year in context_lab.YEARS:
        learned, judged = context_lab._year(past, year)
        predicted = predict_sizes([rows[one.article.id] for one in learned],
                                  [abs(one.move) for one in learned],
                                  [rows[one.article.id] for one in judged])
        found |= {one.article.id: size for one, size in zip(judged, predicted, strict=True)}
    return found


# Which filings to trade.
Rule = Callable[[Judged, list[Judged]], bool]


def _top(measure: Callable[[Judged], float], share: float) -> Rule:
    """The filings above a cutoff that this share of the earlier filings reached."""
    cutoffs: dict[int, float] = {}

    def chosen(one: Judged, everything: list[Judged]) -> bool:
        if one.year not in cutoffs:
            before = [measure(other) for other in everything if other.year < one.year]
            cutoffs[one.year] = float(np.quantile(before, 1 - share))
        return measure(one) >= cutoffs[one.year]
    return chosen


def rules(costs: float) -> dict[str, Rule]:
    """Fresh rules, because each remembers the cutoffs of the filings it was used on."""
    return ({EVERY: lambda one, everything: True}
            | {f"surest {share:.0%}": _top(lambda one: one.confidence, share) for share in SHARES}
            | {f"best {share:.0%}": _top(lambda one: one.gain, share) for share in SHARES}
            | {ABOVE_COSTS: lambda one, everything: one.gain > costs})


def _grade(trades: list[Judged], measure: Callable[[float, float], float]) -> Estimate | None:
    return estimate([measure(one.chance, one.reaction.move) for one in trades],
                    [one.reaction.week for one in trades]) if trades else None


def results(judged: list[Judged], tier: str, years: range) -> dict[str, dict]:
    """Every rule graded on the filings of some years."""
    measures = context_lab._measures(tier)
    costs = 2 * load_rubric().costs.side_pct[tier]

    def one_rule(rule: Rule) -> dict:
        trades = [one for one in judged if one.year in years and rule(one, judged)]
        return {"trades": len(trades)} | {name: _grade(trades, measure)
                                          for name, measure in measures.items()}
    return {name: one_rule(rule) for name, rule in rules(costs).items()}


def choose(graded: dict[tuple[str, str], dict]) -> tuple[str, str] | None:
    """The version and rule whose result after costs has the highest lower margin."""
    usable = {key: row["after costs"] for key, row in graded.items() if row["trades"] >= FEWEST}
    return max(usable, key=lambda key: usable[key].mean - usable[key].margin) if usable else None


def bins(judged: list[Judged], tier: str, years: range) -> list[dict]:
    """Accuracy, and predicted and real sizes, from the least to the most sure fifth."""
    known = [one for one in judged if one.year in years]
    accuracy = context_lab._measures(tier)["accuracy"]

    def group(number: int, measure: Callable[[Judged], float]) -> list[Judged]:
        ordered = sorted(known, key=measure)
        start, end = (len(ordered) * edge // BINS for edge in (number, number + 1))
        return ordered[start:end]

    def one(number: int) -> dict:
        sure, large = (group(number, measure) for measure in (lambda one: one.confidence,
                                                              lambda one: one.size))
        return {"accuracy": asdict(_grade(sure, accuracy)),
                "promised": 50 + 50 * fmean(one.confidence for one in sure),
                "size predicted": fmean(one.size for one in large),
                "size real": fmean(abs(one.reaction.move) for one in large)}
    return [one(number) for number in range(BINS)]


def test(folder: Path, tier: str) -> str:
    """Choose a rule on the first years and confirm it on the later ones."""
    saved = _load(research_folder(folder) / "direction-context.json")
    if not saved:
        raise RuntimeError("no saved results: run moonyz-research context")
    past, _ = direction_lab.periods(folder)

    # The variables that say something about size, and the predicted sizes.
    known, usual = context_lab.variables(past, folder), usual_sizes(past)
    rows = {key: found["article + company"] | usual[key] for key, found in known.items()}
    sizes = sizes_by_year(past, rows)
    judged = {version: [Judged(one, saved["older chances"][version][one.article.id],
                               sizes[one.article.id])
                        for one in past if one.tier == tier and one.article.id in sizes]
              for version in VERSIONS}

    # Every version with every rule, on both stretches of time.
    graded = {years: {(version, rule): row for version in VERSIONS
                      for rule, row in results(judged[version], tier, years).items()}
              for years in (CHOOSE, CONFIRM)}
    chosen = choose(graded[CHOOSE])

    # Saved for the charts.
    whole = range(CHOOSE.start, CONFIRM.stop)
    _save(research_folder(folder) / f"direction-select-{tier}.json", {
        "chosen": chosen, "rows": [
            {"version": version, "rule": rule, "part": part, "trades": row["trades"]}
            | {name: row[name] and asdict(row[name]) for name in ("accuracy", "after costs")}
            for part, years in (("choose", CHOOSE), ("confirm", CONFIRM))
            for (version, rule), row in graded[years].items()],
        "bins": {version: bins(judged[version], tier, whole) for version in VERSIONS}})
    return describe(tier, graded, chosen, judged[VERSIONS[0]])


def describe(tier: str, graded: dict[range, dict], chosen: tuple[str, str] | None,
             judged: list[Judged]) -> str:
    """The results as text."""
    cell = context_lab._cell
    real = [abs(one.reaction.move) for one in judged]
    match = np.corrcoef(np.argsort(np.argsort([one.size for one in judged])),
                        np.argsort(np.argsort(real)))[0, 1]

    def line(key: tuple[str, str]) -> str:
        parts = [f"{row['trades']:>6}{cell(row['accuracy']):>13}{cell(row['after costs'], 2):>14}"
                 for row in (graded[CHOOSE][key], graded[CONFIRM][key])]
        return f"{key[0]:<24}{key[1]:<18}{''.join(parts)}{'   <- chosen' if key == chosen else ''}"
    return "\n".join([
        f"{tier} companies, whole reaction. After costs: percent per trade.",
        f"Predicted and real size of the move agree in rank by {match:.2f} (1 is perfect).", "",
        f"{'':<42}{'2021 to 2023 (choose)':>33}{'2024 to Aug 2025 (confirm)':>33}",
        *(line(key) for key in product(VERSIONS, rules(0.0)))])
