"""Does knowing what analysts expected help the no-AI model? See expectations.py and DIRECTION.md.

Only large companies' filings with results, from before the development period, and no Claude. Everything
here was fixed on 2026-12-29, before the first run.

TWO TARGETS, both compared with the market

    drift     from the open after the news to the close of the tenth trading day. The main target,
              because the bot could trade it in regular hours
    reaction  from the last close before the news to the next open. Mostly over before we can trade

FOUR VERSIONS, each a logistic regression as in context_lab.py. E holds the forecasts, the surprise and
its products

    article                                  z = b0 + sum(b*A)
    expectations only                        z = b0 + sum(e*E)
    article + expectations                   z = b0 + sum(b*A) + sum(e*E)
    article + three scores + expectations    the same with the scores of context_lab.py

Every year is judged by a model that learned from the years before it, up to three weeks before it
starts, so that no result learned from was still open.

A VERSION PASSES if, on 2021 to 2023 and again on 2024 to August 2025, on the drift,
    - it is right more often than `article` on the same filings, by more than the margin, and
    - it earns more than zero on average after the assumed costs.

ADDED AFTER THE FIRST RUN, so only a hint and never a pass: `known before the news` uses the forecasts
without the surprise. If it called the reaction, a trade could be made before the news.

STRADDLES, second version: the size model of confident_lab.py with the forecasts from before the news. The
rules stay the same.

Calls that reach break-even after correcting the confidence (confident_lab.py) are shown as well, but do
not decide.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from statistics import fmean

from moonyz.prices import MARKET

from . import confident_lab, context_lab, direction, direction_lab, expectations, options
from .confident_lab import TIER, corrected, results_filings
from .context_lab import ARTICLE, MORE_SCORES
from .delay import HOLD, Estimate, estimate
from .direction import Days, Reaction, around
from .history import _save, research_folder
from .select_lab import CHOOSE, CONFIRM, Judged

GAP = timedelta(days=21)     # longer than ten trading days, even with holidays
DRIFT, REACTION = "drift", "reaction"
ONLY, WITH, ALL = "expectations only", "article + expectations", "article + three scores + expectations"
VERSIONS = (ARTICLE, ONLY, WITH, ALL)
EARLY = "known before the news"      # added later, see above
SHOWN = (*VERSIONS, EARLY)
PARTS = {"choose": CHOOSE, "confirm": CONFIRM}
Chances = dict[str, float]


# The targets.
def drift(reaction: Reaction, prices: dict[str, Days], sessions: list[date]) -> float | None:
    """The move from the open after the news to the close of the tenth day, against the market."""
    first = around(reaction.article.published)[1]
    own, market = prices[reaction.symbol], prices[MARKET]
    days = [day for day in sessions if day >= first][:HOLD]
    if len(days) < HOLD or not {days[0], days[-1]} <= own.keys():
        return None

    def moved(series: Days) -> float:
        return series[days[-1]][1] / series[days[0]][0]
    return (moved(own) - moved(market)) * 100


# Learning.
def _split(filings: list[Reaction], year: int) -> tuple[list[Reaction], list[Reaction]]:
    """The filings whose results were known before a year, and those in it."""
    days = [(direction_lab._day(one.article), one) for one in filings]
    return ([one for day, one in days if day < date(year, 1, 1) - GAP],
            [one for day, one in days if day.year == year])


def judge(targets: dict[str, list[Reaction]], sets: dict[str, dict[str, context_lab.Variables]]
          ) -> dict[tuple[str, str], Chances]:
    """The chances of beating the market from every version, by target and version."""
    # Each set replaces the article's variables, so the training of context_lab.py can be used.
    names = list(product(targets, sets, context_lab.YEARS))
    jobs = [context_lab._job(MORE_SCORES if version == ALL else ARTICLE,
                             *_split(targets[target], year), sets[version])
            for target, version, year in names]
    with ProcessPoolExecutor(context_lab.WORKERS) as pool:
        judged = list(pool.map(context_lab._train_and_judge, jobs))
    found = {(target, version): {} for target, version, _ in names}
    for (target, version, _), (chances, _) in zip(names, judged, strict=True):
        found[target, version] |= chances
    return found


# Grading.
def _average(values: list[float], filings: list[Reaction], target: str) -> Estimate | None:
    """An average with its margin. Drifts of ten days overlap, so a whole month counts as related."""
    groups = [direction_lab._day(one.article).replace(day=1) if target == DRIFT else one.week
              for one in filings]
    return estimate(values, groups) if values else None


def grade(filings: list[Reaction], target: str, chances: Chances, article: Chances) -> dict:
    """One version on the filings of one stretch of time."""
    measures = context_lab._measures(TIER)

    def average(name: str, chosen: list[Reaction]) -> Estimate | None:
        return _average([measures[name](chances[one.article.id], one.move) for one in chosen],
                        chosen, target)
    gained = [100 * (direction.right(chances[one.article.id], one.move)
                     - direction.right(article[one.article.id], one.move)) for one in filings]
    return {"filings": len(filings), "accuracy": average("accuracy", filings),
            "gained": _average(gained, filings, target),
            "after costs": average("after costs", filings)}


def break_even(filings: list[Reaction]) -> float:
    """The chance of being right that covers the costs, if right and wrong calls move equally far."""
    costs = context_lab._measures(TIER)["after costs"](1.0, 0.0)
    return 0.5 - 0.5 * costs / fmean(abs(one.move) for one in filings)


def sure(filings: list[Reaction], target: str, chances: Chances) -> dict[str, dict]:
    """Only the calls that reach break-even once the confidence is corrected, by stretch of time."""
    calls, _ = corrected([Judged(one, chances[one.article.id], 0.0) for one in filings])
    bar = break_even([one for one in filings if direction_lab._day(one.article).year < CHOOSE.start])

    def part(years: range) -> dict:
        chosen = [one for one in calls if one.year in years and max(one.chance, 1 - one.chance) >= bar]
        measure = context_lab._measures(TIER)["after costs"]
        return {"trades": len(chosen), "bar": bar, "after costs": _average(
            [measure(one.chance, one.reaction.move) for one in chosen],
            [one.reaction for one in chosen], target)}
    return {name: part(years) for name, years in PARTS.items()}


def passes(rows: dict[str, dict]) -> bool:
    """Whether one version holds up on both stretches of time."""
    return all(row["gained"].mean > row["gained"].margin and row["after costs"].mean > 0
               for row in rows.values())


# The whole test.
def variable_sets(known: dict[str, context_lab.Variables], before: dict[str, dict],
                  surprises: dict[str, dict]) -> dict[str, dict[str, context_lab.Variables]]:
    """The variables of each version, under the name of the article's variables."""
    expected = {key: before[key] | expectations.with_products(
        surprises[key], known[key][ARTICLE], known[key][context_lab.COMPANY]) for key in before}
    joined = {key: known[key] | {ARTICLE: known[key][ARTICLE] | expected[key]} for key in expected}
    return {ARTICLE: {key: known[key] for key in expected},
            ONLY: {key: {ARTICLE: found} for key, found in expected.items()},
            WITH: joined, ALL: joined,
            EARLY: {key: {ARTICLE: found} for key, found in before.items()}}


def straddles(folder: Path, results: list[Reaction], known: dict[str, context_lab.Variables],
              before: dict[str, dict]) -> str:
    """The straddles of confident_lab.py, with a size model that also knows the forecasts."""
    sizes = confident_lab.sizes_before_news(results, known, before)
    bought = options.saved_straddles(folder, confident_lab.tradable(results))
    offers = [confident_lab.Offer(one, bought[one.article.id], sizes[one.article.id],
                                  direction_lab._day(one.article).year)
              for one in results if one.article.id in bought]
    graded = [confident_lab.straddle_results(offers, years) for years in PARTS.values()]
    cell = context_lab._cell
    lines = [f"{rule:<39}" + "".join(f"{part[rule]['trades']:>8}{cell(part[rule]['gain']):>15}"
                                     for part in graded) for rule in graded[0]]
    match, _ = confident_lab._rank_match(offers)
    return "\n".join(["STRADDLES, with forecasts in the size model: trades, and percent of the price paid",
                      *lines, f"Agreement in rank with the real size: {match:.2f}"])


def test(folder: Path) -> str:
    # The filings, their variables and both targets.
    results, prices = results_filings(folder), direction_lab.daily_prices(folder)
    before, surprises = expectations.variables(results, expectations.load(folder), prices)
    past, _ = direction_lab.periods(folder)
    known = context_lab.variables(past, folder)
    sessions = sorted(prices[MARKET])
    drifts = {one.article.id: drift(one, prices, sessions) for one in results}
    targets = {DRIFT: [replace(one, move=drifts[one.article.id]) for one in results
                       if drifts[one.article.id] is not None], REACTION: results}

    # Every version on both targets and both stretches of time.
    chances = judge(targets, variable_sets(known, before, surprises))
    judged = {target: [one for one in filings
                       if direction_lab._day(one.article).year in context_lab.YEARS]
              for target, filings in targets.items()}

    def rows(target: str, version: str) -> dict[str, dict]:
        return {part: grade([one for one in judged[target]
                             if direction_lab._day(one.article).year in years], target,
                            chances[target, version], chances[target, ARTICLE])
                for part, years in PARTS.items()}
    graded = {key: rows(*key) for key in chances}
    confident = {key: sure(judged[key[0]], key[0], found) for key, found in chances.items()}
    passed = [version for version in VERSIONS[1:] if passes(graded[DRIFT, version])]

    # Saved, and shown with what was left out.
    _save(research_folder(folder) / "direction-expectations.json", {
        "passed": passed, "rows": [
            {"target": target, "version": version, "part": part, "filings": row["filings"]}
            | {name: asdict(row[name]) for name in ("accuracy", "gained", "after costs")}
            for (target, version), parts in graded.items() for part, row in parts.items()]})
    return "\n".join([
        expectations.coverage(results, before, surprises), "",
        (f"{len(results)} filings with results. Left out of the drift because a price was missing: "
         f"{len(results) - len(targets[DRIFT])}."),
        describe(graded, confident), "", straddles(folder, results, known, before), "",
        f"Passed: {', '.join(passed) if passed else 'none'}"])


def describe(graded: dict, confident: dict) -> str:
    """The results as text."""
    cell = context_lab._cell

    def line(target: str, version: str) -> str:
        cells = [f"{cell(row['accuracy']):>13}{cell(row['gained']):>13}"
                 f"{cell(row['after costs'], 2):>14}" for row in graded[target, version].values()]
        return f"{version:<39}{''.join(cells)}"

    def sure_line(target: str, version: str) -> str:
        cells = [f"{row['trades']:>26}{cell(row['after costs'], 2):>14}"
                 for row in confident[target, version].values()]
        return f"{version:<39}{''.join(cells)}"

    def section(target: str) -> list[str]:
        counts = [row["filings"] for row in graded[target, ARTICLE].values()]
        bar = confident[target, ARTICLE]["choose"]["bar"]
        return ["", (f"{target.upper()}: 2021 to 2023 ({counts[0]} filings) on the left, 2024 to August "
                     f"2025 ({counts[1]}) on the right"),
                f"{'version':<39}" + 2 * f"{'accuracy':>13}{'vs article':>13}{'after costs':>14}",
                *(line(target, version) for version in SHOWN),
                f"Only calls at least {bar:.1%} sure after correction: trades, and result after costs",
                *(sure_line(target, version) for version in SHOWN)]
    return "\n".join([*section(DRIFT), *section(REACTION)])
