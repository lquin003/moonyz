"""Does context help the no-AI model? Trains it with and without, and grades it. See DIRECTION.md.

Two tests, both without Claude and without the final test period:
- older filings, one year at a time, each judged by a model trained only on the years before it. Many
  filings, but only the whole reaction can be scored
- the development filings, where the part that could be traded can be scored too

Two versions sum up the context in scores, one each for the company, for the market and world, and in
the last version for the mood. They join the article's variables, with the product of the first two, which counts only when both speak.

THE MODELS

Every version is a logistic regression. textmodel.py explains its parts. For one filing:

    chance of beating the market = 1 / (1 + exp(-z))

    A   variables from the article's text              (textmodel.read)
    C   variables about the company                    (context.company)
    W   variables about the market and the world       (context.surroundings)
    M   variables about the mood: short interest, news sentiment and peers
    P   ten products of two variables, such as interest rates rising x bank    (context.PAIRS)

    article               z = b0 + sum(b*A)
    company only          z = b0 + sum(c*C)
    world only            z = b0 + sum(w*W)
    article + company     z = b0 + sum(b*A) + sum(c*C)
    article + world       z = b0 + sum(b*A) + sum(w*W)
    everything            z = b0 + sum(b*A) + sum(c*C) + sum(w*W) + sum(p*P)
    article + two scores  z = b0 + sum(b*A) + g1*SC + g2*SW + g3*SC*SW
    mood only             z = b0 + sum(m*M)
    article + mood        z = b0 + sum(b*A) + sum(m*M)
    everything + mood     z = b0 + sum(b*A) + sum(c*C) + sum(w*W) + sum(p*P) + sum(m*M)
    article + three scores  z = b0 + sum(b*A) + g1*SC + g2*SW + g3*SC*SW + g4*SM

    SC, SW and SM are the z of "company only", "world only" and "mood only". For the filings learned from, they come
    from models that did not see that filing (`one_score`).

Outcome   1 if the stock beat the market from the last close before the filing to the next open.
Fitting   the weights that maximize log-likelihood - (SHRINK / 2) * sum(weight^2), with every
          variable divided by its standard deviation first and b0 left out of the penalty (ridge).
Margins   95%, as 1.96 standard errors. Filings of one week count as related (clustered by week).
          "vs article" is the average difference on the same filings, so it is a paired comparison.
Claude    is not a regression: its chance is the number it answered after reading the article.
"""
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta
from functools import partial
from itertools import product
from pathlib import Path

from moonyz.prices import MARKET
from moonyz.rubric import Bar, load_rubric
from moonyz.universe import universe

from . import context, direction, direction_lab
from .delay import Estimate, estimate
from .direction import Reaction, around
from .history import _load, _save, research_folder
from .textmodel import Weights, fit, read
from .world import saved_world

YEARS = range(2020, 2026)  # judged one at a time; the years before them are only learned from
WORKERS = 12               # models trained at the same time
GAP = timedelta(days=7)    # between the filings learned from and those judged
ARTICLE, COMPANY, WORLD, *_ = context.VERSIONS
MOOD = "mood only"
SCORES, MORE_SCORES = "article + two scores", "article + three scores"
SCORED = {SCORES: (COMPANY, WORLD), MORE_SCORES: (COMPANY, WORLD, MOOD)}
READERS = (*context.VERSIONS, *SCORED)
RECENT_RESULTS = 80        # more than any sector reports in two weeks
PARTS = 4                  # each part is scored by a model that learned from the other parts
Rows = list[dict[str, float]]
Variables = dict[str, dict[str, float]]  # version -> variables of one filing
Chances = dict[str, dict[str, float]]    # reader -> filing -> chance of beating the market


def variables(reactions: list[Reaction], folder: Path) -> dict[str, Variables]:
    """The sets of variables of every filing, by filing. `reactions` are oldest first."""
    # Price histories by ticker, and the tickers of each sector.
    prices, world = direction_lab.daily_prices(folder), saved_world(folder)
    if not world:
        raise RuntimeError("no saved market and world data: run moonyz-research world")
    mood = _load(research_folder(folder) / "mood.json")
    if not mood:
        raise RuntimeError("no saved short interest and sentiment: run moonyz-research mood")
    sentiment = [(date.fromisoformat(day), value) for day, value in mood["news sentiment"]]
    companies = [symbol for symbol, listing in universe().items()
                 if listing.tier in ("large", "small") and symbol in prices]
    series = {symbol: context.history(prices[symbol], prices[MARKET])
              for symbol in [*companies, MARKET]}
    sectors, earlier, results = defaultdict(list), defaultdict(list), defaultdict(list)
    for symbol in companies:
        sectors[universe()[symbol].sector].append(series[symbol])

    # Reading the texts takes longest, so it is done once for each filing, in several processes.
    articles = [reaction.article for reaction in reactions]
    with ProcessPoolExecutor(WORKERS) as pool:
        answers = pool.map(read, articles, chunksize=50)
        texts = {article.id: answer for article, answer in zip(articles, answers, strict=True)}

    # The surroundings are the same for every filing of one day and sector, so they are kept.
    seen: dict[tuple[date, str], dict[str, float]] = {}

    def one(reaction: Reaction) -> Variables:
        day, sector = around(reaction.article.published)[0], universe()[reaction.symbol].sector
        if (day, sector) not in seen:
            seen[day, sector] = context.surroundings(day, series[MARKET], sectors[sector], world)
        about = context.company(reaction, series[reaction.symbol], earlier[reaction.symbol],
                                texts)
        feeling = (context.short_interest(mood["short interest"].get(reaction.symbol, []), day)
                   | context.news_sentiment(sentiment, day)
                   | context.peers(results[sector][-RECENT_RESULTS:], reaction.symbol, day))

        # From here on, this filing is one of the earlier ones.
        earlier[reaction.symbol].append(reaction)
        if context._is_results(reaction):
            results[sector].append(reaction)
        return context.versions(texts[reaction.article.id], about, seen[day, sector], feeling)
    return {reaction.article.id: one(reaction) for reaction in reactions}


def _score_part(part: int, rows: Rows, labels: list[bool], weeks: list) -> list[float]:
    """Score one stretch of time with a model that learned from all the others."""
    start, end = (len(rows) * edge // PARTS for edge in (part, part + 1))
    weights = fit(rows[:start] + rows[end:], labels[:start] + labels[end:],
                  weeks[:start] + weeks[end:])
    return [weights._score(row) for row in rows[start:end]]


def one_score(rows: Rows, labels: list[bool], weeks: list, judged: Rows
              ) -> tuple[list[float], list[float]]:
    """Sum up one kind of context as a single number, for the filings learned from and those judged.

    A filing never helps to make its own score. Otherwise the scores would look better on the filings
    learned from than on new ones, and the next model would trust them too much.
    """
    learned = [score for part in range(PARTS) for score in _score_part(part, rows, labels, weeks)]
    weights = fit(rows, labels, weeks)
    return learned, [weights._score(row) for row in judged]


def _with_scores(articles: Rows, *scores: list[float]) -> Rows:
    """Add the scores of the company, the world and perhaps the mood to the article's variables."""
    return [article | dict(zip(("company score", "world score", "mood score"), given, strict=False))
            | {"company score x world score": given[0] * given[1]}
            for article, *given in zip(articles, *scores, strict=True)]


def _train_and_judge(job: tuple[str, list[Variables], list[bool], list, dict[str, Variables]]
                     ) -> tuple[dict[str, float], Weights]:
    """Learn from some filings and give the chances for others. Runs in its own process."""
    version, past, labels, weeks, judged = job

    def rows(name: str) -> tuple[Rows, Rows]:
        return [one[name] for one in past], [one[name] for one in judged.values()]
    if version in SCORED:
        # z = b0 + sum(b*A) + g1*SC + g2*SW + g3*SC*SW, and g4*SM with three scores.
        # First every score, then the article's variables with the scores added.
        scored = [one_score(learn, labels, weeks, new)
                  for learn, new in map(rows, SCORED[version])]
        learn, new = rows(ARTICLE)
        learn = _with_scores(learn, *(old for old, _ in scored))
        new = _with_scores(new, *(judged_score for _, judged_score in scored))
    else:
        # z = b0 + the weighted sum of whatever this version holds: A, C, W, P and M.
        learn, new = rows(version)
    weights = fit(learn, labels, weeks)
    return {key: weights.chance(row) for key, row in zip(judged, new, strict=True)}, weights


def _job(version: str, past: list[Reaction], judged: list[Reaction], known: dict[str, Variables]
         ) -> tuple[str, list[Variables], list[bool], list, dict[str, Variables]]:
    # Only the variables that this version uses are sent to the other process.
    names = (ARTICLE, *SCORED[version]) if version in SCORED else (version,)

    def needed(reaction: Reaction) -> Variables:
        return {name: known[reaction.article.id][name] for name in names}
    return (version, [needed(one) for one in past], [one.move > 0 for one in past],
            [one.week for one in past], {one.article.id: needed(one) for one in judged})


def _year(reactions: list[Reaction], year: int) -> tuple[list[Reaction], list[Reaction]]:
    """The filings from before a year, and those in it."""
    days = [(direction_lab._day(one.article), one) for one in reactions]
    return ([one for day, one in days if day < date(year, 1, 1) - GAP],
            [one for day, one in days if day.year == year])


def judge(past: list[Reaction], develop: list[Reaction], known: dict[str, Variables]
          ) -> tuple[Chances, Chances, dict[str, Weights]]:
    """The chances from every version: for the older filings year by year, and for development.

    Also the weights of the last models, which learned from all older filings.
    """
    # One job for each version and period. The last period is the development filings.
    periods = [*(_year(past, year) for year in YEARS), (past, develop)]
    pairs = [(version, number) for number, version in product(
        reversed(range(len(periods))), READERS)]
    jobs = [_job(version, *periods[number], known) for version, number in pairs]
    with ProcessPoolExecutor(WORKERS) as pool:
        judged = dict(zip(pairs, pool.map(_train_and_judge, jobs), strict=True))

    # Put the years of each version together again.
    last = len(periods) - 1
    older = {version: {key: chance for number in range(last)
                       for key, chance in judged[version, number][0].items()}
             for version in READERS}
    return (older, {version: judged[version, last][0] for version in READERS},
            {version: judged[version, last][1] for version in READERS})


def _measures(tier: str) -> dict[str, Callable[[float, float], float]]:
    """What is averaged over the calls. Costs are those assumed in rubric.toml, both ways.

    A chance of exactly 50% is no trade, so it costs nothing.
    """
    costs = 2 * load_rubric().costs.side_pct[tier]
    return {"accuracy": lambda chance, move: 100 * direction.right(chance, move),
            "caught": direction.caught,
            "after costs": lambda chance, move: direction.caught(chance, move)
            - (costs if chance != 0.5 else 0)}


def _part(reaction: Reaction, part: str) -> float | None:
    return reaction.move if part == "whole" else reaction.rest


def _average(reactions: list[Reaction], part: str,
             value: Callable[[Reaction], float]) -> Estimate | None:
    """The average over the filings for which this part of the move is known."""
    known = [one for one in reactions if _part(one, part) is not None]
    return estimate([value(one) for one in known], [one.week for one in known]) if known else None


def table(title: str, tier: str, part: str, reactions: list[Reaction], readers: Chances) -> dict:
    """Grade all readers on the filings of one tier that all of them judged."""
    # Every reader is measured, and compared with the version that sees the article only.
    shared = [one for one in reactions if one.tier == tier and _part(one, part) is not None
              and all(one.article.id in chances for chances in readers.values())]
    measures = _measures(tier)

    def measured(reader: str, name: str) -> Estimate | None:
        return _average(shared, part, lambda one: measures[name](
            readers[reader][one.article.id], _part(one, part)))

    def gained(reader: str) -> Estimate | None:
        return _average(shared, part, lambda one: 100 * (
            direction.right(readers[reader][one.article.id], _part(one, part))
            - direction.right(readers[ARTICLE][one.article.id], _part(one, part))))
    rows = {reader: {name: measured(reader, name) for name in measures}
            | {"gained": None if reader == ARTICLE else gained(reader)} for reader in readers}
    return {"title": title, "filings": len(shared), "rows": rows}


def saved_table(one: dict) -> dict:
    """A table in a form that can be saved."""
    return one | {"rows": {reader: {name: value and asdict(value) for name, value in row.items()}
                           for reader, row in one["rows"].items()}}


def _cell(value: Estimate | None, digits: int = 1) -> str:
    return f"{value.mean:+.{digits}f} ±{value.margin:.{digits}f}" if value else "-"


def describe(tables: list[dict]) -> str:
    """The tables as text."""
    def lines(one: dict) -> list[str]:
        head = (f"{'reader':<30}{'accuracy':>14}{'vs article':>14}{'caught':>15}"
                f"{'after costs':>15}")
        return [f"\n{one['title']}: {one['filings']} filings", head,
                *(f"{reader:<30}{_cell(row['accuracy']):>14}{_cell(row['gained']):>14}"
                  f"{_cell(row['caught'], 2):>15}{_cell(row['after costs'], 2):>15}"
                  for reader, row in one["rows"].items())]
    return "\n".join(["Accuracy in percent. Caught: percent per call. A coin flip is 50%.",
                      *(line for one in tables for line in lines(one))])


def describe_scores(weights: Weights) -> str:
    """Whether the two scores add anything to what the article says."""
    names = [name for name in weights.of if "score" in name]
    return "\n".join(["Weights of the scores next to the article, with a 95% margin:",
                      *(f"  {name}: {weights.of[name]:+.2f} ±{1.96 * weights.errors[name]:.2f}"
                        for name in names)])


def test(folder: Path, bars: dict[str, list[Bar]], outside: dict[str, list[Bar]]) -> str:
    """Compare the versions on older and development filings. Large companies come first."""
    past, develop = direction_lab.periods(folder)
    develop = [direction_lab.with_rest(one, bars, outside) for one in develop]
    known = variables(sorted([*past, *develop], key=lambda one: one.article.published), folder)
    older, recent, weights = judge(past, develop, known)

    # Claude's saved answers, which saw the article only, are graded on the same filings.
    recent[f"Claude, article ({direction_lab.READER[7:]})"] = {
        key: answer["chance_up"]
        for key, answer in _load(direction_lab.answers_path(folder)).items()}
    grade = partial(table, reactions=develop, readers=recent)
    tables = [
        grade("MAIN: large companies, the part that could be traded", "large", "rest"),
        grade("Large companies, whole reaction", "large", "whole"),
        table(f"Large companies, whole reaction, {YEARS[0]} to {YEARS[-1]}", "large", "whole",
              past, older),
        grade("Small companies, the part that could be traded", "small", "rest"),
        table(f"Small companies, whole reaction, {YEARS[0]} to {YEARS[-1]}", "small", "whole",
              past, older)]
    _save(research_folder(folder) / "direction-context.json", {
        "tables": [saved_table(one) for one in tables],
        "chances": recent, "older chances": older,
        "weights": {version: {name: [weight, one.errors[name]] for name, weight in one.of.items()}
                    for version, one in weights.items()}})
    return "\n".join([describe(tables), "", describe_scores(weights[MORE_SCORES])])
