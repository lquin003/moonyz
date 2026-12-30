"""Trade only when the no-AI model is confident: of the direction, or of the size of the move.

- sure of the direction: buy or short the stock
- sure of a large move, but not which way: buy a straddle, see options.py

Only filings from before the development period are used, and no Claude. Everything below was fixed
before the first run. The years 2024 to August 2025 were already used once by select_lab.py, so they
are no longer untouched for the direction.

DIRECTION

    p      chance of beating the market, from "article + three scores" in context_lab.py
    q      the same chance, corrected for being too sure:  ln(q / (1 - q)) = b * ln(p / (1 - p))
    b      the value with the highest likelihood on the filings of earlier years, from 0 to 1.5.
           Below 1 the model was too sure; at 0 its chances said nothing
    trade  if the chance of being right, max(q, 1 - q), reaches a bar. The main bar is 55%, where a
           trade in a large company breaks even (DIRECTION.md)

SIZE, only for filings with results, because their date is known in advance

    size     expected move in percent, whichever way: the regression of select_lab.py, but only with
             variables known BEFORE the news: company, market, world, mood and usual size. Not the
             article, because a straddle must be bought before it appears
    implied  the move in percent that the price of the straddle allows for
    cheap    = size / implied
    trade    if `cheap` is in the highest 50%, 25% or 10% of the filings of earlier years

The share is chosen on 2021 to 2023 and confirmed on 2024 to August 2025. A trade earns a percentage of
what the straddle cost, at the real bid and asking prices.
"""
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean

import numpy as np

from moonyz.rubric import Bar
from moonyz.universe import universe

from . import context, context_lab, direction_lab, options, select_lab
from .delay import Estimate, estimate
from .direction import Reaction
from .history import Seen, _load, _save, research_folder
from .options import Straddle
from .select_lab import CHOOSE, CONFIRM, Judged

TIER = "large"                         # options on small companies trade too thinly
VERSION = context_lab.MORE_SCORES
BARS = (0.5, 0.525, 0.55, 0.575)       # chance of being right that a trade needs
MAIN_BAR = 0.55
SHARES = (0.5, 0.25, 0.1)
CORRECTIONS = np.linspace(0, 1.5, 151)  # the values of b that are tried
BEFORE_NEWS = ("company only", "world only", context_lab.MOOD)
EVERY = "every straddle"


@dataclass(frozen=True)
class Offer:
    """A straddle that could have been bought, with the size of move the model expected."""

    reaction: Reaction
    straddle: Straddle
    size: float
    year: int

    @property
    def cheap(self) -> float:
        return self.size / self.straddle.implied


# Direction.
def _logit(chance: float) -> float:
    chance = min(max(chance, 1e-6), 1 - 1e-6)
    return math.log(chance / (1 - chance))


def correction(earlier: list[Judged]) -> float:
    """How much of its confidence the model deserved on earlier filings. 1 changes nothing."""
    if not earlier:
        return 1.0
    # A log-odds counts as positive when it pointed the right way.
    right_way = np.array([_logit(one.chance) * (1 if one.reaction.move > 0 else -1)
                          for one in earlier])
    losses = [np.logaddexp(0, -b * right_way).sum() for b in CORRECTIONS]
    return float(CORRECTIONS[int(np.argmin(losses))])


def corrected(judged: list[Judged]) -> tuple[list[Judged], dict[int, float]]:
    """Every chance corrected with what was known from earlier years, and the corrections."""
    factors = {year: correction([one for one in judged if one.year < year])
               for year in sorted({one.year for one in judged})}
    return [Judged(one.reaction, 1 / (1 + math.exp(-factors[one.year] * _logit(one.chance))),
                   one.size) for one in judged], factors


def direction_results(judged: list[Judged], years: range) -> dict[str, dict]:
    """The calls that reach each bar, graded after the assumed costs."""
    measures = context_lab._measures(TIER)

    def graded(bar: float) -> dict:
        trades = [one for one in judged if one.year in years
                  and max(one.chance, 1 - one.chance) >= bar]
        return {"trades": len(trades), "promised": 50 + 50 * fmean(
            one.confidence for one in trades) if trades else None} | {
            name: select_lab._grade(trades, measures[name]) for name in ("accuracy", "after costs")}
    return {f"at least {bar:.1%}": graded(bar) for bar in BARS}


# Size, with straddles.
def sizes_before_news(results: list[Reaction], known: dict[str, context_lab.Variables],
                      forecasts: dict[str, dict[str, float]] | None = None) -> dict[str, float]:
    """The expected size of the move, without a word from the article.

    forecasts  what analysts expected before the news, if the model may use it (expectations.py)
    """
    usual = select_lab.usual_sizes(results)
    rows = {one.article.id: usual[one.article.id] | {
        name: value for version in BEFORE_NEWS
        for name, value in known[one.article.id][version].items()}
        | (forecasts or {}).get(one.article.id, {}) for one in results}
    return select_lab.sizes_by_year(results, rows)


def cheapest(offers: list[Offer], share: float) -> list[Offer]:
    """The offers above a cutoff that this share of the offers of earlier years reached."""
    cutoffs = {year: float(np.quantile([one.cheap for one in offers if one.year < year],
                                       1 - share))
               for year in {one.year for one in offers} if any(o.year < year for o in offers)}
    return [one for one in offers if one.year in cutoffs and one.cheap >= cutoffs[one.year]]


def _straddle_grade(trades: list[Offer]) -> dict:
    """What straddles earned, and how often they earned anything."""
    if not trades:
        return {"trades": 0, "gain": None, "won": None, "at middle": None}
    weeks = [one.reaction.week for one in trades]
    gains = [one.straddle.gain for one in trades]
    # As if bought halfway between bid and ask, to see how much of the loss is the spread.
    middle = [(one.straddle.received / one.straddle.middle - 1) * 100 for one in trades]
    return {"trades": len(trades), "gain": estimate(gains, weeks), "at middle": estimate(middle, weeks),
            "won": estimate([100.0 * (gain > 0) for gain in gains], weeks)}


def straddle_results(offers: list[Offer], years: range) -> dict[str, dict]:
    """Every rule graded on the filings of some years."""
    rules = {EVERY: offers} | {f"cheapest {share:.0%}": cheapest(offers, share) for share in SHARES}
    return {name: _straddle_grade([one for one in chosen if one.year in years])
            for name, chosen in rules.items()}


def choose(graded: dict[str, dict]) -> str | None:
    """The rule whose gain has the highest lower margin, among those with enough trades."""
    usable = {name: row["gain"] for name, row in graded.items()
              if row["trades"] >= select_lab.FEWEST}
    return max(usable, key=lambda name: usable[name].mean - usable[name].margin) if usable else None


def _rank_match(offers: list[Offer]) -> tuple[float, float]:
    """How well the model and the options each ranked the real sizes. 1 is perfect."""
    real = np.argsort(np.argsort([abs(one.reaction.move) for one in offers]))

    def match(values: list[float]) -> float:
        return float(np.corrcoef(np.argsort(np.argsort(values)), real)[0, 1])
    return match([one.size for one in offers]), match([one.straddle.implied for one in offers])


# What the confidence of Claude is worth after hours, for `after_hours` in the bot's config.toml.
def worth(signals: list[Seen], bars: dict[str, list[Bar]], outside: dict[str, list[Bar]]) -> str:
    """Grade calls made with the bot's own prompt, from the first after-hours price to the open.

    Filings of the final test period are left out.
    """
    # Only calls that pick a side on a company, on news from outside market hours, can be graded.
    calls = [(signal, direction_lab.with_rest(
        Reaction(article, signal.symbol, universe()[signal.symbol].tier, 0.0), bars, outside))
        for signal, article, _ in signals if signal.direction != "neutral"
        and universe()[signal.symbol].tier in ("large", "small")
        and direction_lab._day(article) < direction_lab.FINAL]
    graded = [(signal.confidence, one.rest * (1 if signal.direction == "up" else -1), one)
              for signal, one in calls if one.rest is not None]

    def line(name: str, least: float, tiers: tuple[str, ...]) -> str:
        chosen = [row for row in graded if row[0] >= least and row[2].tier in tiers]
        if not chosen:
            return f"{name:<28}{0:>6}"
        weeks = [one.week for *_, one in chosen]
        accuracy = estimate([100.0 * (move > 0) for _, move, _ in chosen], weeks)
        gain = estimate([move for _, move, _ in chosen], weeks)
        # The correction expects chances and moves, so a call that was right counts as a rise.
        deserved = correction([Judged(replace(one, move=move), confidence, 0.0)
                               for confidence, move, one in chosen])
        size = fmean(abs(move) for _, move, _ in chosen)
        return (f"{name:<28}{len(chosen):>6}{context_lab._cell(accuracy):>14}"
                f"{context_lab._cell(gain, 2):>14}{size:>9.2f}{deserved:>8.2f}")
    both = ("large", "small")
    return "\n".join([
        "From the first after-hours price to the next open, in percent, before costs.",
        f"{len(graded)} of {len(calls)} calls have an after-hours price within an hour.",
        f"{'calls':<28}{'number':>6}{'accuracy':>14}{'gain':>14}{'move':>9}{'worth':>8}",
        line("all", 0.0, both), line("large companies", 0.0, ("large",)),
        line("small companies", 0.0, ("small",)), line("at least 65% sure", 0.65, both)])


# The whole test.
def results_filings(folder: Path) -> list[Reaction]:
    """Large companies' filings with results, from before the development period."""
    past, _ = direction_lab.periods(folder)
    return [one for one in past if one.tier == TIER and context._is_results(one)]


def tradable(results: list[Reaction]) -> list[Reaction]:
    """Those in the years the model judges, for which option prices are downloaded."""
    return [one for one in results
            if direction_lab._day(one.article).year in context_lab.YEARS]


def test(folder: Path) -> str:
    saved = _load(research_folder(folder) / "direction-context.json")
    if not saved:
        raise RuntimeError("no saved results: run moonyz-research context")
    past, _ = direction_lab.periods(folder)

    # Direction: the saved chances, corrected year by year.
    chances = saved["older chances"][VERSION]
    calls, factors = corrected([Judged(one, chances[one.article.id], 0.0) for one in past
                                if one.tier == TIER and one.article.id in chances])
    sure = {years: direction_results(calls, years) for years in (CHOOSE, CONFIRM)}

    # Size: what the model expected before the news, next to the price of the straddle.
    results = [one for one in past if one.tier == TIER and context._is_results(one)]
    sizes = sizes_before_news(results, context_lab.variables(past, folder))
    straddles = options.saved_straddles(folder, tradable(results))
    offers = [Offer(one, straddles[one.article.id], sizes[one.article.id],
                    direction_lab._day(one.article).year)
              for one in results if one.article.id in straddles]
    bought = {years: straddle_results(offers, years) for years in (CHOOSE, CONFIRM)}
    chosen = choose(bought[CHOOSE])

    # Saved for later charts.
    _save(research_folder(folder) / "direction-confident.json", {
        "corrections": factors, "chosen": chosen, "direction": _plain(sure),
        "straddles": _plain(bought), "filings": len(tradable(results)), "priced": len(offers)})
    return describe(sure, factors, bought, chosen, offers, len(tradable(results)))


def _plain(graded: dict[range, dict[str, dict]]) -> dict:
    """The results in a form that can be saved."""
    def row(values: dict) -> dict:
        return {name: asdict(value) if isinstance(value, Estimate) else value
                for name, value in values.items()}
    return {part: {name: row(values) for name, values in graded[years].items()}
            for part, years in (("choose", CHOOSE), ("confirm", CONFIRM))}


def describe(sure: dict, factors: dict[int, float], bought: dict, chosen: str | None,
             offers: list[Offer], filings: int) -> str:
    """The results as text."""
    cell, periods = context_lab._cell, (CHOOSE, CONFIRM)

    def call_line(name: str) -> str:
        cells = [f"{row['trades']:>6}{row['promised'] or 0:>9.1f}{cell(row['accuracy']):>14}"
                 f"{cell(row['after costs'], 2):>14}" for row in (sure[part][name] for part in periods)]
        mark = "   <- main bar" if name == f"at least {MAIN_BAR:.1%}" else ""
        return f"{name:<18}{''.join(cells)}{mark}"

    def straddle_line(name: str) -> str:
        cells = [f"{row['trades']:>6}{cell(row['won']):>14}{cell(row['gain']):>14}"
                 f"{cell(row['at middle']):>14}" for row in (bought[part][name] for part in periods)]
        return f"{name:<18}{''.join(cells)}{'   <- chosen' if name == chosen else ''}"
    lines = [
        "Large companies. 2021 to 2023 on the left, 2024 to August 2025 on the right.", "",
        "SURE OF THE DIRECTION: whole reaction, percent per trade after assumed costs.",
        "Corrections b: " + ", ".join(f"{year}: {b:.2f}" for year, b in factors.items()),
        f"{'chance of right':<18}" + 2 * f"{'trades':>6}{'promised':>9}{'accuracy':>14}{'after costs':>14}",
        *map(call_line, sure[CHOOSE]), "",
        "SURE OF THE SIZE: straddles around results, percent of the price paid, at bid and ask.",
        f"{len(offers)} of {filings} filings had all four option prices.",
        f"{'straddles':<18}" + 2 * f"{'trades':>6}{'won':>14}{'gain':>14}{'at middle':>14}",
        *map(straddle_line, bought[CHOOSE])]
    if offers:
        model, market = _rank_match(offers)
        lines += ["", (f"Agreement in rank with the real size: model {model:.2f}, "
                       f"option prices {market:.2f} (1 is perfect).")]
    return "\n".join(lines)
