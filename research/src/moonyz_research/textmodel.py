"""A reader without AI: fixed questions about an article, with learned weights for the answers.

THE MODEL (logistic regression)

    score  = base + w1*x1 + w2*x2 + ... + error
    answer = yes if score > 0, otherwise no
    chance of yes = 1 / (1 + exp(-(base + w1*x1 + w2*x2 + ...)))

    x      the variables below: what the article says and what the price has done
    w      one learned weight per variable; above zero pushes towards yes
    base   the score of an article with every variable at zero
    error  everything the variables do not capture. It follows the standard logistic distribution
           (mean 0, variance pi^2 / 3), which is what turns a score into a chance instead of a
           certain yes or no. Its size is fixed by the model, so it is not estimated.

    The weights are themselves uncertain, because they come from a limited number of articles. That
    second error is estimated: see `Weights.errors` (per weight) and `Weights.range` (per
    prediction). Articles from the same week share market news, so they are treated as related.

TWO VERSIONS, with the same variables and different questions to answer

    opus    "Did Claude call this one up?" and, separately, "Did Claude call it down?"
    market  "Did the stock beat the market over the next 10 trading days?"

THE VARIABLES

    asks: ...                    1 if the article's text matches that question in QUESTIONS, else 0
    item 1.01 ... item 8.01      1 if the SEC filing reports under that item number (see ITEMS)
    about: ...                   1 if the opening is about that kind of news (rubric.EVENTS)
    share of figures rising      -1 (every percentage given is a fall) to +1 (every one is a rise)
    typical change in figures    median percentage change given in the text, divided by 25
    price jump on the news       move from the last close before the news to entry, in units of the
                                 stock's own daily volatility
    size of the jump             the same without its sign, so big reactions count either way
    trend before the news        the 20-day move before the news, in volatility units
    daily swings                 the stock's daily volatility in percent, divided by 3
    small company                1 for tier `small` in universe.csv, else 0

Pure: the same articles and prices always give the same weights and calls.
"""
import math
import re
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from itertools import chain, product
from statistics import median

from moonyz.market import NY, next_session
from moonyz.models import Article, Signal
from moonyz.rubric import EVENTS, Bar, Recommendation, daily_volatility
from moonyz.simulate import outcome
from moonyz.sources.base import make_id
from moonyz.universe import universe

VERSION = 1           # raise it when a question or setting changes, and train again
WORDS = 1500          # Claude is shown fewer, to save tokens; reading more here is free
HORIZON = 10          # trading days
SHRINK = 30.0         # pulls weights towards zero, so a few articles cannot set one (ridge)
FIRST_TEST = 4        # months to learn from before the first test month
STRONGEST = 0.2       # `market` trades only this share of articles, those it is surest about
LONGEST = 5.0         # daily standard deviations; larger moves count as this
MONTH_HOURS = 140     # trading hours in 20 trading days

# The "asks:" variables. Each is yes or no: does this wording appear in the first WORDS words?
# `(?:\S+ ){0,6}` allows up to six words in between, as in "raises its full year revenue guidance".
# They match words, not meaning: "did not raise guidance" would still count as raised.
QUESTIONS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in {
    # --- What the company expects from here
    "guidance raised": r"rais(?:es|ed|ing) (?:\S+ ){0,6}(?:guidance|outlook|forecast)"
                       r"|(?:guidance|outlook) (?:\S+ ){0,3}(?:raised|increased)",
    "guidance cut": r"(?:lower(?:s|ed|ing)|cut(?:s|ting)?|reduc(?:es|ed|ing)|withdr\w+) "
                    r"(?:\S+ ){0,6}(?:guidance|outlook|forecast)",
    "guidance kept": r"(?:reaffirm|reiterat|maintain|confirm)\w* (?:\S+ ){0,6}(?:guidance|outlook)",
    # Demand, tariffs and other pressure the company itself mentions
    "headwinds": r"headwind|challenging|uncertain(?:ty)? (?:\S+ ){0,3}(?:demand|environment)"
                 r"|softness|weak(?:er|ness)|tariff",
    # --- How the last period went
    "record results": r"\brecord (?:\S+ ){0,3}(?:revenue|sales|results|quarter|earnings|profit)",
    # Against its own guidance or expectations it quotes. Analyst estimates are not in filings.
    "beat its own target": r"(?:exceed|above|ahead of|surpass|beat)\w* (?:\S+ ){0,5}"
                           r"(?:guidance|expectations|outlook|consensus|high end)",
    "missed its own target": r"(?:below|short of|miss(?:ed)?) (?:\S+ ){0,5}"
                             r"(?:guidance|expectations|outlook|consensus)",
    "net loss": r"\bnet loss\b",
    # --- Drug trials and regulators
    "trial succeeded": r"(?:met|achieved) (?:\S+ ){0,4}(?:primary|co-primary|key secondary|all)"
                       r"|statistically significant|positive (?:\S+ ){0,3}(?:results|data|topline)",
    "trial failed": r"(?:did not|failed to|not) (?:meet|achieve)|discontinu\w+ (?:\S+ ){0,5}"
                    r"(?:trial|study|development|program)|lack of efficacy",
    "approved": r"FDA (?:\S+ ){0,3}(?:approv(?:es|ed|al)|grant(?:s|ed))"
                r"|receiv\w+ (?:\S+ ){0,4}approval",
    "refused or on hold": r"complete response letter|clinical hold|refus\w+ to file|not approv",
    "safety problem": r"serious adverse|patient deaths?|boxed warning|safety (?:signal|concern)",
    # --- What it does with its money
    "buyback": r"(?:share|stock) repurchase|repurchase (?:program|authorization)|buyback",
    "dividend raised": r"(?:increas|rais)\w+ (?:\S+ ){0,6}dividend|dividend (?:\S+ ){0,3}increase",
    # New shares dilute existing owners; new debt costs interest
    "sells shares or debt": r"public offering|underwritten|convertible|senior notes|at-the-market",
    # --- Deals
    "buys a company": r"(?:to acquire|acquisition of|completes? (?:\S+ ){0,3}acquisition)",
    "sells a business": r"divest|(?:sale|spin-?off|separation) of (?:its|the) ",
    "deal ended": r"terminat\w+ (?:\S+ ){0,5}(?:agreement|merger|collaboration)",
    "partnership": r"collaboration|partnership|license agreement|strategic alliance",
    # --- Trouble
    "write-down": r"impairment|write-?(?:down|off)",
    "job cuts": r"restructuring|workforce reduction|layoffs?|reduc\w+ (?:\S+ ){0,4}workforce",
    "legal trouble": r"investigation|subpoena|lawsuit|litigation|antitrust|settlement",
    "accounts unreliable": r"restate(?:d|ment)\b|non-reliance|material weakness",
    # --- People
    "executive leaves": r"resign|step(?:s|ped|ping)? down|depart(?:ure|s|ed|ing)"
                        r"|retire(?:s|d|ment)?\b|terminat\w+ (?:\S+ ){0,4}employment",
    "executive joins": r"(?:appoint|elect|nam)(?:s|ed) ",
}.items()}
# The "item" variables: which boxes the company ticked on the SEC form.
ITEMS = (
    "1.01",  # signed a material agreement
    "1.02",  # ended a material agreement
    "2.01",  # completed buying or selling assets
    "2.02",  # results of operations (earnings)
    "2.05",  # costs of closing or restructuring
    "2.06",  # impairment: assets are worth less than stated
    "3.02",  # sold unregistered shares
    "5.02",  # directors or executives joined or left
    "5.07",  # shareholder vote results
    "7.01",  # voluntary disclosure to all investors
    "8.01",  # other events
)
# For the two "figures" variables: "increased 14%", "up by 3.5 percent", "declined 8%".
NUMBER = r"(?:\S+ ){0,3}?(\d{1,3}(?:\.\d+)?) ?(?:%|percent)"
UP = re.compile(r"\b(?:up|increas\w+|grew|growth of|rose|higher) " + NUMBER, re.IGNORECASE)
DOWN = re.compile(r"\b(?:down|decreas\w+|declin\w+|fell|lower) " + NUMBER, re.IGNORECASE)


@dataclass(frozen=True)
class Case:
    """One article about one company, at the hour it could first be traded."""

    article: Article
    symbol: str
    seen: datetime
    entry: datetime
    answers: dict[str, float]
    known: datetime | None         # when its result was in, or None if still running
    beat: bool | None              # whether the stock beat the market


@dataclass(frozen=True)
class Weights:
    """Learned weights, and how uncertain they are."""

    base: float                    # the score when every variable is zero
    of: dict[str, float]           # variable -> weight
    errors: dict[str, float]       # variable -> standard error of its weight
    # How the errors of the weights move together: base first, then the variables in the order of
    # `of`. Needed for the margin of a prediction, which adds up many uncertain weights at once.
    covariance: list[list[float]]

    def chance(self, answers: dict[str, float]) -> float:
        """The chance of yes. The model's error term is averaged out here, not ignored."""
        return _squash(self._score(answers))

    def range(self, answers: dict[str, float]) -> tuple[float, float]:
        """A 95% margin around `chance`, from the uncertainty of the weights alone.

        It says how well the chance is known, not whether this trade will work: a well-known 55%
        still fails 45% of the time. Shrinkage makes it somewhat too narrow.
        """
        # Variance of a weighted sum: every pair of variables adds its share. Zeros add nothing.
        values = [1.0, *(answers.get(name, 0.0) for name in self.of)]
        used = [position for position, value in enumerate(values) if value]
        variance = sum(values[first] * self.covariance[first][second] * values[second]
                       for first, second in product(used, repeat=2))

        # The margin is worked out on the score and then turned into a chance.
        margin = 1.96 * math.sqrt(max(0.0, variance))
        return _squash(self._score(answers) - margin), _squash(self._score(answers) + margin)

    def _score(self, answers: dict[str, float]) -> float:
        return self.base + sum(self.of.get(name, 0.0) * value for name, value in answers.items())


def _squash(score: float) -> float:
    """Turns any score into a chance between 0 and 1 (the logistic function)."""
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, score))))


def _percentages(pattern: re.Pattern, text: str) -> list[float]:
    return [min(float(number), 100.0) for number in pattern.findall(text)]


def read(article: Article) -> dict[str, float]:
    """The variables that come from the text. Those equal to zero are left out."""
    # Yes-or-no variables: the questions, the SEC items and the kind of news.
    head = article.body[:400]
    text = " ".join(f"{article.title} {article.body}".split()[:WORDS])
    answers = {f"asks: {name}": 1.0 for name, pattern in QUESTIONS.items() if pattern.search(text)}
    answers |= {f"item {item}": 1.0 for item in ITEMS if item in head}
    answers |= {f"about: {name}": 1.0 for name, pattern in EVENTS if pattern.search(text[:600])}

    # "increased 14%" is a rise and "declined 8%" a fall. That falling costs are good is not known.
    rises, falls = _percentages(UP, text), _percentages(DOWN, text)
    if rises or falls:
        answers["share of figures rising"] = (
            (len(rises) - len(falls)) / (len(rises) + len(falls)))
        answers["typical change in figures"] = median(rises + [-fall for fall in falls]) / 25
    return {name: value for name, value in answers.items() if value}


def _clip(value: float) -> float:
    return max(-LONGEST, min(LONGEST, value))


def prices(bars: list[Bar], published: datetime, entry: datetime) -> dict[str, float] | None:
    """The variables that come from the price, using nothing from after the moment of entry."""
    # The price at entry, and everything up to the moment the news came out.
    volatility, count = daily_volatility(bars, published, 20)
    position = bisect_left(bars, entry, key=lambda bar: bar.start)
    before = [bar for bar in bars[:position] if bar.end <= published]
    if count < 20 or volatility <= 0 or len(before) < MONTH_HOURS:
        return None

    # Both moves are measured in the stock's own normal swings, so that stocks can be compared.
    last_close, month_ago = before[-1].close, before[-MONTH_HOURS].close
    jump = _clip((bars[position].open / last_close - 1) * 100 / volatility)
    trend = _clip((last_close / month_ago - 1) * 100 / (volatility * math.sqrt(20)))
    return {"price jump on the news": jump, "size of the jump": abs(jump),
            "trend before the news": trend, "daily swings": min(volatility, 10.0) / 3}


def _result_day(entry: datetime) -> datetime:
    """The start of the first day on which the result of a trade is certainly known."""
    day = entry.astimezone(NY).date()
    for _ in range(HORIZON + 1):
        day = next_session(day)
    return datetime.combine(day, datetime.min.time(), NY)


def _case(article: Article, symbol: str, seen: datetime, bars: dict[str, list[Bar]],
          market: list[Bar]) -> Case | None:
    """One article about one ticker, or None if it cannot be used."""
    # Company stocks only, with a price from after the news.
    listing, series = universe().get(symbol), bars.get(symbol)
    if not series or listing.tier not in ("large", "small"):
        return None
    position = bisect_left(series, seen, key=lambda bar: bar.start)
    if position == len(series):
        return None
    entry = series[position].start

    # The variables: what the article says, what the price did, and the size of the company.
    moved = prices(series, article.published, entry)
    if moved is None:
        return None
    size = {"small company": 1.0} if listing.tier == "small" else {}
    answers = read(article) | moved | size

    # The result, if the ten trading days are over.
    result = outcome(_blank(article, symbol, listing.tier, seen, entry), series, market)
    done = result is not None and result.complete
    return Case(article, symbol, seen, entry, answers,
                known=_result_day(entry) if done else None,
                beat=result.excess_pct > 0 if done else None)


def cases(articles: list[tuple[Article, datetime]], bars: dict[str, list[Bar]],
          market: list[Bar]) -> list[Case]:
    """Every usable pair of an article and a ticker, in the order they could be traded."""
    pairs = chain.from_iterable(
        [(article, symbol, seen) for symbol in article.symbols] for article, seen in articles)
    found = [_case(article, symbol, seen, bars, market) for article, symbol, seen in pairs]
    return sorted((case for case in found if case),
                  key=lambda case: (case.entry, case.article.id, case.symbol))


def _blank(article: Article, symbol: str, tier: str, seen: datetime,
           entry: datetime) -> Recommendation:
    """A bet on a rise, used only to measure what the price did."""
    return Recommendation(id="", symbol=symbol, tier=tier, direction="up", confidence=0, event="",
                          source="", title="", url="", reason="", published=article.published,
                          seen=seen, horizon_days=HORIZON, entry=entry)


def _spread(rows: list[dict[str, float]], name: str) -> float:
    """The standard deviation of one variable, or 1 if it never changes."""
    values = [row.get(name, 0.0) for row in rows]
    middle = sum(values) / len(values)
    return math.sqrt(sum((value - middle) ** 2 for value in values) / len(values)) or 1.0


def _dot(left: list[float], right: list[float]) -> float:
    """Multiply two lists item by item, and add up the results."""
    return sum(one * other for one, other in zip(left, right, strict=True))


def fit(rows: list[dict[str, float]], labels: list[bool], groups: list,
        shrink: float = SHRINK) -> Weights:
    """Learn the weights that make the known answers most likely, and estimate their errors.

    rows    the variables of each article
    labels  the true answer for each article
    groups  the week of each article; errors within a week may be related
    """
    # Each variable is divided by its spread, so shrinkage treats them alike. Undone at the end.
    names = sorted(set(chain.from_iterable(rows)))
    spread = {name: _spread(rows, name) for name in names}

    # Each article as a list of (position, value). Position 0 is the base, which is always 1.
    position = {name: number for number, name in enumerate(names, 1)}
    sparse = [[(0, 1.0)] + [(position[name], value / spread[name])
                            for name, value in sorted(row.items())] for row in rows]

    # Newton's method: improve all weights at once until they stop changing.
    size = len(names) + 1
    weights = [0.0] * size
    for _ in range(25):
        slope, curve, _ = _derivatives(sparse, labels, groups, weights, shrink)
        step = _solve(curve, slope)
        weights = [weight + change for weight, change in zip(weights, step, strict=True)]
        if max(map(abs, step)) < 1e-8:
            break

    # Undo the scaling, and give every weight its name back.
    _, curve, by_group = _derivatives(sparse, labels, groups, weights, shrink)
    covariance = _covariance(curve, list(by_group.values()), [1.0, *spread.values()])
    return Weights(
        base=weights[0],
        of={name: weights[position[name]] / spread[name] for name in names},
        errors={name: math.sqrt(covariance[position[name]][position[name]]) for name in names},
        covariance=covariance)


def _covariance(curve: list[list[float]], group_pushes: list[list[float]],
                spread: list[float]) -> list[list[float]]:
    """How uncertain the weights are, and how their errors move together.

    A "sandwich" estimate, clustered by group: inverse * surprise * inverse, where surprise is how
    far each week as a whole differed from what the model expected.
    """
    # The inverse of the curve matrix, one column at a time.
    positions = range(len(curve))
    inverse = [_solve(curve, [float(row == column) for row in positions]) for column in positions]

    # How much each week pulled every weight away from where it ended up.
    pulls = [[_dot(column, push) for column in inverse] for push in group_pushes]
    few_groups = len(pulls) / max(1, len(pulls) - 1)  # corrects for a small number of groups

    def together(first: int, second: int) -> float:
        total = sum(pull[first] * pull[second] for pull in pulls)
        return few_groups * total / (spread[first] * spread[second])
    return [[together(first, second) for second in positions] for first in positions]


def _starting_curve(size: int, shrink: float) -> list[list[float]]:
    """The part of the curve that comes from shrinkage. The base is not shrunk."""
    diagonal = [1e-9] + [shrink] * (size - 1)
    return [[diagonal[row] if row == column else 0.0 for column in range(size)]
            for row in range(size)]


def _add_to_curve(curve_row: list[float], row: list[tuple[int, float]], factor: float) -> None:
    for position, value in row:
        curve_row[position] += factor * value


def _add_article(row: list[tuple[int, float]], label: bool, weights: list[float],
                 slope: list[float], curve: list[list[float]], push: list[float]) -> None:
    """Add what one article says about the weights to the three running totals."""
    # What the model expects now, and how sure it is: it learns most from a chance near 50%.
    chance = _squash(sum(weights[position] * value for position, value in row))
    for position, value in row:
        residual = (label - chance) * value  # what happened, minus what the model expected
        slope[position] += residual
        push[position] += residual
        _add_to_curve(curve[position], row, chance * (1 - chance) * value)


def _derivatives(sparse: list, labels: list[bool], groups: list, weights: list[float],
                 shrink: float) -> tuple[list[float], list[list[float]], dict]:
    """Which way each weight should move, how sharply that changes, and the push of each group."""
    # Start with shrinkage, which pulls every weight except the base towards zero.
    size = len(weights)
    slope = [0.0] + [-shrink * weight for weight in weights[1:]]
    curve = _starting_curve(size, shrink)

    # Then add every article.
    by_group: dict = {}
    for row, label, group in zip(sparse, labels, groups, strict=True):
        push = by_group.setdefault(group, [0.0] * size)
        _add_article(row, label, weights, slope, curve, push)
    return slope, curve, by_group


def _eliminate(table: list[list[float]], column: int) -> None:
    """Clear one column in every row below the diagonal."""
    # Work with the row that has the largest number there, which keeps rounding errors small.
    size = len(table)
    pivot = max(range(column, size), key=lambda row: abs(table[row][column]))
    table[column], table[pivot] = table[pivot], table[column]
    for row in range(column + 1, size):
        factor = table[row][column] / table[column][column]
        if factor:
            table[row] = [value - factor * above
                          for value, above in zip(table[row], table[column], strict=True)]


def _solve(matrix: list[list[float]], target: list[float]) -> list[float]:
    """Solve matrix * solution = target by elimination."""
    # Put the target next to the matrix, and clear everything below the diagonal.
    size = len(target)
    table = [[*row, goal] for row, goal in zip(matrix, target, strict=True)]
    for column in range(size):
        _eliminate(table, column)

    # The last row now has one unknown. Work back up from there.
    solution = [0.0] * size
    for row in reversed(range(size)):
        solved = sum(table[row][column] * solution[column] for column in range(row + 1, size))
        solution[row] = (table[row][size] - solved) / table[row][row]
    return solution


@dataclass(frozen=True)
class Reader:
    """A trained version, and how sure it must be before it makes a call."""

    kind: str                       # opus or market
    up: Weights
    down: Weights | None            # only for `opus`: Claude may say neither, so it learns both
    bar_up: float
    bar_down: float

    def call(self, case: Case) -> Signal | None:
        """The model's opinion on one article, or None if it is not sure enough."""
        # The chance of each side. `market` has one model, so down is simply the rest.
        up = self.up.chance(case.answers)
        down = self.down.chance(case.answers) if self.down else 1 - up
        rises, falls = up >= self.bar_up, down >= self.bar_down
        if not rises and not falls:
            return None
        direction = "up" if rises and (not falls or up >= down) else "down"

        # `opus` can say neither, so its confidence is the share of this side among the two.
        chosen = up if direction == "up" else down
        confidence = max(up, down) if self.kind == "market" else chosen / (up + down)
        return Signal(
            id=make_id(self.kind, f"{case.article.id}|{case.symbol}"), article_id=case.article.id,
            symbol=case.symbol, direction=direction, confidence=round(confidence, 4),
            horizon_days=HORIZON, quote=case.article.body[:300],
            reason=self._reason(case, direction), published=case.article.published)

    def _reason(self, case: Case, direction: str) -> str:
        """The variables that counted most, and how well the chance is known."""
        # A market call down rests on the weights for up, with the opposite sign.
        reversed_up = direction == "down" and not self.down
        weights = self.up if direction == "up" or not self.down else self.down
        sign = -1 if reversed_up else 1

        # The three variables that pushed hardest towards this call.
        parts = sorted(((sign * weights.of.get(name, 0.0) * value, name)
                        for name, value in case.answers.items()), reverse=True)
        strongest = ", ".join(name.removeprefix("asks: ") for push, name in parts[:3] if push > 0)

        # The margin around the chance.
        low, high = weights.range(case.answers)
        if reversed_up:
            low, high = 1 - high, 1 - low
        market_side = "beating" if direction == "up" else "trailing"
        meaning = "that Claude would say so" if self.down else f"of {market_side} the market"
        return (f"Strongest reasons: {strongest or 'none'}. "
                f"Chance {meaning}: {low:.0%} to {high:.0%}.")


def _week(case: Case) -> tuple[int, int]:
    return case.entry.astimezone(NY).isocalendar()[:2]


def _month(case: Case) -> str:
    return case.entry.astimezone(NY).strftime("%Y-%m")


def _cutoff(chances: list[float], share: float) -> float:
    """The chance that only this share of past articles reached."""
    return sorted(chances, reverse=True)[max(0, round(len(chances) * share) - 1)]


def _train_market(past: list[Case]) -> Reader:
    """Learn from what prices did after each article."""
    finished = [case for case in past if case.beat is not None]
    weights = fit([case.answers for case in finished], [case.beat for case in finished],
                  [_week(case) for case in finished])

    # Half of the strongest calls on each side, so it does not simply follow the market's mood.
    chances = [weights.chance(case.answers) for case in finished]
    return Reader("market", weights, None, _cutoff(chances, STRONGEST / 2),
                  _cutoff([1 - chance for chance in chances], STRONGEST / 2))


def _train_side(past: list[Case], labels: list[bool]) -> tuple[Weights, float]:
    """Learn one side of Claude's calls, and how sure to be before making one."""
    answers = [case.answers for case in past]
    weights = fit(answers, labels, [_week(case) for case in past])
    # As many calls as Claude made in the past. If it made none, the bar is out of reach.
    share = sum(labels) / len(labels)
    bar = _cutoff([weights.chance(answer) for answer in answers], share) if share else 2.0
    return weights, bar


def train(kind: str, past: list[Case], calls: dict[tuple[str, str], str]) -> Reader:
    """`calls` holds Claude's direction by article and ticker; no entry means it made no call."""
    if kind == "market":
        return _train_market(past)
    said = [calls.get((case.article.id, case.symbol)) for case in past]
    up, bar_up = _train_side(past, [direction == "up" for direction in said])
    down, bar_down = _train_side(past, [direction == "down" for direction in said])
    return Reader(kind, up, down, bar_up, bar_down)


def _judge_month(kind: str, history: list[Case], calls: dict[tuple[str, str], str], month: str
                 ) -> list[tuple[Case, Signal | None, float]]:
    """Train on what was known when the month began, then judge every article in it."""
    start = datetime.strptime(month, "%Y-%m").replace(tzinfo=NY)
    past = [case for case in history if case.entry < start
            and (kind != "market" or (case.known and case.known <= start))]
    reader = train(kind, past, calls)
    return [(case, reader.call(case), reader.up.chance(case.answers)) for case in history
            if _month(case) == month]


def walk_forward(kind: str, history: list[Case], calls: dict[tuple[str, str], str]
                 ) -> list[tuple[Case, Signal | None, float]]:
    """Each month is judged by a model that saw only results already in when the month began."""
    test_months = sorted({_month(case) for case in history})[FIRST_TEST:]
    judged = (_judge_month(kind, history, calls, month) for month in test_months)
    return list(chain.from_iterable(judged))


def ranking(pairs: list[tuple[float, bool]]) -> float:
    """How often a winner is ranked above a loser: 0.5 is guessing, 1 is perfect."""
    winners = [chance for chance, won in pairs if won is True]
    losers = sorted(chance for chance, won in pairs if won is False)
    if not winners or not losers:
        return 0.5

    # For each winner, count the losers ranked below it. A tie counts as half.
    total = 0.0
    for chance in winners:
        below = bisect_left(losers, chance)
        ties = bisect_left(losers, math.nextafter(chance, math.inf)) - below
        total += below + ties / 2
    return total / (len(winners) * len(losers))
