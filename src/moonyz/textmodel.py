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
from statistics import median

from .market import NY, next_session
from .models import Article, Signal
from .rubric import EVENTS, Bar, Recommendation, daily_volatility
from .simulate import outcome
from .sources.base import make_id
from .universe import universe

VERSION = 1           # raise it when a question or setting changes, and train again
WORDS = 1500          # Claude is shown fewer, to save tokens; reading more here is free
HORIZON = 10          # trading days
SHRINK = 30.0         # pulls weights towards zero, so a few articles cannot set one (ridge)
FIRST_TEST = 4        # months to learn from before the first test month
STRONGEST = 0.2       # `market` trades only this share of articles, those it is surest about
LONGEST = 5.0         # daily standard deviations; larger moves count as this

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
    "headwinds": r"headwind|challenging|uncertain(?:ty)? (?:\S+ ){0,3}(?:demand|environment)|softness"
                 r"|weak(?:er|ness)|tariff",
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
    "approved": r"FDA (?:\S+ ){0,3}(?:approv(?:es|ed|al)|grant(?:s|ed))|receiv\w+ (?:\S+ ){0,4}approval",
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
    "executive leaves": r"resign|step(?:s|ped|ping)? down|depart(?:ure|s|ed|ing)|retire(?:s|d|ment)?\b"
                        r"|terminat\w+ (?:\S+ ){0,4}employment",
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
        x = [1.0, *(answers.get(k, 0.0) for k in self.of)]
        used = [i for i, v in enumerate(x) if v]
        variance = sum(x[i] * self.covariance[i][j] * x[j] for i in used for j in used)
        margin = 1.96 * math.sqrt(max(0.0, variance))
        return _squash(self._score(answers) - margin), _squash(self._score(answers) + margin)

    def _score(self, answers: dict[str, float]) -> float:
        return self.base + sum(self.of.get(k, 0.0) * v for k, v in answers.items())


def _squash(x: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, x))))


def read(article: Article) -> dict[str, float]:
    """The variables that come from the text. Those equal to zero are left out."""
    head = article.body[:400]
    text = " ".join(f"{article.title} {article.body}".split()[:WORDS])
    out = {f"asks: {name}": 1.0 for name, p in QUESTIONS.items() if p.search(text)}
    out |= {f"item {i}": 1.0 for i in ITEMS if i in head}
    out |= {f"about: {name}": 1.0 for name, p in EVENTS if p.search(text[:600])}
    # "increased 14%" is a rise and "declined 8%" a fall. It cannot tell that falling costs are good.
    ups, downs = ([min(float(x), 100.0) for x in p.findall(text)] for p in (UP, DOWN))
    if ups or downs:
        out["share of figures rising"] = (len(ups) - len(downs)) / (len(ups) + len(downs))
        out["typical change in figures"] = median(ups + [-x for x in downs]) / 25
    return {k: v for k, v in out.items() if v}


def prices(bars: list[Bar], published: datetime, entry: datetime) -> dict[str, float] | None:
    """The variables that come from the price, using nothing from after the moment of entry."""
    vol, count = daily_volatility(bars, published, 20)
    before = [b for b in bars[:bisect_left(bars, entry, key=lambda b: b.start)]
              if b.end <= published]
    now = bars[bisect_left(bars, entry, key=lambda b: b.start)].open
    if count < 20 or vol <= 0 or len(before) < 140:  # 140 hours is 20 trading days
        return None
    clip = lambda x: max(-LONGEST, min(LONGEST, x))
    jump = clip((now / before[-1].close - 1) * 100 / vol)
    trend = clip((before[-1].close / before[-140].close - 1) * 100 / (vol * math.sqrt(20)))
    out = {"price jump on the news": jump, "size of the jump": abs(jump),
           "trend before the news": trend, "daily swings": min(vol, 10.0) / 3}
    return out


def cases(articles: list[tuple[Article, datetime]], bars: dict[str, list[Bar]],
          market: list[Bar]) -> list[Case]:
    out = []
    for article, seen in articles:
        for symbol in article.symbols:
            listing, series = universe().get(symbol), bars.get(symbol)
            if not series or listing.tier not in ("large", "small"):
                continue
            at = bisect_left(series, seen, key=lambda b: b.start)
            if at == len(series):
                continue
            entry = series[at].start
            if (moved := prices(series, article.published, entry)) is None:
                continue
            answers = read(article) | moved | ({"small company": 1.0}
                                               if listing.tier == "small" else {})
            result = outcome(_blank(article, symbol, listing.tier, seen, entry), series, market)
            done, end = result is not None and result.complete, entry.astimezone(NY).date()
            for _ in range(HORIZON + 1):
                end = next_session(end)
            out.append(Case(article, symbol, seen, entry, answers,
                            datetime.combine(end, datetime.min.time(), NY) if done else None,
                            result.excess_pct > 0 if done else None))
    return sorted(out, key=lambda c: (c.entry, c.article.id, c.symbol))


def _blank(article, symbol, tier, seen, entry) -> Recommendation:
    return Recommendation(id="", symbol=symbol, tier=tier, direction="up", confidence=0, event="",
                          source="", title="", url="", reason="", published=article.published,
                          seen=seen, horizon_days=HORIZON, entry=entry)


def fit(rows: list[dict[str, float]], labels: list[bool], groups: list,
        shrink: float = SHRINK) -> Weights:
    """Learn the weights that make the known answers most likely, and estimate their errors.

    rows    the variables of each article
    labels  the true answer for each article
    groups  the week of each article; errors within a week may be related
    """
    names = sorted({k for r in rows for k in r})
    # Each variable is divided by its spread, so shrinkage treats them alike. Undone at the end.
    scale = {}
    for k in names:
        values = [r.get(k, 0.0) for r in rows]
        middle = sum(values) / len(values)
        scale[k] = math.sqrt(sum((v - middle) ** 2 for v in values) / len(values)) or 1.0
    at = {k: i + 1 for i, k in enumerate(names)}  # position 0 is the base
    sparse = [[(0, 1.0)] + [(at[k], v / scale[k]) for k, v in sorted(r.items())] for r in rows]
    size, w = len(names) + 1, [0.0] * (len(names) + 1)
    # Newton's method: improve all weights at once until they stop changing.
    for _ in range(25):
        slope, curve, _ = _derivatives(sparse, labels, groups, w, shrink)
        step = _solve(curve, slope)
        w = [a + b for a, b in zip(w, step, strict=True)]
        if max(map(abs, step)) < 1e-8:
            break
    # Errors of the weights (a "sandwich" estimate, clustered by group): inverse * surprise * inverse,
    # where surprise is how far each week as a whole differed from what the model expected.
    _, curve, by_group = _derivatives(sparse, labels, groups, w, shrink)
    columns = [_solve(curve, [float(i == j) for i in range(size)]) for j in range(size)]
    pulls = [[sum(c[i] * g[i] for i in range(size)) for c in columns] for g in by_group.values()]
    few = len(pulls) / max(1, len(pulls) - 1)  # corrects for a small number of groups
    unit = [1.0, *(scale[k] for k in names)]
    covariance = [[few * sum(p[i] * p[j] for p in pulls) / (unit[i] * unit[j])
                   for j in range(size)] for i in range(size)]
    return Weights(w[0], {k: w[at[k]] / scale[k] for k in names},
                   {k: math.sqrt(covariance[at[k]][at[k]]) for k in names}, covariance)


def _derivatives(sparse: list, labels: list[bool], groups: list, w: list[float], shrink: float
                 ) -> tuple[list[float], list[list[float]], dict]:
    """Which way each weight should move, how sharply that changes, and the push of each group."""
    size = len(w)
    slope = [0.0] + [-shrink * x for x in w[1:]]  # the base is not shrunk
    curve = [[0.0] * size for _ in range(size)]
    curve[0][0] = 1e-9
    for i in range(1, size):
        curve[i][i] = shrink
    by_group: dict = {}
    for row, label, group in zip(sparse, labels, groups, strict=True):
        p = _squash(sum(w[i] * v for i, v in row))
        push = by_group.setdefault(group, [0.0] * size)
        for i, v in row:
            residual = (label - p) * v  # what happened, minus what the model expected
            slope[i] += residual
            push[i] += residual
            for j, u in row:
                curve[i][j] += p * (1 - p) * v * u
    return slope, curve, by_group


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a * x = b by elimination."""
    n, m = len(b), [[*row, x] for row, x in zip(a, b, strict=True)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[pivot] = m[pivot], m[i]
        for r in range(i + 1, n):
            f = m[r][i] / m[i][i]
            if f:
                m[r] = [x - f * y for x, y in zip(m[r], m[i], strict=True)]
    out = [0.0] * n
    for i in reversed(range(n)):
        out[i] = (m[i][n] - sum(m[i][j] * out[j] for j in range(i + 1, n))) / m[i][i]
    return out


@dataclass(frozen=True)
class Reader:
    """A trained version, and how sure it must be before it makes a call."""

    kind: str                       # opus or market
    up: Weights
    down: Weights | None            # `opus` learns up and down separately, as Claude may say neither
    bar_up: float
    bar_down: float

    def call(self, case: Case) -> Signal | None:
        up = self.up.chance(case.answers)
        down = self.down.chance(case.answers) if self.down else 1 - up
        rises, falls = up >= self.bar_up, down >= self.bar_down
        if not rises and not falls:
            return None
        direction = "up" if rises and (not falls or up >= down) else "down"
        weights = self.up if direction == "up" or not self.down else self.down
        sign = -1 if direction == "down" and not self.down else 1
        parts = sorted(((sign * weights.of.get(k, 0.0) * v, k) for k, v in case.answers.items()),
                       reverse=True)
        why = ", ".join(k.removeprefix("asks: ") for x, k in parts[:3] if x > 0)
        chance = max(up, down) if self.kind == "market" else up / (up + down) if \
            direction == "up" else down / (up + down)
        # The margin of the weights this call rests on. A market call down is one minus the chance up.
        low, high = weights.range(case.answers)
        if direction == "down" and not self.down:
            low, high = 1 - high, 1 - low
        what = "that Claude would say so" if self.down else "of beating the market" if \
            direction == "up" else "of trailing the market"
        shown = f"Chance {what}: {low:.0%} to {high:.0%}."
        return Signal(id=make_id(self.kind, f"{case.article.id}|{case.symbol}"),
                      article_id=case.article.id, symbol=case.symbol, direction=direction,
                      confidence=round(chance, 4), horizon_days=HORIZON,
                      quote=case.article.body[:300], reason=f"Strongest reasons: {why or 'none'}. {shown}",
                      published=case.article.published)


def _week(c: Case) -> tuple[int, int]:
    return c.entry.astimezone(NY).isocalendar()[:2]


def _cutoff(chances: list[float], share: float) -> float:
    """The chance that only this share of past articles reached."""
    return sorted(chances, reverse=True)[max(0, round(len(chances) * share) - 1)]


def train(kind: str, past: list[Case], calls: dict[tuple[str, str], str]) -> Reader:
    """`calls` holds Claude's direction by article and ticker; no entry means it made no call."""
    if kind == "market":
        past = [c for c in past if c.beat is not None]
        w = fit([c.answers for c in past], [c.beat for c in past], [_week(c) for c in past])
        # Half of the strongest calls on each side, so it does not simply follow the market's mood.
        chances = [w.chance(c.answers) for c in past]
        return Reader(kind, w, None, _cutoff(chances, STRONGEST / 2),
                      _cutoff([1 - x for x in chances], STRONGEST / 2))
    rows, said = [c.answers for c in past], [calls.get((c.article.id, c.symbol)) for c in past]
    weights, bars, weeks = {}, {}, [_week(c) for c in past]
    for side in ("up", "down"):
        labels = [s == side for s in said]
        weights[side] = fit(rows, labels, weeks)
        # As many calls as Claude made in the past, on each side.
        share = sum(labels) / len(labels)
        bars[side] = _cutoff([weights[side].chance(r) for r in rows], share) if share else 2.0
    return Reader(kind, weights["up"], weights["down"], bars["up"], bars["down"])


def walk_forward(kind: str, found: list[Case], calls: dict[tuple[str, str], str]
                 ) -> list[tuple[Case, Signal | None, float]]:
    """Each month is judged by a model that saw only results already in when the month began."""
    month = lambda c: c.entry.astimezone(NY).strftime("%Y-%m")
    out = []
    for name in sorted({month(c) for c in found})[FIRST_TEST:]:
        start = datetime.strptime(name, "%Y-%m").replace(tzinfo=NY)
        past = [c for c in found if c.entry < start
                and (kind != "market" or (c.known and c.known <= start))]
        reader = train(kind, past, calls)
        out += [(c, reader.call(c), reader.up.chance(c.answers)) for c in found if month(c) == name]
    return out


def ranking(pairs: list[tuple[float, bool]]) -> float:
    """How often a winner is ranked above a loser: 0.5 is guessing, 1 is perfect."""
    wins, losses = ([x for x, y in pairs if y is side] for side in (True, False))
    if not wins or not losses:
        return 0.5
    losses.sort()
    total = 0.0
    for x in wins:
        low = bisect_left(losses, x)
        ties = bisect_left(losses, math.nextafter(x, math.inf)) - low
        total += low + ties / 2
    return total / (len(wins) * len(losses))
