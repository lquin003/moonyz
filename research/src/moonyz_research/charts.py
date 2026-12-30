"""Draws the results with seaborn, from what `context` and `everything` saved."""
from datetime import datetime
from itertools import accumulate
from pathlib import Path

import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from moonyz.config import REPO

from . import claude_context, context_lab, select_lab
from .history import _load, research_folder
from .textmodel import SHRINK

NO_AI, CLAUDE = "No-AI model", "Claude (article only)"
COLORS = {NO_AI: "#257de0", CLAUDE: "#f47230"}  # a pair that colorblind readers can tell apart
CLAUDE_ALL = "Claude (everything)"
CHARTS = REPO / "research" / "visualizations"
INK, QUIET, GRID = "#191919", "#666666", "#e4e4e4"
TARGET = 55  # percent; the bar set in DIRECTION.md

# What the chart calls each version. The order in the saved results is kept.
LABELS = {"article": "Article only", "company only": "Company only",
          "world only": "Market + world only", "article + company": "Article + company",
          "article + world": "Article + market + world", "everything": "Everything, separately",
          "mood only": "Mood only", "article + mood": "Article + mood",
          "everything + mood": "Everything + mood", "article + two scores": "Article + two scores",
          "article + three scores": "Article + three scores"}


# The equations under each chart, as explained in context_lab.py. {n} is the number of variables.
SUMS = {"A": r"\sum\beta_i A_i", "C": r"\sum\gamma_j C_j", "W": r"\sum\omega_k W_k",
        "P": r"\sum\pi_m P_m", "M": r"\sum\mu_n M_n"}
EQUATIONS = {
    "article": ("A",), "company only": ("C",), "world only": ("W",),
    "article + company": ("A", "C"), "article + world": ("A", "W"),
    "everything": ("A", "C", "W", "P"),
    "mood only": ("M",), "article + mood": ("A", "M"),
    "everything + mood": ("A", "C", "W", "P", "M"),
    "article + two scores": ("A", r"\lambda_1 S_C", r"\lambda_2 S_W", r"\lambda_3 S_C S_W"),
    "article + three scores": ("A", r"\lambda_1 S_C", r"\lambda_2 S_W", r"\lambda_3 S_C S_W",
                               r"\lambda_4 S_M")}
METHOD = (
    r"All no-AI models are logistic regressions:  $P(\mathrm{{beats\ the\ market}}) = 1/(1+e^{{-z}})$. "
    "Ridge penalty {shrink:.0f}, errors clustered by week.\n"
    r"$A$: article text.  $C$: company.  $W$: market and world.  $P$: products of two variables.  "
    r"$M$: short interest, news sentiment, peers." "\n"
    r"$S_C, S_W, S_M$: $z$ of the company-only, world-only and mood-only models, made without the "
    "filing itself.")


def _equations(weights: dict) -> tuple[str, str, str]:
    """The models as three columns of text: names, equations and numbers of variables."""
    names = [name for name in EQUATIONS if name in weights]
    right = [" + ".join([r"$z = \beta_0", *(SUMS.get(term, term) for term in EQUATIONS[name])]) + "$"
             for name in names]
    return ("\n".join(LABELS[name] for name in names), "\n".join(right),
            "\n".join(f"{len(weights[name])} variables" for name in names))


def _rows(table: dict, measure: str) -> list[dict]:
    """One row for each reader that has this measure."""
    return [{"model": LABELS.get(reader, "Claude, article only"),
             "reader": NO_AI if reader in LABELS else CLAUDE,
             "value": row[measure]["mean"], "margin": row[measure]["margin"]}
            for reader, row in table["rows"].items() if row[measure]]


def _panel(axes: Axes, table: dict, measure: str, title: str, line: float, digits: int) -> None:
    """One dot with its 95% margin for each model, and a line for what counts as nothing."""
    # The margins under the dots, and then the dots.
    rows = _rows(table, measure)
    axes.axvline(line, color=QUIET, linewidth=1.2, zorder=1)
    for row in rows:
        axes.errorbar(row["value"], row["model"], xerr=row["margin"], fmt="none",
                      ecolor=COLORS[row["reader"]], elinewidth=2, alpha=0.55, zorder=2)
    sns.scatterplot(x=[row["value"] for row in rows], y=[row["model"] for row in rows],
                    hue=[row["reader"] for row in rows], palette=COLORS, s=85, ax=axes,
                    legend=False, edgecolor="white", linewidth=1.5, zorder=3)

    # The numbers in a column on the right, where they cannot cover a margin.
    for row in rows:
        axes.text(1.02, row["model"], f"{row['value']:.{digits}f}", va="center", color=INK,
                  transform=axes.get_yaxis_transform(), fontsize=10)
    axes.set_title(f"{title}\n{table['filings']:,} filings", loc="left", fontsize=11, color=INK)
    axes.set(ylabel="")
    axes.grid(axis="y", visible=False)


def _print_models(figure: Figure, weights: dict, claude: bool) -> None:
    """The models in words and equations, at the bottom of the figure."""
    # What the letters mean. Text is left out of the automatic layout, which would squeeze it.
    asked = "\nClaude is not a regression: it reads the article and answers with a chance."
    style = {"va": "top", "linespacing": 1.7, "in_layout": False}
    figure.text(0.01, 0.98, METHOD.format(shrink=SHRINK) + (asked if claude else ""),
                fontsize=9.5, color=QUIET, **style)

    # One line for each model.
    for place, column in zip((0.01, 0.19, 0.62), _equations(weights), strict=True):
        figure.text(place, 0.70, column, fontsize=10, color=INK, **style)


def _figure(weights: dict, tables: list[tuple[dict, str]], measure: str, heading: str, note: str, label: str,
            line: float, digits: int, limits: tuple[float, float]) -> Figure:
    """Panels next to each other on one scale."""
    sns.set_theme(style="whitegrid", rc={
        "grid.color": GRID, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": QUIET,
        "xtick.color": QUIET, "ytick.color": INK, "font.size": 10})
    whole = Figure(figsize=(max(4.3 * len(tables) + 1.6, 12), 10.6), layout="constrained")
    figure, below = whole.subfigures(2, 1, height_ratios=(6.2, 4.4))
    panels = figure.subplots(1, len(tables), sharey=True, sharex=True, squeeze=False)[0]
    for axes, (table, title) in zip(panels, tables, strict=True):
        _panel(axes, table, measure, title, line, digits)
        axes.set(xlim=limits, xlabel=label)

    # The heading, the note, and a legend if there are two kinds of reader.
    figure.suptitle(heading, x=0.01, ha="left", fontsize=14, fontweight="bold")
    readers = {row["reader"] for table, _ in tables for row in _rows(table, measure)}
    if len(readers) > 1:
        dots = [Line2D([], [], marker="o", linewidth=2, color=color, label=reader)
                for reader, color in COLORS.items()]
        figure.legend(handles=dots, loc="outside upper right", ncols=2, frameon=False)
    figure.supxlabel(note, x=0.01, ha="left", fontsize=9, color=QUIET)
    _print_models(below, weights, len(readers) > 1)
    return whole


def draw(folder: Path, target: Path = CHARTS) -> list[Path]:
    """Save the three charts as PNG files, and return where they are."""
    saved = _load(research_folder(folder) / "direction-context.json")
    if not saved:
        raise RuntimeError("no saved results: run moonyz-research context")
    main, whole, older, small, _ = saved["tables"]
    margin = "Lines show the 95% margin."

    accuracy = _figure(
        saved["weights"], [(main, "Part you could trade, Sep 2025 to Jun 2026"),
         (whole, "Whole reaction, Sep 2025 to Jun 2026"),
         (older, "Whole reaction, 2020 to Aug 2025")], "accuracy",
        "How often each model calls the direction right: large companies",
        f"{margin} Solid line: a coin flip. Dashed line: the 55% needed to pass, on the part you "
        "could trade. Claude has not read the older filings.",
        "Accuracy (%)", 50, 1, (37, 62))
    accuracy.axes[0].axvline(TARGET, color=QUIET, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    profit = _figure(
        saved["weights"], [(main, "Large companies"), (small, "Small companies")], "after costs",
        "Average result per call after assumed costs: the part you could trade",
        f"{margin} Solid line: break-even. Costs are assumed, and real after-hours costs are "
        "probably higher.", "Percent per call", 0, 2, (-2.0, 1.0))
    gain = _figure(
        saved["weights"], [(older, "2020 to Aug 2025"), (whole, "Sep 2025 to Jun 2026")], "gained",
        "Accuracy gained or lost against the article-only model: large companies",
        f"{margin} Solid line: no difference from the no-AI model that sees only the article. "
        "Whole reaction. Claude has not read the older filings.", "Points of accuracy", 0, 1, (-15.5, 6))

    # In the repo, but listed in .gitignore, so they are never committed.
    target.mkdir(exist_ok=True)
    paths = [target / f"{name}.png" for name in ("accuracy", "after-costs", "gain-from-context")]
    for path, figure in zip(paths, (accuracy, profit, gain), strict=True):
        figure.savefig(path, dpi=150, facecolor="white")
    return paths


# The charts of Claude with everything. The names are those that claude_context.grade saves.
READERS = {"article": (NO_AI, "No-AI model, article only"),
           "Claude, article": (CLAUDE, "Claude, article only"),
           "Claude, everything": (CLAUDE_ALL, "Claude, everything")}
THREE = COLORS | {CLAUDE_ALL: "#1f9e77"}
CLAUDE_METHOD = (
    r"$p$: the chance of beating the market from the first after-hours price to the next open.  "
    r"$m$: what the stock then did, minus the S&P 500, in percent." "\n"
    r"No-AI model:  $p = 1/(1+e^{-z})$,  $z = \beta_0 + \sum\beta_i A_i$, a ridge logistic "
    r"regression on the article text $A$.  Claude is not a regression: it reads and answers with $p$."
    "\n"
    r"Accuracy: mean of $1$ if $p-0.5$ and $m$ have the same sign, $0$ if not, $0.5$ if $p=0.5$.  "
    r"Result: $\mathrm{sign}(p-0.5)\,m - c$, with assumed costs $c=COSTS\%$; nothing if $p=0.5$."
    "\n"
    r"95% margin: $1.96\,\sqrt{\frac{G}{G-1}\sum_g(\sum_{i\in g}(y_i-\bar y))^2}\,/\,n$ over "
    r"$G$ weeks and $n$ filings, because filings of one week share the market's mood.")


def _claude_figure(heading: str, note: str, tier: str) -> tuple[Figure, list[Axes]]:
    """An empty figure with two panels, a heading, and the equations at the bottom."""
    sns.set_theme(style="whitegrid", rc={
        "grid.color": GRID, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": QUIET,
        "xtick.color": QUIET, "ytick.color": INK, "font.size": 10})
    whole = Figure(figsize=(13, 6.9), layout="constrained")
    figure, below = whole.subfigures(2, 1, height_ratios=(5.4, 1.5))
    figure.suptitle(heading, x=0.01, ha="left", fontsize=14, fontweight="bold")
    figure.supxlabel(note, x=0.01, ha="left", fontsize=9, color=QUIET)
    costs = 2 * context_lab.load_rubric().costs.side_pct[tier]
    below.text(0.01, 0.95, CLAUDE_METHOD.replace("COSTS", f"{costs:g}"), fontsize=9.5, color=QUIET,
               va="top", linespacing=1.8, in_layout=False)
    return whole, list(figure.subplots(1, 2))


def _score_panel(axes: Axes, table: dict, measure: str, title: str, line: float,
                 digits: int) -> None:
    """One dot with its 95% margin for each of the three readers."""
    # The margins, and then the dots.
    axes.axvline(line, color=QUIET, linewidth=1.2, zorder=1)
    rows = [(name, THREE[key], table["rows"][reader][measure])
            for reader, (key, name) in READERS.items()]
    for name, color, value in rows:
        axes.errorbar(value["mean"], name, xerr=value["margin"], fmt="none", ecolor=color,
                      elinewidth=2.5, alpha=0.55, zorder=2)
    sns.scatterplot(x=[value["mean"] for *_, value in rows], y=[name for name, *_ in rows],
                    hue=[name for name, *_ in rows], palette={name: color for name, color, _ in rows},
                    s=110, ax=axes, legend=False, edgecolor="white", linewidth=1.5, zorder=3)

    # The numbers in a column on the right.
    for name, _, value in rows:
        axes.text(1.02, name, f"{value['mean']:.{digits}f} ± {value['margin']:.{digits}f}",
                  va="center", color=INK, transform=axes.get_yaxis_transform())
    axes.set_title(title, loc="left", fontsize=11)
    axes.set(ylabel="", ylim=(2.6, -0.6))
    axes.grid(axis="y", visible=False)


def _chances_panel(axes: Axes, filings: list[dict]) -> None:
    """How often Claude gave each chance, with and without context."""
    asked = [reader for reader in READERS if reader.startswith("Claude")]
    names = {reader: READERS[reader][1] for reader in asked}
    sns.histplot(x=[one["chances"][reader] for reader in asked for one in filings],
                 hue=[names[reader] for reader in asked for _ in filings],
                 palette={names[reader]: THREE[READERS[reader][0]] for reader in asked},
                 binwidth=0.05, binrange=(0.175, 0.825), multiple="dodge", shrink=0.85, ax=axes,
                 edgecolor="white", alpha=1)
    axes.axvline(0.5, color=QUIET, linewidth=1.2, zorder=0)
    axes.get_legend().set(title="", frame_on=False)
    axes.set_title("How sure Claude was", loc="left", fontsize=11)
    axes.set(xlabel="Chance of beating the market. The bars at 0.5 hold 0.475 to 0.525", ylabel="Filings")
    axes.grid(axis="x", visible=False)


def _running_panel(axes: Axes, filings: list[dict], tier: str) -> None:
    """The results after costs, added up from the oldest filing to the newest, one step a day."""
    result = context_lab._measures(tier)["after costs"]
    days = [datetime.fromisoformat(one["published"]).date() for one in filings]
    last_of_day = [place for place, day in enumerate(days) if day not in days[place + 1:]]
    axes.axhline(0, color=QUIET, linewidth=1.2, zorder=1)
    for reader, (key, name) in READERS.items():
        total = list(accumulate(result(one["chances"][reader], one["rest"]) for one in filings))
        sns.lineplot(x=[days[place] for place in last_of_day],
                     y=[total[place] for place in last_of_day], color=THREE[key], linewidth=2,
                     ax=axes, label=name, drawstyle="steps-post", estimator=None, errorbar=None)
    axes.legend(frameon=False, loc="best")
    axes.xaxis.set_major_formatter(DateFormatter("%b %Y"))
    axes.xaxis.set_major_locator(MonthLocator(interval=1 if (days[-1] - days[0]).days < 150 else 2))
    axes.set_title("Results after costs, added up", loc="left", fontsize=11)
    axes.set(xlabel="", ylabel="Sum of percent per filing")


def draw_claude(folder: Path, target: Path = CHARTS) -> list[Path]:
    """Save two charts for each tier that Claude has read with everything."""
    saved = _load(claude_context.results_path(folder))
    if not saved:
        return []
    target.mkdir(exist_ok=True)
    return [path for tier, table in saved["tables"].items()
            for path in _draw_tier(tier, table, [one for one in saved["filings"]
                                                 if one["tier"] == tier], target)]


def _draw_tier(tier: str, table: dict, filings: list[dict], target: Path) -> list[Path]:
    first, last = (datetime.fromisoformat(filings[place]["published"]) for place in (0, -1))
    which = f"{len(filings)} filings of {tier} companies, {first:%b %Y} to {last:%b %Y}"

    # Whether the direction was right, and what that would have earned.
    scores, (left, right) = _claude_figure(
        f"Does context help Claude call the direction? {which}",
        "Lines show the 95% margin. Solid line: a coin flip, or break-even. Dashed line: the 55% "
        "needed to pass. All three readers judged the same filings.", tier)
    _score_panel(left, table, "accuracy", "Accuracy on the part you could trade", 50, 1)
    left.axvline(TARGET, color=QUIET, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    left.set_xlabel("Accuracy (%)")
    _score_panel(right, table, "after costs", "Average result after assumed costs", 0, 2)
    right.set(xlabel="Percent per filing", yticklabels=[])

    # How sure Claude was, and how the results built up.
    detail, (left, right) = _claude_figure(
        f"How the calls went: {which}",
        "The sums give every filing the same weight, and are not what an account would have earned.",
        tier)
    _chances_panel(left, filings)
    _running_panel(right, filings, tier)

    paths = [target / f"claude-{tier}-{name}.png" for name in ("scores", "calls")]
    for path, figure in zip(paths, (scores, detail), strict=True):
        figure.savefig(path, dpi=150, facecolor="white")
    return paths


# The charts of trading only some filings, from what `select` saved.
PARTS = {"choose": ("2021 to 2023, used to choose", "#257de0"),
         "confirm": ("2024 to Aug 2025, to confirm", "#f47230")}
SELECT_METHOD = (
    r"$p = 1/(1+e^{-z})$: chance of beating the market, a ridge logistic regression.  Version shown: "
    "VERSION.\n"
    r"$size = k\,(e^{a_0+\sum a_i V_i}-1)$: a ridge regression on $\ln(1+|move|)$, with $V$ from the "
    "article, the company and its last results.\n"
    r"Surest: highest confidence $|2p-1|$.  Best: highest expected gain $|2p-1|\cdot size$.  "
    "Cutoffs come from earlier years.\n"
    r"Result: $\mathrm{sign}(p-0.5)\cdot move - c$, with assumed costs $c=COSTS\%$.  Whole reaction, "
    "from the last close to the next open, which is more than could be traded.")


def _rules_panel(axes: Axes, rows: list[dict]) -> None:
    """The result of every rule, on the years it was chosen on and the years after."""
    # Two dots for each rule, a little apart so that their margins do not overlap.
    rules = list(dict.fromkeys(row["rule"] for row in rows))
    axes.axvline(0, color=QUIET, linewidth=1.2, zorder=1)
    for row in rows:
        place = rules.index(row["rule"]) + (-0.16 if row["part"] == "choose" else 0.16)
        value, color = row["after costs"], PARTS[row["part"]][1]
        axes.errorbar(value["mean"], place, xerr=value["margin"], fmt="none", ecolor=color,
                      elinewidth=2.2, alpha=0.55, zorder=2)
        sns.scatterplot(x=[value["mean"]], y=[place], color=color, s=75, ax=axes, legend=False,
                        edgecolor="white", linewidth=1.3, zorder=3)
    axes.set_yticks(range(len(rules)), rules)
    axes.set(ylim=(len(rules) - 0.4, -0.6), xlabel="Percent per trade", ylabel="")
    axes.set_title("Result after assumed costs", loc="left", fontsize=11)
    axes.grid(axis="y", visible=False)
    axes.figure.legend(handles=[Line2D([], [], marker="o", linewidth=2, color=color, label=name)
                                for name, color in PARTS.values()],
                       loc="outside upper right", ncols=2, frameon=False)


def _pair_panel(axes: Axes, bins: list[dict], names: tuple[str, str], labels: tuple[str, str],
                groups: tuple[str, str]) -> None:
    """What the model promised and what happened, in five groups of equal size."""
    fifths = [groups[0], "2", "3", "4", groups[1]]
    real = [one[names[1]] if isinstance(one[names[1]], float) else one[names[1]]["mean"]
            for one in bins]
    margins = [0 if isinstance(one[names[1]], float) else one[names[1]]["margin"] for one in bins]
    sns.lineplot(x=fifths, y=[one[names[0]] for one in bins], color=QUIET, linestyle="--", ax=axes,
                 label=labels[0], marker="o", markeredgecolor="white")
    axes.errorbar(fifths, real, yerr=margins, fmt="none", ecolor="#1f9e77", elinewidth=2.2, alpha=0.55)
    sns.lineplot(x=fifths, y=real, color="#1f9e77", linewidth=2, ax=axes, label=labels[1], marker="o",
                 markersize=8, markeredgecolor="white")
    axes.legend(frameon=False, loc="upper left")
    axes.set(xlabel="")


def draw_select(folder: Path, target: Path = CHARTS) -> list[Path]:
    """Save one chart for each tier that `select` was run on."""
    target.mkdir(exist_ok=True)
    found = {tier: _load(research_folder(folder) / f"direction-select-{tier}.json")
             for tier in ("large", "small")}
    return [_draw_select(tier, saved, target) for tier, saved in found.items() if saved]


def _draw_select(tier: str, saved: dict, target: Path) -> Path:
    # The version that was chosen, or the simplest one if none was.
    version, rule = saved["chosen"] or (select_lab.VERSIONS[0], "none")
    rows = [row for row in saved["rows"] if row["version"] == version and row["after costs"]]
    sns.set_theme(style="whitegrid", rc={
        "grid.color": GRID, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": QUIET,
        "xtick.color": QUIET, "ytick.color": INK, "font.size": 10})
    whole = Figure(figsize=(15, 7.6), layout="constrained")
    figure, below = whole.subfigures(2, 1, height_ratios=(6, 1.6))
    left, middle, right = figure.subplots(1, 3, width_ratios=(1.35, 1, 1))

    # The rules, then what the model promised about direction and about size.
    _rules_panel(left, rows)
    bins = saved["bins"][version]
    middle.axhline(50, color=QUIET, linewidth=1.2)
    _pair_panel(middle, bins, ("promised", "accuracy"), ("Promised", "Real, with 95% margin"),
                ("Least sure", "Most sure"))
    middle.set(ylabel="Accuracy (%)")
    middle.set_title("Is it right more often when surer?", loc="left", fontsize=11)
    _pair_panel(right, bins, ("size predicted", "size real"), ("Predicted", "Real"),
                ("Smallest", "Largest"))
    right.set(ylabel="Average size of the move (%)", ylim=(0, None))
    right.set_title("Can it tell how far a stock will move?", loc="left", fontsize=11)

    figure.suptitle(f"Trading only some filings: {tier} companies", x=0.01, ha="left", fontsize=14,
                    fontweight="bold")
    figure.supxlabel(f"Rule chosen on 2021 to 2023: {rule}. Lines show the 95% margin. The middle and "
                     "right panels cover 2021 to Aug 2025, in five groups of equal size.",
                     x=0.01, ha="left", fontsize=9, color=QUIET)
    costs = 2 * context_lab.load_rubric().costs.side_pct[tier]
    below.text(0.01, 0.95, SELECT_METHOD.replace("VERSION", version).replace("COSTS", f"{costs:g}"),
               fontsize=9.5, color=QUIET, va="top", linespacing=1.8, in_layout=False)
    path = target / f"select-{tier}.png"
    whole.savefig(path, dpi=150, facecolor="white")
    return path
