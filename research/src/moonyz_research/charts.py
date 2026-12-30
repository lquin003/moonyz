"""Draws the results of the context test with seaborn, from what `context` saved."""
from pathlib import Path

import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from moonyz.config import REPO

from .history import _load, research_folder
from .textmodel import SHRINK

NO_AI, CLAUDE = "No-AI model", "Claude (article only)"
COLORS = {NO_AI: "#257de0", CLAUDE: "#f47230"}  # a pair that colorblind readers can tell apart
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
