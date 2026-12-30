"""The research commands. They never trade, and write only to `research/` in the private folder."""
import argparse
import sys
from datetime import timedelta
from pathlib import Path

from moonyz.config import load_config, load_env, state_dir
from moonyz.ledger import Ledger
from moonyz.market import utcnow
from moonyz.prices import Prices, all_prices
from moonyz.review import own_signals, write_dashboard
from moonyz.rubric import load_rubric

from . import (
    archive,
    claude_context,
    confident_lab,
    context_lab,
    direction_lab,
    expectations,
    expectations_lab,
    history,
    lab,
    mood,
    options,
    select_lab,
    world,
)
from . import delay as delays


def learn(folder: Path, ledger: Ledger, teacher: str) -> int:
    """Train the no-AI model on a saved replay, then review everything with it."""
    if teacher not in history.replays(folder):
        raise RuntimeError(f"no saved replay by {teacher}: "
                           f"run moonyz-research backtest --model {teacher}")
    now = utcnow()
    prices = all_prices(now)
    print(lab.describe(lab.learn(folder, teacher, prices[0], now)), flush=True)
    return review(folder, ledger, [], prices)


def review(folder: Path, ledger: Ledger, problems: list[str], prices: Prices | None = None) -> int:
    """Compare the bot's own signals with each replay and each no-AI model, on one page."""
    now = utcnow()
    prices = prices or all_prices(now)

    # The bot's own signals, then each replay of past news.
    sets = own_signals(ledger)
    for model in history.replays(folder):
        signals, count = history.past_signals(folder, model)
        if signals:
            first = min(article.published for _, article, _ in signals)
            sets[model] = (f"Replay since {first:%b %Y}, read by {model}", signals, count)

    # The no-AI model, on months it had not seen and on news from after it was trained.
    for kind, (signals, count) in lab.tested_signals(folder).items():
        sets[f"tested-{kind}"] = (f"{lab.KINDS[kind]}, unseen months", signals, count)
    for kind, (signals, count) in lab.live_signals(folder, ledger, prices[0]).items():
        if signals:
            sets[f"live-{kind}"] = (f"{lab.KINDS[kind]}, new news", signals, count)
    return write_dashboard(history.research_folder(folder), sets, prices, problems, now)


def backtest(folder: Path, ledger: Ledger, days: int, model: str | None) -> int:
    """Have Claude read past news, with another model than the bot's own if one is given."""
    config = load_config()
    if model:
        analyst = config.analyst.model_copy(update={"model": model})
        config = config.model_copy(update={"analyst": analyst})
    problems = history.collect(folder, ledger, config, load_env(), utcnow(), days)
    return review(folder, ledger, problems)


def download(folder: Path, years: int) -> int:
    problems = archive.download(folder, load_env(), utcnow(), years)
    print("\n".join([*problems, f"{len(archive.saved_filings(folder))} filings saved"]))
    return 1 if problems else 0


def delay(folder: Path, teacher: str) -> int:
    """Show how much of a move is left for each reader when the trade starts later."""
    bars, missing = all_prices(utcnow())
    sections, early = lab.delay_report(folder, teacher, bars, archive.outside_prices(bars),
                                       load_rubric(), load_config())
    print("\n".join([delays.describe(sections), "", delays.describe_early(early), *missing]))
    return 1 if missing else 0


def direction(folder: Path, calls: int | None) -> int:
    """Have Claude predict the reaction to past filings, unless `calls` is 0, and grade it."""
    _, develop = direction_lab.periods(folder)
    problems = [] if calls == 0 else direction_lab.ask_all(
        direction_lab.answers_path(folder), [one.article for one in develop], load_config(),
        load_env(), calls)
    bars, missing = all_prices(utcnow())
    print(direction_lab.grade(folder, bars, archive.outside_prices(bars)))
    print("\n".join([*problems, *missing]))
    return 1 if problems or missing else 0


def context(folder: Path) -> int:
    """Test whether company, market and world context help the no-AI model."""
    bars, missing = all_prices(utcnow())
    print("\n".join([context_lab.test(folder, bars, archive.outside_prices(bars)), *missing]))
    return 1 if missing else 0


def select(folder: Path, tier: str) -> int:
    """Test whether the no-AI model does better on the filings it is surest about."""
    print(select_lab.test(folder, tier))
    return 0


def confident(folder: Path) -> int:
    """Test trading only when the no-AI model is sure of the direction, or of the size of a move."""
    print(confident_lab.test(folder))
    return 0


def expected(folder: Path, fetch: bool) -> int:
    """Test whether analysts' forecasts help the no-AI model, or save those forecasts first."""
    if fetch:
        problems = expectations.download(folder, confident_lab.results_filings(folder))
        print("\n".join(problems or ["complete"]))
        return 1 if problems else 0
    print(expectations_lab.test(folder))
    return 0


def worth(folder: Path, teacher: str) -> int:
    """How much of Claude's confidence was deserved after hours, for the bot's settings."""
    bars, missing = all_prices(utcnow())
    signals, _ = history.past_signals(folder, teacher)
    print("\n".join([confident_lab.worth(signals, bars, archive.outside_prices(bars)), *missing]))
    return 1 if missing else 0


def download_options(folder: Path) -> int:
    """Save past option prices around the results of large companies."""
    wanted = confident_lab.tradable(confident_lab.results_filings(folder))
    problems = options.download(folder, wanted)
    print("\n".join([*problems, (f"{len(options.saved_straddles(folder, wanted))} of {len(wanted)} "
                                 "filings have all their option prices")]))
    return 1 if problems else 0


def everything(folder: Path, calls: int, tier: str) -> int:
    """Claude with full context. Shows only what it would cost, unless `calls` is above 0."""
    past, develop = direction_lab.periods(folder)
    known = claude_context.load(folder, [*past, *develop])
    bars, missing = all_prices(utcnow())
    outside = archive.outside_prices(bars)
    chosen = [direction_lab.with_rest(one, bars, outside) for one in develop if one.tier == tier]
    config = load_config()
    if not calls:
        usage = claude_context.estimate_usage(chosen, known, config.analyst)
        print(f"{usage.filings} filings of {tier} companies in {usage.calls} calls: about "
              f"{usage.tokens_in:,} tokens in and {usage.tokens_out:,} out. Nothing was asked.")
        if claude_context.answers_path(folder).exists():
            print(claude_context.grade(folder, chosen))
        return 0
    problems = claude_context.ask_all(folder, chosen, known, config, load_env(), calls)
    print("\n".join([claude_context.grade(folder, chosen), *problems, *missing]))
    return 1 if problems or missing else 0


def download_mood(folder: Path) -> int:
    """Short interest and news sentiment, then world events, then company news, the slowest."""
    now = utcnow()
    mood.download_measures(folder)
    mood.download_events(folder, direction_lab.TRAINED_BEFORE[direction_lab.READER]
                         - timedelta(days=7), direction_lab.FINAL - timedelta(days=1))
    problems = mood.download_company_news(folder, now)
    print("\n".join(problems))
    return 1 if problems else 0


def draw_charts(folder: Path) -> int:
    from . import charts  # seaborn takes seconds to load, and no other command needs it
    print("\n".join(map(str, [*charts.draw(folder), *charts.draw_claude(folder),
                              *charts.draw_select(folder)])))
    return 0


def download_world(folder: Path) -> int:
    for name, days in world.download_world(folder, utcnow()).items():
        print(f"{name}: {days} days")
    return 0


COMMANDS = {
    "review": "compare the bot's signals with the replays and models, on a separate dashboard",
    "backtest": "have Claude read past news once, then do a review (uses Claude)",
    "learn": "train and test the no-AI model on a saved replay, then do a review",
    "delay": "show how much of a move is left when a trade starts later",
    "direction": "test who can predict the reaction to a filing (uses Claude)",
    "context": "test whether context helps the no-AI model predict that reaction (no Claude)",
    "select": "test whether trading only sure calls or large moves helps the no-AI model",
    "options": "save past option prices, which `confident` needs (slow; continues if stopped)",
    "confident": "test trading only on confidence: in the direction, or in the size with options",
    "expectations": "test whether analysts' forecasts help the no-AI model; --download saves them",
    "worth": "measure what Claude's confidence is worth after hours (no Claude)",
    "everything": "estimate the cost of Claude with full context; --calls N runs it (uses Claude)",
    "mood": "save news tone, short interest and world events, which `everything` needs (slow)",
    "charts": "draw the results of `context`, `everything` and `select`",
    "world": "save daily measures of the market and the world, which `context` needs",
    "download": "save years of SEC filings and daily prices for training (takes hours)"}


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="moonyz-research")
    commands = parser.add_subparsers(dest="command", required=True)
    added = {name: commands.add_parser(name, help=text) for name, text in COMMANDS.items()}

    # Options that only some commands have.
    added["backtest"].add_argument("--days", type=int, default=30, help="how far back to look")
    added["backtest"].add_argument(
        "--model", help="read with this model instead of the bot's own; one trained before the "
                        "period starts")
    added["direction"].add_argument("--calls", type=int, help="make at most this many Claude "
                                      "calls; 0 only grades the saved answers")
    added["everything"].add_argument("--calls", type=int, default=0,
                                       help="make at most this many Claude calls")
    for name in ("everything", "select"):
        added[name].add_argument("--tier", choices=("large", "small"), default="large")
    added["expectations"].add_argument("--download", action="store_true",
                                       help="save the forecasts first (slow; continues if stopped)")
    added["download"].add_argument("--years", type=int, default=10, help="how far back to go")
    for name in ("learn", "delay", "worth"):
        added[name].add_argument("--teacher", default="claude-opus-4-6",
                                   help="whose saved replay to learn from")
    return parser.parse_args()


def main() -> int:
    arguments, folder = read_arguments(), state_dir()
    ledger = Ledger(folder / "moonyz.db")
    actions = {
        "review": lambda: review(folder, ledger, []),
        "backtest": lambda: backtest(folder, ledger, arguments.days, arguments.model),
        "learn": lambda: learn(folder, ledger, arguments.teacher),
        "delay": lambda: delay(folder, arguments.teacher),
        "direction": lambda: direction(folder, arguments.calls),
        "context": lambda: context(folder),
        "select": lambda: select(folder, arguments.tier),
        "options": lambda: download_options(folder),
        "confident": lambda: confident(folder),
        "expectations": lambda: expected(folder, arguments.download),
        "worth": lambda: worth(folder, arguments.teacher),
        "everything": lambda: everything(folder, arguments.calls, arguments.tier),
        "mood": lambda: download_mood(folder),
        "charts": lambda: draw_charts(folder),
        "world": lambda: download_world(folder),
        "download": lambda: download(folder, arguments.years)}

    # Expected problems are shown in one line, without a traceback.
    try:
        return actions[arguments.command]()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
