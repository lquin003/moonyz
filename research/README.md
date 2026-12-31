# moonyz research

Experiments that may or may not end up in the bot: replays of past news, training data, and models
that predict without AI. This is a separate project with its own command, dependencies and
environment. It uses the bot's code, but the bot never uses anything from here, so this folder can be
left out of a production version.

## Commands

Run these from the main folder. The first run sets up the environment.

| Command | What it does |
|---|---|
| `uv run --project research moonyz-research backtest` | Have Claude read the last 30 days of news, then do a review. Uses Claude; `--days` and `--model` change the period and the reader |
| `uv run --project research moonyz-research learn` | Train and test the model without AI on a saved replay, then do a review |
| `uv run --project research moonyz-research review` | Compare the bot's own signals with every replay and model |
| `uv run --project research moonyz-research delay` | Show how much of a move is left for each reader when a trade starts later. No Claude; about a minute |
| `uv run --project research moonyz-research direction` | Test who can predict the reaction to a filing, as planned in [DIRECTION.md](DIRECTION.md). Uses Claude; `--calls 0` only grades saved answers |
| `uv run --project research moonyz-research world` | Save daily measures of the market and the world, for `context` |
| `uv run --project research moonyz-research context` | Test whether context helps the no-AI model. About a minute, no Claude |
| `uv run --project research moonyz-research everything` | Estimate the cost of Claude with full context, and grade its saved answers. Uses Claude only with `--calls N` |
| `uv run --project research moonyz-research select` | Test whether the no-AI model earns more by trading only sure calls or large moves. Older filings only; run `context` first |
| `uv run --project research moonyz-research options` | Save past option prices around the results of large companies, for `confident`. Under an hour; can be stopped and continued |
| `uv run --project research moonyz-research confident` | Test trading only when the no-AI model is sure: of the direction, or of the size of the move, with straddles. Run `context` and `options` first |
| `uv run --project research moonyz-research expectations` | Test whether analysts' forecasts and earnings surprises help the no-AI model. About a minute; run `context`, `options` and `--download` first |
| `uv run --project research moonyz-research worth` | Measure how much of Claude's confidence was deserved after hours, for `[after_hours]` in the bot's `config.toml`. No Claude; about a minute |
| `uv run --project research moonyz-research charts` | Draw the results of `context`, `everything` and `select`, with the equation of each model, in `research/visualizations/` (not committed) |
| `uv run --project research moonyz-research download` | Save 10 years of SEC filings and daily prices. Takes hours; can be stopped and continued |

Results go to `~/.local/state/moonyz/research/`, including a `dashboard.html` of their own. The bot's
page, from `moonyz review`, shows only its own signals.

## Files

| File in `src/moonyz_research/` | Job |
|---|---|
| `history.py` | Past news, and Claude's saved answers about it |
| `textmodel.py` | The reader without AI: its questions, settings and logistic regression |
| `lab.py` | Trains that reader, tests it month by month and saves the weights |
| `delay.py` | How much of a move is left after waiting, and how fast prices react outside market hours |
| `direction.py` | Reactions to filings, and how well a reader called their direction |
| `direction_lab.py` | Has Claude and the no-AI model call them. Never touches the final test |
| `world.py`, `context.py` | Dated market and world data, and the variables made from it |
| `context_lab.py`, `charts.py` | Train and grade the no-AI model with and without context, and draw the results |
| `select_lab.py` | Predict the size of a move, and test trading only some filings |
| `dolthub.py` | Slow downloads from the free databases of DoltHub |
| `expectations.py`, `expectations_lab.py` | What analysts expected, as dated variables, and the test of them |
| `options.py` | Download past option prices, and work out what a straddle earned |
| `confident_lab.py` | Correct the model's confidence, and test trading only sure calls and cheap straddles |
| `archive.py` | Slow download of years of filings and daily prices |

## The replay

`backtest` first collects past 8-Ks, plus other matched news already in the ledger, and has
Claude read them once. It makes several Claude calls, outside the hourly cycle. No batch holds two
articles about one ticker, because the later one could reveal the outcome of the first. Claude is told
to judge each article as of the hour it would have been seen, since it can see today's real date.

## Which model may read the past

A model that was trained on a period may remember what happened in it. `backtest` therefore refuses a
period that starts before the model's training data ends (`TRAINED_BEFORE` in `history.py`). For a
full year, use an older model: `backtest --days 365 --model claude-opus-4-6`. Answers are kept
per model, and a run that stops partway continues where it left off.

The ticker list was chosen in December 2026, so it leaves out companies that did badly enough to drop
from view. That flatters profits over a past year, but not the comparison with random picks, which
draws from the same list.

## The reader without AI

`learn` trains a model that uses no AI when it runs. It asks fixed yes-or-no questions of each
article (was guidance raised, did the trial fail, who left), counts rising and falling figures, and
looks at how far the price has already moved. Logistic regression sets the weight of each answer.

- **`opus`** learns to repeat the calls of the Claude model that read the same articles.
- **`market`** learns which articles were followed by the stock beating the market over 10 sessions.

Each month is judged by a version trained only on earlier months, and `market` only on results that
were already in. The questions and settings were fixed before any of the year's results were seen.
The final weights are saved, and only applied to news from after they were trained. It is a research
tool: it does not feed the hourly cycle and cannot trade.

## Moving a model into the bot

A model belongs in `src/moonyz/` only once it has earned it, on news from after it was trained:

1. It beats random picks and the current reader there, after costs, with enough trades to tell.
2. You decide to use it.
3. Its code moves to `src/moonyz/`, with tests, and without importing anything from this folder.
