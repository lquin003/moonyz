# moonyz

A trading agent that reads company news once an hour, asks Claude what it means, and trades through
[Robinhood's MCP server](https://robinhood.com/us/en/support/articles/trading-with-your-agent/).
Claude forms opinions; plain code controls the money.

> **Status:** simulated trading only, with real Robinhood prices. Live orders are written but locked,
> and have never been tried with real money. See [Status](docs/ARCHITECTURE.md#status).

This is a personal experiment, not financial advice. It has not been shown to make money. You can
lose everything you put in the account.

## How it works

News (SEC 8-Ks, PR Newswire, FDA, ClinicalTrials.gov) → match to an allowed ticker → one Claude call
with no tools → risk rules in code → simulated or real order → ledger and daily report.

Each hour, at :35:

1. **Check exits.** Open positions are sold on a stop-loss, after a maximum holding time, or on
   confident news the other way.
2. **Collect news.** Articles that don't concern a ticker in `universe.csv` are dropped.
3. **Ask Claude**, at most once an hour. It returns a direction, a confidence and an exact quote. Code
   throws the answer away if the quote isn't in the article or the event is old.
4. **Consider buys.** Code checks the price, spread, position limits and cash, and sets the size.
5. **Write the reports.**

News is collected day and night. Real orders are allowed only in regular New York market hours. Simulated
trades may also be opened after hours, if their expected return is larger than their costs. By the last
measurement Claude's confidence is worth nothing there, so for now none are.

The design, threat model and limits are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

You need:

- Linux, or WSL on Windows. Background runs use systemd.
- [uv](https://docs.astral.sh/uv/). The project needs Python 3.12 or newer.
- [Claude Code](https://code.claude.com), signed in.
- A Robinhood account. Simulated trading uses it only for prices.

```bash
uv sync
mkdir -p ~/.local/state/moonyz
cp .env.example ~/.local/state/moonyz/.env    # then fill it in
chmod 600 ~/.local/state/moonyz/.env
uv run moonyz login                           # opens Robinhood in your browser
uv run moonyz run --once
```

In `.env`:

| Setting | Needed? |
|---|---|
| `SEC_CONTACT` | For SEC filings. An email address, sent only to sec.gov. Without it they are skipped |
| `CLAUDE_CODE_OAUTH_TOKEN` | Optional, from `claude setup-token`. Otherwise your normal Claude Code login is used |
| `ANTHROPIC_API_KEY` | Only with `auth = "api_key"` in the config |

## Commands

Put `uv run` in front of each, or activate `.venv` first.

| Command | What it does |
|---|---|
| `moonyz run --once` | One full cycle |
| `moonyz report` | Today's trades, decisions, Claude usage and problems |
| `moonyz news` | Today's news, with links and what moonyz did with each item |
| `moonyz review` | Score the bot's signals, simulate three approaches with $50,000 each, compare them with random picks, and write the dashboard |
| `moonyz start` | Run in the background: once now, then hourly. Off again after a restart |
| `moonyz start --always` | The same, and also start with the computer |
| `moonyz kill` | End everything now, including a cycle in progress |
| `moonyz status` | Whether it is running, and when it runs next |
| `moonyz stop` / `resume` | Keep running but block, or allow, all orders. Stop-losses are blocked too |
| `moonyz reset-halt` | Clear the 10% drawdown halt |
| `moonyz login` | Sign in to Robinhood |
| `moonyz tools` | Save Robinhood's tool schemas to the private folder |

Replays of past news and experimental models have their own command, in [research/](research/README.md).

`kill` stops the program. `stop` leaves it running and collecting news, but nothing is bought or sold.

## Settings

Defaults are in `config.toml`, sized for a $500 account, and allowed tickers are in `universe.csv`.
Put personal changes in `~/.local/state/moonyz/config.local.toml`, with only the values you want to
change:

```toml
[limits]
max_positions = 4
position_usd = { small = 15.0 }   # other sizes keep their defaults
```

## Your data

Everything private stays in `~/.local/state/moonyz`, outside the repo:

| File | What it holds |
|---|---|
| `.env`, `config.local.toml` | Your secrets and settings |
| `tokens.json`, `client.json` | The Robinhood sign-in |
| `moonyz.db` | Every article, signal, decision, order and fill (SQLite) |
| `dashboard.html` | Scored recommendations and the simulations. Open it in a browser |
| `research/` | Past news, training data and results of the experiments |
| `reports/` | Daily files: `DATE-paper.md` (or `DATE-live.md`) and `DATE-news.md` |

The text of matched articles is sent to Claude. Account data is not.

## If something goes wrong

Start with **Problems today** in `moonyz report`.

| Message | What to do |
|---|---|
| `SEC_CONTACT is not set` | Add it to `.env`. Other sources still work |
| `run moonyz login` | The Robinhood sign-in is missing or expired. Sign in again |
| `the claude command was not found` | Install Claude Code and check that `claude` is on your `PATH` |
| `Another run is still going` | Wait for it, or use `moonyz kill` |
| `New buys are halted: drawdown` | Look at what happened, then `moonyz reset-halt` |

No trades is normal: most news has no usable signal, and the rules refuse many of the rest.

## Limits to know about

- Stop-losses are checked once an hour in market hours, and only while the computer is awake. Prices
  can jump past them.
- Good simulated results don't show that the strategy works. That would take hundreds of trades.
- The one-month replay is a check of the rubric, not evidence that it makes money.

More in [Known limits](docs/ARCHITECTURE.md#known-limits). Read
[Going live](docs/ARCHITECTURE.md#going-live) before using real money.

## Development

```bash
uv run pytest                              # the bot; no network or accounts needed
uv run --directory research pytest         # the experiments
uv run ruff check .                        # both
```

[CLAUDE.md](CLAUDE.md) has the working rules for this code, for people and for Claude Code.

## License

[MIT](LICENSE)
