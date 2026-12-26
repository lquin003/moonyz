# moonyz

A trading agent that reads company news once an hour, asks Claude what it means, and trades through
[Robinhood's MCP server](https://robinhood.com/us/en/support/articles/trading-with-your-agent/).
Claude forms opinions; plain code controls the money.

> **Status:** simulated trading only. Quotes need a Robinhood sign-in, and the translation to
> Robinhood's tool arguments is not written yet, so no trade of any kind happens until it is.
> See [Status](docs/ARCHITECTURE.md#status).

This is a personal experiment, not financial advice. It has not been shown to make money. You can
lose everything you put in the account.

## How it works

News (SEC 8-Ks, PR Newswire, FDA, ClinicalTrials.gov) → match to an allowed ticker → one Claude call
with no tools → risk rules in code → simulated or real order → ledger and daily report.

The design, threat model and limits are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

Needs Linux, [uv](https://docs.astral.sh/uv/), and [Claude Code](https://code.claude.com).

```bash
uv sync
mkdir -p ~/.local/state/moonyz
cp .env.example ~/.local/state/moonyz/.env    # then fill it in
chmod 600 ~/.local/state/moonyz/.env
uv run moonyz login                           # opens Robinhood in your browser
uv run moonyz run --once
```

| Command | What it does |
|---|---|
| `moonyz run --once` | One full cycle |
| `moonyz report` | Today's trades, decisions, Claude usage and problems |
| `moonyz stop` / `resume` | Block or allow all orders. While stopped, stop-losses don't run either |
| `moonyz reset-halt` | Clear the 10% drawdown halt |
| `moonyz install-timer` | Install the hourly systemd timer without starting it |

Limits are in `config.toml` and allowed tickers in `universe.csv`. Personal overrides go in
`~/.local/state/moonyz/config.local.toml`. Account data, tokens, trades and reports stay in that
folder, outside the repo.

## Tests

```bash
uv run pytest
```
