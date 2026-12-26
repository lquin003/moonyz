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
| `moonyz news` | Today's news, with links and what moonyz did with each item |
| `moonyz start` | Run in the background: once now, then hourly. Off again after a restart |
| `moonyz start --always` | The same, and also start with the computer |
| `moonyz kill` | End everything now, including a cycle in progress |
| `moonyz status` | Whether it is running, and when it runs next |
| `moonyz stop` / `resume` | Keep running but block, or allow, all orders. Stop-losses are blocked too |
| `moonyz reset-halt` | Clear the 10% drawdown halt |

Limits are in `config.toml` and allowed tickers in `universe.csv`. Personal overrides go in
`~/.local/state/moonyz/config.local.toml`. Account data, tokens, trades and reports stay in that
folder, outside the repo.

## Tests

```bash
uv run pytest
```
