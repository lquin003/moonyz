# moonyz

News-driven trading agent. Claude reads articles and returns signals; plain code decides and sizes
every trade. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before changing how trades happen: it
holds the design, threat model, limits and go-live checklist.

## To do

At the start of each session, show this list to the user and ask which item to work on, unless they
have already asked for something else. Don't start an item without being asked. Tick items off when
they are done, and add new ideas here.

- [ ] **1. Neural network.** *Paused on 2026-12-29 until item 5 is settled.* Train one and compare it with the logistic regression in
  `research/src/moonyz_research/textmodel.py`, on the same articles and the same unseen months.
  Include boosted trees as a middle step. Choose settings on earlier years and use the last 12 months
  once, as the final test.
- [ ] **2. Most reliable news source.** *Paused on 2026-12-29 until item 5 is settled.* Find which source to focus trades on. Measure three things
  separately: whether it arrives, whether it is accurate and early, and whether it improves
  predictions on unseen months.
- [ ] **3. Ten years of news** from the sources chosen in item 2. The SEC part is done:
  `moonyz-research download` saved all 12,297 8-Ks of the companies in `universe.csv`, and running
  it again fetches only new ones. Download one at a time, because the SEC refuses requests that come
  too fast. Hourly prices go back only two years, so use daily ones.
- [x] **4. Existing projects.** Done on 2026-12-28: nothing worth copying as a trading model, but
  useful testing methods. Read [research/EXISTING_PROJECTS.md](research/EXISTING_PROJECTS.md) before
  starting item 1.
- [ ] **5. Predict direction from news and its context.** Speed gains little until we can tell which
  way a stock will move. Test whether Claude calls the reaction by the next market open better when it
  also sees investor expectations, market trends and world events (wars, politics, central banks). Use
  only news from after the model's training data ends: since September 2025 for Opus 4.6. Test the
  kinds of context together as well as apart. *On 2026-12-29 Claude with everything did not pass the bar,
  so the free no-AI model comes first. Confident calls, straddles and earnings surprises were tested the same
  day: surprises call the reaction, but nothing tradable was found after the open.* Read "What analysts
  expected" in [research/DIRECTION.md](research/DIRECTION.md), and make no more Claude calls for this without asking.

## Commands

```bash
uv sync
uv run pytest                                  # the bot's tests, a few seconds, no network
uv run --directory research pytest             # the tests of the experiments
uv run pytest tests/test_risk.py -k halts      # one test
uv run ruff check .                            # both
```

Don't run `ruff format`: the code isn't formatted with it, so it would rewrite most files.

These touch real services or the user's private data, so run them only when asked:

- `moonyz run`: fetches feeds, spends Claude usage, reads Robinhood quotes, writes to the ledger, and
  places orders if live mode is on
- `moonyz review`: fetches prices from Yahoo and reads the ledger; no Claude, no orders
- `moonyz login`, `start`, `kill`, `stop`, `resume`, `reset-halt`
- `moonyz-research backtest`: fetches SEC filings and makes several Claude calls
- `moonyz-research download`: fetches thousands of SEC filings, for hours. Never run two at once
- `moonyz-research everything`: estimates and grades saved answers; with `--calls N` it makes N Claude calls
- `moonyz-research mood`: slow downloads from FINRA, Wikipedia and GDELT; no Claude, no orders
- `moonyz-research world` and `context`: fetch market data and newspaper indexes; no Claude, no orders
- `moonyz-research expectations`: reads saved data; with `--download`, slow requests to DoltHub
- `moonyz-research options`: slow download of past option prices from DoltHub; no Claude, no orders
- `moonyz-research select`, `confident` and `charts`: read saved results only; no network, Claude or orders
- `moonyz-research direction`: makes up to 80 Claude calls; none with `--calls 0`
- `moonyz-research learn`, `review`, `delay` and `worth`: fetch prices from Yahoo; no Claude, no orders

Put `uv run --project research` in front of `moonyz-research`, and `uv run` in front of `moonyz`.

## Bot and research are separate

- `src/moonyz/` is the bot: what a production version needs, including `review` of its own signals.
- `research/` holds the experiments: replays, training data and models. It has its own
  `pyproject.toml`, lock file and environment, and may never reach production.
- Research imports the bot. **The bot never imports research**, and needs none of its dependencies.
- New models and training code go in `research/`. Moving one into the bot is the user's decision; see
  [research/README.md](research/README.md).

## Never do these

- Create `LIVE_UNLOCKED`, set `mode = "live"`, or place a real order. The user does this by hand.
- Give the Claude call in `analyst.py` tools, MCP servers or account data. It reads untrusted text.
- Retry an order whose result is unclear. It is marked `unknown` and looked up on the next run.
- Add to `READ_TOOLS` or `ORDER_TOOLS` in `robinhood.py`, or loosen a limit, unless asked.
- Print or commit anything from `~/.local/state/moonyz`. It holds tokens, trades and account data.

## Rules the code depends on

- `rubric.py`, `simulate.py` and `null.py` are pure too, and must never reach a broker or write to the ledger.
- `risk.py` is pure: no network, clock or database. Pass in `now` and the data it needs.
- `broker/live.py` repeats checks made earlier on purpose. Don't remove them as duplicates.
- When unsure, don't trade. Missing or odd data raises `BrokerError`, which ends trading for that
  cycle. The broad `except Exception` blocks exist for this, and ruff's BLE001 is off because of it.
- The order in `Agent.cycle` matters: exits run before news, so a broken feed can't delay a stop-loss.
- After hours, only paper trades are opened, and only if the expected return beats the costs
  (`risk.check_after_hours`). `confidence_worth` comes from `moonyz-research worth`; don't raise it
  without a measurement. Nothing is closed after hours, and those prices never set a lasting halt.
- At most one Claude call per cycle.
- Order IDs come from the signal ID, so a repeated signal does nothing. The ledger records an order
  before it is sent.
- Datetimes are timezone-aware. Trading days and "today" use New York time (`market.NY`), and holding
  periods count trading sessions, not calendar days.

## Coding rules

You are an expert software engineer. Write human-readable code as much as possible.

- **Avoid nested loops.** Use a helper function, a comprehension or a NumPy operation instead.
- **Use informative variable names.** Avoid names such as `x`, `tmp` or `d2` that don't say what they
  hold.
- **Comment every section of the code** to describe what it is doing.

## Common changes

- **Limit or setting:** `config.toml` and the matching model in `config.py`, which rejects unknown
  keys. Update the limits in `docs/ARCHITECTURE.md` too.
- **Rubric or simulated profile:** `rubric.toml`. Raise `version`, and don't tune it to replay results.
- **No-AI model:** questions and settings are at the top of `research/src/moonyz_research/textmodel.py`. Raise `VERSION`, and don't
  tune them to test results.
- **Ticker:** add a row to `universe.csv` (tier `large`, `small`, `etf` or `inverse`; aliases split by
  `|`). Aliases match without regard to case, so avoid common words. No leveraged funds.
- **News source:** a module in `sources/` with `pull(env)` and `full_text(article, env)`, then add it
  to `SOURCES` in `run.py` and `SOURCE_NAMES` in `report.py`. Fetch with `base.fetch`, parse XML with
  `defusedxml`, and check the URL's host before fetching a full article.
- **Ledger table:** tables are made with `CREATE TABLE IF NOT EXISTS` and there are no migrations, so
  a changed column won't reach an existing database.

## Tests

`tests/samples.py` has ready-made news, prices and a fake Claude, and is shared with `research/tests`.
`tests/conftest.py` has a fake market and `make()`, which builds a whole agent.
`tests/test_live.py` has the fake Robinhood. Tests must not use the network or the real state folder.
A change to a trading rule needs a test on each side of its limit.

## Gotchas

- `MOONYZ_HOME` moves the state folder, but `deploy/moonyz.service` doesn't pass it on, so background
  runs always use the default folder.
- `moonyz stop` also blocks stop-losses.
- `moonyz run` exits with 1 if anything went wrong, even one missing feed. Details are under Problems
  in the report.
- Paper results test the system, not the strategy. Don't describe them as evidence that it makes
  money.
