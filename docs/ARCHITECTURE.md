# Architecture

```
 SEC 8-Ks ─┐
 wires ────┤   store,      match to      Claude        check quote    risk rules     paper broker
 FDA ──────┼─► dedupe ───► allowed ────► (no tools) ─► and ticker ──► (plain code) ─► or live MCP
 trials ───┘               tickers                                                      │
                                                          ledger ◄──────────────────────┘
                                                            └─► daily report
```

## The central rule

**Claude forms opinions. Plain code controls the money.**

Articles are untrusted text, and anyone can publish a press release. The Claude call that reads them
has no tools, no MCP servers and no account data. It returns a fixed-format signal: ticker,
direction, confidence, horizon, an exact quote, and a reason. Code then drops any signal whose quote
is not in the article or whose ticker was not matched to it. Code alone sets the size, applies the
limits and sends the order.

## Parts

| File in `src/moonyz/` | Job |
|---|---|
| `sources/` | Fetch and parse each feed |
| `universe.py` | Match articles to the tickers in `universe.csv` |
| `condense.py` | Shorten articles and skip routine filings, to save tokens |
| `analyst.py` | The only Claude call, and the checks on its answer |
| `risk.py` | Every trading rule, as pure functions |
| `broker/paper.py` | Simulated fills against real quotes |
| `broker/live.py` | Real orders, with its own repeat of the critical checks |
| `robinhood.py` | Sign-in, and the short list of MCP tools the program may call |
| `ledger.py` | SQLite record of articles, signals, decisions, orders and fills |
| `run.py` | The hourly cycle |
| `rubric.py`, `simulate.py` | Score signals and replay them, as pure functions |
| `null.py` | Random trades to compare the simulations with, also pure |
| `textmodel.py`, `lab.py` | The reader without AI, and how it is trained and tested |
| `archive.py` | Slow download of years of filings and daily prices, for training |
| `history.py` | Past news, saved Claude answers and past prices |
| `dashboard.py`, `dashboard.html` | The recommendations page |

## What Claude is shown

`condense.py` shortens articles in plain code before Claude reads them. It leaves out the SEC cover
page, legal wording and contact details, always keeps the first 150 words, and then stops at
`max_words`. Sentences are never reworded, and quotes are checked against the full article. Filings
that only cover routine matters, such as shareholder votes, are not sent at all, unless a chief
executive or finance chief is changing.

Measured on 1,127 past articles, this halves the text. It keeps about 97% of the quotes that Claude
had based its calls on, and skips filings behind 2 of 495 calls. Those quotes all come from the first
1,500 words, so this says nothing about news further down.

Odd text is handled where it is read, by rules drawn from 12,195 past filings: attached PDFs stored as
characters, hidden machine labels and invisible characters are removed. Text that still looks garbled
is not sent to Claude, and is listed under Problems so that a new rule can be added.

## The hourly cycle

At :35 every hour, day and night:

1. Resolve unfinished orders, then check exits (market hours only). This comes first so a broken
   feed cannot delay a stop-loss.
2. Pull the feeds. New articles about an allowed ticker get their full text.
3. Make **at most one** Claude call, covering up to 10 articles of 900 words. No relevant news
   means no call. Extra articles wait for the next hour.
4. Check exits again, then consider buys (market hours only). Overnight signals wait for the open
   and face current prices.
5. Write the report.

If the computer was asleep, the next run picks up what is still in the feeds. PR Newswire lists only
its newest 20 releases per feed, so a long sleep, or a very busy hour, loses some.

## Limits

Set in `config.toml` for a $500 account:

- **Size:** $50 for large companies and ETFs; $25 for small caps, biotech, inverse ETFs and paper
  shorts.
- **Count:** 6 positions, at most 2 small cap or biotech and 1 inverse ETF. Paper shorts: 3 more.
- **Buying:** $100 a day, from settled cash.
- **Exits:** an 8% loss (15% for small caps and biotech), 15 trading days (5 for inverse ETFs), or
  confident news the other way.
- **Halts:** a 3% loss in a day stops buys for the day. A 10% fall from the peak stops buys until
  `moonyz reset-halt`.
- **Skipped:** news over 24 hours old, unless it came out after the last close; stale quotes; wide
  spreads; prices under $3; halted stocks.

## Betting on falling prices

Real short selling needs a margin account with at least $2,000 at Robinhood, and Robinhood's agent
documentation describes only long orders.

- **Paper mode** simulates shorts on single companies, with an assumed borrow fee. They are reported
  separately and never affect the simulated cash.
- **Both modes** can buy an unleveraged inverse ETF (SH, PSQ or RWM) when at least five companies
  have confident bad news within 24 hours and good news is at most half as common.
- **The live broker** refuses shorts, and refuses to sell more than is held.

## Recommendations and simulation

`moonyz review` turns signals into scored recommendations and replays them several ways. It is separate
from trading: it reads the ledger, never writes to it, and has no access to a broker.

1. **Score.** `rubric.py` gives each signal 0 to 100 points from its confidence, kind of news, source,
   freshness, and how much of the move has already happened. The same signal and prices always give
   the same score. Claude's own answer can vary, so it is saved once and reused.
2. **Simulate.** `simulate.py` trades the scores under a moderate, an aggressive and an ultra
   aggressive profile, each with $50,000 of simulated cash. The bot's own paper account is separate. Entries are at the next hourly open and exits at an hourly close.
3. **Compare with luck.** `null.py` swaps every trade for a random ticker of the same tier, keeping
   the dollars, direction, entry time and holding time, and repeats that 10,000 times with a fixed
   seed. A second version also picks random days.
4. **Show.** `dashboard.py` writes `dashboard.html` to the private folder.

`moonyz backtest` first collects past 8-Ks, plus other matched news already in the ledger, and has
Claude read them once. It makes several Claude calls, outside the hourly cycle. No batch holds two
articles about one ticker, because the later one could reveal the outcome of the first. Claude is told
to judge each article as of the hour it would have been seen, since it can see today's real date.

Weights and profiles are in `rubric.toml`. The weights were set by judgement before any
results were seen. The profiles were replaced once afterwards, because the conservative one never traded.
Changing them to improve a replay of a few dozen signals would only fit noise.

### Which model may read the past

A model that was trained on a period may remember what happened in it. `backtest` therefore refuses a
period that starts before the model's training data ends (`TRAINED_BEFORE` in `history.py`). For a
full year, use an older model: `moonyz backtest --days 365 --model claude-opus-4-6`. Answers are kept
per model, and a run that stops partway continues where it left off.

The ticker list was chosen in December 2026, so it leaves out companies that did badly enough to drop
from view. That flatters profits over a past year, but not the comparison with random picks, which
draws from the same list.

### The reader without AI

`moonyz learn` trains a model that uses no AI when it runs. It asks fixed yes-or-no questions of each
article (was guidance raised, did the trial fail, who left), counts rising and falling figures, and
looks at how far the price has already moved. Logistic regression sets the weight of each answer.

- **`opus`** learns to repeat the calls of the Claude model that read the same articles.
- **`market`** learns which articles were followed by the stock beating the market over 10 sessions.

Each month is judged by a version trained only on earlier months, and `market` only on results that
were already in. The questions and settings were fixed before any of the year's results were seen.
The final weights are saved, and only applied to news from after they were trained. It is a research
tool: it does not feed the hourly cycle and cannot trade.

Prices come from Yahoo's unofficial chart service, which may stop working. Only ticker symbols are
sent.

## Threats and failures

| What could happen | What stops it |
|---|---|
| An article tells Claude to trade | No tools; only matched tickers; size set in code |
| A company hypes its own stock | Cannot be fully prevented. Allowed list, small sizes, and caution in the prompt limit the damage |
| Old news is posted as if it were new | Checked twice: the article's age, and the date of the event itself. If the article gives no event date, no trade |
| Claude invents a fact | The quote must appear word for word in the article |
| Claude is given tools by a settings change | The answer is thrown away if any tool or MCP server was present |
| An order's result is unclear | Marked unknown and looked up on the next run; never retried |
| The same news twice | Order IDs are derived from the signal, so a repeat does nothing |
| Robinhood and the ledger disagree | Trading stops until a person looks |
| Sign-in expires, or a feed or quote is missing | No trade; listed under Problems in the report |
| Live trading switched on by accident | Needs `mode = "live"` **and** a local `LIVE_UNLOCKED` file |
| Secrets in a public repo | All private data lives outside the repo |

## Known limits

- **Paper trading tests the system, not the strategy.** If trades averaged +1% with an 8% standard
  deviation, showing it reliably (80% power, 5% two-sided) would take about 500 independent trades.
- **The replay is not proof either.** `moonyz backtest` covers about a month, mostly SEC filings, and
  uses hourly prices with assumed costs. It is only fair for news from after the model's training data
  ends (October 2026 for Sonnet 5.6), or Claude may already know how it turned out.
- **Stop-losses are checked hourly,** and only while the computer is awake. Robinhood holds stop
  orders for whole shares only, so it cannot guard these small fractional positions. Prices can also jump past
  them, especially in biotech.
- **Paper shorts flatter the result.** Many small caps are expensive or impossible to borrow.
- **Unscheduled market closures** are not in the calendar; stale quotes stop trading on those days.
- **Trial registry dates are updates,** not the day a trial stopped. Entries that do not say when it
  stopped are not traded, which is most of them.

## Status

| Part | State |
|---|---|
| News, matching, analyst, risk rules, ledger, paper broker | Built and tested |
| SEC filings | Tested on sample data; needs `SEC_CONTACT` to run live |
| Robinhood sign-in, prices and account reading | Working against Robinhood |
| Robinhood orders | Written from Robinhood's tool schemas and tested on a fake server. Locked, and never sent for real |

## Going live

- [x] Robinhood tools mapped and quotes working
- [ ] At least 6 weeks of paper trading with no mismatches, duplicate orders or broken limits
- [ ] Deposit, then set `mode = "live"` and position sizes of $10 in `config.local.toml`
- [ ] Create `~/.local/state/moonyz/LIVE_UNLOCKED`
- [ ] After two clean weeks, move to full limits
