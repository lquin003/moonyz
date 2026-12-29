# Predicting direction from news and its context

Item 5 of the to-do list, written on 2026-12-28. This is a plan; nothing here has been built.

**The question:** does Claude call the direction of a stock's reaction better when it sees the
situation around the news, and not only the article?

## What we know

From `moonyz-research delay`, on two years of 8-Ks. Moves are compared with the market.

- **No reader has shown a profit from our entry on.** Before costs, over ten trading days, Claude
  Opus 4.6 made +0.35% a trade (± 1.46) and the model trained on prices +0.55% (± 1.36). After costs
  both averages are below zero. The margins are wide enough to hide a small edge.
- **Speed alone adds little.** About 95% of the filings came out while the market was closed. Trading
  just before the news in Claude's direction would have added 0.64% (± 0.67) to our entry, before costs.
- **The reactions are large.** For the filings Claude made calls on, the price had moved 4.5% on
  average by our entry. Knowing the direction would be worth far more than being early.
- **Claude has not had a fair test at this.** Its calls matched the reaction 56% of the time (51% to
  60%, 459 calls). But its prompt asks for the move *after* the market has reacted, and shows it only
  the article. So today's setup shows no edge, which does not mean that agents cannot do it.

## What to predict

The move from the last close before the news to the next open, minus the market's move. Only filings
from outside market hours count: 1,353 of the 1,427 since September 2025, when the training data of
Opus 4.6 ends. On older news Claude may remember the outcome.

## What Claude sees, one layer at a time

1. **The article only**, but asked about the reaction. This is the score to beat.
2. **The company:** its earlier 8-Ks and guidance, and how the stock moved before the news.
3. **The market:** its trend and volatility, interest rates, and the company's sector.
4. **The world:** wars, elections, trade policy and central banks, from dated sources such as GDELT
   and the Federal Reserve's releases.

What analysts expected is probably the most useful input, because good results still disappoint when
more was expected. Dated history of it is usually paid, so find a source before relying on it.

## Rules for a fair test

- Everything shown must have been public before the filing. No web search: it would reveal the outcome.
- Compare the layers on the same filings, and with the logistic regression and always guessing the
  more common direction. The regression has to be retrained on this reaction first, because it now
  learns the move over ten days.
- Develop on September 2025 to June 2026 (902 filings). Use July to December 2026 (451) once.
- Some results from this period have already been seen, so confirm on news from after 2026-12-28.
- Write down the smallest improvement that counts before the first run.

## What so short a period can show

- 451 filings give a margin of about 4.6 points on accuracy, and more if filings from one week move
  together. Only a clear improvement will show.
- World events are the hardest to test. Filings from one week share the same wars and politics, and
  the final test has only 26 weeks. A good result for layer 4 needs more time to confirm.

## From accuracy to profit

The reaction is over by the open, and the bot trades only in market hours. A good score would prove
reading skill, not profit. Earning from it needs trading outside market hours, where costs are usually
higher and over half of the reaction was over within about 50 minutes, or a move that continues after
the open, which has not been found so far.

## Limits that stay

- The Claude call gets no tools. Plain code collects the context and passes it in as data, because
  news text cannot be trusted.
- Everything stays in `research/`. Estimate the Claude usage and ask the user before each run.

## Code to reuse

- `history.py`: replays, `TRAINED_BEFORE`, and batches that never hold two articles about one ticker
- `delay.py`: `early` for the overnight reaction, `estimate` for margins that treat a week as related
- `textmodel.py`: `walk_forward`, which tests each month on a model trained only on earlier ones
