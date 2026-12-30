# Predicting direction from news and its context

Item 5 of the to-do list, written on 2026-12-28. **Where it stands on 2026-12-29:** no reader has shown an
edge that could be traded. Claude is on hold, and the free no-AI model comes first. Earnings surprises call the
reaction, but nothing is left after the next open. See "What analysts expected".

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

## First result: the article only (2026-12-29)

Complete: Claude answered all 766 development filings. The final test has not been used.

| Reader | Accuracy | Small companies | Caught per call, before costs | Accuracy after the first after-hours price |
|---|---|---|---|---|
| Claude Opus 4.6 | 54.2% ± 3.5 | 58.7% ± 7.9 | 0.81% ± 0.36 | 48.7% ± 2.8 |
| No-AI model, trained on 8,436 older filings | 54.0% ± 3.1 | 51.5% ± 6.2 | 0.56% ± 0.40 | 50.1% ± 4.4 |
| Always the more common direction | 47.7% ± 3.7 | 50.6% ± 8.1 | 0.08% ± 0.31 | 42.7% ± 3.6 |

- Claude beats always guessing one direction by 6.6 points (± 4.6), which passes the bar set below. It
  does not beat the no-AI model: 0.2 points (± 4.4).
- **That bar was easier than it looks.** The more common direction in the older filings was up, but only
  47.7% of these filings went up, so the guess did worse than a coin flip. Against 50%, Claude is ahead
  by 4.2 points (± 3.5), which is less than the 5 points asked for.
- **Neither can call the part we could trade.** After the first after-hours price, both are no better
  than a coin flip.
- Claude looks best on small companies, but that is one of several groups looked at, so it needs
  confirming. The lead shrank from 63.4% to 58.7% once the missing filings were in.
- Claude scored 56.6% (± 5.1) on the older half and 51.9% (± 4.6) on the newer half. The margins overlap,
  so this may be chance, but it no longer rules out that Claude remembers some older outcomes.
- An earlier version of this section covered 620 filings and gave Claude 55.9%. The 146 added later are
  mostly from the newer months.

## Second result: context in the no-AI model (2026-12-29)

`moonyz-research context` compares seven versions of the no-AI model. Their variables and equations are in
`context.py` and `context_lab.py`, and were fixed before the first run. World events are measured by
newspaper indexes of policy uncertainty and geopolitical risk, with interest rates, oil and the dollar.
The last version is the user's idea: one score for the company and one for the market and world.

Accuracy on large companies:

| Version | Part we could trade (502) | Whole reaction, 2020 to Aug 2025 (3,798) | Against article only, same 3,798 |
|---|---|---|---|
| Article only | 52.8% ± 5.0 | 51.5% ± 1.6 | |
| Company only | 47.8% ± 4.9 | 49.2% ± 1.7 | -2.3 ± 2.1 |
| Market and world only | 45.6% ± 3.6 | 50.6% ± 1.6 | -0.9 ± 2.0 |
| Article + company | 50.8% ± 5.0 | 51.0% ± 1.6 | -0.5 ± 1.4 |
| Article + market and world | 51.0% ± 4.4 | 52.4% ± 1.6 | +0.9 ± 1.2 |
| Everything, separately | 50.8% ± 4.5 | 50.7% ± 1.6 | -0.8 ± 1.5 |
| Article + two scores | 52.4% ± 5.1 | 52.1% ± 1.5 | +0.6 ± 0.9 |

- **No version passes the bar, and context adds nothing clear.** On the 3,798 older filings, no version
  with context beats the article alone by more than its margin.
- The product of the two scores has a weight above zero (+2.99 ± 2.49), a hint that they matter together.
  It is one of many weights looked at, and accuracy on unseen filings did not clearly improve.
- The test can find such an effect: a planted signal that works only when company and world agree was
  called right 63% of the time with a product, and 52% without.
- Each version learned the whole reaction, not the part we could trade, for lack of older hourly prices.
- What analysts expected was still missing here. It was tested later, see "What analysts expected".
- By the rules below this does not end the idea. Claude has not been tested with everything together.

## Third result: short interest, sentiment and peers (2026-12-29)

Seven more variables, called the mood: short interest (FINRA), the tone of economic news (San Francisco
Fed), and how other companies of the sector reacted to their results in the last two weeks. They were
fixed before the run. News tone about each company is not included: GDELT refused most requests, and
only 14 of the 92 companies have any.

Accuracy on large companies:

| Version | Part we could trade (502) | Whole reaction, 2020 to Aug 2025 (3,798) | Against article only, same 3,798 |
|---|---|---|---|
| Article only | 52.8% ± 5.0 | 51.5% ± 1.6 | |
| Mood only | 42.2% ± 3.8 | 50.9% ± 1.6 | -0.6 ± 1.9 |
| Article + mood | 52.4% ± 4.7 | 52.3% ± 1.5 | +0.8 ± 1.1 |
| Everything + mood | 51.4% ± 4.2 | 51.4% ± 1.6 | -0.1 ± 1.6 |
| Article + three scores | 52.6% ± 5.1 | 52.3% ± 1.6 | +0.8 ± 0.9 |

- **Still no version passes the bar, and nothing clearly beats the article alone.**
- Mood only did worse than a coin flip on the newer filings. That is no reason to bet the other way: on
  the older filings, which are seven times as many, it was a coin flip.
- Eleven versions have now been graded on the same development filings. The more are tried, the more
  likely it is that one looks good by chance, so a small lead means little.

## Fourth result: Claude with everything (2026-12-29)

Claude Opus 4.6 read 429 of the 502 large-company filings with full context, from September 2, 2025 to
May 4, 2026. All readers below are graded on those 429, on the part we could trade.

| Reader | Accuracy | Per filing, before costs | Per filing, after costs |
|---|---|---|---|
| No-AI model, article only | 51.5% ± 5.4 | +0.12% ± 0.27 | -0.08% ± 0.27 |
| Claude, article only | 48.7% ± 3.5 | -0.01% ± 0.25 | -0.15% ± 0.25 |
| Claude, everything | 53.1% ± 4.2 | +0.01% ± 0.26 | -0.14% ± 0.26 |

- **Claude does not pass the bar on these filings.** It is below 55%, not clearly better than the no-AI
  model (+1.6 ± 7.3) or than itself with the article only (+4.4 ± 5.5), and earns nothing before costs.
- **By the rule below the idea is not settled,** because the margin still includes 55%.
- Claude was seldom sure. It answered exactly 50% on 114 filings, which counts as half right and no trade.
  Where it picked a side it was right 54.3% (± 5.8) of the time.
- **The test was stopped early, after seeing results.** The user decided to go back to the free model. On
  the 73 filings left Claude would need about 66% to reach 55% overall. Small companies were not tested.
- The no-AI model has no edge either. On all 502 filings it made +0.10% (± 0.31) a filing after costs from
  September to December 2025, and -0.15% (± 0.37) from January to June 2026. The five best filings added 58
  points to the sum and the five worst took away 48, so a few big moves decide the outcome.
- A flaw was fixed on the way: an answer of exactly 50% was charged trading costs, though it is no trade.
  Accuracy was not affected.
- It took 150 calls, 1.28 million tokens in and 288,000 out.

## Now: improve the free model

Choose every change on the filings from 2020 to August 2025 only. Then check the one chosen setup once on
the development filings, which have already been used for eleven versions. July to December 2026 stays
untouched for the final test.

1. **Trade only when the model is confident,** and measure whether surer calls do better.
2. **Predict the size of the move too,** and skip moves too small to cover the costs.
3. **Add earnings surprise:** results compared with what analysts expected. Done, see "What analysts expected".

**Steps 1 and 2 were tested on 2026-12-29 and did not hold up.** `moonyz-research select` compares eight
rules on three versions, all fixed before the run. It chooses on 2021 to 2023 and confirms on 2024 to
August 2025. The development filings were not used.

| Large companies, whole reaction, after costs | 2021 to 2023 | 2024 to Aug 2025 |
|---|---|---|
| Every filing (article + three scores) | -0.04% ± 0.14 (1,979) | -0.16% ± 0.23 (1,011) |
| Chosen: the surest 10% (article + three scores) | +0.86% ± 0.69 (144) | -0.32% ± 1.00 (77) |

- The best of 24 combinations looked good on the years it was chosen on and lost money on the next ones, so
  it was not taken to the development filings.
- Being surer helps a little: the most sure fifth was right 55.9% (± 4.2) of the time. But the model
  promised 61.8%, so it is too sure of itself.
- **The size of a move can be predicted.** Predicted and real sizes agree in rank by 0.59. The fifth
  expected to move least moved 0.5% on average, the fifth expected to move most 5.0%. This says nothing
  about direction, and skipping small moves did not make the trades pay.
- For small companies the chosen rule, the surest 50% with the article only, lost 0.45% (± 0.95) and then
  0.08% (± 1.82) a trade. The margins are too wide to say more.

Hourly prices go back only two years, so steps 1 and 2 are tuned mostly on the whole reaction. That is not
the part we could trade, and a gain there may not carry over.

### Confident calls and straddles (2026-12-29)

`moonyz-research confident`, large companies, filings before the development period. Rules fixed before the run.

**Confident calls still lose.** The model's confidence is first corrected with earlier years. It deserved
0% of it in 2021 and 39% in 2024 and 2025.

| Corrected chance, whole reaction, after costs | 2021 to 2023 | 2024 to Aug 2025 |
|---|---|---|
| At least 52.5% | +0.24% ± 0.58 (139) | -0.06% ± 0.44 (299) |
| At least 55% (main bar) | -0.17% ± 1.23 (29) | -0.16% ± 1.07 (58) |

**Straddles lose too.** Bought at the ask before results and sold at the bid after them, in percent of the price paid.

| Straddles | 2021 to 2023 | 2024 to Aug 2025 |
|---|---|---|
| Every one | -7.1% ± 2.4 (700) | -7.6% ± 3.6 (402) |
| Cheapest 50% | -6.6% ± 4.0 (354) | -6.5% ± 4.8 (260) |
| Cheapest 25% | -6.8% ± 5.7 (177) | -7.8% ± 7.8 (126) |
| Cheapest 10% | -14.7% ± 8.1 (65) | -11.8% ± 10.6 (55) |

- About a quarter of them gained anything. The spread alone was 7% to 13% of the price.
- Without the article, predicted and real sizes agree in rank by 0.40, against 0.59 with it.
- Buying where the model finds options cheap did not help.
- **A flaw in the rule:** the database lists different expiries on different weekdays, and a longer option costs
  more. So "cheap" partly means "short". Short and long ones both lost in both periods (-6.6% to -8.4%).
- 1,335 of 1,614 filings had prices: 61 had none for buying, 181 none on the day of the sale, and 37 no option
  listed on both days. The median move was 2.5% for those with prices, and 3.6%, 2.3% and 1.7% for the others.

### What analysts expected (2026-12-29)

`moonyz-research expectations`: forecasts as they were on the Sunday before each filing, and the surprise. Variables,
targets and the pass rule were fixed before the run. Filings with results of large companies: 846 and 486.

| Version | Accuracy 2021 to 2023 | After costs | Accuracy 2024 to Aug 2025 | After costs |
|---|---|---|---|---|
| **Main: next open to the tenth day** | | | | |
| Article | 49.3% ± 3.4 | -0.37% ± 0.33 | 53.5% ± 5.5 | +0.06% ± 0.81 |
| Expectations only | 50.5% ± 4.4 | -0.21% ± 0.40 | 54.9% ± 4.8 | +0.17% ± 0.76 |
| Article + expectations | 52.2% ± 3.4 | -0.14% ± 0.37 | 51.2% ± 5.9 | -0.19% ± 0.73 |
| **Whole reaction: last close to next open** | | | | |
| Article | 50.8% ± 3.4 | -0.20% ± 0.30 | 51.2% ± 4.3 | -0.15% ± 0.47 |
| Expectations only | **57.8% ± 3.3** | **+0.51% ± 0.32** | **58.2% ± 4.7** | **+0.86% ± 0.46** |
| Article + expectations | 55.8% ± 2.8 | +0.45% ± 0.31 | 54.9% ± 4.6 | +0.42% ± 0.46 |

- **No version passes.** After the next open nothing is left that these models can call. The development filings and
  the final test were not used.
- **The surprise does call the reaction, on both stretches of time.** It is the first input that does. But the
  whole reaction starts before the news, so this is not a profit that could have been made.
- **It is the surprise, not the forecasts.** With only what was known before the news, accuracy on the reaction
  was 51.7% and 50.2%. This check was added after the first run.
- The article adds nothing to the surprise. The words may only add noise.
- After correcting the confidence, 0 to 22 calls reached break-even in each period: too few to judge.
- Straddles with the forecasts in the size model still lost 6.5% to 18.0% under every rule.
- 91% of the 2,437 filings hold the reported number. Since 2020, 98.8% have a forecast and 87.7% a surprise. The
  others stay in, marked as unknown. Ten surprises were compared by hand with the filings, and all were right.
- 2024 to August 2025 has now been used for several tests.

**By the plan, no more covariates are added for direction after the open.** Open question: how much of the reaction to
a surprise is left at the first after-hours price? That can be tested on filings with hourly prices, since
December 2024.

## Revised plan (2026-12-29)

Written after the article-only result and before any test with context. Where an older section
differs, this one counts.

1. **The main score is the part we could trade:** the move from the first after-hours price to the next
   open. The move from the last close to the next open becomes the second score. The user is willing to
   adapt the bot to trade after hours if this works.
2. **A higher bar, on the main score.** A reader passes only if all of these hold:
   - at least 55% accuracy, with the whole margin above 50%, a coin flip
   - more accurate than the no-AI model and than Claude with the article only, on the same filings, with
     a margin that excludes zero
   - an average catch above zero after costs
3. **Test the contexts together, not only one by one.** Company context and world events may each show
   nothing alone and still matter in combination: a rate decision may hurt only companies with much debt.
   So no kind of context has to prove itself before the next is tried. Compare, on the same filings:
   - the article only
   - the article and the company
   - the article, the market and the world
   - the article and everything
4. **The free test comes first.** Run those four versions with the no-AI model. It learns the whole
   reaction from the 8,436 older filings, because hourly prices go back only two years, and is scored on
   both moves. A plain regression only adds effects up, so it also needs terms that combine company and
   world context. Use a few, chosen before the run.
5. **Then Claude,** with everything first, because that is the real test of the idea. The versions in
   between show where a gain comes from, and are only worth their tokens if there is one. No gain in step 4 does
   not cancel this step. Show the user the result and an estimate of the tokens, and ask before the run.
6. **Large companies first.** They decide the main score. Small companies follow, see below.
7. **The final test is for one chosen setup,** and only if it passes the bar in point 2.

### How Claude is tested with everything

`moonyz-research everything` estimates the cost and grades the saved answers. `--calls N` asks Claude more. See `claude_context.py`.

- Claude sees the article, the company (moves, four earlier filings and their reactions, short interest),
  the market, rates and oil, the newspaper indexes, and the world events of three days.
- It also sees the first price after the news, and is asked only for the move from there to the next open.
- Only filings with the same last close are read together. Otherwise the market context of a later
  filing could give away how an earlier one turned out. This takes more calls.
- What analysts expected is not included. Neither are Federal Reserve statements, except through rates.
- Sentiment comes from the tone of economic news (San Francisco Fed), not from asking investors. News
  tone about each company is left out: GDELT refused most requests, and only 14 companies have any.

**The first after-hours price is a clue, not a gain:** it has moved before anyone can trade. For large companies it was
1.6% from the last close, and another 1.6% was left until the open, in either direction. Trading in the
direction of the first move earned -0.05% (± 0.26) from December 2024 to August 2025 and -0.09% (± 0.23)
after that, before costs.

### When to drop the idea

The user will drop it once it has been tested sufficiently. **That takes a test of
Claude with everything together,** which is the fourth result above. A weak result from the no-AI
model, or from one kind of context, is never enough. After that test, on large companies:

- **Drop it** if the whole margin lies below 55% on the main score. An edge big enough to matter is
  then unlikely.
- **Not settled** if the margin includes 55% but the bar is not passed. Wait for newer filings or improve
  the context, with the user's agreement. Do not call this a failure or a success.
- **Go on** to the final test if the bar is passed. If the final test fails, drop it.

### Next: small biotechs and failed trials

The user's idea, to be planned after large companies. When a trial fails at a company with only one or two
drugs, the direction is fairly clear, so the question is different: how much of the fall is left at the first price
we could trade? It needs its own test, with the number of drugs in the pipeline as it was known at the time,
and the cost and availability of borrowed shares. The bot cannot short with real money today. The 81%
below describes the average small-company filing, not these events, whose moves are much larger.

### Why 55%, and why large companies matter most

With the costs assumed below, a trade there and back costs about 0.2% for a large company and 1% for a small one.
A perfect reader could catch about 2.1% and 1.6%. If right and wrong calls move equally far, breaking even
takes about 55% accuracy for large companies and about 81% for small ones. So report the two apart: small
companies are unlikely to pay after hours, even with a good reader. After-hours costs have not been
measured and are probably higher, which would raise both numbers.

**55% is not the right bar for every trade** (added on 2026-12-29). Break-even is 50% plus half the costs divided by
the average move. Around results since 2020 it is 52.8% for large companies on the whole reaction (3.5% on average) and
52.2% from the next open to the tenth day (4.5%). For small ones it is 60.6% and 55.0%. This assumes that right and
wrong calls move equally far, so the result after costs decides, not the accuracy.

## What to predict

The move from the last close before the news to the next open, minus the market's move. Only filings
from outside market hours count: 1,353 of the 1,427 since September 2025, when the training data of
Opus 4.6 ends. On older news Claude may remember the outcome.

**The main score since the revised plan, for the part we could trade:** the move from the first after-hours price to the next
open. That first price came 45 minutes after the news for large companies and 52 for small ones
(medians). By then about half of the reaction was over for large companies, and two thirds for small
ones. A perfect reader could still have caught about 2.1% and 1.6%, before costs.

## What Claude can see

These are the kinds of context. The revised plan tests them together as well as apart.

1. **The article only**, but asked about the reaction. This is the score to beat.
2. **The company:** its earlier 8-Ks and guidance, and how the stock moved before the news.
3. **The market:** its trend and volatility, interest rates, and the company's sector.
4. **The world:** wars, elections, trade policy and central banks, from dated sources such as GDELT
   and the Federal Reserve's releases.

What analysts expected is probably the most useful input, because good results still disappoint when
more was expected. DoltHub has free forecasts, saved every Sunday since October 2017.

## Rules for a fair test

- Everything shown must have been public before the filing. No web search: it would reveal the outcome.
- Compare the layers on the same filings, and with the logistic regression and always guessing the
  more common direction. The regression has to be retrained on this reaction first, because it now
  learns the move over ten days.
- Develop on September 2025 to June 2026 (902 filings). Use July to December 2026 (451) once.
- Routine and unreadable filings are left out, which leaves 766 to develop on and 413 for the test.
- Some results from this period have already been seen, so confirm on news from after 2026-12-28.
- For the article-only test, an improvement counted if it was at least 5 points of accuracy and its margin
  excluded zero. This was set before the first run. The bar in the revised plan replaces it.

## What so short a period can show

- 413 filings give a margin of about 4.8 points on accuracy, and more if filings from one week move
  together. Only a clear improvement will show.
- World events are the hardest to test. Filings from one week share the same wars and politics, and
  the final test has only 26 weeks. A good result for layer 4 needs more time to confirm.

## From accuracy to profit

The reaction is over by the open, and the bot trades only in market hours. A good score would prove
reading skill, not profit. Earning from it needs trading outside market hours, where costs are usually
higher and over half of the reaction was over within about 50 minutes, or a move that continues after
the open, which has not been found so far.

Later on 2026-12-29 the user decided to allow after-hours trades whenever the expected return is larger than
the costs. The bot now does so in paper mode, see "After hours" in `docs/ARCHITECTURE.md`. The expected
return is measured as 0 today, so it makes no such trades yet. Real trades would need measured after-hours spreads, limit orders, a plan for losses while
stop orders do not work, and paper trading first.

## Assumed account: $50,000

- For planning only. The bot's limits in `config.toml` are still those of a $500 account, and changing
  them is the user's decision. `rubric.toml` already simulates $50,000.
- Trades of about $5,000 in large companies and $2,500 in small ones: 100 times today's limits, and the
  same share of the account.
- Whole shares are affordable, so the limits on fractional shares after hours no longer matter much.
- Robinhood's fees stay tiny: about 10 cents of SEC fee on a $5,000 sale. The spread is the real cost.
  Our assumed costs come to $10 for a large company and $25 for a small one, there and back. After
  hours they are probably higher, and have not been measured.
- Robinhood does not trigger stop orders after hours, and a price can jump past a stop overnight. The
  size of a position is then the only protection.

## Claude usage of the article-only test

About 120 calls of up to 10 articles: 78 to develop (about 1.0 million tokens in) and 42 for the final
test (about 0.6 million). This is an estimate from the length of the text. Each added layer of context
costs at least as much again.

## Limits that stay

- The Claude call gets no tools. Plain code collects the context and passes it in as data, because
  news text cannot be trusted.
- Everything stays in `research/`. Estimate the Claude usage and ask the user before each run.

## Code to reuse

- `history.py`: replays, `TRAINED_BEFORE`, and batches that never hold two articles about one ticker
- `delay.py`: `early` for the overnight reaction, `estimate` for margins that treat a week as related
- `textmodel.py`: `walk_forward`, which tests each month on a model trained only on earlier ones
