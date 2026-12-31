# Existing projects

Item 4 of the to-do list, done on 2026-12-28. The code was read, never run, so every result below is
the author's own claim unless it says otherwise.

**Nothing found is worth copying as a trading model.** No project showed a profit from news that held
up after realistic costs and delays. The useful parts are the testing methods.

## What was read

| Project | License | Keeps test data unseen? | Costs? | Result |
|---|---|---|---|---|
| [risk-aware-trading-agents](https://github.com/jackson-cmd/risk-aware-trading-agents) | MIT | Yes: news by the minute, trades at the next open, and a check that a random future changes nothing | Yes, 5 bp a side or a fuller model | No news factor survived; its best AI agent made 7.2% in 2026 against 12.1% for SPY |
| [TradeTheEvent](https://github.com/Zhihan1996/TradeTheEvent) ([paper](https://aclanthology.org/2021.findings-acl.186)) | None | Partly: training articles removed, but split at random, not by date, and validation articles added to the test | 0.3% a trade in the paper | +1.74% a trade at the start of the minute of publication, **-0.07% at the end of that minute** |
| [stocknet-code](https://github.com/yumoxu/stocknet-code) | MIT | Yes, by date, but the test is only three months of 2015 | None found | Tweets, not news. Python 2.7 |
| [FinGPT Forecaster](https://github.com/AI4Finance-Foundation/FinGPT) | MIT | By date within each stock | None in its backtest | Trained weights on eight months of the Dow 30; no trading result found |
| [SEP](https://github.com/koa-fin/sep) | None | No: the validation set is a random shuffle | None found | Tweets, not news |
| [stock-market-trend-predictor](https://github.com/insaneado/stock-market-trend-predictor) | MIT | By date | None | Neural network lost 14% while holding the stock made 1.65%. News covered 2.7% of days |
| [FinMem](https://github.com/pipiku915/FinMem-LLM-StockTrading) | MIT | By date, but the default run is one stock for about two months | No setting found | Too short to judge |
| [ai-hedge-fund](https://github.com/virattt/ai-hedge-fund) | MIT | Its roadmap lists this as unfinished | Yes | None found |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | Apache-2.0 | No backtest code found | None found | None found |
| [HF news bot](https://github.com/crollila/High-Frequency-Trading-Algorithm-with-Instant-News-Sentiment-Analysis) | None | No backtest | None found | Paper trading, no results given |
| [predict8k](https://github.com/markdembo/predict8k) | None | - | - | Closest to our 8-Ks, but its model files are empty |
| [agent-backtest-lab](https://github.com/bettyguo/agent-backtest-lab) | Apache-2.0 | A tool for checking this | Yes | A testing tool, not a strategy |

No license means the code can be read but not copied.

## What it means for moonyz

1. **We are too slow for the first reaction.** TradeTheEvent's whole edge was gone within a minute, and
   moonyz runs hourly. Only slower drift, over days, is open to us.
2. **Small effects do not cover our costs.** In risk-aware-trading-agents, an AI's reading of headlines
   broke even at 2.7 bp a side. `rubric.toml` assumes 10 bp for large companies and 50 bp for small
   ones. That study used 64 large companies, headlines only and horizons of days, so it says little
   about small biotechs or full 8-Ks.
3. **Publication time decides the result.** The same headline rule made +32.0 bp a trade joined by
   date and -6.7 bp joined by time. This matters for item 1, because the ten years of prices are daily:
   an 8-K from after the close must be traded at the next open, never at that day's close.
4. **An AI may remember the past.** [Gao, Jiang and Yan](https://arxiv.org/abs/2512.23847) find that
   Llama-3.3 predicts returns better on headlines it seems to have seen in training.
   `TRAINED_BEFORE` already guards against this. It also applies to any pretrained text model used in
   item 1.

## What to take for item 1

- Remove training articles whose 10-day result overlaps the test period. `textmodel.py` already does.
- Rerun with every price after a cut date replaced by random ones. Earlier predictions must not change.
- Count every setting tried, and correct for it (deflated Sharpe ratio, in agent-backtest-lab).
- Compare with random picks and simple momentum, after costs, not only with the logistic regression.
- The logistic regression has already been tested on the past year. It ranked winners above losers
  49% of the time (`market`: 0.485, `opus`: 0.491, 764 cases), where guessing gives 50% (margin about 4 points). So that year
  is no longer fully unseen, and news from after 2026-12-28 is the cleaner final test.
