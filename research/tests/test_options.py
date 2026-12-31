from datetime import UTC, date, datetime

import pytest
from moonyz_research import confident_lab, dolthub, options
from moonyz_research.select_lab import Judged
from test_context import filing

TUESDAY_EVENING = datetime(2026, 3, 10, 20, 30, tzinfo=UTC)
WEDNESDAY_MORNING = datetime(2026, 3, 11, 12, 0, tzinfo=UTC)


def quote(side, strike="100.00", bid="4.00", ask="5.00", delta="0.5", expiry="2026-03-27",
          symbol="AAPL"):
    return {"act_symbol": symbol, "expiration": expiry, "strike": strike, "call_put": side,
            "bid": bid, "ask": ask, "delta": delta if side == "Call" else f"-{delta}"}


def pair(**values):
    return [quote("Call", **values), quote("Put", **values)]


def test_bought_before_the_news_and_sold_after_the_next_open():
    # Prices exist on Monday, Wednesday and Friday. The last close before both is Tuesday's.
    expected = (date(2026, 3, 9), date(2026, 3, 11))
    assert options.trading_days(filing(TUESDAY_EVENING)) == expected
    assert options.trading_days(filing(WEDNESDAY_MORNING)) == expected
    # News after Wednesday's close can use Wednesday's prices to buy, and Friday's to sell.
    assert options.trading_days(filing(datetime(2026, 3, 11, 20, 30, tzinfo=UTC))) == (
        date(2026, 3, 11), date(2026, 3, 13))


def test_a_straddle_is_bought_at_the_ask_and_sold_at_the_bid():
    sold = [quote("Call", bid="11.00", ask="12.00"), quote("Put", bid="0.00", ask="0.10")]
    found = options.straddle(pair(), sold, date(2026, 3, 11))
    assert found.gain == pytest.approx(10)      # 11 received for 10
    assert found.implied == pytest.approx(9)    # 9 at the middle, on a stock at 100


def test_the_strike_nearest_the_price_and_the_first_expiry_after_the_sale():
    quotes = [*pair(expiry="2026-03-11"), *pair(strike="95.00", delta="0.7"), *pair(),
              *pair(expiry="2026-04-17")]
    assert options.pick(quotes, quotes, date(2026, 3, 11)) == ("2026-03-27", "100.00")
    # An expiry that is no longer listed on the day of the sale cannot be used.
    assert options.pick(quotes, quotes[-2:], date(2026, 3, 11)) == ("2026-04-17", "100.00")


def test_the_old_ticker_is_used_before_a_change_of_name():
    assert options._ticker("META", date(2022, 6, 8)) == "FB"
    assert options._ticker("META", date(2022, 6, 9)) == "META"
    assert options._ticker("AAPL", date(2020, 1, 2)) == "AAPL"


def test_a_missing_price_gives_no_straddle():
    sold = pair()
    assert options.straddle([], sold, date(2026, 3, 11)) is None
    assert options.straddle(pair(bid="0.00"), sold, date(2026, 3, 11)) is None
    assert options.straddle(pair(), sold[:1], date(2026, 3, 11)) is None


def test_a_download_continues_and_reports_what_failed(tmp_path):
    asked = []

    def ask(query):
        asked.append(query)
        if len(asked) <= dolthub.TRIES:
            raise ValueError("busy")
        day = "2026-03-09" if "delta" in query else "2026-03-11"
        return [one | {"date": day} for one in pair()]
    news = [filing(TUESDAY_EVENING)]
    quiet = {"ask": ask, "sleep": lambda seconds: None, "say": lambda text: None}
    assert options.download(tmp_path, news, **quiet) == [
        "no answer about buying for 1 stocks and days"]
    assert options.download(tmp_path, news, **quiet) == []
    count = len(asked)
    assert options.download(tmp_path, news, **quiet) == [] and len(asked) == count
    assert list(options.saved_straddles(tmp_path, news)) == [news[0].article.id]


def test_a_stock_without_prices_is_saved_as_empty():
    rows = [quote("Call") | {"date": "2026-03-09"}]
    assert dolthub.sort_rows([("2026-03-09", "AAPL"), ("2026-03-09", "MSFT")], rows) == {
        "2026-03-09 AAPL": rows, "2026-03-09 MSFT": []}


# Confidence in the direction.
def judged(year, chance, move):
    return Judged(filing(datetime(year, 3, 10, 21, tzinfo=UTC), "a", move=move), chance, 2.0)


def test_a_model_that_was_too_sure_is_corrected():
    # It promised 80% and was right 60% of the time, so b is ln(1.5) / ln(4) = 0.29.
    earlier = [judged(2021, 0.8, 1.0 if number < 60 else -1.0) for number in range(100)]
    assert confident_lab.correction(earlier) == pytest.approx(0.29, abs=0.006)
    now, factors = confident_lab.corrected([*earlier, judged(2022, 0.8, 1.0)])
    assert factors[2021] == 1 and now[-1].chance == pytest.approx(0.6, abs=0.003)


def test_the_bar_counts_both_directions():
    calls = [judged(2022, 0.56, 1.0), judged(2022, 0.44, 1.0), judged(2022, 0.54, 1.0)]
    graded = confident_lab.direction_results(calls, range(2022, 2023))["at least 55.0%"]
    assert graded["trades"] == 2 and graded["accuracy"].mean == 50


# Confidence in the size.
def offer(year, size):
    straddle = options.Straddle(100, date(2026, 3, 27), 10, 10, 11, 100)
    return confident_lab.Offer(filing(), straddle, size, year)


def test_the_cutoff_for_cheap_options_comes_from_earlier_years_only():
    offers = [*(offer(2020, float(size)) for size in range(1, 101)), offer(2021, 95.0),
              offer(2021, 80.0)]
    assert [one.size for one in confident_lab.cheapest(offers, 0.1)] == [95.0]


def test_the_expected_size_never_uses_the_article():
    assert not any("article" in name or "everything" in name for name in confident_lab.BEFORE_NEWS)


def test_worth_counts_calls_in_both_directions(monkeypatch):
    from samples import signal
    news = filing(TUESDAY_EVENING).article
    monkeypatch.setattr(confident_lab.direction_lab, "with_rest",
                        lambda one, bars, outside: confident_lab.replace(one, rest=2.0))
    seen = [(signal(direction=way), news, None) for way in ("up", "down", "neutral")]
    [every] = [line for line in confident_lab.worth(seen, {}, {}).splitlines()
               if line.startswith("all")]
    assert every.split()[1:3] == ["2", "+50.0"]
