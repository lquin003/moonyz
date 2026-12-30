import random
from datetime import UTC, date, datetime, timedelta

import pytest
from moonyz_research import expectations, expectations_lab
from moonyz_research.context_lab import ARTICLE
from test_context import FLAT, TODAY, filing

EVENING = datetime(2026, 3, 10, 20, 30, tzinfo=UTC)   # a Tuesday, after the close
SUNDAY, BEFORE = "2026-03-08", "2026-02-08"
QUARTER = "2026-01-31"


def forecast(day, consensus, quarter=QUARTER, recent=None):
    return {"date": day, "act_symbol": "AAPL", "period": "Current Quarter",
            "period_end_date": quarter, "consensus": consensus, "recent": recent or consensus,
            "count": "9", "high": "2.20", "low": "1.80"}


def saved(*forecasts, reported="2.50", splits=()):
    found = {f"{row['date']} AAPL": [row] for row in forecasts}
    return {"forecasts": found, "splits": {"AAPL": list(splits)}, "reported": {
        "AAPL": [{"act_symbol": "AAPL", "period_end_date": QUARTER, "reported": reported}]}}


def results(text="Item 2.02 Results. Earnings per share of $2.50", published=EVENING, key="a"):
    return filing(published, key, text)


def found(one, data):
    before, surprises = expectations.variables([one], data, {"AAPL": FLAT})
    return before[one.article.id], surprises[one.article.id]


def test_the_surprise_is_compared_with_the_last_forecast_before_the_news():
    later = forecast("2026-03-15", "9.00")  # the Sunday after the news must play no part
    before, surprise = found(results(), saved(forecast(SUNDAY, "2.00"), forecast(BEFORE, "1.90"),
                                              later))
    assert surprise == {"surprise": pytest.approx(0.5)}         # 0.50 on a stock at 100
    assert before["forecast rising"] == pytest.approx(0.1)
    assert before["disagreement"] == pytest.approx(0.4)


def test_a_filing_without_the_final_number_has_no_surprise():
    early = results("Item 2.02 Preliminary sales were strong. Shares fell 12.50 percent")
    before, surprise = found(early, saved(forecast(SUNDAY, "2.00")))
    assert surprise == {"no surprise known": 1.0} and "analysts" in before


def test_nothing_known_before_the_news_depends_on_the_result():
    data = [saved(forecast(SUNDAY, "2.00"), reported=number) for number in ("2.50", "9.99")]
    assert found(results(), data[0])[0] == found(results(), data[1])[0]


def test_a_quarter_that_ended_too_long_ago_is_not_used():
    old = {"act_symbol": "AAPL", "period_end_date": "2025-10-31", "reported": "2.50"}
    assert expectations.reported_in(results(), [old]) is None


def test_a_split_is_not_a_surprise():
    # Two for one, between the forecast and the results. The prices are already adjusted.
    split = {"ex_date": "2026-03-09", "to_factor": "2.0", "for_factor": "1.0"}
    _, surprise = found(results("Item 2.02 Earnings of $1.00"),
                        saved(forecast(SUNDAY, "2.00"), reported="1.00", splits=[split]))
    assert surprise["surprise"] == pytest.approx(0)


def test_a_split_that_is_listed_twice_counts_once():
    twice = [{"ex_date": day, "to_factor": "20.0", "for_factor": "1.0"}
             for day in ("2022-05-26", "2022-06-06")]
    assert expectations.split_factor(twice, date(2022, 1, 1)) == 20
    assert expectations.split_factor(twice, date(2022, 6, 6)) == 1


def test_the_drift_starts_at_the_next_open_and_lasts_ten_days():
    sessions = sorted(FLAT)
    first = sessions.index(TODAY) + 1
    own = dict(FLAT) | {sessions[first - 1]: (50.0, 50.0), sessions[first + 9]: (1.0, 104.0),
                        sessions[first + 10]: (1.0, 1.0)}
    prices = {"AAPL": own, expectations_lab.MARKET: FLAT}
    assert expectations_lab.drift(filing(), prices, sessions) == pytest.approx(4)
    assert expectations_lab.drift(filing(), prices, sessions[:first + 9]) is None


def history(effect, after_cut=None):
    """Filings every three days for eight years. With an effect, the surprise decides the move."""
    chance, filings, rows = random.Random(1), [], {}
    for number in range(900):
        published = datetime(2018, 1, 2, 21, 30, tzinfo=UTC) + timedelta(days=3 * number)
        surprise, noise = chance.gauss(0, 1), chance.gauss(0, 1)
        if after_cut and published.date() >= after_cut:
            surprise, noise = noise, -surprise
        one = filing(published, str(number), move=effect * surprise + noise)
        filings.append(one)
        rows[one.article.id] = {ARTICLE: {"surprise": surprise}}
    return filings, rows


def chances(filings, rows):
    return expectations_lab.judge({"drift": filings}, {"version": rows})["drift", "version"]


def test_a_planted_effect_is_found_and_noise_is_not():
    def accuracy(effect):
        filings, rows = history(effect)
        said = chances(filings, rows)
        right = [(said[one.article.id] > 0.5) == (one.move > 0) for one in filings
                 if one.article.id in said]
        return sum(right) / len(right)
    assert accuracy(1.0) > 0.65 and 0.44 < accuracy(0.0) < 0.56


def test_changing_the_future_changes_no_earlier_chance():
    one, other = (chances(*history(1.0, cut)) for cut in (None, date(2023, 1, 1)))
    filings, _ = history(1.0)
    earlier = [filing.article.id for filing in filings
               if filing.article.published.year in range(2020, 2023)]
    assert earlier and all(one[key] == other[key] for key in earlier)


def test_a_version_must_pass_on_both_stretches_of_time():
    good = {"gained": expectations_lab.Estimate(3, 2), "after costs": expectations_lab.Estimate(1, 5)}
    unclear = good | {"gained": expectations_lab.Estimate(3, 4)}
    losing = good | {"after costs": expectations_lab.Estimate(-0.1, 5)}
    assert expectations_lab.passes({"choose": good, "confirm": good})
    assert not expectations_lab.passes({"choose": good, "confirm": unclear})
    assert not expectations_lab.passes({"choose": losing, "confirm": good})
