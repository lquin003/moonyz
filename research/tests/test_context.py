from datetime import UTC, date, datetime, timedelta

import pytest
from moonyz_research import context, context_lab, direction, world
from moonyz_research.direction import Reaction
from moonyz_research.textmodel import read
from samples import article

from moonyz.market import is_session

EVENING = datetime(2026, 3, 10, 20, 30, tzinfo=UTC)  # a Tuesday, 16:30 in New York
TODAY = date(2026, 3, 10)
SESSIONS = [day for day in (date(2025, 6, 2) + timedelta(days=number) for number in range(400))
            if is_session(day)]


def filing(published=EVENING, key="a", text="Item 2.02 Results", symbol="AAPL", move=1.0,
           tier="large", rest=None):
    news = article(symbol, key, text).model_copy(update={"published": published})
    return Reaction(news, symbol, tier, move, rest)


def daily(change=lambda day: 0.0):
    """Prices that swing a little, with an extra change in percent on chosen days."""
    price, days = 100.0, {}
    for number, day in enumerate(SESSIONS):
        price *= 1 + ((1 if number % 2 else -1) + change(day)) / 100
        days[day] = (price, price)
    return days


FLAT = {day: (100.0, 100.0) for day in SESSIONS}


def test_company_context_ignores_prices_from_after_the_news():
    def about(after):
        own = daily(lambda day: after if day > TODAY else 0.0)
        return context.company(filing(), context.history(own, FLAT), [], {})
    assert about(0.0) == about(30.0)


def test_the_close_on_the_day_of_the_news_counts_and_the_market_is_left_out():
    jump = daily(lambda day: 8.0 if day == TODAY else 0.0)
    assert context.company(filing(), context.history(jump, FLAT), [], {})["last day"] > 2
    both = context.history(jump, dict(jump))
    assert max(map(abs, both.excess)) < 1e-9


def test_only_reactions_that_were_over_are_known():
    series = context.history(daily(), FLAT)
    before = filing(EVENING - timedelta(days=30), "old",
                    "Item 2.02 raised its full year guidance", move=4.0)
    same_evening = filing(EVENING - timedelta(minutes=5), "new", move=-9.0)
    texts = {before.article.id: read(before.article)}
    found = context.company(filing(), series, [before, same_evening], texts)
    assert found["last results reaction"] > 0 and found["raised guidance before"] == 1
    assert "last results reaction" not in context.company(filing(), series, [same_evening], texts)


def test_a_short_history_gives_no_trends():
    own = {day: prices for day, prices in daily().items() if day > date(2026, 2, 1)}
    found = context.company(filing(), context.history(own, FLAT), [], {})
    assert found == {"sector: tech": 1.0, "short history": 1.0}


def test_the_world_stops_a_day_before_the_last_close():
    def around(value, day):
        rates = [(one, value if one == day else 4.0) for one in SESSIONS]
        return context.surroundings(TODAY, context.history(daily(), FLAT), [],
                                    {"interest rate": rates})["interest rates rising"]
    assert around(9.0, TODAY) == 0
    assert around(4.25, date(2026, 3, 9)) == pytest.approx(1)


def test_pairs_need_both_sides():
    sides = {"interest rates rising": 2.0, "sector: tech": 1.0, "oil rising": 3.0}
    assert context.combined(sides) == {"interest rates rising x sector: tech": 2.0}
    sets = context.versions({"asks: a": 1.0}, {"sector: tech": 1.0},
                            {"interest rates rising": 2.0}, {"peers reaction": 1.0})
    assert "peers reaction" in sets["everything + mood"]
    assert "peers reaction" not in sets["everything"]
    assert list(sets) == list(context.VERSIONS)
    assert "interest rates rising x sector: tech" in sets["everything"]
    assert sets["article"] == {"asks: a": 1.0}


def test_a_year_is_judged_from_earlier_years_only():
    days = [datetime(2020, 12, 20, 22, tzinfo=UTC), datetime(2020, 12, 30, 22, tzinfo=UTC),
            datetime(2021, 1, 4, 22, tzinfo=UTC), datetime(2022, 1, 4, 22, tzinfo=UTC)]
    past, judged = context_lab._year([filing(day, str(day)) for day in days], 2021)
    assert [one.article.published for one in past] == days[:1]
    assert [one.article.published for one in judged] == days[2:3]


def test_the_table_uses_the_chosen_part_tier_and_costs():
    reactions = [filing(EVENING + timedelta(days=7 * week), str(week), move=-2.0, rest=rest)
                 for week, rest in enumerate([1.0, 3.0, None])]
    reactions.append(filing(key="small", tier="small", rest=-50.0))
    keys = [one.article.id for one in reactions]
    readers = {"article": dict.fromkeys(keys, 0.2), "everything": dict.fromkeys(keys, 0.8)}
    result = context_lab.table("t", "large", "rest", reactions, readers)
    best = result["rows"]["everything"]
    costs = 2 * context_lab.load_rubric().costs.side_pct["large"]
    assert result["filings"] == 2 and best["accuracy"].mean == 100 and best["gained"].mean == 100
    assert best["after costs"].mean == pytest.approx(2 - costs)
    assert context_lab.table("t", "large", "whole", reactions, readers)["filings"] == 3
    assert "everything" in context_lab.describe([result])


def test_the_policy_file_is_read_without_its_notes():
    text = b"day,month,year,daily_policy_index\n1,2,2026,83.5\nSource: a paper,,,\n2,2,2026,\n"
    assert world.parse_policy(text) == [["2026-02-01", 83.5]]


def test_nothing_is_saved_yet(tmp_path):
    assert world.saved_world(tmp_path) == {}
    with pytest.raises(RuntimeError, match="moonyz-research world"):
        context_lab.variables([], tmp_path)


def test_the_days_used_match_the_reaction():
    assert direction.around(EVENING)[0] == TODAY


def test_a_filing_never_helps_to_make_its_own_score():
    rows = [{"a": float(number % 3)} for number in range(40)]
    labels, weeks = [number % 2 == 0 for number in range(40)], list(range(40))
    learned, judged = context_lab.one_score(rows, labels, weeks, rows[:5])
    turned = [not label if number < 10 else label for number, label in enumerate(labels)]
    changed, _ = context_lab.one_score(rows, turned, weeks, rows[:5])
    assert learned[:10] == changed[:10] and learned[10:] != changed[10:]
    assert (len(learned), len(judged)) == (40, 5)


def test_two_scores_can_matter_only_together():
    # Up exactly when company and world point the same way. Neither says anything alone.
    signs = [(one, other) for one in (-1.0, 1.0) for other in (-1.0, 1.0)] * 30
    rows = context_lab._with_scores([{} for _ in signs], *map(list, zip(*signs, strict=True)))
    weights = context_lab.fit(rows, [one == other for one, other in signs], list(range(120)))
    assert weights.of["company score x world score"] > 0.5
    assert abs(weights.of["company score"]) < 1e-6
    assert "company score" in context_lab.describe_scores(weights)


def test_charts_are_drawn_from_saved_results(tmp_path):
    from moonyz_research import charts
    with pytest.raises(RuntimeError, match="context"):
        charts.draw(tmp_path)
    value = {"mean": 51.0, "margin": 2.0}
    row = {"accuracy": value, "after costs": value, "gained": value}
    table = {"filings": 9, "rows": {"article": row | {"gained": None}, "everything": row,
                                    "Claude, article (opus-4-6)": row}}
    context_lab._save(context_lab.research_folder(tmp_path) / "direction-context.json",
                      {"tables": [table] * 5, "weights": {"article": {"asks: a": [1.0, 0.5]}}})
    assert all(path.stat().st_size > 1000 for path in charts.draw(tmp_path, tmp_path / "charts"))


def test_mood_uses_only_what_was_public():
    rows = [["2026-01-30", 100, 2.0], ["2026-02-13", 110, 2.0], ["2026-02-27", 900, 9.0]]
    found = context.short_interest(rows, TODAY)
    assert found["short interest rising"] == pytest.approx(0.5)
    assert found["short interest unusual"] == pytest.approx(0)
    assert context.short_interest(rows[:1], TODAY) == {}

    # A split triples the shares, which says nothing about bets.
    split = [["2026-01-30", 100, 2.0], ["2026-02-13", 300, 2.0]]
    assert context.short_interest(split, TODAY)["short interest rising"] == 0

    # The sentiment index stops the day before.
    index = [(day, 0.1 if day < TODAY else 9.0) for day in SESSIONS]
    assert context.news_sentiment(index, TODAY)["news sentiment"] == pytest.approx(0.5)


def test_peers_are_other_companies_that_just_reported():
    def reported(days, symbol, move):
        evening = EVENING + timedelta(hours=1) - timedelta(days=days)  # after the close in winter too
        return filing(evening, f"{days}", symbol=symbol, move=move)
    results = [reported(40, "MSFT", -9.0), reported(5, "MSFT", 3.0), reported(4, "AAPL", -9.0),
               reported(0, "NVDA", -9.0)]
    assert context.peers(results, "AAPL", TODAY) == {"peers reaction": 1.0, "peers reporting": 0.2}
    assert context.peers(results[:1], "AAPL", TODAY) == {}


def test_no_trade_costs_nothing():
    after_costs = context_lab._measures("large")["after costs"]
    assert after_costs(0.5, 3.0) == 0
    assert after_costs(0.51, 3.0) == pytest.approx(3.0 + after_costs(0.51, 0.0))
    assert after_costs(0.51, 0.0) < 0
