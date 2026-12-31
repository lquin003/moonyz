from datetime import UTC, datetime

import pytest
from moonyz_research import select_lab
from moonyz_research.delay import Estimate
from test_context import filing


def judged(year, chance, size=2.0, move=1.0, key="a"):
    return select_lab.Judged(filing(datetime(year, 3, 10, 21, tzinfo=UTC), key, move=move),
                             chance, size)


def test_a_cutoff_comes_from_earlier_years_only():
    # In 2021 every chance is near 50%, so the cutoff for 2022 is low, whatever 2022 looks like.
    past = [judged(2021, 0.5 + number / 1000) for number in range(100)]
    now = [judged(2022, 0.9) for _ in range(100)]
    rule = select_lab.rules(0.2)["surest 10%"]
    assert all(rule(one, past + now) for one in now)
    assert not rule(judged(2022, 0.51), past + now)


def test_gain_needs_both_confidence_and_size():
    rule = select_lab.rules(0.2)[select_lab.ABOVE_COSTS]
    assert rule(judged(2022, 0.6, size=2.0), [])          # 0.2 x 2.0 = 0.4
    assert rule(judged(2022, 0.4, size=2.0), [])          # as sure of a fall
    assert not rule(judged(2022, 0.6, size=0.5), [])
    assert not rule(judged(2022, 0.5, size=50.0), [])


def test_sizes_are_learned():
    rows = [{"wild": float(number % 2)} for number in range(400)]
    calm, wild = select_lab.predict_sizes(rows, [1.0 + 7 * row["wild"] for row in rows],
                                          [{"wild": 0.0}, {"wild": 1.0}])
    assert calm == pytest.approx(1, abs=0.6) and wild == pytest.approx(8, abs=1)


def test_usual_size_uses_only_results_that_were_known():
    first, second = (filing(datetime(2026, 3, day, 21, tzinfo=UTC), str(day), move=-6.0)
                     for day in (3, 10))
    found = select_lab.usual_sizes([first, second])
    assert found[first.article.id] == {"no known results": 1.0}
    assert found[second.article.id]["usual size on results"] == pytest.approx(1.9459, abs=1e-3)


def test_a_rule_with_few_trades_is_not_chosen():
    graded = {("a", "few"): {"trades": 5, "after costs": Estimate(9.0, 0.1)},
              ("a", "wide"): {"trades": 500, "after costs": Estimate(1.0, 3.0)},
              ("a", "steady"): {"trades": 500, "after costs": Estimate(0.5, 0.2)}}
    assert select_lab.choose(graded) == ("a", "steady")


def test_the_chart_is_drawn_from_saved_results(tmp_path):
    from moonyz_research import charts, context_lab
    value = {"mean": 0.1, "margin": 0.3}
    context_lab._save(context_lab.research_folder(tmp_path) / "direction-select-large.json", {
        "chosen": ["article", "every filing"],
        "rows": [{"version": "article", "rule": "every filing", "part": part, "trades": 200,
                  "accuracy": value, "after costs": value} for part in ("choose", "confirm")],
        "bins": {"article": [{"accuracy": {"mean": 51.0, "margin": 2.0}, "promised": 52.0,
                              "size predicted": 2.0, "size real": 2.5}] * 5}})
    paths = charts.draw_select(tmp_path, tmp_path / "charts")
    assert [path.name for path in paths] == ["select-large.png"]
    assert paths[0].stat().st_size > 1000
