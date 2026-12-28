import json
from datetime import UTC, datetime, timedelta

from conftest import article, signal
from test_rubric import bars

from moonyz import lab
from moonyz.history import MARKET, research_folder
from moonyz.ledger import Ledger

START = datetime(2026, 3, 2, 15, 0, tzinfo=UTC)


def replay(folder):
    """A saved replay where good news is always called up and bad news down."""
    saved = {}
    for i in range(140):
        good = i % 2 == 0
        text = "It raised its full year guidance." if good else "It lowered its guidance today."
        a = article(key=str(i), text=text).model_copy(
            update={"published": START + timedelta(days=2 * i)})
        s = signal(key=str(i), direction="up" if good else "down").model_copy(
            update={"published": a.published})
        saved[a.id] = {"model": "m", "article": a.model_dump(mode="json"),
                       "signals": [s.model_dump(mode="json")]}
    (research_folder(folder) / "claude-opus-4-6.json").write_text(json.dumps(saved))


def test_learn_saves_a_model_that_scores_only_later_news(tmp_path):
    replay(tmp_path)
    prices = {"AAPL": bars("2025-11-03", "2027-02-26"),
              MARKET: bars("2025-11-03", "2027-02-26", wiggle=0)}
    trained = datetime(2026, 12, 20, tzinfo=UTC)
    report = lab.learn(tmp_path, "claude-opus-4-6", prices, trained)
    checks = report["kinds"]["opus"]["checks"]
    assert checks["shared"] and checks["same_direction"] == checks["shared"]
    assert "guidance raised" in lab.describe(report)
    tested, count = lab.tested_signals(tmp_path)["opus"]
    assert tested and count < 140
    assert all(a.published >= START + timedelta(days=100) for _, a, _ in tested)

    ledger = Ledger(tmp_path / "t.db")
    for key, days in (("old", -1), ("new", 1)):
        a = article(key=key, text="It raised its full year guidance.").model_copy(
            update={"published": trained + timedelta(days=days)})
        ledger.add_article(a, "matched", a.published)
    live, seen = lab.live_signals(tmp_path, ledger, prices)["opus"]
    assert seen == 1 and [s.direction for s, _, _ in live] == ["up"]


def test_nothing_trained_yet(tmp_path):
    assert lab.tested_signals(tmp_path) == {}
    assert lab.live_signals(tmp_path, Ledger(tmp_path / "t.db"), {}) == {}
