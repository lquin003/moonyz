import json
from datetime import UTC, datetime, timedelta

from moonyz_research import lab
from moonyz_research.history import research_folder
from samples import article, bars, signal

from moonyz.ledger import Ledger
from moonyz.prices import MARKET

START = datetime(2026, 3, 2, 15, 0, tzinfo=UTC)


def replay(folder):
    """A saved replay where good news is always called up and bad news down."""
    saved = {}
    for number in range(140):
        # Good and bad news take turns, two days apart.
        good = number % 2 == 0
        text = "It raised its full year guidance." if good else "It lowered its guidance today."
        news = article(key=str(number), text=text).model_copy(
            update={"published": START + timedelta(days=2 * number)})
        call = signal(key=str(number), direction="up" if good else "down").model_copy(
            update={"published": news.published})
        saved[news.id] = {"model": "m", "article": news.model_dump(mode="json"),
                       "signals": [call.model_dump(mode="json")]}
    (research_folder(folder) / "claude-opus-4-6.json").write_text(json.dumps(saved))


def test_learn_saves_a_model_that_scores_only_later_news(tmp_path):
    replay(tmp_path)
    prices = {"AAPL": bars("2025-11-03", "2027-02-26"),
              MARKET: bars("2025-11-03", "2027-02-26", wiggle=0)}
    trained = datetime(2026, 12, 20, tzinfo=UTC)
    report = lab.learn(tmp_path, "claude-opus-4-6", prices, trained)

    # It learns to agree with every call it copies.
    checks = report["kinds"]["opus"]["checks"]
    assert checks["shared"] and checks["same_direction"] == checks["shared"]
    assert "guidance raised" in lab.describe(report)
    tested, count = lab.tested_signals(tmp_path)["opus"]
    assert tested and count < 140
    assert all(news.published >= START + timedelta(days=100) for _, news, _ in tested)

    # One article from before the training and one from after. Only the second counts.
    ledger = Ledger(tmp_path / "t.db")
    for key, days in (("old", -1), ("new", 1)):
        news = article(key=key, text="It raised its full year guidance.").model_copy(
            update={"published": trained + timedelta(days=days)})
        ledger.add_article(news, "matched", news.published)
    live, seen = lab.live_signals(tmp_path, ledger, prices)["opus"]
    assert seen == 1 and [call.direction for call, _, _ in live] == ["up"]


def test_nothing_trained_yet(tmp_path):
    assert lab.tested_signals(tmp_path) == {}
    assert lab.live_signals(tmp_path, Ledger(tmp_path / "t.db"), {}) == {}
