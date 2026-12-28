from datetime import UTC, datetime, timedelta

import pytest
from moonyz_research import history
from moonyz_research.history import batches, check_model, next_run, past_signals
from samples import HOUR, NOON, SEEN, Claude, answer, article

from moonyz.analyst import Reply
from moonyz.ledger import Ledger


def test_next_run():
    run_time = datetime(2026, 12, 22, 16, 35, tzinfo=UTC)
    assert next_run(run_time) == run_time
    assert next_run(run_time + timedelta(seconds=1)) == run_time + HOUR


def test_batches_never_share_a_ticker():
    groups = batches([article(key="a"), article(key="b", hours=2), article("MSFT")], 10)
    assert sorted(len(group) for group in groups) == [1, 2]
    assert all(len({news.symbols for news in group}) == len(group) for group in groups)


def test_collect_saves_answers_and_asks_once(tmp_path, config, monkeypatch):
    monkeypatch.setattr(history, "past_filings", lambda env, since: [article()])
    claude, ledger = Claude(answer()), Ledger(tmp_path / "t.db")
    for _ in range(2):
        assert history.collect(tmp_path, ledger, config, {}, NOON, 30, claude, lambda _: None) == []
    assert claude.calls == 1
    assert '"read_at": "2026-12-22T16:35:00+00:00"' in claude.prompts[0]
    signals, articles = past_signals(tmp_path, config.analyst.model)
    assert len(signals) == articles == 1
    assert not ledger.rows("SELECT * FROM signals")
    other = config.model_copy(update={
        "analyst": config.analyst.model_copy(update={"model": "claude-opus-4-6"})})
    assert history.collect(tmp_path, ledger, other, {}, NOON, 365,
                           lambda *_: Reply(error="down"), lambda _: None)
    assert past_signals(tmp_path, "claude-opus-4-6")[1] == 0
    assert past_signals(tmp_path, config.analyst.model)[1] == 1  # the other model's are safe


def test_collect_stops_after_repeated_failures(tmp_path, config, monkeypatch):
    many = [article(key=str(number)) for number in range(30)]  # one ticker, so one call each
    monkeypatch.setattr(history, "past_filings", lambda env, since: many)
    calls = []

    def down(*_):
        calls.append(1)
        return Reply(error="limit reached")
    problems = history.collect(tmp_path, Ledger(tmp_path / "t.db"), config, {}, SEEN, 30, down,
                               lambda _: None)
    assert "Stopped after repeated failures" in " ".join(problems)
    assert len(calls) < 15


def test_a_model_is_not_tested_on_its_own_training_period():
    check_model("claude-sonnet-5-6", datetime(2026, 11, 1, tzinfo=UTC))
    with pytest.raises(RuntimeError, match="may already know"):
        check_model("claude-sonnet-5-6", datetime(2026, 10, 31, tzinfo=UTC))
    with pytest.raises(RuntimeError, match="TRAINED_BEFORE"):
        check_model("unknown", SEEN)
