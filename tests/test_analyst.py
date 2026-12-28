import json

import pytest
from conftest import answer, article

from moonyz.analyst import parse_stream, validate


@pytest.mark.parametrize("bad_answer,word", [
    (answer("GME"), "candidate"), (answer("MSFT"), "candidate"), (answer(index=5), "article"),
    (answer(index=-1), "article"), (answer(confidence=7), "confidence"),
    (answer(quote="raised"), "quote"),
    (answer(quote="this text was never in the article"), "quote"),
    ({"symbol": "AAPL"}, "AAPL"), ("junk", "?"), (answer(direction="sideways"), "AAPL")])
def test_bad_signals_are_dropped(bad_answer, word):
    signals, rejects = validate({"signals": [bad_answer]}, [article()])
    assert signals == [] and word in rejects[0]


def test_good_signal_ignores_quote_marks_and_spacing():
    text = "The company’s   full year guidance was raised."
    signals, _ = validate(
        {"signals": [answer(quote="company's full year guidance")]}, [article(text=text)])
    assert signals[0].symbol == "AAPL"


def stream(tools=("StructuredOutput",), servers=(), **result):
    """What the claude command prints: an opening event and a result."""
    return "\n".join(json.dumps(event) for event in (
        {"type": "system", "subtype": "init", "tools": tools, "mcp_servers": servers},
        {"type": "result", "is_error": False, "structured_output": {"signals": []}, **result}))


def test_answer_accepted_only_when_claude_had_no_tools():
    assert parse_stream(stream()).output == {"signals": []}
    assert parse_stream(stream(tools=("StructuredOutput", "Bash"))).output is None
    assert parse_stream(stream(servers=({"name": "robinhood"},))).output is None
    assert parse_stream(stream(is_error=True)).output is None
    assert parse_stream("").output is None


@pytest.mark.parametrize("event,kept", [
    ("2026-12-22", True), ("2026-12-21", True),   # posted on Tuesday the 22nd
    ("2026-12-18", False), ("2026-12-19", False),  # Friday, and Saturday: two sessions ago
    ("", False), ("2027-03-01", False), ("last week", False)])
def test_only_current_events_become_signals(event, kept):
    signals, rejects = validate({"signals": [answer(event=event)]}, [article()])
    assert bool(signals) is kept and bool(rejects) is not kept
