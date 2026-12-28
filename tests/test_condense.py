import pytest
from conftest import article

from moonyz.condense import GAP, OPENING, condense, garbled, routine
from moonyz.sources.base import to_text
from moonyz.sources.edgar import filing_text

FILLER = "Sales rose in every region this quarter. " * 30


def test_keeps_news_and_drops_legal_wording():
    text = f"{FILLER}These forward-looking statements involve risk. Margins fell to 12%."
    short = condense(text, 900)
    assert "Margins fell to 12%." in short and "forward-looking" not in short and GAP in short


def test_a_headline_next_to_contact_details_is_kept():
    text = f"Investor Relations 555-0100 Acme Raises Full Year Outlook {FILLER}"
    assert "Acme Raises Full Year Outlook" in condense(text, 900)


def test_opening_is_kept_word_for_word():
    text = "The conference call is today. " * 100
    assert condense(text, 900).startswith(" ".join(text.split()[:OPENING]))


def test_cover_page_goes_and_the_item_stays():
    text = ("Items: 8.01 UNITED STATES SECURITIES AND EXCHANGE COMMISSION Form 8-K Delaware "
            "Item 8.01 Other Events. The plant closed.")
    assert condense(text, 900) == f"Items: 8.01 {GAP} Item 8.01 Other Events. The plant closed."


@pytest.mark.parametrize("words", [200, 900])
def test_length_limit(words):
    assert len(condense(FILLER * 10, words).split()) == words


@pytest.mark.parametrize(("body", "skip"), [
    ("Items: 5.07 The shareholders voted.", True),
    ("Items: 5.02,9.01 The board elected a new director.", True),
    ("Items: 5.02,9.01 The Chief Executive Officer resigned.", False),
    ("Items: 5.02,2.02 A director joined.", False),
    ("Items: 9.01 Revenue grew 32%.", False),
    ("Summary: Item 5.07: Submission of Matters to a Vote", True),
    ("No item numbers here.", False)])
def test_routine_filings(body, skip):
    assert routine("edgar", body) is skip
    assert not routine("wires", body)


def test_agent_does_not_send_routine_filings_to_claude(make):
    filing = article(text="Items: 5.07 Shareholders voted.").model_copy(update={"source": "edgar"})
    world = make([filing])
    world.agent.cycle()
    assert world.claude.calls == 0
    assert world.ledger.rows("SELECT status FROM articles")[0]["status"] == "routine"


def test_attached_pdf_is_not_read_as_text():
    submission = ("<DOCUMENT><TYPE>8-K\n<TEXT><p>Shareholders voted.</p>\nbegin 644 copy.pdf\n"
           "M8L :!A,U!@R;^AECL$,<![C*4A:>[7T\nend\n</TEXT></DOCUMENT>"
           "<DOCUMENT><TYPE>EX-99.1\n<TEXT><p>Sales rose.</p></TEXT></DOCUMENT>")
    assert filing_text(submission) == "Sales rose. Shareholders voted."


def test_unknown_marked_section_does_not_stop_the_reader():
    assert to_text("<p>Before</p><![C oops]><p>After</p>") == "Before After"


def test_hidden_labels_and_invisible_characters_are_removed():
    html = "<ix:header>us-gaap:StockMember</ix:header><p>Sales\u200b ro\u00adse \x819%.</p>"
    assert to_text(html) == "Sales rose 9%."


GIBBERISH = "M8L!A,U!@R;^AE[<L$ ,<NZ^D}5(U<![C*4A " * 20


def test_garbled_text_is_recognised_and_normal_text_is_not():
    assert garbled(GIBBERISH)
    assert not garbled(FILLER)
    figures = "Net sales $1,234.5 (12%) Q3/Q4 R&D “record” — 10-K* it’s up/down; A.B. "
    assert not garbled(figures * 20)


def test_agent_reports_garbled_text_and_does_not_use_it(make):
    world = make([article(text=GIBBERISH)])
    assert not world.agent.cycle()
    assert world.claude.calls == 0
    assert "garbled" in world.ledger.rows("SELECT detail FROM events")[0]["detail"]
