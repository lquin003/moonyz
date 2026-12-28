from datetime import UTC, datetime

import pytest
from conftest import article

from moonyz.models import Article
from moonyz.sources import edgar, fda
from moonyz.sources.base import parse_time, rss_items, to_text
from moonyz.universe import candidates, universe

ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>
<title>8-K - APPLE INC (0000320193) (Filer)</title>
<link rel="alternate" href="https://www.sec.gov/Archives/edgar/data/320193/1/0001-index.htm"/>
<summary type="html">&lt;b&gt;Item 2.02&lt;/b&gt; Results</summary>
<updated>2026-12-22T16:30:00-05:00</updated></entry></feed>"""


def news(title, body="", source="wires"):
    return Article(id="x", source=source, url="u", title=title, body=body,
                   published=datetime(2026, 12, 22, tzinfo=UTC))


@pytest.mark.parametrize("item,expected", [
    (news("Pfizer reports results"), ("PFE",)),
    (news("Something", "(NYSE: PFE) said"), ("PFE",)),
    (news("Something", "(NYSE: GME) said"), ()),
    (news("Target audience grows"), ()),
    (news("ServiceNow, Inc. (NOW) Investors Have Opportunity to Lead Securities Fraud "
          "Class Action"), ()),
    (news("FDA drafts guidance", source="fda"), ("XBI", "IBB", "XLV")),
    (news("FDA approves drug", "x " * 900 + "granted to Pfizer Inc.", source="fda"), ("PFE",))])
def test_matching(item, expected):
    assert candidates(item) == expected


def test_edgar_matches_by_cik_not_name():
    filing = edgar.parse(ATOM)[0]
    assert filing.cik == 320193 and "Item 2.02 Results" in filing.body
    assert filing.published == datetime(2026, 12, 22, 21, 30, tzinfo=UTC)
    assert candidates(filing, {320193: "AAPL"}) == ("AAPL",)
    assert candidates(filing, {}) == ()


def test_edgar_text_puts_the_press_release_first():
    submission = ("<DOCUMENT><TYPE>8-K\n<TEXT><p>cover</p></TEXT></DOCUMENT>"
           "<DOCUMENT><TYPE>EX-99.1\n<TEXT><p>news</p></TEXT></DOCUMENT>"
           "<DOCUMENT><TYPE>GRAPHIC\n<TEXT>zzz</TEXT></DOCUMENT>")
    assert edgar.filing_text(submission) == "news cover"


def test_edgar_needs_a_contact():
    with pytest.raises(RuntimeError, match="SEC_CONTACT"):
        edgar.pull({})


@pytest.mark.parametrize("title,keep", [
    ("FDA grants accelerated approval to a drug for multiple myeloma", True),
    ("FDA approves new treatment", True), ("Drugs@FDA Data Files", False),
    ("Generic Drug User Fee Amendments", False), ("Tramotabs / www.tramotabs.com", False)])
def test_fda_housekeeping_is_dropped(title, keep):
    assert bool(fda.DECISION.search(title)) is keep


def test_parsing():
    assert to_text("<p>a<script>evil()</script></p><p>b</p>") == "a b"
    assert parse_time("Fri, 18 Dec 2026 17:34:36 EST") == datetime(2026, 12, 18, 22, 34, 36,
                                                                  tzinfo=UTC)
    bomb = b'<!DOCTYPE x [<!ENTITY a "aaaa">]><rss><item><title>&a;</title></item></rss>'
    with pytest.raises(Exception, match="Entit"):
        rss_items(bomb)


def test_no_leveraged_funds_in_universe():
    inverse = {symbol for symbol, listing in universe().items() if listing.tier == "inverse"}
    assert inverse == {"SH", "PSQ", "RWM"}
    assert article().symbols[0] in universe()
