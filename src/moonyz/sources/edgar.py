"""SEC 8-K filings. The SEC asks automated clients to declare a contact, read from .env."""
import json
import re
import time

from defusedxml import ElementTree

from ..models import Article
from .base import AGENT, fetch, make_id, parse_time, to_text

CURRENT = "https://www.sec.gov/cgi-bin/browse-edgar"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
ATOM = "{http://www.w3.org/2005/Atom}"
PAGES = 3  # of 100 filings each


def _get(url: str, env: dict[str, str], params: dict | None = None) -> bytes:
    """Fetch from the SEC, with the contact address it asks for and at a polite pace."""
    contact = env.get("SEC_CONTACT")
    if not contact:
        raise RuntimeError("SEC_CONTACT is not set in .env, so SEC filings are skipped")
    time.sleep(0.2)  # well under the SEC's 10 requests a second
    return fetch(url, agent=f"{AGENT} {contact}", params=params)


def ticker_map(env: dict[str, str]) -> dict[int, str]:
    """Each company's SEC number and its ticker."""
    tickers: dict[int, str] = {}
    for company in json.loads(_get(TICKERS, env)).values():
        # The main share class comes first, so later ones are ignored.
        tickers.setdefault(int(company["cik_str"]), company["ticker"])
    return tickers


def _article(entry) -> Article | None:
    """One filing from the feed, or None if it does not say which company filed it."""
    # The title ends with the company's ten-digit SEC number.
    title = entry.findtext(f"{ATOM}title") or ""
    link = entry.find(f"{ATOM}link")
    cik = re.search(r"\((\d{10})\)", title)
    if link is None or not cik:
        return None
    url = link.get("href", "")
    return Article(
        id=make_id("edgar", url), source="edgar", url=url, title=title,
        body=to_text(entry.findtext(f"{ATOM}summary") or ""),
        published=parse_time(entry.findtext(f"{ATOM}updated") or ""), cik=int(cik[1]))


def parse(data: bytes) -> list[Article]:
    articles = [_article(entry) for entry in ElementTree.fromstring(data).iter(f"{ATOM}entry")]
    return [article for article in articles if article]


def pull(env: dict[str, str]) -> list[Article]:
    """The newest 8-Ks from all companies."""
    articles = []
    for page in range(PAGES):
        batch = parse(_get(CURRENT, env, {"action": "getcurrent", "type": "8-K", "output": "atom",
                                          "count": "100", "start": str(page * 100)}))
        articles += batch
        if len(batch) < 100:  # a page that is not full is the last one
            break
    return articles


# A PDF or image stored as text, which is gibberish to a reader and can run to thousands of words.
ENCODED = re.compile(r"\bbegin 6\d\d \S+\s.*?(?:\send\b(?=\s*(?:<|$))|\Z)", re.DOTALL)


def filing_text(raw: str) -> str:
    """The 8-K and its press release exhibits, from the full submission file."""
    exhibits, main_forms = [], []
    for document in re.findall(r"<DOCUMENT>(.*?)(?:</DOCUMENT>|\Z)", raw, re.DOTALL):
        document = ENCODED.sub(" ", document)
        kind = re.search(r"<TYPE>([^\s<]+)", document)
        if not kind or not kind[1].startswith(("8-K", "EX-99")):
            continue
        text = to_text(document.split("<TEXT>", 1)[-1])
        (main_forms if kind[1].startswith("8-K") else exhibits).append(text)
    return " ".join([*exhibits, *main_forms])  # exhibits first: they carry the news


def full_text(article: Article, env: dict[str, str]) -> str:
    # Only follow links to the SEC itself. The .txt file holds every document of a filing.
    if not article.url.startswith("https://www.sec.gov/") or "-index.htm" not in article.url:
        return article.body
    raw = _get(article.url.split("-index.htm")[0] + ".txt", env).decode("utf-8", "replace")
    return f"{article.body} {filing_text(raw)}".strip()
