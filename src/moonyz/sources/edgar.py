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
PAGES = 3


def _get(url: str, env: dict[str, str], params: dict | None = None) -> bytes:
    contact = env.get("SEC_CONTACT")
    if not contact:
        raise RuntimeError("SEC_CONTACT is not set in .env, so SEC filings are skipped")
    time.sleep(0.2)  # well under the SEC's 10 requests a second
    return fetch(url, agent=f"{AGENT} {contact}", params=params)


def ticker_map(env: dict[str, str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for row in json.loads(_get(TICKERS, env)).values():
        out.setdefault(int(row["cik_str"]), row["ticker"])  # the main share class comes first
    return out


def parse(data: bytes) -> list[Article]:
    out = []
    for entry in ElementTree.fromstring(data).iter(f"{ATOM}entry"):
        title = entry.findtext(f"{ATOM}title") or ""
        link = entry.find(f"{ATOM}link")
        cik = re.search(r"\((\d{10})\)", title)
        if link is None or not cik:
            continue
        url = link.get("href", "")
        out.append(Article(
            id=make_id("edgar", url), source="edgar", url=url, title=title,
            body=to_text(entry.findtext(f"{ATOM}summary") or ""),
            published=parse_time(entry.findtext(f"{ATOM}updated") or ""), cik=int(cik[1])))
    return out


def pull(env: dict[str, str]) -> list[Article]:
    out = []
    for page in range(PAGES):
        batch = parse(_get(CURRENT, env, {"action": "getcurrent", "type": "8-K", "output": "atom",
                                          "count": "100", "start": str(page * 100)}))
        out += batch
        if len(batch) < 100:
            break
    return out


# A PDF or image stored as text, which is gibberish to a reader and can run to thousands of words.
ENCODED = re.compile(r"\bbegin 6\d\d \S+\s.*?(?:\send\b(?=\s*(?:<|$))|\Z)", re.DOTALL)


def filing_text(raw: str) -> str:
    """The 8-K and its press release exhibits, from the full submission file."""
    parts = []
    for doc in re.findall(r"<DOCUMENT>(.*?)(?:</DOCUMENT>|\Z)", raw, re.DOTALL):
        doc = ENCODED.sub(" ", doc)
        kind = re.search(r"<TYPE>([^\s<]+)", doc)
        if kind and (kind[1].startswith("8-K") or kind[1].startswith("EX-99")):
            parts.append((kind[1].startswith("8-K"), to_text(doc.split("<TEXT>", 1)[-1])))
    parts.sort(key=lambda part: part[0])  # exhibits first: they carry the news
    return " ".join(text for _, text in parts)


def full_text(article: Article, env: dict[str, str]) -> str:
    if not article.url.startswith("https://www.sec.gov/") or "-index.htm" not in article.url:
        return article.body
    raw = _get(article.url.split("-index.htm")[0] + ".txt", env).decode("utf-8", "replace")
    return f"{article.body} {filing_text(raw)}".strip()
