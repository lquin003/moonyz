"""Shared fetching and parsing. Everything returned from here is untrusted text."""
import hashlib
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser

import httpx
from defusedxml import ElementTree

AGENT = "moonyz/0.1"
MAX_BYTES = 6_000_000
RSS_FIELDS = ("title", "link", "description", "pubDate")


def fetch(url: str, *, agent: str = AGENT, params: dict | None = None) -> bytes:
    """Download a page, and stop reading once it is larger than any real article."""
    with httpx.stream("GET", url, params=params, headers={"User-Agent": agent}, timeout=30,
                      follow_redirects=True) as response:
        response.raise_for_status()
        # Read in pieces, so an endless page cannot fill the memory.
        content = bytearray()
        for chunk in response.iter_bytes():
            content += chunk
            if len(content) >= MAX_BYTES:
                break
    return bytes(content[:MAX_BYTES])


def make_id(source: str, key: str) -> str:
    """The same source and key always give the same ID, so repeats are recognized."""
    return hashlib.sha256(f"{source}|{key}".encode()).hexdigest()[:24]


# Zero-width spaces, soft hyphens and control characters. Unseen, but they break a quote check.
INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
HIDDEN = ("script", "style", "ix:header")  # ix:header holds a filing's machine-readable labels


class _Text(HTMLParser):
    """Collects the visible text of a page. Every tag becomes a space, so words stay apart."""

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        self.hidden += tag in HIDDEN
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in HIDDEN and self.hidden:
            self.hidden -= 1
        self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def to_text(html: str) -> str:
    """The visible text of a page, on one line."""
    parser = _Text()
    # "<![" followed by an unknown word makes Python's parser give up on the whole document.
    parser.feed(re.sub(r"<!\[[^>]*>", " ", html))
    visible = INVISIBLE.sub("", "".join(parser.parts))
    return re.sub(r"\s+", " ", visible).strip()


def parse_time(value: str) -> datetime:
    """A time in either format that feeds use, as UTC."""
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        parsed = parsedate_to_datetime(value)
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).astimezone(UTC)


def rss_items(data: bytes) -> list[dict[str, str]]:
    """The entries of a feed that have a title, a link and a date."""
    entries = [{field: (item.findtext(field) or "").strip() for field in RSS_FIELDS}
               for item in ElementTree.fromstring(data).iter("item")]
    return [entry for entry in entries if entry["title"] and entry["link"] and entry["pubDate"]]
