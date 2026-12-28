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


def fetch(url: str, *, agent: str = AGENT, params: dict | None = None) -> bytes:
    with httpx.stream("GET", url, params=params, headers={"User-Agent": agent}, timeout=30,
                      follow_redirects=True) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            data += chunk
            if len(data) >= MAX_BYTES:
                break
    return bytes(data[:MAX_BYTES])


def make_id(source: str, key: str) -> str:
    return hashlib.sha256(f"{source}|{key}".encode()).hexdigest()[:24]


# Zero-width spaces, soft hyphens and control characters. Unseen, but they break a quote check.
INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
HIDDEN = ("script", "style", "ix:header")  # ix:header holds a filing's machine-readable labels


class _Text(HTMLParser):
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
    parser = _Text()
    # "<![" followed by an unknown word makes Python's parser give up on the whole document.
    parser.feed(re.sub(r"<!\[[^>]*>", " ", html))
    return re.sub(r"\s+", " ", INVISIBLE.sub("", "".join(parser.parts))).strip()


def parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        parsed = parsedate_to_datetime(value)
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).astimezone(UTC)


def rss_items(data: bytes) -> list[dict[str, str]]:
    items = []
    for item in ElementTree.fromstring(data).iter("item"):
        row = {k: (item.findtext(k) or "").strip() for k in ("title", "link", "description",
                                                             "pubDate")}
        if row["title"] and row["link"] and row["pubDate"]:
            items.append(row)
    return items
