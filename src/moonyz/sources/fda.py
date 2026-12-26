"""FDA press announcements and drug updates."""
import re

from ..models import Article
from .base import fetch, make_id, parse_time, rss_items, to_text

BASE = "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds"
PRESS, DRUGS = f"{BASE}/press-releases/rss.xml", f"{BASE}/drugs/rss.xml"
# The drugs feed is mostly page updates and warning letters to small web shops.
DECISION = re.compile(
    r"\bFDA (?:\w+ )?(?:approves|grants|authorizes|rejects|withdraws|requires|requests|places|"
    r"removes|limits)\b", re.IGNORECASE)


def pull(env: dict[str, str]) -> list[Article]:
    found = {}
    for feed in (PRESS, DRUGS):
        for item in rss_items(fetch(feed)):
            if feed == DRUGS and not DECISION.search(item["title"]):
                continue
            url = item["link"].replace("http://", "https://", 1)
            key = make_id("fda", url)
            found[key] = Article(id=key, source="fda", url=url, title=item["title"],
                                 body=to_text(item["description"]),
                                 published=parse_time(item["pubDate"]))
    return list(found.values())


def full_text(article: Article, env: dict[str, str]) -> str:
    if not article.url.startswith("https://www.fda.gov/"):
        return article.body
    html = fetch(article.url).decode("utf-8", "replace")
    start = html.find('role="main"')
    end = html.find("</article>", start)
    return to_text("<div " + html[start:end]) if 0 <= start < end else article.body
