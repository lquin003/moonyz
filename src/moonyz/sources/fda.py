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


def _is_news(feed: str, item: dict[str, str]) -> bool:
    return feed != DRUGS or bool(DECISION.search(item["title"]))


def _article(item: dict[str, str]) -> Article:
    url = item["link"].replace("http://", "https://", 1)
    return Article(id=make_id("fda", url), source="fda", url=url, title=item["title"],
                   body=to_text(item["description"]), published=parse_time(item["pubDate"]))


def _feed_articles(feed: str) -> list[Article]:
    return [_article(item) for item in rss_items(fetch(feed)) if _is_news(feed, item)]


def pull(env: dict[str, str]) -> list[Article]:
    # The two feeds overlap, so keep one copy of each article.
    articles = _feed_articles(PRESS) + _feed_articles(DRUGS)
    return list({article.id: article for article in articles}.values())


def full_text(article: Article, env: dict[str, str]) -> str:
    if not article.url.startswith("https://www.fda.gov/"):
        return article.body
    # Only the main part of the page, without menus. If it cannot be found, use the summary.
    html = fetch(article.url).decode("utf-8", "replace")
    start = html.find('role="main"')
    end = html.find("</article>", start)
    return to_text("<div " + html[start:end]) if 0 <= start < end else article.body
