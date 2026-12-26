"""PR Newswire. Several industry feeds, because each lists only its newest 20 releases."""
from ..models import Article
from .base import fetch, make_id, parse_time, rss_items, to_text

BASE = "https://www.prnewswire.com/rss"
FEEDS = [f"{BASE}/news-releases-list.rss"] + [
    f"{BASE}/{n}/{n}-list.rss" for n in (
        "financial-services-latest-news", "health-latest-news", "consumer-technology-latest-news",
        "general-business-latest-news", "energy-latest-news")]


def pull(env: dict[str, str]) -> list[Article]:
    found, errors = {}, []
    for feed in FEEDS:
        try:
            items = rss_items(fetch(feed))
        except Exception as error:
            errors.append(error)
            continue
        for item in items:
            key = make_id("wires", item["link"])
            found[key] = Article(id=key, source="wires", url=item["link"], title=item["title"],
                                 body=to_text(item["description"]),
                                 published=parse_time(item["pubDate"]))
    if errors and not found:
        raise errors[0]
    return list(found.values())


def full_text(article: Article, env: dict[str, str]) -> str:
    if not article.url.startswith("https://www.prnewswire.com/"):
        return article.body
    html = fetch(article.url).decode("utf-8", "replace")
    start = html.find('<section class="release-body')
    end = html.find("</section>", start)
    return to_text(html[start:end]) if 0 <= start < end else article.body
