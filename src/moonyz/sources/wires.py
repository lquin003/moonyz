"""PR Newswire. Several industry feeds, because each lists only its newest 20 releases."""
from ..models import Article
from .base import fetch, make_id, parse_time, rss_items, to_text

BASE = "https://www.prnewswire.com/rss"
FEEDS = [f"{BASE}/news-releases-list.rss"] + [
    f"{BASE}/{industry}/{industry}-list.rss" for industry in (
        "financial-services-latest-news", "health-latest-news", "consumer-technology-latest-news",
        "general-business-latest-news", "energy-latest-news")]


def _article(item: dict[str, str]) -> Article:
    return Article(id=make_id("wires", item["link"]), source="wires", url=item["link"],
                   title=item["title"], body=to_text(item["description"]),
                   published=parse_time(item["pubDate"]))


def pull(env: dict[str, str]) -> list[Article]:
    """Every release in the feeds, once. Fails only if no feed gave anything."""
    items, errors = [], []
    for feed in FEEDS:
        try:
            items += rss_items(fetch(feed))
        except Exception as error:
            errors.append(error)

    # A release can be in several feeds, so keep one copy of each.
    articles = {article.id: article for article in map(_article, items)}
    if errors and not articles:
        raise errors[0]
    return list(articles.values())


def full_text(article: Article, env: dict[str, str]) -> str:
    if not article.url.startswith("https://www.prnewswire.com/"):
        return article.body
    # Only the release itself. If it cannot be found on the page, use the summary.
    html = fetch(article.url).decode("utf-8", "replace")
    start = html.find('<section class="release-body')
    end = html.find("</section>", start)
    return to_text(html[start:end]) if 0 <= start < end else article.body
