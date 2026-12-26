"""The allowed tickers, and deciding which of them an article is about."""

import csv
import re
from dataclasses import dataclass
from functools import cache

from .config import REPO, Tier
from .models import Article

LAW_FIRM = re.compile(
    r"class action|securities fraud|shareholder alert|investor alert|lead plaintiff|"
    r"\bLLP\b|law (?:firm|offices)|investors? (?:who|with|have) .*(?:loss|opportunity)",
    re.IGNORECASE,
)
TICKER = re.compile(r"\((?:NYSE|NASDAQ|Nasdaq)[^:()]{0,20}:\s*([A-Z]{1,5})\b")
FDA_ETFS = ("XBI", "IBB", "XLV")
MAX_CANDIDATES = 3


@dataclass(frozen=True)
class Listing:
    symbol: str
    tier: Tier
    sector: str
    pattern: re.Pattern | None


@cache
def universe() -> dict[str, Listing]:
    out = {}
    with (REPO / "universe.csv").open() as handle:
        for row in csv.DictReader(handle):
            names = [re.escape(a) for a in row["aliases"].split("|") if a]
            # Case-insensitive because SEC names are upper case.
            pattern = (
                re.compile(rf"(?<!\w)(?:{'|'.join(names)})(?!\w)", re.IGNORECASE) if names else None
            )
            out[row["symbol"]] = Listing(row["symbol"], row["tier"], row["sector"], pattern)
    return out


def candidates(article: Article, ciks: dict[int, str] | None = None) -> tuple[str, ...]:
    """Tickers the analyst may comment on for this article; empty means ignore it."""
    if article.cik is not None:
        symbol = (ciks or {}).get(article.cik)
        return (symbol,) if symbol in universe() else ()
    if LAW_FIRM.search(article.title) or LAW_FIRM.search(article.body[:400]):
        return ()
    # FDA pages name the drug maker late; press releases lead with their subject.
    reach = None if article.source == "fda" else 600
    lead = f"{article.title}\n{article.body[:reach]}"
    found = [s for s in TICKER.findall(lead) if s in universe()]
    found += [x.symbol for x in universe().values() if x.pattern and x.pattern.search(lead)]
    if article.source == "fda" and not found:
        found = list(FDA_ETFS)
    return tuple(dict.fromkeys(found))[:MAX_CANDIDATES]
