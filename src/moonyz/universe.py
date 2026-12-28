"""The allowed tickers, and deciding which of them an article is about."""

import csv
import re
from dataclasses import dataclass
from functools import cache

from .config import REPO, Tier
from .models import Article

# Law firms advertise for clients under a company's name. That is not news about the company.
LAW_FIRM = re.compile(
    r"class action|securities fraud|shareholder alert|investor alert|lead plaintiff|"
    r"\bLLP\b|law (?:firm|offices)|investors? (?:who|with|have) .*(?:loss|opportunity)",
    re.IGNORECASE,
)
# A ticker as press releases write it, such as "(NYSE: PFE)".
TICKER = re.compile(r"\((?:NYSE|NASDAQ|Nasdaq)[^:()]{0,20}:\s*([A-Z]{1,5})\b")
FDA_ETFS = ("XBI", "IBB", "XLV")
MAX_CANDIDATES = 3


@dataclass(frozen=True)
class Listing:
    symbol: str
    tier: Tier
    sector: str
    pattern: re.Pattern | None


def _listing(row: dict[str, str]) -> Listing:
    """One line of universe.csv, with a pattern that finds any of the company's names."""
    names = [re.escape(alias) for alias in row["aliases"].split("|") if alias]
    # Case-insensitive because SEC names are upper case.
    pattern = (
        re.compile(rf"(?<!\w)(?:{'|'.join(names)})(?!\w)", re.IGNORECASE) if names else None
    )
    return Listing(row["symbol"], row["tier"], row["sector"], pattern)


@cache
def universe() -> dict[str, Listing]:
    """Every ticker in universe.csv."""
    with (REPO / "universe.csv").open() as handle:
        listings = [_listing(row) for row in csv.DictReader(handle)]
    return {listing.symbol: listing for listing in listings}


def candidates(article: Article, ciks: dict[int, str] | None = None) -> tuple[str, ...]:
    """Tickers the analyst may comment on for this article; empty means ignore it."""
    # An SEC filing says exactly which company it is from.
    if article.cik is not None:
        symbol = (ciks or {}).get(article.cik)
        return (symbol,) if symbol in universe() else ()
    if LAW_FIRM.search(article.title) or LAW_FIRM.search(article.body[:400]):
        return ()
    # FDA pages name the drug maker late; press releases lead with their subject.
    reach = None if article.source == "fda" else 600
    lead = f"{article.title}\n{article.body[:reach]}"

    # Tickers written out come first, then companies mentioned by name.
    found = [symbol for symbol in TICKER.findall(lead) if symbol in universe()]
    found += [listing.symbol for listing in universe().values()
              if listing.pattern and listing.pattern.search(lead)]

    # FDA news that names no listed company may still move the whole sector.
    if article.source == "fda" and not found:
        found = list(FDA_ETFS)
    return tuple(dict.fromkeys(found))[:MAX_CANDIDATES]
