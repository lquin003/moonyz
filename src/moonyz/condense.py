"""Shortens an article before Claude reads it, by leaving out text that never carries news. Pure.

Sentences are kept or dropped whole and never reworded, so a quote can still be checked against the
original article.
"""
import re

GAP = "[...]"

# Machine-readable labels at the top of a filing, such as "us-gaap:CommonStockMember".
LABELS = re.compile(r"\S*(?:us-gaap|xbrli|iso4217|dei):\S*|\b\S+:\S+Member\b|\b0\d{9}\b"
                    r"|\b\d{4}-\d\d-\d\d \d{4}-\d\d-\d\d\b")
# The SEC form's cover page: from its heading to the first item, or to the last standard question.
COVER = re.compile(r"UNITED STATES SECURITIES AND EXCHANGE COMMISSION.{0,6000}?"
                   r"(?=\bItem\s+\d\.\d\d)", re.IGNORECASE | re.DOTALL)
SENTENCE = re.compile(r"(?<=[.!?]) +(?=[A-Z“\"•(])")
# Legal wording, dropped at any length: these sentences are long lists of possible risks.
LEGAL = re.compile(
    r"forward-looking statements?|safe harbor|private securities litigation reform"
    r"|undertakes? no obligation|actual results (?:\S+ ){0,4}differ|shall not be deemed"
    r"|pursuant to the requirements|duly caused this report", re.IGNORECASE)
# Contact details and housekeeping, dropped only from short sentences: a headline often runs into
# the phone numbers above it, with no full stop in between.
MINOR = re.compile(
    r"conference call|webcast|dial-in|investor relations|media contact|risk factors"
    r"|incorporated (?:herein )?by reference|furnished (?:as|herewith|pursuant)"
    r"|cover page interactive data|reconciliations? (?:of|to|between)|for more information"
    r"|visit (?:us|www|our)|trademarks?\b|follow us", re.IGNORECASE)
MINOR_WORDS = 45
OPENING = 150         # words at the start that are always kept: the headline and the main point
# Filings that report only these are routine: 5.02 is people, 5.03 bylaws, 5.07 a shareholder vote.
ROUTINE = frozenset({"5.02", "5.03", "5.04", "5.05", "5.07", "5.08"})
ATTACHMENT = "9.01"   # only says that a document is attached; alone, it can hold real news
TOP_JOB = re.compile(r"chief (?:executive|financial) officer|\b(?:CEO|CFO)\b", re.IGNORECASE)
CHANGE = re.compile(r"resign|step(?:s|ped|ping)? down|depart|terminat|succe(?:ed|ss)|transition"
                    r"|reinstat|interim|retire", re.IGNORECASE)
ROUTINE_WORDS = 900   # how much of a filing about people is searched for a change at the top


# Everyday marks, as in "$1,234.5", "(12%)", "Q3/Q4", "R&D" or "https://a.com/b_c?d=1".
SYMBOL = re.compile(r"[^\w\s.,;:$%()/'\"&*+=?#@\u2010-\u2027\u2030-\u203a\u00a2-\u00be\u2122-]")
GARBLED = 0.05        # share of words; measured on 12,195 filings


def garbled(text: str, words: int = 900) -> bool:
    """Whether the text looks like a file or font that was not decoded, instead of language."""
    shown = text.split()[:words]
    # A word is odd if it could not be decoded, or mixes several symbols that prose never uses.
    odd = sum("\ufffd" in word or len(set(SYMBOL.findall(word))) >= 2 for word in shown)
    return len(shown) >= 20 and odd / len(shown) > GARBLED


def items(body: str) -> set[str]:
    """The SEC item numbers in the filing's summary, which comes before its text."""
    return set(re.findall(r"\b\d\.\d\d\b", body[:300].split("Document")[0]))


def routine(source: str, body: str) -> bool:
    """A filing not worth a Claude call. A new or departing chief executive or finance chief is."""
    if source != "edgar":
        return False
    # Every item must be routine. One item of real news is enough to keep the filing.
    reported = items(body) - {ATTACHMENT}
    if not reported or not reported <= ROUTINE:
        return False

    # A change at the very top of a company does matter.
    text = condense(body, ROUTINE_WORDS)
    return not ("5.02" in reported and TOP_JOB.search(text) and CHANGE.search(text))


def _is_filler(sentence: str) -> bool:
    """Legal wording of any length, or a short sentence of contact details."""
    is_short = len(sentence.split()) <= MINOR_WORDS
    return bool(LEGAL.search(sentence) or (is_short and MINOR.search(sentence)))


def condense(body: str, max_words: int) -> str:
    """The first `max_words` words that carry news. GAP marks each place where text was left out."""
    # Some filings run to a whole book, so only look at the part that could be used.
    beginning = " ".join(body.split()[:max_words * 5])

    # Remove machine-readable labels and the SEC cover page.
    readable = COVER.sub(f" {GAP} ", LABELS.sub(" ", beginning))

    # Keep whole sentences until the limit, always including the opening.
    kept, word_count = [], 0
    for sentence in SENTENCE.split(readable):
        if word_count >= OPENING and _is_filler(sentence):
            if kept[-1] != GAP:
                kept.append(GAP)
            continue
        words = sentence.split()[:max_words - word_count]
        kept.append(" ".join(words))
        word_count += len(words)
        if word_count >= max_words:
            break
    return " ".join(kept)
