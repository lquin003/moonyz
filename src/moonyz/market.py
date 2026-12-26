"""NYSE regular sessions, computed from the published holiday rules.

Unscheduled closures (weather, days of mourning) are not covered; stale quotes stop trading then.
"""

from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


def _nth(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


@cache
def holidays(year: int) -> frozenset[date]:
    days = {
        _nth(year, 1, 0, 3),
        _nth(year, 2, 0, 3),
        _easter(year) - timedelta(days=2),
        _nth(year, 6, 0, 1) - timedelta(days=7),
        _nth(year, 9, 0, 1),
        _nth(year, 11, 3, 4),
    }
    for month, day in ((1, 1), (6, 19), (7, 4), (12, 25)):
        fixed = date(year, month, day)
        if fixed.weekday() == 6:
            fixed += timedelta(days=1)
        elif fixed.weekday() == 5:
            if month == 1:
                continue  # NYSE does not observe a Saturday New Year's Day on Friday
            fixed -= timedelta(days=1)
        days.add(fixed)
    return frozenset(days)


def is_session(day: date) -> bool:
    return day.weekday() < 5 and day not in holidays(day.year)


def session(day: date) -> tuple[datetime, datetime] | None:
    if not is_session(day):
        return None
    early = {
        _nth(day.year, 11, 3, 4) + timedelta(days=1),
        date(day.year, 7, 3),
        date(day.year, 12, 24),
    }
    close = time(13) if day in early else time(16)
    return datetime.combine(day, time(9, 30), NY), datetime.combine(day, close, NY)


def is_open(now: datetime) -> bool:
    hours = session(now.astimezone(NY).date())
    return hours is not None and hours[0] <= now < hours[1]


def next_session(day: date) -> date:
    day += timedelta(days=1)
    while not is_session(day):
        day += timedelta(days=1)
    return day


def sessions_between(start: date, end: date) -> int:
    """Trading days after start, up to and including end."""
    return sum(is_session(start + timedelta(days=i)) for i in range(1, (end - start).days + 1))


def news_is_fresh(published: datetime, now: datetime, max_hours: float) -> bool:
    """Within the age limit, or published since the last close and now in the next session."""
    if published > now + timedelta(minutes=10):
        return False
    if now - published <= timedelta(hours=max_hours):
        return True
    day = published.astimezone(NY).date()
    hours = session(day)
    first = day if hours and published < hours[1] else next_session(day)
    if hours and published < hours[1]:
        return False  # it already had a session to trade in
    return now.astimezone(NY).date() <= first


def utcnow() -> datetime:
    return datetime.now(UTC)
