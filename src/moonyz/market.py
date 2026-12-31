"""NYSE regular sessions, computed from the published holiday rules.

Unscheduled closures (weather, days of mourning) are not covered; stale quotes stop trading then.
"""

from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


def _nth(year: int, month: int, weekday: int, count: int) -> date:
    """Such as the third Monday of a month. Monday is weekday 0."""
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (count - 1))


def _easter(year: int) -> date:
    """Easter Sunday, by the standard formula for the Gregorian calendar (Meeus, Jones, Butcher)."""
    # Where the year falls in the 19-year cycle of the moon, and in its century.
    moon_year, century, year_of_century = year % 19, year // 100, year % 100
    century_leaps, century_rest = divmod(century, 4)
    leap_years, years_since_leap = divmod(year_of_century, 4)

    # Days from March 21 to the first full moon of spring, then on to the Sunday after it.
    moon_drift = (8 * century + 13) // 25
    to_full_moon = (19 * moon_year + century - century_leaps - moon_drift + 15) % 30
    to_sunday = (32 + 2 * century_rest + 2 * leap_years - to_full_moon - years_since_leap) % 7

    # A few years would otherwise land one week too late.
    weeks_too_late = (moon_year + 11 * to_full_moon + 22 * to_sunday) // 451
    month, day = divmod(to_full_moon + to_sunday - 7 * weeks_too_late + 114, 31)
    return date(year, month, day + 1)


@cache
def holidays(year: int) -> frozenset[date]:
    # Holidays that move from year to year.
    days = {
        _nth(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth(year, 2, 0, 3),  # Presidents' Day
        _easter(year) - timedelta(days=2),  # Good Friday
        _nth(year, 6, 0, 1) - timedelta(days=7),  # Memorial Day, the last Monday of May
        _nth(year, 9, 0, 1),  # Labor Day
        _nth(year, 11, 3, 4),  # Thanksgiving
    }

    # Holidays on a fixed date, moved to the nearest weekday when they fall on a weekend.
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
    # Days that close at 13:00: after Thanksgiving, and before July 4 and Christmas.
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


def in_after_hours(now: datetime) -> bool:
    """From 7:00 to the open, and for four hours after the close, on trading days."""
    hours = session(now.astimezone(NY).date())
    if hours is None or is_open(now):
        return False
    return datetime.combine(hours[0].date(), time(7), NY) <= now < hours[1] + timedelta(hours=4)


def next_open(now: datetime) -> datetime:
    """The next time the market opens."""
    day = now.astimezone(NY).date()
    hours = session(day)
    return hours[0] if hours and now < hours[0] else session(next_session(day))[0]


def next_session(day: date) -> date:
    day += timedelta(days=1)
    while not is_session(day):
        day += timedelta(days=1)
    return day


def sessions_between(start: date, end: date) -> int:
    """Trading days after start, up to and including end."""
    days = range(1, (end - start).days + 1)
    return sum(is_session(start + timedelta(days=offset)) for offset in days)


def news_is_fresh(published: datetime, now: datetime, max_hours: float) -> bool:
    """Within the age limit, or published since the last close and now in the next session."""
    # A date in the future is a mistake; anything within the age limit is fresh.
    if published > now + timedelta(minutes=10):
        return False
    if now - published <= timedelta(hours=max_hours):
        return True
    # Older news counts only if the market has not had a session to react to it.
    day = published.astimezone(NY).date()
    hours = session(day)
    if hours and published < hours[1]:
        return False  # it already had a session to trade in
    return now.astimezone(NY).date() <= next_session(day)


def utcnow() -> datetime:
    return datetime.now(UTC)
