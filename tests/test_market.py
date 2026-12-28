from datetime import UTC, date, datetime

import pytest

from moonyz.market import holidays, is_open, news_is_fresh, session


def test_2026_holidays():
    assert holidays(2026) == {date(2026, month, day) for month, day in (
        (1, 1), (1, 19), (2, 16), (4, 3), (5, 25), (6, 19), (7, 3), (9, 7), (11, 26), (12, 25))}


def test_saturday_new_year_is_not_observed():
    assert session(date(2027, 12, 31)) is not None


def at(*args):
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize("now,expected", [
    (at(2026, 12, 22, 14, 29), False), (at(2026, 12, 22, 14, 30), True),
    (at(2026, 12, 22, 20, 59), True), (at(2026, 12, 22, 21, 0), False),
    (at(2026, 12, 24, 17, 59), True), (at(2026, 12, 24, 18, 0), False),   # early close
    (at(2026, 12, 25, 17, 0), False), (at(2026, 12, 26, 17, 0), False),
    (at(2026, 7, 1, 13, 30), True)])  # summer time
def test_open_hours(now, expected):
    assert is_open(now) is expected


@pytest.mark.parametrize("published,now,expected", [
    (at(2026, 12, 21, 17), at(2026, 12, 22, 17), True),
    (at(2026, 12, 21, 16, 59), at(2026, 12, 22, 17), False),
    (at(2026, 12, 18, 22), at(2026, 12, 21, 20), True),    # Friday evening, Monday session
    (at(2026, 12, 18, 22), at(2026, 12, 22, 15), False),   # but not Tuesday
    (at(2026, 12, 18, 16), at(2026, 12, 21, 15), False),   # Friday morning had its session
    (at(2026, 12, 24, 19), at(2026, 12, 28, 15), True),    # over Christmas and a weekend
    (at(2026, 12, 23, 17), at(2026, 12, 22, 17), False)])  # dated in the future
def test_news_age(published, now, expected):
    assert news_is_fresh(published, now, 24) is expected
