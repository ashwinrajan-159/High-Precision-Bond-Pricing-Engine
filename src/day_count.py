"""Exact fixed-income day-count convention implementations."""

from __future__ import annotations

import calendar
from datetime import date

from src.models import DayCountConvention


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian calendar year is a leap year."""
    return calendar.isleap(year)


def days_in_year(year: int) -> int:
    """Return exact calendar days in the given year (366 for leap years, else 365)."""
    return 366 if is_leap_year(year) else 365


def is_end_of_february(d: date) -> bool:
    """Return True if date is the last calendar day of February (28 or 29)."""
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention,
) -> float:
    """Compute exact year fraction between two dates under the specified convention.

    Args:
        start_date: Period accrual start date (inclusive).
        end_date: Period accrual end date (exclusive).
        convention: Fixed-income day-count convention.

    Returns:
        Non-negative year fraction as float.

    Raises:
        ValueError: If end_date precedes start_date.
    """
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) cannot precede start_date ({start_date})")
    if end_date == start_date:
        return 0.0

    if convention == DayCountConvention.ACT_360:
        return (end_date - start_date).days / 360.0

    if convention == DayCountConvention.ACT_365F:
        return (end_date - start_date).days / 365.0

    if convention == DayCountConvention.ACT_ACT_ISDA:
        if start_date.year == end_date.year:
            return (end_date - start_date).days / float(days_in_year(start_date.year))

        next_jan1 = date(start_date.year + 1, 1, 1)
        start_jan1_end = date(end_date.year, 1, 1)

        first_part = (next_jan1 - start_date).days / float(days_in_year(start_date.year))
        full_years = float(end_date.year - start_date.year - 1)
        last_part = (end_date - start_jan1_end).days / float(days_in_year(end_date.year))
        return first_part + full_years + last_part

    if convention == DayCountConvention.THIRTY_360_US:
        d1, m1, y1 = start_date.day, start_date.month, start_date.year
        d2, m2, y2 = end_date.day, end_date.month, end_date.year

        eom_feb_1 = is_end_of_february(start_date)
        eom_feb_2 = is_end_of_february(end_date)

        if eom_feb_1 and eom_feb_2:
            d2 = 30
        if eom_feb_1:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30

        return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0

    if convention == DayCountConvention.THIRTY_360_EU:
        d1, m1, y1 = start_date.day, start_date.month, start_date.year
        d2, m2, y2 = end_date.day, end_date.month, end_date.year

        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30

        return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0

    raise ValueError(f"Unsupported day-count convention: {convention}")
