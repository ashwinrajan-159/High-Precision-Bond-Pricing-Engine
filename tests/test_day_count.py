"""Unit and leap-year boundary tests for day-count conventions."""

from __future__ import annotations

from datetime import date

import pytest

from src.day_count import days_in_year, is_leap_year, year_fraction
from src.models import DayCountConvention


def test_leap_year_classification() -> None:
    assert is_leap_year(2000) is True
    assert is_leap_year(2024) is True
    assert is_leap_year(1900) is False
    assert is_leap_year(2100) is False
    assert is_leap_year(2025) is False
    assert days_in_year(2024) == 366
    assert days_in_year(2025) == 365


def test_zero_length_and_invalid_order() -> None:
    d = date(2024, 2, 29)
    for conv in DayCountConvention:
        assert year_fraction(d, d, conv) == 0.0
        with pytest.raises(ValueError):
            year_fraction(date(2024, 3, 1), d, conv)


def test_act_360_and_act_365f_leap_crossing() -> None:
    d1 = date(2024, 2, 28)
    d2 = date(2024, 3, 1)
    # 2024 is leap year: Feb 28 -> Feb 29 -> Mar 1 = 2 days
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(2.0 / 360.0, abs=1e-14)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(2.0 / 365.0, abs=1e-14)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(2.0 / 366.0, abs=1e-14)


def test_act_act_isda_cross_year_leap_split() -> None:
    # Dec 30, 2023 (non-leap) -> Jan 3, 2024 (leap): 2 days in 2023 + 2 days in 2024
    d1 = date(2023, 12, 30)
    d2 = date(2024, 1, 3)
    expected = 2.0 / 365.0 + 2.0 / 366.0
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(expected, abs=1e-14)

    # Full leap year Jan 1, 2024 -> Jan 1, 2025 equals exactly 1.0
    assert year_fraction(
        date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA
    ) == pytest.approx(1.0, abs=1e-14)


def test_thirty_360_us_vs_eu_february_and_31st() -> None:
    # US 30/360 treats Feb EOM as day 30 when both dates are Feb EOM or start is Feb EOM
    d1 = date(2024, 2, 29)
    d2 = date(2024, 8, 31)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == pytest.approx(0.5, abs=1e-14)
    # EU 30E/360 keeps d1=29, adjusts d2=31->30 => 181/360
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_EU) == pytest.approx(181.0 / 360.0, abs=1e-14)

    # 31st -> 30th for both conventions when d1=31 and d2=31
    assert year_fraction(
        date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_360_US
    ) == pytest.approx(60.0 / 360.0, abs=1e-14)
    assert year_fraction(
        date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_360_EU
    ) == pytest.approx(60.0 / 360.0, abs=1e-14)
