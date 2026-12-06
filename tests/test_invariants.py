"""Property-based (Hypothesis) and adversarial edge-case invariant suite."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from src.cli import generate_evaluation_portfolio, load_batch_from_path, main as cli_main
from src.day_count import year_fraction
from src.models import (
    AmortizationEntry,
    BusinessDayConvention,
    CallScheduleEntry,
    CouponType,
    DayCountConvention,
    MarketCurve,
    StepUpCoupon,
    StubConvention,
    TermSheet,
)
from src.pricer import price_batch_vectorized, price_bond, price_from_ytm, solve_ytm
from src.schedule import add_months, generate_cash_flow_schedule


def _sample_curve(val_date: date = date(2025, 3, 15)) -> MarketCurve:
    return MarketCurve(
        valuation_date=val_date,
        tenors_years=[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        zero_rates=[0.04, 0.042, 0.044, 0.046, 0.05, 0.054, 0.057],
        day_count=DayCountConvention.ACT_365F,
    )


# ---------------------------------------------------------------------------
# Mandatory Invariant 1: Clean/Dirty Identity
# ---------------------------------------------------------------------------
@given(
    coupon_rate=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    ytm=st.floats(min_value=-0.02, max_value=0.40, allow_nan=False, allow_infinity=False),
    frequency=st.sampled_from([1, 2, 4, 12]),
    day_count=st.sampled_from(list(DayCountConvention)),
    settle_offset=st.integers(min_value=0, max_value=720),
    tenor_years=st.integers(min_value=2, max_value=15),
)
@settings(max_examples=75, deadline=None)
def test_invariant_1_clean_dirty_identity(
    coupon_rate: float,
    ytm: float,
    frequency: int,
    day_count: DayCountConvention,
    settle_offset: int,
    tenor_years: int,
) -> None:
    issue = date(2024, 1, 15)
    maturity = date(2024 + tenor_years, 1, 15)
    settlement = issue + timedelta(days=settle_offset)
    if settlement >= maturity:
        settlement = maturity - timedelta(days=1)

    ts = TermSheet(
        bond_id="HYP-CD",
        issue_date=issue,
        maturity_date=maturity,
        settlement_date=settlement,
        par_value=1000.0,
        coupon_type=CouponType.FIXED,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        ytm_override=ytm,
    )
    res = price_bond(ts, _sample_curve(settlement))
    assert abs((res.clean_price + res.accrued_interest) - res.dirty_price) < 1e-12


# ---------------------------------------------------------------------------
# Mandatory Invariant 2: Price-Yield Round-Trip Parity (-2% to +40%)
# ---------------------------------------------------------------------------
@given(
    coupon_rate=st.floats(min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False),
    ytm=st.floats(min_value=-0.02, max_value=0.40, allow_nan=False, allow_infinity=False),
    frequency=st.sampled_from([1, 2, 4, 12]),
    day_count=st.sampled_from(list(DayCountConvention)),
    settle_offset=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=75, deadline=None)
def test_invariant_2_price_yield_roundtrip(
    coupon_rate: float,
    ytm: float,
    frequency: int,
    day_count: DayCountConvention,
    settle_offset: int,
) -> None:
    issue = date(2024, 2, 29)
    maturity = date(2030, 2, 28)
    settlement = issue + timedelta(days=settle_offset)
    curve = _sample_curve(settlement)

    ts = TermSheet(
        bond_id="HYP-RT",
        issue_date=issue,
        maturity_date=maturity,
        settlement_date=settlement,
        par_value=1000.0,
        coupon_type=CouponType.FIXED,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
    )
    sched = generate_cash_flow_schedule(ts, curve)
    cfs = [f.total_cash_flow for f in sched.flows]
    ks = [f.fractional_periods for f in sched.flows]

    p_target, _, _ = price_from_ytm(cfs, ks, frequency, ytm)
    solved_y, converged, _, _ = solve_ytm(cfs, ks, frequency, p_target)
    assert converged is True
    p_roundtrip, _, _ = price_from_ytm(cfs, ks, frequency, solved_y)
    assert abs(p_roundtrip - p_target) < 1e-10


# ---------------------------------------------------------------------------
# Mandatory Invariant 3: Par Bond Identity
# ---------------------------------------------------------------------------
@given(
    rate=st.floats(min_value=0.005, max_value=0.25, allow_nan=False, allow_infinity=False),
    par_value=st.floats(min_value=100.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
    frequency=st.sampled_from([1, 2, 4, 12]),
    day_count=st.sampled_from(list(DayCountConvention)),
)
@settings(max_examples=50, deadline=None)
def test_invariant_3_par_bond_identity(
    rate: float,
    par_value: float,
    frequency: int,
    day_count: DayCountConvention,
) -> None:
    issue = date(2024, 3, 15)
    maturity = date(2029, 3, 15)
    # Settle cleanly on a coupon date (exact 1 year after issue)
    settlement = date(2025, 3, 15)
    ts = TermSheet(
        bond_id="HYP-PAR",
        issue_date=issue,
        maturity_date=maturity,
        settlement_date=settlement,
        par_value=par_value,
        coupon_type=CouponType.FIXED,
        coupon_rate=rate,
        frequency=frequency,
        day_count=day_count,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        ytm_override=rate,
    )
    res = price_bond(ts, _sample_curve(settlement))
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert abs(res.clean_price - par_value) < 1e-10


# ---------------------------------------------------------------------------
# Mandatory Invariant 4: Monotonicity & Convexity (2nd-order Taylor check)
# ---------------------------------------------------------------------------
@given(
    ytm=st.floats(min_value=-0.02, max_value=0.40, allow_nan=False, allow_infinity=False),
    coupon_rate=st.floats(min_value=0.01, max_value=0.15, allow_nan=False, allow_infinity=False),
    frequency=st.sampled_from([1, 2, 4]),
)
@settings(max_examples=60, deadline=None)
def test_invariant_4_monotonicity_and_convexity(
    ytm: float,
    coupon_rate: float,
    frequency: int,
) -> None:
    settlement = date(2025, 3, 15)
    ts = TermSheet(
        bond_id="HYP-MONO",
        issue_date=date(2024, 3, 15),
        maturity_date=date(2032, 3, 15),
        settlement_date=settlement,
        par_value=1000.0,
        coupon_type=CouponType.FIXED,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=DayCountConvention.ACT_ACT_ISDA,
        ytm_override=ytm,
    )
    curve = _sample_curve(settlement)
    sched = generate_cash_flow_schedule(ts, curve)
    cfs = [f.total_cash_flow for f in sched.flows]
    ks = [f.fractional_periods for f in sched.flows]

    p0, dp, d2p = price_from_ytm(cfs, ks, frequency, ytm)
    assert dp < 0.0
    assert d2p > 0.0

    dy = 1e-4  # 1 bp shock
    p_up, _, _ = price_from_ytm(cfs, ks, frequency, ytm + dy)
    p_dn, _, _ = price_from_ytm(cfs, ks, frequency, ytm - dy)
    assert p_up < p0 < p_dn

    res = price_bond(ts, curve)
    taylor_dp = -p0 * res.modified_duration * dy + 0.5 * p0 * res.convexity * (dy * dy)
    fd_dp = p_up - p0
    assert abs(taylor_dp - fd_dp) < 1e-6


# ---------------------------------------------------------------------------
# Mandatory Invariant 5: Conventions & Leap-Year Bounds
# ---------------------------------------------------------------------------
@given(
    start_year=st.integers(min_value=2000, max_value=2035),
    start_month=st.integers(min_value=1, max_value=12),
    start_day=st.integers(min_value=1, max_value=28),
    months_len=st.sampled_from([1, 3, 6]),
    day_count=st.sampled_from(list(DayCountConvention)),
)
@settings(max_examples=80, deadline=None)
def test_invariant_5_day_count_bounds_across_leap_transitions(
    start_year: int,
    start_month: int,
    start_day: int,
    months_len: int,
    day_count: DayCountConvention,
) -> None:
    d1 = date(start_year, start_month, start_day)
    d2 = add_months(d1, months_len, anchor_day=start_day)
    alpha = year_fraction(d1, d2, day_count)
    assert 0.0 <= alpha <= 1.0


def test_leap_feb_28_29_accrual_bounds() -> None:
    # Explicit Feb 28 -> Feb 29 -> Mar 1 leap-year accrual periods
    for conv in DayCountConvention:
        f_leap = year_fraction(date(2024, 2, 28), date(2024, 8, 28), conv)
        f_nonleap = year_fraction(date(2023, 2, 28), date(2023, 8, 28), conv)
        assert 0.0 <= f_leap <= 1.0
        assert 0.0 <= f_nonleap <= 1.0


# ---------------------------------------------------------------------------
# Adversarial & Complex Instrument Edge Cases
# ---------------------------------------------------------------------------
def test_distressed_near_zero_prices_ytm_convergence() -> None:
    # 2025-03-17 is Monday business day (after 2025-03-15 Saturday coupon rolls & pays)
    settlement = date(2025, 3, 17)
    curve = _sample_curve(settlement)
    for distressed_price in (0.01, 0.5, 5.0, 25.0):
        ts = TermSheet(
            bond_id=f"DISTRESSED-{distressed_price}",
            issue_date=date(2022, 3, 15),
            maturity_date=date(2030, 3, 15),
            settlement_date=settlement,
            par_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.05,
            frequency=2,
            day_count=DayCountConvention.THIRTY_360_US,
            market_dirty_price=distressed_price,
        )
        res = price_bond(ts, curve)
        assert res.ytm_converged is True
        assert math.isfinite(res.ytm)
        sched = generate_cash_flow_schedule(ts, curve)
        re_p, _, _ = price_from_ytm(
            [f.total_cash_flow for f in sched.flows],
            [f.fractional_periods for f in sched.flows],
            ts.frequency,
            res.ytm,
        )
        assert abs(re_p - distressed_price) < 1e-10


def test_maturity_day_edge_case_no_nan() -> None:
    mat = date(2025, 3, 15)
    ts = TermSheet(
        bond_id="MATURITY-DAY",
        issue_date=date(2020, 3, 15),
        maturity_date=mat,
        settlement_date=mat,
        par_value=1000.0,
        coupon_type=CouponType.FIXED,
        coupon_rate=0.06,
        frequency=2,
    )
    res = price_bond(ts, _sample_curve(mat))
    assert res.dirty_price == 0.0
    assert res.clean_price == 0.0
    assert res.accrued_interest == 0.0
    assert res.ytm_converged is True
    assert all(
        math.isfinite(x)
        for x in (
            res.dirty_price,
            res.clean_price,
            res.accrued_interest,
            res.ytm,
            res.macaulay_duration,
            res.modified_duration,
            res.convexity,
            res.dv01,
        )
    )


def test_stub_conventions_and_business_day_roll() -> None:
    # Odd first & last stub dates plus weekend roll with holiday
    ts = TermSheet(
        bond_id="STUB-BIZ",
        issue_date=date(2024, 1, 10),
        maturity_date=date(2026, 8, 15),
        settlement_date=date(2024, 3, 15),
        par_value=1000.0,
        coupon_type=CouponType.FIXED,
        coupon_rate=0.05,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ISDA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        stub_convention=StubConvention.SHORT_FIRST,
        first_coupon_date=date(2024, 6, 15),  # Saturday -> rolls to Monday 2024-06-17
        penultimate_coupon_date=date(2026, 6, 15),
    )
    sched = generate_cash_flow_schedule(ts, _sample_curve(date(2024, 3, 15)))
    assert sched.flows[0].is_stub is True
    assert sched.flows[0].payment_date == date(2024, 6, 17)
    assert sched.flows[-1].is_stub is True


def test_floating_step_up_amortizing_and_callable() -> None:
    val_date = date(2025, 3, 15)
    curve = _sample_curve(val_date)

    # Floating bond: coupons must reflect forward rate + spread
    frn = TermSheet(
        bond_id="FRN-1",
        issue_date=date(2024, 3, 15),
        maturity_date=date(2028, 3, 15),
        settlement_date=val_date,
        par_value=1000.0,
        coupon_type=CouponType.FLOATING,
        coupon_rate=0.05,
        floating_spread=0.015,
        frequency=4,
        day_count=DayCountConvention.ACT_360,
    )
    frn_res = price_bond(frn, curve)
    assert frn_res.ytm_converged is True
    assert frn_res.dirty_price > 1000.0

    # Amortizing bond: total principal repaid across schedule equals par_value
    amort = TermSheet(
        bond_id="AMORT-1",
        issue_date=date(2024, 3, 15),
        maturity_date=date(2027, 3, 15),
        settlement_date=val_date,
        par_value=1000.0,
        coupon_type=CouponType.FIXED,
        coupon_rate=0.06,
        frequency=1,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        amortization_schedule=[
            AmortizationEntry(payment_date=date(2026, 3, 15), principal_repayment=400.0),
        ],
    )
    amort_sched = generate_cash_flow_schedule(amort, curve)
    assert sum(f.principal_amount for f in amort_sched.flows) == pytest.approx(1000.0, abs=1e-12)
    assert amort_sched.flows[-1].notional_start == pytest.approx(600.0, abs=1e-12)

    # Callable high-coupon bond priced to call (Price-to-Worst)
    callable_bond = TermSheet(
        bond_id="CALL-1",
        issue_date=date(2023, 3, 15),
        maturity_date=date(2033, 3, 15),
        settlement_date=val_date,
        par_value=1000.0,
        coupon_type=CouponType.STEP_UP,
        coupon_rate=0.09,
        frequency=2,
        step_up_schedule=[StepUpCoupon(effective_date=date(2026, 3, 15), coupon_rate=0.11)],
        call_schedule=[CallScheduleEntry(call_date=date(2027, 3, 15), call_price=1010.0)],
    )
    call_res = price_bond(callable_bond, curve)
    assert call_res.priced_to_call is True
    assert call_res.effective_maturity_date == date(2027, 3, 15)


def test_price_elasticity_of_demand_consistency() -> None:
    val_date = date(2025, 3, 15)
    ts = TermSheet(
        bond_id="ELAST-1",
        issue_date=date(2023, 3, 15),
        maturity_date=date(2033, 3, 15),
        settlement_date=val_date,
        par_value=1000.0,
        coupon_type=CouponType.FIXED,
        coupon_rate=0.055,
        frequency=2,
        demand_elasticity_coeff=-1.8,
    )
    res = price_bond(ts, _sample_curve(val_date))
    el = res.elasticity
    assert el.point_price_elasticity == -1.8
    assert el.yield_elasticity_of_demand > 0.0  # higher yield => lower price => higher demand
    assert len(el.elasticity_curve) == 11

    # Pure yield shock (+10 bps, 0 spread shock) must closely match point elasticity
    pt_10bp = next(p for p in el.elasticity_curve if p.yield_shock_bps == 10.0 and p.spread_shock_bps == 0.0)
    assert pt_10bp.pct_price_change < 0.0
    assert pt_10bp.pct_demand_change > 0.0
    assert abs(pt_10bp.implied_arc_elasticity - (-1.8)) < 0.05


def test_scalar_vs_vectorized_parity_and_cli_io(tmp_path: Path) -> None:
    curve, sheets = generate_evaluation_portfolio(count=30, seed=7)
    scalar_res = [price_bond(ts, curve) for ts in sheets]
    vec_res = price_batch_vectorized(sheets, curve)

    for s_r, v_r in zip(scalar_res, vec_res):
        assert abs(s_r.dirty_price - v_r.dirty_price) < 1e-10
        assert abs(s_r.clean_price - v_r.clean_price) < 1e-10
        assert abs(s_r.ytm - v_r.ytm) < 1e-10
        assert abs(s_r.modified_duration - v_r.modified_duration) < 1e-10

    # Dynamic JSON round-trip via CLI
    json_in = tmp_path / "batch.json"
    json_out = tmp_path / "out.json"
    payload = {
        "market_curve": curve.model_dump(mode="json"),
        "term_sheets": [s.model_dump(mode="json") for s in sheets[:5]],
    }
    json_in.write_text(json.dumps(payload), encoding="utf-8")
    parsed_curve, parsed_sheets = load_batch_from_path(json_in)
    assert len(parsed_sheets) == 5
    assert parsed_curve.valuation_date == curve.valuation_date

    exit_code = cli_main(["--input", str(json_in), "--output", str(json_out)])
    assert exit_code == 0
    out_data = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(out_data) == 5

    # Dynamic CSV round-trip via CLI
    csv_in = tmp_path / "batch.csv"
    csv_in.write_text(
        "bond_id,issue_date,maturity_date,settlement_date,par_value,coupon_type,coupon_rate,frequency,day_count\n"
        "CSV-001,2024-03-15,2029-03-15,2025-03-15,1000.0,FIXED,0.06,2,ACT/ACT_ISDA\n"
        "CSV-002,2024-01-15,2034-01-15,2025-03-15,1000.0,ZERO,0.0,2,ACT/365F\n",
        encoding="utf-8",
    )
    assert cli_main(["--input", str(csv_in)]) == 0
