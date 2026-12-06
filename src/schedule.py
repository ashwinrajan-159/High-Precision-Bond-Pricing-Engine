"""Dynamic fixed-income cash-flow schedule generator."""

from __future__ import annotations

import calendar
import math
from datetime import date, timedelta
from typing import Optional

from src.day_count import year_fraction
from src.models import (
    BusinessDayConvention,
    CashFlowItem,
    CashFlowSchedule,
    CouponType,
    MarketCurve,
    StubConvention,
    TermSheet,
)


def is_business_day(d: date, holidays: set[date]) -> bool:
    """Return True if d is a weekday (Mon-Fri) and not in the holiday calendar."""
    return d.weekday() < 5 and d not in holidays


def adjust_business_day(
    d: date,
    convention: BusinessDayConvention,
    holidays: set[date],
) -> date:
    """Adjust a calendar date according to the given business day convention."""
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    if is_business_day(d, holidays):
        return d

    if convention == BusinessDayConvention.FOLLOWING:
        curr = d
        while not is_business_day(curr, holidays):
            curr += timedelta(days=1)
        return curr

    if convention == BusinessDayConvention.PRECEDING:
        curr = d
        while not is_business_day(curr, holidays):
            curr -= timedelta(days=1)
        return curr

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        curr = d
        while not is_business_day(curr, holidays):
            curr += timedelta(days=1)
        if curr.month != d.month:
            curr = d
            while not is_business_day(curr, holidays):
                curr -= timedelta(days=1)
        return curr

    raise ValueError(f"Unsupported business day convention: {convention}")


def add_months(d: date, months: int, anchor_day: Optional[int] = None) -> date:
    """Shift a date by an integer number of months while preserving anchor day."""
    target_day = anchor_day if anchor_day is not None else d.day
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(target_day, max_day))


def curve_zero_rate(curve: MarketCurve, t: float) -> float:
    """Piecewise-linear interpolation of continuously compounded zero rate at tenor t."""
    tenors = curve.tenors_years
    rates = curve.zero_rates
    if t <= tenors[0]:
        return rates[0]
    if t >= tenors[-1]:
        return rates[-1]
    # Binary search / linear scan (curve typically has <= 30 pillars)
    lo = 0
    hi = len(tenors) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tenors[mid] <= t:
            lo = mid
        else:
            hi = mid
    t0, t1 = tenors[lo], tenors[hi]
    r0, r1 = rates[lo], rates[hi]
    weight = (t - t0) / (t1 - t0)
    return r0 + weight * (r1 - r0)


def curve_discount_factor(curve: MarketCurve, t: float, spread_bps: float = 0.0) -> float:
    """Compute discount factor DF(t) = exp(-(r(t) + spread) * t)."""
    if t <= 0.0:
        return 1.0
    r = curve_zero_rate(curve, t) + spread_bps * 1e-4
    return math.exp(-r * t)


def forward_rate_from_curve(
    curve: MarketCurve,
    start_date: date,
    end_date: date,
) -> float:
    """Compute simple forward rate F(t1, t2) implied by the market zero curve."""
    t1 = (
        0.0
        if start_date <= curve.valuation_date
        else year_fraction(curve.valuation_date, start_date, curve.day_count)
    )
    t2 = (
        0.0
        if end_date <= curve.valuation_date
        else year_fraction(curve.valuation_date, end_date, curve.day_count)
    )
    dt = t2 - t1
    if dt <= 1e-10:
        return curve_zero_rate(curve, t1)
    df1 = curve_discount_factor(curve, t1)
    df2 = curve_discount_factor(curve, t2)
    return (df1 / df2 - 1.0) / dt


def _generate_unadjusted_periods(
    term_sheet: TermSheet,
    horizon_end: date,
) -> list[tuple[date, date, bool]]:
    """Build unadjusted (start, end, is_stub) periods from issue_date to horizon_end."""
    issue = term_sheet.issue_date
    if horizon_end <= issue:
        return []

    if term_sheet.coupon_type == CouponType.ZERO:
        return [(issue, horizon_end, False)]

    months_step = 12 // term_sheet.frequency

    # Explicit stub dates take precedence when supplied (only if before horizon_end)
    first_cpn = (
        term_sheet.first_coupon_date
        if term_sheet.first_coupon_date is not None and term_sheet.first_coupon_date < horizon_end
        else None
    )
    penult_cpn = (
        term_sheet.penultimate_coupon_date
        if term_sheet.penultimate_coupon_date is not None
        and term_sheet.penultimate_coupon_date < horizon_end
        else None
    )

    if first_cpn is not None or penult_cpn is not None:
        reg_start = first_cpn if first_cpn is not None else issue
        reg_end = penult_cpn if penult_cpn is not None else horizon_end
        dates: list[date] = [reg_end]
        anchor = reg_end.day
        step = 1
        while True:
            prev_d = add_months(reg_end, -step * months_step, anchor_day=anchor)
            if prev_d <= reg_start:
                break
            dates.append(prev_d)
            step += 1
        dates.reverse()

        full_dates: list[date] = [issue]
        if first_cpn is not None and first_cpn > issue:
            full_dates.append(first_cpn)
        for d in dates:
            if d > full_dates[-1] and d < horizon_end:
                full_dates.append(d)
        if horizon_end > full_dates[-1]:
            full_dates.append(horizon_end)

        periods: list[tuple[date, date, bool]] = []
        for idx in range(len(full_dates) - 1):
            s_d, e_d = full_dates[idx], full_dates[idx + 1]
            expected_e = add_months(s_d, months_step, anchor_day=s_d.day)
            expected_s = add_months(e_d, -months_step, anchor_day=e_d.day)
            is_stub = (e_d != expected_e) and (s_d != expected_s)
            periods.append((s_d, e_d, is_stub))
        return periods

    stub_conv = term_sheet.stub_convention

    if stub_conv in (StubConvention.SHORT_LAST, StubConvention.LONG_LAST):
        anchor = issue.day
        forward_dates: list[date] = [issue]
        step = 1
        while True:
            nxt = add_months(issue, step * months_step, anchor_day=anchor)
            if nxt >= horizon_end:
                break
            forward_dates.append(nxt)
            step += 1
        if stub_conv == StubConvention.LONG_LAST and len(forward_dates) >= 2:
            # Check if horizon_end is non-exact
            exact_next = add_months(issue, step * months_step, anchor_day=anchor)
            if exact_next != horizon_end:
                forward_dates.pop()
        forward_dates.append(horizon_end)
        periods = []
        for idx in range(len(forward_dates) - 1):
            s_d, e_d = forward_dates[idx], forward_dates[idx + 1]
            is_stub = (
                idx == len(forward_dates) - 2
                and add_months(s_d, months_step, anchor_day=anchor) != e_d
            )
            periods.append((s_d, e_d, is_stub))
        return periods

    # Default: backward from horizon_end (SHORT_FIRST, LONG_FIRST, NONE)
    anchor = horizon_end.day
    backward_dates: list[date] = [horizon_end]
    step = 1
    while True:
        prev_d = add_months(horizon_end, -step * months_step, anchor_day=anchor)
        if prev_d <= issue:
            exact_hit = prev_d == issue
            break
        backward_dates.append(prev_d)
        step += 1
    backward_dates.reverse()

    if stub_conv == StubConvention.LONG_FIRST and not exact_hit and len(backward_dates) >= 2:
        backward_dates.pop(0)

    full_dates = [issue, *backward_dates]
    periods = []
    for idx in range(len(full_dates) - 1):
        s_d, e_d = full_dates[idx], full_dates[idx + 1]
        is_stub = idx == 0 and add_months(e_d, -months_step, anchor_day=anchor) != s_d
        periods.append((s_d, e_d, is_stub))
    return periods


def _lookup_step_up_rate(term_sheet: TermSheet, accrual_start: date) -> float:
    """Resolve coupon rate active at accrual_start for STEP_UP bonds."""
    active_rate = term_sheet.coupon_rate
    for entry in sorted(term_sheet.step_up_schedule, key=lambda x: x.effective_date):
        if entry.effective_date <= accrual_start:
            active_rate = entry.coupon_rate
        else:
            break
    return active_rate


def generate_cash_flow_schedule(
    term_sheet: TermSheet,
    market_curve: MarketCurve,
    call_cutoff_date: Optional[date] = None,
    call_price: Optional[float] = None,
) -> CashFlowSchedule:
    """Generate deterministic cash flows, accrued interest, and period timing.

    Args:
        term_sheet: Bond contractual parameters.
        market_curve: Market curve used for valuation date and floating forwards.
        call_cutoff_date: Optional exercise date for callable evaluation.
        call_price: Optional redemption price if exercised at call_cutoff_date.

    Returns:
        Populated CashFlowSchedule from settlement_date to effective maturity.
    """
    settlement = term_sheet.settlement_date or market_curve.valuation_date
    effective_maturity = (
        call_cutoff_date if call_cutoff_date is not None else term_sheet.maturity_date
    )

    if settlement >= effective_maturity:
        return CashFlowSchedule(
            bond_id=term_sheet.bond_id,
            settlement_date=settlement,
            effective_maturity_date=effective_maturity,
            accrued_interest=0.0,
            accrued_factor=0.0,
            current_coupon_rate=0.0,
            current_notional=0.0,
            flows=[],
        )

    holidays = set(term_sheet.holidays)
    # Build full schedule up to maturity first, then truncate at call_cutoff_date if needed
    raw_periods = _generate_unadjusted_periods(term_sheet, term_sheet.maturity_date)

    # Truncate for callable horizon cleanly
    if call_cutoff_date is not None and call_cutoff_date < term_sheet.maturity_date:
        truncated: list[tuple[date, date, bool]] = []
        for s_d, e_d, is_stub in raw_periods:
            if s_d >= call_cutoff_date:
                break
            if e_d > call_cutoff_date:
                truncated.append((s_d, call_cutoff_date, True))
                break
            truncated.append((s_d, e_d, is_stub))
            if e_d == call_cutoff_date:
                break
        raw_periods = truncated

    # Map amortization entries onto payment dates
    amort_map: dict[date, float] = {}
    for entry in term_sheet.amortization_schedule:
        if entry.payment_date <= effective_maturity:
            adj_d = adjust_business_day(
                entry.payment_date, term_sheet.business_day_convention, holidays
            )
            amort_map[adj_d] = amort_map.get(adj_d, 0.0) + entry.principal_repayment

    remaining_notional = term_sheet.par_value
    all_period_records: list[dict] = []

    for idx, (u_start, u_end, is_stub) in enumerate(raw_periods):
        pay_date = adjust_business_day(u_end, term_sheet.business_day_convention, holidays)
        alpha = year_fraction(u_start, u_end, term_sheet.day_count)

        if term_sheet.coupon_type == CouponType.ZERO:
            cpn_rate = 0.0
            cpn_amt = 0.0
        else:
            if term_sheet.coupon_type == CouponType.FIXED:
                cpn_rate = term_sheet.coupon_rate
            elif term_sheet.coupon_type == CouponType.STEP_UP:
                cpn_rate = _lookup_step_up_rate(term_sheet, u_start)
            elif term_sheet.coupon_type == CouponType.FLOATING:
                if u_start <= settlement < u_end and term_sheet.coupon_rate > 0.0:
                    cpn_rate = term_sheet.coupon_rate
                else:
                    fwd = forward_rate_from_curve(market_curve, u_start, u_end)
                    cpn_rate = max(0.0, fwd + term_sheet.floating_spread)
            else:
                cpn_rate = term_sheet.coupon_rate

            if is_stub:
                cpn_amt = remaining_notional * cpn_rate * alpha
            else:
                cpn_amt = remaining_notional * (cpn_rate / float(term_sheet.frequency))

        is_final = idx == len(raw_periods) - 1
        if is_final:
            if call_cutoff_date is not None and call_price is not None:
                # Scale call price proportionally if partially amortized
                principal_amt = call_price * (remaining_notional / term_sheet.par_value)
            else:
                principal_amt = remaining_notional
        else:
            scheduled_amort = amort_map.get(pay_date, 0.0)
            principal_amt = min(scheduled_amort, remaining_notional)

        all_period_records.append(
            {
                "u_start": u_start,
                "u_end": u_end,
                "pay_date": pay_date,
                "alpha": alpha,
                "notional_start": remaining_notional,
                "cpn_rate": cpn_rate,
                "cpn_amt": cpn_amt,
                "principal_amt": principal_amt,
                "is_stub": is_stub,
            }
        )
        remaining_notional = max(0.0, remaining_notional - principal_amt)

    # Filter future flows strictly after settlement_date
    future_records = [r for r in all_period_records if r["pay_date"] > settlement]
    if not future_records:
        return CashFlowSchedule(
            bond_id=term_sheet.bond_id,
            settlement_date=settlement,
            effective_maturity_date=effective_maturity,
            accrued_interest=0.0,
            accrued_factor=0.0,
            current_coupon_rate=0.0,
            current_notional=0.0,
            flows=[],
        )

    first_rec = future_records[0]
    curr_start: date = first_rec["u_start"]
    curr_end: date = first_rec["u_end"]
    curr_notional: float = first_rec["notional_start"]
    curr_rate: float = first_rec["cpn_rate"]

    if term_sheet.coupon_type == CouponType.ZERO or settlement <= curr_start:
        accrued_factor = 0.0
        accrued_interest = 0.0
        w = 0.0
    else:
        accrual_cap = min(settlement, curr_end)
        accrued_factor = year_fraction(curr_start, accrual_cap, term_sheet.day_count)
        period_alpha = first_rec["alpha"]
        accrued_interest = curr_notional * curr_rate * accrued_factor
        w = accrued_factor / period_alpha if period_alpha > 0.0 else 0.0
        w = min(max(w, 0.0), 1.0)

    freq_f = float(term_sheet.frequency)
    flows: list[CashFlowItem] = []
    cumulative_periods = 0.0

    for idx, rec in enumerate(future_records):
        if term_sheet.coupon_type == CouponType.ZERO:
            t_pay = year_fraction(settlement, rec["pay_date"], term_sheet.day_count)
            k_i = max(1e-8, freq_f * t_pay)
        elif idx == 0:
            if rec["is_stub"]:
                rem_alpha = year_fraction(
                    max(settlement, rec["u_start"]), rec["u_end"], term_sheet.day_count
                )
                k_i = freq_f * rem_alpha
            else:
                k_i = 1.0 - w
            if k_i <= 1e-8:
                t_rem = year_fraction(settlement, rec["pay_date"], term_sheet.day_count)
                k_i = max(1e-6, freq_f * t_rem)
            cumulative_periods = k_i
        else:
            step_periods = freq_f * rec["alpha"] if rec["is_stub"] else 1.0
            cumulative_periods += max(1e-6, step_periods)
            k_i = cumulative_periods

        t_years = k_i / freq_f
        total_cf = rec["cpn_amt"] + rec["principal_amt"]
        flows.append(
            CashFlowItem.model_construct(
                period_index=idx + 1,
                accrual_start=rec["u_start"],
                accrual_end=rec["u_end"],
                payment_date=rec["pay_date"],
                accrual_factor=rec["alpha"],
                time_to_payment_years=t_years,
                fractional_periods=k_i,
                notional_start=rec["notional_start"],
                coupon_rate=rec["cpn_rate"],
                coupon_amount=rec["cpn_amt"],
                principal_amount=rec["principal_amt"],
                total_cash_flow=total_cf,
                is_stub=rec["is_stub"],
            )
        )

    return CashFlowSchedule.model_construct(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement,
        effective_maturity_date=effective_maturity,
        accrued_interest=accrued_interest,
        accrued_factor=accrued_factor,
        current_coupon_rate=curr_rate,
        current_notional=curr_notional,
        flows=flows,
    )
