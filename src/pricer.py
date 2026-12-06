"""Scalar and NumPy-vectorized deterministic bond pricing engine."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.optimize import brentq

from src.day_count import year_fraction
from src.models import (
    CashFlowSchedule,
    ElasticityMetrics,
    ElasticityPoint,
    MarketCurve,
    PricingResult,
    TermSheet,
)
from src.schedule import curve_discount_factor, generate_cash_flow_schedule

_ELASTICITY_SHOCK_GRID: tuple[tuple[float, float], ...] = (
    (-100.0, 0.0),
    (-50.0, 0.0),
    (-25.0, 0.0),
    (-10.0, 0.0),
    (10.0, 0.0),
    (25.0, 0.0),
    (50.0, 0.0),
    (100.0, 0.0),
    (25.0, 25.0),
    (50.0, 50.0),
    (100.0, 100.0),
)

_LIQUIDITY_ATTENUATION_GAMMA = 2.5


def price_from_ytm(
    cash_flows: Sequence[float],
    fractional_periods: Sequence[float],
    frequency: int,
    ytm: float,
) -> tuple[float, float, float]:
    """Compute dirty price and analytical 1st/2nd yield derivatives for a given YTM.

    Returns:
        Tuple of (dirty_price, dP_dy, d2P_dy2).
    """
    if not cash_flows:
        return 0.0, 0.0, 0.0

    freq_f = float(frequency)
    base = 1.0 + ytm / freq_f
    if base <= 1e-12:
        raise ValueError(f"Yield {ytm} violates compounding domain base > 0 (freq={frequency})")

    pv = 0.0
    dp_dy = 0.0
    d2p_dy2 = 0.0
    inv_base = 1.0 / base
    inv_base2 = inv_base * inv_base

    for cf, k in zip(cash_flows, fractional_periods):
        disc = base ** (-k)
        cf_disc = cf * disc
        pv += cf_disc
        dp_dy -= (k / freq_f) * cf_disc * inv_base
        d2p_dy2 += (k * (k + 1.0) / (freq_f * freq_f)) * cf_disc * inv_base2

    return pv, dp_dy, d2p_dy2


def _initial_ytm_guess(
    cash_flows: Sequence[float],
    fractional_periods: Sequence[float],
    frequency: int,
    target_dirty_price: float,
) -> float:
    """Compute stable initial YTM guess valid across distressed and negative-yield regimes."""
    total_cf = sum(cash_flows)
    if total_cf <= 0.0 or target_dirty_price <= 0.0:
        return 0.05
    weighted_k = sum(cf * k for cf, k in zip(cash_flows, fractional_periods)) / total_cf
    weighted_k = max(weighted_k, 1e-6)
    ratio = total_cf / target_dirty_price
    guess = float(frequency) * (ratio ** (1.0 / weighted_k) - 1.0)
    return max(-float(frequency) * 0.95, min(guess, 1e4))


def solve_ytm(
    cash_flows: Sequence[float],
    fractional_periods: Sequence[float],
    frequency: int,
    target_dirty_price: float,
    tol: float = 1e-12,
    max_iter: int = 60,
) -> tuple[float, bool, int, str]:
    """Solve YTM using safeguarded Newton-Raphson with Brent's method fallback.

    Args:
        cash_flows: Sequence of future cash flow amounts.
        fractional_periods: Period exponents k_i from settlement.
        frequency: Annual compounding frequency in {1, 2, 4, 12}.
        target_dirty_price: Target dirty PV to match.
        tol: Target price residual tolerance (default 1e-12).
        max_iter: Maximum Newton-Raphson iterations before Brent fallback.

    Returns:
        (ytm, converged, iterations, solver_method).
    """
    if not cash_flows or target_dirty_price <= 0.0 or sum(cash_flows) <= 0.0:
        return 0.0, False, 0, "no_positive_flows"

    freq_f = float(frequency)
    scale = max(1.0, target_dirty_price)
    abs_tol = min(1e-11, max(1e-13, 2e-14 * scale)) if tol >= 1e-12 else max(1e-14, tol * scale)

    def objective(y: float) -> float:
        p, _, _ = price_from_ytm(cash_flows, fractional_periods, frequency, y)
        return p - target_dirty_price

    # Establish strict root bracket [y_lo, y_hi] with f(y_lo) > 0 > f(y_hi)
    y_lo = -0.5 * freq_f
    for _ in range(80):
        try:
            if objective(y_lo) >= 0.0:
                break
        except ValueError:
            pass
        y_lo = -freq_f + 0.5 * (y_lo + freq_f)
        if y_lo <= -freq_f + 1e-12:
            y_lo = -freq_f + 1e-12
            break

    y_hi = 0.5
    for _ in range(100):
        try:
            if objective(y_hi) <= 0.0:
                break
        except OverflowError:
            break
        y_hi *= 2.0
        if y_hi > 1e15:
            break

    f_lo = objective(y_lo)
    f_hi = objective(y_hi)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo < 0.0 or f_hi > 0.0:
        return 0.0, False, 0, "unbracketed"

    if abs(f_lo) <= abs_tol:
        return y_lo, True, 0, "newton_analytical"
    if abs(f_hi) <= abs_tol:
        return y_hi, True, 0, "newton_analytical"

    y = _initial_ytm_guess(cash_flows, fractional_periods, frequency, target_dirty_price)
    if not (y_lo < y < y_hi):
        y = 0.5 * (y_lo + y_hi)

    for it in range(1, max_iter + 1):
        p, dp, _ = price_from_ytm(cash_flows, fractional_periods, frequency, y)
        err = p - target_dirty_price
        if abs(err) <= abs_tol:
            return y, True, it, "newton_analytical"

        if err > 0.0:
            y_lo = max(y_lo, y)
        else:
            y_hi = min(y_hi, y)

        if abs(dp) <= 1e-30:
            break

        y_next = y - err / dp
        if not math.isfinite(y_next) or y_next <= y_lo or y_next >= y_hi:
            # Safeguarded switch to Brent's method inside tightened bracket
            root, r_info = brentq(
                objective,
                y_lo,
                y_hi,
                xtol=1e-14,
                rtol=1e-14,
                maxiter=200,
                full_output=True,
            )
            return float(root), bool(r_info.converged), it + int(r_info.iterations), "brent_fallback"

        if abs(y_next - y) < 1e-14 and abs(err) > abs_tol:
            break
        y = y_next

    root, r_info = brentq(
        objective,
        y_lo,
        y_hi,
        xtol=1e-14,
        rtol=1e-14,
        maxiter=200,
        full_output=True,
    )
    return float(root), bool(r_info.converged), max_iter + int(r_info.iterations), "brent_fallback"


def compute_risk_sensitivities(
    cash_flows: Sequence[float],
    fractional_periods: Sequence[float],
    frequency: int,
    ytm: float,
) -> tuple[float, float, float, float]:
    """Compute Macaulay Duration, Modified Duration, Convexity, and DV01."""
    if not cash_flows:
        return 0.0, 0.0, 0.0, 0.0

    pv, dp_dy, d2p_dy2 = price_from_ytm(cash_flows, fractional_periods, frequency, ytm)
    if pv <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    mod_dur = -dp_dy / pv
    mac_dur = mod_dur * (1.0 + ytm / float(frequency))
    convexity = d2p_dy2 / pv
    dv01 = -dp_dy * 1e-4
    return mac_dur, mod_dur, convexity, dv01


def compute_elasticity_metrics(
    cash_flows: Sequence[float],
    fractional_periods: Sequence[float],
    frequency: int,
    base_dirty_price: float,
    ytm: float,
    modified_duration: float,
    demand_elasticity_coeff: float,
) -> ElasticityMetrics:
    """Model price elasticity of demand across yield shifts and liquidity/spread shocks."""
    if not cash_flows or base_dirty_price <= 0.0:
        return ElasticityMetrics(
            point_price_elasticity=demand_elasticity_coeff,
            yield_elasticity_of_price=0.0,
            yield_elasticity_of_demand=0.0,
            liquidity_shock_sensitivity_per_bp=0.0,
            clearing_price_impact_10pct_bps=0.0,
            elasticity_curve=[],
        )

    freq_f = float(frequency)
    eps_d = demand_elasticity_coeff
    curve_points: list[ElasticityPoint] = []

    for y_bps, s_bps in _ELASTICITY_SHOCK_GRID:
        total_shock = (y_bps + s_bps) * 1e-4
        y_shocked = ytm + total_shock
        if 1.0 + y_shocked / freq_f <= 1e-8:
            # Clamp inside real compounding domain
            y_shocked = -freq_f + 1e-6
            total_shock = y_shocked - ytm

        shocked_price, _, _ = price_from_ytm(cash_flows, fractional_periods, frequency, y_shocked)
        pct_p = (shocked_price - base_dirty_price) / base_dirty_price

        price_ratio = max(shocked_price / base_dirty_price, 1e-12)
        liq_factor = math.exp(-_LIQUIDITY_ATTENUATION_GAMMA * (s_bps * 1e-4))
        pct_q = (price_ratio**eps_d) * liq_factor - 1.0

        arc_e = pct_q / pct_p if abs(pct_p) > 1e-12 else eps_d
        semi_e = pct_p / total_shock if abs(total_shock) > 1e-12 else -modified_duration

        curve_points.append(
            ElasticityPoint(
                yield_shock_bps=y_bps,
                spread_shock_bps=s_bps,
                shocked_price=shocked_price,
                pct_price_change=pct_p,
                pct_demand_change=pct_q,
                implied_arc_elasticity=arc_e,
                yield_semi_elasticity=semi_e,
            )
        )

    # 1 bp liquidity spread sensitivity: (%Delta Q_d per 1bp spread shock)
    liq_1bp_price, _, _ = price_from_ytm(
        cash_flows,
        fractional_periods,
        frequency,
        max(-freq_f + 1e-6, ytm + 1e-4),
    )
    liq_1bp_ratio = max(liq_1bp_price / base_dirty_price, 1e-12)
    liq_sens_per_bp = (liq_1bp_ratio**eps_d) * math.exp(-_LIQUIDITY_ATTENUATION_GAMMA * 1e-4) - 1.0

    # Yield shift (bps) required to clear a +10% demand/supply imbalance
    if abs(eps_d) > 1e-12 and abs(modified_duration) > 1e-12:
        req_pct_price = (1.10 ** (1.0 / eps_d)) - 1.0
        clearing_bps = (-req_pct_price / modified_duration) * 1e4
    else:
        clearing_bps = 0.0

    return ElasticityMetrics(
        point_price_elasticity=eps_d,
        yield_elasticity_of_price=-modified_duration * ytm,
        yield_elasticity_of_demand=-eps_d * modified_duration,
        liquidity_shock_sensitivity_per_bp=liq_sens_per_bp,
        clearing_price_impact_10pct_bps=clearing_bps,
        elasticity_curve=curve_points,
    )


def _curve_pv_for_schedule(
    schedule: CashFlowSchedule,
    market_curve: MarketCurve,
    liquidity_spread_bps: float,
) -> float:
    """Discount a cash-flow schedule against the market zero curve."""
    pv = 0.0
    for flow in schedule.flows:
        t_curve = (
            0.0
            if flow.payment_date <= market_curve.valuation_date
            else year_fraction(
                market_curve.valuation_date, flow.payment_date, market_curve.day_count
            )
        )
        df = curve_discount_factor(market_curve, t_curve, spread_bps=liquidity_spread_bps)
        pv += flow.total_cash_flow * df
    return pv


def _price_single_schedule(
    term_sheet: TermSheet,
    market_curve: MarketCurve,
    schedule: CashFlowSchedule,
    priced_to_call: bool,
) -> PricingResult:
    """Value a single resolved CashFlowSchedule."""
    if not schedule.flows:
        empty_elasticity = compute_elasticity_metrics(
            [], [], term_sheet.frequency, 0.0, 0.0, 0.0, term_sheet.demand_elasticity_coeff
        )
        return PricingResult(
            bond_id=term_sheet.bond_id,
            settlement_date=schedule.settlement_date,
            effective_maturity_date=schedule.effective_maturity_date,
            dirty_price=0.0,
            clean_price=0.0,
            accrued_interest=0.0,
            ytm=0.0,
            ytm_converged=True,
            ytm_iterations=0,
            ytm_solver_method="settled_at_maturity",
            macaulay_duration=0.0,
            modified_duration=0.0,
            convexity=0.0,
            dv01=0.0,
            priced_to_call=priced_to_call,
            cash_flow_count=0,
            elasticity=empty_elasticity,
        )

    cfs = [f.total_cash_flow for f in schedule.flows]
    ks = [f.fractional_periods for f in schedule.flows]
    accrued = schedule.accrued_interest

    if term_sheet.ytm_override is not None:
        ytm = term_sheet.ytm_override
        dirty_price, _, _ = price_from_ytm(cfs, ks, term_sheet.frequency, ytm)
        converged = True
        iters = 0
        method = "ytm_override"
    elif term_sheet.market_dirty_price is not None:
        dirty_price = term_sheet.market_dirty_price
        ytm, converged, iters, method = solve_ytm(cfs, ks, term_sheet.frequency, dirty_price)
    elif term_sheet.market_clean_price is not None:
        dirty_price = term_sheet.market_clean_price + accrued
        ytm, converged, iters, method = solve_ytm(cfs, ks, term_sheet.frequency, dirty_price)
    else:
        dirty_price = _curve_pv_for_schedule(
            schedule, market_curve, term_sheet.liquidity_spread_bps
        )
        ytm, converged, iters, method = solve_ytm(cfs, ks, term_sheet.frequency, dirty_price)

    clean_price = dirty_price - accrued
    mac_dur, mod_dur, convexity, dv01 = compute_risk_sensitivities(
        cfs, ks, term_sheet.frequency, ytm
    )
    elasticity = compute_elasticity_metrics(
        cfs,
        ks,
        term_sheet.frequency,
        dirty_price,
        ytm,
        mod_dur,
        term_sheet.demand_elasticity_coeff,
    )

    return PricingResult(
        bond_id=term_sheet.bond_id,
        settlement_date=schedule.settlement_date,
        effective_maturity_date=schedule.effective_maturity_date,
        dirty_price=dirty_price,
        clean_price=clean_price,
        accrued_interest=accrued,
        ytm=ytm,
        ytm_converged=converged,
        ytm_iterations=iters,
        ytm_solver_method=method,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        priced_to_call=priced_to_call,
        cash_flow_count=len(cfs),
        elasticity=elasticity,
    )


def price_bond(term_sheet: TermSheet, market_curve: MarketCurve) -> PricingResult:
    """Price a single bond, enforcing Price-to-Worst / Yield-to-Worst for callables."""
    mat_schedule = generate_cash_flow_schedule(term_sheet, market_curve)
    mat_result = _price_single_schedule(term_sheet, market_curve, mat_schedule, priced_to_call=False)

    if not term_sheet.call_schedule or not mat_schedule.flows:
        return mat_result

    settlement = mat_schedule.settlement_date
    candidates: list[PricingResult] = [mat_result]

    for call_entry in term_sheet.call_schedule:
        if settlement < call_entry.call_date < term_sheet.maturity_date:
            call_sched = generate_cash_flow_schedule(
                term_sheet,
                market_curve,
                call_cutoff_date=call_entry.call_date,
                call_price=call_entry.call_price,
            )
            call_res = _price_single_schedule(
                term_sheet, market_curve, call_sched, priced_to_call=True
            )
            candidates.append(call_res)

    if term_sheet.market_clean_price is not None or term_sheet.market_dirty_price is not None:
        # Yield-to-Worst: lowest yield among maturity and call horizons
        return min(candidates, key=lambda r: r.ytm)
    # Price-to-Worst: lowest PV (issuer calls when bond value exceeds call price)
    return min(candidates, key=lambda r: r.dirty_price)


def price_matrix_kernel(
    cf_matrix: np.ndarray,
    k_matrix: np.ndarray,
    t_curve_matrix: np.ndarray,
    frequencies: np.ndarray,
    accrued_arr: np.ndarray,
    liq_spread_bps: np.ndarray,
    curve_tenors: np.ndarray,
    curve_rates: np.ndarray,
    target_dirty_override: np.ndarray | None = None,
    ytm_override: np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int = 16,
) -> dict[str, np.ndarray]:
    """Pure NumPy vectorized pricing, batched YTM solver, and risk-Greek kernel.

    Operates on padded (N, M) matrices where inactive cash-flow slots have cf == 0.0.
    """
    n_bonds, _ = cf_matrix.shape
    mask = cf_matrix > 0.0
    freq_col = frequencies[:, None].astype(np.float64)

    # 1. Curve discounting (or target/ytm override)
    interp_rates = np.interp(t_curve_matrix, curve_tenors, curve_rates)
    adj_rates = interp_rates + liq_spread_bps[:, None] * 1e-4
    df_matrix = np.where(mask & (t_curve_matrix > 0.0), np.exp(-adj_rates * t_curve_matrix), 1.0)
    curve_dirty = np.sum(cf_matrix * df_matrix * mask, axis=1)

    has_flows = np.any(mask, axis=1)
    dirty_prices = curve_dirty.copy()

    if target_dirty_override is not None:
        use_target = ~np.isnan(target_dirty_override)
        dirty_prices = np.where(use_target, target_dirty_override, dirty_prices)

    if ytm_override is not None:
        use_ytm = ~np.isnan(ytm_override)
        if np.any(use_ytm):
            base_ovr = np.where(use_ytm[:, None], 1.0 + ytm_override[:, None] / freq_col, 1.0)
            disc_ovr = np.where(mask, base_ovr ** (-k_matrix), 0.0)
            dirty_ovr = np.sum(cf_matrix * disc_ovr, axis=1)
            dirty_prices = np.where(use_ytm, dirty_ovr, dirty_prices)

    # 2. Vectorized initial YTM guess
    total_cf = np.sum(cf_matrix, axis=1)
    weighted_k = np.divide(
        np.sum(cf_matrix * k_matrix, axis=1),
        np.maximum(total_cf, 1e-12),
    )
    weighted_k = np.maximum(weighted_k, 1e-6)
    safe_dirty = np.maximum(dirty_prices, 1e-12)
    ratio = np.maximum(total_cf / safe_dirty, 1e-12)
    y = frequencies * (np.power(ratio, 1.0 / weighted_k) - 1.0)
    y = np.clip(y, -frequencies * 0.95, 1e4)

    if ytm_override is not None:
        y = np.where(~np.isnan(ytm_override), ytm_override, y)

    converged = ~has_flows | (dirty_prices <= 0.0) | (total_cf <= 0.0)
    if ytm_override is not None:
        converged = converged | (~np.isnan(ytm_override))

    iters = np.zeros(n_bonds, dtype=np.int32)
    used_brent = np.zeros(n_bonds, dtype=bool)
    scale = np.maximum(1.0, dirty_prices)
    abs_tol = np.minimum(1e-11, np.maximum(1e-13, 2e-14 * scale)) if tol >= 1e-12 else np.maximum(1e-14, tol * scale)

    # 3. Batched Newton-Raphson iterations
    for it in range(1, max_iter + 1):
        active = ~converged
        if not np.any(active):
            break

        base = 1.0 + y[:, None] / freq_col
        valid_base = np.all((base > 1e-12) | (~mask), axis=1)
        safe_base = np.where(base > 1e-12, base, 1.0)

        disc = np.where(mask, np.power(safe_base, -k_matrix), 0.0)
        pv = np.sum(cf_matrix * disc, axis=1)
        err = pv - dirty_prices

        newly_conv = active & valid_base & (np.abs(err) <= abs_tol)
        converged = converged | newly_conv
        iters = np.where(newly_conv, it, iters)

        still_active = ~converged
        if not np.any(still_active):
            break

        dp = -np.sum((k_matrix / freq_col) * cf_matrix * disc, axis=1) / np.maximum(
            safe_base[:, 0], 1e-12
        )
        step_ok = still_active & valid_base & (np.abs(dp) > 1e-30)
        y_next = np.where(step_ok, y - err / np.where(step_ok, dp, 1.0), y)
        in_domain = y_next > (-frequencies + 1e-10)
        y = np.where(step_ok & in_domain, y_next, y)

    # 4. Scalar Brent fallback for any row that did not converge cleanly
    if not np.all(converged):
        for idx in np.flatnonzero(~converged):
            row_mask = mask[idx]
            row_cfs = cf_matrix[idx, row_mask].tolist()
            row_ks = k_matrix[idx, row_mask].tolist()
            sol_y, sol_ok, sol_it, _ = solve_ytm(
                row_cfs,
                row_ks,
                int(frequencies[idx]),
                float(dirty_prices[idx]),
                tol=tol,
            )
            y[idx] = sol_y
            converged[idx] = sol_ok
            iters[idx] = sol_it
            used_brent[idx] = True

    # 5. Vectorized Analytical Risk Greeks at converged YTM
    base_final = np.maximum(1.0 + y[:, None] / freq_col, 1e-12)
    disc_final = np.where(mask, np.power(base_final, -k_matrix), 0.0)
    cf_disc = cf_matrix * disc_final
    pv_final = np.sum(cf_disc, axis=1)
    dp_final = -np.sum((k_matrix / freq_col) * cf_disc, axis=1) / base_final[:, 0]
    d2p_final = np.sum(
        (k_matrix * (k_matrix + 1.0) / (freq_col * freq_col)) * cf_disc, axis=1
    ) / (base_final[:, 0] ** 2)

    valid_pv = has_flows & (pv_final > 0.0)
    safe_pv = np.where(valid_pv, pv_final, 1.0)
    mod_dur = np.where(valid_pv, -dp_final / safe_pv, 0.0)
    mac_dur = np.where(valid_pv, mod_dur * base_final[:, 0], 0.0)
    convexity = np.where(valid_pv, d2p_final / safe_pv, 0.0)
    dv01 = np.where(valid_pv, -dp_final * 1e-4, 0.0)
    clean_prices = np.where(has_flows, dirty_prices - accrued_arr, 0.0)

    return {
        "dirty_price": np.where(has_flows, dirty_prices, 0.0),
        "clean_price": clean_prices,
        "accrued_interest": np.where(has_flows, accrued_arr, 0.0),
        "ytm": np.where(has_flows, y, 0.0),
        "converged": converged,
        "iterations": iters,
        "used_brent": used_brent,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01,
    }


def _compute_elasticity_batch(
    cf_matrix: np.ndarray,
    k_matrix: np.ndarray,
    frequencies: np.ndarray,
    dirty_prices: np.ndarray,
    ytms: np.ndarray,
    mod_durs: np.ndarray,
    eps_coeffs: np.ndarray,
) -> list[ElasticityMetrics]:
    """Vectorized computation of Price Elasticity of Demand curves across N bonds."""
    n_bonds = cf_matrix.shape[0]
    mask = cf_matrix > 0.0
    has_flows = np.any(mask, axis=1) & (dirty_prices > 0.0)

    # Grid points shape (G,) where G = 11 + 1 (last column is 1bp liquidity point)
    grid_y = np.array([pt[0] for pt in _ELASTICITY_SHOCK_GRID] + [0.0], dtype=np.float64)
    grid_s = np.array([pt[1] for pt in _ELASTICITY_SHOCK_GRID] + [1.0], dtype=np.float64)
    total_shocks = (grid_y + grid_s) * 1e-4  # (G,)

    # Broadcast (N, G)
    y_shocked = ytms[:, None] + total_shocks[None, :]
    min_y = -frequencies[:, None] + 1e-6
    clamped_y = np.maximum(y_shocked, min_y)
    eff_shocks = clamped_y - ytms[:, None]

    base_g = np.maximum(1.0 + clamped_y / frequencies[:, None], 1e-12)  # (N, G)
    # Reprice all (N, G) grid points in one NumPy tensor contraction: (N, G, M)
    disc_g = np.where(mask[:, None, :], np.power(base_g[:, :, None], -k_matrix[:, None, :]), 0.0)
    shocked_prices = np.sum(cf_matrix[:, None, :] * disc_g, axis=2)  # (N, G)

    safe_p0 = np.where(has_flows, dirty_prices, 1.0)[:, None]
    pct_p = np.where(has_flows[:, None], (shocked_prices - safe_p0) / safe_p0, 0.0)
    p_ratio = np.maximum(shocked_prices / safe_p0, 1e-12)
    liq_factor = np.exp(-_LIQUIDITY_ATTENUATION_GAMMA * (grid_s[None, :] * 1e-4))
    pct_q = np.where(has_flows[:, None], (p_ratio ** eps_coeffs[:, None]) * liq_factor - 1.0, 0.0)

    arc_e = np.where(np.abs(pct_p) > 1e-12, pct_q / np.where(np.abs(pct_p) > 1e-12, pct_p, 1.0), eps_coeffs[:, None])
    semi_e = np.where(
        np.abs(eff_shocks) > 1e-12,
        pct_p / np.where(np.abs(eff_shocks) > 1e-12, eff_shocks, 1.0),
        -mod_durs[:, None],
    )

    n_grid = len(_ELASTICITY_SHOCK_GRID)
    results: list[ElasticityMetrics] = []
    for row in range(n_bonds):
        eps_d = float(eps_coeffs[row])
        if not has_flows[row]:
            results.append(
                ElasticityMetrics(
                    point_price_elasticity=eps_d,
                    yield_elasticity_of_price=0.0,
                    yield_elasticity_of_demand=0.0,
                    liquidity_shock_sensitivity_per_bp=0.0,
                    clearing_price_impact_10pct_bps=0.0,
                    elasticity_curve=[],
                )
            )
            continue

        pts = [
            ElasticityPoint.model_construct(
                yield_shock_bps=float(grid_y[g]),
                spread_shock_bps=float(grid_s[g]),
                shocked_price=float(shocked_prices[row, g]),
                pct_price_change=float(pct_p[row, g]),
                pct_demand_change=float(pct_q[row, g]),
                implied_arc_elasticity=float(arc_e[row, g]),
                yield_semi_elasticity=float(semi_e[row, g]),
            )
            for g in range(n_grid)
        ]
        md = float(mod_durs[row])
        if abs(eps_d) > 1e-12 and abs(md) > 1e-12:
            clearing_bps = (-((1.10 ** (1.0 / eps_d)) - 1.0) / md) * 1e4
        else:
            clearing_bps = 0.0

        results.append(
            ElasticityMetrics.model_construct(
                point_price_elasticity=eps_d,
                yield_elasticity_of_price=-md * float(ytms[row]),
                yield_elasticity_of_demand=-eps_d * md,
                liquidity_shock_sensitivity_per_bp=float(pct_q[row, n_grid]),
                clearing_price_impact_10pct_bps=clearing_bps,
                elasticity_curve=pts,
            )
        )
    return results


def price_batch_vectorized(
    term_sheets: Sequence[TermSheet],
    market_curve: MarketCurve,
) -> list[PricingResult]:
    """Price a batch of bonds using the vectorized NumPy kernel + scalar callable handler."""
    if not term_sheets:
        return []

    results: list[PricingResult | None] = [None] * len(term_sheets)
    non_callable_indices: list[int] = []
    non_callable_schedules: list[CashFlowSchedule] = []

    for idx, ts in enumerate(term_sheets):
        if ts.call_schedule:
            results[idx] = price_bond(ts, market_curve)
        else:
            sched = generate_cash_flow_schedule(ts, market_curve)
            non_callable_indices.append(idx)
            non_callable_schedules.append(sched)

    if not non_callable_schedules:
        return [r for r in results if r is not None]

    n_vec = len(non_callable_schedules)
    max_flows = max((len(s.flows) for s in non_callable_schedules), default=1)
    max_flows = max(max_flows, 1)

    cf_mat = np.zeros((n_vec, max_flows), dtype=np.float64)
    k_mat = np.ones((n_vec, max_flows), dtype=np.float64)
    t_mat = np.zeros((n_vec, max_flows), dtype=np.float64)
    freqs = np.zeros(n_vec, dtype=np.float64)
    accrueds = np.zeros(n_vec, dtype=np.float64)
    liq_bps = np.zeros(n_vec, dtype=np.float64)
    target_ovr = np.full(n_vec, np.nan, dtype=np.float64)
    ytm_ovr = np.full(n_vec, np.nan, dtype=np.float64)

    for row, (orig_idx, sched) in enumerate(zip(non_callable_indices, non_callable_schedules)):
        ts = term_sheets[orig_idx]
        freqs[row] = float(ts.frequency)
        accrueds[row] = sched.accrued_interest
        liq_bps[row] = ts.liquidity_spread_bps
        if ts.market_dirty_price is not None:
            target_ovr[row] = ts.market_dirty_price
        elif ts.market_clean_price is not None:
            target_ovr[row] = ts.market_clean_price + sched.accrued_interest
        if ts.ytm_override is not None:
            ytm_ovr[row] = ts.ytm_override

        for col, fl in enumerate(sched.flows):
            cf_mat[row, col] = fl.total_cash_flow
            k_mat[row, col] = fl.fractional_periods
            t_mat[row, col] = (
                0.0
                if fl.payment_date <= market_curve.valuation_date
                else year_fraction(
                    market_curve.valuation_date, fl.payment_date, market_curve.day_count
                )
            )

    kernel_out = price_matrix_kernel(
        cf_matrix=cf_mat,
        k_matrix=k_mat,
        t_curve_matrix=t_mat,
        frequencies=freqs,
        accrued_arr=accrueds,
        liq_spread_bps=liq_bps,
        curve_tenors=np.asarray(market_curve.tenors_years, dtype=np.float64),
        curve_rates=np.asarray(market_curve.zero_rates, dtype=np.float64),
        target_dirty_override=target_ovr,
        ytm_override=ytm_ovr,
    )

    eps_coeffs = np.array([term_sheets[idx].demand_elasticity_coeff for idx in non_callable_indices], dtype=np.float64)
    elasticities = _compute_elasticity_batch(
        cf_mat,
        k_mat,
        freqs,
        kernel_out["dirty_price"],
        kernel_out["ytm"],
        kernel_out["modified_duration"],
        eps_coeffs,
    )

    for row, (orig_idx, sched) in enumerate(zip(non_callable_indices, non_callable_schedules)):
        ts = term_sheets[orig_idx]
        dirty = float(kernel_out["dirty_price"][row])
        ytm = float(kernel_out["ytm"][row])
        mod_dur = float(kernel_out["modified_duration"][row])
        has_cf = len(sched.flows) > 0
        method = (
            "settled_at_maturity"
            if not has_cf
            else (
                "ytm_override"
                if ts.ytm_override is not None
                else ("brent_fallback" if bool(kernel_out["used_brent"][row]) else "newton_analytical")
            )
        )
        results[orig_idx] = PricingResult.model_construct(
            bond_id=ts.bond_id,
            settlement_date=sched.settlement_date,
            effective_maturity_date=sched.effective_maturity_date,
            dirty_price=dirty,
            clean_price=float(kernel_out["clean_price"][row]),
            accrued_interest=float(kernel_out["accrued_interest"][row]),
            ytm=ytm,
            ytm_converged=bool(kernel_out["converged"][row]),
            ytm_iterations=int(kernel_out["iterations"][row]),
            ytm_solver_method=method,
            macaulay_duration=float(kernel_out["macaulay_duration"][row]),
            modified_duration=mod_dur,
            convexity=float(kernel_out["convexity"][row]),
            dv01=float(kernel_out["dv01"][row]),
            priced_to_call=False,
            cash_flow_count=len(sched.flows),
            elasticity=elasticities[row],
        )

    return [r for r in results if r is not None]
