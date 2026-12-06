"""CLI entrypoint supporting dynamic JSON/CSV batches and adversarial portfolio generation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.models import (
    AmortizationEntry,
    BusinessDayConvention,
    CallScheduleEntry,
    CouponType,
    DayCountConvention,
    MarketCurve,
    PricingResult,
    StepUpCoupon,
    StubConvention,
    TermSheet,
)
from src.pricer import price_batch_vectorized, price_from_ytm
from src.schedule import generate_cash_flow_schedule


def default_market_curve(valuation_date: date | None = None) -> MarketCurve:
    """Build a standard upward-sloping benchmark zero curve."""
    val_date = valuation_date or date(2025, 3, 15)
    return MarketCurve(
        valuation_date=val_date,
        tenors_years=[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0],
        zero_rates=[0.042, 0.0435, 0.045, 0.0465, 0.048, 0.050, 0.052, 0.054, 0.0565, 0.058],
        day_count=DayCountConvention.ACT_365F,
    )


def generate_evaluation_portfolio(
    count: int = 50,
    seed: int = 42,
    valuation_date: date | None = None,
) -> tuple[MarketCurve, list[TermSheet]]:
    """Generate a deterministic, diverse sample + adversarial bond portfolio."""
    rng = random.Random(seed)
    val_date = valuation_date or date(2025, 3, 15)
    curve = default_market_curve(val_date)

    # Curated adversarial & structural showcase cases first
    showcase: list[TermSheet] = [
        TermSheet(
            bond_id="ADV-PAR-COUPON-DATE",
            issue_date=date(2023, 3, 15),
            maturity_date=date(2028, 3, 15),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.06,
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_ISDA,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            ytm_override=0.06,
        ),
        TermSheet(
            bond_id="ADV-LEAP-STUB-SHORT-FIRST",
            issue_date=date(2024, 1, 10),
            maturity_date=date(2027, 2, 28),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.0525,
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_ISDA,
            stub_convention=StubConvention.SHORT_FIRST,
            first_coupon_date=date(2024, 2, 29),
        ),
        TermSheet(
            bond_id="ADV-NEGATIVE-YIELD-BUND",
            issue_date=date(2022, 6, 15),
            maturity_date=date(2030, 6, 15),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.015,
            frequency=1,
            day_count=DayCountConvention.THIRTY_360_EU,
            ytm_override=-0.0125,
        ),
        TermSheet(
            bond_id="ADV-DISTRESSED-NEAR-ZERO",
            issue_date=date(2021, 5, 1),
            maturity_date=date(2029, 5, 1),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.04,
            frequency=2,
            day_count=DayCountConvention.THIRTY_360_US,
            market_dirty_price=12.50,
        ),
        TermSheet(
            bond_id="ADV-FLOATING-SPREAD",
            issue_date=date(2024, 9, 15),
            maturity_date=date(2029, 9, 15),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.FLOATING,
            coupon_rate=0.055,
            floating_spread=0.0175,
            frequency=4,
            day_count=DayCountConvention.ACT_360,
        ),
        TermSheet(
            bond_id="ADV-STEP-UP-CALLABLE",
            issue_date=date(2023, 6, 1),
            maturity_date=date(2031, 6, 1),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.STEP_UP,
            coupon_rate=0.045,
            frequency=2,
            day_count=DayCountConvention.ACT_365F,
            step_up_schedule=[
                StepUpCoupon(effective_date=date(2026, 6, 1), coupon_rate=0.065),
                StepUpCoupon(effective_date=date(2028, 6, 1), coupon_rate=0.085),
            ],
            call_schedule=[
                CallScheduleEntry(call_date=date(2027, 6, 1), call_price=1010.0),
                CallScheduleEntry(call_date=date(2029, 6, 1), call_price=1000.0),
            ],
        ),
        TermSheet(
            bond_id="ADV-AMORTIZING-SINKER",
            issue_date=date(2024, 3, 15),
            maturity_date=date(2028, 3, 15),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.072,
            frequency=2,
            day_count=DayCountConvention.ACT_365F,
            amortization_schedule=[
                AmortizationEntry(payment_date=date(2026, 3, 15), principal_repayment=250.0),
                AmortizationEntry(payment_date=date(2027, 3, 15), principal_repayment=250.0),
            ],
        ),
        TermSheet(
            bond_id="ADV-ZERO-COUPON-20Y",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2044, 1, 15),
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.ZERO,
            coupon_rate=0.0,
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_ISDA,
        ),
        TermSheet(
            bond_id="ADV-MATURITY-DAY-EDGE",
            issue_date=date(2020, 3, 15),
            maturity_date=val_date,
            settlement_date=val_date,
            par_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.05,
            frequency=2,
            day_count=DayCountConvention.ACT_365F,
        ),
    ]

    conventions = list(DayCountConvention)
    bday_convs = list(BusinessDayConvention)
    stub_convs = [StubConvention.SHORT_FIRST, StubConvention.LONG_FIRST, StubConvention.SHORT_LAST]
    freqs = [1, 2, 4, 12]
    cpn_types = [CouponType.FIXED, CouponType.ZERO, CouponType.FLOATING, CouponType.STEP_UP]

    bonds: list[TermSheet] = list(showcase[:count])
    for idx in range(len(bonds), count):
        issue = val_date - timedelta(days=rng.randint(30, 1460))
        tenor_days = rng.randint(180, 3650)
        maturity = val_date + timedelta(days=tenor_days)
        c_type = rng.choice(cpn_types)
        freq = rng.choice(freqs)
        dc = rng.choice(conventions)
        bdc = rng.choice(bday_convs)
        stub = rng.choice(stub_convs)
        cpn = 0.0 if c_type == CouponType.ZERO else round(rng.uniform(0.01, 0.12), 4)
        spread = round(rng.uniform(0.0025, 0.03), 4) if c_type == CouponType.FLOATING else 0.0
        step_sched = (
            [StepUpCoupon(effective_date=val_date + timedelta(days=365), coupon_rate=cpn + 0.015)]
            if c_type == CouponType.STEP_UP and tenor_days > 500
            else []
        )
        liq_bps = round(rng.uniform(0.0, 75.0), 2)
        eps_d = round(rng.uniform(-3.0, -0.5), 2)

        bonds.append(
            TermSheet(
                bond_id=f"SYN-{idx:04d}",
                issue_date=issue,
                maturity_date=maturity,
                settlement_date=val_date,
                par_value=1000.0,
                coupon_type=c_type,
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
                business_day_convention=bdc,
                stub_convention=stub,
                floating_spread=spread,
                step_up_schedule=step_sched,
                demand_elasticity_coeff=eps_d,
                liquidity_spread_bps=liq_bps,
            )
        )

    return curve, bonds


def load_batch_from_path(input_path: Path) -> tuple[MarketCurve, list[TermSheet]]:
    """Dynamically parse MarketCurve and TermSheets from JSON or CSV input."""
    suffix = input_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            curve_raw = payload.get("market_curve")
            curve = (
                MarketCurve.model_validate(curve_raw)
                if curve_raw is not None
                else default_market_curve()
            )
            sheets_raw = payload.get("term_sheets", [])
            sheets = [TermSheet.model_validate(item) for item in sheets_raw]
            return curve, sheets
        if isinstance(payload, list):
            return default_market_curve(), [TermSheet.model_validate(item) for item in payload]
        raise ValueError("JSON input must be an object with term_sheets or a list of term sheets")

    if suffix == ".csv":
        sheets = []
        with input_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                clean_row: dict[str, Any] = {
                    k: (None if v == "" else v) for k, v in row.items() if k is not None
                }
                for json_field in ("step_up_schedule", "amortization_schedule", "call_schedule", "holidays"):
                    if clean_row.get(json_field) is not None and isinstance(clean_row[json_field], str):
                        clean_row[json_field] = json.loads(clean_row[json_field])
                sheets.append(TermSheet.model_validate(clean_row))
        return default_market_curve(), sheets

    raise ValueError(f"Unsupported input format '{suffix}'. Expected .json or .csv")


def verify_batch_invariants(
    term_sheets: list[TermSheet],
    market_curve: MarketCurve,
    results: list[PricingResult],
) -> dict[str, float]:
    """Compute post-pricing empirical invariant residuals across the batch."""
    max_clean_dirty_err = 0.0
    max_roundtrip_err = 0.0

    for ts, res in zip(term_sheets, results):
        clean_dirty_err = abs((res.clean_price + res.accrued_interest) - res.dirty_price)
        max_clean_dirty_err = max(max_clean_dirty_err, clean_dirty_err)

        if res.cash_flow_count > 0 and res.dirty_price > 0.0 and not res.priced_to_call:
            sched = generate_cash_flow_schedule(ts, market_curve)
            cfs = [f.total_cash_flow for f in sched.flows]
            ks = [f.fractional_periods for f in sched.flows]
            re_p, _, _ = price_from_ytm(cfs, ks, ts.frequency, res.ytm)
            max_roundtrip_err = max(max_roundtrip_err, abs(re_p - res.dirty_price))

    return {
        "max_clean_dirty_residual": max_clean_dirty_err,
        "max_price_yield_roundtrip_error": max_roundtrip_err,
    }


def _print_summary(results: list[PricingResult], invariants: dict[str, float], elapsed_ms: float) -> None:
    """Render concise deterministic CLI summary table."""
    print(f"Priced {len(results)} bonds in {elapsed_ms:.2f} ms")
    print(
        f"Invariants -> max |(clean+accrued)-dirty|: {invariants['max_clean_dirty_residual']:.3e} | "
        f"max |P(ytm(P))-P|: {invariants['max_price_yield_roundtrip_error']:.3e}"
    )
    header = (
        f"{'Bond ID':<26} {'Dirty':>10} {'Clean':>10} {'Accrued':>9} "
        f"{'YTM(%)':>9} {'ModDur':>8} {'DV01':>8} {'Eps_Q,y':>9} {'Method':<18}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in results[:15]:
        print(
            f"{r.bond_id:<26} {r.dirty_price:>10.4f} {r.clean_price:>10.4f} "
            f"{r.accrued_interest:>9.4f} {r.ytm * 100.0:>9.4f} "
            f"{r.modified_duration:>8.4f} {r.dv01:>8.4f} "
            f"{r.elasticity.yield_elasticity_of_demand:>9.4f} {r.ytm_solver_method:<18}"
        )
    if len(results) > 15:
        print(f"... ({len(results) - 15} additional bonds omitted from table)")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="High-Precision Deterministic Bond Pricing Engine CLI"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input JSON or CSV batch file. If omitted, runs sample + adversarial suite.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full JSON PricingResult array.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=50,
        help="Number of bonds to generate when running without --input (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="PRNG seed for deterministic adversarial evaluation generator.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON output to stdout.",
    )

    args = parser.parse_args(argv)

    if args.input is not None:
        curve, sheets = load_batch_from_path(args.input)
    else:
        curve, sheets = generate_evaluation_portfolio(count=args.count, seed=args.seed)

    t0 = time.perf_counter()
    results = price_batch_vectorized(sheets, curve)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    invariants = verify_batch_invariants(sheets, curve, results)

    if args.output is not None:
        payload = [r.model_dump(mode="json") for r in results]
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
    else:
        _print_summary(results, invariants, elapsed_ms)

    all_converged = all(r.ytm_converged for r in results)
    if not all_converged:
        failed = [r.bond_id for r in results if not r.ytm_converged]
        print(f"ERROR: YTM failed to converge for: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
