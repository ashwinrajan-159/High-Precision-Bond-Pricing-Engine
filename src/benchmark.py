"""Quantitative benchmark harness measuring latency percentiles, throughput, and accuracy."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np

from src.cli import generate_evaluation_portfolio
from src.day_count import year_fraction
from src.pricer import (
    price_batch_vectorized,
    price_bond,
    price_from_ytm,
    price_matrix_kernel,
)
from src.schedule import generate_cash_flow_schedule


@dataclass(frozen=True)
class BenchmarkReport:
    """Structured benchmark measurements across scalar, batch, and kernel paths."""

    sample_size: int
    scalar_p50_us: float
    scalar_p95_us: float
    scalar_p99_us: float
    scalar_throughput_bonds_per_sec: float
    batch_e2e_total_ms: float
    batch_e2e_throughput_bonds_per_sec: float
    kernel_p50_us_per_bond: float
    kernel_total_ms: float
    kernel_throughput_bonds_per_sec: float
    speedup_e2e_vs_scalar: float
    speedup_kernel_vs_scalar: float
    max_clean_dirty_residual: float
    max_roundtrip_error: float
    ytm_convergence_rate: float


def run_benchmark(sample_size: int = 1000, seed: int = 42) -> BenchmarkReport:
    """Execute deterministic scalar, end-to-end vectorized, and NumPy kernel benchmarks."""
    curve, sheets = generate_evaluation_portfolio(count=sample_size, seed=seed)

    # Warm-up pass
    _ = price_bond(sheets[0], curve)
    _ = price_batch_vectorized(sheets[:16], curve)

    # 1. Per-bond scalar latency distribution (p50 / p95 / p99)
    scalar_latencies_ns: list[int] = []
    scalar_results = []
    t_scalar_start = time.perf_counter_ns()
    for ts in sheets:
        t0 = time.perf_counter_ns()
        res = price_bond(ts, curve)
        t1 = time.perf_counter_ns()
        scalar_latencies_ns.append(t1 - t0)
        scalar_results.append(res)
    t_scalar_total_ns = time.perf_counter_ns() - t_scalar_start

    lat_us = np.asarray(scalar_latencies_ns, dtype=np.float64) / 1000.0
    p50_us = float(np.percentile(lat_us, 50))
    p95_us = float(np.percentile(lat_us, 95))
    p99_us = float(np.percentile(lat_us, 99))
    scalar_tps = sample_size / (t_scalar_total_ns * 1e-9)

    # 2. End-to-end vectorized batch execution
    t_e2e_start = time.perf_counter_ns()
    batch_results = price_batch_vectorized(sheets, curve)
    t_e2e_ns = time.perf_counter_ns() - t_e2e_start
    e2e_ms = t_e2e_ns * 1e-6
    e2e_tps = sample_size / (t_e2e_ns * 1e-9)

    # 3. Pure NumPy matrix kernel execution (pre-generated schedules)
    non_call = [ts for ts in sheets if not ts.call_schedule]
    schedules = [generate_cash_flow_schedule(ts, curve) for ts in non_call]
    max_flows = max((len(s.flows) for s in schedules), default=1)
    n_k = len(schedules)

    cf_mat = np.zeros((n_k, max_flows), dtype=np.float64)
    k_mat = np.ones((n_k, max_flows), dtype=np.float64)
    t_mat = np.zeros((n_k, max_flows), dtype=np.float64)
    freqs = np.array([float(ts.frequency) for ts in non_call], dtype=np.float64)
    accrueds = np.array([s.accrued_interest for s in schedules], dtype=np.float64)
    liq_bps = np.array([ts.liquidity_spread_bps for ts in non_call], dtype=np.float64)
    target_ovr = np.full(n_k, np.nan, dtype=np.float64)
    ytm_ovr = np.full(n_k, np.nan, dtype=np.float64)

    for row, (ts, sched) in enumerate(zip(non_call, schedules)):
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
                if fl.payment_date <= curve.valuation_date
                else year_fraction(curve.valuation_date, fl.payment_date, curve.day_count)
            )

    c_tenors = np.asarray(curve.tenors_years, dtype=np.float64)
    c_rates = np.asarray(curve.zero_rates, dtype=np.float64)

    # Measure kernel across 5 runs to get stable timing
    kernel_runs_ns: list[int] = []
    for _ in range(5):
        tk0 = time.perf_counter_ns()
        _ = price_matrix_kernel(
            cf_mat,
            k_mat,
            t_mat,
            freqs,
            accrueds,
            liq_bps,
            c_tenors,
            c_rates,
            target_dirty_override=target_ovr,
            ytm_override=ytm_ovr,
        )
        tk1 = time.perf_counter_ns()
        kernel_runs_ns.append(tk1 - tk0)

    kernel_median_ns = float(np.median(kernel_runs_ns))
    kernel_ms = kernel_median_ns * 1e-6
    kernel_tps = n_k / (kernel_median_ns * 1e-9)
    kernel_us_per_bond = (kernel_median_ns * 1e-3) / max(n_k, 1)

    # 4. Numerical accuracy verification
    max_cd_err = 0.0
    max_rt_err = 0.0
    converged_count = 0

    for ts, res in zip(sheets, batch_results):
        if res.ytm_converged:
            converged_count += 1
        max_cd_err = max(max_cd_err, abs((res.clean_price + res.accrued_interest) - res.dirty_price))
        if res.cash_flow_count > 0 and res.dirty_price > 0.0 and not res.priced_to_call:
            sched = generate_cash_flow_schedule(ts, curve)
            cfs = [f.total_cash_flow for f in sched.flows]
            ks = [f.fractional_periods for f in sched.flows]
            re_p, _, _ = price_from_ytm(cfs, ks, ts.frequency, res.ytm)
            max_rt_err = max(max_rt_err, abs(re_p - res.dirty_price))

    # Also verify scalar vs batch parity
    for s_res, b_res in zip(scalar_results, batch_results):
        assert abs(s_res.dirty_price - b_res.dirty_price) < 1e-10
        assert abs(s_res.ytm - b_res.ytm) < 1e-10

    return BenchmarkReport(
        sample_size=sample_size,
        scalar_p50_us=p50_us,
        scalar_p95_us=p95_us,
        scalar_p99_us=p99_us,
        scalar_throughput_bonds_per_sec=scalar_tps,
        batch_e2e_total_ms=e2e_ms,
        batch_e2e_throughput_bonds_per_sec=e2e_tps,
        kernel_p50_us_per_bond=kernel_us_per_bond,
        kernel_total_ms=kernel_ms,
        kernel_throughput_bonds_per_sec=kernel_tps,
        speedup_e2e_vs_scalar=e2e_tps / max(scalar_tps, 1e-9),
        speedup_kernel_vs_scalar=kernel_tps / max(scalar_tps, 1e-9),
        max_clean_dirty_residual=max_cd_err,
        max_roundtrip_error=max_rt_err,
        ytm_convergence_rate=converged_count / max(len(batch_results), 1),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantitative Bond Pricing Benchmark Harness")
    parser.add_argument("--size", type=int, default=1000, help="Portfolio size (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args(argv)

    report = run_benchmark(sample_size=args.size, seed=args.seed)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print("=" * 66)
        print(f"Yubi Bond Pricing Engine Benchmark (N={report.sample_size} heterogeneous bonds)")
        print("=" * 66)
        print(f"Scalar p50 / p95 / p99 latency : {report.scalar_p50_us:.2f} / {report.scalar_p95_us:.2f} / {report.scalar_p99_us:.2f} us")
        print(f"Scalar throughput              : {report.scalar_throughput_bonds_per_sec:,.1f} bonds/sec")
        print(f"Vectorized E2E total / tput    : {report.batch_e2e_total_ms:.2f} ms | {report.batch_e2e_throughput_bonds_per_sec:,.1f} bonds/sec ({report.speedup_e2e_vs_scalar:.2f}x)")
        print(f"Vectorized Kernel total / tput : {report.kernel_total_ms:.2f} ms | {report.kernel_throughput_bonds_per_sec:,.1f} bonds/sec ({report.speedup_kernel_vs_scalar:.2f}x)")
        print(f"Kernel amortized latency       : {report.kernel_p50_us_per_bond:.2f} us/bond")
        print(f"Max |(clean+accrued)-dirty|    : {report.max_clean_dirty_residual:.3e}")
        print(f"Max |price(ytm(P)) - P|        : {report.max_roundtrip_error:.3e}")
        print(f"YTM convergence rate           : {report.ytm_convergence_rate * 100.0:.2f}%")
        print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
