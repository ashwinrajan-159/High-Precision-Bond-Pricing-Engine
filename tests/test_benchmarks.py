"""Automated verification tests for the quantitative benchmark harness."""

from __future__ import annotations

from src.benchmark import run_benchmark


def test_benchmark_harness_accuracy_and_speedup() -> None:
    report = run_benchmark(sample_size=250, seed=123)
    assert report.sample_size == 250
    assert report.ytm_convergence_rate == 1.0
    assert report.max_clean_dirty_residual < 1e-12
    assert report.max_roundtrip_error < 1e-10
    assert report.scalar_p50_us > 0.0
    assert report.scalar_p95_us >= report.scalar_p50_us
    assert report.scalar_p99_us >= report.scalar_p95_us
    assert report.kernel_throughput_bonds_per_sec > report.scalar_throughput_bonds_per_sec
