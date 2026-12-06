# Yubi High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing, risk-sensitivity, and demand-elasticity engine engineered for **Problem 1: High-Precision Bond Pricing Engine** (Yubi Engineering Campus Challenge).

---

## One-Command Execution

Run the full containerized suite (18 invariant/unit tests, 50-bond adversarial CLI evaluation, and 1,000-bond benchmark with zero runtime network calls):

```bash
docker build -t yubi-bond-pricer . && docker run --rm --network none yubi-bond-pricer
```

Or via `Makefile` targets:

```bash
make docker-run   # Multi-stage Docker build + offline container execution
make run          # Run CLI on built-in sample + adversarial dataset
make test         # Run full pytest + Hypothesis property-based invariant suite
make bench        # Run quantitative latency/throughput/accuracy benchmark (N=1000)
```

Custom batch pricing from JSON or CSV:

```bash
python -m src.cli --input path/to/portfolio.json --output results.json
python -m src.cli --input path/to/portfolio.csv
```

---

## Architecture Overview

```text
+--------------------+     +-----------------------+     +----------------------------+
|  CLI / Batch I/O   | --> |   Pydantic v2 Models  | --> |  Day-Count & Schedule Gen  |
| JSON/CSV/Generator |     | TermSheet, MarketCurve|     | ACT/360, 365F, ISDA, 30/360|
+--------------------+     +-----------------------+     | Stubs, Rolls, Amort, Call  |
                                                         +-------------+--------------+
                                                                       |
                                                                       v
+--------------------+     +-----------------------+     +----------------------------+
|  PricingResult &   | <-- |  Elasticity & Greeks  | <-- | Scalar & Vectorized Pricer |
| Invariant Verifier |     | Mac/ModDur, Conv, DV01|     | Hybrid Newton + Brent YTM  |
+--------------------+     | Price Elasticity Curve|     | NumPy (N,M) Matrix Kernel  |
                           +-----------------------+     +----------------------------+
```

### Key Capabilities
- **Zero Hardcoding:** Dynamically parses arbitrary JSON/CSV `TermSheet` and `MarketCurve` batches, or synthesizes deterministic adversarial portfolios when invoked with default settings.
- **Day-Count Precision (`src/day_count.py`):** Exact implementations of `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA` (calendar-year leap splitting), `30/360_US` (SIA Feb EOM rule), and `30E/360`.
- **Cash-Flow Scheduling (`src/schedule.py`):** Supports `FIXED`, `ZERO`, `FLOATING` (curve-implied forward rate + spread), and `STEP_UP` bonds; short/long first and last stubs; `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, and `UNADJUSTED` business-day conventions; amortization schedules; and embedded issuer call schedules (Price-to-Worst / Yield-to-Worst).
- **Hybrid Root-Finding & Vectorization (`src/pricer.py`):** Safeguarded analytical Newton-Raphson with automatic `scipy.optimize.brentq` fallback guaranteeing YTM convergence across negative yields (`-2%`+), distressed near-zero prices, and maturity-day edge cases without NaN propagation, paired with a padded `(N, M)` NumPy matrix kernel (`price_matrix_kernel`).
- **Price Elasticity of Demand:** Computes point price elasticity ($\varepsilon_d = \frac{\%\Delta Q_d}{\%\Delta P}$), yield elasticity of price/demand, liquidity spread sensitivity, clearing price impact, and an 11-point shocked elasticity curve.

---

## Repository Layout

```text
yubi-challenge-/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── day_count.py
│   ├── schedule.py
│   ├── pricer.py
│   ├── cli.py
│   └── benchmark.py
└── tests/
    ├── test_day_count.py
    ├── test_invariants.py
    └── test_benchmarks.py
```
