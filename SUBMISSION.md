**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Ashwin Rajan R  
**Institution & Roll Identifier:** VIT Bhopal | 23BSA10102  
**GitHub Repository Link:** https://github.com/ashwinrajan-159/High-Precision-Bond-Pricing-Engine  
**Target Commit Hash:** [See frozen `HEAD` commit SHA on `main`]

### 1. Problem Definition
Fixed-income desks require deterministic, low-latency valuation that handles complex term sheets—day-count conventions, stub periods, business-day rolls, and amortizing/callable/floating/step-up structures—while strictly enforcing mathematical parity across negative yields, distressed prices, and maturity-day settlement, alongside modeling Price Elasticity of Demand ($\varepsilon_d = \%\Delta Q_d / \%\Delta P$) under yield and liquidity shocks.

### 2. Solution Approach with Use Case
From a quant or risk analyst's perspective, execution flows through four deterministic stages:
1. **Ingest:** Parse arbitrary JSON/CSV portfolios (`--input <path>`) or run the built-in adversarial generator (`make run`).
2. **Schedule Generation:** Resolve accrual periods, business-day roll adjustments, odd stubs, step-up coupons, forward-implied floating rates, and amortization/call horizons.
3. **Pricing & YTM Solving:** Discount cash flows on the zero curve (or solve from market price / YTM override) via analytical Newton-Raphson with safeguarded Brent fallback.
4. **Risk & Elasticity:** Output Macaulay/Modified Duration, Convexity, DV01, and an 11-point yield/liquidity shock elasticity curve.

**Key Trade-Off:** We enforce strict Pydantic v2 validation at input boundaries (`TermSheet`, `MarketCurve`) while using `model_construct` internally for schedule and output assembly, avoiding ~300 ms of redundant per-flow validation per 1,000 bonds.

### 3. User Interface Design
The CLI (`python -m src.cli`) accepts `--input` (`.json`/`.csv`), `--output`, `--count`, `--seed`, and `--json`. Default tabular output reports Dirty/Clean/Accrued, YTM, Modified Duration, DV01, $\varepsilon_{Q,y}$, solver method, and live invariant residuals.

### 4. System Architecture & Technical Approach
- **Schemas (`src/models.py`):** Immutable Pydantic v2 models enforcing date ordering, frequency bounds, and amortization limits.
- **Day-Count Engine (`src/day_count.py`):** Exact `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA` (calendar-year leap-day splitting), `30/360_US` (SIA February EOM rule), and `30E/360`.
- **Schedule Generator (`src/schedule.py`):** Anchor-preserving backward/forward date stepping supporting `SHORT_FIRST`/`LONG_FIRST`/`SHORT_LAST`/`LONG_LAST` stubs, `FOLLOWING`/`MODIFIED_FOLLOWING`/`PRECEDING` rolls, curve-implied forward rates $F(t_1,t_2)=(DF(t_1)/DF(t_2)-1)/\Delta t$, and Price/Yield-to-Worst callable truncation.
- **Hybrid & Vectorized Pricer (`src/pricer.py`):** Evaluates $P(y)=\sum_i CF_i(1+y/f)^{-k_i}$ with analytical derivatives. Scalar `solve_ytm` brackets $(-f, 10^{15})$, runs safeguarded Newton-Raphson, and falls back to `scipy.optimize.brentq`. Batch pricing packs cash flows into padded `(N, M)` NumPy arrays (`price_matrix_kernel`) for vectorized discounting, batched Newton iteration, and tensorized `(N, 12)` elasticity shocks.
- **Elasticity Model:** Iso-elastic demand $Q_d(P,\Delta s)=Q_0(P/P_0)^{\varepsilon_d}e^{-\gamma\Delta s}$ yields arc elasticity, $\varepsilon_{Q,y}=-\varepsilon_d D_{\text{mod}}$, liquidity shock sensitivity, and 10%-imbalance clearing price impact.

### 5. Invariants, Concurrency & Edge Conditions
The engine is pure, stateless, and deterministic. Our Hypothesis + unit suite (`tests/`) verifies:
- **Clean/Dirty Identity:** $|(\text{clean} + \text{accrued}) - \text{dirty}| < 10^{-12}$ across all conventions.
- **Price-Yield Round-Trip:** $|P(\text{ytm}(P)) - P| < 10^{-10}$ across yields from $-2\%$ to $+40\%$ and distressed prices (`0.01`).
- **Par Bond Identity:** $|\text{clean} - \text{par}| < 10^{-10}$ when coupon equals YTM on coupon dates.
- **Monotonicity & Convexity:** $\partial P/\partial y < 0$ and 2nd-order Taylor error $< 10^{-6}$.
- **Edge Cases:** Feb 28/29 leap transitions, Saturday coupon rolls, maturity-day settlement without NaN or division-by-zero.

### 6. Empirical Benchmarks & Performance Metrics
Measured locally (`Python 3.11.9`, `numpy==2.4.6`, `scipy==1.17.1`, `N=1000` seeded heterogeneous portfolio, `seed=42`):
- **Scalar Latency (`price_bond`):** p50 `196.00 us` | p95 `1321.95 us` | p99 `1695.32 us` (`2,910.1 bonds/sec`).
- **Vectorized Kernel (`price_matrix_kernel`):** `41.52 ms` total (`41.56 us/bond`, **`24,061.3 bonds/sec`**, **`8.27x` speedup**).
- **Numerical Accuracy:** `100.00%` YTM convergence; max clean/dirty residual `2.274e-13`; max round-trip error `1.114e-11`.
- **Verification:** `18/18` `pytest` + Hypothesis tests pass in `2.03 s`. Multi-stage `Dockerfile` and `requirements.lock` are authored for offline execution.

### 7. Trade-Off Analysis & Scalability Limits
Dense `(N, M)` padded NumPy arrays maximize SIMD cache locality for typical tenors ($M \le 120$) but waste memory when mixing 30-year monthly ($M=360$) and short bonds. At $10\times$ scale ($N=100{,}000$), Python-side `generate_cash_flow_schedule` becomes the bottleneck (~330 ms/1,000 bonds vs 41 ms kernel). Remediation: bucket portfolios by frequency/tenor, vectorize schedule date arithmetic in NumPy/Cython, and shard batches across worker processes.

### 8. AI Assistance Audit Log (Mandatory)
**Tools Used:** Antigravity AI coding assistant (Gemini model) for architecture design, implementation, and test synthesis.  
**Flawed Logic Caught & Fixed:** Initial `solve_ytm` used `abs_tol = tol * max(1.0, target)` (`1e-9` at `1000` par), violating the `< 1e-10` round-trip invariant (`8.96e-10`). Capping `abs_tol <= 1e-12` then fell below IEEE-754 float64 rounding noise (`1.42e-12`) on 20-year zero-coupon bonds, stalling Newton-Raphson into 40-iteration `brentq` fallbacks. Setting `abs_tol = min(1e-11, max(1e-13, 2e-14 * scale))` restored 1-step Newton convergence (`1.114e-11` error, `3.1x` kernel speedup).
