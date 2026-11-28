# Joint P/Q Correlated Double Heston — v0.10

Volume C.14 adds NumPy implementations of the Möbius and Laguerre recurrences, differentiated variance factors, a flexible matrix-free Woodbury solve, and scalar calibration adjoints. The trust-region optimizer can use an analytical Hessian-vector product in the selected chart coordinates. [C.14 numerical methods and usage](docs/correlated/c14_stable_recurrences.md).

Volume C.13 adds recurrence-based variance multiplication and sensitivities, structured two-factor variance resolvents, matrix-free Woodbury propagation, a guarded Gaussian recurrence and analytical Hessian-vector calibration. [C.13 formulas, APIs and reproduction commands](docs/correlated/c13_canonical_variance_resolvents.md).

Volume C.12 adds structured real-space propagation, Gaussian jump integration with analytical derivatives, and posterior-directed filtering. The direct solver accepts either a common variance cutoff or a pair, such as `Engine(params, n=(3, 7))`. Existing scalar configurations preserve their pricing conventions. [Algebra, solver controls and observation strategies](docs/correlated/c12_algebraic_laguerre_and_observations.md).

The v0.9 optimizations run automatically. They group Kronecker terms, eliminate inactive derivative blocks, cache the finite density projection and share option-surface propagation across strikes. The v0.10 contour, integrated jump and directed observation methods are opt-in. [Numerical methods](docs/NUMERICAL_METHODS.md) · [Implementation coverage](docs/IMPLEMENTATION_STATUS.md).

To check the matrix-free propagation and simulated calibration changes from the source directory:

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests/test_matrix_free_woodbury.py tests/test_matrix_free_propagation.py tests/test_c13_option_hvp.py tests/test_c13_simulated_market.py
```

To fit all 19 structural coordinates using simulated returns and option quotes with hidden variance states:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.calibration.synthetic_market --panel latent --backend taylor
```

Reproduction commands for individual performance experiments are in the [C.12](docs/correlated/c12_algebraic_laguerre_and_observations.md) and [C.13](docs/correlated/c13_canonical_variance_resolvents.md) numerical notes.

## Fifteen-minute binary Asian with a perpetual hedge

`BinaryAsian(strike=100, cash=1)` pays one dollar if the arithmetic mean of the final 60 one-second spot closes exceeds 100. The fixings are at seconds 841 through 900 after entry. A tie pays zero. The simulation uses a 365-day year.

Run `python -m examples.binary_asian_perp` to price the claim under Q and size a static linear-perpetual hedge under the physical measure. The example holds one long binary, fits the hedge on simulated gains including funding, and reports expiry P&L dispersion on a second set of paths.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.contracts.binary_asian_hedge` for pricing times, Monte Carlo standard errors, a finer Euler grid and held-out hedge results.

## New v0.8 interfaces

```python
from joint_heston import *

p = benchmark()
v = (0.028, 0.018)
pr = PricingEngine(
    Engine(p, 8), log_modes=24, log_scale=8, quad_nodes=96, jump_nodes=32
)
rule = BasisFundingRule(0.025, (0.001, 0.03, -0.02, 0.01), 0.2)
# Deliberately relaxed repair budget for illustration, not acceptance.
c = FeedbackPerpetual(rule, counts=(3, 3), repair_tolerance=0.1, tolerance=1e-10)
solution = pr.feedback_solution(c)
print(certify_funding(solution))
print(pr.structural_second(c, 100, v, [0, 1] + [0] * 17))
print(
    refine_funding(
        p,
        rule,
        [v],
        [dict(n=n, counts=(3, 3), repair_tolerance=0.1) for n in (6, 8, 10)],
    ).status
)
```

- `certify_funding` checks invariant-box contraction, not just two terminal anchors. `funding_rule_second` accepts directions in the four intercepts and slope; `structural_second` differentiates the finite solved mark in canonical natural coordinates.
- `solve_lifted_american` or `american_method="lifted"` adds the exact intrinsic payoff and solves only for the premium. It has explicit dimension, iteration and exchange limits. `positive_american(..., exit_payoff=True)` gives a tighter discrete missing-mass bracket. Neither supplies a continuum certificate.
- `CellFilterJet` and `FixedGridJet` differentiate the actual supported normalized finite likelihoods. `JointCalibration(..., filter_method="cell_laguerre")` supports moving quantile cells; `filter_method="guarded_grid"` or `"positive_grid"` requires supplied fixed `variance_nodes` for analytic curvature. Check repair and probability-loss diagnostics before using a likelihood. Derivatives are local within a stable active set.
- `MarginalCellLaguerreFilter` (`filter_method="marginal_cells"`) adds CIR-marginal constraints to the positive cell reconstruction. It is opt-in, not a substitute for a converged Laguerre filter. IPF derivatives are not available.
- `structural_second` now includes discrete barriers without exercise, discrete/continuous lookback and discrete variance contracts. It preserves the selected finite valuation.
- `optimize_cross_margin` evaluates actual nonlinear shared-wallet ledgers on integer lot lattices; budgeted search is explicitly not a global optimum certificate.

Run `python -m benchmarks.diagnostics.certificates_and_rejections` to reproduce the finite certificate and rejection cases. Prior v0.7 examples and documentation below remain applicable.

## Install and run

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.diagnostics.certificates_and_rejections
python -m benchmarks.diagnostics.finite_system_checks
python -m benchmarks.contracts.asian_vs_monte_carlo
python -m benchmarks.spectral.kernel_contractions
```

## Migration and compatibility

All prior public APIs remain. Ordinary vanilla, anchored-perpetual and historical direct-return calibration conventions are retained. Two intentional changes to numerical defaults:

- Arithmetic and continuous Asians use the homogeneous method unless `accumulator_nodes` is explicitly supplied. Set `asian_method="accumulator"` to reproduce the legacy pricing path. Analytical Asian sensitivities are available only for the homogeneous method.
- Continuous realized-variance options use exact Gaussian-square hat integration. Use `variance_jump_method="quadrature"` for the old mark-quadrature method; new analytical derivatives require `"analytic"`.

If your existing calibration uses affected path quotes, keep v0.6 for exact reproduction of its objective (the new joint quote objective uses the new defaults). No automatic refit or alteration of your market data is performed.

## Example: new pricing and funding interfaces

```python
from joint_heston import *

P = benchmark()
v = (0.028, 0.018)
pr = PricingEngine(
    Engine(P, 8), log_modes=24, log_scale=8, quad_nodes=96, jump_nodes=32
)
price = pr.price(
    ArithmeticAsian(100, (0.02, 0.04, 0.06, 0.08, 0.1), "put"),
    100,
    v,
    asian_method="homogeneous",
)
# Supply actual funding convention in per-payment units, not annualized.
rule = BasisFundingRule(
    0.025, (0.001, 0.03, -0.02, 0.01), 0.2, notional_at="start", settlement="linear"
)
# Strict repair budget is .02 by default. This RESEARCH example deliberately
# relaxes it; the finite example fails the stricter budget.
contract = FeedbackPerpetual(rule, counts=(3, 3), repair_tolerance=0.1, tolerance=1e-7)
solution = pr.feedback_solution(contract)
print(solution.status, solution.gain_residual, solution.anchor_change)
print(pr.price(contract, 100, v), pr.price(contract, 100, v, quantity="funding"))
```

`BasisFundingRule` sets `f = clip(intercept(v)+slope*(F/S-1),floor,cap)` per payment. The finite cell solver determines basis from the conditional Q gains equation, not an independent stochastic basis factor. The public `funding` quote quantity is annualized; periodic scenario settlement uses the payment rate. Finite terminal anchors and empirical stationary anchor-independence checks are available through `solve_funding_rule`. These checks do not prove continuum uniqueness.

Additional APIs: `solve_implicit_obstacle`, `positive_american`, `CellLaguerreFilter`, `refine_filter`, `MarginTier`, `TierSchedule`, `NettingGroup`, `VenueMarginPolicy`, `FXSweep`, `FundingSchedule`. The new filters and exercise methods are opt-in. Strict guards may reject their results. See executable examples and `tests/test_v07.py`.

---

## Historical v0.6 guide

# Joint P/Q Correlated Double Heston — v0.6 research library

This release hardens v0.5. It preserves the canonical 19-parameter model and the direct Laguerre architecture. It does not claim a completed production library. See [implementation status](docs/IMPLEMENTATION_STATUS.md).

Install with `python -m pip install -e ".[test]"`, run `python -m pytest -q`, and run `python -m benchmarks.diagnostics.workflow_checks`. For repeatable timing use one BLAS thread.

## New workflows

```python
from joint_heston import *

P = benchmark()
v = (0.028, 0.018)
pr = PricingEngine(
    Engine(P, 3), log_modes=12, log_scale=8, quad_nodes=64, jump_nodes=24
)
# Constrained exercise projection: discrete exercise approximation.
a = solve_obstacle(
    pr, American(100, 0.1, "put"), 100, v, steps=8, collocation_points=31, refine=True
)
# Two fixings: final fixing integrated without an accumulator grid.
b = pr.price(ArithmeticAsian(100, (0.05, 0.1), "put"), 100, v)
# Complete finite likelihood curvature for supported concurrent quotes.
q = Quote(Option(100, 0.1), 100, v, 3.0, 0.3)
data = MarketData(
    returns=(0.01, -0.01),
    durations=(0.03, 0.03),
    initial_variance=v,
    concurrent_quotes={0: (q,)},
)
cal = JointCalibration(
    P,
    data,
    n=3,
    pricing_settings=dict(log_modes=8, log_scale=8, quad_nodes=48, jump_nodes=16),
    filter_settings=dict(log_modes=8, log_scale=12, jump_nodes=16),
)
curv = cal.curvature(free=("log_kappa_q1",), method="analytic")
# Strict acceptance is opt-in: raises when selected refinements fail.
# cal.fit_verified(['log_kappa_q1'], gradient='analytic', optimizer='trust')
# pr.price_checked(contract, 100, v, controls={...})
```

New APIs: `GuardedGridFilter`, `Wallet`, `MarginLeg`, `settle_cross_margin`, `cross_margin_scenarios`, `select_cross_margin`, `ValidationPolicy`, `JointCalibration.verify`, `JointCalibration.fit_verified`, `PricingEngine.price_checked`. See `benchmarks/diagnostics/workflow_checks.py` and `tests/test_v06.py` for executable uses. Continuous barrier derivatives accept `modes`, `nodes`, `remote_width` to match the price settings `barrier_modes`, `barrier_nodes`, and remote boundary. No general analytic derivative guarantee for path/exercise events or particle/positive-grid likelihoods. Shared margin uses supplied FX paths and explicit liquidation conventions, not venue-specific rules.

---

## Previous release guide (historical v0.5)

# Joint P/Q Correlated Double Heston — v0.5 research library

This release extends v0.4, retaining its public imports and the extended 19-parameter / restricted 18-parameter canonical model. Direct real-space Laguerre remains the primary computational method. Fourier routines are legacy verification alternatives, not required by the new workflows.

**This is not a completed production engine.** The finite numerical methods are executable and tested; continuum convergence, positivity of the original Galerkin kernel, real-market recovery and general joint analytic likelihood Hessians remain unresolved. See `docs/IMPLEMENTATION_STATUS.md` for specific limits.

## Install and reproduce

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m benchmarks.diagnostics.derivative_and_convergence_checks
```

For repeatable timings set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` in the shell. The examples use the illustrative `benchmark()` parameters, not market data.

## New integrated APIs

```python
import numpy as np
from joint_heston import *

P = benchmark()
v = (0.028, 0.018)
E = Engine(P, n=3, density_nodes=10)
pr = PricingEngine(E, log_modes=16, log_scale=8, quad_nodes=100, jump_nodes=40)

# Exact derivatives of the selected finite approximation (not the continuum).
a = Arguments(z=3j, omega=0.4, xi=0.1)
d, e = np.eye(19)[[1, 2]]
first = E.sensitivity(a, 0.04, v, direction=d)
second = E.second(a, 0.04, v, d, e)
H = E.hessian(a, 0.04, v, indices=[1, 2, 10, 17])
# Omit indices for all 19; restricted chart automatically excludes derived mu_Q.

# Direct pricing, event sensitivities, analytic European Greeks and Hessians.
o = Option(100, 0.1, "put")
price = pr.price(o, 101, v)
greeks = pr.greeks(o, 101, v)
price_second = pr.structural_second(o, 101, v, d, e)
price_H = pr.structural_hessian(o, 101, v, indices=[1, 2])
b = Barrier(o, (0.05, 0.1), lower=90, rebate=0.5)
barrier_gradient = pr.structural_sensitivity(b, 101, v, d)

# Continuous-time penalized obstacle problem. NOT an exact free boundary.
a = refine_american(pr, American(100, 0.1, "put"), 100, v, penalty=150)
print(a.sampled_obstacle_violation, a.refinement_change)

# Deterministic path-payoff recursions, no Monte Carlo or Fourier inversion.
a = ArithmeticAsian(100, (0.05, 0.1), "put")
p = pr.price(a, 100, v, accumulator_nodes=24)
print(pr.last_path)
pr.price(ContinuousAsian(100, 0.1, "put"), 100, v, fixings=8, accumulator_nodes=24)
pr.price(DiscreteLookback(100, (0.05, 0.1), "put"), 100, v, nodes=8)
pr.price(
    ContinuousLookback(100, 0.05, "put"),
    100,
    v,
    nodes=8,
    barrier_modes=16,
    barrier_nodes=80,
)
pr.price(DiscreteVariance((0, 0.05, 0.1), 0.06, "swap"), 100, v)
pr.price(
    DiscreteVariance((0, 0.05, 0.1), 0.06, "put"),
    100,
    v,
    accumulator_nodes=24,
    return_nodes=100,
)
pr.price(VarianceOption(0.1, 0.06, "put"), 100, v, accumulator_nodes=64)
# Contract-specific cutoff/penalty/accumulator/tail refinements (can be expensive).
# report = refine_contract(pr, a, 100, v, atol=.01, levels=3)

# Independent positive Euler/grid filter, with explicit truncation diagnostics.
f = PositiveGridFilter(
    E,
    return_extent=0.8,
    return_points=161,
    shock_nodes=7,
    substeps=2,
    max_mass_loss=0.02,
)
h = f.run([0.01, -0.02, 0.005], 0.04, f.initial(v))
print(h.filtered_means, h.smoothed_means, h.diagnostics)
# PositiveReturnFilter is a separate *repaired Laguerre* experiment.
# Its default max_repair=.25 rejects the coarse benchmark rather than hiding errors.

# Fixed-conversion quanto overlay (optional exogenous FX, not canonical parameter 20).
fx = FXOverlay(
    domestic_rate=0.05,
    volatility=0.15,
    correlations=(0.2, 0.0, 0.1, 0.0),
    conversion=1.2,
)
pr.price(QuantoEuropean(o, fx), 100, v)
qp = QuantoPerpetual(LinearPerpetual((0.001, 0.08, -0.04)), fx)
qp.funding_rate(P, v)

# Isolated cash/coin margin ledger, on the same physical simulated paths.
terms = MarginTerms(
    initial_margin=0.2,
    maintenance_margin=0.1,
    liquidation_fee=0.005,
    notional_at="start",
    funding_cap=0.15,
)
sc = margin_scenarios(
    pr,
    LinearPerpetual(),
    100,
    v,
    0.1,
    position=1,
    collateral=25,
    terms=terms,
    paths=2048,
    steps=32,
)
print(sc.liquidation_probability, sc.expected_gain, sc.gain_standard_error)
# For actual periodic rates use funding_mode='observed' and aligned rates/mask,
# or 'fair_periodic' for the selected model's start/end-notional convention.

# Observed calibration Hessian for static European quotes in constrained chart.
data = MarketData(quotes=(Quote(o, 101, v, 4.0, 0.1),))
cal = JointCalibration(P, data, n=3, pricing_settings=pr.settings)
curv = cal.curvature(free=("log_kappa_q1", "log_lambda_q"))
print(curv.eigenvalues, curv.method)
```

### Data ingestion and calibration

`load_market_data(stock_csv, quotes_csv, contract_factory, initial_variance=v, clock='ACT/365F')` creates `MarketData`. Stock CSV: `timestamp,spot`; supply your chosen adjusted/unadjusted series explicitly. Quote CSV: `timestamp,spot,value,error_scale,quantity,scope,instrument_id` plus contract columns used by your `contract_factory`; static quotes require `v1,v2`. Concurrent quotes must match a stock return endpoint exactly. Naive ISO timestamps are UTC; supported clocks are ACT/365F and trading/252 (one period per consecutive row). No guessed dividends, corporate actions, venue conventions or missing-state interpolation.

```python
# Example contract factory for CSV rows containing strike, maturity (years), kind:
# data = load_market_data('stock.csv', 'quotes.csv',
#     lambda r: Option(float(r['strike']), float(r['maturity']), r['kind']),
#     initial_variance=v)
# fit = JointCalibration(P, data, n=4, filter_method='laguerre').fit()
```

`filter_method='positive_grid'` is a positive deterministic alternative with explicit Euler/grid bias; `filter_method='positive'` is a repaired finite spectral model. Both provide smoothing and support concurrent quote likelihoods, with numerical likelihood derivatives. `filter_method='particle'` remains the positive simulation alternative. Real-market calibration requires actual input data and validation.

### Mathematical and numerical conventions

- `Engine.second` / `hessian` differentiate the selected full, triangular, or frozen reduced finite transform using a two-direction jet algebra. Shape/scale, measure-change matrices, Gaussian quadrature eigenvalues/eigenvectors, and Möbius normalization are differentiated. General structural derivatives of the continuum are not certified.
- `direct_second` differentiates the direct European log-Laguerre solution, including the distributional second derivative of the piecewise smooth jump-translation basis. Discrete exercise tangents differentiate the active set and moving variance quadrature; classical derivatives may fail at ties. State Greeks at zero log-moneyness are explicitly one-sided because the finite H1 basis need not have a continuous derivative there.
- The observed static-European calibration Hessian includes the chart's second derivative, residual curvature and Gauss–Newton term. Joint/concurrent likelihood curvature uses refined numerical differences of matched gradients; not an exact analytic joint Hessian. Positive filters use numerical likelihood gradients. Particle-resampling curvature is rejected.
- Continuous American uses a penalized obstacle ODE with evolving penalized tails, a bounded dense stiff workspace and explicit sampled obstacle/refinement diagnostics. Exact continuous exercise has not been solved. American calls with nonnegative r and zero q use the no-early-exercise theorem.
- Arithmetic Asian uses a bounded accrued-payoff grid and batched matrix-free direct propagation; the continuous average uses trapezoidal time quadrature. Discrete and continuous lookbacks integrate hit probabilities; call tails are truncated and reported, continuous single barriers also have remote-domain error. Variance options use an accrued variance grid, exact finite return-moment recursion for swaps, signed return-kernel integration for discrete payoffs, upwind transport and Gaussian jump-square convolution for continuous payoffs. No payoff clipping hides convergence failures.
- Quanto FX is an explicit optional constant-volatility foreign-to-domestic measure overlay with a positive-definite augmented driver correlation, deterministic rates, independent stock jumps, fixed conversion. It does not introduce an equity basis or funding state. It does not model arbitrary FX dynamics or exchange collateral rules.
- The margin ledger keeps funding-period elapsed time distinct from margin-check intervals, uses start/end notional as selected, caps/floors annualized rates, and tracks cash or coin collateral, fees, and liquidation on the supplied grid. Deficits are retained; no insurance fund, cross-margin, liquidation slippage or order execution is assumed.
- `refine_contract` checks separate spectral, penalty, accumulator, time, quadrature, and tail/domain axes as applicable, and reports `CONVERGENCE_UNVERIFIED` on failure. Finite residual bounds and empirical refinements are not continuum error proofs.

## Earlier v0.4 user guide (retained)

# Joint P/Q Correlated Double Heston — v0.4.0

A modular quantitative **research library** implementing the extended canonical 19-parameter P/Q correlated double Heston model with Gaussian jumps, together with an optional restricted 18-parameter benchmark. This release develops working computational workflows from the mathematical specifications in Volumes I–V and C.1–C.11. It does not attempt to translate every proof into a function.

**Primary numerical method:** direct real-space Laguerre propagation for stock-linked contracts and return filtering; the variance generator, exact affine reference, and symplectic reference are shared. Continuously killed barrier domains use boundary-adapted orthogonal polynomials in log-price and the same Laguerre variance matrices. Fourier methods remain in the historical compatibility API and can be used for independent validation; no Fourier inversion is needed in the new workflow. Monte Carlo is an explicitly selected independent path-payoff/portfolio method.

**Status:** executable research software, not a production or fully validated implementation of all of the manuscripts. See [implementation status](docs/IMPLEMENTATION_STATUS.md) and [numerical conventions](docs/NUMERICAL_CONVENTIONS.md). In particular, finite-rank bounds are not continuum-error certificates, the spectral filter is not necessarily positive, and no real market dataset was supplied. Unimplemented features are not disguised as alternative methods.

## Installation

Python 3.10+; NumPy and SciPy. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python -m examples.end_to_end
```

For small-matrix reproducible timing, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` **before** launching Python. E.g. on Linux/macOS `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q`. The full suite may take more than 30 seconds; run test files separately if the environment has a short execution limit. The package has no dependency on a live data service or external API. No market data are included. The supplied example is synthetic and deliberately uses very small cutoffs to demonstrate the workflow, not recommended production accuracy settings.

## 1. Configure the common model

```python
from joint_heston import Factor, Parameters, Engine, Arguments, Coordinates, benchmark

params = benchmark()  # illustration, not a market fit
# Explicit extended model, using natural variance coordinates:
params = Parameters(
    factor1=Factor.natural(3, 1.4, 0.02, -0.55, 4),
    factor2=Factor.natural(12, 0.9, 0.02, -0.45, 15),
    a=0.15,
    b=0.10,
    c12=-0.05,
    c21=0.08,
    lambda_p=0.5,
    lambda_q=0.8,
    sigma_j=0.12,
    mu_j_q=-0.05,
    m=0.08,
    r=0.04,
    q=0.01,
)
restricted = params.restricted()  # derived jump mean, premium=0
print(len(Coordinates(params).names), len(Coordinates(restricted).names))
engine = Engine(params, n=8, density_nodes=48)
v = (0.028, 0.018)
```

`m` and `mu_j_q` are independent structural coordinates in the extended model. The constant continuous equity premium is derived from both and the carry. The original physical log-price drift is preserved; Q contains the arithmetic jump compensator and the full instantaneous return variance. Common Brownian covariance is SPD; variance immigration, vol-of-vol and CIR shape are shared across measures. Restricted calibration has 18 free coordinates, including a positive risk-neutral jump-intensity gap ensuring the derived mark mean is feasible. The extended chart has 19. Both charts label/order the physical mean-reversion factors.

## 2. Transforms and consistent differentiation

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.spectral.transform_methods` to compare the four conditional log-return transform methods under P and Q. The benchmark reports fresh-frequency timings, separate reduced-basis training costs, and differences against a higher-cutoff full Galerkin calculation at both 15 minutes and 0.04 years.

Set `Engine(params, n=8, backend="schur")` to choose a matrix solver for conditional transforms. Pass `backend="dense"` to an individual `engine.evaluate(...)` call to override that choice. The transform formulation is selected independently with `method`. Inspect `result.backend` to see which backend ran, including `"analytical"` for exact shortcuts.

| Backend | Matrix computation | Supported transform methods |
| --- | --- | --- |
| `action` (default) | Matrix-free SciPy exponential action | All four |
| `dense` | Explicit finite matrix exponential for small cutoffs | All four |
| `schur` | Shift-and-invert Krylov with a two-Schur Sylvester preconditioner | Full, triangular, continuum |
| `tridiagonal` | Shift-and-invert Krylov with Schur and pivoted tridiagonal factors | Full, triangular, continuum |
| `contour` | Nested parabolic quadrature on both halves, using a shared Schur factorization for up to 64 variance states and structured Sylvester solves above that size | Full, triangular, continuum |

The structured backends retain the full correlated operator in their shifted solves. The contour backend checks numerical-range enclosure, tail truncation, shifted residuals and node refinement. A reduced POD basis generally loses the canonical tridiagonal structure. Analytical derivative routines use their existing tangent and jet solvers.

Direct log-price propagation for pricing and filtering uses its own `propagation` setting. The 15-minute `BinaryAsian` price uses simulated spot paths and its scheduled arithmetic fixings. Time these workloads separately when comparing solver performance.

This command times the same finite transform across all five backends.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.spectral.transform_methods --methods full --backends action dense schur tridiagonal contour --cutoffs 8 --reference-cutoffs 12 16
```

```python
import numpy as np
from joint_heston.structural import NAMES

args = Arguments(z=8j, omega=1, p=(0, 0), gamma=(0, 0, 0), xi=0)
value = engine.evaluate(args, 0.04, v, method="triangular")
direction = np.eye(19)[NAMES.index("kappa_q1")]
sensitivity = engine.sensitivity(args, 0.04, v, direction=direction)
assert abs(value.value - sensitivity.value) < 1e-10
jet = engine.jet(Arguments(omega=1), 0.04, v, {"z": 4, "gamma_cross": 1})
variance = jet.cumulants[(2, 0)]
return_cross_covariance = jet.cumulants[(1, 1)]
```

The `Engine.sensitivity` value and derivative use the **same** finite approximation, full/triangular/frozen reduced. This corrects the prior mismatch between default triangular values and a full-Galerkin tangent. Pure argument tangents and multivariate Taylor jets are analytic, and extended endpoint structural first directions are analytic (including basis, projection and exact reference). Restricted and intermediate-density structural directions have a clearly labelled operator-central-difference fallback, followed by exact finite tangent propagation. The legacy `structural_tangent`, `argument_tangents` and `return_jet` functions still explicitly refer to full finite Galerkin. Prefer the new interfaces for consistent finite value/derivatives. `Engine.jet` supports any selected combination of the eight transform coordinates, within a block budget, for full/triangular propagation. It checks a sufficient local moment neighborhood unless deliberately disabled for research.

`Engine.conditional_values(args,tau,V)` evaluates an entire array of variance states from one propagation. Stationary mixed-mode moments, measure-specific gamma basis conversion, exact scalar Möbius propagators, coupled symplectic interior references, density quadrature, independent radial-angular validation, and spectral response methods remain available.

## 3. Pricing contracts with the same engine

```python
from joint_heston import (
    PricingEngine,
    Option,
    Barrier,
    ContinuousBarrier,
    ForwardStart,
    Chooser,
    Compound,
    GeometricAsian,
    Asian,
    Lookback,
    LinearPerpetual,
    AnchoredInversePerpetual,
    PeriodicFunding,
    Forward,
    Futures,
    VarianceSwap,
    VolatilitySwap,
    Stock,
    Leg,
)

pricer = PricingEngine(engine, log_modes=24, log_scale=8, quad_nodes=120, jump_nodes=48)
S, T = 100.0, 0.15
call = Option(100, T, "call")
put = Option(100, T, "put")
contracts = [
    call,
    put,
    Option(100, T, "call", "cash_digital"),
    Option.american_grid(100, T, "put", steps=32),
    Barrier(call, (0.05, 0.10, 0.15), lower=80, upper=115),
    ContinuousBarrier(call, lower=80, upper=115),
    ForwardStart(0.05, T),
    Chooser(100, 0.05, T),
    Compound(call, 0.05, 2.0),
    GeometricAsian(100, (0.05, 0.10, 0.15)),
    Forward(T, 100),
    Futures(T),
    VarianceSwap(T, strike=0.05),
    VolatilitySwap(T, strike=0.2),
]
for c in contracts:
    print(type(c).__name__, pricer.price(c, S, v))

# Explicit simulation fallback for path-dependent claims, with SE via price_path
print(pricer.price(Asian(100, T), S, v, allow_simulation=True, paths=4096))
```

- European and digital options use bounded payoff normalization and cached log-price tensors. Same normalized strike-independent payoff state can serve many strikes and conditional variance states. `pricer.batch(contract,spots,variances)` vectorizes European, variance and perpetual valuation.
- Bermudan and American-grid exercise are projections on explicit event dates. The latter is **not** an exact continuous-American solver.
- Discrete barriers are event masks; continuous barriers use the killed generator, with jump overshoots excluded. Single continuous barriers introduce a remote artificial boundary, controlled by `remote_width`; both boundary and mode/quad refinement are necessary. The barrier method uses orthogonal Jacobi polynomials on the finite log domain, not a second stochastic volatility model.
- Forward-start, chooser, compound and discretely sampled geometric Asian options use direct chronological operators. The geometric Asian scales the log-return generator, including jump translation, interval by interval; calls use a bounded put plus the weighted first moment. Arithmetic Asian and lookback are simulation-based.
- Volatility swaps use the nonnegative realized-variance Laplace transform and a tail approximation. The last tail indicator is **not** a certified continuum bound with finite spectral values. Large cutoffs or very strict tolerances may be expensive.
- `BoundedClaim` + `CashFlow` + `ExerciseEvent` + `StateEvent` provide reusable user-specified bounded payoff/cash-flow/event operators. Tails must be correctly supplied finite state-independent constants. Example below.

### General bounded event claim

```python
from joint_heston import BoundedClaim, CashFlow, ExerciseEvent

claim = BoundedClaim(
    maturity=0.15,
    reference=100.0,
    terminal=lambda v1, v2, x: 2.0,
    left=2.0,
    right=2.0,
    events=(CashFlow(0.05, lambda v1, v2, x: 1.0, 1.0, 1.0),),
)
value = pricer.price(claim, 100.0, v)
```

### Perpetual marks and funding

```python
linear = LinearPerpetual(basis=(0.002, 0.08, -0.04), multiplier=1.0)
inverse = AnchoredInversePerpetual(basis=linear.basis, face=100.0)
print(pricer.price(linear, 100.0, v), pricer.price(linear, 100.0, v, "funding"))
print(pricer.price(inverse, 100.0, v), pricer.price(inverse, 100.0, v, "funding"))
# Start-fixed annualized rate, paid at the end of an interval on the end mark:
print(pricer.price(PeriodicFunding(linear, 1 / 365, "end"), 100.0, v))
```

The price anchor is specified, never assumed unique from a funding rule alone. Linear funding follows the Q zero-value gains drift. Anchored inverse funding follows a stock/coin numeraire convention with reinvested carry and coin settlement. Periodic funding uses conditional expectations of the correct start/end notional. The legacy `InversePerpetual` is settlement arithmetic only and deliberately has no fair-mark API. Actual venue formulas, collateral and FX/quanto settlement must be specified before applying these conventions to market contracts.

## 4. Joint calibration and latent-state inference

```python
from joint_heston import MarketData, Quote, JointCalibration

# Static conditional quotes require supplied variances.
quotes = (
    Quote(call, 100.0, v, 3.8, 0.10),
    Quote(linear, 100.0, v, 0.03, 0.005, "funding"),
)
# Concurrent quotes at index 1 are observed AFTER return 1; the Quote.v field
# is ignored for these records. Their likelihood is integrated against the
# filtered variance state, not plugged into a fixed observed variance.
data = MarketData(
    returns=(0.01, -0.01),
    durations=(0.03, 0.03),
    initial_variance=v,
    quotes=quotes,
    concurrent_quotes={1: (Quote(linear, 100.0, v, 0.03, 0.02, "funding"),)},
)
cal = JointCalibration(
    params,
    data,
    n=4,
    pricing_settings=dict(log_modes=12, quad_nodes=80, jump_nodes=32),
    filter_settings=dict(log_modes=16, log_scale=12, jump_nodes=32),
)
result = cal.fit(
    ["log_kappa_q1", "log_lambda_q"],
    bounds=[(np.log(2), np.log(6)), (np.log(0.3), np.log(1.5))],
)
print(result.success, result.message, result.objective)
print(result.filtered_states, result.smoothed_states, result.diagnostics)
```

`MarketData.from_spots` accepts a spot history and explicit year fractions. The old CSV readers remain available. Separate static and time-indexed concurrent observation covariances are supported. `initial_variance=None` in spectral mode uses the correlated stationary prior, not independent marginals. The default workflow uses the **direct Laguerre return kernel** and projected measurement-likelihood matrices. It propagates normalized forward moments and backward messages for smoothing, with likelihood scores and an independent reverse-adjoint score. The finite filter may be signed; nonpositive evidence raises and negative posterior means/covariances produce diagnostics. A particle alternative (`filter_method='particle'`) offers positive weights, conditional return likelihood, concurrent quotes and genealogy smoothing, with sampling/discretization and path-degeneracy limitations. It requires an explicit initial state.

The joint objective is conditional Gaussian static quote residuals (whitened by covariance) minus weighted physical/joint observation log likelihood. Default hybrid gradients are analytic for uncompressed European prices, physical return generator, stationary prior and normalized filter score. The chart derivative, concurrent quote-operator direction and unsupported contract-event derivatives are consistent numerical differences of the same selected discretization. `gradient='adjoint'` uses shared pricing adjoints for extended static European-only fits, with a tangent fallback if adjoint time quadrature fails refinement; other joint fits use the hybrid score. Particle calibration is derivative-free. The information report is an empirical curvature/score diagnostic, not automatically Fisher information or a reliable sampling covariance.

### Fit structural and contract basis parameters simultaneously

```python
from joint_heston import fit_model_and_basis

# Attach instrument_id to quotes (including concurrent quotes), to replace the
# mark/funding contract basis consistently at every trial. More than one venue
# may be fitted. Use multiple states/marks/funding observations for identification.
result2 = fit_model_and_basis(
    cal,
    {"venue": linear},
    structural_free=("log_kappa_q1",),
    basis_free={"venue": (0, 1, 2)},
)
# Requires quote records with instrument_id='venue' to identify its basis.
```

`fit_model_and_basis` uses the same likelihood but finite-difference or derivative-free optimization. It reports rank for static-only quote fits. The intercept is not identified by local funding alone. `MomentFeature`, `fit_gmm`, `information`, `hac_covariance` and `select_observations` additionally support conditional/limited stationary transform features, covariance-aware GMM, mixed cumulants, profiled information, sandwich covariance and greedy observation selection. Stationary and scheduled features are restricted to bounded moment directions where implemented.

## 5. Accuracy, numerical compression, sensitivities

```python
from joint_heston import AdaptiveEngine, direct_sensitivity, european_adjoint

ad = AdaptiveEngine(
    params, atol=1e-4, rtol=1e-4, cutoffs=(6, 10, 16), log_modes=(16, 24, 32)
)
report = ad.transform(args, 0.04, v)
print(report.status, report.estimated_change, report.history)
# report = ad.surface([call,put],100.,v)  # independent cutoff/scale/quadrature probes

# Analytic 19-coordinate uncompressed European direction (extended model)
g = direct_sensitivity(pricer.options, call, 100.0, v, direction)
# Shared-trajectory adjoint for weighted price loss on a strike grid
ag = european_adjoint(
    pricer.options,
    [(call, 100.0, v), (Option(105, T), 100.0, v)],
    [0.5, -0.5],
    np.eye(19)[[4, 15]],
)
print(ag.gradient, ag.status)

# Optional offline compression, candidates tested in order. Bounds are finite
# operator error only, transformed into query-specific monetary error; if too
# conservative, return full finite propagation rather than an uncertified rank.
# pricer.train_reduction([call,Option(100,.25)],[(2,2,6),(4,4,12)],tolerance=1e-4)
# pricer.price(call,100.,v)
# print(pricer.options.last_compression)
# pricer.options.clear_reduction()  # before uncompressed direct derivatives
```

Adaptive convergence is empirical, uses at least two successive refinements, and separately varies variance modes, log modes, scale and quadrature; single continuous barriers also probe the remote boundary. User-provided monitoring/exercise schedules are not automatically refined into continuous exercise. `CertifiedTucker` controls reduction error with a finite-matrix logarithmic-norm/residual envelope and full fallback. It is often conservative, especially for large nonnormal generators. It is not a proof of continuum convergence, and no general matched-accuracy speedup is claimed. Parameter-dependent rank retraining is not differentiated. Local Greeks are finite differences of the selected price approximation; full analytic direct Greeks/event adjoints remain unfinished.

## 6. Common-path gains and constrained portfolio optimization

```python
from joint_heston import Portfolio, Holding

portfolio = Portfolio(
    [
        Holding(Stock(), 0.1, "stock", transaction_cost=0.01, margin=1),
        Holding(call, 0, "call", transaction_cost=0.02, margin=2),
        Holding(linear, 0, "linear", transaction_cost=0.01, margin=10),
        Holding(inverse, 0, "inverse", transaction_cost=0.001, margin=1),
    ]
)
scenarios = portfolio.scenarios(pricer, 100.0, v, horizon=0.01, paths=1024, steps=32)
solution = portfolio.optimize(
    scenarios,
    risk_aversion=0.2,
    bounds=[(-1, 1)] * 4,
    gross_limit=1.5,
    margin_budget=8.0,
)
print(solution)
print(
    portfolio.optimize_cvar(
        scenarios,
        confidence=0.95,
        risk_aversion=0.5,
        bounds=[(-1, 1)] * 4,
        gross_limit=1.5,
    )
)
```

The common simulator records stock, two variance factors, integrated variance, jump-square variation, optional pathwise log pricing density under P/Q, and approximate gains. Equity dividends, linear funding, inverse coin settlement converted at payment spot, and deterministic-rate financing/reinvestment follow explicit conventions. Supported portfolio scenarios include stock, European options, forwards/futures, continuous variance swaps and anchored perps; they reject unsupported early exercise/barrier/path-dependent holding-period state tracking. Mean-variance and empirical mean-CVaR solvers support turnover costs, position limits, gross, margin and funded-capital budgets; mean-variance also supports equality exposure/hedging constraints. They do not model liquidity, order execution, nonlinear collateral/margin or actual exchange liquidations. Simulation bias, sampling noise and repricing truncation require refinement. This is a research tool, not an investment recommendation.

## 7. Package map

```text
joint_heston/
  model/            canonical parameters, correlation, weighted coefficients
  core/             vectorized drift/covariance, measure change, simulation
  analytical/       scalar Möbius, coupled Hamiltonian, bulk reference
  spectral/         Laguerre, tensors, density, radial checks, stationary, reduction
  differentiation/  matched tangents, direct operators, pricing adjoint, stationary scores
  statistics/       mixed jets, features/GMM, information, design
  numerics/         adaptive refinements, finite compression bound, stability diagnostics
  constraints/      18/19 coordinate maps, SPD and boundary diagnostics
  contracts/        immutable contracts, settlement, advanced payoffs, events
  pricing/          shared dispatch, real-space events, killed domains, funding, simulation
  observations/     direct kernels, smoothing, filter scores, particle filter, data
  workflow/         market data, joint calibration, basis fit
  risk/             covariance, scenarios, portfolio optimization
  estimation/       legacy joint objective (compatible)
  engine.py         common transform/cache and batched conditional evaluation
  admissibility.py  sufficient probabilistic moment checks
  direct.py         log Laguerre basis and historical direct European adapter
  instruments.py, filtering.py, calibration.py, structural.py  compatibility APIs
```

The [derivations](docs/correlated/) and [original manuscripts](docs/original/) document the model mathematics.
