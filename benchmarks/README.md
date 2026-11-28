# Benchmarks

Everything that measures speed or accuracy lives here. The work-precision suite pairs every timing with an error against an independent reference, so a speedup that costs accuracy shows up in the same row.

## Work-precision suite (pytest-benchmark)

```bash
OPENBLAS_NUM_THREADS=1 pytest benchmarks --benchmark-autosave   # saves .benchmarks/…/NNNN_*.json
python -m benchmarks.report                                    # table of the latest run
python -m benchmarks.report 0001 0002                          # flag >20% slower or >2x less accurate
pytest benchmarks -k "return_filter and daily"                 # any subset
```

| File | Usage covered | Reference |
| --- | --- | --- |
| `test_transforms.py` | Conditional log-return transforms across regimes, maturities (1 week–2 years), backends and cutoffs; solution methods under P and Q; the 19-direction structural gradient; variance resolvent solves | Exact affine closed form (decoupled); n=24 self-reference (correlated); solve residual |
| `test_european_pricing.py` | Calls and puts at −2…+2 standard-deviation strikes, maturities from 1 week to 3 years, `DirectEuropean` and `OptionPricer` at default settings | Exact Lewis-Fourier (decoupled); n=16, M=40 self-reference (correlated) |
| `test_greeks.py` | Spot delta and gamma, and eight structural (model-parameter) sensitivities | Central differences of the exact price |
| `test_exotics.py` | Variance swaps; Asian, discrete up-and-out, continuous double barrier, discrete lookback and American contracts | Exact variance swap; n=10, M=32 self-reference for path contracts |
| `test_return_filter.py` | First filter step at daily, weekly and monthly durations for the default log-Laguerre kernel, a short-horizon log-Laguerre scale and the Fourier observation operator; a year of daily returns | Exact gamma-prior return density (decoupled); n=12 Fourier self-reference for the year |
| `test_calibration.py` | Objective, analytic gradient and Hessian, contour-adjoint gradient and Hessian-vector products on joint, surface-only and returns-only panels | Finite-difference curvature of the same objective |

The full suite (258 cases) takes about 12 minutes single-threaded; the return filter, European surfaces and exotics account for most of it.

Metric names: `error` and `*_error` are absolute errors against an exact reference, `relative_error` is relative, `self_converged_error` is against a higher-resolution run of the same method family, and `fd_mismatch` is relative to finite differences (limited to about 1e-6 by the step). A row marked FAILED is a configuration that raised; the failure message is saved with the run.

Exact references come from `validation/reference`, and the regimes from `validation/scenarios.py`. Shared fixtures are in `conftest.py`, the cached reference values in `references.py`, and shared calibration workloads in `workloads.py`. Baselines are machine-specific, so commit `.benchmarks/` only for a fixed reference machine.

## Standalone drivers

Each driver runs as a module from the repository root with single-threaded BLAS, for example `OPENBLAS_NUM_THREADS=1 python -m benchmarks.spectral.variance_resolvents --case all`.

| Driver | What it measures |
| --- | --- |
| `spectral/propagator_comparison.py` | Log-algebra and canonical-generator identities, then return-kernel propagators, jump operators and calibration on matched workloads |
| `spectral/contour_rules.py` | Parabolic contour quadrature rules on the full real return kernel |
| `spectral/jump_mark_methods.py` | Gaussian jump coefficient extraction (real quadrature, FFT, recurrence, Hermite) and translation operators |
| `spectral/gaussian_banded_recurrence.py` | The banded Gaussian recurrence, its derivative guards and repeated-parameter timings |
| `spectral/variance_resolvents.py` | Variance resolvent solves, derivative kernels, endpoint references, Woodbury corrections and calibration |
| `spectral/variance_multiplication.py` | Variance multiplication matrices with independent coefficient checks |
| `spectral/transform_methods.py` | Conditional characteristic functions across methods, backends and cutoffs |
| `spectral/kernel_contractions.py` | Scalar versus batched tensor contractions of a return kernel |
| `spectral/return_kernel_timing.py` | One complete large return kernel (optionally saved) |
| `calibration/synthetic_market.py` | Full 19-coordinate joint P/Q calibration to a seeded synthetic market |
| `calibration/european_quote_fit.py` | A small fit: six noiseless European quotes, two free coordinates |
| `contracts/binary_asian_hedge.py` | Price and static perpetual hedge of a cash binary on a 60-close average |
| `contracts/asian_vs_monte_carlo.py` | Spectral versus Monte Carlo prices for a five-fixing Asian put |
| `workloads.py` | Shared matched workloads (also imported by tests); runnable for its own timings |

## Diagnostics

Reproducible finite-system checks that print certificates, rejections and convergence evidence, not timings.

| Script | Content |
| --- | --- |
| `diagnostics/certificates_and_rejections.py` | Funding-box certificates, strict filter and lifted-American rejections, the stopping bracket, nonlinear margin search |
| `diagnostics/finite_system_checks.py` | Implicit American steps, cell filter, feedback funding rule, partial liquidation |
| `diagnostics/workflow_checks.py` | American obstacle, two-fixing Asian, joint gradient and Hessian, shared collateral, fit-resolution checks |
| `diagnostics/derivative_and_convergence_checks.py` | Second-order density derivative against finite differences, Asian convergence, quanto pricing and state Greeks |
