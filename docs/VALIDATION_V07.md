# v0.7 measured verification

These are repeatable research benchmarks, not certified continuum errors or market calibrations. Python/NumPy/SciPy environment is recorded in environment.txt. Use OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.

## Tests

78 inherited distinct tests passed in six separate batches: core 31, v0.5 14+2, v0.6 8+4, workflow 19. An initial combined run was interrupted and contained a legacy Asian compatibility failure, fixed before these batches; its log is in history. The 13 new tests passed in 7.80 s after adding analytic variance jumps. Three affected inherited variance/refinement tests were rerun after that addition and passed. The full suite was not rerun in a single process after all edits. Logs are provided in the archive.

## Multi-RHS tensor action

`python -m examples.benchmark_tensor_v07`: same finite kernel (1404,36), scalar-RHS 8.64181 s, batched 2.15614 s, ratio 4.008, maximum absolute difference 8.301e-14. This compares the same finite discretization, not end-to-end production calibration throughput.

## Five-fixing arithmetic Asian

`python -m examples.benchmark_paths_v07`: same model, new and legacy algorithms.

| Variance/log cutoff | Method | Price | Seconds |
|---|---|---:|---:|
| 3/24 | homogeneous | 2.037349 | 0.237 |
| 3/24 | legacy accumulator | 2.076690 | 1.085 |
| 5/40 | homogeneous | 1.965711 | 1.847 |
| 6/48 | homogeneous | 1.943698 | 3.298 |

50,000-path MC with 50 and 100 steps: 1.904833 (SE .014174), 1.914926 (SE .014293). Simulation time bias is not bounded. New approach removes accumulated-strike grid but these prices are not converged or accuracy matched. A sampled mixed structural derivative of the three-fixing price was -.003696559739 vs -.003696559734 by independently perturbing the analytic first derivative. Base value agrees with price within 4e-14.

## American stopping

`python -m examples.hardening_v07`: N=3, 12 log modes, K=S=100, maturity .1, 13 collocation points. Implicit VI prices at 8/16/32 steps: 2.788464, 2.823230, 2.840901. Holdout obstacle violations .654832/.672772/.675658: **not converged**, despite small finite KKT residuals. The coarse 8-step price is even below the finite European comparator. Independent positive-grid, 32 steps, 9x9 nominal variance cells plus initial-state insertion, 241 return points: finite lost-mass bracket [2.826407,2.900309]. It covers missing mass only in that discrete scheme, not continuum/time/interpolation error.

## Cell filtering

4x4 variance cells, 18 log modes, 101 return points; two returns .01 and -.02, duration .025. Research-only relaxed budget 2.

| N | Log likelihood | first predictive L1 repair | first conditioned L1 repair |
|---|---:|---:|---:|
| 3 | 4.533936 | .122935 | .064537 |
| 5 | 4.488475 | .106582 | .055042 |
| 8 | 4.481468 | .106149 | .054889 |

Strict default .05 rejects these configurations. At N8 worst-row negative mass .300166; worst repair .612276. Normalization does not prove accuracy. Independent refinement API compares observed evidence, filtered/smoothed means and covariance, and repair/exit budgets.

## Funding feedback and collateral

Example supplied linear start-notional rule interval .025 years, intercept (.001,.03,-.02,.01), slope .2: N8, 3x3 gamma cells, finite anchor change 8.90e-8, gain residual 1.20e-10, 87 iterations. Cell transition repair .027507 exceeds default .02, so example explicitly relaxes to .1. At S100, v=(.028,.018): mark 99.57304762, annualized rate .02908117. All four linear/inverse start/end conventions checked on carry-compatible flat basis. Zero-feedback case fails anchor-independence test. This is not a venue-calibrated rule or proof of a unique continuum perpetual price.

Fractional liquidation example: cash22, one long, marks 100/86/100, lot .1, no fees. Position 1/.9/.9, equity 22/8/20.6. FX sweep accounting checked against native balances and explicit costs.

## Continuous realized variance

Exact integration of Gaussian-square jump hat weights compared with independent piecewise numerical integration. N3, 16 accumulator nodes, .08 year .06 strike variance put: .016341355382969, analytic mixed mean/scale derivative -.016512249330790 vs independently perturbed first derivative -.016512249619233. The time-continuous accrued variance remains a finite upwind approximation. Price and analytic derivative use the same default analytical jump matrix.

## Limitations

No live quotes, venue documentation or market calibration used. Neither the American VI nor the cell filter is accepted at the tested strict tolerances. The full derivative library does not cover all nonsmooth or path contracts, and positivity/continuum error certification remains unresolved. Benchmarks are illustrative, with hardware-dependent runtimes. Do not use these results as trading or risk limits without independent validation.
