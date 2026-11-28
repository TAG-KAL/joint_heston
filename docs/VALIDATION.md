# Validation and benchmarking

The library's original tests check that two implementations of the same finite operator agree, usually to 1e-12. That catches refactoring slips. It cannot catch a bug that every backend shares, and it says nothing about whether a price is correct for the model. This framework adds an independent source of truth, accuracy budgets that can only tighten, and benchmarks that record accuracy next to time.

## Ground truth (`validation/reference/`)

Nothing here calls `joint_heston` numerics. The code reads `Parameters` fields and re-derives everything from the SDEs in C.6.1–C.6.2.

| Regime | Reference | Accuracy |
|---|---|---|
| Decoupled (a = b = c12 = c21 = 0): affine double Heston + Merton jumps | Closed-form ("little trap") transform, Lewis single-integral prices | ~1e-11 abs on prices; transform cross-checked against a DOP853 Riccati solve to 1e-16 |
| Full correlated model | Monte Carlo: full-truncation Euler on coupled dt / 2dt paths, decoupled-model control variate with an exact Fourier mean | Stored SE ~7e-4 at the money (10⁶ paths); time-step bias reported separately |
| Correlated transforms | High-cutoff self-convergence | Shows only that methods share a limit, not that the limit is right |

`tests/validation/test_val_reference.py` checks the references themselves: Black–Scholes, closed form against the ODE, martingale normalisation, static arbitrage, and the raw MC estimator against Fourier.

## Scenarios (`validation/scenarios.py`)

`benchmark`, `strong_cross` and `high_vol_of_vol_corr` are correlated. `benchmark_decoupled`, `low_feller`, `high_vol_of_vol` and `big_jumps` are decoupled twins with exact references. A correlated low-Feller regime is deliberately absent, because the engine (correctly) refuses to certify the equivalent measure there.

## Test tiers

```sh
pytest tests/validation              # fast tier, ~15 s
pytest tests/validation --runslow    # adds convergence sweeps, MC comparison, Krylov issues
pytest                               # everything, including the original suite
```

| File | What it checks |
|---|---|
| `test_val_transforms.py` | Transform error vs the exact reference, within budget; error falls with cutoff; all backends agree on the correlated model; (slow) geometric convergence rate, correlated self-convergence of full/triangular |
| `test_val_prices.py` | `DirectEuropean` and `OptionPricer` errors within budget; (slow) convergence ladder to Fourier; correlated prices vs Monte Carlo within 4·SE + MC bias + library refinement change |
| `test_val_invariants.py` | Q-martingale, \|φ\| ≤ 1, static no-arbitrage bounds, monotone/convex in strike, first-order continuity in the non-affine correlations |
| `test_val_derivatives.py` | Taylor-remainder test for all 19 natural directions: the remainder must fall ~4× per halving of h, which rules out a wrong derivative of any size |
| `test_val_known_issues.py` | Audited defects pinned as strict xfails. A fix makes the test fail, which forces the marker to be removed so the test then guards the fix |

## Accuracy budgets (`validation/golden/budgets.json`)

Each entry is today's measured error against the independent reference. A test fails if the error exceeds 3× that value. Budgets are a ratchet:

- After a real accuracy improvement, run `python -m validation.generate budgets` and commit the diff. The improvement is then locked in.
- Never regenerate to silence a failure until you know why the error grew.

`python -m validation.generate mc` regenerates the Monte Carlo prices (~5 min). Both files record the commit, date and versions they came from.

## Benchmarks (`benchmarks/`, pytest-benchmark)

```sh
OPENBLAS_NUM_THREADS=1 pytest benchmarks --benchmark-autosave   # full suite; use -k for a subset; saves .benchmarks/…/NNNN_*.json
python -m benchmarks.report                                     # work–precision table of the latest run
python -m benchmarks.report 0001 0002                           # flags >20% slower or >2x less accurate; exit 1
```

- Every case records its error next to its time, in `extra_info`: exact for decoupled cases, `self_converged_error` against a higher-resolution run for correlated and path cases. A speedup that costs accuracy shows up in the same row.
- The suite covers transforms, European surfaces, Greeks, exotic contracts, return filtering and calibration derivatives; [benchmarks/README.md](../benchmarks/README.md) lists each file's cases, references and the standalone drivers.
- Each round builds fresh state through `setup`, so result caches never turn a benchmark into a dictionary lookup.
- A backend that raises is recorded as `failed` (xfail) rather than crashing the run.
- Run on an idle machine with single-threaded BLAS. Concurrent work roughly doubles some timings.
- Baselines are machine-specific. Commit `.benchmarks/` only for a fixed reference machine.
