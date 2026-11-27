# v0.5 validation notes

The example in `examples/remaining_workflows.py` uses benchmark parameters, not market data. BLAS and OMP were limited to one thread. Tests are finite numerical regression tests; passing them is not a continuum proof.

## Measured results

- Intermediate-density mixed structural derivative compared against a central difference of analytic first directions: absolute difference 7.45e-11 (sampled pair, N=3 and 10 density nodes). Base transform from the analytic second-order engine matches the triangular value to roundoff in the regression tests. All 19 first generator directions were separately checked at a non-endpoint tilt. The example evaluated all 190 distinct entries of the 19×19 transform Hessian at N=2, endpoint Q, in about 3.79 seconds; this timing is not an accuracy-matched performance claim.
- American ATM put, N=3, M=16, maturity 0.1 years: European 2.79739138, penalized American 2.83717874 (penalty 300). Change from penalty 150: 0.00806750. Maximum sampled obstacle violation across quadrature states: 0.32449 in cash price units. Thus the free-boundary problem is not numerically resolved by this example.
- Arithmetic Asian ATM put with two equally weighted fixings at .05 and .1 years, N=3 fixed: M=20/accrued grid=24: 2.37989684; M=32/grid=48: 2.25752101; M=40/grid=64: 2.23985221. Separate simulation with 100,000 paths, 40 Euler steps: 2.27250199, sampling SE 0.01197478 (not including discretization bias). Last spectral change ~0.01767; difference to simulation ~0.03265. These results are not matched-accuracy or continuum-converged prices. Batched propagation took ~0.56, 2.55 and 6.03 seconds respectively in this run.
- Continuous variance put accumulator refinement 16/32/64: 0.01644625 / 0.01575162 / 0.01537354. The direction and size of these changes are evidence of remaining transport-grid error, not exact error bounds.
- Coarse repaired Laguerre return kernel: worst-row removed negative mass ~0.25424, maximum integrated L1 repair ~0.50899; default threshold 0.25 rejects it. Explicitly relaxing the tolerance in the example is diagnostic only. The independent positive Euler/grid filter has zero negative mass, maximum return mass loss 2.21e-8, but worst-row variance-grid exit probability ~0.46958. It requires variance-grid/time refinement before treating the filtered states as accurate. Normalization or nonnegative probabilities alone do not establish convergence.
- Common-path isolated margin example: 4096 scenarios, 32 Euler steps, 0.1 year, one long linear perpetual, cash collateral 25. Liquidation fraction 0.0283203, simulated mean monetary gain net of financing 0.32823, sampling standard error 0.11986. Not a profitability prediction; no market calibration, slippage, or time-step bias adjustment.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_engine.py tests/test_direct.py tests/test_library.py tests/test_workflows.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_v05.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.remaining_workflows
```

The shipped outputs record actual execution. Earlier v0.4 outputs and mathematical-volume benchmarks are retained as historical references. Neither the old nor the new results certify a production pricing or trading system.
