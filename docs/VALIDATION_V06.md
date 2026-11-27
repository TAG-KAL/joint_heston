# v0.6 numerical validation

All results use illustrative parameters from `benchmark()`, not real market data. Finite numerical checks do not certify continuum convergence.

## Tests

78 distinct test cases passed across completed batches: 50 inherited v0.4 tests, 16 v0.5 tests, and 12 new v0.6 tests (3 + 2 + 7). Logs are `test_output_v06_*.txt`. The inherited batches were run before the last extensions to joint curvature and continuous-barrier derivatives; the new batches exercise those extensions. The complete new batch was interrupted at the execution limit, then completed in separate subsets. To reproduce all tests:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q
```

New tests cover correlated concurrent quote errors, moving stationary prior, analytical joint gradient/Hessian, periodic funding and variance-swap derivatives, killed-barrier mixed derivatives, analytical optimizer, obstacle projection, final-fixing elimination and Asian parity, variance insertion, positive grid guard, isolated versus shared margin, priority liquidation, common-path scenario selection, and strict numerical gates.

## American exercise

A sampled obstacle projection experiment (N=3, M=12, log scale 8, 31 log collocation points, 8/16 exercise steps, benchmark ATM put, T=.1, v=(.028,.018)) gave:

- Refined price 2.8755948602.
- Sampled obstacle violation approximately 7.94e-9, sampled upper-bound violation zero.
- 8-to-16-step price change 0.0235024305.
- Maximum coefficient projection correction 0.0007038214.

This is a discrete-time constrained exercise algorithm, not an exact continuous-time variational inequality or a convergence certificate. The attempted fully implicit complementarity algorithm exceeded the execution budget and is not shipped. The existing continuous-time penalty method remains available, with its own diagnostics.

## Asian final-fixing elimination

ATM arithmetic Asian put, two fixings .05 and .1, equal weights, S=K=100, v=(.028,.018), log scale 6, quadrature nodes 96, jump nodes 32, event nodes 24. The final fixing is integrated using a normalized European value, so no accumulator interpolation is needed for this particular contract.

| Variance N | Log modes M | Value |
|---:|---:|---:|
|3|20|2.2347471617|
|3|32|2.2271187562|
|3|40|2.2274735283|
|5|40|2.2608759556|
|6|48|2.2651085667|

The historical v0.5 simulation reference was 2.27250199 (100,000 paths, 40 Euler steps, sampling SE 0.01197478, discretization bias not included). Agreement is encouraging but not a matched-accuracy comparison. Three or more fixings still use accumulator interpolation; continuous monitoring still uses time refinement. Variance-put insertions now integrate over the exact bounded return support for each accrued state rather than an arbitrary return extent.

## Positive filtering

Square-root implicit stepping is used when both gamma shapes exceed .5, otherwise Euler fallback. Test: benchmark model, returns .01 and -.02, interval .025, fixed v=(.028,.018), return grid 101 points, extent .8, 5 shock nodes, gamma tail target 1e-5.

| Grid counts per factor | Substeps | Log likelihood |
|---:|---:|---:|
|5|1|4.6229167004|
|7|2|4.6166926081|
|9|3|4.5991749303|
|11|4|4.5861941950|

At 7/2, maximum worst-row variance exit .5634737734, maximum predictive occupied-state exit 1.4595523e-6, maximum return-conditioned exit 4.8243751e-7. The worst-row result is still large. Low occupied-state exit does not certify convergence of the likelihood or conditional law. The square-root scheme is a positive numerical benchmark, not the exact correlated CIR transition. Original Laguerre positivity remains unresolved.

## Joint curvature

The analytical likelihood calculation includes normalized posterior derivatives, moving quote quadrature and stationary initialization. The regression test compares the full value/gradient/Hessian against independently perturbed finite objectives, using two natural-coordinate directions and correlated quote errors. A separate sampled shape/scale experiment had maximum gradient discrepancy about 1.6e-9. Killed-barrier mixed derivative checks compare against perturbed analytical first derivatives and check agreement with the finite base price. These are differentiation checks, not continuum Greek bounds.

## Cross-margin

The one-leg shared-wallet calculation agrees with the isolated ledger in tested scenarios. A two-leg mixed cash/coin example gave equity 50, 45.5, 42.5; initial haircut-adjusted equity 48.5. Tests also exercise partial portfolio liquidation by closing complete legs in priority order, scenario risk and finite candidate selection. No claim of matching a particular venue. Currency conversion paths are explicit inputs; no automatic FX conversion or new equity stochastic state.

## Acceptance

`price_checked` and `fit_verified` enforce sampled/refinement checks, not a rigorous continuum error estimate. The tests deliberately force a failure and verify rejection. Numerical tolerance met is not statistical identification or a no-arbitrage theorem.
