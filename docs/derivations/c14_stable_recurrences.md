# C.14 — Stable multivariate recurrences and matrix-free completion

The operators use the same finite two-variance Galerkin space, measure endpoints and 19 structural coordinates as C.12 and C.13. The Python implementation serves as a numerical reference for the planned Rust port. NumPy applies each recurrence step across independent coefficients, quadrature nodes or right-hand sides.

## Variance and Möbius recurrences

`Basis.multiplication_factor(delta, t)` returns the lower normalized factor of the projection of $V^\delta e^{-tV}$. At positive tilt, the recurrence carries each column in binary-scaled units, starting from the logarithm of its diagonal. The off-diagonal update uses only the two preceding coefficients. The recurrence propagates the value and five ordinary shape/scale derivatives together for real or complex nodes. Complex nodes use the ordinary matrix transpose in $B=LL^\top$.

`Basis.multiplication_jet(delta, t)` supplies the fields `value, k, s, t, kk, ks, ss, kt, st, tt`. Tilt differentiation uses $B_t=-B^{(\delta+1)}$ and $B_{tt}=B^{(\delta+2)}$. Right multiplication of the lower factor by the tilted gamma bidiagonal connection raises the power. This also supplies the mixed derivatives needed when an outer Laplace node moves. At zero tilt, callers that require only shape and scale partials can reuse the cached binomial specialization.

`Basis.differentiate(X, transpose=False)` applies the linear recurrence to vectors and batches on their first axis. `endpoint_kernel` fills a rectangular projected Möbius kernel in dependency order. For a finite-generator comparison, `endpoint_boundary_correction` supplies the omitted boundary source integral.

## Gaussian jump derivatives

The banded jump solver anchors the half-line coefficient and its derivatives with centered Gaussian moments through order four. It carries the coefficient and far-boundary transfer derivatives through the same pivoted banded factorization. Acceptance checks cover the six transfer bounds, the omitted seed equation, roundoff correction and agreement under auxiliary-cutoff refinement. The transfer bounds control truncation in exact arithmetic. The existing integrated jump interface can use real quadrature if recurrence acceptance fails.

## Matrix-free shifts

```python
shift = generator.canonical.matrix_free.shifted(
    2 + 1j, time=0.04, preconditioner="woodbury", inner_rtol=0.03
)
x = shift.solve(rhs, rtol=1e-10)
```

Each central operator action applies the complete diffusion multiplier and the independent Sylvester block solves. Right-preconditioned flexible GMRES retains the actual preconditioned vectors when the inner iteration varies. Acceptance uses the relative residual of each physical right-hand side against the full correlated generator, including jump coupling. The shift records the accepted preconditioner, relative residual and iteration count per column. A failed solve can retry with the correlated preconditioner. The inner tolerance controls work per outer step.

## Scalar calibration adjoints

```python
names = ("log_shape1", "log_sigma_j", "log_lambda_q")
gradient = calibration.contour_adjoint_gradient(free=names)
product = calibration.contour_adjoint_hessian_vector([0.2, -0.1, 0.4], free=names)
fit = calibration.fit(free=names, gradient="contour-adjoint", optimizer="trust-hvp")
```

For each contour node the scalar contractions share primal and conjugate-adjoint solves. A Hessian-vector product adds a forward and a reverse directional solve and contracts the results with each requested chart direction. The objective includes quote weights, filter evidence and posterior normalization. The trust-region fit reuses the pricing context and shift caches at each parameter point.

The shared path handles grouped European payoff fields and direct observation kernels that fit the configured storage budget. Other analytically supported contracts can supply their own derivative contributions. A directed observation plan, storage constraint or rejected contour can select the existing matched directional calculation. `calibration.last_contour_adjoint` records the selected method and contour reports or fallback reason. For a fit, the final gradient report is also available in `fit.diagnostics["contour_adjoint"]`.
