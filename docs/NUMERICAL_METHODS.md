# Direct pricing and spectral propagation

## Direct European pricing

For log-moneyness $x=\log(S/K)$, `DirectEuropean` normalizes the put by its strike. The undiscounted risk-neutral generator acts on the log-price and the two variance coordinates.

$$\mathcal A_Q=\mathcal L_V^Q+(r-q-\chi_J^Q)\partial_x+\tfrac12(v_1+v_2+2a\sqrt{v_1v_2})(\partial_{xx}-\partial_x)+\sum_j\Sigma_{XV_j}\partial_{xv_j}+\lambda_Q(\mathbb E[T_Y]-I).$$

The two signed gamma-weight Laguerre bases in variance remain unchanged. On log-moneyness use the orthonormal functions sqrt(h) exp(-h|x|/2) L_n(h|x|) supported on each half-line, with a single linear constraint equating the left and right boundary values. If Qc is an orthonormal basis for this constrained subspace, the first derivative matrix is Qc^T D_raw Qc and the weak second derivative is -(D_raw Qc)^T(D_raw Qc). The weak second derivative equals the squared first derivative minus a rank-one boundary term. Each translation has triangular Toeplitz same-side blocks and a Hankel crossing block. By default, the library integrates their coefficient sequences at the configured Gauss–Hermite nodes and assembles the matrix once. The optional real and contour methods integrate the continuous Gaussian jump law. [Laguerre algebra and Gaussian derivatives](derivations/c12_algebraic_laguerre_and_observations.md).

For g(x)=(1-exp(x))^+, a smooth analytical reference a(x)=E[g(x+Ya)] uses an independent auxiliary Gaussian Ya with variance sa^2 and mean -sa^2/2. This is a numerical reference only, not a new source of market randomness. Then w=P_t g-a obeys

$$w'=\mathcal A_Q w+\mathcal A_Q a,\qquad w(0)=g-a.$$

All reference derivatives and its Gaussian jump convolution are analytic. In particular a''-a' is a Gaussian density. Its projected defect is a sum of separable terms, since the reference has no variance dependence. The residual has localized tails, unlike the put payoff itself. The alternative anchor_sigma=0 uses the intrinsic payoff with its distributional delta source. At time zero the API returns the exact payoff. The homogeneous plus constant-forcing system is propagated by one augmented matrix-exponential action. Calls follow by exact put-call parity. No additional positive or negative stock moment beyond that needed for the original Q stock model is used by the reference subtraction.

```python
from joint_heston import benchmark, Engine, DirectEuropean, refine_surface

p = benchmark()
solver = DirectEuropean(
    Engine(p, n=8), log_modes=40, log_scale=6, jump_nodes=64, source_nodes=128
)
for K in [85, 95, 100, 105, 115]:
    print(K, solver.price(100, K, 0.15, (0.028, 0.018)).value)
# One propagation for all five strikes, cached within the solver at that maturity.
report = refine_surface(
    p,
    100,
    [85, 95, 100, 105, 115],
    0.15,
    (0.028, 0.018),
    levels=((8, 24), (8, 32), (12, 32)),
)
print(report.status, report.history)
```

## Propagation and memory

- The real generator groups terms with exactly equal log-price factors and combines variance terms that share a second factor. Adjoint and multi-column actions use the same groups. For variance planes of at most 64 coefficients, a multi-term group can use one small variance matrix. Larger variance planes retain separable contractions.
- Ordinary real generators use an explicit finite matrix through dimension 384. Taylor propagation uses an explicit block matrix through 768 active dimensions, including affine source coordinates where applicable. Above the threshold both use matrix-free actions. The existing stiff killed-domain solver retains its specialized exponential. The Taylor reachability calculation accounts for nonzero initial derivatives and operator couplings.
- The rational density projection is assembled lazily for intermediate weights through N=24. A 576-by-576 real matrix occupies 2.53 MiB and is shared across transform arguments on that engine. Higher cutoffs use the separable quadrature terms. Ordinary endpoint transforms bypass the density projection.
- European structural Hessians share coefficients by payoff, call or put kind and maturity within each chart-direction pair. Evaluation at each spot, strike and variance state preserves its scale and numeraire. Gamma quadrature derivatives, split log-space quadrature, Gaussian jump moments and repeated optimizer requests use bounded caches with exact keys.
- The complete return kernel still contains N⁴(2M−1) entries. At N12/M32 the output alone occupies 9.97 MiB in real double precision. A directed filter propagates one posterior column, using N²(2M−1) propagated entries per direction. The compressed filter streams terminal columns and stores the matrices for the observed returns.
