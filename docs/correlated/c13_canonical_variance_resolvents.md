# Volume C.13 — Fast canonical variance resolvents, stable recurrences and shared analytical calibration

The finite model retains its two variance factors, 19 natural structural coordinates, Laguerre cutoffs and endpoint pricing conventions. This volume uses different representations for multiplication, shifted solves and exponential actions. The numerical comparisons below refer to finite operators. [C.12 direct generator and observations](c12_algebraic_laguerre_and_observations.md)

## C.13.1 — Canonical tridiagonal generator

Let $k=\beta/\alpha$, $s=\alpha/\kappa^P$, $r_n=\sqrt{n(n+k-1)}$. In the signed normalized Laguerre basis the one-factor generator is $G=-\kappa^P\operatorname{diag}(n)+(b+\kappa^P)T+csJ$. Its diagonal, superdiagonal and subdiagonal entries are
$$G_{nn}=(b+2cs)n+csk,\quad G_{n-1,n}=(b+\kappa^P+cs)r_n,\quad G_{n,n-1}=cs r_n.$$
These three arrays use $3N-2$ entries. The transform generator and the structured resolvent share the coefficient construction, including complex return arguments and intermediate density arguments.

## C.13.2 — Pivoted tridiagonal elimination

For $H=\zeta I-G$, the formal pivots are $p_0=d_0$, $p_i=d_i-l_i u_{i-1}/p_{i-1}$. Equivalently the leading principal determinants obey $\Delta_0=1$, $\Delta_1=d_0$, $\Delta_{i+1}=d_i\Delta_i-l_i u_{i-1}\Delta_{i-1}$. A zero leading minor can occur in a nonsingular matrix. The implementation factors with LAPACK GTTRF, stores the adjacent row interchanges and second superdiagonal, and reuses the factors with GTTRS for normal, transpose and conjugate-transpose solves. The cost is linear per right-hand side. The pivoted factors also give the phase and log magnitude of the determinant. A backward continued fraction gives $(H^{-1})_{00}$, with pivoted substitution available for unsafe intermediate denominators.

## C.13.3 — Lie algebra and finite boundary

With $K_+=K_-^\top$ the weighted raising operator and $(K_0)_{nn}=n+k/2$,
$$G=csK_++(b+\kappa^P+cs)K_-+(b+2cs)K_0-bkI/2.$$
The infinite representation has $[K_-,K_+]=2K_0$. At cutoff $N$, direct multiplication removes the final raising path and gives $[K_-,K_+]=2K_0-N(N+k-1)ee^\top$, where $e=e_{N-1}$. This is the boundary that appears again in the projected Möbius semigroup.

## C.13.4 — Triangular Gram factors

Let $q_n^{(k)}=\sqrt{n!/(k)_n}$ and $B_{ij}^{(\delta)}=E[\ell_i(V)V^\delta\ell_j(V)]$, with $k+\delta>0$. Multiplying two signed Laguerre generating functions and integrating against the gamma law gives
$$s^\delta\frac{\Gamma(k+\delta)}{\Gamma(k)}
(1+t)^\delta(1+u)^\delta(1-tu)^{-k-\delta}.$$
Expanding the last factor yields $B=LL^\top$ with
$$L_{nl}=s^{\delta/2}\sqrt{\Gamma(k+\delta)/\Gamma(k)}
\frac{q_n^{(k)}}{q_l^{(k+\delta)}}{\delta\choose n-l},\qquad n\ge l.$$
The normalization uses $q_{n+1}/q_n=\sqrt{(n+1)/(k+n)}$. The binomial sequence starts at one and has ratio $(\delta-n)/(n+1)$. For $\delta=1/2$ the result is $R$. For $\delta=0,1$ it recovers $I,sJ$. The factor also permits applying the diagonally scaled triangular Toeplitz operator without assembling $B$.

## C.13.5 — High-cutoff verification

Tests cover positive definiteness, the known polynomial cases, independent quadrature and high-order square-root coefficients. At $k=0.9$, $s=0.02$, the mode-255 square-root diagonal at cutoff 256 is approximately $2.87791329778$. The former generalized Gaussian quadrature loses weight in the far tail, where high-degree polynomials still contribute to this entry. The comparison driver reports the quadrature underflow and times cold matrix construction separately from repeated basis use.

## C.13.6 — Analytical shape and scale derivatives

At zero tilt let $d_{nl}=[\psi(k+\delta+l)-\psi(k+n)]/2$ and $e_{nl}=[\psi_1(k+\delta+l)-\psi_1(k+n)]/2$. Then $L_k=dL$, $L_{kk}=(d^2+e)L$ entrywise. For the Gram matrix,
$$B_k=L_kL^\top+LL_k^\top,\qquad
B_{kk}=L_{kk}L^\top+2L_kL_k^\top+LL_{kk}^\top.$$
Scale differentiation gives $B_s=\delta B/s$, $B_{ks}=\delta B_k/s$, $B_{ss}=\delta(\delta-1)B/s^2$. The digamma/trigamma shifts need only reciprocal and squared-reciprocal sums after initialization. The C.10 basis jets compose these partials with the chart's first and mixed derivatives. Moving observation quadrature has its own likelihood derivatives.

## C.13.7 — Tilted multiplication for the 19-parameter density

For $E[\ell_m V^\delta e^{-tV}\ell_n]$, set $a=1+st>0$, $\vartheta=st/a$, $K_l=k+\delta+l$. The zero-tilt binomial sequence is replaced by the coefficients of $(1+u)^\delta(1+\vartheta u)^{-K_l}$. For each column,
$$(m+1)f_{m+1,l}=[\delta-K_l\vartheta-(1+\vartheta)m]f_{m,l}
+\vartheta(\delta-K_l-m+1)f_{m-1,l},\quad f_{-1,l}=0,\ f_{0,l}=1.$$
The factor has the same $q$ ratio as C.13.4 and includes $a^{-(k+\delta)/2-l} f_{n-l,l}$. Its Gram product supplies the **inner** one-factor matrix at each given Laplace argument. The outer quadrature and its configured nodes still determine the separated finite density potential. Shape derivatives can be propagated through this recurrence. Tilt differentiation uses $\partial_t B^{(\delta)}(t)=-B^{(\delta+1)}(t)$.

## C.13.8 — Linear-time variance differentiation

For $y=D_vx$ start with $y_{N-1}=0$ and recurse
$$y_m=\sqrt{(m+1)/(k+m)}(x_{m+1}/s-y_{m+1}).$$
The transpose starts at zero and moves forward. Both support trailing batch axes. Leverage acts as $P x=L(L^\top D_vx)$, with the reverse factor order for $P^\top$. Dense $D_v,R,P$ views remain available to BLAS callers.

## C.13.9 — Displacement of the variance operators

Let $V_N=sJ_N$, $e=e_{N-1}$, $a_N=s\sqrt{N(N+k-1)}$, $r_m=R_{mN}$ and $d_m=(D_v)_{mN}$. Tridiagonal multiplication couples across one edge:
$$[V_N,R_N]=a_N(re^\top-er^\top),\qquad [V_N,D_v]=-I+a_Nde^\top.$$
Since $e^\top D_v=0$,
$$[V_N,P]+R_N=a_N[(R_Nd)e^\top-er^\top D_v].$$
In an eigenbasis of $V_N$ the first identity determines off-diagonal entries of $R_N$ by dividing the transformed commutator by $\lambda_i-\lambda_j$. Diagonal values are separate data. The defect ranks bound the commutators only. Use `Basis.boundary_columns()` for the omitted columns. `Basis.displacement_factors("R"|"D"|"P")` returns the two factors of the corresponding defect.

## C.13.10 — Independent Schur–tridiagonal resolvent

A column-major two-factor state obeys $(\zeta-j)X-G_1X-XG_2^\top=F$. With $G_2=USU^*$, put $X=YU^\top$ and $C=F\bar U$. Descending in $l$, solve
$$[(\zeta-j-S_{ll})I-G_1]Y_l=C_l+\sum_{m>l}S_{lm}Y_m.$$
The Schur basis is unitary and reusable across shifts. Each new shift needs one pivoted band factor per Schur column. Rectangular cutoffs permit exchanging the two axes. At equal cutoff, setup and each dense-transform solve are $O(N^3)$ and operator storage is $O(N^2)$. The alternative two-Schur solver uses LAPACK TRSYL, including its returned scaling factor.

## C.13.11 — Resolvent comparisons and controls

`Engine.variance_resolvent(args, method=...)` accepts `"schur"`, `"tridiagonal"` and `"auto"`. The current automatic choice uses the two-Schur implementation through a maximum one-factor cutoff of 32. Hardware, right-hand-side count and shift reuse affect the crossover. A call to `.shifted(zeta)` creates reusable factors. The solve accepts coefficient tensors shaped $(N_1,N_2,\ldots)$.

## C.13.12 — Correlated and rational corrections

Write $A=A_{\rm ind}+E$, where $E$ includes every selected correlation and separated rational-potential term. If $P=(\zeta I-A_{\rm ind})^{-1}$, $x=Pf+PEx$. Select `iteration="neumann"` for defect iteration. The default solver uses preconditioned GMRES. Acceptance checks each column of the full physical residual. Use `independent=True` for the independent reference alone. Ordinary transpose and conjugate transpose are distinct for complex tilts.

```python
import numpy as np
from joint_heston import Arguments, Engine, benchmark

engine = Engine(benchmark(), n=(8, 12))
args = Arguments(z=20j, omega=0.4)
plan = engine.variance_resolvent(args, method="tridiagonal")
solver = plan.shifted(150 + 200j)
rhs = np.ones(engine.variance_shape)
value = solver.solve(rhs)
adjoint = solver.solve(rhs, adjoint=True)
print(solver.last_iterations, solver.last_relative_residuals)
```

## C.13.13 — Möbius endpoint kernel in quadratic work

Let $F_{ab}$ be the end-by-start normalized coefficients of $(1-Qt+Pu-Ztu)^{-k}$ and put $w_b=\sqrt{b/(k+b-1)}$. Differentiation in $u$ gives
$$F_{a+1,b}=Qw_bF_{a+1,b-1}+\sqrt{(k+a)/(a+1)}[Zw_bF_{a,b-1}-PF_{a,b}].$$
The two axes follow by multiplying by $Q\sqrt{(k+b)/(b+1)}$ or $-P\sqrt{(k+a)/(a+1)}$. The implementation seeds the marginal transform directly and visits independent anti-diagonals. `endpoint_kernel` returns the backward matrix $K_{ba}=F_{ab}$, matching its action on terminal functions. `start_modes` can request an extra starting row. The balanced streamed factorization in C.12 remains useful for applying a single terminal direction.

## C.13.14 — Rank-one boundary completion

For the projected continuum kernel $K_N$ and finite exponential $E_N$, the omitted row is $r_N(t)^\top=K_{N+1,N}(t)[N,:]$. With $g_N=(b+\kappa^P+cs)\sqrt{N(N+k-1)}$,
$$K'_N=G_N K_N+g_N e_{N-1}r_N^\top,\quad
E_N=K_N-\int_0^t e^{(t-s)G_N}g_N e_{N-1}r_N(s)^\top\,ds.$$
`endpoint_boundary_correction` evaluates the integral with adaptive quadrature and a sparse one-factor exponential action. Two independent tensor axes have two boundary edges whose union contains $N_1+N_2-1$ states. `canonical.endpoint_completion(z,t,X,boundary_integral=True)` applies the two corrected factors before extracting the correlated response. The C.5 shape and boundary conditions still apply to the four-dimensional symplectic reference.

## C.13.15 — Banded Gaussian boundary problem

For half-line Gaussian–Laguerre coefficients use $p=h(\sigma^2 h/2-\mu)$, $q=h(\sigma^2 h/2+\mu)$, $b_0=h\sigma\phi(\mu/\sigma)$. Anchor $c_0$ at the truncated Gaussian Laplace transform at $h/2$, impose provisional $c_L=0$, and solve the following equations for $n=1,\ldots,L-1$:
$$(n+1)c_{n+1}=(3n+1+p)c_n+(1-3n+q)c_{n-1}+(n-1)c_{n-2}.$$
The system has two lower bands and one upper band. Pivoted band LU also gives the transfer column $A_L^{-1}e_{L-1}$. Since $|c_L|\le\Phi(\mu/\sigma)$, the prefix truncation error is bounded in exact arithmetic by $L\Phi(\mu/\sigma)\|\Pi_{K-1}A_L^{-1}e_{L-1}\|_\infty$. The unused seed defect $|c_1-(1+p)c_0+b_0|$, iterative refinement and prefix changes on doubling $L$ check other failure modes.

## C.13.16 — Selecting the Gaussian mark calculation

`gaussian_banded_half(count,h,mu,sigma,...)` returns a positive-half-line coefficient array and diagnostics, or raises on failure. The negative half uses $-\mu$ with the appropriate derivative signs. `jump_method="banded"` uses the guarded recurrence with cached real integration as fallback. `jump_method="real"` selects the cached real rule directly for repeated evaluations of the integrated law. The pricing default remains the configured Hermite mark projection for comparability with earlier finite calculations. Each calibration uses the same law in the objective and sensitivities.

## C.13.17 — Shared Gaussian coefficient derivatives

For the fixed boundary system $Ac=b$, reuse the value factors for
$$Ac_i=b_i-A_i c,\qquad Ac_{ij}=b_{ij}-A_{ij}c-A_i c_j-A_j c_i.$$
The six columns contain value, mean and scale derivatives and their three second partials. The transfer vector is differentiated with the same factors. Bounding the omitted derivative coefficients by Gaussian score integrals gives derivative-specific tail controls. The diagnostics scale each derivative by $\sigma^{\text{order}}$. These are computed truncation and roundoff diagnostics in floating point. Strongly displaced, narrow marks can fail the guards.

## C.13.18 — Shared analytical contour propagation

For $R=(\zeta I-\tau G)^{-1}$, solve $Y_0=RB$ followed by
$$Y_\alpha=R\left(B_\alpha+\tau\sum_{0<\beta\le\alpha}
{\alpha\choose\beta}G_\beta Y_{\alpha-\beta}\right).$$
The same factors apply to all terminal columns, mixed orders and parameter-dependent affine source terms. `joint_heston.numerics.structured_exponential.contour_derivatives` accepts ordinary derivative arrays keyed by multi-index. Error estimates propagate through the same multiplicities. The full-kernel comparison constructs the value, two first derivatives and one mixed derivative with identical Hermite marks and tests all four against augmented Taylor propagation. The nested contour independently refines its node count.

## C.13.19 — Hessian-vector products in calibration coordinates

`JointCalibration.hessian_vector(d, P=None, free=names)` returns the observed Hessian of the configured finite loss applied to a vector ordered as `names`. Each component uses one mixed jet $(i,d)$ including chart curvature, quote residuals and likelihood normalization. For an eligible full return kernel, one contour hierarchy per distinct duration contains $Y_0,Y_d$ and $(Y_i,Y_{id})$ for every selected coordinate. For European quotes, a hierarchy per numeraire and maturity propagates a column for each normalized payoff with its own affine anchor source. Static and concurrent quotes share these coefficients across strikes, spots and cash amounts. The analytical Jacobian used by the optimizer follows the same grouping with $1+p$ components for $p$ free coordinates. An HVP needs $2+2p$ components. When the full observed Hessian is requested, each lower-triangular row uses one common-direction hierarchy, so at most $2+2p$ fields are propagated together per terminal column. Parameter and moving variance basis derivatives are shared across the physical and pricing generators.

Full-kernel batching requires storage for the live components at all selected durations and a contour-capable generator. Automatic filtering uses this batching when all durations repeat and fit the configured entry budget. Other observation plans use their usual per-direction execution. Automatic pricing counts reachable derivative directions as well as normalized payoff columns when deciding whether to reuse contour factors. Pricing then applies the usual enclosure and convergence checks. `fit(optimizer="trust-hvp", gradient="analytic")` supplies these products to the bounded trust-region optimizer and retains the pricing context for repeated products at the same point.

## C.13.20 — Computational path

The basis recurrence feeds pricing, filtering and calibration. The matrix-free direct solver links each Cayley frequency to a C.13 Sylvester variance solve. Let $D_k=\zeta I-\tau[A(z_k)+j_k I]$. The central Woodbury equation for a variance vector $v$ has action
$$v+\sum_k |\widehat q_k|^2 D_k^{-1}(\tau A_2v).$$
C.13 approximated the weighted sum of variance-block inverses in its initial preconditioner by reciprocal block diagonals. C.14 applies each independent Sylvester inverse to the full vector $\tau A_2v$ in the central iteration. It uses the one-factor products for $A_2$ and a default central relative tolerance of 0.03. Right-preconditioned flexible GMRES stores the preconditioned directions and checks each column against the full shifted generator, including diffusion, off-diagonal jumps and variance correlation. If the independent Woodbury preconditioner fails, the solver retries using the correlated-block central operator. On a matrix-free shift, `preconditioner="independent"` selects the uncoupled blocks alone, `inner_rtol` sets the central tolerance, and `fallback=False` restricts a comparison to the selected preconditioner. The outer solve tolerance is set separately by `solve(rhs, rtol=...)`.

Use `propagation="matrix_free_contour"` for shared contour actions or `propagation="matrix_free_krylov"` for shift-and-invert propagation. Pass these settings to the two-sided direct pricer or return filter. The ordinary `contour` and `krylov` choices switch to one-factor storage when the estimated assembled log and inverse blocks exceed the 32 MiB selection threshold. Automatic propagation keeps using Taylor or the raw action above its assembled-contour budget. Explicit matrix-free modes also work at small cutoffs for equivalence checks. For a single shift use `generator.canonical.shifted(zeta, time, adjoint, method="matrix_free").solve(rhs)`.

The arrays avoided at a single shift include $d$ complex inverses of size $n\times n$ and the dense central $n\times n$ factorization. Storage still includes the projected log jump, one-factor Schur or tridiagonal data, active Krylov vectors and input/output columns. The contour numerical-range test bounds products of one-factor Hermitian matrices. If its initial enclosure is too wide, it applies the quadratic inequality $2\operatorname{Re}(u^*v)\leq r\lVert u\rVert^2+\lVert v\rVert^2/r$ to each correlated tensor product, then interpolates upper bounds on the support function. The contour, residual and adjoint acceptance tests use the same tolerances as the assembled solver.

## C.13.21 — Reproducing the finite comparisons

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.spectral.variance_multiplication
python -m benchmarks.spectral.gaussian_banded_recurrence
python -m benchmarks.spectral.variance_resolvents
python -m benchmarks.calibration.synthetic_market --panel conditional --holdout-refinement 4 12
python -m benchmarks.calibration.synthetic_market --panel latent --backend taylor
python -m pytest -q
```

The drivers write results to standard output. The main driver accepts `--case resolvents`, `endpoint`, `kernels`, `calibration` or `woodbury`. The Woodbury comparison measures both shift backends at a moderate cutoff and checks a larger solve against the native tensor residual. For timing comparisons, match the cutoffs, hardware, setup costs and number of right-hand sides. The variance solve uses $z=20i$, $\omega=1$ and $\zeta=150+200i$. Larger sizes are checked by their full residual, avoiding a dense reference allocation. The derivative kernel uses one maturity and one natural-direction pair. The optimizer and Hessian-vector tests use synthetic data.

The calibration driver simulates a seeded P-measure price and variance path at eight Euler substeps per trading day. Independent Gaussian quote errors are added to puts priced under Q. Both panels estimate all 19 chart coordinates from a perturbed start within reported local bounds. In the conditional panel the pricer receives each quoted variance state. In the latent panel the initial variance is known and later states are integrated out of the joint return and quote likelihood. The held-out latent quote is scored by differencing the final joint and return-only log evidence on the held-out day. The driver emits the generating and fitted parameters, projected gradient, active bounds, empirical information conditioning and filter status. The optimizer stopping message and the projected-gradient acceptance check are reported separately. A fit can reduce the loss and still fail stationarity or give signed finite posterior moments.

## C.13.22 — Scope of the evidence

The square-root operator and its structural derivatives have independently checkable coefficients. The canonical resolvent retains the full finite generator and checks the result after preconditioning. The shared contour and directional Hessian use the calibration's actual terminal and observation conventions. The seed, bounds, observation dates and supplied state information affect parameter recovery. The reported fit measures one finite discretization. Held-out repricing at higher cutoffs can reveal a larger change than switching exponential backends at the fitted cutoff. The sign of filtered moments and the condition of the empirical information matrix must be interpreted alongside optimizer convergence.
