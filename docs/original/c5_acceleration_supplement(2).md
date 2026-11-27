# Double Heston with cross-factor correlation
## Volume C.5.A — Reduced correlation response and numerical acceleration

**Scope.** Implementation supplement to C.5.11, not a replacement for C.5 or C.4. Uses the signed orthonormal Laguerre basis of IV.3 and the all-shape affine reference C.5.5a. The exact continuum identity is retained; the reduced response is a numerical approximation. All durations are years. The experiments use short Fourier schedules; no general branch-continuation implementation, filtering acceleration or continuum rank theorem is claimed.

### 1. Stationary balance without pre-history (C.5.A.1)

Let $P_{mn}$ be the stationary expectation of the tensor basis function, $\Lambda_{mn}=m\kappa_1+n\kappa_2$, and $\mathsf P_j$ the signed derivative insertion matrix $R_j\partial_j$ of C.5.11b. Since at $z=0$ the generator on backward coefficient matrices is $-\Lambda\odot X+b\sigma_1\sigma_2\mathsf P_1 X\mathsf P_2^T$, the forward coefficient balance is

$$0=-\Lambda\odot P+b\sigma_1\sigma_2\mathsf P_1^T P\mathsf P_2.$$

Each marginal remains gamma: $P_{00}=1$ and $P_{m0}=P_{0n}=0$ for positive indices. Write $P=e_0e_0^T+Q$ with $Q$ restricted to mixed modes. For $c_b=b\sigma_1\sigma_2$, define $\mathcal B Q=(\mathsf P_1^T Q\mathsf P_2)_{m,n\ge1}/\Lambda_{mn}$. Solve

$$(I-c_b\mathcal B)Q=c_b\mathcal B(e_0e_0^T).$$

The right-hand notation uses the same mixed-mode extraction on the constant matrix. GMRES applies the preconditioned operator without constructing a Kronecker matrix. This is the exact finite-dimensional stationary equation, assuming nonsingularity of the mixed block. Check the residual and marginal constraints. The finite stationary coefficients are not guaranteed to define a positive density. No unconditional GMRES convergence claim is made. Cache by structural parameters, $N$, and $b$ only. At $b=0$ use product gamma exactly. The stationary solve is independent of frequency, schedule, $a,c_{12},c_{21}$.

### 2. Affine reference and response (C.5.A.2)

The exact independent solution is represented by the normalized Volume I chronological products $M_j$, $D_j=B_j/F_j$, $G_j=F_j-s_j B_j$. Its signed spectral vector is

$$x_{j,n}=G_j^{-k_j}\sqrt{(k_j)_n/n!}\left(\frac{s_jD_j}{1-s_jD_j}\right)^n.$$

This follows from C.5.11b's generating function. For a stationary coefficient array $P$, the projected affine average is $x_1^T P x_2$ (bilinear, not a Hermitian inner product). Use continuous log branches as in I.5.3a. The prototype uses local branches only. Known independent drift/jump multipliers can be restored outside both terms; omitted in the benchmark.

Let $G_N$ be the independent finite generator and $E_N$ the four-direction perturbation. For the finite independent evolution $g_N$ and the difference $W_N=H_N-g_N$,

$$g_N'=G_Ng_N,\quad W_N'=(G_N+E_N)W_N+E_Ng_N,\quad(g_N,W_N)(0)=(e_0e_0^T,0).$$

Here matrices are flattened when interpreted as vectors. This is an exact finite-system identity on each segment, concatenated in backward schedule order. A rank-one finite independent evolution generates a source of rank at most two: the four terms share only the two factor vectors $R_jx_j,\mathsf P_jx_j$. The continuum affine source of C.5.5a is rank one; projection leakage is the reason the two sources can differ. The algorithm below propagates the finite reduced source, not the analytic projected continuum source. Adding the analytic affine projection back improves independence accuracy, but is not itself an exact finite Galerkin identity unless finite independent leakage vanishes.

### 3. Offline tensor reduction (C.5.A.3)

Construct real orthonormal factor bases $U,V\in\mathbb R^{N\times r}$ from SVDs of concatenated real and imaginary parts of normalized correction snapshots, including affine factor snapshots; force $e_0$ into each basis. For the left basis use correction matrices, for the right use their transposes. Train once for fixed factor parameters and cutoff; the tested training used 12 snapshots at Fourier frequencies 4,12,24 and durations 2.5,5,7.5,10 trading days, with $\epsilon=(.15,.10,-.05,.08)$. Do not call this an online adaptive rank integrator. Training needs full finite reference solutions and costs about 1.68–1.81 seconds on the test machine; new structural calibrations may require retraining.

Compress every single-factor operator by $U^TAU$ or $V^TBV$. If $X=UZV^T$, then $U^T(AXB^T)V=(U^TAU)Z(V^TBV)^T$. Evolve the two reduced matrices using the triangular system of §2 with reduced generators $G_r,E_r$, and return

$$\widehat\Psi=x_1^TPx_2+\langle U^TPV,W_r\rangle_{\rm bilinear}.$$

This preserves the affine baseline and avoids subtractive cancellation in computing the response. It handles all four directions and piecewise schedules. At independence the response is zero. For $r\le8$ the prototype uses an explicit small augmented matrix; for $r>8$ it uses the tensor action and its adjoint in `expm_multiply`. The latter avoids $O(r^4)$ augmented operator storage and uses $O(r^3)$ arithmetic per dense-factor action. Reduced response state has $r^2$ entries; the two augmented states have $2r^2$, versus $N^2$ for the unaugmented full state. This is not total process memory: basis, projected operators, training data, stationary array and workspaces incur additional storage. Online time includes affine evaluation and projection of the cached stationary array, but not training or stationary solve.

### 4. Error control (C.5.A.4)

For the finite block generator $\mathcal A_N=\left[\begin{smallmatrix}G_N&0\\E_N&G_N+E_N\end{smallmatrix}\right]$, lift the reduced pair by $\mathcal Q=\mathrm{diag}(V\otimes U,V\otimes U)$ (column-major convention). Its full-space residual is $(\mathcal Q\mathcal Q^*-I)\mathcal A_N\mathcal Q y_r$. The variation-of-constants bound C.5.11d applies to the augmented pair with its own logarithmic-norm upper bound. Add independent finite-to-analytic affine leakage and stationary-solve errors to a scalar error bound. This gives a possible finite-dimensional certificate; the supplied prototype does not evaluate or certify the integrated residual. A cheap empirical alternative is nested rank comparison with a full fallback; a small difference between two ranks is not a proof of accuracy. For the full process also control $N$ separately, branch continuation, transform domain and time propagation. No dimension-independent bound for the nonlinear response has been proved.

### 5. Benchmarks (C.5.A.5)

Use C.5.10d structural parameters $\kappa=(3,35)$, $\sigma=(.30,.85)$, $\rho=(-.55,-.45)$ and four shape pairs, holding $s$ fixed. $N=64$ per factor. No jumps or drift. All tested Brownian correlation matrices are positive definite. Five held-out queries per shape:

| ID | Schedule (trading days, Fourier frequency) | Correlation vector |
|---|---|---|
| one5 | (5,8) | (.15,.10,-.05,.08) |
| one7 | (7,18) | same |
| gap | (3,10),(5,0),(2,-14) | same |
| changed | (5,8) | (-.12,-.15,.09,-.04) |
| stress | (15,32) | (.25,.25,-.12,.16) |

120 reduced comparisons; 12 stationary comparisons. Timings measured single-threaded, not hardware-independent. Full online baseline uses matrix-free C.4 Galerkin propagation with stationary array cached, so the compression timings do not include burn-in savings. Training is separately recorded. Full and reduced online queries are timed once in the hybrid run, stationary GMRES uses minimum of two timings and pre-history uses one. Results were saved after each completed shape; final fourth-shape run combined with first three.

| r | Median online speedup | Worst absolute CF difference | Worst relative conditional-response error |
|---:|---:|---:|---:|
| 4 | 205 | 3.07e-5 | 4.63e-2 |
| 6 | 194 | 1.08e-6 | 6.05e-3 |
| 8 | 91 | 1.00e-7 | 2.71e-3 |
| 10 | 15 | 6.67e-8 | 2.49e-3 |
| 12 | 13 | 9.20e-9 | 1.05e-3 |
| 16 | 8.5 | 2.96e-10 | 3.62e-4 |

The conditional-response norm compares the lifted reduced response with the full finite state minus the projected analytic affine state. Scalar accuracy is much greater than conditional-state accuracy. Do not infer filter accuracy. Optimal SVD rank of the finite correction is at most 12 at relative 1e-10 over these queries; this does not mean a fixed rank-12 reduced trial space gives 1e-10 relative error. At $r=8$ non-stress scalar error is at most 2.88e-9; $r=12$ gives 1.48e-11. GMRES vs prehistory difference is at most 1.72e-13 in coefficient norm, residual at most 6.43e-12; measured stationary speedups 696–1327x, median 1138x. Do not multiply stationary and online speedups: they are different costs.

### 6. Spectral cutoff still dominates (C.5.A.6)

Full reference changes from N=64 to N=96, no compression:

| shapes | one5 | stress |
|---|---:|---:|
| (.5,.5) | 3.72e-8 | 5.84e-6 |
| (.25,.75) | 8.09e-8 | 1.26e-5 |

These are cutoff differences, not continuum error bounds. The stress test illustrates why rank compression cannot replace spectral convergence. Increase $N$ or develop a boundary-compatible enriched basis (C.5.11e), train at the new cutoff, and compare cutoff and rank errors separately. The full-model uniform compression theorem and improved small-shape spectral convergence remain open.

### 7. Implementation recommendations

Use direct stationary solve and cache by $b$; keep original analytical transform at independence; use C.1/C.5.8 for exact local score/Hessian checks; reuse trained factor bases for repeated schedules at fixed structural parameters; rank 8 is a fast candidate, 12–16 higher precision candidates, not universal guarantees. Use a nested-rank diagnostic and full finite fallback, then verify $N$ convergence. For long schedules and arbitrary real tilts implement the branch and domain checks from I and C.5 before production. Full likelihood, structural-calibration acceleration, adaptive residual enrichment and Sp(4) critical-reference compression are separate next tests. This implementation uses the all-shape affine reference rather than evolving the Sp(4) boundary load directly.

**Reproducibility.** `c5_acceleration.py`, `correlated_rebuild.py`, `c5_acceleration_results.csv`, `c5_stationary_speed.csv`, `c5_full_response_ranks.csv`, `c5_cutoff_check.csv`. No existing volumes changed.
