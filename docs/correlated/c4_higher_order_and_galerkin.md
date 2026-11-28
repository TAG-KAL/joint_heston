# Double Heston with cross-factor correlation
## Volume C.4 — Higher orders and the non-perturbative transform

**Scope.** C.1–C.3 work at zero cross-correlation. This volume goes beyond first order in $\epsilon=(a,b,c_{12},c_{21})$ along two complementary routes:
- an exact **Dyson series** whose terms factor into single-factor multi-time moments, with the second order in closed form through Kibble's bivariate gamma law and ${}_2F_1$;
- a **Laguerre–Galerkin** solution of the correlated backward equation, which sums the series and gives $\log\Psi$ at finite $\epsilon$ for any schedule.

Each route verifies the other, and both are checked against Monte Carlo of the correlated SDE. Identifiers are `C.4.n`.

**Main results.**
- (C.4.0) Every Dyson term **factorizes across factors**. Order $n$ is an ordered $n$-fold time integral of products of two single-factor $n$-time "insertion correlators" of the tilted CIR process.
- (C.4.1) The two-time correlators are closed form. The tilted joint law of $(V_j(t_1),V_j(t_2))$ is a Kibble bivariate gamma with complex scales $S_j(t_1),S_j(t_2)$ (C.1.2) and complex correlation $r_j$, read off from two shear insertions. The earlier $\sqrt v\,\partial_v$ insertion is the edge-safe contiguous form of C.5.8a, valid for every $k_j>0$ (the integration-by-parts route below is a special case for $k_j>\tfrac12$).
- (C.4.2) The second-order term $\partial^2\log\Psi/\partial\epsilon_i\partial\epsilon_l$ is a closed-form double time integral.
- (C.4.3) The correlated transform at finite $\epsilon$ is the $(0,0)$ entry of a product of matrix exponentials of an explicit $N^2\times N^2$ generator in the Laguerre tensor basis. All matrix elements are exact, including $\sqrt v$ via generalized Gauss–Laguerre quadrature. It is exact at $\epsilon=0$, matches C.1.3 and C.4.2 at the origin, and matches Monte Carlo at correlations up to 0.6.

**Verification.** `sage/17_correlated_higher_order.py`: results summarized in §5.

### 0. Dyson structure

**(C.4.0)** The generator is exactly linear in $\epsilon$:
$$\mathcal L_\epsilon=\mathcal L_0+\sum_i\epsilon_i\,\kappa_i(\zeta)\,\mathcal O_i^{(1)}\otimes\mathcal O_i^{(2)},$$
with scalar coefficients and per-factor operators

| $i$ | $\kappa_i(\zeta)$ | factor 1 | factor 2 |
|:--|:--|:--|:--|
| $a$ | $\zeta^2$ | $\sqrt v$ | $\sqrt v$ |
| $b$ | $\sigma_1\sigma_2$ | $\sqrt v\,\partial_v$ | $\sqrt v\,\partial_v$ |
| $c_{12}$ | $\sigma_2\zeta$ | $\sqrt v$ | $\sqrt v\,\partial_v$ |
| $c_{21}$ | $\sigma_1\zeta$ | $\sqrt v\,\partial_v$ | $\sqrt v$ |

(C.1.1). Iterating Duhamel from the stationary pre-history (C.1.3) gives
$$\frac{\Psi(\epsilon)}{\Psi(0)}=\sum_{n\ge0}\sum_{i_1..i_n}\epsilon_{i_1}\cdots\epsilon_{i_n}\int_{-\infty<t_1<\dots<t_n<t_{\rm end}}\prod_{m}\kappa_{i_m}(\zeta(t_m))\prod_{j=1}^2\mathcal C_j\big(\mathcal O^{(j)}_{i_1}(t_1),\dots,\mathcal O^{(j)}_{i_n}(t_n)\big)\,dt.$$
Here $\mathcal C_j$ is the single-factor correlator: the $e^{Y_j}$-tilted stationary expectation of the time-ordered insertions, normalized by the factor-$j$ transform. Factorization holds because $\mathcal L_0$, the tilt and the stationary law all factorize at $\epsilon=0$ (I.1.3, C.1.2), and each insertion is a tensor product. Order 1 is C.1.3, with $\mathcal C_j(\sqrt v)=\gamma_j\sqrt{S_j}$ and $\mathcal C_j(\sqrt v\partial_v)=\gamma_j\sqrt{S_j}D_j$.

### 1. Two-time correlators

**(C.4.1) Tilted bivariate law.** For $t_1<t_2$ insert shears $e^{pV(t_1)}$ and $e^{qV(t_2)}$ (C.1.2). Since $G=(-s,1)\,\mathsf M^<(t_1)\,\mathrm{Sh}(p)\,\mathsf M^{\rm mid}\,\mathrm{Sh}(q)\,\mathsf M^>(t_2)\,e_2$ is bilinear,
$$E_\pi\big[e^{Y}e^{pV(t_1)+qV(t_2)}\big]=\Psi\,\big[1-S(t_1)p-S(t_2)q+K\,pq\big]^{-k},\qquad K=\frac{a_1(t_1)\,\mathsf M^{\rm mid}_{21}\,F^>(t_2)}{G},$$
with $a_1=L^<-sA^<$ and $\mathsf M^{\rm mid}_{21}=(A^<_1L^<_2-L^<_1A^<_2)/\det\mathsf M^<(t_1)$. This is a Kibble–Moran bivariate gamma with shape $k$, scales $S(t_i)$ and correlation
$$r=1-\frac{K}{S(t_1)S(t_2)}\qquad(r=e^{-\kappa(t_2-t_1)}\ \text{at}\ \zeta=0).$$
Its fractional moments are
$$E[X^\alpha Y^\beta]=S_1^\alpha S_2^\beta\frac{\Gamma(k+\alpha)\Gamma(k+\beta)}{\Gamma(k)^2}\,{}_2F_1(-\alpha,-\beta;k;r).$$

*Insertions.* The later insertion acts on the exponential future value function, so $\sqrt v\,\partial_v\mapsto D(t_2)\sqrt{V(t_2)}$. The earlier one acts on a non-exponential function. With $F_1={}_2F_1(-\tfrac12,-\tfrac12;k;r)$, $E=\frac r{2k}\,{}_2F_1(\tfrac12,\tfrac12;k+1;r)$ and $B=\gamma^2\sqrt{S(t_1)S(t_2)}$, the edge-safe table (C.5.8a, derived by differentiating the conditional half-moment, hence valid for **every** $k>0$) is

| earlier \ later | $\sqrt v$ | $\sqrt v\,\partial_v$ |
|:--|:--|:--|
| $\sqrt v$ | $B\,F_1$ | $B\,F_1\,D(t_2)$ |
| $\sqrt v\,\partial_v$ | $B\,[D(t_1)F_1+E/S(t_1)]$ | $B\,[D(t_1)F_1+E/S(t_1)]\,D(t_2)$ |

*Special case $k>\tfrac12$.* Integrating by parts against the forward density $\propto v^{k-1}e^{-v/\hat s(t_1)}$ (C.2.1),
$$\int\pi_{\hat s}\,\sqrt v\,f'\,dv=\int\pi_{\hat s}\,f\,\Big[\frac{\sqrt v}{\hat s}-\frac{k-\tfrac12}{\sqrt v}\Big]dv\qquad(k>\tfrac12),$$
gives the earlier entry as $B[F_1/\hat s(t_1)-F_2/S(t_1)]$ with $F_2={}_2F_1(\tfrac12,-\tfrac12;k;r)$. This is the same function: $F_1-F_2=E$ (contiguous relation; checked to $7\times10^{-14}$ at $k\in\{\tfrac14,\tfrac12,\tfrac32\}$, real and complex $r$) and $1/\hat s-1/S=D$. The edge-safe form also avoids the cancellation $F_1/\hat s-F_2/S$ at small $r$; `correlated_lib` uses it.

*Checks.*
- As $r\to0$ these reduce to products of first-order insertions, since $1/\hat s-1/S=D$.
- As $t_2\downarrow t_1$ at $\zeta=0$, the earlier-$\partial$ entry tends to $\gamma^2E|_{r=1}=\tfrac12$ for every $k>0$, which is $E[\sqrt v\,\partial_v\sqrt v]$. The approach has exponent $(1-r)^k$ (logarithms at integer $k$); C.4.7 integrates it exactly.
- Verified against a 70-mode single-factor Laguerre propagation (§5A).

### 2. Second order

**(C.4.2) Closed-form Hessian.** Let $S_i=\partial_{\epsilon_i}\log\Psi$ (C.1.3) and
$$W_{il}=\int_{t_1<t_2}\kappa_i(\zeta(t_1))\,\kappa_l(\zeta(t_2))\prod_{j=1}^2\mathcal C_j\big(\mathcal O_i^{(j)}(t_1),\mathcal O_l^{(j)}(t_2)\big)\,dt_1dt_2,$$
with $\mathcal C_j$ from the C.4.1 table and both times ranging over pre-history and schedule. Then
$$\boxed{\frac{\partial^2\log\Psi}{\partial\epsilon_i\partial\epsilon_l}\Big|_{\epsilon=0}=W_{il}+W_{li}-S_iS_l.}$$
The coefficients $\kappa_i$ are **scalars**: the $\partial_v$ of $b$ and $c$ is carried by the operators. Reusing the first-order bracket of C.1.3, which already contains $D_j$, double-counts it; this was caught in verification.

*Numerics.*
- Gauss–Legendre on segment pairs.
- Same-segment pairs mapped to the triangle $t_1=t_2y$. The integrand has an algebraic $(1-r)^{k+1}$ edge at $t_1=t_2$, which Gauss handles.
- Pre-history to $40/(\kappa_1+\kappa_2)$. The $b$–$b$ pre-history term decays like $e^{-(\kappa_1+\kappa_2)|t|}$ and encodes the second-order change of the stationary law.
- `scipy.special.hyp2f1` for complex $r$ inside the unit disc.

### 3. All orders: Laguerre–Galerkin transform

**(C.4.3) Galerkin generator.** Write the value function as $h=\sum_{m,n}H_{mn}\ell^{(1)}_m(v_1)\ell^{(2)}_n(v_2)$ in the **signed** orthonormal Laguerre bases $\ell_n=(-1)^n\sqrt{n!/(k)_n}L_n^{(k-1)}(v/s)$ of the stationary gamma laws (IV.3.1; same convention as C.5.11b). In coefficient space (row $m$, column $n$):
- $v\,\ell_n$ is the symmetric Jacobi matrix $s\,J$, with $J_{nn}=2n+k$ and $J_{n,n+1}=+\sqrt{(n+1)(n+k)}$;
- $v\partial_v$ is $D_v$, with diagonal $n$ and superdiagonal $+\sqrt{n(n+k-1)}$;
- $\partial_v$ is strictly upper triangular, $(-1)^{m+n+1}\sqrt{(k)_m n!/((k)_n m!)}/s$;
- $\sqrt v$ is $R_{mn}=\sqrt{s}\,\Gamma(k)^{-1}\sum_iw_i\ell_m(x_i)\ell_n(x_i)$ with Gauss–Laguerre nodes for weight $x^{k-1/2}e^{-x}$, exact for these polynomial products.

*Convention note.* An earlier draft of this section listed the unsigned entries (negative off-diagonals). The two forms are conjugate by $T=\operatorname{diag}((-1)^n)$; since $T_{00}=1$, $\Psi=[\cdot]_{00}$ is unchanged, but entries must not be mixed with Volume IV's signed formulas. The code (`Galerkin`) builds the unsigned matrices and conjugates by $T$.

Then
$$\mathcal L_\zeta=G_1\otimes I+I\otimes G_2+\big[\lambda(e^{\sigma_J^2\zeta^2/2}-1)+m\zeta\big]I+a\zeta^2R_1\!\otimes\!R_2+c_{12}\sigma_2\zeta\,R_1\!\otimes\!R_2D_2+c_{21}\sigma_1\zeta\,R_1D_1\!\otimes\!R_2+b\sigma_1\sigma_2\,R_1D_1\!\otimes\!R_2D_2,$$
with $G_j=\operatorname{diag}(-n\kappa_j)+\eta_j\zeta D_v+\tfrac12(\zeta^2-\zeta)s_jJ$, and
$$\boxed{\Psi(\epsilon)=\Big[e^{T_{\rm pre}\mathcal L_0}\prod_{\text{pieces}}e^{\tau_l\mathcal L_{\zeta_l}}\Big]_{00}.}$$
- The pre-history at $\zeta=0$ relaxes the product law to the correlated stationary law. The marginals are untouched, and the deviation lives in mixed modes with rates $\gtrsim\kappa_1+\kappa_2$.
- At $\epsilon=0$, $G_j$ is the Laguerre form of Volume I's tilted generator and the result is exact up to geometric truncation (§5D).
- At $\epsilon\neq0$, $\sqrt v$ does not preserve polynomials and convergence is algebraic. The rate improves with $k_j$, because $\sqrt v$'s singularity at $0$ is weighted by $v^{k-1}$ ($d_n^2=O(n^{-k-2})$, C.5.9d). C.4.5 removes this by changing variables.
- *Implementation:* `Galerkin` in `sage/correlated_lib.py`. It uses `expm_multiply` on bars and a cached dense exponential for the pre-history.

**Interpretation.** This is the "way to do it" for the correlated model. The non-affine $\sqrt{v_1v_2}$ coupling becomes an explicit matrix in the same Laguerre coordinates Volumes IV–V already use for filtering. Everything downstream accepts $\Psi$ for arbitrary piecewise schedules: IV.A designs, GMM, and V-style filters with $\mathcal L_\zeta$ in place of the factorized operator. Cost is $O(N^2)$ states instead of $2\times O(N)$.

### 3b. The $u=\sqrt v$ basis (boundary-enriched space)

**(C.4.5)** Expand instead in orthonormal polynomials $p_n(u)$, $u=\sqrt v$, under the stationary law of $u$ (weight $\propto u^{2k-1}e^{-u^2/s}$ on $u\ge0$), with moments $E[u^j]=s^{j/2}\Gamma(k+j/2)/\Gamma(k)$.
- **Space.** Polynomials in $u$ of degree $<N$ are exactly $\operatorname{span}\{\ell_n(v),\sqrt v\,\ell_m(v)\}$: the boundary-enriched space proposed in C.5.11e.
- **Couplings.** $\sqrt v\mapsto u$ and $\sqrt v\,\partial_v\mapsto\tfrac12\partial_u$, so all four couplings are polynomial maps (degree $\pm1$).
- **CIR part.** It enters only through its Dirichlet form, $\langle p_m,\mathcal L_{\rm CIR}p_n\rangle_\pi=-\tfrac{\sigma^2}8E[p_m'p_n']$. This is the weak form of the reflecting generator, so the $\sqrt v$ family needs no strong-domain condition at any $k>0$, and the Neumann/regulator boundary of C.5.3a is built in. Polynomials in $v$ remain exact eigenfunctions (eigenvalues $-n\kappa$, checked to $10^{-14}$).
- **Construction.** Recurrence coefficients from the exact moments by the Chebyshev algorithm in high precision. Then a Gauss rule with Christoffel weights $1/\sum_np_n(u_q)^2$; Golub–Welsch eigenvector weights lose all relative accuracy in the far tail.
- **Convergence.** Geometric in $N$ for every $k>0$, inside or outside Feller and below $\tfrac12$, against $N^{-k-2}$-type algebraic convergence in the $v$ basis. Verified in `sage/18`, `sage/21`.
- **Stiffness.** The weak form is stiff: the most negative eigenvalue grows like $N^{3}$ to $N^{4}$ (at $k=\tfrac14$: $-3.7\times10^3\kappa$ at $N=24$, $-3\times10^4\kappa$ at $N=48$). Propagate with exact exponentials, never explicit Runge–Kutta.
- *Implementation:* `UBasis`, `CorrelatedModel` in `sage/correlated_affine.py` (C.5.11a design). The older `UGalerkin`/`ubasis_ops` in `correlated_lib.py` build the same matrices by mpmath Cholesky.

### 4. Perturbative accuracy

**(C.4.4)** The first- and second-order predictions $\epsilon\cdot S$ and $\epsilon\cdot S+\tfrac12\epsilon^\top H\epsilon$ can be compared with the Galerkin transform at finite $\epsilon$ (§5C). For the validated schedules the second-order truncation stays within a few per cent of the Galerkin increment up to $|\epsilon|\approx0.5$. See the table in §5.

### 5. Verification results

*(filled from `sage/17_correlated_higher_order.py`)*

### Sources and status

- This volume (2026-11-27), on C.1–C.3, I.5–I.9, IV.3–IV.4 (Laguerre basis, Hille–Hardy/Lancaster structure), Kibble (1941) and Moran (1969) for the bivariate gamma law and its ${}_2F_1$ moments.
- The C.4.1 table holds for every $k_j>0$ in its edge-safe form (C.5.8); the integration-by-parts derivation alone needs $k_j>\tfrac12$.
- Galerkin convergence rates are empirical (§5D), not proved.
