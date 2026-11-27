# Double Heston with cross-factor correlation
## Volume C.5 — Symplectic bulk, boundary completion and correlation-operator compression

**Scope.** Volumes I–V give the independent physical-measure model, C.1–C.3 its local correlation scores and identification, and C.4 the higher-order and nonperturbative correlated transform. This volume asks exactly what can be retained of I.5's two-factor Möbius architecture when the four cross-factor correlations are nonzero. The answer is an exact exponential-quadratic *interior* Hamiltonian at the critical shapes, completed by an explicitly driven boundary response; for arbitrary shapes an exact independent-affine reference plus a correlation response is available. It is not a claim that the correlated variance process becomes affine on its original state space. Identifiers are `C.5.n`; equations within each section have letter suffixes.

**Main results.**
- C.5.1–3: the four correlation directions fill one off-diagonal Hamiltonian block; its symplectic dual completes the $4\times4$ system. The scalar normalization of I.5.1 is restored exactly. There is one nonquadratic interior residual, and a separate reflecting-domain obstruction.
- C.5.4–6: exact, return-weighted completion identities, including on the Fourier axis; rank-one volume forcing from the independent affine reference for every $k_j>0$, and two separable face forcings from the critical symplectic reference. A regularized residual formulation covers singular shapes without separately integrating divergent terms.
- C.5.7–9: all four first-order correlation insertions retain the independent Möbius propagators. The derivative-insertion formula of C.4.1 is extended without inverse half-moments. A particular first-order boundary matrix is provably infinite-rank, yet has a dimension-independent stretched-exponential singular-value upper bound.
- C.5.10–12: numerical reproduction, an implementable compressed-response design, and acceptance tests. Full-system rank/error bounds and a demonstrated low-rank speedup remain open.

**Status.** Algebraic identities are derived below; probabilistic identities hold subject to the stated existence, domain and integrability assumptions. The numerical tables are from the reconstructed Python experiments supplied with this volume, not the deleted original Sage scripts. The original nonmonotonic Hessian run has not been reproduced at its unknown original settings. Items marked *proposed* are design targets, not verified results.

### 0. Conventions

Retain C.1.0 and I.2.1. The order of the Brownian drivers is $(W_1,B_1,W_2,B_2)$ and the admissibility condition is

$$\mathcal C=\begin{pmatrix}1&\rho_1&a&c_{12}\\\rho_1&1&c_{21}&b\\a&c_{21}&1&\rho_2\\c_{12}&b&\rho_2&1\end{pmatrix}\succ0.$$

Write $\epsilon=(a,b,c_{12},c_{21})$, $s_j=\sigma_j^2/(2\kappa_j)$, $k_j=\theta_j/s_j>0$, $\alpha_j=\sigma_j^2/2$, $\beta_j=\kappa_j\theta_j=k_j\alpha_j$, $\eta_j=\rho_j\sigma_j$. Use $b_j(z)=\eta_jz-\kappa_j$ for the scalar Riccati coefficient (not the correlation $b$), $c(z)=(z^2-z)/2$, and $j(z)=mz+\lambda(e^{\sigma_J^2z^2/2}-1)$ for the deterministic drift and independent jump exponent. All times are physical years. A schedule $\zeta(t)$ on $[0,T]$ is piecewise constant, with zero argument in gaps. Pre-history is treated separately (C.5.6).

Use $u_j=\sqrt{v_j}$ only in this volume (not Fourier frequency). The affine exponent notation in the extended ansatz is $A_0,B_1,B_2,C_\times$ to distinguish it from the entries $A,B,L,F$ of I.5.1 and the scalar exponent $C$ of Volume I. $S$ below is a symmetric $2\times2$ exponent matrix, not the tilted gamma scale $S_j(t)$ of C.1.2. Write $D$ for the constant covariance matrix of $u$ only in C.5.1–3; $D_j(t)$ elsewhere denotes the original scalar Riccati value. All transposes in complex analytic formulas are ordinary transposes, not conjugate transposes. Norms and SVDs use the usual Hermitian Hilbert-space conventions. Continue logarithms and roots from zero arguments/duration as in I.5.3a and C.1.2.

The exact conditional value is $h(t,v)=E_{t,v}[\exp(\int_t^T\zeta(r)dX_r) f(V_T)]$, with terminal payoff $f$; for a return transform take $f=1$, or $f=e^{q\cdot v}$ for an endpoint transform. In autonomous calculations use elapsed backward duration $\tau$, so $h'(\tau)=\mathcal L_z h$; in calendar time the equation is $\partial_t h+\mathcal L_{\zeta(t)}h=0$. Denote the return-weighted transition operator by $P^\epsilon_{t,r}$; it acts on functions of the variance endpoint, including independent drift/jumps. For a real tilt use its moment domain. For imaginary arguments and bounded payoff the original stochastic weight has modulus one; do not interpret a complex tilted generator as a probability law.

## 1. The correlated generator in square-root coordinates

**(C.5.1a) Fourier-weighted generator.** C.1.1 and I.4.2 give, in the original variance variables,

$$\begin{aligned}
\mathcal L_z^\epsilon f={}&\sum_j[\alpha_j v_j f_{jj}+(\beta_j+b_j(z)v_j)f_j+c(z)v_j f]+j(z)f\\
&+\sqrt{v_1v_2}[a z^2 f+c_{12}\sigma_2z f_2+c_{21}\sigma_1z f_1+b\sigma_1\sigma_2 f_{12}].
\end{aligned}$$

In the open quadrant, use $\partial_{v_j}=(2u_j)^{-1}\partial_{u_j}$ and $\partial_{v_jv_j}=(4u_j^2)^{-1}\partial_{u_ju_j}-(4u_j^3)^{-1}\partial_{u_j}$. Then

$$\boxed{\mathcal L_z^\epsilon=\tfrac12D:\nabla^2+(Ku)\cdot\nabla+u^TQu+j(z)+\sum_j\frac{d_j}{u_j}\partial_{u_j}}$$

where

$$D=\frac14\begin{pmatrix}\sigma_1^2&b\sigma_1\sigma_2\\b\sigma_1\sigma_2&\sigma_2^2\end{pmatrix},\quad
K=\frac12\begin{pmatrix}b_1(z)&c_{21}\sigma_1z\\c_{12}\sigma_2z&b_2(z)\end{pmatrix},\quad
Q=\frac12\begin{pmatrix}z^2-z&az^2\\az^2&z^2-z\end{pmatrix},\quad d_j=\frac{(2k_j-1)\sigma_j^2}{8}.$$

*Proof.* The scalar second derivative supplies $-\sigma_j^2/(8u_j)$ in the drift, while immigration contributes $\beta_j/(2u_j)$. The mixed derivative has coefficient $b\sigma_1\sigma_2/4$; both cross-leverage terms become linear drifts. The return–return term becomes a quadratic potential. This is an algebraic identity on $u_1,u_2>0$, irrespective of boundary accessibility. ∎

**(C.5.1b) Closure and its residual.** Set

$$g=\exp(A_0+u^TSu),\qquad S=\begin{pmatrix}B_1&C_\times/2\\C_\times/2&B_2\end{pmatrix}.$$

Using $\nabla g/g=2Su$ and $\nabla^2g/g=2S+4Suu^TS$ gives

$$\frac{\mathcal L_z^\epsilon g}{g}=j(z)+\operatorname{tr}(DS)+2\sum_jd_jB_j+u^T(Q+K^TS+SK+2SDS)u+\mathcal E_k,$$

$$\boxed{\mathcal E_k=\frac{C_\times}{8}\left[(2k_1-1)\sigma_1^2\frac{u_2}{u_1}+(2k_2-1)\sigma_2^2\frac{u_1}{u_2}\right].}$$

The only nonquadratic terms are the two ratios in this single residual. They vanish identically for all $u>0$ iff $C_\times=0$ or both $k_j=1/2$ (positive vol-of-vol). They cannot be absorbed into a scalar or quadratic polynomial. A time interval on which $C_\times=0$ is a special invariant trajectory, not generic closure for nonzero $\epsilon$.

**(C.5.1c) Extended Riccati equations.** Match the constant and quadratic coefficients, leaving $\mathcal E_k$ as the residual:

$$\boxed{S'=Q+K^TS+SK+2SDS,\qquad A_0'=j(z)+\beta_1B_1+\beta_2B_2+\tfrac14b\sigma_1\sigma_2 C_\times.}$$

Explicitly,

$$\begin{aligned}
B_1'={}&\tfrac12\sigma_1^2 B_1^2+b_1 B_1+c+\tfrac12 b\sigma_1\sigma_2 B_1 C_\times+\tfrac18\sigma_2^2 C_\times^2+\tfrac12 c_{12}\sigma_2z C_\times,\\
B_2'={}&\tfrac12\sigma_2^2 B_2^2+b_2 B_2+c+\tfrac12 b\sigma_1\sigma_2 B_2 C_\times+\tfrac18\sigma_1^2 C_\times^2+\tfrac12 c_{21}\sigma_1z C_\times,\\
C_\times'={}&b\sigma_1\sigma_2 B_1B_2+\tfrac12(\sigma_1^2B_1+\sigma_2^2B_2)C_\times+c_{21}\sigma_1z B_1+c_{12}\sigma_2z B_2\\
&+\tfrac14b\sigma_1\sigma_2C_\times^2+\tfrac12(b_1+b_2)C_\times+az^2.
\end{aligned}$$

For $f=e^{q\cdot v}$, $S(0)=\operatorname{diag}(q_1,q_2)$, $A_0(0)=0$. For $k_1=k_2=1/2$ these equations solve the interior backward PDE exactly; for other shapes they define a reference, not the exact solution. The constant term is chosen so that independence recovers I.4.3 for **all** shapes. The quadratic matrix evolution depends on $(\kappa,s,\eta,\epsilon,z)$ but not $k$, extending I.2.1's observation about the scalar Möbius backbone.

## 2. The third matrix and normalization

**(C.5.2a) Hamiltonian linearization.** In grouped coordinates (numerator vector first, denominator vector second), set

$$\mathsf H(z)=\begin{pmatrix}K^T&Q\\-2D&-K\end{pmatrix},\qquad \mathsf J=\begin{pmatrix}0&I_2\\-I_2&0\end{pmatrix}.$$

$D,Q$ are symmetric, so $\mathsf H^T\mathsf J+\mathsf J\mathsf H=0$. Thus $\mathsf H\in\mathfrak{sp}(4,\mathbb C)$ (real Lie algebra for real $z$). Write $\mathsf M=e^{\tau\mathsf H}=\left(\begin{smallmatrix}E&F\\G&L\end{smallmatrix}\right)$ with $2\times2$ blocks. For a symmetric incoming $S_0$, define $X=ES_0+F$, $Y=GS_0+L$. Then $X'=K^TX+QY$, $Y'=-2DX-KY$, and the quotient gives

$$\boxed{S=XY^{-1}=(ES_0+F)(GS_0+L)^{-1}.}$$

The Lagrangian identity $X^TY=Y^TX$ implies $S=S^T$. This is I.5.1's Möbius action on symmetric matrices; use it wherever $Y$ is invertible. The symplectic matrix itself remains defined at a chart singularity; the exponent chart may not. Check conditioning of $Y$ and the transform's moment domain separately.

**(C.5.2b) Factor blocks and the third block.** Reorder to interleaved coordinates (numerator 1, denominator 1, numerator 2, denominator 2). With $J_2=\left(\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\right)$,

$$\mathsf H_{\rm int}=\begin{pmatrix}\widehat{\mathsf A}_1&R_{12}\\J_2R_{12}^TJ_2&\widehat{\mathsf A}_2\end{pmatrix},\qquad
\widehat{\mathsf A}_j=\begin{pmatrix}b_j/2&c\\-\alpha_j&-b_j/2\end{pmatrix},$$

$$R_{12}=\frac12\begin{pmatrix}c_{12}\sigma_2z&az^2\\-b\sigma_1\sigma_2&-c_{21}\sigma_1z\end{pmatrix}.$$

Here $\widehat{\mathsf A}_j=\mathsf A_j-b_jI_2/2$, with $\mathsf A_j$ exactly the normalized generator of I.5.1. In the denominator-first order the off-diagonal block is

$$\widetilde R_{12}=-\frac12\begin{pmatrix}c_{21}\sigma_1z&b\sigma_1\sigma_2\\-az^2&-c_{12}\sigma_2z\end{pmatrix}.$$

This is the proposed third block with the overall sign appropriate to the chosen positive backward-duration Hamiltonian. Reversing the time convention reverses the full Hamiltonian, not just the coupling. The companion block is fixed by the symplectic condition. The two diagonal blocks contribute $3+3$ degrees of freedom and the off-diagonal pair contributes $4$; $3+3+4=10=\dim\mathfrak{sp}(4)$. At generic nonzero $z$ the four directions occupy four distinct entries; their probabilistic admissibility is still governed by $\mathcal C\succ0$. At $z=0$ only $b$ survives. This is a Lie-algebra decomposition, not a claim that three separately exponentiated blocks commute or that the model spans every Hamiltonian at fixed parameters.

**(C.5.2c) Scalar normalization.** Since $(\log\det Y)'=-2\operatorname{tr}(DS)-\operatorname{tr}K$, at critical shape

$$\boxed{A_0(\tau)=\tau j(z)-\tfrac12\log\det Y-\tfrac12\tau\operatorname{tr}K}$$

for $Y(0)=I$, $A_0(0)=0$. For noncritical shape add $\int_0^\tau\sum_j(\beta_j-\sigma_j^2/4)B_j(r)dr$. At independence $Y_j=e^{-b_j\tau/2}(L_jq_j+F_j)$; the trace term cancels this scalar gauge, recovering $A_0=\tau j(z)-\sum_j k_j\log(L_jq_j+F_j)$ after the shape integral. In particular the two $2\times2$ exponentials of I.5.1 have not been replaced or renormalized without compensation. The critical determinant has a continuous logarithm, not independently chosen principal logs.

**(C.5.2d) Schedules and derivatives.** For consecutive arguments apply the Möbius maps from the last piece to the first, or multiply their matrices in chronological order as I.9.1. Accumulate the scalar normalization (and noncritical integral) piece by piece. The constant $j$ multiplies independently. II.10's Fréchet identities apply to $\mathsf H$ with matrix dimension four; in particular $\partial_i e^{\tau\mathsf H}=\int_0^\tau e^{(\tau-r)\mathsf H}(\partial_i\mathsf H)e^{r\mathsf H}dr$. This differentiates the **bulk**, not the completed correlated transform. Include the derivative of the scalar normalization and the response.

## 3. Why the finite symplectic system is not the full affine model

**(C.5.3a) Reflecting-domain obstruction.** At $k_j=1/2$, $U_j=\sqrt{V_j}$ is a normally reflected OU coordinate under the original physical measure:

$$dU_j=-\tfrac12\kappa_j U_jdt+\tfrac12\sigma_jdB_j+dL^j,$$

where $L^j$ is the nondecreasing regulator, supported on $U_j=0$. This normalization is the one in the SDE; other conventions for semimartingale local time can differ by a factor of two. Correlated Brownian drivers do not change the coordinate reflection directions. Itô's formula for $U_j^2$ recovers the CIR SDE; the regulator term vanishes after multiplication by $U_j$. Conversely the scalar reflected equation squares to the standard nonnegative CIR solution. For the backward equation the reflecting condition is $\partial_{u_j}h=0$ on face $j$. It is a backward domain condition, not simply a statement about the forward probability flux (which is more subtle when $b\ne0$).

For the quadratic ansatz,

$$\partial_{u_1}g(0,u_2)=C_\times u_2e^{A_0+B_2u_2^2},\qquad
\partial_{u_2}g(u_1,0)=C_\times u_1e^{A_0+B_1u_1^2}.$$

Thus the ansatz satisfies both faces only if $C_\times=0$. Equation C.5.1c generically generates $C_\times'\ne0$ from zero. At a face the interior residual is zero at critical shape, but the domain defect is nonzero. Even a single reflected OU conditional mean is folded normal: with $\mu=e^{-\kappa\tau/2}u$, $\varsigma^2=s(1-e^{-\kappa\tau})/2$, it equals $\varsigma\sqrt{2/\pi}e^{-\mu^2/(2\varsigma^2)}+\mu\operatorname{erf}(\mu/(\sqrt2\varsigma))$, not $e^{-\kappa\tau/2}u$.

**(C.5.3b) Meaning of preservation.** C.1.1 already excludes global affinity in $(v_1,v_2)$ for a nonzero generic cross-correlation. C.5.1–2 do not contradict that result. They establish a finite exponential-quadratic interior representation in $u$, a fortiori an exact affine reference at independence, but not a globally invariant finite exponent family on the reflected quadrant. The infinite response below is what preserves the *representation* of the affine backbone while restoring the true generator and domain. No general impossibility theorem for all nonlinear finite-dimensional representations is asserted.

## 4. Exact completion at critical shape

**(C.5.4a) Boundary-value formulation.** Let $g(t,u)$ denote the calendar-time bulk solution of C.5.1–2 with the exponential-affine terminal payoff $f=e^{q\cdot v}$ (including $f=1$), and $h=g+w$ the exact value. For $k_1=k_2=1/2$,

$$\partial_t w+\mathcal L_{\zeta(t)}^\epsilon w=0\quad(u>0),\qquad w(T)=0,$$

$$\partial_{u_j}w|_{u_j=0}=-g_j(t,u_{-j}),\qquad g_j=C_\times(t)u_{-j}e^{A_0(t)+B_{-j}(t)u_{-j}^2}.$$

Here $g_j$ denotes the trace of the inward derivative, not a factor transform. The boundary is an inhomogeneous condition with known forcing; the equation for the correction is linear at each fixed correlation vector, even though its dependence on $\epsilon$ is nonlinear. The corner has no independent scalar forcing in the regulator representation; interactions at a corner, if any, are encoded by the joint reflected process and its two regulators. Do not add an independent corner term without a derivation.

**(C.5.4b) Exact return-weighted local-time identity.** Put $Y_{t,r}=\int_t^r\zeta(s)dX_s$ (including jumps and drift). Under the original correlated physical measure,

$$\boxed{w(t,u)=E_{t,u}^\epsilon\left[\sum_{j=1}^2\int_t^T e^{Y_{t,r}}g_j(r,U_{-j,r})\,dL^j_r\right].}$$

*Proof.* Apply the product Itô formula with jumps to $e^{Y_{t,r}}g(r,U_r)$. Its $dr$ drift equals $e^{Y_{t,r}}(\partial_r+\mathcal L^\epsilon_{\zeta(r)})g$, hence is zero by the interior Riccati equation. Its finite-variation reflection increment equals $e^{Y_{t,r}}\sum_j\partial_{u_j}g\,dL^j_r$. Taking expectations between $t$ and $T$, where $g(T)=f$, proves the identity and fixes the positive sign of the source. This argument is on the physical measure, so no fictitious complex diffusion is necessary. Localize to bounded state/weight, and pass to the limit provided the terminal quantities, martingale and source terms have the required integrability/uniform integrability. These hypotheses are automatic neither for real moment-generating arguments nor for arbitrary unbounded reference solutions. ∎

Independent drift/jumps can be factored out of the entire transform; when retaining them in $g$ and $Y$, do not multiply them a second time. For a piecewise schedule apply Itô on each interval; $g$ is continuous at switches, so there are no switch impulses. The initial distribution is arbitrary. For a real tilted diffusion one can alternatively use a Feynman–Kac potential and its regulators, with the corresponding integrability and measure-change conditions.

**(C.5.4c) Boundary source as a distribution.** In $u$ coordinates the product reference measure is $p_1(u_1)p_2(u_2)du$, where $p_j(u)=2e^{-u^2/s_j}/\sqrt{\pi s_j}$ at critical shape. The regulator occupation normalization is $L^j=(D_{jj}/2)\lim_{\delta\downarrow0}\delta^{-1}\int 1_{0\le U_j<\delta}dr$ (in an appropriate local-time limit). For regular forward densities the formal face load, tested against $\varphi$, is

$$\langle\varphi,F_j(t)\rangle_\pi=\tfrac12D_{jj}p_j(0)\int_0^\infty \varphi(0,u_{-j})g_j(t,u_{-j})p_{-j}(u_{-j})du_{-j}.$$

For the second face the zero is in coordinate 2. Define this by occupation limits if traces are singular. In a tensor test basis its coefficients have the form

$$F(t)=r_1\otimes f_2(t)+f_1(t)\otimes r_2,$$

where $(r_j)_n=(D_{jj}/2)p_j(0)\ell_n^{(j)}(0)$ and $(f_j)_n=\langle\ell_n^{(j)},C_\times u_j e^{A_0+B_ju_j^2}\rangle_{p_j}$. Thus the forcing has separation rank at most two as a distribution. The trace vector need not lie in $\ell^2$; do not infer a bounded Hilbert–Schmidt source or ordinary strong-domain Galerkin equation from this expression. The semigroup acting on the source is to be understood in the weak/occupation sense. In particular correlated diffusion is not self-adjoint in the independent product law; the dual forward evolution must be used when pairing with the source.

## 5. Exact completion at all positive shapes

**(C.5.5a) All-shape affine reference theorem.** This is the default exact design when any $k_j$ is noncritical. Let $h_0(t,v)$ be the Volume I independent conditional transform of the same remaining schedule and exponential-affine endpoint payoff $f=e^{q\cdot v}$ (including $f=1$), including $j(z)$, with scalar values $D_j(t)$. It solves the independent backward equation for every $k_j>0$ and is smooth at zero in $v$. Define

$$K_\epsilon(t)=a\zeta^2+b\sigma_1\sigma_2D_1D_2+c_{12}\sigma_2\zeta D_2+c_{21}\sigma_1\zeta D_1,$$

$$\boxed{h_\epsilon(t,v)=h_0(t,v)+\int_t^T P^\epsilon_{t,r}\left[K_\epsilon(r)\sqrt{v_1v_2}\,h_0(r,v)\right](v)dr.}$$

*Proof.* The difference of the two generators acting on $h_0$ is precisely the bracket times $\sqrt{v_1v_2}h_0$ by C.1.1; the remaining terms cancel. Apply the original return-weighted product Itô formula in the $v$ variables, where $h_0$ is smooth up to the nonabsorbing CIR boundary. Alternatively use the variation-of-constants identity with the full correlated propagator. The terminal difference is zero. The same localization/integrability conditions as above apply. ∎

This formula holds for every admissible finite $\epsilon$ and every positive shape in its transform domain; it has no negative half-moments or singular boundary flux. The source is an **exact rank-one product at each insertion time** because $h_0$ factorizes, even when all four directions are active. The propagation of that source is generally infinite-dimensional. This gives an exact, all-shape means of retaining the affine structure, rather than imposing an unjustified global affine ansatz. Its first derivative is C.1.3, and iteration in correlation is C.4.0 wherever the perturbation expansion is justified. The identity itself needs no assumption that the entire Dyson series converges at a given finite $\epsilon$.

**(C.5.5b) Symplectic reference away from critical shape.** If the extended bulk $g$ is used as reference instead of $h_0$, the interior residual is $\mathcal E_kg$. For $k_j>1/2$ for both coordinates, $U_j$ has the additional drift $d_j/U_j$ and no reflecting regulator; under the necessary integrability the correction is $w=\int_t^T P^\epsilon_{t,r}(\mathcal E_kg)(v)dr$. For a mixture of critical and strictly supercritical coordinates include the local-time sources of the critical coordinates and the ratio residual of the others. A boundary hit for $1/2<k_j<1$ is compatible with this singular drift description; the Feller threshold $k=1$ is not the critical closure threshold. At $k>1$ the boundary is inaccessible from the interior but the ratio residual is still present.

For $k_j\le1/2$ the inverse half-moment under a gamma marginal diverges (IV.1.2); at exactly $1/2$ its coefficient vanishes and the regulator description applies. Below $1/2$ do not use a naive semimartingale SDE for $U_j$ or assert that an ordinary edge term separately integrates to a finite quantity. Instead work in $v$ and use C.5.5a, or the following exact regularized identity.

**(C.5.5c) Regularized symplectic completion.** Let $g_\delta(t,v)=\exp[A_0+B_1v_1+B_2v_2+C_\times\sqrt{(v_1+\delta)(v_2+\delta)}]$, $\delta>0$. For rigorous localization one may multiply by a smooth cutoff equal to one on an expanding compact state set. Set $R_\delta=(\partial_t+\mathcal L^\epsilon_{\zeta(t)})g_\delta$, using C.5.1a, not the singular $u$-generator. Then

$$\boxed{h_\epsilon(t,v)-g_\delta(t,v)=P^\epsilon_{t,T}(f-g_\delta(T,\cdot))(v)+\int_t^T P^\epsilon_{t,r}R_\delta(r,\cdot)(v)dr.}$$

This follows from the smooth product Itô formula, and holds for each regularization for which the terms exist. With pointwise $g_\delta\to g$ (and removal of cutoffs) the **combined right side** converges to $h_\epsilon-g$ by the identity itself. For the uncut exponential endpoint $C_\times(T)=0$, so the terminal defect vanishes. Do not interchange the limit with the integral or split divergent components without separate estimates. This is an exact prescription for the total shape-and-boundary correction at arbitrary $k>0$; convergence rate for a discretized regularization remains to be established. At critical shape its limit agrees with C.5.4b under that theorem's hypotheses. In applications C.5.5a is the simpler nonsingular reference; C.5.5c is useful for assessing how much the Sp(4) bulk already explains.

## 6. Stationary average, pre-history and filtering

**(C.5.6a) Independent reference integral.** For a product gamma starting law, put $P_{jj}=1/s_j-B_j$, $P_{12}=P_{21}=-C_\times/2$. At $k_1=k_2=1/2$, the average of the bulk alone is

$$\begin{aligned}
\Psi_{g,\pi}&=\frac{4e^{A_0}}{\pi\sqrt{s_1s_2}}\int_{u_1,u_2\ge0}e^{-u^TPu}du\\
&=\boxed{\frac{2e^{A_0}}{\pi\sqrt{s_1s_2}}\frac{\arccos(-C_\times/(2\sqrt{P_{11}P_{22}}))}{\sqrt{\det P}}}.
\end{aligned}$$

For real positive-definite $P$, the normalized Gaussian covariance is $P^{-1}/2$, its correlation is $-P_{12}/\sqrt{P_{11}P_{22}}$, and its positive-orthant mass is $1/4+\arcsin(-P_{12}/\sqrt{P_{11}P_{22}})/(2\pi)$. Multiplying by the whole-plane integral $\pi/\sqrt{\det P}$ proves the formula. Equivalently integrate in polar coordinates. For complex arguments continue the entire expression from the zero-argument branch on a domain of integrability. This is not the whole-plane Gaussian integral: the quadrant factor survives even after the matrix Riccati collapse.

For general positive shapes, expansion of $e^{C_\times\sqrt{v_1v_2}}$ and IV.1.2 give

$$\boxed{\Psi_{g,\pi}=\frac{e^{A_0}}{\prod_js_j^{k_j}P_{jj}^{k_j}}\sum_{n=0}^\infty\frac{C_\times^n}{n!}\prod_{j=1}^2\frac{\Gamma(k_j+n/2)}{\Gamma(k_j)P_{jj}^{n/2}}.}$$

A sufficient condition for termwise integration is $\Re P_{jj}>0$, $|C_\times|<2\sqrt{\Re P_{11}\Re P_{22}}$. At $C_\times=0$ this recovers I.7's product gamma transform. This is an exact reference integral, not an exact correlated transform by itself.

**(C.5.6b) Correlated stationary start.** If $b=0$, the two variance processes remain independent in stationarity, even when $a,c_{12},c_{21}$ are nonzero. If $b\ne0$, each marginal remains gamma but the joint stationary law $\pi_b$ generally is not a product. Write $P^{\epsilon,0}_t$ for the zero-return-argument transition. The stationary transform is

$$\boxed{\Psi(\epsilon)=\lim_{T_{\rm pre}\to\infty}\langle\pi_1\pi_2,P^{\epsilon,0}_{T_{\rm pre}}h_\epsilon(0,\cdot)\rangle=\langle\pi_b,g(0)\rangle+\langle\pi_b,w(0)\rangle.}$$

The limit is taken subject to stationary convergence and integrability of the tested payoff. The same formula holds with $h_0$ instead of $g$ and the C.5.5a response. At finite pre-history use the **same** law $\pi P^{\epsilon,0}_{T_{\rm pre}}$ for both terms. Do not use C.5.6a as the stationary average when $b\ne0$ unless that product law is the specified initial law.

In the product Laguerre basis, let $\mathsf L_0^\epsilon$ be the backward coefficient generator (C.4.3), and $p$ the column of forward moments $p_{mn}=E[\ell_m\ell_n]$. Then $p'=(\mathsf L_0^\epsilon)^Tp$, $p_{00}=1$, and a stationary truncation solves $(\mathsf L_0^\epsilon)^Tp=0$ with that normalization. It is a signed coefficient representation, not a positivity certificate. Alternatively evolve the product coefficient $e_{00}$ through a zero-argument pre-history. C.1.3's pre-history contribution to the $b$ score is indispensable. Its exact mixed covariance derivative is $\sigma_1\sigma_2\gamma_1\gamma_2\sqrt{s_1s_2}/(\kappa_1+\kappa_2)$ (C.1.4). The marginal constraints $p_{m0}=p_{0n}=0$ for positive indices provide an additional implementation check.

**(C.5.6c) V-style filtering.** For arbitrary incoming posterior $\mu$, use the conditional completion identities C.5.4–5 under $\mu$. They produce the correlated transform with endpoint $q$ needed in V.2.1's numerator and denominator. The simple independent composition $\mathcal H_{t-1}(D_1,D_2)$ is now the reference term, and the response is another linear functional of the posterior. Fourier inversion and Bayesian normalization in V.1–2 remain unchanged. In coefficient space propagate a joint posterior with the transpose of the backward transform matrix (ordinary transpose for complex Fourier coefficients, then invert). Do not confuse this with the Hermitian adjoint used by numerical norm routines. The response does not imply that the posterior remains a finite affine family, nor that the approximation preserves positivity. Use V's positivity, mass and convergence checks.

## 7. Correlation derivatives preserving the Möbius backbone

**(C.5.7a) All four first-order directions.** Write $h_0(t,v)=e^{J(t)}h_{01}(t,v_1)h_{02}(t,v_2)$, where $J(t)=\int_t^Tj(\zeta(r))dr$ and the factors omit drift/jumps. For direction $i$ let $K_i$ be the coefficient of $\epsilon_i$ in C.5.5a. Differentiating that identity at independence (the zero source removes the derivative of the propagator) gives the conditional score numerator

$$\boxed{\left.\partial_i h_\epsilon(t,v)\right|_0=e^{J(t)}\int_t^T K_i(r)\,p_1(t,r;v_1)p_2(t,r;v_2)dr,}$$

$$p_j(t,r;v_j)=P^{0,j}_{t,r}[\sqrt{v_j}h_{0j}(r,v_j)](v_j).$$

Each insertion time uses only two independent one-factor tilted propagators and a scalar. All four directions share the same product $p_1p_2$ and differ only in $K_i$; there is no need for four independent infinite matrices. Compute $p_j$ using IV.9–10's tilted transition kernel or the one-factor modal loadings. If the integral is Bochner-integrable in the product $L^2$ space, approximating it by finite sums gives convergence in that space, and each sampled time contributes at most one separable mode. This is a general first-order separable-integral identity, not yet a uniform rank-rate theorem for every schedule and complex tilt.

For a stationary start take the product law at $-T_{\rm pre}$, include the zero-argument pre-history, and pass to the limit as in C.1.3. With $\gamma_j=\Gamma(k_j+1/2)/\Gamma(k_j)$, C.1.2 gives

$$\boxed{\left.\nabla_\epsilon\log\Psi\right|_0=\gamma_1\gamma_2\int_{-\infty}^T\sqrt{S_1(r)S_2(r)}\begin{pmatrix}\zeta^2\\\sigma_1\sigma_2D_1D_2\\\sigma_2\zeta D_2\\\sigma_1\zeta D_1\end{pmatrix}dr,}$$

where $D_j=B^>/F^>$, $\hat s_j=(s_jA^<-L^<)/(F^<-s_jB^<)$, $S_j=\hat s_j/(1-\hat s_jD_j)$ use Volume I's prefix/suffix products. This recovers C.1.3, not a new score. Its agreement is a required check of any completion solver. Drift and jumps cancel from log-correlation derivatives. For $b$ the derivative of the initial stationary law is included through pre-history; for a specified fixed starting law omit that pre-history.

**(C.5.7b) Bulk score versus full score.** From C.5.1c at independence and fixed incoming diagonal exponent, $\partial_iB_j=\partial_iA_0=0$ and $\partial_i C_\times=\chi_i$ solves, in elapsed backward duration,

$$\chi_i'=\tfrac12(\sigma_1^2B_1+\sigma_2^2B_2+b_1+b_2)\chi_i+K_i,\qquad \chi_i(0)=0.$$

Consequently $\partial_i g|_0=\chi_i\sqrt{v_1v_2}h_0$, a separable rank-one conditional function, regardless of $k$. The first-order correction is C.5.7a minus this term (and in stationary averages include the same initial-law derivative in both). This isolates the exact first-order departure from the third matrix without constructing a large tensor generator.

## 8. Edge-safe extension of the tilted Hessian

**(C.5.8a) A correction to the scope of C.4.1.** For each factor, take $t_1<t_2$ and abbreviate $S_i=S(t_i)$, $D_i=D(t_i)$, $\hat s_1=\hat s(t_1)$. Let $r$ be C.4.1's Kibble correlation from the double shear, and put

$$B=\gamma^2\sqrt{S_1S_2},\qquad F={}_2F_1(-\tfrac12,-\tfrac12;k;r),\qquad E=\frac r{2k}{}_2F_1(\tfrac12,\tfrac12;k+1;r).$$

With $M=\sqrt v$ and $P=\sqrt v\partial_v$, the one-factor normalized time-ordered insertion correlators are

| Earlier / later | $M$ | $P$ |
|:--|:--|:--|
| $M$ | $BF$ | $BFD_2$ |
| $P$ | $B(D_1 F+E/S_1)$ | $B(D_1 F+E/S_1)D_2$ |

**(C.5.8b) Proof for all $k>0$.** The later insertion acts on the future exponential, so $P$ at $t_2$ contributes a factor $D_2$. For the earlier derivative, after factoring the future transform at $t_1$, let $F_c(x)=E[\sqrt{V(t_2)}\mid V(t_1)=x]$ under the positive real tilt. Differentiating the product of the future exponential and $F_c$ gives

$$\mathcal C(P,M)=D_1 E[\sqrt{V(t_1)V(t_2)}]+E[\sqrt{V(t_1)}F_c'(V(t_1))].$$

The tilted Kibble conditional law is the Poisson–gamma mixture with scale $S_2(1-r)$ and Poisson mean $rx/[S_1(1-r)]$. For fixed separated times and real $0\le r<1$, its derivative in $x$ is obtained by the Poisson difference rule: with $N$ the Poisson count and $h_n=\Gamma(k+n+1/2)/\Gamma(k+n)$,

$$F_c'(x)=\sqrt{S_2(1-r)}\frac{r}{S_1(1-r)}E[h_{N+1}-h_N],\qquad h_{n+1}-h_n=\frac{h_n}{2(k+n)}.$$

For $k$ in compact subsets of $(0,\infty)$ this derivative is bounded for each fixed $r<1$, and the gamma expectation is finite; the resulting moment is real analytic in $k$ (locally dominated gamma and Poisson series, or integrate the noncentral gamma kernel). At $k>1/2$, C.4.1's integration by parts is legitimate and gives $B(F/\hat s_1-F_2/S_1)$, where $F_2={}_2F_1(1/2,-1/2;k;r)$. The series identity

$$F-F_2=\frac r{2k}{}_2F_1(\tfrac12,\tfrac12;k+1;r)=E$$

follows by subtracting Pochhammer coefficients and shifting the summation index. Using $1/\hat s_1-1/S_1=D_1$ proves the displayed table on that interval; analyticity extends it to every $k>0$ at fixed separated times. Alternatively the Poisson derivative expectation above can be evaluated directly. Complex tilts follow by analytic continuation on a common transform domain and consistent branches. This argument does **not** use a divergent $E[V^{-1/2}]$ at small $k$.

At $r\to0$, $F\to1$, $E\to0$, giving the independent-time products. As $t_2\downarrow t_1$, $S_2\to S_1$ and $E\to\Gamma(k)^2/(2\Gamma(k+1/2)^2)$ by the Gauss identity; hence $BE/S_1\to1/2$ for every $k>0$. The earlier derivative correlator has a finite edge limit $D_1 E[V(t_1)]+1/2$. The approach to the limit can be nonsmooth: the hypergeometric term with parameters $(1/2,1/2;k+1)$ has exponent $k$ at $r=1$ (logarithms at resonant integer shapes). Integrate this edge accurately instead of assuming uniform analytic convergence of a quadrature across the diagonal.

**(C.5.8c) Hessian.** Use the scalar insertion coefficients of C.4.0, in order $(z^2,\sigma_1\sigma_2,\sigma_2z,\sigma_1z)$, and the table above independently for each factor. Then C.4.2 remains

$$W_{il}=\int_{t_1<t_2}\kappa_i(\zeta(t_1))\kappa_l(\zeta(t_2))\prod_j\mathcal C_j(O_i^{(j)},O_l^{(j)})dt_1dt_2,\qquad H_{il}=W_{il}+W_{li}-S_iS_l.$$

In this equation only, $S_i$ denotes the score, and $\kappa_i(\cdot)$ denotes the insertion scalar (not mean reversion). Include pre-history for the stationary derivative. Use Gauss–Legendre on segment pairs, a triangle map on the same segment, and refine near $t_1=t_2$ and for small $k$. A graded substitution for the separation is a possible improvement. The finite edge limit and independent numerical checks below support extension of the second-order formula; interchange of time integrations and derivatives requires the corresponding transform-domain assumptions. The closed form is not a proof of all-order Dyson convergence.

## 9. Infinite rank and a dimension-independent compression theorem

**(C.5.9a) A solvable test case.** Set $z=1$, $\eta_j=0$, $b=c_{12}=c_{21}=0$, omit drift/jumps, and differentiate in $a$ at zero. The independent tilted generator is then the ordinary independent CIR generator, since $c(1)=0$. At elapsed duration $t$ the conditional first derivative is

$$F_t(v)=\int_0^t E_{v_1}[\sqrt{V_1(r)}]E_{v_2}[\sqrt{V_2(r)}]dr.$$

By IV.3–4, the signed Laguerre coefficient of $\sqrt v$ is

$$d_{j,n}=(-1)^n\sqrt{s_j}\gamma_j\frac{(-1/2)_n}{\sqrt{n!(k_j)_n}},\qquad \sum_nd_{j,n}^2=k_js_j.$$

The sign factor is omitted if working consistently in the unsigned basis. This follows by integrating IV.3.2 against $\sqrt v\pi(v)$: the generating function is $\sqrt{s}\gamma(1+t)^{1/2}$. Every $d_{j,n}$ is nonzero. Thus in product coefficient space

$$R_{mn}(t)=d_{1,m}d_{2,n}\frac{1-e^{-\lambda_{mn}t}}{\lambda_{mn}},\qquad \lambda_{mn}=m\kappa_1+n\kappa_2,$$

with value $t$ for the ratio at zero. The first-order symplectic coefficient is $d(t)\sqrt{v_1v_2}$, $d(t)=(1-e^{-\bar\kappa t})/\bar\kappa$, $\bar\kappa=(\kappa_1+\kappa_2)/2$. Therefore the exact correction matrix is

$$\boxed{W_{mn}(t)=d_{1,m}d_{2,n}\left[\frac{1-e^{-\lambda_{mn}t}}{\lambda_{mn}}-d(t)\right].}$$

At both critical shapes this is the boundary correction; at other shapes it includes the shape residual. It is a coefficient/separation-rank matrix of a function, not the Brownian correlation matrix or the $4\times4$ Hamiltonian. It is Hilbert–Schmidt because $|W_{mn}|\le(t+|d(t)|)|d_{1,m}d_{2,n}|$ and both sequences are square summable.

**(C.5.9b) Infinite-rank theorem.** For $\kappa_1=\kappa_2=\kappa>0$ and $t>0$, remove the nonzero coefficient scalings. Every finite principal block of the resulting $R$ is the Gram matrix

$$G_{mn}=\int_0^t e^{-m\kappa r}e^{-n\kappa r}dr.$$

For any nonzero vector $x\in\mathbb R^N$, $x^TG_Nx=\int_0^t(\sum_{m=0}^{N-1}x_me^{-m\kappa r})^2dr>0$ by linear independence of exponentials. Hence each $G_N$ is invertible and $R$ has infinite rank. Since $W=R-d(t)d_1d_2^T$ differs by a rank-one matrix, $W$ also has infinite rank. This proves a no-collapse result for the conditional first-order correction in this test case. It does not by itself prove an infinite-rank result in every parameter direction or for the full nonperturbative transform. A universal fixed finite-separation representation of this first-order response is ruled out, but arbitrary nonlinear finite-parameter representations are not.

**(C.5.9c) Compression theorem.** Define $p_m(r)=d_{1,m}e^{-m\kappa_1r}$, $q_n(r)=d_{2,n}e^{-n\kappa_2r}$. Then

$$W=\int_0^tp(r)q(r)^Tdr-d(t)d_1d_2^T.$$

Use $J$ dyadic panels $[t2^{-J+j},t2^{-J+j+1}]$ ($j=0,\ldots,J-1$), with $r_0$-point Gauss–Legendre quadrature on each, and omit $[0,t2^{-J}]$. The resulting $W_{J,r_0}$ is a sum of at most $Jr_0+1$ rank-one matrices, and

$$\boxed{\|W-W_{J,r_0}\|_{HS}\le t\sqrt{k_1s_1k_2s_2}\left(2^{-J}+2\cdot4^{-r_0}\right).}$$

*Proof.* On a panel $[a_0,2a_0]$, approximate $e^{-\lambda s}$ by its degree $2r_0-1$ Taylor polynomial about $3a_0/2$. The uniform remainder is at most $e^{-\lambda a_0}(\lambda a_0/2)^{2r_0}/(2r_0)!\le4^{-r_0}$, since $e^{-x}x^m/m!\le1$ for $x\ge0$. The quadrature integrates that polynomial exactly and has positive weights summing to panel length; thus panel error is bounded by twice panel length times $4^{-r_0}$, independently of $\lambda\ge0$. The omitted interval has error at most $t2^{-J}$. Sum the bounds, multiply entrywise by $|d_{1,m}d_{2,n}|$, and take the Hilbert–Schmidt norm. The subtracted rank-one term is exact. ∎

In particular, putting $M=t\sqrt{k_1s_1k_2s_2}$ and choosing $J\ge\log_2(2M/\varepsilon)$ and $r_0\ge\log_4(4M/\varepsilon)$ (positive integers) gives absolute error at most $\varepsilon$. Hence

$$\boxed{r_\varepsilon(W)=O(\log^2(1/\varepsilon)),\qquad s_n(W)\le K e^{-c_0\sqrt n}}$$

for suitable positive constants, where $r_\varepsilon$ is the minimal rank for absolute Hilbert–Schmidt error $\le\varepsilon$ and $s_n$ are singular values. The bound holds with no spectral cutoff and for unequal positive mean-reversion rates as well. It is a constructive upper bound, not an exact singular-value asymptotic. Its scope is the specific test case C.5.9a. For general tilted four-direction first-order kernels C.5.7 gives separability but further analytic estimates would be needed to transfer this uniform rate.

**(C.5.9d) Spectral cutoff is a different error.** Stirling's gamma ratio in $d_{j,n}$ gives $d_{j,n}^2=O(n^{-k_j-2})$. For the rank matrix truncated to $m,n<N$ this controls coefficient tails; it is independent of low-rank truncation. In particular a relative Frobenius error on a $512\times512$ matrix does not certify that error on the whole infinite matrix. For the stationary uncentered transform Hessian in the direct-$a$ benchmark, positivity gives the exact series

$$\partial_a^2\Psi|_0=2\sum_{m,n}d_{1,m}^2d_{2,n}^2\frac{\lambda_{mn}t-1+e^{-\lambda_{mn}t}}{\lambda_{mn}^2},$$

with continuous zero-mode value $t^2/2$ inside the sum. Rectangular exact truncation converges monotonically from below, with error $O(N^{-2-\min(k_1,k_2)})$ (outside the rectangle $\lambda_{mn}\gtrsim N$ and sum the coefficient tails). The log Hessian subtracts the squared score; the score is exact here. This monotonicity and rate do not apply to the general complex tilted Hessian with derivative insertions.

For an independent stationary start the exact direct-$a$ score is $t\mu_1\mu_2$, $\mu_j=\sqrt{s_j}\gamma_j$, whereas the bulk score is $d(t)\mu_1\mu_2$. The omitted first-order stationary score is exactly $(t-d(t))\mu_1\mu_2$. At $t=1$, $\kappa_j=1$, the bulk captures $1-e^{-1}=0.63212056$ of it for all shapes. This is an example where the stationary scalar correction is simple even though the conditional coefficient matrix has infinite rank.

## 10. Numerical verification

**(C.5.10a) Direct-$a$ test.** Use $\kappa_j=1$, $s_j=1$, $\sigma_j=\sqrt2$, $z=1$, $t=1$, $\eta_j=0$, no drift/jumps, and $a=0.2$ with all other cross-correlations zero. The variance start is product gamma. The reference Hessian is obtained by integrating the exact stationary half-moment autocorrelations, independently of Galerkin:

$$\partial_a^2\Psi|_0=2(\mu_1\mu_2)^2\int_0^t(t-r)\prod_j{}_2F_1(-\tfrac12,-\tfrac12;k_j;e^{-\kappa_j r})dr.$$

| $(k_1,k_2)$ | Full Galerkin ($N=128$) | Bulk | Full minus bulk |
|:--|--:|--:|--:|
| $(1/2,1/2)$ | 1.06796191 | 1.04419123 | 0.02377068 |
| $(3/2,3/2)$ | 1.30224393 | 1.18717881 | 0.11506512 |
| $(1/4,3/4)$ | 1.05310711 | 1.03499239 | 0.01811472 |
| $(1.44,1.74)$ | 1.32434307 | 1.20018742 | 0.12415565 |

Only the first row is a pure boundary correction. All others include the noncritical shape residual. At $(1/4,3/4)$ the uncentered reference Hessian is approximately $0.144737686327241$; the absolute errors at $N=12,24,30,48,64,96,128$ are $9.870\times10^{-5},1.941\times10^{-5},1.157\times10^{-5},3.918\times10^{-6},2.026\times10^{-6},8.025\times10^{-7},4.168\times10^{-7}$, consistent with C.5.9d's $N^{-9/4}$ rate.

**(C.5.10b) Effective rank of the direct-$a$ correction.** On $512\times512$ spectral truncations the minimum SVD ranks for relative Frobenius tolerance are:

| $(k_1,k_2)$ | $10^{-4}$ | $10^{-6}$ | $10^{-8}$ | $10^{-10}$ |
|:--|--:|--:|--:|--:|
| $(1/2,1/2)$ | 3 | 5 | 8 | 10 |
| $(3/2,3/2)$ | 3 | 4 | 6 | 8 |
| $(1/4,3/4)$ | 3 | 5 | 8 | 11 |
| $(1.44,1.74)$ | 3 | 4 | 6 | 8 |

These are measured ranks of finite matrices, not certified infinite-dimensional relative errors. The constructive bound C.5.9c supplies a separate uniform absolute certificate. The SVD ranks are much smaller than the conservative quadrature bound. A rank-10 factorization uses $2\times512\times10$ coefficients instead of $512^2$ (about 96% less storage), excluding overhead. This is a storage comparison, not a timing benchmark for the full solver.

**(C.5.10c) Independently forced boundary completion.** In the critical direct-$a$ test, compute the two face loads of C.5.4c separately and propagate using the Galerkin semigroup (here symmetric in the product reference law). Integrate in time with Simpson's rule; no subtraction of the full answer is used to define the response.

| $N$ per factor | Face response | $\lvert\Psi_{g,\pi}+\Psi_w-\Psi_{\rm Galerkin}\rvert$ |
|--:|--:|--:|
| 12 | 0.0237809511 | $1.184\times10^{-5}$ |
| 24 | 0.0237744017 | $3.994\times10^{-6}$ |
| 48 | 0.0237720123 | $1.380\times10^{-6}$ |
| 96 | 0.0237711538 | $4.825\times10^{-7}$ |
| 128 | 0.0237709881 | $3.125\times10^{-7}$ |

At $N=128$, time refinement from 128 to 512 panels changes the face response by $2.18\times10^{-11}$. The residual discrepancy is predominantly spectral, not time-quadrature error in this experiment. This test uses the full Galerkin propagator, and validates the completion formula numerically; it does not establish low-rank acceleration at finite correlation.

**(C.5.10d) Reconstructed C.1–C.4 test.** Use C.3.2's speeds, vol-of-vol and leverages, $\kappa=(3,35)$, $\sigma=(0.30,0.85)$, $\rho=(-0.55,-0.45)$, with $s_j=\sigma_j^2/(2\kappa_j)$ fixed and $\theta_j=k_js_j$ adjusted as the shapes change. Select a five-trading-day one-bar horizon $T=5/252$ years and $z=8i$. Omit independent drift/jumps (their factor is known and log-correlation scores cancel). These are explicitly selected reconstruction settings, not the unrecovered settings of the original tilted-Hessian experiment. Stationary derivatives use pre-history, with reference time integration truncated at $40/(\kappa_1+\kappa_2)$. The Galerkin derivative system uses the differentiated stationary linear equations.

The maximum absolute independent-transform error across the recorded runs is $3.34\times10^{-16}$ (rounded); the maximum first-score error against C.1.3 is $4.52\times10^{-17}$. These verify the baseline and the four first-order channels on this benchmark. The ten log-Hessian entries use C.5.8's edge-safe reference.

| $(k_1,k_2)$ | Max Hessian error, $N=12$ | Max Hessian error, $N=64$ |
|:--|--:|--:|
| $(1/4,3/4)$ | $8.3580\times10^{-5}$ | $1.3680\times10^{-5}$ |
| $(1/2,1/2)$ | $5.0751\times10^{-5}$ | $5.5838\times10^{-6}$ |
| $(3/2,3/2)$ | $5.6617\times10^{-6}$ | $1.1510\times10^{-7}$ |
| $(1.44,1.74)$ | $6.0980\times10^{-6}$ | $1.3619\times10^{-7}$ |

For the difficult pair $(1/4,3/4)$:

| $N$ | Max absolute Hessian difference |
|--:|--:|
| 12 | $8.3580\times10^{-5}$ |
| 24 | $4.0741\times10^{-5}$ |
| 30 | $3.2015\times10^{-5}$ |
| 48 | $1.8993\times10^{-5}$ |
| 64 | $1.3680\times10^{-5}$ |
| 96 | $8.5363\times10^{-6}$ |
| 128 | $6.0760\times10^{-6}$ |

The worst entry is $H_{ab}$ at every recorded truncation. The reference's final quadrature-refinement difference is $5.69\times10^{-10}$; this is a refinement diagnostic, not an independent rigorous error bound. The high-mode decay is slower than for the uncentered direct-$a$ test. These results support the edge-safe expression and the explanation of small-shape spectral error, but do not prove the convergence rate of the general Hessian or explain the specific original $N=24,30$ nonmonotonic errors (original arguments/calibration not recorded here).

**(C.5.10e) Four-direction symplectic bulk.** At $k_1=k_2=1/2$ use the same five-day settings and $\epsilon=(0.15,0.10,-0.05,0.08)$. The driver correlation matrix has minimum eigenvalue $0.34619993>0$. The bulk gives $C_\times=-0.158421239075+0.003723158574i$. Both bulk and Galerkin averages use the same approximate correlated stationary start obtained by the above finite pre-history.

| $N$ | $\lvert\Psi_{\rm full}-\Psi_g\rvert$ |
|--:|--:|
| 12 | 0.000117346881 |
| 24 | 0.000117423153 |
| 48 | 0.000117455991 |
| 64 | 0.000117463096 |

At $N=64$,

$$\begin{aligned}
\Psi_g&=0.991364157646-0.000832490883i,\\
\Psi_{\rm full}&=0.991246699307-0.000831433803i,\\
\Delta\Psi&=-0.000117458340+0.000001057080i.
\end{aligned}$$

Using the product stationary law to average the bulk instead would change that bulk average by $1.59093\times10^{-5}$. This independently demonstrates the need for C.5.6b. The four-direction experiment measures the total boundary correction by subtraction; it is not an independently propagated four-direction face-load test. C.5.10c is the separate face-load verification in the symmetric direct-$a$ case.

## 11. Numerical design that preserves the affine structure

**(C.5.11a) Exact reference + response architecture.** For the full model implement the following two interchangeable references:

| Mode | Reference | Exact correction representation |
|:--|:--|:--|
| All shapes, default | I.5–9 independent affine $h_0$ | C.5.5a nonsingular rank-one volume source |
| Both critical shapes | C.5.1–2 Sp(4) $g$ | C.5.4b two face sources |
| Noncritical diagnostic | C.5.1–2 Sp(4) $g$ | C.5.5b or regularized C.5.5c total residual |

The full correlated propagator is common to these references. The scalar jump/drift multiplier, chronological block composition, natural coordinates and Volume II derivatives are retained. An exact reference plus an exact correction identity does not make evaluation of the correction free; the goal is to approximate **only** the response while retaining analytical control of the backbone. At independence the response vanishes identically, so the design can return the original Volume I transform without any truncation. Use exact C.1 and C.5.8 near independence for derivative checks or a second-order approximation with measured remainder.

An equivalent all-shape quotient form makes the role of the affine solution explicit. Write $h_\epsilon=h_0\,f_\epsilon$ where $h_0\ne0$. Let $A_v$ denote the variance diffusion covariance (diagonal $\sigma_j^2v_j$, off-diagonal $b\sigma_1\sigma_2\sqrt{v_1v_2}$) and $d_z^\epsilon$ the first-order drift of C.5.1a. Product differentiation gives

$$\boxed{\partial_t f_\epsilon+\tfrac12A_v:\nabla^2 f_\epsilon+(d_z^\epsilon+A_v(D_1,D_2)^T)\cdot\nabla f_\epsilon+K_\epsilon\sqrt{v_1v_2}f_\epsilon=0,\quad f_\epsilon(T)=1.}$$

This factors out the exact affine scalar and linear variance exponents, and leaves only a correlation response. Its coefficients need not be real or affine; this is a backward PDE identity, not a new probability measure at complex $z$. Use the additive form if the quotient is poorly scaled. A corresponding quotient by $g$ at critical shape replaces the volume potential by zero in the interior but imposes the Robin condition $\partial_j(h/g)=-(\partial_j\log g)(h/g)$ on face $j$. This is another exact statement of the domain obstruction.

**(C.5.11b) Basis and Kronecker action (canonical signs).** Use IV.3.1's signed orthonormal basis $\ell_n=(-1)^n\sqrt{n!/(k)_n}L_n^{(k-1)}(v/s)$ throughout. C.4.3 lists unsigned Jacobi/derivative entries; the two choices are related by conjugation with $\operatorname{diag}((-1)^n)$. Either is valid, but mixing them is not. In the signed convention, at row $m$, column $n$,

$$\begin{aligned}
J_{nn}&=2n+k,\quad J_{n-1,n}=J_{n,n-1}=\sqrt{n(n+k-1)},\\
(V_\partial)_{nn}&=n,\quad(V_\partial)_{n-1,n}=\sqrt{n(n+k-1)},\\
(\partial)_{mn}&=\frac{(-1)^{m+n+1}}s\sqrt{\frac{(k)_m n!}{(k)_n m!}}\quad(m<n),\\
R_{mn}&=\langle\ell_m,\sqrt v\ell_n\rangle_\pi.
\end{aligned}$$

Other entries of the derivative matrices vanish. For $R$, use generalized Gauss–Laguerre nodes of weight $x^{k-1/2}e^{-x}$, evaluated with the signed basis at $v=sx$; $N$ nodes integrate every degree-$\le2N-2$ polynomial product exactly in exact arithmetic. The derivative insertion is $P=R\partial$, exactly the projected $\sqrt v\partial_v$ on the finite polynomial trial space because differentiation lowers degree. Use stable normalized recurrences and test Gram matrices. Define

$$G_j=\operatorname{diag}(-n\kappa_j)+\eta_jzV_{\partial,j}+c(z)s_jJ_j.$$

For an $N_1\times N_2$ coefficient matrix $X$, the matrix-free backward action is

$$\begin{aligned}
\mathcal G_z[X]={}&G_1X+XG_2^T+j(z)X\\
&+az^2R_1XR_2^T+b\sigma_1\sigma_2P_1XP_2^T\\
&+c_{12}\sigma_2zR_1XP_2^T+c_{21}\sigma_1zP_1XR_2^T.
\end{aligned}$$

This is C.4.3 in consistent signed coordinates, with no explicit $N_1^2N_2^2$ Kronecker storage. C.5.11a's all-shape source can be evaluated analytically in these coordinates. In a single factor the generating-function projections are (IV.3.2)

$$\begin{aligned}
\sum_n\sqrt{(k)_n/n!}\langle\ell_n,e^{Dv}\rangle t^n&=[1-sD-sDt]^{-k},\\
\sum_n\sqrt{(k)_n/n!}\langle\ell_n,\sqrt v e^{Dv}\rangle t^n&=\sqrt s\gamma(1+t)^{1/2}[1-sD-sDt]^{-k-1/2}.
\end{aligned}$$

Use their Taylor coefficients and multiply by the exact scalar factors. The continuum source coefficient matrix is one outer product at each time, multiplied by $K_\epsilon$.

**(C.5.11c) Finite-dimensional exact defect identity.** In elapsed backward duration, let $g_N$ be a differentiable projected reference (preferably $h_{0,N}$) and $X_N$ the C.4 Galerkin solution. On each segment,

$$X_N=g_N+W_N,\qquad W_N'=\mathcal G_z[W_N]+F_N,\qquad F_N=\mathcal G_z[g_N]-g_N'.$$

Use $W_N(0)=X_N(0)-g_N(0)$. This is exact algebra for the finite truncation, regardless of the reference; it is not identical to projecting the continuum source unless the projection commutes with propagation. In particular the finite defect accounts for cutoff leakage and, for a symplectic reference, its domain mismatch. With a factored affine reference $g_N=xy^T$ (assign its scalar to either factor), the defect has rank at most four: the two uncoupled terms combined with $g_N'$ and scalar have rank at most two; the four cross terms have left and right factor spans $(R_jx,P_jx)$ or $(R_jy,P_jy)$ of dimension at most two. At independence the finite defect may still be nonzero because of the projection leakage. Return the exact analytic reference at independence, rather than treating Galerkin leakage as a physical correction.

The difference between C.5.11c's discrete defect and C.5.5a's projected continuum source is a spectral consistency diagnostic. The continuum-source method has exact independence and directly computes only the physical correction; the discrete-defect method is useful as a reference against a finite Galerkin solution. For the critical face approach use the occupation/weak loads of C.5.4c, not a strong generator acting on a reference outside its domain without accounting for the face defect.

**(C.5.11d) Compressed propagation (*proposed*).** Represent $W_N=UV^T$ with rectangular factors. For each segment and time panel use the variation-of-constants formula

$$W_N(\tau+h)=e^{h\mathcal G_z}W_N(\tau)+\int_0^h e^{(h-r)\mathcal G_z}F_N(\tau+r)dr.$$

Each generator term maps a rank-$r$ product to a rank-$\le r$ product. Sum the terms as concatenated factors and recompress with thin QR and SVD; use a tolerance budget for time integration and rank truncation. Candidate time solvers include low-rank Krylov/Arnoldi, exponential splitting with controlled splitting error, or adaptive dynamical low-rank evolution. The generator has up to seven separable terms including the scalar; repeated propagation can increase rank. Do not assume that rank-one or rank-two forcing implies rank-one or rank-two response. The first-order proof C.5.9 is a target for comparison, not a full-semigroup rank theorem. Start with the affine reference, then compare whether the more expensive symplectic reference lowers the response rank at critical shape.

For a fixed finite $N$, a concrete a posteriori bound is available. Regard the coefficient array as a vector with Frobenius norm. Let $\widehat W_N$ be a piecewise differentiable approximation, $r_N=\widehat W_N'-\mathcal G_z[\widehat W_N]-F_N$ its residual, and $\mu_N$ an upper bound on the Euclidean logarithmic norm $\lambda_{\max}((\mathcal G_z+\mathcal G_z^*)/2)$. For an autonomous segment, variation of constants and the semigroup bound give

$$\boxed{\|W_N(t)-\widehat W_N(t)\|_F\le e^{\mu_Nt}\|W_N(0)-\widehat W_N(0)\|_F+\int_0^t e^{\mu_N(t-r)}\|r_N(r)\|_Fdr.}$$

Add $e^{\mu_N(t-t_l)}$ times the norm of each instantaneous compression jump at time $t_l$ if the approximation is discontinuous. Across pieces compose the bounds. A stationary expectation under a coefficient vector $p_N$ has error bounded by $\|p_N\|_2$ times this norm (plus error in $p_N$). This certifies **finite-dimensional** response error given a justified residual and logarithmic-norm bound. It does not bound spectral truncation, stationary pre-history, reference quadrature or shape regularization; these require separate controls. The logarithmic norm may be large for small shapes or complex tilts. A sharper weighted energy estimate is a research task. Neither a dimension-uniform stability constant nor a full-model bound $Ke^{-c\sqrt r}$ has been proved.

**(C.5.11e) Boundary enrichment (*proposed*).** A candidate trial-space augmentation is $\operatorname{span}\{\ell_n,\sqrt v\ell_m\}$, but the second family generally fails the critical normal-Neumann domain condition and can be outside the strong generator domain at small $k$ (the square-root derivative has finite diagonal weighted energy for $k>0$, but the strong generator can be singular). Do not insert such functions into C.4.3's strong polynomial formula. Prefer the exact smooth affine reference and weak face forcing, or construct a boundary-compatible enriched space by analyzing the near-zero asymptotics of the actual response. For noncritical regularization use $v$ variables and test convergence as both $N$ increases and $\delta$ decreases. No acceleration from enrichment has yet been demonstrated.

## 12. Acceptance tests, limitations and roadmap

**(C.5.12a) Acceptance protocol.** All implementations should record physical units, correlation order, basis sign, transform branch, pre-history, cutoff and rank tolerances. Minimum tests:

1. Admissibility: $\mathcal C\succ0$ before constructing the generator. At $z=0$, $P^\epsilon 1=1$ and the stationary gamma marginals are unchanged. For bounded Fourier payoffs use $|\Psi(iu)|\le1$ and conjugate symmetry. Check V's normalization/positivity diagnostics if filtering.
2. Independence: compare to I.5–9's exact normalized Möbius products for a bar, gaps, multiple bars and endpoint tilts. Verify the symplectic identity $\mathsf M^T\mathsf J\mathsf M=\mathsf J$ and the scalar normalization, not just the quotient. Do not discard factors of $e^{b_j\tau/2}$.
3. Critical shape: verify the interior generator identity and both boundary derivative traces, compare the explicit local-time source to the full reference solver. Include nonzero $b$ and both cross-leverages in future independent face-load tests. Treat corner behavior through the regulator law.
4. Derivatives: match C.1.3 in all four directions with stationary pre-history; match C.5.8's Hessian including mixed entries. Compare the contiguous hypergeometric formula with the original C.4.1 table for $k>1/2$, check its diagonal limit and small-shape refinement. Record *all* Hessian entries and not just norms in further tests.
5. Convergence: independently refine $N_1,N_2$, time quadrature, pre-history, response rank, and regularization if used. At the direct-$a$ benchmark require consistency with C.5.9d's positive series. Do not use the nonperturbative complex Hessian's apparent monotonicity as a proof.
6. Performance: compare full C.4 Galerkin, affine-reference response, and critical Sp(4) response at matched accuracy. Record wall time, peak memory, effective ranks, error against the largest independently converged reference, and all tolerance parameters. A small finite rank in one benchmark is not a speedup result. For C.3 calibration applications distinguish numerical accuracy from statistical identifiability.

**(C.5.12b) Status of the claims.**

| Result | Status |
|:--|:--|
| Correlated generator and Hamiltonian block identities | Algebraically derived |
| Exact finite interior closure at both critical shapes | Derived |
| Global closure in the proposed exponent family | Generically obstructed by reflection |
| All-shape independent-affine rank-one response | Exact identity, subject to integrability |
| Critical two-face local-time completion | Exact identity; direct-$a$ numerical verification |
| Regularized noncritical symplectic residual | Exact limit prescription; no numerical rate claimed |
| All-four conditional first-order separable integral | Derived; stationary score recovers C.1.3 |
| Edge-safe second-order formula for all positive shapes | Derived for separated times with continuation; tested in reconstructed benchmark |
| Infinite rank in direct-$a$ equal-speed first-order case | Proved |
| Dimension-independent first-order compression bound in that test case | Proved |
| General first-order uniform rank bound; full four-direction nonlinear compression | Open |
| Original tilted-Hessian discrepancy | Not reproduced at original settings; reconstructed convergence supports truncation explanation |
| Enriched/low-rank full response acceleration | Proposed, not tested |
| Global affine structure of correlated double Heston in $v$ | Excluded generically by C.1.1 |

**(C.5.12c) Connection to the existing volumes.** I.5's exact normalized Möbius flow remains the analytical reference. II.10 supplies bulk matrix derivatives and II's sensitivity framework supplies response differentiation. IV's gamma and Laguerre identities supply response projections and tilted kernels. V's filtering machinery uses the completed conditional transform, not the bulk alone. C.1–C.2 remain the exact local scores and cross-mode identification results. C.3's weak returns-only identification is not cured by a faster solver; correlation still needs external information or regularization. C.4 remains the full-generator reference and the Dyson structure; C.5.8 extends the scope of its second-order insertion table. No modification of the earlier volumes is assumed.

**Summary (design rule).** Preserve the finite affine backbone exactly and complete it at the operator level:

$$\boxed{\text{Exact transform}=\text{exact affine reference}+\text{correlated response},\quad k_j>0}$$

and, where the symplectic reference is admissible,

$$\boxed{\text{Exact transform}=\text{Sp(4) bulk}+\text{boundary/shape completion}.}$$

At critical shape the shape residual is absent, but the infinite-rank boundary response need not be. The first-order test establishes that algebraic infinite rank can coexist with dimension-independent compressibility. This is the precise sense in which the two-factor Möbius architecture survives the correlated extension; the completed law is not itself a finite affine family.

### Sources and reproducibility

- Internal sources: I.1–2 (model and natural coordinates), I.4–5 (generator, normalized Möbius), I.7–9 (stationary and schedule transforms), II.3/10 (sensitivities and matrix derivatives), IV.1–4/9–10 (gamma, Laguerre and tilted kernels), V.1–3/15 (filtering and numerical diagnostics), C.1.0–3 (correlation and score), C.2 (cross modes), C.3.2 (benchmark), C.4.0–3 (Dyson, bivariate gamma, Galerkin).
- Reconstructed scripts/data: `correlation_benchmark.py`, `correlation_benchmark.csv`, `boundary_completion.py`, `boundary_compression.csv`, `boundary_local_time.csv`, `correlated_rebuild.py`, `rebuild_refine.py`, `correlated_rebuild_results.csv`, `correlated_bulk_compare.py`, `correlated_bulk_compare.csv`, `correlated_hessian_reference.npz`. These are the independent reconstructions accompanying this volume. No original Sage files or deleted atlas are required.
- Dependencies: Python 3, NumPy, SciPy. The archived scripts are research prototypes; run with one BLAS thread for small dense matrix operations. The accompanying README explains the working directory and output behavior. The recorded CSV/NPZ outputs are provided for inspection, not claimed to certify arbitrary parameters or the full convergence of the continuum problem.
