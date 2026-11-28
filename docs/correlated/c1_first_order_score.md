# Double Heston with cross-factor correlation
## Volume C.1 — First-order correlation score at the independent model

**Scope.** Volumes I–V assume the two Brownian pairs $(W_1,B_1)$ and $(W_2,B_2)$ are independent (I.1.1). This volume opens the correlated extension. Any diffusive correlation between two square-root factors makes the generator non-affine, because the cross covariation is proportional to $\sqrt{v_1v_2}$ (C.1.1). Rather than abandoning the closed forms, this volume differentiates the exact transforms of Volume I **at zero cross-correlation**. The result (C.1.3) is a closed-form one-dimensional integral for the first-order effect of every cross-correlation on the stationary transform of **any** linear return schedule. It is the score needed to ask, with the information machinery of IV.A, whether factor correlation is identifiable from returns before an engine for the correlated model is built. Identifiers are `C.1.n`; other volumes are cited as `I.n.m`, `IV.A.n` etc.

**Main results.**
- (C.1.3) The score is a Duhamel integral. Its integrand is a closed-form expression in the Volume I Möbius products: a forward tilted gamma scale $S_j(t)$, a backward Riccati value $D_j(t)$, and the gamma half-moment ratio $\Gamma(k_j+\tfrac12)/\Gamma(k_j)$. Jumps and drift cancel exactly.
- (C.1.5) **Second-moment blindness.** To first order, all four cross-correlations act on the mean, variance and every lagged return covariance (any durations, any gaps) only by shifting the three combinations $V,C_1,C_2$ that the independent model already leaves free. Mean/covariance-based calibration therefore cannot detect factor correlation locally. Detection must come from third and higher cumulants or from the CF nonlinearity, i.e. the $\sqrt{S_1S_2}$ factor.

**Verification.** `sage/14_correlated_score.py`, 35 checks, all pass:
- (A) The tilted-gamma lemma C.1.2 via shear insertion in the Möbius product, to $\le 8\times10^{-16}$, and the half-moment by quadrature, to $\le 8\times10^{-16}$.
- (B) Eight exact second-cumulant derivatives (C.1.4) against Cauchy-integral Taylor coefficients of the score, to $\le10^{-10}$ relative, plus vanishing at $z=0$ and conjugate symmetry.
- (C) 20 common-random-number Monte Carlo derivatives of the log CF of the correlated SDE: four directions × (one bar at three frequencies + two-bar schedule at two frequency pairs), $4\times10^5$ paths, Euler $\Delta t=1/4000$, burn-in for $b$. All agree within 4 MC standard errors plus a 2% Euler/finite-difference allowance.

Items marked *(unverified)* are plausible but were not checked.

### 0. Model and notation

**(C.1.0) Correlated double Heston.** Keep I.1.1 and replace its correlation structure by the $4\times4$ correlation matrix of $(W_1,B_1,W_2,B_2)$:
$$
\mathcal C=\begin{pmatrix}1&\rho_1&a&c_{12}\\ \rho_1&1&c_{21}&b\\ a&c_{21}&1&\rho_2\\ c_{12}&b&\rho_2&1\end{pmatrix},
\qquad
\begin{aligned}
a&=\langle W_1,W_2\rangle&&\text{(return–return)}\\
b&=\langle B_1,B_2\rangle&&\text{(variance–variance)}\\
c_{12}&=\langle W_1,B_2\rangle,\ c_{21}=\langle B_1,W_2\rangle&&\text{(cross-leverage)}
\end{aligned}
$$
with $\mathcal C\succ0$. Volume I is $a=b=c_{12}=c_{21}=0$. Write $\epsilon=(a,b,c_{12},c_{21})$. Jumps remain independent of everything.

- Natural coordinates as in I.2.1: $s_j=\sigma_j^2/(2\kappa_j)$, $k_j=\theta_j/s_j$, $\alpha_j=\sigma_j^2/2$, $\eta_j=\rho_j\sigma_j$.
- $\gamma_j=\Gamma(k_j+\tfrac12)/\Gamma(k_j)$, so $E_\pi\sqrt{V_j}=\gamma_j\sqrt{s_j}$.
- A **schedule** is a piecewise-constant argument $\zeta(t)$ on consecutive pieces (bars with $\zeta=z_i$, gaps with $\zeta=0$), and $Y=\int\zeta(t)\,dX_t$. Its stationary transform is $\Psi=E[e^Y]$. This covers the one-bar CF (I.7.1), the two-return transform (I.8) and every multi-bar transform (I.9.2).
- $\mathsf M_{j,\tau}(z)$ is the Möbius matrix of I.5.1. For a time $t$ inside the schedule, let $\mathsf M^{<}_j(t)$ be the earlier-to-later product of all pieces up to $t$ (the current piece truncated at $t$), and $\mathsf M^{>}_j(t)$ the product of the rest. For $t$ before the first piece, $\mathsf M^<=I$ and $\mathsf M^>=\mathsf M_{j,|t|}(0)\,\mathsf M^{\rm seq}_j$.

### 1. Why the correlated model is not affine

**(C.1.1) Perturbation generator.** For $f(y,v_1,v_2)$, with $y$ the running value of $Y$,
$$
\mathcal L_\epsilon=\mathcal L_0+\sqrt{v_1v_2}\;\mathcal D_\epsilon,\qquad
\mathcal D_\epsilon=a\,\zeta^2\partial_{yy}+c_{12}\sigma_2\,\zeta\,\partial_{y}\partial_{v_2}+c_{21}\sigma_1\,\zeta\,\partial_y\partial_{v_1}+b\,\sigma_1\sigma_2\,\partial_{v_1}\partial_{v_2},
$$
where $\mathcal L_0$ is I.4.1 written for $Y$.

The four perturbations share the **single** non-affine factor $\sqrt{v_1v_2}$. On the state space $\mathbb R_+^2$, an affine diffusion matrix must have cross entries between square-root components that vanish on both boundary faces. That forces any affine cross term to be $0$ (Duffie–Filipović–Schachermayer admissibility). So no nonzero $\epsilon$ is affine. Second moments are not closed either: $dE[V_1V_2]$ involves $E\sqrt{V_1V_2}$.

### 2. The tilted gamma law

**(C.1.2) Lemma (tilted law of $V_j(t)$).** At $\epsilon=0$, under the complex measure $e^{Y}dP/\Psi$, the factors are independent and $V_j(t)$ is gamma with shape $k_j$ and complex scale
$$
\boxed{S_j(t)=\frac{\hat s_j(t)}{1-\hat s_j(t)D_j(t)},\qquad \hat s_j=\frac{s_jA^<-L^<}{F^<-s_jB^<},\qquad D_j=\frac{B^>}{F^>},}
$$
with $\mathsf M^<_j(t)=\begin{pmatrix}A^<&B^<\\L^<&F^<\end{pmatrix}$ and $\mathsf M^>_j(t)=\begin{pmatrix}A^>&B^>\\L^>&F^>\end{pmatrix}$. That is,
$$E_\pi[e^{Y}e^{qV_j(t)}]=\Psi\,(1-S_j(t)q)^{-k_j}.$$

*Proof.* Inserting $e^{qV(t)}$ in the backward recursion maps $D\mapsto D+q$. That is the shear $\begin{pmatrix}1&q\\0&1\end{pmatrix}$ between $\mathsf M^<$ and $\mathsf M^>$, and it leaves $C$ unchanged (I.5.1). The stationary transform $[F-sB]^{-k}$ of the sheared product (I.9.2) is $[(F^<-sB^<)(F^>)-(sA^<-L^<)(B^>+qF^>)]^{-k}$. This is $\Psi$ times $(1-Sq)^{-k}$ after dividing by the $q=0$ value. Independence holds because the tilt factorizes across factors at $\epsilon=0$ (I.1.3). ∎

- $\hat s_j=-T$ of I.7.2 for the forward block. For a single bar: at its end $S=s(1-P)$, and at its start $S=s(1+Q)$ (I.7.4). At $z=0$, $S\equiv s$.
- Fractional moments follow: $E_\pi[e^YV_j(t)^{1/2}]=\Psi\,\gamma_j\sqrt{S_j(t)}$. The root is continued from $\sqrt{s_j}$ along $t$ (from $t=-\infty$) and along the argument path from $z=0$. Equivalently, $v^{1/2}=(2\sqrt\pi)^{-1}\int_0^\infty(1-e^{-yv})y^{-3/2}dy$ gives the half-moment as an integral of the gamma transform. The verification uses this form.

### 3. The score

**(C.1.3) Theorem (first-order correlation score).** For every schedule, at $\epsilon=0$ and in every direction $\epsilon$,
$$
\boxed{\partial_\epsilon\log\Psi=\gamma_1\gamma_2\int_{-\infty}^{t_{\rm end}}\sqrt{S_1(t)S_2(t)}\;\Big[a\,\zeta(t)^2+c_{12}\sigma_2\,\zeta(t)D_2(t)+c_{21}\sigma_1\,\zeta(t)D_1(t)+b\,\sigma_1\sigma_2\,D_1(t)D_2(t)\Big]dt.}
$$
It is linear in $\epsilon$. Drift $m$ and the jump parameters $(\lambda,\sigma_J)$ do not appear.

*Proof.* Start the variance at a fixed state at time $-T_0$. Let $u_0(t,y,\mathbf v)=e^{y}\prod_j e^{C_j(t)+D_j(t)v_j}\times(\text{drift/jump factor})$ be the $\epsilon=0$ value function. Duhamel's formula gives
$$\partial_\epsilon E^\epsilon[e^Y]=E^0\!\int_{-T_0}^{t_{\rm end}}\sqrt{V_1V_2}\,\mathcal D_\epsilon u_0\,dt,\qquad \mathcal D_\epsilon u_0=u_0\,[a\zeta^2+c_{12}\sigma_2\zeta D_2+c_{21}\sigma_1\zeta D_1+b\sigma_1\sigma_2D_1D_2].$$
Let $T_0\to\infty$. The $\epsilon$-dependent stationary law is reached for each $\epsilon$, which accounts for the change in the stationary law of $(V_1,V_2)$ under $b$. The integrand decays like $e^{-(\kappa_1+\kappa_2)|t|}$ because $D_j=O(e^{-\kappa_j|t|})$. By C.1.2, $E^0[e^Y\sqrt{V_1V_2}(t)\cdots]=\Psi\gamma_1\gamma_2\sqrt{S_1S_2}\cdots$. Jumps and drift are independent of the Brownians, so they factor out of $\Psi$ and the ratio. ∎

**Remarks.**
- *Structure.* This is a forward–backward formula, the same structure as V.12's smoother. $\hat s_j$ propagates information from the past and $D_j$ from the future. Each piece needs only the prefix and suffix products that II.10's product rule already forms.
- *Before the first bar*, $\zeta=0$, so only the $b$ term contributes. It encodes the first-order change of the stationary law of $(V_1,V_2)$. The $a$ and $c$ directions do not change the law of $(V_1,V_2)$, so for them the integral starts at the first piece.
- *$k$ enters* through $\gamma_j$ and nowhere else, because $\hat s,D,S$ involve only $(\kappa,s,\eta)$ (I.2.1 remark). At fixed $(\kappa_j,s_j,\eta_j)$ the score's $k_j$-dependence is exactly $\gamma_1\gamma_2$.
- *Normalized two-return transform.* The marginal scores of each bar subtract from the joint score. The remainder is the first-order change of I.8's $\mathcal R$, and it is still free of jumps.
- *Numerics.* Gauss–Legendre per piece, with the pre-history split into chunks out to $40/(\kappa_1+\kappa_2)$. The integrand is smooth, so convergence is spectral. Use the scaled Möbius entries of I.5.3a for long pieces. Check $|\arg S_j|<\pi/2$ (asserted in the script) or continue the root.

### 4. Moment corollaries

Let $E_\times=\gamma_1\gamma_2\sqrt{s_1s_2}=E\sqrt{V_1}\,E\sqrt{V_2}$, $\mathcal A_j(\tau)=(1-e^{-\kappa_j\tau})/\kappa_j$ and $c_0=\sigma_1\sigma_2E_\times/(\kappa_1+\kappa_2)$. The latter is the first-order stationary $\partial_b\operatorname{Cov}(V_1,V_2)$. Taylor coefficients of C.1.3 give:

**(C.1.4) Second-cumulant derivatives** (verified to $10^{-10}$ via Cauchy coefficients of C.1.3, and each also derived directly from Itô isometry and the mild CIR solution). For one bar of length $\tau$:

| Direction | $\partial\operatorname{Var}(R_\tau)$ |
|:--|:--|
| $a$ | $2\tau E_\times$ |
| $b$ | $\tfrac12c_0\sum_j(\tau-\mathcal A_j(\tau))/\kappa_j$ |
| $c_{12}$ | $-\sigma_2E_\times(\tau-\mathcal A_2(\tau))/\kappa_2$ |
| $c_{21}$ | $-\sigma_1E_\times(\tau-\mathcal A_1(\tau))/\kappa_1$ |

For bars $H$, $T$ separated by a gap $g\ge0$:

| Direction | $\partial\operatorname{Cov}(R_A,R_B)$ |
|:--|:--|
| $a$ | $0$ |
| $b$ | $\tfrac14c_0\sum_j\mathcal A_j(H)\mathcal A_j(T)e^{-\kappa_jg}$ |
| $c_{12}$ | $-\tfrac12\sigma_2E_\times\mathcal A_2(H)\mathcal A_2(T)e^{-\kappa_2g}$ |
| $c_{21}$ | $-\tfrac12\sigma_1E_\times\mathcal A_1(H)\mathcal A_1(T)e^{-\kappa_1g}$ |

Mean returns are unchanged in every direction.

Mechanisms:
- $a$ adds $2a\sqrt{V_1V_2}$ to $d\langle X\rangle$.
- $c_{12}$ is a leverage channel from $W_1$ shocks into $V_2$, which then feeds the $-\tfrac12V_2$ drift. It has the same sign as ordinary leverage. $c_{21}$ is the mirror image.
- $b$ induces $\operatorname{Cov}(V_1(r),V_2(r'))=c_0e^{-\kappa_2(r'-r)}$ for $r'>r$ (and the mirror for $r'<r$), seen through $\tfrac14\operatorname{Cov}(I_A,I_B)$.

**(C.1.5) Second-moment blindness.** In Volume I the mean, variance and all lagged covariances of bar returns are (III.7, I.2.3)
$$E R_\tau=(m-\tfrac12\textstyle\sum\theta_j)\tau,\quad \operatorname{Var}R_\tau=V\tau+\sum_jC_j\frac{2(\tau-\mathcal A_j(\tau))}{\kappa_j},\quad \operatorname{Cov}(R_A,R_B)=\sum_jC_j\mathcal A_j(H)\mathcal A_j(T)e^{-\kappa_jg},$$
with $V=\theta_1+\theta_2+\lambda\sigma_J^2$ and $C_j=w_j/4-\eta_j\theta_j/2$. By C.1.4, to first order the correlated model has exactly this form, with
$$\delta V=2aE_\times,\qquad \delta C_1=\tfrac14bc_0-\tfrac12c_{21}\sigma_1E_\times,\qquad \delta C_2=\tfrac14bc_0-\tfrac12c_{12}\sigma_2E_\times,$$
at unchanged $\kappa_j$ and mean. The independent model reaches any such shift locally: for example, $\lambda\sigma_J^2$ moves $V$ without touching the $C_j$ or the mean, and $\rho_j$ moves $C_j$ alone. Hence:

- every first- and second-moment statistic, at any sampling, gap or aggregation, has its correlation-score directions inside the span of the independent model's tangent directions;
- the profiled information about $\epsilon$ from such statistics is **zero** at $\epsilon=0$;
- equivalently: $a$ masquerades as jump variance, $c_{12}$ as factor-2 leverage, $c_{21}$ as factor-1 leverage, and $b$ as extra variance-of-variance in both factors.

The confounding breaks only in third and higher cumulants or the full CF. There the $\sqrt{S_1S_2}$ weighting couples the factors, which no independent-model direction can do: in Volume I the log transform is a sum over factors (I.9.2). Note that $M_{22}$ and squared-return covariances are fourth-order and are **not** covered by C.1.5.

### 5. Open items and next steps

1. **Profiled information (the feasibility test).** Feed C.1.3 for the CF and cumulant designs of IV.A and III.19 into the efficient-GMM information and Schur profiling of IV.A.6–7.1 against the 11 Volume I parameters. Report the effective sample size needed for $\operatorname{SE}(\epsilon_i)\approx0.1$. By C.1.5 the information comes entirely from higher-order structure. Expect it to be weak where gamma shape is weak (IV.1.3); this is *unverified* until computed.
2. **Mixed cross-factor cumulants.** C.1.3 is the only source of terms in $\log\Psi$ that are not a sum over factors. Derive the third-cumulant derivatives (e.g. $\partial M_{21}$, $\partial M_{12}$, $\partial\kappa_3$) in closed form from the $z$-expansion of $\sqrt{S_1S_2}$ (II.10 jets) and compare them with the independent tangent space. This is the first place identification can appear.
3. **Higher orders — toward the full correlated transform.** The $n$-th order Duhamel (Dyson) term needs $n$-time tilted moments $E[\prod_i\sqrt{V_j(t_i)}\,e^Y]$ per factor. In the Laguerre basis of IV.3 the tilted propagators act through the modal loadings of IV.6, and $\sqrt v$ has closed-form Laguerre coefficients ($E_\pi[\sqrt V\,\ell_n]\propto(-\tfrac12)_n/\sqrt{n!(k)_n}$ up to sign; *unverified*). The full $\epsilon$-series would then be a sum of products of Volume IV quantities. This is a candidate route to an exact series representation of the correlated model, not just its score.
4. **Interior points.** At $\epsilon\neq0$ the score is no longer C.1.3. Large-$|\epsilon|$ inference needs item 3 or simulation-based methods.

### Sources and status

- Derivation: this volume (2026-11-27), built on I.1–I.9 (Möbius products, stationary transforms, I.7.2's terminal scale), I.4.1 (generator) and III.7 / I.2.3 (moment forms).
- Duffie–Filipović–Schachermayer (2003), *Affine processes and applications in finance*, for the admissibility argument in C.1.1.
- All boxed formulas and C.1.4 are verified numerically by `sage/14_correlated_score.py`. C.1.5 follows algebraically from C.1.4 and the Volume I moment forms. The claim that higher cumulants break the confounding is *unverified* pending item 2.
