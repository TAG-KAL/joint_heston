# Volume C.11 — Moment Domains, Admissibility and Stability

**Scope.** Establish the conditions for a valid stochastic specification, equivalent pricing measure, finite exponential moments, and reliable analytical/numerical evaluation of the Joint P/Q Correlated Double Heston with Jumps. These four requirements are distinct. This volume continues C.6–C.10 and retains original C.5.3–C.5.5's distinction between interior reference and true boundary domain, and C.5.11's distinction between finite numerical errors and continuum convergence.

## C.11.1 — Structural parameter admissibility

### C.11.1a — Canonical domain

The extended 19-parameter vector is

$$\Theta=((\kappa_j^P,\theta_j^P,\sigma_j,\rho_j)_{j=1,2},a,b,c_{12},c_{21},\lambda_P,\lambda_Q,\sigma_J,\mu_J^Q,\kappa_1^Q,\kappa_2^Q,m).$$

Require

$$\kappa_j^P>0,\quad\kappa_j^Q>0,\quad\theta_j^P>0,\quad\sigma_j>0,\quad\lambda_P,\lambda_Q,\sigma_J>0,\quad\mathcal C\succ0,\quad m,\mu_J^Q\in\mathbb R.\tag{C.11.1a}$$

Positive mean reversion is part of the stationary specification; negative speeds can still give finite-horizon nonexplosive CIR-type processes. Natural coordinates are $\alpha_j=\sigma_j^2/2$, $\beta_j=\kappa_j^P\theta_j^P$, $k_j=\beta_j/\alpha_j>0$ invariant across P/Q, $s_j^M=\alpha_j/\kappa_j^M$. States $v_j\ge0$; if $\pi_0\ne0$, require $v_1+v_2>0$ initially.

### C.11.1b — Correlation admissibility

Partition

$$\mathcal C=\begin{pmatrix}C_1&\Gamma\\\Gamma^\top&C_2\end{pmatrix},\quad C_j=\begin{pmatrix}1&\rho_j\\\rho_j&1\end{pmatrix},\quad\Gamma=\begin{pmatrix}a&c_{12}\\c_{21}&b\end{pmatrix}.$$

By the Schur complement,

$$\mathcal C\succ0\iff C_1\succ0,\quad C_2-\Gamma^\top C_1^{-1}\Gamma\succ0.\tag{C.11.1b}$$

Equivalently $\Gamma=C_1^{1/2}MC_2^{1/2}$ with $|\rho_j|<1$ and $\|M\|_2<1$. This is an alternative to the normalized Cholesky parameterization of C.10. Monitor $\lambda_{\min}(\mathcal C)$ and its condition number. A numerical lower eigenvalue bound is a conditioning restriction, not a new no-arbitrage theorem.

## C.11.2 — Finite-horizon pricing-measure admissibility

Recall $h(v)=L\mathbf u+\pi_0E\mathbf u/(v_1+v_2)$, $\pi_0=m+\chi_J^Q-r+q$, density energy $\mathcal A=h^\top\mathcal C^{-1}h$. C.6's stopped-measure argument establishes, under its nonexplosion and boundary conditions,

$$\mathbb E^P[Z_T]=1,\qquad Q\sim P\text{ on }\mathcal F_T,\tag{C.11.2a}$$

$$\mathbb E_t^Q[S_T]=S_te^{(r-q)(T-t)}.\tag{C.11.2b}$$

These do not imply $\mathbb E^P[Z_T^2]<\infty$, $\mathbb E^Q[S_T^2]<\infty$, finite relative entropy or an integrable infinite-horizon perpetual. Equivalence on every finite horizon does not imply equivalence on the infinite-time sigma algebra. Contract-specific no-arbitrage and transversality remain separate.

## C.11.3 — Joint zero-variance boundary

Set $x_j=V_j/\sigma_j^2$, $\mathscr R=x_1+x_2$ (C.11.3a), $K_\Sigma=k_1+k_2$. Under $M$,

$$dx_j=(k_j/2-\kappa_j^Mx_j)dt+\sqrt{x_j}dB_j^M.$$

Define $c_-=1+\min(b,0)$ and $c_+=1+\max(b,0)$ (C.11.3b). Then

$$c_-\mathscr R\le [\mathscr R]'=x_1+x_2+2b\sqrt{x_1x_2}\le c_+\mathscr R.\tag{C.11.3c}$$

Since $|b|<1$, the lower coefficient is positive. The logarithmic Lyapunov proof in C.6.7 shows joint-origin inaccessibility if

$$K_\Sigma\ge c_+.\tag{C.11.3d}$$

Alternatively either $k_j\ge1$ suffices. Neither condition is claimed necessary for the general correlated pair.

### C.11.3e — Exact special case

If $b=0$ and $\kappa_1^M=\kappa_2^M=\kappa$, the radial process is CIR:

$$d\mathscr R=(K_\Sigma/2-\kappa\mathscr R)dt+\sqrt{\mathscr R}\,dB.\tag{C.11.3e}$$

Its gamma shape is $K_\Sigma$, so $K_\Sigma\ge1$ is the exact inaccessibility condition from a positive starting radius.

### C.11.3f — Distinct thresholds

| Threshold | Significance |
|---|---|
| $k_j=1/2$ | Critical square-root coordinate; reflected OU at critical shape |
| $k_j=1$ | Individual CIR boundary inaccessibility |
| $K_\Sigma=1$ | Product-gamma inverse-total-variance integrability threshold |
| $K_\Sigma=2$ | Product-gamma square-integrability threshold for $1/R$ |

Critical shape removes the corresponding interior singular drift but not reflecting-domain effects. Original C.5.3 and C.5.5 establish this distinction.

## C.11.4 — Inverse-total-variance exponential moments

The extended density residual obeys, by C.6.5 and $R=v_1+v_2\ge\sigma_{\min}^2\mathscr R$,

$$|\mathcal R_\pi(v)|\le2|\pi_0|\|M\|_2+\frac{\pi_0^2\|H_E\|_2}{\sigma_{\min}^2\mathscr R},\quad\sigma_{\min}^2=\min_j\sigma_j^2.\tag{C.11.4a}$$

Pathwise finiteness of $\int\mathscr R_s^{-1}ds$ is not sufficient for integrability of its exponential.

### C.11.4b — Radial Lyapunov estimate

Suppose a nonexplosive nonnegative variance process has radial drift $K_\Sigma/2+B(v)$ with $B(v)\ge-K\mathscr R$ for $K\ge0$, radial quadratic variation at most $c_+\mathscr R$, and joint origin inaccessible. Take $f_\nu(R)=R^{-\nu}$, $\nu>0$:

$$f_\nu'=-\nu R^{-\nu-1},\quad f_\nu''=\nu(\nu+1)R^{-\nu-2}.$$

$$\frac{\mathcal L f_\nu}{f_\nu}\le\nu K-\frac{\nu}{2\mathscr R}[K_\Sigma-(\nu+1)c_+].\tag{C.11.4b}$$

Define $\Lambda(\nu)=\frac\nu2[K_\Sigma-(\nu+1)c_+]$.

### C.11.4c–d — Sufficient inverse-potential theorem

If $K_\Sigma>c_+$, maximize $\Lambda$ at $\nu_*=(K_\Sigma-c_+)/(2c_+)$. The resulting bound is

$$\boxed{0\le\lambda\le\Lambda_*=\frac{(K_\Sigma-c_+)^2}{8c_+}.}\tag{C.11.4c}$$

For such $\lambda$,

$$\mathbb E_v\left[e^{\lambda\int_0^\tau\mathscr R_s^{-1}ds}\right]<\infty\tag{C.11.4d}$$

on every finite horizon from $\mathscr R_0>0$ under the stated radial hypotheses.

**Proof.** Choose a smooth positive nonincreasing function $\varphi\ge1$, proportional to $R^{-\nu_*}$ near zero and constant at large radius. The above estimate, and bounded coefficients on the intermediate radial annulus, give $\mathcal L\varphi+\lambda\varphi/\mathscr R\le C_\lambda\varphi$. Apply stopped Itô to $e^{-C_\lambda t+\lambda\int_0^t\mathscr R_s^{-1}ds}\varphi(\mathscr R_t)$. It is a nonnegative local supermartingale. Fatou after localization yields

$$\mathbb E_v[e^{\lambda\int_0^\tau\mathscr R_s^{-1}ds}\varphi(\mathscr R_\tau)]\le e^{C_\lambda\tau}\varphi(\mathscr R_0).$$

Since $\varphi\ge1$, the claim follows. This is a sufficient bound, not a general exact explosion threshold.

### C.11.4e — Interpretation

The weak condition $K_\Sigma\ge c_+$ certifies inaccessibility; the strict margin $K_\Sigma>c_+$ provides positive inverse-potential capacity. Increasing positive variance correlation raises the radial threshold; increasing the combined shape increases this sufficient capacity. Failure of the bound is inconclusive, not proof of divergence.

## C.11.5 — Real tilted measures and master moment domain

### C.11.5a–b — Real Brownian tilt

For real transform arguments the continuous martingale part in $z\Delta X+\omega\Delta\ell$ has loading $zE\mathbf u-\omega\mathcal C^{-1}h$. Its exponential change of measure gives

$$d\mathbf B^{z,\omega}=d\mathbf B^P+[\omega h-z\mathcal CE\mathbf u]dt.\tag{C.11.5a}$$

Under this auxiliary measure the variance dynamics are

$$\begin{aligned}dV_1&=[\beta_1+b_1V_1+\ell_{21}\sqrt{V_1V_2}]dt+\sigma_1\sqrt{V_1}dB_1^{z,\omega},\\dV_2&=[\beta_2+b_2V_2+\ell_{12}\sqrt{V_1V_2}]dt+\sigma_2\sqrt{V_2}dB_2^{z,\omega}.\end{aligned}\tag{C.11.5b}$$

Construct this tilt in two stages: the loading $\omega h$ changes the CIR speed to $\kappa_j(\omega)=(1-\omega)\kappa_j^P+\omega\kappa_j^Q$. Finite-horizon nonexplosion still holds for negative extrapolated speeds. The C.6 localization proof applies under joint-boundary admissibility; use a finite nonnegative lower-drift bound even for negative speeds. Then tilt by $zE\mathbf u$; the additional variance drift is at most linear, so upper-bound localization proves its exponential is a true martingale. Neither construction guarantees finiteness of the remaining positive potential.

### C.11.5c–d — Exact real Feynman–Kac representation

Extract the independent Gaussian jump exponent. For real arguments on the jump domain,

$$\Psi_\tau=e^{\tau j}\mathbb E_v^{z,\omega}\left[e^{p^\top V_\tau+\int_0^\tau\mathcal U(V_s)ds}\right],\tag{C.11.5c}$$

$$\mathcal U(v)=c_1v_1+c_2v_2+A_\times\sqrt{v_1v_2}+\tfrac12\omega(\omega-1)\mathcal R_\pi(v).\tag{C.11.5d}$$

The auxiliary Brownian measure is distinct from the normalized tilt of the entire master functional, which includes terminal/integrated potentials. Complex arguments are handled by domination, not complex probability measures.

## C.11.6 — Conservative analytical moment certificate

### C.11.6a–b — Normalize the tilted drift

In $x_j=V_j/\sigma_j^2$ coordinates, radial drift is

$$K_\Sigma/2+b_1x_1+b_2x_2+z(c_{21}\sigma_2+c_{12}\sigma_1)\sqrt{x_1x_2}.$$

An absolute-drift bound is

$$K=\max(|b_1|,|b_2|)+\tfrac12|z(c_{21}\sigma_2+c_{12}\sigma_1)|,\tag{C.11.6a}$$

$$K_\Sigma/2-K\mathscr R\le\operatorname{drift}(\mathscr R)\le K_\Sigma/2+K\mathscr R.\tag{C.11.6b}$$

### C.11.6c–e — Potential envelope

Set

$$Q_R=\begin{pmatrix}\sigma_1^2c_1&\sigma_1\sigma_2A_\times/2\\\sigma_1\sigma_2A_\times/2&\sigma_2^2c_2\end{pmatrix},\qquad B=\max(0,\lambda_{\max}(Q_R)).\tag{C.11.6c}$$

The quadratic potential is bounded above by $B\mathscr R$. With $w=\omega(\omega-1)$,

$$\tfrac12w\mathcal R_\pi\le C_\pi+\Lambda_\pi/\mathscr R,\tag{C.11.6d}$$

$$C_\pi=|w\pi_0|\|M\|_2,\qquad\Lambda_\pi=\frac{\max(w,0)\pi_0^2\|H_E\|_2}{2\sigma_{\min}^2}.\tag{C.11.6e}$$

Inside the real density strip the inverse term is nonpositive and $\Lambda_\pi=0$; more sharply, drop the entire nonpositive total energy $w\mathcal A/2$ when constructing the upper envelope.

### C.11.6f — Terminal payoff envelope

$$d_0=\max(0,\sigma_1^2p_1,\sigma_2^2p_2),\quad p^\top V_\tau\le d_0\mathscr R_\tau.$$

### C.11.6g–h — Dominating scalar Riccati equation

$$d'=\frac{c_+}{2}d^2+Kd+B,\qquad d(0)=d_0.\tag{C.11.6g}$$

Use C.8's exact scalar solver with matrix $A_{\rm bound}=\begin{pmatrix}K&B\\-c_+/2&0\end{pmatrix}$. If its exponential has entries $(A,B_M;L,F)$, then

$$d(\tau)=(Ad_0+B_M)/(Ld_0+F).\tag{C.11.6h}$$

### C.11.6i–j — Master moment sufficient theorem

Suppose structural/auxiliary-measure admissibility holds, $1-2\sigma_J^2\xi>0$, and if $\Lambda_\pi>0$, then $K_\Sigma>c_+$ and $\Lambda_\pi\le\Lambda_*$. If the dominating Riccati solution is finite throughout $[0,\tau]$, the complete master moment is finite:

$$\Psi_\tau(z,p,\omega,\gamma,\xi;v)<\infty.\tag{C.11.6i}$$

**Proof.** Let $\varphi\ge1$ be the nonincreasing inverse-power Lyapunov function from C.11.4, or $\varphi=1$ when no positive inverse potential is present. Use $F(\tau,\mathscr R)=e^{C(\tau)+d(\tau)\mathscr R}\varphi(\mathscr R)$. The cross derivative term $d[\mathscr R]'\varphi'/\varphi$ is nonpositive. The remaining weighted generator ratio is at most

$$j+C_\pi+C_\lambda+\tfrac12K_\Sigma d+(c_+d^2/2+Kd+B)\mathscr R.$$

Set $C'=j+C_\pi+C_\lambda+K_\Sigma d/2$, $C(0)=0$. The resulting $F$ is a supersolution dominating the terminal payoff at duration zero. Localized Feynman–Kac and Fatou yield

$$\Psi_\tau\le e^{C(\tau)+d(\tau)\mathscr R_0}\varphi(\mathscr R_0)<\infty.\tag{C.11.6j}$$

This is a continuum sufficient certificate, not merely a numerical diagnostic. It may reject moments that are in fact finite.

### C.11.6k — Certified horizon

If $d_0>0$ or $B>0$ and $K\ge0$,

$$\tau_{\rm safe}=\int_{d_0}^\infty\frac{dx}{c_+x^2/2+Kx+B}.\tag{C.11.6k}$$

This elementary rational integral is the first positive pole of the dominating quotient. If $d_0=B=0$, the solution stays zero. A finite bound certifies maturities strictly before its pole.

### C.11.6l–n — Signed mean-reversion improvement

Define

$$B_R=\begin{pmatrix}b_1&z(c_{21}\sigma_2+c_{12}\sigma_1)/2\\z(c_{21}\sigma_2+c_{12}\sigma_1)/2&b_2\end{pmatrix},\quad K_+=\lambda_{\max}(B_R),\quad K_-=\max(0,-\lambda_{\min}(B_R)).$$

Then

$$K_\Sigma/2-K_-\mathscr R\le\operatorname{drift}(\mathscr R)\le K_\Sigma/2+K_+\mathscr R.\tag{C.11.6l}$$

Use $K_-$ for the inverse-power bound but retain the signed $K_+$ in the radial Riccati:

$$d'=\frac{c_+}{2}d^2+K_+d+B.\tag{C.11.6m}$$

For $K_+<0$, let $\Delta_R=K_+^2-2c_+B$. When $\Delta_R\ge0$ the equilibria are $d_\pm=(-K_+\pm\sqrt{\Delta_R})/c_+$. The bound is finite on all finite horizons if

$$K_+<0,\quad\Delta_R\ge0,\quad0\le d_0\le d_+.\tag{C.11.6n}$$

The separate inverse condition still applies. Use signed drift by default and absolute drift as independent comparison. When the quadratic polynomial is positive on the increasing path to infinity, the same rational integral with $K_+$ gives the finite explosion time; otherwise do not infer a pole from a formal integral across an equilibrium.

## C.11.7 — Geometry of the moment domain

### C.11.7a–c — Convexity and complex domination

$$\mathfrak D_\tau(v)=\{\mathfrak z\in\mathbb R^8:\Psi_\tau(\mathfrak z;v)<\infty\},\qquad |\Psi(\mathfrak z)|\le\Psi(\operatorname{Re}\mathfrak z).\tag{C.11.7a,b}$$

For two finite real arguments, Hölder implies

$$\Psi((1-\vartheta)\mathfrak z_1+\vartheta\mathfrak z_2)\le\Psi(\mathfrak z_1)^{1-\vartheta}\Psi(\mathfrak z_2)^\vartheta,\quad0<\vartheta<1.\tag{C.11.7c}$$

Thus the domain is convex and the real log transform convex. Convex combinations of certified moment points are certified.

### C.11.7d — Exact Gaussian jump domain

For positive intensities and $\tau>0$ the Gaussian mark integral is absolutely finite precisely when

$$\operatorname{Re}\xi<1/(2\sigma_J^2).\tag{C.11.7d}$$

At and beyond the boundary the absolute jump-square weighted integral diverges. This is exact, unlike the sufficient radial bounds.

### C.11.7e — Local analytical neighborhoods

At the two probability points $(z,\omega)=(0,0),(0,1)$ and the stock point $(1,1)$ with other loadings zero, the quadratic and additional density potentials vanish. For the restricted model the continuous radial bound is locally finite for sufficiently small perturbations at any fixed finite maturity. For the extended model the same holds under $K_\Sigma>c_+$, giving a strictly positive inverse-potential margin. Thus these sufficient conditions establish local open real moment neighborhoods and corresponding holomorphic tube interiors for each fixed horizon. They permit higher cumulants and damped option contours. No uniform-in-maturity neighborhood is asserted.

### C.11.7f — Conditional versus stationary domains

The conditional theorem fixes the initial state. For true stationary $\pi^M$ with gamma marginals, Hölder gives

$$s_1^MD_1+s_2^MD_2<1\ \Longrightarrow\ \mathbb E_{\pi^M}[e^{D_1V_1+D_2V_2}]<\infty\quad(D_j\ge0).\tag{C.11.7f}$$

For the radial envelope $D_j=d/\sigma_j^2$, this is $d[1/(2\kappa_1^M)+1/(2\kappa_2^M)]<1$. If an inverse-power Lyapunov factor is present, check its stationary integrability separately with sufficient Hölder margin. Product-gamma reference inverse moments cannot be taken as evidence for the true correlated stationary law.

## C.11.8 — Riccati explosion versus true moment explosion

| System | Meaning of singularity |
|---|---|
| Scalar affine reference | Independent reference moment failure |
| Symplectic interior reference | Reference Riccati chart failure |
| Radial dominating Riccati | Failure of sufficient full-model certificate |

### C.11.8a — Exact decoupled case

When all cross/rational operators vanish the reference is the actual process. For $D_j'=\alpha_jD_j^2+b_jD_j+c_j$, an increasing real trajectory that encounters no finite equilibrium has explosion time

$$\tau_j^*=\int_{p_j}^\infty\frac{dx}{\alpha_jx^2+b_jx+c_j}.\tag{C.11.8a}$$

The denominator must be positive along the path. Otherwise the trajectory may approach an equilibrium. The affine moment critical time is the first genuine pole of either factor, and positive immigration causes the scalar normalization to diverge at a genuine pole.

### C.11.8b–d — Reference failures in the correlated model

The independent and symplectic reference poles need not coincide with the true moment-explosion boundary. An admissible reference and integrable forcing are required for $h=h_0+w$. On reference failure, consider full weighted generator propagation, a different regular reference, or chronological propagation with the correct terminal functions. Subdivision cannot eliminate true divergence. Every finite matrix exponential is finite even when the continuum moment is infinite.

Distinguish certified finite, unclassified, reference failure and proven divergent. Do not collapse these into a Boolean test.

## C.11.9 — Fourier and Laplace inversion contours

### C.11.9a–b — Characteristic axis and residual noise

$\Phi_M(iu)=\mathbb E^M[e^{iu\Delta X}]$ exists for every real $u$ and $|\Phi_M(iu)|\le1$. Stronger Fourier decay follows from positive definite Brownian covariance. Reorder the driver vector into return and variance pairs $W=(W_1,W_2)^\top$, $B_V=(B_1,B_2)^\top$. Define the Schur complement

$$C_\perp=C_{WW}-C_{WV}C_{VV}^{-1}C_{VW}\succ0.\tag{C.11.9a}$$

Decompose $dW=C_{WV}C_{VV}^{-1}dB_V+C_\perp^{1/2}dU$ with $U$ independent standard Brownian noise. Conditioning on variance-driver paths and jumps leaves a Gaussian residual with variance

$$A_\perp=\int_0^\tau\mathbf u_s^\top C_\perp\mathbf u_s ds\ge\delta_\perp\int_0^\tau\mathscr R_s ds,\quad\delta_\perp=\lambda_{\min}(C_\perp)\sigma_{\min}^2>0.$$

$$|\Phi_M(iu)|\le\mathbb E^M[e^{-u^2A_\perp/2}].\tag{C.11.9b}$$

### C.11.9c–e — Radial Laplace decay theorem

For radial drift at least $K_\Sigma/2-K_-\mathscr R$ and quadratic variation at most $c_+\mathscr R$, let

$$d_\lambda'=\lambda-K_-d_\lambda-\tfrac12c_+d_\lambda^2,\quad d_\lambda(0)=0.\tag{C.11.9c}$$

The negative-exponential supersolution gives

$$\mathbb E_v[e^{-\lambda\int_0^\tau\mathscr R_sds}]\le\exp[-d_\lambda(\tau)\mathscr R_0-\tfrac12K_\Sigma\int_0^\tau d_\lambda(s)ds].\tag{C.11.9d}$$

Indeed its generator ratio is bounded by the time derivative because the exponential derivative is nonpositive and the second derivative nonnegative. Its positive equilibrium $d_\lambda^*=(\sqrt{K_-^2+2c_+\lambda}-K_-)/c_+$ grows as $\sqrt\lambda$, and the solution has this scale uniformly away from time zero for fixed positive duration. Take $\lambda=\delta_\perp u^2/2$. There exist positive $A_\tau,c_\tau$ such that

$$|\Phi_M(iu)|\le A_\tau e^{-c_\tau|u|}.\tag{C.11.9e}$$

Thus the conditional log-return density is continuous and given by $p_M(x)=(2\pi)^{-1}\int_{\mathbb R}e^{-iux}\Phi_M(iu)du$. Constants are parameter- and maturity-dependent; not uniform at zero maturity or singular Brownian correlation.

### C.11.9f — Stock-weighted contour

The stock-martingale identity allows $dQ^S/dQ=e^{\Delta X}/\Phi_Q(1)$, so $\Phi_Q(1+iu)/\Phi_Q(1)=\mathbb E^{Q^S}[e^{iu\Delta X}]$. Conditional Gaussian tilting preserves the residual variance and changes its mean; hence

$$|\Phi_Q(1+iu)/\Phi_Q(1)|\le\mathbb E^{Q^S}[e^{-u^2A_\perp/2}].$$

Under the stock-weighted measure the variance drift adds the cross-leverage terms of C.6.9, obeying radial linear-growth bounds. The same Laplace decay applies. Both contours of the standard two-probability call formula have integrable Fourier tails without requiring the second stock moment.

### C.11.9g — General damped contour

For real displacement $d$, if $\Phi_M(pd)<\infty$ for some $p>1$ and $1/p+1/q_H=1$, conditional Gaussian integration and Hölder give

$$|\Phi_M(d+iu)|\le\Phi_M(pd)^{1/p}\left(\mathbb E^M[e^{-q_Hu^2A_\perp/2}]\right)^{1/q_H}.\tag{C.11.9f}$$

An interior moment contour thus inherits exponential Fourier decay. Choose damping with moment margin rather than at the boundary of a sufficient certificate.

### C.11.9h — Damped European call

Let $k=\log(K/S_t)$, $c(k)=\mathbb E^Q[(e^{\Delta X}-e^k)^+]$. For $\alpha_d>0$ and $\Phi_Q(1+\alpha_d)<\infty$,

$$\int_{\mathbb R}e^{iuk+\alpha_dk}c(k)dk=\frac{\Phi_Q(1+\alpha_d+iu)}{(\alpha_d+iu)(1+\alpha_d+iu)}.\tag{C.11.9g}$$

The identity follows by integrating $k$ up to $\Delta X$ for each outcome. Hence

$$C_t=\frac{S_te^{-r\tau-\alpha_d k}}\pi\int_0^\infty\operatorname{Re}\left[e^{-iuk}\frac{\Phi_Q(1+\alpha_d+iu)}{(\alpha_d+iu)(1+\alpha_d+iu)}\right]du.\tag{C.11.9h}$$

If a positive damping contour is not certified, ordinary $z=0$ and $z=1$ contours remain available. For the two-probability formula, the behavior near frequency zero also requires its usual regularity/limit treatment.

### C.11.9i — Laplace transforms for variance derivatives

$RV_\tau=I_1+I_2+2aI_\times+I_J\ge0$, so $0<\Phi_{RV}^M(-s)\le1$ for $s\ge0$. The nonnegative Laplace axis is always admissible. Using $\sqrt{x}=(2\sqrt\pi)^{-1}\int_0^\infty(1-e^{-sx})s^{-3/2}ds$,

$$\mathbb E^Q[\sqrt{RV_\tau/\tau}]=\frac1{2\sqrt{\pi\tau}}\int_0^\infty\frac{1-\Phi_{RV}^Q(-s)}{s^{3/2}}ds.\tag{C.11.9i}$$

Finite expected quadratic variation under CIR and Gaussian jumps implies finite square-root expectation. No positive realized-variance exponential moment is needed for this representation.

### C.11.9j — Contract-specific domains

| Calculation | Required property |
|---|---|
| Stock, forward, vanilla call | Q first stock moment |
| Damped call | $1+\alpha_d$ stock moment |
| Inverse payoff | Appropriate negative stock moment |
| Variance swap | Expected realized quadratic variation |
| Volatility swap | Laplace axis and square-root expectation |
| Compatible exponential-basis perpetual | Stock–terminal-variance moments when valuing future prices |
| Monetary funding | Price-weighted cash-flow integrability |
| Portfolio variance | Second and mixed gain moments |
| Expected shortfall | Integrable loss tail |
| Infinite-horizon perpetual | Contract-specific transversality and integrable future payments |

The contract should declare its required moments. An inverse contract need not inherit the admissibility of a linear contract on the same stock.

## C.11.10 — Density moments and entropy domains

### C.11.10a–b — Guaranteed strip

Let $\mathcal H_\tau(\omega)=\mathbb E^P[Z_\tau^\omega]$. Strict positivity and unit expectation of $Z$ imply

$$0<\mathcal H_\tau(\omega)\le1\quad(0\le\omega\le1),\qquad |\mathcal H_\tau(\omega)|\le\mathcal H_\tau(\operatorname{Re}\omega)\le1\quad(0\le\operatorname{Re}\omega\le1).\tag{C.11.10a}$$

Mixed functionals use the C.7 Hölder inequality

$$\mathbb E^P[e^AZ^\omega]\le(\mathbb E^P[e^A])^{1-\omega}(\mathbb E^Q[e^A])^\omega.\tag{C.11.10b}$$

### C.11.10c–d — Outside the strip

For real $\omega<0$ or $\omega>1$, $\omega(\omega-1)>0$. The sufficient inverse-potential condition is

$$\omega(\omega-1)\frac{\pi_0^2\|H_E\|_2}{2\sigma_{\min}^2}\le\Lambda_*.\tag{C.11.10c}$$

For $\pi_0\ne0,K_\Sigma>c_+$, set $B_\omega=2\sigma_{\min}^2\Lambda_*/(\pi_0^2\|H_E\|_2)$. The inverse-only interval is

$$\omega_\pm=\frac{1\pm\sqrt{1+4B_\omega}}2,\qquad\omega_-\le\omega\le\omega_+.\tag{C.11.10d}$$

The quadratic potential still imposes its own finite-horizon certificate. A larger absolute continuous premium generally narrows the inverse-only interval. Ordinary endpoint pricing does not require this extra operator.

### C.11.10e — Entropy integrability

By C.10.11, Brownian entropy is $\tfrac12\mathbb E^M\int_0^\tau\mathcal A(V_s)ds$. Quadratic energy has finite expectation by CIR first moments; the bounded residual cross term is harmless. The issue is $\mathbb E^M\int_0^\tau R(V_s)^{-1}ds$. The strict radial condition guarantees a positive inverse exponential moment, hence finite entropy. Alternatively an individual factor with $k_j>1$ supplies an inverse bound when its starting variance is strictly positive. The Gaussian jump entropy is finite under the specified positive parameters.

### C.11.10f — Equivalent measures with infinite entropy

Consider $a=b=c_{12}=c_{21}=\rho_1=\rho_2=0$, $k_1=k_2=1/2$, equal speeds and vol-of-vol coefficients, no variance drift change, and $\pi_0\ne0$. Then $K_\Sigma=1$ and the radial CIR origin is inaccessible from positive radius. But for every positive time,

$$\mathbb E[e^{-s\mathscr R_t}]\sim C_t/s\quad(s\to\infty),\qquad C_t>0.$$

Tonelli applied to $1/\mathscr R_t=\int_0^\infty e^{-s\mathscr R_t}ds$ gives $\mathbb E[\mathscr R_t^{-1}]=\infty$. Density energy is proportional to $1/\mathscr R_t$. The density is nevertheless a true martingale by localization. Stopped entropy identities, followed by increasing stopped information sets (or monotonicity of relative entropy under restriction), establish infinite entropy. Therefore

$$Q\sim P\not\Rightarrow D_{\rm KL}(P\|Q)<\infty.\tag{C.11.10f}$$

A pathwise finite integral need not have finite expectation.

### C.11.10g — Exact inverse-potential benchmark

For the radial CIR special case $d\mathscr R=(K_\Sigma/2-\kappa\mathscr R)dt+\sqrt{\mathscr R}dB$, let $K_\Sigma>1$, $0\le\lambda\le(K_\Sigma-1)^2/8$ and take

$$\nu=\frac{K_\Sigma-1-\sqrt{(K_\Sigma-1)^2-8\lambda}}2,\qquad \lambda=\nu(K_\Sigma-1-\nu)/2.$$

The function $h(R)=R^{-\nu}$ satisfies $\mathcal Lh/h=\nu\kappa-\lambda/R$. The associated stochastic exponential is a true martingale by localization under the shifted CIR shape $K_\Sigma^{(\nu)}=K_\Sigma-2\nu\ge1$, with dynamics $d\mathscr R=(K_\Sigma/2-\nu-\kappa\mathscr R)dt+\sqrt{\mathscr R}dB^{(\nu)}$. Rearranging the density yields

$$\boxed{\mathbb E_R[e^{\lambda\int_0^\tau\mathscr R_s^{-1}ds}]=R^{-\nu}e^{\nu\kappa\tau}\mathbb E_R^{(\nu)}[\mathscr R_\tau^\nu].}\tag{C.11.10g}$$

The right-hand side is an ordinary fractional CIR moment. This is an independent analytic benchmark for the singular density-potential solver, including equality at the critical sufficient coefficient in this special case.

## C.11.11 — Spectral weighted-energy stability

### C.11.11a — True stationary law

Let $\pi^M$ be the actual stationary joint variance law and $\mathcal T_u^M(\tau)f=\mathbb E_v^M[e^{iu\Delta X}f(V_\tau)]$. Jensen gives $|\mathcal T_u^M f|^2\le\mathbb E_v^M[|f(V_\tau)|^2]$. Integrating under the invariant law yields

$$\|\mathcal T_u^M(\tau)f\|_{L^2(\pi^M)}\le\|f\|_{L^2(\pi^M)}.\tag{C.11.11a}$$

No global affinity or reversibility is required.

### C.11.11b — Intermediate density strip

For real $0\le\omega\le1$, tilting by $\omega h$ gives variance CIR speeds $\kappa_j(\omega)>0$ and stationary law $\pi^\omega$. The residual total density energy $\tfrac12\omega(\omega-1)\mathcal A\le0$ and the independent jump-density weight has expectation at most one. The characteristic factor has modulus one. Consequently $|\mathcal T_{u,\omega}f|\le\mathbb E_v^\omega[|f(V_\tau)|]$, and

$$\|\mathcal T_{u,\omega}(\tau)f\|_{L^2(\pi^\omega)}\le\|f\|_{L^2(\pi^\omega)}.\tag{C.11.11b}$$

This does not cover positive real return tilts or positive integrated variance weights.

### C.11.11c — Product-gamma obstruction

The C.9 computational product law is not invariant when $b\ne0$. For the following restricted estimate use measure-specific marginal scales and $k_1,k_2>1$. Let

$$\mathscr B_j(v_j)=\frac{k_j-1/2}{\sqrt{v_j}}-\frac{\sqrt{v_j}}{s_j}.$$

Since $\partial_{v_j}(\sqrt{v_j}\pi_j)/\pi_j=\mathscr B_j$, the product-law forward defect is

$$\frac{\mathcal L_V^*\pi_{\rm ref}}{\pi_{\rm ref}}=d_{12}\mathscr B_1\mathscr B_2.\tag{C.11.11c}$$

The CIR diagonal generators individually preserve their gamma marginals; the mixed derivative creates this defect.

### C.11.11d — Energy identity

For sufficiently regular $f$, including finite polynomials under the shape hypotheses, integration by parts gives

$$\operatorname{Re}\langle f,\mathcal L_V f\rangle_{\pi_{\rm ref}}=-\tfrac12\int(\nabla f)^*\Sigma_V\nabla f\,d\pi_{\rm ref}+\tfrac12d_{12}\int\mathscr B_1\mathscr B_2|f|^2d\pi_{\rm ref}.\tag{C.11.11d}$$

The first term's positive energy is at least $(1-|b|)\sum_j\alpha_j E_j$, where $E_j=\int v_j|\partial_jf|^2d\pi_{\rm ref}$.

### C.11.11e–g — Gamma-weighted Hardy inequalities

For a gamma law with $k>1$, write $F=\int|f|^2d\pi$, $E=\int v|f'|^2d\pi$. Integration by parts gives $(k-1)\int |f|^2/v\,d\pi=F/s-2\operatorname{Re}\int\bar f f' d\pi$. Cauchy–Schwarz and Young imply

$$\int\frac{|f|^2}{v}d\pi\le\frac{2F}{s(k-1)}+\frac{4E}{(k-1)^2},\tag{C.11.11e}$$

$$\int v|f|^2d\pi\le2skF+4s^2E.\tag{C.11.11f}$$

The latter follows by integrating the derivative of $v\pi$ against $|f|^2$ and applying Young. Define

$$C_j=\frac{4(k_j-1/2)^2}{s_j(k_j-1)}+\frac{4k_j}{s_j},\qquad D_j^{\rm en}=\frac{8(k_j-1/2)^2}{(k_j-1)^2}+8.$$

Then

$$\int|\mathscr B_j|^2|f|^2d\pi_{\rm ref}\le C_j\|f\|^2+D_j^{\rm en}E_j.\tag{C.11.11g}$$

### C.11.11h — Cutoff-independent sufficient energy theorem

Use $|\mathscr B_1\mathscr B_2|\le(t|\mathscr B_1|^2+t^{-1}|\mathscr B_2|^2)/2$ for $t>0$. Then

$$\begin{aligned}\operatorname{Re}\langle f,\mathcal L_Vf\rangle\le{}&\mu_{\rm en}\|f\|^2-[(1-|b|)\alpha_1-|d_{12}|tD_1^{\rm en}/4]E_1\\&-[(1-|b|)\alpha_2-|d_{12}|D_2^{\rm en}/(4t)]E_2,\end{aligned}$$

$$\mu_{\rm en}=\frac{|d_{12}|}{4}(tC_1+t^{-1}C_2).$$

A choice of $t$ keeping both energy coefficients nonnegative exists if

$$\frac{|d_{12}|}{4}\sqrt{D_1^{\rm en}D_2^{\rm en}}\le(1-|b|)\sqrt{\alpha_1\alpha_2}\quad\iff\quad |b|\sqrt{D_1^{\rm en}D_2^{\rm en}}\le2(1-|b|).\tag{C.11.11h}$$

Under these sufficient hypotheses, $\operatorname{Re}\langle f,\mathcal L_Vf\rangle\le\mu_{\rm en}\|f\|^2$. For exact orthogonal polynomial Galerkin projection with these measure-specific scales, the logarithmic norm satisfies $\mu_N\le\mu_{\rm en}$ independent of cutoff. This is conservative and restricted to $k_j>1$ and the stated correlation region; it is not a proof of uniform stability in the common physical-scale basis for arbitrary Q parameters.

### C.11.11i — Characteristic generator extension

For endpoint $z=iu$, the covariance energy combines return and variance terms via $(iu f,\partial_1f,\partial_2f)^\top$. Since $\Sigma_Y=G\mathcal CG^\top$, it is at least

$$\lambda_{\min}(\mathcal C)\left[\sum_j\alpha_jE_j+\tfrac12u^2\int(v_1+v_2)|f|^2d\pi_{\rm ref}\right].$$

The imaginary drift does not contribute to real energy and the characteristic jump exponent has nonpositive real part. Repeating the bound with $1-|b|$ replaced by $\lambda_{\min}(\mathcal C)$ gives the sufficient condition

$$|b|\sqrt{D_1^{\rm en}D_2^{\rm en}}\le2\lambda_{\min}(\mathcal C).\tag{C.11.11i}$$

This bounds the endpoint characteristic generator uniformly in frequency and cutoff under the specified measure-specific reference and shape conditions.

### C.11.11j — Real tilt weighted supremum norm

If $d\ge0$ satisfies $c_+d^2/2+K_+d+B\le0$, set $W(v)=e^{d\mathscr R}\varphi(\mathscr R)$. Under the inverse-potential conditions, $(\mathcal L^{z,\omega}+\mathcal U+j)W\le C_WW$. For $\|f\|_W=\sup_v|f(v)|/W(v)$,

$$\|\mathcal T_\tau f\|_W\le e^{C_W\tau}\|f\|_W.\tag{C.11.11j}$$

This is a continuum stability estimate. It does not automatically transfer to the standard Laguerre Galerkin matrices; a compatible discretization and convergence proof remain necessary.

## C.11.12 — Derivative and cumulant admissibility

### C.11.12a — Transform analyticity

For $\Psi(\mathfrak z)=\mathbb E[e^{\mathfrak z^\top Y}]$, a real interior moment point has a neighborhood of finite exponential moments. Polynomial factors are dominated by slightly enlarged weights, using $|x|^n\le n!\varepsilon^{-n}e^{\varepsilon|x|}$. Thus throughout the associated complex tube interior,

$$\partial^{\mathbf n}\Psi=\mathbb E[Y^{\mathbf n}e^{\mathfrak z^\top Y}].\tag{C.11.12a}$$

This supplies the integrability assumption of original II.1.1.

### C.11.12b — Endpoint density derivatives

One-sided density derivatives may exist without an open moment neighborhood. The guaranteed strip alone does not imply arbitrary endpoint density cumulants or finite entropy. The strict radial sufficient condition provides a local moment neighborhood; the critical example of C.11.10f can instead have divergent endpoint density derivatives.

### C.11.12c — Structural derivatives

Existence of a moment at one parameter vector does not prove structural differentiability. Control parameter-dependent domains, uniform moment domination across a neighborhood, weighted semigroup differentiation, changes in boundary shapes, and stationary/filtering distribution sensitivities. C.10 finite-dimensional derivatives are algebraic identities for their selected approximation; convergence to continuum Greeks/Hessians is separate. Function-value convergence alone is insufficient.

## C.11.13 — Numerical verification (reported conversation results)

These illustrative results are reproduced from the conversation and have not been rerun for this Markdown edition. They evaluate sufficient certificates and finite matrix identities, not observed or simulated true moment-explosion times.

### C.11.13a — Benchmark

Use C.9's parameter set:

| Parameter | Factor 1 | Factor 2 |
|---|---:|---:|
| $\kappa^P$ | 3 | 12 |
| $\kappa^Q$ | 4 | 15 |
| $k$ | 1.4 | 0.9 |
| $s^P$ | 0.02 | 0.02 |
| $\sigma$ | 0.346410 | 0.692820 |
| $\rho$ | -0.55 | -0.45 |

$(a,b,c_{12},c_{21})=(0.15,0.10,-0.05,0.08)$, $m=0.08,r=0.04,q=0.01$, $\lambda_P=0.5,\lambda_Q=0.8,\mu_J^Q=-0.05,\sigma_J=0.12$. Reported $\lambda_{\min}(\mathcal C)\approx0.3462$, $\pi_0\approx0.0164824$, $K_\Sigma=2.3$, $c_+=1.1$. This satisfies strict radial admissibility and both computational product-gamma integrability thresholds.

### C.11.13b — Inverse-only certificate

Reported $\Lambda_*=(2.3-1.1)^2/(8\cdot1.1)=0.16363636$ and density multiplier $\pi_0^2\|H_E\|_2/(2\sigma_{\min}^2)\approx0.002100824$. Hence the reported inverse-only interval is $-8.33977\le\omega\le9.33977$. Quadratic potential may narrow the actual moment domain.

### C.11.13c — Absolute vs signed drift

Zero terminal, integrated and jump-square loadings:

| $z$ | $\omega$ | Absolute-drift certified horizon | Signed-drift certified horizon |
|---:|---:|---:|---:|
| 1.00 | 0 | 0.782 yr | All finite horizons |
| 1.00 | 1 | All finite horizons | All finite horizons |
| 1.25 | 1 | 0.561 yr | All finite horizons |
| 1.50 | 1 | 0.503 yr | All finite horizons |
| 2.00 | 1 | 0.437 yr | All finite horizons |
| 3.00 | 1 | 0.363 yr | All finite horizons |
| 0 | 1.50 | 0.290 yr | All finite horizons |
| 0 | 3.00 | 0.159 yr | 0.719 yr |
| 0 | 6.00 | 0.087 yr | 0.233 yr |

Finite bounds exclude their pole. Reported scalar denominator residuals at the absolute-drift roots were at most about $2.23\times10^{-16}$. These are sufficient bounds, not estimates of true moment explosion.

### C.11.13d — Restricted spectral energy test

A separate configuration used $k_1=2,k_2=3,b=0.03$, $\kappa=(3,12)$, $\sigma=(0.35,0.65)$. The reported analytical upper bound was $\mu_{\rm en}\approx5.64576$.

| Modes/factor | Calculated logarithmic norm |
|---:|---:|
| 4 | 0.002272 |
| 8 | 0.002399 |
| 12 | 0.002424 |
| 16 | 0.002434 |

These reported finite systems satisfy the bound, which is very conservative. They do not establish general singular spectral convergence or cutoff-independent stability throughout the extended model.

## C.11.14 — Contract-level no-arbitrage admissibility

For ordinary funded asset value $P_i(Y_t,t)$ and cumulative holder cash flows $D_i$,

$$M_t^{(i)}=e^{-rt}P_i(Y_t,t)+\int_0^t e^{-rs}dD_i(s).$$

The appropriate discounted gains process must be a Q-martingale under the actual settlement/collateral convention. For sufficiently regular Markov contracts with continuous cash-flow rate $d_i$,

$$\partial_tP_i+\mathcal L_QP_i-rP_i+d_i=0.$$

This is a local drift condition; true-martingale integrability remains necessary.

### C.11.14a — Linear perpetual gains

For the zero-value continuously settled contract $dG_i=dF_i-f_iF_i dt$, the local condition is $\mathcal L_QF_i=f_iF_i$. This does not specify a unique quoted price. The actual funding rule, settlement, collateral, anchoring/transversality and cumulative gains integrability are required, particularly for infinite horizon. Volume D develops these contracts.

### C.11.14b — Compatible affine-log-basis moments

If $F_i=S e^{\zeta_{i0}+\zeta_{i1}V_1+\zeta_{i2}V_2}$ is a compatible contract price,

$$\mathbb E_v^M[F_{i,T}^n]=S_t^n e^{n\zeta_{i0}}\Psi_\tau(n,n\boldsymbol\zeta_i,\omega_M,0,0;v).$$

Apply master moment certificates to these future-price moments. Portfolio variance requires the second and mixed gains moments; an affine log basis alone does not imply finite exponential moments.

## C.11.15 — Numerical acceptance and rejection protocol

Proceed in order: structural admissibility; equivalent-measure and stock martingales; continuum moment domain; analytical reference/branch diagnostics; spectral cutoff/rank/residual/quadrature diagnostics; contract-specific settlement, funding, moments and transversality.

### C.11.15a — Mandatory identities

| Test | Identity |
|---|---|
| P normalization | $\Psi(0,0,0,0,0)=1$ |
| Density normalization | $\Psi(0,0,1,0,0)=1$ |
| Stock martingale | $\Psi(1,0,1,0,0)=e^{(r-q)\tau}$ |
| Fourier modulus/symmetry | $\lvert\Phi_M(iu)\rvert\le1$, $\Phi_M(-iu)=\overline{\Phi_M(iu)}$ |
| Density strip and convexity | $0<\mathcal H(\omega)\le1$, log convex |
| Realized-variance Laplace | $0<\Phi_{RV}(-s)\le1$ |
| Gamma marginals | $k_j,s_j^M$ |
| Symplectic identity | $\mathsf M^\top\mathsf J\mathsf M=\mathsf J$ |
| Filter normalization | $e_{00}^\top p_t=1$ |
| Filter derivative normalization | $e_{00}^\top(p_t)_x=0$ |

### C.11.15b — Vanilla option validation

$$\max(0,Se^{-q\tau}-Ke^{-r\tau})\le C\le Se^{-q\tau},$$

$$\max(0,Ke^{-r\tau}-Se^{-q\tau})\le P\le Ke^{-r\tau},\quad C-P=Se^{-q\tau}-Ke^{-r\tau}.$$

Strike monotonicity and convexity: $C_K\le0$, $C_{KK}\ge0$ where differentiable. Test entire surfaces, not just single strikes. Failures may arise from inversion or spectral error, not necessarily financial specification.

### C.11.15c — Status categories

| Status | Meaning |
|---|---|
| `CERTIFIED_FINITE` | Sufficient continuum moment theorem holds |
| `PROVEN_DIVERGENT` | Valid divergence proof |
| `DOMAIN_UNCLASSIFIED` | Sufficient test inconclusive |
| `REFERENCE_SINGULAR` | Selected analytical representation fails |
| `NUMERICALLY_UNSTABLE` | Numerical propagation/projection unreliable |
| `CONVERGENCE_UNVERIFIED` | Numerical estimate not adequately refined |
| `CONTRACT_INADMISSIBLE` | Contract-specific restrictions fail |

These flags should be separable so a reference failure does not overwrite the true moment classification.

## C.11.16 — Implementation specification

Proposed modules: `admissibility/{structural,correlation,boundary,measure_change,inverse_moments,radial_bounds,moment_domain,riccati_charts,fourier_contours,density_domain,weighted_energy,derivative_domain,contract_checks}.py` and tests for martingales, inverse moments, moment certificates, Fourier decay, entropy, spectral stability and no-arbitrage.

```python
certificate = certify_moment(params, args, tau, v, method="signed_radial")
# Return structural/boundary status, jump domain, inverse margin,
# certified horizon, reference chart status, and explicit assumptions.


def evaluate_transform(params, args, tau, v):
    cert = certify_moment(params, args, tau, v)
    if cert.proven_divergent:
        raise MomentExplosionError()
    if cert.structurally_invalid:
        raise AdmissibilityError()
    if not cert.certified_finite:
        return unclassified_result(cert)
    coeff = build_coefficients(params, args)
    ref = select_admissible_reference(coeff, args, tau)
    response = propagate_completed_response(coeff, ref, args, tau)
    diagnostics = verify_numerical_accuracy(response, cert)
    return assemble_result(ref, response, diagnostics)
```

This is a proposed conservative production interface, not working code. Research mode may explore unclassified domains while labeling them uncertified. Reference-space integrability and derivative domains are additional checks even for certified stochastic moments.

## Summary — Foundational C volumes and remaining work

| Volume | Responsibility |
|---|---|
| C.6 | Canonical P/Q measure change, 19-parameter model |
| C.7 | Canonical coefficient families, universal transform |
| C.8 | Scalar Möbius and 4 × 4 symplectic references |
| C.9 | Exact completion, spectral and reduced-order propagation |
| C.10 | Derivatives, adjoints, cumulants and information |
| C.11 | Moment certificates, inversion contours and stability |

The central architecture retains three latent market states and two variance factors, a 4 × 4 reference Hamiltonian, and the four canonical coefficient families at both endpoints. The full correlated process remains non-affine in general; its exact completion is an operator problem. The extended density correction only enters intermediate-density evaluations and derivatives with respect to the density argument.

**Remaining theoretical and numerical work.** The sufficient radial criteria are not a full joint-origin classification or an exact general moment-explosion domain. General spectral convergence (particularly with the singular density operator), continuum structural derivative convergence, broad conditional pricing tests, matched-accuracy runtime and calibration benchmarks remain open. Contract-specific funding, settlement, collateral and infinite-horizon transversality must be established before applying the model to traded perpetuals. The benchmark results in these volumes are not a market calibration or independently reproduced validation suite.

**Next volumes.** D.1 universal derivative contract/cash-flow/gains operators; D.2 European, American and other options; D.3 forwards/futures; D.4 linear perpetuals and funding; D.5 inverse, quanto and alternative settlement; D.6 variance, volatility and path-dependent derivatives; D.7 cross-instrument gains transforms; E.1 joint filtering/calibration; E.2 identification and observation design; E.3 portfolio hedging/profitability.
