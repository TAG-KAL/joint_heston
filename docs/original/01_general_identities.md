# Double Heston with independent jumps
## Volume I — General model identities

**Scope.** Physical-measure, returns-only model with two independent CIR variance factors and independent zero-mean Gaussian compound-Poisson log-price jumps. This volume collects the foundational identities and derivations; derivative formulas, return moments and identification, special functions, and numerical filtering are reserved for later volumes. Equation identifiers use `I.section.number` and are stable references, not chronological conversation numbers.

### 0. Conventions and notation

- Continuous time is in years. $t$ denotes calendar/model time, $\tau$ a duration, and $\delta$ a fixed observation interval. $R_{t,\tau}=X_{t+\tau}-X_t$; $r_n=R_{(n-1)\delta,\delta}$.
- $z$ is the complex return-transform argument; $z=iu$ for characteristic functions, $u\in\mathbb R$. $p,q$ are starting/terminal variance-transform arguments (vectors in the two-factor model). A real $z$ gives a moment-generating transform only on its domain of finiteness.
- $j\in\{1,2\}$ denotes a factor. Suppress $j$ for one-factor formulas. $x,y$ denote variance endpoints; $X$ denotes log price. $m$ is deterministic log-model drift parameter, not the unconditional mean log-return rate.
- $C_\tau(z,q),D_\tau(z,q)$ are affine exponents. Matrix entries are $A,B,L,F$ to avoid collisions with the affine exponents. $G,T,P,Q,Z$ denote auxiliary scalar functions, not probability measures. The physical measure is $\mathbb P$.
- Define $\log$ and noninteger powers by continuous analytic continuation from zero duration/zero arguments wherever the transform exists. Expressions that appear singular are interpreted by their limits when appropriate. Do not independently take principal logarithms of intermediate factors.
- **Units and cross-volume notation.** In this volume all durations and gaps ($\tau,H,T_0,g_0$) are in **years**, and $r_n$ is 1-based. IV.A counts gaps $g$ in **bars** (physical gap $g_0=g\delta$); III.19 and IV.B use years in formulas and bar counts only in numerical examples, and IV.A indexes bars from 0 ($r^{\rm I}_n=r^{\rm IV.A}_{n-1}$). The letter $w$ has two local meanings here: $w=ks^2$ (I.2.1) and, in Section 8, the second transform argument (IV.B writes $v$ for the latter). In I.8.4, $x_j=e^{-\kappa_jg_0}$ is a gap-decay factor, not a variance endpoint; III and IV.B write $x_{j,g}$ or $x_j(g)$, and III's per-bar $x_j=e^{-\kappa_j\delta}$ satisfies $x_{j,g}=x_j^{g}$. Vols II, IV, V use $\beta=\kappa\theta$; Vol I does not.

## 1. The model

**(I.1.1) Dynamics.** Let $S_t=e^{X_t}$, $J_t=\sum_{a=1}^{N_t}Y_a$, $N_t\sim\mathrm{Poisson}(\lambda t)$ with independent increments and $Y_a\stackrel{iid}{\sim}N(0,\sigma_J^2)$. Then

$$
\begin{aligned}
dX_t&=\left(m-\tfrac12(V_{1,t}+V_{2,t})\right)dt+\sum_{j=1}^2\sqrt{V_{j,t}}\,dW_{j,t}+dJ_t,\\
dV_{j,t}&=\kappa_j(\theta_j-V_{j,t})dt+\sigma_j\sqrt{V_{j,t}}\,dB_{j,t},\\
d[W_j,B_j]_t&=\rho_jdt.
\end{aligned}
$$

All cross-factor Brownian covariations vanish; the two driver pairs and their initial states are independent, and jumps are independent of them. When stationary formulas are invoked, initial variances have their independent stationary gamma distributions. Conditional identities do not require stationarity. The structural parameter vector has ten components,

$$\Theta=(\kappa_1,\theta_1,\sigma_1,\rho_1,\kappa_2,\theta_2,\sigma_2,\rho_2,\lambda,\sigma_J),$$

with the log drift $m$ treated separately (see I.1.5). Only returns are observed, never the variance states or individual jumps. Assume $\kappa_j,\theta_j,\sigma_j>0$, $|\rho_j|\le 1$, $\lambda\ge0$, $\sigma_J\ge0$. The interior identification problem uses positive jump parameters and normally distinct speeds, ordered $\kappa_1<\kappa_2$ to remove label switching (IV.A.11's coordinate $\log(\kappa_2-\kappa_1)$ encodes this ordering). The Feller condition $2\kappa_j\theta_j\ge\sigma_j^2$ guarantees the zero boundary is inaccessible from positive states; its violation does not invalidate the nonnegative CIR model.

**(I.1.2) Price convention.** Itô's formula with jumps yields

$$\frac{dS_t}{S_{t-}}=m\,dt+\sum_j\sqrt{V_{j,t}}\,dW_{j,t}+(e^{Y}-1)dN_t.$$

Thus the predictable instantaneous arithmetic price drift is $m+\lambda(e^{\sigma_J^2/2}-1)$. If one instead specifies a compensated arithmetic drift $\mu$, use $m=\mu-\lambda(e^{\sigma_J^2/2}-1)$. The present notes retain the original uncompensated log-model convention. No risk-neutral assumptions are needed.

**(I.1.3) Decomposition.** Set $R^{(j)}_{t,\tau}=-\frac12\int_t^{t+\tau}V_{j,s}ds+\int_t^{t+\tau}\sqrt{V_{j,s}}dW_{j,s}$. Then

$$R_{t,\tau}=m\tau+R^{(1)}_{t,\tau}+R^{(2)}_{t,\tau}+J_{t+\tau}-J_t.$$

The three random contributions are independent unconditionally under the stated initialization, or conditionally on a known starting variance vector. Conditional on an observed return history, the two latent states need not be independent.

**(I.1.4) Quadratic variations.** For the continuous martingale part $X^c$ (or the continuous part of $X$),

$$d[X]^c_t=(V_{1,t}+V_{2,t})dt,\quad d[V_j]_t=\sigma_j^2 V_{j,t}dt,\quad d[X,V_j]_t=\rho_j\sigma_jV_{j,t}dt.$$

Total quadratic variation over a bar is $\int_t^{t+\tau}(V_{1,s}+V_{2,s})ds+\sum_{t<T_a\le t+\tau}Y_a^2$. It is not generally the variance of the log return over that bar. The jump part sums squared *individual* jumps, not the squared net jump of the bar. (Canonical; restated in III.1.2, III.5.5.) Its expectation, $\delta(\theta_1+\theta_2+J_2)$ per bar with $J_2=\lambda\sigma_J^2$, is the scale $s_R^2$ of IV.A.11.

**(I.1.5) Mean return and drift recovery.** Under the stationary initialization, the stochastic integrals have zero mean, $E[V_{j,s}]=\theta_j$ and $E[J_{t+\tau}-J_t]=0$, so

$$E[R_{t,\tau}]=\tau\left(m-\tfrac12(\theta_1+\theta_2)\right),\qquad m=\frac{E[r_n]}{\delta}+\tfrac12(\theta_1+\theta_2).$$

The second form recovers $m$ from the mean bar return once $\theta_1,\theta_2$ are known. A sample-mean plug-in is noisy; if $m$ is profiled this way, its dependence on $\theta_j$ must be carried through any parameter derivative (II.9): $\partial m/\partial\theta_j=\tfrac12$ enters every $\theta_j$ score (V.16.1) and the design Jacobian (IV.A.0, IV.A.10). Alternatively, use the mean-centred transform $\log\Phi_\tau(z)-zE[R_\tau]$ of II.9.2, which is free of $m$ and linear in $(\theta_1,\theta_2,\lambda)$. (Canonical; restated in III.5.2, III.15.1; the per-factor form $E[R^{(j)}_{0,\tau}]=-k\,\partial_z\log G_\tau(0)$ with $\partial_z\log G_\tau(0)=s\tau/2$ is used in IV.B.9.2.)

## 2. Natural parameter coordinates and stationary law

**(I.2.1)** For each factor define

$$s=\frac{\sigma^2}{2\kappa},\qquad k=\frac{\theta}{s}=\frac{2\kappa\theta}{\sigma^2},\qquad \eta=\rho\sigma,\qquad w=ks^2.$$

The inverse map is $\theta=ks$, $\sigma=\sqrt{2\kappa s}$, $\rho=\eta/\sqrt{2\kappa s}$. Equivalently $s=\sqrt{w/k}$, $\theta=\sqrt{kw}$, $\sigma=\sqrt{2\kappa}(w/k)^{1/4}$. Feller is $k\ge1$; admissible leverage is $\eta^2\le2\kappa s$. (Canonical; restated in III.1.1, IV.B.0, V.0.)

**Connection (→ I.7.4, III.16.5, III.18.1, V.16.1):** the generator matrix $\mathsf A(z)$ of I.5.1 involves only $(\kappa,s,\eta)$, so in these coordinates $k$ enters every factor transform only as the exponent $-k$ (I.7.1, I.9.2). This is the structural source of linearity in $\theta_j=k_js_j$ at fixed $(\kappa_j,s_j,\eta_j)$ and of exact merging. Coordinates such as $(\log w,\log k)$ mix the dependence shape $(\kappa,s,\eta)$ with the level exponent $k$, since $s=\sqrt{w/k}$.

**(I.2.2) Stationary density and transform.**

$$\pi(v)=\frac{v^{k-1}e^{-v/s}}{\Gamma(k)s^k},\quad v>0;\qquad H_\pi(q)=E[e^{qV}]=(1-sq)^{-k},\quad \Re q<1/s.$$

Derivation: the zero-flux stationary Fokker–Planck equation is $\kappa(\theta-v)\pi(v)-\frac12(\sigma^2v\pi(v))'=0$. Integrating its logarithmic derivative gives $v^{k-1}e^{-v/s}$, and the gamma integral normalizes it. The transform follows by replacing $1/s$ with $1/s-q$ in the same integral. The joint stationary density is $\pi_1\pi_2$. In particular $E[V]=ks=\theta$ and $\operatorname{Var}(V)=ks^2=w$.

**(I.2.2a) Stationary moments and cumulants.** Expanding $H_\pi$ and its logarithm $-k\log(1-sq)$,

$$E[V^n]=s^n(k)_n,\qquad \operatorname{cum}_n(V)=(n-1)!\,ks^n=(n-1)!\,\theta s^{n-1},$$

where $(k)_n=\Gamma(k+n)/\Gamma(k)$. Consequently $w/\theta^2=1/k$ and $\operatorname{cum}_{n+1}(V)/(n\operatorname{cum}_n(V))=s$ for every $n\ge1$: the scale $s$ is the geometric ratio of the normalized cumulant sequence. Cumulants of the independent factors add, but $V_1+V_2$ is gamma only when $s_1=s_2$. These are latent-variance cumulants, not return cumulants. (Canonical; restated in III.2.1–2.2, IV.1.2, which adds negative and tilted moments; the conditional hierarchy II.5.1 tends to these as $\tau\to\infty$. Shape descriptors: CV $1/\sqrt k$, skewness $2/\sqrt k$, excess kurtosis $6/k$, used in III.19.7. The stationary start $H_0(q)=\prod_j(1-s_jq_j)^{-k_j}$ of V.2.1 is $\prod_jH_{\pi_j}$.)

**(I.2.3) Conditional mean and persistence.**

$$E_x[V_\tau]=\theta+(x-\theta)e^{-\kappa\tau},\qquad t_{1/2}=\log(2)/\kappa.$$

Take expectations in the CIR SDE and solve the resulting linear ODE. Under stationarity, conditioning gives $\operatorname{Cov}(V_t,V_{t+\tau})=we^{-\kappa|\tau|}$. For total variance $\bar V=V_1+V_2$ the covariance is the sum of the two factor covariances, so

$$\operatorname{Corr}(\bar V_t,\bar V_{t+\tau})=\frac{w_1e^{-\kappa_1|\tau|}+w_2e^{-\kappa_2|\tau|}}{w_1+w_2}.$$

(Canonical; restated in II.5.2a, II.5.4, III.2.3, III.1.1 (half-life). It is the $n=1$ case of the Laguerre covariance IV.4.3, since $E_\pi[v\ell_1]^2=ks^2=w$; the two-factor correlation is the $(1,0),(0,1)$ case of IV.5.1.) Full return-moment and correlation formulas are in III.4–III.9.

**Connection (→ III.19.2, IV.B.2.1, III.4.2):** integrating this covariance over two bars of durations $H,T$ separated by gap $g_0$ gives the integrated-variance covariance
$$\operatorname{Cov}(I_A,I_B)=\sum_jw_j\mathcal A_j(H)\mathcal A_j(T)e^{-\kappa_jg_0},\qquad \mathcal A_j(\tau)=\frac{1-e^{-\kappa_j\tau}}{\kappa_j}=g_{j,\tau}(0)\ \text{(I.5.2)},$$
which is $C_V$ of III.19.e1 / IV.B.2.1 without cumulant algebra. With $\mathfrak M_A=\int_A\sqrt V\,dW$, I.1.3–1.4 ($d[W,B]=\rho\,dt$) give $\operatorname{Cov}(\mathfrak M_A,I_B)=\sum_j\theta_j\eta_j\mathcal A_j(H)\mathcal A_j(T)e^{-\kappa_jg_0}$, so the signed leverage curve is $C_L=\operatorname{Cov}(\mathfrak M_A,I_B)=\operatorname{Cov}(R_A+\tfrac12I_A,I_B)$ (III.19.e2), and $\operatorname{Cov}(R_A,R_B)=-\tfrac12\operatorname{Cov}(R_A,I_B)$. The total-variance correlation above is the prototype positive two-mode mixture of III.19.3.

**Connection (→ III.19.9, IV.B.9.2):** for $t_1<t_2<t_3$, the tower property with I.6.2 and I.2.2a gives the stationary third joint cumulant $\operatorname{cum}(V_{t_1},V_{t_2},V_{t_3})=2ks^3e^{-\kappa(t_3-t_1)}$, a fundamental-rate statistic that identifies $s=\operatorname{cum}_3/(2w)$; its return counterpart is a three-bar mixed cumulant of I.9.2.

## 3. Independent jump transform

**(I.3.1)** Conditional on $n$ jumps, the jump sum is $N(0,n\sigma_J^2)$ (point mass at zero for $n=0$). Summing over the Poisson count yields

$$\begin{aligned}
\Phi_{J,\tau}(z)&=E[e^{z(J_{t+\tau}-J_t)}]\\
&=e^{-\lambda\tau}\sum_{n=0}^\infty\frac{(\lambda\tau e^{\sigma_J^2z^2/2})^n}{n!}\\
&=\exp\{\lambda\tau(e^{\sigma_J^2 z^2/2}-1)\}.
\end{aligned}$$

For real $u$, use $z=iu$ to obtain the usual jump CF. Define $\mathcal J_\tau(z)=e^{mz\tau}\Phi_{J,\tau}(z)$, the independent drift/jump multiplier. It multiplies across disjoint intervals, and has the duration semigroup property at the same argument. The jump attenuation rate $B_J(u)=-\tau^{-1}\log\Phi_{J,\tau}(iu)=\lambda(1-e^{-\sigma_J^2u^2/2})$ is III.19.e9 and IV.B.8.1 (there $\Phi_D=\Phi_\tau/\Phi_{J,\tau}$, the jump-free transform); the $n=0$ term $e^{-\lambda\tau}$ is the no-jump probability.

**Connection (→ II.11.2, III.15.4, III.19.8, IV.B.8.2, IV.A.8.1): frequency landmarks from this exponent, each with its criterion.** With $x=\sigma_J^2u^2/2$: (i) $u=\sqrt2/\sigma_J$ ($x=1$) maximizes $|\partial_{\sigma_J^2}\log\Phi_{J,\tau}(iu)|=\lambda\tau(u^2/2)e^{-x}$, equivalently $|\partial_{\log\sigma_J}\log\Phi_J|=2\lambda\tau xe^{-x}$; it is the sensitivity peak in conventional $(\lambda,\sigma_J)$ coordinates (II.11.2, where $\varsigma=x$) and the minimizer of the $r$-sensitivity of IV.B.8.2's two-frequency $\sigma_J^2$ inversion (with partner $\sqrt2u$, $r=1+e^{-1}$). (ii) $u\approx1.23/\sigma_J$ is the peak $\log\sigma_J$ sensitivity of III.15.4's contrast. (iii) $u_{1/2}=\sqrt{2\log2}/\sigma_J\approx1.1774/\sigma_J$ is where $e^{-x}=\tfrac12$, giving $r$ at the midpoint of its interval. (iv) In $(\log J_2,\gamma)$ coordinates (I.3.2) the sensitivity is monotone in $u$, with no peak. These are seeds; the statistically meaningful choice maximizes the nuisance-profiled information $I_{\psi|\nu}$ (IV.A.7.1, IV.A.8.3a).

**(I.3.2) Gaussian limit.** For $J_2=\lambda\sigma_J^2>0$ and $\gamma=1/\lambda>0$,

$$\log\Phi_{J,\tau}(z)=\frac{\tau}{\gamma}\operatorname{expm1}(J_2\gamma z^2/2).$$

As $\gamma\downarrow0$ at fixed $J_2$, this tends to $\tau J_2 z^2/2$. The limiting component is Gaussian with variance $J_2\tau$ (a Brownian component in the process limit); it is in the closure of the finite-activity model, not a finite-intensity jump process. At zero jump contribution the original intensity and size are not separately identifiable. (Canonical for the coordinates $(J_2,\gamma)$ and the limit; restated in II.11.3, III.15.3, IV.A.9, IV.B.8.3 (which adds $\partial_\gamma B_J|_{\gamma=0}=-J_2^2u^4/8$ and the moment restrictions), V.13.5 (scores).)

## 4. Generators and affine structure

**(I.4.1) Full generator.** For a smooth test function $f(x,v_1,v_2)$ with suitable integrability,

$$\begin{aligned}
\mathcal L f={}&(m-\tfrac12\sum_jv_j)f_x+\tfrac12\sum_jv_j f_{xx}\\
&+\sum_j\left[\kappa_j(\theta_j-v_j)f_{v_j}+\tfrac12\sigma_j^2v_j f_{v_jv_j}+\eta_jv_j f_{xv_j}\right]\\
&+\lambda\int_{\mathbb R}[f(x+y,\mathbf v)-f(x,\mathbf v)]\,\nu_J(dy),
\end{aligned}$$

where $\nu_J=N(0,\sigma_J^2)$ is the jump-size probability law, not the intensity measure. The mixed term comes from the two symmetric entries of the covariance matrix and the $1/2$ in the second-order generator. There is no $v_1v_2$ mixed derivative.

**(I.4.2) Fourier-weighted single-factor generator.** Set $f(x,v)=e^{zx}g(v)$ and omit independent drift and jumps. Define

$$\alpha=\sigma^2/2=\kappa s,\quad b(z)=\eta z-\kappa,\quad c(z)=(z^2-z)/2.$$

Then the reduced generator is

$$\mathcal L_z g=\alpha v g''+(\kappa\theta+b(z)v)g'+c(z)vg.$$

**(I.4.3) Affine conditional transform.**

$$F_\tau(z,q;x)=E_x[e^{zR^{(j)}_{0,\tau}+qV_\tau}]=e^{C_\tau(z,q)+D_\tau(z,q)x}.$$

(Here $F_\tau(z,q;x)$ is the conditional transform, not the matrix entry $F$ of I.5.1.)

Substitution of the exponential-affine ansatz into the backward equation $\partial_\tau F=\mathcal L_zF$ gives

$$\boxed{D'=\alpha D^2+bD+c,\quad C'=\kappa\theta D,\quad D_0=q,\ C_0=0.}$$

Indeed, $\partial_\tau F/F=C'+D'x$, while $\mathcal L_zF/F=\kappa\theta D+x(\alpha D^2+bD+c)$. Equate coefficients of $1,x$. These identities apply on the transform domain; finite positive real moments are not automatic. (Canonical; restated in II.2.1.)

**(I.4.4) Two-factor conditional transform.** For known starting vector $\mathbf x$,

$$E_{\mathbf x}[e^{zR_{0,\tau}+\mathbf q\cdot\mathbf V_\tau}]=\mathcal J_\tau(z)\exp\left(\sum_{j=1}^2[C_{j,\tau}(z,q_j)+D_{j,\tau}(z,q_j)x_j]\right).$$

This product form (with I.1.3) is the separability used by the filter: V.2.1's conditional Laplace recursion is I.4.4 with the Möbius solution I.5.1, and V.8.2's factor-wise kernels rest on it. Conditioning on returns couples the factors (I.1.3, V.1.2).

## 5. Solving Riccati through a normalized Möbius matrix

**(I.5.1) Linearization.** Set

$$\mathsf A(z)=\begin{pmatrix} b(z)&c(z)\\-\alpha&0\end{pmatrix},\qquad \mathsf M_\tau(z)=e^{\tau\mathsf A(z)}=\begin{pmatrix} A&B\\ L&F\end{pmatrix}.$$

Let $(U,V)^\top=\mathsf M_\tau(q,1)^\top$. Then $U'=bU+cV$, $V'=-\alpha U$. By the quotient rule, $(U/V)'=\alpha(U/V)^2+b(U/V)+c$, with initial value $q$. Thus

$$\boxed{D_\tau(z,q)=\frac{Aq+B}{Lq+F},\qquad C_\tau(z,q)=-k\log(Lq+F).}$$

The second formula follows from $(\log V)'=-\alpha D$ and $\kappa\theta=k\alpha$. The matrix normalization $\mathsf M_0=I$ and the actual exponential flow matter: arbitrary scalar multiples preserve $D$ but generally change $C$.

**(I.5.2) Explicit matrix exponential.** Define $d=\sqrt{b^2-4\alpha c}$ with the branch continuous from $d(0)=\kappa$. The Cayley–Hamilton identity $\mathsf A^2=b\mathsf A-\alpha cI$ gives $(\mathsf A-bI/2)^2=d^2I/4$. Therefore

$$\mathsf M_\tau=e^{b\tau/2}\left[\cosh(d\tau/2)I+\frac{2\sinh(d\tau/2)}{d}(\mathsf A-bI/2)\right]=fI+g\mathsf A,$$

$$g=e^{b\tau/2}\frac{2\sinh(d\tau/2)}{d},\qquad f=e^{b\tau/2}\cosh(d\tau/2)-\frac b2g.$$

Hence $A=f+gb$, $B=gc$, $L=-\alpha g$, $F=f$. Use continuous limits at $d=0$. A scaled equivalent is $g=e^{(b+d)\tau/2}(1-e^{-d\tau})/d$, $f=e^{(b+d)\tau/2}[(1+e^{-d\tau})/2-b(1-e^{-d\tau})/(2d)]$. When using scaled matrix entries, restore the scalar prefactor in $C$ and stationary transforms. (Canonical for the normalization and branch conventions of I.5.1–I.5.3a; restated in IV.A.2.1 and used in IV.10.2, IV.B.5.1, whose $1/Q_H=f/(sgc)-1$ with $f/g=\tfrac d2\coth(d\tau/2)-\tfrac b2$ is this closed form.)

At $z=0$: $b=-\kappa$, $d=\kappa$, so $g_\tau(0)=\mathcal A_\tau:=(1-e^{-\kappa\tau})/\kappa=-L_\tau(0)/\alpha$ and $\kappa s\mathcal A_\tau=s_\tau$ (I.6.2). This $\mathcal A_\tau$ is the duration function $\mathcal A_j(H)$ of III.4, III.19.2 and IV.B.0 (saturating at $1/\kappa$).

**(I.5.3) Root form.** With $r_\pm=(-b\pm d)/(2\alpha)$, the Riccati equation factors as $D'=\alpha(D-r_-)(D-r_+)$. Separation gives

$$\frac{D-r_-}{D-r_+}=e^{-d\tau}\frac{q-r_-}{q-r_+}.$$

If $H=e^{-d\tau}(q-r_-)/(q-r_+)$, then $D=(r_--Hr_+)/(1-H)$. (Here $H$ is a local ratio, not the bar duration of Section 8.) This form is equivalent to (I.5.1) where defined; the matrix form avoids divisions by root differences in many cases. The root $r_-$ is the $a_*$ of IV.10.1 and V.8.1.

**(I.5.3a) Root Möbius coefficients and the affine constant.** With $E_d=e^{-d\tau}$, the root form is the fractional-linear map

$$D=\frac{(r_--r_+E_d)q+r_+r_-(E_d-1)}{(1-E_d)q+E_dr_--r_+},$$

$$C_\tau(z,q)=\kappa\theta\,r_-\tau-k\log\frac{(1-E_d)q+E_dr_--r_+}{r_--r_+}.$$

The branch-free content is the denominator identity

$$Lq+F=e^{-\alpha r_-\tau}\,\frac{(1-E_d)q+E_dr_--r_+}{r_--r_+},$$

which follows by differentiating both sides in $\tau$ (both satisfy $(\log V)'=-\alpha D$ and equal one at $\tau=0$). The root coefficients define the Möbius map only up to a common scalar; dividing by $r_--r_+$ is exactly the normalization that reproduces $\mathsf M_0=I$, and omitting it changes $C$ by a constant. The logarithm in $C$ must be the continuous one: with principal logarithms the two expressions for $C$ differ by $2\pi ik\,n$ for an integer $n$ (observed numerically at moderate frequencies and half-year durations), which changes $e^C$ whenever $k\notin\mathbb Z$.

**Connection (→ IV.10.1–10.2, V.8.1):** with $s_d=\alpha(1-E_d)/d$ the denominator identity reads
$$Lq+F=e^{-\alpha r_-\tau}\,[1-s_d(q-r_-)],$$
so $(Lq+F)^{-k}$ is the terminal Laplace transform of a complex CIR transition with scale $s_d$ (I.6.2's $s_\tau$ with $\kappa\to d$), tilted by $q-r_-$, times $e^{\kappa\theta r_-\tau}$ ($=e^{a_*\beta\tau}$ in IV/V notation). This is the complex-CIR conjugation of IV.10.1–10.2; IV.10.1's $r_d$ is $E_d$. The same branch warning appears in IV.0, IV.9.1 and IV.A.11. IV.A.11's principal logs over pair spans near half a year are exactly the regime flagged here; accumulating per-piece log denominators along I.9.1 avoids the jumps (unverified for the IV.A.11 patterns).

**(I.5.4) Determinant and composition.**

$$\Delta_M=AF-BL=e^{b\tau},\qquad \mathsf M_{\tau_1+\tau_2}(z)=\mathsf M_{\tau_1}(z)\mathsf M_{\tau_2}(z).$$

For distinct successive arguments, compose the matrices in chronological order from left to right. Composition of Möbius maps corresponds to matrix multiplication; the affine constant terms add along the backward recursion. See section 9. (Canonical; restated in II.2.2, IV.9.1, IV.B.9.2, V.8.1, V.10.2.)

For equal pieces, $\mathsf M_{ah}=\mathsf M_h^a$, and Cayley–Hamilton gives $\mathsf M_h^2=\operatorname{tr}(\mathsf M_h)\mathsf M_h-e^{bh}I$. Hence every entry, and $g_{ah}$, $G_{ah}$, satisfies $X_{a+1}=\operatorname{tr}(\mathsf M_h)X_a-e^{bh}X_{a-1}$ with characteristic roots $e^{(b\pm d)h/2}$. This underlies IV.B.5's $H,2H,3H$ horizon inversion and permits a least-squares fit over any $N\ge3$ arithmetic horizons (unverified as an estimator).

## 6. CIR-only transition (zero return argument)

**(I.6.1)** At $z=0$, let $e_\tau=e^{-\kappa\tau}$. The Riccati flow reduces to

$$\mathsf M_\tau(0)=\begin{pmatrix}e_\tau&0\\-s(1-e_\tau)&1\end{pmatrix},$$

$$D_\tau(0,q)=\frac{e_\tau q}{1-s(1-e_\tau)q},\quad C_\tau(0,q)=-k\log[1-s(1-e_\tau)q].$$

These are the gap/missing-bar propagators ($z=0$) of V.1.3, V.2.2 and V.3.2; in the Laguerre basis they act diagonally, $c_n\mapsto e^{-n\kappa g_0}c_n$ per factor (IV.4.2; tensor rates $\nu_a$ in V.3.2). With $p,q$ inserted, I.7.3 at these entries is III.3.3.

**(I.6.2)** Thus $E_x[e^{qV_\tau}]=[1-s(1-e_\tau)q]^{-k}\exp[e_\tau qx/(1-s(1-e_\tau)q)]$. Matching the noncentral chi-square transform gives

$$V_\tau\mid V_0=x\ \sim\ \frac{s_\tau}{2}\chi'^2_{2k}(2xe_\tau/s_\tau),\qquad s_\tau=s(1-e_\tau).$$

This holds for $\tau>0$, including $x=0$ (central gamma limit). Equivalently, as a Poisson mixture of gammas (expand the exponential in powers of $q/(1-s_\tau q)$):

$$N\mid V_0=x\sim\operatorname{Poisson}(xe_\tau/s_\tau),\qquad V_\tau\mid N\sim\operatorname{Gamma}(\text{shape }k+N,\ \text{scale }s_\tau).$$

This is also an exact endpoint sampler; it does not simulate the integrated variance exactly. The conditional mean and variance are $\theta+(x-\theta)e_\tau$ and $ks_\tau^2+2xe_\tau s_\tau$ (the full conditional cumulant hierarchy is II.5.1). Stationarity follows also by multiplying $e^{C_\tau(0,q)}H_\pi(D_\tau(0,q))=(1-sq)^{-k}$. Special-function density formulas are IV.2.1–2.2 (Bessel density, CDF), IV.2.3 (detailed balance) and IV.4.2 (Hille–Hardy spectral form). (Canonical for the law and the sampler; restated in IV.2.1 with $r=e_\tau$; statistical restatement of the conditional cumulants in III.3.1; the sampler remark is repeated in V.10.3.)

**Connection (→ V.9.1, V.9.3):** the exact conditional law makes V's grid-design quantities non-asymptotic. With $e=e^{-\kappa\delta}$, $E[(V_\delta-x)^2\mid x]=ks_\delta^2+2xes_\delta+(\theta-x)^2(1-e)^2$, valid uniformly including near zero (higher moments from II.5.1). Cell transition probabilities $\int_{C}p_\delta(y\mid x)dy=\sum_N\operatorname{Pois}(N;xe/s_\delta)\,[\Gamma\text{-CDF}_{k+N,s_\delta}]_C$ are Poisson sums of regularized incomplete-gamma differences.

## 7. Stationary marginal and two-endpoint transforms

**(I.7.1) Marginal.** Integrate the conditional affine transform over the stationary gamma law:

$$\phi_\tau(z)=E_\pi[e^{zR^{(j)}_{0,\tau}}]=e^{C_\tau(z,0)}(1-sD_\tau(z,0))^{-k}=G^{-k},\qquad G=F-sB.$$

The last equality uses $D=B/F$, $C=-k\log F$. In this volume $\phi$ denotes a complex-argument transform; its characteristic-function restriction is $\phi(iu)$. For both factors,

$$\Phi_\tau(z)=\mathcal J_\tau(z)\prod_{j=1}^2G_{j,\tau}(z)^{-k_j}.$$

(Canonical; restated in IV.6.1, IV.B.8.1, and for composed blocks in IV.A.2.2 with $\mathsf M_\tau\to\mathsf M^{\rm seq}$ of I.9.1. Differentiating in $\tau$ gives $\partial_\tau\log\phi=-kcT$, II.2.3, II.7.1.)

**(I.7.2) Terminal-state transform.** Define $T=(L-sA)/G$. Then

$$E_\pi[e^{zR^{(j)}+qV_\tau}]=[G+(L-sA)q]^{-k}=\phi_\tau(z)(1+Tq)^{-k}.$$

**(I.7.3) Full stationary endpoint transform.** Starting-state weighting by $e^{pV_0}$ replaces $D$ by $p+D$ in the gamma transform:

$$\begin{aligned}
\mathcal T_\tau(z,p,q)&=E_\pi[e^{zR^{(j)}+pV_0+qV_\tau}]\\
&=\left[(1-sp)(Lq+F)-s(Aq+B)\right]^{-k}.
\end{aligned}$$

For the two-factor model, multiply the two copies and $\mathcal J_\tau(z)$. The formula requires the relevant joint exponential moments to exist, or appropriate analytic continuation within the transform domain. (Canonical; restated in II.5.3–5.4 with $S=s(1+Q)$, $T=s(P-1)$, $U=sL/G=s^2(Z+P-Q-1)$, and at $z=0$ in III.3.3.) In the functions of I.7.4,
$$\mathcal T_\tau(z,p,q)=\phi_\tau(z)\,[1-s(1+Q)p+s(P-1)q-s^2(Z+P-Q-1)pq]^{-k}.$$

**(I.7.4) Directional auxiliary functions.** Define

$$P=1+T/s,\qquad Q=\frac{sB}{G}=\frac{sD_\tau(z,0)}{1-sD_\tau(z,0)},\qquad Z=\frac{A+sB}{G}.$$

Using (I.5.2),

$$P=-\frac{g(\eta z+sc)}{G},\quad Q=\frac{sgc}{G},\quad Z=\frac{f+gb+sgc}{G}.$$

At zero argument, $P=Q=0$, $Z=e^{-\kappa\tau}$, $G=1$, $T=-s$. $P$ is associated with the end of the earlier bar; $Q$ with the start of the later bar. Precisely, from $F/G=1+Q$ and $-T=s(1-P)$, the return-tilted endpoint means are $E_\pi[e^{zR}V_0]/\phi=\theta(1+Q)$ and $E_\pi[e^{zR}V_\tau]/\phi=\theta(1-P)$ (III.6.1). In matrix entries, $P=(F-sB+L/s-A)/G$.

**Connection (→ IV.6.1–6.3, V.3.1, V.3.3, II.5.3): $P,Q,Z$ generate the Fourier-weighted Laguerre endpoint coefficients.** With $p=-t_1/[s(1-t_1)]$, $q=-t_2/[s(1-t_2)]$ in I.7.3 and the generating function $\sum_nL^{(k-1)}_n(x)t^n=(1-t)^{-k}e^{-xt/(1-t)}$,
$$\frac{1}{\phi_\tau(z)}E_\pi\Big[e^{zR}\sum_{n,m}L^{(k-1)}_n(V_0/s)L^{(k-1)}_m(V_\tau/s)\,t_1^nt_2^m\Big]=(1+Qt_1-Pt_2-Zt_1t_2)^{-k}$$
(= IV.6.1 with $t_1=-t$, $t_2=-h$ in IV's signed basis; canonical there). Hence $E_\pi[e^{zR}L^{(k-1)}_n(V_\tau/s)]=\phi\,(k)_nP^n/n!$ and $E_\pi[e^{zR}L^{(k-1)}_n(V_0/s)]=\phi\,(k)_n(-Q)^n/n!$ (all-order extension of II.5.3's $n=1$ identities); in the signed orthonormal basis $\ell_n=(-1)^n\sqrt{n!/(k)_n}L^{(k-1)}_n(\cdot/s)$ of IV.3, $-\sqrt kP$ and $\sqrt kQ$ are the first end- and start-mode responses, and $F^\ell_{n0}=\sqrt{(k)_n/n!}(-P)^n$, $F^\ell_{0n}=\sqrt{(k)_n/n!}\,Q^n$ (V.3.1, V.3.3). At $z=0$ the generating function is the Hille–Hardy CIR kernel $(1-e^{-\kappa\tau}t_1t_2)^{-k}$, so $Z$ is the Fourier deformation of the CIR eigenvalue and $Z-PQ$ below is the discriminant of the bilinear form. $k$ enters only through the normalization $\sqrt{(k)_n/n!}$, consistent with the $k$-independence of $P,Q$. The exact identity

$$\boxed{(1-z)P=(\chi+z)Q,\qquad \chi=2\eta/s-1=4\kappa\rho/\sigma-1}$$

follows by inserting $c=z(z-1)/2$; its cross-multiplied form is valid at removable zeros where the ratio $P/Q$ is undefined. Where defined, $P/Q=(\chi+1)/(1-z)-1$. (The atlas writes $\beta=\chi+1=4\kappa\rho/\sigma$ for the same shape ratio; this is not the $\beta=\kappa\theta$ of Vols II, IV, V.) Consequences: $P,Q$ depend on $(\kappa,s,\eta)$ and the duration but not on $k$ (equivalently not on $\theta$ at fixed $\kappa,s,\eta$); and $\rho=0$ gives $\chi=-1$, hence $P=-Q$. At $\chi=0$ ($\eta=s/2$, $\rho=\sigma/(4\kappa)$), $P=zQ/(1-z)=O(z^2)$, so the first end mode is invisible to linear returns (IV.6.4) and $p_1=0$ (the degeneracy of III.13.3; III.14.4 survives it because it uses $PQ$). (Canonical; restated in II.2.4 as $scP=-(\eta z+sc)Q$, i.e. this identity times $-sz/2$ since $\eta z+sc=\tfrac{sz}{2}(\chi+z)$; in IV.6.4 as $A_n/B_n=[-(\chi+z)/(1-z)]^n$; in III.19.6, IV.B.0.)

**Connection (→ II.7.3, III.19.2, IV.B.0, II.7.4, I.10.1): Taylor coefficients and the role of $\chi$.** Write $P=\sum_{n\ge1}p_nz^n$, $Q=\sum_{n\ge1}q_nz^n$. From $Q=sgc/G$ with $c=-z/2+O(z^2)$, $G(0)=1$, $g_\tau(0)=\mathcal A_\tau$ (I.5.2): $q_1=-s\mathcal A_\tau/2=-s_\tau/(2\kappa)$. The $z$ and $z^2$ coefficients of the boxed identity give $p_1=\chi q_1$ and $p_2=\chi q_2+(1+\chi)q_1$, so $p_2q_1-p_1q_2=(1+\chi)q_1^2$ (used for $M_{21}-M_{12}$ at I.8.3). $\chi$ also controls the second-order quantities: $\operatorname{Var}(R^{(j)}_\tau)=\theta\tau-\theta s\chi(\tau-\mathcal A_\tau)/(2\kappa)$ (II.7.4, since $s/2-\eta=-s\chi/2$), and the I.10.1 coefficients are $\rho\kappa/\sigma=(\chi+1)/4$, $\rho\kappa/\sigma-\tfrac12=(\chi-1)/4$. Thus $\chi_j=0\iff p_{j,1}=0\iff$ factor $j$ is absent from the lag covariance $M_{11}$ (II.8.4 $a_j=-k_jp_1q_1$) $\iff$ its finite-duration variance correction vanishes.

Another useful determinant identity is

$$Z-PQ=\frac{\Delta_M}{G^2}.$$

To verify it, substitute the definitions and use $AF-BL=\Delta_M$. (Canonical; restated in II.5.4 as $U-ST=s^2(Z-PQ)$, IV.6.1, IV.B.9.2 with $\Delta_M=e^{b\tau}$.) For a composed block (I.9.1) with $G_*=F_*-sB_*$ and $P_*,Q_*,Z_*$ defined from $\mathsf M^{\rm seq}$ in the same way, I.5.4 gives $Z_*-P_*Q_*=\exp(\sum_lb(z_l)\tau_l)/G_*^2$ (gap pieces have $b(0)=-\kappa$ and count with their durations), a free branch/scaling check for IV.A.2.2 and IV.A.11. The single-bar identity $(1-z)P=(\chi+z)Q$ does not in general survive for composed blocks (IV.A.2.2).

These functions reappear in II.2.4, II.5.3–5.4, II.7 (derivatives), III.6.1 (tilted endpoint means), III.9.3, III.13.4 (directional inversion), III.14.1 (duration response), III.14.4 (high-frequency limit), IV.6.1–6.4 (Laguerre responses), IV.A.2.2 (block versions) and V.3 (observation operators).

## 8. Exact dependence between two nonoverlapping returns

Take an earlier bar of duration $H$, a gap $g_0\ge0$, and a later bar of duration $T_0$. Denote the returns by $R_A,R_B$ and their transform arguments by $z,w$ (here $w$ is a transform argument, not $ks^2$; IV.B writes $v$). Durations and gaps are in years; a gap of $g$ bars is $g_0=g\delta$. Let $\Psi=E[e^{zR_A+wR_B}]$. Assume stationary starting variances. The gap may contain unobserved returns; their transform argument is zero. No overlap is allowed for the independent-jump cancellation below.

**(I.8.1) Independent-component cancellation.** By independence and disjoint jump increments,

$$\mathcal R_{H,T_0,g_0}(z,w)=\frac{\Psi(z,w)}{\Phi_H(z)\Phi_{T_0}(w)}$$

is independent of deterministic drift and jump parameters wherever the denominator is nonzero. It equals the normalized diffusion-only transform. This does not claim that finite-sample estimation is unaffected by jumps: the empirical variance of the transform statistics still depends on them. The exact sampling covariance is IV.A.3–4 (restated in IV.A.5, IV.B.1.1, IV.B.7.1); III.16.4 gives the iid benchmark $E|\hat\Phi-\Phi|^2=(1-|\Phi|^2)/n$ and the model-based CF covariance via I.9.2.

**(I.8.2) Collapsed two-bar identity.** For one factor let $D_2=D_{T_0}(w,0)$, $C_2=C_{T_0}(w,0)$, and $e=e^{-\kappa g_0}$ (the gap-decay factor, $=x_j$ of I.8.4; not the bar decay $e_\tau$ of I.6.1). Propagate the terminal exponent backward through the gap using (I.6.1):

$$D_g=\frac{eD_2}{1-s(1-e)D_2},\qquad C_g=-k\log[1-s(1-e)D_2].$$

Use (I.7.2) for the earlier bar with terminal argument $D_g$:

$$\Psi_j=e^{C_2+C_g}\phi_H(z)(1+T_H(z)D_g)^{-k}.$$

Divide by $\phi_H(z)\phi_{T_0}(w)$ and simplify:

$$\frac{\Psi_j}{\phi_H(z)\phi_{T_0}(w)}=\left[\frac{1-sD_2+eD_2(s+T_H(z))}{1-sD_2}\right]^{-k}.$$

Consequently the two-factor result is

$$\boxed{\mathcal R_{H,T_0,g_0}(z,w)=\prod_{j=1}^2[1+P_{j,H}(z)Q_{j,T_0}(w)e^{-\kappa_jg_0}]^{-k_j}.}$$

For daily/equal bars $r_n,r_{n+h}$, $h\ge1$, take $H=T_0=\delta$, $g_0=(h-1)\delta$. An adjacent bar has gap zero, not $\delta$. The normalized transform tends to 1 as the gap grows, and equals 1 if either argument is zero. Reversing return order exchanges arguments/horizons but generally does not leave the expression unchanged. The log of the ratio, continuously chosen from zero arguments, is $-\sum_j k_j\log(1+P_jQ_je^{-\kappa_jg_0})$. (Canonical; restated in III.7.1, IV.B.0 ($\mathscr L$), and re-derived as a spectral sum in IV.7.3 and as a Laguerre filter step in V.3.1/V.3.3; see I.8.4. With $e=1$ the bracket above is III.14.4's $1+B^-=(1+TD)/(1-sD)$.)

**Connection (→ III.19.5, IV.B.1.2):** since $Q(0)=0$, the one-sided response is $\partial_w\log\mathcal R|_{w=0}=-\sum_jk_jP_{j,H}(z)\,q_{j,1}(T_0)\,e^{-\kappa_jg_0}$, which has exactly the two fundamental modes. Generalizing to blocks, I.9.1 replaces $P,Q$ by $P_*,Q_*$ (IV.A.2.2, IV.A.4.2); this closed form is the direct evaluator for IV.A.4.2's early gaps.

**(I.8.3) Exact time asymmetry.** Take equal bars ($H=T_0$, so $P,Q$ are evaluated at the same duration) and compare the two orderings of the arguments. Multiplying the directional identity of (I.7.4) at $z$ and at $w$ gives, for each factor,

$$\boxed{(1-z)(1-w)\left[P(z)Q(w)-P(w)Q(z)\right]=(\chi+1)(z-w)\,Q(z)Q(w).}$$

On the Fourier axis $z=iu$, $w=iv$, where $1-z\ne0$, this reads $P(iu)Q(iv)-P(iv)Q(iu)=i(\chi+1)(u-v)Q(iu)Q(iv)/[(1-iu)(1-iv)]$. Hence the asymmetry of the log transform,

$$\log\mathcal R(z,w)-\log\mathcal R(w,z)=-\sum_jk_j\log\frac{1+P_j(z)Q_j(w)e^{-\kappa_jg_0}}{1+P_j(w)Q_j(z)e^{-\kappa_jg_0}},$$

is free of drift and jumps. It equals $\log\Psi(z,w)-\log\Psi(w,z)$ because the marginal factors cancel. Each factor's contribution vanishes identically when $\rho_j=0$ ($\chi_j+1=0$). Nonzero factor contributions can still cancel between factors. This is a directional signature of leverage, distinct from the marginal phase: zero leverage does not imply zero marginal phase, because of the $-V/2$ drift. (Canonical; restated in III.19.6–19.7 as III.19.e7–e8, which add the lowest Taylor term $(M_{12}-M_{21})(zw^2-z^2w)/2$, and used in IV.A.8.1's leverage row: the per-factor asymmetry is proportional to $(\chi_j+1)(u-v)$, so unequal frequencies are required; reversing all frequencies only conjugates, I.11.)

**Unequal durations (→ IV.B.7.1).** Because I.7.4 holds at each duration separately, swapping durations together with arguments gives, for any $H,T_0$,
$$(1-z)(1-w)\left[P_H(z)Q_{T_0}(w)-P_{T_0}(w)Q_H(z)\right]=(\chi+1)(z-w)\,Q_H(z)Q_{T_0}(w),$$
and the corresponding log asymmetry $\log\mathcal R_{H,T_0}(z,w)-\log\mathcal R_{T_0,H}(w,z)$ is again free of drift and jumps; equal bars are the case $H=T_0$.

**Connection (→ III.9.1, III.4.2): exact closed form of $M_{21}-M_{12}$.** For equal bars, $p_2q_1-p_1q_2=(1+\chi)q_1^2$ (I.7.4) with III.8.2's amplitudes gives
$$M_{21}(g_0)-M_{12}(g_0)=-\sum_j\theta_j\eta_j\,\mathcal A_{j,\delta}^2\,e^{-\kappa_jg_0},$$
two modes only (the $2\kappa_j$ harmonics cancel), linear in $\theta_j$ at fixed $(\kappa,s,\eta)$, with each factor's term vanishing iff $\rho_j=0$; it is $-C_L$ of III.19.e2. Corollary: $M_{21}-M_{12}-2M_{11}=-\tfrac12\sum_jw_j\mathcal A_{j,\delta}^2e^{-\kappa_jg_0}=-\tfrac12\operatorname{Cov}(I_A,I_B)$ (I.2.3). (Checked numerically to $10^{-38}$ in the I×III review.)

Further forms: the $w$-linear part of the boxed identity (with $P(0)=Q(0)=0$, $p_1=\chi q_1$) is III.9.3's residue relation $zg=\chi[(1-z)f-g]$ and III.9.3a's channel; III.13.4 inverts it. Per Laguerre mode, $\mathcal R(z,w)-\mathcal R(w,z)=\sum_n\frac{(k)_n}{n!}(-1)^n[(P(z)Q(w))^n-(P(w)Q(z))^n]e^{-n\kappa g_0}$ per factor (IV.6.4 with IV.7.3), which vanishes at $P=-Q$. The all-dimensional time-reversal-in-law version at $\rho_j=0$ is IV.B.7.2. For composed blocks at $\eta=0$, $P_*(f)=-Q_*(f^{\rm rev})$, so the reversal null extends to arbitrary blocks (IV.A.2.2; unverified: numerical evidence only, no proof).

**(I.8.4) Gap-decay expansions: log versus ratio.** Write $\Pi_j=P_jQ_j$ and $x_j=e^{-\kappa_jg_0}$. (Earlier drafts wrote $b_j$ for $\Pi_j$; renamed to avoid the Riccati $b(z)$ of I.4.2 and the amplitudes $b_j$ of II.8.4, III.8.2, III.19.2. $\Pi_jx_j$ is II.8's $U_j$, and III.14.4's $B_j^-(u)$ (also written $\Pi_j^-$) is $\Pi_j$ at $(z,w)=(-iu,iu)$; $x_j$ is a gap-decay factor, not a variance endpoint, and equals III's $x_{j,g}$ with $g_0=g\delta$. $A_{j,n}$ below are log-mode coefficients, not the matrix entry $A$.) Where $|\Pi_jx_j|<1$,

$$\log\mathcal R=\sum_j\sum_{n\ge1}\frac{(-1)^nk_j\Pi_j^n}{n}x_j^{n},\qquad \mathcal R=\sum_{n,m\ge0}\frac{(k_1)_n(k_2)_m}{n!\,m!}(-\Pi_1)^n(-\Pi_2)^m x_1^{n}x_2^{m}.$$

On the Fourier axis this domain condition always holds: Bessel's inequality applied to the modal responses of IV.6.3 (IV.7.1 projection argument) gives $|P_j(iu)|^2+|G_j(iu)|^{-2}\le1$ and likewise for $Q_j$, so $|\Pi_j(iu,iv)x_j|<1$ at every gap $g_0\ge0$ and both series converge for all real $u,v$.

With $g_0=l\delta$, the logarithm contains only the single-factor rates $n\kappa_j$; the ratio also contains the cross-factor rates $\nu_{nm}=n\kappa_1+m\kappa_2$ (the tensor rates of IV.5.1, V.3.2; notation of IV.A.4). The $n$th log coefficient of each factor satisfies $A_{j,n}=A_{j,1}^n/(nk_j^{n-1})$ with $A_{j,1}=-k_j\Pi_j$, so $k_j=A_{j,1}^2/(2A_{j,2})$. The ratio coefficients do not obey this relation; per factor they obey instead $C_2=(k+1)C_1^2/(2k)$, i.e. $k=C_1^2/(2C_2-C_1^2)$, and $C_{nm}=C_{n0}C_{0m}$ (IV.7.3, III.10.3, III.19.7). The log form carries no $\tfrac12$ offset and no cross harmonics, which avoids the large-$k$ cancellation noted at III.19.7. Outside the expansion domain use the closed form (I.8.2). The inversion properties of these modes are treated in III.10.3–10.4 (ratio vs log, rank-one), III.13.1 (finite-cumulant $k$ recovery), III.14.4 (large-gap limit) and IV.B.4 (finite frequency); their exact sampling covariance in IV.A.3–4. (Canonical for both expansions and the log-mode law; restated in II.8.3, II.8.5, II.8.6 (its $g_0$-derivative), III.10.3–10.4, III.19.5.)

**Connection (→ II.8.4, III.13.1, III.19.2, IV.B.4.2, IV.B.4.4): Taylor shadows of the log-mode law.** The relation holds pointwise in $(z,w)$. At the lowest mixed Taylor order, $[zw]A_{j,1}=-k_jp_1q_1=a_j$ (the $x_j$ amplitude of $M_{11}$) and $4[z^2w^2]A_{j,2}=2k_jp_1^2q_1^2=2a_j^2/k_j$ (the $x_j^2$ amplitude of $M_{22}$), so $k_j=2a_j^2/d_j$ (III.13.1; $h_j$ in III.19.2). III.10.4's rank-one matrix is $A_{j,1}$ on a frequency grid. IV.B.4.2 ($k=f^2/c^{(2)}$) and IV.B.4.4 ($k=\binom{2r}{r}a_r^2/d_r$) are the same law at orders $v^2$ and $z^{2r}v^2$ with $\Pi_j=P_{j,H}(z)Q_{j,T}(v)$, so the ratio can be formed at any common CF arguments, avoiding small fourth-order cumulants (III.13.3). It degenerates when $\chi_j=0$ ($a_j=0$, I.7.4). V.16.1 can use it as a filter-free initializer for $k_j$.

**Connection (→ IV.6.3, IV.7.3, V.3.1, V.3.3, IV.A.4.2): the ratio series is the Laguerre modal expansion.** Term by term, $(k)_n(-\Pi)^n/n!=A_n(z)B_n(w)$, the product of the end-mode loading $F^\ell_{n0}(z)=\sqrt{(k)_n/n!}(-P)^n$ and start-mode loading $F^\ell_{0n}(w)=\sqrt{(k)_n/n!}\,Q^n$ (I.7.4); $x_j^n=e^{-n\kappa_jg_0}$ is the CIR gap eigenvalue of mode $\ell_n$, and $x_1^nx_2^m$ the tensor eigenvalue of mode $(n,m)$. Inserting the Hille–Hardy gap kernel between these loadings re-derives I.8.2 (IV.7.3; V.15.1(a) can use this as a closed-form check). Summing the ratio series over gaps of $g$ bars, $\sum_{g\ge0}e^{-\nu_{nm}g\delta}=1/(1-e^{-\nu_{nm}\delta})$, gives IV.A.4.2's spectral long-run-variance tail exactly (with $P_*,Q_*$ for blocks); its series domain is the condition above. Because IV.A uses raw (ratio-type) means, the full $(n,m)$ grid of rates is needed there, while normalized log responses (IV.B.1.2) carry only $n\kappa_j$.

**Squared returns.** For $\operatorname{Cov}(R_A^2,R_B^2)$, IV.7.2's "at most five rates" are $\kappa_j,2\kappa_j,\kappa_1+\kappa_2$; the joint cumulant $M_{22}$ (II.8.4) has only the four $\kappa_j,2\kappa_j$ (log form), and the difference $2M_{11}^2$ carries $\kappa_1+\kappa_2$ (II.8.5).

**Gap design from these modes (→ II.9.3b, III.19.4, IV.8.5, IV.A.8, IV.A.11, IV.B.12.2).** At fixed $P,Q$ the $\log\kappa_j$-sensitivity of the order-$n$ mode of factor $j$ is $\propto n\kappa_jg_0e^{-n\kappa_jg_0}$, which peaks at $g_0=1/(n\kappa_j)$, i.e. near $g\approx1/(n\kappa_j\delta)$ bars (lag $h\approx1+g$). With $k,s$ fixed (I.2.1 coordinates) the persistence-only peak for the $C_V$ amplitude is at $g_0\approx1/\kappa-\delta$ (start-to-start lag $\approx1/\kappa$); with $\theta,\sigma$ fixed it moves to $g_0=0$, so the coordinate system must be stated. The benchmark grid $\{7,19,42,84\}$ bars of IV.A.11 / IV.B.12.2 (and III.19.4's example) is, at the generating $\kappa=(3,35)$/yr, $\delta=1/252$: $1/\kappa_2$, the root-separation gap $d_g^*=\log(\kappa_2/\kappa_1)/(\kappa_2-\kappa_1)$ (III.19.e6), $1/(2\kappa_1)$, $1/\kappa_1$ — an oracle choice. These landmarks are seeds; the information-optimal design is IV.A.8. In a white-noise idealization (unknown amplitudes and $\log\kappa_j$, two exponentials; real $\Omega$ from IV.A.3–4 changes the weights), the D-optimal 4-point gap design is amplitude-invariant and equal-weight (global optimality verified by the Kiefer–Wolfowitz equivalence theorem): $\kappa=(3,35)$/yr gives support $0,6.5,28.7,116.7$ days; in units of $1/\kappa_1$ the inner node is $\approx0.9/\kappa_2$ and the outer $\to1/\kappa_1$ for large $\kappa_2/\kappa_1$. Details in III.19.4 and IV.A.11.

## 9. General finite-dimensional return transforms

**(I.9.1) Matrix product identity.** For $n$ observed nonoverlapping intervals with durations $\tau_i$, arguments $z_i$, and successive gaps $g_i$ ($i=1,\ldots,n-1$), define, for each factor,

$$\mathsf M^{\rm seq}=\mathsf M_{\tau_1}(z_1)\mathsf M_{g_1}(0)\mathsf M_{\tau_2}(z_2)\cdots\mathsf M_{g_{n-1}}(0)\mathsf M_{\tau_n}(z_n)=\begin{pmatrix}A_*&B_*\\L_*&F_*\end{pmatrix}.$$

For known starting variance $x$ and terminal exponent $q$, the factor transform is

$$ (L_*q+F_*)^{-k}\exp\left(x\frac{A_*q+B_*}{L_*q+F_*}\right).$$

Proof: apply the final bar transform first, pass its terminal exponent to the preceding gap/bar, and multiply the scalar prefactors. The denominator of the composed Möbius map is exactly the product of the successive denominators. This is the affine semigroup calculation expressed as linear algebra. (Canonical; used as the chronological product in IV.A.2, IV.B.9, V.2.2, V.3.3.)

**(I.9.2) Stationary joint return transform.** Average at the starting state and set final $q=0$:

$$\boxed{E[e^{\sum_{i=1}^n z_iR_i}]=\prod_{i=1}^n\mathcal J_{\tau_i}(z_i)\prod_{j=1}^2(F_{*,j}-s_jB_{*,j})^{-k_j}.}$$

Write $G_*=F_*-sB_*$ (as in II.10.5, IV.A.2.2). For terminal and initial variance arguments $q,p$, replace each $F_*-sB_*$ by $(1-sp)(L_*q+F_*)-s(A_*q+B_*)$. Arbitrary initial distributions instead use their joint Laplace transform evaluated at the composed terminal exponents. If intervals overlap, split into disjoint subintervals and sum the active arguments on each; the simple product of original-bar jump multipliers then does not apply. (The overlap algorithm is IV.A.2.1's event partition, which is this formula applied to the partition.) Joint Fourier inversion of a block (IV.B.10.3) inverts this transform; normalized moments of nonoverlapping bars are jump- and drift-free by the factor $\prod_i\mathcal J_{\tau_i}(z_i)$ (IV.B.9.3).

**Connection (→ IV.B.9.2):** the three-return cumulants of IV.B.9.2 are $\partial_{z_1}\partial_{z_2}\partial_{z_3}$ at the origin of $-\sum_jk_j\log G_{*,j}$ with $\mathsf M^{\rm seq}=\mathsf M_H(z_1)\mathsf M_{g_1}(0)\mathsf M_T(z_2)\mathsf M_{g_2}(0)\mathsf M_L(z_3)$ (checked to $10^{-40}$ in the I×IV.B review), an independent proof without Laguerre machinery.

**Connection (→ V.3.3, V.7.1):** for any future block, with $Q_*=sB_*/G_*$, $E_\pi[F_*^{-k}e^{(B_*/F_*)x}\ell_n(x)]=G_*^{-k}\sqrt{(k)_n/n!}\,Q_*^n$ (IV's signed $\ell_n$). So the exact linear start-mode loadings of a joint future block are V.3.3's $B_a$ with $Q\to Q_*$, at the cost of one $2\times2$ product per factor.

## 10. Integrated variance and endpoint-conditioned returns

**(I.10.1)** For $|\rho|<1$ write $dW=\rho\,dB+\sqrt{1-\rho^2}\,dW^\perp$ with $W^\perp$ independent of the variance driver and initial state (the endpoint cases $|\rho|=1$ follow by degeneracy). Integrating the CIR equation gives

$$I_\tau=\int_0^\tau V_sds,\qquad \int_0^\tau\sqrt{V_s}dB_s=\frac{V_\tau-V_0-\kappa\theta\tau+\kappa I_\tau}{\sigma}.$$

Hence, given $V_0=x,V_\tau=y,I_\tau=I$,

$$R^{(j)}=\frac{\rho}{\sigma}(y-x-\kappa\theta\tau)+\left(\frac{\rho\kappa}{\sigma}-\tfrac12\right)I+\sqrt{(1-\rho^2)I}\,\varepsilon,$$

where $\varepsilon$ is standard normal independent of the variance path in the conditional representation. Conditional on endpoints alone, the return is a Gaussian mixture over the bridge integral, not generally Gaussian. For the double-factor model, sum the factor contributions and independent drift/jumps. This identity is one route to the exact Bessel endpoint kernel: IV.10.3 (the integrated-variance route); the other derivations are IV.9.2 (Möbius/Bessel) and IV.10.1 (complex CIR). (Canonical; restated in IV.10.3 with $A_I,B_I$, $\beta=\kappa\theta$.) In the shape ratio of I.7.4, the coefficients are $\rho\kappa/\sigma=(\chi+1)/4$ and $\rho\kappa/\sigma-\tfrac12=(\chi-1)/4$. Exact endpoint sampling (I.6.2) plus a quadrature for $I$ is not exact simulation (V.10.3).

**(I.10.2) General additive functional.** If we also weight by $e^{a_I I_\tau}$, replace $c(z)$ by $c(z)+a_I$ in the Riccati equation and matrix generator. This follows from the Feynman–Kac killing/potential term $a_Iv$ and holds on the corresponding transform domain. (Canonical; restated in IV.10.3, II.5.2.)

**(I.10.3) Endpoint-kernel definition.** Define $K_z(x,y)dy=E_x[e^{zR^{(j)}}\mathbf1_{\{V_\tau\in dy\}}]$. Then

$$\int_0^\infty e^{qy}K_z(x,y)dy=e^{C_\tau(z,q)+D_\tau(z,q)x},\quad K_0(x,y)=p_{\rm CIR}(y\mid x).$$

For $z=iu$ real $u$, $|K_{iu}(x,y)|\le K_0(x,y)$ almost everywhere. The ratio is the endpoint-conditioned return CF where $K_0>0$. The inverse Fourier transform in $u$ gives the joint return/endpoint density when inversion is valid. For two factors the joint Fourier kernel factors as $\mathcal J_\tau(iu)K_{1,iu}(x_1,y_1)K_{2,iu}(x_2,y_2)$. Exact analytical Bessel inversion and branch-safe evaluation are IV.9.2 (regularized ${}_0F_1$ form) and IV.9.3, not part of a filter derivation. (Canonical for the definition; the domination, conjugation and semigroup identities are canonical in IV.9.3, the two-factor factorization in IV.11.2; restated in IV.9.1 and V.8.1, whose ${}_0F_1$ kernel has this terminal Laplace transform by termwise gamma integration with $\Delta_M=AF-BL$.) IV.B.9.1's block coefficient for a phase middle feature is the Laguerre matrix element $K_{ba}=\iint\pi(x)\ell_a(x)K_z(x,y)\ell_b(y)\,dx\,dy$.

## 11. Consistency checks and scope of the identities

- At duration zero, $\mathsf M=I$, $C=0$, $D=q$. The marginal return transform is 1, and the endpoint transform is $e^{qx}$ conditional on $x$.
- At $z=0$ the affine transform is the CIR transition Laplace transform. Its stationary average is the stationary gamma transform.
- At $q=0$ the endpoint transform reduces to the marginal return transform. With $p=q=0$ the two-endpoint stationary transform reduces to $G^{-k}$.
- For real Fourier arguments, conjugate symmetry holds: $\Phi_\tau(-iu)=\overline{\Phi_\tau(iu)}$ and $|\Phi_\tau(iu)|\le1$.
- Contiguous equal-argument bars combine by the matrix semigroup into a longer bar. In the two-bar formula this gives $\Psi(z,z)=\Phi_{H+T_0}(z)$ when $g_0=0$ (used in II.12, III.14.5 as $\mathcal H_2(z)=\mathcal L(z,z)$).
- I.8.2 equals the Laguerre spectral sum of IV.7.3 / V.3.3 (I.8.4). On the Fourier axis $|P|^2+|G|^{-2}\le1$ and $|Q|^2+|G|^{-2}\le1$ (I.8.4). For any composed block, $Z_*-P_*Q_*=\exp(\sum_lb(z_l)\tau_l)/G_*^2$ (I.7.4).
- IV.12 and V.15.1(a) extend this list.
- All the formulas assume the original independence structure and constant parameters. Nonstationary starting distributions, dependent jump increments, correlated factors, variance jumps, or drift proportional to state other than the specified $-V/2$ require corresponding modifications. Exact formulas do not by themselves prove global identification or efficient finite-sample estimation.

## 12. Dependencies and roadmap

- Volume II starts from (I.4.3), (I.5.1), (I.7.3–4), (I.8.2) and derives time, frequency, endpoint and parameter derivatives, including matrix-exponential Fréchet derivatives and Riccati sensitivity recursions.
- Volume III uses those derivatives to construct return moments, cumulants, lag covariances, complex covariance/pseudo-covariance, Prony/Hankel identities, parameter inversion, multihorizon identification, GMM, information and uncertainty.
- III.19 (03a) builds observable shape curves ($C_V$, $C_L$, asymmetry, jump attenuation) and heuristic observation design from I.2.3, I.3.1, I.7.4 and I.8.2–8.4.
- Volume IV develops gamma integrals and moments, CIR noncentral chi-square/Bessel transitions, orthonormal Laguerre eigenfunctions, generating functions and triple products, two-endpoint observation coefficients, and three equivalent exact Bessel-kernel derivations (IV.9.2, IV.10.1, IV.10.3).
- Volume IV.A uses I.7–I.9 (block transforms, the I.8.4 gap modes) for exact observable means, long-run covariance and information-optimal design.
- Volume IV.B builds returns-only estimating equations from I.3, I.7.4, I.8.2–8.4 and I.9.
- Volume V uses the exact operators (I.4.4, I.5.1, I.9.1, I.10.3) in positive posterior representations and forward/backward likelihood calculations; numerical errors are analyzed separately from mathematical identities.

### Provenance and editorial notes

The model, stationary gamma law, independent jump transform, Riccati equations, and collapsed two-return transform are collected from the original research note *Learning stochastic volatility and jumps from returns alone* (2026-11-27, Parts II–VII), and the subsequent algebraic work in this conversation. The kernel definition and normalized Möbius endpoint inversion are also present in the pasted update dated 2026-11-27 07:58. The full generator, matrix-product multi-bar formulation, parameter/branch conventions, price-drift distinction and additive-functional extension are explicit derivations or clarifications supplied in this consolidation. The jump Gaussian limit and directional functions were developed in subsequent conversation. A later pass against the identity atlas (`double_heston_identity_atlas.md`) added I.1.5 (MOD-02), the parameter vector in I.1.1 (MOD-01), I.2.2a and the total-variance correlation in I.2.3 (CIR-01/02), I.5.3a (AFF-02), the Poisson–gamma form in I.6.2 (CIR-03), the matrix-entry and $\rho=0$ remarks in I.7.4 (DEP-01, SHP-01), I.8.3 (SHP-04) and I.8.4 (GAM-01/02). The branch-free identities among these (root-form denominator and $D$, cross-multiplied time asymmetry) were checked in 40-digit mpmath arithmetic over four factor settings, three durations and three frequencies. The worst scaled discrepancy was below $10^{-37}$. Atlas material on statistics, estimation, special functions and filtering is assigned to Volumes III–V (see `00_table_of_contents.md`). An editorial cross-volume pass added canonical/restatement pointers, **Connection** remarks (each confirmed in the pairwise reviews or rechecked symbolically; items marked unverified are not), the units/notation notes of I.0, the renaming $b_j\to\Pi_j$ in I.8.4, the unequal-duration form of I.8.3, and the design remarks of I.3.1 and I.8.4. No empirical numerical claim is included. These are mathematical notes, not a claim that every identity has been formally verified in Lean or that the parameters can be accurately estimated from any finite return sample.
