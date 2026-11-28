# Double Heston with independent jumps
## Volume II — Derivatives and related identities

**Scope.** A companion to [Volume I — General model identities](01_general_identities.md). This volume derives exact differential and coefficient identities for the physical-measure returns-only model. It supplies the mathematical machinery for Volume III (moments, dependence, identification and calibration). Special-function density derivatives, numerical filtering and empirical experiments are reserved for later volumes. Equation identifiers use `II.section.number`.

### 0. Notation and conventions

Retain Volume I: $\tau$ is elapsed duration, $\delta$ is a fixed bar duration, $z=iu$ on the Fourier axis, $p,q$ weight starting/ending variance, and $x,y$ are variance endpoints. For each factor,

$$\alpha=\sigma^2/2=\kappa s,\quad \beta=\kappa\theta=k\alpha,\quad b=\eta z-\kappa,\quad c=(z^2-z)/2.$$

The new shorthand $\beta$ is the CIR immigration coefficient, **not** a generic parameter or a dependence amplitude in this volume. The natural coordinates are $(\kappa,k,s,\eta)$; $w=ks^2$ denotes stationary variance of variance, except that in a two-return transform $w$ is explicitly the second transform argument. The normalized matrix is $\mathsf M=e^{\tau\mathsf A}=\begin{pmatrix}A&B\\L&F\end{pmatrix}$ with $\mathsf A=\begin{pmatrix}b&c\\-\alpha&0\end{pmatrix}$. Affine exponents are $C,D$; the scalar conditional transform is $F_\tau(z,q;x)$, not the matrix entry $F$. The auxiliary functions $G,T,P,Q,Z$ are as in (I.7.1–4).

A dot denotes a duration derivative. Subscripts $z,q,p,\xi$ denote ordinary partial derivatives; $[z^n]f$ denotes an ordinary Taylor coefficient, **not** a derivative. For example $f^{(n)}(0)=n![z^n]f$. Unless otherwise stated, parameter derivatives hold physical duration and transform arguments fixed. Derivatives under expectations require the corresponding integrability or a local analytic transform domain. All complex logarithms follow Volume I's continuous branch convention, and logarithmic derivatives require nonzero denominators. Identities at removable singularities are evaluated by limits, not independent principal branches.

*Local symbol overloads (read before cross-volume use).* $H$ denotes a generic MGF (II.1.1), the Möbius denominator $Lq+F$ (II.3.4, II.10.4), a temporary $L-sA$ (II.7.1), and the earlier bar duration (II.8). $U$ denotes $sL/G$ (II.5.4), $U_Z=Z-PQ$ (II.7.1) and $U_j=x_jP_jQ_j$ (II.8). $\mathcal A_\tau,\mathcal B_\tau,\mathcal I_\tau$ are duration functions (II.4.2), not V's observation operator $\mathcal A_r$; III.0 writes $\mathcal H_\tau=(\tau-\mathcal A_\tau)/\kappa$, which this volume writes out. $M_{ab}$ (II.8.4) are lag cumulants, not V.3.1's observation matrix $M_{ab}(r)$. $D$ is the Riccati exponent, not IV.A's moment Jacobian or V's backward function $D_t$. Gaps $g_0$ here are physical time (years); IV.A counts gaps $g$ in bars and III's lag $\ell$ is a bar count, with $e^{-\kappa g_0}=e^{-\kappa g\delta}$; III.19 and IV.B use years in formulas and bar counts only in numerical examples. The second transform argument $w$ of II.8 is IV.B's $v$.

## 1. Differential calculus of transforms

**(II.1.1) Moment-generating derivatives.** For a random vector $Y$ with exponential moments near an argument $a$, let $H(a)=E[e^{a\cdot Y}]$. For a multi-index $\mathbf n$,

$$\partial_a^{\mathbf n}H(a)=E[Y^{\mathbf n}e^{a\cdot Y}],\qquad \partial_a^{\mathbf n}H(0)=E[Y^{\mathbf n}].$$

For a single return $R$, $\phi(z)=E[e^{zR}]$, $\varphi(u)=\phi(iu)$, hence $\partial_u^n\varphi(u)=i^n\phi^{(n)}(iu)$ and $E[R^n]=i^{-n}\varphi^{(n)}(0)$. For $L=\log H$, mixed derivatives at zero are joint cumulants. Where finite, at a real argument $a$ the first and second derivatives of $L$ are the mean and covariance under the exponentially tilted law $dP_a=e^{a\cdot Y}dP/H(a)$. At complex arguments they are algebraic analogues, not moments of a positive tilted probability measure.

**(II.1.2) Product and exponential rules.** $H=e^L$ implies $H'=HL'$, $H''=H[(L')^2+L'']$, $H'''=H[(L')^3+3L'L''+L''']$. For normalized $H(0)=1$, $m_n=H^{(n)}(0)$ and $\varkappa_n=L^{(n)}(0)$ satisfy (here $L=\log H$ is generic, not the matrix entry $L$; $\varkappa_n$ are cumulants, renamed from $\ell_n$ to avoid the Laguerre basis $\ell_n$ of IV/V)

$$m_{n+1}=\sum_{j=0}^n\binom nj\varkappa_{j+1}m_{n-j},\qquad m_0=1.$$

Proof: differentiate $H'=L'H$ $n$ times by Leibniz. Invert recursively for $\varkappa_{n+1}$. This is the generic moment–cumulant conversion, with model-specific applications deferred to III.5.1. For ordinary power series $H=\sum h_n z^n$, $L=\sum l_n z^n$, the equivalent rule is $(n+1)h_{n+1}=\sum_{j=0}^n(j+1)l_{j+1}h_{n-j}$.

**(II.1.3) Ratio, logarithm and power.** If $U,V$ are differentiable and $V\ne0$,

$$\partial_i(U/V)=\frac{U_i-(U/V)V_i}{V},\quad \partial_i\log V=V_i/V,\quad \partial_{ij}\log V=V_{ij}/V-V_iV_j/V^2.$$

For $H=V^{-k}$, allowing $k$ to vary,

$$\partial_i\log H=-k_i\log V-k V_i/V,$$

$$\partial_{ij}\log H=-k_{ij}\log V-k_i V_j/V-k_j V_i/V-k(V_{ij}/V-V_iV_j/V^2).$$

At fixed $k$, $\partial_iH=-kH V_i/V$. For any $H=e^L$, $H_{ij}=H(L_{ij}+L_iL_j)$. These formulas apply to every affine denominator, including the stationary and multi-bar transforms.

## 2. Duration derivatives and autonomous flow

**(II.2.1) Riccati time identities** (from I.4.3). With $D_0=q$, $C_0=0$,

$$\dot D=\alpha D^2+bD+c,\quad \dot C=\beta D,$$
$$\ddot D=(2\alpha D+b)\dot D,\quad \ddot C=\beta\dot D,$$
$$D^{(3)}=(2\alpha D+b)\ddot D+2\alpha\dot D^2.$$

For time-homogeneous parameters these hold at arbitrary duration, in particular $\dot D_0=\alpha q^2+bq+c$. The time-Taylor series $D=\sum d_n\tau^n$, $C=\sum c_n\tau^n$ obeys

$$(n+1)d_{n+1}=\alpha\sum_{j=0}^n d_jd_{n-j}+b d_n+c\,\mathbf1_{n=0},\qquad (n+1)c_{n+1}=\beta d_n.$$

Here the series coefficient $c_n$ of $C$ is distinct from $c(z)$. For $q=0$, $D=c\tau+bc\tau^2/2+(b^2c+2\alpha c^2)\tau^3/6+O(\tau^4)$ and $C=\beta[c\tau^2/2+bc\tau^3/6]+O(\tau^4)$.

**(II.2.2) Matrix flow and determinant.** $\dot{\mathsf M}=\mathsf A\mathsf M=\mathsf M\mathsf A$, $\partial_\tau^n\mathsf M=\mathsf A^n\mathsf M$. In particular, using left multiplication,

$$\dot A=bA+cL,\quad \dot B=bB+cF,\quad \dot L=-\alpha A,\quad \dot F=-\alpha B.$$

The normalized determinant $\Delta_M=AF-BL=e^{b\tau}$ satisfies $\partial_\tau\log\Delta_M=b$. Do not discard the scalar normalization when differentiating stationary transforms.

**(II.2.3) Conditional and stationary time slopes.** $\partial_\tau\log F_\tau(z,q;x)=\beta D+x(\alpha D^2+bD+c)$. At $\tau=0,q=0$, this is $xc(z)$ for one factor. Including drift and jumps adds $mz+\lambda(e^{\sigma_J^2z^2/2}-1)$. For the stationary marginal, $\partial_\tau\log\phi=-k\dot G/G=-kcT$ (see II.7.1). These are exact finite-duration slopes, not short-time approximations.

**(II.2.4) Horizon derivatives in terms of $Q$.** Using $T=s(P-1)$ and $scP=-(\eta z+sc)Q$ (from I.7.4; this is $(1-z)P=(\chi+z)Q$ multiplied by $-sz/2$, since $\eta z+sc=\tfrac{sz}{2}(\chi+z)$),

$$\boxed{\partial_\tau\log\phi_\tau(z)=\theta c(z)+k(\eta z+sc(z))\,Q_\tau(z),\qquad \partial_\tau^2\log\phi_\tau=k(\eta z+sc)\,\dot Q_\tau.}$$

This links the marginal horizon slope to the directional function of the two-return transform. In the full log transform, drift and jumps are linear in $\tau$, so they enter only the first horizon derivative; all higher horizon derivatives are jump-free. Since $Q_0=0$ and $\dot Q_0=sc$ (II.7.1),

$$\boxed{\partial_\tau^2\log\Phi_\tau(z)\big|_{\tau=0}=\sum_j\theta_j(\eta_jz+s_jc(z))\,c(z).}$$

Expanded, this is $z^2\sum_j\theta_j(s_j/4-\eta_j/2)+z^3\sum_j\theta_j(\eta_j-s_j)/2+z^4\sum_j\theta_js_j/4$. At zero horizon it reveals only the factor sums $\sum\theta_j\eta_j$ and $\sum\theta_js_j$; the individual factors need finite-horizon decay. Compactly, with $w_j=\theta_js_j$ and $\chi_j=2\eta_j/s_j-1$,

$$\partial_\tau^2\log\Phi_\tau(z)\big|_{\tau=0}=\tfrac14z^2(z-1)\sum_jw_j(z+\chi_j),$$

so short horizons identify only $\sum_jw_j$ and $\sum_jw_j\chi_j$ (the same $w,\chi$ as III.13.3 and III.19.2), a cheap jump-free pilot for III.16.5's initialization. For a continuous increment $d$, the second horizon difference

$$\log\Phi_{\tau+2d}-2\log\Phi_{\tau+d}+\log\Phi_\tau=\int_0^d\!\!\int_0^d\partial_\tau^2\log\Phi_{\tau+a+b}\,da\,db$$

also cancels drift and jumps exactly, and it is an integral of $k(\eta z+sc)\dot Q$. Observed bars only allow horizons on the $\delta$ grid, so use these exact differences rather than literal time derivatives. Statistical use of horizon contrasts is in III.14.5 (restates this cancellation) and III.19.7.

**Connection (→ IV.B.3, IV.B.5):** the lagged start-only response of IV.B.5 is, per factor, $(k s\mathcal A_{T_0}/2)\,x\,Q_H(z)$, while $\partial_H^2\log\phi_H(z)=k(\eta z+sc)\dot Q_H(z)$. Hence for one factor the ratio of $\partial_H$ of the start response to $\partial_H^2\log\phi_H$ equals $s\mathcal A_{T_0}x/[2(\eta z+sc)]$, independent of $H$ (checked to 30 digits). Its real and imaginary parts on $z=iu$ give $s$ and $\eta-s/2$: a jump-free overidentifying restriction linking marginal horizon curvature to lagged directional statistics (with two factors it needs modal separation). Also, from the boxed slope, IV.B.8.1's jump exponent is $-B_J(u)=\partial_\tau\log\Phi_\tau(iu)-imu-\sum_j[\theta_jc+k_j(\eta_jz+s_jc)Q_{j,\tau}]$ at $z=iu$, with no division by $\Phi$.

**Connection (→ IV.A.8.1, IV.A.8.3a) (unverified):** horizon second differences have identically zero $D$ columns for $(m,\log J_2,\log\gamma)$, so they are pure diffusion-side features; adding them should raise the nuisance-profiled information $I_{\psi\mid\nu}$ for jump targets by pinning down the diffusion nuisance.

## 3. Frequency and terminal-argument derivatives of Riccati

Define the linearized coefficient and propagator

$$h(\tau)=2\alpha D_\tau+b,\qquad E(\tau,r)=\exp\left(\int_r^\tau h(v)dv\right).$$

**(II.3.1) First frequency sensitivity.** Differentiating (I.4.3) gives

$$\dot D_z=hD_z+\eta D+z-\tfrac12,\quad D_z(0)=0,\quad \dot C_z=\beta D_z,\ C_z(0)=0.$$

Hence $D_z(\tau)=\int_0^\tau E(\tau,r)[\eta D_r+z-1/2]dr$, and $C_z(\tau)=\beta\int_0^\tau D_z(r)dr$.

**(II.3.2) Higher frequency derivatives.** $\dot D_{zz}=hD_{zz}+2\alpha D_z^2+2\eta D_z+1$. More generally let $D_n=\partial_z^nD$ with $D_0=D$, and $n\ge1$:

$$\boxed{\dot D_n=hD_n+\alpha\sum_{a=1}^{n-1}\binom na D_aD_{n-a}+n\eta D_{n-1}+c^{(n)}(z).}$$

All $D_n(0)=0$ for fixed terminal $q$; $\dot C_n=\beta D_n$, $C_n(0)=0$. Here $c'=z-1/2$, $c''=1$, $c^{(n)}=0$ for $n>2$. Proof: differentiate the quadratic by Leibniz and separate terms containing the highest derivative. The recurrence is linear in the highest derivative at each order.

**(II.3.3) Mixed derivatives in $(z,q)$.** Let $D_{a,b_0}=\partial_z^a\partial_q^{b_0}D$, where the index $b_0$ is not the Riccati coefficient $b$. For $a+b_0>0$,

$$\begin{aligned}\dot D_{a,b_0}={}&hD_{a,b_0}+\alpha\!\!\sum_{\substack{0\le i\le a,\ 0\le j\le b_0\\(i,j)\ne(0,0),(a,b_0)}}\binom ai\binom{b_0}j D_{i,j}D_{a-i,b_0-j}\\&+a\eta D_{a-1,b_0}+\mathbf1_{b_0=0}c^{(a)}(z).\end{aligned}$$

Omit the term with $a-1$ when $a=0$. Initial data: $D_{0,1}(0)=1$, all other positive-order derivatives initially zero. $\dot C_{a,b_0}=\beta D_{a,b_0}$ with zero initial values. For example $\dot D_q=hD_q$, $\dot D_{zq}=hD_{zq}+(2\alpha D_z+\eta)D_q$. This generates mixed derivatives of arbitrary finite order without symbolic expansion of the Riccati roots.

**(II.3.4) Möbius endpoint sensitivities.** Let $H=Lq+F$. Direct differentiation of (I.5.1) gives

$$D_q=\Delta_M/H^2,\qquad C_q=-kL/H.$$

In particular, $D_q(\tau)=E(\tau,0)$ since both satisfy $\dot D_q=hD_q$ and start at one. For every integer $n\ge1$,

$$\boxed{\partial_q^nD=(-1)^{n-1}n!\Delta_M L^{n-1}/H^{n+1},\qquad \partial_q^nC=(-1)^n k(n-1)!L^n/H^n.}$$

The proof is repeated differentiation of the preceding first derivatives with matrix entries independent of $q$. These formulas are valid at $L=0$ by continuity. They avoid solving the mixed sensitivity ODE when only terminal-argument derivatives are needed. (Here $H=Lq+F$ is a Möbius denominator, not a duration.)

**Connection (→ V.2.1):** at $q=0$, $D_q=\Delta_M/F^2$ and $C_q=-kL/F$, which give V.2.1's posterior variance moments as $q$-derivatives of the filter transform in closed form, e.g. $E[V_{j,t}\mid\mathcal F^R_t]\propto\int e^{-iur_t}\mathcal F_t(u,0)[-k_jL_j/F_j+(\Delta_{M,j}/F_j^2)\partial_j\log H_{t-1}(D_1,D_2)]du$ (V's $H_{t-1}$ is its posterior Laplace transform), a third check of V.3.2's $E[V_j\mid\cdot]=\theta_j+s_j\sqrt{k_j}c_{t,e_j}$.

## 4. Expansion around zero return and terminal arguments

**(II.4.1) Taylor coefficient engine.** At $(z,q)=(0,0)$, write $D_\tau(z,q)=\sum_{a,b_0\ge0}d_{a,b_0}(\tau)z^aq^{b_0}$, $C=\sum e_{a,b_0}z^aq^{b_0}$. The constant term is zero. Matching coefficients in the Riccati equation,

$$\boxed{\dot d_{a,b_0}=-\kappa d_{a,b_0}+\alpha\sum_{i=0}^a\sum_{j=0}^{b_0}d_{i,j}d_{a-i,b_0-j}+\eta d_{a-1,b_0}+\mathbf1_{b_0=0}c_a,}$$

where $c_1=-1/2,c_2=1/2$, all other $c_a=0$, and negative-index coefficients vanish. Initial condition $d_{0,1}(0)=1$, all others zero. $\dot e_{a,b_0}=\beta d_{a,b_0}$ with zero initial values. Because $d_{0,0}=0$, the quadratic sum only uses lower total degrees. Thus each coefficient solves a forced linear ODE with decay $\kappa$. The derivatives themselves equal $a!b_0!$ times the coefficients. This recursion is useful for arbitrary return/endpoint moments.

**(II.4.2) Low-order explicit coefficients.** Define duration functions (not matrix entries)

$$\mathcal A_\tau=\frac{1-e^{-\kappa\tau}}{\kappa},\qquad \mathcal B_\tau=\frac{\mathcal A_\tau-\tau e^{-\kappa\tau}}{\kappa},\qquad \mathcal I_\tau=\int_0^\tau e^{-\kappa(\tau-r)}\mathcal A_r^2dr.$$

Then $\mathcal B_\tau=\int_0^\tau e^{-\kappa(\tau-r)}\mathcal A_r dr$ and

$$\mathcal I_\tau=\frac{1-e^{-2\kappa\tau}-2\kappa\tau e^{-\kappa\tau}}{\kappa^3}.$$

Consequently,

$$d_{1,0}=-\mathcal A_\tau/2,\quad d_{0,1}=e^{-\kappa\tau},\quad d_{2,0}=\mathcal A_\tau/2-\eta\mathcal B_\tau/2+\alpha\mathcal I_\tau/4,$$
$$d_{0,2}=s e^{-\kappa\tau}(1-e^{-\kappa\tau}),\quad d_{1,1}=e^{-\kappa\tau}[\eta\tau-s(\tau-\mathcal A_\tau)].$$

For the last formula, solve $\dot d_{1,1}+\kappa d_{1,1}=e^{-\kappa\tau}(\eta-\alpha\mathcal A_\tau)$. Integrate using $\int_0^\tau\alpha\mathcal A_rdr=s(\tau-\mathcal A_\tau)$. For all $n\ge1$, $d_{0,n}=e^{-\kappa\tau}[s(1-e^{-\kappa\tau})]^{n-1}$ follows directly from (I.6.1). Exponential differences should use stable `expm1` or series at short durations; e.g. $\mathcal A\sim\tau$, $\mathcal B\sim\tau^2/2$, $\mathcal I\sim\tau^3/3$.

## 5. Starting-state, endpoint and integrated-variance identities

**(II.5.1) Conditional starting-state derivative.** With $F_\tau=e^{C+Dx}$,

$$\partial_x^n F_\tau=D^n F_\tau,\qquad \partial_x\log F_\tau=D,\qquad \partial_x^n\log F_\tau=0\quad(n\ge2).$$

This differentiates the *conditioning state*, not a random endpoint. The mixed conditional log-transform derivative is $\partial_z^a\partial_q^{b_0}\partial_x\log F_\tau=D_{a,b_0}$. For terminal exponent derivatives, $\partial_q^n\log F_\tau=C_{q^n}+xD_{q^n}$, using (II.3.4). At $z=q=0$, with $e=e^{-\kappa\tau}$ and $s_\tau=s(1-e)$,

$$\partial_q^n\log F_\tau(0,0;x)=k(n-1)!s_\tau^n+n!xe s_\tau^{n-1}.$$

This follows by expanding the CIR-only logarithmic transform. It is the entire conditional variance-state cumulant hierarchy, not the hierarchy of return cumulants. (Canonical closed form; restated in III.3.1, and it is the log of IV.2.1's Poisson–gamma transform, where $e$ is written $r$.) As $\tau\to\infty$ it tends to the stationary cumulants $(n-1)!ks^n$ of I.2.2a (CV $1/\sqrt k$, skewness $2/\sqrt k$, excess kurtosis $6/k$, as quoted in III.19.7).

**Connection (→ V.9.1):** these exact cumulants give the conditional increment moments $E[(\Delta v)^2],E[(\Delta v)^4]$ of $V_\delta-x$ for every $x\ge0$, so V.9.1's grid-resolution bound $h_i\le\sqrt{E[(\Delta v)^4]/E[(\Delta v)^2]}$ can be evaluated exactly near $v=0$, where the Gaussian asymptotic $\sqrt3\sigma\sqrt{v\delta}$ fails (factor $(3,.026,.30,-.55)$, daily: exact $0.001255$ vs asymptotic $0.000732$ at $x=5\times10^{-4}$; at $x=0$ the bound tends to $s_\delta\sqrt{3k+6}$).

**(II.5.2) Integrated-variance argument.** As in (I.10.2), weight by $e^{a_I I_\tau}$ and replace $c$ by $c+a_I$. Then $\dot D_{a_I}=hD_{a_I}+1$, $D_{a_I}(0)=0$, $\dot C_{a_I}=\beta D_{a_I}$. At $z=q=a_I=0$, $D_{a_I}=\mathcal A_\tau$, $C_{a_I}=\theta(\tau-\mathcal A_\tau)$, so

$$E_x[I_\tau]=\theta\tau+(x-\theta)\mathcal A_\tau.$$

Second derivative solves $\dot D_{a_Ia_I}=hD_{a_Ia_I}+2\alpha D_{a_I}^2$. Mixed arguments can be added by multivariate Leibniz exactly as in (II.3.3). (IV.10.3 uses the same device with the symbol $h$ for $a_I$; restated in III.4.1.)

**Connection (→ III.4.3, III.5.3):** solving these ODEs with $\int_0^\tau\mathcal A_re^{-\kappa r}dr=\mathcal A_\tau^2/2$ and $\int_0^\tau\mathcal A_r^2dr=(2\mathcal H_\tau-\mathcal A_\tau^2)/(2\kappa)$, $\mathcal H_\tau=(\tau-\mathcal A_\tau)/\kappa$, gives the integrals III.4.3 leaves open in closed form ($e_\tau=e^{-\kappa\tau}$):

$$\operatorname{Var}_x(I_\tau)=w(2\mathcal H_\tau-\mathcal A_\tau^2)+2\alpha(x-\theta)\mathcal I_\tau,\qquad \operatorname{Cov}_x(I_\tau,V_\tau)=\kappa w\mathcal A_\tau^2+2\alpha(x-\theta)e_\tau\mathcal H_\tau.$$

Averaging over $x\sim\pi$ recovers II.5.2a (numerically checked against quadrature). The conditional single-factor return variance is in II.7.4.

**(II.5.2a) Stationary integrated-variance moments.** Differentiating the log of the stationary two-endpoint transform (I.7.3, with $z=0$ and $c$ replaced by $a_I$), or integrating $\operatorname{Cov}(V_r,V_{r'})=we^{-\kappa|r-r'|}$ (I.2.3; the $n=1$ term of IV.4.3's spectral covariance) once or twice, gives

$$\operatorname{Var}_\pi(I_\tau)=\frac{2w}{\kappa^2}\left(\kappa\tau-1+e^{-\kappa\tau}\right)=\frac{2w}{\kappa}(\tau-\mathcal A_\tau),$$

$$\operatorname{Cov}_\pi(V_0,I_\tau)=\operatorname{Cov}_\pi(I_\tau,V_\tau)=w\mathcal A_\tau.$$

The variance grows like $w\tau^2$ for short horizons and like $2w\tau/\kappa$ for long horizons. By contrast, the fourth cumulant of the jump increment is exactly linear, $3\lambda\sigma_J^4\tau$. The integrated-variance variance is not the return fourth cumulant, which also carries leverage and the $-V/2$ drift. Use the transform for that. In III's notation $\operatorname{Var}_\pi(I_\tau)=2w\mathcal H_\tau$ (canonical here; restated in III.4.1–4.2).

**Connection (→ III.19.2, III.19.7, IV.B.2.1):** integrating the same kernel over two disjoint bars of durations $H,T_0$ separated by gap $g_0$ gives $\operatorname{Cov}_\pi(I_H,I_{T_0})=w\mathcal A_H\mathcal A_{T_0}e^{-\kappa g_0}$. The leverage argument of II.7.4 (a Brownian shock raises later variance by $\eta$ times the shock, damped by $e^{-\kappa\cdot}$) gives $\operatorname{Cov}(M_H^{\rm early},I_{T_0}^{\rm late})=\theta\eta\mathcal A_H\mathcal A_{T_0}e^{-\kappa g_0}$. Since $R=M-I/2+$jumps, the single-factor lag covariance is $M_{11}=\tfrac14V-\tfrac12L$ with $V,L$ these two curves, i.e. $4M_{11}+2L=V$: a time-domain proof of IV.B.2.2 and of III.19.e1–e2, valid at unequal durations.

**(II.5.3) Endpoints weighted by stationary returns.** Define $S=s(1+Q)=sF/G$. From (I.7.3),

$$\mathcal T(z,p,q)=\phi(z)[1-Sp+Tq-(sL/G)pq]^{-k}.$$

At $p=q=0$, for each $n\ge0$,

$$E_\pi[e^{zR}V_0^n]=\phi(z)(k)_n S^n,\qquad E_\pi[e^{zR}V_\tau^n]=\phi(z)(k)_n(-T)^n.$$

Here $(k)_n=k(k+1)\cdots(k+n-1)$, $(k)_0=1$. Derivation: differentiate the respective single-argument powers $(1-Sp)^{-k}$ and $(1+Tq)^{-k}$. In particular the centered start and end weighted moments are

$$\boxed{E_\pi[e^{zR}(V_0-\theta)]=\theta\phi(z)Q,\quad E_\pi[e^{zR}(V_\tau-\theta)]=-\theta\phi(z)P.}$$

The Fourier-weighted end-minus-start increment is therefore $E_\pi[e^{zR}(V_\tau-V_0)]=-\theta\phi(z)(P+Q)$. By (I.7.4), $(1-z)(P+Q)=(\chi+1)Q$, so the increment is proportional to leverage and vanishes for every $z$ when $\rho=0$. These are Fourier-weighted expectations, not conditional posterior means. At $z=0$ ($S=-T=s$) the moments reduce to $E[V^n]=s^n(k)_n$ (I.2.2a).

**Connection (→ IV.6.1–6.4, IV.A.2.2, V.3.1):** substituting $p=-t_1/[s(1-t_1)]$, $q=-t_2/[s(1-t_2)]$ and using $\sum_nL^{(k-1)}_n(x)t^n=(1-t)^{-k}e^{-xt/(1-t)}$ gives (sympy-verified)

$$\frac{1}{\phi_\tau(z)}E_\pi\Big[e^{zR}\sum_{n,m}L^{(k-1)}_n(V_0/s)L^{(k-1)}_m(V_\tau/s)\,t_1^nt_2^m\Big]=(1+Qt_1-Pt_2-Zt_1t_2)^{-k}.$$

Hence $E_\pi[e^{zR}L^{(k-1)}_n(V_\tau/s)]=\phi(k)_nP^n/n!$ and $E_\pi[e^{zR}L^{(k-1)}_n(V_0/s)]=\phi(k)_n(-Q)^n/n!$ for all $n$; $n=1$ is the box above. In IV's signed orthonormal basis $\ell_1=(v-\theta)/(s\sqrt k)$ the box is $-\sqrt kP\phi$ and $\sqrt kQ\phi$, i.e. $A_1,B_1$ of IV.6.3 (all modes canonical there), $A_{10},B_{10}$ of IV.A.2.2 and $F^\ell_{10},F^\ell_{01}$ of V.3.1. At $z=0$ the generating function is the CIR Hille–Hardy kernel $(1-e^{-\kappa\tau}t_1t_2)^{-k}$, so $Z$ is the Fourier deformation of the first CIR eigenvalue. The all-mode end-minus-start asymmetry is IV.6.4 ($A_n/B_n=[-(\chi+z)/(1-z)]^n$); the two-bar analogue of the increment identity is III.19.e7 and IV.B.7.1, and IV.B.3's start-only response is $\sum_j(\mathcal A_j(T_0)/2)x_j\,E_\pi[e^{zR_H}(V_{j,\rm start}-\theta_j)]/\Phi_H$, a Fourier-weighted start-variance moment (hence its survival at $\chi=0$).

For total returns replace $\phi$ by $\Phi$ for a single factor's endpoint moment (independence). In a two-factor stationary initial law mixed endpoint derivatives across factors factor after division by $\Phi$. This factorization is not a statement of conditional independence given observed returns.

**(II.5.4) Full mixed endpoint coefficients.** Set $U=sL/G$, so the denominator in II.5.3 is $1-Sp+Tq-Upq$. Multinomial expansion gives

$$\frac{E_\pi[e^{zR} V_0^a V_\tau^b]}{\phi(z)}=a!b!\sum_{h=0}^{\min(a,b)}\frac{(k)_{a+b-h} S^{a-h}(-T)^{b-h}U^h}{(a-h)!(b-h)!h!}.$$

For $a=b=1$, this is $kU-k(k+1)ST$. The corresponding mixed derivative of $\log\mathcal T$ at $p=q=0$ is $k(U-ST)=ks^2\Delta_M/G^2$. Verify $U-ST=s(LG-F(L-sA))/G^2=s^2(AF-BL)/G^2$. At $z=0$ this recovers the stationary endpoint covariance $ks^2e^{-\kappa\tau}$ (I.2.3; joint $z=0$ transform in III.3.3); for complex $z$ the log derivative is not a real covariance.

Equivalently (sympy-verified), $U=s^2(Z+P-Q-1)$, so $U-ST=s^2(Z-PQ)$, which is I.7.4's determinant identity and II.7.1's $U_Z$; the full transform is $\phi[1-s(1+Q)p+s(P-1)q-s^2(Z+P-Q-1)pq]^{-k}$. This double sum is the monomial-basis form of the generating function in II.5.3's Connection; IV.6.1–6.2 give the orthonormal-basis coefficients (e.g. centred $(1,1)$ coefficient divided by $ks^2$ is $F^\ell_{11}=Z-(k+1)PQ$, checked to $2\times10^{-16}$), and the connected $F^\ell_{11}-F^\ell_{10}F^\ell_{01}=Z-PQ$. Index order: here the first index is the start $V_0$; IV.6 and V.3.1 put the end first.

**(II.5.5) Derivatives of the stationary gamma law.** From (I.2.2), in natural coordinates,

$$\partial_k\log\pi(v)=\log(v/s)-\psi_0(k),\qquad s\,\partial_s\log\pi(v)=v/s-k,$$

where $\psi_0$ is the digamma function. Both scores have zero stationary mean ($E_\pi[\log(V/s)]=\psi_0(k)$, $E_\pi[V/s]=k$). The scale score is also a total derivative,

$$\pi(v)(v/s-k)=-\partial_v[v\pi(v)].$$

So for a fixed cell $[l,h]$, $s\,\partial_s\int_l^h\pi=l\pi(l)-h\pi(h)$, using the limit $v\pi(v)\to0$ at $v=0$ for $k>0$. Second derivatives: $\partial_k^2\log\pi=-\psi_1(k)$, $\partial_k(s\partial_s\log\pi)=-1$. Their Laguerre expansions and the mean-preserving compensation direction $k\partial_k-s\partial_s$ are in IV.3.5; the information matrix $\begin{pmatrix}\psi_1&1\\1&k\end{pmatrix}$ in $(k,\log s)$ is IV.1.3 (scores canonical here). Quadrature-grid derivatives belong in V.13.4.

**Connection (→ V.13.2, V.13.4):** for grid cells $C_i=[l_i,h_i]$, $s\,\partial_s\omega_i=l_i\pi(l_i)-h_i\pi(h_i)$ exactly and $\partial_k\omega_i=\int_{C_i}(\log(v/s)-\psi_0(k))\pi$. Since $\pi$ depends only on $(k,s)$, stationary-prior derivative terms vanish identically in the $\kappa$ and $\eta$ directions (natural coordinates).

## 6. Stationary frequency derivatives

**(II.6.1) Log marginal derivatives.** From (I.7.1), $\log\phi=-k\log G$ and $\log\Phi=\log\mathcal J-\sum_j k_j\log G_j$. For fixed parameters,

$$\partial_z\log\phi=-kG_z/G,\qquad \partial_z^2\log\phi=-k(G_{zz}/G-G_z^2/G^2),$$
$$\partial_z^3\log\phi=-k(G_{zzz}/G-3G_zG_{zz}/G^2+2G_z^3/G^3).$$

Use (II.1.2) to convert these into derivatives of $\phi$. For any order, if $G(z)=\sum g_nz^n$, $\log G(z)=\sum l_nz^n$ and $g_0=1$, differentiating $G'=G(\log G)'$ gives

$$l_n=g_n-\frac1n\sum_{j=1}^{n-1}j l_jg_{n-j}\quad(n\ge1).$$

The cumulant coefficient of the total stationary transform is the independent drift/jump coefficient minus $\sum_jk_j l_{j,n}$. No numerical differentiation is required if the matrix or Riccati Taylor coefficients are available.

**(II.6.2) Alternative through the stationary affine exponent.** For $q=0$, $\log\phi=C-k\log(1-sD)$. At zero frequency, the first three derivatives are

$$\begin{aligned} (\log\phi)_z&=C_z+ksD_z,\\(\log\phi)_{zz}&=C_{zz}+k(sD_{zz}+s^2D_z^2),\\(\log\phi)_{zzz}&=C_{zzz}+k(sD_{zzz}+3s^2D_zD_{zz}+2s^3D_z^3).\end{aligned}$$

All quantities on the right are evaluated at $z=q=0$. This is a second way to obtain the same coefficients; it is useful for testing the matrix implementation against an ODE implementation.

## 7. Derivatives of the auxiliary functions $G,T,P,Q,Z$

**(II.7.1) Closed duration equations.** Set $H=L-sA=GT$ temporarily. Right-multiplying the matrix flow by $\mathsf A$ gives $\dot G=cH$, $\dot H=bH-\alpha G$. Therefore

$$\boxed{\dot G=cTG,\qquad \dot T=bT-\alpha-cT^2.}$$

Using $T=s(P-1)$ and $Q=sB/G$ leads to

$$\boxed{\begin{aligned}\dot P&=bP-\eta z-sc(P-1)^2,\\\dot Q&=-\kappa Q+\eta zQ(1+Q)+sc(1+Q)^2.\end{aligned}}$$

The initial values at $\tau=0$ are $G=1,T=-s,P=Q=0,Z=1$ for any $z$. The equation for $Q$ follows equivalently from $Q=sD/(1-sD)$ with $q=0$. The two equations for $P,Q$ look different because they encode different temporal directions. From (I.7.4), set $U_Z=Z-PQ=\Delta_M/G^2$; then

$$\dot U_Z=(b-2cT)U_Z,\qquad \dot Z=\dot P Q+P\dot Q+(b-2cT)(Z-PQ).$$

Also $\partial_\tau\log\phi=-kcT$. This system is closed and can generate stationary transform coefficients directly, without separately forming $C,D$. The $Q$ equation is solved in closed form by IV.B.5.1's $1/Q=[d\coth(d\tau/2)-b-2sc]/(2sc)$, with $d$ the discriminant of II.10.3; IV.B.9.2's $Z'(0)$ follows from $U_Z=\Delta_M/G^2$ and II.7.4.

**(II.7.2) First and second frequency coefficients.** Define $p_n=[z^n]P(z)$ and $q_n=[z^n]Q(z)$ (these are not endpoint arguments). $p_0=q_0=0$. Matching coefficients in (II.7.1) yields

$$\begin{aligned}\dot p_1&=-\kappa p_1-\eta+s/2,&\dot q_1&=-\kappa q_1-s/2,\\\dot p_2&=-\kappa p_2+(\eta-s)p_1-s/2,&\dot q_2&=-\kappa q_2+(\eta-s)q_1+s/2.\end{aligned}$$

With zero initial coefficients, solve using the functions $\mathcal A,\mathcal B$ of (II.4.2):

$$\boxed{\begin{aligned}p_1&=-(\eta-s/2)\mathcal A, & q_1&=-s\mathcal A/2,\\p_2&=-s\mathcal A/2-(\eta-s)(\eta-s/2)\mathcal B,&q_2&=s[\mathcal A-(\eta-s)\mathcal B]/2.\end{aligned}}$$

Remember $P_{zz}(0)=2p_2$ and $Q_{zz}(0)=2q_2$. These formulas are especially important for the mixed-cumulant calibration identities in III.7.2, III.13 and III.19.2 (restated there), and for the start/end loadings of IV.B.1.1 ($a_j=-\sqrt k\,p_1$, $b_j=\sqrt k\,q_1$) and the leading orders of IV.6.4.

**(II.7.3) All-order directional constraint.** From $(1-z)P=(\chi+z)Q$, compare coefficients:

$$p_n-p_{n-1}=\chi q_n+q_{n-1}\quad(n\ge1),\qquad \chi=2\eta/s-1.$$

Consequently $p_1=\chi q_1$ and $p_2=\chi q_2+(\chi+1)q_1$. More generally $p_n=\chi q_n+(\chi+1)\sum_{i=1}^{n-1}q_i$. This recurrence remains valid at zeros of $P$ and $Q$. In particular $\chi=0$ eliminates $p_1$, not necessarily every higher-frequency response; inversion formulas dividing by $p_1$ must then be avoided. Observable meaning: $\chi_j=0$ ($\eta_j=s_j/2$) $\Leftrightarrow p_{j,1}=0\Leftrightarrow a_j=0$ in II.8.4, so factor $j$ adds nothing to the lag covariance $M_{11}$, and its finite-duration variance correction in II.7.4 vanishes. At $\chi=0$, $p_2=q_1=-s\mathcal A/2\ne0$ for $\tau>0$, so the first nonzero $p_r$ has $r\in\{1,2\}$ (this caps IV.B.4.4's "arbitrary $r$"). Inversions that remain valid at $\chi=0$: III.13.3–13.4, III.14.4, the ratio $\chi_j$ of III.19.e3, and IV.B.3–5. At $z=1$, $Q=0$ whenever the transform and denominators are finite; use the cross-multiplied identity rather than the ratio.

**(II.7.4) Low-order marginal log coefficients from the time equation.** Since $\partial_\tau\log G=sc(P-1)$ and $P(0)=0$ as a function of frequency,

$$[z]\log G=s\tau/2,\qquad [z^2]\log G=-\frac{s}{2}\int_0^\tau(1+p_1(r))dr.$$

As a cross-check, the first two derivatives of the log stationary single-factor transform are

$$\partial_z\log\phi(0)=-\theta\tau/2,$$
$$\partial_z^2\log\phi(0)=\theta\left[\tau-(\eta-s/2)\frac{\tau-\mathcal A_\tau}{\kappa}\right].$$

For the full model add $m\tau$ to the first derivative and $\lambda\sigma_J^2\tau$ to the second, summing the factors.

An independent time-domain derivation of the second derivative uses (I.10.1). Write $R^{(j)}=M_\tau-I_\tau/2$ with $M_\tau=\int_0^\tau\sqrt V\,dW$. Then $\operatorname{Var}(M_\tau)=\theta\tau$ and $\operatorname{Var}(I_\tau)=2\theta s(\tau-\mathcal A_\tau)/\kappa$ (II.5.2a). For the cross term, $\operatorname{Cov}(M_\tau,I_\tau)=\eta\theta(\tau-\mathcal A_\tau)/\kappa$: a Brownian shock at time $r$ raises $V_{r'}$ by $\eta$ times the shock, damped by $e^{-\kappa(r'-r)}$. Hence

$$\operatorname{Var}(R^{(j)}_\tau)=\theta\tau+\frac\theta\kappa\left(\frac s2-\eta\right)(\tau-\mathcal A_\tau),$$

in agreement with the display above. Subtracting the diffusion variances from the total return variance isolates the jump variance rate: $\lambda\sigma_J^2=[\operatorname{Var}(r)-\sum_j\operatorname{Var}(R^{(j)}_\delta)]/\delta$. These are exact derivatives, including the variance-drift/leverage contribution at finite duration. They are not the expected quadratic variation formula. Return moments and their interpretation are developed in III. (The transform result is canonical here; the same Itô derivation is restated in III.5.2, with $(\tau-\mathcal A_\tau)/\kappa=\mathcal H_\tau$, and the jump subtraction is III.15.1's $J_2=E_2/\delta$.)

Since $s/2-\eta=-s\chi/2$, equivalently $\operatorname{Var}(R^{(j)}_\tau)=\theta\tau-\theta s\chi(\tau-\mathcal A_\tau)/(2\kappa)$: the finite-duration correction has the sign of $-\chi$ and vanishes exactly when $p_1=0$ (II.7.3). This is also the exact return scale that IV.A.11 approximates by $\sqrt{\delta(\theta_1+\theta_2+J_2)}$ (correction about 0.04% at its baseline).

**Connection (→ III.5.3):** conditionally on $V_0=x$, with $d_{2,0}$ from II.4.2,

$$\operatorname{Var}_x(R^{(j)}_\tau)=C_{zz}+xD_{zz}=\theta\big[\tau-(\eta-s/2)\mathcal H_\tau-s\mathcal A_\tau^2/4\big]+2(x-\theta)\,d_{2,0}(\tau),$$

so the $x$-slope of the conditional return variance is $D_{zz}(0)=2d_{2,0}$ (checked against the matrix exponential to $4\times10^{-36}$; closes III.5.3's integral).

**(II.7.5) Derivatives at arbitrary argument or parameter.** For any variable $\xi$ (including $z,\tau$, or a structural coordinate), apply the quotient rule to the definitions:

$$G_\xi=F_\xi-sB_\xi-s_\xi B,$$
$$T_\xi=\frac{L_\xi-sA_\xi-s_\xi A-TG_\xi}{G},\quad P_\xi=T_\xi/s-Ts_\xi/s^2,$$
$$Q_\xi=\frac{sB_\xi+s_\xi B-QG_\xi}{G},\quad Z_\xi=\frac{A_\xi+sB_\xi+s_\xi B-ZG_\xi}{G}.$$

Here $s_\xi=0$ for time or frequency derivatives. Differentiating $Z-PQ=\Delta_M/G^2$ provides an independent check:

$$Z_\xi-P_\xi Q-PQ_\xi=(Z-PQ)(\partial_\xi\log\Delta_M-2G_\xi/G).$$

**(II.7.6) Direct all-order stationary coefficient engine.** For the ordinary Taylor coefficients $q_n=[z^n]Q$, put $r_n=\mathbf1_{n=0}+2q_n+\sum_{a=0}^n q_aq_{n-a}$ (the coefficients of $(1+Q)^2$). Negative indices vanish. For $n\ge1$, (II.7.1) yields

$$\dot q_n=-\kappa q_n+\eta\left(q_{n-1}+\sum_{a=0}^{n-1}q_aq_{n-1-a}\right)+\frac{s}{2}(r_{n-2}-r_{n-1}),\qquad q_n(0)=0.$$

All forcing terms involve lower frequency orders. Compute $p_n$ via (II.7.3). The single-factor marginal log coefficients are then given by a single integration:

$$\boxed{[z^n]\log\phi_\tau=-\frac{ks}{2}\int_0^\tau [p_{n-2}(r)-p_{n-1}(r)+\mathbf1_{n=1}-\mathbf1_{n=2}]\,dr,\qquad n\ge1.}$$

This follows directly from $\partial_\tau\log\phi=-ksc(P-1)$. It provides a particularly short alternative to solving the full Riccati system when the objective is stationary return cumulants or the derivatives in section 8. The $n$th cumulant is $n!$ times this coefficient. Add the independent drift/jump coefficients to the sum over factors for the total return. (Canonical; III.5.1's $\mathfrak c_n$ is $n!\times$ this with $ks=\theta$.) Together with II.7.3 and II.11.1 these coefficients give every Taylor coefficient $[z^d](\Phi A_a)$, $[z^d](\Phi B_a)$ needed for IV.7.2's polynomial-feature loadings without numerical differentiation; with II.8.3 and II.10.2 they are also the Taylor/recurrence checks requested in IV.B (e.g. IV.B.3.3, IV.B.4.4).

## 8. Derivatives of the normalized two-return transform

Use the earlier duration $H$, later duration $T_0$, gap $g_0$, and second transform argument $w$ as in (I.8.2). Write $x_j=e^{-\kappa_j g_0}$ here (a decay factor, not a variance endpoint; $g_0$ in physical time, so $x_j=e^{-\kappa_jg\delta}$ for a gap of $g$ bars as in III/IV.A, and IV writes it $r$ or $e^{-\nu_{e_j}g_0}$), $P_j=P_{j,H}(z)$, $Q_j=Q_{j,T_0}(w)$, $U_j=x_jP_jQ_j$. Let $\mathscr L=\log\mathcal R=-\sum_j k_j\log(1+U_j)$.

**(II.8.1) Derivatives at arbitrary frequencies.**

$$\mathscr L_z=-\sum_j\frac{k_j x_j P'_jQ_j}{1+U_j},\quad \mathscr L_w=-\sum_j\frac{k_j x_j P_jQ'_j}{1+U_j},$$
$$\boxed{\mathscr L_{zw}=-\sum_j\frac{k_j x_j P'_jQ'_j}{(1+U_j)^2}.}$$

For example $\mathscr L_{zz}=-\sum_j k_j[x_jP''_jQ_j/(1+U_j)-(x_jP'_jQ_j)^2/(1+U_j)^2]$. These follow by the log and quotient rules; primes here denote derivatives in the appropriate argument.

**(II.8.2) One-sided derivatives at zero.** Because $P_j(0)=Q_j(0)=0$,

$$\boxed{\mathscr L_w(z,0)=-\sum_j k_j q_{j,1}x_jP_j(z),\quad \mathscr L_z(0,w)=-\sum_j k_j p_{j,1}x_jQ_j(w).}$$

The first also equals $E[e^{zR_A}R_B]/\Phi_H(z)-E[R_B]$, and the second equals $E[R_Ae^{wR_B}]/\Phi_{T_0}(w)-E[R_A]$. The covariances here are bilinear, with no complex conjugation. Multiplying through by the marginal transform avoids numerical division; both the normalized and unnormalized quantities inherit the same exponential gap dependence. Independent jumps cancel in the normalized identities but not in the sampling variability of their empirical estimates. (Canonical; restated as III.9.2 and as IV.B.1.2's $F,G$ with $v\leftrightarrow w$.)

**Connection (→ II.5.3, IV.7.1, V.14):** since $q_{j,1}=-s_j\mathcal A_j(T_0)/2$, $\mathscr L_w(z,0)=\sum_j\tfrac12\theta_j\mathcal A_j(T_0)x_jP_j(z)$ with $P_j=-E_\pi[e^{zR}(V_{j,\rm end}-\theta_j)]/(\theta_j\phi_j)$ (II.5.3): the one-sided response is the earlier bar's Fourier-weighted end-variance moment times the later bar's conditional-mean slope. In IV.7.1's endpoint-projection language (with $f=e^{zR_A}$ or $R_A$, $h=R_B$), only the fundamentals survive and $a_j^{\rm II}=a^{\rm IV}_{e_j}(R;H)\,b^{\rm IV}_{e_j}(R;T_0)$, a rank-one modal residue. These are the unconditional (filter-free) counterparts of V.14.1's conditional features; II.8.6 supplies their $D$.

**(II.8.3) Arbitrary mixed log derivatives at the origin.** The expansion of $-\log(1+U)$ near zero gives, for $a,b_0\ge1$,

$$\boxed{\partial_z^a\partial_w^{b_0}\mathscr L(0,0)=a!b_0!\sum_j k_j\sum_{n=1}^{\min(a,b_0)}\frac{(-1)^n x_j^n}{n}[z^a]P_j(z)^n\,[w^{b_0}]Q_j(w)^n.}$$

The series truncates exactly for each fixed derivative order because $P,Q$ have zero constant term. Pure derivatives are zero. The mixed derivatives equal mixed cumulants of the actual two returns since the marginal log transforms have no mixed derivatives. This is an algebraic generating rule for the entire hierarchy of lagged mixed cumulants. Each factor contributes only the gap modes $x_j^n$, $n\le\min(a,b_0)$; there are no cross-factor modes such as $x_1x_2$ (log-vs-ratio mode structure canonical in I.8.4; $(z,w)$-coefficient form here, used by III.10.4, III.11.2).

*Spectral meaning.* $x_j^n=e^{-n\kappa_jg_0}$ is the CIR gap eigenvalue of Laguerre mode $n$: inserting the CIR gap kernel between the end coefficients $(k)_nP^n/n!$ and start coefficients $(k)_n(-Q)^n/n!$ of II.5.3 gives $\sum_n\frac{(k)_n}{n!}(-xPQ)^n=(1+xPQ)^{-k}$ (I.8.2). Equivalently, averaging V.3.3's predictive CF over a stationary first bar recovers $\mathcal R$ term by term, and term $n$ is the degree-$n$ Laguerre posterior coefficient $c_{t,ne_j}$ (IV.6, V.3.3). For cumulant statistics of order $(a,b_0)$ the modal sum therefore truncates **exactly** at $n\le\min(a,b_0)$, so no IV.7.1/IV.4.2 tail bound is needed. Caveat: distinct factors can still produce coincident harmonics, e.g. $x_1^2=x_2$ when $\kappa_2=2\kappa_1$ (IV.B.4.2, III.19.5).

*Gap design.* The order-$n$ mode of factor $j$ is most persistence-sensitive near $g_0\approx1/(n\kappa_j)$, i.e. $\approx1/(n\kappa_j\delta)$ bars (peak of $n\kappa g e^{-n\kappa g}$, II.9.3b). So first-order statistics target $1/\kappa_j$ and second-order ones (II.8.3a, II.8.4's $x_j^2$) also $1/(2\kappa_j)$; see II.8.6 for the rule with amplitudes and IV.A for the information-optimal design.

**(II.8.3a) Finite-frequency hierarchy in one argument.** The same expansion in $w$ alone holds at *any* $z$, because $Q_j(w)\to0$ as $w\to0$ regardless of $P_j(z)$. For $b_0\ge1$,

$$\boxed{\partial_w^{b_0}\mathscr L(z,0)=b_0!\sum_jk_j\sum_{n=1}^{b_0}\frac{(-1)^n}{n}P_j(z)^n\,x_j^n\,[w^{b_0}]Q_j(w)^n.}$$

Order $b_0$ therefore involves at most $2b_0$ gap modes (two per factor and order $n$). For $b_0=1$ this is II.8.2. For $b_0=2$,

$$\partial_w^2\mathscr L(z,0)=-2\sum_jk_jq_{j,2}x_jP_j(z)+\sum_jk_jq_{j,1}^2x_j^2P_j(z)^2.$$

With $\mu_B=E[R_B]$, this equals $E[e^{zR_A}(R_B-\mu_B)^2]/\Phi_H(z)-\operatorname{Var}(R_B)-\{E[e^{zR_A}R_B]/\Phi_H(z)-\mu_B\}^2$, a connected squared-return statistic whose gap modes do not mix factors. The coefficients come from II.7.6, so no empirical higher moments are needed to evaluate the theory. The derivatives in $z$ at $w=0$ follow symmetrically with $P\leftrightarrow Q$ and $p\leftrightarrow q$. (Canonical; the $b_0=2$ display and its observable form are restated in III.9.2a and IV.B.4.1/IV.B.4.3. Design use: it is the cross-mode-free squared-return statistic missing from III.19.5's table.)

**Connection (→ III.19.2, III.19.7, IV.7.3, IV.8.5, IV.B.4.2):** the $x_j$ amplitude of $\partial_w\mathscr L(z,0)$ is $-k_jq_{j,1}P_j(z)$ and the $x_j^2$ amplitude of $\partial_w^2\mathscr L(z,0)$ is $k_jq_{j,1}^2P_j(z)^2$, so at **every** $z$

$$k_j=\frac{\big([x_j]\,\partial_w\mathscr L(z,0)\big)^2}{[x_j^2]\,\partial_w^2\mathscr L(z,0)},$$

independent of $s_j,\eta_j$ and bar length. Unlike the origin version $k_j=2a_j^2/[x_j^2]M_{22}$ (II.8.4) it never fails at $a_j=0$, because $q_{j,1}\ne0$. It is the log-space form of IV.7.3's ratio-residue $k=C_1^2/(2C_2-C_1^2)$ and of III.19.7's $C_{20}/C_{10}^2=(k+1)/(2k)$: the log harmonic $1/(2k)$ has $k$-elasticity $-1$ versus $-1/(k+1)$ for the ratio residue, and it is free of cross-factor residues (only $2\kappa_1=\kappa_2$ collisions remain). IV.B.4.2's $c^{(2)}=f^2/k$ is this corollary.

**(II.8.4) First four mixed derivative identities.** For each factor define $a_j=-k_jp_{j,1}q_{j,1}$, $b_j=-2k_jp_{j,2}q_{j,1}$, $c_j=-2k_jp_{j,1}q_{j,2}$ (amplitudes, not Riccati coefficients). Set $M_{ab}=\partial_z^a\partial_w^b\mathscr L(0,0)$ (lag cumulants; not V.3.1's observation matrix $M_{ab}(r)$). Then

$$M_{11}=\sum_j a_jx_j,\qquad M_{21}=\sum_j b_jx_j,\qquad M_{12}=\sum_j c_jx_j,$$
$$\boxed{M_{22}=\sum_j\left[-4k_jp_{j,2}q_{j,2}x_j+2k_jp_{j,1}^2q_{j,1}^2x_j^2\right].}$$

If $a_j\ne0$, the latter is $\sum_j[(b_jc_j/a_j)x_j+(2a_j^2/k_j)x_j^2]$. The unfactored expression remains valid at $a_j=0$. For equal bars with gap $\ell\delta$ ($\ell$ a bar count as in III, not a Laguerre index) use $x_j=e^{-\kappa_j\ell\delta}$, i.e. $x_j^\ell$ in III's notation $x_j=e^{-\kappa_j\delta}$, so these sequences are sums of exponentials in $\ell$. Their algebraic inversion is in III.13 and IV.B.2.3, IV.B.4.2, IV.B.4.4. $M_{22}$ is a joint cumulant, not simply $\operatorname{Cov}(R_A^2,R_B^2)$. (Canonical; restated in III.8.2 and, in factored form, III.13.1; $a_j$ equals III.7.2's $-\tfrac12\theta_j(\eta_j-s_j/2)\mathcal A_H\mathcal A_{T_0}$.)

The $x_j^2$ coefficient $2a_j^2/k_j$ is the $[z^2w^2]$ coefficient ($\times4$) of I.8.4's relation $A_{j,2}=A_{j,1}^2/(2k_j)$, which holds at every $(z,w)$ (I.8.4 canonical; finite-$z$ form in II.8.3a). Generally $[x_j^2]M_{2r,2}=(2r)!\,k_jp_{j,r}^2q_{j,1}^2$, giving IV.B.4.4's $k=\binom{2r}{r}a_r^2/d_r$, with $r\le2$ by II.7.3; for $r=2$, $k=6a_2^2/d_2$ and $a_2=-v_j/2$ ($v_j$ the IV.B.2 variance-curve amplitude).

*Mode count (resolves an apparent conflict with IV.7.2).* $M_{22}$ has only the four rates $\kappa_j,2\kappa_j$. IV.7.2's "at most five rates" refers to $\operatorname{Cov}(R_A^2,R_B^2)=M_{22}+2M_{11}^2$ (II.8.5, centred returns), whose extra term $2M_{11}^2$ carries $\kappa_1+\kappa_2$. Joint-cumulant features therefore remove the cross harmonic that IV.8.4–8.5 otherwise null at a cost in signal.

**(II.8.5) Derivatives of the ratio rather than its logarithm.** For the ratio itself $\mathcal R=e^{\mathscr L}$, $\mathcal R_{zw}(0,0)=M_{11}$ and $\mathcal R_{zzww}(0,0)=M_{22}+2M_{11}^2$. This follows by expanding $e^{\mathscr L}=1+\mathscr L+\mathscr L^2/2+\cdots$ and noting that the lowest term in $\mathscr L$ is proportional to $zw$. It matters which object is differentiated or spectrally expanded: the log has separate single-factor harmonics; the ratio also has cross-factor harmonics (canonical statement I.8.4; restated in IV.7.3, III.8.2).

**Connection (→ III.8.1, III.10.3, IV.A.4.2):** centred marginals have no linear term, so $\operatorname{Cov}(R_A^2,R_B^2)=\mathcal R_{zzww}(0,0)=M_{22}+2M_{11}^2$ exactly (III.8.1's box): the squared-return covariance is a *ratio* statistic, which is why it carries the $\kappa_1+\kappa_2$ mode ($C_{11}$ of III.10.3). For the same reason sampling covariances of phase statistics are ratio-level and need IV.A.4.2's full lattice $\nu_{nm}=n\kappa_1+m\kappa_2$; there $r_j=-U_j/x_j$ in this section's notation. Tensor Laguerre modes with both entries nonzero appear in $\mathcal R$ but not in $\log\mathcal R$ (V.3.3).

**(II.8.6) Gap and structural derivatives.** For $n\ge1$, a local expansion at $|U_j|<1$ gives

$$\partial_{g_0}^n\mathscr L=\sum_j k_j(-\kappa_j)^n\sum_{r\ge1}(-1)^r r^{n-1}U_j^r.$$

In particular $\partial_{g_0}\mathscr L=\sum_j k_j\kappa_j U_j/(1+U_j)$, and $\partial_{g_0}^2\mathscr L=-\sum_jk_j\kappa_j^2 U_j/(1+U_j)^2$ by direct differentiation; these rational forms extend beyond the series disk where defined. For a parameter $\xi$,

$$\mathscr L_\xi=-\sum_j[k_{j,\xi}\log(1+U_j)+k_j U_{j,\xi}/(1+U_j)],$$
$$U_{j,\xi}=x_j(P_{j,\xi}Q_j+P_jQ_{j,\xi})-g_0\kappa_{j,\xi}U_j.$$

If the gap also changes, include $-\kappa_jg_{0,\xi}U_j$. These are the sensitivities needed for jump-independent structural estimating equations (IV.B; the $D$ of III.19.9's $\mathcal I(\mathcal D)$, III.19.e10). For different bar durations use the relevant $P_H,Q_{T_0}$ duration derivatives from II.7.1.

**Gap choice from this derivative (→ III.11.3, III.12.5, III.19.4, IV.8.5, IV.A.8.1, IV.A.11, IV.B.12.2).** Along the persistence-only direction of II.9.3b ($\kappa_{j,\xi}=\kappa_j$, $k,s,\eta$ fixed), the gap part of $U_{j,\xi}$ is $-g_0\kappa_jU_j$, and mode $n$ has $\log\kappa$-sensitivity $n\kappa_jg_0e^{-n\kappa_jg_0}$, maximal at $g_0=1/(n\kappa_j)$ (i.e. $1/(n\kappa_j\delta)$ bars). This is IV.8.5's rule $g_0\approx1/\nu$, and III.12.5's leakage Jacobian $J_j$ is its $n=1$ window average. In $\log g_0$ the curve $\exp(u-e^u)$, $u=\log(n\kappa g_0)$, only translates with $\kappa$, so log-spaced (dyadic) windows are the scale-equivariant choice when $\kappa$ is unknown. Keeping the amplitude's own $\kappa$-dependence (the $x_j(P_{j,\xi}Q_j+P_jQ_{j,\xi})$ term, $P_\xi,Q_\xi$ from II.7.5) moves the peak: for the $C_V$ amplitude $w\mathcal A_\delta^2$ it is at $g_0^*=(1-c)/\kappa$, $c=2(1-\kappa\delta/\operatorname{expm1}(\kappa\delta))\approx\kappa\delta$, i.e. gap $\approx1/\kappa-\delta$ or start-to-start lag $\approx1/\kappa$ (6.22 vs 7.2 days at $\kappa=35$; 83.0 vs 84 at $\kappa=3$, daily bars). The general amplitude-inclusive rule is to maximize $|\partial_\epsilon M_{ab}(g_0)|$ with this section's $U_{j,\xi}$. The benchmark gap grid $\{7,19,42,84\}$ bars of IV.A.11, IV.B.12.2 and III.19.4 is exactly $\{1/\kappa_2,\ d_g^*,\ 1/(2\kappa_1),\ 1/\kappa_1\}$ at the generating $\kappa=(3,35)$/yr, with $d_g^*=\log(\kappa_2/\kappa_1)/(\kappa_2-\kappa_1)$ the root-separation gap (III.19.e6): an oracle choice. These are sensitivity peaks, not information optima; the D-optimal gap design (amplitude-invariant, white-noise idealization) is in III.19.4 and IV.A.11.

## 9. Structural parameter derivatives of the affine equations

**(II.9.1) Generic first sensitivity.** Let $\xi$ be a real model coordinate, with fixed $z,q,\tau$ and smooth parameters. Differentiating $\dot D=\alpha D^2+bD+c$ gives

$$\boxed{\dot D_\xi=hD_\xi+\alpha_\xi D^2+b_\xi D+c_\xi,\qquad \dot C_\xi=\beta D_\xi+\beta_\xi D.}$$

Initial values are zero for fixed $q$; if $q$ depends on the parameter, $D_\xi(0)=q_\xi$. Variation of constants gives

$$D_\xi(\tau)=E(\tau,0)q_\xi+\int_0^\tau E(\tau,r)(\alpha_\xi D_r^2+b_\xi D_r+c_\xi)dr.$$

For the original return model $c_\xi=0$ for structural parameters. This is not true for every generalized observation model.

**(II.9.2) Coefficient derivatives in two coordinate systems.** At fixed transform arguments:

| Coordinate (others fixed) | $\alpha_\xi$ | $b_\xi$ | $\beta_\xi$ |
|---|---:|---:|---:|
| $\kappa$ in $(\kappa,\theta,\sigma,\rho)$ | 0 | $-1$ | $\theta$ |
| $\theta$ | 0 | 0 | $\kappa$ |
| $\sigma$ | $\sigma$ | $\rho z$ | 0 |
| $\rho$ | 0 | $\sigma z$ | 0 |
| $\kappa$ in $(\kappa,k,s,\eta)$ | $s$ | $-1$ | $ks$ |
| $k$ | 0 | 0 | $\kappa s$ |
| $s$ | $\kappa$ | 0 | $\kappa k$ |
| $\eta$ | 0 | $z$ | 0 |

Note particularly that $D$ is independent of $k$ in natural coordinates, while $C$ is linear in $k$. The stationary log factor transform $-k\log G$ is likewise linear in $k$ when $(\kappa,s,\eta)$ are fixed. The same holds for the normalized two-return log transform $-\sum_jk_j\log(1+P_jQ_jx_j)$ and the horizon contrast $-\sum_jk_j(\log G_{j,n\delta}-n\log G_{j,\delta})$, because $G,P,Q$ do not involve $k$. Writing $k_j=\theta_j/s_j$, the log marginal transform centered by its mean (I.1.5) is

$$\log\Phi_\tau(z)-z\,E[R_\tau]=\sum_j\theta_j\left(-\frac{\log G_{j,\tau}(z)}{s_j}+\frac{z\tau}{2}\right)+\lambda\tau\left(e^{\sigma_J^2z^2/2}-1\right).$$

It is exactly linear in $(\theta_1,\theta_2,\lambda)$ once $(\kappa_j,s_j,\eta_j,\sigma_J)$ are fixed. III.16.5 uses this to profile those three parameters out of the calibration (III.16.3's "linear in the shapes $k_j$" is the same fact at fixed $s_j$). In conventional coordinates changing $\kappa$ also changes $s$ and $k$, so the two rows labeled $\kappa$ must not be interchanged. (Canonical; restated in III.14.5, III.16.3, III.16.5.)

**Connection (→ I.1.5, IV.A.11, IV.B.8, V.13.6, III.19.9):** the centred transform contains no $m$, which resolves I.1.5's drift plug-in caveat. Because $\mathsf A$ and hence $\mathsf M$, $G$, $G_*$ depend only on $(\kappa,s,\eta)$: (i) IV.A.11's $k_j$ column is exactly $\partial_{k_j}\log\mu_f=-\log G_{*,j}$, with no differencing; (ii) in V.13.6, $dA=dF=dL=d\Delta_M=0$ along $k$, so the $k$-derivative of the Bessel kernel is only its explicit term plus $\partial_\nu I_\nu$; (iii) IV.B.8's jump-residual fit and III.19.9's nuisance block can profile $(\theta_1,\theta_2,\lambda)$ by linear least squares.

**(II.9.3) Coordinate Jacobians.** From (I.2.1), logarithmic differentials in the positive interior are

$$d\log s=2d\log\sigma-d\log\kappa,\quad d\log k=d\log\theta-d\log s,$$
$$d\eta=\rho\,d\sigma+\sigma\,d\rho,\quad d\log w=d\log k+2d\log s.$$

The inverse differential identities are

$$d\log\theta=d\log k+d\log s,\quad d\log\sigma=\tfrac12(d\log\kappa+d\log s),$$
$$d\rho=d\eta/\sigma-\rho\,d\log\sigma.$$

In $(\kappa,w,k,\rho)$ coordinates, $d\log s=(d\log w-d\log k)/2$ and $d\log\sigma=d\log\kappa/2+(d\log w-d\log k)/4$. For $\xi_\rho=\operatorname{atanh}\rho$, $d\rho=(1-\rho^2)d\xi_\rho$ (interior only). For ordered speeds with $\xi_1=\log\kappa_1$, $\xi_2=\log(\kappa_2-\kappa_1)$, $\partial_{\xi_1}\kappa_1=\partial_{\xi_1}\kappa_2=\kappa_1$ and $\partial_{\xi_2}\kappa_2=\kappa_2-\kappa_1$, $\partial_{\xi_2}\kappa_1=0$. Thus changing the first coordinate changes both factors. If $J_{ai}=\partial\Theta_a/\partial\xi_i$, $\nabla_\xi f=J^\top\nabla_\Theta f$ and $\nabla_\xi^2f=J^\top\nabla_\Theta^2 fJ+\sum_a f_{\Theta_a}\nabla_\xi^2\Theta_a$. The second term cannot in general be dropped away from a stationary point (restated in III.17.4). These are exactly the optimizer coordinates of III.16.3, IV.A.11, IV.B.12.2 and V.16.1 ($\log\kappa_1,\log w_1,\log k_1,\operatorname{atanh}\rho_1,\log(\kappa_2-\kappa_1),\dots$); with II.10.1, II.10.5 and II.11.3 they replace those sections' central-difference Jacobians by analytic ones, which matters most for the small eigenvalues ($\lambda_{\min}\sim10^{-6}$) of IV.A.11.

**(II.9.3a) Explicit Jacobian of the generator coordinates.** The Riccati coefficients and gamma law depend on $z_*=(\kappa,\eta,\alpha,k,s)$, with $\alpha=\sigma^2/2$. Their Jacobian with respect to $p=(\kappa,\theta,\sigma,\rho)$ is

$$J_*=\frac{\partial z_*}{\partial p}=\begin{pmatrix}1&0&0&0\\0&0&\rho&\sigma\\0&0&\sigma&0\\k/\kappa&k/\theta&-2k/\sigma&0\\-s/\kappa&0&2s/\sigma&0\end{pmatrix}.$$

For any scalar $f$, $\nabla_pf=J_*^\top\nabla_{z_*}f$. A Hessian–vector product along $\dot p$ is $J_*^\top\dot a_*+\dot J_*^\top a_*$, where $a_*=\nabla_{z_*}f$ and dots denote directional derivatives. The five coordinates are redundant ($\alpha=\kappa s$): $d\alpha=s\,d\kappa+\kappa\,ds$, so $f_{z_*}$ is not unique, but $\nabla_pf$ is. The Hessian–vector product serves V.15.3's weak-direction diagnostics.

**(II.9.3b) Persistence-only direction.** The infinitesimal direction

$$d\kappa=\kappa\,d\epsilon,\quad d\sigma=\tfrac12\sigma\,d\epsilon,\quad d\rho=-\tfrac12\rho\,d\epsilon,\quad d\theta=0$$

leaves $k,s,\eta$ (hence the stationary law, $\theta$ and $w$) fixed and changes only the speed: $d\log\kappa=d\epsilon$ and $de^{-n\kappa\tau}/d\epsilon=-n\kappa\tau e^{-n\kappa\tau}$. In natural coordinates it is the pure $\kappa$ row of II.9.2, with $\alpha_\kappa=s$ and $b_\kappa=-1$. This is distinct from the direction that fixes $\kappa$ and $w=\theta s$ while trading $\theta$ against $s$; that direction preserves the variance of variance, not the mean (it is III.18.5's "$\theta_js_j$ compensation"). A third natural direction, fixed $(\kappa,\theta)$ with $k\partial_k-s\partial_s$, is IV.3.5 (II.5.5): it is invisible to the first Laguerre mode, whereas the $w$-preserving direction has $\ell_1$ coefficient $-\sqrt k$. For lag design from $n\kappa\tau e^{-n\kappa\tau}$ see II.8.3 and II.8.6.

**(II.9.4) Second parameter sensitivities.** For coordinates $i,j$,

$$\begin{aligned}\dot D_{ij}={}&hD_{ij}+2\alpha D_iD_j+(2\alpha_iD+b_i)D_j+(2\alpha_jD+b_j)D_i\\&+\alpha_{ij}D^2+b_{ij}D+c_{ij},\\\dot C_{ij}={}&\beta D_{ij}+\beta_iD_j+\beta_jD_i+\beta_{ij}D.\end{aligned}$$

Initial data are zero unless $q$ varies. This formula also applies to combinations of parameter and frequency derivatives by allowing $b_i,c_i$ to represent frequency derivatives. The highest derivative again satisfies a linear ODE. Higher orders follow by multivariate Leibniz, as in II.3.3, with derivatives of $\alpha,b,c,\beta$ included.

## 10. Matrix-exponential derivatives and arbitrary return sequences

**(II.10.1) Fréchet derivative.** For a parameter $\xi$ at fixed duration, $\mathsf M_\xi=\partial_\xi e^{\tau\mathsf A}$ solves

$$\dot{\mathsf M}_\xi=\mathsf A\mathsf M_\xi+\mathsf A_\xi\mathsf M,\quad \mathsf M_\xi(0)=0,$$
$$\boxed{\mathsf M_\xi=\int_0^\tau e^{(\tau-r)\mathsf A}\mathsf A_\xi e^{r\mathsf A}dr.}$$

In general $\mathsf M_\xi\ne\tau\mathsf A_\xi\mathsf M$ unless the matrices commute. Equivalently, the upper-right $2\times2$ block of

$$\exp\left(\tau\begin{pmatrix}\mathsf A&\mathsf A_\xi\\0&\mathsf A\end{pmatrix}\right)$$

is $\mathsf M_\xi$; both diagonal blocks are $\mathsf M$. For frequency derivatives, $\mathsf A_z=\begin{pmatrix}\eta&z-1/2\\0&0\end{pmatrix}$ and $\mathsf A_{zz}=\begin{pmatrix}0&1\\0&0\end{pmatrix}$. Higher frequency derivatives of the generator vanish. For a duration depending on $\xi$, add $\mathsf A\mathsf M\tau_\xi$ to the fixed-duration derivative.

**(II.10.1a) Transpose (adjoint) form.** Write $\mathscr L_{\exp}(\mathsf X,\mathsf E)=\int_0^1e^{(1-t)\mathsf X}\mathsf Ee^{t\mathsf X}dt$, so $\mathsf M_\xi=\mathscr L_{\exp}(\tau\mathsf A,\tau\mathsf A_\xi)$. For any $2\times2$ matrix $\mathsf Y$,

$$\operatorname{tr}\!\left[\mathsf Y^\top\mathscr L_{\exp}(\mathsf X,\mathsf E)\right]=\operatorname{tr}\!\left[\mathscr L_{\exp}(\mathsf X^\top,\mathsf Y)^\top\mathsf E\right].$$

This is the plain (bilinear) transpose, not the Hermitian adjoint, so it is valid for complex $\mathsf X$. It lets a scalar objective $\Re\operatorname{tr}(\mathsf Y^\top d\mathsf M)$ be pulled back to the generator with one Fréchet evaluation, $\operatorname{tr}(\mathcal V^\top d\mathsf A)$ with $\mathcal V=\tau\mathscr L_{\exp}(\tau\mathsf A^\top,\mathsf Y)$, instead of one per parameter. Its use in likelihood adjoints is in V.12.2 (same non-Hermitian transpose) and V.13.3/V.13.6.

**Connection (→ V.13.3, V.13.6):** aggregate the kernel partials in the Möbius entries into a $2\times2$ matrix $\mathsf Y_j(u)$ per factor and frequency and pull back once: $\operatorname{tr}(\mathsf Y^\top d\mathsf M)=\operatorname{tr}(\mathcal V^\top d\mathsf A)$, $\mathcal V=\delta\mathscr L_{\exp}(\delta\mathsf A^\top,\mathsf Y)$. Since $c_\xi=0$ for structural coordinates (II.9.1), $d\mathsf A=\begin{pmatrix}b_\xi&0\\-\alpha_\xi&0\end{pmatrix}$, so all structural scores need only $\mathcal V_{11}$ and $\mathcal V_{21}$ per frequency, combined with the $(\alpha_\xi,b_\xi)$ rows of II.9.2 and chained by II.9.3–9.3a.

**(II.10.2) Higher matrix sensitivities.** At fixed duration,

$$\dot{\mathsf M}_{ij}=\mathsf A\mathsf M_{ij}+\mathsf A_i\mathsf M_j+\mathsf A_j\mathsf M_i+\mathsf A_{ij}\mathsf M,$$

with zero initial condition. For any multi-index $\mathbf n$ the general equation is $\dot{\mathsf M}_{\mathbf n}=\sum_{\mathbf j\le\mathbf n}\binom{\mathbf n}{\mathbf j}\mathsf A_{\mathbf j}\mathsf M_{\mathbf n-\mathbf j}$. For a one-variable Taylor expansion at $z=0$, write $\mathsf A(z)=\sum_{j=0}^2\mathsf A^{[j]} z^j$ (with $\mathsf A^{[2]}=\mathsf A_{zz}/2$); then $\dot{\mathsf M}^{[n]}=\sum_{j=0}^{\min(n,2)}\mathsf A^{[j]}\mathsf M^{[n-j]}$, $\mathsf M^{[0]}(0)=I$ and other coefficients initially zero. These recursions furnish a third independent derivative engine. (Unverified route, → IV.A.12:) applied to each bar matrix of IV.A.2.1's event partition and converted by II.1.2, they give exact means, derivatives and long-run variances of mixed-cumulant and polynomial features as frequency derivatives at zero, leaving only moment/CLT regularity open.

**(II.10.3) Discriminant and determinant.** With $d^2=b^2-4\alpha c$, for $d\ne0$,

$$d_\xi=(bb_\xi-2\alpha_\xi c-2\alpha c_\xi)/d.$$

At $d=0$ use the entire matrix-exponential formula or its series rather than singular derivatives of the square root. For the normalized determinant,

$$\partial_\xi\log\Delta_M=\tau b_\xi+b\tau_\xi.$$

The derivative of the determinant identity is an inexpensive implementation check. The continuous logarithm is essential for complex $b\tau$. (Canonical; restated in IV.9.1, IV.9.5, V.8.1, V.10.2, V.13.6; IV.B.5.1's coth form uses the same $d$.)

**(II.10.4) Derivatives of the affine exponents from matrix entries.** Let $N=Aq+B$, $H=Lq+F$. For arbitrary $\xi$, including a varying $q$,

$$N_\xi=A_\xi q+Aq_\xi+B_\xi,\quad H_\xi=L_\xi q+Lq_\xi+F_\xi,$$
$$D_\xi=(N_\xi-DH_\xi)/H,\quad C_\xi=-k_\xi\log H-kH_\xi/H.$$

Second quotient derivatives may be obtained without expanding a rational expression: differentiate $N=DH$ twice to get $D_{ij}=(N_{ij}-D_iH_j-D_jH_i-DH_{ij})/H$. Apply (II.1.3) for $C_{ij}$. These formulas must agree with II.9. If a scaled matrix $\mathsf M=e^a\widetilde{\mathsf M}$ is used, $D$ is unchanged but $C=-k(a+\log\widetilde H)$; include derivatives of $a$ and $k$.

**(II.10.5) Multi-bar differentiation.** In (I.9.1) write the chronological sequence product as $M_1\cdots M_m$ including gap matrices. For a coordinate $\xi$,

$$\partial_\xi(M_1\cdots M_m)=\sum_{i=1}^m M_1\cdots M_{i-1}(\partial_\xi M_i)M_{i+1}\cdots M_m.$$

Prefix and suffix products allow each summand to be formed without repeating the entire product. If differentiating with respect to a single return argument, only the corresponding bar matrix and jump multiplier depend on that argument (for disjoint bars). For repeated derivatives, apply the matrix product rule, preserving order; the matrices generally do not commute. Apply (II.1.3) to $G_*=F_*-sB_*$ (block responses $T_*,P_*,Q_*,Z_*$ and their use for overlapping-pattern means, covariances and tails are defined in IV.A.2.2–IV.A.4.2) to obtain derivatives of arbitrary stationary finite-dimensional return transforms. This generates higher-lag multi-return moments and cumulants beyond the two-bar formula, and gives an independent check of IV.B.9.1–9.2's three-return identities. For overlapping bars, first partition as in I.9.2.

**Connection (→ V.1.2, V.13.2) (unverified):** V.1.2's likelihood $\langle1,\mathcal A_{r_T}\cdots\mathcal A_{r_1}p_0\rangle$ has the same ordered-product structure; the prefix and suffix products here play the roles of V's forward states $w_{t-1}$ and backward functions $D_t$, so V.13.2's adjoint score is this product rule applied inside the Fourier inversion. (Unverified, → IV.A.2.2:) with $q=0$, $Q_*=sD_*/(1-sD_*)$, so $Q_*$ can be propagated by II.7.1's $\dot Q$ equation backwards over the event-partition intervals with each interval's $z_l$, independently of the matrix product; this is also why II.7.3 holds per bar but not per block.

## 11. Jump derivatives and the Gaussian boundary

**(II.11.1) Frequency derivatives.** Set $a=\sigma_J^2/2$ and $L_J=\log\Phi_{J,\tau}=\lambda\tau(e^{az^2}-1)$. Then

$$\partial_z L_J=\lambda\tau\sigma_J^2z e^{az^2},\qquad \partial_z^2L_J=\lambda\tau(\sigma_J^2+\sigma_J^4z^2)e^{az^2}.$$

For arbitrary order, $\partial_z^n e^{az^2}=e^{az^2}H_n(z)$ where $H_0=1$ and $H_{n+1}=H_n'+2azH_n$ (polynomial recurrence, not the standard Hermite normalization). The Taylor coefficients give

$$\partial_z^{2n} L_J(0)=\lambda\tau(2n-1)!!\sigma_J^{2n},\quad\partial_z^{2n-1}L_J(0)=0\quad(n\ge1).$$

Drift adds $m\tau$ to the first derivative of the log total transform and zero to higher derivatives. The time derivative of $L_J$ is $\lambda(e^{az^2}-1)$.

**(II.11.2) Conventional parameter sensitivities.** For $\lambda,\sigma_J>0$,

$$\partial_{\log\lambda} L_J=L_J,\qquad \partial_{\log\sigma_J}L_J=\lambda\tau\sigma_J^2 z^2e^{az^2},$$
$$\partial_{\log\lambda,\log\sigma_J}L_J=\partial_{\log\sigma_J}L_J,$$
$$\partial_{\log\sigma_J}^2 L_J=\lambda\tau(2\sigma_J^2z^2+\sigma_J^4z^4)e^{az^2},\quad \partial^2_{\log\lambda}L_J=L_J.$$

At $z=iu$ the first size derivative is negative real for $u\ne0$. On the Fourier axis put $\varsigma=\sigma_J^2u^2/2$; then $L_J(iu)=-\lambda\tau(1-e^{-\varsigma})$ and

$$\partial_\lambda L_J=-\tau(1-e^{-\varsigma}),\quad \partial_{\sigma_J}L_J=-\lambda\tau\sigma_Ju^2e^{-\varsigma},\quad \partial_{\log\sigma_J}L_J=-2\lambda\tau\,\varsigma e^{-\varsigma}.$$

The size sensitivity has maximal magnitude at $\varsigma=1$, i.e. $u_J^*=\sqrt2/\sigma_J$. At low frequency the $\log\lambda$ and $\log\sigma_J$ directions are nearly proportional, since both are $\approx-\lambda\tau\varsigma\times\{1,2\}$. This is a sensitivity peak, not a statistically optimal frequency (III.19.8–9, IV.A.6.2, IV.A.7.1, IV.A.8.3a). These are derivatives of the log jump transform, not the observed-data likelihood score. To differentiate $\Phi_J$ itself use (II.1.2–3). (Canonical; restated in III.19.8 as $B_J=-L_J/\tau$, III.19.e9, in IV.B.8.1 and in V.13.5 with $\tau=\delta$.) The low-frequency proportionality $1{:}2$ of the $\log\lambda$ and $\log\sigma_J$ directions is the frequent-small-jump ridge of III.18.5.

*Jump-frequency landmarks, each with its criterion.* (a) $u_J^*=\sqrt2/\sigma_J$: peak of $|\partial_{\log\sigma_J}L_J|$ in $(\lambda,\sigma_J)$ coordinates, and also the minimizer of the $r$-sensitivity of IV.B.8.2's two-frequency $\sigma_J^2$ inversion; $u=2^{1/4}/\sigma_J$ makes the pair $(u,\sqrt2u)$ straddle it geometrically. (b) $\approx1.23/\sigma_J$: peak $\log\sigma_J$ sensitivity of III.15.4's $\sqrt2$-contrast. (c) $u_{1/2}=\sqrt{2\log2}/\sigma_J=1.1774/\sigma_J$ (III.19.8, IV.A.8.1): puts $r=e^{-\varsigma}$ at the midpoint $1/2$ of its interval. (d) In the $(\log J_2,\gamma)$ coordinates of II.11.3 there is no peak: with $x=h_J\gamma=-\sigma_J^2u^2/2$, $\gamma\partial_\gamma L_J=\tau[1+(x-1)e^x]/\gamma$ has $x$-derivative $xe^x<0$ and rises monotonically to $\lambda\tau$. So the peaks depend on coordinates and serve only as seeds; the statistically meaningful choice maximizes the nuisance-profiled information $I_{\psi\mid\nu}$ (IV.A.7.1, IV.A.8.3a). Note also that IV.A.11's $1/\sqrt H$ frequency scaling never evaluates two horizons at the same physical $u$, so IV.B.8.1's horizon-invariance check is absent from those benchmarks.

**(II.11.3) Gaussian-boundary coordinates.** From I.3.2 (canonical form of $\log\Phi_J$; restated in III.15.3, IV.B.8.3, V.13.5). Set $J_2=\lambda\sigma_J^2>0$, $\gamma=1/\lambda\ge0$ (zero denotes the Gaussian limit). Write $h_J=J_2z^2/2$, so

$$L_J=\tau\operatorname{expm1}(h_J\gamma)/\gamma=\tau\sum_{n=0}^\infty\frac{h_J^{n+1}\gamma^n}{(n+1)!}.$$

At fixed $J_2$, the series defines the removable singularity and all right derivatives at zero. In particular

$$\boxed{\partial_{\log J_2}L_J=\tau h_J e^{h_J\gamma},\qquad \partial_\gamma L_J=\tau\frac{1+(h_J\gamma-1)e^{h_J\gamma}}{\gamma^2}.}$$

The second tends to $\tau h_J^2/2$ at $\gamma=0$; $\partial_\gamma^n L_J|_{\gamma=0}=\tau h_J^{n+1}/(n+1)$ for $n\ge0$. On the Fourier axis $h_J=-J_2u^2/2$, so the first boundary derivative in $\gamma$ is $\tau J_2^2u^4/8$. The mixed $\log J_2,\gamma$ derivative is $\tau h_J^2 e^{h_J\gamma}$, and the second $\log J_2$ derivative is $\tau h_J(1+h_J\gamma)e^{h_J\gamma}$. Near zero, use the series to avoid subtracting nearly equal terms. At $J_2=0$, these log coordinates break down and separate intensity/size identification is lost. At $\gamma=0$, ordinary interior asymptotic inference need not hold. The boundary score is fourth order in $u$, which quantifies III.19.8's "near zero only $J_2$ is visible"; the closed-form columns here replace IV.A.11's and IV.B.12.2's differenced jump Jacobians, including the one-sided difference at $\gamma=0$.

**(II.11.4) Jump moment coordinates.** For $J_4=3\lambda\sigma_J^4$ (fourth cumulant per unit time), $\sigma_J^2=J_4/(3J_2)$, $\lambda=3J_2^2/J_4$, and $\gamma=J_4/(3J_2^2)$. Thus $d\log\sigma_J=(d\log J_4-d\log J_2)/2$ and $d\log\lambda=2d\log J_2-d\log J_4$ in the positive interior. These relations are used in III.15.1 (which restates II.11.1's cumulants as $E_n=\delta J_n$) and IV.B.8.3; the Gaussian boundary is $J_4=0$ at fixed positive $J_2$. The jump-only standardized fourth cumulant is $3\gamma/\tau=3/(\lambda\tau)$ (III.19.8).

## 12. Consistency checks and derivative implementation

The following are identities to test, not claims of global numerical convergence or parameter identification. This list is the continuous-identity layer of V.15.1(a) and the analytic reference for IV.A.12's and IV.B.12.1's independent checks.

1. At $\tau=0$, $D=q,C=0,\mathsf M=I$. Parameter and frequency sensitivities vanish for fixed terminal exponent, while $D_q=1$ and higher pure $q$ derivatives vanish.
2. At $z=q=0$, $D=C=0$ for all parameters. All pure structural derivatives of the normalized conditional or marginal transform at zero arguments vanish; the same is true for the two-return ratio if either return argument is zero.
3. Compare the Riccati ODE, matrix Fréchet derivative and direct quotient formulas at the same $(z,q,\tau)$, using the normalized matrix. Compare higher-order Taylor coefficients to derivatives with the appropriate factorials.
4. At $z=0$, compare terminal derivatives against the CIR-only formulas (II.5.1); at zero gap the stationary two-bar transform at equal arguments equals the longer-bar transform (I.11, I.5.4).
5. Check the cross-multiplied directional identity and its derivatives, the determinant identity and the start/end weighted moments; preserve the ordering of bar arguments.
6. For real $u$, $\varphi(-u)=\overline{\varphi(u)}$ implies $\varphi^{(n)}(-u)=(-1)^n\overline{\varphi^{(n)}(u)}$. Structural derivatives preserve the conjugate symmetry for real parameters. Use the chain factor $i^n$ when converting from $z$ derivatives to Fourier-frequency derivatives. (V.10.1 applies the same symmetry to the moment-density matrix; IV.A.1.1 uses it to drop conjugate frequencies.)
7. Near the Gaussian jump boundary compare the analytic derivatives to the Taylor limit and one-sided differences, not a central difference extending into a negative inverse-intensity domain.
8. For verification by finite differences, hold time units, physical arguments and the parameterization fixed; vary the step size to distinguish cancellation and truncation error. A complex-step derivative is not automatically valid for a complex-valued transform evaluated with branches or nonanalytic operations. Use an analytic derivative, a local series or central differences with consistent branches.

### Formula index by use

| Need | Primary identities |
|---|---|
| Arbitrary derivative order in return and endpoint arguments | II.3.2–3, II.4.1 |
| Exact pure terminal derivatives | II.3.4, II.5.1 |
| Horizon slope/curvature, jump-free horizon differences | II.2.3–4 |
| Integrated-variance moments | II.5.2, II.5.2a |
| Weighted starting/ending variance moments | II.5.3–4 |
| Stationary gamma scores | II.5.5 |
| Stationary marginal cumulant coefficients | II.6.1–2, II.7.4 |
| Directional dependence derivatives | II.7.1–3, II.8.1–4 |
| Higher lagged mixed cumulants; finite-frequency hierarchy | II.8.3, II.8.3a, II.8.4–5 |
| Structural Jacobians and Hessians | II.9.1–4, II.9.3a–b, II.10.1–4 |
| Linearity in $(\theta_1,\theta_2,\lambda)$ for profiling | II.9.2 |
| Adjoint pullback of matrix-exponential derivatives | II.10.1a |
| Arbitrary sequences and overlapping-return derivatives | II.10.5, I.9.1–2 |
| Jump derivatives and small-jump Gaussian limit | II.11.1–4 |
| Frequency-free $k_j$ identification; log vs ratio mode counts | II.8.3a, II.8.4, II.8.5 |
| Model-derived gap and jump-frequency landmarks (seeds, not optima) | II.8.3, II.8.6, II.9.3b, II.11.2 |
| Conditional integrated-variance and return variances (closed form) | II.5.2, II.7.4 |

### Numerical spot checks for this consolidation

Using 45-digit mpmath arithmetic, I compared selected formulas with numerical derivatives of the normalized 2 × 2 matrix exponential and stationary two-endpoint transform. Across three factor settings (including one with gamma shape below 1), two nonzero arguments per setting, and daily or longer durations, 87 scalar checks covered the first two directional coefficients, low-order mixed Riccati coefficients, marginal second derivative, auxiliary duration equations, endpoint mixed derivatives, and the natural-coordinate mean-reversion Fréchet derivative. The largest scaled absolute discrepancy, using denominator $\max(1,|a|,|b|)$, was approximately $1.05\times10^{-45}$. These are high-precision spot checks, not a formal proof, a global branch-safety test or a validation of every equation in this volume. The derivations above supply the algebraic justification; no calibration or filtering experiment was performed.

A second pass against the identity atlas checked the formulas added in that pass, in 40-digit mpmath arithmetic. The settings were four factor configurations $(\kappa,\theta,\sigma,\rho)\in\{(2,.03,.25,-.7),(20,.015,.8,-.4),(4,.04,.6,0),(8,.02,.4,.3)\}$, durations $1/252$, $5/252$ and $1/2$, and Fourier frequencies 15, 75 and 130. Worst scaled discrepancies:

| Formula | Worst discrepancy |
|---|---:|
| II.2.4 horizon slope (Q form) | $6.0\times10^{-41}$ |
| II.2.4 zero-horizon curvature | $2.1\times10^{-41}$ |
| II.5.2a Var and both covariances | $5.6\times10^{-45}$ |
| II.7.4 variance decomposition | $5.6\times10^{-45}$ |
| II.8.3a ($b_0=2$) | $5.6\times10^{-45}$ |
| II.9.3a Jacobian | $7.2\times10^{-43}$ |
| II.10.1a transpose identity (random complex matrices) | $2.0\times10^{-41}$ |

The connected-statistic expression in II.8.3a was corrected during this pass: the atlas form requires the $-\operatorname{Var}(R_B)$ term.

### Dependencies and editorial notes

The principal sources are Volume I and the earlier returns-only algebraic derivations in this conversation: the directional response ODEs and low-order $P,Q$ coefficients, the first mixed cumulants, the one-sided transform derivatives, and the Gaussian-boundary jump coordinates. The mixed Riccati recursions, general matrix sensitivity equations, mixed endpoint formula and explicit coefficient conventions are additional derivations in this consolidation. Material ported from the identity atlas: II.2.4 (HOR-03/04), II.5.2a (CIR-04, HOR-02), the end-minus-start remark in II.5.3 (SHP-05), II.5.5 (ADJ-05), the variance decomposition in II.7.4 (JMP-08), II.8.3a (COV-07/08), the linearity remark in II.9.2 (EST-05/06), II.9.3a (ADJ-07), II.9.3b (SPEC-03), II.10.1a (ADJ-04) and the Fourier-axis jump sensitivities in II.11.2 (JMP-02). The exact Bessel and Laguerre density/kernel derivatives will be addressed in Volume IV; derivatives of sequential likelihoods and numerical discretizations belong in V. No filter or parameter fit is used here.

Volume III will use these equations to organize (i) single-return moments and cumulants, (ii) stationary and conditional variance moments, (iii) nonoverlapping-return cross moments, covariances and correlations, (iv) exponential-mode identification and algebraic parameter recovery, (v) multihorizon identities and jump separation, and (vi) empirical statistics and uncertainty. Exact algebraic identities do not guarantee stable finite-sample inversion, and all inversion degeneracies should be stated explicitly there.
