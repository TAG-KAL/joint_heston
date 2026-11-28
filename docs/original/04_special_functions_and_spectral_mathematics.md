# Double Heston with independent jumps
## Volume IV — Gamma, Laguerre, Bessel and spectral mathematics

**Scope.** Companion to [Volume I](01_general_identities.md), [Volume II](02_derivatives_and_identities.md), [Volume III](03_parameters_moments_calibration.md), and [III.19: Shapes and observation design](03a_shapes_and_observation_design.md). This volume derives the special-function representations of the CIR semigroup and the exact return–variance observation operator, and connects their spectral shapes to returns-only identification. Numerical posterior filtering, grid balancing and calibration experiments are reserved for V–VI. Equation identifiers `IV.section.number` are stable.

### 0. Notation and standing assumptions

For one factor, $\kappa,\theta,\sigma>0$, $|\rho|\le1$, $s=\sigma^2/(2\kappa)$, $k=\theta/s$, $\eta=\rho\sigma$, $w=ks^2$, $\alpha=\kappa s$, $\beta=\kappa\theta$. Stationary density $\pi$ is gamma shape $k$, scale $s$. Use $z=iu$ on the Fourier axis, and $p,q$ for starting/ending state transform arguments. Return $R^{(j)}$ denotes the single-factor log return without independent deterministic drift or jumps; $R$ is total return, with marginal transform $\Phi$; $\phi_j=G_j^{-k_j}$. Independent drift and jumps have transform $\mathcal J$ (I.3). Durations are $\tau,H,T_0$, gap $g_0\ge0$ is between nonoverlapping bars, and $r=e^{-\kappa\tau}$ in the CIR sections is a decay factor, not a return. $x,y$ are physical variance endpoints; $X=x/s,Y=y/s$ are dimensionless (here not log price). We use $\ell_n$ for the signed **orthonormal** Laguerre basis, not $P_n$, to avoid collision with the end-response $P$ of I.7.4. Multi-indices $a=(a_1,a_2)$ are nonnegative integers; $|a|=a_1+a_2$. Matrix indices always end mode first, start mode second. All complex powers/logs follow continuous analytic branches from the normalized matrix flow; arbitrary independent principal powers may give incorrect phases. No Feller restriction is needed for $k>0$ with the standard nonabsorbing CIR boundary.

**Cross-volume symbol notes (local disambiguation, no global renaming).**
- $r=e^{-\kappa\tau}$ is I's $e_\tau$ (I.6.1) and II's $e$ (II.5.1). **Exception:** in IV.8.1–8.2 (and the IV.8 example) $r$ is a return value, as in V and IV.A ($r_t$).
- $\ell_n$ is the Laguerre basis. It is not III's lag count $\ell$ (III.0, §III.19.4) and not II.1.2's cumulants (written $\varkappa_n$ there).
- $\mathcal G(t,v)$ (IV.3.2) is the Laguerre generating function, unrelated to III.9.2a's CF covariance $\mathcal G(z)$ and V.6.3's moment map $\mathcal G(B)$.
- Gaps: $g_0$ here is physical time (years). IV.A uses an integer bar count $g$ with $g_0=g\delta$, $\delta=1/252$; IV.B and III.19 use years in formulas and bar counts in examples. Timescales quoted in "days" or "bars" below are $g_0/\delta$.
- $w=ks^2$, except in IV.7.3 where $w$ is the second transform argument (I.8 and IV.B write $v$ there).
- $h$ has several local roles: generating variable (IV.3.2, IV.6.1), later feature $h(R_B)$ (IV.7.1), signed densities $h_a$ (IV.8.2), the argument of $\mathfrak F_k$ (IV.9.4). The integrated-variance weight is $a_I$ (I.10.2, II.5.2), as in IV.10.3.
- $a_*$ (IV.10.1) is the Riccati root $r_-$ of I.5.3 and III.14.4, and $r_d$ is I.5.3a's $E_d$.
- $A_n,B_n$ (IV.6.3) are modal responses. IV.B's $B_j(z)$ is a differently normalized start response, and V's $A_j(u)$ is a grid transition.
- $\nu_a$ is a mode rate, and $\nu$ in IV.9.4 is a shape increment. In IV.A.7–8 $\nu$ denotes nuisance coordinates.

## 1. Gamma identities and parameter shape

**(IV.1.1) Gamma function and rising factorial.** For $\Re a>0$, $\Gamma(a)=\int_0^\infty t^{a-1}e^{-t}dt$, and $\Gamma(a+1)=a\Gamma(a)$ by integration by parts. Define $(a)_n=\Gamma(a+n)/\Gamma(a)$ and $(a)_0=1$. The binomial series $(1-t)^{-a}=\sum_{n\ge0}(a)_nt^n/n!$ holds for $|t|<1$. For $\Re h>0$,

$$\int_0^\infty y^{a-1}e^{-hy}dy=\Gamma(a)h^{-a}.$$

**(IV.1.2) Stationary gamma law and weighted moments.** $V\sim\Gamma(k,s)$, $U=V/s\sim\Gamma(k,1)$. For real $r>-k$ (or complex $\Re r>-k$),

$$E[V^r e^{qV}]=s^r\frac{\Gamma(k+r)}{\Gamma(k)}(1-sq)^{-k-r},\quad \Re q<1/s.$$

Thus raw moments $s^n(k)_n$, cumulants $k(n-1)!s^n$ (= I.2.2a; canonical there), and negative moments exist only up to order $k$. In particular $E[1/V]=1/[s(k-1)]$ for $k>1$; do not use it at $k\le1$. Independent gamma variables of common scale sum to a gamma with summed shapes (multiply transforms); unequal scales generally do not. Shape controls coefficient of variation $1/\sqrt k$, skewness $2/\sqrt k$, excess kurtosis $6/k$ and near-zero density $v^{k-1}$; scale stretches the coordinate (statistical summaries restated in III.2.1 and §III.19.7). See III.2 for total-variance moments.

**(IV.1.3) Shape and scale sensitivities.** Let $\psi_0(k)=\partial_k\log\Gamma(k)$ and $\psi_1(k)=\psi_0'(k)$. From differentiation of the normalized gamma integral,

$$E[\log V]=\log s+\psi_0(k),\quad \operatorname{Var}(\log V)=\psi_1(k),\quad \operatorname{Cov}(V,\log V)=s.$$

The stationary density scores at fixed $v>0$ (canonical with second derivatives in II.5.5) are $\partial_k\log\pi=\log(v/s)-\psi_0(k)$ and $\partial_{\log s}\log\pi=v/s-k$. Their information matrix in $(k,\log s)$ is $\begin{pmatrix}\psi_1(k)&1\\1&k\end{pmatrix}$. This is information **if stationary variance itself were observed**, not returns-only information. Second derivatives and the cell-integral identity $s\partial_s\int_l^h\pi=l\pi(l)-h\pi(h)$ are in II.5.5; grid prior derivatives in V.13.4 use these scores. Profiling $\log s$, the information for $\log k$ is the Schur complement $k^2\psi_1(k)-k\to\tfrac12+\tfrac1{6k}$ (IV.3.5 gives its modal split).

## 2. Exact CIR transition: gamma mixture, chi-square, Bessel

**(IV.2.1)** Write $r=e^{-\kappa\tau}$, $s_\tau=s(1-r)$, $\mu=xr/s_\tau$. The affine transform (I.6) is

$$E_x[e^{qV_\tau}]=(1-s_\tau q)^{-k}\exp\{\mu[(1-s_\tau q)^{-1}-1]\}.$$

Expand the exponential. If $N\sim\mathrm{Poisson}(\mu)$ then $V_\tau\mid N,x\sim\Gamma(k+N,s_\tau)$, so

$$p_\tau(y\mid x)=e^{-\mu}\sum_{n=0}^\infty\frac{\mu^n}{n!}\frac{y^{k+n-1}e^{-y/s_\tau}}{\Gamma(k+n)s_\tau^{k+n}}.$$

This is the noncentral chi-square law $s_\tau\chi'^2_{2k}(2\mu)/2$, including the central gamma limit at $x=0$. It gives the CDF by mixing regularized incomplete gamma functions $\gamma(k+n,y/s_\tau)/\Gamma(k+n)$, where $\gamma(a,b)=\int_0^b t^{a-1}e^{-t}dt$ (not the reciprocal jump intensity). The law and sampler are canonical in I.6.2 (there $e_\tau=r$); this section is canonical for the density and CDF. Conditional cumulants in closed form are in II.5.1 (with $e=r$): $k(n-1)!s_\tau^n+n!\,xr\,s_\tau^{n-1}$, the $q$-derivatives of the log of the transform above. III.3.1 restates them statistically.

**(IV.2.2) Modified Bessel function.** Define $I_\nu(t)=\sum_{n\ge0}(t/2)^{2n+\nu}/[n!\Gamma(n+\nu+1)]$ on consistent branches. For $k>0$, the regularized combination $I_{k-1}(2\sqrt h)/h^{(k-1)/2}=\sum_{n\ge0}h^n/[n!\Gamma(k+n)]$ is entire in $h$. Summing (IV.2.1) gives, for $x,y>0$,

$$\boxed{p_\tau(y\mid x)=\frac1{s_\tau}e^{-(y+xr)/s_\tau}\left(\frac{y}{xr}\right)^{(k-1)/2}I_{k-1}\left(\frac{2\sqrt{xyr}}{s_\tau}\right).}$$

At $x=0$, the density is $y^{k-1}e^{-y/s_\tau}/[\Gamma(k)s_\tau^k]$. For positive immigration $k>0$ there is no atom at zero at positive deterministic times, even if paths hit zero for $k<1$.

**(IV.2.3) Detailed balance.** Multiplying the density by $\pi(x)$ makes its prefactor and exponent symmetric in $x,y$: the power is proportional to $(xy)^{(k-1)/2}$ and the exponent to $-(x+y)/s_\tau$, since $1/s+r/s_\tau=1/s_\tau$. Therefore $\pi(x)p_\tau(y\mid x)=\pi(y)p_\tau(x\mid y)$. This is reversibility of variance alone, not generally of the joint return–variance operator. The joint operator is reversible at $\eta=0$ (IV.6.2: $F^\ell_{ab}=F^\ell_{ba}$; used in IV.B.7.2).

**Connection (→ V.9.3):** multiplying the Poisson–gamma series of IV.2.1 by $\pi(x)$ and using $1/s+r/s_\tau=1/s_\tau$ gives a separable, manifestly symmetric form
$$\pi(x)p_\tau(y\mid x)=\sum_{n\ge0}\frac{(k)_n}{n!}r^n(1-r)^k\,g_{k+n,s_\tau}(x)\,g_{k+n,s_\tau}(y),$$
with $g_{a,c}$ the gamma$(a,$ scale $c)$ density. The weights are negative-binomial. Cell-averaged transitions are therefore $T^{\rm cell}_{ij}=\omega_i^{-1}\sum_n\mathrm{NB}(n;k,r)\Gamma_{k+n,s_\tau}(C_i)\Gamma_{k+n,s_\tau}(C_j)$, with regularized incomplete-gamma cell probabilities. This form is detailed-balanced and PSD by construction and needs no 2-D quadrature. Roughly $k\,r/(1-r)\approx k/(\kappa\tau)$ terms plus several standard deviations are needed: thousands for the slow factor at daily $\tau$.

## 3. Generalized Laguerre polynomials and normalized basis

**(IV.3.1) Rodrigues and polynomial expansion.** For $a>-1$,

$$L_n^{(a)}(X)=\frac{X^{-a}e^X}{n!}\frac{d^n}{dX^n}(e^{-X}X^{n+a})=\sum_{h=0}^n\frac{(-1)^h}{h!}\binom{n+a}{n-h}X^h,$$

with the binomial defined via gamma functions. The leading coefficient is $(-1)^n/n!$. Integration by parts gives orthogonality under $X^ae^{-X}$, norm $\Gamma(n+a+1)/n!$, and zero integrals against all polynomials of degree $<n$. Boundary terms vanish in the integration-by-parts argument for $a>-1$. Choose $a=k-1$ and define

$$\boxed{\ell_n(v)=(-1)^n\sqrt{\frac{n!}{(k)_n}}L_n^{(k-1)}(v/s).}$$

Then $E_\pi[\ell_n\ell_m]=\delta_{nm}$. In particular

$$\ell_0=1,\quad \ell_1=\frac{v-\theta}{s\sqrt k},\quad \ell_2=\frac{(v-\theta)^2-2s(v-\theta)-ks^2}{s^2\sqrt{2k(k+1)}}.$$

The basis is complete in $L^2(\pi)$: if a square-integrable function is orthogonal to every polynomial, the Laplace transform of the signed measure $f\pi$ is analytic near zero by Cauchy–Schwarz and has all derivatives zero there; uniqueness of the Laplace/Fourier transform then implies $f=0$. Tensor products give completeness for independent factors.

**(IV.3.2) Generating function.** Sum the polynomial coefficients to obtain $\sum_{n\ge0}L_n^{(k-1)}(X)t^n=(1-t)^{-k}\exp[-Xt/(1-t)]$. Our signed convention gives

$$\boxed{\mathcal G(t,v)=(1+t)^{-k}e^{(v/s)t/(1+t)}=\sum_{n\ge0}\sqrt{\frac{(k)_n}{n!}}\ell_n(v)t^n.}$$

Use this as a local generating series around zero; do not assume convergence of arbitrary products at boundary arguments. Integration yields $E[\mathcal G(t,V)]=1$ and $E[\mathcal G(t,V)\mathcal G(h,V)]=(1-th)^{-k}$, a second proof of normalization.

**(IV.3.3) Multiplication and derivative rules.** From the three-term Laguerre recurrence,

$$v\ell_n=s\left[\sqrt{(n+1)(k+n)}\ell_{n+1}+(2n+k)\ell_n+\sqrt{n(k+n-1)}\ell_{n-1}\right]$$

(the last term is zero at $n=0$). Thus multiplication by variance is a symmetric tridiagonal Jacobi operator (canonical; restated in V.12.3 as $V_v=sJ_k$). The derivative $dL_n^{(a)}/dX=-L_{n-1}^{(a+1)}$ gives, for $n\ge1$,

$$\frac{d\ell_n(v;k,s)}{dv}=\frac1s\sqrt{\frac n k}\,\ell_{n-1}(v;k+1,s).$$

Repeated differentiation gives $s^{-h}\sqrt{n!/(n-h)!\,(k)_h^{-1}}\,\ell_{n-h}(v;k+h,s)$ for $h\le n$, zero otherwise. At fixed physical $v$, $\partial_{\log s}\ell_n=-v\partial_v\ell_n$. Shape derivatives follow from $\partial_a L_n^{(a)}=\sum_{j=0}^{n-1}L_j^{(a)}/(n-j)$ (differentiate the generating function) and $\partial_k\log (k)_n=\psi_0(k+n)-\psi_0(k)$. These include the normalization derivative; a parameter-dependent basis must not be differentiated as fixed.

**(IV.3.4) Triple products.** Let $G_{abc}^{\ell}=E_\pi[\ell_a\ell_b\ell_c]$. Integrating three generating functions gives

$$E[\mathcal G(t,V)\mathcal G(h,V)\mathcal G(j,V)]=(1-th-tj-hj-2thj)^{-k}.$$

Therefore

$$G_{abc}^{\ell}=\sqrt{\frac{a!b!c!}{(k)_a(k)_b(k)_c}}[t^ah^bj^c](1-th-tj-hj-2thj)^{-k}.$$

For an explicit finite sum use nonnegative integers $i_{12},i_{13},i_{23},i_{123}$ satisfying $i_{12}+i_{13}+i_{123}=a$, $i_{12}+i_{23}+i_{123}=b$, $i_{13}+i_{23}+i_{123}=c$. Each coefficient contribution is $(k)_N2^{i_{123}}/(i_{12}!i_{13}!i_{23}!i_{123}!)$ with $N$ their sum. Symmetry is manifest, $G_{ab0}^{\ell}=\delta_{ab}$, and $G_{abc}^{\ell}=0$ if one index exceeds the sum of the others. This yields exact finite polynomial multiplication $\ell_a\ell_b=\sum_cG_{abc}^{\ell}\ell_c$. More generally $E\prod_{j=1}^d\mathcal G(t_j,V)=[\prod_j(1+t_j)(1-\sum_j t_j/(1+t_j))]^{-k}$. These are algebraic identities independent of a posterior approximation. V.5.1 and V.6.1 use them as $(G_a)_{ij}=G^\ell_{aij}$, and V.12.3 as $V_{\ell_c}=G_c$. **Connection (→ V.5.4):** $G^\ell_{abc}$ depends on $k$ only, not on $s$ or $\kappa$. Parameter derivatives therefore reduce to $dG_a=\sum_j\partial_{k_j}G_a\,dk_j$.

**(IV.3.5) Laguerre expansion of the gamma scores and the mean-preserving direction.** Under the tilt that the generating function induces, $E[\log X\,(1-t)^{-k}e^{-Xt/(1-t)}]=\psi_0(k)+\log(1-t)$ for $X\sim\Gamma(k,1)$. Hence $E[\log X\,L_n^{(k-1)}(X)]=-1/n$ for $n\ge1$. With the scores of IV.1.3 (also II.5.5) this gives, in $L^2(\pi)$,

$$s\partial_s\log\pi=\sqrt k\,\ell_1,\qquad \partial_k\log\pi=\sum_{n\ge1}\frac{(-1)^{n+1}}{n}\sqrt{\frac{n!}{(k)_n}}\,\ell_n,$$

$$\boxed{k\partial_k\log\pi-s\partial_s\log\pi=k\sum_{n\ge2}\frac{(-1)^{n+1}}{n}\sqrt{\frac{n!}{(k)_n}}\,\ell_n.}$$

The last direction keeps $\theta=ks$ fixed to first order. It has no component on the first mode: the stationary mean and every linear-in-$v$ statistic are blind to it, and only the second and higher modes see it. The squared coefficients of $\partial_k\log\pi$ sum to $\psi_1(k)$ ($\sum_{n\ge1}n!/(n^2(k)_n)=\psi_1(k)$), which reproduces the $(k,k)$ entry of the information matrix in IV.1.3. The squared coefficients of the boxed direction sum to $k^2\psi_1(k)-k$. This is exactly the Schur complement for $\log k$ after profiling $\log s$ in IV.1.3, and it tends to $\tfrac12+\tfrac1{6k}$. The $\ell_2$ term alone is $k/(2(k+1))$. At $k=1,2,5,20,100$ the total is $.645,.580,.533,.508,.502$, and the $\ell_2$ share is $.25,.33,.42,.48,.50$. So even with $V$ observed, the per-observation information for $\log k$ at fixed $\theta$ is about $1/2$, and at large $k$ almost all of it is in the second mode. This is the structural reason for the "second harmonics only" signature of $k_j$ (III.13.1, III.18.5, §III.19.7) and for the weak shape standard errors in IV.A.11. This is a statement about the stationary law alone; it does not make the direction unidentifiable from returns, which also see dynamics and leverage. For example, IV.B.5 recovers $s$, hence $k=w/s^2$, from first-mode start responses at nonzero frequency. It differs from the persistence-only direction of II.9.3b and from II.9.3b's $w$-preserving direction $d\log k=-2\,d\log s$, whose $\ell_1$ coefficient is $-\sqrt k\ne0$.

**Connection (→ V.13.1–13.2):** in a fixed reference Laguerre basis, the stationary-prior term of the adjoint score needs the coefficients of $\partial_\xi\log\pi$. They are the ones above: $s\partial_s\log\pi=\sqrt k\,\ell_1$ exactly, and $\partial_k\log\pi$ is truncated with energy error $\psi_1(k)-\sum_{n\le N}n!/(n^2(k)_n)$.

## 4. CIR spectral theory

**(IV.4.1) Generator eigenfunctions.** The variance generator is $\mathcal L_0=\alpha v\partial_v^2+\kappa(\theta-v)\partial_v$. With $X=v/s$ it becomes $\kappa[X\partial_X^2+(k-X)\partial_X]$. The Laguerre differential equation $X L_n''+(k-X)L_n'+nL_n=0$ (from Rodrigues or coefficient substitution) implies

$$\boxed{\mathcal L_0\ell_n=-n\kappa\ell_n,\quad E_x[\ell_n(V_\tau)]=e^{-n\kappa\tau}\ell_n(x).}$$

The conditional identity follows from Itô's formula and finite polynomial moments, or directly from the conditional transform and generating function. The generator has divergence form $\mathcal L_0 f=\pi^{-1}(\alpha v\pi f')'$; on the stationary reversible domain integration by parts gives $\langle f,\mathcal L_0 g\rangle_\pi=-\int\alpha v f'g'\pi$ (real functions; conjugate first argument for complex). The semigroup is self-adjoint and positive semidefinite, with spectral gap $\kappa$. (The eigen-relation is the one tested by V.9.6's modal checks $\epsilon_n$.)

**(IV.4.2) Spectral expansion and Hille–Hardy identity.** For $f\in L^2(\pi)$, $P_\tau f=\sum_n e^{-n\kappa\tau}\langle\ell_n,f\rangle\ell_n$ in $L^2(\pi)$. Thus

$$\frac{p_\tau(y\mid x)}{\pi(y)}=\sum_{n\ge0}r^n\ell_n(x)\ell_n(y),\qquad 0<r=e^{-\kappa\tau}<1.$$

The equality is in $L^2(\pi\otimes\pi)$, since $\sum_n r^{2n}<\infty$; the Bessel formula gives a continuous representative for positive endpoints. In dimensionless coordinates this is the bilinear Laguerre (Hille–Hardy) identity

$$\sum_{n\ge0}\frac{n!}{(k)_n}r^n L_n^{(k-1)}(X)L_n^{(k-1)}(Y)=\frac{\Gamma(k)}{1-r}e^{-r(X+Y)/(1-r)}(XYr)^{-(k-1)/2}I_{k-1}\left(\frac{2\sqrt{XYr}}{1-r}\right).$$

The spectral and Bessel forms are the same operator. As $\tau\downarrow0$ the kernel tends to a delta distribution; fixed-order pointwise spectral truncation is not uniform in that limit. The stationary-weighted Hilbert–Schmidt squared norm is $1/(1-r^2)$; truncating after degree $N$ gives squared error $r^{2N+2}/(1-r^2)$. These are kernel-norm statements, not direct likelihood error bounds.

**(IV.4.3) General stationary state covariance.** If $f,g$ have coefficients $f_n=E_\pi[f\ell_n],g_n=E_\pi[g\ell_n]$,

$$\operatorname{Cov}(f(V_0),g(V_\tau))=\sum_{n\ge1}f_ng_ne^{-n\kappa\tau}.$$

For complex Hermitian covariance conjugate the second coefficient instead. Autocovariance of a real state feature has nonnegative spectral weights; cross-covariance need not. For a polynomial of degree $d$, coefficients vanish above $d$. For $v$ only $n=1$ contributes. For $v^2$, $f_1=2s^2(k+1)\sqrt k$, $f_2=s^2\sqrt{2k(k+1)}$, so its stationary covariance is $f_1^2r+f_2^2r^2$ (with $f_0=s^2k(k+1)$, these coefficients are reused in V.3.2 for $E[V_j^2\mid\mathcal F]$). Do not confuse this with squared-return covariance (III.8). The $f=g=v$ case, $f_1^2=ks^2=w$, is the elementary $we^{-\kappa|\tau|}$ of I.2.3, II.5.2a and III.2.3. Integrated over two disjoint bars it gives $C_V=\sum_jw_j\mathcal A_{j,H}\mathcal A_{j,T}e^{-\kappa_jg}$ (III's duration function $\mathcal A_{j,H}=(1-e^{-\kappa_jH})/\kappa_j$, so $s_H=\alpha\mathcal A_H$) of §III.19.2/§III.19.7 and IV.B.2. Those amplitudes are positive because autocovariance weights of a state feature are squares.

## 5. Double-Heston tensor spectrum

**(IV.5.1)** With stationary measure $\pi=\pi_1\pi_2$, use $\ell_a(v)=\ell_{a_1}^{(1)}(v_1)\ell_{a_2}^{(2)}(v_2)$. Independence gives

$$E_\pi[\ell_a\ell_b]=\delta_{ab},\quad \nu_a=a_1\kappa_1+a_2\kappa_2,\quad P_g\ell_a=e^{-\nu_a g}\ell_a.$$

The stationary generator is a sum of factor generators; the transition is their tensor product. Triple products factor $G_{abc}^{\ell}=G_{a_1b_1c_1}^{(1)}G_{a_2b_2c_2}^{(2)}$. Multiplication by $v_j$ acts tridiagonally in its own index and leaves the other index unchanged. The total-degree index set $|a|\le N$ has $(N+1)(N+2)/2$ elements; it is not the same as retaining the slowest spectral rates. At rates $(3,35)$, for example, the modes $(n,0)$ with $n\le11$ are all slower than $(0,1)$. **Connection (→ V.4.1, unverified accuracy gain):** V.4.1 truncates by total degree. The alternatives are a rate-weighted set $\{a:\nu_a\le\nu_*\}$, which matches V.3.2's gap contraction and V.7.2's $e^{-\nu_*g}$ tail, and a tensor rectangle. A tensor rectangle keeps the Kronecker structure of IV.6.3, so the coefficient update is $\Phi(iu)F^{(1)}(iu)\,C\,F^{(2)}(iu)^\top$ at $O(N_uN^3)$ instead of $O(N_uN^4)$; this is the spectral analogue of V.8.2's grid separability.

**(IV.5.2) Rate ordering and collisions.** Fundamental modes are $(1,0),(0,1)$; the second harmonics $(2,0),(0,2)$ and cross mode $(1,1)$ have rates $2\kappa_1,2\kappa_2,\kappa_1+\kappa_2$. If $2\kappa_1<\kappa_2$, the slow second harmonic precedes the fast fundamental. With rational rate ratios, distinct multi-indices can share a decay rate; only their aggregate residue is observed from lag decay alone. For a real state feature, each contribution to autocovariance is its squared coefficient. For return features the two endpoint projections differ; positivity of the residue is not guaranteed. Lag selection must follow mode amplitudes and the desired rates, not merely polynomial degree.

## 6. One-bar Fourier-weighted Laguerre coefficients

**(IV.6.1) Two-endpoint generating identity.** Let $\mathsf M=e^{\tau\mathsf A}=\begin{pmatrix}A&B\\L&F\end{pmatrix}$, $\mathsf A=\begin{pmatrix}b&c\\-\alpha&0\end{pmatrix}$ with $b=\eta z-\kappa$, $c=(z^2-z)/2$. Recall $G=F-sB$, $T=(L-sA)/G$, $P=1+T/s$, $Q=sB/G$, $Z=(A+sB)/G$, $Z-PQ=e^{b\tau}/G^2$ (I.7.4; $\Delta_M=e^{b\tau}$ by I.5.4). The stationary endpoint transform is (I.7.3)

$$E_\pi[e^{zR^{(j)}+pV_0+qV_\tau}]=[(1-sp)(Lq+F)-s(Aq+B)]^{-k}.$$

Insert $p=t/[s(1+t)]$, $q=h/[s(1+h)]$ and multiply by $(1+t)^{-k}(1+h)^{-k}$. The affine denominator becomes $G(1-Qt+Ph-Zth)$. Hence

$$\boxed{\frac{E_\pi[e^{zR^{(j)}}\mathcal G(t,V_0)\mathcal G(h,V_\tau)]}{\phi(z)}=(1-Qt+Ph-Zth)^{-k}.}$$

The same transform expanded in raw monomials is II.5.3–5.4's $\phi[1-Sp+Tq-Upq]^{-k}$. For example, the centred $(1,1)$ raw coefficient divided by $s^2k$ is $F^\ell_{11}$ below, and $U-ST=s^2(Z-PQ)$. At $z=0$ the right side is $(1-rth)^{-k}$, the joint stationary endpoint transform of III.3.3.

**(IV.6.2) Exact finite coefficient formula.** Define normalized coefficients $F_{ab}^{\ell}(z)=E_\pi[e^{zR^{(j)}}\ell_a(V_\tau)\ell_b(V_0)]/\phi(z)$. Extract $h^at^b$ from (IV.6.1):

$$\boxed{F_{ab}^{\ell}=\sqrt{\frac{a!b!}{(k)_a(k)_b}}\sum_{l=0}^{\min(a,b)}\frac{(k)_{a+b-l}(-P)^{a-l}Q^{b-l}Z^l}{(a-l)!(b-l)!l!}.}$$

(The summation index is $l$, as in V.3.1, not the factor label $j$.) Only three functions $P,Q,Z$ are needed in addition to the marginal transform. Unnormalized coefficient $K_{ab}^{\ell}=\phi F_{ab}^{\ell}$. Examples:

$$F_{00}^{\ell}=1,\quad F_{10}^{\ell}=-\sqrt k P,\quad F_{01}^{\ell}=\sqrt k Q,\quad F_{11}^{\ell}=Z-(k+1)PQ,$$
$$F_{20}^{\ell}=\sqrt{k(k+1)/2}\,P^2,\quad F_{02}^{\ell}=\sqrt{k(k+1)/2}\,Q^2.$$

At $z=0$: $P=Q=0$, $Z=r$, so $F_{ab}^{\ell}=\delta_{ab}r^a$. This verifies both normalization and the exact semigroup spectrum. The finite expression uses ordinary coefficients, not derivatives without factorials. For $z=iu$ conjugation corresponds to replacing $u$ by $-u$; in general $F_{ab}^{\ell}\ne F_{ba}^{\ell}$. At $\eta=0$, $P=-Q$ (IV.6.4) turns $(-P)^{a-l}Q^{b-l}$ into $Q^{a+b-2l}$, so $F^\ell_{ab}=F^\ell_{ba}$ for all $a,b$. The return-weighted two-endpoint operator is then self-adjoint in $L^2(\pi)$, which extends IV.2.3. With tensor products and $\Phi$-only jumps, this is the spectral proof of the zero-leverage time reversal used in IV.B.7.2. Parameter derivatives $\partial_\xi F^\ell_{ab}$ need $P_\xi,Q_\xi,Z_\xi$ (II.7.5), the $k$-dependence of the normalization and of $(k)_{a+b-l}$ (IV.3.3: $\partial_k\log(k)_n=\psi_0(k+n)-\psi_0(k)$), and the coordinate rows of II.9.2.

**(IV.6.3) Starting and ending modes.** The formulas with one index zero are

$$B_n(z)=\frac{E[e^{zR^{(j)}}\ell_n(V_0)]}{\phi(z)}=\sqrt{(k)_n/n!}\,Q^n,$$
$$A_n(z)=\frac{E[e^{zR^{(j)}}\ell_n(V_\tau)]}{\phi(z)}=\sqrt{(k)_n/n!}\,(-P)^n.$$

Here $A_n,B_n$ are modal responses, not matrix entries $A,B$. The $n=1$ case is II.5.3/III.6.1 (canonical for all $n$ here): $s\sqrt k\,B_1=\theta Q$ and $s\sqrt k\,A_1=-\theta P$, i.e. $E_\pi[e^{zR}(V_0-\theta)]=\theta\phi Q$ and $E_\pi[e^{zR}(V_\tau-\theta)]=-\theta\phi P$. So $-\sqrt kP$ and $\sqrt kQ$ are the first end- and start-mode responses, which makes I.7.4's informal reading of $P,Q$ precise. $k$ enters only through $\sqrt{(k)_n/n!}$. Leading orders are $q_1=-s\mathcal A_\tau/2$ and $p_1=\chi q_1$ (II.7.2), with $\operatorname{Cov}(R,V_0)=-\mathcal A_\tau w/2$. IV.A.2.2's block responses $A_{nm},B_{nm}$ reduce to these for a single bar. For double Heston,

$$B_a(z)=\prod_j\sqrt{(k_j)_{a_j}/a_j!}\,Q_j^{a_j},\qquad A_a(z)=\prod_j\sqrt{(k_j)_{a_j}/a_j!}\,(-P_j)^{a_j}.$$

The full double-factor unnormalized coefficient is

$$K_{ab}^{\ell,\mathrm{tot}}(z)=\Phi_\tau(z)F_{a_1b_1}^{\ell,(1)}(z)F_{a_2b_2}^{\ell,(2)}(z).$$

Independent drift and jumps enter only through $\Phi$; they cancel in normalized coefficients, but change the noise level of empirically estimated features. (Canonical here; restated as V's $\widehat M_{ab}(u)=K^{\ell,\mathrm{tot}}_{ab}(iu)$ in V.3.1, with $B_a(z;H)$ in V.3.3, and checked at $z=0$ in V.3.2.)

**(IV.6.4) Asymmetry and frequency zeros.** The directional identity (I.7.4) gives $A_n/B_n=[-(\chi+z)/(1-z)]^n$ wherever defined. At zero leverage $\eta=0$, $\chi=-1$ and $P=-Q$; the start and end responses coincide. At $\eta=s/2$, $\chi=0$ and $P(z)=zQ(z)/(1-z)$, hence $P=O(z^2)$ and the first end mode is invisible to linear returns but not necessarily to squared returns or finite-frequency features. At $z=0$, $Q=O(z)$; for generic $\chi\ne0$, $P=O(z)$. These leading orders show why low-frequency measurements may suppress higher modes but also weaken identifying signals. The base identity $(1-z)P=(\chi+z)Q$ is canonical in I.7.4 and restated in III.9.3 and §III.19.6. Its lag-domain consequence is the time asymmetry of I.8.3, which holds mode by mode:
$$\mathcal R(z,w)-\mathcal R(w,z)=\sum_{a\ne0}[A_a(z)B_a(w)-A_a(w)B_a(z)]e^{-\nu_ag_0}.$$
For one factor and mode $n$ the bracket is $((k)_n/n!)[(-P(z)Q(w))^n-(-P(w)Q(z))^n]$, and eq. III.19.e7 is the $n=1$ factor. Since $P/Q+1=(\chi+1)/(1-z)$, the relative directional signal scales like $|\chi+1|/\sqrt{1+u^2}$ and falls like $1/|u|$. This is why the leverage (sine) component peaks at low standardized frequency. **Connection (→ III.9.3a, III.13.4):** the end/start residue ratio of the second harmonic is the square of the fundamental ratio. Any $\chi$ fit that uses both modes should impose this power structure (the identity is exact; its practical value is unverified). The $\chi=0$ case explains III.13.3 and the $\eta=s/2$ row of III.18.1 ($p_1=0$, $p_2=q_1$).

## 7. Exact covariance expansions for arbitrary return features

**(IV.7.1) Endpoint projections and directional coefficients.** For a bar of duration $H$ and a square-integrable real return feature $f(R)$, define

$$a_a(f;H)=E[f(R_H)\ell_a(V_H)],\qquad b_a(f;H)=E[f(R_H)\ell_a(V_0)].$$

For $a\ne0$ centering $f$ does not alter the coefficients. By conditioning, these are the expansion coefficients of $E[f(R_H)\mid V_H]$ and $E[f(R_H)\mid V_0]$ in the stationary basis. The conditional distributions of the endpoints are different in the presence of leverage. Orthogonal projection implies $\sum_{a\ne0}|a_a(f)|^2\le\operatorname{Var}(f)$ and likewise for $b$.

**Connection (→ I.8.4, III.10.3, IV.A.4.2):** apply this Bessel inequality to $f=e^{iuR^{(j)}}$ with IV.6.3, including $a=0$. This gives $|\phi(iu)|^2(1-|P(iu)|^2)^{-k}\le1$. Since $\phi=G^{-k}$, it is equivalent to $|P(iu)|^2+|G(iu)|^{-2}\le1$, and likewise for $Q$. Hence $|P(iu)|,|Q(iu)|<1$ strictly, and $|P_j(iu)Q_j(iv)e^{-\kappa_jg_0}|<1$ for every $g_0\ge0$. On the Fourier axis, the log and ratio gap expansions of I.8.4 and III.10.3 therefore converge for all gaps, including $g_0=0$, with no large-gap restriction. The bound is also a free acceptance test. It approaches 1 only as $u\to\infty$, consistent with III.14.4.

For earlier and later features $f(R_A),h(R_B)$, nonoverlapping bars of durations $H,T_0$ and gap $g_0$, the Markov property and conditional independence of future innovations give

$$\boxed{\operatorname{Cov}(f(R_A),h(R_B))=\sum_{a\ne0}a_a(f;H)b_a(h;T_0)e^{-\nu_a g_0}.}$$

Proof: condition the later feature on its starting state, propagate its expansion through the gap with (IV.5.1), then multiply by the earlier feature and average. The constant term cancels. By Cauchy–Schwarz the series is absolutely convergent even at zero gap for square-integrable features; complex nonconjugated covariance uses the same bilinear formula and Hermitian covariance conjugates the second feature's coefficients. If $g_0>0$, dropping modes with $\nu_a>\nu_*$ gives an absolute error at most $e^{-\nu_*g_0}\sqrt{\operatorname{Var}(f)\operatorname{Var}(h)}$; a sharper bound uses the discarded coefficient energies (summed over gaps in IV.A.4.3). This is a population bound on a covariance, not a finite-sample confidence interval. V.7.2's tail factor $e^{-\nu_*g}$ is the same bound. For cumulant statistics of order $(a,b_0)$ (mixed log-CF derivatives), the modal sum truncates **exactly** at $n\le\min(a,b_0)$ per factor (II.8.3), so no tail bound is needed. IV.7.2 is the raw-moment analogue.

**Consequences (CONFIRMED in the pair reviews).**
- *Lag sums (→ III.16.4).* Every $\nu_a\ge\kappa_1$ and $\sum_a|a_ab_a|\le\sqrt{\operatorname{Var}f\operatorname{Var}h}$. So, with $m$ the gap in bars, $\sum_{m\ge0}\sum_{a\ne0}|a_ab_a|e^{-\nu_am\delta}\le\sqrt{\operatorname{Var}f\operatorname{Var}h}/(1-e^{-\kappa_1\delta})$, and the interchange of sums in III.16.4 holds for all square-integrable features. Truncating the lag sum at $L$ bars costs at most a further factor $e^{-\kappa_1L\delta}$.
- *Gap rule for many modes (→ §III.19.4).* Let $A_1$ be the slow residue and take $\nu_*=\min(\kappa_2,2\kappa_1)$. To keep all faster modes below a fraction $\varepsilon$ of $|A_1|e^{-\kappa_1g_0}$, choose $g_0\ge\log\big(\sqrt{\operatorname{Var}f\operatorname{Var}h}/(\varepsilon|A_1|)\big)/(\nu_*-\kappa_1)$. This generalizes §III.19.4's two-mode inequality to features with infinitely many harmonics. The alternative to a long gap is feature-space nulling (IV.8.4), at the cost shown in the IV.8 example.
- *Three blocks (→ IV.B.9.1).* For a bounded middle feature $f_2$, $|K_{iu}|\le p_\tau$ (IV.9.3) and the $L^2(\pi)$ contraction of IV.4.1 bound the middle operator norm by $\|f_2\|_\infty$. The double modal series converges absolutely. Dropping modes with $\nu>\nu_*$ costs at most $2e^{-\nu_*\min(g_1,g_2)}\|f_2\|_\infty\sqrt{\operatorname{Var}f_1\operatorname{Var}f_3}$.
- *Directional amplitudes (→ II.8.2, II.8.4, III.7.2).* With $f=e^{zR_A}$ and $h=R_B$, only fundamentals survive, and dividing by $\Phi$ gives II.8.2's $\mathscr L_w(z,0)=-\sum_jk_jq_{j,1}x_jP_j(z)$. With $f=R_A$, the $M_{11}$ amplitude of II.8.4/III.7.2 is the rank-one residue $a_j^{\rm II/III}=a_{e_j}(R;H)\,b_{e_j}(R;T_0)=-k_jp_{j,1}q_{j,1}$.
- *Conditional counterpart (→ V.3.3, V.7.1).* V.3.3's prediction $\Phi_H\sum_aB_a(z;H)e^{-\nu_ag}c_{t,a}$, averaged against $f(R_A)$ with $c$ from one bar (IV.8.1), reproduces this boxed expansion.

**(IV.7.2) Polynomial and bounded features.** For $f(R)=R^d$, obtain $a_a(f)=d![z^d](\Phi A_a)$ and $b_a(f)=d![z^d](\Phi B_a)$; by IV.6.4, both vanish if $|a|>d$. Centered polynomials have the same highest-degree cutoff. Hence a covariance of two polynomial features of degrees $d_1,d_2$ contains only modes $1\le|a|\le\min(d_1,d_2)$. The required Taylor coefficients come from Volume II: $q_n$ from II.7.6, $p_n$ from II.7.3, $[z^n]\log\phi$ from the boxed formula of II.7.6, and jump/drift terms from II.11.1, with leading orders in II.7.2. No numerical differentiation is needed. In particular linear-vs-arbitrary features have exactly the two possible fundamental modes (some amplitudes may be zero); this is the general form of III.9.2's "exactly two decay modes". Squared-vs-squared covariances $\operatorname{Cov}(R_A^2,R_B^2)$ have at most five distinct rates, $\kappa_1,\kappa_2,2\kappa_1,2\kappa_2,\kappa_1+\kappa_2$ (consistent with III.8.2 and the table of §III.19.5). **Both statements hold:** the fourth joint cumulant $M_{22}$ (II.8.4), a mixed log-CF derivative, has only the **four** rates $\kappa_j,2\kappa_j$. The difference $\operatorname{Cov}(R_A^2,R_B^2)-M_{22}=2M_{11}^2$ (II.8.5, centred returns) is what carries $\kappa_1+\kappa_2$.

**Connection (→ III.12.3, IV.A.4.1, V.14.1):**
- *Hankel pencil.* If either side of a lag-covariance matrix uses polynomial features of degree $\le d$, the matrix has exactly the modes $1\le|a|\le d$, at most $d(d+3)/2$ rates. III.12.3's block-Hankel pencil is then exactly finite-rank: rank 2 for linear features and at most 5 for quadratic ones. Choose the rank from the dictionary degree rather than by testing numerical rank.
- *Polynomial patterns.* For polynomial patterns, IV.A.4.1's spectral tail is a finite sum and therefore exact.
- *Filter equations.* For $f=R^d$, V.14.1's conditional moments use only filter coefficients $c_{t-1,a}$ with $|a|\le d$. They carry no modal truncation error.

Absolute returns and bin indicators generally have no finite degree cutoff, even though their coefficient energies are summable. For $|R|$ the loadings are one-dimensional integrals: since $|r|=\frac2\pi\int_0^\infty(1-\cos ur)u^{-2}du$ and $E\ell_a=0$ for $a\ne0$,
$$a_a(|\cdot|;H)=-\frac2\pi\int_0^\infty\frac{\Re[\Phi_H(iu)A_a(iu)]}{u^2}du,\qquad b_a(|\cdot|;T_0)=-\frac2\pi\int_0^\infty\frac{\Re[\Phi_{T_0}(iu)B_a(iu)]}{u^2}du.$$
The integrand is integrable at $u\to0$ because the real part is $O(u^2)$. This replaces III.8.3's two-dimensional quadrature at every lag by a few one-dimensional integrals computed once. Jumps can change the unnormalized coefficients of nonlinear features. Centered independent jumps do not alter cross-covariances of a single linear feature with another feature through the linear side, but can affect the nonlinear side. The normalized CF ratio cancels jumps exactly (I.8), not every nonlinear covariance.

**(IV.7.3) Recover the collapsed dependence transform.** For $f=e^{zR_A}$ and $h=e^{wR_B}$ on the Fourier axes, IV.6.3 and IV.7.1 give

$$\mathcal R(z,w)-1=\sum_{a\ne0}A_a(z)B_a(w)e^{-\nu_a g_0}.$$

(Here $w$ is the second transform argument, written $v$ in I.8 and IV.B, not $ks^2$.) Summing the binomial series yields $\prod_j[1+P_{j,H}(z)Q_{j,T_0}(w)e^{-\kappa_jg_0}]^{-k_j}$, the formula of I.8.2 (canonical for the closed form; this is its spectral derivation). The series converges for all $g_0\ge0$ on the Fourier axis (IV.7.1). This identifies every normalized CF residue as a product of two endpoint responses. In particular the $(n,m)$ term of I.8.4's ratio series is exactly the residue $A_a(z)B_a(w)$ of tensor mode $a=(n,m)$, with rate $n\kappa_1+m\kappa_2$. Its logarithm instead separates the factors and removes cross-factor harmonics (proof via $-\log(1+U)$: II.8.3, II.8.5; log-mode relation $k=A_1^2/(2A_2)$: I.8.4). For one factor, $C_n=(k)_n(-PQ)^n/n!$, so $C_2=(k+1)C_1^2/(2k)$ and $k=C_1^2/(2C_2-C_1^2)$ when $C_1\ne0$. For two factors, $C_{nm}=C_{n0}C_{0m}$, in particular $C_{11}=C_{10}C_{01}$. These amplitude ratios identify stationary gamma shape at the population level but require isolated residues; if rates collide, the observed residue is their sum. The formulas are pointwise normalized-transform relations, not general ratios of arbitrary feature covariances. (This derivation is canonical; the inversion and the log-vs-ratio warning are restated in III.10.3, and the ratio is quoted in §III.19.7.)

**Connection (→ II.8.4, II.8.3a, IV.B.4.2): the log-space shape formula.** The $x_j^2$ coefficient of $\log\mathcal R$ is $C_2-C_1^2/2=C_1^2/(2k)$, which gives the formula above. In log coordinates the same identity reads $k_j=2([x_j]M_{11})^2/[x_j^2]M_{22}$ (II.8.4). At any frequency it reads $k_j=([x_j]\partial_w\mathscr L(z,0))^2/[x_j^2]\partial_w^2\mathscr L(z,0)$ (II.8.3a), independent of $z$, $s_j$, $\eta_j$ and bar length. IV.B.4.2 is its finite-frequency estimating-equation version. The cross mode $\kappa_1+\kappa_2$ is absent from the log, so only collisions such as $2\kappa_1=\kappa_2$ remain (IV.5.2). The ratio form instead also suffers cross-mode collisions. IV.A.4.2's right tail is this expansion summed over gaps: the series in $(n,m)$ converges like $|P_jQ_j|^n$, whereas direct gap summation converges like $e^{-\kappa_1g_0}$.

**(IV.7.4) Observable matrix structure.** Choose real centered features $\mathbf f$ for the earlier bar and $\mathbf h$ for the later bar. Define column vectors $a_a=E[\mathbf f\ell_a(V_{\rm end})]$, $b_a=E[\mathbf h\ell_a(V_{\rm start})]$. The matrix with later features indexing rows and earlier features columns is

$$C(g_0)=E[\mathbf h(R_B)\mathbf f(R_A)^\top]=\sum_{a\ne0}b_a a_a^\top e^{-\nu_a g_0}.$$

Each isolated nondegenerate modal residue is rank one; distinct left and right loadings must be retained. At repeated rates the residue can have higher rank. For complex features use $a_a^H$ in the Hermitian covariance with earlier features conjugated, or transpose in bilinear covariance. Lagged matrices need not be symmetric even for identical feature families. (Orientation: IV.A.3.1 and IV.B.6.3 put earlier features on the rows, i.e. they use the transpose $\sum a_ab_a^\top$.) For a finite exact mode set, the block-Hankel pencil of III.12.3 (canonical for the algorithm; exactly finite-rank for polynomial dictionaries by IV.7.2) recovers rates when the stacked left/right loading matrices have full column rank. For a truncated infinite spectrum it is an approximation. Mode observability and numerical rank are governed by both loadings and feature covariance, not only by decay rate. In particular the two slowest visible rates need not be the two fundamental rates (e.g. $2\kappa_1<\kappa_2$, IV.5.2). Check this before applying the Prony spacing $d_g^*$ (eq. III.19.e6) or III.12.3's rank-2 truncation.

## 8. Designing observable features and lags from spectral shapes

**(IV.8.1) The ideal one-return feature (population).** (In IV.8.1–8.2, $r$ is a return value, not the decay factor of IV.0.) For a target end mode $\ell_a(V_\tau)$, let $m_a^{\rm end}(r)=E[\ell_a(V_\tau)\mid R=r]$. Similarly $m_a^{\rm start}(r)=E[\ell_a(V_0)\mid R=r]$. These functions solve the one-observation least-squares problem $\min_f E[(\ell_a-f(R))^2]$ by the orthogonal projection property of conditional expectation. For $a\ne0$ they are centered. For unit-norm centered $f(R)$,

$$|E[f(R)\ell_a]|=|E[f(R)m_a(R)]|\le\sqrt{E[m_a(R)^2]}.$$

Equality is attained by the normalized projection when nonzero. The explained fraction $E[m_a^2]\in[0,1]$ measures how much one return can reveal about the standardized latent mode; it is not parameter Fisher information and does not use the past history. In particular the first end mode yields the optimal one-return estimate of $V_j$: $\theta_j+s_j\sqrt{k_j}\,m_{e_j}^{\rm end}(r)$. No sequential filter is used.

**Connection (→ V.3.1, V.3.2, V.12.3, V.10.1):** these oracle projections (also called the "oracle Laguerre features" of IV.B.6.1, which restates them) are exactly the first step of V's Laguerre filter from a stationary start. In V's notation $p_R=M_{00}$, $h^{\rm end}_a=M_{a0}$ and $h^{\rm start}_a=M_{0a}$, so $c_{1,a}=M_{a0}(r_1)/M_{00}(r_1)=m^{\rm end}_a(r_1)$. Likewise $m^{\rm start}_a(r_1)$ is the one-bar smoother of V.12.3. V.3.2's filtered mean $\theta_j+s_j\sqrt{k_j}c_{t,e_j}$ is the estimate above with history. Conditioning on more history cannot reduce explained variance, so $E[m_a^2]$ is a lower bound on the stationary filter's $E[c_{t,a}^2]$. The projections can be tabulated with V.10.1's FFT, and the IV.8 example computation cross-validates V's $M(r)$ inversion.

**(IV.8.2) Exact Fourier representation.** Write $p_R(r)=\mathcal F^{-1}[\Phi(iu)](r)$, with inverse $(2\pi)^{-1}\int e^{-iur}(\cdot)du$. Define signed moment densities $h_a^{\rm end}=\mathcal F^{-1}[\Phi(iu)A_a(iu)]$ and $h_a^{\rm start}=\mathcal F^{-1}[\Phi(iu)B_a(iu)]$. Then

$$\boxed{m_a^{\rm end}(r)=h_a^{\rm end}(r)/p_R(r),\qquad m_a^{\rm start}(r)=h_a^{\rm start}(r)/p_R(r).}$$

These equalities are density/Radon–Nikodym identities almost everywhere, with Fourier inversion in an appropriate integral or distributional sense; use only where $p_R>0$. The same construction applies to arbitrary bar durations. At $\eta=0$ for all factors the two projections coincide. A nonzero leverage generally makes them different, so an odd/even decomposition of $m_a$ is useful for inspecting return sign sensitivity. Even with zero leverage, $-I/2$ drift can make the return distribution skewed; time asymmetry is not the same as marginal sign asymmetry.

**(IV.8.3) Feature-space whitening and mode visibility.** For a centered real feature vector $\mathbf f$, let $\Sigma=E[\mathbf f\mathbf f^\top]$. With $d_a=E[\mathbf f\ell_a(V_{\rm endpoint})]$, the best linear prediction is $\widehat\ell_a=d_a^\top\Sigma^{-1}\mathbf f$ when $\Sigma$ is nonsingular. Explained variance is $d_a^\top\Sigma^{-1}d_a\le1$. With singular covariance, restrict to its range and use a pseudoinverse. For separate start and end dictionaries, whiten their covariance matrices. The norm of a whitened isolated rank-one residue is $\|\Sigma_{\rm later}^{-1/2}b_a\|\|\Sigma_{\rm earlier}^{-1/2}a_a\|$ (spectral or Frobenius norm). This measures observable signal magnitude, not sampling SNR at a lag; different modes can have nearly parallel loading vectors. For single-bar features $\Sigma$ is IV.A.3.1's $C(0)$ (canonical here; restated in IV.B.6.2). For statistical design, use the joint long-run covariance: model-based in III.16.4, exact form $\Omega=\sum_hC(h)$ in IV.A.3.3. The criteria are $D^\top\Omega^{-1}D$ (§III.19.9, IV.A.6.2).

For one phase feature $e^{iuR}$, the loading is $\Phi(iu)A_a(iu)$ at the end (or $\Phi B_a$ at the start), and $\operatorname{Var}=1-|\Phi(iu)|^2$. The Hermitian explained fraction is therefore $|\Phi A_a|^2/(1-|\Phi|^2)$; for a fundamental this is $k_j|\Phi|^2|P_j|^2/(1-|\Phi|^2)$. For the real pair $\{\cos uR,\sin uR\}$, the loadings are $(\Re,\Im)[\Phi(iu)A_a(iu)]$ with $\Phi$ from I.7.1, and the $2\times2$ $\Sigma$ follows from $\Phi(iu),\Phi(2iu)$: $\operatorname{Var}\cos=(1+\Re\Phi(2iu))/2-(\Re\Phi)^2$, $\operatorname{Var}\sin=(1-\Re\Phi(2iu))/2-(\Im\Phi)^2$, $\operatorname{Cov}=\Im\Phi(2iu)/2-\Re\Phi\,\Im\Phi$. The explained fraction $d_a^\top\Sigma^{-1}d_a$ is then an explicit scalar function of $u$, and maximizing it chooses the frequency (see the IV.8 example).

**(IV.8.4) Suppressing unwanted modes.** Suppose a centered dictionary $\mathbf f$ is used for a feature $f_c=c^\top\mathbf f$. For a target modal loading $d$ and unwanted loadings $N=[d_{a_1},\ldots,d_{a_r}]$ at a specified endpoint, maximize $(c^\top d)^2$ subject to $c^\top\Sigma c=1$, $N^\top c=0$. Let $v=\Sigma^{-1/2}d$ and $U=\Sigma^{-1/2}N$ on the nonsingular covariance range. Then

$$v_\perp=(I-UU^+)v,\qquad c^*=\frac{\Sigma^{-1/2}v_\perp}{\|v_\perp\|}.$$

The maximum squared target loading is $\|v_\perp\|^2$. Proof: write $e=\Sigma^{1/2}c$; the constraints become $\|e\|=1$ and $U^\top e=0$, and Cauchy–Schwarz on this subspace gives the optimizer. If $v_\perp=0$, the target cannot be separated in that dictionary. Separate start and end weights may suppress a mode on either side of IV.7.1. This can suppress slow harmonics while preserving a fast fundamental. It may also sacrifice most of the target signal, especially if the two factors have similar endpoint shapes; report the lost explained variance. Only the specified population modes are nulled, not all higher modes or their estimated versions.

**Connection (→ IV.A.7.1, IV.B.10.2, III.17.5):** this is the latent-mode instance of the nuisance-projection lemma, which is canonical in IV.A.7.1. The general lemma replaces $\Sigma$ by $\Omega$, $d$ by $D_\psi$ and $N$ by $D_\nu$; IV.B.10.2 uses it in the same $\Omega$ metric. Equivalently,
$$\|v_\perp\|^2=d^\top\Sigma^{-1}d-d^\top\Sigma^{-1}N(N^\top\Sigma^{-1}N)^+N^\top\Sigma^{-1}d.$$
It belongs in III.17.5's nuisance-removal table as the feature-space hard null. **Alternative that loses no signal:** the cross harmonic $\kappa_1+\kappa_2$ is absent by construction from joint cumulants (mixed log-CF derivatives, II.8.3–8.4; IV.7.2). Connected statistics remove it without the losses of the IV.8 example, and jumps still cancel (II.8.2).

**(IV.8.5) A shape-guided design protocol.** Use the following candidate features and checks before introducing a sequential filter:

- Linear return against bounded nonlinear features: exact fundamental-only structure by IV.7.2; if one endpoint loading of the linear return is weak, use the reverse orientation. The asymmetry is given by $P/Q$ in IV.6.4 and §III.19.6. For a model with $\eta=s/2$, end-linear loading vanishes but start-linear loading does not; the forward orientation can still see the mode. IV.B.3 constructs the start-only response for this case.
- Joint CF or real sine/cosine, return-bin and polynomial dictionaries: calculate model-implied loadings from IV.6–8, whiten, inspect residue strength and loading similarity, and explicitly account for second/cross harmonics. Data-driven alternatives estimate the covariance matrices without assuming the parameters are known. Model-adapted projection functions are oracle quantities until calibrated; use pilot fits or cross-fitting and account for estimated feature weights in inference.
  - *Model-derived dictionaries.* The model's own basis is the Laguerre endpoint loadings $\Phi A_a,\Phi B_a$ (IV.6.3, IV.7.1; V.3.1). Under the model no dictionary is needed: the optimal state projections are $M_{a0}/M_{00}$ and $M_{0a}/M_{00}$ (IV.8.1, V.3.1), and conditional moments of any CF feature are entries of $\widehat M(u)$ (V.14.1). A cos/sin dictionary is justified mainly for model-free or empirical-covariance work.
  - *Choosing frequencies.* If a cos/sin dictionary is used, choose $u$ by per-frequency, per-mode visibility: maximize $|\Phi A_a|^2/(1-|\Phi|^2)$, or the $2\times2$ whitened fraction of IV.8.3. Then refine by information (IV.A.8.2 gain as a function of continuous $u$; IV.A.7.1 profiling). Hand-picked grids (the IV.8 example, IV.A.11, IV.B.12.2, §III.19.6) are not derived from this rule.
- Candidate gap times for mode rate $\nu$: $g_0\approx1/\nu$ maximizes fixed-amplitude log-rate sensitivity, while early gaps preserve weak fast-mode signal and longer gaps isolate surviving slow modes. For two fundamentals, root separation alone is maximized at spacing $\log(\kappa_2/\kappa_1)/(\kappa_2-\kappa_1)$ (eq. III.19.e6 in §III.19.4, canonical there). Choose gap indices and aggregation horizons separately; gap zero means adjacent nonoverlapping bars. At daily bars and rates 3,35 per year, fundamental timescales are 84 and 7.2 trading days (as in §III.19.4); slow second harmonic is 42 days, fast second harmonic 3.6 days, cross harmonic about 6.63 days; root-separation spacing $252\log(35/3)/32\approx19.35$ days. Do not select a single lag based on this table alone. Here $g_0$ is in years; divide by $\delta=1/252$ for bars.
  - *Where the rule comes from.* $g_0\approx1/\nu$ maximizes $|\nu g\,e^{-\nu g}|$, the persistence-only sensitivity of II.9.3b. The order-$n$ mode of factor $j$ (the $x_j^n$ terms of II.8.3a) is therefore best seen near $g\approx1/(n\kappa_j\delta)$ bars. With $k,s$ fixed, the persistence-only peak for the gap between bars is $\approx1/\kappa-\delta$, i.e. a start-to-start lag of $\approx1/\kappa$. To keep amplitude dependence, maximize $|\partial_\epsilon M_{ab}(g)|$ using II.8.6, with $P_\xi,Q_\xi$ from II.7.5.
  - *Landmark grids are oracle choices.* The gap grid $\{7,19,42,84\}$ bars used in IV.A.11, IV.B.12.2 and the §III.19.4 example is exactly $\{1/\kappa_2,\ d_g^*,\ 1/(2\kappa_1),\ 1/\kappa_1\}$ at the generating $\kappa=(3,35)$. It is an oracle choice, so its greedy selection in IV.A.11 is not independent evidence. At a pilot, use the same landmarks evaluated at $\hat\kappa$. Then rank candidates by incremental information (IV.A.8.2–8.3).
  - *D-optimal lags (white-noise idealization).* Take a two-exponential model with unknown amplitudes and $\log\kappa_j$, and white-noise errors. The D-optimal 4-point gap design is amplitude-invariant and equal-weight. The Kiefer–Wolfowitz equivalence theorem confirms it is globally optimal ($\max_g d(g)=4$, attained at the support). For $\kappa=(3,35)$/yr the support is $0,6.5,28.7,116.7$ days; for $\kappa=(2,20)$ it is $0,11.2,48.2,182.0$. In units of $1/\kappa_1$, with $\varrho=\kappa_2/\kappa_1$, the support is:
    - $\varrho=4$: $0,.19,.73,2.0$;
    - $\varrho=12$: $0,.076,.334,1.38$;
    - $\varrho=40$: $0,.024,.133,1.14$.

    The inner node is $\approx0.9/\kappa_2$, the middle node $\approx3.8$–$4/\kappa_2$ for large $\varrho$, and the outer node $\to1/\kappa_1\cdot(1+O(1/\varrho))$. The 12-lag grid $0,1,2,4,7,10,19,35,60,84,120,168$ has D-efficiency $\approx0.81$ relative to this design. Optimal lag weights for $\log\kappa_j$ (rows of $M^{-1}F^\top$) change sign three times. Closed-form information sums use $\sum_gy^g=1/(1-y)$, $\sum_g gy^g=y/(1-y)^2$ and $\sum_g g^2y^g=y(1+y)/(1-y)^3$ with $y=x_ix_j$. Real feature noise is serially correlated, and the exact $\Omega$ of IV.A.3–4 changes the weights; use IV.A.7–8 for the calibrated design.
- For gamma shape use second-harmonic residues or multihorizon responses; compare the actual sensitivity to $k$ after accounting for nuisance scales. Longer bars can increase some response amplitudes but also mix fast dynamics and create overlapping statistics. For jumps use marginal residual attenuation and its curvature/plateau (§III.19.8, eq. III.19.e9), not the normalized lag covariance. Jumps still affect feature noise, hence the statistically optimal design.
  - *Shape.* Explicitly, $k_j=2([x_j]M_{11})^2/[x_j^2]M_{22}$ (II.8.4), or at any frequency the II.8.3a ratio (IV.7.3 Connection). Both are free of cross-factor residues. IV.B.4 gives finite-frequency curvature and IV.B.5 multihorizon inversion. Horizon contrasts are linear in $k_j$ at fixed $(\kappa_j,s_j,\eta_j)$ (II.9.2). IV.3.5 bounds the attainable precision.
  - *Jump frequencies.* Each landmark answers a different criterion:
    - $\sqrt2/\sigma_J$ is the peak $\lambda$-sensitivity in $(\lambda,\sigma_J)$ coordinates (II.11.2). It also minimizes the $r$-sensitivity of IV.B.8.2's two-frequency $\sigma_J^2$ inversion.
    - $\approx1.23/\sigma_J$ is the peak $\log\sigma_J$ sensitivity of III.15.4's contrast.
    - $u_{1/2}=1.1774/\sigma_J$ puts the IV.B.8.2 ratio at the midpoint of its interval.
    - In $(\log J_2,\gamma)$ coordinates the sensitivity is monotone, with no peak.

    These landmarks are seeds. The statistically meaningful choice maximizes the nuisance-profiled information $I_{\psi\mid\nu}$ (IV.A.7.1, IV.A.8.3a). IV.A.11 scales frequencies by $1/\sqrt H$, so it never evaluates two horizons at the same physical $u$, and IV.B.8.1's horizon-invariance check is absent from its benchmarks.
- Rank candidate statistics using $D^\top\Omega^{-1}D$ and incremental information (§III.19.9, eq. III.19.e10; IV.A.6–8; IV.B.10.1). Derivatives come from Volume II: II.7.5 for $P,Q,Z$; IV.3.3 for the $k$-normalization; II.9.2 for coordinate rows; II.8.6 for gap and structural derivatives of $\mathscr L$. For overlapping and lagged feature products (canonical recipe: III.16.4; exact event-partition, real-stacking and LRV formulas: IV.A.2–4), their sampling covariances can be computed from exact multibar transforms (I.9.2) for exponential features: take the expectation of products at the relevant times, splitting overlapping intervals into disjoint pieces with summed arguments, subtract means, then sum over time shifts for long-run covariance where convergent. Real and imaginary parts can be recovered from signed frequencies. In empirical work use HAC or block estimates, check design robustness across parameter regimes, and do not confuse population signal strength with estimator efficiency.

## 9. Exact Fourier-weighted endpoint kernel: analytical Möbius inversion

**(IV.9.1) Definition.** $K_z(x,y)dy=E_x[e^{zR^{(j)}_\tau}\mathbf1_{\{V_\tau\in dy\}}]$ (definition I.10.3, canonical there). Its terminal Laplace transform is $(Lq+F)^{-k}\exp[x(Aq+B)/(Lq+F)]$ from I.5. Here the normalized matrix $\mathsf M_0=I$ is essential: scaling it by an arbitrary complex scalar preserves the fractional-linear map but changes the affine prefactor. Write $\Delta_M=AF-BL=e^{b\tau}$ (I.5.4) and use the continued value $\log\Delta_M=b\tau$ rather than computing a difference of products and independently taking a principal logarithm.

**(IV.9.2) Inversion.** For $L\ne0$,

$$\frac{Aq+B}{Lq+F}=\frac AL-\frac{\Delta_M}{L(Lq+F)}.$$

Expand the second exponential and invert each term via IV.1.1:

$$\boxed{K_z(x,y)=e^{(Ax+Fy)/L}\sum_{n\ge0}\frac{(x\Delta_M)^n y^{k+n-1}}{n!\Gamma(k+n)(-L)^{k+2n}}.}$$

Initially perform the inversion where the terminal integrals converge, and continue analytically with the original normalized transform. Recognizing the Bessel series yields

$$\boxed{K_z(x,y)=\frac1{-L}\left(\frac{y}{x\Delta_M}\right)^{(k-1)/2}e^{(Ax+Fy)/L}I_{k-1}\left(\frac{2\sqrt{xy\Delta_M}}{-L}\right).}$$

This is valid for $x,y>0$ on consistent branches; if $L=0$ use the original affine transform/appropriate limit. On the real Fourier axis with $|\rho|<1$ and $\tau>0$, the discriminant has positive real-part branch and $L$ is nonzero. More generally the series form specifies the combination of complex powers unambiguously once $\log(-L)$ is continued. An equivalent regularized form that avoids independent square-root branch decisions is

$$K_z(x,y)=\frac{y^{k-1}e^{(Ax+Fy)/L}}{\Gamma(k)(-L)^k}\,{}_0F_1\left(;k;\frac{xy\Delta_M}{L^2}\right),$$

where ${}_0F_1(;k;h)=\sum_{n\ge0}h^n/[(k)_nn!]$. The limit at $x=0$ is the prefactor alone. This inversion is analytic, not a truncation of the Laguerre basis or a trapezoidal approximation of integrated variance.

**(IV.9.3) Kernel identities.** For real $u$, $K_{iu}(x,y)/K_0(x,y)$ is the conditional return characteristic function given both variance endpoints (where $K_0>0$). Consequently $|K_{iu}|\le K_0$, $K_{-iu}=\overline{K_{iu}}$, and $K_0=p_\tau$. Fourier inversion of $K_{iu}$ gives the joint return–terminal-state measure/density. In particular $\int K_z(x,y)dy=e^{C(z,0)+D(z,0)x}$ and $\int e^{qy}K_z(x,y)dy=e^{C(z,q)+D(z,q)x}$. These are independent numerical acceptance tests. The weighted semigroup also obeys $K_{z,\tau_1+\tau_2}(x,y)=\int K_{z,\tau_1}(x,v)K_{z,\tau_2}(v,y)dv$ because return increments add. Different transform arguments compose in chronological order. These equalities are mathematical identities, not guarantees of positivity for finite numerical Fourier inversion. (Canonical for these identities; I.10.3 states the definition, and V.8.1 and V.10.2 reuse the domination and the acceptance checks.)

**(IV.9.4) Kernel coordinates, shape raising and convolution.** Write IV.9.2 in internal coordinates

$$\mathfrak h=-L,\quad \alpha_K=F/\mathfrak h,\quad \beta_K=A/\mathfrak h,\quad \tau_K=\Delta_M/\mathfrak h^2,\qquad \mathfrak F_k(h)=\sum_{n\ge0}\frac{h^n}{n!\,\Gamma(k+n)},$$

so $K_k(x,y)=\mathfrak h^{-k}y^{k-1}e^{-\beta_Kx-\alpha_Ky}\mathfrak F_k(\tau_Kxy)$, where the subscript shows the shape. Here $\mathfrak F_k={}_0F_1(;k;\cdot)/\Gamma(k)$; the script letter avoids a clash with the matrix entry $F$, and $\alpha_K$ is unrelated to $\alpha=\kappa s$. At $z=0$: $\mathfrak h=s_\tau$, $\Delta_M=r$, giving IV.2.2. Then

$$\mathfrak F_k'=\mathfrak F_{k+1},\qquad \boxed{\partial_{\tau_K}^nK_k=(x\mathfrak h)^nK_{k+n}}$$

with $\mathfrak h,\alpha_K,\beta_K$ held fixed. Raising $k$ multiplies the terminal transform by a power of the same denominator, $\int e^{qy}K_{k+\nu}\,dy=(Lq+F)^{-\nu}\int e^{qy}K_k\,dy$, because $D$ does not involve $k$. Inverting gives a convolution in the terminal variance with a (complex) gamma kernel:

$$K_{k+\nu}(x,y)=\int_0^yK_k(x,y-\upsilon)\,\frac{\upsilon^{\nu-1}e^{-\alpha_K\upsilon}}{\mathfrak h^\nu\Gamma(\nu)}\,d\upsilon,\qquad \nu>0.$$

This holds on the same transform domain. At fixed $(\kappa,s,\eta)$, raising $k$ by one is the auxiliary model $\theta^+=\theta+s$; it is not another calibrated factor. Shape shift is convolution in the terminal state, the kernel-level counterpart of gamma additivity and of the linearity in $k$ (II.9.2). It is not an identity between observed returns.

**(IV.9.5) Full kernel differential and shape derivatives.** Treating the internal coordinates as independent,

$$\partial_{\alpha_K}K=-yK,\quad \partial_{\beta_K}K=-xK,\quad \partial_{\mathfrak h}K=-kK/\mathfrak h,\quad \partial_{\tau_K}K=x\mathfrak hK_{k+1},$$

$$dK=-K\,(x\,d\beta_K+y\,d\alpha_K+k\,d\log\mathfrak h)+x\mathfrak hK_{k+1}\,d\tau_K+\partial_kK\,dk,$$

$$\partial_k\mathfrak F_k(h)=-\sum_{n\ge0}\frac{\psi_0(k+n)h^n}{n!\Gamma(k+n)},\qquad \partial_k^2\mathfrak F_k(h)=\sum_{n\ge0}\frac{[\psi_0(k+n)^2-\psi_1(k+n)]h^n}{n!\Gamma(k+n)},$$

$$\partial_kK=K\log(y/\mathfrak h)+\mathfrak h^{-k}y^{k-1}e^{-\beta_Kx-\alpha_Ky}\,\partial_k\mathfrak F_k(\tau_Kxy).$$

Pull back to the matrix entries with

$$d\log\mathfrak h=dL/L,\qquad d\beta_K=dA/\mathfrak h-\beta_K\,d\log\mathfrak h,\qquad d\alpha_K=dF/\mathfrak h-\alpha_K\,d\log\mathfrak h,\qquad d\log\tau_K=d\log\Delta_M-2\,d\log\mathfrak h.$$

Here $d\log\Delta_M=\tau\,db$ (II.10.3), and $d\mathsf M$ comes from II.10.1. The $k$-series is not automatically stable: the earlier implementation used numerical differentiation in the Bessel order to avoid cancellation. When $\tau_K\to0$, use the differential without dividing by $\tau_K$. These contractions are intended for V's likelihood adjoints. V.13.6 currently uses a Bessel parametrization $e^{P}I_\nu(a)$ with $I_\nu'$ and order derivatives; that form is consistent with this one. This differential is the preferred implementation: $\partial_{\tau_K}K_k=x\mathfrak hK_{k+1}$ avoids $I_{\nu\pm1}$ cancellation, and the $\partial_k\mathfrak F_k$ series replaces finite differences in the order. For the log-domain ratio $K_{iu}/K_0$ of V.8.1, use $\log K=-k\log\mathfrak h+(k-1)\log y-\beta_Kx-\alpha_Ky+\log\mathfrak F_k(\tau_Kxy)$. V's $d\log\Delta_M=\delta\,db+b\,d\delta$ generalizes $\tau\,db$ to a variable duration.

## 10. Equivalent derivation by complex CIR conjugation

**(IV.10.1) Generator similarity.** The return-weighted generator (I.4) is $\mathcal L_z=\alpha v\partial_v^2+(\beta+bv)\partial_v+cv$. Define $d=\sqrt{b^2-4\alpha c}$ on the branch $d(0)=\kappa$, and $a_*=(-b-d)/(2\alpha)$ (the Riccati root $r_-$ of I.5.3 and III.14.4; the same $d$ and branch are used in IV.B.5), so $\alpha a_*^2+ba_*+c=0$, $b+2\alpha a_*=-d$. Multiplication by $e^{a_*v}$ gives

$$e^{-a_*v}\mathcal L_z(e^{a_*v}f)=\alpha vf''+(\beta-dv)f'+\beta a_*f.$$

The transformed CIR immigration coefficient $\beta$ and diffusion coefficient $\alpha$ are unchanged; its complex mean reversion is $d$, scale $\alpha/d$ and shape $\beta/\alpha=k$. Exponentiating the operator identity, or verifying the endpoint Laplace transform, yields

$$\boxed{K_z(x,y)=e^{a_*(x-y+\beta\tau)}p_{d,\tau}(y\mid x),}$$

where $p_{d,\tau}$ is the analytic continuation of IV.2.2 with $r_d=e^{-d\tau}$ (I.5.3a's $E_d$), $s_d=\alpha(1-r_d)/d$. It is not a probability density for complex $d$. At $z=0$, $a_*=0$, $d=\kappa$ and this is the original CIR transition. (Unverified interpretation, → III.14.4: as $u\to\infty$, $\Re d\to\infty$ and $r_d\to0$, so the conjugated kernel forgets its start. This is plausibly the structural reason for $D(iu,0)\sim r_-(iu)$ there.)

**(IV.10.2) Algebraic equivalence.** In the Möbius representation (scaled entries of I.5.2; equivalently I.5.3a's branch-free denominator identity $Lq+F=e^{-\alpha a_*\tau}[1-s_d(q-a_*)]$), $L=-\alpha e^{(b+d)\tau/2}(1-e^{-d\tau})/d$, so $-L=e^{(b+d)\tau/2}s_d$, and $\sqrt{\Delta_M}=e^{b\tau/2}$ on the continued branch. Then $\sqrt{\Delta_M}/(-L)=\sqrt{r_d}/s_d$. Also $A/L=a_*-r_d/s_d$ and $F/L=-a_*-1/s_d$. The prefactor $(-L)^{-1}\Delta_M^{-(k-1)/2}$ equals $s_d^{-1}r_d^{-(k-1)/2}e^{\beta a_*\tau}$. Substituting these relations into IV.9.2 gives IV.10.1 exactly. Thus the two independent derivations are equivalent, including normalization and phase. Scaled Bessel evaluations and the regularized hypergeometric series offer useful independent implementations; neither is uniformly stable without checking tails and cancellation.

**(IV.10.3) Integrated variance bridge.** Add $a_II_\tau$ to the transform with $I_\tau=\int V_sds$ (the additive-functional weight $a_I$ of I.10.2 and II.5.2, canonical there). This changes only $c$ to $c+a_I$ in $\mathsf A$ and the preceding formulas. In particular at $z=0$, the kernel with $c=a_I$ divided by the ordinary CIR density gives $E[e^{a_I I_\tau}\mid x,y]$. Derivatives at $a_I=0$ recover exact conditional integrated-variance moments, where finite. These are the bridge moments that III.4.3 requests; II.5.2 gives the corresponding moment ODEs. From I.10.1 (canonical), conditional on endpoints and $I$, return is normal with mean $A_I+B_I I$ and variance $(1-\rho^2)I$, where $A_I=\rho(y-x-\beta\tau)/\sigma$ and $B_I=\rho\kappa/\sigma-1/2$. Thus the endpoint return CF can alternatively be expressed as $e^{iuA_I}E[e^{(iuB_I-u^2(1-\rho^2)/2)I}\mid x,y]$. This is a third route to the same kernel (so IV.9.2, IV.10.1 and IV.10.3 are three exact derivations). It shows explicitly why replacing $I$ by its conditional mean does not in general reproduce the conditional return law, which is III.5.5's warning.

## 11. Spectral kernel equivalence and the two-factor model

**(IV.11.1) Exact Fourier-weighted spectral expansion.** For $z=iu$, $|K_{iu}|\le p_\tau$ implies $K_{iu}/\pi(y)$ lies in $L^2(\pi(x)\pi(y))$ by IV.4.2 for $\tau>0$. Its orthonormal coefficients in the two-endpoint basis are exactly IV.6.2:

$$\boxed{K_z(x,y)=\pi(y)\sum_{a,b\ge0}K_{ab}^{\ell}(z)\ell_b(x)\ell_a(y).}$$

The identity is in stationary-weighted $L^2$ on the Fourier axis; it is not a claim of uniform pointwise convergence at zero duration or of an absolutely convergent complex-MGF expansion everywhere. Parseval gives $\sum_{a,b}|K_{ab}^{\ell}(iu)|^2\le(1-r^2)^{-1}$. Orthogonal projection onto the basis defines the coefficient calculation independently of Bessel inversion:

$$K_{ab}^{\ell}(z)=\iint \ell_a(y)K_z(x,y)\ell_b(x)\pi(x)dy\,dx.$$

At $z=0$ the coefficient matrix is diagonal; its weighted Hilbert–Schmidt norm approaches infinity as $\tau\downarrow0$. At general frequency the truncation error is the omitted squared coefficient energy, not generally the zero-frequency geometric formula. The exact closed form avoids needing high spectral order to resolve sharply concentrated transition kernels.

**(IV.11.2) Two factors and independent jumps.** With $\mathbf x=(x_1,x_2),\mathbf y=(y_1,y_2)$,

$$K_z^{\rm tot}(\mathbf x,\mathbf y)=\mathcal J_\tau(z)K_z^{(1)}(x_1,y_1)K_z^{(2)}(x_2,y_2).$$

The full return–endpoint joint density (if it exists) follows by inverse Fourier transform in the single observed total-return variable. The factorization does not imply independence of the variances conditional on the observed return. Its tensor spectral expansion uses $K_{ab}^{\ell,\mathrm{tot}}$ from IV.6.3. The same coefficients can be obtained either by direct finite coefficient extraction, by integrating the Bessel kernel, or by differentiating the stationary affine endpoint transform. In Fourier space the two-factor operator separates; numerical implementation belongs to Volume V.

## 12. Identity checks and dependencies

| Mathematical object | Equivalent representations | Dependencies |
|---|---|---|
| Stationary gamma law | density, moments, transform | I.2, III.2, IV.1 |
| CIR transition | affine, Poisson–gamma, noncentral chi-square, Bessel, Laguerre | I.6, IV.2–4 |
| Return endpoint transform | Riccati, normalized Möbius, signed Laguerre generating identity | I.5, I.7, IV.6 |
| Lag covariance | endpoint projections, spectral residues, collapsed joint CF | I.8.2, I.8.4, II.8.3–8.5, III.10, IV.7 |
| One-return projections | oracle $m_a$, first filter/smoother step | IV.8.1–8.2, V.3.1, V.12.3 |
| Shape-aware feature selection | projection, whitening, nuisance-mode suppression, information design | III.19, IV.8, IV.A.6–8, IV.B.10 |
| Joint Fourier kernel | analytical Laplace inversion, complex CIR conjugation, spectral expansion | IV.9–11 |
| Kernel shape raising and derivatives | $\tau_K$-raising, gamma convolution, $k$-series, internal-coordinate differential | IV.9.4–5, II.10 |
| Gamma-score spectrum | Laguerre coefficients of $\partial_k\log\pi$, $s\partial_s\log\pi$; mean-preserving direction | IV.1.3, IV.3.5, II.5.5 |

Recommended mathematical acceptance checks, in addition to I.11's base list: $|P(iu)|^2+|G(iu)|^{-2}\le1$ and the same for $Q$ (IV.7.1); I.8.2 equals the spectral sum IV.7.3; $E_\pi\ell_a\ell_b=\delta_{ab}$; triple-product symmetry and degree cutoff; $K_{ab}^{\ell}(0)=\delta_{ab}e^{-a\kappa\tau}$; $\ell_1$ and $\ell_2$ normalization; tensor-product factorization; equality of endpoint transforms for independently constructed kernels; detailed balance at zero frequency; $|K_{iu}|\le K_0$; conjugation; normalized residue products; equal-duration asymmetry with zero leverage (I.8.3); finite polynomial mode cutoff. Include $k<1$ and positive leverage in numerical checks. These necessary checks are not a proof that any finite approximation of a likelihood is sufficiently accurate for parameter recovery.

**Scope of the new material.** Gamma, Laguerre and Bessel identities consolidate the previously derived results; the explicit triple-product generating function, basis shape derivatives, covariance spectral-tail bound and constrained feature projection provide additional useful derivations. The proposed feature and lag design is a population construction, not an empirically optimized design. No filter, parameter fit, or simulation recovery benchmark is performed in this volume.

### Numerical spot checks (independent implementations)

The companion [verification script](verify_volume_iv.py) uses SciPy matrix exponentials, generalized Gauss–Laguerre quadrature, noncentral chi-square densities, a complex scaled Bessel implementation and the independent Möbius ${}_0F_1$ formula. Factor settings $(\kappa,\theta,\sigma,\rho)$ are $(3,.026,.30,-.55)$, $(35,.014,.85,-.45)$ and $(8,.02,.90,.35)$; the last violates Feller ($k<1$). Kernel comparisons include $x=0$ and durations $1/252,.04,.25$ years. Direct two-endpoint integration uses 96 generalized Laguerre nodes per axis at duration .25 years, with modes 0 through 3 and frequencies 0, 10, 25. Terminal-transform integrals use adaptive real/imaginary quadrature at durations .04 and .25. Errors are scaled absolute errors $|a-b|/\max(1,|b|)$; a domination check uses the positive violation of the inequality. Some checks compare arrays, and the count below counts assertions, not scalar elements.

| Check | Assertions | Maximum scaled discrepancy |
|---|---:|---:|
| Orthonormality | 3 | 6.217e-15 |
| Triple products | 192 | 6.562e-15 |
| Jacobi recurrence | 15 | 6.051e-15 |
| Basis derivatives | 15 | 8.622e-14 |
| CIR density vs noncentral chi-square | 81 | 6.135e-14 |
| Möbius vs complex CIR kernel | 243 | 4.297e-14 |
| Complex conjugation | 243 | 0 |
| CF domination | 243 | 7.780e-13 |
| Terminal affine transform | 54 | 3.375e-11 |
| Bessel integral vs finite Laguerre coefficients | 9 | 5.209e-15 |
| Zero-frequency modes | 3 | 7.053e-17 |
| Normalized Möbius determinant | 9 | 1.582e-16 |
| Marginal density mass | 1 | 4.441e-16 |
| Nuisance-mode orthogonality | 2 | 1.637e-17 |

All 1,113 assertions passed. These tests check selected formulas in double precision; they are not formal proofs or certification of accuracy for extreme frequencies, short horizons, or every admissible parameter value.

**Atlas pass.** A comparison with the identity atlas added IV.3.5 (SPEC-02) and IV.9.4–9.5 (KER-02, KER-03). The atlas's other Volume IV items are already here: SPEC-01 (IV.3–5), SPEC-05 (IV.6), KER-01 (IV.9.2) and KER-04 (IV.9.3, IV.11.1).

Notation differs from the atlas in two places:
- The atlas's Laguerre generating variables use the opposite sign ($\xi=-t/[s(1-t)]$).
- The atlas's $B_{nm}$ indexes start mode first; IV indexes end mode first.

The coefficients agree after those changes. The additions were checked separately, not in `verify_volume_iv.py`, using mpmath at 30 digits.

| Check | Worst discrepancy |
|---|---:|
| Laguerre coefficients of both scores, $n\le4$, for $k\in\{0.9375,1.92,3.5\}$ (quadrature) | $5.9\times10^{-31}$ |
| $\tau_K$ shape raising (complex kernel, $u=12$, duration $0.04$) | $2.1\times10^{-33}$ |
| Gamma-convolution raising, $\nu=0.7$ | $5.0\times10^{-24}$ (quadrature-limited) |
| $\partial_kK$ series | $3.1\times10^{-29}$ |
| $\partial_k^2\mathfrak F_k$ series | $0$ |

### IV.8 example: population cost of suppressing unwanted modes

For the usual two-factor daily example (first two parameter rows above), take independent jump intensity 12/year, jump size standard deviation .025, $m=0$. Compute the single-return oracle endpoint projections (IV.8.2) by FFT on 32,768 return nodes of spacing .000025. Use the centered dictionary of sine and cosine features at standardized frequencies .35, .7, 1.1, 1.6, 2.2, 3 divided by $\sqrt{(\theta_1+\theta_2+\lambda\sigma_J^2)/252}$; whiten using covariance eigenvalues above $10^{-5}$ of the maximum. Integrals for this example use $|r|<.25$ and density above $10^{-10}$. No simulated return observations, filtering, or fitting enter the design.

*On the frequency grid (hand-chosen).* The six frequencies are not derived from a criterion.
- **Scale and other grids.** The standardizer is IV.A.11's $s_R=\sqrt{\delta(\theta_1+\theta_2+J_2)}\approx0.01373$ with $J_2=\lambda\sigma_J^2$. IV.A.11 (.6, 1.3, 2.2; pairs .9, ±1.5), IV.B.12.2 (.9, 1.5, −1.2) and §III.19.6 (.5, 1, 1.5, 2) use different hand-chosen grids.
- **Closed-form loadings.** For this dictionary the loadings are closed form, $(\Re,\Im)[\Phi(iu)A_a(iu)]$ with $\Phi$ from I.7.1. $\Sigma$ follows from $\Phi$ at $u\pm v$ (IV.8.3). Only the oracle $m_a$ needs FFT inversion.
- **Visibility-maximizing frequency.** By the visibility rule of IV.8.3/IV.8.5, one $\{\cos,\sin\}$ pair at its maximizing standardized frequency already reaches most of the oracle first-mode fraction in this model:

  | Mode | Maximizing $u\cdot s_R$ | Fraction | Share of oracle |
  |---|---:|---:|---:|
  | Slow, end | 1.02 | .0691 | 98% |
  | Slow, start | 1.04 | .0659 | 98% |
  | Fast, end | 0.93 | .0375 | 93% |
  | Fast, start | 1.16 | .0240 | 98% |

  The fast end-mode sine (leverage) part peaks lower, near $u\cdot s_R\approx0.44$.
- **Weak outer frequencies.** By the iid proxy $|\Phi A_{e_j}|^2/(1-|\Phi|^2)$, signal falls about 6× by 3.0 and about 40× by 4.0, so the outer frequencies 2.2 and 3 carry little first-mode signal. They also straddle the jump landmark $\sqrt2/\sigma_J\approx56.6$ (standardized $\approx0.78$, II.11.2), where jump noise is largest.
- **Model-based alternative.** Under the model, the projections need no dictionary: they are $M_{a0}/M_{00}$ and $M_{0a}/M_{00}$ (IV.8.1, V.3.1).

| Endpoint | Oracle slow first-mode explained fraction | Oracle fast first-mode fraction | Fast dictionary fraction | Fast dictionary fraction with slow fundamental and second harmonic nulled |
|---|---:|---:|---:|---:|
| Start | .0669340 | .0244966 | .0244857 | .00004098 |
| End | .0703713 | .0402802 | .0402690 | .00678348 |

At the start of a bar, this nuisance suppression retains only about 0.17% of the original fast-mode explained variance. At the end it retains about 16.85%. The end projection therefore offers much more usable separation in this particular dictionary/model. The residual features are orthogonal to the two specified slow modes at numerical precision. This is an illustration of population observability and a trade-off, **not** evidence that nuisance nulling improves empirical parameter RMSE. A feature with little remaining variance signal may be statistically worse than a feature whose nuisance harmonics are explicitly modeled. The values depend on duration, parameters, dictionary, regularization and quadrature. Use the full sampling-information design of §III.19.9 for a calibrated choice. The principled alternative profiles parameter directions instead of annihilating modes: the nuisance-profiled information of IV.A.7.1 and IV.A.8.3a, in contrast form IV.B.10.2. IV.A.9 records the precedent that exact hard cancellation usually worsened total error. Joint-cumulant statistics avoid the cross harmonic at no signal cost (IV.8.4 Connection). The fast-mode dictionary fraction before nulling (.0402690 of .0402802 at the end) bounds the single-bar gain from oracle $m_a$ features over this phase dictionary (relevant to the "future comparison" remark at the end of IV.B).
