# Double Heston with independent jumps
## Volume III — Parameters, moments, dependence and calibration

**Scope.** Companion to [Volume I — General model identities](01_general_identities.md) and [Volume II — Derivatives and related identities](02_derivatives_and_identities.md). This volume connects exact physical-measure transform identities to statistical quantities and returns-only identification. It distinguishes population inversion, empirical estimators, numerical conditioning and statistical uncertainty. Gamma/Laguerre/Bessel derivations belong to Volume IV; posterior filtering and likelihood discretizations belong to Volume V; numerical recovery studies belong to Volume VI. Equation identifiers use `III.section.number`.

### 0. Notation and standing assumptions

Use the model of I.1: $dX=(m-(V_1+V_2)/2)dt+\sum_j\sqrt{V_j}dW_j+dJ$, $dV_j=\kappa_j(\theta_j-V_j)dt+\sigma_j\sqrt{V_j}dB_j$, $d[W_j,B_j]=\rho_jdt$. The two Brownian pairs, stationary initial states and independent compound-Poisson jump process are independent across components. Jump marks are iid $N(0,\sigma_J^2)$. Time units are consistent (e.g. years). Drift $m$ is deterministic log drift before the variance correction; it is not the mean log-return rate. Assume positive $\kappa,\theta,\sigma$ and order $\kappa_1<\kappa_2$ unless discussing degeneracy. Feller is not imposed unless stated. Generic identification statements use interior parameters and finite nonzero jumps.

For one factor $k=2\kappa\theta/\sigma^2$, $s=\sigma^2/(2\kappa)$, $\eta=\rho\sigma$, $w=ks^2$, $\alpha=\kappa s$, $\chi=2\eta/s-1$. Here $w$ as a stationary variance parameter is distinct from the second transform argument $w$ in a two-return expression. The return transform convention is $z=iu$ for real Fourier frequency $u$. $R^{(j)}$ is the factor return without deterministic drift or jumps; $R$ is the observed sum. Use $\Phi$ for total marginal transform and $\phi_j$ for a factor. Define

$$e_t=e^{-\kappa t},\quad \mathcal A_t=(1-e_t)/\kappa,\quad \mathcal B_t=(\mathcal A_t-te_t)/\kappa,\quad \mathcal H_t=(t-\mathcal A_t)/\kappa.$$

The functions $G,T,P,Q,Z$ and normalized Möbius entries $A,B,L,F$ are those of I.7. Derivatives are ordinary derivatives unless coefficient notation $[z^n]$ is used. The lag index $\ell=h-1$ is the number of *unobserved bars between* two equal-duration returns, not their start-to-start lag $h$. For unequal bars use earlier duration $H$, later duration $T_0$ and nonnegative gap $g$. Use $x_j=e^{-\kappa_j\delta}$ in lag recurrences (not a variance endpoint). Cumulants are denoted $\mathfrak c_n$ or $M_{ab}$; $\kappa$ always denotes mean reversion.

**Units and cross-volume symbol notes.** Gaps $g$ and durations $H,T_0,\delta$ are in time units (years); $\ell$ (and $h$) are integer bar counts, $g=\ell\delta$ for equal bars. IV.A states gaps and durations in bars; IV.B and the 03a supplement use years in formulas and bar counts in numerical examples; convert by $\delta$. Here $x_j=e^{-\kappa_j\delta}$ is per bar and $x_{j,g}=e^{-\kappa_jg}$ per gap; I.8.4's $x_j$ is the whole-gap factor $x_{j,g}$. The lag count $\ell$ is unrelated to Volume IV's Laguerre basis $\ell_n$ (and to the log-likelihood $\ell_n$ of III.17–18). $M_{ab}$ here is a mixed cumulant, not V.3.1's Laguerre observation matrix $M_{ab}(r)$. The amplitudes $a_j$ of III.7.2 are products of IV.7.1's endpoint projections, $a_j=a_{e_j}(R;H)\,b_{e_j}(R;T_0)$. The scalar $s_t=s(1-e_t)$ of III.3.1 is not V's score $s_t$ (scores are $S_t$ here, III.17.3). $\mathcal G(z)$ in III.9.2a is a one-sided CF covariance, not IV.3.2's Laguerre generating function $\mathcal G(t,v)$. References "III.19.n" are to sections of the 03a supplement; its equations are tagged (III.19.e1)–(III.19.e11).

## 1. Parameter combinations and statistical interpretation

**(III.1.1) Equivalent coordinates.** (Restates I.2.1, canonical there; the interpretation table is new here.)

$$\theta=ks,\quad \sigma=\sqrt{2\kappa s},\quad \rho=\eta/\sqrt{2\kappa s},\qquad s=\sqrt{w/k},\quad\theta=\sqrt{kw}.$$

The parameter domain is $\kappa,k,s>0$, $\eta^2\le2\kappa s$. The Feller condition is $k\ge1$. Alternative coordinates $(\kappa,w,k,\rho)$ preserve positivity and separate the variance scale from the stationary shape. Neither reparameterization adds identifying information.

| Combination | Exact role |
|---|---|
| $\kappa$ | Fundamental temporal decay; half-life $\log2/\kappa$ |
| $\theta=ks$ | Mean instantaneous variance |
| $w=ks^2$ | Variance of instantaneous variance |
| $k$ | Gamma shape; stationary relative dispersion $1/\sqrt{k}$ |
| $\eta$ | Instantaneous return–variance covariance loading |
| $\chi$ | Directional transform ratio (I.7.4) |
| $J_2=\lambda\sigma_J^2$ | Jump quadratic variation rate |
| $J_4=3\lambda\sigma_J^4$ | Jump fourth cumulant rate |
| $\gamma=1/\lambda$ | Departure from Gaussian limit at fixed $J_2$ |

**(III.1.2) Instantaneous covariance.** (= I.1.4, canonical there.) Conditional on the current variance states, for the continuous increments,

$$d[X^c,V_j]_t=\eta_j V_jdt,\quad d[V_j]_t=\sigma_j^2 V_jdt,\quad d[X^c]_t=(V_1+V_2)dt.$$

Thus the instantaneous correlation of the total continuous return martingale with factor $j$ is $\rho_j\sqrt{V_j/(V_1+V_2)}$ (where defined). This is not the observed finite-bar return correlation. An independent jump contributes to return quadratic variation but not continuous leverage.

## 2. Stationary variance moments and cumulants

**(III.2.1) Gamma moments.** From $E[e^{qV}]=(1-sq)^{-k}$,

$$E[V^n]=s^n(k)_n,\qquad \mathfrak c_n(V)=k(n-1)!s^n,\qquad n\ge1.$$

Here $(k)_n=k(k+1)\cdots(k+n-1)$, $(k)_0=1$. In particular $E[V]=\theta$, $\operatorname{Var}(V)=w$, $E[(V-\theta)^3]=2ks^3$, $E[(V-\theta)^4]=3k(k+2)s^4$. The skewness is $2/\sqrt{k}$ and excess kurtosis $6/k$. (The moment and cumulant formulas also appear in I.2.2a; this section adds the statistical summaries.)

**(III.2.2) Total variance.** For $V_\Sigma=V_1+V_2$,

$$E[e^{qV_\Sigma}]=\prod_j(1-s_jq)^{-k_j},\qquad \mathfrak c_n(V_\Sigma)=\sum_j k_j(n-1)!s_j^n.$$

This is gamma if the scales agree (then the shapes add), but in general is not gamma (as in I.2.2a). A gamma approximation based on only mean and variance does not preserve higher cumulants or decay modes.

**(III.2.3) Stationary temporal covariance.** Conditional mean and the tower property give

$$\operatorname{Cov}(V_t,V_{t+g})=we^{-\kappa|g|},\qquad \operatorname{Corr}(V_t,V_{t+g})=e^{-\kappa|g|}.$$

For $V_\Sigma$, covariance is $\sum_jw_je^{-\kappa_j|g|}$ and correlation divides this by $w_1+w_2$. All cross-factor stationary covariances are zero. This is a latent-statistics identity, not an observable covariance of squared returns. (= I.2.3, canonical there. The general-feature version is IV.4.3; V.3.2's diagonal Laguerre decay $c_a\mapsto e^{-\nu_ag}c_a$ contains it as the $a=e_j$ case, and III.3.3 and the gap rule of III.6.2 as further instances.)

## 3. Conditional variance moments

**(III.3.1) Conditional cumulants.** (= II.5.1, canonical there for all orders; restated here in the Poisson–gamma form; $n\le2$ is I.6.2.) From II.5, or as the $[q^n]$ coefficients of the Poisson–gamma log transform $-k\log(1-s_tq)+\mu[(1-s_tq)^{-1}-1]$ with $\mu=xe_t/s_t$ (I.6.2, IV.2.1), set $s_t=s(1-e_t)$. For $V_0=x$,

$$\mathfrak c_n(V_t\mid x)=k(n-1)!s_t^n+n!xe_t s_t^{n-1}.$$

In particular,

$$E_x[V_t]=\theta+(x-\theta)e_t,\qquad \operatorname{Var}_x(V_t)=ks_t^2+2xe_ts_t.$$

The raw moment of any order follows by II.1.2. Equivalently, Itô's formula gives a triangular ODE for $m_n(t)=E_x[V_t^n]$:

$$\dot m_n=-n\kappa m_n+n[\kappa\theta+(n-1)\alpha]m_{n-1},\quad m_n(0)=x^n,\ m_0=1.$$

**(III.3.2) Conditional temporal covariance.** For $0\le a\le b$,

$$\operatorname{Cov}_x(V_a,V_b)=e^{-\kappa(b-a)}\operatorname{Var}_x(V_a).$$

Proof: condition the second variable on $V_a$ and apply III.3.1. The stationary identity follows upon using the stationary initial distribution, not merely setting $x=\theta$.

**(III.3.3) Joint endpoint moments.** For $V_0\sim\pi$, specialize II.5.4's mixed endpoint formula or I.7.3 at $z=0$:

$$E[e^{pV_0+qV_t}]=[1-s(p+q)+s^2(1-e_t)pq]^{-k}.$$

Mixed derivatives give all joint moments. In particular $E[V_0V_t]=\theta^2+we_t$. (IV.6.1 at $z=0$ is the same transform in Laguerre generating-function variables, after $p=t'/[s(1+t')]$, $q=h'/[s(1+h')]$ with IV's arguments $t',h'$.)

## 4. Integrated variance moments

Let $I_{a,H}=\int_a^{a+H}V_sds$ and $I_H=I_{0,H}$.

**(III.4.1) Mean and stationary variance.**

$$E_x[I_H]=\theta H+(x-\theta)\mathcal A_H,\qquad E_\pi[I_H]=\theta H,$$
$$\operatorname{Var}_\pi(I_H)=2w\int_0^H(H-r)e^{-\kappa r}dr=2w\mathcal H_H.$$

This agrees with the transform derivation in II.5.2a, which also gives the short- and long-horizon asymptotics.

**(III.4.2) Cross-bar integrated variance.** For nonoverlapping intervals of lengths $H,T_0$, gap $g$,

$$\operatorname{Cov}(I_{0,H},I_{H+g,T_0})=w\mathcal A_H\mathcal A_{T_0}e^{-\kappa g}.$$

Integrate the stationary covariance in III.2.3 over the two intervals. The same method gives overlapping-bar covariance by integrating $we^{-\kappa|s-r|}$ over their rectangle. Also $\operatorname{Cov}(I_H,V_0)=\operatorname{Cov}(I_H,V_H)=w\mathcal A_H$ (II.5.2a).

**(III.4.3) Conditional integral variance and endpoint covariance.** The mild CIR solution and stochastic Fubini yield

$$I_H=E_x[I_H]+\sigma\int_0^H\mathcal A_{H-r}\sqrt{V_r}\,dB_r.$$

Hence, writing $\mu_x(r)=E_x[V_r]$,

$$\operatorname{Var}_x(I_H)=\sigma^2\int_0^H\mathcal A_{H-r}^2\mu_x(r)dr,$$
$$\operatorname{Cov}_x(I_H,V_H)=\sigma^2\int_0^H\mathcal A_{H-r}e^{-\kappa(H-r)}\mu_x(r)dr.$$

These finite one-dimensional integrals can also be integrated elementarily. Using $\int_0^H\mathcal A_ue^{-\kappa u}du=\mathcal A_H^2/2$, $\int_0^H\mathcal A_u^2du=(2\mathcal H_H-\mathcal A_H^2)/(2\kappa)$ and II.4.2's $\mathcal I$,

$$\operatorname{Var}_x(I_H)=w(2\mathcal H_H-\mathcal A_H^2)+2\alpha(x-\theta)\mathcal I_H,\qquad \operatorname{Cov}_x(I_H,V_H)=\kappa w\mathcal A_H^2+2\alpha(x-\theta)e_H\mathcal H_H.$$

Adding $\operatorname{Var}_\pi(E_x[\cdot])$ recovers II.5.2a (checked against quadrature to $4\times10^{-36}$, II×III review). They are not bridge moments conditional on *both* endpoints. For bridge moments use the additive-functional transform in I.10.2 and the integrated-variance bridge IV.10.3 (kernel with $c\to c+h$ divided by $p_\tau$; $h$-derivatives give the bridge moments).

**(III.4.4) All-order integrals.** Replace $c(z)$ by $c(z)+a_I$ in the Riccati system. Differentiation in $a_I$ and terminal arguments generates arbitrary joint cumulants of $I$, $R$, and $V_H$ (II.3–5). At $z=0$ this reduces to the integrated CIR transform. Independent factors add cumulants of their integrated variances.

## 5. Marginal return moments and cumulants

**(III.5.1) Master formula.** The stationary log transform is

$$L_R(z)=mHz+\lambda H(e^{\sigma_J^2z^2/2}-1)-\sum_jk_j\log G_{j,H}(z).$$

Thus $\mathfrak c_n(R)=n![z^n]L_R(z)$. Use the stationary coefficient engine II.7.6 or Riccati recursion II.4. This is an exact finite-duration recipe for every order. In particular (= $n!\times$ II.7.6, canonical there), with $p_{j,n}=[z^n]P_j$ and negative indices zero, $p_{j,0}=0$,

$$\mathfrak c_n(R^{(j)})=-\frac{n!\theta_j}{2}\int_0^H[p_{j,n-2}(t)-p_{j,n-1}(t)+\mathbf1_{n=1}-\mathbf1_{n=2}]dt.$$

For example $\mathfrak c_3=3\theta\int_0^H(p_2-p_1)dt$, $\mathfrak c_4=12\theta\int_0^H(p_3-p_2)dt$ for one factor. Here $p_3$ is obtained from II.7.6 and II.7.3. The cumulants of independent components add; raw moments generally do not.

**(III.5.2) Exact mean and variance.**

$$\boxed{\mu_R=H(m-\tfrac12\sum_j\theta_j),\qquad v_R=H J_2+\sum_j\theta_j[H-(\eta_j-s_j/2)\mathcal H_{j,H}].}$$

Derivation by Itô isometry: write $R^{(j)}=M-I_H/2$, $M=\int_0^H\sqrt VdW$. Then $\operatorname{Var}(M)=\theta H$, $\operatorname{Var}(I_H)=2w\mathcal H_H$, $\operatorname{Cov}(M,I_H)=\eta\theta\mathcal H_H$. The last follows by writing $I_H$ in mild form, using $d[W,B]=\rho dt$, and the fact $M$ has mean zero conditional on $V_0$. Combine to obtain III.5.2, agreeing with II.7.4 (transform derivation there; this is the canonical time-domain derivation).

**(III.5.3) Conditional return mean and variance.** For known $V_0=x$, the factor mean is $-E_x[I_H]/2$. Conditional variance is

$$\operatorname{Var}_x(R^{(j)})=\int_0^H\mu_x(r)[1-\eta\mathcal A_{H-r}+\sigma^2\mathcal A_{H-r}^2/4]dr.$$

Use the mild integral in III.4.3 and the cross Itô isometry. In closed form, with $d_{2,0}=\mathcal A/2-\eta\mathcal B/2+\alpha\mathcal I/4$ from II.4.2,

$$\operatorname{Var}_x(R^{(j)})=\theta\big[H-(\eta-s/2)\mathcal H_H-s\mathcal A_H^2/4\big]+2(x-\theta)\,d_{2,0}(H),$$

i.e. $C_{zz}+xD_{zz}$ at $z=q=0$, so the $x$-slope of the conditional return variance is $D_{zz}(0)=2d_{2,0}$ (checked against the matrix exponential, II×III review). Sum over factors and add $HJ_2$ for conditional return variance given both initial states. This includes leverage and stochastic drift exactly.

**(III.5.4) Statistical summaries.** With $c_n=\mathfrak c_n(R)$, central moments of orders 2,3,4 are $c_2,c_3,c_4+3c_2^2$. Thus skewness $c_3/c_2^{3/2}$ and excess kurtosis $c_4/c_2^2$. Raw moments are generated by II.1.2 (e.g. $E[R^2]=c_2+c_1^2$ and $E[R^4]=c_4+4c_3c_1+3c_2^2+6c_2c_1^2+c_1^4$).

**(III.5.5) Quadratic variation is different.** (I.1.4 is canonical for the QV identity.)

$$E[[X]_{t+H}-[X]_t]=H(\theta_1+\theta_2+J_2).$$

This is not generally $\operatorname{Var}(R_{t,H})$. At short duration $v_R=H(\theta_1+\theta_2+J_2)+O(H^2)$. Conditional on known variance states replace $H\theta_j$ with $E_x[I_{j,H}]$. Do not use expected quadratic variation in a formula requiring exact return variance without stating the approximation.

**(III.5.6) Magnitude and phase.** Center by the mean, $\Phi_c(iu)=e^{-iu\mu_R}\Phi_H(iu)$, and write $\log\Phi_c=\mathsf{Mag}(u)+i\mathsf{Ph}(u)$ on the continuous branch (sans-serif $\mathsf{Mag},\mathsf{Ph}$ to avoid the generator matrix $\mathsf A(z)$ of I.5.1 used in III.14.1). Then

$$\mathsf{Mag}=\sum_j\Re\log\phi_{j,c}-\lambda H(1-e^{-\sigma_J^2u^2/2}),\qquad \mathsf{Ph}=\sum_j\Im\log\phi_{j,c},$$

$$\mathsf{Mag}=-\frac{\mathfrak c_2u^2}{2}+\frac{\mathfrak c_4u^4}{24}-\frac{\mathfrak c_6u^6}{720}+\cdots,\qquad \mathsf{Ph}=-\frac{\mathfrak c_3u^3}{6}+\frac{\mathfrak c_5u^5}{120}-\cdots,$$

where each factor is centered by its own mean $-\theta_jH/2$. The phase is jump-free in population, but its sampling noise still depends on jumps. Zero leverage does not imply zero marginal phase, because the $-V/2$ drift makes the return skewed. The exact directional signature of leverage is the pair asymmetry (I.8.3, III.19.6), which is a different statistic; its lowest cumulant term is $M_{12}-M_{21}=C_L$ (III.9.1).

## 6. Return–variance mixed moments

**(III.6.1) Endpoint-weighted transforms.** From II.5.3,

$$\frac{E[e^{zR}V_{j,0}^n]}{\Phi_H(z)}=(k_j)_n[s_j(1+Q_j)]^n,\quad \frac{E[e^{zR}V_{j,H}^n]}{\Phi_H(z)}=(k_j)_n[s_j(1-P_j)]^n.$$

Here the return is total observed return. Independence cancels the other factor, drift and jumps after normalization. In particular

$$E[e^{zR}(V_{j,0}-\theta_j)]=\theta_j\Phi_H Q_j,\quad E[e^{zR}(V_{j,H}-\theta_j)]=-\theta_j\Phi_H P_j.$$

Use II.5.4's multinomial formula for arbitrary powers of both endpoints. One-line derivation from I.7.2/I.7.3: $F/G=1+Q$ and $-T=s(1-P)$, so $Q$ and $-P$ are the relative shifts of the return-tilted start and end means (I.7.4). In the orthonormal Laguerre basis these are the modal responses $B_n=\sqrt{(k)_n/n!}\,Q^n$, $A_n=\sqrt{(k)_n/n!}\,(-P)^n$ (IV.6.3), i.e. the boundary column/row $F^\ell_{a0}$, $F^\ell_{0b}$ of V.3.1; IV.6.2 gives the finite joint two-endpoint formula. Mixed derivatives at zero produce return–variance moments. These are model-implied latent moments; the variance factors are not observed in our calibration problem.

**(III.6.2) First cross moments.** With $p_1=-(\eta-s/2)\mathcal A_H$, $q_1=-s\mathcal A_H/2$,

$$\operatorname{Cov}(R,V_{j,0})=-\frac{w_j}{2}\mathcal A_{j,H},\quad \operatorname{Cov}(R,V_{j,H})=\theta_j(\eta_j-s_j/2)\mathcal A_{j,H}.$$

The end response contains both leverage and variance drift; even $\rho=0$ does not imply zero return–variance covariance for the specified log-return model. For a future state at gap $g\ge0$ after the return, multiply the end covariance by $e^{-\kappa_jg}$. For a preceding state at gap $g$ before the return, multiply the start covariance by the same decay (by stationary CIR reversibility or its conditional mean in the past direction).

**(III.6.3) Centered return-square cross moments.** Let $U_R=R-\mu_R$. Multiplying the first centered identities by $e^{-\mu_R z}$ and differentiating twice yields

$$\operatorname{Cov}(U_R^2,V_{j,0})=2\theta_jq_{j,2},\qquad \operatorname{Cov}(U_R^2,V_{j,H})=-2\theta_jp_{j,2}.$$

For raw squares add $2\mu_R\operatorname{Cov}(R,V_j)$ to these expressions. For higher powers use Leibniz with the centered marginal transform.

## 7. Lagged return covariance

**(III.7.1) Normalized joint transform.** By I.8.2 (canonical; there $g_0$ for $g$), for $R_A$ over $H$ and $R_B$ over $T_0$ separated by gap $g$,

$$\mathcal R(z,w)=\Psi(z,w)/(\Phi_H(z)\Phi_{T_0}(w))=\prod_j[1+x_{j,g}P_{j,H}(z)Q_{j,T_0}(w)]^{-k_j},$$

where $x_{j,g}=e^{-\kappa_jg}$. $\mathscr L=\log\mathcal R$ contains precisely the mixed joint cumulants. All independent jump and deterministic drift terms cancel for nonoverlapping bars. At overlapping bars this cancellation does not generally hold.

**(III.7.2) Observable covariance.** With the first coefficient formulas of II.7.2,

$$\boxed{\operatorname{Cov}(R_A,R_B)=\sum_j a_j e^{-\kappa_jg},\quad a_j=-\tfrac12\theta_j(\eta_j-s_j/2)\mathcal A_{j,H}\mathcal A_{j,T_0}.}$$

Proof: $M_{11}=\partial_z\partial_w\mathscr L(0,0)=-\sum_jk_jp_{j,1}(H)q_{j,1}(T_0)e^{-\kappa_jg}$. Equivalently, conditional future mean is affine in the end state of the first return. Note that typically negative leverage gives *positive* lagged log-return covariance from the $-V/2$ drift; the magnitude can be tiny. For equal bars at lag $h\ge1$, $g=(h-1)\delta$ and $\operatorname{Corr}(R_t,R_{t+h})=M_{11}/v_R$. For unequal bars use the product of their standard deviations. A scalar stationary return covariance is symmetric in the sign of the lag, even when the joint distribution is time-asymmetric.

## 8. Squared-return and absolute-return dependence

**(III.8.1) Mixed cumulants and centered squares.** Define $M_{ab}=\partial_z^a\partial_w^b\mathscr L(0,0)$, $a,b\ge1$. Write $U=R_A-\mu_A$, $V=R_B-\mu_B$. Then

$$\operatorname{Cov}(U^2,V)=M_{21},\quad\operatorname{Cov}(U,V^2)=M_{12},\quad\boxed{\operatorname{Cov}(U^2,V^2)=M_{22}+2M_{11}^2.}$$

These follow from the joint moment–cumulant partition formula (or differentiating $\Psi$).

**Connection (→ II.8.5):** because the centered marginals have no linear term, $\operatorname{Cov}(U^2,V^2)=\partial_z^2\partial_w^2\mathcal R(0,0)$ exactly. It is a *ratio* statistic, not a log statistic, which is why it carries the cross-factor mode $\kappa_1+\kappa_2$ (III.8.2; the $C_{11}$ term of III.10.3).

For raw squares,

$$\operatorname{Cov}(R_A^2,R_B^2)=M_{22}+2M_{11}^2+2\mu_B M_{21}+2\mu_A M_{12}+4\mu_A\mu_B M_{11}.$$

$\operatorname{Var}(U^2)=\mathfrak c_4(U)+2\mathfrak c_2(U)^2$; for raw squares add $4\mu\mathfrak c_3+4\mu^2\mathfrak c_2$. Divide covariance by the corresponding standard deviations for correlation. Even when jumps cancel from $M_{ab}$, they contribute to marginal variances and hence to correlations.

**(III.8.2) Harmonic structure.** (= II.8.4, canonical there, with $x_j\to x_{j,g}$; restated in III.13.1.) By II.8.4, for a fixed pair of durations let $a_j=-k_jp_1q_1$, $b_j=-2k_jp_2q_1$, $c_j=-2k_jp_1q_2$ (amplitudes, not Riccati coefficients). Then

$$M_{21}=\sum_jb_jx_{j,g},\quad M_{12}=\sum_jc_jx_{j,g},\quad M_{22}=\sum_j[-4k_jp_2q_2x_{j,g}+2k_jp_1^2q_1^2x_{j,g}^2].$$

The square $M_{11}^2$ introduces the cross-factor decay $\kappa_1+\kappa_2$. Thus centered squared-return covariance is not exactly a sum of only two exponentials, unlike integrated-variance covariance. Mode counts, stated both ways: the joint cumulant $M_{22}$ has only the four rates $\kappa_j,2\kappa_j$; $\operatorname{Cov}(U^2,V^2)=M_{22}+2M_{11}^2$ (and $\operatorname{Cov}(R_A^2,R_B^2)$) has five, the extra one $\kappa_1+\kappa_2$ carried by $2M_{11}^2$ (II.8.5). IV.7.2's "at most five rates" for squared-vs-squared features refers to the covariance, not to $M_{22}$.

**(III.8.3) Absolute values via Fourier identities.** For real $r$, $|r|=(2/\pi)\int_0^\infty(1-\cos ur)du/u^2$. With finite second moments, this gives

$$E|R|=\frac2\pi\int_0^\infty\frac{1-\Re\Phi(iu)}{u^2}du,$$
$$\operatorname{Cov}(|R_A|,|R_B|)=\frac4{\pi^2}\int_0^\infty\int_0^\infty\frac{\operatorname{Cov}(\cos(uR_A),\cos(vR_B))}{u^2v^2}du\,dv,$$

where the cosine product expectation is $\tfrac12\Re[\Psi(iu,iv)+\Psi(iu,-iv)]$. These formulas also apply to centered returns after including the corresponding phase. Absolute-return correlation uses $\operatorname{Var}(|R|)=E[R^2]-(E|R|)^2$. Unlike polynomial moments these integrals require numerical quadrature or density inversion. The covariance integral is understood via limits of truncated integrals (absolute integrability follows here from the finite product absolute moment and the nonnegative $1-\cos$ representation).

**Connection (→ IV.7.1, IV.6.3):** the double integral collapses to one-dimensional integrals computed once for all gaps. Since $E[\ell_a]=0$ for $a\ne0$,
$$\operatorname{Cov}(|R_A|,|R_B|)=\sum_{a\ne0}a_ab_ae^{-\nu_ag},\quad a_a=-\frac2\pi\int_0^\infty\frac{\Re[\Phi_H(iu)A_a(iu)]}{u^2}du,\quad b_a=-\frac2\pi\int_0^\infty\frac{\Re[\Phi_{T_0}(iu)B_a(iu)]}{u^2}du,$$
with $A_a,B_a$ the modal responses of IV.6.3 (integrable at $u\to0$ because $A_1,B_1=O(u)$ with real first coefficients). This also gives the full lag shape and, by IV.7.1, a truncation bound. (Algebra confirmed; quadrature not yet run.)

## 9. Leverage correlations and directional asymmetry

**(III.9.1) Observable directional moments.** A common observable leverage statistic is $\operatorname{Corr}(R_A,(R_B-\mu_B)^2)$, whose numerator is $M_{12}$. The reverse statistic has numerator $M_{21}$. The respective denominators use III.5 and III.8. Their difference probes time asymmetry, not solely $\rho$. For identical-duration bars a time-reversible return sequence would have $M_{12}=M_{21}$, but equality of this pair does not prove reversibility.

**Connection (→ I.7.4, III.19.2, IV.B.2):** for equal bars, I.7.4 gives $p_1=\chi q_1$, $p_2=\chi q_2+(1+\chi)q_1$, hence $p_2q_1-p_1q_2=(1+\chi)q_1^2$ and exactly
$$M_{12}-M_{21}=C_L(g)=\sum_j\theta_j\eta_j\mathcal A_{j,\delta}^2e^{-\kappa_jg}\quad\text{(III.19.e2, canonical there)}.$$
The $2\kappa_j$ harmonics cancel, so it has exactly two modes; it is linear in $\theta_j$ at fixed $(\kappa,s,\eta)$ (III.16.5); with distinct speeds it vanishes at all gaps iff every $\theta_j\eta_j=0$, i.e. $\rho_j=0$ (the cumulant shadow of I.8.3). It is the lowest Taylor term of the log-asymmetry $\mathscr A_g$ (III.19.e8). With III.7.2, $M_{21}-M_{12}-2M_{11}=-\tfrac12\sum_jw_j\mathcal A_{j,\delta}^2e^{-\kappa_jg}=-\tfrac12\operatorname{Cov}(I_A,I_B)$ (III.4.2), i.e. $-\tfrac12C_V$ (III.19.e1): an observable return-cumulant combination equal to a latent integrated-variance covariance (confirmed to $10^{-38}$, I×III review). IV.B.7.2–7.3 restate this paragraph's prose.

**(III.9.2) One-sided arbitrary-frequency covariances.** (= II.8.2; canonical here for the statistical form, restated as IV.B.1.2 with $(w,T_0)\to(v,T)$ and IV.B's $F,G$ letters swapped relative to III.9.2a/9.3a.) At nonzero marginal transforms,

$$\frac{\operatorname{Cov}(e^{zR_A},R_B)}{\Phi_H(z)}=\mathscr L_w(z,0)=-\sum_jk_jq_{j,1}(T_0)P_{j,H}(z)x_{j,g},$$
$$\frac{\operatorname{Cov}(R_A,e^{wR_B})}{\Phi_{T_0}(w)}=\mathscr L_z(0,w)=-\sum_jk_jp_{j,1}(H)Q_{j,T_0}(w)x_{j,g}.$$

Covariance here is **bilinear**, without complex conjugation. Real and imaginary parts give ordinary covariances with cosine and sine. Either normalized or unnormalized form has exactly two decay modes (general statement for a linear leg against any feature: IV.7.2), although the unnormalized form avoids division by noisy empirical characteristic functions. Observed forward and reverse responses need not be the same strength; use both in estimation.

**(III.9.2a) Mixed CF–square covariance and its connected form.** Let $\mathcal G(z)=\operatorname{Cov}(e^{zR_A},R_B)/\Phi_H(z)=\mathscr L_w(z,0)$ and $\mathcal S(z)=\operatorname{Cov}(e^{zR_A},(R_B-\mu_B)^2)$. Differentiating twice in $w$ gives

$$\frac{\mathcal S(z)}{\Phi_H(z)}=\partial_w^2\mathscr L(z,0)+\mathcal G(z)^2,$$

$$\boxed{\mathcal C(z):=\frac{\mathcal S(z)}{\Phi_H(z)}-\mathcal G(z)^2=-2\sum_jk_jq_{j,2}(T_0)P_{j,H}(z)x_{j,g}+\sum_jk_jq_{j,1}(T_0)^2P_{j,H}(z)^2x_{j,g}^2.}$$

(II.8.3a gives the general order.) The square $\mathcal G^2$ brings in the cross-factor mode $e^{-(\kappa_1+\kappa_2)g}$. The connected statistic $\mathcal C$ has only the modes $\kappa_j$ and $2\kappa_j$. At fixed $(\kappa_j,s_j,\eta_j)$ it is exactly linear in $(\theta_1,\theta_2)$ with *all* its modes, whereas $\mathcal S/\Phi$ is linear only to leading mode. At $z=0$ the same subtraction turns $\operatorname{Cov}(U^2,V^2)$ into $M_{22}$ (III.8.1). Empirical plug-in subtraction adds bias and covariance terms, which must enter III.16.4. (Canonical here; restated as IV.B.4.1, where $\mathscr C=h_2/\mu-(h_1/\mu)^2-v_B$.)

**Connection (→ IV.B.4.2):** the linear-in-$\theta$ structure implies the finite-frequency shape inversion $k_j=f_j(z)^2/c^{(2)}_j(z)$ from the separated $x_{j,g}$ and $x_{j,g}^2$ residues; as $z\to0$, $f_j\sim a_jz$, $c^{(2)}_j\sim(a_j^2/k_j)z^2$, recovering III.13.1's $d_j=2a_j^2/k_j$. It survives $\chi_j=0$ because $P(z)\ne0$ at finite $z$.

**(III.9.3) Directional residue inversion.** For equal durations let the modal amplitudes in III.9.2 be $f_j(z)=-k_jq_{j,1}P_j(z)$ and $g_j(z)=-k_jp_{j,1}Q_j(z)$. Since $p_{j,1}=\chi_jq_{j,1}$ and $(1-z)P=(\chi+z)Q$,

$$\boxed{z\,g_j(z)=\chi_j[(1-z)f_j(z)-g_j(z)].}$$

Recover $\chi_j$ from this linear relation wherever the coefficient is nonzero; fit across frequencies rather than dividing noisy quantities pointwise. This identity uses separated, **normalized** residues with the same durations and common argument. It is not a statement that the two time-directional projection functions are identical. It is the $w$-linear part of I.8.3: differentiating I.8.3 in $w$ at $0$ gives $(1-z)[P(z)q_1-p_1Q(z)]=(\chi+1)zQ(z)q_1$, which with $p_1=\chi q_1$ is the box. IV.B.3 is the canonical unequal-duration generalization (matched phase duration $H$, linear anchor $T$): its divided response $B=[(1-z)F-G]/z$ is start-only and survives $\chi_j=0$. IV.6.4 extends the ratio to all modes, $A_n/B_n=[-(\chi+z)/(1-z)]^n$, so the second-harmonic ($x_{j,g}^2$) residue ratio is the square of the fundamental one: an over-identifying constraint any two-mode $\chi$ fit should impose (identity confirmed; practical value unverified).

**(III.9.3a) Shape-aligned two-channel shift matrix.** Take equal durations, write $\mathcal F(z)=\operatorname{Cov}(R_A,e^{zR_B})$ and $\mathcal G^{\rm rev}(z)=\operatorname{Cov}(e^{zR_A},R_B)$ (unnormalized), and use the same argument $z$ in both. Set $\mathcal E=(1-z)\mathcal G^{\rm rev}-\mathcal F$ and $\varpi_j=z\Phi_\delta(z)\theta_j\mathcal A_{j,\delta}Q_j(z)/2$. Since $-k_jq_{j,1}=\theta_j\mathcal A_{j,\delta}/2$ and $(1-z)P=(\chi+z)Q$,

$$\begin{pmatrix}\mathcal E\\ z\mathcal F\end{pmatrix}_{\!\ell}=\underbrace{\begin{pmatrix}1&1\\\chi_1&\chi_2\end{pmatrix}}_{S}\operatorname{diag}(x_1^\ell,x_2^\ell)\begin{pmatrix}\varpi_1\\\varpi_2\end{pmatrix},\qquad \mathbf Y_{\ell+d}=S\operatorname{diag}(x_1^d,x_2^d)S^{-1}\mathbf Y_\ell.$$

The eigenvalues of the lag-$d$ transfer matrix give $\kappa_j=-\log(x_j^d)/(d\delta)$. Its eigenvectors $(1,\chi_j)^\top$ give the shape ratios directly. This requires $\chi_1\ne\chi_2$ and enough independent lags or frequencies to estimate the $2\times2$ map. The eigenvalue gap $x_1^d-x_2^d$ is largest at $d\delta=d_g^*=\log(\kappa_2/\kappa_1)/(\kappa_2-\kappa_1)$ (III.19.e6, §III.19.4); at $\kappa=(3,35)$/yr, daily bars, $d\approx19$ bars. $\mathcal E=z\Phi_\delta B_{\delta,\delta,g}$ and $\varpi_j=z\Phi_\delta B_j$ in IV.B.3's notation, so the eigenvectors $(1,\chi_j)$ are IV.B.3's modal pairs $(B_j,G_j)$. In the earlier daily simulations the reverse channel was far weaker than the forward one, so this exact algebra was not a reliable estimator on its own (VI).

## 10. General covariance and correlation identities

**(III.10.1) Joint moments from marginal and mixed cumulants.** For any integers $a,b\ge0$,

$$E[R_A^aR_B^b]=a!b![z^aw^b]\{\Phi_H(z)\Phi_{T_0}(w)e^{\mathscr L(z,w)}\}.$$

Subtract the product of marginal moments for covariance. For multiple returns use I.9.2 and differentiate its chronological matrix product; overlapping returns can first be split into disjoint subintervals with summed transform arguments. This handles moments of arbitrary polynomials or products, including aggregated returns.

**(III.10.2) Bounded observable features.** For real-valued functions $f,g$ with finite second moments,

$$\operatorname{Cov}(f(R_A),g(R_B))=\iint f(r)g(s)[p_{A,B}(r,s)-p_A(r)p_B(s)]dr\,ds$$

when densities exist, or use the corresponding measure integral. For Fourier-representable features use the inverse transform of $\Psi-\Phi_H\Phi_{T_0}$. Complex Hermitian covariance of $e^{iuR_A},e^{ivR_B}$ is $\Psi(iu,-iv)-\Phi_H(iu)\Phi_{T_0}(-iv)$; the nonconjugated covariance uses $+iv$. For equal bars and equal frequency, the conjugate covariance $c_g(u)=\Psi(-iu,iu)-|\Phi(iu)|^2$ and the pseudo-covariance $p_g(u)=\Psi(iu,iu)-\Phi(iu)^2$ satisfy

$$\mathcal R(-iu,iu)=1+c_g(u)/|\Phi(iu)|^2,\qquad \mathcal R(iu,iu)=1+p_g(u)/\Phi(iu)^2.$$

These normalized forms cancel jumps. The complex Pearson autocorrelation $c_g/(1-|\Phi|^2)$ does not, because its denominator is a marginal variance that includes jumps. Bin indicators yield transition-like observable covariance matrices; they are not latent CIR transition matrices. Empirical quantile bins require accounting for estimated boundaries if used for inference.

**(III.10.3) Ratio expansion versus log expansion.** Where $|P_jQ_jx_{j,g}|<1$,

$$\mathcal R-1=\sum_{(n,m)\ne(0,0)}C_{nm}(z,w)e^{-(n\kappa_1+m\kappa_2)g},$$
$$C_{nm}=\frac{(k_1)_n(k_2)_m}{n!m!}[-P_1(z)Q_1(w)]^n[-P_2(z)Q_2(w)]^m.$$

(I.8.4 is canonical for both the ratio and log expansions; this section keeps the ratio-specific relations.) For positive gaps sufficiently large the condition holds for fixed finite arguments away from singularities. At other arguments use analytic continuation or the original product. On the Fourier axis no gap restriction is needed: Bessel's inequality for the modal responses (IV.6.3, IV.7.1) gives $|\phi(iu)|^2(1-|P(iu)|^2)^{-k}\le1$, hence $|P(iu)|,|Q(iu)|<1$ and the series converges absolutely for all $g\ge0$, $z,w\in i\mathbb R$ (checked numerically, III×IV review; consistent with $\Pi_j^-\to-1$ only as $u\to\infty$ in III.14.4). The same bound is a free acceptance test for III.16 implementations. The logarithm instead has only separate single-factor harmonics $n\kappa_j$. For isolated distinct rates,

$$C_{20}=\frac{k_1+1}{2k_1}C_{10}^2,\quad C_{02}=\frac{k_2+1}{2k_2}C_{01}^2,\quad C_{11}=C_{10}C_{01}.$$

Thus $k_1=C_{10}^2/(2C_{20}-C_{10}^2)$, and similarly for factor 2. This identity is pointwise in $(z,w)$ for the normalized ratio, not a generic formula for amplitudes extracted from arbitrary nonlinear features. If rates collide the measured amplitude is a sum; the individual term must be isolated using structural constraints. IV.7.3 derives this expansion as the modal sum $\sum_aA_a(z)B_a(w)e^{-\nu_ag}$ (canonical for the derivation). Equivalently $C_a(z,w)=F^\ell_{a0}(z)B_a(w)$, $a=(n,m)$, with $F^\ell$ and $B_a$ from V.3.1 and V.3.3, so $C_{20}=\frac{k+1}{2k}C_{10}^2$ is just $(k)_2/(2!\,k^2)$. Summed over gaps with III.16.4's geometric factor these coefficients give IV.A.4.2. The *log*-transform modes satisfy the cleaner relations of I.8.4 ($A_{j,n}=A_{j,1}^n/(nk_j^{n-1})$, $k_j=A_{j,1}^2/(2A_{j,2})$). Do not mix log and ratio coefficients in one inversion.

**(III.10.4) Rank-one frequency structure of log modes.** On a grid of arguments $(z_a,w_b)$, I.8.4's first log-mode amplitude $A_{j,1}=-k_jP_jQ_j$ of factor $j$ is the matrix (bold $\mathbf A_j$, not the generator $\mathsf A(z)$)

$$\mathbf A_j=-k_j\,\mathbf P_j\mathbf Q_j^\top,\qquad (\mathbf P_j)_a=P_j(z_a),\ (\mathbf Q_j)_b=Q_j(w_b).$$

It has complex rank at most one, so all its $2\times2$ minors vanish (no conjugation is involved). Higher modes are elementwise powers, $\mathbf A_{j,n}=\mathbf A_j^{\circ n}/(nk_j^{n-1})$ (I.8.4; the $(z,w)$-coefficient form is the $(-1)^nx_j^nP^nQ^n/n$ term of II.8.3). In exact arithmetic, nonzero first-mode ratios recover $\mathbf P_j$ and $\mathbf Q_j$ up to reciprocal scaling, and that scaling is fixed by I.7.4 and the Taylor coefficients of II.7.2. This is a consistency diagnostic, or a low-rank fitting constraint that replaces independent per-frequency amplitudes. It cannot create information that the data lack, and it has not yet been validated as an estimator.

## 11. Exponential decay and recurrence relations

**(III.11.1) Fundamental recurrence.** For equal spacing, $g=\ell\delta$, let $y_\ell=a_1x_1^\ell+a_2x_2^\ell$, $x_j=e^{-\kappa_j\delta}$. Then

$$\boxed{y_{\ell+2}=S_xy_{\ell+1}-H_xy_\ell,\qquad S_x=x_1+x_2,\quad H_x=x_1x_2.}$$

Proof: each $x_j$ satisfies $x_j^2-S_x x_j+H_x=0$. This applies to $M_{11},M_{21},M_{12}$ and either one-sided arbitrary-frequency sequence of III.9.2. The roots are shared across frequencies and durations (provided the gap increments remain the same), even when their amplitudes vary or vanish. For gap step $d_g$ instead of $\delta$, use $x_j=e^{-\kappa_j d_g}$. The root separation $x_1-x_2$ is largest at $d_g=d_g^*=\log(\kappa_2/\kappa_1)/(\kappa_2-\kappa_1)$ (III.19.e6).

**(III.11.2) Higher-order recurrence.** For a finite sum of $r$ distinct modes $y_\ell=\sum_{j=1}^r a_j x_j^\ell$, the annihilating polynomial $p(X)=\prod_{j=1}^r(X-x_j)=\sum_{i=0}^r c_i X^i$ gives $\sum_{i=0}^r c_i y_{\ell+i}=0$. In particular $M_{ab}$ has at most $2\min(a,b)$ distinct modes, using II.8.3. The infinite ratio series III.10.3 generally does not obey a finite exact recurrence. A low-rank approximation to it is justified only after checking discarded modes.

In operator form, let $T_d$ shift the gap by $d$ bars. Any polynomial $p(T_d)$ multiplies each mode $x_j^{n\ell}$ of the log dependence by $p(x_j^{nd})$. In particular $(T_d-x_1^d)(T_d-x_2^d)$ annihilates both fundamentals and leaves each higher mode multiplied by $(x_j^{nd}-x_1^d)(x_j^{nd}-x_2^d)$. When $2\kappa_1=\kappa_2$ it also annihilates the slow second mode. Combined with II.8.3, this gives exact finite annihilators for connected mixed cumulants of any order. Higher-order annihilation amplifies noise.

**(III.11.3) Lag windows preserve the shift.** For averages over the gap block $\ell\in\{a,\dots,b\}$,

$$W_{a:b}(x)=\frac1{b-a+1}\sum_{\ell=a}^bx^\ell=x^a\frac{1-x^{b-a+1}}{(b-a+1)(1-x)},\qquad W_{a+d:b+d}(x)=x^dW_{a:b}(x).$$

So a windowed two-mode statistic $\sum_ja_jW_{a:b}(x_j)$ obeys the same recurrences as single lags, with every window shifted as a block. The same holds for any fixed linear weights and for every higher mode (replace $x$ by $x^n$ or $x_1^nx_2^m$). Evaluate $1-x$ near $x=1$ with `expm1` or sum directly. Windows used in past experiments were dyadic (1–2, 3–4, 5–8, …, 97–128 bars); they are not proven optimal. The 03a supplement's 12-lag grid (§III.19.4) is the analogous hand-chosen gap list.

**Model-derived window and gap rule.** (Gaps in bars here; $g=\ell\delta$ in years.)
- *Where the signal is.* The log-rate sensitivity of mode $n$ of factor $j$ at gap $\ell$ is $n\kappa_j\ell\delta\,e^{-n\kappa_j\ell\delta}$: the persistence-only derivative of II.9.3b, and the single-lag case of $J_j$ in III.12.5 (= §III.19.4's $|A|\kappa ge^{-\kappa g}$). It peaks at $\ell\approx1/(n\kappa_j\delta)$ bars (modes $x_j^{n\ell}$, II.8.3a; with $k,s$ fixed the persistence-only peak is at $g\approx1/\kappa-\delta$, i.e. start-to-start lag $\approx1/\kappa$). In $u=\log(n\kappa\ell\delta)$ it is $\exp(u-e^u)$, whose shape does not depend on $\kappa$: changing $\kappa$ only translates it in $\log\ell$. Log-spaced (dyadic) windows are therefore the natural *scale-equivariant* design when $\kappa$ is unknown. For a pilot range they should span about $1/(2\kappa_2\delta)$ to $1/(\kappa_1\delta)$ bars.
- *Optimal weights.* A window is a linear compression of lag statistics, so it cannot add information (IV.A.6.3). For target direction $v$ the information-optimal lag weights are $c^*\propto\Omega^{-1}Dv$ (IV.A.6.2), profiled over amplitudes and the other mode (IV.A.7.1, IV.A.8.3a). With the amplitudes profiled, the weight for $\log\kappa_j$ is the residual of $\ell x_j^\ell$ after projection on $\{x_1^\ell,x_2^\ell\}$. III.12.4 then gives the GLS isolators within the chosen windows.
- *D-optimal four-gap design (white-noise idealization).* Consider the white-noise two-exponential model with unknown amplitudes and $\log\kappa_j$. Its D-optimal four-point gap design is amplitude-invariant and equal-weight. It is globally optimal by the Kiefer–Wolfowitz equivalence theorem: the maximum of $d(g)$ is $4$, attained at the support. For $\kappa=(3,35)$/yr, daily bars, the support is $0,\,6.5,\,28.7,\,116.7$ bars; for $\kappa=(2,20)$ it is $0,\,11.2,\,48.2,\,182.0$. In units of $1/\kappa_1$, as a function of $r=\kappa_2/\kappa_1$:

  | $r$ | support $\cdot\,\kappa_1$ |
  |---|---|
  | 4 | 0, .19, .73, 2.0 |
  | 12 | 0, .076, .334, 1.38 |
  | 40 | 0, .024, .133, 1.14 |

  For large $r$ the inner node is $\approx0.9/\kappa_2$ and the middle one $\approx3.8$–$4/\kappa_2$; the outer node tends to $(1/\kappa_1)(1+O(1/r))$. The optimal lag weights for $\log\kappa_j$ (rows of $M^{-1}F^\top$) change sign three times. The 03a 12-lag grid $0,1,2,4,7,10,19,35,60,84,120,168$ has D-efficiency $\approx0.81$ relative to this design. Closed-form information sums: $\sum_gy^g=1/(1-y)$, $\sum_ggy^g=y/(1-y)^2$, $\sum_gg^2y^g=y(1+y)/(1-y)^3$ with $y=x_ix_j$. The real long-run covariance $\Omega$ of IV.A.3–4 changes the weights.
- *The benchmark gap grid is an oracle.* The gaps $\{7,19,42,84\}$ bars of IV.A.11 and IV.B.12.2 are $1/\kappa_2$, $d_g^*$ (III.19.e6), $1/(2\kappa_1)$ and $1/\kappa_1$ evaluated at the *generating* $\kappa=(3,35)$, daily bars. They are model landmarks, not neutral choices; in practice evaluate them at a pilot.
- *Window-free alternative.* The conditional estimating equations of III.17.2 and V.14 need no lag windows, because lag information enters through the posterior. For unconditional windows, the exact multi-mode design comes from V.3.1 and V.14.1 (III.12.3).

## 12. Prony, Hankel and matrix-pencil identification

**(III.12.1) Exact two-exponential inversion.** Given $y_0,y_1,y_2,y_3$, define $\mathcal D=y_0y_2-y_1^2$. If $\mathcal D\ne0$,

$$\boxed{S_x=\frac{y_0y_3-y_1y_2}{\mathcal D},\quad H_x=\frac{y_1y_3-y_2^2}{\mathcal D}.}$$

The roots of $X^2-S_xX+H_x=0$ determine $\kappa_j=-\log(x_j)/\delta$. Label $x_1>x_2$ so $\kappa_1<\kappa_2$. Solve amplitudes by

$$a_1=\frac{y_1-x_2y_0}{x_1-x_2},\qquad a_2=\frac{x_1y_0-y_1}{x_1-x_2}.$$

The determinant is $\mathcal D=a_1a_2(x_1-x_2)^2$ (bilinear even for complex sequences). It explains both coalescing-root and vanishing-amplitude instability. Applied to $C_V$ (III.19.e1), whose amplitudes $w_j\mathcal A_j^2$ are strictly positive, $\mathcal D=w_1w_2\mathcal A_1^2\mathcal A_2^2(x_1-x_2)^2>0$, so no vanishing-amplitude branch exists. The inversion is exact for population inputs; empirical roots may be complex or outside $(0,1)$ and must not be interpreted as CIR speeds without a constrained fit.

**(III.12.2) Common-root variable projection.** For several sequences $y_{\ell,f}$ (frequencies, directional responses, horizons, or cumulants), fit

$$\min_{0<x_2<x_1<1,\,a_{jf}}\sum_{\ell,f}v_{\ell,f}|y_{\ell,f}-a_{1f}x_1^\ell-a_{2f}x_2^\ell|^2.$$

For fixed roots, amplitudes are linear least-squares coefficients. Profile them out to leave a two-dimensional nonlinear search. A full covariance weighting may couple frequencies/lags; in that case solve a joint generalized least-squares linear problem for amplitudes. Noise shared across the empirical statistics should not be mistaken for independent observations. This is a structural initializer, not an efficient likelihood estimator by default. The exact weight is the long-run covariance of IV.A.3–4 (III.16.4).

**(III.12.3) Block Hankel pencil.** For real feature vectors of the earlier/later return, let $C_\ell$ be the later-versus-earlier cross-covariance matrix. In a finite separable modal model $C_\ell=\sum_{j=1}^r b_j a_j^\top x_j^\ell$, form block matrices $\mathcal H_0=(C_{i+j})_{i,j=0}^{p-1}$ and $\mathcal H_1=(C_{i+j+1})_{i,j=0}^{p-1}$. If the left and right stacked modal loadings have full column rank $r$, then $\mathcal H_0=\mathcal O\mathcal C$, $\mathcal H_1=\mathcal O\operatorname{diag}(x_j)\mathcal C$. With rank-$r$ SVD $\mathcal H_0=U\Sigma V^\top$,

$$K_r=U^\top\mathcal H_1V\Sigma^{-1}$$

is similar to $\operatorname{diag}(x_j)$ and has the desired eigenvalues. Proof: $U^\top\mathcal O$ and $\mathcal C V$ are invertible and their product equals $\Sigma$. For complex data use conjugate transposes in the SVD projections. General return-feature matrices have infinitely many spectral harmonics; truncation to rank 2 is not exact in general. Exceptions: if either side uses polynomial features of degree $\le d$, $C_\ell$ has exactly the modes $1\le|a|\le d$ (IV.7.2): exactly rank 2 for linear features, at most 5 for quadratic. So the $r=2$ pencil is exact for one linear leg, or for IV.B.6.1's one-linear-leg features (IV.B.1.1, IV.B.6.3). Only bounded features (CF, bins, $|R|$) need truncation, and IV.7.1 bounds the truncation error. The second slow-factor harmonic can decay more slowly than the fast fundamental (iff $2\kappa_1<\kappa_2$; IV.5.2, IV.7.4 for rate ordering). Laguerre mode separability and feature projections: IV.7.1, IV.7.4 (modal structure), IV.8.3–8.4 (whitening, mode suppression). Exact loadings for any features are $\operatorname{Cov}(f(R_A),g(R_B))=\sum_{a\ne0}(M_f)_{a0}e^{-\nu_ag}(M_g)_{0a}$ with $M_f$ from V.14.1 (V.3.1 observation matrix); their magnitudes set the effective rank $r$ and the minimum useful lag. For a model-native dictionary use IV.B.6.1's oracle features. Numerical rank choice, whitening, regularization and stability across lag windows should be tested, not chosen by the generating parameters.

**(III.12.4) Optimal isolation with known rates.** Stack window or lag statistics as $Y=XB+\varepsilon$ with $X_{ij}=W_i(x_j)$ and positive-definite noise covariance $\Sigma$ (use real/imaginary stacking for complex channels; for window statistics $\Sigma=C_{\rm win}^\top\Omega C_{\rm win}$ with $\Omega$ the exact long-run covariance of IV.A.3–4). The linear isolators $L$ with $LX=I$ that minimize variance are

$$L=(X^\top\Sigma^{-1}X)^{-1}X^\top\Sigma^{-1},\qquad \widehat B=LY,\qquad \operatorname{Var}(\widehat B)=(X^\top\Sigma^{-1}X)^{-1}.$$

This is BLUE for the assumed linear model with the true $\Sigma$. Minimum variance among linear unbiased isolators is not minimum total MSE once $X$ is built from estimated rates. A two-point isolator $Z=x_1^d\widehat C_\ell-\widehat C_{\ell+d}$ (fast mode) has

$$\operatorname{Var}(Z)=x_1^{2d}\operatorname{Var}(\widehat C_\ell)+\operatorname{Var}(\widehat C_{\ell+d})-2x_1^d\Re\operatorname{Cov}(\widehat C_\ell,\widehat C_{\ell+d}),$$

and the fast-mode signal-to-noise ratio is $x_2^{2\ell}(x_1^d-x_2^d)^2|a_2|^2/\operatorname{Var}(Z)$. The step $d_g^*$ (III.19.e6, §III.19.4) maximizes only the numerator factor. The full SNR, including the covariance term, can be maximized over $(\ell,d)$ with $\operatorname{Cov}(\widehat C_\ell,\widehat C_{\ell+d})$ from IV.A.3.1/IV.A.4.2. $L$ is IV.A.7's contrast-optimal influence vector $c=\Omega^{-1}DI^{-1}a$ with $D\to X$, $a\to e_i$ (same Gauss–Markov argument).

**(III.12.5) Robustness to estimated rates.** For window responses, $\partial_{\log\kappa_j}W_{a:b}(x_j)=-\kappa_j\delta(b-a+1)^{-1}\sum_{\ell=a}^b\ell x_j^\ell=:J_j$. A relative rate error $\varepsilon_j$ leaks $a_jw^\top J_j\varepsilon_j$ into an isolated mode with weights $w$. ($J_j$ is the window average of II.9.3b's persistence-only derivative; its single-lag case is the §III.19.4 sensitivity. Here $w$ are isolator weights and $D$ below is a local design matrix, not III.17.1's Jacobian. If amplitudes are structural rather than free, the $P_\xi,Q_\xi$ terms of II.8.6 should also enter $B_\kappa$ (unverified).)

- *Hard robustness*: also impose $D^\top w_i=e_i$ with $D=[X,J_1,J_2]$ (zero leakage to first order). The leakage becomes quadratic, but the variance can grow severely.
- *Soft robustness*: with pilot log-rate covariance $V_\kappa$ and $B_\kappa=[a_1J_1,a_2J_2]$, replace $\Sigma$ by
$$\Sigma_{\rm eff}=\Sigma+B_\kappa V_\kappa B_\kappa^\top+CB_\kappa^\top+B_\kappa C^\top,\qquad C=\operatorname{Cov}(\varepsilon_Y,\varepsilon_\kappa),$$
  and use $L_\tau=(X^\top\Sigma_{\rm eff}^{-1}X)^{-1}X^\top\Sigma_{\rm eff}^{-1}$. A separate pilot sample makes $C=0$. As $V_\kappa\to0$ this recovers ordinary GLS; as $V_\kappa$ grows it tends to hard robustness where that is feasible. Proof sketch (with $C=0$): by Woodbury, $X^\top\Sigma_{\rm eff}^{-1}X=X^\top\Sigma^{-1}X-X^\top\Sigma^{-1}B_\kappa(V_\kappa^{-1}+B_\kappa^\top\Sigma^{-1}B_\kappa)^{-1}B_\kappa^\top\Sigma^{-1}X$, the Schur complement (IV.A.7.1, III.17.5) of the joint information with prior nuisance information $V_\kappa^{-1}$ added.

In earlier experiments the hard constraints usually worsened total error, while the soft weights helped modestly (VI).

## 13. Direct algebraic parameter inversion

**(III.13.1) Fundamental and second-harmonic amplitudes.** Here take equal bar durations $\delta$; define $a_j,b_j,c_j$ as in III.8.2. Recover $x_j$ and $a_j$ from $M_{11}(\ell)$ by III.12.1, then solve the two-column linear systems for $b_j$ from $M_{21}$ and $c_j$ from $M_{12}$. Assume both $a_j\ne0$. (Rates are better recovered from $C_V$, III.19.e1, whose amplitudes are strictly positive, so III.12.1's determinant cannot vanish through an amplitude.) The exact identity (factored form of II.8.4, canonical there; here $d_j$ is an amplitude, not the discriminant $d$ of III.14)

$$M_{22}(\ell)=\sum_j[(b_jc_j/a_j)x_j^\ell+d_j x_j^{2\ell}],\qquad d_j=2a_j^2/k_j$$

implies that after subtracting the known fundamental terms one can solve for $d_j$ using two distinct second-harmonic bases $x_1^2,x_2^2$. For example, two gaps $\ell=0,1$ suffice in exact arithmetic. A collision $x_2=x_1^2$ does not obstruct this subtraction when fundamental amplitudes are independently known; it does obstruct blindly separating the combined modes of $M_{22}$ alone. Then

$$\boxed{k_j=2a_j^2/d_j.}$$

**Connection (→ I.8.4):** this is I.8.4's log-mode relation $k_j=A_{j,1}^2/(2A_{j,2})$ evaluated on the lowest nonvanishing mixed Taylor coefficients ($a_j$ is the $x_{j,g}$ coefficient of $M_{11}$, $d_j$ the $x_{j,g}^2$ coefficient of $M_{22}$). The same ratio can be formed at any common $(z,w)$, including CF arguments (III.10.4). That avoids the small fourth-order cumulants of III.13.3; IV.B.4.2 is the finite-frequency version from the connected row, and IV.B.4.4 gives the general $\binom{2r}{r}$ harmonic form, which reduces to this box at $r=1$. IV.B.2.2 extends the $C_V/C_L$ combinations to unequal durations $H\ne T$ through the swapped measurement $M_{12}^{T,H}$.

**(III.13.2) Scale and leverage inversion.** Work factor by factor; write $a,b_c,c_c$ for its three amplitudes (subscripts distinguish them from the Riccati coefficients). Let $\varrho_p=b_c/(2a)$ and $\varrho_q=c_c/(2a)$, so $\varrho_p=p_2/p_1$, $\varrho_q=q_2/q_1$ (renamed from $U,V$ to avoid the variance $V$). From II.7.2,

$$\varrho_q=-1+(\eta-s)\mathcal B_\delta/\mathcal A_\delta,\quad \varrho_p=\frac{s}{2(\eta-s/2)}+(\eta-s)\mathcal B_\delta/\mathcal A_\delta.$$

Since $a=-ks(\eta-s/2)\mathcal A_\delta^2/2$, eliminating $\varrho_p,\varrho_q$ gives

$$2a+c_c-b_c=2a(1+\varrho_q-\varrho_p)=ks^2\mathcal A_\delta^2/2.$$

(This is the amplitude of $\tfrac12C_V$: $4a_j+2(c_j-b_j)=w_j\mathcal A_j^2$, III.19.e1, canonical there; also IV.B.2.1. So $s=\sqrt{w/k}$ with $w=A_V/\mathcal A_\delta^2$, III.19.e3 / IV.B.2.3.)

Therefore the exact positive-root inversion is

$$\boxed{s=\sqrt{\frac{2(2a+c_c-b_c)}{k\mathcal A_\delta^2}},\qquad \eta=s+\frac{\mathcal A_\delta}{\mathcal B_\delta}\left(1+\frac{c_c}{2a}\right).}$$

Convert to $\theta,\sigma,\rho$ by III.1.1. For $\delta>0$, $\mathcal B_\delta>0$. This establishes a finite set of exact population statistics identifying all eight diffusion parameters on the generic set $a_1a_2\ne0$, distinct speeds. It does not assume access to the hidden variance paths or jumps. For finite jumps the remaining parameters follow from III.15. No large-frequency limit is needed for this particular inversion. Equivalently $\eta=s\,A_L/A_V$ (III.19.e3, from $C_L$ and $C_V$), which avoids $\mathcal B_\delta$ and the cancellation of III.13.3 (about 300× smaller roundoff in a 30-digit check, III×IIIa review; sampling noise of the third-order cumulants in $C_V$ is higher).

**(III.13.3) Numerical and statistical caveats.** $\mathcal A_\delta\sim\delta$, $\mathcal B_\delta\sim\delta^2/2$, $a=O(\delta^2)$ and $d=O(\delta^4)$ as $\delta\to0$ with fixed parameters. The second harmonics used to recover $k$ are particularly small. $\varrho_q+1=O(\delta)$, so scale/leverage recovery uses a cancellation. Exact $s^2>0$, $d>0$, $k>0$, $\eta^2\le2\kappa s$ are consistency requirements, not guarantees for noisy empirical amplitudes. When $\eta=s/2$ ($\chi=0$), $p_1=a=c_c=0$; $p_2=-s\mathcal A_\delta/2\ne0$, so $b_c$ can still be informative but the displayed inversion fails. (Reason: at $\chi=0$, I.7.4 reads $(1-z)P=zQ$, so $P=zQ/(1-z)=O(z^2)$, IV.6.4.) Use the full dependence transform, alternative harmonics, or III.14.4; do not divide by zero. Finite-statistic alternatives at $\chi_j=0$: $C_V$ and $C_L$ still identify $\kappa_j$, $w_j=A_{V,j}/\mathcal A_j^2$ and $\eta_j/s_j=A_{L,j}/A_{V,j}$ (III.19.e3, IV.B.2.3); $k_j$ then comes from IV.B.4.2 (finite-frequency curvature), IV.B.5 (start-only multihorizon, $K=ks\mathcal A(T)/2>0$), IV.B.4.4 with $r=2$ (the "alternative harmonics"), III.10.3 at nonzero frequency, or III.14.4. This closes the restriction $a_1a_2\ne0$ at the finite-statistic level.

**(III.13.4) Alternate inversion using directional residues.** Recover $\chi$ from III.9.3 (or IV.B.3) and $\varrho_q=q_2/q_1$ from a separated $Q$-response. Since $\eta-s=s(\chi-1)/2$,

$$s=\frac{2\mathcal A_\delta(1+\varrho_q)}{\mathcal B_\delta(\chi-1)},\quad \eta=s(\chi+1)/2,\quad k=-\frac{4a}{\chi s^2\mathcal A_\delta^2}.$$

Requires $\chi\notin\{0,1\}$ and nonzero residues. For a frequency-domain route to $\chi$ and $\varrho_q$, use the separated first-mode residues of III.9.2 and III.9.2a at a common argument, $F_j=-\Phi k_jp_{j,1}Q_j(z)$ and $S_j=-2\Phi k_jq_{j,2}P_j(z)$. By I.7.4,

$$(1-z)S_j=(\mathsf a_j+\mathsf b_jz)F_j,\qquad \mathsf a_j=2q_{j,2}/q_{j,1}=2\varrho_{q,j},\quad \mathsf b_j=\mathsf a_j/\chi_j.$$

So a linear fit across frequencies gives $\varrho_{q,j}=\mathsf a_j/2$ and $\chi_j=\mathsf a_j/\mathsf b_j$. Then use the display above. The alternative inversion III.13.2 does not fail solely because $\chi=1$, though both can be ill-conditioned at short durations. Cross-multiplied directional relations are preferable to empirical frequency ratios.

## 14. Multihorizon and high-frequency parameter recovery

**(III.14.1) Separate persistence from duration dependence.** Keep an earlier bar of duration $H$ fixed; vary the later duration $t$ and gap $g$. The reverse one-sided residue in III.9.2 is

$$\Gamma_t(z)=K_H Q_t(z),\qquad K_H=-kp_1(H)=k(\eta-s/2)\mathcal A_H.$$

Assume $K_H\ne0$, $z\notin\{0,1\}$ and nonzero finite responses. Separate the two modal residues using the common gap rates (III.11–12). This leaves one-factor inversion at a fixed complex frequency. For the normalized matrix $fI+g_M\mathsf A$ (use $g_M$ for the scalar matrix coefficient), I.5.2 gives

$$f/g_M=[d\coth(dt/2)-b]/2,\quad d=\sqrt{b^2-4\kappa sc},\quad b=\eta z-\kappa,\quad c=z(z-1)/2.$$

Consequently

$$\boxed{Y_t:=1/\Gamma_t(z)=U\coth(dt/2)+V,\quad U=d/(2K_Hsc),\quad V=(-b-2sc)/(2K_Hsc).}$$

(Here and in III.14.2–3, $U,V$ are local coth-fit coefficients, not a variance.) III.14.1–14.3 are canonical for the Möbius and three-duration algebra. IV.B.5 applies them verbatim with the start-only anchor $K_j=-k_jq_{j,1}(T)=k_js_j\mathcal A_j(T)/2>0$ in place of $K_H$, which never vanishes (also at $\chi=0$); only the last formula of III.14.3 changes, to $k=d/(Us^2c\mathcal A(T))$.

**(III.14.2) Three-duration inversion.** Take later durations $T,2T,3T$. Let $C_h=\coth(dT/2)$ and

$$r=\frac{Y_{3T}-Y_{2T}}{Y_{2T}-Y_T}.$$

Using $\coth(2a)=(C_h^2+1)/(2C_h)$, $\coth(3a)=(C_h^3+3C_h)/(3C_h^2+1)$ yields

$$r=\frac{C_h^2-1}{3C_h^2+1},\quad C_h^2=\frac{1+r}{1-3r},\quad d=\frac1T\log\frac{C_h+1}{C_h-1}.$$

Choose the root and logarithmic branch consistent with $d(0)=\kappa$ and continuity across frequencies. A single complex frequency in isolation can have logarithmic aliases $2\pi i n/T$; verify admissibility and multiple frequencies or follow the branch from a neighborhood of zero. Singular differences and near-saturated hyperbolic cotangents are ill-conditioned. *Choice of $T$ (heuristic, unverified):* at low frequency $d\approx\kappa$, so $T,2T,3T$ is informative for factor $j$ only if $3\kappa_jT\lesssim1$–$2$ (fast factor: $T\lesssim5$–$10$ daily bars at $\kappa_2=35$/yr; slow factor up to $\sim60$). The anchor signal $\propto\mathcal A_H$ against noise $\propto\sqrt H$ is maximized at $\kappa_jH^*\approx1.256$ (≈9 and ≈106 daily bars at $\kappa=(35,3)$/yr). Final choices should go through the information of IV.A.6/IV.B.10. Then

$$U=\frac{Y_{2T}-Y_T}{(C_h^2+1)/(2C_h)-C_h},\qquad V=Y_T-U C_h.$$

**(III.14.3) Recover diffusion parameters from the duration response.** By III.14.1,

$$\frac{dV}{U}=-b-2sc=\kappa+(s-\eta)z-sz^2.$$

At $z=iu$, $u\ne0$,

$$\boxed{s=\frac{\Re(dV/U)-\kappa}{u^2},\quad \eta=s-\frac{\Im(dV/U)}{u},\quad k=\frac{d}{2Usc(\eta-s/2)\mathcal A_H}.}$$

The final expression is real positive for exact admissible inputs. The multi-duration construction avoids recovering a second harmonic of a fourth-order mixed cumulant, but reciprocals amplify noise when modal amplitudes are small. Fit the original complex responses jointly across several durations and frequencies in empirical work. The branch and nondegeneracy requirements are part of the exact result; three durations at one arbitrary frequency are not asserted to be globally sufficient without them.

**(III.14.4) High-frequency identification, independent of $p_1$.** This consolidates the original research derivation. For $|\rho|<1$, $u\to+\infty$, define $a_\rho=\sqrt{1-\rho^2}$ and Riccati roots $r_\pm=(-b\pm d)/(2\alpha)$ ($r_-$ is $a_*$ of IV.10.1 and V.8.1). Then $r_+(iu)\sim u(a_\rho-i\rho)/\sigma$, $r_-(iu)\sim-u(a_\rho+i\rho)/\sigma$. For fixed positive bar duration, $e^{-d\delta}$ vanishes exponentially; the root form gives $D(iu,0)\sim r_-(iu)$ and $T(-iu)\sim-1/r_+(-iu)$. (Structurally: the complex-CIR conjugation $K_z=e^{a_*(x-y+\beta\tau)}p_{d,\tau}$ of IV.10.1 forgets its start as $\Re d\to\infty$; route unverified.) Define $\Pi_j^-(u)=P_j(-iu)Q_j(iu)$ (renamed from $B_j^-$ to avoid the Möbius $B$ and $\mathcal B_t$); using $Q=sD/(1-sD)$ and $P=1+T/s$ gives

$$1+\Pi_j^-(u)=\frac{1+T_j(-iu)D_j(iu,0)}{1-s_jD_j(iu,0)}$$

(the bracket of I.8.2 at zero gap, $e=1$). Thus

$$\Pi_j^-(u)\to-1,\qquad u(1+\Pi_j^-(u))\to\beta_j^\infty=\frac{4\kappa_j}{\sigma_j}(a_{\rho_j}-i\rho_j).$$

For $\ell\ge1$, the population log dependence tends to

$$F_\ell=-\sum_jk_j\log(1-x_j^\ell),\qquad L_\ell(u)=\log\mathcal R_\ell(-iu,iu).$$

Use logs continued consistently; equivalently work on sufficiently large gaps where the factor logarithms are unambiguous near their limiting values (a concrete scale, unverified: §III.19.3's suppression bound $g\ge\log(|A_2/A_1|/\epsilon)/(\kappa_2-\kappa_1)$ with $A_j\to k_j$, which ignores the harmonic tails at $n\kappa_j$). Since $F_\ell\sim k_1x_1^\ell$,

$$x_1=\lim_{\ell\to\infty}F_{\ell+1}/F_\ell,\quad k_1=\lim_{\ell\to\infty}F_\ell/x_1^\ell.$$

Subtract the **entire** first-factor term, then repeat to recover $x_2,k_2$ (not merely the leading exponential, which would leave its higher harmonics). Next,

$$\lim_{u\to\infty}u[L_\ell(u)-F_\ell]=-\sum_j\frac{k_j\beta_j^\infty}{e^{\kappa_j\ell\delta}-1}.$$

The two sequences of coefficients are linearly independent for distinct speeds, by their different asymptotic decay rates. Solve at two suitably distinct gaps and recover

$$\sigma_j=4\kappa_j/|\beta_j^\infty|,\quad \rho_j=-\Im\beta_j^\infty/|\beta_j^\infty|,\quad \theta_j=k_j\sigma_j^2/(2\kappa_j).$$

This population argument also covers $\eta=s/2$ if all its own assumptions hold. It requires theoretical transforms at arbitrarily large arguments and lags; in empirical data the marginal CF can be very small and the dependence signal decays. It is a structural uniqueness proof on the stated interior domain, not a recommended direct high-frequency estimator. No claim is made here for $|\rho|=1$, coincident speeds, or all degenerate model boundaries.

**(III.14.5) Aggregation and horizon contrasts.** (The horizon contrast is written $\mathcal K_n$, renamed from $\mathcal H_n$ to avoid the duration function $\mathcal H_t$ of III.0.) For the $n$-bar aggregate $R^{(n)}_t=\sum_{a=0}^{n-1}r_{t+a}$, drift and jumps are linear in duration, so

$$\boxed{\mathcal K_n(z)=\log\Phi_{n\delta}(z)-n\log\Phi_\delta(z)=-\sum_jk_j\left[\log G_{j,n\delta}(z)-n\log G_{j,\delta}(z)\right]}$$

is exactly jump- and drift-free. At fixed $(\kappa_j,s_j,\eta_j)$ it is linear in $(\theta_1,\theta_2)$ (II.9.2). It is not new information about adjacent pairs: $\mathcal K_2(z)=\mathscr L(z,z)$ at zero gap (the contiguous-bar semigroup $\Psi(z,z)=\Phi_{H+T_0}(z)$, I.11), and in general $\mathcal K_n$ is the equal-argument case of the contiguous block transform (I.9.2). Count it only once in a design (formally, its residualized derivative $\widetilde D_n=0$ in IV.A.8.2; exact duplicates make $\Omega$ singular, so use the range restriction of IV.A.6.1). The second horizon difference $\log\Phi_{\tau+2d}-2\log\Phi_{\tau+d}+\log\Phi_\tau$ also cancels drift and jumps. By II.2.4 it is an integral of $k(\eta z+sc)\dot Q$, so it is the time-domain counterpart of the frequency contrasts in III.15.4.

**Connection (→ II.2.4, I.7.4):** since $\eta z+sc=\tfrac s2z(z+\chi)$, the zero-horizon curvature factorizes as $\partial_\tau^2\log\Phi_\tau(z)|_{\tau=0}=\tfrac14z^2(z-1)\sum_jw_j(z+\chi_j)$. Short horizons therefore identify only $\sum_jw_j$ and $\sum_jw_j\chi_j$; these are cheap jump-free pilots for the III.16.5 initialization and the $\theta_js_j$ row of III.18.5.

Overlapping aggregates share returns, and their covariance must enter III.16.4. Once transients have decayed, very long horizons add little curvature.

## 15. Diffusion and jump separation

**(III.15.1) Marginal cumulant residuals.** Once diffusion parameters are determined, subtract their exact marginal cumulants (III.5.1) from observed return cumulants. For $n\ge1$ the jump contribution is (II.11.1 with $E_n=\delta J_n$; canonical here for the statistical reading, restated as IV.B.8.3 with $\delta\to H$)

$$E_{2n}=\lambda\delta(2n-1)!!\sigma_J^{2n},\qquad E_{2n+1}=0\quad(n\ge1).$$

The first cumulant includes deterministic drift, so recover $m=E[R]/\delta+(\theta_1+\theta_2)/2$ (I.1.5). If $m$ is profiled this way, carry its $\theta_j$-dependence into derivatives (II.9). For $E_2,E_4>0$ (inversion = II.11.4),

$$\boxed{\sigma_J^2=E_4/(3E_2),\quad\lambda=3E_2^2/(\delta E_4).}$$

Equivalently $J_2=E_2/\delta$, $J_4=E_4/\delta$, $\gamma=J_4/(3J_2^2)$. Use exact finite-duration diffusion cumulants; replacing return variance by expected QV changes the residual. All higher even jump cumulants obey $E_{2n+2}/E_{2n}=(2n+1)\sigma_J^2$ (e.g. $3E_2E_6=5E_4^2$, IV.B.8.3). For $J_2=0$, jump intensity and size are not jointly identified. For $J_2>0,E_4=0$, the Gaussian closure is possible, not a finite compound-Poisson model. Negative empirical residuals signal sampling error or model mismatch and are not admissible jump estimates.

**(III.15.2) Full marginal residual transform.** With exact diffusion parameters and continuous logs,

$$L_{\rm ind}(z)=\log\Phi_\delta(z)+\sum_jk_j\log G_j(z)=m\delta z+\lambda\delta(e^{\sigma_J^2z^2/2}-1).$$

The even part is independent of drift. At $z=iu$ it is real nonpositive and tends to $-\lambda\delta$ at large $|u|$ for finite $\sigma_J>0$. This is an alternative population identification of intensity, but empirically the division/subtraction of small transforms can be unstable. Joint marginal-transform fitting across modest frequencies and durations is preferable to raw large-frequency limits. The odd part determines drift in this zero-mean symmetric jump model; nonzero or asymmetric jump marks require different identities. (Canonical here; IV.B.8.1's $\Phi_H/\Phi_D=e^{-HB_J}$ is the same identity with $m$ folded into $\Phi_D$, plus horizon invariance. The 03a jump exponent is $B_J(u)=-g_J(u)/\delta$ of III.15.4, i.e. the even part of $-L_{\rm ind}(iu)/\delta$; III.19.e9.) At finite intensity $|\phi_J(iu)|\to e^{-\lambda\delta}$, so jumps give no high-frequency damping, whereas the Gaussian boundary does (relevant to V.10.1's frequency cutoff).

**(III.15.3) Gaussian closure and parameter trade-off.** (The log transform is I.3.2 and the expansion II.11.3, canonical there; IV.B.8.3 and V.13.5 restate it, V.13.5 adding the $\gamma$-derivatives.) At fixed $J_2>0$, let $\gamma=1/\lambda$, $\sigma_J^2=J_2\gamma$. Then

$$\log\Phi_{J,\delta}(iu)=\frac\delta\gamma\operatorname{expm1}(-J_2\gamma u^2/2)=-\delta J_2u^2/2+\delta J_2^2\gamma u^4/8+O(\gamma^2).$$

The $\gamma=0$ limit is independent Gaussian noise, and $J_4=3J_2^2\gamma$. Explicitly allow this boundary when profiling the closure: if data favor it, report a variance rate and an identification region rather than an arbitrary finite jump intensity set by an optimizer bound. The Gaussian-closure model is different from the original finite-jump family; inference at the boundary is generally nonregular (III.18).

**(III.15.4) Frequency contrasts that remove quadratic nuisance.** Let $g_J(u)=\Re L_{\rm ind}(iu)=-\lambda\delta(1-e^{-\varsigma})$ with $\varsigma=\sigma_J^2u^2/2$. This is the residual after subtracting the fitted diffusion, so it is contaminated if the diffusion is misspecified. For a scale $c>0$, the contrast $g(cu)-c^2g(u)$ removes any additive error $\epsilon u^2$ exactly. With $c=\sqrt2$,

$$\mathsf K(u):=g_J(\sqrt2u)-2g_J(u)=\lambda\delta(1-e^{-\varsigma})^2.$$

The one-contrast ratio $\mathsf K(u)/[-g_J(u)]=1-e^{-\varsigma}$ is **not** invariant to quadratic error, because its denominator is not. A ratio of two contrasts is:

$$\frac{\mathsf K(\sqrt2u)}{\mathsf K(u)}=(1+e^{-\varsigma})^2,\qquad r:=\sqrt{\mathsf K(\sqrt2u)/\mathsf K(u)}-1=e^{-\varsigma},$$

$$\boxed{\sigma_J^2=-2\log r/u^2,\qquad \lambda=\mathsf K(u)/[\delta(1-r)^2].}$$

The admissible ratio lies in $(1,4)$. More generally, with $r=e^{-\varsigma}$ and $g_J(\sqrt n\,u)=\lambda\delta(r^n-1)$, the $m$th forward difference in $n$ equals $\lambda\delta r^n(r-1)^m$. That difference removes any polynomial nuisance in $u^2$ of degree below $m$, which links frequency shifts to the lag annihilators of III.11.2. Population-exact contrasts are still noise-sensitive and do not remove non-polynomial diffusion errors. Fit them jointly with covariance weights instead of inverting raw ratios.

*Relation to IV.B.8.2.* IV.B.8.2's two-frequency ratio $B_J(\sqrt2u)/B_J(u)=1+e^{-\varsigma}$ is $1+r$ in the notation here. It is the one-contrast ratio above ($\mathsf K/[-g_J]=1-r$), so it is **not** invariant to quadratic-in-$u$ diffusion error. The trade-off is two frequencies without robustness against three ($u,\sqrt2u,2u$) with robustness.

*Choice of frequency (each landmark with its criterion; $\sigma_J$ is a pilot value).*
- $u=\sqrt2/\sigma_J$ ($\varsigma=1$). This is the sensitivity peak of II.11.2 in $(\lambda,\sigma_J)$ coordinates: the log-size sensitivity $-2\lambda\delta\varsigma e^{-\varsigma}$ peaks at $\varsigma=1$. It also minimizes the $r$-sensitivity of IV.B.8.2's two-frequency $\sigma_J^2$ inversion.
- $u\approx1.23/\sigma_J$ ($\varsigma^*=0.758$). This is the peak of the $\log\sigma_J$ sensitivity, $-4\varsigma e^{-\varsigma}(1+e^{-\varsigma})$, of the contrast ratio $\mathsf K(\sqrt2u)/\mathsf K(u)$ here.
- $u_{1/2}=\sqrt{2\log2}/\sigma_J=1.1774/\sigma_J$ (§III.19.8). It gives $r=1/2$, the midpoint of the admissible interval. To put $\sqrt2u$ there, centre the triple at $u\approx\sqrt{\log2}/\sigma_J$.
- Bracketing. $\sigma_J$ is ill-conditioned as $r\to1$ (small $u$), and the $\sqrt2u$ partner loses signal as $r\to0$. Choose $u$ so that $\varsigma$ and $2\varsigma$ straddle $1$, i.e. $u\in[1/\sigma_J,\sqrt2/\sigma_J]$. At small $\varsigma$ the $\log\lambda$ and $\log\sigma_J$ directions are proportional $1{:}2$ (II.11.2); that proportionality is the frequent-small-jump ridge of III.18.5.
- In $(\log J_2,\gamma)$ coordinates the sensitivity is monotone in $u$, with no peak. The landmarks are therefore coordinate-dependent seeds.
- The statistically meaningful choice maximizes the nuisance-profiled information $I_{\psi\mid\nu}$ (IV.A.7.1, IV.A.8.3a), evaluated with the real covariance. Check $|\Phi|$ against the iid benchmark of III.16.4 at the chosen $u$.
- IV.A.11's $1/\sqrt H$ frequency scaling never evaluates two horizons at the same physical $u$. IV.B.8.1's horizon-invariance check is therefore absent from those benchmarks.

**(III.15.5) Conditional and global jump profiles.** With the diffusion fixed, write $v_J=\sigma_J^2$ and $f_{v_J}(u)=\delta(e^{-v_Ju^2/2}-1)$, a vector over the chosen frequencies. The intensity profiles out linearly:

$$\widehat\lambda(v_J)=\max\!\left\{0,\frac{f_{v_J}^\top W\widehat g_J}{f_{v_J}^\top Wf_{v_J}}\right\},\qquad \widehat\sigma_J^2=\arg\min_{v_J>0}\|\widehat g_J-\widehat\lambda(v_J)f_{v_J}\|_W^2.$$

This is a one-dimensional conditional profile. Diffusion error contaminates it, and it is undefined at $\lambda=0$. The global complement fixes $(\lambda,\sigma_J)$ on a grid, preferably in $(J_2,J_4)$ or $(J_2,\gamma)$ coordinates, and refits all diffusion parameters at each point:

$$\mathcal P(\lambda,\sigma_J)=\min_{\Theta_D}\mathcal Q(\Theta_D,\lambda,\sigma_J).$$

Record compensating diffusion estimates and active bounds. Treat the no-jump face and the Gaussian boundary separately (III.15.3, III.18.3). Calibrate regions by bootstrap, not by unadjusted chi-square thresholds. Locally, in $\psi=(J_2,\gamma)$, the conditional-profile curvature is $I_{\psi\psi}$ and the global-profile curvature is the Schur complement $I_{\psi\mid\nu}$ (IV.A.7.1). Their difference $I_{\psi\nu}I_{\nu\nu}^{-1}I_{\nu\psi}$ quantifies the diffusion contamination. IV.A.8.3a selects statistics that raise $I_{\psi\mid\nu}$, in the same coordinates.

## 16. Empirical characteristic functions and statistical estimators

**(III.16.1) Moment construction.** For fixed durations and gaps, use sample averages of the corresponding disjoint-within-pair returns. Pairs can overlap *across* observations; this affects sampling covariance but not the population identity. For example $\widehat\Phi_H(z)=n^{-1}\sum_t e^{zR_{t,H}}$, $\widehat\Psi(z,w)=n^{-1}\sum_t e^{zR_{t,H}+wR_{t+H+g,T_0}}$ for imaginary $z,w$. Use consistent valid sample windows, durations and gap units. Sample cumulants are polynomial functions of empirical moments (not automatically unbiased). Centering uses the matching horizon mean. Empirical one-sided covariances are calculated as covariances, not as raw moments; their jump/drift cancellation requires the proper normalization.

**(III.16.2) Cross-multiplied dependence equations.** Avoid dividing by a noisy CF. For statistic index $f=(H,T_0,g,z,w)$ use

$$g_f(\Theta)=\widehat\Psi_f-\widehat\Phi_H(z)\widehat\Phi_{T_0}(w)\mathcal R_{\Theta,f}.$$

Population residual is zero at the generating parameters. Include separate marginal residuals $\widehat\Phi_\tau-\Phi_{\Theta,\tau}$ for diffusion/jump separation and drift if free. Stack real and imaginary parts without redundant conjugate frequencies. *Frequencies:* the per-mode, per-frequency visibility $|\Phi A_a|^2/(1-|\Phi|^2)$ (IV.6.3 signal over III.16.4's iid noise) chooses them. In the two-factor daily example it peaks near standardized $u\cdot\mathrm{sd}\approx0.9$–$1.3$ and falls about 6× by $3$. One cos/sin pair near standardized $u\approx1$ reaches 93–98% of IV's oracle first-mode fraction. The model's own basis is the Laguerre endpoint loadings (IV.6.3, IV.7.1; V.3.1). The oracle features of IV.B.6.1 / IV.8.1–8.2 are V's first filter step $c_{1,a}=M_{a0}/M_{00}$ (V's observation matrix) and the one-bar smoother, tabulable by V.10.1's FFT. The one-sided versions follow from III.9.2, e.g. $\widehat{\operatorname{Cov}}(R_A,e^{wR_B})-\widehat\Phi_{T_0}(w)\sum_j\Gamma_j(w)e^{-\kappa_jg}$. Bounded CF features avoid the very high sample variance of high-order polynomial moments, but do not guarantee strong information. Cross-multiplication removes division instability; it can still leave very small signals at large frequencies.

**(III.16.3) Structural GMM.** For real residual vector $g_n$ and positive (semi)definite weight $W$,

$$\widehat\Theta=\arg\min_{\Theta\in\mathcal D}g_n(\Theta)^\top W g_n(\Theta).$$

Use (III.12–14) for initialization and fit the exact combined dependence expression to avoid treating noisy separately extracted modes as exact. Enforce admissibility and factor ordering, e.g. $\kappa_1=e^{a_1},\kappa_2=\kappa_1+e^{a_2}$, $k_j=e^{b_j}$, $s_j=e^{c_j}$, $\rho_j=\tanh d_j$ (Jacobians and second-order terms: II.9.3, II.9.3a). For the closure use $J_2=e^j$, $\gamma\ge0$ (zero jump variance separately). V.16.1 and IV.A.11 use $\log w_j$ in place of $\log s_j$. The two charts carry the same information ($\log w=\log k+2\log s$, III.17.4), but E/A criteria, $D_{\rm num}$ and weak directions differ between them; one shared chart is an open decision. Multiple non-oracle starts and holdout moment diagnostics are desirable. At fixed $\kappa,s,\eta$, the marginal and dependence *log* transforms are linear in the shapes $k_j$, equivalently in $\theta_j=k_js_j$ (II.9.2, III.16.5); real-imaginary constrained linear least squares can profile those shapes when logs are well defined. This is not a claim of linearity in $k_j$ for cross-multiplied CF residuals or the conditional likelihood.

**(III.16.4) Long-run covariance and delta method.** Let $h_t$ collect the elementary statistics whose means enter the residual, including marginal transforms and return moments; write $g_n=F(\bar h_n,\Theta)$. If a stationary mixing CLT applies, $\sqrt n(\bar h_n-Eh)\Rightarrow N(0,\Omega_h)$ with $\Omega_h=\sum_{\ell\in\mathbb Z}\operatorname{Cov}(h_0,h_\ell)$ (real stacked representation). Then $\Omega_g=F_h\Omega_h F_h^\top$. For example the first-order influence contribution to a joint residual is

$$ (e^{zR_A+wR_B}-\Psi)-\mathcal R_\Theta[\Phi_B(e^{zR_A}-\Phi_A)+\Phi_A(e^{wR_B}-\Phi_B)].$$

(IV.A.5 is the canonical general chain rule, $\Omega_g=B\Omega B^\top$ with $B\equiv F_h$; IV.B.11.1 restates it.) For different windows adapt the influence sum to the actual sample design. Estimate $\Omega_h$ by HAC or blocks long enough to account for overlapping horizons and slow variance persistence. A bandwidth or block length of $G\ge\log\{1/[\epsilon(1-e^{-\kappa_1\delta})]\}/(\kappa_1\delta)$ bars keeps the omitted slow-mode tail below $\epsilon\sqrt{\operatorname{Var}f\operatorname{Var}h}$ (IV.A.4.4). For example, about 760 daily bars (≈3 years) for $\kappa_1=3$/yr and $\epsilon=0.01$. This also quantifies the "short time span" row of III.18.1. The sample covariance of individual pairs is not generally the long-run covariance. Regularize near-singular weights (and report the regularization); increasing the number of redundant moments does not automatically improve precision (the exact gain is the information increment $\Delta I$, III.19.e11 in §III.19.9; IV.B.11.1's projector inequality). A valid block bootstrap must reproduce time dependence, including long aggregation windows.

Three exact aids for $\Omega_h$:

- *Model-based covariance of CF features.* For block features $Z_{\mathbf u}=e^{i\sum_au_ar_a}$ and $Z_{\mathbf v}$ aligned on one grid (zeros in gaps),
$$\operatorname{Cov}_{\rm Herm}(Z_{\mathbf u},Z_{\mathbf v})=\Phi(\mathbf u-\mathbf v)-\Phi(\mathbf u)\overline{\Phi(\mathbf v)},\qquad \operatorname{Cov}_{\rm bilin}(Z_{\mathbf u},Z_{\mathbf v})=\Phi(\mathbf u+\mathbf v)-\Phi(\mathbf u)\Phi(\mathbf v),$$
  with $\Phi(\cdot)$ the multi-bar transform of I.9.2 (overlaps split there). This avoids an arbitrary HAC bandwidth but depends on the fitted model. The full version, with event partition for overlaps, real/imaginary stacking ($V\leftrightarrow$ Herm, $U\leftrightarrow$ bilin) and orientation, is IV.A.2–3 (canonical); IV.8.5 restates the recipe. The conditional version is V.14.1, which reduces to this display at the stationary prior $c=e_0$ for a single bar.
- *Geometric lag sums.* If the cross-covariance of nonoverlapping feature blocks at gap $\ell$ is $\sum_{(n,m)\ne(0,0)}c_{nm}e^{-(n\kappa_1+m\kappa_2)\ell\delta}$, then $\sum_{\ell\ge0}$ of it is $\sum c_{nm}/(1-e^{-(n\kappa_1+m\kappa_2)\delta})$. The interchange of sums is justified for any square-integrable features. By IV.7.1, $\sum_a|a_ab_a|\le\sqrt{\operatorname{Var}f\operatorname{Var}h}$ and $\nu_a\ge\kappa_1$, so the double sum is bounded by $\sqrt{\operatorname{Var}f\operatorname{Var}h}/(1-e^{-\kappa_1\delta})$. Truncating at gap $L$ multiplies the bound by $e^{-\kappa_1L\delta}$. The coefficients are model-computable: $c_{nm}=(M_f)_{a0}(M_g)_{0a}$ with $a=(n,m)$ (V.3.1, V.14.1). IV.A.4.1–4.2 is the canonical closed form, with the summability proof, the truncation bound IV.A.4.3 and the phase coefficients. Forward and reverse coefficients differ in general. Slow modes inflate long-run variance through the $1/(1-x)$ factor.
- *Independent-return benchmark.* For iid returns, $E|\widehat\Phi(iu)-\Phi(iu)|^2=(1-|\Phi(iu)|^2)/n$, and the delta method gives $d\log\Phi=d\Phi/\Phi$. As $|\Phi|$ shrinks at high frequency, the absolute error stays roughly constant, so log or normalized features become badly conditioned. The delta method does not remove finite-sample centering or normalization bias. (This is the lag-zero term $V=1-|\mu|^2$ of IV.A.3.1.)

**(III.16.5) Variable projection over $(\theta_1,\theta_2,\lambda)$.** At fixed $\zeta=(\kappa_j,s_j,\eta_j,\sigma_J)$, the following population rows are exactly linear in $a=(\theta_1,\theta_2,\lambda)^\top$ (II.9.2, canonical). Structural reason: $\mathsf A(z)$ (I.5.1), and hence $P,Q,G$ and all chronological products, contain no $k$, while the factor exponent is $-k$ (I.7.4, I.9.2).

- the centered marginal log transform;
- pair log-dependence $\mathscr L$, with per-unit-$\theta$ rows $-s_j^{-1}\log(1+P_jQ_jx_{j,g})$;
- the horizon contrasts $\mathcal K_n$ (III.14.5);
- the connected rows $\mathcal C$ (III.9.2a) and the mixed cumulants $M_{ab}$;
- the directional responses $F,G,B$ and the matched curves $C_V,C_L,V_{H,T},L_{H,T}$ (IV.B.1–3; $kq_1=-\theta\mathcal A/2$), and the three-return cumulant (IV.B.9.2).

Ordinary covariances and raw CF residuals are not linear in $a$. Stacking the linear rows as $\widehat y\approx D(\zeta)a$ gives

$$\widehat a(\zeta)=\arg\min_{a\ge0}\|\widehat y-D(\zeta)a\|_W^2,\qquad \widehat\zeta=\arg\min_\zeta\|\widehat y-D(\zeta)\widehat a(\zeta)\|_W^2.$$

This is seven nonlinear coordinates, or five with pilot rates held fixed. For log-pair windows, average the per-lag *logs*. Do not include the same information twice: $\mathcal K_2$, magnitude/phase and time asymmetry are linear transforms of other rows. Formally the residualized derivative $\widetilde D_n=0$ (IV.A.8.2), so $\Delta I=0$ (III.19.e11), and IV.B.11.1 proves that no information is gained. *Envelope gradient:* with residual $e=\widehat y-D\widehat a$, the normal equations give $D^\top We=0$ at an unconstrained interior solution, so

$$d\{e^\top We\}=-2e^\top W(dD)\widehat a\quad(+\,e^\top(dW)e\ \text{if }W\text{ varies}).$$

The $d\widehat a$ term cancels exactly. On a stable NNLS active set, the same formula holds with the zero coefficients held fixed. At active-set changes use directional derivatives. $dD$ comes from II.7.5, II.8.6, II.10 and II.11, with II.9.3 and II.9.3a for the GMM coordinates of III.16.3. In design calculations the same linear block can be profiled exactly, not locally, which reduces the nonlinear design dimension from 10 to 7 (unverified suggestion for IV.A.6.4, IV.A.11). The *residual vector's* Jacobian is not simply $-(I-\Pi_D)(dD)\widehat a$ away from an exact fit; only the scalar envelope identity is exact. Pairwise composite likelihood (Fourier-invert $\Psi$ for pair densities, then maximize their weighted sum) is another route. It needs Godambe/sandwich uncertainty and has not been tested here.

## 17. Information matrices and estimator efficiency

**(III.17.1) Local moment identification.** Let $D=\partial_\Theta g(\Theta)$ be the population moment Jacobian. Full column rank at an interior point gives local identification for a differentiable finite moment map (by a full-rank submap); rank deficiency can indicate weak or nonregular identification, not by itself disprove global identification. The weighted Gauss–Newton curvature at zero residual is $2D^\top W D$. Under standard consistency, CLT, smoothness, rank and interior assumptions, the GMM sandwich covariance is

$$\boxed{\operatorname{Cov}(\widehat\Theta)\simeq n^{-1}(D^\top WD)^{-1}D^\top W\Omega_g WD(D^\top WD)^{-1}.}$$

With efficient weight $W=\Omega_g^{-1}$ (when nonsingular), this reduces to $(nD^\top\Omega_g^{-1}D)^{-1}$. This is optimal for the chosen moment family under the regular GMM assumptions, not necessarily efficient relative to full likelihood. Compare moment designs using information in fixed dimensionless coordinates, not raw parameter units. Adding moments requires accounting for their covariance; the exact gain is $\Delta I$ (III.19.e11, §III.19.9; cf. IV.A.6.1, which cites this section, and IV.B.10.1, its first-order condition).

**(III.17.2) Conditional estimating functions, without specifying a filter.** Let $\mathcal F_{t-1}$ be the return history. For a vector of observable features $f$, define $\mu_t(\Theta)=E_\Theta[f(R_t)\mid\mathcal F_{t-1}]$, $\Sigma_t=\operatorname{Cov}_\Theta(f(R_t)\mid\mathcal F_{t-1})$, $D_t=\partial_\Theta\mu_t$. At the true parameters the innovations have conditional mean zero. The estimating function

$$U_n=\sum_t D_t^\top\Sigma_t^{-1}[f(R_t)-\mu_t]$$

uses the optimal predictable linear weights within the chosen conditional moment class under the usual square-integrability and nonsingularity assumptions. Its per-step conditional covariance is $D_t^\top\Sigma_t^{-1}D_t$. Computing the predictions may require a conditional state representation (Volume V; V.14.1–14.2 supply the Laguerre/grid computation, writing $D_t^f$ for this $D_t$). For polynomial features of degree $n$ only posterior moments of order $\le n$ are required, since $B_a=O(z^{|a|})$ (V.3.3, V.14.1). For example $E[R_{t+1}\mid\mathcal F_t]=\mu_R-\tfrac12\sum_j\mathcal A_{j,H}e^{-\kappa_jg}(E[V_j\mid\mathcal F_t]-\theta_j)$, consistent with III.4.1 and III.5.3. Computing those moments exactly still needs the full filter. This is a statistical identity, not a claim that a filter is unnecessary or exact at finite degree. Approximated conditional means need not produce martingale innovations at the true parameters.

**(III.17.3) Likelihood information.** For an exact regular conditional likelihood $\ell_n=\sum_t\log p_\Theta(R_t\mid\mathcal F_{t-1})$, define $S_t=\nabla\log p_\Theta(R_t\mid\mathcal F_{t-1})$. At the true interior parameters $E[S_t\mid\mathcal F_{t-1}]=0$ under differentiation of the normalized density. Conditional scores at distinct times are orthogonal in expectation, and expected information is $\sum_t E[S_tS_t^\top]=-E[\nabla^2\ell_n]$ with appropriate regularity. The empirical outer product and observed Hessian need not agree in finite samples or at approximate/nonoptimal fits. Conditional feature information cannot exceed exact conditional Fisher information in the positive semidefinite order: $D_t=E[(f-\mu_t)S_t^\top\mid\mathcal F_{t-1}]$, so the covariance of $S_t-D_t^\top\Sigma_t^{-1}(f-\mu_t)$ is the difference. This proves the bound when $\Sigma_t$ is invertible and features do not themselves depend on the parameters. (III.17.2–3 are canonical for these statistical statements; V.14.2 restates them for computation.)

**(III.17.4) Coordinate changes and numerical bias.** For $\Theta=h(\xi)$ with Jacobian $J$, $S_\xi=J^\top S_\Theta$, $I_\xi=J^\top I_\Theta J$. Conditioning depends on the units and parameterization; a nonsingular transformation cannot add information. A Hessian has an additional score-times-second-derivative term away from stationary points (II.9.3). Since $\log\det I_\xi=\log\det I_\Theta+2\log|\det J|$, D-optimal rankings are chart-invariant up to an additive constant (IV.A.8.3), while E- and A-criteria are not. If a numerical likelihood is $\widehat\ell=\ell+e$, then near a regular interior optimum, with total-sample curvature $I=-\nabla^2\ell$,

$$\widehat\Theta-\Theta^*\approx I^{-1}\nabla e(\Theta^*).$$

For two resolutions, $\Delta S=S_{\rm fine}-S_{\rm coarse}$, define $D_{\rm num}=\sqrt{\Delta S^\top I^{-1}\Delta S}$. It measures local information-scaled displacement under the linear/quadratic approximation, not a rigorous global bound. Compare to sampling uncertainty, use feasible directions for active constraints, and do not invert a nearly singular or indefinite estimate blindly. Score convergence, centered likelihood-profile convergence and estimator convergence are distinct checks. Numerical filtering methods for achieving these belong to V. (Canonical definition here; V.15.3 restates it with practical rules, the 0.1 target and rank diagnostics, and may use an OPG proxy $\mathcal I$ in place of the curvature $I$.)

**(III.17.5) One algebra behind all nuisance removal.** For $y=Xa+Nb+e$ with nuisance design $N$ and weight $W$, let $P_N$ project onto $W^{1/2}N$. Profiling $b$ leaves

$$\mathcal I_{a\mid b}=X^\top W^{1/2}(I-P_N)W^{1/2}X,\qquad \widehat a=\mathcal I_{a\mid b}^{-1}X^\top W^{1/2}(I-P_N)W^{1/2}y,$$

which equals the Schur complement in §III.19.9 (built from the information (III.19.e10)) when the blocks are invertible. This is IV.A.7.1 with $W=\Omega^{-1}$, $X=D_\psi$, $N=D_\nu$ ($P_N=UU^+$). IV.A.7.1 is canonical, including the singular-nuisance pseudoinverse case. IV.A.8.3a's step equals $\widehat a$, and IV.B.10.2 restates the formula. Every exact cancellation in these volumes is a structured choice of null vector for some $N$:

| Operator | Nuisance removed | Signal kept | Cost |
|---|---|---|---|
| $\Psi/(\Phi\Phi)$ (I.8.1) | Jumps, drift | Temporal diffusion structure | Empirical division amplifies noise |
| $T_d-x_j^d$ (III.11) | One exponential mode | Other modes | Needs the rate; collisions destroy precision |
| $g(\sqrt2u)-2g(u)$ (III.15.4) | Quadratic-in-$u$ error | Higher jump shape | Non-quadratic errors survive |
| $\log\Phi_{n\delta}-n\log\Phi_\delta$ (III.14.5) | Anything linear in duration | Horizon curvature | Overlapping horizons correlate |
| $I-\Pi_{D}$ after whitening | Local diffusion sensitivity directions | Jump information orthogonal to them | Local; may discard most of the target |
| $N^\top c=0$ on a whitened dictionary (IV.8.4) | Specified slow/harmonic modal loadings | Target mode orthogonal to them | IV.8 example keeps 0.17% (start) / 16.85% (end) of the fast-mode signal |

Each one throws away any target component that lies in the removed subspace. This is why exact cancellation often worsened finite-sample results (evidence in VI; also III.12.5, IV.A.9). GLS is the covariance-aware alternative to a hard null vector.

## 18. Degeneracies, parameter compensation and uncertainty

**(III.18.1) Structural versus practical identification.** With exact stationary return transforms, distinct speeds, positive variance parameters, $|\rho_j|<1$, finite positive jump intensity and size, and the stated independence assumptions, III.14.4 and III.15 give population uniqueness up to label permutation. The generic finite-cumulant route III.13 further gives a finite-statistic inversion where $a_1a_2\ne0$. Neither gives a guarantee about finite-sample error, uniqueness of an empirical optimum or the validity of a particular optimizer.

| Degeneracy or weak direction | Consequence |
|---|---|
| Identical factor labels | Permutation symmetry; order speeds |
| Coincident speeds | Two-mode inversion fails; not necessarily complete nonidentification |
| Identical $\kappa,s,\eta$ | Affine matrix shared; only summed shape identifiable, exact merging |
| $\eta=s/2$ | Fundamental first-return residue vanishes ($P=zQ/(1-z)$, IV.6.4); use $C_V$, $C_L$ (III.19.e1–e3) and IV.B.2–5 (III.13.3) |
| $\sigma\to0$ | Nearly deterministic variance; latent shape coordinates become singular |
| $\theta\to0$ or tiny factor amplitude | A weak factor contributes little observable information |
| Near $\rho=\pm1$ | Boundary constraints and altered high-frequency asymptotics |
| $\lambda=0$ or $\sigma_J=0$ | Jump parameters not separately identifiable |
| $\gamma\to0$ at fixed $J_2$ | Gaussian boundary; small fourth cumulant |
| Short time span or near-coincident decays | Slow-mode information and separation can be poor (span scale: III.16.4's $G$) |
| Harmonic collisions | Observed spectral residues add; use structural constraints |

Exact merging follows from $G$ and all chronological matrices depending only on $(\kappa,s,\eta)$ and the exponent being linear in $k$ (I.5.1, I.7.4, I.9.2). Equality of mean-reversion speeds *alone* does not prove exact merging. High-frequency sampling over a fixed calendar span is not equivalent to a long-span ergodic limit; drift and mean reversion may remain poorly estimated even if the number of observations increases.

**(III.18.2) Profile likelihood and compensation.** For scalar target $b(\Theta)$,

$$L(a)=\sup_{\Theta:\,b(\Theta)=a}\ell_n(\Theta).$$

All nuisance parameters must be optimized for a full profile; otherwise label it restricted. (Here $\ell_n$ is the log-likelihood, not a Laguerre function or lag.) A locally weak direction can be chosen as a small-eigenvalue eigenvector $q$ of information in specified transformed coordinates and profiled with $b(\xi)=q^\top(\xi-\widehat\xi)$. The $\theta_j$–$s_j$ compensation direction is known explicitly: fixed $\kappa$ and $w=\theta s$ (II.9.3b), or the mean-preserving $k\partial_k-s\partial_s$ (II.5.5). Bounds can constrain feasible directions. To assess numerical distortion compare centered profiles $L_N(a)-L_N(a_0)$ at multiple resolutions with reoptimized nuisances; reevaluating previous candidates alone is not a full finer-resolution profile (V.15.2 is canonical for this numerical diagnostic). Flatness of a converged profile indicates statistical compensation; iteration limits and active arbitrary search bounds do not certify the optimum.

**(III.18.3) Confidence regions.** Under regular interior asymptotics, normal/GMM sandwich intervals and likelihood-ratio or score regions may be appropriate. Near boundaries or weak identification, naive chi-square and inverse-Hessian approximations can fail. A parametric-bootstrap test inversion for simple candidate $\Theta_0$ simulates sequences under $\Theta_0$ and repeats the entire optimization; calibrate $2[\ell(\widehat\Theta)-\ell(\Theta_0)]$ against that null distribution. Composite/profile hypotheses require a nuisance-parameter treatment (plug-in is approximate; conservative supremum or other justified calibration may be necessary). Bootstrap validity depends on adequate simulation, optimization and numerical resolution; it is not automatic. For the Gaussian boundary, do not assume an ordinary one-degree-of-freedom chi-square or a universal mixture law without checking identification and regularity.

**(III.18.4) Empirical acceptance criteria.** A calibration study should report (i) parameter and observable-moment errors, (ii) objective/score convergence under numerical refinement, (iii) optimizer diagnostics and multistart agreement, (iv) sensitivity/uncertainty in weak directions, (v) repeated-simulation bias, RMSE and confidence-region coverage. Fixed numerical approximation can introduce a persistent bias even as statistical sample size grows. No recovery result from a single synthetic trajectory proves consistency or estimator efficiency. The earlier research benchmarks are empirical evidence, not part of the exact identities in this volume; collect them in VI. Numerical-resolution checks for (ii) are specified in V.15.1–15.4; V.16.2 gives the matching numerical acceptance rules.

**(III.18.5) Parameter-to-signature map.** Every feature depends on many parameters; for example, the marginal CF magnitude involves all eight diffusion parameters and both jump parameters. This table lists only the *primary* signatures. IV.A.8.1 translates each row into candidate lags, horizons and frequencies.

| Target | Signature | Strongest observables | Main obstacle |
|---|---|---|---|
| $\kappa_1,\kappa_2$ | Gap decay $x_j$ | $C_V$ (III.19.e1; IV.B.2), $M_{ab}$, one-sided CF covariances, pair log shape | Similar speeds; speeds far from the bar scale; short span |
| $\theta_1+\theta_2$ | Marginal variance, linear log shape | Marginal CF with pair dependence | Trade-off with $J_2$ |
| Individual $\theta_j$ | Linear amplitude given shape | III.16.5 with distinct rates and frequency shapes; $C_L$, $C_V$ linear in $\theta_j$ | Factor compensation or merging |
| $s_j$ ($\sigma_j$) | $Q$ response, gamma cumulants, higher modes | Pair log shape, marginal CF, connected rows; $w_j$ from $C_V$ (III.19.e3, IV.B.2.3); $\sum w_j$ pilot (III.14.5) | Weak curvature near zero; $\theta_js_j$ compensation (fixed-$w$ direction II.9.3b; $k\partial_k-s\partial_s$, II.5.5) |
| $\rho_j$ ($\eta_j,\chi_j$) | Directional asymmetry | $C_L=M_{12}-M_{21}$ (III.9.1, III.19.e2), I.8.3 asymmetry, III.9.2–3, IV.B.3 ($\chi_j$), IV.B.9.2 ($\eta_j-s_j$), phase | Weak directional signal; fast-factor compensation |
| $k_j$ | Relative higher-mode strength (stationary law: the $\theta$-preserving shape direction has no first-mode component, IV.3.5) | I.8.4 / III.10.3–4, full pair log shape, IV.B.4.2 (finite-frequency curvature) | Second modes noisy; harmonic collisions |
| $\lambda,\sigma_J$ | Even marginal residual; plateau of $B_J=-g_J/\delta$ (III.19.e9, §III.19.8) | III.15, joint calibration, global profile | Frequent-small-jump ridge (II.11.2: $\log\lambda$, $\log\sigma_J$ proportional at small $\varsigma$); no-jump face; diffusion error |

Three routes are kept separate. The population proofs are III.14.4 → III.15, and III.13. The practical route is III.16.5 → III.15.5 → III.17, initialized by III.12–14. The state route is Volume V (V.16.1).

### Formula index and dependencies

| Goal | Primary formulas | Earlier dependency |
|---|---|---|
| Conditional CIR cumulants | III.3.1 | I.6, II.5.1 |
| Integrated variance and return moments | III.4–5 | I.10.2, II.7.4–6 |
| Endpoint covariances | III.6 | II.5.3–4 |
| Magnitude/phase of the marginal CF | III.5.6 | II.11.1 |
| Return covariances and mixed cumulants | III.7–9 | I.8.2, II.8 |
| Connected CF–square rows; shift-matrix shape recovery | III.9.2a, III.9.3a, III.13.4 | II.8.3a, I.7.4 |
| General feature covariance / spectral amplitudes; pseudo-covariance; rank-one log modes | III.10, III.10.4 | I.8–9, I.8.4 |
| Persistence from observable sequences; windows; isolation with known/estimated rates | III.11–12, III.11.3, III.12.4–5 | II.8.2–4 |
| Aggregation and horizon contrasts | III.14.5 | II.2.4, I.9.2 |
| Jump frequency contrasts and profiles; frequency landmarks | III.15.4–5 | II.11, IV.A.7–8 |
| Leverage asymmetry $M_{12}-M_{21}=C_L$; $C_V$ link | III.9.1 | I.7.4, III.19.2 |
| Lag/window/gap design rules (D-optimal gaps) | III.11.3, III.12.4 | II.9.3b, IV.A.6–8, III.19.4 |
| Long-run covariance aids; variable projection and envelope gradient | III.16.4–5 | I.9.2, II.9.2 |
| Nuisance-removal algebra; parameter-to-signature map | III.17.5, III.18.5 | — |
| Finite-cumulant population inversion | III.13 | II.7.2, II.8.4 |
| Multihorizon and high-frequency inversion | III.14 | I.5, I.7–8 |
| Jump and drift inversion | III.15 | I.3, II.11 |
| Empirical calibration and uncertainty | III.16–18 | II.9–10 |

### Editorial and verification notes

This volume consolidates the original pasted research notes (notably their high-frequency identification argument) and subsequent discussions, with additional derivations for integrated variance, absolute-return dependence, the finite-cumulant inversion and statistical information bounds. The notation is aligned with the actual files for Volumes I and II. No filtering algorithm or new numerical parameter fit is included. The accompanying verification script checks selected identities against independent normalized matrix-exponential transforms and population inversion. Numerical checks are not a formal proof or a finite-sample calibration guarantee. All results use independent factors and independent centered normal jump marks; changing these assumptions requires rederivation.

A pass against the identity atlas (`double_heston_identity_atlas.md`) added the following, citing atlas IDs:

| Added | Atlas source |
|---|---|
| III.5.6 | JMP-09 |
| III.9.2a | COV-05, COV-07 |
| III.9.3a | COV-04 |
| Frequency-domain residue relation in III.13.4 | COV-09 |
| Pseudo-covariance remark in III.10.2 | DEP-02 |
| III.10.4 | GAM-03 |
| Shift-polynomial remark in III.11.2 | LAG-08 |
| III.11.3 | LAG-03 |
| III.12.4 | LAG-05, LAG-02 |
| III.12.5 | LAG-06, LAG-07 |
| III.14.5 | HOR-01, HOR-04 |
| III.15.4 | JMP-04, JMP-05 |
| III.15.5 | JMP-03, JMP-10 |
| Covariance aids in III.16.4 | INF-01, INF-02, SPEC-04 |
| III.16.5 | EST-04, EST-06, EST-07, EST-02 |
| III.17.5 | INF-06, atlas §15.3 |
| III.18.5 | atlas §15.2, §16.4 |

These are algebraic consequences of identities already verified in I–II and the atlas checks. Specifically, the atlas checks cover the JMP-05 contrast inversion, and the II.8.3a check covers the connected row. Two relations were also checked separately in 40-digit arithmetic, though not yet in `verify_volume_iii.py`. The residue relation in III.13.4 had worst discrepancy $1.1\times10^{-43}$ over three factors and three frequencies. The III.15.4 inversion recovered $\sigma_J$ and $\lambda$ to within $1.3\times10^{-38}$ with an added quadratic error $0.000123u^2$. The dyadic windows and the experimental remarks are historical, and their evidence belongs in VI.

### Numerical spot checks

Companion: [verify_volume_iii.py](verify_volume_iii.py), requires `mpmath`. Run `python verify_volume_iii.py` from this directory. The script compares the conditional and stationary moment formulas, unequal-duration one-sided covariances, raw squared-return covariance, and population inversion formulas against independent calculations with the normalized matrix exponential. It uses 55-digit arithmetic and three two-factor parameter regimes (including Feller-violating factors and positive leverage). Exact population moments, not empirical observations, are inputs to the inversion.

Results: **168/168 checks passed** at the stated tolerance; maximum scaled discrepancy $2.493\times10^{-46}$, using $|a-b|/\max(|a|,|b|,10^{-20})$. All ten structural parameters and deterministic drift were recovered in each regime from exact mixed and marginal cumulants; each factor's three-duration inversion also passed. An initial verification comparison omitted subtraction of the later/earlier marginal log transform in the one-sided derivative check; the corrected check uses the derivative of the normalized log dependence, as required by III.9.2. The formula itself was unchanged.

For III.14.4 the maximum relative difference between the scaled high-frequency coefficient and its asymptotic limit across the six factors was 0.8990, 0.008206, 0.0008232 and 0.00008235 at frequencies $10^3,10^4,10^5,10^6$ respectively (daily bars). These are finite-frequency convergence diagnostics, not exact equality checks. They also show why a theoretical limit may need extremely large arguments. No claim is made about reliable estimation at such frequencies.

**Next:** Volume IV derives the mixed-mode expansion of III.10.3 (IV.7.3), the CIR transition of I.6 (IV.2) and the Fourier-weighted endpoint kernel of I.10.3 (IV.9–10). IV.A gives exact sampling covariances and information-optimal designs (IV.A.2–8), and IV.B gives additional estimating equations (IV.B.1–11). Volume V uses these for positive state representations, observation matrices (V.3), exact-kernel quadrature, filtering and numerical likelihood evaluation (V.10–16).
