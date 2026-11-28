# Double Heston with cross-factor correlation
## Volume C.2 — Higher cumulants and the cross-factor gap mode

**Scope.** C.1.5 showed that, to first order, the four cross-correlations $\epsilon=(a,b,c_{12},c_{21})$ of C.1.0 are invisible in all first and second moments. This volume finds where they first become visible. It expands the score C.1.3 in the transform arguments and in the gap between two bars. Identifiers are `C.2.n`; other volumes are cited as `I.n.m`, `C.1.n`, etc. Units are years, gaps are durations, and $\mathcal A_\nu(\tau)=(1-e^{-\nu\tau})/\nu$, with $\mathcal A_j=\mathcal A_{\kappa_j}$. As in C.1, $E_\times=\gamma_1\gamma_2\sqrt{s_1s_2}=E\sqrt{V_1}E\sqrt{V_2}$.

**Main results.**
- (C.2.1) The forward tilted scale $\hat s$ of C.1.2 obeys the Riccati equation dual to Volume I's $D$. It has the same coefficients, with $\alpha$ and $c$ exchanged.
- (C.2.2) Across a zero-argument gap, both the forward and backward quantities decay exactly like single CIR modes. The C.1.3 integrand over a gap is therefore an explicit closed form.
- (C.2.3) **Cross-mode theorem.** As a function of the gap $g$ between two bars, the independent model's two-return log transform and all of its parameter tangents contain only single-factor modes $X_j^n$ and $gX_j^n$, where $X_j=e^{-\kappa_jg}$. The correlation score contains the **cross-factor modes** $X_1^nX_2^m$ with $n,m\ge1$, starting with $X_1X_2=e^{-(\kappa_1+\kappa_2)g}$. The cross-mode content cannot be absorbed by any change of the eleven Volume I parameters. It is the structural source of identification.
- (C.2.4) **Selection rules**, verified:
  - $M_{11}$ and $M_{21}$ carry no cross mode in any direction.
  - $M_{12}=\operatorname{cum}(R_A,R_B,R_B)$ carries it for $b,c_{12},c_{21}$.
  - $M_{22}$ carries it for all four directions.
  - The return–return correlation $a$ is therefore visible first in the squared-return autocovariance.
- (C.2.5) Closed-form leading cross-mode amplitudes for $\partial M_{12}$ ($b,c_{12},c_{21}$) and $\partial M_{22}$ ($a$). (C.2.6) The one-bar $\partial_a\kappa_3$.
- (C.2.7) **Caveat.** The cross rate $\kappa_1+\kappa_2$ lies close to $\kappa_2$ when $\kappa_1\ll\kappa_2$. Sums of single-factor exponentials then reproduce the correlated lag curves to within $10^{-8}$–$10^{-10}$ relative. The signature is exact but numerically weak. Its strength is quantified in C.3.

**Verification.** `sage/15_correlated_modes.py`, 54 checks, all pass:
- (A) the dual Riccati, to $\le5\times10^{-10}$ (finite-difference limited);
- (B) the gap structure and closed gap integrand, to $\le5\times10^{-16}$;
- (C) for $\partial M_{ab}(g)$, $(a,b)\in\{11,21,12,22\}$, four directions and two parameter points ($\kappa=(3,8)$ well separated, $\kappa=(3,25)$), an exact fit on the predicted mode basis (relative residual $\le6\times10^{-13}$) with a nonzero $X_1X_2$ amplitude wherever predicted. The base-model $M_{12},M_{22}$ fit their single-factor bases (II.8.3);
- (D) the four closed-form amplitudes of C.2.5 against the fitted ones, to $\le10^{-6}$ relative ($\le10^{-9}$ for $c_{12},c_{21},b$), and C.2.6 to $10^{-11}$.

The score itself is verified against Monte Carlo in C.1.

### 1. Forward–backward Riccati pair

**(C.2.1) Dual Riccati.** Along a piece with argument $\zeta$, with $b=\eta\zeta-\kappa$ and $c=(\zeta^2-\zeta)/2$,
$$\boxed{\frac{d\hat s}{dt}=c\,\hat s^2+b\,\hat s+\alpha,\qquad \hat s(\text{stationary start})=s,}\qquad\text{compare}\qquad \frac{dD}{d\tau}=\alpha D^2+bD+c\ \ \text{(I.5.1)}.$$
*Proof.* The forward product satisfies $\mathsf M'=\mathsf M\,\mathsf A(\zeta)$. With $N=sA-L$ and $G=F-sB$ one finds $N'=bN+\alpha G$ and $G'=-cN$. The quotient $\hat s=N/G$ then satisfies the stated equation. ∎

At $\zeta=0$ the fixed point is $\hat s=s$. Its Taylor hierarchy is the forward analogue of II.7. The first coefficient is $\hat s=s\,[1+\zeta(\eta-\tfrac s2)\mathcal A(t)]+O(\zeta^2)$, i.e. $P=-(\eta-\tfrac s2)\mathcal A(H)\,z+O(z^2)$ (I.7.4). The backward value is $D=-\tfrac12\mathcal A(r)\zeta+O(\zeta^2)$ (II.7). The C.1.3 integrand is a closed expression in these two solutions.

### 2. Zero-argument gaps

**(C.2.2) Exact gap structure.** Take a gap $[0,g]$ with $\zeta=0$ between an earlier block with forward response $P_j$ and a later block with backward response $Q_j$ (I.7.4, IV.A.2.2). Put $x_j=e^{-\kappa_jt}$, $y_j=e^{-\kappa_j(g-t)}$ and $X_j=x_jy_j=e^{-\kappa_jg}$. Then exactly
$$1-\hat s_j/s_j=P_jx_j,\qquad \frac{s_jD_j}{1-s_jD_j}=Q_jy_j,\qquad S_j=s_j\frac{(1-P_jx_j)(1+Q_jy_j)}{1+P_jQ_jX_j},\qquad D_j=\frac{Q_jy_j}{s_j(1+Q_jy_j)}.$$
Only the $b$ term of C.1.3 survives in a gap. Its integrand is
$$\sigma_1\sigma_2\gamma_1\gamma_2\sqrt{S_1S_2}\,D_1D_2=\frac{\sigma_1\sigma_2E_\times}{s_1s_2}\prod_{j=1}^2\frac{Q_jy_j\sqrt{1-P_jx_j}}{\sqrt{(1+Q_jy_j)(1+P_jQ_jX_j)}}.$$
Both decays are the $n=1$ Laguerre mode (IV.4.2): the tilted end-state law relaxes as $e^{-\kappa t}$, as does the start loading. The denominator $1+P_jQ_jX_j$ is the single-factor ratio of I.8.2. The same structure holds for the pre-history before the first bar, with $P_j=0$.

### 3. The cross-factor gap mode

**(C.2.3) Theorem.** Let bars $A$ (length $H$, argument $z$) and $B$ (length $T$, argument $w$) be separated by a gap $g$. Assume $\kappa_1,\kappa_2$ are incommensurate and $(z,w)$ lie in the domain $|P_jX_j|,|Q_jX_j|<1$ of I.8.4. Then
$$\partial_\epsilon\log\Psi(z,w;g)=\sum_{n,m\ge0}\big[K^\epsilon_{nm}(z,w)+g\,L^\epsilon_{nm}(z,w)\big]X_1^nX_2^m,$$
with $L^\epsilon_{nm}\neq0$ only for $n,m\ge1$ (gap resonances of the $b$ term). In the independent model,
$$\log\Psi=\log\Phi_H(z)+\log\Phi_T(w)-\sum_jk_j\log(1+P_jQ_jX_j)\qquad\text{(I.8.2, I.8.4)},$$
and every tangent $\partial_\xi\log\Psi$ lies in $\operatorname{span}\{X_j^n,\,gX_j^n\}$: the $\kappa_j$-derivatives produce $gX_j^n$. **Hence every cross-mode coefficient $K^\epsilon_{nm}$, $L^\epsilon_{nm}$ ($n,m\ge1$) is a direction in which the correlated model leaves the independent model's tangent space.** This holds at every order in $(z,w)$, i.e. for the joint CF and not only for cumulants.

*Proof.* In bar $B$, $X_j$ enters only through the incoming scale $s_j(1-P_jX_j)$ (C.2.2). $S_j$ is a Möbius function of that scale, with derivative $\det\mathsf M/(\cdot)^2$. In bar $A$ and the pre-history, $X_j$ enters only through the incoming $D=Q_jX_j/(s_j(1+Q_jX_j))$, again through Möbius maps. Both expand in powers of $X_j$ with $g$-independent coefficients. In the gap, the integrand of C.2.2 is a power series in $x_j$ and $y_j=X_j/x_j$, and term by term $\int_0^gx_1^{e_1}x_2^{e_2}dt=(1-X_1^{e_1}X_2^{e_2})/(e_1\kappa_1+e_2\kappa_2)$. For incommensurate rates this equals $g$ only when $e=0$. The factor $\sqrt{S_1S_2}$, and in the gap $D_1D_2$, multiply series in $X_1$ and $X_2$, which creates the cross monomials. ∎

**Meaning.** In Volume I the log transform is a **sum over factors**, so cross-factor rates appear only in ratio-level and sampling quantities (I.8.4, IV.A.4.2's $\nu_{nm}$), never in log-level means. Correlation is precisely what puts $\nu_{11}=\kappa_1+\kappa_2$ into a log-level population moment.

**(C.2.4) Selection rules.** Each power of $X_j$ costs at least one forward argument $z$ (through $P_j$) or one backward argument $w$ (through $Q_j$). The C.1.3 bracket supplies $\zeta^2$ for $a$, $\zeta D_j$ for $c$, and $D_1D_2$ for $b$, and vanishes in gaps except for $b$. Counting the lowest orders gives, for the $(z^a w^b)$ mixed cumulant derivatives (verified, two parameter points):

| | $a$ (return–return) | $b$ (variance–variance) | $c_{12}$, $c_{21}$ (cross-leverage) |
|:--|:--|:--|:--|
| $\partial M_{11}$ | $0$ | $X_1,X_2$ | $X_2$ resp. $X_1$ |
| $\partial M_{21}$ | $X_1,X_2$ | $X_1,X_2$ | $X_1,X_2$ |
| $\partial M_{12}$ | $X_1,X_2$ | **$X_1X_2$** + single | **$X_1X_2$** + single |
| $\partial M_{22}$ | **$X_1X_2$** + single | **$X_1X_2$, $gX_1X_2$** + single | **$X_1X_2$** + single |

Here "single" means within $\{X_j,X_j^2\}$. $\partial M_{21}$ uses only single modes of degree 1, which is the same form as the base $M_{21}$ (II.8.3, $n\le\min(a,b)$). So $M_{21}$ is absorbable exactly as in C.1.5. In $\partial M_{12}$ the predicted basis also admits $X_j^2$, which base $M_{12}$ ($n\le1$) cannot produce either. Its presence is allowed by the counting but not separately certified here.

**Interpretation.**
- $M_{12}(g)=\operatorname{Cov}(R_t,R_{t+g}^2)$-type, the leverage/volatility-feedback statistic of III.9, is the first place where variance–variance and cross-leverage correlation leave a fingerprint. The fingerprint is a third decay rate $\kappa_1+\kappa_2$ next to the two own-factor rates.
- $M_{22}(g)$, the squared-return autocovariance, is the first place where $a=\langle W_1,W_2\rangle$ leaves one.

### 4. Closed-form leading amplitudes

**(C.2.5) Cross-mode amplitudes.** For bars $H$ (earlier) and $T$ (later), with $\nu=\kappa_1+\kappa_2$, $p_j=-(\eta_j-\tfrac{s_j}2)\mathcal A_j(H)$, $\varepsilon_j(r)=r\eta_j-s_j(r-\mathcal A_j(r))$ and $\varphi_j(t)=(\eta_j-\tfrac{s_j}2)\mathcal A_j(t)$, the coefficients of $X_1X_2$ are:
$$\begin{aligned}
\partial_{c_{12}}M_{12}\big|_{X_1X_2}&=\tfrac14\,\sigma_2E_\times\,s_1\,\mathcal A_1(T)\mathcal A_2(T)\,\mathcal A_\nu(H),\\
\partial_{c_{21}}M_{12}\big|_{X_1X_2}&=\tfrac14\,\sigma_1E_\times\,s_2\,\mathcal A_1(T)\mathcal A_2(T)\,\mathcal A_\nu(H),\\
\partial_{b}M_{12}\big|_{X_1X_2}&=\tfrac12\,\sigma_1\sigma_2E_\times\,\mathcal A_1(T)\mathcal A_2(T)\,\big[\Gamma_{\rm gap}+\Gamma_A+\Gamma_{\rm pre}\big],\\
\partial_aM_{22}\big|_{X_1X_2}&=E_\times\Big[\tfrac14s_1s_2\,\mathcal A_1(T)\mathcal A_2(T)\mathcal A_\nu(H)+(\eta_1-\tfrac{s_1}2)(\eta_2-\tfrac{s_2}2)\,\mathcal A_1(H)\mathcal A_2(H)\mathcal A_\nu(T)\Big],
\end{aligned}$$
with
$$\begin{aligned}
\Gamma_{\rm gap}&=\tfrac12\Big(\frac{p_1}{\kappa_2}+\frac{p_2}{\kappa_1}\Big),\\
\Gamma_A&=\int_0^He^{-\nu r}\Big[\varepsilon_1(r)+\varepsilon_2(r)+\tfrac12\sum_j\varphi_j(H-r)-\tfrac12\sum_js_j\mathcal A_j(r)\Big]dr,\\
\Gamma_{\rm pre}&=e^{-\nu H}\Big[\frac{\varepsilon'_1+\varepsilon'_2}{\nu}+\frac{s_1\mathcal A_1(H)/2}{2\kappa_1+\kappa_2}+\frac{s_2\mathcal A_2(H)/2}{\kappa_1+2\kappa_2}\Big],\qquad \varepsilon'_j=\varepsilon_j(H)-s_j\mathcal A_j(H).
\end{aligned}$$

- $\Gamma_A$ is elementary: $\int_0^He^{-\nu r}r\,dr=[1-(1+\nu H)e^{-\nu H}]/\nu^2$, $\int_0^He^{-\nu r}\mathcal A_j(r)dr=[\mathcal A_\nu(H)-\mathcal A_{\nu+\kappa_j}(H)]/\kappa_j$, and $\int_0^He^{-\nu r}\mathcal A_j(H-r)dr=[\mathcal A_\nu(H)-e^{-\kappa_jH}\mathcal A_{\kappa_{j'}}(H)]/\kappa_j$ with $j'$ the other factor.
- *Derivation.* Expand the C.1.3 integrand to order $zw^2$ (resp. $z^2w^2$) and first order in each $X_j$, region by region:
  - gap, C.2.2;
  - bar $A$: Möbius response $\partial D/\partial D_{\rm in}=e^{rb(z)}/F^2$, whose $z$-coefficient is $e^{-\kappa r}\varepsilon(r)$;
  - pre-history: Q-coordinates.
- The $c$ amplitudes come from bar $A$ alone. The $a$ amplitude comes from the bars only.
- *Signs.* The $c_{12}$ and $c_{21}$ amplitudes have the sign of the correlation. For $b$, all three regions contribute and partially cancel. At the verification point the bar-$A$ term dominates.

**(C.2.6) One-bar third cumulant.**
$$\partial_a\kappa_3(R_\tau)=3E_\times\sum_j(\eta_j-s_j)\,\frac{\tau-\mathcal A_j(\tau)}{\kappa_j}.$$
The other one-bar derivatives $\partial_{b,c_{12},c_{21}}\kappa_3$ follow from the same hierarchy: second-order $D$ coefficient from II.7, forward coefficient from C.2.1, and the pre-history of C.2.2 for $b$. The script prints them; their closed forms are left unexpanded here. They have the same single-factor $\tau$-shapes as the independent model's $\kappa_3(\tau)$ and give no structural signature on their own.

### 5. How strong is the signature?

**(C.2.7) Exponential collinearity.** The theorem guarantees local identifiability in principle, given exact lag curves. It says nothing about precision. At $\kappa=(3,25)$ the cross rate is 28, against 25 for the fast factor. Even at the well-separated $\kappa=(3,8)$, rates 6, 8, 11, 16, the best fit of $\partial M_{12}(g)$ and $\partial M_{22}(g)$ by single-factor modes $\{X_j,X_j^2,gX_j,gX_j^2\}$ leaves only $10^{-8}$–$10^{-10}$ relative residual. Sums of exponentials are a notoriously ill-conditioned basis. The cross mode is therefore a *small-angle* departure from the independent tangent space. Its statistical value must be computed with the exact long-run covariance, which is done in C.3.

### Sources and status

- Derivations: this volume (2026-11-27), on C.1.2–C.1.3, I.5–I.8, II.7–II.8, IV.4.2 and IV.A.4.2 (cross rates $\nu_{nm}$).
- Verified numerically by `sage/15_correlated_modes.py` (54 checks).
- The $X_j^2$ content of $\partial M_{12}$ and closed forms of $\partial_{b,c}\kappa_3$ are *not* separately certified.
