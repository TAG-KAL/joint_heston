# Double Heston with independent jumps
## Volume IV.B — Additional estimating equations and structural identification

Companion to Volumes III, III.19, IV and IV.A. This supplement builds a library of **returns-only, filter-free estimating equations**. Its aim is to improve structural calibration by designing observable statistics that distinguish persistence, variance dispersion, gamma shape, leverage and independent jumps. The new equations include matched-horizon directional cancellation, finite-frequency gamma-shape curvature, a three-return leverage identity, and finite-frequency jump inversion. Other sections consolidate and extend earlier formulas into a common estimation framework.

### 0. Conventions

Use the stationary physical-measure model of Volume I, with two independent CIR factors, independent centered Gaussian compound-Poisson marks, ordered speeds $0<\kappa_1<\kappa_2$, and fixed deterministic drift $m$ unless noted. No Feller restriction is needed for these stationary identities when $k,s>0$. Use $z=iu$ on the Fourier axis; derivatives with respect to $z$ are MGF derivatives, not derivatives with respect to $u$. A base bar has duration $\delta$. All gaps are between the **end** of an earlier return and the **start** of a later return. A gap of zero means adjacent nonoverlapping returns. **Units:** in every formula of this volume durations $H,T,L$ and gaps $g$ are in **years** (so $x_j(g)=e^{-\kappa_jg}$); the numerical examples of IV.B.12 quote gaps in **bars** ($g_{\rm yr}=g_{\rm bars}\delta$), as IV.A does throughout (IV.A writes $e^{-\nu g\delta}$ with integer $g$). For durations $H,T$ (in years in the formulas), let

$$\mathcal A_j(H)=\frac{1-e^{-\kappa_jH}}{\kappa_j},\quad x_j(g)=e^{-\kappa_jg},\quad s_j=\frac{\sigma_j^2}{2\kappa_j},\quad k_j=\frac{\theta_j}{s_j},\quad w_j=k_js_j^2,\quad \eta_j=\rho_j\sigma_j,\quad \chi_j=2\eta_j/s_j-1.$$

The full marginal transform is $\Phi_H(z)$ and the joint transform of the two returns is $\Psi_{H,T,g}(z,v)$. Define $\mathcal R=\Psi/(\Phi_H\Phi_T)$, and $\mathscr L=\log\mathcal R$ on a consistent branch near the arguments of interest. The exact stationary identity is

$$\mathscr L_{H,T,g}(z,v)=-\sum_j k_j\log[1+P_{j,H}(z)Q_{j,T}(v)x_j(g)].$$

Retain the signed orthonormal Laguerre convention of IV.3. Let $p_{j,n}(H)=[z^n]P_{j,H}(z)$ and $q_{j,n}(H)=[z^n]Q_{j,H}(z)$ (ordinary Taylor coefficients). In particular $q_{j,1}(H)=-s_j\mathcal A_j(H)/2$, $p_{j,1}(H)=\chi_jq_{j,1}(H)$, and $(1-z)P_{j,H}(z)=(\chi_j+z)Q_{j,H}(z)$. Denominators and logs are used only where defined; cross-multiplied residuals are preferable with noisy CFs. Population identifiability does not imply finite-sample precision. All moment equations below use stationary observations; empirical centering and normalization must be accounted for in their sampling covariances.

**Sources of the conventions.** $s_j,k_j,w_j,\eta_j$ are I.2.1. The stationary identity above is I.8.2 (canonical; its spectral derivation is IV.7.3), with I's second argument $w$ and later duration $T_0$ written here as $v$ and $T$. The directional identity $(1-z)P=(\chi+z)Q$ is I.7.4 (also II.7.3, IV.6.4), and the Taylor coefficients $q_1,p_1,p_2,q_2$ are II.7.2–7.3. Also $\mathcal A_j(H)=g_{j,H}(0)=s_{j,H}/(\kappa_js_j)$ ($g$ of I.5.2, $s_\tau$ of I.6.2), and $q_{j,1}=-s_j\mathcal A_j/2$ follows from $Q=sgc/G$ (I.7.4). Identities that use $(1-z)P=(\chi+z)Q$ (IV.B.2.2, IV.B.3, IV.B.7.1) need the phase-bearing leg to be a **single bar**; for piecewise-frequency patterns see IV.A.2.2.

**Local notation (disambiguation).** Here $T$ and $L$ are bar **durations**, not I.7.2's terminal function $T=(L-sA)/G$ or the Möbius entry $L$. $F_{H,T,g},G_{H,T,g}$ (IV.B.1.2) and $B_{H,T,g}$ (IV.B.3) are directional return responses, not the Möbius entries $F,B,G=F-sB$ (which appear here only as $G_{j,H}$ in IV.B.8.1 and $G$ in IV.B.9.2). III.9.2a/9.3a use the opposite letters ($\mathcal G$ forward, $\mathcal F$ reverse). $B_J(u)$ is the jump exponent, $B=\partial_hF$ in IV.B.11 the influence derivative, and $B_j(z)$ (IV.B.3) the modal amplitude of the start-only response, not IV.6.3's normalized loading $B_a$: $B_j^{\rm IVB}=-b_{e_j}(R_T)B^{\rm IV}_{e_j}$. $M_{ab}$ is a mixed **cumulant** (IV.B.2, IV.B.4.4), not V.3.1's Laguerre observation matrix $M_{ab}(r)$. $U,V$ are the coth coefficients in IV.B.5 and whitened Jacobian blocks in IV.B.10.2. $K_j$ (IV.B.5) is an amplitude constant, distinct from III.14.1's $K_H=-kp_1(H)$, and $K_{ba}$ (IV.B.9.1) is a block coefficient. The amplitudes $a_j,b_j$ of IV.B.1.1 are $\sqrt{k}$-normalized loadings whose product is the II.8.4/III.7.2 covariance amplitude $a_j$; the proof of IV.B.2.2 uses $a,b,c$ in the II.8.4 sense.

## IV.B.1. Fundamental-only directional correlations

**(IV.B.1.1) Polynomial-degree restriction.** For square-integrable real features $f(R_A),h(R_B)$, IV.7 gives

$$\operatorname{Cov}(f(R_A),h(R_B))=\sum_{(n,l)\ne(0,0)}a_{nl}(f)b_{nl}(h)e^{-(n\kappa_1+l\kappa_2)g}.$$

Here $a_{nl}$ is the stationary end-mode loading of the earlier block, and $b_{nl}$ the start-mode loading of the later block. Since the endpoint CF projections start at total order $n+l$, polynomial features of degree $d$ have no loadings above degree $d$. Thus if either feature is linear in the return, the covariance contains only two fundamental modes. The exact linear loadings for factor $j$ are

$$a_j(R_H)=-\sqrt{k_j}p_{j,1}(H),\qquad b_j(R_H)=\sqrt{k_j}q_{j,1}(H).\tag{IV.B.1.1}$$

(The modal expansion and degree cutoff are canonical in IV.7.1–7.2; (IV.B.1.1) is their explicit $d=1$ evaluation via IV.6.3, equivalently the $z$-derivatives at 0 of the centered weighted moments $-\theta\phi P$, $\theta\phi Q$ of II.5.3 divided by $\sqrt{w_j}$, and of IV.A.2.2's $\mu A_{10},\mu B_{10}$. IV.A.4.1 restates the expansion with gaps in bars.)

**Connection (→ I.8.4, I.8.2):** for phase features the modal amplitudes are explicit from the ratio expansion, $\operatorname{Cov}(e^{zR_A},e^{vR_B})=\Phi_H(z)\Phi_T(v)\sum_{(n,l)\ne0}\frac{(k_1)_n(k_2)_l}{n!\,l!}(-P_{1,H}Q_{1,T})^n(-P_{2,H}Q_{2,T})^le^{-(n\kappa_1+l\kappa_2)g}$. Since $Q_T(v)=O(v)$, a linear later leg ($\partial_v|_0$) keeps only $n+l=1$. The normalized (log) responses of IV.B.1.2 carry only rates $n\kappa_j$; unrestricted (ratio-type) dictionaries as in IV.B.6.3 also carry cross rates $n\kappa_1+l\kappa_2$.

Examples of the other feature: centered square, signed square, absolute return, tail indicator, bounded phase $e^{iuR}$, model-derived mode projection. Raw covariances with nonlinear features need not be jump-independent. The normalized directional CF responses below are jump-independent in population. The LRV still depends on jump parameters.

**(IV.B.1.2) Two normalized one-sided derivatives.** Define

$$F_{H,T,g}(z)=\partial_v\mathscr L_{H,T,g}(z,0)=\frac{\operatorname{Cov}(e^{zR_A},R_B)}{\Phi_H(z)},$$
$$G_{H,T,g}(z)=\left.\partial_a\mathscr L_{H,T,g}(a,z)\right|_{a=0}=\frac{\operatorname{Cov}(R_A,e^{zR_B})}{\Phi_T(z)}.$$

Then

$$F=-\sum_jk_jq_{j,1}(T)P_{j,H}(z)x_j(g),\qquad G=-\sum_jk_jp_{j,1}(H)Q_{j,T}(z)x_j(g).\tag{IV.B.1.2}$$

(= II.8.2, canonical, with $w\to v$; also = III.9.2 with $(w,T_0)\to(v,T)$. III.9.2a/9.3a name the forward response $\mathcal G$ and the reverse $\mathcal F$, the opposite of $F,G$ here.)

Direct estimation can use the complex residual $\widehat{E[e^{zR_A}(R_B-\widehat\mu_B)]}-\widehat\Phi_H(z)F_\Theta(z)$ and its reversed counterpart. Stack real and imaginary parts. A common-root fit to several frequencies, durations and directions uses all equations rather than dividing two noisy estimated residues.

**(IV.B.1.3) Bounded approximation to a linear feature.** For a frozen reference scale $s_R>0$ (IV.A.11's $s_R$; formerly written $b$ here, renamed to avoid the Riccati $b(z)$ and the loadings $b_j$), let $X=R/s_R$ and $S_\epsilon(X)=\sin(\epsilon X)/\epsilon$. The statistic $S_\epsilon(R_B/s_R)e^{iuR_A}$ equals the difference of two phase patterns with frequencies $(u,+\epsilon/s_R)$ and $(u,-\epsilon/s_R)$, divided by $2i\epsilon$. It is bounded and its exact expectation and LRV follow from IV.A.2–4. The estimate of a covariance subtracts the corresponding marginal products; a raw product mean is also an admissible moment.

$$\|S_\epsilon(X)-X\|_2\le\epsilon^2(E|X|^6)^{1/2}/6.\tag{IV.B.1.3}$$

This follows from $|\sin t-t|\le|t|^3/6$. The error in its covariance with $f$ is at most the right-hand side times $\sqrt{\operatorname{Var}(f)}$. At finite $\epsilon$ higher harmonics are **not** eliminated exactly. Fit the exact finite-$\epsilon$ model mean rather than mislabeling the feature a pure two-mode statistic. Small $\epsilon$ can introduce cancellation in numerical derivatives of the transform; refine and test.

**Connection (→ IV.7.1–7.2):** $X$ has no modal loadings with $|a|\ge2$, so the $|a|\ge2$ loadings of $S_\epsilon(X)$ are those of $S_\epsilon(X)-X$, and by Bessel and IV.7.1 the non-fundamental part of $\operatorname{Cov}(f,S_\epsilon)$ at gap $g$ is at most $e^{-\min(2\kappa_1,\kappa_2)g}\,\epsilon^2(E|X|^6)^{1/2}/6\,\sqrt{\operatorname{Var}f}$. At the IV.B.12.2 gaps $\ge42$ bars the "not exactly two-mode" caveat is quantitatively negligible.

## IV.B.2. Reconstructed variance and leverage curves at matched horizons

**(IV.B.2.1) Equal durations.** With mixed cumulants $M_{ab}=\partial_z^a\partial_v^b\mathscr L(0,0)$, the III.19 identities ((III.19.e1)–(III.19.e2) of §III.19.2, canonical for $H=T$; the general case is (IV.B.2.2)) are

$$C_V(g)=4M_{11}(g)+2[M_{12}(g)-M_{21}(g)]=\sum_jw_j\mathcal A_j(H)^2x_j(g),$$
$$C_L(g)=M_{12}(g)-M_{21}(g)=\sum_j\theta_j\eta_j\mathcal A_j(H)^2x_j(g).$$

The first curve is exactly the covariance of the two total integrated variance intervals. Its positive amplitudes prevent cancellation; the second is signed. They use observable return cumulants only and eliminate independent jumps and constant drift at the population level. The modal amplitude of $C_V$ is $2(2a+c_c-b_c)$ in the notation of III.13.2, which uses the same combination; positivity of its amplitudes is IV.4.3 applied to $f=v$.

**Connection (→ I.2.3, II.5.2a, I.1.3–1.4, II.7.4): time-domain proof.** Integrating $\operatorname{Cov}(V_r,V_{r'})=\sum_jw_je^{-\kappa_j|r-r'|}$ over the two bars gives $V_{H,T}(g)=\operatorname{Cov}(I_H^{\rm early},I_T^{\rm late})$ directly, since $\int_0^H\!\int_0^Te^{-\kappa(H-s+g+t)}dt\,ds=\mathcal A(H)\mathcal A(T)e^{-\kappa g}$. With $M_A=\int_A\sqrt V\,dW$ the earlier bar's martingale return, $L_{H,T}(g)=\operatorname{Cov}(M_A,I_B)$: the signed leverage curve is the covariance of the earlier martingale return with later integrated variance. Since $R=M-I/2+$ jumps $+$ drift, $M_{11}^{H,T}=\operatorname{Cov}(R_A,R_B)=\tfrac14V-\tfrac12L$ and $\operatorname{Cov}(R_A,I_B)=L_{H,T}-\tfrac12V_{H,T}$. This proves (IV.B.2.2) without Taylor-coefficient bookkeeping.

**(IV.B.2.2) New unequal-duration extension.** At unequal durations the naive difference $M_{12}^{H,T}-M_{21}^{H,T}$ no longer has the above leverage expression. Instead compare the nonlinear feature at the SAME duration $H$, first earlier and then later. Define $M_{ab}^{H,T}(g)$ with the first duration $H$ and second duration $T$. Put

$$L_{H,T}(g)=M_{12}^{T,H}(g)-M_{21}^{H,T}(g),\quad V_{H,T}(g)=4M_{11}^{H,T}(g)+2L_{H,T}(g).$$

Then

$$\boxed{V_{H,T}(g)=\sum_jw_j\mathcal A_j(H)\mathcal A_j(T)x_j(g),\quad L_{H,T}(g)=\sum_j\theta_j\eta_j\mathcal A_j(H)\mathcal A_j(T)x_j(g).}\tag{IV.B.2.2}$$

(Canonical for unequal durations; (III.19.e1)–(III.19.e2) are the case $H=T$, where $L_{H,H}=M_{12}-M_{21}$. This removes the "equal durations only" restriction of §III.19.2, §III.19.7 and III.13.1.) Proof: the fundamental mixed-cumulant amplitudes (II.8.4) are $a=-kp_1(H)q_1(T)$, $b=-2kp_2(H)q_1(T)$ and $c_{\rm swap}=-2kp_1(T)q_2(H)$. The directional coefficient identity (II.7.3) gives $p_2(H)=\chi q_2(H)+(\chi+1)q_1(H)$. Hence $c_{\rm swap}-b=2k(\chi+1)q_1(H)q_1(T)$, and $4a+2(c_{\rm swap}-b)=4kq_1(H)q_1(T)$. Insert $q_1=-s\mathcal A/2$. Also $M_{11}^{H,T}=M_{11}^{T,H}$ at equal gaps.

**(IV.B.2.3) Modal parameter equations.** For each fitted mode define the positive $V$ amplitude $v_j$ and signed $L$ amplitude $l_j$. Then

$$w_j=\frac{v_j}{\mathcal A_j(H)\mathcal A_j(T)},\qquad \frac{\eta_j}{s_j}=\frac{l_j}{v_j},\qquad \chi_j=2l_j/v_j-1.\tag{IV.B.2.3}$$

(Canonical; at $H=T$ this is (III.19.e3) of §III.19.2, whose amplitudes $A_{V,j},A_{L,j}$ are $v_j,l_j$ here. Here $v_j$ is an amplitude, not the second transform argument $v$.) Together with $k_j$ from IV.B.4.2 or IV.B.5.2, $s_j=\sqrt{w_j/k_j}$; this supplies the "$k_j$ from higher harmonics" that §III.19.2 needs and gives finite-statistic routes at $\eta=s/2$ where III.13.3–13.4 and III.14.1 fail.

**Connection (→ §III.19.3, §III.19.5; CONFIRMED numerically in the IIIa×IV.B review):** at the IV.B.12.2 parameters the fast/slow amplitude ratio of $C_V$ is $0.327$ (1-day bars), $0.204$ (5-day), $0.053$ (20-day), always below $w_2/w_1\approx0.37$, so the $C_V$ curve is slow-dominated at every positive gap (crossover gap negative). The fast rate $\kappa_2$ must then come mainly from $C_L$ at daily bars (amplitude ratio 1.10), short gaps, and the start-only response of IV.B.3, not from $C_V$.

This gives a common positive mixture for persistence, independent of the sign of leverage. The start-only reconstruction below preserves this advantage at nonzero frequency. Sample estimates can violate positivity: use a structural fit, not absolute values or clipping as an algebraic inversion. Units: covariance of integrated variance has return-to-the-fourth units, while cumulants in the model are of dimensionless log returns; rescaled returns require the corresponding powers of the scale restored before combining cumulants of different orders.

## IV.B.3. Matched-horizon start-only response

**(IV.B.3.1) Cancellation at arbitrary frequency.** Use the matched directional comparison $F_{H,T,g}(z)$ and $G_{T,H,g}(z)$ so that the phase-bearing bar always has duration $H$ and the linear anchor always has duration $T$. Define

$$\boxed{B_{H,T,g}(z)=\frac{(1-z)F_{H,T,g}(z)-G_{T,H,g}(z)}{z}.}\tag{IV.B.3.1}$$

Substitute (IV.B.1.2) and $p_1(T)=\chi q_1(T)$, $(1-z)P_H=(\chi+z)Q_H$. The resulting exact identity is

$$\boxed{B_{H,T,g}(z)=-\sum_j k_j q_{j,1}(T)Q_{j,H}(z)x_j(g).}\tag{IV.B.3.2}$$

It has only fundamental modes and depends on the starting response $Q$ alone. Write $B_j(z)=-k_jq_{j,1}(T)Q_{j,H}(z)$ for its modal amplitude; then the modal amplitude of $G_{T,H}$ is $G_j(z)=\chi_jB_j(z)$. Thus $G_j(z)-\chi_jB_j(z)=0$ at every tested frequency. A complex ratio is not necessary: estimate the real $\chi_j$ jointly across frequencies using the covariance metric. This survives the first-order blind regime $\eta=s/2$ ($\chi=0$): $G_j=0$, but $B_j$ is nonzero near zero away from the origin since $q_1(H)q_1(T)\ne0$.

(Canonical for unequal durations. For $H=T$, $G_j=\chi_jB_j$ is the residue relation III.9.3, $zg_j=\chi_j[(1-z)f_j-g_j]$, and $z\Phi_\delta B_{\delta,\delta,g}$ is the channel $\mathcal E$ of III.9.3a; its shift-matrix eigenvectors $(1,\chi_j)$ are the modal pairs $(B_j,G_j)$. This realizes the "reverse orientation at $\eta=s/2$" advice of IV.8.5 and the remedy II.7.3 asks for when $p_1=0$.)

**Connection (→ II.5.3): physical meaning.** Since $E[e^{zR_H}(V_{j,\rm start}-\theta_j)]/\Phi_H=\theta_jQ_j$ and $E[e^{zR_H}(V_{j,\rm end}-\theta_j)]/\Phi_H=-\theta_jP_j$,
$$B_{H,T,g}(z)=\sum_j\tfrac12\mathcal A_j(T)x_j(g)\,E[e^{zR_H}(V_{j,\rm start}-\theta_j)]/\Phi_H(z),$$
a Fourier-weighted start-variance moment (the analogous end-variance form gives $F$). It involves only the joint law of $(R,V_{\rm start})$, which is why it survives $\chi=0$; $(1-z)F-G$ is the two-bar version of II.5.3's end-minus-start identity.

**(IV.B.3.3) Removable zero-frequency singularity.** The numerator in (IV.B.3.1) is $O(z^2)$ and the response extends analytically to $B(0)=0$. Its derivative is

$$B'(0)=-\sum_j k_jq_{j,1}(T)q_{j,1}(H)x_j(g)=-V_{H,T}(g)/4.$$

Likewise $L_{H,T}(g)=-2[G_{T,H,g}'(0)+B_{H,T,g}'(0)]$. This recovers the mixed-cumulant formulas without separate polynomial calculations. In III.19 terms, the cumulant curves of §III.19.2 are the $z\to0$ derivatives of the frequency responses of §III.19.6, so finite-$u$ responses continue $C_V,C_L$ and $G_j=\chi_jB_j$ is the per-frequency leverage equation. Near $z=0$ use Taylor coefficients (all-order $q_n$ engine II.7.6; mixed-cumulant generating rule II.8.3; matrix Taylor recursion II.10.2) or an undivided residual, not direct subtraction and division by a tiny frequency.

**(IV.B.3.4) Observable cross-multiplied equation.** Let $f=\operatorname{Cov}(e^{zR_H^{\rm early}},R_T^{\rm late})$, $r=\operatorname{Cov}(R_T^{\rm early},e^{zR_H^{\rm late}})$ (local symbols: here $r$ is a covariance, not a return or ratio). Both phase-bearing marginals are $\Phi_H(z)$. Then

$$\boxed{(1-z)\widehat f-\widehat r-z\widehat\Phi_H(z)B_\Theta(z)=0.}\tag{IV.B.3.4}$$

This is an estimating equation (population zero), not an equality expected to hold exactly in a finite sample. Include the original directional equations if useful, but recognize their linear dependence with this residual. Its usefulness is the structural shape and numerical conditioning, not automatic creation of new information. Compare the LRV-weighted sensitivity of the transformed and original dictionaries.

## IV.B.4. Gamma-shape equations from finite-frequency harmonic curvature

**(IV.B.4.1) One phase and two derivatives.** For fixed arbitrary $z$, set $\mathscr C_{H,T,g}(z)=\partial_v^2\mathscr L_{H,T,g}(z,0)$. Exact differentiation gives

$$\boxed{\mathscr C_{H,T,g}(z)=\sum_j\{-2k_jq_{j,2}(T)P_{j,H}(z)x_j(g)+k_j q_{j,1}(T)^2P_{j,H}(z)^2 x_j(g)^2\}.}\tag{IV.B.4.1}$$

(= II.8.3a at $b_0=2$, canonical; also = III.9.2a $\mathcal C$. It is the $v^2$ coefficient, times $2!$, of the $n=1,2$ terms of I.8.4's log series.) Proof: the first two terms in $-k\log(1+PQx)$ are $-kPQx+kP^2Q^2x^2/2$. Extract the coefficient of $v^2$ and multiply by $2!$. If $f_j(z)=-k_jq_{j,1}(T)P_{j,H}(z)$ denotes the first-derivative residue, and $c_j^{(2)}(z)$ the coefficient of $x_j^2$ in $\mathscr C$, then

$$\boxed{c_j^{(2)}(z)=f_j(z)^2/k_j,\qquad k_j=f_j(z)^2/c_j^{(2)}(z).}\tag{IV.B.4.2}$$

(Source law: I.8.4's log-coefficient law $A_{j,n}=A_{j,1}^n/(nk_j^{n-1})$ with $b_j=P_{j,H}(z)Q_{j,T}(v)$ read at order $v^2$. It is the one-sided, log-coordinate form of IV.7.3's shape ratio $k=C_1^2/(2C_2-C_1^2)$ for $\mathcal R$ and of §III.19.7's $C_{20}/C_{10}^2=(k+1)/(2k)$: the $x^2$ residue of $\log\mathcal R$ is $C_2-C_1^2/2=C_1^2/(2k)$. As $z\to0$, $f_j\sim a_jz$, $c_j^{(2)}\sim(a_j^2/k_j)z^2$, recovering III.13.1's $d_j=2a_j^2/k_j$. It is the finite-frequency completion of III.9.2a and an alternative to III.18.5's noisy second-mode route.) No fourth-order derivative in the phase-bearing argument is needed. The ratio is complex algebraically but the true result is positive real. Do not replace the square by modulus squared; fit the complex equation $k_jc_j^{(2)}-f_j^2=0$ with real $k_j>0$. This is a finite-frequency extension of the $M_{22}$ harmonic method (III.13). Even if $p_1(H)=0$, $P_H(z)$ need not vanish at a nonzero frequency; indeed $p_2(H)=-s\mathcal A_H/2$ when $\eta=s/2$. Select frequency and horizon via IV.A, not by maximizing $|P|$ alone. Distinct roots $x_j$ are insufficient if $2\kappa_1=\kappa_2$ creates a spectral collision (IV.5.2 lists the rates; §III.19.5 "modes collide"). Only this collision matters here: the cross mode $\kappa_1+\kappa_2$ is absent from $\mathscr L$ and hence from $\mathscr C$ (IV.7.3; the log is additive over factors), so $\mathscr C$ and the joint cumulant $M_{22}$ (II.8.4) carry only $\kappa_j,2\kappa_j$ (four rates), whereas $\operatorname{Cov}(R_A^2,R_B^2)=M_{22}+2M_{11}^2$ also carries $\kappa_1+\kappa_2$ (five rates; IV.7.2, II.8.5). Use known first-order coefficients, additional frequencies/durations or fit all structural parameters jointly; direct unstructured exponential separation is then invalid.

**(IV.B.4.3) Observable tilted second cumulant.** For centered $Y=R_B-E[R_B]$, write $\mu=\Phi_H(z)$, $h_1=E[e^{zR_A}Y]$, $h_2=E[e^{zR_A}Y^2]$, $v_B=E[Y^2]$. Then

$$\mathscr C=h_2/\mu-(h_1/\mu)^2-v_B.$$

A ratio-free pair of population equations is

$$h_1-\mu F_\Theta=0,\qquad h_2-\mu(v_B+\mathscr C_\Theta+F_\Theta^2)=0.\tag{IV.B.4.3}$$

Use empirical analogues with joint influence functions. This requires a quadratic feature, not a fourth raw moment on both sides. It may still be noisy and shares information with the first-derivative and marginal statistics.

**(IV.B.4.4) Higher-order recovery when the first coefficient vanishes.** If the first nonzero $P$ coefficient is $p_r$, let $a_r=-k r!p_rq_1$ be the modal amplitude in $M_{r,1}$. In $M_{2r,2}$ the second harmonic equals $(2r)!k p_r^2q_1^2$. Hence

$$k=\frac{\binom{2r}{r}a_r^2}{d_r},\quad d_r=[x^2]\,M_{2r,2}\quad\text{(one resolved mode)}.\tag{IV.B.4.4}$$

**Only $r\in\{1,2\}$ occurs** (II.7.3: $p_n=\chi q_n+(\chi+1)\sum_{i<n}q_i$): $p_1=\chi q_1=0$ forces $\chi=0$, and then $p_2=q_1=-s\mathcal A/2\ne0$ for $H>0$. For $r=2$, $k=6a_2^2/d_2$ with $a_2=-2kq_1(H)q_1(T)=-v_j/2$, i.e. the blind-regime $M_{21}$ amplitude is $-\tfrac12$ of the IV.B.2 $V$-curve amplitude. (Algebra checked in the II×IV.B review. $r=1$ is II.8.4/III.13.1, $k=2a^2/d$; $r=2$ is III.13.3's "alternative harmonics".) The first-harmonic coefficient is $(a_{2r,1}a_{r,2})/a_r$ if the indicated modal amplitudes are defined and $a_r\ne0$. The case $r=1$ is III.13; $r=2$ permits recovery in the $p_1=0$ regime, but invokes a sixth-order mixed derivative and is likely noisy. The finite-frequency method or start-only multihorizon method is preferable to blindly increasing moment order.

## IV.B.5. Multihorizon recovery without the first-order leverage amplitude

Fix the linear-anchor duration $T$ and let the phase-bearing duration $H$ vary. By IV.B.3 the modal amplitude is $B_j(H,z)=K_jQ_{j,H}(z)$ with $K_j=-k_jq_{j,1}(T)=k_js_j\mathcal A_j(T)/2=\theta_j\mathcal A_j(T)/2>0$ (using $ks=\theta$, I.2.1). This constant does not vanish when $\eta_j=s_j/2$. Recover $\kappa_j$ from common roots and extract amplitudes before taking reciprocal. The derivation below is single-factor, conditional on successful modal separation.

For $b=\eta z-\kappa$, $c=(z^2-z)/2$, $d=\sqrt{b^2-4\kappa sc}$, the Möbius formula gives

$$\frac1{B(H,z)}=U\coth(dH/2)+V,\quad U=\frac{d}{2Ksc},\quad V=\frac{-b-2sc}{2Ksc}.\tag{IV.B.5.1}$$

(This is the closed form of the $Q$-Riccati equation II.7.1 via $1/Q_H=G/(sgc)=f/(sgc)-1$ and $f/g=\tfrac d2\coth(dH/2)-\tfrac b2$ of I.5.2; $b,c,d$ are I.4.2/I.5.2 with $\alpha=\kappa s$, and $d$ is the complex CIR rate of IV.10.1 on the branch $d(0)=\kappa$ fixed in IV.10.1–10.2. The Möbius and three-duration algebra below is canonical in III.14.1–14.3, which uses $K_H=-kp_1(H)$; here only $K$ and the $k$ formula change.)

For phase durations $h,2h,3h$, put $Y_a=1/B(ah,z)$ and $r=(Y_3-Y_2)/(Y_2-Y_1)$. Then $C^2=(1+r)/(1-3r)$, $C=\coth(dh/2)$, $d=h^{-1}\log[(C+1)/(C-1)]$. Recover $U=(Y_2-Y_1)/(\coth(dh)-C)$ and $V=Y_1-UC$. Branches are continued from $d(0)=\kappa$ or otherwise jointly constrained; the construction excludes zero denominators and aliasing. It follows that $dV/U=\kappa+(s-\eta)z-sz^2$. For $z=iu\ne0$,

$$\boxed{s=\frac{\Re(dV/U)-\kappa}{u^2},\quad \eta=s-\frac{\Im(dV/U)}{u},\quad k=\frac{d}{Us^2c\mathcal A(T)}.}\tag{IV.B.5.2}$$

Equivalently, with $K=\theta\mathcal A(T)/2$, $\theta=d/(U\,s\,c\,\mathcal A(T))$, which avoids dividing by $s^2$. Alternatively use $w$ from IV.B.2 and $k=w/s^2$. Then $\theta=ks,\sigma=\sqrt{2\kappa s},\rho=\eta/\sigma$. These are generic finite-population inversion identities, not a guarantee of global uniqueness at an arbitrary single frequency or under coincident roots. The previous reverse-only inversion III.14 requires $K=k(\eta-s/2)\mathcal A(T)\ne0$; the matched-horizon formula removes that particular restriction. If $\eta=s$, the simple low-order formula based on $(\chi-1)^{-1}$ also fails, but the new multihorizon inversion is applicable under its other conditions. This is the concrete witness to IV.3.5's caveat: returns identify $s$, hence $k=w/s^2$, from first-mode start responses at nonzero frequency, through the frequency dependence of $d$, without second-harmonic residues.

**Connection (→ II.2.4; CONFIRMED to 30 digits in the II×IV.B review):** the marginal horizon curvature $\partial_\tau^2\log\phi_\tau(z)=k(\eta z+sc)\dot Q_\tau(z)$ sees the same start response, so for one factor $\partial_HB(H,z)/\partial_H^2\log\phi_H(z)=s\mathcal A(T)x(g)/[2(\eta z+sc)]$ is horizon-invariant. On $z=iu$, $\eta z+sc=-su^2/2+iu(\eta-s/2)$. This is a jump- and drift-free overidentifying restriction linking single-bar horizon statistics to lagged directional ones (it requires modal separation, since the marginal has no gap).

**Observation design.** Start with $H$ near the characteristic timescale of the target mode and use an anchor duration $T$ for which $|q_1(T)|$ and statistical sensitivity remain substantial. $H,2H,3H$ is an algebraic choice, not a statistical optimum. Model-derived rules (pilot values; all are seeds for the information criterion, not optima):
- *Arithmetic horizons generalize.* By I.5.4 ($\mathsf M_{ah}=\mathsf M_h^a$) and Cayley–Hamilton, numerator and denominator of $Y_a=1/B(ah,z)$ satisfy $X_{a+1}=\operatorname{tr}(\mathsf M_h)X_a-e^{bh}X_{a-1}$ (roots $e^{(b\pm d)h/2}$), so any $N\ge3$ arithmetic horizons can be fit by least squares (Prony in the horizon index, as III.12 in the gap index). Recurrence CONFIRMED; the estimator is a suggestion.
- *Phase step $h$.* With unit error in $r$ and $z\to0$ ($d\to\kappa$), the coth inversion's relative error amplification for $\kappa$ is $74,20,7.1,4.9,7.4,14,68$ at $\kappa h=.25,.5,1,1.8,3,4,6$: best near $\kappa_jh\approx1.8$, i.e. $|d|h$ of order 1–3, avoiding $\coth\to1$ and $\coth\approx2/(dh)$ (unverified; IIIa×IV.B and IV×IV.B reviews). That is $h\sim1/\kappa_j$–$2/\kappa_j$ (IV.8.5 timescales; $\mathcal A_H$ saturates at $1/\kappa$, §III.19.7): about 13 bars for the fast and 150 bars for the slow mode at $\kappa=(3,35)$. The IV.B.12.1 check horizons 5, 10, 15 days ($\kappa_2h\approx0.7$) are fine for identity checks but poorly conditioned for estimation.
- *Anchor $T$.* $|q_1(T)|=s\mathcal A(T)/2$ is monotone in $T$ and reaches $1-e^{-1}$ of its ceiling at $T=1/\kappa_j$. Against linear-leg noise $\propto\sqrt T$, $\mathcal A(T)/\sqrt T$ is maximized where $2\kappa Te^{-\kappa T}=1-e^{-\kappa T}$, $\kappa_jT^*=1.2564$ (about 9 bars fast, 106 bars slow); a heuristic ignoring jump variance and the LRV.
- *Statistical choice.* Choose $H,T$ (and frequency) by IV.A.8.3a target-profiled selection with $\psi=(s_j,\eta_j,k_j)$, using IV.A.2–4 for the exact means and LRV of the single-bar phase / linear-anchor pairs.

Fitting all horizons directly to the Möbius expression avoids reciprocal/coth inversion noise. Enforce a common $\kappa,s,\eta,k$ over frequencies and directions. Check $G_j=\chi_jB_j$, curvature residues, and $w=ks^2$ as overidentifying restrictions; account for their joint sampling covariance.

## IV.B.6. Laguerre-derived observable features and instruments

**(IV.B.6.1) Oracle population feature.** For each nonconstant tensor mode $a=(n,l)$ and a bar of duration $H$, define $m_a^e(r)=E[\ell_a(V_{\rm end})\mid R_H=r]$, $m_a^s(r)=E[\ell_a(V_{\rm start})\mid R_H=r]$. From IV.8,

$$m_a^e(r)=\frac{\mathcal F^{-1}[\Phi_H(iu)A_a(iu)](r)}{p_H(r)},\quad m_a^s(r)=\frac{\mathcal F^{-1}[\Phi_H(iu)B_a(iu)](r)}{p_H(r)}.$$

The Fourier convention is inverse $(2\pi)^{-1}\int e^{-iur}(\cdot)du$. The $A_a,B_a$ are the normalized end/start loadings of IV.6–8; $p_H$ is the total return density including independent jumps. (= IV.8.1–8.2, canonical, where they are written $m_a^{\rm end/start}=h_a/p_R$; same Fourier convention.) The projections are static single-bar conditional expectations, not sequential filters over a history; but they are exactly the first step of V's filter: $m_a^e(r)=M_{a0}(r)/M_{00}(r)=c_{1,a}$, the Laguerre filter step V.3.1 from the stationary prior $c_0=e_0$, and $m_a^s(r)=M_{0a}(r)/M_{00}(r)$, the one-bar smoother coefficient (V.12.3), with $M_{00}=p_H$ (here $M_{ab}(r)$ is V's observation matrix, not a cumulant). They can be tabulated exactly on a return grid by the FFT inversion of V.4.1/V.10.1, without any dictionary. By conditional Jensen they are square-integrable and have variance at most one under the defining model. Their shapes typically are not simple polynomials.

The following are admissible observable statistics with all feature functions frozen at a pilot $\Theta_*$:

$$E_\Theta[m_{a,*}^e(R_A)R_B],\quad E_\Theta[R_A m_{a,*}^s(R_B)],\quad E_\Theta[m_{a,*}^e(R_A)m_{b,*}^s(R_B)].\tag{IV.B.6.1}$$

Center by the appropriate model marginals when targeting covariance. Because only the first two have one linear leg, they retain exactly two fundamental modes. The last generally contains infinitely many. A pilot feature need not remain centered or normalized at another candidate model. Recompute the theoretical mean, not the empirical feature definition, during optimization; otherwise include the derivative of that definition. When a pilot is estimated from the same data, propagate the design-selection uncertainty or use sample splitting/cross-fitting with appropriate temporal separation.

**(IV.B.6.2) Projection coefficients and approximate implementation.** Use a real feature dictionary $f(r)$ (bounded trigonometric, bin indicators, or polynomials of adequate moments). At the pilot, form $\Sigma=\operatorname{Cov}(f,f)$ and $d_a^{e/s}=E[(f-Ef)\ell_a]$. The best linear observable mode predictor is $d_a^\top\Sigma^+(f-Ef)$ with variance $d_a^\top\Sigma^+d_a$ (= IV.8.3, canonical). This is a single-bar mean-square criterion. To target structural parameters replace the metric by the LRV of the actual lagged estimating statistics and target their derivatives as in IV.A.6. A mode projection may be large yet almost collinear with another mode's projection, providing little unique information. Use the nuisance projection of IV.8.4 or soft penalties, with validation at neighboring parameter vectors. IV.8's example quantifies the risk: only 0.17% (start) and 16.85% (end) of the fast-mode explained variance survives nuisance nulling.

**Choosing the dictionary from the model (replaces hand-picked frequencies/bins).** (i) The model's own basis is the Laguerre endpoint loadings (IV.6.3, IV.7.1; V.3.1), and the oracle features of IV.B.6.1 can be tabulated directly (V.10.1), so a dictionary is needed only to compute the LRV through phase patterns; the candidate-model mean of a frozen tabulated feature follows from the transfer form of IV.B.9.1 (V.14.1). (ii) For a phase dictionary $f=e^{iu_bR_H}$ everything is closed-form: $d_a^e=\Phi_H(iu_b)A_a(iu_b)$, $d_a^s=\Phi_H(iu_b)B_a(iu_b)$ (IV.A.2.2), and $\Sigma$ consists of marginal CF values $\Phi_H(i(u_b-u_c))-\Phi_H(iu_b)\Phi_H(-iu_c)$; IV.B.6.1 is its dense-Fourier limit, and IV.A.2.2's pattern loadings extend it to multi-interval features. (iii) Choose frequencies near maximizers of the per-mode visibility $|\Phi_H(iu)A_a(iu)|^2/(1-|\Phi_H(iu)|^2)$ (end; $B_a$ for start; IV.6.3), which for a fundamental mode is $k_j|\Phi_H|^2|P_{j,H}|^2/(1-|\Phi_H|^2)$; for a real cos/sin pair use the $2\times2$ whitening of IV.8.3. One cos/sin pair near standardized $u\approx1$ already reaches 93–98% of IV's oracle first-mode fraction, and the IV.8 example's six-frequency sine/cosine dictionary reaches ≈99.97% of the fast-mode oracle. Bin indicators should be dropped in favour of phases or justified separately. The final selection still uses the information metric (IV.A.6, IV.B.10).

For a fixed phase approximation $f(r)=\sum_b c_b e^{iu_b r}$ (coefficients satisfy conjugacy for real functions), compute the mean and LRV of all products exactly by IV.A. A bin or general function can instead be represented by a Fourier integral with truncation/error checks. The theoretical covariance of $R^a e^{iuR}$ features is obtained by differentiating multibar phase patterns in auxiliary Fourier arguments and multiplying by $i^{-a}$ for each derivative in a real frequency; in the MGF variable $z$ no $i$ factors enter. Mixed powers on shared intervals are derivatives of the SAME joint transform, not products of independent marginal moments. For disjoint blocks, use the corresponding differentiated endpoint loadings in the spectral tail. Interchange derivatives and expectations only with adequate integrability. High-order derivatives, particularly near cancellation, should be checked against recurrence (II.7.6, II.8.3, II.10.2; the $i^n$ chain factor is II.1.1) or multiprecision arithmetic.

**(IV.B.6.3) Matrix-valued correlation family.** With centered early/end dictionary $f$ and late/start dictionary $h$, let the loadings be column vectors $a_j,b_j$. For polynomial-degree-restricted pairs (one linear leg), the observable cross-covariance is a sum of two rank-one matrices $\sum_j a_j b_j^\top x_j(g)$ (possibly some amplitudes zero). (Orientation: earlier/end features index the rows here; IV.7.4, canonical, writes the transpose $\sum b_aa_a^\top$ with later features in rows.) Consequently the $r=2$ Hankel pencil of III.12.3 is **exact** (no harmonic leakage) for any sub-dictionary with one linear leg. For unrestricted dictionaries use all spectral modes. Whitening by same-bar covariances assesses modal visibility; whitening by the LRV of the lagged statistics assesses parameter information. Do not confuse the two: they are the same whitened-projection lemma $v_\perp=(I-UU^+)v$ in two metrics (IV.8.4 with $\Sigma$ on modal loadings; IV.B.10.2/IV.A.7.1 with $\Omega$ on parameter Jacobians). Shared-root variable projection and Hankel methods (IV.7.4, III.12.3) can initialize the fit; use exact structural means for final GMM.

## IV.B.7. Time-asymmetry estimating equations

**(IV.B.7.1) Matched time reversal.** For equal-duration bars, $\mathscr A(z,v;g)=\mathscr L(z,v;g)-\mathscr L(v,z;g)$. At unequal durations swap the durations as well as the arguments. With the single-factor identity (generalizing I.8.3 and (III.19.e7)–(III.19.e8) of §III.19.6 to unequal durations; a two-line corollary of I.7.4/II.7.3 applied at each duration, cf. IV.6.4; canonical here)

$$P_H(z)Q_T(v)-P_T(v)Q_H(z)=\frac{(\chi+1)(z-v)Q_H(z)Q_T(v)}{(1-z)(1-v)},$$

we obtain the exact logarithmic asymmetry

$$\boxed{\mathscr A_{H,T}(z,v;g)=-\sum_j k_j\log\frac{1+P_{j,H}(z)Q_{j,T}(v)x_j(g)}{1+P_{j,T}(v)Q_{j,H}(z)x_j(g)}.}\tag{IV.B.7.1}$$

Each factor contributes zero when $\eta_j=0$. More generally the observable asymmetry can cancel across factors or at particular arguments. For any $H,T$ the lowest mixed terms keep the equal-duration form: the $zv$ coefficient is $M_{11}^{H,T}-M_{11}^{T,H}=0$, the $z^2v$ coefficient is $\tfrac12[M_{21}^{H,T}-M_{12}^{T,H}]=-\tfrac12L_{H,T}$ and the $zv^2$ coefficient is $\tfrac12[M_{12}^{H,T}-M_{21}^{T,H}]=\tfrac12L_{T,H}$; since $L_{H,T}$ of (IV.B.2.2) is symmetric in $H,T$, the lowest term is $L_{H,T}(g)(zv^2-z^2v)/2$, the §III.19.6 form with $C_L\to L_{H,T}$ (CONFIRMED by algebra and numerically at $H\ne T$ to 40 digits; this replaces an earlier caveat that the unequal-duration terms "need not be antisymmetric"). Independent jumps cancel from the normalized population asymmetry, but may inflate its sampling noise. Equal arguments give zero numerator in the factor difference even at unequal horizons. With logs ill-conditioned, use a joint residual $\widehat\Psi_{H,T}(z,v)-\widehat\Psi_{T,H}(v,z)\exp(\mathscr A_\Theta)$, or the difference divided by neither marginal nor joint transform. The product of marginal transforms is the same in both orientations, so the ratio of joint transforms equals the ratio of normalized transforms. This identity assumes nonoverlap and matched gaps.

**(IV.B.7.2) Real observable contrasts.** Choose paired real functions $f,h$; estimate $\operatorname{Cov}(f(R_A),h(R_B))-\operatorname{Cov}(h(R_A),f(R_B))$ for equal durations, or match durations as above. Select $f,h$ including signed magnitudes, even/odd components, cos/sin and upper/lower tail features. The expectation is computed by IV.7. A contrast is not an additional independent measurement if the two constituent covariances are already in the dictionary. When both leverages are zero, independent stationary reversible CIR factors, independent return noises conditional on variance, independent stationary-increment jumps and deterministic drift imply time reversal of the return sequence in law (with durations reversed). Hence odd-under-reversal statistics have zero mean. (Transform-level reason: at $\chi_j=-1$, I.7.4 gives $P=-Q$, so IV.6.2's $F^\ell_{ab}=F^\ell_{ba}$ and the two-endpoint return-weighted operator is self-adjoint in $L^2(\pi)$, extending IV.2.3's variance-only reversibility; I.8.3 is the two-bar case. Prose duplicates: III.9.1 "equality does not prove reversibility", III.5.6 "zero leverage does not imply zero marginal phase".) The converse from any finite set of such statistics is not established model-free. Within the parametric model (unverified): the first-order term in $x_j$ of (IV.B.7.1), $k_j(\chi_j+1)(z-v)Q_{j,H}(z)Q_{j,T}(v)/[(1-z)(1-v)]$, vanishes at one pair $z\ne v$ with $Q_j\ne0$ only if $\chi_j=-1$, so with modes resolved over at least two gaps a finite set of normalized asymmetry statistics does test $\eta_j=0$. Free numerical check: at zero leverage the left and right spectral tails of IV.A.4.1 for matched feature pairs coincide.

**(IV.B.7.3) Leverage direction versus marginal skew.** The forward and reverse mixed cumulants isolate directional leverage even though negative return skew can arise from the finite-duration diffusion drift as well. For zero-mean symmetric independent jump marks, odd marginal jump cumulants vanish; jumps can change standardized skewness via variance. Do not identify $\rho$ from standardized skewness alone. Use asymmetry, odd marginal cumulants, and the even marginal shape jointly.

## IV.B.8. Jump residual estimating equations and finite-frequency inversion

**(IV.B.8.1) Marginal residual.** Define the diffusion-plus-drift marginal $\Phi_D(H,z)=e^{mzH}\prod_j G_{j,H}(z)^{-k_j}$. The independent jump residual on the real Fourier axis is positive real:

$$\frac{\Phi_H(iu)}{\Phi_D(H,iu)}=\exp[-H B_J(u)],\quad B_J(u)=\lambda(1-e^{-\sigma_J^2u^2/2}).$$

(Canonical sources: $B_J$ is (III.19.e9) of §III.19.8 and $B_J(u)=-L_J(iu)/\tau=-\tau^{-1}\log\Phi_{J,\tau}(iu)$ with $L_J$ of II.11.2 and $\Phi_{J,\tau}$ of I.3.1; so $\Phi_D=\Phi_H/\Phi_{J,H}$ (I.3.1, I.7.1), and the residual is III.15.2's $L_{\rm ind}$ on the Fourier axis. Drift grouping: here $e^{mzH}$ is grouped with the diffusion; V.2.1 groups it with the jumps, $\mathcal J=e^{mz\delta}\Phi_J$, so do not double-count or omit it when combining with V.13.5.)

The same $B_J(u)$ applies to every horizon after diffusion removal. Hence $[\log\Phi_H-\log\Phi_D(H)]/H$ is horizon invariant with continuous logarithms. Its imaginary part is zero for the centered Gaussian marks. Fit $\widehat\Phi_H(iu)-\Phi_D(H,iu)e^{-HB_{J,\Theta}(u)}=0$ to avoid division by a small diffusion CF. The residual is still affected by the uncertainty in the diffusion parameters; estimate the joint covariance, including all cross terms. Drift if unknown is an extra nuisance direction. Phase residuals test the assumed centered symmetric marks only under correct diffusion specification.

**Connection (→ II.9.2, II.2.4):** at fixed $(\kappa_j,s_j,\eta_j,\sigma_J)$, $\log\Phi_\tau(z)-zE[R]$ is exactly linear in $(\theta_1,\theta_2,\lambda)$ (II.9.2), so the residual fit across frequencies and horizons can profile these by linear least squares and search only $\sigma_J$ and the shapes; this softens the "identified diffusion" requirement of IV.B.8.2. II.2.4 gives a division-free horizon-derivative form, $-B_J(u)=\partial_\tau\log\Phi_\tau(iu)-imu-\sum_j[\theta_jc+k_j(\eta_jz+s_jc)Q_{j,\tau}]$ at $z=iu$. **Benchmark gap:** horizon invariance needs two horizons at the same *physical* $u$; IV.A.11's $u=c/(s_R\sqrt H)$ scaling never does this (at $c=1.3$, $H=1,5,20$ give $u=94.7,42.3,21.2$), so this overidentifying restriction is absent from the IV.A.11 and IV.B.12.2 benchmarks.

**(IV.B.8.2) New two-frequency inversion.** Choose $u\ne0$ and $\sqrt2 u$. Set $a=B_J(u)$ and $\varrho=B_J(\sqrt2u)/B_J(u)$ (written $\varrho$, formerly $r$, because III.15.4's $r=e^{-\varsigma}$ equals $\varrho-1$). For finite positive $\lambda,\sigma_J$, let $q=e^{-\sigma_J^2u^2/2}\in(0,1)$. Then $\varrho=(1-q^2)/(1-q)=1+q\in(1,2)$, so

$$\boxed{\sigma_J^2=-\frac2{u^2}\log(\varrho-1),\qquad \lambda=\frac{a}{2-\varrho}.}\tag{IV.B.8.2}$$

This is an exact population inversion at two finite frequencies; it requires identified diffusion parameters and nonzero jump residual. It does not require the high-frequency plateau or fourth cumulants. At small $u$ the ratio approaches 2, and near saturation the ratio approaches 1, making the inversion sensitive. Candidate frequencies should resolve the bend ($\sigma_J^2u^2/2$ of order one), while the total observed CF remains measurable. In empirical calibration fit both residuals structurally, including multiple horizons and covariance weights; do not clamp a noisy ratio outside $(1,2)$ to an admissible value.

This is III.15.4's one-contrast ratio in disguise ($\mathsf K(u)/[-g_J(u)]=2-\varrho$), which is **not** invariant to quadratic-in-$u$ diffusion error; when the diffusion is uncertain use III.15.4's robust three-frequency contrast ($u,\sqrt2u,2u$).

**Jump frequencies: model-derived landmarks, each with its criterion** (pilot $\sigma_J$; these are seeds, not optima):
- $u=\sqrt2/\sigma_J$ ($\sigma_J^2u^2/2=1$): peak of $|\partial_{\sigma_J}\log\Phi_J(iu)|$ at fixed $\lambda$ in $(\lambda,\sigma_J)$ coordinates (II.11.2; §III.19.8 log-size landmark), **and** minimizer of the $\varrho$-sensitivity of (IV.B.8.2): with $x=\sigma_J^2u^2/2$, $|\partial\log\sigma_J^2/\partial\varrho|=1/(xe^{-x})$, smallest at $x=1$. The pair $(\sqrt2/\sigma_J,\,2/\sigma_J)$ gives $\varrho=1+e^{-1}\approx1.37$. This trades against $|\partial\log\lambda/\partial\varrho|=1/(1-q)$, which favours higher $u$.
- $u\approx1.23/\sigma_J$: peak $\log\sigma_J$ sensitivity of III.15.4's contrast.
- $u_{1/2}=\sqrt{2\log2}/\sigma_J=1.1774/\sigma_J$: $q=1/2$, $\varrho=1.5$, the midpoint of $(1,2)$ (IV.A.8.1's other jump frequency).
- In $(\log J_2,\gamma)$ coordinates the sensitivity is monotone in $u$ (no peak).
- The statistically meaningful choice maximizes the nuisance-profiled information $I_{\psi\mid\nu}$ (IV.A.7.1, IV.A.8.3a) with $\psi$ the jump block; IV.A.11's standard errors (e.g. log $J_2$ .088, log $\gamma$ .197 under its greedy design) quantify the precision attainable by this inversion.

At the IV.B.12.2 benchmark ($\sigma_J=.025$, $s_R=.01373$): $\sqrt2/\sigma_J\approx56.6$, standardized $us_R\approx.777$, so the hand-chosen standardized $.9$ ($\approx1.16\sqrt2/\sigma_J$) sits near the bend; $.9$ is not paired with a $\sqrt2$ partner, so (IV.B.8.2) is not applicable on that grid. The bounded phase moments may provide a useful alternative to very noisy fourth and sixth cumulants.

**(IV.B.8.3) Moment restrictions and Gaussian boundary.** For $E_{2n}$ the marginal cumulant minus its diffusion contribution, $E_{2n}=H\lambda(2n-1)!!\sigma_J^{2n}$. Thus $E_2=HJ_2$, $E_4=3HJ_2^2\gamma$, $E_6=15HJ_2^3\gamma^2$, where $J_2=\lambda\sigma_J^2$, $\gamma=1/\lambda$. In particular $3E_2E_6=5E_4^2$; odd residual cumulants vanish. These are overidentifying restrictions with joint uncertainty. At fixed $J_2>0$ and $\gamma=0$,

$$B_J(u)=J_2u^2/2,\quad \left.\partial_\gamma B_J(u)\right|_0=-J_2^2u^4/8.$$

(Canonical: $E_{2n}$ is III.15.1 (with $\delta\to H$) and II.11.1, and $3E_2E_6=5E_4^2$ follows from III.15.1's ratio rule; the Gaussian limit is I.3.2, III.15.3 and II.11.3 ($\partial_\gamma L_J=\tau J_2^2u^4/8$). In V's notation $\log\phi_J=L_J=-\delta B_J$; the full $(\log J_2,\gamma)$ gradient and its boundary limits are V.13.5, and boundary profiling is V.16.2. IV.A.9 states the same boundary caveat.)

The derivative exists in the closed model, and the ratio in (IV.B.8.2) tends to 2. There are no finite separate jump rate/size parameters at the Gaussian boundary. Include it explicitly when testing whether the data distinguish finite jumps; an ordinary interior chi-square or Wald calibration need not be valid. A separate no-jump boundary $J_2=0$ makes $\gamma$ unidentified.

## IV.B.9. Three-return and higher-dimensional estimating equations

**(IV.B.9.1) Connected block moment.** Let three nonoverlapping returns have durations $H,T,L$ and gaps $g_1,g_2$. For centered features $f_1,f_2,f_3$, define the middle-block observation coefficient

$$K_{ba}(f_2)=E_\pi[f_2(R_T)\ell_a(V_{\rm start})\ell_b(V_{\rm end})].$$

Using the Markov property and expanding conditional expectations of the outer blocks gives

$$\boxed{E[f_1(R_A)f_2(R_B)f_3(R_C)]=\sum_{a\ne0,b\ne0}a_a(f_1)e^{-\nu_a g_1}K_{ba}(f_2)e^{-\nu_b g_2}b_b(f_3).}\tag{IV.B.9.1}$$

Here centering excludes constant outer modes. For bounded or polynomial features as used here the required integrability and expansion conditions hold (for general unbounded $f_2$, require convergence of the displayed contraction; one sufficient condition is boundedness or a suitable operator-domain assumption). For bounded $f_2$ this is explicit: $|K_{iu}|\le p_T$ (IV.9.3) and the $L^2(\pi)$ contraction of $P_T$ (IV.4.1) give middle-operator norm $\le\|f_2\|_\infty$, so the series converges absolutely (Cauchy–Schwarz, Bessel), and dropping modes with $\nu>\nu_*$ costs at most $\approx2e^{-\nu_*\min(g_1,g_2)}\|f_2\|_\infty\sqrt{\operatorname{Var}f_1\operatorname{Var}f_3}$ (as IV.7.1). For phase features $K$ is given by IV.6 ($K_{ba}(e^{zR})=\iint\pi(x)\ell_a(x)K_z(x,y)\ell_b(y)\,dx\,dy$, the Laguerre matrix element of I.10.3's endpoint kernel, i.e. $\Phi F^\ell_{ba}$ of IV.6.2); for polynomial features by frequency derivatives.

**Connection (→ V.3.1, V.14.1): transfer-matrix form.** $K(f_2)=M_{f_2}$, V.14.1's $M_f=\int f(r)M(r)\,dr$ (same end-index-first order), with $a_a(f_1)=(M_{f_1})_{a0}$ and $b_b(f_3)=(M_{f_3})_{0b}$. Hence, with $D(g)=\operatorname{diag}(e^{-\nu_ag})$ (V.3.2),
$$E[f_1(R_A)f_2(R_B)f_3(R_C)]=e_0^\top M_{f_3}D(g_2)M_{f_2}D(g_1)M_{f_1}e_0,$$
the V.3 filter with densities replaced by feature weights; it extends verbatim to $m$ blocks, $E[\prod_if_i]=e_0^\top M_{f_m}D(g_{m-1})\cdots M_{f_1}e_0$, supplying every moment needed in IV.B.9.3 and IV.B.10.3. For $f=R^d$, $(M_f)_{ba}=d!\,[z^d]\,\Phi\prod_jF^\ell_{b_ja_j}$ is **banded** ($\sum_j|b_j-a_j|\le d$) because $P,Q=O(z)$; polynomial middle features are therefore exact finite contractions, and the $d=1$ case reproduces the cross-factor cancellation used in IV.B.9.2. (Here $M$ is V's observation matrix, not a mixed cumulant.) This gives two separate gap directions rather than only the sum of gaps. If both outer returns are linear, each outer expansion has only two fundamental modes, leaving at most four terms for an arbitrary middle feature. The middle observation coefficient, not merely the two-block decay, contains additional structural information. This equation can reveal cross-factor compensation even though the latent factors are independent in the stationary prior.

**(IV.B.9.2) New three-linear-return identity.** Specialize to all three returns centered. At the middle bar the normalized one-factor coefficient $F^\ell_{11}(z)=Z(z)-(k+1)P(z)Q(z)$ has derivative $Z'(0)$ because $P(0)=Q(0)=0$. For a centered middle return the derivative of the full marginal CF cancels, leaving $Z'(0)$. Use $Z-PQ=e^{(\eta z-\kappa)T}/G^2$ (I.7.4 with $\Delta_M=e^{bT}$ of I.5.4; also II.7.1) and $(\log G)'(0)=sT/2$ (II.7.4; equivalently the mean return $-\theta T/2$ of I.1.5 via I.7.1) to get

$$Z'(0)=e^{-\kappa T}(\eta-s)T.$$

Off-diagonal fundamental coefficients between different factors vanish for a centered linear middle return: by independence the two distinct factor loadings require at least quadratic frequency order. Thus

$$\boxed{\operatorname{cum}(R_A,R_B,R_C)=\sum_j -\frac{\theta_j(\eta_j-s_j/2)}2\,\mathcal A_j(H)\mathcal A_j(L)e^{-\kappa_j(g_1+T+g_2)}(\eta_j-s_j)T.}\tag{IV.B.9.2}$$

**Second proof (→ I.9.1–9.2; CONFIRMED to $10^{-40}$ in the I×IV.B review):** (IV.B.9.2) is $\partial_{z_1}\partial_{z_2}\partial_{z_3}$ at the origin of $-\sum_jk_j\log(F_{*,j}-s_jB_{*,j})$ from (I.9.2) with $\mathsf M^{\rm seq}=\mathsf M_H(z_1)\mathsf M_{g_1}(0)\mathsf M_T(z_2)\mathsf M_{g_2}(0)\mathsf M_L(z_3)$ (Möbius $F_*,B_*$), with no Laguerre machinery; II.10.5's multibar differentiation is the same route.

The pair covariance of the outer bars at gap $g_1+T+g_2$ has the same factor coefficients without $(\eta_j-s_j)T$. If both are resolved into modal amplitudes $C_{3,j}$ and $C_{2,j}$, then $C_{3,j}/(TC_{2,j})=\eta_j-s_j$. Together with $\chi_j$ from IV.B.3 or $\eta_j/s_j$ from IV.B.2, this provides another scale/leverage relation. It fails when $C_{2,j}=0$ or the ratio $\eta_j/s_j=1$ makes the scale inversion singular. In contrast the start-only multihorizon method does not require this first-order amplitude. These are exact third cumulants of distinct bars, not ordinary uncentered third moments. Independent jumps and constant drift cancel because the intervals are disjoint; overlaps would require different equations. With all three features linear the decay is a function of total gap, so merely repartitioning the same total gap does not add another decay rate; use a nonlinear middle feature for richer shapes.

**(IV.B.9.3) General connected phase cumulants.** Define the joint cumulant of arbitrary phase features $Y_i=e^{iu_iR_i}$ by the partition formula

$$\operatorname{cum}(Y_1,\ldots,Y_m)=\sum_{\mathcal P}(|\mathcal P|-1)!(-1)^{|\mathcal P|-1}\prod_{B\in\mathcal P}E[\prod_{i\in B}Y_i].$$

Each expectation is evaluated by IV.A.2. For three variables this is $E[Y_1Y_2Y_3]-\sum_{\rm cyclic} E[Y_1Y_2]E[Y_3]+2\prod_i E[Y_i]$. For nonoverlapping bars, normalized moments $E[\prod_{i\in B}Y_i]/\prod_{i\in B}E[Y_i]$ eliminate independent jump/drift factors (the $n$-bar proof is the factor $\prod_i\mathcal J_{\tau_i}(z_i)$ of I.9.2, with its overlap caveat); the normalized cumulant of phases inherits this property. Raw phase cumulants are not jump-independent. For linear return cumulants, derivatives of the logarithm of the multibar transform eliminate jumps for genuinely mixed derivatives involving distinct nonoverlapping bars. This distinction prevents incorrectly declaring all nonlinear connected statistics jump-independent.

## IV.B.10. Optimal instruments and efficient estimating equations

**(IV.B.10.1) Fixed dictionary.** Let $h_t$ stack the real primitive statistics, with mean $\mu(\xi)$, Jacobian $D=\partial_\xi\mu$, and LRV $\Omega$. Then an optimally weighted (local) estimating equation is

$$\boxed{D_*^\top\Omega_*^+[\bar h_N-\mu(\xi)]=0.}\tag{IV.B.10.1}$$

(Canonical in IV.A.6.1/6.4, whose one-step update is the Gauss–Newton linearization of this equation with $W=\Omega^+$; also the first-order condition of III.17.1 and IV.8.5's ranking rule. The parameter vector is $\xi$ throughout; the $\Theta$ of IV.B.1–8 denotes the same vector.)

Asterisks indicate a pilot or current outer-iteration point; use a fixed pilot during the inner fit. A two-step or iterated GMM procedure uses a fit from initial weights, then freezes updated weights and solves again. With continuously parameter-dependent weights the derivative of the GMM objective includes derivatives of those weights; the displayed equation is not in general the exact gradient of that continuously updated objective. On the nonsingular covariance range the local information is $D^\top\Omega^+D$. At rank deficiency use identified contrasts rather than pretending all parameters have finite standard errors.

**(IV.B.10.2) Target-specific efficient contrast.** For target $\psi$ and nuisances $\nu$ in chosen coordinates, whiten $V=\Omega^{-1/2}D_\psi$, $U=\Omega^{-1/2}D_\nu$ (on the covariance range). Set $V_\perp=(I-UU^+)V$. The nuisance-orthogonal estimating vector is

$$U_\psi=V_\perp^\top\Omega^{-1/2}[\bar h_N-\mu(\xi)],\qquad \mathcal I_{\psi\mid\nu}=V_\perp^\top V_\perp.$$

It has zero local derivative with respect to nuisance parameters (with frozen weights), not necessarily global immunity. This selects statistics that distinguish parameters after compensation. It is the population optimal linear combination within the dictionary for this criterion, not a full-likelihood efficiency theorem. (= IV.A.7.1, canonical: $V_\perp^\top V_\perp=V^\top(I-UU^+)V$ is the Schur complement $I_{\psi\psi}-I_{\psi\nu}I_{\nu\nu}^{-1}I_{\nu\psi}$; also III.17.5 with $W=\Omega^{-1}$, $X=D_\psi$, $N=D_\nu$, and the Schur complement of §III.19.9 (built from (III.19.e10)). Solving $U_\psi=0$ at frozen weights gives IV.A.8.3a's profiled step. The new content here is the range-restricted $\Omega^{-1/2}$ and the zero-nuisance-derivative remark; the same projection in the same-bar metric is IV.8.4.) A full-likelihood benchmark exists in V: comparing the per-observation OPG information of V.13/V.15.3 with $D^\top\Omega^+D$ via generalized eigenvalues would give per-direction relative efficiencies (unverified suggestion).

**(IV.B.10.3) Finite-history instruments without filtering.** Let $\mathcal Z_t$ consist of a finite observed block (written $\mathcal Z_t$, not $Z_t$, to avoid V.1.2's normalizer $Z_t$), and $Y_t$ of a subsequent nonoverlapping return block or its features. Choose observed instruments $a_i(\mathcal Z_t)$ and future features $b_j(Y_t)$. Use estimating equations

$$E_\xi[a_i(\mathcal Z_t)b_j(Y_t)]-\frac1N\sum_t a_i(\mathcal Z_t)b_j(Y_t)=0,$$

whose population expectation is zero at the generating parameter (or use the opposite sign). Centered covariance versions use marginal residuals too. Means of phase instruments and phase future features follow from the combined block transform; their full LRV follows by overlap splitting and spectral tails. This is a finite-dimensional instrument family that can be enlarged by longer observed blocks and more frequencies. For a chosen finite conditioning block, an exact conditional feature mean can in principle be obtained from joint Fourier inversion and division by the observed block density. This is not a sequential latent-state filter but may become expensive at large block dimension. **Connection (→ V.3.1, V.3.3, V.14):** equivalently and more cheaply, run the signed Laguerre recursion $c_t=M(r_t)c_{t-1}/Z_t$ of V.3.1 over the block from $c_0=e_0$ and evaluate $E[b(Y)\mid\mathcal Z_t]=e_0^\top M_bD(g)c_t$ (phase features: V.3.3's predictive CF); the cost is linear in block length (one 1-D inversion per bar). The one-block case is IV.8.2, and for a future linear return only the end-mode projections $E[\ell_{e_j}(V_{\rm end})\mid\mathcal Z_t]$ matter (IV.7.2). Letting the block grow to the full history gives V.14.1's martingale-difference conditional equations. For the joint block transform and the overlap rule see I.9.2. Residuals centered by the conditional mean given a finite history need not be martingale differences with respect to the entire past; use long-run covariance unless a genuine martingale property has been established. Conditional feature-score efficiency in III.17 and V.14.2 refers to the full relevant conditioning information, not automatically a finite-block approximation. No claim of attaining full-likelihood efficiency is made.

## IV.B.11. Combining equations without double-counting information

**(IV.B.11.1) Primitive dictionary and influence functions.** Store raw return moments, complex phase products, mixed return-phase products, and marginal statistics as primitive measurements on common valid starts. The nonlinear residual vector is $g_N(\xi)=F(\bar h_N,\xi)$. With $B=\partial_hF$ at the truth, $\Omega_g=B\Omega B^\top$ and $D_g=\partial_\xi F$ holding the generating distribution fixed. If $F(\mu(\xi),\xi)=0$ for every model point then $D_g=-BD$ by differentiation. Use this with real/imaginary stacking and include the shared marginal estimates. A transformation of existing statistics cannot increase their information in the optimal local covariance metric: with whitened row space projector $P=\Omega^{1/2}B^\top(B\Omega B^\top)^+B\Omega^{1/2}$, the new information is $D^\top\Omega^{-1/2}P\Omega^{-1/2}D\preceq D^\top\Omega^{-1}D$ on the range. Equality holds if the whitened sensitivity directions are in that row space. (Canonical: the definitions are IV.A.5 and III.16.4's delta method $\Omega_g=F_h\Omega_hF_h^\top$; the inequality is IV.A.6.3's $I_C$ with $C=B^\top$, which equals $D_g^\top\Omega_g^+D_g$ when $D_g=-BD$. It generalizes III.16.5/III.17.4's "do not include the same information twice" and is the case $\Delta I=0$ of (III.19.e11).) Thus adding $C_V,C_L$ to their own primitive cumulants, or adding $B$ to both directional responses, does not produce new independent information. These identities instead improve organization, constrain structural fits and can permit informative compression.

**(IV.B.11.2) Centered-cumulant influence functions.** Let $X=R_A-E R_A$, $Y=R_B-E R_B$, $c=E[XY]$, $v_X=E[X^2]$, $v_Y=E[Y^2]$, $m_{ab}=E[X^aY^b]$. For a single stationary block the influence functions (mean zero) for the corresponding plug-in statistics are

$$IF_{11}=XY-c,$$
$$IF_{21}=X^2Y-m_{21}-2cX-v_XY,\qquad IF_{12}=XY^2-m_{12}-v_YX-2cY,$$
$$IF_{m_{22}}=X^2Y^2-m_{22}-2m_{12}X-2m_{21}Y,$$
$$IF_{M_{22}}=IF_{m_{22}}-v_Y(X^2-v_X)-v_X(Y^2-v_Y)-4c(XY-c).$$

These follow by differentiating the empirical means and the centered-moment polynomials; $M_{22}=m_{22}-v_Xv_Y-2c^2$. $IF_{C_V}=4IF_{11}+2(IF_{12}-IF_{21})$ for equal durations, with correctly aligned swapped measurements for unequal ones. For $IF_{C_L}$ subtract the corresponding influence functions. The variance of these influences may involve moments through order eight and their lagged counterparts. A noisy high-order moment can dominate a poorly weighted fit. Use exact-model LRV via transform derivatives where stable, and empirical HAC/block bootstrap as misspecification checks. (These cumulant influence functions are the canonical, complete versions of IV.A.5's examples.) **Bandwidth from the model:** IV.A.4.4's tail bound $e^{-\kappa_1G\delta}/(1-e^{-\kappa_1\delta})$ gives the HAC bandwidth or block length $G\gtrsim\kappa_1^{-1}\delta^{-1}\log\!\big(1/[\varepsilon(1-e^{-\kappa_1\delta})]\big)$ bars at the pilot $\kappa_1$; for $\kappa_1=3$, $\delta=1/252$, $\varepsilon=1\%$ this is about $84\times9.04\approx760$ bars (three years).

**(IV.B.11.3) Directional residual influence.** For $f=e^{zR_A}$, $Y=R_B-E[R_B]$, $\mu=E[f]$, $c=E[fY]$, the influence of $c$ is $(f-\mu)Y-c$. The influence of $c/\mu$ is $IF_c/\mu-c(f-\mu)/\mu^2$. For the cross-multiplied residual $c-\mu F_\xi$ use $IF_c-F_\xi(f-\mu)$ holding candidate $\xi$ fixed. The matched combination (IV.B.3.4) is the corresponding linear combination of influences including $\widehat\Phi_H$. For the tilted second cumulant, use $IF_{h_2}=fY^2-h_2-2h_1Y$, $IF_{v_B}=Y^2-v_B$ and the chain rule on $h_2/\mu-(h_1/\mu)^2-v_B$. For a jump residual use the entire joint derivative including diffusion uncertainty. Treat complex formulas as pairs of real variables.

**(IV.B.11.4) Information bookkeeping.** Fit common coordinates, scale rows by their variability, discard exact redundancy by rank-revealing factorization, and use a reported regularization rule for near-redundancy. A ridge changes the information metric; do not report it as exact optimal weighting. Compare added statistics by the incremental Schur-complement identity of IV.A.8.2 ((III.19.e11) of §III.19.9; target-profiled version IV.A.8.3a). Measure both D-optimal and weakest-direction gains; weak-direction results depend on parameter coordinate scaling. Design-point information is local, not a finite-sample recovery certificate. At fixed $(\kappa_j,s_j,\eta_j)$ the responses $F,G,B$ (IV.B.1–3), the curves $C_V,C_L,V_{H,T},L_{H,T}$ (IV.B.2) and the three-return cumulant (IV.B.9.2) are linear in $\theta_j$ (since $kq_1=-\theta\mathcal A/2$), so they can join III.16.5's variable-projection rows, subject to the same no-double-counting rule (IV.B.11.1).

## IV.B.12. Population verification and a filter-free calibration protocol

### IV.B.12.1. Independent identity checks

`verify_volume_ivb.py` uses 55-digit mpmath matrix exponentials, derivatives of normalized log joint transforms, and independent chronological three-bar products. Four single-factor regimes include negative leverage, $\eta=s/2$ (one-sided blind regime), $\eta=s$ (another low-order degeneracy), and shape below one. Phase-bearing and anchor horizons differ. Frequencies 15, 40 and 90 are tested in the matched-direction and curvature equations. The multihorizon inversion uses phase horizons 5, 10, 15 days and a 2-day anchor. Two positive jump settings are tested. All 88 numerical assertions pass; maximum scaled discrepancy $7.12\times10^{-46}$ with denominator floor $10^{-20}$. This is numerical spot checking, not a global branch proof. The checks use population transforms, not empirical statistics. No parameter recovery from noisy returns is claimed.

### IV.B.12.2. Population design benchmark: expand IV.A's dictionary

Use the usual two-factor model $(3,.026,.30,-.55),(35,.014,.85,-.45)$ in $(\kappa,\theta,\sigma,\rho)$ coordinates, annual $\lambda=12$, $\sigma_J=.025$, fixed $m=0$, $\delta=1/252$. Reference scale $s_R=\sqrt{\delta(\theta_1+\theta_2+\lambda\sigma_J^2)}$ (IV.A.11; formerly $b$ here) is frozen. Parameter coordinates match IV.A's implementation: log slow speed, log slow stationary variance fluctuation, log slow gamma shape, slow Fisher-z leverage, log speed gap, log fast stationary variance fluctuation, log fast gamma shape, fast Fisher-z leverage, log $J_2$, log $\gamma$ (interior only). Use a separate linear $\gamma$ coordinate at its zero boundary. (Setup, coordinates and normalization are those of IV.A.11, canonical, except spectral cutoff 22 (IV.A uses 18 and 28; LRV change $7\times10^{-14}$) and a single difference step. The coordinates are V.16.1's chart $(\log\kappa_1,\log w_1,\log k_1,\operatorname{atanh}\rho_1,\log(\kappa_2-\kappa_1),\log w_2,\log k_2,\operatorname{atanh}\rho_2,\log J_2,\gamma)$ except that $\log\gamma$ replaces $\gamma$ in the interior. Analytic Jacobians (II.9.3, II.10.1, II.10.5, II.11.3 for the $\gamma=0$ right derivative) could replace the central differences. "Standardized frequency" $c$ here means $u=c/s_R$ for daily bars, which agrees with IV.A.11's $u=c/(s_R\sqrt H)$ only at $H=1$ bar.)

Start with all 36 complex phase groups of IV.A, then add 10 complex near-linear groups $\sin(\epsilon R_{\rm anchor}/s_R)e^{i(.9/s_R)R_{\rm other}}/\epsilon$ for both directions and gaps $0,7,19,42,84$ bars; 3 swapped unequal-frequency daily pair groups at gaps $0,7,42$ with standardized frequencies $(1.5,.9)$; 4 triple phase groups with standardized frequencies $(.9,-1.2,1.5)$ and gaps $(0,0),(0,7),(7,42),(19,7)$. This is 53 complex groups (106 real measurements), constructed from 63 underlying phase patterns. The near-linear groups are finite-$\epsilon$ bounded statistics, not exact fundamental-only correlations. Raw product means are used, without estimating covariances by subtraction. Compute the exact model means and joint LRV of the underlying phase patterns with IV.A's overlap-aware transform and spectral tail, then transform by the real signed-stencil matrix. Use spectral cutoff 22 in each index and central parameter differences of $10^{-4}$ in dimensionless coordinates. Normalize rows by their LRV standard deviations and add ridge $10^{-9}$ to the normalized covariance. The maximum spectral product modulus is .200753 or less in both tests; the transformed normalized LRV is positive definite. The design is local/oracle and the ridge is small but nonzero.

**Where the gaps and frequencies come from (model-derived rule).** The gap grid $\{0,7,19,42,84\}$ bars (shared with IV.A.11 and the triple gaps $(19,7),(7,42)$) is the set of shape landmarks of §III.19.4/IV.8.5 evaluated at the *generating* $\kappa=(3,35)$, $\delta=1/252$: $1/\kappa_2=7.2$, root-separation gap $d_g^*=\log(\kappa_2/\kappa_1)/(\kappa_2-\kappa_1)=19.35$ ((III.19.e6), the maximizer of $x_1^g-x_2^g$; III.12.4), $1/(2\kappa_1)=42$ and $1/\kappa_1=84$ bars. The pool is therefore itself an **oracle** choice, not only its selection. General rule: the order-$n$ mode of factor $j$ (the $x_j^n$ modes of II.8.3a) has log-rate sensitivity $|\partial_{\log\kappa}e^{-n\kappa g}|=n\kappa g\,e^{-n\kappa g}$ (II.9.3b), peaking at $g\approx1/(n\kappa_j\delta)$ bars; with $k,s$ fixed the persistence-only peak is $g\approx1/\kappa-\delta$ (start-to-start lag $\approx1/\kappa$). Evaluate these at the pilot (or over IV.A.9's robust region) and then select by IV.A.8.2. At IV.A's transfer point $\kappa=(6,18)$ the landmarks move to 14, 23, 21, 42 bars and were not re-mapped.

*Optimal lag design (white-noise idealization).* For a two-exponential model with unknown amplitudes and $\log\kappa_j$ observed in white noise, the D-optimal 4-point gap design is amplitude-invariant and equal-weight, verified globally optimal by the Kiefer–Wolfowitz equivalence theorem (maximum standardized variance $d(g)=4$ attained at the support). For $\kappa=(3,35)$/yr its support is $0,6.5,28.7,116.7$ bars; for $\kappa=(2,20)$, $0,11.2,48.2,182.0$. In units of $1/\kappa_1$ against $r=\kappa_2/\kappa_1$: $r=4$: $0,.19,.73,2.0$; $r=12$: $0,.076,.334,1.38$; $r=40$: $0,.024,.133,1.14$ (inner node $\approx0.9/\kappa_2$, middle $\approx3.8$–$4/\kappa_2$ for large $r$, outer $\to1/\kappa_1\cdot(1+O(1/r))$). The landmark grid's 7 matches the inner node; the optimum puts its middle node between 19 and 42 and its outer node beyond 84. The illustrative 12-lag grid $0,1,2,4,7,10,19,35,60,84,120,168$ of §III.19.4 has D-efficiency $\approx0.81$ relative to this design. Optimal lag weights for $\log\kappa_j$ (rows of $M^{-1}F^\top$) change sign three times. With $y=x_ix_j$ the information sums are closed-form: $\sum_gy^g=1/(1-y)$, $\sum_ggy^g=y/(1-y)^2$, $\sum_gg^2y^g=y(1+y)/(1-y)^3$. Real statistics have the correlated LRV of IV.A.3–4, which changes the weights; use this as a seed, then optimize with IV.A.8.

*Frequencies.* The standardized .9 sits near the jump bend ($\sqrt2/\sigma_J$ is $us_R\approx.777$; IV.B.8.2), while 1.2 and 1.5 have no stated rationale; replace them by maximizers of IV.6.3's per-mode visibility (IV.B.6.2) and by the jump landmarks of IV.B.8.2, and include marginal groups at the same physical $u\in\{\sqrt2/\sigma_J,2/\sigma_J\}$ (standardized $\approx.78,1.10$ daily) shared across $H=1,5$ to test IV.B.8.1's horizon invariance.

At $\epsilon=.15$, start from IV.A's 12 selected groups and add six via greedy log determinant. Compare using only the old 36-group pool versus the enlarged 53-group pool. Both have 18 complex groups (36 real statistics); the expanded design can require more raw phase evaluations per statistic. It is a measurement-dimension comparison, not an equal computational-cost comparison.

| Design | Complex groups | log determinant | smallest information eigenvalue |
|---|---:|---:|---:|
| IV.A baseline selected | 12 | -79.578344 | 3.88738e-6 |
| Old-pool greedy extension | 18 | -77.258007 | 5.03338e-6 |
| Expanded-pool greedy extension | 18 | -76.781638 | 7.50906e-6 |
| Old full pool | 36 | -75.383800 | 6.77288e-6 |
| Expanded full pool | 53 | -73.750510 | 1.25803e-5 |

The expanded 18-group design selects, in order: triple gaps 19/7; old daily pair gap 42 same-sign; old 1/5-day pair gap 0 opposite-sign; reverse near-linear gap 19; reverse near-linear gap 84; old five-day marginal standardized frequency .6. The determinant ratio versus the equally sized old-pool extension is $\exp(.4763695)\approx1.61$ and the weakest-direction ratio is about 1.49. This is a meaningful but not uniform improvement. The complete expanded pool increases the weakest-direction information by about 1.86 versus the complete old pool, with a larger measurement budget. At $\epsilon=.075$, the same six groups are selected, with log determinant -76.792211 and smallest eigenvalue 7.51521e-6. The old-pool comparator is unchanged. The covariance normalization minimum eigenvalue and all standard-error proxies are in the JSON results. These numerical results are consistent with the usefulness of multi-return and reverse-direction statistics, not proof that they are universally optimal or improve empirical RMSE. The expanded experiment does not separately benchmark raw cumulants, the exact linear-phase derivative equations, or Laguerre posterior-projection features; those are derived above for future comparison. (Partial answers: the IV.8 example reports single-bar oracle explained fractions for this model (slow .067/.070, fast .024/.040) and a phase dictionary attaining ≈99.97% of the fast-mode oracle, which bounds the single-bar gain from $m_a$ features; it is not a parameter-information result. The near-identical results at $\epsilon=.15$ and $.075$ suggest the exact linear-leg limit is well approximated. This benchmark answers part of IV.A.12's list of future expanded designs; the gap selections 19/7, 42, 19, 84 are local, oracle-based support for the §III.19.4 landmarks, not empirical evidence.)

### IV.B.12.3. Suggested complete estimating-equation workflow (no filter)

This expands steps 2 and 4 of IV.A.10 (canonical statistical pipeline); the remaining steps follow IV.A.10, and §III.19.9's workflow is the shape-specific precursor. Likelihood refinement after step 6 is V.16, which uses steps 2–4 as initializers.

1. Choose a common valid sample window for the proposed measurements, and fix return scaling, frequency and duration conventions. Begin with the shape landmarks of III.19 (slow and fast characteristic gaps §III.19.4, rate separation (III.19.e6), jump bend frequencies §III.19.8) evaluated at the pilot, as made explicit in IV.B.12.2 (gaps) and IV.B.8.2 (jump frequencies); they are seeds for IV.A.8, not optima. Account for observation span and overlap, not just nominal sample size.
2. Fit common roots to multiple fundamental-only statistics, especially the reconstructed positive variance curve and one-sided normalized correlations. Use constrained joint fitting in place of ill-conditioned Prony inversions; if both rates cannot be resolved, report that explicitly. Use the matched-horizon start-only responses even if first-order end loading is weak.
3. Fit $w$ and directional ratios, then scale and gamma shape from multiple horizon responses and finite-frequency curvature. Check triple-return leverage equations and harmonic ratios as overidentifying restrictions. Preserve all original structural constraints ($k,s,\kappa>0$, $|\rho|\le1$). Use multiple starts and do not force a positive shape estimate by discarding an adverse sign.
4. Fit the marginal jump residual across frequencies and horizons, including the Gaussian boundary. Use the finite-frequency two-point inversion as a diagnostic or initialization, not as a noisy ratio-based final estimator. If drift is estimated, include its nuisance direction in every information calculation.
5. Build a joint primitive dictionary including selected CF phases, linear-versus-nonlinear features, matched-horizon directional statistics, middle-block features, and marginal residuals. Compute LRV and sensitivities at the pilot. Expand only when incremental information is material; avoid double-counting transformed copies. For unknown parameters use robust design across plausible pilot regimes and check stability on held-out data.
6. Perform structurally constrained two-step or iterated GMM, using the information metric and nuisance-adjusted contrasts. Compare objective and Jacobian convergence, multiple starts, weak directions, boundary behavior, and long-run covariance refinement. Use regularization transparently. Validate with independent simulations across sample sizes, parameter regimes, and with exact or sufficiently converged return simulation. The current population benchmark is not that empirical validation.

### IV.B.12.4. Dependencies and what remains

| Estimating family | Foundational source | Parameters principally targeted |
|---|---|---|
| Common-root fundamental correlations | III.11–12, IV.7, I.8.2, II.8.2 | $\kappa_j$ |
| Positive variance and signed leverage curves | §III.19.2, III.13.2, I.2.3, II.5.2a, II.7.4, IV.B.2 | $\kappa_j,w_j,\eta_j/s_j$ |
| Matched-direction start-only response | II.5.3, II.7.3, II.8.2, III.9.3–9.3a, IV.B.3 | $\kappa_j,\chi_j,Q_j$ |
| Frequency curvature | I.8.4, II.8.3a–8.4, III.9.2a, III.13, IV.7.3, IV.B.4 | $k_j$ and response shapes |
| Multihorizon start-only inversion | I.5.2, II.2.4, II.7.1, III.14, IV.10.1, IV.B.5 | $s_j,\eta_j,k_j$ |
| Laguerre feature products | IV.6–8, V.3.1, V.10.1 | modal visibility and structural contrasts |
| Reversal contrasts | I.8.3, §III.19.6, IV.6.2, IV.B.7 | leverage and model checks |
| Marginal jump residual | I.3.1–3.2, II.9.2, II.11, III.15 (incl. III.15.4), §III.19.8, V.13.5, IV.B.8 | $J_2,\gamma$ |
| Three-return cumulants and phase blocks | I.9.1–9.2, I.10.3, IV.6, V.14.1, IV.B.9 | leverage/scale and richer dependence |
| Joint estimation and design | III.16–17, IV.A, IV.B.10–11 | full information and nuisance compensation |

The parameter targets are indicative, not claims of unique identification from an isolated equation. Numerical verification is local to the tested cases. Statistical efficiency, empirical parameter recovery, model misspecification, robust design, and confidence-region coverage require further work. This volume deliberately contains no sequential filtering or likelihood implementation; those are in Volume V, whose V.16 uses IV.B.12.3 steps 2–4 as initializers and whose exact scores (V.13) and OPG information (V.15.3) provide the benchmark for the efficiency questions left open here. Earlier volumes are unchanged.

Reproduce from the notes directory with `python verify_volume_ivb.py` (NumPy, SciPy, mpmath; it imports the IV.A verification module and uses its saved design JSON). The script writes `volume_ivb_results.json`; `volume_ivb_verification.log` contains the actual output. The files include all tested groups and predicted local standard errors, not fabricated finite-sample fits.
