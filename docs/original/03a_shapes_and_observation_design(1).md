# Double Heston with independent jumps
## Volume III supplement — III.19. Shapes of observable statistics and observation design

This supplement extends Volume III without changing its existing equation numbering. It uses stationary independent CIR factors, independent centered Gaussian compound-Poisson jumps, the physical-measure log-return model of I.1, and the transform convention $z=iu$. All lags below refer to the **gap between nonoverlapping bars**, unless explicitly stated otherwise (lag/gap convention: I.8.2; the same gap as $g_0$ in II.8, IV and the gap $g$ of V.2.2/V.3.3). **Units:** in formulas $g$ (and $d_g$, $H$, $T$) is a time in years, so $e^{-\kappa_jg}$ needs no $\delta$; numerical examples quote **gap counts** $\ell=g/\delta$ in bars (trading days for daily bars). Here $\ell$ is a gap count, not the Laguerre basis $\ell_n$ of IV/V. **IDs:** III.19.1–9 are sections; equations are tagged (III.19.e1)–(III.19.e11). No filter is required. Exact population identities, illustrative design heuristics, and statistically optimized designs are distinguished throughout.

### III.19.1 — Four distinct kinds of shape

1. Stationary variance distribution: $k_j$ controls relative dispersion and skewness, $s_j$ scale.
2. Lag response: $\kappa_j$ controls exponential decay, but amplitudes and nonlinear harmonics depend on the statistic.
3. Frequency/direction response: $P_j,Q_j$ and their asymmetry encode leverage and finite-bar effects.
4. Independent marginal residual: $J_2,\gamma$ control curvature and departure from Gaussian noise; finite jump-size scale controls the frequency of saturation.

None of these shapes alone specifies statistically optimal measurement lags. Use joint information and the sampling covariance for that purpose (IV.A.6–8; protocol IV.A.10).

### III.19.2 — Observable integrated-variance and leverage curves

For equal bar durations $\delta$ separated by $g\ge0$, write $M_{ab}(g)=\partial_z^a\partial_w^b\log\mathcal R(z,w)|_0$. Let $a_j,b_j,c_j$ denote the amplitudes of $M_{11},M_{21},M_{12}$, defined in II.8.4 / III.8.2 (used in III.13), and $\mathcal A_j=(1-e^{-\kappa_j\delta})/\kappa_j$ ($=g_\delta(0)$, the $z=0$ Möbius entry of I.5.2).

*Notation (local):* here $w$ is the second transform argument (II.0), while $w_j=k_js_j^2$ below is the stationary variance of variance. $M_{ab}(g)$ are cumulant coefficients, not the Laguerre moment density $M_{ab}(r)$ of V.3.1. $a_j,b_j,c_j$ are modal cumulant amplitudes, not the Riccati $b,c$ (I.4.2, IV.6.1), not $\Pi_j=P_jQ_j$ of I.8.4 (formerly $b_j$), and not the linear loadings of IV.B.1.1 (this $a_j$ equals IV.B's $a_jb_j$).

From II.7.2–7.3 (the first two Taylor coefficients of I.7.4's $(1-z)P=(\chi+z)Q$), $p_1=-(\eta-s/2)\mathcal A$, $q_1=-s\mathcal A/2$, and $p_2=\chi q_2+(\chi+1)q_1$, $p_1=\chi q_1$. Hence

$$c_j-b_j=2k_j(\chi_j+1)q_{j,1}^2=\theta_j\eta_j\mathcal A_j^2,$$
$$4a_j+2(c_j-b_j)=w_j\mathcal A_j^2.$$

(The second identity is twice III.13.2's $2a+c-b=ks^2\mathcal A_\delta^2/2$; canonical here because it names the observable $C_V$.)

Define the two observable curves

$$\boxed{C_V(g)=4M_{11}(g)+2[M_{12}(g)-M_{21}(g)]=\sum_jw_j\mathcal A_j^2e^{-\kappa_jg}.}\tag{III.19.e1}$$
$$\boxed{C_L(g)=M_{12}(g)-M_{21}(g)=\sum_j\theta_j\eta_j\mathcal A_j^2e^{-\kappa_jg}.}\tag{III.19.e2}$$

(III.19.e1)–(III.19.e2) are canonical for equal durations; the general $H\ne T$ curves $V_{H,T},L_{H,T}$ are IV.B.2.2 (equal-duration restatement IV.B.2.1).

By III.4 (III.4.2; elementary source I.2.3, $\int_A\int_Bwe^{-\kappa(t-s)}=w\mathcal A^2e^{-\kappa g}$; spectrally the $n=1$ term of IV.4.3 integrated over both bars), $C_V(g)=\operatorname{Cov}(I_A,I_B)$ for total integrated variance, even though neither integrated variance is directly observed. All amplitudes of $C_V$ are strictly positive for nondegenerate factors; this avoids exact cancellation in the ordinary return covariance (and can identify persistence even when $\eta=s/2$, i.e. $\chi=0$ of II.7.3, causes the corresponding $M_{11}$ amplitude to vanish).

**Connection (→ I.1.3–1.4, I.2.3):** with $\mathfrak M_A=\int_A\sqrt V\,dW$, $\operatorname{Cov}(\mathfrak M_A,V_t)=\eta\theta\int_Ae^{-\kappa(t-u)}du$ for $t$ after bar $A$, so $C_L(g)=\operatorname{Cov}(\mathfrak M_A,I_B)=\operatorname{Cov}(R_A+\tfrac12I_A,I_B)$ and $M_{11}=-\tfrac12\operatorname{Cov}(R_A,I_B)$. The leverage curve is the covariance of the earlier bar's diffusive shock with the later integrated variance.

**Connection (→ III.12.1, III.13.1–13.3, III.18.1):** the Hankel determinant of $C_V$ is $w_1w_2\mathcal A_1^2\mathcal A_2^2(x_1-x_2)^2>0$, so rate recovery from $C_V$ has no vanishing-amplitude branch. At $\chi_j=0$, $C_V,C_L$ and (III.19.e3) still give $\kappa_j$, $w_j$ and $\eta_j/s_j$ without $\mathcal B_\delta$ or division by $a_j$; only $k_j$ needs another source (below). $C_V,C_L$ are also the "reconstructed positive integrated-variance covariance" of IV.A.5/IV.A.8.1; their LRV follows from (IV.A.4.1) and their influence functions from IV.A.5. $C_L$ is signed and probes directional leverage. Both are independent of the independent jump and deterministic drift terms at the population level. This is an **equal-duration, nonoverlapping-bar identity**. It does not apply without modification to unequal durations (the modification is IV.B.2.2: $V_{H,T}=4M_{11}^{H,T}+2[M_{12}^{T,H}-M_{21}^{H,T}]=\sum_jw_j\mathcal A_j(H)\mathcal A_j(T)e^{-\kappa_jg}$, squared leg on the duration-$H$ bar), overlapping bars, general stochastic drift, or dependent jumps.

If $A_{V,j},A_{L,j}$ are their separately recovered modal amplitudes, then

$$w_j=A_{V,j}/\mathcal A_j^2,\qquad \eta_j/s_j=A_{L,j}/A_{V,j},\qquad \chi_j=2A_{L,j}/A_{V,j}-1.\tag{III.19.e3}$$

(= IV.B.2.3 at $H=T$, where the modal amplitudes are called $v_j,l_j$. $\chi_j$ from this ratio is the robust replacement for the $p_1$-division warned against in II.7.3.)

With $k_j$ from higher harmonics or other shape information, $s_j=\sqrt{w_j/k_j}$, $\eta_j=s_j A_{L,j}/A_{V,j}$, and conventional parameters follow by III.1. The ratio is a modal amplitude ratio, not generally the ratio of the combined curves at a single lag. The identities are not claims of low sampling variance: third-order sample cumulants can be noisy and their errors correlated with second-order estimates. Estimate all jointly, propagate their covariance (influence functions IV.A.5, exact LRV IV.A.3–4), and compare with bounded feature designs.

**Connection (→ I.8.4, II.8.3a–8.4, IV.7.3, IV.B.4–5): sources of $k_j$.**
- Origin: $k_j=2a_j^2/h_j$, $h_j$ the $e^{-2\kappa_jg}$ amplitude of $M_{22}$ (I.8.4 $A_{j,2}=A_{j,1}^2/(2k_j)$; II.8.4). Fails at $\chi_j=0$ ($a_j=0$).
- Any $z$ (II.8.3a): $k_j=[x_j\text{-amp. of }\partial_w\mathscr L(z,0)]^2/[x_j^2\text{-amp. of }\partial_w^2\mathscr L(z,0)]$; never degenerate since $q_{j,1}=-s_j\mathcal A_j/2\ne0$.
- Isolated ratio residues (IV.7.3): $k_j=C_{10}^2/(2C_{20}-C_{10}^2)$, consistency check $C_{11}=C_{10}C_{01}$ (see III.19.7).
- Finite-frequency curvature $k_j=f_j^2/c_j^{(2)}$ (IV.B.4.2, IV.B.4.4), or $s,\eta,k$ directly from the matched-horizon start-only response (IV.B.5.2).

The full returns-only chain then closes: $\kappa_j,w_j$ from $C_V$; $\chi_j$ from $A_{L,j}/A_{V,j}$; $k_j$ from one of these; then $s_j,\eta_j,\theta_j$.

### III.19.3 — Read the lag shape

For a positive curve $C(g)=A_1e^{-\kappa_1g}+A_2e^{-\kappa_2g}$ with $0<\kappa_1<\kappa_2$ and $A_j>0$, define $\omega_j(g)=A_je^{-\kappa_jg}/C(g)$. Its effective decay rate and log-curvature are

$$K_{\rm eff}(g)=-\frac{d}{dg}\log C(g)=\sum_j\omega_j(g)\kappa_j,$$
$$K_{\rm eff}'(g)=-\operatorname{Var}_{\omega(g)}(\kappa),\qquad (\log C)''(g)=\operatorname{Var}_{\omega(g)}(\kappa)\ge0.\tag{III.19.e4}$$

Thus $K_{\rm eff}$ decreases to $\kappa_1$; the log curve is convex and a straight log line represents a single surviving mode. (Prototype: I.2.3's total-variance correlation, the $\delta\to0$ limit of $C_V/C_V(0)$. The $g\to\infty$ limit $e^{-K_{\rm eff}\delta}\to x_1$ is III.14.4's large-gap limit.) The log-curvature is largest when the two contributions have equal weight, if that point lies at a nonnegative gap. Their crossover is

$$g_\times=\frac{\log(A_2/A_1)}{\kappa_2-\kappa_1}.\tag{III.19.e5}$$

For $C_V$, $A_2/A_1=w_2\mathcal A_2^2/(w_1\mathcal A_1^2)$ with $w_j=\theta_j\sigma_j^2/(2\kappa_j)$ (I.2.1); for $C_L$ replace $w_j$ by $\theta_j\eta_j$. The crossover and the suppression gap of III.19.4 are therefore explicit in pilot structural ranges; for daily bars the fast mode is visible at positive gap roughly iff $\theta_2\sigma_2^2/\kappa_2>\theta_1\sigma_1^2/\kappa_1$.

*Worked example (IV.B.12.2 parameters, CONFIRMED numerically in the III.19/IV.B review):* the $C_V$ fast/slow ratio $A_2/A_1$ is 0.33, 0.20, 0.053 at $H=T=$ 1, 5, 20 days (fast share at $g=0$: 25%, 17%, 5%), so $g_\times=-8.8,-12.5,-23$ days: $C_V$ is slow-dominated at every positive gap and its log-curvature peak is at negative gap. For $C_L$ the ratio is 1.10 at daily bars ($g_\times=+0.76$ days). The fast rate $\kappa_2$ must therefore come mainly from $C_L$ at daily bars, short gaps, and the start-only response (IV.B.3), not from $C_V$.

When $A_2<A_1$, this crossover lies at negative gap: the fast factor never dominates the positive-gap curve. For signed amplitudes do not use log convexity or positive weighted-average interpretation. Opposite signs may give zero crossings or extrema; solve $A_1e^{-\kappa_1g}=-A_2e^{-\kappa_2g}$ for zeros and $\kappa_1 A_1e^{-\kappa_1g}=-\kappa_2 A_2e^{-\kappa_2g}$ for extrema, retaining only feasible real nonnegative roots. $C_L$ can have either sign. Scalar return autocovariance is even in signed lag and cannot by itself diagnose time direction (III.7.2).

**Connection (→ IV.4.3, IV.5.2, IV.6.4, IV.7.1, IV.8.2):** (III.19.e4) holds unchanged for any finite or infinite positive mixture $\sum_ac_ae^{-\nu_ag}$. Autocovariances of a real state feature have nonnegative spectral weights (IV.4.3), hence are log-convex. Return-feature residues are products $a_ab_a$ of different endpoint projections (IV.7.1). When all $\eta_j=0$, $P=-Q$, so the projections coincide (IV.6.4, IV.8.2) and single-feature autocovariances become completely monotone (unverified for the return case). Leverage is what can produce signed residues; $C_V$ is always safe. Also (IV.7.4): the two slowest *visible* rates need not be the fundamentals (e.g. $2\kappa_1<\kappa_2$, IV.5.2); check before fitting two modes or applying $d_g^*$.

### III.19.4 — Time-scale and lag-grid design

Each mode has half-life $\log 2/\kappa$ (I.2.3), e-folding time $1/\kappa$, and residual fraction $e^{-\kappa g}$ ($g$ in years). To suppress the fast mode to at most a fraction $\epsilon$ of the slow mode, require

$$g\ge \max\{0,\log(|A_2/A_1|/\epsilon)/(\kappa_2-\kappa_1)\}$$

for nonzero slow amplitude. The slow amplitude must still be detectable there; this inequality alone does not justify the choice. In the IV.B.12.2 regime it is vacuous for $C_V$ (max is 0 for any $\epsilon>0.33$; III.19.3 example).

**Connection (→ IV.7.1, IV.8.4, V.7.2):** for any number of modes, including nonlinear features with infinitely many harmonics, IV.7.1 bounds all modes with rate $>\nu_*$ by $e^{-\nu_*g}\sqrt{\operatorname{Var}f\operatorname{Var}h}$ without amplitudes. To keep everything above $\kappa_1$ below a fraction $\epsilon$ of the slow residue $|A_1|e^{-\kappa_1g}$, take $\nu_*=\min(\kappa_2,2\kappa_1)$ and $g\ge\log(\sqrt{\operatorname{Var}f\operatorname{Var}h}/(\epsilon|A_1|))/(\nu_*-\kappa_1)$. The same $e^{-\nu_*g}$ tail factor is V.7.2's truncation rule. An alternative to a long gap is to null unwanted modes in feature space (IV.8.4), at the signal cost shown in the IV example (0.17% of the fast start mode retained, 16.85% at the end).

For a single mode $A e^{-\kappa g}$ with amplitude held fixed, the magnitude of its sensitivity to $\log\kappa$ is $|A|\kappa g e^{-\kappa g}$ (the single-lag case of $J_j$ in III.12.5), maximized at $g=1/\kappa$. This is a design heuristic under equal measurement noise and known amplitude, not a universal optimal lag: it is IV.A.6.2 with single-lag features and $\Omega\propto I$; with the exact model LRV (IV.A.3–4) use the scalar gain $\tilde d_g^2/\tilde\omega_g$ of (IV.A.8.2) instead.

**Model-derived lag rule (→ I.2.1, II.9.3b, II.8.3a).** The answer depends on the coordinates. Along the persistence-only direction (II.9.3b: $k,s,\eta$ and hence $w$ fixed), the $C_V$ amplitude $w\mathcal A_\delta^2$ still varies with $\kappa$, and $|\partial_{\log\kappa}(w\mathcal A^2e^{-\kappa g})|\propto(\kappa g+c)e^{-\kappa g}$ with $c=2-2\kappa\delta/(e^{\kappa\delta}-1)\approx\kappa\delta$, maximized at gap $g^*=(1-c)/\kappa\approx1/\kappa-\delta$, i.e. **start-to-start lag $\approx1/\kappa$** (6.22 days for $\kappa=35$, 83.0 for $\kappa=3$, daily bars). With $\theta,\sigma$ held fixed instead, $w=\theta\sigma^2/(2\kappa)$ contributes $-1$ and the peak moves to $g=0$. More generally, the order-$n$ mode $x_j^n=e^{-n\kappa_jg}$ (II.8.3a) is best seen near $g\approx1/(n\kappa_j)$, i.e. $1/(n\kappa_j\delta)$ bars (peak of $n\kappa g\,e^{-n\kappa g}$, II.9.3b). For a two-mode Prony construction, root separation on a regularly spaced gap grid with step $d_g$ is $e^{-\kappa_1d_g}-e^{-\kappa_2d_g}$. Its maximum occurs at

$$\boxed{d_g^*=\frac{\log(\kappa_2/\kappa_1)}{\kappa_2-\kappa_1}.}\tag{III.19.e6}$$

This maximizes the algebraic factor $(x_1-x_2)^2$ of the two-root Hankel determinant when amplitudes are fixed. It does not maximize information in general: noise covariance, long gaps, loss of the fast mode, and estimation of unknown amplitudes all matter. Include shorter gaps for the fast mode, rather than using only multiples of $d_g^*$. The same $d_g^*$ maximizes the eigenvalue gap $x_1^d-x_2^d$ of the lag-$d$ shift matrix (III.9.3a; step choice III.11.1, III.12.4).

Example ($\kappa_1=3,\kappa_2=35$, 252 equal daily bars per year; all numbers below are gap counts in daily bars): half-lives 58.22 and 4.99 trading days, e-folding times 84 and 7.2 days, $d_g^*=19.35$ days. An illustrative starting set of gap counts is $0,1,2,4,7,10,19,35,60,84,120,168$; for equal daily bars the conventional lag is gap count plus one (I.8.2). This is not a calibrated or optimal set, and long gaps need adequate sample length. Include lag 1 (gap zero), not the same return paired with itself (lag zero). For earlier duration $H=h\delta$ and later duration $T=t\delta$, a gap count $\ell$ implies start-index separation $h+\ell$. (Here $h,t$ are duration counts, not III.0's start-to-start lag $h$; $T$ is the later duration, written $T_0$ in II.8, III and IV to avoid the terminal function $T$.)

**Where the hand-picked gaps come from (model-derived replacement).** Most of the illustrative set, and the gap pools of IV.A.11 $\{0,2,7,19,42,84\}$ and IV.B.12.2 $\{0,7,19,42,84\}$, are landmarks at the *generating* $\kappa$: $7\approx1/\kappa_2$, $19\approx d_g^*$, $42=1/(2\kappa_1)$, $84=1/\kappa_1$, $168=2/\kappa_1$, $58$–$60\approx\log2/\kappa_1$, $4$–$5\approx\log2/\kappa_2$. They are therefore an oracle choice. The general rule is: candidate gaps $\{0\}\cup\{1/\nu_a:\ a\text{ loaded by the chosen statistics}\}\cup\{d_g^*\}$ with $\nu_a=n\kappa_1+m\kappa_2$ (III.19.5; V.3.3), evaluated over a pilot $\kappa$ range. In the example this adds $1/(2\kappa_1)=42$ (the slow second harmonic needed for $k_1$, III.19.7; missing from the illustrative set), $1/(\kappa_1+\kappa_2)=6.6$ and $1/(2\kappa_2)=3.6$ days.

**Lag-design calculation (white-noise idealization).** For $C(g)=A_1e^{-\kappa_1g}+A_2e^{-\kappa_2g}$ with unknown $(A_1,A_2,\log\kappa_1,\log\kappa_2)$ and i.i.d. equal-variance errors at each gap, the D-optimal 4-point gap design is amplitude-invariant and equal-weight, and is globally optimal by the Kiefer–Wolfowitz equivalence theorem (max standardized variance $d(g)=4$, attained at the support). For $\kappa=(3,35)$/yr the support is $0,\ 6.5,\ 28.7,\ 116.7$ days; for $\kappa=(2,20)$ it is $0,\ 11.2,\ 48.2,\ 182.0$ days. In units of $1/\kappa_1$, against $r=\kappa_2/\kappa_1$:

| $r$ | support ($\kappa_1 g$) |
|---|---|
| 4 | 0, .19, .73, 2.0 |
| 12 | 0, .076, .334, 1.38 |
| 40 | 0, .024, .133, 1.14 |

The inner node is $\approx0.9/\kappa_2$, the middle $\approx3.8$–$4/\kappa_2$ for large $r$, and the outer tends to $\approx(1/\kappa_1)(1+O(1/r))$. The illustrative 12-gap set above has D-efficiency $\approx0.81$ relative to this design. The optimal lag weights for $\log\kappa_j$ (rows of $M^{-1}F^\top$) change sign 3 times, so a single positively weighted window cannot reproduce them. Information sums over geometric gap grids are closed-form: with $y=x_ix_j$, $\sum_gy^g=1/(1-y)$, $\sum_ggy^g=y/(1-y)^2$, $\sum_gg^2y^g=y(1+y)/(1-y)^3$. The real long-run covariance $\Omega$ (IV.A.3–4; geometric lag sums III.16.4) changes the weights; the statistically meaningful design maximizes $\log\det$ or a target $a^\top\mathcal I^{-1}a$ of (III.19.e10) over a pilot $\kappa$ region (IV.A.8). Window-sum version: III.11.3 (dyadic windows), with $D=[W_{a:b}(x_1),W_{a:b}(x_2),a_1J_1,a_2J_2]$ from III.12.4–12.5. The log-rate sensitivity $n\kappa\ell\delta e^{-n\kappa\ell\delta}$ is scale-equivariant in $\log\ell$, which is why log-spaced windows are natural; optimal window weights are $c^*\propto\Omega^{-1}Dv$ (IV.A.6.2), or profiled (IV.A.7.1, IV.A.8.3a).

**Oracle benchmarks:** IV.A.11 (greedy incremental information over $\{0,2,7,19,42,84\}$) took 42 and 84 first, then 0, 7, 19, and never took 2. IV.B.12.2 (greedy log-det) retained 7, 19, 42, 84. Both are local population (oracle) results, not empirical; the empirical precedent is mixed (IV.A.9). The landmarks are a candidate pool, not an optimum.

### III.19.5 — Nonlinear statistics have different shapes

| Statistic | Population decay modes | Source |
|---|---|---|
| $M_{11},M_{21},M_{12},C_V,C_L$ | $\kappa_1,\kappa_2$ | II.8.3, III.8.2 |
| General $M_{ab}$ | $n\kappa_j$, $n\le\min(a,b)$; no cross modes | II.8.3, III.11.2 |
| $M_{22}$ | fundamental and $2\kappa_1,2\kappa_2$ (four rates) | II.8.4 |
| Centered squared-return covariance $\operatorname{Cov}(R_A^2,R_B^2)=M_{22}+2M_{11}^2$ | those four plus $\kappa_1+\kappa_2$ (five rates) | II.8.5, IV.7.2 |
| Connected one-sided squared-return statistic | $\kappa_j,2\kappa_j$ only | II.8.3a, III.9.2a |
| Finite-frequency curvature $\mathscr C(z)$ | $\kappa_j,2\kappa_j$ only | IV.B.4.1 |
| Absolute-return and general nonlinear feature covariance | generally infinitely many $n\kappa_1+m\kappa_2$ | IV.7.2, IV.5.2 |
| One-sided CF–return covariance | two fundamental modes | I.8.2, IV.7.2, IV.A.8.4 |
| Start-only response $B(z)$; Laguerre projection with one linear leg | two fundamental modes | IV.B.3.2, IV.B.6.1 |
| Three linear returns | $e^{-\kappa_j(g_1+T+g_2)}$, fundamentals of the total span | IV.B.9.2 |

Proof of the mode sets: polynomial-degree cutoff (IV.7.2, IV.B.1.1), tensor rates and collisions (IV.5.2), factor separation of the log transform (IV.7.3). The one-sided CF–return row is explicitly $\partial_w\log\mathcal R|_{w=0}=-\sum_jk_jP_j(z)q_{j,1}e^{-\kappa_jg}$ (I.8.2). The squared-return row and the $M_{22}$ row differ exactly by $2M_{11}^2$, which carries $\kappa_1+\kappa_2$ (II.8.5); IV.7.2's "at most five rates" refers to $\operatorname{Cov}(R_A^2,R_B^2)$.

Amplitudes may vanish or modes collide. Use the known harmonic structure when fitting curves. The slow second harmonic decays more slowly than the fast fundamental iff $2\kappa_1<\kappa_2$ (IV.5.2; collision at equality, III.11.2, IV.B.4.2). Do not infer a new independent factor just because a squared-return or absolute-return correlation has a third decay mode. The log ratio has only single-factor harmonics; the ratio itself has cross harmonics (III.10; derivation I.8.4; they are the $nm\ne0$ terms of IV.A.4.2).

**Connection (→ V.3.1, V.3.3): general modal form.** For stationary initialization,
$$\operatorname{Cov}\big(f(R_A),e^{zR_B}\big)=\Phi_H(z)\sum_{a\ne0}B_a(z;H)\,e^{-\nu_ag}\int f(r)M_{a0}(r)\,dr,\qquad\nu_a=a_1\kappa_1+a_2\kappa_2,$$
with $M_{a0}(r)$ the Laguerre moment density of V.3.1 (not the cumulant $M_{ab}(g)$ above). Each row of the table lists the multi-indices $a$ with nonzero past loading $\int fM_{a0}$; amplitudes vanish exactly when that loading does. Correlations have the same gap shape as their corresponding covariances for fixed stationary bar durations and features, but different overall scale. Jumps contribute to marginal normalization and can also alter nonlinear-feature amplitudes (not the mixed cumulants of disjoint returns).

### III.19.6 — Frequency and time-directional shape

For equal durations the exact per-factor identity $(1-z)P(z)=(\chi+z)Q(z)$ (I.7.4) yields

$$P(z)Q(w)-P(w)Q(z)=\frac{(\chi+1)(z-w)Q(z)Q(w)}{(1-z)(1-w)}.\tag{III.19.e7}$$

(= I.8.3 in divided form; canonical statement there. General $H\ne T$: IV.B.7.1.) Use the cross-multiplied identity at removable singularities (I.8.3). Thus swapping the two return arguments isolates an asymmetry proportional to $\eta$ at the level of each factor's bilinear coupling. The single-bar analogue is II.5.3: $E_\pi[e^{zR}(V_\tau-V_0)]=-\theta\phi(P+Q)$ with $(1-z)(P+Q)=(\chi+1)Q$. (III.19.e7) requires each argument to be a single-frequency constant-duration block (one Möbius matrix). For piecewise-frequency or overlapping patterns use $P_*,Q_*$ of IV.A.2.2 in (III.19.e8); the factorized form (III.19.e7) need not hold there. The total log-asymmetry (= I.8.3; written here with gap subscript) is

$$\mathscr A_g(z,w)=\log\mathcal R_g(z,w)-\log\mathcal R_g(w,z)=-\sum_j k_j\log\frac{1+P_j(z)Q_j(w)e^{-\kappa_jg}}{1+P_j(w)Q_j(z)e^{-\kappa_jg}},\tag{III.19.e8}$$

with continued logs. ($\mathscr A_g$, script A, is the log-asymmetry; it is unrelated to the duration function $\mathcal A_j$.) Its lowest nonzero mixed Taylor term is $(M_{12}-M_{21})(zw^2-z^2w)/2=C_L(g)(zw^2-z^2w)/2$ (III.9.1). With distinct speeds, $M_{12}\equiv M_{21}$ at all gaps iff every $\theta_j\eta_j=0$. For unequal durations the $zw$ term still cancels and the lowest term is $L_{H,T}(g)(zw^2-z^2w)/2$ with $L_{H,T}$ of IV.B.2.2, symmetric in $H,T$. Equal arguments give no asymmetry. If $\rho_j=0$, then $P_j=-Q_j$ (I.7.4) and that factor contributes no pair asymmetry. Opposite leverage signs across factors may cancel in some statistics; absence of a measured asymmetry is not a proof that both leverages vanish. At unequal durations, interchange durations along with arguments when defining time reversal.

**Connection (→ IV.6.3, IV.7.3):** the full ratio asymmetry is $\mathcal R(z,w)-\mathcal R(w,z)=\sum_a[A_a(z)B_a(w)-A_a(w)B_a(z)]e^{-\nu_ag}$; for one factor the $n=1$ term is $-k[P(z)Q(w)-P(w)Q(z)]e^{-\kappa g}$, i.e. $-k\cdot$(III.19.e7)$\cdot e^{-\kappa g}$. From the identity, $P/Q+1=(\chi+1)/(1-z)$, so the relative directional signal falls like $|\chi+1|/\sqrt{1+u^2}$, i.e. $1/|u|$ at high frequency. (Here $A_a,B_a$ are IV's modal responses, not the amplitudes $A_j$ of III.19.3.)

Real and imaginary parts of CF-based responses carry complementary information. Do not use only CF magnitudes if the aim is to recover leverage. Start with modest standardized frequencies $u\sqrt{\operatorname{Var}(R_H)}$ (e.g. 0.5, 1, 1.5, 2), then use sensitivity and covariance to select additional points. High-frequency normalized ratios may have exact limiting identities but empirical marginal CFs can be nearly zero. Use cross-multiplied residuals and report uncertainty; a visible normalized shape alone is not proof of usable signal. For different horizons, standardize each frequency using its corresponding horizon's return scale. Freeze that scale at a pilot or include it in the influence function (IV.A.1.1); IV.A.11 uses the QV scale $s_R\sqrt H$ rather than $\sqrt{\operatorname{Var}(R_H)}$.

**Model-derived frequency rule (→ IV.6.3, IV.8.1–8.3, IV.B.3, V.3.1, V.10.1).** The list 0.5, 1, 1.5, 2 (and IV's .35–3 dictionary) is hand-picked; the model's own basis is the Laguerre endpoint loadings (IV.6.3, IV.7.1; V.3.1).
- The loading of a cos/sin pair on mode $a$ is $E[e^{iuR}\ell_a(V_{\rm end})]=\Phi(iu)A_a(iu)$ (IV.6.3); the cos/sin covariances follow from $\Phi(iu),\Phi(2iu)$. The explained fraction $d^\top\Sigma^{-1}d$ (IV.8.3) is then an explicit function of $u$, and per-frequency, per-mode visibility $|\Phi A_a|^2/(1-|\Phi|^2)$ chooses frequencies.
- In the IV example, one cos/sin pair at standardized $u\approx1$ (argmax 0.93–1.16) reaches 93–98% of IV's oracle first-mode fraction. The fast factor's sine (leverage) part peaks lower, near 0.3–0.45, so add one low frequency for leverage.
- The oracle Laguerre features of IV.B.6.1 / IV.8.1–8.2 are exactly V's first filter step $c_{1,a}=M_{a0}/M_{00}$ and the one-bar smoother; they can be tabulated with the V.10.1 FFT.
- $C_V,C_L$ are the $z\to0$ derivatives of the start-only and reverse responses ($B'(0)=-V_{H,T}/4$, IV.B.3.3), so finite $u$ continues the cumulant curves; the per-frequency leverage equation is $G_j=\chi_jB_j$ (IV.B.3.2).
- Upper frequency (unverified): for near-Gaussian marginals the relative error of $\widehat\Phi$ is $\approx\sqrt{(e^{\tilde u^2}-1)/n}$ (III.16.4 i.i.d. benchmark), so set the top standardized frequency $\tilde u$ by a tolerance on this ratio.

### III.19.7 — Gamma-shape signatures and horizons

$k$ is the stationary gamma shape, with stationary variance coefficient of variation $1/\sqrt{k}$, skewness $2/\sqrt{k}$ and excess kurtosis $6/k$ (canonical III.2.1; also I.2.2a, the $\tau\to\infty$ case of II.5.1, IV.1.2). These are latent variance statistics, not return skewness or kurtosis. In the normalized return ratio, isolated residues satisfy $C_{20}/C_{10}^2=(k_1+1)/(2k_1)$ (canonical III.10.3; inverse $k=C_{10}^2/(2C_{20}-C_{10}^2)$ and check $C_{11}=C_{10}C_{01}$, IV.7.3), so $k$ is identified by relative harmonic strength rather than a decay rate. At large $k$ the ratio tends to $1/2$, making the inversion sensitive. Fundamental-mode recovery and higher-harmonic recovery should therefore be considered separate design problems.

**Connection (→ I.8.4, IV.B.4, IV.6, V.3.3, IV.A.4.2, IV.3.5).**
- Log form: in $\log\mathcal R$ the same harmonic ratio is $A_{j,2}/A_{j,1}^2=1/(2k)$ (I.8.4; finite frequency IV.B.4.2/4.4). It carries no $\tfrac12$ offset and no cross harmonics, so it removes the cancellation behind "sensitive at large $k$": the log-elasticity in $k$ is $-1$ versus $-1/(k+1)$ for the ratio form. The information is the same.
- Laguerre reading: $(k+1)/(2k)=[(k)_2/2]/(k)_1^2$, the ratio of modal strengths $(k)_n/n!$ for $n=2$ vs $n=1$. The $n$th harmonic is the $\ell_n$ mode (IV.6, V.3.3), decaying at $n\kappa$; the same binomial series summed over gaps is (IV.A.4.2).
- Relative weight: with $r_j=-P_jQ_j$, the second harmonic is weighted by $(k+1)r_j/2$ relative to the fundamental. For small $|r_j|$ ($\le0.20$ in IV.A.11) shape is weakly identified even at moderate $k$ ($k\approx1.4$–$1.7$ there); this is a likely cause of IV.A.11's large log-shape standard errors (unverified mechanism). For shape targets, choose frequencies and horizons that increase $|r_j|$.
- Bound: the $\theta$-preserving shape direction has no $\ell_1$ component, and its stationary-law information $k^2\psi_1(k)-k\to\tfrac12$ is almost entirely second-mode at large $k$ (IV.3.5, IV.1.3). This bounds the precision attainable for $\log k$ even if variance were observed.

For integrated-variance persistence, the equal-bar amplitude is $w\mathcal A_H^2$, where $\mathcal A_H=(1-e^{-\kappa H})/\kappa$ ($H$ in years). At short duration $\mathcal A_H\sim H$; at long duration it saturates at $1/\kappa$. For the unequal-duration integrated-variance covariance use $w\mathcal A_H\mathcal A_T e^{-\kappa g}$ (canonical III.4.2; $T$ here $=T_0$ there). Aggregation trades amplitude gains for fewer effectively independent observations and attenuation of fast relative dynamics. The observable combination (III.19.e1) is for equal durations only; for unequal durations use $V_{H,T}$ of (IV.B.2.2). Use both shorter and longer bars in candidate designs, for example 1, 5, 10, 20 and 60 days (bars) in the example regime. Varying later-bar durations at a fixed earlier duration also permits the exact three-horizon inversion of III.14; the matched-horizon start-only inversion (IV.B.5) is preferred, since III.14 needs $p_1(T)\ne0$ ($\eta\ne s/2$) while IV.B.5 has $K_j=k_js_j\mathcal A_j(T)/2>0$ always. Select horizons jointly with gap and frequency; do not assume every combination is needed.

*Horizon landmarks (unverified):* the single-factor adjacent-bar integrated-variance correlation is $\kappa\mathcal A_H^2e^{-\kappa g}/[2(H-\mathcal A_H)]$ (from II.5.2a), $\to1$ as $\kappa H\to0$ and $\sim1/(2\kappa H)$ for long bars, so per-factor horizons bracket $H\sim1/\kappa_j$ (7 and 84 days in the example). Near $z\to0$ the coth step of the multihorizon inversion is best conditioned at $\kappa_jh\approx1.8$, i.e. $h\approx2/\kappa_j$ (IV.B.5; III.14.2 warns about near-saturated coth). Horizon second differences cancel drift and jumps (II.2.4).

### III.19.8 — Jump shape and separation

After removing the exact diffusion log transform and deterministic drift, define the nonnegative independent attenuation rate

$$B_J(u)=-\tau^{-1}\log\Phi_{J,\tau}(iu)=\lambda(1-e^{-\sigma_J^2u^2/2}).\tag{III.19.e9}$$

Here $\tau$ is the duration of the bar examined ($\tau=\delta$ for one bar, as in III.15 and V). Equivalently $B_J=-g_J/\delta$ (III.15.4, the even part of $-L_{\rm ind}/\delta$ of III.15.2) $=-L_J/\tau$ (II.11.2, V.13.5). III.19.e9 is canonical for the shape and landmarks; III.15.2/15.4, II.11.2 and V.13.5 for the exponent and its derivatives (V.13.5 also has the $(J_2,\gamma)$ chart); IV.B.8 for the estimating equations. ($B_J$ is not the Möbius entry $B$, the Brownian $B_{j,t}$, or IV.B's start-only response $B(z)$.)

The plateau is $\lambda$; the low-frequency curvature is $B_J''(0)=J_2=\lambda\sigma_J^2$; $B_J^{(4)}(0)=-3\lambda\sigma_J^4=-J_4$. The half-plateau frequency and the maximum-slope positive frequency are

$$u_{1/2}=\sqrt{2\log2}/\sigma_J,\qquad u_{\rm slope}=1/\sigma_J.$$

For fixed $\lambda$, sensitivity to $\log\sigma_J$ is $\lambda\sigma_J^2u^2e^{-\sigma_J^2u^2/2}$, maximal at $u=\sqrt2/\sigma_J$ (canonical II.11.2). Near zero only the product $J_2$ is strongly visible (the low-frequency $\log\lambda$ and $\log\sigma_J$ directions are collinear, $\approx-\lambda\tau\varsigma\times\{1,2\}$, II.11.2); use curvature through the transition region to distinguish scale and intensity if it is measurable. At very high frequencies the residual reaches the plateau but the observed full marginal transform may be too small for stable subtraction (cutoff error: V.10.1). With $\sigma_J=0.025$, the half-plateau is about $47.1$ inverse-return units and the log-size sensitivity maximum about $56.6$. These are shape landmarks, not optimal frequencies for the full data.

**Jump frequencies: criterion for each number.**
- $u=\sqrt2/\sigma_J$ ($\approx56.6$): peak $\log\sigma_J$-sensitivity at fixed $\lambda$, in $(\lambda,\sigma_J)$ coordinates (II.11.2). It is also the minimizer of error amplification in IV.B.8.2's two-frequency $\sigma_J^2$ inversion: $\sigma_J^2=-2\log q/u^2$ with $q=r-1$ gives $d\sigma_J^2/\sigma_J^2=dr/(q\log q)$, smallest at $q=1/e$ (constant error in $r$). Pilot pair $(\sqrt2/\sigma_J,2/\sigma_J)\approx(56.6,80)$.
- $u\approx1.23/\sigma_J$ ($\approx49.3$): peak $\log\sigma_J$-sensitivity of III.15.4's contrast $(1+e^{-\varsigma})^2$, at $\varsigma^*=0.758$; use with $(u,\sqrt2u)$.
- $u_{1/2}=1.1774/\sigma_J$ ($\approx47.1$): gives $r=1/2$, the midpoint of III.15.4's admissible interval $r\in(0,1)$.
- In $(\log J_2,\gamma)$ coordinates the sensitivity is monotone in $u$ (no peak). The Gaussian-boundary score is $\partial_\gamma=\tau J_2^2u^4/8$ at $\gamma=0$ (II.11.3), a fourth-order effect in $u$.

The statistically meaningful choice maximizes the nuisance-profiled information $I_{\psi\mid\nu}$ (IV.A.7.1, IV.A.8.3a); the landmarks are seeds. The IV.A.11 marginal pool was standardized by the diffusion/QV scale $s_R$, not by $\sigma_J$; only its 42–44 points sit near $u_{1/2}$ and none at $\sqrt2/\sigma_J$. Its $1/\sqrt H$ scaling also never evaluates two horizons at the same physical $u$, so IV.B.8.1's horizon-invariance check is absent from those benchmarks.

The independent jump exponent is linear in duration (I.3.1); the standardized fourth cumulant of the jump component alone is $3/(\lambda\tau)=3\gamma/\tau$. The zero-jump probability is $e^{-\lambda\tau}$ (the $n=0$ term of I.3.1). These refer to the jump component, not the full return. The independent symmetric jump model has zero odd cumulants and adds no cross-bar mixed cumulants for disjoint bars, but it increases marginal variance and alters marginal higher moments, correlation denominators, and general nonlinear-feature covariance. Marginal skewness alone is not a clean jump statistic. In the Gaussian closure (I.3.2, III.15.3, II.11.3–11.4; $\gamma=J_4/(3J_2^2)=1/\lambda$) $\gamma\to0$ at fixed $J_2$, $B_J(u)\to J_2u^2/2$, so no finite plateau exists. Use $J_2,\gamma$ to profile the boundary rather than imposing an arbitrary finite intensity cap.

### III.19.9 — From shape heuristics to statistically chosen observations

Let $\mathcal D$ be a design of feature, horizon, lag and frequency combinations. Stack their real empirical residuals with influence functions as in III.16. Let $D_\mathcal D=\partial_\xi E[g_\mathcal D]$ denote the derivative of the population residual map with data-generating distribution held fixed, and $\Omega_\mathcal D$ the long-run covariance. Use dimensionless coordinates $\xi$ (II.9.3 with Jacobian II.9.3a; III.17.4; canonical chart V.16.1, which needs $\partial\chi/\partial\operatorname{atanh}\rho$ to connect with (III.19.e3)). For two-return residuals $D_\mathcal D$ is available exactly from II.8.6 with II.7.5; the $(\theta_1,\theta_2,\lambda)$ nuisance block is exactly linear (II.9.2); adjoint gradients: II.10.1a. The local information per base observation is

$$\mathcal I(\mathcal D)=D_\mathcal D^\top\Omega_\mathcal D^{-1}D_\mathcal D.\tag{III.19.e10}$$

(= IV.A.6.1, canonical there with the efficiency statement and sandwich alternative; cf. III.17.1. IV.A's $D=\partial_\xi\mu$ is minus this residual derivative; the information is unchanged. Here $\mathcal D$ is a design, not III.12.1's Hankel determinant.)

Rank, log determinant, smallest eigenvalue, or specific parameter contrast variance $a^\top\mathcal I^{-1}a$ assess the design (contrast gradient $a$, as in IV.A.7/IV.A.8.3; not the amplitude $a_j$, and not IV.A's feature weight $c$). The latter requires identification of the contrast; use appropriate rank-aware diagnostics if singular. With nuisance coordinates $\nu$, efficient local information for targets $\psi$ is the Schur complement $I_{\psi\psi}-I_{\psi\nu}I_{\nu\nu}^{-1}I_{\nu\psi}$ when invertible (canonical IV.A.7.1, with the projection form for the singular case; also III.17.5, and $=V_\perp^\top V_\perp$ in IV.B.10.2). All criteria depend on parameterization, noise covariance and the chosen target. Do not equate a visually strong correlation with high parameter information.

To see why redundant statistics need not help much, partition the covariance of existing and new residuals into $\Omega_{oo},\Omega_{on},\Omega_{no},\Omega_{nn}$. The information increment under optimal weighting is

$$\Delta I=(D_n-\Omega_{no}\Omega_{oo}^{-1}D_o)^\top(\Omega_{nn}-\Omega_{no}\Omega_{oo}^{-1}\Omega_{on})^{-1}(D_n-\Omega_{no}\Omega_{oo}^{-1}D_o).\tag{III.19.e11}$$

(= (IV.A.8.2), canonical there with the rank-one log-det update and the range caveat.) This follows by block inversion; it is positive semidefinite when the covariance is positive definite. If the new rows are transformations of old ones, $\Delta I=0$ (IV.B.11.1; III.16.5). This is the exact form of III.16.4's and III.17.1's warnings that redundant moments need not improve precision. New lags should supply sensitivities that are not already explained by the existing statistics and their covariance. In finite samples estimating a large covariance matrix can itself hurt performance.

**Connection (→ V.13.1, V.14.1–14.2, V.15.3):** (III.19.e10) is the unconditional counterpart of V.14.2's conditional feature information $(D_t^f)^\top\Sigma_t^{-1}D_t^f$. Score (OPG) information per observation from the filter (V.13.1, V.15.3) bounds it, so $\mathrm{eff}_a(\mathcal D)=a^\top\mathcal I_{\rm OPG}^{-1}a/a^\top\mathcal I(\mathcal D)^{-1}a\in(0,1]$ is a design-efficiency measure on simulated data at pilot parameters (unverified: the unconditional bound needs stationarity and mixing).

A practical proposed workflow (the fuller protocols are IV.A.10 and IV.B.12.3; steps 4–6 below are summaries of them):

1. Build candidate gaps on a roughly logarithmic grid spanning immediate dependence, fast decay, separation, slow decay and tail/noise checks. Use preliminary broad parameter ranges rather than oracle speeds: map pilot $\kappa$ ranges to the landmarks $1/\nu_a$, $d_g^*$ and the crossover (III.19.3–4), and seed with the D-optimal support of III.19.4.
2. Compute $C_V,C_L$, one-sided arbitrary-frequency responses (the modal form of III.19.5, V.3.3) and selected harmonic statistics (preferably the connected one-sided squared-return statistic of II.8.3a, which has no $\kappa_1+\kappa_2$ mode). Fit common decay rates under the structural constraints (e.g. $k_j=2a_j^2/h_j$, III.19.2); assess sign, curvature, and residuals, not merely fit quality. The two slowest visible rates need not be fundamentals (IV.7.4).
3. Generate horizon/frequency candidates using the model's response shapes: loadings IV.6.2–6.3, oracle projections IV.8.1–8.2 / IV.B.6.1, whitened visibility and nulling IV.8.3–8.4 (III.19.6). Include asymmetric argument pairs and independent marginal residuals for jumps (III.19.8). Designs need not be pairs: I.9.2 gives exact $n$-bar transforms, and three-bar statistics (IV.B.9.2; CIR third cumulant $2ks^3e^{-\kappa(t_3-t_1)}$ at the fundamental rate, unverified as a return statistic) are candidates. The same $(H,g,u)$ candidates and weights can serve V.7.1's predictive-compression weights.
4. Estimate a regularized long-run covariance accounting for overlapping bars, common marginals and slow persistence; use actual valid windows. Compare designs at equal observation span. Under the model the LRV is exact: overlap partition (IV.A.2.1), finite window (IV.A.3.2), infinite slow tail (IV.A.4.2), truncation bound (IV.A.4.3); use empirical HAC as a check (IV.A.9) and note IV.A.4.4 on short bandwidths. If a posterior is available, conditional innovations (V.14.1–14.2) replace $\Omega$ by summed conditional covariances with no HAC truncation, at the cost of no longer being filter-free.
5. Evaluate information over a plausible parameter region, not only at a single pilot estimate (IV.A.6–9). Favor designs with adequate weakest-direction information and stable target variances. Use independent pilot/validation data or account for data-dependent feature selection in uncertainty calculations.
6. Fit exact structural residuals jointly; verify selected lags on held-out dependence statistics, and distinguish population validity from sampling precision. Report weakly identified parameters instead of declaring an arbitrary lag set universally optimal.

### Verification and scope

Equations (III.19.e1)–(III.19.e3) and (III.19.e7)–(III.19.e8) are algebraic consequences of the already verified coefficient identities and the exact two-return transform. (III.19.e4)–(III.19.e6) follow from differentiating the exponential mixture. (III.19.e9) follows by differentiating the centered Gaussian compound-Poisson exponent. The information increment is a block-matrix identity. Example time and frequency landmarks are evaluated from these formulas. No empirical optimal-lag experiment, new calibration, formal proof in Lean, or filtering implementation is claimed. The design heuristics must be benchmarked against actual long-run noise and parameter recovery. Local oracle population benchmarks of the landmark gaps are in IV.A.11 and IV.B.12.2, earlier empirical results in IV.A.9; repeated-simulation validation remains open (IV.A.12). The D-optimal gap design in III.19.4 is a white-noise idealization.
