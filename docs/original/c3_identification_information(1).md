# Double Heston with cross-factor correlation
## Volume C.3 — Profiled information about factor correlation from returns

**Scope.** C.1.5 and C.2.3 settle *where* cross-factor correlation could be detected from returns: not in first and second moments, only through the cross-factor gap mode in higher-order and joint-CF statistics. This volume asks *how well*. It adds the four correlation coordinates $\epsilon=(a,b,c_{12},c_{21})$ of C.1.0 to the exact phase-feature GMM of IV.A at $\epsilon=0$ and computes their information profiled against the ten Volume I coordinates. This is the "method 5" feasibility test. Identifiers are `C.3.n`.

**Main result.** At the IV.A.11 benchmark, every cross-factor correlation is **practically unidentifiable from returns** with the IV.A.11 phase dictionary and with a 196-pattern extension.
- If the other parameters were known, each $\epsilon_i$ would carry useful information: SE $0.02$–$0.08$ at $10^5$ daily starts.
- Once the base parameters are profiled out, only **0.09–1.7%** of that information survives.
- SE $0.1$ would need roughly $10^4$–$3\times10^5$ years of daily returns. With the extended pool, the best direction ($c_{12}$) still needs about 4,000 years.
- The loss is the confounding predicted by C.1.5 (second moments) and C.2.7 (cross mode $\kappa_1+\kappa_2$ nearly collinear with $\kappa_2$).

Correlation should therefore be **fixed or regularized by assumption**, or identified from **additional data** such as options or realized-variance measures that observe the factors more directly (C.3.4). It should not be estimated from a return series alone.

**Verification.** `sage/16_correlated_information.py` first reproduces IV.A.11 **exactly**:
- 36 patterns;
- $\log\det I=-75.3838$;
- max spectral $|r_j|=0.2007524$;
- normalized LRV eigenvalues $0.001578$–$36.169$;
- all ten published standard errors at $N=10^5$ to three decimals.

It then appends the correlation columns $\partial\mu_f/\partial\epsilon=\mu_f\,\partial_\epsilon\log\mu_f$ from C.1.3. That score is verified in C.1 against Monte Carlo and in C.2 against exact cumulants. The numbers below are population (oracle-design) quantities at the stated parameter points, with the IV.A.11 conventions: features normalized by their LRV standard deviation and ridge $10^{-9}$.

### 1. Setup

**(C.3.1) Information with correlation coordinates.** With the IV.A.11 coordinates $\xi\in\mathbb R^{10}$ and the moment map $\mu(\xi,\epsilon)$ of the stacked $(\Re Y_f,\Im Y_f)$,
$$I=\begin{pmatrix}I_{\xi\xi}&I_{\xi\epsilon}\\I_{\epsilon\xi}&I_{\epsilon\epsilon}\end{pmatrix}=D^\top\Omega^{-1}D,\qquad D=[\partial_\xi\mu\ \ \partial_\epsilon\mu],$$
where $\Omega$ is the exact LRV of IV.A.3–4. It is evaluated at $\epsilon=0$ and does not depend on the correlation columns. The profiled information is the Schur complement $I_{\epsilon|\xi}=I_{\epsilon\epsilon}-I_{\epsilon\xi}I_{\xi\xi}^{-1}I_{\xi\epsilon}$ (IV.A.7.1). We report:
- the **fixed** SE $1/\sqrt{NI_{\epsilon_i\epsilon_i}}$, as if all else were known;
- the **profiled** SE $1/\sqrt{N(I_{\epsilon|\xi})_{ii}}$, other correlations fixed at zero;
- the **joint** SE $\sqrt{(I_{\epsilon|\xi}^{-1})_{ii}/N}$, all four correlations free;
- the retained fraction $(I_{\epsilon|\xi})_{ii}/I_{\epsilon_i\epsilon_i}$;
- the sample length for SE $0.1$, in years of 252 days.

$N=10^5$ is IV.A.11's illustrative sample (≈397 years).

### 2. Results at the IV.A.11 benchmark

$\kappa=(3,35)$, $\theta=(.026,.014)$, $\sigma=(.30,.85)$, $\rho=(-.55,-.45)$, $\lambda=12$, $\sigma_J=.025$; $k=(1.73,1.36)$.

**(C.3.2) IV.A.11 pool, 36 patterns.**

| Direction | SE fixed | SE profiled | SE joint | Retained | Years for SE 0.1 (profiled / joint) |
|:--|--:|--:|--:|--:|--:|
| $a=\langle W_1,W_2\rangle$ | 0.021 | 0.620 | 0.651 | $1.2\times10^{-3}$ | 15,300 / 16,800 |
| $b=\langle B_1,B_2\rangle$ | 0.080 | 2.698 | 4.237 | $8.8\times10^{-4}$ | 289,000 / 713,000 |
| $c_{12}=\langle W_1,B_2\rangle$ | 0.044 | 0.489 | 1.597 | $8.2\times10^{-3}$ | 9,500 / 101,000 |
| $c_{21}=\langle B_1,W_2\rangle$ | 0.073 | 0.868 | 3.302 | $7.0\times10^{-3}$ | 29,900 / 433,000 |

The eigenvalues of the profiled $4\times4$ information per start are $3.8\times10^{-7},\,1.9\times10^{-6},\,2.2\times10^{-5},\,5.8\times10^{-5}$. For comparison, IV.A.11's weakest base direction, the fast gamma shape, has SE 1.01 at $N=10^5$ in log units.

**(C.3.3) Extended pool, 196 patterns.** The extension adds:
- pairs $(H,T)\in\{(1,1),(1,5),(5,5),(5,20),(20,20)\}$ at gaps $\{0,3,7,14,28,56,112\}$ with frequency pairs $(.9,2.2)$, $(1.5,2.2)$, $(2.2,2.2)$, $(1.5,-2.2)$ in $s_R$ units, which emphasizes the $M_{12}$/$M_{22}$ channels of C.2.4;
- 20 more marginals.

| Direction | SE fixed | SE profiled | SE joint | Retained | Years for SE 0.1 (profiled / joint) |
|:--|--:|--:|--:|--:|--:|
| $a$ | 0.020 | 0.570 | 0.617 | $1.3\times10^{-3}$ | 12,900 / 15,100 |
| $b$ | 0.069 | 0.865 | 1.024 | $6.4\times10^{-3}$ | 29,700 / 41,600 |
| $c_{12}$ | 0.041 | 0.316 | 0.576 | $1.7\times10^{-2}$ | 4,000 / 13,200 |
| $c_{21}$ | 0.060 | 0.486 | 0.899 | $1.5\times10^{-2}$ | 9,400 / 32,100 |

Five times the dictionary buys a factor 1.1–3 in profiled SE. The bottleneck is the parameter confounding, not the feature choice.

**Reading.**
1. *Fixed vs profiled.* Each correlation moves the return distribution visibly. It moves it almost entirely along directions the independent model can already reach by adjusting jump variance (for $a$), leverage (for $c_{12},c_{21}$) or vol-of-vol and shape (for $b$). This is C.1.5's dictionary, now quantified at the CF level.
2. *Ordering.* Cross-leverage $c_{12}$ (return shocks of the slow factor driving the fast variance) is the least hopeless, and $b$ the most. The $b$ signal lives in $\kappa_1+\kappa_2$ modes of fourth-order statistics, which carry little information per start.
3. *Joint vs profiled.* The correlations are also confounded with each other, especially $c_{21}$ with $b$. Even granting a known base model, four free correlations are worse than one.

### 3. Other regimes

**(C.3.4)** *Pending the regime runs: see section (E) of the script.*

### 4. Consequences for calibration

**(C.3.5) Recommendations.**
1. **Do not free factor correlations in a returns-only calibration.** The local information is two to three orders of magnitude below that of the weakest Volume I parameter. A free correlation would mostly absorb noise and leak into the leverage, jump and shape estimates through the large off-diagonal $I_{\epsilon\xi}$.
2. **Treat correlation as a robustness dimension.** Because the scores are small-angle departures from the independent tangent space, a true nonzero correlation biases the independent fit mainly *along* those directions: jump variance for $a$, the $\rho_j$ for $c$, and $w_j$/$k_j$ for $b$. The first-order bias of a misspecified fit is $-I_{\xi\xi}^{-1}I_{\xi\epsilon}\epsilon$ (IV.A.7), computable from the matrices saved by the script (`16_information_results.npz`). That is the useful output here: how much an ignored correlation contaminates each reported parameter.
3. **External information is what identifies correlation.** Option-implied or realized-variance series observe $V_1+V_2$ or factor proxies directly. The $b$ channel then becomes a second-moment effect (C.1.4's $\partial_b\operatorname{Cov}(V_1,V_2)=\sigma_1\sigma_2E_\times/(\kappa_1+\kappa_2)$) instead of a fourth-order one.
4. **Finite-$\epsilon$ work** (C.4) is still needed for that joint-data setting and for robustness analyses at plausible correlation sizes.

**(C.3.6) Limits of this conclusion.**
- It is local ($\epsilon=0$), asymptotic and dictionary-specific. The phase-feature information is a lower bound on the full Fisher information.
- A likelihood-based bound, using Volume V's filter with the correlated generator of C.4, could be larger. It is *unverified* whether it is materially larger. The C.1.5/C.2.7 mechanisms act on the law of returns, not on the dictionary, so the qualitative conclusion is expected to persist.
- Boundary effects (large $|\epsilon|$) are outside the local analysis.

### Sources and status

- This volume (2026-11-27). Machinery: IV.A.2–4 (exact means, LRV and spectral tails), IV.A.6–7 (efficient information, Schur profiling), IV.A.11 (benchmark, reproduced exactly), C.1.3 (score).
- The numbers are exact population calculations up to quadrature, finite-difference and series truncation. The IV.A.11 reproduction bounds those errors far below the effects reported.
