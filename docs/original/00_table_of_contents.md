# Double Heston with independent jumps
## Table of contents and navigation hub

**Model.** Two independent CIR variance factors, each with within-factor price/variance correlation, plus independent zero-mean Gaussian compound-Poisson log-price jumps. The physical measure is used throughout, and only returns are observed. There are ten structural parameters $\Theta=(\kappa_1,\theta_1,\sigma_1,\rho_1,\kappa_2,\theta_2,\sigma_2,\rho_2,\lambda,\sigma_J)$, plus the log drift $m$.

**How the documents relate.**
- The **volumes** are the organized reference. IDs: `I.5.3a` (sections/results); III.19 sections are `III.19.n` and its equations `(III.19.eN)`; supplements use `IV.A.*`, `IV.B.*`.
- The **identity atlas** (`double_heston_identity_atlas.md`, not in this folder) is the research ledger with topical IDs (`AFF-03`) and the experiment history (atlas §16). Every atlas ID has one home volume (crosswalk §7).
- After the 28-pair cross-volume review, each volume carries "Connection (→ ID)" remarks, "Canonical / restated" pointers and model-derived design rules. Items marked *(unverified)* in the volumes are plausible but not proved or checked.

**Status key.** ✅ written · 🛠 planned (scope fixed, not yet written)

---

## 1. Volumes

| Vol | File | Title | Scope (one line) | Status |
|---|---|---|---|---|
| I | [`01_general_identities.md`](01_general_identities.md) | General model identities | SDE, natural coordinates, Möbius/Riccati solution, exact one-, two- and multi-return transforms, endpoint kernel definition | ✅ |
| I.A | [`noise/01a_noisy_observations.md`](noise/01a_noisy_observations.md) | Supplement: Volume I under noisy market observations | Noise classes N1–N4, exact noisy linear-statistic transform, pre-averaging, skip-one rule, state-dependent noise, seasonality/calendar, scheduled jumps, NVDA diagnostics | ✅ |
| II | [`02_derivatives_and_identities.md`](02_derivatives_and_identities.md) | Derivatives and related identities | Time, frequency, endpoint, structural and matrix-exponential derivatives; Taylor engine; jump derivatives | ✅ |
| II.A | [`noise/02a_noisy_derivatives.md`](noise/02a_noisy_derivatives.md) | Supplement: Volume II under noisy market observations | Additive noise split of derivatives, odd-cumulant invariance, horizon second differences free of noise/jumps/drift, seasonal Riccati/directional coefficients, noise lag-cumulant rule, extended linear profiling block, $f$-coordinate derivatives | ✅ |
| III | [`03_parameters_moments_calibration.md`](03_parameters_moments_calibration.md) | Parameters, moments, dependence and calibration | Observable moments, lag dependence, Prony/inversion, jump separation, GMM, information, degeneracies | ✅ |
| III.19 | [`03a_shapes_and_observation_design.md`](03a_shapes_and_observation_design.md) | Supplement: shapes of observable statistics and observation design | $C_V,C_L$ curves, lag/frequency/gamma/jump shapes, gap landmarks, information-based design | ✅ |
| IV | [`04_special_functions_and_spectral_mathematics.md`](04_special_functions_and_spectral_mathematics.md) | Gamma, Laguerre, Bessel and spectral mathematics | Laguerre spectrum of CIR, modal endpoint loadings, covariance of arbitrary features, Bessel kernel | ✅ |
| IV.A | [`04a_information_optimal_observation_design.md`](04a_information_optimal_observation_design.md) | Supplement: information-optimal observable statistics and calibration design | Exact CFs/LRVs of overlapping patterns, efficient GMM information, nuisance profiling, design selection, benchmark | ✅ |
| IV.B | [`04b_additional_estimating_equations.md`](04b_additional_estimating_equations.md) | Additional estimating equations and structural identification | Fundamental-only correlations, unequal-duration $V,L$ curves, gamma-shape and jump equations, instruments | ✅ |
| V | [`05_filtering_likelihood_numerical_methods.md`](05_filtering_likelihood_numerical_methods.md) | Filtering, likelihood and numerical methods | Exact filter, Laguerre/Bessel/grid filters, smoothing, adjoint scores, conditional estimating equations, numerics | ✅ |
| C.1 | [`correlated/c1_first_order_score.md`](../correlated/c1_first_order_score.md) | Correlated extension: first-order correlation score | Cross-factor correlations $(a,b,c_{12},c_{21})$, non-affinity, tilted gamma law, closed-form score at independence, second-moment blindness | ✅ |
| VI | `06_…` | Numerical recovery studies and validation | Recovery experiments, atlas §16 ledger, multi-truth validation | 🛠 |

---

## 2. Quick navigation by task

- **Compute a CF / Möbius entries $A,B,L,F$:** I.5.1–I.5.3a (branch rules I.5.3a), I.4.3; one-bar CF I.7.1; endpoint transform I.7.3; $P,Q,Z$ I.7.4; multi-bar products I.9.1–I.9.2; overlapping patterns IV.A.2.1.
- **Two-return dependence transform $\mathcal R$:** I.8.1–I.8.2 (collapsed form), I.8.4 (gap modes, log vs ratio); derivatives II.8.1–II.8.6; spectral form IV.7.3; covariance identities III.10.
- **Laguerre/modal loadings:** basis IV.3; one-bar loadings IV.6.1–IV.6.3; block loadings IV.A.2.2; feature covariance IV.7.1–IV.7.2; filter observation matrix V.3.1–V.3.3.
- **Choose lags/gaps/windows:** III.19.4 (landmarks, $d_g^*$ eq. III.19.e6), IV.A.8.5 (collected rules), III.11.3 (windows), II.8.6 / II.9.3b (sensitivity origin), V.7.1a.
- **Choose frequencies / replace cos–sin dictionaries:** IV.8.3 (visibility), IV.A.8.5, III.16.2, III.19.6, IV.B.6.2, V.7.1a; model-based features IV.8.1–IV.8.2, IV.B.6.1.
- **Jump identification:** I.3.1–I.3.2, II.11, III.15.1–III.15.5, III.19.8 (landmarks), IV.B.8.1–IV.B.8.3, V.13.5.
- **Gamma shape $k$:** I.8.4 ($k=A_1^2/(2A_2)$), IV.7.3, II.8.3a, III.9.2a, III.13.1, III.19.7, IV.B.4.1–IV.B.4.4, IV.B.5.2; information limit IV.1.3, IV.3.5.
- **Leverage $\eta$ / time asymmetry:** I.7.4, I.8.3, III.9.1–III.9.3a, III.19.6 (e7–e8), IV.6.4, IV.B.3, IV.B.7.1–IV.B.7.3; $\eta=s/2$ ($\chi=0$) degeneracy II.7.3, III.13.3, III.18.1.
- **Exact means/covariances/LRV of features:** IV.A.2–IV.A.4 (incl. lag tails IV.A.4.2–IV.A.4.3, HAC IV.A.4.4), IV.7.1, III.16.4; nonlinear statistics IV.A.5, IV.B.11.2.
- **GMM weighting, information, Schur/nuisance profiling:** III.16, III.17.1–III.17.5, IV.A.6.1–IV.A.6.4, IV.A.7.1, IV.A.8.3a, IV.B.10–IV.B.11, III.19.9 (e10–e11).
- **Design selection:** IV.A.8 (incl. IV.A.8.2 $\Delta I$), IV.A.9 (robust), IV.A.10 (protocol), IV.A.11 (benchmark), IV.B.12.2–IV.B.12.3, III.19.9.
- **Filtering/likelihood/scores:** V.1–V.3 (exact filter, Laplace recursion, Laguerre operators), V.8–V.9 (Bessel kernel, grids), V.12 (smoothing/adjoint), V.13 (gradients), V.14 (conditional estimating equations), V.16 (calibration architecture).
- **Numerical stability/branches:** I.5.3a (continuous log, $2\pi ik$ warning), I.11, II.12, IV.12, V.10 (Fourier inversion), V.15 (convergence/error diagnostics), V.4 (spectral truncation/positivity).

---

## 3. Section tables

### Volume I — General model identities ✅

| § | Topic | Key results |
|---|---|---|
| 0 | Conventions | Units (years; other volumes' bar counts), transform arguments, branch convention, cross-volume symbol notes |
| 1 | The model | SDE and parameters (I.1.1); price vs log drift (I.1.2); decomposition (I.1.3); quadratic variations (I.1.4); mean return and $m$ (I.1.5) |
| 2 | Natural coordinates, stationary law | $(\kappa,k,s,\eta,w)$ (I.2.1); gamma law (I.2.2); moments/cumulants (I.2.2a); autocovariance, $C_V$/$C_L$ as covariances (I.2.3) |
| 3 | Jump transform | $\mathcal J_\tau$, $B_J$, jump-frequency landmarks with criteria (I.3.1); Gaussian limit in $(J_2,\gamma)$ (I.3.2) |
| 4 | Generators and affine structure | Generator (I.4.1); Fourier-weighted generator (I.4.2); Riccati (I.4.3); two-factor product (I.4.4) |
| 5 | Möbius solution | Normalized matrix exponential (I.5.1); Cayley–Hamilton form, $\mathcal A_\tau=g_\tau(0)$ (I.5.2); roots (I.5.3); branch-free denominator (I.5.3a); determinant, horizon recurrence (I.5.4) |
| 6 | CIR transition | $z=0$ flow (I.6.1); noncentral $\chi^2$, Poisson–gamma sampler (I.6.2) |
| 7 | Stationary transforms | $G^{-k}$ (I.7.1); terminal (I.7.2); two-endpoint (I.7.3); $P,Q,Z,T$, $(1-z)P=(\chi+z)Q$, Laguerre generating function (I.7.4) |
| 8 | Two nonoverlapping returns | Jump cancellation (I.8.1); collapsed $\prod_j(1+P_jQ_je^{-\kappa_jg_0})^{-k_j}$ (I.8.2); time asymmetry (I.8.3); gap modes, $\Pi_j=P_jQ_j$, gap-design remark (I.8.4) |
| 9 | Finite-dimensional transforms | Chronological product (I.9.1); joint transform, overlaps, block loadings (I.9.2) |
| 10 | Integrated variance, endpoint kernel | Return given $(x,y,I)$ (I.10.1); additive functional (I.10.2); kernel definition (I.10.3) |
| 11 | Consistency checks | Limits, symmetries, spectral sum, Fourier-axis bound, block determinant |
| 12 | Roadmap and provenance | Dependencies incl. III.19, IV.A, IV.B, V |

### Volume II — Derivatives and related identities ✅

| § | Topic | Key results |
|---|---|---|
| 0 | Notation | $\alpha,\beta,b,c$; local symbol overloads ($H$, $U$, $M_{ab}$, $D$, units) |
| 1 | Transform calculus | Moment/cumulant derivatives (II.1.1); recursion, cumulants $\varkappa_n$ (II.1.2); quotient/log/power rules (II.1.3) |
| 2 | Duration derivatives | Riccati time series (II.2.1); matrix flow (II.2.2); slopes (II.2.3); horizon slope/curvature, jump-free horizon differences (II.2.4) |
| 3 | Frequency and terminal derivatives | $z$-sensitivities (II.3.1–II.3.2); mixed $(z,q)$ (II.3.3); closed $\partial_q^n$ (II.3.4) |
| 4 | Taylor engine at zero | $d_{a,b}$ ODEs (II.4.1); low orders with $\mathcal A,\mathcal B,\mathcal I$ (II.4.2) |
| 5 | Starting-state, endpoint, integrated variance | CIR cumulants (II.5.1); integrated-variance argument (II.5.2); $\operatorname{Var}(I)$, $\operatorname{Cov}(V,I)$, cross-bar $C_V,C_L$ (II.5.2a); endpoint moments (II.5.3–II.5.4); gamma scores (II.5.5) |
| 6 | Stationary frequency derivatives | II.6.1–II.6.2 |
| 7 | Auxiliary functions $G,T,P,Q,Z$ | Duration ODEs (II.7.1); $p_{1,2},q_{1,2}$ (II.7.2); directional constraint, $\chi=0$ (II.7.3); return variance (II.7.4); arbitrary variables (II.7.5); coefficient engine (II.7.6) |
| 8 | Two-return transform derivatives | II.8.1–II.8.2; mixed cumulants (II.8.3); finite-frequency hierarchy (II.8.3a); $M_{ab}$ amplitudes (II.8.4); ratio vs log (II.8.5); gap/structural, gap-choice rule (II.8.6) |
| 9 | Structural parameter derivatives | Sensitivity ODEs (II.9.1); $\theta$/$k$ linearity (II.9.2); Jacobians (II.9.3, II.9.3a); persistence-only direction (II.9.3b); second order (II.9.4) |
| 10 | Matrix-exponential derivatives | Fréchet (II.10.1); adjoint pullback (II.10.1a); higher (II.10.2); discriminant (II.10.3); exponents (II.10.4); multi-bar (II.10.5) |
| 11 | Jump derivatives | Frequency (II.11.1); sensitivities, $u^*=\sqrt2/\sigma_J$, landmark criteria (II.11.2); Gaussian boundary (II.11.3); $(J_2,J_4)$ (II.11.4) |
| 12 | Checks and index | Implementation checks, formula index, spot checks |

### Volume III — Parameters, moments, dependence and calibration ✅

| § | Topic |
|---|---|
| 0 | Notation, standing assumptions, units and cross-volume symbol notes |
| 1 | Parameter combinations (→ I.2.1, I.1.4) |
| 2–4 | Stationary, conditional (III.3.1 all orders) and integrated variance moments; conditional closed forms (III.4.3) |
| 5 | Marginal return moments/cumulants; conditional return variance (III.5.3); magnitude/phase $\mathsf{Mag},\mathsf{Ph}$ (III.5.6) |
| 6 | Return–variance mixed moments |
| 7–8 | Lagged return covariance; squared/absolute-return dependence (4 vs 5 rates, III.8.2) |
| 9 | Leverage, $C_L=M_{12}-M_{21}$ (III.9.1); one-sided CF covariances (III.9.2); connected rows (III.9.2a); directional residues (III.9.3, III.9.3a) |
| 10 | Covariance identities; ratio vs log (III.10.3); rank-one log modes $\mathbf A_j$ (III.10.4) |
| 11 | Recurrences; shift polynomials; lag windows and model-derived window/gap rule (III.11.3) |
| 12 | Prony/Hankel/pencil; isolation (III.12.4); robustness (III.12.5) |
| 13 | Direct algebraic inversion; $\varrho_p,\varrho_q$ ratios; $\chi=0$ failure (III.13.3) |
| 14 | Multihorizon recovery; HF root $r_-$, $\Pi_j^-$ (III.14.4); horizon contrasts $\mathcal K_n$ (III.14.5) |
| 15 | Jump separation (III.15.1–III.15.5) incl. jump-frequency criteria (III.15.4) |
| 16 | Empirical CFs, frequency rule (III.16.2), chart (III.16.3), LRV/HAC (III.16.4), variable projection (III.16.5) |
| 17 | Information and efficiency; nuisance algebra (III.17.5) |
| 18 | Degeneracies, profiles, confidence, acceptance, signature map (III.18.5) |
| 19 | Supplement `03a` (table below) |

### III.19 supplement — shapes and observation design ✅

| § | Topic | Equations |
|---|---|---|
| III.19.1 | Four kinds of shape | — |
| III.19.2 | Integrated-variance and leverage curves | $C_V$ (e1), $C_L$ (e2), modal inversion (e3) |
| III.19.3 | Reading lag shape | log-convexity $K_{\rm eff}$ (e4), crossover $g_\times$ (e5) |
| III.19.4 | Time-scale and lag-grid design | $d_g^*$ (e6); gap landmarks; D-optimal lag calculation |
| III.19.5 | Nonlinear-statistic modes | harmonic table |
| III.19.6 | Frequency and directional shape | antisymmetry (e7), log-asymmetry (e8); frequency rule |
| III.19.7 | Gamma-shape signatures and horizons | — |
| III.19.8 | Jump shape and separation | $B_J$ (e9); jump-frequency criteria |
| III.19.9 | Statistically chosen observations | information (e10), $\Delta I$ (e11) |

### Volume IV — Gamma, Laguerre, Bessel and spectral mathematics ✅

| § | Topic | Key results |
|---|---|---|
| 0 | Notation | Signed orthonormal basis; multi-indices; branch convention; cross-volume symbol notes |
| 1 | Gamma identities | IV.1.1; moments (IV.1.2); scores, information, Schur complement for $\log k$ (IV.1.3) |
| 2 | Exact CIR transition | Poisson–gamma (IV.2.1); Bessel density (IV.2.2); detailed balance, NB cell transition (IV.2.3) |
| 3 | Laguerre basis | IV.3.1; generating function (IV.3.2); Jacobi recurrence (IV.3.3); triple products (IV.3.4); score expansion, weak $k$ direction (IV.3.5) |
| 4 | CIR spectral theory | Eigenfunctions (IV.4.1); Hille–Hardy (IV.4.2); state covariance (IV.4.3) |
| 5 | Two-factor tensor spectrum | IV.5.1; rate ordering and collisions (IV.5.2) |
| 6 | One-bar Laguerre coefficients | $(1-Qt+Ph-Zth)^{-k}$ (IV.6.1); $F^\ell_{ab}$ (IV.6.2); modal responses (IV.6.3); asymmetry, $\chi=0$ (IV.6.4) |
| 7 | Covariance of arbitrary features | Spectral covariance, tail bound (IV.7.1); mode cutoffs (IV.7.2); $k$ from residues (IV.7.3); rank-one residues (IV.7.4) |
| 8 | Feature and lag design | Ideal feature (IV.8.1–IV.8.2); visibility (IV.8.3); suppression (IV.8.4); protocol incl. gap/frequency rules (IV.8.5) |
| 9 | Exact endpoint kernel | IV.9.1; Möbius/Bessel/${}_0F_1$ (IV.9.2); identities (IV.9.3); coordinates (IV.9.4); differential (IV.9.5) |
| 10 | Complex CIR conjugation | IV.10.1 ($a_*=r_-$); IV.10.2; bridge (IV.10.3) |
| 11 | Spectral kernel, two factors | IV.11.1–IV.11.2 |
| 12 | Checks | Acceptance checks, spot checks, IV.8 example (hand-chosen frequency grid noted) |

### Volume IV.A — Information-optimal statistics and design ✅

| § | Topic |
|---|---|
| 0 | Notation, units (bars, 0-based $t$), local disambiguation |
| 1 | Phase-pattern features, moment map |
| 2 | Overlapping-pattern CFs by event partition (IV.A.2.1); block responses and loadings (IV.A.2.2) |
| 3 | Real-stacked covariance (IV.A.3.1); finite-window and long-run $\Omega$ (IV.A.3.3) |
| 4 | Lag tails in closed spectral form (IV.A.4.1–IV.A.4.2); truncation bound (IV.A.4.3); HAC bandwidth (IV.A.4.4) |
| 5 | Influence functions for nonlinear statistics |
| 6 | Efficient GMM information (IV.A.6.1); optimal scalar (IV.A.6.2); compression (IV.A.6.3); one-step (IV.A.6.4) |
| 7 | Nuisance-profiled information (IV.A.7.1) |
| 8 | Candidate shapes (IV.A.8.1); $\Delta I$ (IV.A.8.2); objectives (IV.A.8.3, IV.A.8.3a); IV.A.8.4; **model-derived gap/window/frequency rules (IV.A.8.5)** |
| 9 | Robust/adaptive design; historical caveat |
| 10 | Filter-free calibration protocol (canonical pipeline) |
| 11 | Population design benchmark; origin of gap grid (oracle); frequency diagnostics |
| 12 | Validation, limitations, dependencies |

### Volume IV.B — Additional estimating equations ✅

| § | Topic | Key results |
|---|---|---|
| 0 | Conventions | Units (years in formulas, bars in IV.B.12 examples); sources; local notation ($s_R$, $v$, $F,G,B$) |
| 1 | Fundamental-only directional correlations | Degree restriction (IV.B.1.1); one-sided derivatives (IV.B.1.2); bounded linear feature (IV.B.1.3) |
| 2 | $V,L$ curves at matched horizons | Equal durations (IV.B.2.1); unequal $V_{H,T},L_{H,T}$ (IV.B.2.2); modal equations (IV.B.2.3) |
| 3 | Start-only response | IV.B.3.1; $B_{H,T,g}$ (IV.B.3.2); $z\to0$ (IV.B.3.3); cross-multiplied equation (IV.B.3.4) |
| 4 | Gamma shape from harmonic curvature | IV.B.4.1; $k_j=f_j^2/c_j^{(2)}$ (IV.B.4.2); tilted cumulant (IV.B.4.3); $\chi=0$ higher order (IV.B.4.4) |
| 5 | Multihorizon recovery without leverage amplitude | coth form (IV.B.5.1); $s,\eta,k$ (IV.B.5.2); horizon design |
| 6 | Laguerre-derived features and instruments | Oracle feature (IV.B.6.1); projection, model dictionary (IV.B.6.2); matrix family (IV.B.6.3) |
| 7 | Time-asymmetry equations | Matched reversal (IV.B.7.1); contrasts, $\eta=0$ reversibility (IV.B.7.2); leverage vs skew (IV.B.7.3) |
| 8 | Jump equations | Residual $B_J$ (IV.B.8.1); two-frequency inversion $\varrho$, landmarks (IV.B.8.2); moments, Gaussian boundary (IV.B.8.3) |
| 9 | Three-return and higher | Block moment (IV.B.9.1); three-linear-return identity (IV.B.9.2); phase cumulants (IV.B.9.3) |
| 10 | Optimal instruments | Fixed dictionary (IV.B.10.1); efficient contrast (IV.B.10.2); finite-history instruments $\mathcal Z_t$ (IV.B.10.3) |
| 11 | Combining without double counting | IV.B.11.1; cumulant IFs, HAC bandwidth (IV.B.11.2); IV.B.11.3; bookkeeping (IV.B.11.4) |
| 12 | Verification and protocol | Checks (IV.B.12.1); benchmark, gap/frequency rules (IV.B.12.2); workflow (IV.B.12.3); dependencies (IV.B.12.4) |

### Volume V — Filtering, likelihood and numerical methods ✅

| § | Topic | Key results |
|---|---|---|
| 0 | Conventions | Units (years), local symbol disambiguation; filtering/likelihood/scores canonical here |
| 1 | Exact Bayesian filtering | Observation measure $\mathcal A_r$ (V.1.1); forward filter (V.1.2); prediction/missing data (V.1.3) |
| 2 | Conditional Laplace recursion | $\mathcal H_t(q)$ (V.2.1); future-duration prediction (V.2.2) |
| 3 | Laguerre observation operators | $M_{ab}(r)$ (V.3.1); validation identities (V.3.2); predictive CF, modal covariance, transfer matrices (V.3.3) |
| 4 | Spectral filtering, truncation, positivity | Index sets (V.4.1); operator error (V.4.2); diagnostics (V.4.3) |
| 5 | Positive Laguerre amplitudes | V.5.1–V.5.4 |
| 6 | PSD Gram representations | V.6.1–V.6.3 (moment map $\mathcal C(B)$) |
| 7 | Predictive posterior compression | V.7.1; **model-derived $(H,g,u,\omega)$ (V.7.1a)**; prediction error, choice of $N$ (V.7.2) |
| 8 | Bessel-kernel filtering | V.8.1; two-factor separability (V.8.2) |
| 9 | Quadrature and reversible CIR grids | Resolution bound (V.9.1); square-root grid, node count (V.9.2); cell transition (V.9.3); reversible quadrature (V.9.4); V.9.5; tests (V.9.6) |
| 10 | Fourier inversion, stability | Spacing/cutoff (V.10.1); kernel evaluation (V.10.2); drift/simulation conventions (V.10.3) |
| 11 | Adaptive support, retained paths | V.11.1–V.11.3 |
| 12 | Backward recursion, smoothing | V.12.1; separable adjoint (V.12.2); spectral adjoint, one-bar smoother (V.12.3) |
| 13 | Likelihood gradients | Tangent (V.13.1); adjoint score (V.13.2); factor sensitivities (V.13.3); balancing (V.13.4); jump/drift (V.13.5); kernel derivatives (V.13.6) |
| 14 | Conditional estimating equations | Conditional feature moments (V.14.1); optimal estimating function, OPG (V.14.2) |
| 15 | Convergence and error diagnostics | Hierarchy (V.15.1); profile error (V.15.2); $D_{\rm num}$ (V.15.3); tests (V.15.4) |
| 16 | Calibration architecture | Initialization, chart (V.16.1); refinement (V.16.2); representation choice (V.16.3) |
| 17 | Verification crosswalk | Archives, spot checks |

### Volume VI — Numerical recovery studies and validation 🛠

Sources: atlas §16 (corrections 16.1, executed checks 16.2, experiment ledger 16.3, population-proof vs practical routes 16.4); atlas §15.5 priorities (global jump profile, connected-row design, contrast fitting, multi-truth validation); spot checks at the ends of II, III, IV, V; the duplicated "hard cancellation" historical remark (III.12.5, III.17.5, IV.A.9); rerun of IV.A.11 with model-derived gap/frequency pools.

---

## 4. Topic concordance

"Canonical" is the home stated by the volumes themselves; "Also stated in" lists restatements and specializations. Where volumes disagree the row says so (see §8).

### 4.1 Model and coordinates

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| SDE, parameter vector, decomposition | I.1.1, I.1.3 | III.0, V.0 | |
| Quadratic variation; $E[\mathrm{QV}]=\delta(\theta_1+\theta_2+J_2)=s_R^2$ | I.1.4 | III.1.2, III.5.5, IV.A.11 | $s_R$ = IV.B's former $b$ |
| Mean return, drift recovery/profiling | I.1.5 | III.5.2, III.15.1, II.9.2, IV.B.9.2, V.16.1 | Drift grouped with diffusion in IV.B.8.1, with jumps in V |
| Natural coordinates $(k,s,\eta,w)$, Feller, inverse | I.2.1 | III.1.1, IV.0, IV.B.0, V.0 | |
| Stationary gamma law, $H_0$ | I.2.2 | IV.1, III.2.1, V.2.1 | |
| Stationary moments/cumulants; CV/skew/kurtosis | I.2.2a | III.2.1–III.2.2, IV.1.2, II.5.1 ($\tau\to\infty$), III.19.7 | III.2.1 keeps shape summaries |
| Negative/tilted gamma moments | IV.1.2 | III.2.1 | |
| Gamma scores; information; Schur for $\log k$ | II.5.5; IV.1.3 | IV.3.5, V.13.4, IV.A.11 | |
| Variance autocovariance $we^{-\kappa g}$, half-life | I.2.3 (n=1), IV.4.3 (general) | II.5.2a, III.2.3, V.3.2, IV.5.1 | |
| CIR transition, Poisson–gamma sampler | I.6.2 | IV.2.1, III.3.1, V.9.1, V.9.3, V.10.3 | |
| CIR density (Bessel), CDF, detailed balance | IV.2.1–IV.2.3 | I.6.2 | |
| Conditional CIR cumulants (all orders) | II.5.1 | III.3.1 (Poisson–gamma form), I.6.2 ($n\le2$), IV.2.1, V.9.1 | |
| NB separable $\pi p_\tau$, cell transition | IV.2.3 | V.9.3 | |
| Optimizer chart | V.16.1 (proposed $\log w,\log k$, linear $\gamma$) | III.16.3 ($\log s$), IV.A.11/IV.B.12.2 ($\log w$, $\log\gamma$) | Decision, §8 |
| Coordinate Jacobians, Hessian chain rule | II.9.3, II.9.3a | III.16.3, III.17.4, IV.A.11, IV.B.12.2, V.15.3, V.16.1 | |
| Linearity in $(\theta_1,\theta_2,\lambda)$; $k$-linearity | II.9.2 | I.1.5, I.2.1, III.14.5, III.16.3, III.16.5, IV.A.11, IV.B.8.1, IV.B.11.4, V.13.6 | |

### 4.2 Riccati, Möbius, CF

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| Generator, Riccati system | I.4.1–I.4.3 | II.2.1 | |
| Möbius normalization, branches | I.5.1–I.5.3a | IV.0, IV.9.1, IV.10.2, IV.A.2.1 | |
| $\mathcal A_\tau=g_\tau(0)$, $s_\tau=\kappa s\mathcal A_\tau$ | I.5.2 | III.4, III.19.2, IV.4.3, IV.B.0 | |
| Roots; $r_-=a_*$ | I.5.3 | III.14.4, IV.10.1, V.8.1 | |
| Complex-CIR denominator identity | I.5.3a (algebra), IV.10.1–IV.10.2 | V.8.1 | |
| $\Delta_M=e^{b\tau}$, discriminant, semigroup | I.5.4, II.2.2, II.10.3 | IV.9.1, IV.9.5, IV.B.5.1, IV.B.9.2, V.8.1, V.10.2, V.13.6 | |
| Horizon-multiple recurrence | I.5.4 | IV.B.5 | N-horizon estimator unverified |
| $Q$-Riccati coth form | IV.B.5.1 (solves II.7.1) | II.7.1, III.14.1 | |
| Marginal $G^{-k}$ | I.7.1 | IV.6.1, IV.B.8.1, IV.A.2.2 | |
| Two-endpoint transform $\mathcal T$ | I.7.3 | II.5.3–II.5.4, III.3.3, IV.6.1 | |
| Multi-bar product, joint/overlap transform | I.9.1–I.9.2 | IV.A.2.1 (overlap algorithm canonical), IV.B.9.2, V.2.2, V.3.3 | |
| Block responses $G_*,P_*,Q_*,Z_*$; $Z_*-P_*Q_*$ | I.7.2–I.7.4 on I.9.1; IV.A.2.2 | II.10.5, I.9.2 | |
| Conditional return given $(x,y,I)$; additive functional | I.10.1; I.10.2 | IV.10.3, II.5.2, V.10.3 | |
| Endpoint kernel definition / identities | I.10.3 / IV.9.3 | IV.9.1–IV.9.2, IV.10.1, IV.11.2, V.8.1, V.10.2, IV.B.9.1 | |
| Kernel derivatives | IV.9.5 | V.13.6 (Bessel form) | IV.9.5 preferred |
| Hermitian symmetry | II.12 (item 6) | V.10.1, IV.A.1.1 | |
| Consistency checks | I.11 | II.12, IV.12, V.15.1 | |

### 4.3 Directional $P,Q,Z$ and time asymmetry

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| $(1-z)P=(\chi+z)Q$; $\rho=0\Rightarrow P=-Q$ | I.7.4 | II.2.4, II.5.3, II.7.3, III.9.3, III.19.6, IV.6.4, IV.B.0 | Single-frequency legs only (IV.A.2.2) |
| $Z-PQ=\Delta_M/G^2$ | I.7.4 | II.5.4, IV.6.1, IV.B.9.2 | |
| $p_1,q_1,p_2,q_2$; $q_1=-s\mathcal A/2$, $p_1=\chi q_1$ | II.7.2–II.7.3 | III.7.2, III.19.2, IV.6.3, IV.B.0 | |
| $\chi=0$ ($\eta=s/2$) degeneracy | II.7.3 (algebra), IV.6.4 (spectral) | III.13.3, III.14.4, III.18.1, III.19.2 | |
| Tilted endpoint means $\theta(1+Q)$, $\theta(1-P)$ | III.6.1 | I.7.4, II.5.3, IV.6.3 | |
| Time asymmetry (equal bars), e7/e8 | I.8.3 | III.19.6, IV.6.4 (modal), IV.A.8.1 | |
| Time asymmetry (unequal $H,T$) | IV.B.7.1 | I.8.3 | Lowest term $L_{H,T}(zv^2-z^2v)/2$ |
| $C_L=M_{12}-M_{21}$ | III.19.e2 | III.9.1, I.8.3, IV.B.2.1 | |
| Directional residues, shift matrix | I.7.4/I.8.3; III.9.3a | III.9.3, III.13.4, IV.6.4 | |
| Start-only response $B$; $G_j=\chi_jB_j$ | IV.B.3 | III.9.3, III.9.3a ($H=T$), II.5.3 | |
| Zero-leverage reversibility | IV.B.7.2 | IV.2.3, IV.6.2, I.8.3 | Converse unverified |
| End-minus-start modal asymmetry | IV.6.4 | II.5.3, III.19.6, IV.B.7.1 | |

### 4.4 Pair dependence and gap modes

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| Gap/lag convention (lag = gap count + 1) | I.8.2 | III.0, III.19 preamble, V.0, V.3.3 | |
| Jump/drift cancellation in normalized ratio | I.8.1 | IV.A.5, IV.B.1.1, IV.B.7.1, IV.B.9.3 | Cancels in mean, not covariance |
| Collapsed two-bar transform $\mathcal R$ | I.8.2 | III.7.1, IV.7.3, IV.B.0, V.3.3, III.14.4 | |
| One-sided response $\partial_w\log\mathcal R$ | I.8.2; II.8.2 | III.9.2, III.19.5, IV.B.1.2, IV.7.2 | III.9.2a/9.3a swap $F/G$ letters |
| Gap expansions log vs ratio; cross rates $\nu_{nm}$ | I.8.4 | II.8.3, II.8.5, III.10.3–III.10.4, III.13.1, IV.7.3, IV.A.4.2, V.3.3 | |
| Ratio residues $C_{nm}$, $C_{20}/C_{10}^2=(k+1)/(2k)$ | I.8.4 (coefficients), IV.7.3 (derivation) | III.10.3 (ratio relations), III.19.7, IV.A.4.2 | |
| Fourier-axis bound $\lvert P\rvert^2+\lvert G\rvert^{-2}\le1$ | IV.7.1 | I.8.4, III.10.3 | Convergence for all gaps |
| Amplitudes $a_j,b_j,c_j$ of $M_{11},M_{21},M_{12}$ | II.8.4 | III.7.2, III.8.2, III.13.1, III.19.2 | $a_j=a_{e_j}b_{e_j}$ (IV.7.1) |
| Squared-return modes: $M_{22}$ 4 rates, $\operatorname{Cov}(R_A^2,R_B^2)$ 5 | II.8.4–II.8.5, IV.7.2 | III.8.1–III.8.2, III.19.5, IV.B.4.2, V.3.3 | Resolved consistently |
| Connected CF–square row, finite-frequency hierarchy | II.8.3a | III.9.2a, IV.B.4.1, IV.B.4.3 | |
| Mode-set (harmonic) table | IV.7.2, IV.5.2 | III.19.5, III.11.2 | |
| Modal covariance of lag features | IV.7.1; V.3.3 (Connection) | III.10.2, III.12.3, III.16.4, III.19.5 | |
| Rank-one residues / Hankel pencil | IV.7.4; III.12.3 | IV.B.6.3, IV.A.3.1 (both transposed) | |
| Log-rate sensitivity $n\kappa ge^{-n\kappa g}$ | II.9.3b | II.8.6, III.11.3, III.12.5, III.19.4, IV.8.5, V.7.1a | |
| Root-separation gap $d_g^*$ | III.19.e6 | III.9.3a, III.11.1, III.12.4, IV.8.5, IV.A.8.5, IV.A.11, IV.B.12.2, V.7.1a | |
| Tail / suppression bound $e^{-\nu_*g}$ | IV.7.1 | IV.A.4.3 (summed), V.7.2, III.19.4 (two-mode) | |
| Log-convexity $K_{\rm eff}$; crossover gap | III.19.e4, III.19.e5 | IV.4.3, IV.5.2 | |

### 4.5 Moments, cumulants, integrated variance

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| Moment–cumulant conversion | II.1.2 | III.5.1 | |
| Marginal cumulant engine | II.7.6 | III.5.1, IV.7.2 | |
| Stationary return variance | II.7.4 (transform), III.5.2 (Itô) | III.15.1, IV.A.11 | Keep both? §8 |
| Conditional return variance; $\operatorname{Var}_x(I_H)$ | III.5.3; III.4.3 | II.4.2, II.7.4, II.5.2 | |
| Integrated-variance moments (stationary) | II.5.2a | I.2.3, III.4.1–III.4.2, IV.4.3 | |
| $C_V$ (equal durations) | III.19.e1 | III.13.2, IV.B.2.1, II.5.2a, III.18.5 | Positive Hankel det.: repairs $\chi=0$ |
| $V_{H,T},L_{H,T}$ (unequal) | IV.B.2.2 | III.19.2, III.19.7 | |
| Modal inversion $w,\eta/s,\chi$ | IV.B.2.3; III.19.e3 ($H=T$) | III.13.2 | |
| $C_L=\operatorname{Cov}(R_A+\tfrac12I_A,I_B)$ (time domain) | III.19.2 (Connection) | I.2.3, II.5.2a, IV.B.2.1 | |
| Endpoint-weighted moments $n=1$; raw monomials | II.5.3; II.5.4 | III.6.1, IV.6.1, IV.B.1.1, IV.A.2.2 | |
| Horizon curvature, jump-free horizon differences | II.2.4 | III.14.5, III.19.7, IV.B.5, IV.B.8.1 | |
| Three-return linear cumulant | IV.B.9.2 | I.9.2, II.10.5 | |
| CIR triple cumulant $2ks^3e^{-\kappa(t_3-t_1)}$ | I.2.3 | III.19.9 | Use as statistic unverified |

### 4.6 Laguerre, spectral, Bessel

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| Laguerre basis; Jacobi recurrence | IV.3.1, IV.3.3 | V.12.3 | |
| Triple products $G^\ell$ | IV.3.4 | V.5.1, V.5.4, V.6, V.12.3 | Depends on $k$ only |
| Score expansion; $\theta$-preserving direction | IV.3.5 | II.9.3b, III.18.5, V.13.2 | |
| Eigenfunctions, Hille–Hardy | IV.4.1–IV.4.2 | V.9.6 | |
| $v^2$ coefficients | IV.4.3 | V.3.2 | |
| Tensor spectrum, rate ordering | IV.5.1–IV.5.2 | V.4.1, III.19.5 | |
| Generating function $(1+Qt_1-Pt_2-Zt_1t_2)^{-k}$ | IV.6.1 | I.7.4, II.5.3 | |
| $F^\ell_{ab}$, $\widehat M_{ab}=K^{\ell,\rm tot}_{ab}$ | IV.6.2–IV.6.3 | V.3.1, IV.B.9.1 | End index first; II.5.4 start first |
| First modal responses $\theta Q$, $-\theta P$ | IV.6.3 | II.5.3, III.6.1, IV.A.2.2, V.3.3 | |
| Zero-frequency identity $\int M_{ab}=\delta_{ab}e^{-\nu_a\delta}$ | IV.6.2, IV.5.1 | V.3.2, I.6.1 | |
| Oracle one-return features $m_a$ | IV.8.1–IV.8.2 | IV.B.6.1, V.3.1 (first filter step), V.12.3 | |
| Visibility $\lvert\Phi A_a\rvert^2/(1-\lvert\Phi\rvert^2)$; whitening | IV.8.3 | IV.B.6.2, III.16.2, III.19.6, IV.A.8.5, V.7.1a | |
| Mode suppression / nuisance lemma | IV.A.7.1 | IV.8.4, IV.B.10.2, III.17.5 | |

### 4.7 Estimating equations and identification

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| Prony/Hankel/pencil | III.12.1–III.12.3 | IV.7.4, IV.B.6.3 | |
| Three-duration Möbius inversion | III.14.1–III.14.3 | IV.B.5 (start-only, $K>0$) | |
| HF root, $\Pi_j^-$ | III.14.4 | IV.10.1, V.8.1 | |
| Horizon contrasts $\mathcal K_n$ | III.14.5 | II.2.4, IV.A.8.1 | |
| $k$ recovery (any $z,w$) | I.8.4 | II.8.3a, II.8.4, III.9.2a, III.13.1, III.19.7, IV.7.3, IV.B.4.2, IV.B.4.4, IV.B.5.2 | |
| $\eta=s/2$ routes (no $p_1$ division) | III.19.e1–e3, IV.B.2.3 | IV.B.4.2, IV.B.4.4 ($r\le2$), IV.B.5, III.13.3 | |
| Jump cumulants; $3E_2E_6=5E_4^2$ | II.11.1, II.11.4 | III.15.1, IV.B.8.3 | |
| Jump residual transform, $B_J$ | III.15.2; III.19.e9 | I.3.1, IV.B.8.1, V.13.5 ($L_J=-\delta B_J$) | |
| Gaussian closure / boundary $\gamma\to0$ | I.3.2, II.11.3 | III.15.3, IV.B.8.3, IV.A.9, V.13.5, V.16.2 | |
| Frequency contrasts | III.15.4 (robust, 3 freq.) | IV.B.8.2 ($\varrho=1+r_{\rm III}$) | |
| Jump sensitivities | II.11.2–II.11.3 | V.13.5, III.19.8, IV.A.11 | Home II vs V: §8 |
| Conditional/global jump profiles | III.15.5 | IV.A.7.1, IV.A.8.3a | |
| Parameter-to-signature table | III.18.5 | IV.A.8.1, IV.B.12.4 | |

### 4.8 Information, GMM, design

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| Empirical CF equations, frequency choice | III.16.1–III.16.2 | IV.8.3 | |
| Model CF covariance, LRV, lag sums | IV.A.2–IV.A.4 | III.16.4, IV.8.5, V.14.1 | iid case = lag 0 of IV.A.3.1 |
| Real-stacked covariance | IV.A.3.1 | III.16.4, V.14.1 (conditional) | Transpose of IV.7.4 |
| HAC bandwidth $\approx760$ bars | IV.A.4.4 | III.16.4, IV.A.9, IV.B.11.2 | |
| Delta method $\Omega_g=B\Omega B^\top$ | IV.A.5 | III.16.4, IV.B.11.1 | |
| Cumulant influence functions | IV.B.11.2–IV.B.11.3 | IV.A.5 | |
| Variable projection (envelope) | III.16.5 | IV.B.11.4 | |
| Local identification, sandwich | III.17.1 | IV.B.10.1 | |
| Information $D^\top\Omega^{-1}D$ | IV.A.6.1 | III.19.e10, III.17.1, IV.B.10.1, V.14.2 (conditional) | |
| Optimal scalar $c^*\propto\Omega^{-1}Dv$; compression | IV.A.6.2; IV.A.6.3 | IV.8.3, III.19.4, IV.B.11.1 | |
| Profiled information $I_{\psi\mid\nu}$ | IV.A.7.1 | III.17.5, III.19.9, IV.8.4, IV.B.10.2, III.12.5 | |
| Incremental information $\Delta I$ | IV.A.8.2 | III.19.e11, III.16.4–III.16.5, III.17.1, IV.B.11.1 | |
| Profiled step; target selection | IV.A.8.3a | III.17.5 ($\widehat a$), IV.B.10.2 | |
| D-criterion invariance | III.17.4 | IV.A.8.3 | |
| Conditional estimating function ≤ Fisher | III.17.2–III.17.3 | V.14.2 | |
| Filter-free protocol | IV.A.10 | IV.B.12.3, III.19.9, V.16.1 | |
| Benchmark setup | IV.A.11 | IV.B.12.2, IV.8 example | |
| Hard-cancellation historical remark | → VI | III.12.5, III.17.5, IV.A.9 | |

### 4.9 Filtering, likelihood, numerics

| Topic | Canonical | Also stated in | Note |
|---|---|---|---|
| Exact filter, likelihood product | V.1.2 | II.10.5, I.9.1 | |
| Posterior Laplace recursion; filtered mean | V.2.1 | I.4.4, I.5.1, II.3.4 | |
| Predictive CF, transfer matrices | V.3.3 | IV.A.2.2, I.9.2, IV.B.9.1–IV.B.9.3 | |
| Separable two-factor grid | V.8.2 | I.4.4, V.4.1 | |
| Grid resolution bound | V.9.1 | II.5.1, III.3.1 | |
| Real adjoint / Fréchet pullback | II.10.1a | V.12.2, V.13.3 | |
| Prior-score coefficients; cell-mass derivatives | IV.3.5; II.5.5 | V.13.2; V.13.4 | |
| Centered multi-resolution profiles | V.15.2 | III.18.2 | |
| $D_{\rm num}$ | III.17.4 | V.15.3, IV.A.11 | |
| Kernel acceptance checks | IV.9.3, IV.12 | V.10.2 | |

---

## 5. Design rules index

Hand-chosen choices in earlier drafts and the model-derived rule now attached. Gap values in bars at $\kappa=(3,35)$, $\delta=1/252$.

| Design choice | Model-derived rule | Where |
|---|---|---|
| Gap grid $\{7,19,42,84\}$ (IV.A.11, IV.B.12.2, III.19.4 example) | $=1/\kappa_2,\ d_g^*,\ 1/(2\kappa_1),\ 1/\kappa_1$ at the **generating** $\kappa$: an oracle choice; gap 2 has no landmark | III.19.4, IV.A.11, V.7.1a, I.8.4, II.8.6 |
| Per-mode gap | Sensitivity $\nu g e^{-\nu g}$ peaks at $g=1/\nu_a$; order-$n$ mode at $g\approx1/(n\kappa_j\delta)$; persistence-only peak $\approx1/\kappa-\delta$; pool $\{0\}\cup\{1/\nu_a\}\cup\{d_g^*\}$ | II.9.3b, II.8.6, III.19.4, IV.8.5, IV.A.8.5, V.7.1a |
| D-optimal 4-point gap design | White-noise two-exponential: support 0, 6.5, 28.7, 116.7 bars; KW-verified; 12-lag grid D-efficiency 0.81; weights change sign 3 times | III.19.4 (calculation), III.11.3, IV.8.5, IV.A.8.5, IV.B.12.2, V.7.1a |
| Lag windows | Dyadic windows are scale-equivariant; weights $c^*\propto\Omega^{-1}Dv$ (IV.A.6.2), compression IV.A.6.3 | III.11.3, IV.A.8.5, IV.A.6.2 |
| Fast-mode suppression gap | $g\ge\log(\lvert A_2/A_1\rvert/\epsilon)/(\kappa_2-\kappa_1)$ (two-mode case of IV.7.1) | III.19.4, IV.7.1, V.7.2 |
| Frequency grids / cos–sin dictionaries | Laguerre loadings; visibility $\lvert\Phi A_a\rvert^2/(1-\lvert\Phi\rvert^2)$; one pair near standardized $u\approx1$ reaches 93–98% of oracle; model features need no dictionary | IV.8.3, IV.8.5, IV.A.8.5, III.16.2, III.19.6, IV.B.6.2, IV.B.12.2, V.7.1a, V.14.1 |
| Jump frequencies | $\sqrt2/\sigma_J$: $\sigma_J$-sensitivity peak (II.11.2) and minimizer of IV.B.8.2 ratio sensitivity; $\approx1.23/\sigma_J$: peak of III.15.4 contrast; $u_{1/2}=1.1774/\sigma_J$: half attenuation; monotone in $(\log J_2,\gamma)$; meaningful choice maximizes $I_{\psi\mid\nu}$ | II.11.2, III.15.4, III.19.8, IV.B.8.2, IV.A.8.1, IV.8.5, I.3.1, V.7.1a |
| Horizons (IV.B.5's $H,2H,3H$) | N-horizon Prony via I.5.4; $\kappa T^*\approx1.256$ (heuristic); $\kappa h\approx1.8$ (unverified); profiled selection | IV.B.5, III.14.2, III.19.7, V.7.1a |
| HAC bandwidth | $G\ge\log\{1/[\epsilon(1-e^{-\kappa_1\delta})]\}/(\kappa_1\delta)\approx760$ bars | IV.A.4.4, IV.B.11.2, III.16.4 |
| Filter truncation $N$ | Degree tail $\sum_{a>N}\frac{(k)_a}{a!}\lvert e^{-\kappa g}PQ\rvert^a$; slowest omitted rate $(2N+1)\kappa_1$; $N\ge$ harmonic order used | V.7.2, V.7.1a, V.4.1, V.9.6 |
| Fourier spacing/cutoff, grid nodes | Model-derived spacing/cutoff; shape-only node count | V.10.1, V.9.2, V.9.1 |
| Compression weights $\omega$ | $W=\Sigma^{-1}DI^{-1}D^\top\Sigma^{-1}$ (optimality unverified) | V.7.1a |

---

## 6. Master notation table

Volumes keep local symbols; this table lists clashes and the local renames made in the review.

### 6.1 Local renames

| Volume | Old → new | Reason |
|---|---|---|
| I.8.4 | $b_j\to\Pi_j=P_jQ_j$ | Riccati $b$, amplitudes $b_j$; matches III.14.4 $\Pi_j^-$ |
| II.1.2 | cumulants $\ell_n\to\varkappa_n$ | Laguerre $\ell_n$ |
| II.8.4 | $l\to\ell$ (bar count) | matches III |
| III.5.6 | $\mathsf A,\mathsf B\to\mathsf{Mag},\mathsf{Ph}$ | generator $\mathsf A(z)$ |
| III.10.4 | $\mathsf A_j\to\mathbf A_j$ | generator |
| III.13.2/13.4 | $U,V\to\varrho_p,\varrho_q$; $V_j\to\varrho_{q,j}$ | variance $V$ |
| III.14.4 | $B_j^-\to\Pi_j^-$; $\mathcal B_j^\infty\to\beta_j^\infty$ | Möbius $B$, $\mathcal B_\tau$ |
| III.14.5/16.5 | $\mathcal H_n\to\mathcal K_n$ | duration $\mathcal H_t$ |
| III.19 (03a) | equation tags → (III.19.eN); contrast $c\to a$; asymmetry $\mathcal A_g\to\mathscr A_g$ | section/equation collision; amplitude $c_j$ |
| IV.6.2, IV.A.2.1 | summation/partition index $j\to l$ | factor index $j$ |
| IV.9.4 | convolution variable $w\to\upsilon$ | $w=ks^2$ |
| IV.10.3 | weight $h\to a_I$ | matches I.10.2 |
| IV.A.4.1 | second feature $h\to f'$ | feature vector $h_t$ |
| IV.B.1.3, IV.B.12.2 | $b\to s_R$ | Riccati $b$; matches IV.A.11 |
| IV.B.8.2 | $r\to\varrho$ | III.15.4's $r=\varrho-1$ |
| IV.B.10.3 | $Z_t\to\mathcal Z_t$ | V.1.2 normalizer |
| V.2 | $H_t\to\mathcal H_t(q)$ | durations |
| V.3.3 | $F_{H,g}\to\Phi^{\rm pred}_{H,g}$ | IV.B response $F$ |
| V.6.3 | $\mathcal G(B)\to\mathcal C(B)$ | IV.3.2 $\mathcal G$ |
| V.9.4, V.13.4 | mass matrix $M_{ij}\to K^{\rm sym}_{ij}$ | cumulants $M_{ab}$ |
| V.11–V.13 | discarded mass $e,e_t\to\varepsilon,\varepsilon_t$ | $e_t=e^{-\kappa t}$ |
| V.15.2 | $L_h\to\Delta\ell_h$ | atlas $L_h$ |
| V.13.5 | $\phi_J\to\Phi_J$; $h\to h_J$ | |
| V.13.6 | log-prefactor $P\to\Lambda$; Bessel argument $a\to\varrho$; arrays $\Xi_1,\Xi_2$ | directional $P$, multi-index $a$ |

### 6.2 Clashing symbols

| Symbol | Meanings by volume |
|---|---|
| $g$, $g_0$, $\ell$ (gap) | I, II, IV: $g_0$ years; III: $g$ years, $\ell$ bar count; III.19: $g$ years, examples in $\ell$ bars; IV.A: $g$ integer bars; IV.B, V: $g$ years. Also I.5.2 Möbius scalar $g_\tau(z)$ |
| $H,T,T_0,L$ (durations) | I, II, III: $H$ earlier, $T_0$ later (years); III.19, IV.B: $T$ later/anchor, $L$ third (IV.B.9); V.3.3/V.7: $H$ = later bar (= III's $T_0$); IV.A: integer bars. $T$ is also I.7.2's terminal function and V's sample length |
| $t$, $r_t$ | I: years, $r_n$ 1-based; IV.A: 0-based bar index ($r_t^{\rm IV.A}=r_{t+1}^{\rm I}$); V: $r_t$ return of bar $t$ |
| $x_j$ | I.8.4, II.8: $e^{-\kappa_jg_0}$ per gap; III: $e^{-\kappa_j\delta}$ per bar ($x_{j,g}$ per gap); IV.B: $x_j(g)$; I: variance endpoint |
| $w$ / $v$ | $w=ks^2$ everywhere; second transform argument is $w$ in I.8, II.8, III, IV.7.3, III.19 but $v$ in IV.B; V: $w_t$ grid masses; III.12.5: weights |
| $\ell$, $\ell_n$, $\ell(\Theta)$ | IV, V: Laguerre $\ell_n$; III, III.19, II.8.4: gap count $\ell$; III.18.2, V: log-likelihood |
| $b$, $b_j$ | Riccati $b(z)=\eta z-\kappa$; II.8.4/III/III.19: amplitude $b_j$; IV.B.1.1: loading $b_j=\sqrt k q_1$; IV.7.1: projections $b_a$ |
| $a_j,b_j,c_j$ | II.8.4/III.7.2/III.19.2: covariance amplitudes; IV.B.1.1: $\sqrt k$-normalized loadings ($a^{\rm II}=a^{\rm IV}b^{\rm IV}$); III.16.5: $a=(\theta_1,\theta_2,\lambda)$ |
| $M_{ab}$ | II.8.4, III.8, III.19.2, IV.B.2: mixed cumulants; V.3.1: Laguerre observation matrix $M_{ab}(r)$, $M_f$ (end index first) |
| $A,B,L,F$ | Möbius entries (I–V); IV.6.3/IV.A: loadings $A_a,B_a$, $A_{nm},B_{nm}$; IV.A.5: $B=\partial_hF$; IV.B: responses $F,G,B_{H,T,g}$, duration $L$; V.6–V.7: Gram $B$; V: $A_j(u)$ grid transition |
| $G$ | I.7.1 $F-sB$; IV.B response $G_{H,T,g}$; V.5–V.7 triple-product $G_a$ |
| $\mathcal G$, $\mathcal F$, $\mathcal C$ | III.9.2a/9.3a: one-sided CF covariances (letters swapped vs IV.B's $F,G$); IV.3.2: Laguerre generating function $\mathcal G(t,v)$; $\mathcal C$: III.9.2a/IV.B.4.1 finite-frequency curvature **and** V.6.3 moment map $\mathcal C(B)$ |
| $P$ | Directional $P$; IV: semigroup $P_\tau$ (internal) |
| $\mathcal A$ | II.4.2/I.5.2: $\mathcal A_\tau$ duration function; V.1.1: operator $\mathcal A_r$; III.19.6: $\mathscr A_g$ asymmetry; III.19: curve amplitudes $A_j$ |
| $H$ (non-duration) | II.3.4/II.10.4: $Lq+F$; II.7.1: $L-sA$; I.5.3: local ratio; I: $H_\pi$ |
| $U,V$ | I.5.1: linearized vector; II: $sL/G$, $U_Z$, $U_j=x_jP_jQ_j$; III.14.1, IV.B.5: coth coefficients; IV.A.3: complex covariances; IV.A.7, IV.B.10.2: whitened Jacobians; IV.8.4: nuisance block; V: complete-data score $U_\xi$ |
| $D$, $d$ | I/II: Riccati exponent $D$, discriminant $d$; IV.A: Jacobian $D=\partial\mu$; III.17/III.19: residual derivative ($=-D$); V.12–V.13: backward ratio $D_t$, $d_t$; III.13.1: amplitude $d_j$; III.11–12: lag step; IV.8: loadings $d_a$ |
| $r$ | I: returns, roots $r_\pm$; IV: $e^{-\kappa\tau}$ (= I's $e_\tau$, II's $e$), return in IV.8.1; IV.A.4.2: $r_j=-P_*Q_*$; III.14.2 ratio; III.15.4: $e^{-\varsigma}$; IV.B: ratio, covariance, order; V: return |
| $\varrho$ | III.13: $\varrho_p,\varrho_q$ coefficient ratios; IV.B.8.2: jump ratio $1+q$; V.13.6: Bessel argument (three new uses) |
| $h$ | I.8.2: lag; III.0: start-to-start lag; III.19: duration count; II: $2\alpha D+b$; IV: generating variable; IV.A: feature $h_t$, shift; V: density $h_t$, spacing $h_i$, $h_J$ |
| $\beta$ | II, IV, V: $\kappa\theta$; atlas: $\chi+1$ |
| $\nu$ | IV, V: rates $\nu_a$, $\nu_{nm}$; IV.A.7–8: nuisance; I: jump law $\nu_J$; IV.9.4: shape increment |
| $B_J,L_J,g_J$ | III.19.e9/IV.B.8.1: $B_J$ (rate, + sign); II.11/V.13.5: $L_J=-\delta B_J$; III.15.4: $B_J=-g_J/\delta$ |
| $\mathcal J$ vs $\Phi_D$ | V: $e^{mz\delta}\Phi_J$ (drift with jumps); IV.B.8.1: $\Phi_D$ (drift with diffusion) |
| $s_t$, $S_t$ | III.3.1: CIR scale $s(1-e_t)$; V.14–15: score $s_t$; III.17.3: score $S_t$; V.11: support $S_t$ |
| $Z_t$, $\mathcal Z_t$ | V.1.2: predictive normalizer; IV.B.10.3: instrument block $\mathcal Z_t$ |
| $C$, $K$ | affine $C$; III: $C_{nm}$, Hankel; IV.7.4: $C(g_0)$ (IV.A.3.1/IV.B.6.3 transposed); III.14.1 $K_H=-kp_1(H)$ vs IV.B.5 $K_j=\theta_j\mathcal A_j(T)/2$; I.10.3 kernel $K_z$ |
| $c$ vs $a$ (contrast) | IV.A: weight $c$, contrast $a$; III.19.9 now $a$ |
| $\gamma$ | $1/\lambda$ (I.3.2); IV.2.1: incomplete gamma; chart: $\log\gamma$ (IV.A.11, IV.B.12.2) vs linear $\gamma$ (V.16.1) |

### 6.3 Units

I, II, IV, V, III (formulas), III.19 (formulas) and IV.B (formulas) use **years** for gaps and durations; IV.A uses integer **bars** throughout ($e^{-\nu g\delta}$); III.19 and IV.B.12 examples quote **bars** ($\ell=g/\delta$). Convert with $g_{\rm yr}=g_{\rm bars}\delta$, $\delta=1/252$. (All volumes' §0 unit notes now agree with this.)

### 6.4 Atlas ↔ volume notation

The volumes' notation is canonical for Volumes III–V.

| Object | Volumes | Atlas | Note |
|---|---|---|---|
| Duration | $\tau$ (bar $\delta$) | $T$ | Atlas $T$ is also sample length |
| Variance diffusion half-coefficient | $\alpha=\sigma^2/2$ | $q_0$ | |
| Riccati linear / constant coefficient | $b(z)=\eta z-\kappa$, $c(z)$ | $b_0$, $c_0(z)$ | Atlas $b,c$ are matrix entries |
| Generator matrix | $\mathsf A(z)$ | $H(u)$ | |
| Matrix exponential entries | $\begin{pmatrix}A&B\\L&F\end{pmatrix}$ | $\begin{pmatrix}a&b\\c&g\end{pmatrix}$ | |
| Terminal / initial variance argument | $q$ / $p$ | $\psi$ / $\xi$ | |
| Terminal-state function | $T$ | $T_*$ | |
| Shape ratio | $\chi=2\eta/s-1$ | $\beta=4\kappa\rho/\sigma=\chi+1$ | Volumes use $\beta=\kappa\theta$ |
| Duration functions | $\mathcal A_\tau,\ \mathcal B_\tau,\ \mathcal H_\tau=(\tau-\mathcal A_\tau)/\kappa$ | $a_T,\ L_T=\mathcal B/\mathcal A$ | |
| Gap decay | II: $x_j=e^{-\kappa_jg_0}$; III: $x_{j,g}=e^{-\kappa_jg}$, $x_j=e^{-\kappa_j\delta}$, gap count $\ell$ | $x_j^l$, $x_j=e^{-\kappa_j\delta}$ | Lag $h$, gap $\ell=l=h-1$ |
| Pair log transform | $\mathscr L=\log\mathcal R$ | $L_h=\log R_h$ | V's profile is now $\Delta\ell_h$ |
| Pair mode product | $\Pi_j=P_jQ_j$ (I.8.4) | — | formerly $b_j$ |
| Stationary variance of variance | $w=ks^2$ | $w_v$ | |
| Jump moment coordinates | $J_2=\lambda\sigma_J^2$, $J_4=3\lambda\sigma_J^4$ | $V_J$, $M_J=J_4/3$ | |
| Kernel scale and coordinates | IV.9.4: $\mathfrak h=-L$, $\alpha_K=F/\mathfrak h$, $\beta_K=A/\mathfrak h$, $\tau_K=\Delta_M/\mathfrak h^2$, $\mathfrak F_k$ | $\mathfrak h=-c$, $\alpha_K=g/\mathfrak h$, $\beta_K=a/\mathfrak h$, $F_k$ | Same objects |
| Laguerre generating variables | $\ell_n$ signed orthonormal; $\mathcal G(t,v)=(1+t)^{-k}e^{(v/s)t/(1+t)}$ | Same $\ell_n$; $\xi=-t/[s(1-t)]$ | Opposite sign of $t$ |
| Fourier-weighted endpoint coefficients | $F^\ell_{ab}$, end index first (IV.6.2) | $B_{nm}$, start index first (SPEC-05) | Transpose; IV.A.2.2 $B_{nm}$ is a block loading |
| Kernel decay/scale symbol | $r=e^{-\kappa\tau}$ in IV | $e$ | |

---

## 7. Atlas → volume crosswalk

✅ = present in the named location; "partly" = the named V sections cover part of the item; → VI = not yet written.

| Atlas IDs | Home |
|---|---|
| MOD-01, MOD-02 | ✅ I.1.1, I.1.4–I.1.5 |
| CIR-01, CIR-02, CIR-03 | ✅ I.2.1–I.2.2a, I.2.3, I.6.2; statistics III.2–III.3 |
| CIR-04, HOR-02 | ✅ II.5.2, II.5.2a; III.4 |
| AFF-01 … AFF-05 | ✅ I.4.1–I.4.3, I.5.3–I.5.3a, I.5.1, I.5.2, I.5.4 + I.6.1 |
| AFF-06 | ✅ II.10.1, II.10.3, II.10.5 |
| CF-01, CF-02 | ✅ I.7.1–I.7.2, I.7.3 |
| CF-03 | ✅ II.1.1; empirical III.16.1 |
| DEP-01, DEP-03 | ✅ I.7.4, I.8.1–I.8.2; I.9.1–I.9.2; III.7.1 |
| DEP-02 | ✅ III.10.2 |
| DEP-04 | ✅ II.7.5, II.8.6 |
| SHP-01, SHP-04 | ✅ I.7.4, I.8.3; III.9, III.19.6; IV.B.7 |
| SHP-02, SHP-03, SHP-05 | ✅ II.7.2–II.7.3, II.7.1 + II.7.6, II.5.3; III.6.1 |
| COV-01, COV-08 | ✅ II.8.3, II.8.3a; III.8, III.11.2 |
| COV-02, COV-03 | ✅ II.8.2; III.9.2, III.7.2 |
| COV-04 | ✅ III.9.3a; IV.B.3 |
| COV-05, COV-07 | ✅ II.8.3a; III.9.2a; IV.B.4.1 |
| COV-06 | ✅ III.8.1–III.8.2 |
| COV-09 | ✅ III.13.4 |
| LAG-01 | ✅ III.11.1, III.12.1 |
| LAG-02 | ✅ III.19.4 ($d_g^*$, III.19.e6), III.12.4 |
| LAG-03 | ✅ III.11.3 (+ model-derived rule IV.A.8.5) |
| LAG-04 | ✅ III.12.2 |
| LAG-05, LAG-06, LAG-07 | ✅ III.12.4, III.12.5 |
| LAG-08 | ✅ III.11.2 |
| GAM-01, GAM-02 | ✅ I.8.4; III.10.3, III.13.1; IV.B.4 |
| GAM-03 | ✅ III.10.4 |
| GAM-04 | ✅ III.14.4 |
| SPEC-01 | ✅ IV.3.1, IV.4–IV.5 |
| SPEC-02 | ✅ IV.3.5 (scores II.5.5, IV.1.3) |
| SPEC-03 | ✅ II.9.3b |
| SPEC-04 | ✅ III.16.4, IV.A.4 |
| SPEC-05 | ✅ IV.6.1–IV.6.3 (atlas $B_{nm}$ start-first; IV $F^\ell_{ab}$ end-first; $t$ sign flipped); filter use V.3.1 |
| JMP-01, JMP-07 | ✅ I.3.1–I.3.2, II.11.1, II.11.3–II.11.4; III.15.1, III.15.3 |
| JMP-02, JMP-08 | ✅ II.11.2, II.7.4; III.19.8, III.5.2 |
| JMP-03 | ✅ III.15.2, III.15.5; IV.B.8.1 |
| JMP-04, JMP-05 | ✅ III.15.4; IV.B.8.2 |
| JMP-06 | ✅ III.15.1 |
| JMP-09 | ✅ III.5.6 |
| JMP-10 | ✅ III.15.5 (experiment → VI) |
| HOR-01, HOR-04 | ✅ III.14.5 (identities II.2.4) |
| HOR-03 | ✅ II.2.4 |
| EST-01, EST-02 | ✅ III.16.2–III.16.4 |
| EST-03 … EST-07 | ✅ II.9.2; III.16.3, III.16.5 |
| EST-08 | ✅ III.17.1, III.18.4, III.19.9, IV.A.10, IV.B.12.3, V.16 |
| INF-01, INF-02 | ✅ III.16.4, IV.A.2–IV.A.3 |
| INF-03 | ✅ III.17.1–III.17.3, IV.A.6, IV.B.10.1; conditional V.14.2 |
| INF-04, INF-05 | ✅ III.19.9, III.17.5, IV.A.7–IV.A.8 (IV.A.8.3a; caveat IV.A.9) |
| INF-06 | ✅ III.17.5, IV.A.7, IV.B.10.2 |
| Atlas §15.2–15.3, §16.4 | ✅ III.18.5, III.17.5, III.18.1 |
| KER-01 | ✅ IV.9.1–IV.9.2, IV.10 (definition I.10.3) |
| KER-02, KER-03 | ✅ IV.9.4, IV.9.5 |
| KER-04 | ✅ IV.9.3, IV.11.1 |
| FIL-01 (observation kernel, Fourier inversion) | ✅ V.1.1, V.8.1–V.8.2, V.10.1 |
| FIL-02, FIL-03 (forward filter, likelihood, factorized grid) | ✅ V.1.2, V.8.2, V.9 |
| FIL-04 (Laguerre spectral filter) | ✅ V.3–V.6 |
| FIL-05 (smoothing, two-time posterior, EM) | partly, V.12 (smoothing/backward recursion); two-time posterior and EM not found |
| FIL-06 (particle benchmark, conditional likelihood, jump posterior) | partly: representation I.10.1, sampler caveat V.10.3; particle benchmark and jump posterior not found (→ VI) |
| FIL-07 | partly, I.10.1, V.10.3 |
| FIL-08 (forecasts from filtered states) | ✅ V.2.2, V.3.3, V.7 |
| ADJ-01, ADJ-02, ADJ-03 (likelihood adjoint, kernel contractions) | ✅ V.12.1–V.12.3, V.13.2–V.13.3, V.13.6 (contraction form IV.9.5) |
| ADJ-04 (affine pullback) | ✅ II.10.1a; V.13.3 |
| ADJ-05 (prior/quadrature derivatives) | ✅ II.5.5, IV.3.5; V.13.2, V.13.4 |
| ADJ-06 (physical gradient) | partly, V.13, V.16.1 |
| ADJ-07 (Hessian–vector products) | ✅ II.9.3a; V.15.3 |

---

## 8. Open items

Merged from the eight review summaries. One line each; "decision" = needs the user.

**Cross-volume (found while building this hub)**
- New symbol clashes created by renames: $\varrho$ (III.13 $\varrho_{p,q}$, IV.B.8.2, V.13.6) and $\mathcal C$ (III.9.2a/IV.B.4.1 curvature vs V.6.3 moment map).
- D-optimal 4-point gap study is restated in 8 places (I.8.4, II.8.6, III.11.3, III.19.4, IV.8.5, IV.A.8.5, IV.B.12.2, V.7.1a) with no single home; decision: keep III.19.4 + IV.A.8.5, reduce the rest to pointers.
- Verification scripts cited but absent from the repository: `verify_volume_iii.py`, `verify_volume_iv.py`, `verify_volume_iva.py`, `verify_volume_ivb.py`, `verify_volume_v.py`.
- Atlas file `double_heston_identity_atlas.md` was moved out of `Formulas/` (to the desktop Trash, 2026-11-27 07:17); the crosswalk in §7 reflects its last version.

**Decisions (global)**
- Fitting chart: III.16.3 $(\log k,\log s)$ vs IV.A.11 / IV.B.12.2 ($\log w$, $\log\gamma$) vs V.16.1 (proposed $\log w,\log k$, linear $\gamma$).
- Canonical home of jump derivatives: II.11.2–II.11.3 (current, lowest-volume rule) vs V.13.5.
- Statistical statements canonical in III.17.2–III.17.4 rather than V (departs from "scores → V").
- Unify second transform argument ($w$ vs IV.B's $v$) and gap symbol ($g$ vs $g_0$ vs $\ell$).
- Single workflow: make IV.A.10 / IV.B.12.3 canonical and cut III.19.9 steps to pointers?
- Hand-chosen frequency grids differ (IV.8 example, IV.A.11, IV.B.12.2, III.19.6); replace with visibility maximizers ($u s_R\approx0.9$–1.2 plus a sine frequency near 0.44)?
- Shorten restated derivations to pointers (I.10.3 vs IV.9.3/IV.11.2; II.7.4 vs III.5.2; III.19.6 e7/e8 vs I.8.3; IV.1.2; IV.8.5 bullet 5; IV.B.6.1–IV.B.6.2; IV.A.2.1–IV.A.2.2).
- Hard-cancellation historical remark (III.12.5, III.17.5, IV.A.9): consolidate into VI.

**I**
- Keep $b_j\to\Pi_j$ rename (callers citing "I.8.4's $b_j$" should switch); rename I.8 argument $w\to v$? rename I.4.3 $F_\tau$?
- Unverified: $\eta=0$ block reversal $P_*(f)=-Q_*(f^{\rm rev})$; I.5.3a principal-log risk in IV.A.11; N-horizon least-squares estimator.
- Not applied: $\nu_{nm}$ gap pool wording, $u_j^*=\sqrt{2/(s_j\mathcal A_j)}$, anchor $T\approx1/\kappa_j$, crossover gap in structural parameters.

**II**
- Not renamed: $H$ overloads (II.3.4, II.7.1, II.10.4), $U$ overloads, II.8.4 $a_j,b_j,c_j$, $M_{ab}$ vs V.3.1.
- Jump landmark (a)/(b) criteria taken from the review policy, not re-derived in II.11.2.
- Unverified: horizon contrasts as nuisance features (II.2.4); likelihood product = II.10.5 product rule; piecewise $Q_*$ propagation.

**III**
- Renames ($\mathsf{Mag}/\mathsf{Ph}$, $\mathbf A_j$, $\mathcal K_n$, $\varrho_{p,q}$, $\Pi_j^-$, $\beta_j^\infty$) need adoption by any external quotes.
- III.9.2a $\mathcal G(z)$ and the $F/G$ letter swap vs IV.B not resolved (joint decision with IV, IV.B).
- Unverified: III.12.5 amplitude drift; III.14.2 duration heuristics; III.14.4 conjugation route and large-gap bound; III.9.3 over-identification value; III.16.5 linear-block profiling.
- III.8.3 modal 1-D integral: algebra confirmed, quadrature not run.

**III.19**
- Not renamed: $w\to v$, $a_j,b_j,c_j$, $T\to T_0$, $\ell$, $B_J\to\Lambda_J$.
- Not applied: $\sqrt{2k_j}$ standardized anchor; $\mathcal A_H=s_H/\alpha$ link; $\chi=0$ second-harmonic $C_V$-type fallback for $k$.
- Unverified: $\eta=0$ log-convexity of return autocovariances; upper-frequency tolerance; horizon landmarks; OPG efficiency bound; CIR triple cumulant as statistic; $(k+1)r_j/2$ mechanism.

**IV**
- Confirm cosmetic reorder IV.3.4 before IV.3.5.
- Worth deriving: positive-amplitude second-harmonic analogue of $C_V$; multi-block instruments via kernel chaining; spectral-cutoff certificate for IV.B.12.2.
- Unverified: IV.10.1 high-frequency interpretation; continuous-$u$ gain maximization (IV.8.5).

**IV.A**
- Gap 2 in the IV.A.11 pool has no landmark (suggest 4); needs a benchmark rerun.
- Jump-contrast centring: $u\approx\sqrt{\log2}/\sigma_J$ (III report) conflicts with the $\approx1.23/\sigma_J$ criterion; not applied.
- Not renamed: $r_j$, nuisance $\nu$, $U,V$, $A_{nm},B_{nm}$, $L_f$, $D$, $B$, $D_g$.
- Benchmark not rerun with model-derived gap/frequency pools; many labelled-unverified items (see IV.A.12).

**IV.B**
- Confirm replacement of the IV.B.7.1 hedge by the exact lowest-order term (verified numerically at $H\ne T$ to 40 digits).
- Stale sentence "Earlier volumes are unchanged" in IV.B.12.4.
- Not renamed: $F,G,B$, $M_{ab}$, third duration $L$, IV.B.5 $U,V,K$, $\Theta$ vs $\xi$; IV.B.6.3 orientation still transposed vs IV.7.4.
- Unverified: $\kappa h\approx1.8$ / $\lvert d\rvert h\sim1$–3; zero-leverage converse; OPG efficiency benchmark. $\kappa T^*=1.2564$ is heuristic.
- Not applied: exact linear-leg LRV (removes $\sin(\varepsilon X)/\varepsilon$ surrogate); Gauss–Hermite nodes for $m_a$.

**V**
- V.7.1a D-optimal numbers quoted, not re-run; V.17 smoke-test settings hand-set.
- Reciprocal pointers still to add elsewhere: III.10.3, III.12.3, III.16.4, III.19.5/19.7 → V.3.3; IV.B.9.1, IV.B.10.3 → V.3/V.14; IV.A.12, IV.B.12.4 → V.14.2.
- Not renamed: score $s_t$ vs support $S_t$, Gram $B$, $D_t$.
- Not applied: Hilbert–Schmidt bound for V.4.2; V.7.1 weights from $\Sigma_t^{-1}$; V.9.1 spacing "71% vs 42%" wording settled as 42% understatement.
- Unverified: V.4.1 rate-weighted set; V.7.1a leverage-pair frequency and weight optimality; V.9.3 complex cells; V.10.1 spacing rule; V.13.2 product-rule unification; V.15.3 direction-specific $D_{\rm num}$; V.16.2 design rerun.
