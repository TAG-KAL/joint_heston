# Volume C.6 — Common P/Q Measure Change and Canonical Parameterization

**Scope.** Extend the Physical Correlated Double Heston with Jumps of I.1.1, C.1.0 and C.5.1a to a common physical/risk-neutral model. Remove the restriction tying the constant continuous equity premium to jump compensation, preserve the two CIR marginals and derive finite-horizon measure equivalence and stock martingale conditions.

This Markdown edition organizes the conversation derivations in the notation of the original C volumes. Cross-references refer to the original supplied manuscripts and the companion C.7–C.11 files. Numerical results quoted in these volumes are the illustrative results reported in the conversation, not newly reproduced experiments or market calibrations. Interactive diagrams and controls are represented by equations or static text.

| Specification | Restricted | Extended |
|---|---:|---:|
| Structural parameters | 18 | 19 |
| Variance factors | 2 | 2 |
| Reference Hamiltonian | 4 × 4 | 4 × 4 |
| Independent constant continuous equity premium | No | Yes |
| Extra intermediate density potential | No | Yes |
| Extra density potential at P/Q endpoints | No | No |

The restricted model is an analytical benchmark; the extended model is the more flexible candidate. Neither makes the full correlated model globally affine.

## C.6.1 — Canonical physical dynamics

Let $u_j=\sqrt{V_j}$, $\mathbf u=(u_1,u_2)^\top$, $S_t=e^{X_t}$. Preserve the original physical dynamics (uncompensated compound-Poisson log jumps):

$$
\begin{aligned}
dX_t&=[m-\tfrac12(V_{1,t}+V_{2,t})]dt+u_{1,t}dW_{1,t}^P+u_{2,t}dW_{2,t}^P+dJ_t^P,\\
dV_{j,t}&=(\beta_j-\kappa_j^P V_{j,t})dt+\sigma_j u_{j,t}dB_{j,t}^P.
\end{aligned}\tag{C.6.1a}
$$

Natural coordinates:

$$\alpha_j=\sigma_j^2/2,\quad \beta_j=\kappa_j^P\theta_j^P,\quad k_j=\beta_j/\alpha_j,\quad s_j^P=\alpha_j/\kappa_j^P,\quad\eta_j=\rho_j\sigma_j.$$

The independent jump process has Lévy measure $\nu^P(dy)=\lambda_P\varphi(y;0,\sigma_J^2)dy$. In driver order $\mathbf B^P=(W_1^P,B_1^P,W_2^P,B_2^P)^\top$,

$$
\mathcal C=\begin{pmatrix}
1&\rho_1&a&c_{12}\\\rho_1&1&c_{21}&b\\a&c_{21}&1&\rho_2\\c_{12}&b&\rho_2&1
\end{pmatrix}\succ0.\tag{C.6.1b}
$$

Here $b$ is the variance-driver correlation, not the log perpetual basis. For $Y=(X,V_1,V_2)$, define

$$G(v)=\begin{pmatrix}u_1&0&u_2&0\\0&\sigma_1u_1&0&0\\0&0&0&\sigma_2u_2\end{pmatrix},\qquad \Sigma(v)=G(v)\mathcal C G(v)^\top.\tag{C.6.1c}$$

Thus

$$\begin{aligned}
\Sigma_{XX}&=v_1+v_2+2au_1u_2,\\
\Sigma_{XV_1}&=\eta_1v_1+c_{21}\sigma_1u_1u_2,\\
\Sigma_{XV_2}&=\eta_2v_2+c_{12}\sigma_2u_1u_2,\\
\Sigma_{V_1V_2}&=b\sigma_1\sigma_2u_1u_2,\qquad \Sigma_{V_jV_j}=\sigma_j^2v_j.
\end{aligned}$$

This covariance is reused throughout the model. See original I.1.1 and C.1.0 for the physical specification.

## C.6.2 — Required risk-neutral drift

Assume constant interest rate $r$ and continuous dividend yield $q$. Define $\chi_J^M=\int(e^y-1)\nu^M(dy)$. Itô's formula gives

$$\mu_S^P(v)=m+\chi_J^P+au_1u_2.\tag{C.6.2a}$$

Indeed, the continuous arithmetic drift is the physical log drift plus half of $\Sigma_{XX}$. The predictable jump contribution is $\chi_J^P$. Stock no-arbitrage requires

$$\mu_X^Q(v)=r-q-\chi_J^Q-\tfrac12(v_1+v_2)-au_1u_2.\tag{C.6.2b}$$

Define

$$\pi_0=m+\chi_J^Q-r+q.\tag{C.6.2c}$$

Then

$$\mu_X^P-\mu_X^Q=\pi_0+au_1u_2,\tag{C.6.2d}$$

and the equity risk premium decomposes as

$$\mu_S^P-(r-q)=\pi_0+(\chi_J^P-\chi_J^Q)+au_1u_2.\tag{C.6.2e}$$

A homogeneous linear square-root Brownian loading generates only variance-homogeneous drift shifts; it cannot produce a nonzero constant $\pi_0$ on the whole state space. The restricted model fixes $\pi_0=0$. The extended loading below removes that restriction while retaining the physical model.

## C.6.3 — General correlated Girsanov construction

For a predictable drift-shift loading $h(v)\in\mathbb R^4$, set

$$Z_t^B=\exp\left[-\int_0^t h(V_s)^\top\mathcal C^{-1}d\mathbf B_s^P-\frac12\int_0^t h(V_s)^\top\mathcal C^{-1}h(V_s)ds\right].\tag{C.6.3a}$$

If this stochastic exponential is a true martingale, the associated measure has

$$d\mathbf B_t^Q=d\mathbf B_t^P+h(V_t)dt,\qquad d[\mathbf B^Q]_t=\mathcal C\,dt.\tag{C.6.3b}$$

**Proof.** Write $\mathcal C=CC^\top$ and $d\mathbf B^P=C\,d\mathbf W^P$ for an independent standard Brownian vector. The standard Girsanov loading is $C^{-1}h$, with squared norm $h^\top\mathcal C^{-1}h$. Transform back to the original coordinates. Thus the instantaneous Brownian correlation is common to P and Q. In code use Cholesky solves, not explicit matrix inversion.

## C.6.4 — Canonical measure-change loading

Let $\Delta\kappa_j=\kappa_j^Q-\kappa_j^P$, $\lambda_j^V=\Delta\kappa_j/\sigma_j$. Define

$$L=\begin{pmatrix}0&a/2\\\lambda_1^V&0\\a/2&0\\0&\lambda_2^V\end{pmatrix}.\tag{C.6.4a}$$

$$E=\begin{pmatrix}1&0\\0&0\\0&1\\0&0\end{pmatrix},\qquad R(v)=v_1+v_2.\tag{C.6.4b}$$

The extended loading is

$$\boxed{h(v)=L\mathbf u+\frac{\pi_0}{R(v)}E\mathbf u.}\tag{C.6.4c}$$

**Exact drift matching.** For $R(v)>0$,

$$G(v)h(v)=\begin{pmatrix}\pi_0+au_1u_2\\\Delta\kappa_1v_1\\\Delta\kappa_2v_2\end{pmatrix}.\tag{C.6.4d}$$

This follows because $GL\mathbf u=(au_1u_2,\Delta\kappa_1v_1,\Delta\kappa_2v_2)^\top$ and $GE\mathbf u=(R,0,0)^\top$. The symmetric allocation $a/2$ and the allocation of the constant shift are modeling conventions, not uniquely determined by no-arbitrage.

Under Q the state dynamics are

$$\begin{aligned}
dX_t&=[r-q-\chi_J^Q-\tfrac12(V_1+V_2)-au_1u_2]dt+u_1dW_1^Q+u_2dW_2^Q+dJ_t^Q,\\
dV_j&=(\beta_j-\kappa_j^QV_j)dt+\sigma_ju_jdB_j^Q.
\end{aligned}\tag{C.6.4e}$$

The CIR immigration coefficients are invariant, so

$$\theta_j^Q=\beta_j/\kappa_j^Q,\qquad k_j^Q=k_j^P=k_j,\qquad s_j^Q=\alpha_j/\kappa_j^Q.\tag{C.6.4f}$$

This preserves boundary shapes and allows reuse of the Laguerre basis. The 18-parameter benchmark drops the inverse-total-variance term; its jump mean is then constrained by $\mu_J^Q=\log[1+(r-q-m)/\lambda_Q]-\sigma_J^2/2$, requiring the logarithm argument to be positive.

## C.6.5 — Pricing-density energy decomposition

Define constant symmetric matrices

$$N=L^\top\mathcal C^{-1}L,\quad M=\operatorname{sym}(L^\top\mathcal C^{-1}E),\quad H_E=E^\top\mathcal C^{-1}E,\tag{C.6.5a}$$

where $\operatorname{sym}(A)=(A+A^\top)/2$. Then $N\succeq0$ and $H_E\succ0$.

$$\begin{aligned}\mathcal A(v)&=h(v)^\top\mathcal C^{-1}h(v)\\&=\mathbf u^\top N\mathbf u+\frac{2\pi_0}{R}\mathbf u^\top M\mathbf u+\frac{\pi_0^2}{R^2}\mathbf u^\top H_E\mathbf u.\end{aligned}\tag{C.6.5b}$$

Define the rational residual

$$\mathcal R_\pi(v)=\frac{2\pi_0}{R}\mathbf u^\top M\mathbf u+\frac{\pi_0^2}{R^2}\mathbf u^\top H_E\mathbf u.\tag{C.6.5c}$$

Because $\|\mathbf u\|^2=R$,

$$|\mathcal R_\pi(v)|\le2|\pi_0|\|M\|_2+\frac{\pi_0^2\|H_E\|_2}{R},\tag{C.6.5d}$$

$$\mathcal R_\pi(v)\ge-2|\pi_0|\|M\|_2+\frac{\pi_0^2\lambda_{\min}(H_E)}{R}.\tag{C.6.5e}$$

The cross term is bounded; only the inverse-total-variance term is singular. The residual vanishes when $\pi_0=0$. C.7 shows that its multiplier in the joint generator is $\omega(\omega-1)/2$, so it also vanishes at the P/Q endpoints.

## C.6.6 — Jump measure change

Assume

$$\nu^P(dy)=\lambda_P\varphi(y;0,\sigma_J^2)dy,\qquad\nu^Q(dy)=\lambda_Q\varphi(y;\mu_J^Q,\sigma_J^2)dy.$$

For positive intensities and variance, the jump tilt is

$$h_J(y)=\frac{d\nu^Q}{d\nu^P}(y)=\frac{\lambda_Q}{\lambda_P}\exp\left[\frac{\mu_J^Qy}{\sigma_J^2}-\frac{(\mu_J^Q)^2}{2\sigma_J^2}\right].\tag{C.6.6a}$$

$$Z_t^J=e^{-(\lambda_Q-\lambda_P)t}\prod_{T_n\le t}h_J(Y_n).\tag{C.6.6b}$$

**Normalization.** Conditional on the jump count $n$, the expectation of the product is $(\lambda_Q/\lambda_P)^n$. The Poisson generating function then yields

$$\mathbb E^P[Z_t^J]=e^{-(\lambda_Q-\lambda_P)t}e^{\lambda_Pt(\lambda_Q/\lambda_P-1)}=1.\tag{C.6.6c}$$

Independent increments give the conditional martingale identity. The jump law remains independent of the Brownian-driven variance system under the selected product measure change.

$$\chi_J^P=\lambda_P(e^{\sigma_J^2/2}-1),\qquad\chi_J^Q=\lambda_Q(e^{\mu_J^Q+\sigma_J^2/2}-1).\tag{C.6.6d}$$

$$\pi_0=m+\lambda_Q(e^{\mu_J^Q+\sigma_J^2/2}-1)-r+q.\tag{C.6.6e}$$

The extended model calibrates $\mu_J^Q$ independently. Common Gaussian jump-mark variance is a chosen restriction, not a no-arbitrage requirement.

## C.6.7 — Joint zero-variance boundary

Let $x_j=V_j/\sigma_j^2$ and $\mathscr R=x_1+x_2$. For either measure $M$,

$$dx_j=(k_j/2-\kappa_j^Mx_j)dt+\sqrt{x_j}\,dB_j^M.\tag{C.6.7a}$$

Write $K_\Sigma=k_1+k_2$ and $c_+=1+\max(b,0)$. A sufficient condition for joint-origin inaccessibility from positive total variance is

$$K_\Sigma\ge c_+.\tag{C.6.7b}$$

**Proof.** The radial quadratic variation is $[x_1+x_2]'=x_1+x_2+2b\sqrt{x_1x_2}\le c_+\mathscr R$. The drift of $\log\mathscr R$ before hitting zero is bounded below by

$$\frac{K_\Sigma-c_+}{2\mathscr R}-\max_j\kappa_j^M.\tag{C.6.7c}$$

Stop between $\varepsilon$ and an upper level $K$. Apply the generator to $\log(K/\mathscr R)\ge0$. The probability of reaching $\varepsilon$ before $K$ and time $T$ is at most

$$\frac{\log(K/\mathscr R_0)+T\max_j\kappa_j^M}{\log(K/\varepsilon)}.$$

This tends to zero as $\varepsilon\downarrow0$. Nonexplosion removes the upper cutoff.

An alternative sufficient condition is $k_1\ge1$ or $k_2\ge1$ by individual CIR boundary inaccessibility. These are not a necessary-and-sufficient classification. When $\pi_0=0$ the inverse loading disappears and this extra boundary restriction is unnecessary. C.11 distinguishes pathwise inaccessibility from inverse-moment integrability.

## C.6.8 — Finite-horizon equivalent-measure theorem

Assume $\mathcal C\succ0$, positive CIR immigration/vol-of-vol/mean-reversion parameters, positive jump intensities and variance, and (if $\pi_0\ne0$) positive total variance on every finite horizon under both CIR laws. Then

$$Z_t=Z_t^BZ_t^J\tag{C.6.8a}$$

is a strictly positive true P-martingale, and

$$\left.\frac{dQ}{dP}\right|_{\mathcal F_T}=Z_T,\qquad Q\sim P\text{ on }\mathcal F_T.\tag{C.6.8b}$$

**Proof.** Stop at $\tau_n=\inf\{t:R(V_t)\notin(1/n,n)\}$ (only the upper boundary is needed in the restricted model). On the stopped region the Brownian density energy is bounded, so the stopped exponential is a true martingale by Novikov. Define $dQ_n/dP=Z_{T\wedge\tau_n}^B$. Up to stopping, the variance laws are exactly the intended correlated Q CIR pair. By uniqueness in law for the stopped pair and its nonexplosion and joint-boundary inaccessibility, $Q_n(\tau_n\le T)\to0$. Then

$$1=\mathbb E^P[Z_T^B\mathbf1_{\{\tau_n>T\}}]+Q_n(\tau_n\le T).$$

Pass to the limit to obtain unit expectation of the unstopped nonnegative local martingale. The independent jump density is strictly positive and has unit conditional expectation by C.6.6. Their product is a true martingale. Finite-horizon equivalence follows. This proof uses the Brownian/jump independence and the original correlated CIR construction; it does not establish uniqueness of the selected measure or equivalence at infinite time.

## C.6.9 — Risk-neutral stock martingale theorem

The carry-adjusted stock factors as

$$e^{-(r-q)t}S_t/S_0=Z_t^{S,B}Z_t^{S,J},$$

$$Z_t^{S,B}=\exp\left[\int_0^t (u_1dW_1^Q+u_2dW_2^Q)-\tfrac12\int_0^t\Sigma_{XX}(V_s)ds\right],$$

$$Z_t^{S,J}=e^{-\chi_J^Qt}\prod_{T_n\le t}e^{Y_n}.$$

The jump component has unit expectation by Gaussian exponential moments. Under the stopped stock-weighted Brownian measure, the variance drift acquires

$$\Delta\mu_{V_1}^S=\eta_1v_1+c_{21}\sigma_1\sqrt{v_1v_2},\quad\Delta\mu_{V_2}^S=\eta_2v_2+c_{12}\sigma_2\sqrt{v_1v_2}.\tag{C.6.9a}$$

Both are of at most linear growth since $\sqrt{v_1v_2}\le(v_1+v_2)/2$. A stopped first-moment Grönwall estimate gives a bound $C_T(1+v_1+v_2)$ uniformly in the upper stopping level. The exit probabilities therefore vanish; the localization argument of C.6.8 proves the stock Brownian exponential is a true martingale. Independence restores the jump factor. Thus

$$\mathbb E_t^Q[S_T]=S_te^{(r-q)(T-t)},\tag{C.6.9b}$$

and $e^{-rt}S_t+\int_0^t e^{-rs}qS_sds$ is a true martingale on finite horizons. The contract-specific gains conditions and infinite-horizon transversality remain separate (Volume D).

## C.6.10 — Canonical parameterization and connection

The extended structural vector is

$$\Theta=((\kappa_j^P,\theta_j^P,\sigma_j,\rho_j)_{j=1,2},a,b,c_{12},c_{21},\lambda_P,\lambda_Q,\sigma_J,\mu_J^Q,\kappa_1^Q,\kappa_2^Q,m).$$

There are 19 free structural parameters, or 18 under the restricted jump-mean constraint. Rates and dividends are carry inputs; contract-specific basis/funding and observation parameters are excluded. The latent market state remains $(X,V_1,V_2)$. The common-density allocation is not generally identified by state-price data (C.10.15). The next volume derives the four coefficient families and the additional rational potential without changing the P/Q endpoint computational architecture.
