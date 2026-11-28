# Volume C.10 — Analytical Derivatives, Cumulants, Greeks and Calibration Sensitivities

**Scope.** Differentiate the complete Joint P/Q Correlated Double Heston with Jumps: canonical coefficients, analytical references, moving Laguerre projections, completed responses, financial Greeks, filtering, adjoints and profiled information. This extends original Volume II, C.4 and C.3. The aim is to reuse the propagation engine rather than finite-difference the entire model for each parameter.

## C.10.1 — Canonical differential architecture

The 19 structural coordinates are

$$\Theta=((\kappa_j^P,\theta_j^P,\sigma_j,\rho_j)_{j=1,2},a,b,c_{12},c_{21},\lambda_P,\lambda_Q,\sigma_J,\mu_J^Q,\kappa_1^Q,\kappa_2^Q,m).$$

The map $(\Theta,\mathfrak z)\mapsto(b_1,b_2,c_1,c_2,A_\times,j)$ is differentiated along with the structural diffusion, immigration, cross-leverage and density operators. Write $f_x=\partial_x f$, $f_{xy}=\partial_{xy}f$. Structural partials hold physical initial state, duration, transform arguments and contract inputs fixed unless specified.

| Direction | Use |
|---|---|
| $\partial_{\Theta_i}$ | Calibration |
| $\partial_z$ | Return moments/cumulants |
| $\partial_{p_j}$ | Terminal variance moments |
| $\partial_\omega$ | Density moments and information |
| $\partial_{\gamma_j},\partial_\xi$ | Integrated variance/funding and jump-square moments |
| $\partial_{v_j}$ | State Greeks |
| $\partial_\tau$ | Maturity sensitivity |

The full gradient is $h_x=(h_0)_x+w_x$, including moving-basis reconstruction where appropriate.

## C.10.2 — Structural and natural-parameter derivatives

### C.10.2a — Natural CIR differentials

$$d\alpha_j=\sigma_jd\sigma_j,\qquad d\beta_j=\theta_j^Pd\kappa_j^P+\kappa_j^Pd\theta_j^P,$$

$$dk_j=k_j\left(\frac{d\kappa_j^P}{\kappa_j^P}+\frac{d\theta_j^P}{\theta_j^P}-2\frac{d\sigma_j}{\sigma_j}\right),\tag{C.10.2a}$$

$$ds_j^P=s_j^P(2d\sigma_j/\sigma_j-d\kappa_j^P/\kappa_j^P),\qquad d\eta_j=\sigma_jd\rho_j+\rho_jd\sigma_j.$$

### C.10.2b — Natural calibration coordinates

Use $(\kappa_j^P,k_j,s_j^P,\rho_j,\kappa_j^Q)$ per factor, reconstructing

$$\alpha_j=\kappa_j^Ps_j^P,\quad\sigma_j=\sqrt{2\kappa_j^Ps_j^P},\quad\beta_j=k_j\kappa_j^Ps_j^P,\quad\theta_j^P=k_js_j^P,\quad\theta_j^Q=\beta_j/\kappa_j^Q.$$

These make basis shape/scale explicit and allow Q mean reversion to vary without changing the common physical basis.

### C.10.2c — Variance premium derivatives

$$d\lambda_j^V=\frac{d\kappa_j^Q-d\kappa_j^P}{\sigma_j}-\frac{\lambda_j^V}{\sigma_j}d\sigma_j,\tag{C.10.2b}$$

$$d\theta_j^Q=\frac{d\beta_j}{\kappa_j^Q}-\frac{\theta_j^Q}{\kappa_j^Q}d\kappa_j^Q.$$

Do not treat $\lambda_j^V,\theta_j^Q,\kappa_j^Q$ as independent.

### C.10.2d — Constant equity premium

Let $E_J=e^{\mu_J^Q+\sigma_J^2/2}$. Then

$$d\pi_0=dm+(E_J-1)d\lambda_Q+\lambda_QE_J(d\mu_J^Q+\sigma_Jd\sigma_J)-dr+dq.\tag{C.10.2c}$$

Second derivatives follow using $dE_J=E_J(d\mu_J^Q+\sigma_Jd\sigma_J)$.

### C.10.2e — Unconstrained coordinates

For $\Theta=T(\vartheta)$ and objective $\mathcal J$,

$$\nabla_\vartheta\mathcal J=T_\vartheta^\top\nabla_\Theta\mathcal J,\qquad\nabla_\vartheta^2\mathcal J=T_\vartheta^\top\nabla_\Theta^2\mathcal J\,T_\vartheta+\sum_i\mathcal J_{\Theta_i}\nabla_\vartheta^2T_i.\tag{C.10.2d}$$

Use positive transformations, admissible correlations and a factor-ordering convention for calibration.

## C.10.3 — Correlation and pricing-density derivatives

### C.10.3a — Admissible correlation map

Let $T_C$ be unit lower triangular with six unconstrained real entries. Set $B_C=T_CT_C^\top$, $D_C=\operatorname{diag}(B_C)$, then

$$\mathcal C=D_C^{-1/2}B_CD_C^{-1/2}\succ0,\qquad\mathcal C_{ii}=1.\tag{C.10.3a}$$

$$dB_C=dT_C T_C^\top+T_CdT_C^\top,$$

$$d\mathcal C_{ij}=\frac{d(B_C)_{ij}}{\sqrt{(B_C)_{ii}(B_C)_{jj}}}-\frac{\mathcal C_{ij}}2\left[\frac{d(B_C)_{ii}}{(B_C)_{ii}}+\frac{d(B_C)_{jj}}{(B_C)_{jj}}\right].$$

This is a calibration map, not a change to the Brownian model.

### C.10.3b — Density matrix derivative

For $N=L^\top\mathcal C^{-1}L$, write $W_L=\mathcal C^{-1}L$ using a linear solve. Since $d\mathcal C^{-1}=-\mathcal C^{-1}(d\mathcal C)\mathcal C^{-1}$,

$$dN=(dL)^\top W_L+W_L^\top dL-W_L^\top(d\mathcal C)W_L.\tag{C.10.3b}$$

### C.10.3c–d — Generic second-order bilinear calculus

For $\mathscr B(U,V)=U^\top\mathcal C^{-1}V$, let $W_V$ solve $\mathcal C W_V=V$. Then

$$(W_V)_x=\mathcal C^{-1}(V_x-\mathcal C_xW_V),\tag{C.10.3c}$$

$$(W_V)_{xy}=\mathcal C^{-1}[V_{xy}-\mathcal C_{xy}W_V-\mathcal C_x(W_V)_y-\mathcal C_y(W_V)_x],\tag{C.10.3d}$$

$$\mathscr B_{xy}=U_{xy}^\top W_V+U_x^\top(W_V)_y+U_y^\top(W_V)_x+U^\top(W_V)_{xy}.$$

Use $(U,V)=(L,L),(L,E),(E,E)$ for $N,M,H_E$, taking the symmetric part for $M$. Reuse one Cholesky factorization.

### C.10.3e–f — Rational residual derivatives

At fixed $v$ with $R=v_1+v_2$,

$$\begin{aligned}(\mathcal R_\pi)_x={}&\frac2R\mathbf u^\top(\pi_{0,x}M+\pi_0M_x)\mathbf u\\&+\frac1{R^2}\mathbf u^\top(2\pi_0\pi_{0,x}H_E+\pi_0^2(H_E)_x)\mathbf u.\end{aligned}\tag{C.10.3e}$$

$$\begin{aligned}(\mathcal R_\pi)_{xy}={}&\frac2R\mathbf u^\top[\pi_{0,xy}M+\pi_{0,x}M_y+\pi_{0,y}M_x+\pi_0M_{xy}]\mathbf u\\&+\frac1{R^2}\mathbf u^\top[2(\pi_{0,x}\pi_{0,y}+\pi_0\pi_{0,xy})H_E\\&\qquad+2\pi_0\pi_{0,x}(H_E)_y+2\pi_0\pi_{0,y}(H_E)_x+\pi_0^2(H_E)_{xy}]\mathbf u.\end{aligned}\tag{C.10.3f}$$

At fixed state these introduce no stronger radial singularity than $1/R$. State derivatives may be more singular.

### C.10.3g — Endpoint derivative theorem

With $U_\pi=\tfrac12\omega(\omega-1)\mathcal R_\pi$,

$$(U_\pi)_x=\tfrac12\omega(\omega-1)(\mathcal R_\pi)_x,\quad(U_\pi)_\omega=(\omega-\tfrac12)\mathcal R_\pi,$$

$$(U_\pi)_{\omega\omega}=\mathcal R_\pi,\quad(U_\pi)_{x\omega}=(\omega-\tfrac12)(\mathcal R_\pi)_x.$$

Pure structural derivatives at fixed P/Q endpoints vanish to every order. Return, terminal-variance and integrated-functional derivatives at fixed endpoints also omit this term. Density derivatives and mixed structural-density derivatives generally do not. Thus ordinary historical-return and option-price calibration can avoid the rational operator, unless the objective explicitly uses density information.

## C.10.4 — Complete coefficient Jacobian and Hessian

### C.10.4a — Total differentials

With $w=\omega(\omega-1)$,

$$db_j=z\,d\eta_j+\eta_jdz-d\kappa_j^P-\omega\,d\Delta\kappa_j-\Delta\kappa_jd\omega,\tag{C.10.4a}$$

$$dc_j=(z-\tfrac12)dz+\tfrac12w\,dN_{jj}+(\omega-\tfrac12)N_{jj}d\omega+d\gamma_j,\tag{C.10.4b}$$

$$\begin{aligned}dA_\times={}&z(z-\omega)da+a(2z-\omega)dz-az\,d\omega\\&+w\,dN_{12}+(2\omega-1)N_{12}d\omega+d\gamma_\times.\end{aligned}\tag{C.10.4c}$$

### C.10.4b–c — Hessians

| Coefficient | $\partial_{zz}$ | $\partial_{z\omega}$ | $\partial_{\omega\omega}$ |
|---|---:|---:|---:|
| $b_j$ | 0 | 0 | 0 |
| $c_j$ | 1 | 0 | $N_{jj}$ |
| $A_\times$ | $2a$ | $-a$ | $2N_{12}$ |

Higher pure transform derivatives beyond total degree two vanish for these families. The jump exponent is not polynomial.

At fixed transform arguments,

$$(b_j)_{xy}=z(\eta_j)_{xy}-(\kappa_j^P)_{xy}-\omega(\Delta\kappa_j)_{xy},$$

$$(c_j)_{xy}=\tfrac12w(N_{jj})_{xy},\qquad(A_\times)_{xy}=z(z-\omega)a_{xy}+w(N_{12})_{xy}.$$

### C.10.4d — Mixed structural-transform derivatives

$$\begin{aligned}(b_j)_{xz}&=(\eta_j)_x,&(b_j)_{x\omega}&=-(\Delta\kappa_j)_x,\\(c_j)_{xz}&=0,&(c_j)_{x\omega}&=(\omega-\tfrac12)(N_{jj})_x,\\(A_\times)_{xz}&=(2z-\omega)a_x,&(A_\times)_{x\omega}&=-za_x+(2\omega-1)(N_{12})_x.\end{aligned}$$

### C.10.4e — Cross coefficients

$$d\ell_{12}=\sigma_2z\,dc_{12}+c_{12}z\,d\sigma_2+c_{12}\sigma_2dz,$$

$$d\ell_{21}=\sigma_1z\,dc_{21}+c_{21}z\,d\sigma_1+c_{21}\sigma_1dz,$$

$$dd_{12}=\sigma_1\sigma_2db+b\sigma_2d\sigma_1+b\sigma_1d\sigma_2.$$

Higher derivatives follow by the product rule, including any coordinate transformation Hessian.

## C.10.5 — Gaussian jump differential calculus

### C.10.5a–b — Logarithmic representation

Write $s_J=\sigma_J^2$, $\mu=\mu_J^Q$, $A_J=1-2s_J\xi$, $B_J=z+\omega\mu/s_J$, $\mathcal J=e^{\mathscr J}$, where

$$\mathscr J=(1-\omega)\log\lambda_P+\omega\log\lambda_Q-\tfrac12\log A_J+\frac{s_JB_J^2}{2A_J}-\frac{\omega\mu^2}{2s_J}.\tag{C.10.5a}$$

$$ds_J=2\sigma_Jd\sigma_J,\quad dA_J=-2\xi ds_J-2s_Jd\xi,\quad dB_J=dz+\frac\mu{s_J}d\omega+\frac\omega{s_J}d\mu-\frac{\omega\mu}{s_J^2}ds_J.$$

$$\begin{aligned}d\mathscr J={}&(1-\omega)\frac{d\lambda_P}{\lambda_P}+\omega\frac{d\lambda_Q}{\lambda_Q}+\log(\lambda_Q/\lambda_P)d\omega\\&-\frac{dA_J}{2A_J}+\frac{B_J^2}{2A_J}ds_J+\frac{s_JB_J}{A_J}dB_J-\frac{s_JB_J^2}{2A_J^2}dA_J\\&-\frac{\mu^2}{2s_J}d\omega-\frac{\omega\mu}{s_J}d\mu+\frac{\omega\mu^2}{2s_J^2}ds_J.\end{aligned}\tag{C.10.5b}$$

### C.10.5c–d — Jacobian and Hessian

$$\mathcal J_x=\mathcal J\mathscr J_x,\quad\mathcal J_{xy}=\mathcal J(\mathscr J_{xy}+\mathscr J_x\mathscr J_y).\tag{C.10.5c}$$

$$\mathscr J_z=s_JB_J/A_J,\quad\mathscr J_\omega=\log(\lambda_Q/\lambda_P)+\mu B_J/A_J-\mu^2/(2s_J),$$

$$\mathscr J_\xi=s_J/A_J+s_J^2B_J^2/A_J^2,$$

$$\mathscr J_{zz}=s_J/A_J,\quad\mathscr J_{z\omega}=\mu/A_J,\quad\mathscr J_{\omega\omega}=\mu^2/(s_JA_J).$$

With $j=(m-\omega\pi_0)z+\mathcal J-(1-\omega)\lambda_P-\omega\lambda_Q$,

$$j_{zz}=\mathcal J_{zz},\quad j_{z\omega}=-\pi_0+\mathcal J_{z\omega},\quad j_{\omega\omega}=\mathcal J_{\omega\omega}.\tag{C.10.5d}$$

### C.10.5e — Endpoint cancellations

At P with $\xi=0$, $j_P=mz+\lambda_P(e^{s_Jz^2/2}-1)$, so $(j_P)_{\lambda_Q}=(j_P)_\mu=0$. At Q, $j_Q=(r-q-\chi_J^Q)z+\lambda_Q(e^{\mu z+s_Jz^2/2}-1)$, so $(j_Q)_m=(j_Q)_{\lambda_P}=0$. Correct differentiation of $\pi_0$ is essential. At fixed variance state, Q prices do not depend directly on the physical drift, although filtering can create indirect effects.

## C.10.6 — Scalar Möbius sensitivities

Let $(x_j,y_j)^\top=e^{\tau\mathsf A_j}(p_j,1)^\top$, $D_j=x_j/y_j$, $\log h_0=\tau j+\sum_j(v_jD_j-k_j\log y_j)$.

### C.10.6a–b — Quotient derivatives

For a parameter direction $x$ (distinct from the numerator $x_j$),

$$(D_j)_x=[(x_j)_x-D_j(y_j)_x]/y_j,\tag{C.10.6a}$$

$$(D_j)_{xy}=[(x_j)_{xy}-D_j(y_j)_{xy}-(D_j)_x(y_j)_y-(D_j)_y(y_j)_x]/y_j.\tag{C.10.6b}$$

### C.10.6c–d — Normalization and reference derivatives

$$L_x=(\log h_0)_x=\tau j_x+\sum_j[v_j(D_j)_x-(k_j)_x\log y_j-k_j(y_j)_x/y_j].\tag{C.10.6c}$$

$$\begin{aligned}L_{xy}={}&\tau j_{xy}+\sum_j[v_j(D_j)_{xy}-(k_j)_{xy}\log y_j\\&-(k_j)_x(y_j)_y/y_j-(k_j)_y(y_j)_x/y_j\\&-k_j((y_j)_{xy}/y_j-(y_j)_x(y_j)_y/y_j^2)].\end{aligned}$$

$$(h_0)_x=h_0L_x,\qquad(h_0)_{xy}=h_0(L_{xy}+L_xL_y).\tag{C.10.6d}$$

### C.10.6e — Independent tangent ODE

$$D_x'=(2\alpha D+b)D_x+\alpha_xD^2+b_xD+c_x,\qquad D_x(0)=p_x.\tag{C.10.6e}$$

$$\begin{aligned}D_{xy}'={}&(2\alpha D+b)D_{xy}+2\alpha D_xD_y+(2\alpha_xD+b_x)D_y\\&+(2\alpha_yD+b_y)D_x+\alpha_{xy}D^2+b_{xy}D+c_{xy}.\end{aligned}$$

Use these ODEs to independently verify the quotient sensitivities near difficult charts.

## C.10.7 — Symplectic and matrix Riccati sensitivities

### C.10.7a — Fréchet derivative

For either scalar or symplectic generator $A$,

$$M_x=\int_0^\tau e^{(\tau-s)A}A_xe^{sA}ds,\quad\exp\left[\tau\begin{pmatrix}A&A_x\\0&A\end{pmatrix}\right]=\begin{pmatrix}M&M_x\\0&M\end{pmatrix}.\tag{C.10.7a}$$

The auxiliary exponential is 4 × 4 for the scalar generator and 8 × 8 for the Hamiltonian.

### C.10.7b — Mixed second derivative

$$\frac{d}{d\tau}\begin{pmatrix}M\\M_x\\M_y\\M_{xy}\end{pmatrix}=\begin{pmatrix}A&0&0&0\\A_x&A&0&0\\A_y&0&A&0\\A_{xy}&A_y&A_x&A\end{pmatrix}\begin{pmatrix}M\\M_x\\M_y\\M_{xy}\end{pmatrix}.\tag{C.10.7b}$$

Initial data: $M(0)=I$, other blocks zero. For repeated $x$ the three-block system has rows $(A,0,0)$, $(A_x,A,0)$, $(A_{xx},2A_x,A)$.

### C.10.7c — Matrix Möbius Hessian

For $S=XY^{-1}$ with $X=ES_0+F$, $Y=GS_0+L_H$,

$$S_x=(X_x-SY_x)Y^{-1},\quad S_{xy}=(X_{xy}-SY_{xy}-S_xY_y-S_yY_x)Y^{-1}.\tag{C.10.7c}$$

### C.10.7d — Differentiated symplectic identities

$$M_x^\top J M+M^\top J M_x=0,$$

$$M_{xy}^\top JM+M_x^\top JM_y+M_y^\top JM_x+M^\top JM_{xy}=0.\tag{C.10.7d}$$

These supply structural sensitivity acceptance tests.

### C.10.7e — Determinant normalization Hessian

$$ (\log\det Y)_x=\operatorname{tr}(Y^{-1}Y_x),\quad (\log\det Y)_{xy}=\operatorname{tr}(Y^{-1}Y_{xy}-Y^{-1}Y_yY^{-1}Y_x).$$

$$\begin{aligned}(A_0)_{xy}={}&\tau j_{xy}-\tfrac12(\log\det Y)_{xy}-\tfrac\tau2\operatorname{tr}K_{xy}\\&+\int_0^\tau\operatorname{tr}(\mathsf W_{xy}S+\mathsf W_xS_y+\mathsf W_yS_x+\mathsf W S_{xy})ds.\end{aligned}\tag{C.10.7e}$$

The critical-shape integral can vanish while shape-changing derivatives do not.

### C.10.7f — Schedule derivative

$$(M_1\cdots M_n)_x=\sum_rM_1\cdots M_{r-1}(M_r)_xM_{r+1}\cdots M_n.$$

Prefix/suffix products reduce redundant multiplications. The Hessian adds individual second-derivative insertions and ordered pairs of first-derivative insertions. Applies to analytical matrices and finite semigroup products alike.

## C.10.8 — Moving Laguerre basis and operator derivatives

### C.10.8a — Gamma scores

For $\pi(v;k,s)=v^{k-1}e^{-v/s}/(\Gamma(k)s^k)$,

$$\mathcal S_k=\log(v/s)-\psi(k),\quad \mathcal S_s=v/s^2-k/s,\tag{C.10.8a}$$

$$\partial_k\mathcal S_k=-\psi_1(k),\quad\partial_s\mathcal S_k=\partial_k\mathcal S_s=-1/s,\quad\partial_s\mathcal S_s=k/s^2-2v/s^3.$$

### C.10.8b — Scale derivative

$$\partial_s\ell_n=-\frac{v}{s}\partial_v\ell_n=-\frac1s[n\ell_n+\sqrt{n(n+k-1)}\ell_{n-1}].\tag{C.10.8b}$$

### C.10.8c — Shape derivative

Use $\partial_k L_n^{(k-1)}(x)=\sum_{m<n}L_m^{(k-1)}(x)/(n-m)$ and $q_n=\sqrt{n!/(k)_n}$. Since $(\log q_n)_k=-[\psi(k+n)-\psi(k)]/2$,

$$\partial_k\ell_n=-\tfrac12[\psi(k+n)-\psi(k)]\ell_n+\sum_{m<n}\frac{(-1)^{n-m}}{n-m}\frac{q_n}{q_m}\ell_m.\tag{C.10.8c}$$

Both shape and scale derivatives stay in the polynomial span. Higher shape derivatives introduce trigamma and derivatives of normalization ratios.

### C.10.8d — Projected operator derivative

For $A_{mn}=\langle\ell_m,\mathcal A\ell_n\rangle_\pi$,

$$\begin{aligned}(A_{mn})_x={}&\langle(\ell_m)_x,\mathcal A\ell_n\rangle_\pi+\langle\ell_m,\mathcal A_x\ell_n\rangle_\pi\\&+\langle\ell_m,\mathcal A(\ell_n)_x\rangle_\pi+\langle\ell_m,(\mathcal A\ell_n)\mathcal S_x\rangle_\pi.\end{aligned}\tag{C.10.8d}$$

The testing basis, trial basis, actual operator and reference-measure dependence must all be included.

### C.10.8e — Jacobi and derivative matrices

$$\partial_kJ_{nn}=1,\quad\partial_kJ_{n-1,n}=\frac{n}{2\sqrt{n(n+k-1)}}.$$

The symmetric opposite off-diagonal has the same derivative; $T$ has only the upper off-diagonal dependence. For $m<n$,

$$\partial_kD_{mn}=\tfrac12[\psi(k+m)-\psi(k+n)]D_{mn},\quad\partial_sD=-D/s.\tag{C.10.8e}$$

### C.10.8f — Square-root multiplication matrix

$R(k,s)=\sqrt s\,\widetilde R(k)$, hence

$$R_s=R/(2s),\qquad R_{ss}=-R/(4s^2).\tag{C.10.8f}$$

The shape derivative follows C.10.8d with $\mathcal A=\sqrt v$. Gamma logarithmic moments evaluate the weight derivative:

$$\int_0^\infty x^{\nu-1}e^{-x}\log x\,dx=\Gamma(\nu)\psi(\nu),$$

$$\int_0^\infty x^{\nu-1}e^{-x}(\log x)^2dx=\Gamma(\nu)[\psi(\nu)^2+\psi_1(\nu)].$$

Direct high-degree monomial expansion may be ill-conditioned; use stable recurrences or suitable quadrature.

### C.10.8g — Square-root derivative insertion

Since $P=RD$ exactly at finite polynomial cutoff,

$$P_x=R_xD+RD_x,\quad P_{xy}=R_{xy}D+R_xD_y+R_yD_x+RD_{xy}.$$

$P_s=-P/(2s)$, $P_{ss}=3P/(4s^2)$.

### C.10.8h — Rational multiplication matrices

For $B^{(\delta)}(t)=\Pi_N[v^\delta e^{-tv}]$ interpreted as a multiplication operator, use dimensionless coordinates $v=sx$:

$$B^{(\delta)}=s^\delta\mathbb E_k[x^\delta e^{-stx}\boldsymbol\ell(x;k)\boldsymbol\ell(x;k)^\top].$$

$$\partial_s B^{(\delta)}=\frac\delta s B^{(\delta)}-\frac ts B^{(\delta+1)},\quad\partial_t B^{(\delta)}=-B^{(\delta+1)}.\tag{C.10.8g}$$

Shape derivatives follow the moving-basis and gamma-score formulas. Differentiate the density numerator coefficients and each factor matrix. For changing quadrature grids, differentiate consistently or differentiate the underlying integral in fixed coordinates. Improper-integral differentiation needs domination near the shape thresholds of C.9.6.

### C.10.8i — Reconstructed response derivative

$$\begin{aligned}(w_N)_x={}&(\boldsymbol\ell_1)_x^\top W_N\boldsymbol\ell_2+\boldsymbol\ell_1^\top(W_N)_x\boldsymbol\ell_2+\boldsymbol\ell_1^\top W_N(\boldsymbol\ell_2)_x.\end{aligned}\tag{C.10.8h}$$

A fixed reduced basis $U,V$ during a local optimization stage differentiates the fixed reduced approximation. Retraining changes that approximation; either differentiate the basis or freeze it and periodically verify/update against a full solver. Frozen local bases are the proposed implementation choice.

## C.10.9 — Complete spectral response derivatives

### C.10.9a — Separable generator derivatives

For $\mathcal A[X]=qAXB^\top$ at fixed $X$,

$$\mathcal A_x[X]=q_xAXB^\top+qA_xXB^\top+qAXB_x^\top.\tag{C.10.9a}$$

$$\begin{aligned}\mathcal A_{xy}[X]={}&q_{xy}AXB^\top+q_x(A_yXB^\top+AXB_y^\top)+q_y(A_xXB^\top+AXB_x^\top)\\&+q(A_{xy}XB^\top+A_xXB_y^\top+A_yXB_x^\top+AXB_{xy}^\top).\end{aligned}$$

Every derivative remains a sum of separable actions.

### C.10.9b — First response derivative

$$w_x'=\mathcal Lw_x+\mathcal L_xw+\mathcal F_x,\quad w_x(0)=0,\qquad h_x=(h_0)_x+w_x.\tag{C.10.9b}$$

Equivalently $w_x(\tau)=\int_0^\tau e^{(\tau-s)\mathcal L}(\mathcal L_xw+\mathcal F_x)(s)ds$. Finite matrix identities are exact; continuum interchange requires domain/differentiability conditions.

### C.10.9c — Exact forcing derivative

Write $\mathcal F=\mathcal B h_0$, $\mathcal B=\mathcal K\sqrt{v_1v_2}+U_\pi$. Then

$$\mathcal F_x=h_0[\mathcal B_x+\mathcal B(\log h_0)_x],\quad \mathcal B_x=\mathcal K_x\sqrt{v_1v_2}+(U_\pi)_x.\tag{C.10.9c}$$

$$\begin{aligned}\mathcal K_x={}&(A_\times)_x+(\ell_{21})_xD_1+\ell_{21}(D_1)_x+(\ell_{12})_xD_2+\ell_{12}(D_2)_x\\&+(d_{12})_xD_1D_2+d_{12}[(D_1)_xD_2+D_1(D_2)_x].\end{aligned}$$

At fixed P/Q endpoints, the projected correlation source is an outer product. Its first structural derivative has rank at most two (differentiate the two factors, absorbing the scalar into one). The propagated sensitivity is not generally low rank.

### C.10.9d — Hessian

$$w_{xy}'=\mathcal Lw_{xy}+\mathcal L_xw_y+\mathcal L_yw_x+\mathcal L_{xy}w+\mathcal F_{xy},\qquad h_{xy}=(h_0)_{xy}+w_{xy}.\tag{C.10.9d}$$

$$\mathcal F_{xy}=h_0[\mathcal B_{xy}+\mathcal B_xL_y+\mathcal B_yL_x+\mathcal B(L_{xy}+L_xL_y)],\quad L=\log h_0.$$

Differentiate the selected finite forcing consistently (continuum-projected, finite defect or triangular system).

### C.10.9e — Augmented generator sensitivities

For finite coefficient vectors $H_N'=G_NH_N$,

$$\frac{d}{d\tau}\binom{H_N}{(H_N)_x}=\begin{pmatrix}G_N&0\\(G_N)_x&G_N\end{pmatrix}\binom{H_N}{(H_N)_x}.\tag{C.10.9e}$$

Repeated second derivatives use the three-block system of C.10.7b with $A=G_N$. Initial data must include derivatives of the projected terminal payoff, including the moving basis. This shares the same exponential-action interface as the small matrix derivatives.

## C.10.10 — Higher-order transform calculus

### C.10.10a–b — Multi-index theorem and Taylor coefficients

For $H_{\mathbf n}=\partial^{\mathbf n}H$, $\mathcal L_{\mathbf m}=\partial^{\mathbf m}\mathcal L$,

$$H_{\mathbf n}'=\sum_{\mathbf m\le\mathbf n}\binom{\mathbf n}{\mathbf m}\mathcal L_{\mathbf m}H_{\mathbf n-\mathbf m}.\tag{C.10.10a}$$

For response equations add $\mathcal F_{\mathbf n}$. Initial data follow by differentiating the terminal payoff. With normalized Taylor coefficients $\widetilde H_{\mathbf n}=H_{\mathbf n}/\mathbf n!$ and $\widetilde{\mathcal L}_{\mathbf n}=\mathcal L_{\mathbf n}/\mathbf n!$,

$$\widetilde H_{\mathbf n}'=\sum_{\mathbf m\le\mathbf n}\widetilde{\mathcal L}_{\mathbf m}\widetilde H_{\mathbf n-\mathbf m}.\tag{C.10.10b}$$

### C.10.10c–d — Quadratic continuous generator

Extract the scalar $e^{\tau j}$ and let $\overline H=e^{-\tau j}H$, $\overline{\mathcal L}=\mathcal L-j$. For ordinary return derivatives $\overline H_n=\partial_z^n\overline H$,

$$\overline H_n'=\overline{\mathcal L}\overline H_n+n\overline{\mathcal L}_z\overline H_{n-1}+\binom n2\overline{\mathcal L}_{zz}\overline H_{n-2}.\tag{C.10.10c}$$

Only the first two continuous derivative operators are needed for any return order. Restore scalar jump cumulants analytically. A joint Taylor hierarchy in $d$ arguments up to total order $n$ has $\binom{d+n}{n}$ blocks; use directional or selective mixed derivatives to avoid combinatorial growth.

## C.10.11 — Joint cumulants and pricing-density information

### C.10.11a–b — General cumulant identities

Let $Y=(\Delta X,V_{1,T},V_{2,T},\Delta\ell,I_1,I_2,I_\times,I_J)$ and $\mathscr K=\log\Psi$. Joint P cumulants are $\partial^{\mathbf n}\mathscr K|_0$; Q cumulants evaluate the same derivatives at $\omega=1$ with the other arguments zero. In particular $\mathbb E^M[\Delta X]=\mathscr K_z|_M$, $\operatorname{Var}^M(\Delta X)=\mathscr K_{zz}|_M$, $\operatorname{Cov}^M(\Delta X,V_{j,T})=\mathscr K_{zp_j}|_M$, $\operatorname{Cov}^M(\Delta X,\Delta\ell)=\mathscr K_{z\omega}|_M$.

$$\mathscr K_x=\Psi_x/\Psi,\qquad\mathscr K_{xy}=\Psi_{xy}/\Psi-\Psi_x\Psi_y/\Psi^2.\tag{C.10.11b}$$

All require moment existence and consistent logarithmic branches (C.11).

### C.10.11c–d — Independent first moments

$$\mathcal A_j^M=(1-e^{-\kappa_j^M\tau})/\kappa_j^M,\quad\mathbb E_v^M[I_j]=\theta_j^M\tau+(v_j-\theta_j^M)\mathcal A_j^M.\tag{C.10.11c}$$

$$\mathbb E_v^P[\Delta X]=m\tau-\tfrac12\sum_j\mathbb E_v^P[I_j],$$

$$\mathbb E_v^Q[\Delta X]=(r-q-\chi_J^Q+\lambda_Q\mu)\tau-\tfrac12\sum_j\mathbb E_v^Q[I_j]-a\mathbb E_v^Q[I_\times].\tag{C.10.11d}$$

Only the cross integrated moment requires correlated propagation.

### C.10.11e–f — Realized variance and integrated funding rate

$$RV_\tau=I_1+I_2+2aI_\times+I_J,\quad\mathscr D_{RV}=\partial_{\gamma_1}+\partial_{\gamma_2}+2a\partial_{\gamma_\times}+\partial_\xi.$$

$$\kappa_n^M(RV_\tau)=\mathscr D_{RV}^n\mathscr K|_M,\quad\operatorname{Cov}^M(\Delta X,RV_\tau)=\partial_z\mathscr D_{RV}\mathscr K|_M.\tag{C.10.11e}$$

For compatible funding $f(v)=f_0+f_1v_1+f_2v_2+f_\times\sqrt{v_1v_2}$, set $A_f=\int f(V_s)ds$, $\mathscr D_f=f_1\partial_{\gamma_1}+f_2\partial_{\gamma_2}+f_\times\partial_{\gamma_\times}$. Then

$$\mathbb E^M[A_f]=f_0\tau+\mathscr D_f\mathscr K|_M,\quad\operatorname{Var}^M(A_f)=\mathscr D_f^2\mathscr K|_M,\quad\operatorname{Cov}^M(\Delta X,A_f)=\partial_z\mathscr D_f\mathscr K|_M.\tag{C.10.11f}$$

These concern the funding rate, not monetary funding $\int fFdt$. Monetary cash flows require multi-time price-weighted insertions. Structural derivatives must also differentiate $a$ and funding coefficients in the directional operator.

### C.10.11g–h — Relative entropy

For the conditional future-horizon density $Z=e^{\Delta\ell}$, let $\mathcal H(\omega)=\mathbb E^P[Z^\omega]$. Then

$$D_{\rm KL}(P\|Q)=-\partial_\omega\log\mathcal H(0),\qquad D_{\rm KL}(Q\|P)=\partial_\omega\log\mathcal H(1).\tag{C.10.11g}$$

The Brownian contribution in direction $M\|M'$ is $\tfrac12\int_0^\tau\mathbb E_v^M[\mathcal A(V_s)]ds$, with $\mathcal A=N_{11}v_1+N_{22}v_2+2N_{12}\sqrt{v_1v_2}+\mathcal R_\pi$. Finite expected integrated energy is needed for ordinary entropy calculus. For the common-variance Gaussian jump tilt,

$$D_{\rm KL}^J(P\|Q)=\tau[\lambda_P\log(\lambda_P/\lambda_Q)+\lambda_Q-\lambda_P+\lambda_P\mu^2/(2s_J)],\tag{C.10.11h}$$

$$D_{\rm KL}^J(Q\|P)=\tau[\lambda_Q\log(\lambda_Q/\lambda_P)+\lambda_P-\lambda_Q+\lambda_Q\mu^2/(2s_J)].$$

Independence adds the Brownian and jump contributions. C.11 gives sufficient entropy integrability and an infinite-entropy counterexample despite finite-horizon equivalence.

### C.10.11i–j — Convexity and optional regularization

$\mathcal H(0)=\mathcal H(1)=1$, $\log\mathcal H(\omega)\le0$ on $[0,1]$. Where finite,

$$\partial_{\omega\omega}\log\mathcal H(\omega)=\operatorname{Var}^{P_\omega}(\Delta\ell)\ge0,\qquad dP_\omega/dP=Z^\omega/\mathcal H(\omega).$$

The endpoint slopes are negative P-relative entropy and positive Q-relative entropy. This is a horizon-specific normalized tilt. Optional loss $\mathcal J_{\rm reg}=\mathcal J_{\rm data}+\lambda_{\rm KL}D_{\rm KL}(Q\|P)$ favors smaller measure differences. It is not a no-arbitrage condition, and overregularization may suppress real risk premiums.

## C.10.12 — Financial Greeks from the completed transform

### C.10.12a–b — European calls and Fourier Greeks

Let $\Phi_Q(z)=\Psi(z,0,1,0,0)$, $k=\log(K/S)$. For a vanilla call,

$$C=Se^{-q\tau}P_1-Ke^{-r\tau}P_0,$$

$$P_0=\tfrac12+\frac1\pi\int_0^\infty\operatorname{Re}\frac{e^{-iuk}\Phi_Q(iu)}{iu}\,du,$$

$$P_1=\tfrac12+\frac1\pi\int_0^\infty\operatorname{Re}\frac{e^{-iuk}\Phi_Q(1+iu)}{iu\Phi_Q(1)}\,du.$$

At fixed variance, carry and parameters,

$$\Delta_C=e^{-q\tau}P_1,\quad \Gamma_C=Ke^{-r\tau}p_Q(k)/S^2,\quad p_Q(k)=\frac1{2\pi}\int_{\mathbb R}e^{-iuk}\Phi_Q(iu)du.\tag{C.10.12a,b}$$

For fixed carry/moneyness, $\partial_xP_0=\pi^{-1}\int_0^\infty\operatorname{Re}[e^{-iuk}\partial_x\Phi_Q(iu)/(iu)]du$. Differentiate the normalized quotient for $P_1$; its denominator is independent of purely structural parameters when carry is fixed and the martingale restriction holds. Variance Greek $\partial_{v_j}C=Se^{-q\tau}\partial_{v_j}P_1-Ke^{-r\tau}\partial_{v_j}P_0$. Require appropriate Fourier differentiation domination.

### C.10.12c — State Greeks of completed response

For $h=h_0+\ell_1^\top W_N\ell_2$,

$$h_{v_1}=D_1h_0+(\partial_{v_1}\ell_1)^\top W_N\ell_2,\quad h_{v_2}=D_2h_0+\ell_1^\top W_N(\partial_{v_2}\ell_2),$$

$$h_{v_1v_2}=D_1D_2h_0+(\partial_{v_1}\ell_1)^\top W_N(\partial_{v_2}\ell_2).$$

Differentiated spectral convergence requires its own tests, especially near boundaries.

### C.10.12d — Compatible linear perpetuals

For candidate $F_i=S\exp(\zeta_{i0}+\zeta_{i1}V_1+\zeta_{i2}V_2)$,

$$\partial_SF_i=F_i/S,\quad\partial_{V_j}F_i=\zeta_{ij}F_i,\quad\partial_{V_jV_k}F_i=\zeta_{ij}\zeta_{ik}F_i,$$

$$\partial_{\zeta_{i0}}F_i=F_i,\qquad\partial_{\zeta_{ij}}F_i=V_jF_i.$$

Under continuous F-notional funding with gains $dF_i-f_iF_i dt$, local no-arbitrage requires $\mathcal L_QF_i=f_iF_i$. The implied compatible rate coefficients are

$$\begin{aligned}f_{i0}&=r-q+\sum_j\zeta_{ij}\beta_j,\\f_{ij}&=\zeta_{ij}(\eta_j-\kappa_j^Q)+\tfrac12\sigma_j^2\zeta_{ij}^2,\\f_{i\times}&=\zeta_{i1}c_{21}\sigma_1+\zeta_{i2}c_{12}\sigma_2+d_{12}\zeta_{i1}\zeta_{i2}.\end{aligned}$$

$$\partial_{\zeta_{ij}}f_{ij}=\eta_j-\kappa_j^Q+\sigma_j^2\zeta_{ij},$$

$$\partial_{\zeta_{i1}}f_{i\times}=c_{21}\sigma_1+d_{12}\zeta_{i2},\quad\partial_{\zeta_{i2}}f_{i\times}=c_{12}\sigma_2+d_{12}\zeta_{i1}.$$

These are restrictions on an assumed compatible basis, not a generic perpetual pricing formula. Actual contract funding, anchoring and true gains-martingale conditions remain necessary.

### C.10.12e — Variance derivatives

$$K_{\rm var}=\tau^{-1}\mathscr D_{RV}\Psi|_Q,\quad\partial_xK_{\rm var}=\tau^{-1}[\mathscr D_{RV}\Psi_x+2a_x\partial_{\gamma_\times}\Psi]_Q.\tag{C.10.12e}$$

### C.10.12f — Cross-instrument risk matrix

For state-function instrument price vector $\mathbf F(Y)$, let $D_F$ have rows $\nabla_Y F_i^\top$. Then

$$\Sigma_F^c=D_F\Sigma_YD_F^\top,\qquad\Sigma_F^{J,M}=\int\Delta\mathbf F(Y,y)\Delta\mathbf F(Y,y)^\top\nu^M(dy),\tag{C.10.12f}$$

with $\Delta F_i=F_i(X+y,V)-F_i(X,V)$ and total $\Sigma_F^M=\Sigma_F^c+\Sigma_F^{J,M}$. The continuous covariance has rank at most three; nonlinear jumps can increase total rank. Actual gains include contract funding and settlement exposures.

## C.10.13 — Adjoint gradients for calibration

### C.10.13a–c — Dynamic adjoint theorem

For a selected finite system $y'=\mathbf Gy+f$ and real objective $\mathcal J=\mathcal L_T(y(T),\Theta)+\int_0^T\mathcal L_t(y(t),\Theta)dt$, use real differential pairing $d\mathcal L=\operatorname{Re}(g^*dy)+d_\Theta\mathcal L$. Define

$$-\lambda'=\mathbf G^*\lambda+g_t,\qquad\lambda(T)=g_T.\tag{C.10.13b}$$

Then

$$\begin{aligned}\partial_x\mathcal J={}&(\mathcal L_T)_x^{\rm explicit}+\operatorname{Re}[\lambda(0)^*y_x(0)]\\&+\int_0^T\operatorname{Re}[\lambda^*(\mathbf G_xy+f_x)]dt+\int_0^T(\mathcal L_t)_x^{\rm explicit}dt.\end{aligned}\tag{C.10.13c}$$

**Proof.** Differentiate the real pairing $\operatorname{Re}(\lambda^*y_x)$ using the tangent equation $y_x'=\mathbf Gy_x+\mathbf G_xy+f_x$ and the adjoint; the $\mathbf G$ terms cancel. Integrate and insert the terminal objective gradient. Forward and adjoint trajectories are reused across parameter directions for the same scalar objective. Distinct frequencies/queries may still require separate propagation; no fixed speedup is implied.

### C.10.13d–e — Matrix-free and reduced adjoints

The adjoint term for $qAXB^\top$ is $\bar q A^*Y\bar B$ (C.9.4e), so the seven-term generator adjoint follows by summing termwise, adding the Hermitian adjoint of the density potential. For real arguments the projected density multiplication matrix is real symmetric. Fixed real reduced bases use the adjoint of the reduced operator; conditional-evaluation objective loadings are outer products of reduced Laguerre evaluation vectors, with conjugation according to the real pairing. Reduced adjoint dimension is $r_1r_2$.

### C.10.13f — Hessian-vector products

For real direction $d$, define $\mathbf G_d=\sum_i d_i\mathbf G_{\Theta_i}$ and solve

$$y_d'=\mathbf Gy_d+\mathbf G_dy+f_d,\qquad -\lambda_d'=\mathbf G^*\lambda_d+\mathbf G_d^*\lambda+(g_t)_d.\tag{C.10.13d}$$

Differentiate terminal and initial conditions consistently. The integral contribution to component $x$ of the Hessian-vector product is

$$\int_0^T\operatorname{Re}[\lambda_d^*(\mathbf G_xy+f_x)+\lambda^*(\mathbf G_{xd}y+\mathbf G_xy_d+f_{xd})]dt.$$

Include derivatives of all explicit and boundary terms. This enables Newton–Krylov/trust-region methods without calculating all 190 distinct Hessian entries.

## C.10.14 — Stationary distribution and filtering sensitivities

### C.10.14a — Stationary linear solve

Write C.9.10d as $\mathcal T(\Theta)Q=g$. Then

$$\mathcal TQ_x=g_x-\mathcal T_xQ,\quad\mathcal TQ_{xy}=g_{xy}-\mathcal T_{xy}Q-\mathcal T_xQ_y-\mathcal T_yQ_x.\tag{C.10.14a}$$

Reuse the stationary operator, rather than differentiating a long pre-history.

### C.10.14b–c — Expectation and stationary adjoint

For $\Psi_{\pi,N}=\langle P,H\rangle$ bilinear,

$$\Psi_x=\langle P_x,H\rangle+\langle P,H_x\rangle,\quad\Psi_{xy}=\langle P_{xy},H\rangle+\langle P_x,H_y\rangle+\langle P_y,H_x\rangle+\langle P,H_{xy}\rangle.\tag{C.10.14b}$$

Consistent moving-basis coordinates are necessary. For scalar loss depending on $Q$, solve $\mathcal T^*\lambda_\pi=\nabla_Q\mathcal J$. Its stationary derivative contribution is

$$\partial_x\mathcal J=(\partial_x\mathcal J)_{\rm explicit}+\operatorname{Re}\langle\lambda_\pi,g_x-\mathcal T_xQ\rangle.\tag{C.10.14c}$$

### C.10.14d–f — Filter scores and Hessians

For each observed return $r_t$,

$$\widetilde p_t=\mathbf A_{r_t}^\top p_{t-1},\quad Z_t=e_{00}^\top\widetilde p_t,\quad p_t=\widetilde p_t/Z_t.$$

$$ (\widetilde p_t)_x=(\mathbf A_{r_t})_x^\top p_{t-1}+\mathbf A_{r_t}^\top(p_{t-1})_x,\qquad (Z_t)_x=e_{00}^\top(\widetilde p_t)_x,\tag{C.10.14d}$$

$$ (p_t)_x=[(\widetilde p_t)_x-p_t(Z_t)_x]/Z_t,\tag{C.10.14e}$$

$$\partial_x\log\mathcal L_P=\sum_t(Z_t)_x/Z_t.\tag{C.10.14f}$$

The initial distribution derivative, e.g. stationary solve, must be included. For the observation operator,

$$(\mathbf A_r)_x=\frac1{2\pi}\int_{\mathbb R} e^{-iur}\partial_x e^{\Delta t\mathbf G_{iu}^P}du.$$

Use Fréchet actions and check derivative Fourier convergence separately. Differentiating $\widetilde p_t=Z_tp_t$ twice gives

$$(p_t)_{xy}=[(\widetilde p_t)_{xy}-p_t(Z_t)_{xy}-(p_t)_x(Z_t)_y-(p_t)_y(Z_t)_x]/Z_t,$$

$$\partial_{xy}\log\mathcal L_P=\sum_t[(Z_t)_{xy}/Z_t-(Z_t)_x(Z_t)_y/Z_t^2].\tag{C.10.14g}$$

Normalization requires $e_{00}^\top(p_t)_x=e_{00}^\top(p_t)_{xy}=0$. These are finite observation-model derivatives, not a general proof of the continuum filtering gradient.

## C.10.15 — Joint calibration, Fisher information and identification

### C.10.15a–c — Observation map and information

Let $\mu(\Theta)$ collect physical returns, Q options, perpetuals, funding and realized variance observations/features. Its Jacobian is $D_\Theta=\partial\mu/\partial\Theta^\top$. For a GMM design with appropriate covariance/long-run covariance $\Omega$,

$$\mathcal I_{\rm GMM}=D_\Theta^\top\Omega^{-1}D_\Theta.\tag{C.10.15a}$$

Under standard regularity, normalization and identification conditions, $\operatorname{Cov}(\widehat\Theta)\approx N^{-1}\mathcal I_{\rm GMM}^{-1}$. General weighting $W$ gives sandwich covariance factor

$$(D_\Theta^\top WD_\Theta)^{-1}D_\Theta^\top W\Omega WD_\Theta(D_\Theta^\top WD_\Theta)^{-1}.$$

Returns, simultaneous options and funding quotes are not automatically independent or equally weighted. A genuine probabilistic likelihood gives Fisher information $\mathbb E[s_\Theta s_\Theta^\top]=-\mathbb E[\nabla_\Theta^2\log p]$ under regularity. A weighted pricing-error Hessian need not be Fisher information.

### C.10.15d — Profiled information

Partition nuisance $\nu$ and target $\vartheta$ coordinates. For invertible nuisance block,

$$\mathcal I_{\vartheta\mid\nu}=\mathcal I_{\vartheta\vartheta}-\mathcal I_{\vartheta\nu}\mathcal I_{\nu\nu}^{-1}\mathcal I_{\nu\vartheta}.\tag{C.10.15b}$$

Original C.3's benchmark retained only about 0.09–1.7% of fixed-parameter cross-correlation information after profiling the original Heston nuisance parameters. This is a specific benchmark, not a universal bound. Test whether additional derivative observations recover those directions through the actual joint Jacobian.

### C.10.15e — Conditional structural zeros

| Parameter | P return transform | Q return transform |
|---|---|---|
| $\lambda_P,m$ | Direct | None |
| $\lambda_Q,\mu_J^Q,\kappa_j^Q$ | None | Direct |
| Shared $\beta_j,\sigma_j$, diffusion correlations | Direct | Direct |
| Perpetual basis coefficients | None | None for stock transform |

At fixed state and fixed shared coordinates these are exact. Full observation derivatives can include indirect filtering or shared-parameter dependencies.

### C.10.15f — Unidentified full-filtration density directions

In the interior $G(v)$ is 3 × 4. If $G(v)n(v)=0$, adding $n$ to the C.6 loading preserves the state drift shifts. Example:

$$n(v)=d(u_2,0,-u_1,0)^\top.$$

This changes cross-return drift allocation but not the state law, subject to admissibility. Thus the symmetric allocation is generally not identifiable from state-dependent stock/derivative observations. Intermediate full-filtration density transforms and entropy depend on this selected extension, not just on market-implied state laws.

### C.10.15g — Minimum-energy alternative

For required drift shift $d(v)=(\pi_0+a\sqrt{v_1v_2},\Delta\kappa_1v_1,\Delta\kappa_2v_2)^\top$, consider $\min_h\tfrac12h^\top\mathcal C^{-1}h$ subject to $Gh=d$. Interior full row rank and positive definite $\mathcal C$ yield

$$h_*=\mathcal CG^\top(G\mathcal CG^\top)^{-1}d,\qquad\mathcal A_*=d^\top\Sigma_Y^{-1}d.\tag{C.10.15c,d}$$

Proof by Lagrange multipliers: $\mathcal C^{-1}h=G^\top\lambda$, $G\mathcal CG^\top\lambda=d$. This removes unnecessary Brownian energy in unspanned directions. Its rational state dependence is generally more complicated. The endpoints remain unchanged if admissible. Retain the simpler C.6 loading for now; minimum-energy selection is an alternative research direction, not adopted here.

### C.10.15h — Information-optimal derivative observations

An independent scalar measurement $g(\Theta)$ with variance $\sigma_g^2$ contributes $\Delta\mathcal I_g=(\nabla g)(\nabla g)^\top/\sigma_g^2$. Candidates include short options (fast factor/jumps), long options (persistent factor/Q reversion), skew (leverage/Q jump asymmetry), variance swaps (Q integrated variance), historical realized variance (P variance), perpetual basis/funding (contract-specific information). These are hypotheses to test, not established identification. D-optimal design maximizes $\log\det\mathcal I$ or the target profiled log determinant. Correlated measurement errors require joint covariance, not naive additive information.

## C.10.16 — Numerical verification (reported conversation results)

The reported experiment uses C.9's illustrative configuration ($\kappa^P=(3,12)$, $\kappa^Q=(4,15)$, $k=(1.4,0.9)$, $s=(0.02,0.02)$, cross correlations $(0.15,0.10,-0.05,0.08)$). The finite derivative test uses five modes per factor, $z=8i,\omega=0.5,\tau=0.04$ and 120 Laplace nodes, with the density projection fixed for differentiation in $\omega$.

| Test | Absolute discrepancy |
|---|---:|
| $N$ first derivative | $1.89146\times10^{-9}$ |
| $N$ second derivative | $9.15386\times10^{-7}$ |
| Laguerre shape derivative | $2.86046\times10^{-11}$ |
| Finite generator $\omega$ derivative | $7.59785\times10^{-10}$ |
| Tangent propagation vs Fréchet derivative | $8.67362\times10^{-19}$ |
| Second-order spectral tangent | $1.07820\times10^{-8}$ |
| Adjoint vs tangent gradient | $1.73472\times10^{-18}$ |

The reported endpoint residual derivative norm $\|\tfrac12\mathcal R_{\pi,N}\|_F\approx0.18472$ is nonzero even though $U_\pi$ vanishes there. Numerical finite-difference checks can lose precision for second derivatives. These numbers are reproduced from the conversation, not rerun or independently verified here. They do not establish full continuum derivative convergence, all 19 Hessian directions, option Greeks, long-history filter gradients or calibration speed.

## C.10.17 — Implementation architecture

| Calculation | Preferred method |
|---|---|
| Individual Greeks | Forward tangents |
| High-order cumulants | Taylor hierarchy |
| Coefficient derivatives | Explicit differentials |
| Matrix exponentials | Fréchet calculus |
| Scalar calibration loss | Adjoint |
| Curvature | Hessian-vector products |
| Stationary sensitivities | Differentiated linear solve |
| Filter scores | Normalized recursion |
| Identification | Jacobian, covariance, Schur complement |

Proposed modules: `differentiation/{natural_coordinates,coefficient_jacobian,coefficient_hessian,density_derivatives,jump_derivatives,mobius_derivatives,symplectic_derivatives,laguerre_derivatives,tensor_derivatives,tangent_solver,adjoint_solver,taylor_jets}.py`, `statistics/{moments,cumulants,density_information,profiled_information}.py`, `calibration/{likelihood,filter_scores,objective,gradient,hessian_vector,observation_design}.py`, and `instruments/{pricing,greeks,risk_covariance}.py`.

```python
result = transform_engine.evaluate(
    parameters=params,
    arguments=args,
    duration=tau,
    initial_variance=v,
    derivatives={
        "structural": True,
        "return_order": 4,
        "variance_loading_order": 2,
        "density_order": 0,
    },
)
loss, gradient = calibration_engine.value_and_grad(
    parameters=params,
    observations=data,
)
```

Return value, requested gradients/moments and numerical diagnostics, not every derivative by default. These are proposed interfaces. C.11 determines when probabilistic moments and continuum derivatives are admissible. Natural coordinates, fixed local reduced bases and canonical C.6 density allocation are modeling/implementation choices, not consequences of no-arbitrage.
