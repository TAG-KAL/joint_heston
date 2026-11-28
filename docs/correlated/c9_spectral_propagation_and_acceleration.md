# Volume C.9 — Spectral Propagation, Exact Completion and Computational Acceleration

**Scope.** Extend original C.5.11 and C.5.A to the joint P/Q model. Evaluate the exact analytical reference from C.8 and approximate only the operator response where possible. Derive the signed Laguerre matrices, tensor action, rational density projection, finite defects, reduced solvers, stationary balance, observation operators and error controls.

## C.9.1 — Exact reference and response decomposition

Write $\ell_{12}=c_{12}\sigma_2z$, $\ell_{21}=c_{21}\sigma_1z$, $d_{12}=b\sigma_1\sigma_2$. The C.7 operator splits as

$$\mathcal L=\mathcal L_0+\mathcal E_{\rm corr}+\mathcal E_\pi,\tag{C.9.1a}$$

$$\begin{aligned}\mathcal L_0&=\sum_j[\alpha_jv_j\partial_{jj}+(\beta_j+b_jv_j)\partial_j+c_jv_j]+j,\\\mathcal E_{\rm corr}&=\sqrt{v_1v_2}[A_\times+\ell_{21}\partial_1+\ell_{12}\partial_2+d_{12}\partial_{12}],\\\mathcal E_\pi&=U_\pi=\tfrac12\omega(\omega-1)\mathcal R_\pi(v).\end{aligned}$$

With the analytical affine reference $h_0=e^{C_0+D_1v_1+D_2v_2}$ (C.8.3),

$$h=h_0+w,\qquad w'=\mathcal Lw+\mathcal F,\quad w(0)=0,\tag{C.9.1b,c}$$

$$\mathcal F=[\mathcal K(\tau)\sqrt{v_1v_2}+U_\pi]h_0,\qquad\mathcal K=A_\times+\ell_{21}D_1+\ell_{12}D_2+d_{12}D_1D_2.\tag{C.9.1d}$$

$$w(\tau)=\int_0^\tau e^{(\tau-s)\mathcal L}\mathcal F(s)ds.\tag{C.9.1e}$$

This is the original C.5.5a completion extended to the rational density term, with appropriate operator domains and integrability. At $\omega=0,1$, only the rank-one continuum correlation forcing remains. The C.8 symplectic reference is an alternative, not a prerequisite for every transform call.

## C.9.2 — Signed Laguerre spectral basis

### C.9.2a — Reference measure

Use $s_j=s_j^P=\alpha_j/\kappa_j^P$ and $k_j=\beta_j/\alpha_j$, fixed for a given structural model. The computational law is

$$\pi_j(dv)=\frac{v^{k_j-1}e^{-v/s_j}}{\Gamma(k_j)s_j^{k_j}}dv,\quad\pi_{\rm ref}=\pi_1\otimes\pi_2.\tag{C.9.2a}$$

The product law is not in general the correlated stationary law. It supplies reusable coordinates across measures.

### C.9.2b–e — Orthonormal basis and coefficient arrays

$$\ell_{j,n}(v)=(-1)^n\sqrt{\frac{n!}{(k_j)_n}}L_n^{(k_j-1)}(v/s_j),\qquad\langle\ell_{j,m},\ell_{j,n}\rangle_{\pi_j}=\delta_{mn}.\tag{C.9.2b}$$

The first modes are $\ell_{j,0}=1$, $\ell_{j,1}=(v/s_j-k_j)/\sqrt{k_j}$. The tensor basis is $\phi_{mn}=\ell_{1,m}\ell_{2,n}$ (C.9.2c). With $N_1,N_2$ modes,

$$g_N(v)=\sum_{m<N_1,n<N_2}X_{mn}\ell_{1,m}(v_1)\ell_{2,n}(v_2)=\boldsymbol\ell_1(v_1)^\top X\boldsymbol\ell_2(v_2).\tag{C.9.2d,e}$$

## C.9.3 — Single-factor operator matrices

Use rows as testing indices, columns as trial indices. All formulas follow the signed basis of original C.5.11b.

### C.9.3a — Jacobi matrix

$J_{mn}=\langle\ell_m,(v/s)\ell_n\rangle$ has

$$J_{nn}=2n+k,\quad J_{n-1,n}=\sqrt{n(n+k-1)},\quad J_{n+1,n}=\sqrt{(n+1)(n+k)}.\tag{C.9.3a}$$

It is symmetric tridiagonal; multiplication by $v$ is $sJ$.

### C.9.3b — Weighted derivative

$$v\partial_v\ell_n=n\ell_n+\sqrt{n(n+k-1)}\ell_{n-1},$$

so $T_{nn}=n$, $T_{n-1,n}=\sqrt{n(n+k-1)}$ with all other entries zero (C.9.3b).

### C.9.3c — Ordinary derivative

$$D_{mn}=\frac{(-1)^{m+n+1}}s\sqrt{\frac{(k)_m n!}{(k)_n m!}},\quad m<n;\qquad D_{mn}=0\quad(m\ge n).\tag{C.9.3c}$$

This is strictly upper triangular. Here $D$ is a spectral derivative matrix, not the C.8 diffusion matrix or Riccati exponent.

### C.9.3d–e — Square-root multiplication

$$R_{mn}=\langle\ell_m,\sqrt v\ell_n\rangle_\pi=\frac{\sqrt s}{\Gamma(k)}\int_0^\infty x^{k-1/2}e^{-x}\ell_m(sx)\ell_n(sx)dx.\tag{C.9.3d}$$

Generalized Gauss–Laguerre quadrature with exponent $k-1/2$ gives

$$R_{mn}=\frac{\sqrt s}{\Gamma(k)}\sum_qw_q\ell_m(sx_q)\ell_n(sx_q).\tag{C.9.3e}$$

$N$ quadrature nodes integrate all $N$-mode polynomial products exactly in exact arithmetic.

### C.9.3f — Square-root derivative insertion

$$P_{mn}=\langle\ell_m,\sqrt v\partial_v\ell_n\rangle_\pi,\qquad P=RD.\tag{C.9.3f}$$

Differentiation remains in the finite polynomial trial space, so this identity is exact. In contrast $R^2\ne sJ$ generally, due to intermediate projection leakage.

## C.9.4 — Complete joint tensor generator

### C.9.4a — Single-factor reference matrices

The physical CIR generator has eigenvalues $-n\kappa_j^P$ in its Laguerre basis. Thus

$$G_j=\operatorname{diag}(-n\kappa_j^P)+(b_j+\kappa_j^P)T_j+c_js_jJ_j=\operatorname{diag}(-n\kappa_j^P)+(\eta_jz-\omega\Delta\kappa_j)T_j+c_js_jJ_j.\tag{C.9.4a}$$

### C.9.4b–c — Matrix-free tensor action

$$\boxed{\begin{aligned}
\mathcal G_4[X]={}&G_1X+XG_2^\top+jX\\&+A_\times R_1XR_2^\top+\ell_{12}R_1XP_2^\top\\&+\ell_{21}P_1XR_2^\top+d_{12}P_1XP_2^\top.
\end{aligned}}\tag{C.9.4b}$$

$$\mathcal G[X]=\mathcal G_4[X]+\tfrac12\omega(\omega-1)\mathcal R_{\pi,N}[X].\tag{C.9.4c}$$

The last operator is derived below. At endpoints it vanishes, leaving the seven separable terms of the original correlated model.

### C.9.4d — Kronecker representation

Column-major vectorization obeys $\operatorname{vec}(AXB^\top)=(B\otimes A)\operatorname{vec}X$. Therefore

$$\begin{aligned}\mathbf G_4={}&I_{N_2}\otimes G_1+G_2\otimes I_{N_1}+jI\\&+A_\times R_2\otimes R_1+\ell_{12}P_2\otimes R_1+\ell_{21}R_2\otimes P_1+d_{12}P_2\otimes P_1.\end{aligned}\tag{C.9.4d}$$

For equal cutoffs $N$, matrix-free storage is $O(N^2)$ per factor and dense-factor action $O(N^3)$; a dense flattened generator costs $O(N^4)$ storage. At $N=64$ the flattened matrix is $4096\times4096$ (256 MiB in complex128), versus 64 KiB for one coefficient array. Workspaces, factor operators and reduced bases are additional costs.

### C.9.4e–f — Adjoint and trace

For $\mathcal A[X]=qAXB^\top$, its complex Frobenius adjoint is

$$\mathcal A^*[Y]=\overline q A^*Y\overline B.\tag{C.9.4e}$$

Use this for numerical norms and adjoints; forward probability propagation uses the bilinear transpose. For the seven-term sum,

$$\operatorname{tr}\mathbf G_4=\sum_{\ell=1}^7q_\ell\operatorname{tr}(A_\ell)\operatorname{tr}(B_\ell).\tag{C.9.4f}$$

This supplies trace shifting without assembling the flattened matrix.

## C.9.5 — Analytical projection of the affine reference

### C.9.5a–b — General exponential-monomial projection

Define $a_n^{(\delta)}(D)=\langle\ell_n,v^\delta e^{Dv}\rangle_\pi$ (C.9.5a). The signed generating function is

$$\sum_{n\ge0}\sqrt{(k)_n/n!}\ell_n(v)t^n=(1+t)^{-k}\exp[(v/s)t/(1+t)].$$

Multiplying by $v^\delta e^{Dv}$ and performing the gamma integral yields

$$\boxed{\sum_{n\ge0}\sqrt{(k)_n/n!}\,a_n^{(\delta)}(D)t^n=s^\delta\frac{\Gamma(k+\delta)}{\Gamma(k)}\frac{(1+t)^\delta}{(1-sD-sDt)^{k+\delta}}.}\tag{C.9.5b}$$

Finite matrix elements require $k+\delta>0$, $\operatorname{Re}(sD)<1$. Membership in $L^2(\pi)$ requires $k+2\delta>0$, $2\operatorname{Re}(sD)<1$. These are reference-space conditions, distinct from the stochastic moment domain.

### C.9.5c–d — Exponential and fractional-moment projection

$$a_n^{(0)}(D)=(1-sD)^{-k}\sqrt{(k)_n/n!}\left(\frac{sD}{1-sD}\right)^n.\tag{C.9.5c}$$

It can be generated recursively using the ratio $\sqrt{(k+n)/(n+1)}sD/(1-sD)$. The $\delta=1/2$ generating function is

$$\sum_{n\ge0}\sqrt{(k)_n/n!}a_n^{(1/2)}(D)t^n=\sqrt s\frac{\Gamma(k+1/2)}{\Gamma(k)}\frac{(1+t)^{1/2}}{(1-sD-sDt)^{k+1/2}}.\tag{C.9.5d}$$

Use $\delta=1$ for variance-weighted exponential projections.

### C.9.5e — Linear-time recurrence

Let $\rho_D=sD/(1-sD)$, $F(t)=(1+t)^\delta(1-\rho_D t)^{-k-\delta}=\sum f_nt^n$. Its logarithmic derivative is $\delta/(1+t)+(k+\delta)\rho_D/(1-\rho_Dt)$. Coefficient matching gives

$$\begin{aligned}(n+1)f_{n+1}={}&[\delta+(k+\delta)\rho_D-n(1-\rho_D)]f_n\\&+\rho_D(k+n-1)f_{n-1},\quad f_{-1}=0,\ f_0=1.\end{aligned}\tag{C.9.5e}$$

$$a_n^{(\delta)}=s^\delta\frac{\Gamma(k+\delta)}{\Gamma(k)}(1-sD)^{-k-\delta}\sqrt{n!/(k)_n}\,f_n.$$

This requires $O(N)$ operations; numerical stability at large complex tilts/cutoffs needs separate tests.

### C.9.5f–g — Rank-one projections

Let $x_j=(a_n^{(0)}(D_j))_{n<N_j}$ and $r_j=(a_n^{(1/2)}(D_j))_{n<N_j}$. Then

$$H_{0,N}=e^{C_0}x_1x_2^\top,\qquad F_{{\rm corr},N}=\mathcal K e^{C_0}r_1r_2^\top.\tag{C.9.5f,g}$$

The exact projected source is not generally obtained from $R_jx_j$, which discards omitted modes before multiplication.

## C.9.6 — Spectral projection of the rational density potential

Recall $\mathcal R_\pi=2\pi_0\mathbf u^\top M\mathbf u/R+\pi_0^2\mathbf u^\top H_E\mathbf u/R^2$, $R=v_1+v_2$.

### C.9.6a–b — Generalized multiplication matrix

$$B_j^{(\delta)}(t)_{mn}=\langle\ell_{j,m},v^\delta e^{-tv}\ell_{j,n}\rangle_{\pi_j}.\tag{C.9.6a}$$

For $\zeta_j=1+s_jt$,

$$B_j^{(\delta)}(t)_{mn}=\frac{s_j^\delta}{\Gamma(k_j)\zeta_j^{k_j+\delta}}\int_0^\infty x^{k_j+\delta-1}e^{-x}\ell_{j,m}(s_jx/\zeta_j)\ell_{j,n}(s_jx/\zeta_j)dx.\tag{C.9.6b}$$

For real $t\ge0$ and $\delta\ge0$, $N_j$ generalized Gauss–Laguerre nodes suffice for exact finite matrix integration in exact arithmetic. At $t=0$, exponents $0,1/2,1$ yield $I,R_j,s_jJ_j$ respectively.

### C.9.6c–f — Laplace-separated numerator operator

For symmetric $A$, set

$$\begin{aligned}\mathcal B_A(t)[X]={}&A_{11}B_1^{(1)}XB_2^{(0)\top}+A_{22}B_1^{(0)}XB_2^{(1)\top}\\&+2A_{12}B_1^{(1/2)}XB_2^{(1/2)\top}.\end{aligned}\tag{C.9.6c}$$

This is the projection of multiplication by $(\mathbf u^\top A\mathbf u)e^{-tR}$. Hence

$$\mathcal R_{\pi,N}[X]=2\pi_0\int_0^\infty\mathcal B_M(t)[X]dt+\pi_0^2\int_0^\infty t\mathcal B_{H_E}(t)[X]dt.\tag{C.9.6d}$$

Combine the integrands with $A(t)=2\pi_0M+\pi_0^2tH_E$:

$$\mathcal R_{\pi,N}[X]=\int_0^\infty\mathcal B_{A(t)}(t)[X]dt\approx\sum_{q=1}^mw_q\mathcal B_{A(t_q)}(t_q)[X].\tag{C.9.6e,f}$$

The full generator has at most $7+3m$ separable terms, only seven at endpoints, without increasing state dimension.

### C.9.6e — Laplace tail behavior

For fixed finite polynomial indices $B_j^{(\delta)}(t)=O(t^{-k_j-\delta})$. Writing $K_\Sigma=k_1+k_2$ gives the tail estimates

$$\int_T^\infty\mathcal B_M(t)dt=O(T^{-K_\Sigma}),\quad \int_T^\infty t\mathcal B_{H_E}(t)dt=O(T^{1-K_\Sigma}),\quad K_\Sigma>1.\tag{C.9.6g}$$

Constants may depend on cutoff. The singular term converges slowly near $K_\Sigma=1$.

### C.9.6f — Radial-angular projection theorem

In dimensionless product-gamma coordinates $x_j=v_j/s_j$, define $T=x_1+x_2$, $U=x_1/T$. The beta-gamma factorization gives independent $T\sim\Gamma(K_\Sigma,1)$ and $U\sim\mathrm{Beta}(k_1,k_2)$ (C.9.6h). Define

$$d(U)=s_1U+s_2(1-U),\quad \mathbf e(U)=(\sqrt{s_1U},\sqrt{s_2(1-U)})^\top.$$

Then $R=Td(U)$ and $\mathbf u=\sqrt T\mathbf e(U)$. Thus

$$\mathcal R_\pi(T,U)=\frac{2\pi_0\mathbf e^\top M\mathbf e}{d(U)}+\frac{\pi_0^2\mathbf e^\top H_E\mathbf e}{T\,d(U)^2}.\tag{C.9.6i}$$

Use radial Laguerre weights $T^{K_\Sigma-1}e^{-T}$ and $T^{K_\Sigma-2}e^{-T}$, respectively. Angular Gauss–Jacobi weights absorb numerator factors, including $\sqrt{U(1-U)}$ by shifting both beta exponents by $1/2$. The radial polynomial degree is at most $2(N_1+N_2-2)$, so $N_1+N_2-1$ nodes suffice. For equal scales the angular denominator is constant; appropriate Jacobi quadrature integrates the remaining polynomials exactly. Unequal scales require angular numerical quadrature. Use this as an independent small-system reference and Laplace separation for matrix-free production.

### C.9.6g — Integrability and domains

For nonzero $\pi_0$ the singular term has nonvanishing $1/R$ leading behavior. Under the product-gamma reference:

| Property | Condition |
|---|---|
| Finite unregularized polynomial matrix elements | $K_\Sigma>1$ |
| Singular potential in $L^2(\pi_{\rm ref})$ | $K_\Sigma>2$ |
| Joint-origin inaccessibility | Separate C.6/C.11 sufficient conditions |

These follow from radial integrals $\int_0^\varepsilon T^{K_\Sigma-2}dT$ and $\int_0^\varepsilon T^{K_\Sigma-3}dT$. For $1<K_\Sigma\le2$, a finite matrix can exist without a strong $L^2$ forcing; weak/localized treatment is required. On the real density strip, $\tfrac12\omega(\omega-1)\mathcal A(v)\le0$ for the **total** density energy. This sign can support stability. Operator regularization must not silently alter the economic measure-change drift.

## C.9.7 — Exact finite-dimensional defect equations

Let $\Pi_N$ be the tensor polynomial projection, $\mathcal G_N=\Pi_N\mathcal L|_{\mathcal V_N}$. Three finite response formulations must be distinguished.

### C.9.7a — Full Galerkin

$$H_N'=\mathcal G_N[H_N],\quad H_N(0)=\Pi_N e^{p^\top v},\quad H_N(\tau)=e^{\tau\mathcal G_N}H_N(0).\tag{C.9.7a}$$

This is the fixed-cutoff reference for numerical comparisons.

### C.9.7b — Projected continuum response

$$W_{{\rm cont},N}'=\mathcal G_N[W_{{\rm cont},N}]+\Pi_N\mathcal F,\quad W_{{\rm cont},N}(0)=0.\tag{C.9.7b}$$

Reconstruct $h_0+\boldsymbol\ell_1^\top W_{{\rm cont},N}\boldsymbol\ell_2$ with untruncated reference. At decoupling the correction vanishes exactly.

### C.9.7c — Exact finite defect

For $G_{0,N}=\Pi_N h_0$, define

$$F_{{\rm def},N}=\mathcal G_N[G_{0,N}]-G_{0,N}',\qquad W_{{\rm def},N}'=\mathcal G_N[W_{{\rm def},N}]+F_{{\rm def},N}.\tag{C.9.7c}$$

Then $H_N=G_{0,N}+W_{{\rm def},N}$ exactly (C.9.7d), with zero initial response. The difference from the projected continuum source is

$$F_{{\rm def},N}-\Pi_N\mathcal F=-\Pi_N\mathcal L(I-\Pi_N)h_0.\tag{C.9.7e}$$

This follows directly from $\mathcal F=\mathcal Lh_0-h_0'$ and measures reference projection leakage.

### C.9.7d–e — Autonomous finite triangular system

Split $\mathcal G_N=\mathcal G_{0,N}+\mathcal E_N$, and let $g_N'=\mathcal G_{0,N}[g_N]$ with $g_N(0)=H_N(0)$. Then $W_N=H_N-g_N$ satisfies

$$\frac{d}{d\tau}\binom{g_N}{W_N}=\begin{pmatrix}\mathcal G_{0,N}&0\\\mathcal E_N&\mathcal G_N\end{pmatrix}\binom{g_N}{W_N},\qquad W_N(0)=0.\tag{C.9.7f,g}$$

One augmented exponential action gives the finite response, as in original C.5.A.2. Replacing its finite independent reference with the exact analytical one returns

$$\widehat h=h_0+\boldsymbol\ell_1^\top W_N\boldsymbol\ell_2.\tag{C.9.7h}$$

This preserves the exact independent limit but generally differs from the full finite Galerkin reconstruction by reference leakage. Keep full Galerkin as the fallback/reference; test continuum response, exact finite defect, triangular response and symplectic-reference completion separately.

## C.9.8 — Exponential propagation and time integration

### C.9.8a — Autonomous response

$$W_N(t+\Delta)=e^{\Delta\mathcal G_N}W_N(t)+\int_0^\Delta e^{(\Delta-s)\mathcal G_N}F_N(t+s)ds.\tag{C.9.8a}$$

Use matrix-free exponential actions (Krylov or scaling/Taylor). For the nonautonomous continuum source, integrate the forcing explicitly.

### C.9.8b — Exponential integrators

$$\varphi_r(Z)=\int_0^1e^{(1-s)Z}\frac{s^{r-1}}{(r-1)!}ds,\quad r\ge1.\tag{C.9.8b}$$

$\varphi_1=(e^Z-I)/Z$, $\varphi_{r+1}=(\varphi_r-I/r!)/Z$ denote entire matrix functions, not explicit inverses. Taylor expansion of the source yields

$$W_N(t+\Delta)\approx e^{\Delta\mathcal G_N}W_N(t)+\sum_{r=0}^{m-1}\Delta^{r+1}\varphi_{r+1}(\Delta\mathcal G_N)F_N^{(r)}(t).\tag{C.9.8c}$$

### C.9.8c — Gauss quadrature alternative

$$W_N(\tau)\approx\sum_{q=1}^mw_q e^{(\tau-s_q)\mathcal G_N}F_N(s_q).\tag{C.9.8d}$$

Use adaptive panels when long maturities or complex tilts demand them. Each endpoint continuum correlation source is rank one at every node.

### C.9.8d — Extract scalar jump factor

If $\mathcal G_N=\widetilde{\mathcal G}_N+jI$, then $e^{\tau\mathcal G_N}=e^{\tau j}e^{\tau\widetilde{\mathcal G}_N}$. Across schedules multiply by $e^{\sum_r j_r\Delta t_r}$. When factoring it out of the response, factor the source consistently; do not double count drift/jumps. Jump parameters may still enter other coefficients indirectly.

## C.9.9 — Low-rank spectral compression

### C.9.9a–c — Reduced tensor generator

Represent $W_N\approx UZV^\top$ with real orthonormal bases $U\in\mathbb R^{N_1\times r_1}$, $V\in\mathbb R^{N_2\times r_2}$ and complex $Z$ (C.9.9a). For a term $AXB^\top$,

$$U^\top[A(UZV^\top)B^\top]V=\widehat A Z\widehat B^\top,\qquad\widehat A=U^\top AU,\quad\widehat B=V^\top BV.\tag{C.9.9b}$$

Every separable term survives reduction, including the Laplace-separated density operator:

$$\begin{aligned}\widehat{\mathcal G}_4[Z]={}&\widehat G_1 Z+Z\widehat G_2^\top+jZ\\&+A_\times\widehat R_1 Z\widehat R_2^\top+\ell_{12}\widehat R_1 Z\widehat P_2^\top+\ell_{21}\widehat P_1 Z\widehat R_2^\top+d_{12}\widehat P_1 Z\widehat P_2^\top.\end{aligned}\tag{C.9.9c}$$

Add $\tfrac12\omega(\omega-1)\widehat{\mathcal R}_{\pi,N}$ by projecting each factor matrix.

### C.9.9d — Direct compression of exact sources

$$\widehat F_{{\rm corr},N}=\mathcal K e^{C_0}(U^\top r_1)(V^\top r_2)^\top.\tag{C.9.9d}$$

For symmetric $A$, define

$$\begin{aligned}\mathcal S_A(t)={}&A_{11}a_1^{(1)}(D_1-t)a_2^{(0)}(D_2-t)^\top\\&+A_{22}a_1^{(0)}(D_1-t)a_2^{(1)}(D_2-t)^\top\\&+2A_{12}a_1^{(1/2)}(D_1-t)a_2^{(1/2)}(D_2-t)^\top.\end{aligned}$$

Then

$$\Pi_N[\mathcal R_\pi h_0]=e^{C_0}\int_0^\infty\mathcal S_{A(t)}(t)dt,\qquad A(t)=2\pi_0M+\pi_0^2tH_E.\tag{C.9.9e}$$

This avoids truncating the reference before applying the multiplication operator.

### C.9.9e — Offline bases

Collect response and reference snapshots across Fourier frequencies, durations, P/Q and intermediate density arguments, terminal loadings, integrated variance/funding weights and representative admissible structural parameters. Assemble left and right unfoldings of real and imaginary parts; compute SVDs and retain orthonormal directions, explicitly including the constant mode. Training should represent the evolving propagation, not only terminal scalar outputs.

### C.9.9f–g — Reduced triangular system and complexity

$$\frac{d}{d\tau}\binom{Z_0}{Z_w}=\begin{pmatrix}\widehat{\mathcal G}_0&0\\\widehat{\mathcal E}&\widehat{\mathcal G}\end{pmatrix}\binom{Z_0}{Z_w}.\tag{C.9.9f}$$

$$\widehat h=h_0+(U^\top\boldsymbol\ell_1)^\top Z_w(V^\top\boldsymbol\ell_2).$$

| Quantity | Full equal cutoff $N$ | Equal reduced rank $r$ |
|---|---:|---:|
| Coefficients | $N^2$ | $r^2$ |
| Dense-factor action | $O(N^3)$ | $O(r^3)$ |
| Dense flattened operator | $O(N^4)$ | $O(r^4)$ |
| Hamiltonian | 4 × 4 | 4 × 4 |

At $N=64,r=8$, 4096 coefficients reduce to 64 (64× count reduction); the theoretical dense-factor arithmetic ratio is 512×. Neither is a measured wall-clock speedup. Offline setup, projection, quadrature and solver work remain.

### C.9.9h — Adaptive low rank

For $W_N=UV^\top$, each term maps to $(A_iU)(B_iV)^\top$. Concatenate factor blocks (absorbing scalar weights) and recompress by QR and small SVD. The optimal instantaneous rank-$r$ Frobenius truncation error is

$$\varepsilon_{\rm SVD}=\sqrt{\sum_{j>r}\sigma_j^2}.\tag{C.9.9g}$$

It is not a cumulative evolution certificate. Rank-one forcing can generate higher-rank responses. Use nested ranks and a residual/error budget rather than fixing a universal rank.

## C.9.10 — Direct stationary distribution calculation

### C.9.10a–b — Measure-specific marginals and generator

Under $M\in\{P,Q\}$, $V_j\sim\Gamma(k_j,s_j^M)$ at stationarity, $s_j^M=\alpha_j/\kappa_j^M$. For stationary solves use the corresponding scale, then transform to the common physical basis if needed. The autonomous generator is

$$\mathcal L_V^M=\sum_j[\alpha_jv_j\partial_{jj}+(\beta_j-\kappa_j^Mv_j)\partial_j]+d_{12}\sqrt{v_1v_2}\partial_{12}.$$

Only $b$ affects this autonomous dependence at fixed CIR parameters; $a,c_{12},c_{21}$ do not.

### C.9.10c–d — Mixed-mode balance

$$P_{mn}^M=\mathbb E_{\pi^M}[\ell_{1,m}^M(V_1)\ell_{2,n}^M(V_2)],\qquad \Lambda_{mn}^M=m\kappa_1^M+n\kappa_2^M.\tag{C.9.10a}$$

Finite stationary balance by duality is

$$0=-\Lambda^M\odot P^M+d_{12}(P_1^M)^\top P^M P_2^M.\tag{C.9.10b}$$

Here $P_j^M$ are derivative-insertion matrices, not stationary arrays. The marginal constraints are $P_{00}^M=1$, $P_{m0}^M=P_{0n}^M=0$ for positive indices (C.9.10c). Write $P^M=e_0e_0^\top+Q^M$ with $Q^M$ mixed-only, and define

$$\mathscr B_M[Q]_{mn}=\frac{[(P_1^M)^\top QP_2^M]_{mn}}{m\kappa_1^M+n\kappa_2^M},\quad m,n\ge1.$$

$$\boxed{(I-d_{12}\mathscr B_M)Q^M=d_{12}\mathscr B_M[e_0e_0^\top].}\tag{C.9.10d}$$

Solve with matrix-free GMRES rather than a long pre-history. This generalizes C.5.A.1. The equation is a finite truncation, not an exact solution of the infinite moment system.

### C.9.10e — Stationary covariance check

Apply $\mathcal L_V^M$ to $v_1v_2$, take stationary expectation and use $\beta_j=\kappa_j^M\theta_j^M$:

$$\operatorname{Cov}_{\pi^M}(V_1,V_2)=\frac{b\sigma_1\sigma_2}{\kappa_1^M+\kappa_2^M}\mathbb E_{\pi^M}[\sqrt{V_1V_2}].\tag{C.9.10e}$$

The covariance has the sign of $b$.

### C.9.10f — Stationary contraction

For a coefficient array $H_N$, $\Psi_{\pi,N}=\sum_{mn}P_{mn}H_{mn}$, a bilinear pairing without complex conjugation. If $W=UZV^\top$, the response contraction is $\sum_{ab}(U^\top PV)_{ab}Z_{ab}$ (C.9.10f). The analytical affine reference must also be averaged under the true correlated stationary law, not the product of its gamma marginals.

## C.9.11 — Conditional filtering and chronological composition

### C.9.11a–c — Backward and forward transition

With $\mathbf T_\tau(z)=e^{\tau\mathbf G_z^P}$, payoff coefficients propagate backward as $f\mapsto\mathbf T_\tau(z)f$. Posterior basis moments propagate by the bilinear transpose:

$$p_{t+\tau}^-=\mathbf T_\tau(0)^\top p_t.\tag{C.9.11a}$$

The return observation operator and update are

$$\mathbf A_r=\frac1{2\pi}\int_{\mathbb R}e^{-iur}\mathbf T_\tau(iu)du,\tag{C.9.11b}$$

$$\widetilde p=\mathbf A_r^\top p_t,\quad Z_r=e_{00}^\top\widetilde p,\quad p_{t+\tau}=\widetilde p/Z_r.\tag{C.9.11c}$$

This is the finite version of original Volume V. Normalized polynomial moments do not automatically define a positive posterior; monitor positivity and predictive densities. A joint observation model is reserved for E.1.

### C.9.11d — Intermediate insertions

The exact finite composition for two segments and an intermediate multiplier is $\mathbf T_{\Delta_1}(z_1)\mathbf M_f\mathbf T_{\Delta_2}(z_2)$. For $f=e^{q_1v_1+q_2v_2}$, $\mathbf M_f=B_2^{(0)}(-q_2)\otimes B_1^{(0)}(-q_1)$ on its integration domain (extend the integral analytically to admissible complex arguments). For $f=\sqrt{v_1v_2}$, $\mathbf M_f=R_2\otimes R_1$. This supports multi-time funding moments and discrete variance calculations. Projecting each interval before composition is not generally equivalent to projecting the full composition.

## C.9.12 — Numerical error controls

### C.9.12a — Separate the errors

The organizational budget is $\varepsilon_{\rm total}\lesssim\varepsilon_{\rm spectral}+\varepsilon_{\rm rank}+\varepsilon_{\rm propagation}+\varepsilon_{\rm quadrature}+\varepsilon_{\rm density}+\varepsilon_{\rm stationary}+\varepsilon_{\rm reference}$. It becomes rigorous only with compatible norms and justified bounds. Use nested cutoffs/ranks, propagation residuals, quadrature refinement, independent density projections, stationary-balance checks and reference chart/branch checks.

### C.9.12b — Finite-response residual theorem

For $W_N'=\mathcal G_N[W_N]+F_N$, define $r_N=\widehat W_N'-\mathcal G_N[\widehat W_N]-F_N$. The error evolves as $e_N'=\mathcal G_N[e_N]-r_N$. With $\mu_N=\lambda_{\max}((\mathbf G_N+\mathbf G_N^*)/2)$,

$$\|e_N(\tau)\|_F\le e^{\mu_N\tau}\|e_N(0)\|_F+\int_0^\tau e^{\mu_N(\tau-s)}\|r_N(s)\|_Fds.\tag{C.9.12c}$$

Include propagated jump norms for instantaneous compression changes. This is the finite-dimensional certificate in original C.5.11d.

### C.9.12c — Reduced-subspace residual

Let $\mathscr U=V\otimes U$. A fixed reduced solution $z'=\mathscr U^*\mathbf G_N\mathscr U z+\mathscr U^*f_N$ lifts to $\widehat w=\mathscr U z$. Its residual is

$$r_N=(\mathscr U\mathscr U^*-I)(\mathbf G_N\mathscr Uz+f_N).\tag{C.9.12d}$$

It quantifies unresolved directions and can trigger rank increases or retraining.

### C.9.12d–e — Conditional and stationary error

$$|e_h(v)|\le\|\boldsymbol\ell_1(v_1)\|_2\|\boldsymbol\ell_2(v_2)\|_2\|e_N\|_F,\tag{C.9.12e}$$

$$|\langle P_N,e_N\rangle_{\rm bilinear}|\le\|P_N\|_F\|e_N\|_F.\tag{C.9.12f}$$

The latter gains an additional term $\|\Delta P_N\|_F\|\widehat H_N\|_F$ if the stationary moments are approximate. Conditional evaluation can be less accurate than stationary averaging even at the same coefficient error.

### C.9.12f — Continuum convergence is separate

Finite residual bounds do not prove convergence as $N\to\infty$. Unbounded operator domains, CIR boundaries, the rational singularity, real and complex tilts, uniform semigroup bounds and suitable trial spaces must be addressed. C.11 supplies restricted weighted stability bounds, not a general singular Galerkin convergence proof.

## C.9.13 — Initial numerical verification (reported conversation results)

The following results are retained from the conversation; they were not rerun for this export. They are illustrative finite-system tests, not calibrated data or certified continuum errors.

### C.9.13a — Configuration

| Parameter | Factor 1 | Factor 2 |
|---|---:|---:|
| $\kappa^P$ | 3 | 12 |
| $\kappa^Q$ | 4 | 15 |
| $k$ | 1.4 | 0.9 |
| $s^P$ | 0.02 | 0.02 |
| $\sigma$ | 0.346410 | 0.692820 |
| $\rho$ | -0.55 | -0.45 |

$(a,b,c_{12},c_{21})=(0.15,0.10,-0.05,0.08)$, $m=0.08,r=0.04,q=0.01$, $\lambda_P=0.5,\lambda_Q=0.8,\mu_J^Q=-0.05,\sigma_J=0.12$. Reported $\lambda_{\min}(\mathcal C)\approx0.3462$, $\pi_0\approx0.0164824$; $K_\Sigma=2.3$.

### C.9.13b — Projection tests

| Verification | Discrepancy |
|---|---:|
| Factor 1 fractional projection, 24 modes | $9.18\times10^{-16}$ |
| Factor 2 fractional projection, 24 modes | $1.20\times10^{-15}$ |
| Finite triangular response vs full propagation | $1.97\times10^{-13}$ |

### C.9.13c — Density projection

Maximum entrywise difference of the Laplace projection relative to radial-angular projection, equal scales:

| Modes/factor | 64 Laplace nodes | 128 nodes |
|---:|---:|---:|
| 4 | $1.41\times10^{-7}$ | $2.35\times10^{-8}$ |
| 8 | $1.89\times10^{-7}$ | $3.15\times10^{-8}$ |

Reported radial-angular symmetry residual was about $10^{-17}$ in Frobenius norm. No uniform conclusion for unequal scales or near-threshold shapes follows.

### C.9.13d — Full joint spectral propagation

At $z=8i,\tau=0.04,p=\gamma=\xi=0$, averaged against the computational product-gamma law (not the true correlated stationary distribution):

| Cutoff | Real part P | Real part $\omega=0.5$ | Real part Q |
|---:|---:|---:|---:|
| 8 | 0.929825192 | 0.924402078 | 0.926252944 |
| 12 | 0.929824808 | 0.924401599 | 0.926252539 |
| 16 | 0.929824666 | 0.924401398 | 0.926252389 |
| 24 | 0.929824561 | 0.924401225 | 0.926252278 |

Full complex cutoff differences, $N=16\to24$:

| Transform | Product-gamma average | Conditional at physical long-run variances |
|---|---:|---:|
| P | $1.07\times10^{-7}$ | $1.20\times10^{-5}$ |
| Intermediate density | $1.72\times10^{-7}$ | $9.01\times10^{-6}$ |
| Q | $1.11\times10^{-7}$ | $1.07\times10^{-5}$ |

These finite differences highlight the need for independent conditional pricing convergence tests.

### C.9.13e — Stationary GMRES

| Cutoff | Balance residual | First mixed moment $P_{11}$ |
|---:|---:|---:|
| 8 | $1.20\times10^{-12}$ | 0.06529846 |
| 16 | $6.95\times10^{-12}$ | 0.06530633 |
| 24 | $1.03\times10^{-12}$ | 0.06530766 |

Small linear-system residual does not remove spectral truncation error.

### C.9.13f — Reduced propagation

Reported training at $N=24$ used P/Q endpoints, frequencies 4 and 12, duration 0.03. Held-out testing used frequency 8 and duration 0.04, including an intermediate density argument not in training.

| Rank | Q scalar error | Intermediate scalar error | Q relative coefficient error | Intermediate relative coefficient error |
|---:|---:|---:|---:|---:|
| 4 | $8.47\times10^{-8}$ | $2.67\times10^{-7}$ | 0.0939% | 0.2436% |
| 8 | $4.48\times10^{-10}$ | $3.10\times10^{-9}$ | 0.0103% | 0.0165% |
| 12 | $5.22\times10^{-13}$ | $3.63\times10^{-12}$ | 0.00106% | 0.00215% |

Reference is the full finite $N=24$ response. No joint wall-clock benchmark was performed in these reported tests.

### C.9.13g — Existing C.5.A.5 physical-model benchmarks

| Rank | Median online speedup | Worst CF discrepancy vs finite $N=64$ |
|---:|---:|---:|
| 4 | 205× | $3.07\times10^{-5}$ |
| 6 | 194× | $1.08\times10^{-6}$ |
| 8 | 91× | $1.00\times10^{-7}$ |
| 10 | 15× | $6.67\times10^{-8}$ |
| 12 | 13× | $9.20\times10^{-9}$ |
| 16 | 8.5× | $2.96\times10^{-10}$ |

These are from the supplied C.5.A acceleration manuscript, not new joint-model speedups. A matched-accuracy joint calibration benchmark remains open.

## C.9.14 — Production implementation architecture

The proposed modules are `model/coefficients.py`, `analytical/{mobius,symplectic,normalization}.py`, `spectral/{laguerre,operators,projections,density_potential,tensor_generator,stationary}.py`, `solvers/{full_galerkin,continuum_response,finite_defect,triangular_response,reduced_basis,low_rank,error_control}.py` and `engine/{transform,schedules,filtering}.py`.

```python
def generator_action(X, c, op):
    Y = c.G1 @ X + X @ c.G2.T + c.j * X
    Y += c.A_cross * (op.R1 @ X @ op.R2.T)
    Y += c.ell12 * (op.R1 @ X @ op.P2.T)
    Y += c.ell21 * (op.P1 @ X @ op.R2.T)
    Y += c.d12 * (op.P1 @ X @ op.P2.T)
    weight = 0.5 * c.omega * (c.omega - 1)
    if weight != 0:
        Y += weight * density_action(X)
    return Y
```

The transform pipeline builds coefficients, checks domains, evaluates the exact reference, skips identically zero corrections, attempts a reduced response with error checks, falls back to the full response, and reconstructs the conditional value. Cache $J,T$ by shape/cutoff, $D,R,P$ by shape/scale/cutoff, stationary arrays by CIR parameters and $b$, density factors by shape/scale/nodes, numerator coefficients by measure change and correlation, reduced bases by their training domain, and propagators by coefficients/duration. Structural calibration may incur rebuilding and retraining costs.

**Status.** Analytical projection and tensor formulas, rational separation, finite defects and sensitivity-ready propagation are established at the algebraic level. General spectral convergence, difficult boundary shapes, unequal-scale density projections, long real tilts, symplectic-reference compression advantages and joint wall-clock performance remain open. C.10 differentiates these numerical operators; C.11 establishes domain conditions.
