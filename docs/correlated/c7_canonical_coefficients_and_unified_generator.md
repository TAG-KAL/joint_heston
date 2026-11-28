# Volume C.7 — Canonical Coefficient Functions and Unified Generator

**Scope.** Derive the master exponential functional from C.6, its four canonical coefficient families, the complete weighted generator, its exact affine-reference completion and the first coefficient derivatives.

## C.7.1 — Universal exponential functional

Let $\tau=T-t$ and define

$$I_1=\int_t^T V_{1,s}ds,\quad I_2=\int_t^T V_{2,s}ds,\quad I_\times=\int_t^T\sqrt{V_{1,s}V_{2,s}}ds,\quad I_J=\sum_{t<T_n\le T}Y_n^2.$$

Let $\Delta\ell=\log(Z_T/Z_t)$, $\mathcal I(v)=(v_1,v_2,\sqrt{v_1v_2})^\top$. Define

$$\boxed{\Psi_\tau(z,p,\omega,\gamma,\xi;v)=\mathbb E_v^P\left[e^{z\Delta X+\omega\Delta\ell+p^\top V_T+\int_t^T\gamma^\top\mathcal I(V_s)ds+\xi I_J}\right].}\tag{C.7.1a}$$

The transform arguments $z,p_1,p_2,\omega,\gamma_1,\gamma_2,\gamma_\times,\xi$ are not calibrated parameters. Define $w_\omega=\omega(\omega-1)$ (C.7.1b). The probability endpoints are $\Phi_P=\Psi|_{\omega=0}$ and $\Phi_Q=\Psi|_{\omega=1}$.

For a real functional $A$ and $0\le\omega\le1$, Hölder gives

$$\mathbb E^P[e^AZ^\omega]\le (\mathbb E^P[e^A])^{1-\omega}(\mathbb E^Q[e^A])^\omega.\tag{C.7.1c}$$

Here $Z$ is the conditional future density increment. For complex arguments use absolute domination by their real parts. Outside the guaranteed strip, separate moment checks are needed (C.11).

## C.7.2 — Continuous generator derivation

From C.6.4d and C.6.5,

$$\begin{aligned}
[X,\ell]^{c\prime}&=-\pi_0-a\sqrt{v_1v_2},\\
[V_j,\ell]^{c\prime}&=-\Delta\kappa_jv_j,\\
[\ell]^{c\prime}&=\mathbf u^\top N\mathbf u+\mathcal R_\pi(v).
\end{aligned}\tag{C.7.2a}$$

The continuous potential from Itô's formula for the exponential weight is

$$\mathcal P=z\mu_X^P+\tfrac12z^2\Sigma_{XX}-z\omega(\pi_0+au_1u_2)+\tfrac12w_\omega(\mathbf u^\top N\mathbf u+\mathcal R_\pi)+\gamma^\top\mathcal I(v).$$

Collecting terms,

$$\mathcal P=(m-\omega\pi_0)z+\sum_jc_jv_j+A_\times\sqrt{v_1v_2}+\tfrac12w_\omega\mathcal R_\pi(v).\tag{C.7.2b}$$

The weighted variance drift is $\beta_j-\kappa_j^Pv_j+z\Sigma_{V_jX}-\omega\Delta\kappa_jv_j$.

## C.7.3 — The four canonical coefficient families

**I. Linear drift.**

$$\boxed{b_j(z,\omega)=\eta_j z-\kappa_j^P-\omega\Delta\kappa_j.}\tag{C.7.3a}$$

**II. Diagonal potential.**

$$\boxed{c_j(z,\omega,\gamma_j)=\tfrac12z(z-1)+\tfrac12w_\omega N_{jj}+\gamma_j.}\tag{C.7.3b}$$

**III. Cross potential.**

$$\boxed{A_\times(z,\omega,\gamma_\times)=az(z-\omega)+w_\omega N_{12}+\gamma_\times.}\tag{C.7.3c}$$

**IV. Scalar drift and jumps.** The uncompensated jump exponent is

$$j=(m-\omega\pi_0)z+\int_{\mathbb R}[e^{zy+\xi y^2}h_J(y)^\omega-1-\omega(h_J(y)-1)]\nu^P(dy).$$

Put $A_J=1-2\sigma_J^2\xi$, $B_J=z+\omega\mu_J^Q/\sigma_J^2$. Completing the square in the Gaussian mark integral yields

$$\mathcal J=\frac{\lambda_P^{1-\omega}\lambda_Q^\omega}{\sqrt{A_J}}\exp\left[\frac{\sigma_J^2 B_J^2}{2A_J}-\frac{\omega(\mu_J^Q)^2}{2\sigma_J^2}\right].\tag{C.7.3d}$$

$$\boxed{j=(m-\omega\pi_0)z+\mathcal J-(1-\omega)\lambda_P-\omega\lambda_Q.}\tag{C.7.3e}$$

The Gaussian integration domain is $\operatorname{Re} A_J>0$, with the square-root branch continued consistently from $\xi=0$. Positive intensities use their real logarithms.

At $\omega=0,\xi=0$ the original physical jump exponent is recovered. At $\omega=1,\xi=0$, $j=(r-q-\chi_J^Q)z+\lambda_Q(e^{\mu_J^Qz+\sigma_J^2z^2/2}-1)$.

## C.7.4 — Complete joint operator

Write $\ell_{12}=c_{12}\sigma_2 z$, $\ell_{21}=c_{21}\sigma_1 z$, $d_{12}=b\sigma_1\sigma_2$. Define

$$\begin{aligned}
\mathcal L_4g={}&\sum_j[\alpha_jv_jg_{jj}+(\beta_j+b_jv_j)g_j+c_jv_jg]+jg\\
&+\sqrt{v_1v_2}[A_\times g+\ell_{21}g_1+\ell_{12}g_2+d_{12}g_{12}].
\end{aligned}\tag{C.7.4a}$$

$$\boxed{\mathcal L_{\rm joint}=\mathcal L_4+U_\pi,\qquad U_\pi(v)=\tfrac12w_\omega\mathcal R_\pi(v).}\tag{C.7.4b}$$

The last term acts by multiplication. The master transform solves the backward-duration equation (under the requisite domain/integrability conditions)

$$\partial_\tau h=\mathcal L_{\rm joint}h,\qquad h(0,v)=e^{p^\top v}.\tag{C.7.4c}$$

**Endpoint reduction.** Since $w_0=w_1=0$,

$$\mathcal L_P=\mathcal L_4|_{\omega=0},\qquad\mathcal L_Q=\mathcal L_4|_{\omega=1}.\tag{C.7.4d}$$

The new residual disappears exactly, even with $\pi_0\ne0$. The four coefficient families plus structural diffusion, immigration and cross-leverage coefficients define the generator. They do not alone constitute the entire operator.

## C.7.5 — Separable representation of the density residual

For symmetric $A\in\mathbb R^{2\times2}$ define

$$\mathscr B_A(s;v)=(\mathbf u^\top A\mathbf u)e^{-sv_1}e^{-sv_2}.$$

Using $1/R=\int_0^\infty e^{-sR}ds$ and $1/R^2=\int_0^\infty se^{-sR}ds$,

$$\mathcal R_\pi(v)=2\pi_0\int_0^\infty\mathscr B_M(s;v)ds+\pi_0^2\int_0^\infty s\mathscr B_{H_E}(s;v)ds.\tag{C.7.5a}$$

The integrand is a sum of three separable products:

$$\begin{aligned}\mathscr B_A={}&A_{11}(v_1e^{-sv_1})(e^{-sv_2})+A_{22}(e^{-sv_1})(v_2e^{-sv_2})\\&+2A_{12}(\sqrt{v_1}e^{-sv_1})(\sqrt{v_2}e^{-sv_2}).\end{aligned}$$

A common quadrature with $m$ nodes represents the residual by at most $3m$ separable terms. This is a representation-rank bound, not a propagated-response rank bound.

For the product-gamma computational reference, set $v_1=Rx$, $v_2=R(1-x)$. Near zero the radial density contributes $R^{k_1+k_2-1}dR$. Hence the singular $1/R$ potential has finite polynomial matrix elements precisely if

$$k_1+k_2>1.\tag{C.7.5b}$$

This threshold is for the reference measure, not a general statement about the true correlated stationary law. At or below the threshold use a different domain treatment or controlled operator regularization; do not change the economic drift by silently regularizing the measure-change loading.

## C.7.6 — Exact affine-reference completion

Split $\mathcal L_{\rm joint}=\mathcal L_0+\mathcal E_{\rm corr}+\mathcal E_\pi$, where $\mathcal L_0$ is the diagonal affine operator, and $\mathcal E_\pi=U_\pi$. Its exact scalar reference is

$$h_0=e^{C_0+D_1v_1+D_2v_2},\quad D_j'=\alpha_jD_j^2+b_jD_j+c_j,\quad D_j(0)=p_j,\quad C_0'=j+\sum_j\beta_jD_j,\quad C_0(0)=0.$$

The correlation forcing coefficient is

$$\mathcal K=A_\times+\ell_{21}D_1+\ell_{12}D_2+d_{12}D_1D_2.\tag{C.7.6a}$$

$$\mathcal F(\tau,v)=[\mathcal K(\tau)\sqrt{v_1v_2}+U_\pi(v)]h_0(\tau,v).\tag{C.7.6b}$$

Writing $h=h_0+w$ gives

$$\partial_\tau w=\mathcal L_{\rm joint}w+\mathcal F,\qquad w(0)=0.\tag{C.7.6c}$$

Consequently, under the required domain and integrability hypotheses,

$$h(\tau)=h_0(\tau)+\int_0^\tau e^{(\tau-s)\mathcal L_{\rm joint}}\mathcal F(s)ds.\tag{C.7.6d}$$

This extends original C.5.5a. At endpoints the source has exactly the original rank-one structure $\mathcal K e^{C_0}(\sqrt{v_1}e^{D_1v_1})(\sqrt{v_2}e^{D_2v_2})$. The finite correlated model is not globally affine. C.8 derives its symplectic interior reference; C.9 constructs the spectral response.

## C.7.7 — First analytical derivatives

At fixed structural parameters:

$$\partial_z b_j=\eta_j,\quad\partial_\omega b_j=-\Delta\kappa_j.$$

$$\partial_z c_j=z-\tfrac12,\quad \partial_\omega c_j=(\omega-\tfrac12)N_{jj},\quad \partial_{\gamma_k}c_j=\delta_{jk},\quad \partial_{zz}c_j=1,\quad\partial_{\omega\omega}c_j=N_{jj}.$$

$$\partial_z A_\times=a(2z-\omega),\quad\partial_\omega A_\times=-az+(2\omega-1)N_{12},\quad\partial_{\gamma_\times}A_\times=1.$$

$$\partial_{zz}A_\times=2a,\quad\partial_{z\omega}A_\times=-a,\quad\partial_{\omega\omega}A_\times=2N_{12}.$$

Logarithmic jump derivatives are

$$\begin{aligned}
\partial_z\log\mathcal J&=\sigma_J^2B_J/A_J,\\
\partial_\omega\log\mathcal J&=\log(\lambda_Q/\lambda_P)+\mu_J^QB_J/A_J-(\mu_J^Q)^2/(2\sigma_J^2),\\
\partial_\xi\log\mathcal J&=\sigma_J^2/A_J+\sigma_J^4B_J^2/A_J^2.
\end{aligned}$$

Thus

$$j_z=m-\omega\pi_0+\mathcal J(\log\mathcal J)_z,\quad j_\omega=-\pi_0z+\mathcal J(\log\mathcal J)_\omega+\lambda_P-\lambda_Q,\quad j_\xi=\mathcal J(\log\mathcal J)_\xi.$$

The rational density derivatives are

$$\partial_\omega U_\pi=(\omega-\tfrac12)\mathcal R_\pi,\qquad \partial_{\omega\omega}U_\pi=\mathcal R_\pi.$$

They generally remain nonzero at the probability endpoints. Ordinary endpoint pricing and its purely structural derivatives can skip the density operator; density cumulants generally cannot. See C.10 for the full differential calculus.

## C.7.8 — Canonical endpoint identities

For $p=\gamma=\xi=0$:

| Coefficient | $(z,\omega)=(0,0)$ | $(0,1)$ | $(1,1)$ |
|---|---|---|---|
| $b_j$ | $-\kappa_j^P$ | $-\kappa_j^Q$ | $\eta_j-\kappa_j^Q$ |
| $c_j$ | 0 | 0 | 0 |
| $A_\times$ | 0 | 0 | 0 |
| $j$ | 0 | 0 | $r-q$ |
| $U_\pi$ | 0 | 0 | 0 |

At these points the scalar Riccati exponents and forcing remain zero. With the martingale conditions of C.6,

$$\Psi_\tau(0,0,0,0,0)=1,\quad \Psi_\tau(0,0,1,0,0)=1,\quad\Psi_\tau(1,0,1,0,0)=e^{(r-q)\tau}.\tag{C.7.8a}$$

## C.7.9 — Initial numerical algebra verification

The conversation reported the following illustrative checks using an admissible correlation matrix and 100 variance configurations:

| Check | Maximum absolute residual |
|---|---:|
| Measure-change drift matching and density-energy decomposition | $2.18\times10^{-14}$ |
| Hamiltonian symplectic identity | 0 |
| Endpoint quadratic potentials | 0 |

These are reported algebraic checks only; no simulation, full transform convergence or calibration is established by them. They have not been rerun for this Markdown edition.

## C.7.10 — Canonical engine interface

The coefficient map is $(\Theta,\mathfrak z)\mapsto(b_1,b_2,c_1,c_2,A_\times,j)$, together with the structural generator quantities and optional density residual. Contracts choose arguments rather than create different stochastic engines. C.8 derives analytical matrix propagation, C.9 numerical completion, C.10 differentiation, and C.11 moment and stability checks.
