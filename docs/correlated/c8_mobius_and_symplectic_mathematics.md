# Volume C.8 — Generalized Möbius and Symplectic Mathematics

**Scope.** Derive the analytical matrix machinery of C.6–C.7: scalar Riccati linearization, coupled symplectic interior reference, normalization, chronological composition, sensitivities, exact completion and analytical limits. This extends original C.5.1–C.5.5 using positive backward duration and the original driver and block conventions.

## C.8.1 — Canonical mathematical inputs

For $\mathfrak z=(z,p,\omega,\gamma,\xi)$, retain the C.7 coefficient families

$$\begin{aligned}
b_j&=\eta_jz-\kappa_j^P-\omega\Delta\kappa_j,\\
c_j&=\tfrac12z(z-1)+\tfrac12\omega(\omega-1)N_{jj}+\gamma_j,\\
A_\times&=az(z-\omega)+\omega(\omega-1)N_{12}+\gamma_\times,\\
j&=(m-\omega\pi_0)z+\mathcal J-(1-\omega)\lambda_P-\omega\lambda_Q.
\end{aligned}\tag{C.8.1a}$$

Let $\ell_{12}=c_{12}\sigma_2z$, $\ell_{21}=c_{21}\sigma_1z$, $d_{12}=b\sigma_1\sigma_2$ (C.8.1b) and $U_\pi=\tfrac12\omega(\omega-1)\mathcal R_\pi$. The full weighted operator is

$$\begin{aligned}
\mathcal Lg={}&\sum_j[\alpha_jv_jg_{jj}+(\beta_j+b_jv_j)g_j+c_jv_jg]+jg\\
&+\sqrt{v_1v_2}[A_\times g+\ell_{21}g_1+\ell_{12}g_2+d_{12}g_{12}]+U_\pi g.
\end{aligned}\tag{C.8.1c}$$

Distinguish the exact scalar affine reference $h_0$, the coupled symplectic interior reference $g$, and the completed transform $h$ (C.8.1d). Neither reference is generally the full correlated transform.

## C.8.2 — Exact scalar Möbius propagators

### C.8.2a — Scalar Riccati equation

Removing the cross and rational potentials gives $h_0=e^{C_0+D_1v_1+D_2v_2}$ with

$$D_j'=\alpha_jD_j^2+b_jD_j+c_j,\qquad D_j(0)=p_j,\tag{C.8.2a}$$

$$C_0'=j+\beta_1D_1+\beta_2D_2,\qquad C_0(0)=0.\tag{C.8.2b}$$

### C.8.2b — Linearization theorem

Set

$$\mathsf A_j=\begin{pmatrix}b_j&c_j\\-\alpha_j&0\end{pmatrix},\qquad \binom{x_j'}{y_j'}=\mathsf A_j\binom{x_j}{y_j},\qquad \binom{x_j(0)}{y_j(0)}=\binom{p_j}{1}.$$

Where $y_j\ne0$, differentiating $D_j=x_j/y_j$ yields exactly the scalar Riccati equation. Define

$$\mathsf M_j(\tau)=e^{\tau\mathsf A_j}=\begin{pmatrix}A_j&B_j\\L_j&F_j\end{pmatrix}.$$

$$\boxed{D_j(\tau)=\frac{A_jp_j+B_j}{L_jp_j+F_j}.}\tag{C.8.2c}$$

### C.8.2c — Elementary closed form

Let $\delta_j^2=b_j^2-4\alpha_jc_j$, $\widehat{\mathsf A}_j=\mathsf A_j-b_jI/2$. Direct multiplication gives $\widehat{\mathsf A}_j^2=\delta_j^2I/4$. Splitting the matrix exponential into even and odd powers gives

$$\mathsf M_j=e^{b_j\tau/2}\left[\cosh(\delta_j\tau/2)I+\frac{2\sinh(\delta_j\tau/2)}{\delta_j}\widehat{\mathsf A}_j\right].\tag{C.8.2d}$$

With $C_j^*=\cosh(\delta_j\tau/2)$, $S_j^*=2\sinh(\delta_j\tau/2)/\delta_j$,

$$\begin{aligned}
A_j&=e^{b_j\tau/2}(C_j^*+b_jS_j^*/2),&B_j&=e^{b_j\tau/2}c_jS_j^*,\\
L_j&=-e^{b_j\tau/2}\alpha_jS_j^*,&F_j&=e^{b_j\tau/2}(C_j^*-b_jS_j^*/2).
\end{aligned}\tag{C.8.2e}$$

The limit $S_j^*\to\tau$ at $\delta_j=0$ is removable. The result is invariant under the sign of the discriminant square root. Scaled exponential expressions are preferable for extreme complex arguments.

### C.8.2d — Determinant identity

$$\det\mathsf M_j=A_jF_j-B_jL_j=e^{b_j\tau}.\tag{C.8.2f}$$

The trace-normalized propagator $\widehat{\mathsf M}_j=e^{-b_j\tau/2}\mathsf M_j$ has determinant one and belongs to $SL(2,\mathbb C)=Sp(2,\mathbb C)$.

## C.8.3 — Scalar normalization and elimination of integrals

Since $y_j'=-\alpha_jx_j$,

$$\int_0^\tau D_j(s)ds=-\frac{1}{\alpha_j}\log y_j(\tau)=-\frac1{\alpha_j}\log(L_jp_j+F_j).\tag{C.8.3a,b}$$

Use a logarithm continuously followed from $y_j(0)=1$. With $k_j=\beta_j/\alpha_j$,

$$C_0(\tau)=\tau j-\sum_jk_j\log(L_jp_j+F_j).\tag{C.8.3c}$$

$$\boxed{h_0(\tau,v)=e^{\tau j}\prod_{j=1}^2\frac{e^{v_j(A_jp_j+B_j)/(L_jp_j+F_j)}}{(L_jp_j+F_j)^{k_j}}.}\tag{C.8.3d}$$

No time quadrature is needed for constant coefficients. The trace-free gauge preserves the quotient but not normalization:

$$C_0=\tau j-\sum_jk_j[\log\widehat y_j+b_j\tau/2],\quad\widehat y_j=\widehat L_jp_j+\widehat F_j.\tag{C.8.3e}$$

## C.8.4 — Coupled matrix Riccati equations

In square-root coordinates $\mathbf u=(\sqrt{v_1},\sqrt{v_2})^\top$, define

$$D=\tfrac14\begin{pmatrix}\sigma_1^2&d_{12}\\d_{12}&\sigma_2^2\end{pmatrix},\quad K=\tfrac12\begin{pmatrix}b_1&\ell_{21}\\\ell_{12}&b_2\end{pmatrix},\quad \mathsf Q=\begin{pmatrix}c_1&A_\times/2\\A_\times/2&c_2\end{pmatrix}.\tag{C.8.4a--c}$$

On the open quadrant,

$$\mathcal L=\tfrac12D:\nabla^2+(K\mathbf u)\cdot\nabla+\mathbf u^\top\mathsf Q\mathbf u+j+\sum_j\frac{d_j}{u_j}\partial_{u_j}+U_\pi,\qquad d_j=\frac{(2k_j-1)\sigma_j^2}{8}.$$

Use the exponential-quadratic reference

$$g=e^{A_0+\mathbf u^\top\mathsf S\mathbf u},\qquad \mathsf S=\begin{pmatrix}B_1&C_\times/2\\C_\times/2&B_2\end{pmatrix},\quad \mathsf S(0)=\operatorname{diag}(p_1,p_2).$$

The gradient and Hessian ratios are $\nabla g/g=2\mathsf S\mathbf u$, $\nabla^2g/g=2\mathsf S+4\mathsf S\mathbf u\mathbf u^\top\mathsf S$. Matching the quadratic and scalar contributions yields

$$\boxed{\mathsf S'=\mathsf Q+K^\top\mathsf S+\mathsf SK+2\mathsf SD\mathsf S.}\tag{C.8.4d}$$

$$A_0'=j+\beta_1B_1+\beta_2B_2+\tfrac14d_{12}C_\times,\qquad A_0(0)=0.\tag{C.8.4e}$$

Expanded equations, useful for independent ODE tests:

$$\begin{aligned}
B_1'&=\alpha_1B_1^2+b_1B_1+c_1+\tfrac12d_{12}B_1C_\times+\tfrac18\sigma_2^2C_\times^2+\tfrac12\ell_{12}C_\times,\\
B_2'&=\alpha_2B_2^2+b_2B_2+c_2+\tfrac12d_{12}B_2C_\times+\tfrac18\sigma_1^2C_\times^2+\tfrac12\ell_{21}C_\times,\\
C_\times'&=A_\times+\ell_{21}B_1+\ell_{12}B_2+d_{12}B_1B_2\\
&\quad+\tfrac12(\sigma_1^2B_1+\sigma_2^2B_2)C_\times+\tfrac14d_{12}C_\times^2+\tfrac12(b_1+b_2)C_\times.
\end{aligned}\tag{C.8.4f}$$

## C.8.5 — Symplectic Hamiltonian construction

### C.8.5a — Grouped coordinates

$$\mathsf H=\begin{pmatrix}K^\top&\mathsf Q\\-2D&-K\end{pmatrix},\qquad \mathsf J=\begin{pmatrix}0&I_2\\-I_2&0\end{pmatrix}.\tag{C.8.5a}$$

The matrix $\mathsf J\mathsf H$ is symmetric since $D$ and $\mathsf Q$ are symmetric. Therefore $\mathsf H^\top\mathsf J+\mathsf J\mathsf H=0$, i.e. $\mathsf H\in\mathfrak{sp}(4,\mathbb C)$.

### C.8.5b–c — Interleaved three-block representation

Reorder $(x_1,x_2,y_1,y_2)$ to $(x_1,y_1,x_2,y_2)$ and use $J_2=\begin{pmatrix}0&1\\-1&0\end{pmatrix}$. Then

$$\boxed{\mathsf H_{\rm int}=\begin{pmatrix}\widehat{\mathsf A}_1&R_{12}\\J_2R_{12}^\top J_2&\widehat{\mathsf A}_2\end{pmatrix},\quad\widehat{\mathsf A}_j=\begin{pmatrix}b_j/2&c_j\\-\alpha_j&-b_j/2\end{pmatrix}.}\tag{C.8.5b}$$

$$R_{12}=\tfrac12\begin{pmatrix}\ell_{12}&A_\times\\-d_{12}&-\ell_{21}\end{pmatrix},\qquad R_{21}=\tfrac12\begin{pmatrix}\ell_{21}&A_\times\\-d_{12}&-\ell_{12}\end{pmatrix}.\tag{C.8.5c}$$

The reverse block is determined by the symplectic identity, not independently calibrated. The algebraic dimension is $3+3+4=10$, not ten new free financial parameters. This preserves original C.5.2b.

### C.8.5d — Propagator identities

For $\mathsf M=e^{\tau\mathsf H}$, differentiation of $\mathsf M^\top\mathsf J\mathsf M$ gives zero. Its initial value is $\mathsf J$. Thus

$$\mathsf M^\top\mathsf J\mathsf M=\mathsf J,\quad\det\mathsf M=1,\quad\mathsf M^{-1}=-\mathsf J\mathsf M^\top\mathsf J.\tag{C.8.5d}$$

Writing $\mathsf M=\begin{pmatrix}E&F\\G&L_H\end{pmatrix}$ in grouped order,

$$E^\top G=G^\top E,\quad F^\top L_H=L_H^\top F,\quad E^\top L_H-G^\top F=I_2.\tag{C.8.5e}$$

These are ordinary transposes, not Hermitian adjoints.

## C.8.6 — Generalized matrix Möbius action

### C.8.6a–b — Linearization

Let $\binom{X'}{Y'}=\mathsf H\binom{X}{Y}$, $X(0)=\mathsf S_0$, $Y(0)=I$. Then $X'=K^\top X+\mathsf QY$, $Y'=-2DX-KY$. Differentiating $XY^{-1}$ recovers C.8.4d. Hence

$$\boxed{\mathsf S=XY^{-1}=(E\mathsf S_0+F)(G\mathsf S_0+L_H)^{-1}.}\tag{C.8.6a,b}$$

Use linear solves rather than forming the inverse explicitly. A singular $Y$ is a reference-chart failure, not automatically full-model moment explosion.

### C.8.6c — Symmetry

If $\mathsf S_0^\top=\mathsf S_0$, the initial columns span a Lagrangian subspace. Symplectic propagation preserves $X^\top Y=Y^\top X$. Thus $(XY^{-1})^\top=XY^{-1}$ and only three independent quadratic exponents remain.

### C.8.6d — Composition theorem

Define $\mathfrak M_M(S)=(ES+F)(GS+L_H)^{-1}$. Direct substitution and block multiplication give

$$\mathfrak M_{M_1}\circ\mathfrak M_{M_2}=\mathfrak M_{M_1M_2}.\tag{C.8.6d}$$

This is valid wherever the intermediate quotients are defined.

## C.8.7 — Determinant normalization

From $Y'=-(2D\mathsf S+K)Y$ and Jacobi's identity,

$$\frac{d}{d\tau}\log\det Y=-2\operatorname{tr}(D\mathsf S)-\operatorname{tr}K,$$

$$\int_0^\tau\operatorname{tr}(D\mathsf S)ds=-\tfrac12\log\det Y(\tau)-\tfrac\tau2\operatorname{tr}K.\tag{C.8.7a}$$

Define $\mathsf W=\operatorname{diag}(\beta_j-\sigma_j^2/4)$. Then $A_0'=j+\operatorname{tr}(D\mathsf S)+\operatorname{tr}(\mathsf W\mathsf S)$, so

$$\boxed{A_0=\tau j-\tfrac12\log\det Y-\tfrac\tau2\operatorname{tr}K+\int_0^\tau\operatorname{tr}(\mathsf W\mathsf S(s))ds.}\tag{C.8.7b}$$

Equivalently the last integral is $\sum_j\alpha_j(k_j-1/2)\int_0^\tau B_j(s)ds$ (C.8.7c). This is original C.5.2c with generalized coefficients.

### C.8.7d–e — Critical shapes

If $k_1=k_2=1/2$, $\mathsf W=0$ and

$$A_0=\tau j-\tfrac12\log\det Y-\tfrac\tau2\operatorname{tr}K,\qquad g=\frac{\exp[\tau j-\tau\operatorname{tr}K/2+\mathbf u^\top\mathsf S\mathbf u]}{\sqrt{\det Y}}.\tag{C.8.7d,e}$$

Only one 4 × 4 matrix exponential is needed for this interior reference. Critical shape does not eliminate reflection or the rational density correction.

### C.8.7f — Additional analytically integrable case

If $\mathsf W=\lambda D$, the extra integral is proportional to the trace integral and

$$A_0=\tau j-\frac{1+\lambda}{2}[\log\det Y+\tau\operatorname{tr}K].\tag{C.8.7f}$$

For $b=0$ and $k_1=k_2=k$, $\lambda=2k-1$ and $A_0=\tau j-k\log\det Y-k\tau\operatorname{tr}K$. This holds even with cross-leverage and cross potential. In general the shape integral remains.

## C.8.8 — Chronological composition and multi-time transforms

For chronological intervals $r=1,\ldots,n$ with $\Delta t_r$ and arguments $\mathfrak z_r$, define $\mathsf M_r=e^{\Delta t_r\mathsf H_r}$. Backward application starts at the last interval:

$$\mathsf M_{\rm total}=\mathsf M_1\mathsf M_2\cdots\mathsf M_n.\tag{C.8.8a}$$

A zero-return-weight gap still propagates variance; it is not generally an identity. The order cannot be reversed.

### C.8.8b — Scalar normalization

For each factor multiply the normalized scalar matrices in the same order. With total entries $A_j^{\rm tot},B_j^{\rm tot},L_j^{\rm tot},F_j^{\rm tot}$,

$$D_j^{\rm tot}=\frac{A_j^{\rm tot}p_j+B_j^{\rm tot}}{L_j^{\rm tot}p_j+F_j^{\rm tot}},$$

$$C_0^{\rm tot}=\sum_rj_r\Delta t_r-\sum_j k_j\log(L_j^{\rm tot}p_j+F_j^{\rm tot}).\tag{C.8.8b}$$

The denominators telescope because shapes are invariant. Structural variance parameters are fixed across this schedule.

### C.8.8c — Matrix normalization

The denominator cocycle is

$$Y_{M_1M_2}(S)=Y_{M_1}(\mathfrak M_{M_2}(S))Y_{M_2}(S).\tag{C.8.8c}$$

Thus with compatible branch continuation,

$$A_0^{\rm tot}=\sum_r\Delta t_r(j_r-\tfrac12\operatorname{tr}K_r)-\tfrac12\log\det Y_{\rm total}+\sum_r\int_0^{\Delta t_r}\operatorname{tr}(\mathsf W\mathsf S_r(s))ds.\tag{C.8.8d}$$

### C.8.8e — Intermediate variance insertion

Multiplication by $e^{q^\top V_{t_r}}$ adds $\operatorname{diag}(q)$ to the quadratic exponent, represented by the symplectic shear

$$\mathsf T(q)=\begin{pmatrix}I_2&\operatorname{diag}(q)\\0&I_2\end{pmatrix}.\tag{C.8.8e}$$

Insert it as $M_1\cdots M_r\mathsf T(q)M_{r+1}\cdots M_n$. No additional Hamiltonian dimension is needed for the reference. On the full corrected function it acts as a multiplication operator, not as a finite-dimensional shear of the entire response.

### C.8.8f — Exact semigroup composition

For full operators $\mathcal P_r=e^{\Delta t_r\mathcal L_r}$,

$$h=\mathcal P_1\cdots\mathcal P_n e^{p^\top v}.\tag{C.8.8f}$$

Generally the operators do not commute, so the product cannot be replaced by one exponential of their sum.

## C.8.9 — Analytical derivatives and sensitivities

### C.8.9a–c — Scalar terminal loading

From the determinant identity, for $n\ge1$,

$$\partial_{p_j}D_j=\frac{e^{b_j\tau}}{(L_jp_j+F_j)^2},\tag{C.8.9a}$$

$$\partial_{p_j}^{\,n}D_j=\frac{(-1)^{n-1}n!L_j^{n-1}e^{b_j\tau}}{(L_jp_j+F_j)^{n+1}},\tag{C.8.9b}$$

$$\partial_{p_j}^{\,n}C_0=(-1)^n(n-1)!k_j\left(\frac{L_j}{L_jp_j+F_j}\right)^n.\tag{C.8.9c}$$

### C.8.9d — Matrix terminal loading

At fixed propagator, vary $\mathsf S_0$ by a symmetric matrix $P$. Quotient differentiation gives $(E-\mathsf SG)PY^{-1}$. The symplectic identities yield $E-\mathsf SG=Y^{-\top}$. Hence

$$D\mathfrak M[P]=Y^{-\top}PY^{-1}.\tag{C.8.9d}$$

Column-major vectorization gives the Jacobian $Y^{-\top}\otimes Y^{-\top}$, restricted to symmetric matrices if desired. Its norm is bounded by $\|Y^{-1}\|^2$.

### C.8.9e — Second matrix derivative

With $U=Y^{-1}$ and symmetric perturbations $P,Q$,

$$D^2\mathfrak M[P,Q]=-U^\top QG^\top U^\top PU-U^\top PUGQU.\tag{C.8.9e}$$

Since $UG$ is symmetric, the expression is symmetric in the perturbation arguments.

### C.8.9f–g — Coefficient matrix derivatives

$$\mathsf H_x=\begin{pmatrix}K_x^\top&\mathsf Q_x\\-2D_x&-K_x\end{pmatrix}.\tag{C.8.9f}$$

$$N_x=L_x^\top\mathcal C^{-1}L+L^\top\mathcal C^{-1}L_x-L^\top\mathcal C^{-1}\mathcal C_x\mathcal C^{-1}L.\tag{C.8.9g}$$

The correlation dependence of the density-energy matrix must be differentiated too.

### C.8.9h — Fréchet matrix-exponential derivative

$$M_x=\int_0^\tau e^{(\tau-s)H}H_xe^{sH}ds,$$

$$\exp\left[\tau\begin{pmatrix}H&H_x\\0&H\end{pmatrix}\right]=\begin{pmatrix}M&M_x\\0&M\end{pmatrix}.\tag{C.8.9h}$$

The auxiliary 8 × 8 exponential is a derivative device; the model Hamiltonian stays 4 × 4.

### C.8.9i–j — Riccati parameter derivative

$$S_x=(X_x-SY_x)Y^{-1}.\tag{C.8.9i}$$

Equivalently the tangent ODE is

$$\begin{aligned}S_x'={}&Q_x+K_x^\top S+SK_x+2SD_xS\\&+(K+2DS)^\top S_x+S_x(K+2DS).\end{aligned}\tag{C.8.9j}$$

Its initial condition includes the derivative of the terminal loading.

### C.8.9k–l — Scalar normalization derivative

$$\begin{aligned}(A_0)_x={}&\tau j_x-\tfrac12\operatorname{tr}(Y^{-1}Y_x)-\tfrac\tau2\operatorname{tr}K_x\\&+\int_0^\tau\operatorname{tr}(\mathsf W_xS+\mathsf W S_x)ds,\end{aligned}\tag{C.8.9k}$$

$$g_x=g[(A_0)_x+\mathbf u^\top S_x\mathbf u].\tag{C.8.9l}$$

The latter assumes fixed initial variance. The full transform also requires response derivatives, developed in C.10.

## C.8.10 — Exact completion of the matrix solution

### C.8.10a–b — Interior residual theorem

The quadratic and constant terms cancel by the Riccati and normalization equations. The remaining open-quadrant residual is

$$\frac{\mathcal Lg-\partial_\tau g}{g}=\mathcal E_k+U_\pi,\tag{C.8.10a}$$

$$\mathcal E_k=\frac{C_\times}{8}\left[(2k_1-1)\sigma_1^2\frac{u_2}{u_1}+(2k_2-1)\sigma_2^2\frac{u_1}{u_2}\right].\tag{C.8.10b}$$

At critical shapes $\mathcal E_k=0$, but the backward normal derivative on face $j$ is $C_\times u_{-j}e^{A_0+B_{-j}u_{-j}^2}$, generally nonzero. The reflected-process regulator produces a domain correction as in original C.5.4. Below critical shape do not treat the square-root coordinate as an ordinary semimartingale with an integrable inverse-coordinate drift. At P/Q endpoints $U_\pi=0$ independently of the shape.

### C.8.10c — Regularized symplectic completion

For $\delta>0$ define

$$g_\delta=e^{A_0+B_1v_1+B_2v_2+C_\times\sqrt{(v_1+\delta)(v_2+\delta)}},\quad\mathcal F_\delta=\mathcal Lg_\delta-\partial_\tau g_\delta.$$

Then, with appropriate domains/localization,

$$h(\tau)-g_\delta(\tau)=e^{\tau\mathcal L}[e^{p^\top v}-g_\delta(0)]+\int_0^\tau e^{(\tau-s)\mathcal L}\mathcal F_\delta(s)ds.\tag{C.8.10c}$$

For diagonal terminal loading the first term vanishes. This is the extension of C.5.5c. Regularizing the reference does not regularize the rational density potential itself.

### C.8.10d — Preferred all-shape implementation

Use $h=h_0+w$ and

$$w'=\mathcal Lw+[\mathcal K\sqrt{v_1v_2}+U_\pi]h_0,\quad \mathcal K=A_\times+\ell_{21}D_1+\ell_{12}D_2+d_{12}D_1D_2.\tag{C.8.10d}$$

This source is rank one at either endpoint at each insertion time, and avoids the singular shape residual and explicit reflecting-face forcing. The response itself is generally not rank one.

### C.8.10e–f — Exact response derivatives

For $w'=\mathcal Lw+\mathcal F$,

$$w_x'=\mathcal Lw_x+\mathcal L_xw+\mathcal F_x,\qquad w_x(0)=0,\tag{C.8.10e}$$

$$w_{xy}'=\mathcal Lw_{xy}+\mathcal L_xw_y+\mathcal L_yw_x+\mathcal L_{xy}w+\mathcal F_{xy}.\tag{C.8.10f}$$

These equations are exact in finite dimensions; continuum differentiation needs the appropriate integrability and domain hypotheses.

## C.8.11 — Analytical limits and consistency identities

- **Decoupled operator:** if $A_\times=\ell_{12}=\ell_{21}=d_{12}=0$, the Hamiltonian separates as $\widehat A_1\oplus\widehat A_2$, and $S=\operatorname{diag}(D_1,D_2)$. If also $U_\pi=0$, the full transform is exactly $h_0$. Setting Brownian cross-correlations to zero alone does not guarantee decoupling for arbitrary density and functional arguments.
- **P recovery:** at $\omega=\gamma=\xi=0$, $b_j=\eta_jz-\kappa_j^P$, $c_j=z(z-1)/2$, $A_\times=az^2$, $j=mz+\lambda_P(e^{\sigma_J^2z^2/2}-1)$, recovering original C.5.
- **Q recovery:** at $\omega=1,\gamma=\xi=0$, $b_j=\eta_jz-\kappa_j^Q$, $c_j=z(z-1)/2$, $A_\times=az(z-1)$, $j=(r-q-\chi_J^Q)z+\lambda_Q(e^{\mu_J^Qz+\sigma_J^2z^2/2}-1)$.
- **Martingale limits:** at zero terminal and integrated loadings, $(z,\omega)=(0,0),(0,1),(1,1)$ give $S=0$ and full transforms $1,1,e^{(r-q)\tau}$. All corrections vanish under C.6 conditions.
- **Chart/moment distinction:** monitor scalar denominators, $\sigma_{\min}(Y)$, $\operatorname{cond}(Y)$, $\|Y^{-1}\|$, and continuous logarithmic branches. A finite matrix exponential does not establish existence of the full real moment (C.11).

## C.8.12 — Numerical verification (reported conversation results)

Thirty illustrative complex-valued coefficient configurations were reported, varying quadratic coefficients, initial loadings, shapes and short durations. These were algebraic test configurations, not calibrated financial parameters. The reported maximum absolute differences were:

| Verification | Discrepancy |
|---|---:|
| Scalar exponential closed form | $4.441\times10^{-16}$ |
| Scalar Riccati vs direct ODE | $1.396\times10^{-13}$ |
| Scalar normalization | $1.520\times10^{-14}$ |
| Hamiltonian block construction | 0 |
| Symplectic propagator | $3.334\times10^{-16}$ |
| Matrix Riccati vs direct ODE | $2.307\times10^{-13}$ |
| Matrix scalar normalization | $8.536\times10^{-15}$ |
| Chronological composition | $1.397\times10^{-16}$ |
| Composed normalization | $2.504\times10^{-16}$ |
| Terminal-loading Jacobian | $1.425\times10^{-11}$ |
| Augmented Fréchet derivative | $1.666\times10^{-16}$ |
| Decoupled reference | $1.671\times10^{-16}$ |

The terminal-loading Jacobian used a central finite-difference comparison. These numbers are preserved from the conversation, not rerun or independently verified for this export. They do not establish accuracy of the completed transform.

## C.8.13 — Implementation specification

| Interface | Responsibility |
|---|---|
| `build_coefficients` | C.7 coefficient map |
| `scalar_generator`, `scalar_propagator`, `scalar_mobius` | 2 × 2 matrices and quotient |
| `affine_normalization` | Analytical $C_0$ |
| `hamiltonian`, `symplectic_propagator`, `matrix_mobius` | 4 × 4 interior solution |
| `bulk_normalization` | Determinant and shape integral |
| `compose_schedule`, `variance_shear` | Chronological products and insertions |
| `frechet_derivative` | Small-matrix sensitivities |
| `reference_defect` | Exact correction forcing |
| `check_chart` | Branch and denominator diagnostics |

```python
def analytical_reference(params, args, tau, v):
    coeff = build_coefficients(params, args)
    h0 = affine_reference(coeff, args.p, tau, v)
    H = hamiltonian(coeff)
    M = symplectic_propagator(H, tau)
    S, Y = matrix_mobius(M, args.p)
    A0 = bulk_normalization(coeff, H, S, Y, tau)
    u = sqrt(v)
    return h0, exp(A0 + u.T @ S @ u)


def completed_transform(params, args, tau, v):
    coeff = build_coefficients(params, args)
    h0 = affine_reference(coeff, args.p, tau, v)
    response = solve_correlation_response(coeff, args.p, tau, v)
    return h0 + response
```

These are interface sketches; the shape integral and forcing require a trajectory, not only its terminal value. Use the exact scalar reference by default; evaluate the symplectic bulk as an alternative reference when useful. C.9 implements the numerical response; C.10 develops the complete derivative calculus; C.11 handles admissibility and stability.
