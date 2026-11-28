# Volume C.12 — Algebraic Laguerre decomposition, structured matrix exponentials and fast observation operators

In v0.10.0 the two-factor direct Laguerre generator recovers the canonical matrix polynomial inside the finite Galerkin system. The extended model has 19 structural coordinates. Independent endpoint references use the scalar Möbius flow. The coupled interior reference retains the $4\times4$ Hamiltonian of C.8. The numerical comparisons in the numbered sections below are those reported in the supplied C.12 research notes. Commands at the end produce fresh measurements for this implementation.

## Choosing a calculation

```python
import numpy as np
from joint_heston import DirectReturnFilter, Engine, Option, PricingEngine, benchmark

engine = Engine(benchmark(), n=(3, 5))
pricing = PricingEngine(engine, log_modes=16, jump_nodes=48, propagation="contour")
price = pricing.price(Option(100, 0.1), 100, (0.028, 0.018))

observations = DirectReturnFilter(
    engine, log_modes=16, jump_nodes=48, observation_method="auto", propagation="auto"
)
prior = np.zeros(engine.variance_size)
prior[0] = 1
history = observations.smooth([0.01, -0.012, 0.007], [0.02, 0.03, 0.02], prior)
```

`engine.variance_shape` gives $(N_1,N_2)$ and `engine.variance_size` gives their product. The common-cutoff accessor `engine.n` is available when both cutoffs agree. The two-sided direct pricing, return filtering, smoothing and analytical direct calibration paths support unequal cutoffs. Legacy routines that require a common cutoff include the Fourier reference filter and several contract-specific jets.

The example uses the product gamma reference measure as its initial variance distribution. Supply moments of the desired prior for a calibration. Pass pricing and filter options through the corresponding settings dictionaries on `JointCalibration`. The tables below apply to the two-sided direct Laguerre solver.

| Setting | Choices | Default |
| --- | --- | --- |
| `jump_method` | `hermite`, `real`, `fft`, `banded` | `hermite` |
| `propagation` | `taylor`, `raw`, `contour`, `krylov`, `matrix_free_contour`, `matrix_free_krylov`, `auto` | `taylor` |
| `observation_method` | `kernel`, `directed`, `compressed`, `auto` | `kernel` |

## C.12.1 — Master direct spectral generator

Let $N_1,N_2$ be the variance cutoffs, $M$ the cutoff on each log half-line, $n=N_1N_2$ and $d=2M-1$. The native array axes are $(v_1,v_2,x)$. Column-major vectorization places the log axis outermost and $v_1$ innermost. The undiscounted endpoint generator in these coordinates is

$$
\mathbb G=I_d\otimes A_0+D_x\otimes A_1+D_{xx}\otimes A_2+
\lambda_M(J_x-I_d)\otimes I_n. \tag{C.12.1a}
$$

Here $J_x$ is the expected projected translation. With variance projection $\Pi_V$, endpoint variance generator $\mathcal L_V^M$, log drift $\mu_X^M$ acting by multiplication, and instantaneous variance $\mathcal V=v_1+v_2+2a\sqrt{v_1v_2}$,

$$
A_0=\Pi_V\mathcal L_V^M\Pi_V,\qquad
A_1=\Pi_V\left(\mu_X^M+\sum_j\Sigma_{XV_j}\partial_{v_j}\right)\Pi_V,\qquad
A_2=\tfrac12\Pi_V\mathcal V\Pi_V. \tag{C.12.1b}
$$

The C.9 multiplication matrices give

$$ A_2=\tfrac12(I_2\otimes s_1J_1)+\tfrac12(s_2J_2\otimes I_1)+a(R_2\otimes R_1). \tag{C.12.1c} $$

The continuous variance polynomial and endpoint transform generator are

$$ A(z)=A_0+zA_1+z^2 A_2,\qquad
\mathcal G_M(z)=A(z)+\lambda_M(\exp(\mu_J^M z+\sigma_J^2z^2/2)-1)I_n. \tag{C.12.1d} $$

The implementation obtains all three matrices from the same variance and leverage terms as the physical and cash generators. It also handles the stock-numeraire drift and tilted Gaussian law. With return weight $w$, the first and second log derivatives carry $w$ and $w^2$, and the mark acts as translation by $wY$. The finite jump term uses $J_x$ including its off-diagonal couplings. See the [canonical coefficient families](c7_canonical_coefficients_and_unified_generator.md) and [spectral projections](c9_spectral_propagation_and_acceleration.md).

## C.12.2 — Exact differentiation algebra

For $h>0$, let $\phi_j(x)=\sqrt h\,e^{-hx/2}L_j(hx)$ on $x\ge0$. In positive/negative half-line ordering define

$$D_+=-h(\tfrac12 I+U_M),\quad (U_M)_{ij}=\mathbf1_{j>i},\quad
\mathsf D=\operatorname{diag}(D_+,-D_+),\quad
\nu=\frac{(\mathbf1_M,-\mathbf1_M)^\top}{\sqrt{2M}}.$$

Continuity means $\nu^\top c=0$. Choose $T$ with $T^\top T=I_d$, $TT^\top=I-\nu\nu^\top$. The projected first derivative is $D_x=T^\top\mathsf D T$ and the weak second derivative is $D_{xx}=-T^\top\mathsf D^\top\mathsf D T$.

**Theorem C.12.2a.** Put $q_x=T^\top\mathsf D^\top\nu$. The boundary contributions from the two half-lines cancel in integration by parts on continuous functions, so $D_x^\top=-D_x$. Inserting $I=TT^\top+\nu\nu^\top$ between the raw derivatives yields

$$D_{xx}=-D_x^\top D_x-q_xq_x^\top=D_x^2-q_xq_x^\top. \tag{C.12.2a}$$

Thus $-f^*D_{xx}f=\|D_xf\|_2^2+|q_x^\top f|^2$. The lost component of the raw derivative has exactly one log-coordinate direction.

## C.12.3 — Differentiation eigenvalues and boundary amplitudes

Set $L=2M$. The orthogonal map $\mathsf P$ reverses and negates the negative half-line. It maps $\nu$ to $\mathbf1_L/\sqrt L$. The transformed derivative on the zero-sum subspace is the compression of $S_{ij}=(h/2)\operatorname{sgn}(i-j)$. For $w_k(j)=L^{-1/2}\exp(2\pi ijk/L)$, $1\le k<L$, the finite geometric sum for $Sw_k$ has a constant term and a multiple of $w_k$. Projection removes the constant. For $U=T^\top\mathsf P^\top[w_1,\ldots,w_{L-1}]$ this gives

$$ U^*D_xU=\operatorname{diag}(z_k),\qquad z_k=-\frac{ih}{2}\cot(\pi k/L). \tag{C.12.3a}$$

**Boundary phase.** The entries of $\mathsf P\mathsf D^\top\nu$ are $h[-j-1/2+L\mathbf1_{j\ge M}]/\sqrt L$. Taking the $k$th coefficient with $t=e^{-2\pi ik/L}$ and using $\sum_{j=0}^{L-1} jt^j=-L/(1-t)$ gives

$$ \widehat q_k=(U^*q_x)_k=\frac{ht^M}{1-t}=\frac{h(-1)^k}{1-e^{-2\pi ik/L}}. \tag{C.12.3b}$$

$$|\widehat q_k|^2=\frac{h^2}{4\sin^2(\pi k/L)}=\frac{h^2}{4}+|z_k|^2,\qquad
\|q_x\|^2=\frac{h^2(4M^2-1)}{12}. \tag{C.12.3c–d}$$

The second identity follows by summing the squared amplitudes, or directly summing the squares of the two arithmetic sequences after subtracting their constant mode. The largest-frequency correction grows with the squared differentiation frequency. The implicit solver incorporates it in full.

## C.12.4 — Weak second derivative and stiffness

Parity splits $-D_{xx}$ into odd and even sectors. The defect vector is even, so each nonzero paired eigenvalue of $-D_x^2$ contributes one odd eigenvalue. The even sector has dimension $M$ and equals $D_+^\top D_+$ in half-line coordinates. For the upper shift $S_M$, $D_+=-(h/2)(I+S_M)(I-S_M)^{-1}$. The squared singular value in units of $h^2/4$ solves $(I+S_M)^\top(I+S_M)y=\vartheta(I-S_M)^\top(I-S_M)y$. Write $\vartheta=(1+\cos\theta)/(1-\cos\theta)$. The interior three-term equation and the two endpoint conditions give $\cos(M\theta)=0$.

Together the sectors give exactly $2M-1$ eigenvalues,

$$\frac{h^2}{4}\cot^2\!\frac{\pi k}{2M},\quad 1\le k<M, \tag{C.12.4a}$$
$$\frac{h^2}{4}\cot^2\!\frac{(2j-1)\pi}{4M},\quad 1\le j\le M. \tag{C.12.4b}$$

In particular

$$\|-D_{xx}\|_2=\frac{h^2}{4}\cot^2\!\frac{\pi}{4M}\sim \frac{4h^2M^2}{\pi^2},\qquad
\|-D_x^2\|_2\sim\frac{h^2M^2}{\pi^2}. \tag{C.12.4c}$$

For $M=24,h=8$, the two radii are $14929.7509$ and $3724.4420$, their ratio is $4.0085873$, and $\|q_x\|^2=12282.6667$. These radii describe the log coordinate. The reported maximum errors of the analytical weak spectrum divided by its radius were $8.57\,10^{-17}$, $1.37\,10^{-16}$, $6.09\,10^{-16}$ and $7.31\,10^{-16}$ at $M=2,12,24,96$.

## C.12.5 — Linear-time differentiation and continuity projection

$(D_+c)_i=-h(c_i/2+\sum_{j>i}c_j)$ uses a reverse cumulative sum. $D_+^\top$ uses a forward sum. A single reflection $H=I-2ww^\top$ maps $\nu$ to a coordinate axis. In the library's existing coefficient orientation $w=(\nu+e_0)/\|\nu+e_0\|$, $H\nu=-e_0$ and $T$ consists of the remaining columns of $H$. Lifting a coefficient vector prepends a zero and applies $H$. Restriction applies $H$ and drops the first entry. The operations on each right-hand side cost $O(M)$, including $D_{xx}$ via two raw derivative passes. Payoff projection, delta coefficients, translation and posterior evaluation all use this orientation. Dense views are available for finite-matrix comparisons.

## C.12.6 — Exact Toeplitz–Hankel jump translation

The addition formula $L_j(x+a)=\sum_{m=0}^j L_m(x)L_{j-m}^{(-1)}(a)$ and Laguerre orthogonality yield $\int_0^\infty e^{-x}L_i(x)L_j(x+a)\,dx=\mathbf1_{j\ge i}L_{j-i}^{(-1)}(a)$. For the crossing interval, multiplication of the two Laplace transforms $(s-1)^i/s^{i+1}$ and $(s-1)^j/s^{j+1}$ gives the transform of

$$\int_0^a L_i(t)L_j(a-t)\,dt=L_{i+j}(a)-L_{i+j+1}(a). \tag{C.12.6a}$$

For $a=hy>0$ this gives

$$\mathsf T_y=\begin{pmatrix}A&0\\B&A^\top\end{pmatrix},\quad
A_{ij}=\mathbf1_{j\ge i}e^{-a/2}L^{(-1)}_{j-i}(a),\quad
B_{ij}=e^{-a/2}[L_{i+j}(a)-L_{i+j+1}(a)]. \tag{C.12.6b}$$

Use $\mathsf T_{-y}=\mathsf T_y^\top$ and $J_x=T^\top E[\mathsf T_Y]T$. For $c_j=e^{-a/2}L_j(a)$ the triangular Toeplitz diagonals are $a_0=c_0$, $a_j=c_j-c_{j-1}$, and the Hankel antidiagonals are $b_j=c_j-c_{j+1}$. The Hermite backend averages these one-dimensional sequences over the configured mark nodes before assembly.

For $J_r=E[\mathsf T_Y]$, define $r^\top=\nu^\top J_rT$ and $c=T^\top J_r\nu$. The earlier displacement identity
$$D_xJ_x-J_xD_x=q_xr^\top+cq_x^\top$$
determines the off-diagonal entries in Cayley coordinates by division by $z_i-z_j$. The canonical implementation combines those entries with the separately computed diagonal. The commutator has rank at most two, while $J_x$ may have full rank.

## C.12.7 — Gaussian generating function and coefficient extraction

For $Y\sim\mathcal N(\mu,\sigma^2)$ let $c_n^+=E[e^{-hY/2}L_n(hY)\mathbf1_{Y>0}]$ and $c_n^-(\mu,\sigma)=c_n^+(-\mu,\sigma)$. Substitution into the Laguerre generating function gives $C_+(t)=(1-t)^{-1}F(s(t))$, where $s(t)=\tfrac h2(1+t)/(1-t)$ and $F(s)=E[e^{-sY}\mathbf1_{Y>0}]$. Completing the Gaussian square gives

$$ C_+(t)=\frac{e^{-\mu s+\sigma^2s^2/2}}{1-t}
\Phi\!\left(\frac{\mu-\sigma^2s}{\sigma}\right)
=\frac{e^{-\mu^2/(2\sigma^2)}}{2(1-t)}
\operatorname{erfcx}\!\left(\frac{\sigma s-\mu/\sigma}{\sqrt2}\right). \tag{C.12.7a–b}$$

The first $2M$ coefficients from each sign suffice. Form $(A_\pm,B_\pm)$ from their first differences as in C.12.6. Then

$$ C_-(t;\mu,\sigma)=C_+(t;-\mu,\sigma),\qquad
E[\mathsf T_Y]=\begin{pmatrix}A_+&0\\B_+&A_+^\top\end{pmatrix}+
\begin{pmatrix}A_-&0\\B_-&A_-^\top\end{pmatrix}^{\!\top}. \tag{C.12.7c–d} $$

At $t_\ell=r_c e^{2\pi i\ell/K_c}$ the discrete Cauchy integral and its aliasing bound are

$$\widetilde c_n=\frac{r_c^{-n}}{K_c}\sum_{\ell=0}^{K_c-1}C_+(t_\ell)e^{-2\pi in\ell/K_c},
\quad \widetilde c_n-c_n=\sum_{j\ge1}c_{n+jK_c}r_c^{jK_c}, \tag{C.12.7e}$$
$$|\widetilde c_n-c_n|\le\frac{\max_{|t|=R}|C_+(t)|}{R^n}
\frac{(r_c/R)^{K_c}}{1-(r_c/R)^{K_c}},\qquad 0<r_c<R<1. \tag{C.12.7f}$$

The radius also amplifies roundoff by $r_c^{-n}$. The production FFT method selects a radius from the number of retained coefficients and refines the contour length. For analytical derivatives of $E(u)=\operatorname{erfcx}(u)$, $E'=2uE-2/\sqrt\pi$ and $E''=2E+2uE'$. Differentiating the truncated transform yields the mean and scale scores on the same contour.

For $\mu=-0.05,\sigma=0.12,h=8$, the supplied experiment used $r_c=0.95,K_c=1024$ and independent half-line integration beyond 14 standard deviations. Maximum entrywise differences in the projected matrix were as follows.

| $M$ | FFT vs independent integration | FFT vs 64-mark Hermite |
| ---: | ---: | ---: |
| 12 | $2.22\,10^{-16}$ | 0.001111 |
| 40 | $4.97\,10^{-16}$ | 0.003752 |
| 96 | $1.93\,10^{-13}$ | 0.003436 |

Use `jump_method="hermite"` for the configured marks, `"real"` for cached real integration and `"fft"` for contour coefficient extraction. The Hermite difference reflects mark integration. Values, gradients and Hessians for a given calibration must select the same law.

### C.12.7a — Cached real-valued quadrature

Precompute $B_{ni}=w_i e^{-hy_i/2}L_n(hy_i)$ on a positive half-line grid. Each new law then costs two density evaluations and real matrix products $c^\pm=B\,g(\pm\mu,\sigma)$. The grid and $B$ depend on the basis, integration interval and order. The real backend can reuse these across different parameters. Gaussian-score tail control, a separate Laguerre tail restriction for broad marks, and quadrature-order refinement govern acceptance. At very narrow widths, integration by parts treats boundary derivatives explicitly.

The research timings below measure both signs after reusable data has been constructed. Entries are milliseconds on one BLAS thread. A fixed-order run reuses the selected order and omits the refinement comparison.

| $M$ | Adaptive integral | Uncached FFT | Cached FFT | Cached adaptive real |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 3.345 | 0.319 | 0.247 | 0.027 |
| 24 | 4.608 | 0.297 | 0.240 | 0.027 |
| 40 | 6.545 | 0.301 | 0.239 | 0.029 |
| 64 | 13.499 | 0.317 | 0.242 | 0.046 |
| 96 | 26.942 | 0.304 | 0.256 | 0.047 |
| 128 | 57.918 | 0.332 | 0.247 | 0.054 |

At $M=96$, grid construction and testing cost about 28.6 ms. The detailed warm times were 0.2562 ms for cached FFT, 0.0471 ms for adaptive real and 0.0119 ms for fixed real. Real integration avoids repeated complex scaled-error-function evaluations. Against independent integration the reported coefficient errors were

| $M$ | Cached FFT | Adaptive real |
| ---: | ---: | ---: |
| 12 | $1.09\,10^{-16}$ | $1.50\,10^{-13}$ |
| 40 | $4.77\,10^{-16}$ | $1.50\,10^{-13}$ |
| 64 | $6.03\,10^{-15}$ | $1.33\,10^{-13}$ |
| 96 | $1.35\,10^{-13}$ | $1.33\,10^{-13}$ |
| 128 | $2.37\,10^{-12}$ | $1.33\,10^{-13}$ |

Complete construction also includes Toeplitz–Hankel assembly and projection. The Householder projection applies a rank-one reflection on both sides before extracting the continuous submatrix.

| $M$ | Adaptive integral (ms) | Cached FFT (ms) | Cached real (ms) | Real with Householder (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 4.865 | 0.396 | 0.130 | 0.139 |
| 64 | 14.063 | 0.709 | 0.396 | 0.295 |
| 96 | 28.984 | 1.093 | 0.880 | 0.489 |
| 128 | 60.481 | 2.004 | 1.830 | 0.768 |

The reported $M=128$ matrix difference after conversion to the same coordinates was $2.35\,10^{-13}$.

### C.12.7b — Real recurrence and its stability

The scalar transform satisfies $F'(s)=(\sigma^2s-\mu)F(s)-\sigma\phi(\mu/\sigma)$, where $\phi$ is the standard normal density. Under the Cayley substitution, put $p=h(\sigma^2h/2-\mu)$, $q=h(\sigma^2h/2+\mu)$ and $b_0=h\sigma\phi(\mu/\sigma)$. Then

$$(1-t)^3C'(t)=\big[(1-t)^2+p+qt\big]C(t)-b_0.$$

Equating powers with $c_{-1}=c_{-2}=0$ and $c_0=F(h/2)$ yields

$$(n+1)c_{n+1}=(3n+1+p)c_n+(1-3n+q)c_{n-1}+(n-1)c_{n-2}-b_0\delta_{n0}.$$

The homogeneous recurrence amplifies rounding errors. At $M=12,24,40,64,96,128$ the supplied forward errors grew from $4.74\,10^{-12}$ through $6.63\,10^{-9}$, $1.88\,10^{-5}$, $0.472$, $5.59\,10^4$ to $1.88\,10^9$. The executable experiment compares this exact recurrence with independent integration. The stable banded boundary-value formulation is C.13.15–17 (`spectral/gaussian_banded.py`, selected by `jump_method="banded"`). [C.13.15 banded Gaussian boundary problem](c13_canonical_variance_resolvents.md).

### C.12.7c — Analytical calibration derivatives

For $u=(y-\mu)/\sigma$ the six Gaussian weights, in column order $g,g_\mu,g_\sigma,g_{\mu\mu},g_{\mu\sigma},g_{\sigma\sigma}$, equal

$$g\left(1,\frac u\sigma,\frac{u^2-1}{\sigma},\frac{u^2-1}{\sigma^2},
\frac{u^3-3u}{\sigma^2},\frac{u^4-5u^2+2}{\sigma^2}\right).$$

One multiplication by $B$ gives all six coefficient sequences for a half-line. Applying the chain rule to the negative half changes the signs of the mean and mixed mean–scale columns. Each derivative has its own score polynomial and scale. The numerical checks cover all six, including the boundary contribution when $\sigma$ is small. For narrow marks the individual half-line scores can have magnitude $O(\sigma^{-2})$ while their projected sum is finite. The solver instead builds translation moments weighted by $1,Z,Z^2$ for a standard normal mark $Z$. Integration by parts gives $J''(y)=-(\mathsf DT)^\top\mathsf T_y(\mathsf DT)$, so the two-sided Hessian can be assembled from bounded mark moments. Pricing requests only the value column. The benchmark times value and derivative requests at new parameter points with warm numerical tables.

## C.12.8 — Computational coordinates

Raw half-line Laguerre coefficients are convenient for differentiation, payoff projection and translation. Householder lift/restriction imposes continuity in these coordinates. The Cayley map $s(t)=\tfrac h2(1+t)/(1-t)$ sends the disk into the right half-plane. Its boundary values on roots of unity give the finite differentiation spectrum up to the derivative sign convention. It is a change of Galerkin coordinates.

The projected derivatives, eigenvalues and weak spectrum are exposed through `LogLaguerre.differentiate`, `to_modes`, `from_modes`, `boundary_modes` and `weak_spectrum`.

For a Toeplitz block use a circulant embedding, and for a Hankel block reverse one input axis first. If $\mathcal I$ pads, $\mathcal P$ extracts the requested rows, and $\widehat t$ is the transform of the embedding column, the action is $\mathcal P\mathcal F^{-1}[\widehat t\odot\mathcal F(\mathcal I c)]$. The integrated law supplies a single set of symbols per operator. The cache can reuse these across vectors and batches. Intermediate projection generally gives $T_yT_z\ne T_{y+z}$.

## C.12.9 — Dense and convolution translation crossover

The supplied comparison applied the shift $y=0.1$ at $h=8$ after setup. Both methods used the same continuous coordinates. The single-vector timings were

| $M$ | Dense (ms) | Cached FFT (ms) | Dense time / FFT time |
| ---: | ---: | ---: | ---: |
| 24 | 0.0014 | 0.0345 | 0.04 |
| 64 | 0.0026 | 0.0361 | 0.07 |
| 128 | 0.0066 | 0.0379 | 0.18 |
| 256 | 0.0293 | 0.0461 | 0.64 |
| 512 | 0.1131 | 0.0563 | 2.01 |
| 1024 | 0.8857 | 0.0828 | 10.70 |

The reported maximum absolute action difference was $9.77\,10^{-15}$. The experiment below also measures 32 vectors together. The best method depends on the cutoff, batch, layout and machine. The automatic translation backend times warm dense and FFT actions where both fit its matrix budget.

## C.12.10 — Structured canonical resolvents

Transforming C.12.1a with $U^*$ gives
$$\widehat{\mathbb G}=\mathbb A-\mathbb U A_2\mathbb U^*+E_J,\qquad
\mathbb A=\operatorname{diag}(A(z_k)+j_kI_n),\quad \mathbb U=\widehat q\otimes I_n.$$
The $j_k$ are the diagonal of the **projected jump generator** in Cayley coordinates. $E_J$ is the off-diagonal jump coupling. For $D_\zeta=\zeta I-\mathbb A$, the Woodbury inverse of the diffusion-completed block system is
$$P_\zeta=D_\zeta^{-1}-D_\zeta^{-1}\mathbb U A_2(I+S_\zeta A_2)^{-1}\mathbb U^*D_\zeta^{-1},\qquad
S_\zeta=\sum_k|\widehat q_k|^2(\zeta I_n-A(z_k)-j_kI_n)^{-1}.$$
This form permits singular $A_2$. All dense solves have variance dimension $n$. The full solution obeys $x=P_\zeta b+P_\zeta E_J x$, with Neumann expansion $\sum_{m\ge0}(P_\zeta E_J)^mP_\zeta b$ when $\|P_\zeta E_J\|<1$. Residual correction and preconditioned GMRES check the residual against the full shifted system. Columns near floating-point underflow or overflow are rescaled for the solve and checked again after their physical scale is restored. For $\zeta I-\tau\widehat{\mathbb G}$, multiply all generator terms, including the defect and jump coupling, by $\tau$. Forward and adjoint shifts have distinct exact cache keys. Terminal functions and parameter directions at a shared shift reuse its factors.

The shift-and-invert Arnoldi backend also reuses this solver. When a fixed-shift basis exhausts its dimension before meeting the residual target, the backend subdivides the duration and starts a new basis at each substep. It accumulates the local residual bounds with a logarithmic-norm growth bound, then checks the original tolerance for each terminal column. The low-level `krylov_action` controls are `max_dimension` and `max_substeps`.

## C.12.11 — Matrix exponential by contour integration

For a contour to the right of the finite spectrum, oriented upwards and closed to the left,
$$e^{\tau\mathbb G}B=\frac1{2\pi i}\int_\Gamma e^\zeta(\zeta I-\tau\mathbb G)^{-1}B\,d\zeta,\qquad
\zeta(u)=\alpha(1+iu)^2,\quad \zeta'(u)=2i\alpha(1+iu).$$
Real native data permit conjugate pairing. On the positive half-contour the integrand in native coordinates is the real part of $2\alpha(1+iu)e^{\zeta(u)}(\zeta(u)I-\tau G)^{-1}B/\pi$.

The supplied full-kernel experiment retained the same Gaussian mark quadrature in all three propagators. It reported the following elapsed seconds and relative differences against the reference exponential.

| $N/M$ | Taylor | Adaptive contour | Fixed 20 nodes | Adaptive relative error | Fixed relative error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4/12 | 0.052 | 0.347 | 0.030 | $3.79\,10^{-13}$ | $4.11\,10^{-13}$ |
| 6/20 | 1.302 | 2.627 | 0.236 | $5.02\,10^{-13}$ | $5.75\,10^{-13}$ |
| 8/24 | 13.594 | 12.804 | 1.193 | $7.98\,10^{-13}$ | $9.07\,10^{-13}$ |

Reusable setup took a further 0.011–0.027 s. The reported **11.14×** at $N=8,M=24$ includes setup for one kernel. Ordinary adaptive integration used 231 shifted-system evaluations. A separate 12-node experiment gave relative errors of 8–12% despite accurate shifted solves. The notes omit the original node placement and truncation extent. The repository's fixed-grid comparison records both choices and tests each result against a separate Taylor action. Historical and local timings refer to their respective rules and machines.

## C.12.12 — Contour admissibility and error control

Let $A=\tau\widehat{\mathbb G}$, $H=(A+A^*)/2$, $K=(A-A^*)/(2i)$ and $W(A)=\{v^*Av:\|v\|=1\}$. The parabola is to the right of $W(A)$ provided

$$\beta=\sup_{w\in W(A)}\left(\Re w+\frac{(\Im w)^2}{4\alpha}\right)
=\sup_{t\in\mathbb R}\{\lambda_{\max}(H+tK)-\alpha t^2\}<\alpha.$$

The equality follows by maximizing $t\Im w-\alpha t^2$ first. The support function $\lambda_{\max}(H+tK)$ is convex, hence the secant on each interval is an upper bound. The canonical block supports, jump coupling and Hermitian diffusion defect admit separate bounds. A negative-semidefinite defect can be dropped in an upper bound. The implementation also accounts for computed skew-Hermitian components. A slope bound controls the unbounded $t$-tail.

| $N/M$ | Supplied numerical upper bound on $\beta$ at $\alpha=5$ |
| ---: | ---: |
| 4/12 | 0.004991 |
| 6/20 | 0.004896 |
| 8/24 | 0.004831 |
| 10/32 | 0.005390 |

The supporting line with slope parameter $t=u$ separates $W(A)$ from $\zeta(u)$ by at least $(\alpha-\beta)/\sqrt{1+u^2}$. For an upper bound $\beta<\alpha$ this gives
$$\|(\zeta(u)I-A)^{-1}\|_2\le\frac{\sqrt{1+u^2}}{\alpha-\beta}.$$
Multiplying by the contour weight bounds the effect of each linear residual. For an ordinary homogeneous action the two omitted tails satisfy
$$E_{\rm tail}\le\frac{2\alpha e^\alpha\|B\|}{\pi(\alpha-\beta)}
\int_U^\infty(1+u^2)e^{-\alpha u^2}\,du.$$
The integral equals
$$\frac{\sqrt\pi}{2\sqrt\alpha}\left(1+\frac1{2\alpha}\right)\operatorname{erfc}(\sqrt\alpha U)
+\frac{Ue^{-\alpha U^2}}{2\alpha}.$$

The numerical acceptance budget includes tail, contour discretization and shifted solves separately. The nested rule uses successive-spacing changes for discretization. The alternative adaptive rule uses a Gauss–Kronrod estimator. Bounds are propagated through affine sources and triangular Taylor couplings and checked per component and right-hand side. The numerical-range calculation uses floating-point eigensolvers, and the quadrature estimator is empirical. Neither is an interval certificate. Each contour acceptance check uses a scaled Euclidean norm so squaring a tiny physical column cannot turn its measured error into zero. The low-level diagnostics report the rule, extent, work and error contributions. The default relative and absolute targets are $10^{-10}$ and $10^{-13}$.

## C.12.13 — Möbius transition factors

For one independent factor use the signed orthonormal variance Laguerre convention. The start-mode variable is $t$, the end-mode variable is $s$, and the normalized two-endpoint generating function is
$$\mathcal F(t,s)=(1-Qt+Ps-Zts)^{-k}.$$
Set $\Delta=Z-PQ$. Factoring the denominator as $(1-Qt)(1+Ps)-\Delta ts$ gives
$$\sum_{\ell\ge0}\frac{(k)_\ell}{\ell!}\Delta^\ell(ts)^\ell(1-Qt)^{-k-\ell}(1+Ps)^{-k-\ell}.$$
Extracting coefficients with the Laguerre normalizations gives, with end mode indexing the row,
$$F^\ell=L(-P)\operatorname{diag}(\Delta^j)L(Q)^\top,\qquad L(\xi)=e^{\xi R_k},\qquad
(R_k)_{j,j-1}=\sqrt{j(k+j-1)}.$$
The subdiagonal entries of the nilpotent raising operator yield
$$L(\xi)_{nm}=\frac{d_n}{d_m}\frac{\xi^{n-m}}{(n-m)!},\quad n\ge m,\qquad d_n=\sqrt{n!(k)_n}.$$
Each triangular factor is diagonally scaled Toeplitz. Individual factors can have very large entries even when the complete transition is bounded. The streamed action splits $\Delta=\rho_L\rho_R$ and applies $L(-P)\operatorname{diag}(\rho_L^j)$ and $L(Q)\operatorname{diag}(\rho_R^j)$. It chooses the magnitudes to equalize $|P|+|\rho_L|$ and $|Q|+|\rho_R|$ when $\Delta\ne0$. For a factor $B_{ij}=L(\xi)_{ij}\rho^j$, the row update is
$$ B_{ij}=\sqrt{\frac{k+i-1}{i}}\left(\xi B_{i-1,j}+\rho\sqrt{\frac{j}{k+j-1}}\,B_{i-1,j-1}\right),\quad i\ge1.$$
The second summand vanishes at $j=0$. Start with $B_{00}=1$ and use zeros outside each triangular row. This moves the damping into the row recurrence and requires $O(N)$ temporary storage in addition to the coefficient arrays. Explicit unscaled factors are available when their entries fit in floating point. The stationary scalar uses the continuously tracked Möbius normalization. Backward pricing applies the ordinary transpose of the end-by-start matrix even for complex $z$.

The endpoint regression compares against the original IV.6.2 coefficient sum for $N=8,16$ and $z=0,8i,20i$. A second check specializes the IV.6.1 generating function at a fixed terminal argument and verifies the streamed action at $N=1280$, $z=200i$, $\tau=0.25$, where the individual unscaled factors overflow double precision.

For two factors, independent transitions act on separate variance axes. The resulting reference is the projection of the independent continuum semigroup. Subtracting it from the independent finite matrix exponential yields projection leakage. Subtracting the independent finite result from the correlated finite result yields the correlation response. The three contributions sum to the finite polynomial-block action. A $2\times2$ Möbius or $4\times4$ symplectic replacement for generic variance-block inverses is a C.13 research question. [Original two-endpoint derivation, IV.6](../original/04_special_functions_and_spectral_mathematics.md) · [C.8 symplectic reference](c8_mobius_and_symplectic_mathematics.md).

## C.12.14 — Observation and calibration actions

Write $B_0=\delta_x\otimes I_n$. The full kernel $K_\tau=e^{\tau G_P}B_0$ has $dn^2$ entries. The forward update for posterior $p$ and observed return $r$ requires only
$$\mathcal A_r^\top p=B_0^\top e^{\tau G_P^\top}(\varphi(-r)\otimes p).$$
Its single propagated column has $dn$ entries. For backward smoothing the factors apply in reverse order, including concurrent quote updates. Smoothing and reverse scores look up each observation on demand in both passes. A full kernel is reusable by duration across calls on the same filter. Its cache evicts the least recently used duration when another kernel would exceed the entry budget. An exact compressed calculation streams terminal variance columns and contracts the log axis against each distinct observed return, retaining $n^2$ entries for each such return. The directed action handles irregular durations and budgets too small for the compressed matrices. Storage guards concern kernel arrays and batches. Solver workspace and posterior history incur additional costs.

For $R=(\zeta I-G)^{-1}$,
$$R_i=RG_iR,\qquad R_{ij}=RG_{ij}R+RG_iRG_jR+RG_jRG_iR.$$
For $R_\tau=(\zeta I-\tau G)^{-1}$ at fixed duration,
$$\partial_i(e^{\tau G}B)=\frac1{2\pi i}\int_\Gamma e^\zeta[R_\tau\tau G_i R_\tau B+R_\tau B_i]\,d\zeta.$$
For mixed derivatives also include $R_{\tau,i}B_j$, $R_{\tau,j}B_i$ and $R_\tau B_{ij}$. An affine source contributes $\tau F/\zeta$ to the RHS along with its own derivatives. The C.10 implementation applies these recursions using the same factors for every compatible terminal function and structural direction, including the derivatives of posterior normalization. In compressed mode it contracts all required Taylor components for each terminal block and reuses the resulting matrices for repeated returns. A directional score computes the full value and derivative kernels in one augmented propagation when full kernels are selected. The observation planner accounts for the component count in its storage budget. [C.10 differentiation conventions](c10_derivatives_cumulants_and_calibration.md).

## C.12.15 — Engine and numerical selection

| Stage | Implemented operations |
| --- | --- |
| Numerical basis | Signed variance Laguerre bases, Householder projection, Cayley frequencies and boundary amplitudes, real integration tables and FFT geometry |
| Structural parameters | Canonical $A_0,A_1,A_2$, projected mark sequences and Gaussian scores |
| Ordinary action | Grouped tensor or raw cumulative differentiation with dense/FFT translation |
| Shifted action | Canonical variance blocks, exact Woodbury diffusion correction, residual correction or GMRES |
| Exponential action | Taylor, shift-and-invert Arnoldi with integrated residual check, or parabolic contour |
| Pricing, filtering and risk | Shared payoff or observation directions, forward/adjoint actions and analytical sensitivities exposed through the finite pricing and observation APIs |

`RealGenerator.canonical` exposes `polynomial(z)`, `shifted(shift,time,adjoint)`, `endpoint_reference` and `endpoint_completion`. `contour_action` returns the action and its diagnostics. `RealGenerator.last_contour` holds the latest accepted ordinary contour report.

The ordinary automatic propagator accounts for both the dense Cayley jump coupling and the canonical variance blocks. At large log cutoffs it uses raw differentiation and convolution to stay within the native log-matrix budget. Eligible smaller problems can fall back to Taylor when contour acceptance fails. The original Hermite marks, Taylor propagation and full-kernel filter are the defaults. Selecting integrated Gaussian marks changes the finite mark approximation. The same law must be used in the objective and its derivatives.

## C.12.16 — Acceptance, reproducibility and research scope

| Claim | Independent check or limit |
| --- | --- |
| Rank-one diffusion defect, Cayley phases, weak stiffness | Compare with the projected native derivative and a dense Hermitian eigensolve, including the boundary amplitude and norm |
| Translation, Gaussian coefficients and scores | Compare against split polynomial integration and independent adaptive Gaussian integration, including negative shifts and mean-sign changes |
| Displacement and variance polynomial | Reconstruct the projected jump and compare generator, adjoint and both measure endpoints with explicit finite matrices |
| Shifted solves, contour and Krylov | Check the full residual, enclosure, tails and per-column action against an independent exponential, including rejection cases |
| Endpoint factors | Compare against the original coefficient sum, complex block actions and the finite projection-leakage decomposition |
| Pricing, likelihood and calibration | Match prices, filtered and smoothed moments, scores and mixed Hessians at the same finite configuration, then measure the change when switching mark integration |

The research proposal to compress only the canonical correlation response remains open for the direct observation engine. The endpoint completion API evaluates the full finite polynomial block to obtain that response. The filter's compressed observation method instead contracts the log axis exactly for specified returns. The existing `Engine.train` and `Engine.evaluate(method="reduced")` use reduced bases for transform queries. Applying the C.5.A reduced-response equations to direct observation kernels requires a separate rank and residual study for those terminal states. [C.5.A reduced correlation response](c5_acceleration_supplement.md).

The reported crossover, recurrence instability and 20-node kernel speedup concern the specified experiments. The implemented shared-resolvent derivatives have finite equivalence tests. A production speedup for a 19-parameter market calibration, continuum convergence, and posterior positivity require additional evidence.

For comparable CPU timings set the BLAS environment before launching Python. The drivers write fresh results to standard output.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.spectral.jump_mark_methods
python -m benchmarks.spectral.contour_rules --case all --runs 2
python -m benchmarks.spectral.propagator_comparison
python -m pytest -q
```

The Laguerre driver compares independent integration, cached and uncached coefficient construction, fixed-order and adaptive real rules, the forward recurrence, complete projected matrices and batched translations. The contour driver records its node convention, setup and amortized costs, solve residuals and independent kernel errors. Its fixed-node experiment specifies the half-contour extent and endpoint convention explicitly. The supplied notes give node counts without those settings. Its optional GMRES comparison uses the same shifted native generator on both runs. Run `python -m benchmarks.spectral.propagator_comparison --case algebra` for the raw derivative identity, dense spectra, commutator singular values, and every column of the P and Q generators and their adjoints. The same driver compares mark laws on identical synthetic observations. Its `--case calibration` compares propagators at one fixed Hermite law, timing the analytical Jacobian, Hessian and optimizer separately.
