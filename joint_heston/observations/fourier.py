"""Exact-in-log return observation operators by Fourier inversion (V.3.1, C.9.11b).

For a bar of duration tau the observation matrix is

    M(r) = (1/2pi) int e^{-iur} expm(tau G(iu)) du,

where G(z) is the finite variance Galerkin generator with the log derivative
replaced by its symbol z. Only the variance basis is truncated; the log
coordinate and the Gaussian jump law are exact.

At z = iu the log factors of every generator term are complex scalars:
identity -> 1, D -> iu, D^2 -> -u^2 and the jump translation -> its
characteristic function. ``FourierLog`` represents each scalar as the real
2x2 block [[Re, -Im], [Im, Re]], so the existing real-space constructors
(``RealGenerator``, ``real_direction``, ``RealJet``) build the generator,
its structural tangent and its second-order jets at the frequency nodes
without duplicating any formula.

The integrand decays like a Gaussian in u. The full-line trapezoid rule with
step h is then exact up to frequency truncation and aliasing, by Poisson
summation: the computed density is sum_j p(r + 2 pi j / h). The frequency
cutoff is chosen a posteriori from the transform norm, and the step from a
tail half-width that is checked a posteriori on the reconstructed density.
"""

import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln

from ..pricing.realspace import RealGenerator

VALUE_PAIRS = (((0, 0),),)


def _complex_blocks(c):
    """Real 2x2 block-diagonal representation of complex scalars c."""
    c = np.asarray(c, complex)
    out = np.zeros((2 * len(c), 2 * len(c)))
    i = 2 * np.arange(len(c))
    out[i, i] = out[i + 1, i + 1] = c.real
    out[i + 1, i] = c.imag
    out[i, i + 1] = -c.imag
    return out


class FourierLog:
    """Log coordinate at fixed frequencies u, D acting as multiplication by iu."""

    jump_method = "exact"

    def __init__(self, u):
        self.u = np.asarray(u, float)
        self.z = 1j * self.u
        self.dim = 2 * len(self.u)

    @property
    def D1(self):
        return _complex_blocks(self.z)

    @property
    def D2(self):
        return _complex_blocks(self.z**2)

    def _law(self, mu, sigma):
        return np.exp(mu * self.z + 0.5 * (sigma * self.z) ** 2)

    def gaussian_jump(self, mu, sigma, nodes=None):
        return _complex_blocks(self._law(mu, sigma))

    def gaussian_moments(self, mu, sigma, nodes=None, order=2):
        """Gaussian jump symbol and its (mu, sigma) derivatives, exactly."""
        z, phi = self.z, self._law(mu, sigma)
        symbols = [phi, z * phi, sigma * z**2 * phi]
        if order == 2:
            symbols += [
                z**2 * phi,
                sigma * z**3 * phi,
                (z**2 + (sigma * z**2) ** 2) * phi,
            ]
        return tuple(_complex_blocks(s) for s in symbols)

    def gaussian_jump_direction(self, mu, sigma, dmu, dsigma, nodes=None):
        _, dm, ds = self.gaussian_moments(mu, sigma, order=1)
        return dmu * dm + dsigma * ds


def frequency_blocks(op, count):
    """Complex n x n blocks of a FourierLog Tensor3, one per frequency node."""
    a, b, _ = op.shape
    out = np.zeros((count, a * b, a * b), complex)
    i = 2 * np.arange(count)
    for q, (A, B, C) in op.terms:
        symbol = C[i, i] + 1j * C[i + 1, i]
        if np.any(symbol):
            out += (q * symbol)[:, None, None] * np.kron(B, A)[None]
    return out


class FourierObservation:
    """Return observation matrices, their tangents and jets for one filter."""

    def __init__(self, filter, rtol=1e-13, chunk=48, max_nodes=200_000):
        self.filter = filter
        self.engine = filter.engine
        self.measure = filter.generator.measure
        self.rtol = rtol
        self.chunk = chunk
        self.max_nodes = max_nodes
        self._grids = {}

    # -- generators at frequency nodes -------------------------------------
    def generator(self, u):
        return RealGenerator(self.engine, FourierLog(u), self.measure, jump_nodes=0)

    def exponentials(self, u, tau, operators=None, pairs=VALUE_PAIRS):
        """Stacked component exponentials, shape (components, nodes, n, n).

        operators(g) returns the generator-like Tensor3 list for pairs; the
        default is the generator alone. Components follow taylor_action:
        Y_k' = sum over (i, j) in pairs[k] of op_i Y_j, Y(0) = (I, 0, ...).
        """
        n = self.engine.variance_size
        m = len(pairs)
        out = np.empty((m, len(u), n, n), complex)
        for start in range(0, len(u), self.chunk):
            nodes = u[start : start + self.chunk]
            g = self.generator(nodes)
            ops = [g.G] if operators is None else operators(g)
            blocks = [frequency_blocks(op, len(nodes)) for op in ops]
            if m == 1:
                E = expm(tau * blocks[0])
                out[0, start : start + len(nodes)] = E
                continue
            big = np.zeros((len(nodes), m * n, m * n), complex)
            for k, products in enumerate(pairs):
                for i, j in products:
                    big[:, k * n : (k + 1) * n, j * n : (j + 1) * n] += blocks[i]
            E = expm(tau * big)[:, :, :n]
            out[:, start : start + len(nodes)] = E.reshape(
                len(nodes), m, n, n
            ).swapaxes(0, 1)
        return out

    # -- quadrature -----------------------------------------------------------
    def _half_width(self, tau):
        """Half-width beyond which the return density is negligible."""
        P = self.engine.params
        k = P.arr("k")
        theta = P.arr("theta_p" if self.measure == "P" else "theta_q")
        # Variance far in its stationary tail, gamma shape k.
        v_high = float(np.sum(theta * (1 + 12 / np.sqrt(k))))
        g = self.filter.generator
        width = 12 * np.sqrt(tau * v_high) + abs(g.drift) * tau
        lam_tau = g.lam * tau
        if lam_tau > 0:
            # Largest jump count with Poisson weight above the tolerance.
            counts = np.arange(1, 200)
            logw = counts * np.log(lam_tau) - gammaln(counts + 1)
            n_max = int(counts[logw > np.log(self.rtol * 1e-3)].max(initial=1))
            width += n_max * abs(g.mu) + 9 * np.sqrt(n_max) * P.sigma_j
        return width

    def _grid(self, tau, reach):
        key = (float(tau), float(reach))
        if key in self._grids:
            return self._grids[key]
        width = self._half_width(tau)
        while True:
            # Period 2 (reach + width): aliases of |r| <= reach lie beyond the tail.
            h = np.pi / (reach + width)
            us, Es = [], []
            scale = None
            j = 0
            while True:
                u = h * np.arange(j, j + self.chunk)
                E = self.exponentials(u, tau)[0]
                norms = np.abs(E).sum(axis=1).max(axis=1)
                if scale is None:
                    scale = norms[0]
                us.append(u)
                Es.append(E)
                j += self.chunk
                if norms[-self.chunk // 4 :].max() <= self.rtol * scale:
                    break
                if j >= self.max_nodes:
                    raise ArithmeticError(
                        f"Fourier observation transform still {norms[-1]:.1e} at u={u[-1]:.0f}"
                    )
            u = np.concatenate(us)
            E = np.concatenate(Es)
            w = np.full(len(u), h / np.pi)
            w[0] /= 2
            grid = (u, w, E)
            # A posteriori tail check: the density must be negligible at the
            # half-period, where the nearest alias of every |r| <= reach starts.
            edge = max(
                abs(self._contract(grid, reach + width)).max(),
                abs(self._contract(grid, -reach - width)).max(),
            )
            centre = abs(self._contract(grid, 0.0)).max()
            if edge <= self.rtol * centre:
                break
            width *= 2
        self._grids[key] = grid
        return grid

    @staticmethod
    def _contract(grid, r, E=None):
        u, w, E0 = grid
        E = E0 if E is None else E
        c = w * np.exp(-1j * u * r)
        return np.tensordot(c, E, 1).real

    def _reach(self, returns):
        r = float(np.max(np.abs(returns), initial=0.0))
        reach = 0.25
        while reach < r:
            reach *= 2
        return reach

    # -- public observation API ----------------------------------------------
    def matrix(self, r, tau, reach=None):
        grid = self._grid(tau, self._reach([r]) if reach is None else reach)
        return self._contract(grid, r)

    def plan(self, returns, durations, operators=None, pairs=VALUE_PAIRS):
        """Per-observation component matrices; reuses exponentials by duration."""
        returns = np.asarray(returns, float)
        durations = np.broadcast_to(durations, returns.shape)
        reach = self._reach(returns)
        components = {}

        def at(index):
            r, t = returns[index], float(durations[index])
            grid = self._grid(t, reach)
            if operators is None:
                return (self._contract(grid, r),)
            if t not in components:
                components[t] = self.exponentials(grid[0], t, operators, pairs)
            return tuple(self._contract(grid, r, E) for E in components[t])

        return at
