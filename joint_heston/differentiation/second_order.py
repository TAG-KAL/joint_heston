"""Two-direction second-order forward calculus for the finite canonical solver.
Four Taylor coefficients (1, y, x, xy); the xy coefficient is the ordinary
mixed derivative. No differencing of parameters or quadrature nodes.
Uses the same full/triangular/frozen-reduced finite approximations as Engine.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh, expm
from scipy.special import digamma, gammaln, polygamma

from ..analytical.mobius import scalar_solution
from ..spectral import Tensor
from ..spectral.density import density_batches
from ..spectral.variance_connection import multiplication_family
from ..spectral.variance_multiplication import unit_gram
from ..statistics.jets import Series, _jet_action
from .propagation import ring_propagate
from .structural import NAMES, natural_vector

IDX = ((0, 0), (0, 1), (1, 0), (1, 1))
RING = Series((1, 1))


class Jet:
    __array_priority__ = 1000

    def __init__(self, v, y=0, x=0, xy=0):
        v = np.asarray(v)
        self.a = tuple(
            np.broadcast_to(np.asarray(z, dtype=np.result_type(v, z, float)), v.shape)
            for z in (v, y, x, xy)
        )

    @property
    def v(self):
        return self.a[0]

    @classmethod
    def pack(cls, a):
        return cls(*a)

    def __getitem__(self, i):
        return Jet.pack([a[i] for a in self.a])

    @property
    def T(self):
        return Jet.pack([a.T for a in self.a])

    def sum(self, axis=None):
        return Jet.pack([a.sum(axis) for a in self.a])

    def __add__(self, b):
        b = asjet(b)
        return Jet.pack([x + y for x, y in zip(self.a, b.a)])

    __radd__ = __add__

    def __neg__(self):
        return Jet.pack([-x for x in self.a])

    def __sub__(self, b):
        return self + -asjet(b)

    def __rsub__(self, b):
        return asjet(b) + -self

    def __mul__(self, b):
        b = asjet(b)
        return Jet.pack([sum(self.a[i] * b.a[j] for i, j in ps) for ps in RING.pairs])

    __rmul__ = __mul__

    def __matmul__(self, b):
        b = asjet(b)
        return Jet.pack([sum(self.a[i] @ b.a[j] for i, j in ps) for ps in RING.pairs])

    def __rmatmul__(self, b):
        return asjet(b) @ self

    def fun(self, f, f1, f2):
        v, y, x, xy = self.a
        return Jet(f(v), f1(v) * y, f1(v) * x, f1(v) * xy + f2(v) * x * y)

    def inv(self):
        return self.fun(lambda v: 1 / v, lambda v: -1 / v**2, lambda v: 2 / v**3)

    def __truediv__(self, b):
        return self * asjet(b).inv()

    def __rtruediv__(self, b):
        return asjet(b) * self.inv()

    def __pow__(self, p):
        if isinstance(p, int) and p >= 0:
            a = Jet(np.ones_like(self.v))
            for _ in range(p):
                a = a * self
            return a
        return (self.log() * p).exp()

    def log(self):
        return self.fun(np.log, lambda v: 1 / v, lambda v: -1 / v**2)

    def exp(self):
        return self.fun(np.exp, np.exp, np.exp)

    def sqrt(self):
        return self.fun(np.sqrt, lambda v: 0.5 / np.sqrt(v), lambda v: -0.25 / v**1.5)

    def lgamma(self):
        return self.fun(gammaln, digamma, lambda v: polygamma(1, v))


def asjet(a):
    return a if isinstance(a, Jet) else Jet(a)


def stack(a, axis=0):
    a = list(map(asjet, a))
    return Jet.pack([np.stack([x.a[i] for x in a], axis=axis) for i in range(4)])


def mat(rows):
    return stack([stack(r) for r in rows])


def diag(a, k=0):
    return Jet.pack([np.diag(x, k) for x in asjet(a).a])


def outer(a, b):
    return asjet(a)[:, None] * asjet(b)[None, :]


def solve(A, B):
    A = asjet(A)
    B = asjet(B)
    y = []
    for k, ps in enumerate(RING.pairs):
        y.append(
            np.linalg.solve(
                A.v,
                B.a[k] - sum((A.a[i] @ y[j] for i, j in ps if i), np.zeros_like(B.v)),
            )
        )
    return Jet.pack(y)


def eigenrule(J, mass):
    """Derivative of a symmetric simple-spectrum Jacobi eigensystem."""
    v, U = eigh(J.v)
    Y = U.T @ J.a[1] @ U
    X = U.T @ J.a[2] @ U
    XY = U.T @ J.a[3] @ U
    gap = v[None, :] - v[:, None]
    mask = ~np.eye(len(v), dtype=bool)
    Ky = np.divide(Y, gap, out=np.zeros_like(Y), where=mask)
    Kx = np.divide(X, gap, out=np.zeros_like(X), where=mask)
    vy = np.diag(Y)
    vx = np.diag(X)
    F = XY + X @ Ky + Y @ Kx - Ky * vx[None, :] - Kx * vy[None, :]
    Kxy = np.divide(F, gap, out=np.zeros_like(F), where=mask)
    Kxy[np.diag_indices(len(v))] = -np.sum(Kx * Ky, axis=0)
    vxy = np.diag(F)
    u = Jet(U[0], (U @ Ky)[0], (U @ Kx)[0], (U @ Kxy)[0])
    return Jet(v, vy, vx, vxy), mass * u * u


@lru_cache(maxsize=32)
def _laguerre_shape_rule(n, shape):
    # The only moving quadrature parameter is the gamma shape.
    k = Jet(shape, 1.0, 1.0)
    j = np.arange(n)
    i = j[1:]
    off = (i * (i + k - 1)).sqrt()
    return eigenrule(diag(2 * j + k) + diag(off, 1) + diag(off, -1), Jet(1.0))


def laguerre(n, k):
    k = asjet(k)
    nodes, weights = _laguerre_shape_rule(n, float(k.v))

    def compose(rule):
        base, first, _, second = rule.a
        return Jet(
            base,
            first * k.a[1],
            first * k.a[2],
            first * k.a[3] + second * k.a[1] * k.a[2],
        )

    return compose(nodes), compose(weights)


def jacobi(n, k):
    a = k - 2
    j = np.arange(1, n)
    t = 2 * j + a
    off = 2 * j * (j + a) / (t * (t * t - 1).sqrt())
    D = stack([-a / (a + 2)] + [(-a * a / (t * (t + 2)))[i] for i in range(n - 1)])
    x, w = eigenrule(diag(D) + diag(off, 1) + diag(off, -1), 1 / (k - 1))
    return (x + 1) / 2, w


class BasisJet:
    def __init__(self, k, s, n):
        self.k = k
        self.s = s
        self.n = n
        j = np.arange(n)
        off = (j[1:] * (j[1:] + k - 1)).sqrt()
        self.J = diag(2 * j + k) + diag(off, 1) + diag(off, -1)
        self.T = diag(j) + diag(off, 1)
        lq = 0.5 * (Jet(gammaln(j + 1)) + k.lgamma() - (k + j).lgamma())
        D = ((lq[None, :] - lq[:, None]).exp() / s) * np.triu(
            (-1.0) ** (j[:, None] + j[None, :] + 1), 1
        )
        self.D = D
        self.R = self.multiply(0.5, Jet(0.0))
        self.P = self.R @ D

    def values(self, v):
        x = asjet(v) / self.s
        k = self.k
        L = [Jet(np.ones_like(x.v))]
        if self.n > 1:
            L.append((x - k) / k.sqrt())
        for n in range(1, self.n - 1):
            L.append(
                ((x - 2 * n - k) * L[-1] - (n * (n + k - 1)).sqrt() * L[-2])
                / ((n + 1) * (n + k)).sqrt()
            )
        return stack(L)

    def multiply(self, delta, t):
        return self.multiply_family((delta,), t)[0]

    def multiply_family(self, powers, t):
        t = asjet(t)
        k, s = self.k, self.s
        y, x, xy = (tuple(v.a[j] for v in (k, s, t)) for j in (1, 2, 3))
        has_x, has_y, has_xy = (any(np.any(w) for w in v) for v in (x, y, xy))
        order = 2 if has_x and has_y else int(has_x or has_y or has_xy)
        tx, ty, txy = (np.any(w[2]) for w in (x, y, xy))
        tilt_order = 2 if tx and ty else int(tx or ty or txy)
        if t.v.ndim == 0 and t.v == 0 and tilt_order == 0 and len(powers) == 1:
            # The un-tilted shape Gram is common to all physical scales.
            dk_order = 2 if k.a[1] and k.a[2] else int(any(v != 0 for v in k.a[1:]))
            value, *derivatives = unit_gram(self.n, float(k.v), powers[0], 0, dk_order)
            first = derivatives[0] if dk_order else 0
            mixed = first * xy[0]
            if dk_order == 2:
                mixed = mixed + derivatives[1] * x[0] * y[0]
            return [s ** powers[0] * Jet(value, first * y[0], first * x[0], mixed)]
        jets = multiplication_family(
            self.n,
            float(k.v),
            float(s.v),
            powers,
            t.v,
            order,
            tilt_order,
        )
        return [
            Jet(B.value, B.first(y), B.first(x), B.first(xy) + B.mixed(x, y))
            for B in jets
        ]

    def project(self, p):
        den = 1 - self.s * p
        rho = self.s * p / den
        L = [(-self.k * den.log()).exp()]
        for n in range(self.n - 1):
            L.append(L[-1] * ((self.k + n) / (n + 1)).sqrt() * rho)
        return stack(L)


def parameters(P, d, e, mixed=None):
    x = natural_vector(P)
    a = Jet(x, e, d, 0 if mixed is None else mixed)
    kp, k, s, rho, kq = [a[:10][i::5] for i in range(5)]
    aa, bb, c12, c21, lp, lq, sj, mu, m = [a[i] for i in range(10, 19)]
    sig = (2 * kp * s).sqrt()
    delta = kq - kp
    if P.restricted_mode:
        if d[17] or e[17] or (mixed is not None and mixed[17]):
            raise ValueError(
                "Derived restricted mean cannot be differentiated independently"
            )
        mu = (1 + (P.r - P.q - m) / lq).log() - sj * sj / 2
    pi = (
        m + lq * ((mu + sj * sj / 2).exp() - 1) - P.r + P.q
        if not P.restricted_mode
        else Jet(0.0)
    )
    C = mat(
        [
            [1, rho[0], aa, c12],
            [rho[0], 1, c21, bb],
            [aa, c21, 1, rho[1]],
            [c12, bb, rho[1], 1],
        ]
    )
    L = mat([[0, aa / 2], [delta[0] / sig[0], 0], [aa / 2, 0], [0, delta[1] / sig[1]]])
    EE = Jet(np.array([[1, 0], [0, 0], [0, 1], [0, 0.0]]))
    N = L.T @ solve(C, L)
    M = L.T @ solve(C, EE)
    M = (M + M.T) / 2
    H = EE.T @ solve(C, EE)
    return kp, k, s, rho, kq, aa, bb, c12, c21, lp, lq, sj, mu, m, sig, pi, N, M, H


def _tensor(shape, terms):
    res = [[] for _ in range(4)]
    for q, A, B in terms:
        q, A, B = map(asjet, (q, A, B))
        for r, ps in enumerate(RING.pairs):
            for i, j in ps:
                for l, m in RING.pairs[j]:
                    if q.a[i] != 0 and np.any(A.a[l]) and np.any(B.a[m]):
                        res[r].append((q.a[i].item(), A.a[l], B.a[m]))
    return [Tensor(shape, t) for t in res]


def exp_action(A, x, t):
    n = A.v.shape[0]
    M = np.zeros((4 * n, 4 * n), complex)
    for k, ps in enumerate(RING.pairs):
        for i, j in ps:
            M[k * n : (k + 1) * n, j * n : (j + 1) * n] = A.a[i]
    y = (expm(t * M) @ np.concatenate(x.a)).reshape(4, n)
    return Jet.pack(y)


@dataclass(frozen=True)
class SecondSensitivity:
    value: complex
    first_x: complex
    first_y: complex
    mixed: complex
    method: str
    notes: str = "Analytic mixed derivative of fixed finite approximation; continuum derivative convergence unverified."


def structural_second(E, A, t, v, direction_x, direction_y=None, method="triangular"):
    E._check(A, t, v)
    E.initial(A.p)
    P = E.params
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (19,) or e.shape != (19,) or not np.isfinite([d, e]).all():
        raise ValueError("Expected 19 natural-coordinate directions")
    if method not in ("full", "triangular", "reduced"):
        raise ValueError("Unsupported second-order approximation")
    kp, k, s, rho, kq, aa, bb, c12, c21, lp, lq, sj, mu, m, sig, pi, N, M, H = (
        parameters(P, d, e)
    )
    z, w, xi = A.z, A.omega, A.xi
    ww = w * (w - 1)
    eta = rho * sig
    alpha = kp * s
    b = eta * z - kp - w * (kq - kp)
    c = (
        0.5 * z * (z - 1)
        + 0.5 * ww * stack([N[0, 0], N[1, 1]])
        + np.asarray(A.gamma[:2])
    )
    cross = aa * z * (z - w) + ww * N[0, 1] + A.gamma[2]
    sj2 = sj * sj
    AJ = 1 - 2 * sj2 * xi
    BJ = z + w * mu / sj2
    logJ = (
        (1 - w) * lp.log()
        + w * lq.log()
        - 0.5 * AJ.log()
        + sj2 * BJ * BJ / (2 * AJ)
        - w * mu * mu / (2 * sj2)
    )
    j = (m - w * pi) * z + logJ.exp() - (1 - w) * lp - w * lq
    # Complex log reference projections require branch-consistent complex arithmetic.
    p = [complex(x) for x in A.p]
    sh = E.variance_shape
    a, h = [BasisJet(k[i], s[i], n) for i, n in enumerate(sh)]
    I, J = (np.eye(n) for n in sh)
    base = []
    single = [
        -diag(np.arange(B.n)) * kp[i] + (b[i] + kp[i]) * B.T + c[i] * s[i] * B.J
        for i, B in enumerate((a, h))
    ]
    base = [(1, single[0], J), (1, I, single[1]), (j, I, J)]
    ext = [
        (cross, a.R, h.R),
        (z * c12 * sig[1], a.R, h.P),
        (z * c21 * sig[0], a.P, h.R),
        (bb * sig[0] * sig[1], a.P, h.P),
    ]
    if ww != 0 and any(np.any(x) for x in pi.a):
        ks = k.sum()
        if ks.v <= 1:
            raise ValueError("Density Hessian requires k1+k2>1")
        xs, ws = jacobi(E.density_nodes, ks)
        scale = 1 / (s[0] * s[1]).sqrt()
        tq = scale * xs / (1 - xs)
        weights = ws * scale * (-ks * (1 - xs).log()).exp()
        # Six factor fields plus their raised powers are live in the full jet.
        for block in density_batches(E.density_nodes, E.bases, fields=6):
            u = a.multiply_family((0, 0.5, 1), tq[block])
            vj = h.multiply_family((0, 0.5, 1), tq[block])
            for row, i in enumerate(range(block.start, block.stop)):
                Q = weights[i] * (2 * pi * M + pi * pi * tq[i] * H)
                ext.extend(
                    [
                        (ww / 2 * Q[0, 0], u[2][row], vj[0][row]),
                        (ww / 2 * Q[1, 1], u[0][row], vj[2][row]),
                        (ww * Q[0, 1], u[1][row], vj[1][row]),
                    ]
                )
    ops = _tensor(sh, base + ext)
    refs = _tensor(sh, base)
    init = outer(a.project(p[0]), h.project(p[1]))
    l1, l2 = a.values(v[0]), h.values(v[1])
    ev = outer(l1, l2)
    if method == "reduced":
        if E.reduction is None:
            raise ValueError("Train frozen reduction first")
        U, V = E.reduction
        ops = [g.reduce(U, V) for g in ops]
        refs = [g.reduce(U, V) for g in refs]
        init = U.T @ init @ V
        ev = U.T @ ev @ V
    initial = np.array([x.ravel(order="F") for x in init.a])

    def propagate(generators, independent):
        if method == "reduced":
            return _jet_action(generators, RING, initial, t)
        # Exact one-factor ring exponential (reference); dense or Krylov (full).
        values = ring_propagate(
            RING.pairs,
            generators,
            [x.reshape(init.a[0].shape, order="F") for x in initial],
            t,
            independent,
        )
        return np.stack([x.ravel(order="F") for x in values])

    res = Jet.pack(propagate(ops, False))
    evaljet = Jet.pack([x.ravel(order="F") for x in ev.a])
    out = (res * evaljet).sum()
    if method != "full":
        out = out - (Jet.pack(propagate(refs, True)) * evaljet).sum()
        C = t * j
        for i in range(2):
            H0 = mat([[b[i], c[i]], [-alpha[i], 0]])
            xy = exp_action(H0, Jet(np.array([p[i], 1.0])), t)
            D = xy[0] / xy[1]
            logy = xy[1].log()
            _, branch = scalar_solution(float(alpha[i].v), b[i].v, c[i].v, p[i], t)
            logy = Jet(branch, *logy.a[1:])
            C = C + D * v[i] - k[i] * logy
        out = out + C.exp()
    return SecondSensitivity(
        complex(out.a[0]),
        complex(out.a[2]),
        complex(out.a[1]),
        complex(out.a[3]),
        method,
    )


def structural_hessian(E, A, t, v, indices=None, method="triangular"):
    ids = tuple(
        (i for i in range(19) if not E.params.restricted_mode or i != 17)
        if indices is None
        else indices
    )
    directions = np.eye(19)[list(ids)]
    H = np.zeros((len(ids), len(ids)), complex)
    g = np.zeros(len(ids), complex)
    value = None
    for i, d in enumerate(directions):
        for j in range(i + 1):
            r = structural_second(E, A, t, v, d, directions[j], method)
            H[i, j] = H[j, i] = r.mixed
            g[i] = r.first_x
            value = r.value
    return {
        "value": value,
        "gradient": g,
        "hessian": H,
        "names": tuple(NAMES[i] for i in ids),
        "method": method,
    }
