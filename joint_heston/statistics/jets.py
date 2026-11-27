"""Selective multivariate Taylor propagation of the universal transform.
All eight argument coordinates, rectangular multi-index order selection.
Finite exact triangular/full jet systems; no Fourier inversion or differencing.
"""

from dataclasses import dataclass, replace
from itertools import product
from math import factorial, prod

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from ..analytical.mobius import scalar_solution
from ..spectral import Tensor

NAMES = ("z", "p1", "p2", "omega", "gamma1", "gamma2", "gamma_cross", "xi")


class Series:
    """Truncated multivariate series ring, stored in normalized Taylor coefficients."""

    def __init__(self, orders):
        self.orders = tuple(orders)
        self.idx = tuple(
            sorted(product(*(range(n + 1) for n in orders)), key=lambda a: (sum(a), a))
        )
        self.lookup = {x: i for i, x in enumerate(self.idx)}
        self.n = len(self.idx)
        self.degree = sum(orders)
        self.zero = self.idx[0]
        self.pairs = []
        for alpha in self.idx:
            self.pairs.append(
                [
                    (i, self.lookup[tuple(a - b for a, b in zip(alpha, beta))])
                    for i, beta in enumerate(self.idx)
                    if all(b <= a for a, b in zip(alpha, beta))
                ]
            )

    def const(self, x):
        a = np.zeros(self.n, complex)
        a[0] = x
        return a

    def var(self, x, i):
        a = self.const(x)
        idx = list(self.zero)
        idx[i] = 1
        a[self.lookup[tuple(idx)]] = 1
        return a

    def mul(self, a, b):
        return np.array([sum(a[i] * b[j] for i, j in ps) for ps in self.pairs])

    def inv(self, a):
        out = self.const(1 / a[0])
        for k in range(1, self.n):
            out[k] = -sum(a[i] * out[j] for i, j in self.pairs[k] if i != 0) / a[0]
        return out

    def log(self, a, base=None):
        z = a / a[0]
        z[0] = 0
        out = self.const(np.log(a[0]) if base is None else base)
        power = self.const(1.0)
        for i in range(1, self.degree + 1):
            power = self.mul(power, z)
            out += (-1) ** (i + 1) * power / i
        return out

    def exp(self, a):
        z = a.copy()
        z[0] = 0
        out = self.const(1.0)
        power = out.copy()
        for i in range(1, self.degree + 1):
            power = self.mul(power, z) / i
            out += power
        return np.exp(a[0]) * out


@dataclass(frozen=True)
class TransformJet:
    names: tuple
    derivatives: dict
    cumulants: dict | None
    method: str
    notes: str = "Finite numerical transform derivatives; continuum convergence and moment neighborhood require separate checks."

    @property
    def value(self):
        return self.derivatives[(0,) * len(self.names)]


def _jet_action(ops, ring, initial, tau):
    n = int(np.prod(ops[0].shape))
    count = ring.n
    sh = ops[0].shape
    nonzero = [[(i, j) for i, j in pairs if ops[i].terms] for pairs in ring.pairs]

    def mv(x):
        x = np.asarray(x).reshape(count, n)
        return np.concatenate(
            [
                sum(
                    (ops[i].action(x[j].reshape(sh, order="F")) for i, j in ps),
                    np.zeros(sh, complex),
                ).ravel(order="F")
                for ps in nonzero
            ]
        )

    def rmv(x):
        x = np.asarray(x).reshape(count, n)
        Y = [np.zeros(sh, complex) for _ in range(count)]
        for k, ps in enumerate(nonzero):
            for i, j in ps:
                Y[j] += ops[i].adjoint(x[k].reshape(sh, order="F"))
        return np.concatenate([y.ravel(order="F") for y in Y])

    G = LinearOperator(
        (n * count, n * count), matvec=mv, rmatvec=rmv, dtype=np.complex128
    )
    return expm_multiply(
        tau * G, initial.reshape(-1), traceA=tau * count * ops[0].trace
    ).reshape(count, n)


def _scalar_jet(r, alpha, b, c, p, tau):
    n = r.n
    A = np.zeros((2 * n, 2 * n), complex)
    blocks = np.array([[[b[i], c[i]], [-alpha if i == 0 else 0, 0]] for i in range(n)])
    for k, ps in enumerate(r.pairs):
        for i, j in ps:
            A[2 * k : 2 * k + 2, 2 * j : 2 * j + 2] = blocks[i]
    x0 = np.zeros((n, 2), complex)
    x0[:, 0] = p
    x0[0, 1] = 1.0
    X = expm_multiply(tau * A, x0.ravel()).reshape(n, 2)
    D = r.mul(X[:, 0], r.inv(X[:, 1]))
    _, logy = scalar_solution(alpha, b[0], c[0], p[0], tau)
    return D, r.log(X[:, 1], logy)


def mixed_jet(
    E, args, tau, v, orders, method="triangular", max_blocks=64, check_neighborhood=True
):
    """orders e.g. {'z':2,'gamma_cross':1}; returns raw mixed moments and log derivatives.
    Only selected orders are propagated. Reduced and continuum reference variants
    are not silently differentiated via another method.
    """
    if method not in ("full", "triangular"):
        raise ValueError("Jet method must be full or triangular")
    names = tuple(orders)
    if (
        not names
        or any(k not in NAMES for k in names)
        or any(not isinstance(n, int) or n < 1 for n in orders.values())
    ):
        raise ValueError("Positive selected derivative orders required")
    if prod(n + 1 for n in orders.values()) > max_blocks:
        raise ValueError("Jet block budget exceeded")
    P = E.params
    E._check(args, tau, v)

    def perturb(name, h):
        if name == "p1" or name == "p2":
            p = list(args.p)
            p[int(name[-1]) - 1] += h
            return replace(args, p=tuple(p))
        if name.startswith("gamma"):
            g = list(args.gamma)
            g[("gamma1", "gamma2", "gamma_cross").index(name)] += h
            return replace(args, gamma=tuple(g))
        return replace(args, **{name: getattr(args, name) + h})

    if check_neighborhood and tau > 0:
        from ..admissibility import certify

        for name in names:
            if not any(
                all(
                    certify(P, perturb(name, sg * h), tau, v).certified
                    for sg in (-1, 1)
                )
                for h in (1e-4, 1e-6, 1e-8)
            ):
                raise ValueError(
                    "No certified two-sided moment neighborhood in "
                    + name
                    + "; may exist but is unclassified"
                )
    R = Series(tuple(orders.values()))
    vals = (args.z, *args.p, args.omega, *args.gamma, args.xi)
    s = {
        k: (R.var(x, names.index(k)) if k in names else R.const(x))
        for k, x in zip(NAMES, vals)
    }
    z, w, xi = s["z"], s["omega"], s["xi"]
    one = R.const(1)
    ww = R.mul(w, w - one)
    N = P.density_matrices[2]
    kp = P.arr("kappa_p")
    kq = P.arr("kappa_q")
    eta = P.arr("eta")
    sig = P.arr("sigma")
    sj = P.sigma_j**2
    mu = P.mu_j_q
    b = [eta[i] * z - kp[i] * one - (kq[i] - kp[i]) * w for i in range(2)]
    c = [
        0.5 * R.mul(z, z - one) + 0.5 * N[i, i] * ww + s["gamma" + str(i + 1)]
        for i in range(2)
    ]
    cross = P.a * R.mul(z, z - w) + N[0, 1] * ww + s["gamma_cross"]
    AJ = one - 2 * sj * xi
    BJ = z + mu / sj * w
    logJ = (
        (one - w) * np.log(P.lambda_p)
        + w * np.log(P.lambda_q)
        - 0.5 * R.log(AJ)
        + sj / 2 * R.mul(R.mul(BJ, BJ), R.inv(AJ))
        - w * mu**2 / (2 * sj)
    )
    j = (
        R.mul(P.m * one - P.premium * w, z)
        + R.exp(logJ)
        - (one - w) * P.lambda_p
        - w * P.lambda_q
    )
    a, d = E.bases
    I, J = np.eye(a.n), np.eye(d.n)
    full = []
    ref = []
    initial = []
    for k, idx in enumerate(R.idx):
        f = [
            (b[i][k] + (kp[i] if k == 0 else 0)) * bas.T
            + c[i][k] * bas.s * bas.J
            + (np.diag(-np.arange(bas.n) * kp[i]) if k == 0 else 0)
            for i, bas in enumerate(E.bases)
        ]
        base = [(1, f[0], J), (1, I, f[1]), (j[k], I, J)]
        extras = [
            (cross[k], a.R, d.R),
            (P.c12 * sig[1] * z[k], a.R, d.P),
            (P.c21 * sig[0] * z[k], a.P, d.R),
            (P.b * sig.prod() if k == 0 else 0, a.P, d.P),
        ]
        if ww[k] != 0 and P.premium != 0:
            extras.extend((ww[k] / 2 * q, B, C) for q, B, C in E.density)
        ref.append(Tensor((a.n, d.n), base))
        full.append(Tensor((a.n, d.n), base + extras))
        if any(n and name not in ("p1", "p2") for name, n in zip(names, idx)):
            X = np.zeros((a.n, d.n), complex)
        else:
            n1 = idx[names.index("p1")] if "p1" in names else 0
            n2 = idx[names.index("p2")] if "p2" in names else 0
            X = np.outer(a.project(args.p[0], n1), d.project(args.p[1], n2)) / (
                factorial(n1) * factorial(n2)
            )
        initial.append(X.ravel(order="F"))
    l1, l2 = E.evaluation(v)
    ev = np.kron(l2, l1)
    Y = _jet_action(full, R, np.array(initial), tau) @ ev
    if method == "triangular":
        Y -= _jet_action(ref, R, np.array(initial), tau) @ ev
        C = tau * j
        for i, f in enumerate(P.factors):
            D, logy = _scalar_jet(R, f.alpha, b[i], c[i], s["p" + str(i + 1)], tau)
            C = C + D * v[i] - f.k * logy
        Y += R.exp(C)
    # Use exact branch-aware base coefficients for regular transform (only roundoff difference).
    normal = np.array([prod(factorial(n) for n in idx) for idx in R.idx])
    K = R.log(Y) if abs(Y[0]) > 1e-14 else None
    return TransformJet(
        names,
        dict(zip(R.idx, Y * normal)),
        None if K is None else dict(zip(R.idx, K * normal)),
        method,
    )
