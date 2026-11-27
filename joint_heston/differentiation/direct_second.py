"""Analytic second-order European pricing in the direct Laguerre solver.
Gaussian jump translation includes the distributional derivative of the
piecewise-smooth trial basis at zero. No Fourier or finite differences.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import ndtr, roots_hermitenorm

from ..contracts import Option
from ..direct import Tensor3
from .second_order import (
    RING,
    BasisJet,
    Jet,
    SecondSensitivity,
    asjet,
    diag,
    outer,
    parameters,
)


def translation_second(log, y):
    # f'' = classical half-line derivative + jump(f') delta_0.
    n = log.n
    s = np.sqrt(log.scale)
    jump = np.r_[np.full(n, s), np.full(n, -s)] @ log.raw_D @ log.T
    return log.T.T @ log.raw_translate(y) @ log.raw_D @ log.raw_D @ log.T + np.outer(
        log.values(-y), jump
    )


def jump_jet(log, mu, sig, nodes):
    if hasattr(log, "lo"):
        # Direct killed-domain Gaussian density quadrature. Jumps outside domain
        # are killed exactly as in DirichletLogBasis.gaussian_jump.
        dx = log.x[None, :] - log.x[:, None] - mu
        K = (-0.5 * (dx / sig) ** 2).exp() / (np.sqrt(2 * np.pi) * sig)
        B = log.B * log.w
        return B @ K @ B.T
    z, w = roots_hermitenorm(nodes)
    out = Jet(np.zeros((log.dim, log.dim)))
    for x, p in zip(z, w / np.sqrt(2 * np.pi)):
        y = mu + sig * x
        D = log.translate_derivative(float(y.v))
        D2 = translation_second(log, float(y.v))
        out += p * Jet(
            log.translate(float(y.v)),
            D * y.a[1],
            D * y.a[2],
            D * y.a[3] + D2 * y.a[1] * y.a[2],
        )
    return out


def tensor3(shape, terms):
    result = [[] for _ in range(4)]
    for q, ABC in terms:
        q = asjet(q)
        A, B, C = map(asjet, ABC)
        for k, pairs in enumerate(RING.pairs):
            for i, j in pairs:
                for l, m in RING.pairs[j]:
                    for a, b in RING.pairs[m]:
                        if (
                            q.a[i] != 0
                            and np.any(A.a[l])
                            and np.any(B.a[a])
                            and np.any(C.a[b])
                        ):
                            result[k].append((float(q.a[i]), (A.a[l], B.a[a], C.a[b])))
    return [Tensor3(shape, r) for r in result]


def propagate(ops, source, initial, t):
    N = ops[0].size
    sh = ops[0].shape

    def mv(x):
        X = np.asarray(x).reshape(4, N + 1)
        Y = np.zeros_like(X)
        for k, ps in enumerate(RING.pairs):
            for i, j in ps:
                Y[k, :N] += ops[i].action(X[j, :N]) + source[i] * X[j, N]
        return Y.ravel()

    def rmv(x):
        X = np.asarray(x).reshape(4, N + 1)
        Y = np.zeros_like(X)
        for k, ps in enumerate(RING.pairs):
            for i, j in ps:
                Y[j, :N] += ops[i].action(X[k, :N], True)
                Y[j, N] += source[i] @ X[k, :N]
        return Y.ravel()

    G = LinearOperator((4 * (N + 1),) * 2, matvec=mv, rmatvec=rmv, dtype=float)
    X = np.zeros((4, N + 1))
    init = asjet(initial)
    X[:, :N] = np.array([a.ravel(order="F") for a in init.a])
    X[0, N] = 1.0
    Y = expm_multiply(t * G, X.ravel(), traceA=4 * t * ops[0].trace).reshape(4, N + 1)
    return Jet.pack([x[:N].reshape(sh, order="F") for x in Y])


def direct_second(pricer, o, S, v, direction_x, direction_y=None):
    if not isinstance(o, Option) or o.exercise or pricer._compressors:
        raise ValueError("Unreduced European only")
    E = pricer.engine
    P = E.params
    d = np.asarray(direction_x, float)
    e = d if direction_y is None else np.asarray(direction_y, float)
    if d.shape != (19,) or e.shape != (19,) or not np.isfinite([d, e]).all():
        raise ValueError("Expected natural coordinate directions")
    stock, fun, left, right = pricer._payoff(o)
    s0 = pricer.solver(stock)
    log = s0.log
    N = log.dim
    I, J, K = np.eye(E.n), np.eye(E.n), np.eye(N)
    D, H = log.D1, log.D2
    stock = int(stock)
    x0 = np.log(S / o.strike)
    scale = S if stock else o.strike if o.payoff == "vanilla" else o.cash
    if o.maturity == 0:
        return SecondSensitivity(pricer.price(o, S, v), 0.0, 0.0, 0.0, "direct")
    kp, k, s, rho, kq, aa, bb, c12, c21, _lp, lq, sj, mu, _m, sig, _pi, _, _, _ = (
        parameters(P, d, e)
    )
    eta = rho * sig
    chi = lq * ((mu + sj * sj / 2).exp() - 1)
    drift = P.r - P.q - chi
    lam = lq * (mu + sj * sj / 2).exp() if stock else lq
    mu = mu + sj * sj if stock else mu
    a, b = [BasisJet(k[i], s[i], E.n) for i in range(2)]
    base = [
        -diag(np.arange(E.n)) * kp[i] + (kp[i] - kq[i]) * x.T
        for i, x in enumerate((a, b))
    ]
    va = s[0] * a.J
    vb = s[1] * b.J
    d12 = bb * sig[0] * sig[1]
    Hd = H + (-1 + 2 * stock) * D
    W = D + stock * K
    terms = [
        (1, (base[0], J, K)),
        (1, (I, base[1], K)),
        (d12, (a.P, b.P, K)),
        (drift, (I, J, D)),
        (lam, (I, J, jump_jet(log, mu, sj, s0.generator.jump_nodes) - K)),
        (0.5, (va, J, Hd)),
        (0.5, (I, vb, Hd)),
        (aa, (a.R, b.R, Hd)),
        (eta[0], (a.T, J, W)),
        (eta[1], (I, b.T, W)),
        (c21 * sig[0], (a.P, b.R, W)),
        (c12 * sig[1], (a.R, b.P, W)),
    ]
    ops = tensor3((E.n, E.n, N), terms)
    x, w, L = s0.quadrature()
    width = s0.width
    d1 = (right - left) * np.exp(-0.5 * (x / width) ** 2) / (width * np.sqrt(2 * np.pi))
    d2 = -x / width**2 * d1
    z = (x + mu) / (width**2 + sj * sj).sqrt()
    pdf = lambda v: np.exp(-0.5 * v * v) / np.sqrt(2 * np.pi)
    jump = (right - left) * (z.fun(ndtr, pdf, lambda v: -v * pdf(v)) - ndtr(x / width))
    cash = L @ (w * (drift * d1 + lam * jump))
    diff = L @ (w * (d2 + (-1 + 2 * stock) * d1))
    var = (
        outer(va[:, 0], J[:, 0])
        + outer(I[:, 0], vb[:, 0])
        + 2 * aa * outer(a.R[:, 0], b.R[:, 0])
    )
    one = np.outer(I[:, 0], J[:, 0])
    source = one[:, :, None] * cash + 0.5 * var[:, :, None] * diff
    Y = propagate(
        ops,
        [v.ravel(order="F") for v in source.a],
        s0.terminal(fun, left, right).coefficients,
        o.maturity,
    )
    ev = outer(a.values(v[0]), b.values(v[1]))[:, :, None] * log.values(x0)
    out = (
        scale
        * np.exp(-s0.generator.discount * o.maturity)
        * ((Y * ev).sum() + s0.anchor(x0, left, right))
    )
    return SecondSensitivity(
        float(out.a[0]), float(out.a[2]), float(out.a[1]), float(out.a[3]), "direct"
    )
