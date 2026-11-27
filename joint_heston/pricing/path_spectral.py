"""Direct deterministic path-payoff recursions, no Fourier and no simulation.
Auxiliary accumulator grid for bounded Asian/variance puts; calls by parity.
Discrete lookbacks use tail integration of barrier survival probabilities.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import roots_legendre

from ..contracts import Barrier, Option
from ..model import Arguments


@dataclass(frozen=True)
class PathResult:
    value: float
    status: str
    grid_size: int
    tail_indicator: float = 0.0
    notes: str = "Finite spectral and quadrature approximation; refine all axes."


def arithmetic_asian(pricer, c, S, v, accumulator_nodes=24, event_nodes=24):
    if accumulator_nodes < 3:
        raise ValueError("At least three accumulator nodes")
    P = pricer.params
    K = c.strike
    T = c.maturity
    disc = np.exp(-P.r * T)
    mean = c.accrued + S * sum(
        w * np.exp((P.r - P.q) * t) for w, t in zip(c.weights, c.monitoring)
    )
    parity = disc * (mean - K)
    if c.accrued >= K:
        return PathResult(
            parity if c.kind == "call" else 0.0,
            "EXACT_LINEAR_PAYOFF",
            accumulator_nodes,
        )
    fixes = [(t, w) for t, w in zip(c.monitoring, c.weights) if w > 0]
    if not fixes:
        return PathResult(
            float(disc * max((c.accrued - K) * (1 if c.kind == "call" else -1), 0.0)),
            "EXACT_FIXED_PAYOFF",
            accumulator_nodes,
        )
    if len(fixes) == 1:
        t, w = fixes[0]
        val = (
                w
                * pricer.price(Option((K - c.accrued) / w, t, c.kind), S, v)
                * np.exp(-P.r * (T - t))
        )
        return PathResult(float(val), "SINGLE_FIXING", accumulator_nodes)
    s = pricer.options.solver(False)
    grid = (
        np.linspace(0, 1, accumulator_nodes)
        if len(fixes) > 2
        else np.array([c.accrued / K])
    )
    (t1, w1), (t2, w2) = fixes[-2:]
    from .accumulator import asian_insert, last_two_fixings

    states = last_two_fixings(s, grid, w1, w2, t2 - t1, T - t2, event_nodes)
    last = t1
    for time, weight in reversed(fixes[:-2]):
        if last > time:
            states = s.propagate_many(states, last - time)
        states = asian_insert(s, states, grid, weight, event_nodes)
        last = time
    if last > 0:
        states = s.propagate_many(states, last)
    put = K * np.interp(
        c.accrued / K, grid, [s.value(st, np.log(S / K), v) for st in states]
    )
    return PathResult(
        float(put + (parity if c.kind == "call" else 0.0)),
        "LAST_FIXING_ELIMINATED"
        if len(fixes) == 2
        else "KINK_SPLIT_ACCUMULATOR_APPROXIMATION",
        accumulator_nodes,
        notes="Last fixing conditioned analytically on a normalized European propagation; remaining accrued interpolation and spectral error require refinement.",
    )


def discrete_lookback(pricer, c, S, v, nodes=16, upper_multiple=3.0):
    if nodes < 4 or upper_multiple <= 1:
        raise ValueError("Invalid tail controls")
    P = pricer.params
    T = c.maturity
    K = c.strike
    disc = np.exp(-P.r * T)
    call = c.kind == "call"
    past = c.past_extreme
    lo = max(K, past or K) if call else 0.0
    hi = lo * upper_multiple if call else min(K, past or K)
    fixed = max((past or K) - K, 0.0) if call else max(K - (past or K), 0.0)
    # Unit survival payoff via expiry rebate on a zero-cash digital.
    o = Option(K, T, "call", "cash_digital", cash=0.0)
    x, w = roots_legendre(nodes)
    levels = (hi + lo) / 2 + (hi - lo) / 2 * x
    vals = []
    for h in levels:
        b = Barrier(
            o,
            c.monitoring,
            lower=None if call else h,
            upper=h if call else None,
            rebate=1.0,
        )
        vals.append(pricer.price(b, S, v))
    val = disc * fixed + (hi - lo) / 2 * np.dot(w, vals)
    # union bound for omitted call tail: sum of discounted European calls on each fixing.
    tail = 0.0
    if call:
        for t in c.monitoring:
            tail += np.exp(-P.r * (T - t)) * pricer.price(Option(hi, t, "call"), S, v)
    return PathResult(
        float(val),
        "TAIL_TRUNCATED" if call else "BOUNDED_TAIL_INTEGRAL",
        nodes,
        float(tail),
        "Lookback upper-tail bound uses exact vanilla calls in theory; finite numerical estimate here. No clipping.",
    )


def squared_return_coefficients(E, dt):
    from ..differentiation.arguments import derivative_operator
    from ..spectral import Tensor
    from ..statistics.jets import Series, _jet_action

    A = Arguments(omega=1)
    G = E.operators(A)[1][0]
    D = derivative_operator(E, A, "z")
    D2 = derivative_operator(E, A, "z", order=2)
    r = Series((2,))
    x = E.initial((0, 0))
    init = np.zeros((3, x.size), complex)
    init[0] = x.ravel(order="F")
    ops = [G, D, Tensor(G.shape, [(q / 2, a, b) for q, a, b in D2.terms])]
    return 2 * _jet_action(ops, r, init, dt)[2].reshape(G.shape, order="F").real


def discrete_variance(
        pricer, c, S, v, accumulator_nodes=32, return_nodes=100, return_extent=1.5
):
    E = pricer.engine
    P = pricer.params
    dt = np.diff(c.monitoring)
    A = Arguments(omega=1)
    G = E.operators(A)[1][0]
    H = np.zeros(G.shape, complex)
    for t in reversed(dt):
        H = G.propagate(H, float(t)) + squared_return_coefficients(E, float(t))
    a, b = E.evaluation(v)
    fair = (c.accrued + (a @ H @ b).real) / c.denominator
    parity = np.exp(-P.r * c.maturity) * c.notional * (fair - c.strike)
    if c.kind == "swap":
        return PathResult(float(parity), "FINITE_MOMENT_PROPAGATION", 0)
    cap = c.strike * c.denominator
    if cap <= c.accrued:
        return PathResult(
            float(parity if c.kind == "call" else 0.0), "LINEAR_PAYOFF", 0
        )
    if accumulator_nodes < 3 or return_nodes < 8 or return_extent <= 0:
        raise ValueError("Invalid variance option grids")
    from ..observations.direct_filter import DirectReturnFilter

    f = DirectReturnFilter(
        E,
        log_modes=pricer.settings.get("log_modes", 20),
        log_scale=pricer.settings.get("log_scale", 6.0),
        jump_nodes=pricer.settings.get("jump_nodes", 48),
        measure="Q",
    )
    grid = np.linspace(0, cap, accumulator_nodes)
    n = E.n ** 2
    Y = np.zeros((len(grid), n))
    Y[:, 0] = (cap - grid) / c.denominator
    mass = 0.0
    from .accumulator import variance_insertion_weights

    W = variance_insertion_weights(f.log, grid, return_nodes)
    raw = 2 * (-1.0) ** np.arange(f.log.n) / np.sqrt(f.log.scale)
    integral = f.log.T.T @ np.r_[raw, raw]
    for t in reversed(dt):
        K = f.kernel(float(t))
        total = np.einsum("ikj,k->ij", K, integral)
        mass = max(mass, float(np.max(abs(total[:, 0] - np.eye(n)[:, 0]))))
        Y = np.einsum("ajk,ikb,jb->ai", W, K, Y, optimize=True)
    put = (
            np.exp(-P.r * c.maturity)
            * c.notional
            * np.kron(b, a)
            @ np.array([np.interp(c.accrued, grid, Y[:, i]) for i in range(n)])
    )
    return PathResult(
        float(put + (parity if c.kind == "call" else 0.0)),
        "KINK_SPLIT_SIGNED_KERNEL_ACCUMULATOR",
        accumulator_nodes,
        float(mass),
        "Exact bounded-put return support; tail indicator is integrated constant-mode kernel defect, not a payoff error bound.",
    )


def continuous_variance(
        pricer, c, S, v, accumulator_nodes=64, jump_nodes=48, jump_method="analytic"
):
    """Variance Laguerre × upwind accrued quadratic variation; exact jump law quadrature.
    Upper accumulator boundary is absorbing because the bounded put is then zero.
    """
    from scipy.sparse.linalg import expm_multiply
    from scipy.special import roots_hermitenorm

    from ..direct import Tensor3

    E = pricer.engine
    P = pricer.params
    T = c.maturity
    cap = c.strike * c.denominator
    mean = c.accrued + T * pricer.variance_strikes(T, np.asarray([v]))[0]
    parity = c.notional * np.exp(-P.r * T) * (mean / c.denominator - c.strike)
    if cap <= c.accrued:
        return PathResult(
            float(parity if c.kind == "call" else 0.0), "LINEAR_PAYOFF", 0
        )
    if accumulator_nodes < 3 or jump_nodes < 4:
        raise ValueError("Invalid accumulator discretization")
    a, b = E.bases
    I, J = np.eye(a.n), np.eye(b.n)
    grid = np.linspace(0, cap, accumulator_nodes)
    dx = grid[1]
    D = np.zeros((len(grid), len(grid)))
    i = np.arange(len(grid) - 1)
    D[i, i] = -1 / dx
    D[i, i + 1] = 1 / dx
    if jump_method == "analytic":
        from .variance_jump import gaussian_square_matrix

        Q = gaussian_square_matrix(grid, P.mu_j_q, P.sigma_j)
    elif jump_method == "quadrature":
        x, w = roots_hermitenorm(jump_nodes)
        w /= np.sqrt(2 * np.pi)
        Q = np.zeros_like(D)
        for y, p in zip(P.mu_j_q + P.sigma_j * x, w):
            target = np.minimum(grid + y * y, cap)
            j = np.minimum(
                np.searchsorted(grid, target, side="right") - 1, len(grid) - 2
            )
            h = (target - grid[j]) / dx
            Q[np.arange(len(grid)), j] += p * (1 - h)
            Q[np.arange(len(grid)), j + 1] += p * h
    else:
        raise ValueError("Unknown variance jump insertion method")
    G = E.operators(Arguments(omega=1))[1][0]
    K = np.eye(len(grid))
    T3 = Tensor3(
        (a.n, b.n, len(grid)),
        [(q.real, (U, V, K)) for q, U, V in G.terms]
        + [
            (1, (a.s * a.J, J, D)),
            (1, (I, b.s * b.J, D)),
            (2 * P.a, (a.R, b.R, D)),
            (P.lambda_q, (I, J, Q - K)),
        ],
    )
    X = np.zeros(T3.shape)
    X[0, 0] = (cap - grid) / c.denominator
    Y = expm_multiply(T * T3.linear(), X.ravel(order="F"), traceA=T * T3.trace).reshape(
        T3.shape, order="F"
    )
    l1, l2 = E.evaluation(v)
    put = (
            c.notional
            * np.exp(-P.r * T)
            * np.interp(c.accrued, grid, np.einsum("i,j,ijk->k", l1, l2, Y))
    )
    return PathResult(
        float(put + (parity if c.kind == "call" else 0.0)),
        "UPWIND_ACCUMULATOR_APPROXIMATION",
        accumulator_nodes,
    )


def continuous_lookback(
        pricer,
        c,
        S,
        v,
        nodes=12,
        upper_multiple=3.0,
        barrier_modes=24,
        barrier_nodes=160,
        remote_width=2.0,
        moment_order=1.5,
):
    from ..contracts.continuous import ContinuousBarrier

    P = pricer.params
    T = c.maturity
    K = c.strike
    call = c.kind == "call"
    past = c.past_extreme or S
    ext = max(S, past) if call else min(S, past)
    lo = max(K, ext) if call else 0.0
    hi = lo * upper_multiple if call else min(K, ext)
    fixed = max(ext - K, 0.0) if call else max(K - ext, 0.0)
    if nodes < 4 or upper_multiple <= 1 or moment_order <= 1:
        raise ValueError("Invalid integration parameters")
    x, w = roots_legendre(nodes)
    levels = (lo + hi) / 2 + (hi - lo) / 2 * x
    vals = []
    o = Option(K, T, "call", "cash_digital", cash=0.0)
    for h in levels:
        b = ContinuousBarrier(
            o,
            lower=None if call else float(h),
            upper=float(h) if call else None,
            rebate=1.0,
        )
        vals.append(
            pricer.price(
                b,
                S,
                v,
                barrier_modes=barrier_modes,
                barrier_nodes=barrier_nodes,
                remote_width=remote_width,
            )
        )
    tail = 0.0
    if call:
        # Doob tail bound for carry-adjusted stock, with finite spectral moment estimate.
        p = moment_order
        try:
            moment = pricer.engine.evaluate(Arguments(z=p, omega=1), T, v).value.real
            tail = (
                    np.exp(-P.r * T)
                    * S ** p
                    * np.exp(p * max(P.r - P.q, 0.0) * T - p * (P.r - P.q) * T)
                    * moment
                    * hi ** (1 - p)
                    / (p - 1)
            )
        except (ValueError, RuntimeError, FloatingPointError):
            tail = np.inf
    return PathResult(
        float(np.exp(-P.r * T) * fixed + (hi - lo) / 2 * np.dot(w, vals)),
        "CONTINUOUS_KILLED_TAIL_TRUNCATED"
        if call
        else "CONTINUOUS_KILLED_TAIL_INTEGRAL",
        nodes,
        float(tail),
        "Continuous barriers include jump exits; artificial remote boundary needs refinement. Call tail indicator uses a finite moment estimate in a theoretical Doob bound.",
    )


def continuous_asian(pricer, c, S, v, fixings=16, accumulator_nodes=32, event_nodes=24):
    from ..contracts.extended import ArithmeticAsian

    if fixings < 2:
        raise ValueError("At least two trapezoidal subintervals")
    times = np.linspace(c.average_start, c.maturity, fixings + 1)
    w = np.ones(len(times)) * c.remaining_weight / fixings
    w[[0, -1]] *= 0.5
    o = ArithmeticAsian(c.strike, tuple(times), c.kind, tuple(w), c.accrued)
    res = arithmetic_asian(pricer, o, S, v, accumulator_nodes, event_nodes)
    from dataclasses import replace

    return replace(
        res,
        status="CONTINUOUS_AVERAGE_TIME_QUADRATURE",
        notes="Trapezoidal time quadrature plus deterministic spectral accrued-payoff recursion; refine fixing grid as well as accumulator and spectral cutoffs.",
    )
