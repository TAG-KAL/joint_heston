"""Reproduce a small direct-vs-Fourier benchmark; Fourier is validation only."""

from time import perf_counter

import numpy as np
from scipy.special import roots_legendre

from joint_heston import Arguments, DirectEuropean, Engine, benchmark


def fourier_surface(engine, S, strikes, tau, v, cutoff=80, nodes=48):
    """Shared Fourier transforms across strikes, matching the existing formula."""
    p = engine.params
    u, w = roots_legendre(nodes)
    u = (u + 1) * cutoff / 2
    w *= cutoff / 2
    norm = np.exp((p.r - p.q) * tau)
    vals = np.array(
        [
            [
                engine.evaluate(Arguments(z=1j * x, omega=1), tau, v).value,
                engine.evaluate(Arguments(z=1 + 1j * x, omega=1), tau, v).value / norm,
            ]
            for x in u
        ]
    )
    out = []
    for K in strikes:
        probs = (
            0.5
            + np.sum(
                w[:, None]
                * np.real(
                    np.exp(-1j * u * np.log(K / S))[:, None] * vals / (1j * u[:, None])
                ),
                axis=0,
            )
            / np.pi
        )
        out.append(
            S * np.exp(-p.q * tau) * probs[1] - K * np.exp(-p.r * tau) * probs[0]
        )
    return np.array(out)


if __name__ == "__main__":
    p = benchmark()
    S = 100
    strikes = [85, 95, 100, 105, 115]
    tau = 0.15
    v = (0.028, 0.018)
    print("S=100, tau=.15, v=(.028,.018), strikes=", strikes)
    ref = None
    for n, m, scale in [(8, 24, 6), (8, 32, 6), (8, 40, 6), (12, 32, 6)]:
        t = perf_counter()
        engine = Engine(p, n=n)
        d = DirectEuropean(
            engine, log_modes=m, log_scale=scale, jump_nodes=64, source_nodes=128
        )
        out = np.array([d.price(S, K, tau, v).value for K in strikes])
        elapsed = perf_counter() - t
        print(
            f"direct N={n} M={m} scale={scale}: {out.round(7)}; {elapsed:.4f}s",
            flush=True,
        )
    t = perf_counter()
    ref = fourier_surface(Engine(p, n=8), S, strikes, tau, v)
    print(
        f"Fourier N=8 cutoff=80 nodes=48, shared transforms: {ref.round(7)}; {perf_counter() - t:.4f}s",
        flush=True,
    )
