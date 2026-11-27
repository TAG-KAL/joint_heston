import numpy as np
from scipy.special import roots_hermitenorm

from ..model import state


def price_covariance(P, v, greeks, jump_changes=None, measure="P", nodes=48):
    """Greeks in (log spot, variance1, variance2) coordinates; jump_changes(y) -> vector."""
    u = np.sqrt(state(v))
    sig = P.arr("sigma")
    G = np.array(
        [[u[0], 0, u[1], 0], [0, sig[0] * u[0], 0, 0], [0, 0, 0, sig[1] * u[1]]]
    )
    D = np.asarray(greeks, float)
    if measure not in ("P", "Q") or D.ndim != 2 or D.shape[1] != 3:
        raise ValueError("Invalid covariance inputs")
    C = D @ G @ P.C @ G.T @ D.T
    if jump_changes is not None:
        y, w = roots_hermitenorm(nodes)
        mu = P.mu_j_q if measure == "Q" else 0.0
        lam = P.lambda_q if measure == "Q" else P.lambda_p
        for x, q in zip(mu + P.sigma_j * y, w / np.sqrt(2 * np.pi)):
            d = np.asarray(jump_changes(x), float)
            C += lam * q * np.outer(d, d)
    return C


def gain_statistics(gains, positions, confidence=0.95):
    x = np.asarray(gains, float) @ np.asarray(positions, float)
    if not 0 < confidence < 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Invalid gain sample")
    loss = -x
    q = np.quantile(loss, confidence)
    return {
        "mean": float(x.mean()),
        "variance": float(x.var(ddof=1)),
        "var": float(q),
        "expected_shortfall": float(loss[loss >= q].mean()),
    }
