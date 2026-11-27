"""Dense finite-system adjoint identity."""

import numpy as np
from scipy.linalg import expm_frechet


def finite_adjoint_gradient(G, dG, x, terminal_gradient, t):
    """Dense small-system adjoint for real scalar objectives, constant G, fixed x.
    terminal_gradient defines dloss=Re(g*dy). Returns one gradient per dG.
    """
    G = np.asarray(G)
    x = np.asarray(x)
    g = np.asarray(terminal_gradient)
    reverse = expm_frechet(t * G.conj().T, np.outer(g, x.conj()), compute_expm=False)
    return np.array([t * np.real(np.vdot(reverse, D)) for D in dG])
