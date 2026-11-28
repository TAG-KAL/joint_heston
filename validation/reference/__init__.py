"""Library-independent ground truth.

- ``affine``: closed-form and ODE transforms of the decoupled model
  (a = b = c12 = c21 = 0), where the joint model is a standard affine double
  Heston with Merton jumps.
- ``fourier``: European prices from the closed-form transform by Lewis'
  single-integral formula.
- ``monte_carlo``: Q-measure simulation of the full correlated model, with a
  decoupled-model control variate and a time-step bias estimate.
"""

from .affine import (
    affine_parameters,
    closed_form_transform,
    is_decoupled,
    ode_transform,
)
from .fourier import black_scholes, european
from .monte_carlo import MonteCarloResult, simulate_european

__all__ = [
    "MonteCarloResult",
    "affine_parameters",
    "black_scholes",
    "closed_form_transform",
    "european",
    "is_decoupled",
    "ode_transform",
    "simulate_european",
]
