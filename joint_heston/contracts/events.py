"""Composable bounded cash-denominated Markov event claims.
Payoff/event functions receive variance and log(S/reference) arrays and should
support NumPy broadcasting. Each tail must be a finite state-independent constant.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CashFlow:
    time: float
    payoff: Callable
    left: float = 0.0
    right: float = 0.0
    breaks: tuple = ()


@dataclass(frozen=True)
class ExerciseEvent:
    time: float
    payoff: Callable
    left: float = 0.0
    right: float = 0.0
    breaks: tuple = ()


@dataclass(frozen=True)
class StateEvent:
    time: float
    transform: Callable  # (v1,v2,x,continuation)->new value
    left: float
    right: float
    breaks: tuple = ()


@dataclass(frozen=True)
class BoundedClaim:
    maturity: float
    reference: float
    terminal: Callable
    left: float = 0.0
    right: float = 0.0
    events: tuple = ()
    breaks: tuple = ()

    def __post_init__(self):
        if (
            self.maturity < 0
            or self.reference <= 0
            or not np.isfinite(
                [self.maturity, self.reference, self.left, self.right]
            ).all()
            or not callable(self.terminal)
        ):
            raise ValueError("Invalid bounded claim")
        events = tuple(self.events)
        if any(
            not isinstance(e, (CashFlow, ExerciseEvent, StateEvent))
            or not np.isfinite([e.time, e.left, e.right]).all()
            or not 0 <= e.time <= self.maturity
            for e in events
        ):
            raise ValueError("Invalid event schedule")
        object.__setattr__(self, "events", events)
