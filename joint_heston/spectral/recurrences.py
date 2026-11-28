"""Local normalization ratios for the Laguerre recurrences."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=64)
def adjacent_ratios(shape, count, *, reciprocal=False):
    modes = np.arange(count, dtype=float)
    ratios = np.sqrt(
        (shape + modes) / (1 + modes) if reciprocal else (1 + modes) / (shape + modes)
    )
    ratios.setflags(write=False)
    return ratios
