"""Timing and JSON output shared by the research benchmark drivers."""

import json
from statistics import median
from time import perf_counter


def timed(action, repeats=1, *args, **kwargs):
    """Return the last result and median elapsed time in seconds."""
    if repeats < 1:
        raise ValueError("At least one timing required")
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = action(*args, **kwargs)
        samples.append(perf_counter() - start)
    return result, median(samples)


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)
