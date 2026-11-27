"""Small explicit CSV adapters; annual time fractions supplied by caller."""

import csv

import numpy as np

from ..contracts import Option


def read_returns(path):
    """CSV columns: return,duration (log returns, duration in years)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    x = np.array([(float(r["return"]), float(r["duration"])) for r in rows], float)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not np.isfinite(x).all()
        or np.any(x[:, 1] <= 0)
    ):
        raise ValueError("Invalid return CSV")
    return x[:, 0], x[:, 1]


def read_option_quotes(path):
    """CSV: spot,strike,maturity,kind,v1,v2,price,error_scale; optional payoff,cash.
    Variances are supplied inputs, not estimated by this loader.
    """
    from ..estimation.joint import Quote

    with open(path, newline="") as f:
        return [
            Quote(
                Option(
                    float(r["strike"]),
                    float(r["maturity"]),
                    r["kind"],
                    r.get("payoff") or "vanilla",
                    float(r.get("cash") or 1),
                ),
                float(r["spot"]),
                (float(r["v1"]), float(r["v2"])),
                float(r["price"]),
                float(r["error_scale"]),
            )
            for r in csv.DictReader(f)
        ]
