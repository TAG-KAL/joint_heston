"""Explicit CSV ingestion; no guessed venue conventions or adjustments.
Stock timestamps strictly increasing. Quotes at a return timestamp join that
observation; static quotes carry explicit conditional variance inputs.
"""

import csv
import itertools
from datetime import datetime, timezone

import numpy as np

from ..estimation import Quote
from .data import MarketData


def _timestamp(x):
    d = datetime.fromisoformat(x.replace("Z", "+00:00"))
    # Naive timestamps are interpreted as UTC by documented convention.
    return (
        d.replace(tzinfo=timezone.utc)
        if d.tzinfo is None
        else d.astimezone(timezone.utc)
    )


def load_market_data(
    stock_csv,
    quotes_csv=None,
    contract_factory=None,
    initial_variance=None,
    clock="ACT/365F",
    spot_column="spot",
):
    """stock: timestamp,spot (choose adjusted series yourself).
    quotes: timestamp,spot,value,error_scale,quantity,scope, instrument_id,
    v1,v2 for static scope, plus factory-specific contract columns.
    Scope 'concurrent' must match stock row other than first exactly. No interpolation
    of quote timestamps or assumed variance states. Clock ACT/365F or trading/252
    (one period per consecutive observed row).
    """
    with open(stock_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        raise ValueError("At least two stock observations required")
    times = [_timestamp(r["timestamp"]) for r in rows]
    S = np.array([float(r[spot_column]) for r in rows])
    seconds = np.array([(b - a).total_seconds() for a, b in itertools.pairwise(times)])
    if np.any(seconds <= 0):
        raise ValueError("Stock timestamps must be unique and increasing")
    if clock == "ACT/365F":
        dt = seconds / (365 * 86400)
    elif clock == "trading/252":
        dt = np.full(len(seconds), 1 / 252)
    else:
        raise ValueError("Explicit ACT/365F or trading/252 clock required")
    static = []
    concurrent = {}
    lookup = {x: i for i, x in enumerate(times[1:])}
    if quotes_csv is not None:
        if contract_factory is None:
            raise ValueError("Quote CSV requires explicit contract factory")
        with open(quotes_csv, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                scope = row.get("scope", "concurrent")
                stamp = _timestamp(row["timestamp"])
                spot = float(row["spot"])
                c = contract_factory(row)
                if scope == "static":
                    v = (float(row["v1"]), float(row["v2"]))
                elif scope == "concurrent":
                    if stamp not in lookup:
                        raise ValueError(
                            "Concurrent quote timestamp must equal a stock return endpoint"
                        )
                    v = (
                        0.0,
                        0.0,
                    )  # ignored by joint observation likelihood, not a latent-state estimate
                else:
                    raise ValueError("Unknown quote scope")
                q = Quote(
                    c,
                    spot,
                    v,
                    float(row["value"]),
                    float(row["error_scale"]),
                    row.get("quantity") or "price",
                    row.get("instrument_id") or None,
                )
                if scope == "static":
                    static.append(q)
                else:
                    concurrent.setdefault(lookup[stamp], []).append(q)
    return MarketData.from_spots(
        S,
        dt,
        initial_variance=initial_variance,
        quotes=tuple(static),
        concurrent_quotes=concurrent,
    )
