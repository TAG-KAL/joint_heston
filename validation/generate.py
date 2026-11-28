"""Regenerate the stored accuracy budgets and Monte Carlo reference prices.

    python -m validation.generate budgets      # ~1 min
    python -m validation.generate mc           # ~5 min, correlated scenarios

Budgets ratchet: each entry stores the error measured today against the
independent reference. Tests fail when an error grows past HEADROOM times
that value. After a real accuracy improvement, rerun ``budgets`` and commit
the diff, so the improvement is locked in. Never regenerate just to make a
failing test pass without first understanding why the error grew.
"""

import argparse
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

GOLDEN = Path(__file__).parent / "golden"
BUDGETS = GOLDEN / "budgets.json"
MC = GOLDEN / "monte_carlo.json"
HEADROOM = 3.0

MC_CASES = {
    "scenarios": ("benchmark", "strong_cross", "high_vol_of_vol_corr"),
    "maturity": 0.15,
    "paths": 1_000_000,
    "steps": 200,
}


def _provenance():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {
        "generated": date.today().isoformat(),
        "commit": commit + ("+dirty" if dirty else ""),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "machine": platform.machine(),
    }


def budgets():
    from . import measure

    out = {}
    for case in measure.transform_cases():
        out[measure.transform_key(*case)] = measure.transform_error(*case)
    g = measure.PRICE_GRID
    for name in g["scenarios"]:
        for n, modes in g["settings"]:
            err = measure.direct_price_errors(name, n, modes, g["maturity"])
            out[measure.direct_key(name, n, modes, g["maturity"])] = float(
                np.abs(err).max()
            )
    errs = measure.option_pricer_errors("benchmark_decoupled", 6, 24, g["maturity"])
    key = measure.option_key("benchmark_decoupled", 6, 24, g["maturity"])
    for kind, e in errs.items():
        out[f"{key}/{kind}"] = float(np.abs(e).max())
    return {
        "provenance": _provenance(),
        "headroom": HEADROOM,
        "floor": measure.FLOOR,
        "errors": out,
    }


def monte_carlo():
    from .reference import simulate_european
    from .scenarios import get

    out = {}
    for name in MC_CASES["scenarios"]:
        s = get(name)
        r = simulate_european(
            s.params,
            s.spot,
            s.strikes,
            MC_CASES["maturity"],
            s.variance,
            kind="put",
            paths=MC_CASES["paths"],
            steps=MC_CASES["steps"],
        )
        out[name] = {
            "maturity": MC_CASES["maturity"],
            "strikes": list(s.strikes),
            "price": r.price.tolist(),
            "stderr": r.stderr.tolist(),
            "bias": r.bias.tolist(),
            "raw_stderr": r.raw_stderr.tolist(),
            "paths": r.paths,
            "steps": r.steps,
        }
        print(
            name,
            np.round(r.price, 5),
            "se",
            np.round(r.stderr, 5),
            "bias",
            np.round(r.bias, 5),
            flush=True,
        )
    return {"provenance": _provenance(), "kind": "put", "cases": out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("budgets", "mc", "all"))
    args = parser.parse_args(argv)
    GOLDEN.mkdir(exist_ok=True)
    if args.what in ("budgets", "all"):
        BUDGETS.write_text(json.dumps(budgets(), indent=1, sort_keys=True) + "\n")
        print("wrote", BUDGETS)
    if args.what in ("mc", "all"):
        MC.write_text(json.dumps(monte_carlo(), indent=1) + "\n")
        print("wrote", MC)


if __name__ == "__main__":
    main()
