"""Print a work-precision table from saved pytest-benchmark runs.

    python -m benchmarks.report                 # latest saved run
    python -m benchmarks.report 0003 0007       # compare two runs (time and accuracy)

A row is flagged when the median time grows by more than --time (default
20%) or any recorded error grows by more than --error (default 2x). Exits
non-zero when anything is flagged, so it can gate a merge.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(".benchmarks")
# Any recorded metric whose name ends with one of these is an error to track.
ERROR_SUFFIXES = ("error", "residual", "mismatch")


def _metrics(info):
    return {
        k: v
        for k, v in info.items()
        if isinstance(v, (int, float)) and k.endswith(ERROR_SUFFIXES)
    }


def _runs():
    return sorted(ROOT.glob("*/*.json"), key=lambda p: p.name)


def _find(tag):
    for p in _runs():
        if p.name.startswith(tag):
            return p
    raise SystemExit(f"No saved run starting with {tag!r} under {ROOT}")


def _load(path):
    data = json.loads(path.read_text())
    rows = {}
    for b in data["benchmarks"]:
        info = b.get("extra_info", {})
        rows[b["fullname"].split("::", 1)[1]] = {
            "median": b["stats"]["median"],
            "failed": info.get("failed"),
            **_metrics(info),
        }
    return data, rows


def _fmt(row):
    if row is None:
        return "-"
    if row.get("failed"):
        return "FAILED"
    errs = " ".join(f"{m}={v:.1e}" for m, v in _metrics(row).items())
    return f"{row['median'] * 1e3:9.1f} ms  {errs}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--time", type=float, default=0.20)
    ap.add_argument("--error", type=float, default=2.0)
    a = ap.parse_args(argv)
    if not _runs():
        raise SystemExit("No saved runs: pytest benchmarks --benchmark-autosave")
    paths = [_find(t) for t in a.runs] if a.runs else [_runs()[-1]]
    if len(paths) == 1:
        data, rows = _load(paths[0])
        print(
            f"{paths[0].name}  commit {data.get('commit_info', {}).get('id', '?')[:8]}"
        )
        for name, row in rows.items():
            print(f"{name:75s} {_fmt(row)}")
        return 0
    (_, old), (_, new) = _load(paths[0]), _load(paths[1])
    flagged = 0
    for name in sorted(set(old) | set(new)):
        o, n = old.get(name), new.get(name)
        notes = []
        if o and n and not (o.get("failed") or n.get("failed")):
            if n["median"] > (1 + a.time) * o["median"]:
                notes.append(f"SLOWER x{n['median'] / o['median']:.2f}")
            for m in _metrics(n):
                if m in o and n[m] > a.error * max(o[m], 1e-15):
                    notes.append(f"{m} WORSE x{n[m] / max(o[m], 1e-15):.1f}")
        elif o and n and n.get("failed") and not o.get("failed"):
            notes.append("NOW FAILS")
        flagged += bool(notes)
        print(f"{name:70s} {_fmt(o):40s} -> {_fmt(n):40s} {' '.join(notes)}")
    print(f"\n{flagged} regression(s)")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
