"""Shared fixtures for the performance benchmarks.

Each benchmark records accuracy next to time in ``extra_info``, so a speedup
that costs accuracy shows up in the same report (see ``benchmarks/report.py``).
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pytest


def pytest_benchmark_update_machine_info(config, machine_info):
    machine_info["blas_threads"] = os.environ.get("OPENBLAS_NUM_THREADS")


@pytest.fixture
def run(benchmark):
    """Time ``action`` with fresh state each round; record accuracy and failures.

    ``setup`` builds the inputs for one round (so caches never carry over).
    ``accuracy`` maps the last result to a dict of error metrics.
    """

    def _run(action, setup=None, accuracy=None, rounds=5, **info):
        def _setup():
            return ((setup(),), {}) if setup else ((), {})

        holder = {}

        def _action(*args):
            holder["result"] = action(*args)
            return holder["result"]

        benchmark.extra_info.update(info)
        try:
            benchmark.pedantic(
                _action, setup=_setup, rounds=rounds, iterations=1, warmup_rounds=0
            )
        except Exception as exc:  # noqa: BLE001 - a failing backend is a result
            benchmark.extra_info["failed"] = f"{type(exc).__name__}: {exc}"[:200]
            pytest.xfail(benchmark.extra_info["failed"])
        if accuracy is not None:
            benchmark.extra_info.update(
                {k: float(v) for k, v in accuracy(holder["result"]).items()}
            )
        return holder["result"]

    return _run
