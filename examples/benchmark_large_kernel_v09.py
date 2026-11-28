"""Time one complete N8/M24 return kernel, optionally saving its coefficients."""

import argparse

from .benchmark_performance_v09 import kernel, measure

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="?", default="large09")
    parser.add_argument("--output")
    args = parser.parse_args()
    measure({args.label: lambda: kernel(8, 24)}, 1, args.output)
