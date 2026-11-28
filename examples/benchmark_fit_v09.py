"""Six noiseless European quotes, two free structural coordinates."""

import argparse
from dataclasses import replace

from joint_heston import (
    Engine,
    JointCalibration,
    MarketData,
    Option,
    PricingEngine,
    Quote,
    benchmark,
)

from .benchmark_performance_v09 import PRICING, V, measure


def synthetic_quotes():
    pricer = PricingEngine(Engine(benchmark(), 3), **PRICING)
    quotes = []
    for t in (0.1, 0.25):
        for k in (90, 100, 110):
            option = Option(k, t, "put")
            quotes.append(Quote(option, 100, V, pricer.price(option, 100, V), 0.1))
    return tuple(quotes)


def fit(quotes=None, pricing_settings=None):
    model = benchmark()
    start = replace(model, factor1=replace(model.factor1, kappa_q=3.3), lambda_q=0.65)
    cal = JointCalibration(
        start,
        MarketData(quotes=synthetic_quotes() if quotes is None else quotes),
        n=3,
        pricing_settings=PRICING if pricing_settings is None else pricing_settings,
    )
    result = cal.fit(("log_kappa_q1", "log_lambda_q"), gradient="analytic")
    if not result.success:
        raise RuntimeError(result.message)
    return (
        result.parameters.factor1.kappa_q,
        result.parameters.lambda_q,
        result.objective,
        result.optimizer.nfev,
        result.optimizer.njev,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    args = parser.parse_args()
    measure({"calibration": fit}, 1, args.output)
