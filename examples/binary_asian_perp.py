"""Price one long final-minute binary and hedge its expiry gain in simulated markets."""

import numpy as np

from joint_heston import (
    BinaryAsian,
    Engine,
    Holding,
    LinearPerpetual,
    Portfolio,
    PricingEngine,
    benchmark,
)


def main():
    spot, variance = 100.0, (0.028, 0.018)
    pricer = PricingEngine(Engine(benchmark(), 3))
    P = BinaryAsian(strike=100.0, cash=1.0)
    portfolio = Portfolio((Holding(P, position=1.0), Holding(LinearPerpetual())))

    def scenarios(seed):
        return portfolio.scenarios(
            pricer,
            spot,
            variance,
            P.maturity,
            paths=4096,
            steps=30,
            measure="P",
            seed=seed,
        )

    fit = scenarios(17)
    perp_units = portfolio.minimum_variance_hedge(fit, hedge_index=1)
    print(f"Q premium per $1 payout: ${fit.marks[0]:.4f}")
    print(f"Linear perp contracts per long binary: {perp_units:+.4f}")
    check = scenarios(29)
    unhedged = check.gains[:, 0]
    hedged = unhedged + perp_units * check.gains[:, 1]
    print(
        f"Held-out P&L standard deviation (unhedged): ${np.std(unhedged, ddof=1):.4f}"
    )
    print(f"Held-out P&L standard deviation (hedged):   ${np.std(hedged, ddof=1):.4f}")


if __name__ == "__main__":
    main()
