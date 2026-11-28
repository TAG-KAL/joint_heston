"""Price and hedge the 15-minute cash binary on the final 60 spot closes."""

import numpy as np

from joint_heston import (
    BinaryAsian,
    Engine,
    Holding,
    LinearPerpetual,
    Portfolio,
    PricingEngine,
    benchmark,
    price_path,
)

from ._benchmark import report, timed


def main():
    model = benchmark()
    spot, variance = 100.0, (0.028, 0.018)
    binary = BinaryAsian(strike=spot, cash=1.0)
    repeats = 3
    # Warm the pricing path before timing. Repeats use the same seed so only
    # wall time is aggregated; the reported SE is for one run.
    price_path(model, binary, spot, variance, paths=256, steps=30, seed=1)
    for paths, steps, seed in (
        (4096, 30, 101),
        (16384, 30, 102),
        (32768, 30, 103),
        (16384, 120, 104),
    ):
        result, seconds = timed(
            price_path,
            repeats,
            model,
            binary,
            spot,
            variance,
            paths=paths,
            steps=steps,
            seed=seed,
        )
        report(
            case="q_price",
            paths=paths,
            base_steps=steps,
            actual_steps=result.steps,
            seed=seed,
            premium=result.value,
            sampling_se=result.standard_error,
            repeats=repeats,
            median_seconds=seconds,
        )

    pricer = PricingEngine(Engine(model, 3))
    book = Portfolio((Holding(binary, position=1.0), Holding(LinearPerpetual())))
    paths = 16384

    def scenarios(seed):
        return book.scenarios(
            pricer,
            spot,
            variance,
            binary.maturity,
            paths=paths,
            steps=30,
            measure="P",
            seed=seed,
        )

    fit = scenarios(17)
    units = book.minimum_variance_hedge(fit, hedge_index=1)
    jump_paths = fit.paths.jump_squares[:, -1] > 0
    perp_variation = (fit.gains[:, 1] - fit.gains[:, 1].mean()) ** 2
    jump_variance_share = perp_variation[jump_paths].sum() / perp_variation.sum()
    check = scenarios(29)
    gains = check.gains
    unhedged = gains[:, 0]
    hedged = unhedged + units * gains[:, 1]
    unhedged_sd, hedged_sd = np.std([unhedged, hedged], axis=1, ddof=1)
    report(
        case="static_perp_hedge",
        fit_paths=paths,
        holdout_paths=paths,
        fit_seed=17,
        holdout_seed=29,
        perp_units=units,
        fit_paths_with_jumps=int(jump_paths.sum()),
        fit_perp_variance_share_on_jump_paths=jump_variance_share,
        holdout_paths_with_jumps=int(np.count_nonzero(check.paths.jump_squares[:, -1])),
        holdout_unhedged_sd=unhedged_sd,
        holdout_hedged_sd=hedged_sd,
        holdout_variance_reduction=1 - (hedged_sd / unhedged_sd) ** 2,
    )


if __name__ == "__main__":
    main()
