"""Matched 19-coordinate joint P/Q calibration to a seeded synthetic market.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
Each panel contains simulated P returns and noisy Q put marks. The conditional
panel supplies observed variances to the option pricer. The latent panel gives
the filter the initial variance, returns and concurrent quotes, and integrates
over the variance at every following observation.
"""

import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np

from joint_heston import (
    Coordinates,
    Engine,
    JointCalibration,
    MarketData,
    Option,
    PricingEngine,
    Quote,
    benchmark,
    simulate_states,
)
from joint_heston.differentiation.structural import NAMES, natural_vector

from .benchmark_c13 import report
from .benchmark_performance_v09 import FILTER, PRICING, V


def market(seed, days, n, m, panel="conditional"):
    truth = benchmark()
    chart = Coordinates(truth, strict_boundary=True)
    x = chart.encode(truth)
    quote_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    start_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    substeps = 8
    paths = simulate_states(
        truth,
        100.0,
        V,
        days / 252,
        paths=2,
        steps=days * substeps,
        seed=seed,
        measure="P",
    )
    spots = paths.spot[0, ::substeps]
    variance = paths.variance[0, ::substeps]
    pricing = dict(PRICING, log_modes=m)
    pricer = PricingEngine(Engine(truth, n), **pricing)
    quotes = []
    concurrent = {}
    holdout = []
    latent = panel == "latent"
    dates = (
        range(1, days, max(1, days // 6))
        if latent
        else (0, days // 4, days // 2, 3 * days // 4)
    )
    for date in (*dates, days):
        spot, v = spots[date], tuple(variance[date])
        if latent:
            expiries = (0.12,)
        else:
            expiries = (0.12, 0.20) if date == days else (0.08, 0.25)
        for expiry in expiries:
            for moneyness in (1.0,) if latent else (0.97, 1.0, 1.03):
                option = Option(spot * moneyness, expiry, "put")
                price = pricer.price(option, spot, v)
                # Small, positive noise scales; all noise is drawn only once.
                if price <= 0:
                    raise ValueError(
                        "Nonpositive synthetic put price; refine the finite grid"
                    )
                error = min(0.4, price / 10)
                if latent:
                    # Observations omit the two simulated variance coordinates.
                    # The scale is known and independent of the hidden state.
                    error = 0.80
                    observed = Quote(
                        option,
                        spot,
                        (0.0, 0.0),
                        price + quote_rng.normal() * error,
                        error,
                    )
                    if date == days:
                        holdout.append(observed)
                    else:
                        concurrent[date - 1] = (observed,)
                elif date == days:
                    holdout.append(Quote(option, spot, v, price, error))
                else:
                    quotes.append(
                        Quote(
                            option, spot, v, price + quote_rng.normal() * error, error
                        )
                    )
    data = MarketData.from_spots(
        spots,
        np.full(days, 1 / 252),
        initial_variance=V,
        quotes=tuple(quotes),
        concurrent_quotes=concurrent,
    )
    # Explicit local estimation domain around the perturbed start, in chart units.
    # Last two coordinates are the mark mean and physical drift in level units.
    perturbation = np.r_[np.full(17, 0.08), 0.02, 0.03]
    x0 = x + start_rng.uniform(-1, 1, len(x)) * perturbation
    bounds = np.column_stack((x0 - 1.75 * perturbation, x0 + 1.75 * perturbation))
    return x, chart.decode(x0), bounds, data, holdout


def calibration(start, data, n, m, method):
    return JointCalibration(
        start,
        data,
        n=n,
        pricing_settings=dict(PRICING, log_modes=m, propagation=method),
        filter_settings=dict(FILTER, log_modes=m, propagation=method),
    )


def fit(start, bounds, data, n, m, method, maxiter, optimizer):
    cal = calibration(start, data, n, m, method)
    x0 = cal.chart.encode(start)
    initial = cal.evaluate().loss
    before = perf_counter()
    iterations = evaluations = jacobians = 0
    passes = []
    # A relative-loss stopping condition can trigger with a substantial
    # projected gradient in this poorly conditioned chart. A fresh L-BFGS
    # memory then permits further descent under the same constraints.
    for attempt in range(4):
        result = cal.fit(
            free=cal.chart.names,
            bounds=bounds,
            gradient="analytic",
            optimizer=optimizer,
            maxiter=maxiter - iterations,
            information=True,
        )
        projected = result.coordinates - np.clip(
            result.coordinates - result.gradient, *bounds.T
        )
        projected_inf = float(np.max(abs(projected)))
        iterations += int(result.optimizer.nit)
        evaluations += int(result.optimizer.nfev)
        jacobians += int(result.optimizer.njev)
        passes.append(
            {
                "iterations": int(result.optimizer.nit),
                "loss": result.objective,
                "projected_gradient_inf": projected_inf,
            }
        )
        if (
            projected_inf <= 1e-3
            or not result.success
            or optimizer != "auto"
            or iterations >= maxiter
            or attempt == 3
        ):
            break
        cal = calibration(result.parameters, data, n, m, method)
    elapsed = perf_counter() - before
    active = np.min(np.abs(bounds - result.coordinates[:, None]), axis=1) < 1e-7
    information = result.information
    spectrum = np.linalg.svd(information, compute_uv=False)
    return result, {
        "backend": method,
        "seconds": elapsed,
        "initial_objective": initial,
        "objective": result.objective,
        "success": result.success,
        "projected_gradient_below_1e_3": projected_inf <= 1e-3,
        "status": int(result.optimizer.status),
        "message": result.message,
        "iterations": iterations,
        "objective_evaluations": evaluations,
        "gradient_evaluations": jacobians,
        "optimizer_passes": passes,
        "standardized_static_quote_rmse": float(np.sqrt(np.mean(result.residuals**2)))
        if len(result.residuals)
        else None,
        "return_and_concurrent_quote_log_likelihood": float(
            result.history.log_likelihood
        ),
        "filter_status": result.history.status,
        "information_rank": result.information_rank,
        "information_condition_number": float(spectrum[0] / spectrum[-1])
        if spectrum[-1]
        else None,
        "active_bounds": [key for key, hit in zip(result.free, active) if hit],
        "projected_gradient_inf": projected_inf,
        "max_chart_move": float(np.max(abs(result.coordinates - x0))),
        "fitted_coordinates": result.coordinates.tolist(),
    }


def holdout_rmse(model, n, m, quotes):
    pricer = PricingEngine(Engine(model, n), **dict(PRICING, log_modes=m))
    errors = [pricer.price(q.contract, q.S, q.v) - q.value for q in quotes]
    return float(np.sqrt(np.mean(np.square(errors))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1319)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--maxiter", type=int, default=150)
    parser.add_argument(
        "--backend",
        choices=("both", "taylor", "contour", "matrix_free_contour"),
        default="taylor",
    )
    parser.add_argument("--optimizer", choices=("auto", "trust-hvp"), default="auto")
    parser.add_argument(
        "--panel", choices=("conditional", "latent"), default="latent"
    )
    parser.add_argument(
        "--holdout-refinement",
        type=int,
        nargs=2,
        metavar=("N", "M"),
        help="Reprice held-out synthetic marks at truth using these check cutoffs",
    )
    args = parser.parse_args()
    if args.days < 4 or args.n < 3 or args.m < 2 or args.maxiter < 1:
        parser.error(
            "Require at least 4 returns, N >= 3, M >= 2, and positive iteration budget"
        )
    truth, start, bounds, data, holdout = market(
        args.seed, args.days, args.n, args.m, args.panel
    )
    chart = Coordinates(start, strict_boundary=True)
    if args.holdout_refinement:
        if args.panel == "latent":
            parser.error(
                "Price refinement uses conditional quotes with supplied states"
            )
        n_check, m_check = args.holdout_refinement
        if (
            n_check < args.n
            or m_check < args.m
            or (n_check, m_check) == (args.n, args.m)
        ):
            parser.error(
                "Holdout refinement requires at least one larger cutoff and none smaller"
            )
        report(
            case="holdout_refinement_at_truth",
            n=n_check,
            m=m_check,
            dollar_rmse=holdout_rmse(chart.decode(truth), n_check, m_check, holdout),
        )
    report(
        case="synthetic_market",
        panel=args.panel,
        seed=args.seed,
        returns=len(data.returns),
        conditional_quotes=len(data.quotes),
        concurrent_quotes=sum(len(q) for q in data.concurrent_quotes.values()),
        held_out_quotes=len(holdout),
        free=list(chart.names),
        natural_parameter_names=list(NAMES),
        natural_parameter_truth=natural_vector(chart.decode(truth)).tolist(),
        natural_parameter_start=natural_vector(start).tolist(),
        n=args.n,
        m=args.m,
        jump_nodes=PRICING["jump_nodes"],
        payoff_nodes=PRICING["quad_nodes"],
        simulated_substeps_per_day=8,
        optimizer=args.optimizer,
        chart_truth=truth.tolist(),
        chart_start=chart.encode(start).tolist(),
        chart_bounds=bounds.tolist(),
    )
    methods = ("taylor", "contour") if args.backend == "both" else (args.backend,)
    fits = []
    for method in methods:
        result, metrics = fit(
            start, bounds, data, args.n, args.m, method, args.maxiter, args.optimizer
        )
        err = result.coordinates - truth
        if args.panel == "latent":
            # The ratio of the two joint evidences is the predictive density of
            # the withheld last-day put given every observed return and prior mark.
            concurrent = {
                **data.concurrent_quotes,
                len(data.returns) - 1: tuple(holdout),
            }
            extended = calibration(
                result.parameters,
                replace(data, concurrent_quotes=concurrent),
                args.n,
                args.m,
                method,
            ).evaluate()
            validation = {
                "held_out_quote_log_density": (
                    extended.log_likelihood - result.history.log_likelihood
                )
            }
        else:
            validation = {
                "held_out_dollar_rmse": holdout_rmse(
                    result.parameters, args.n, args.m, holdout
                )
            }
        report(
            case="fit",
            chart_truth_rmse=float(np.sqrt(np.mean(err**2))),
            max_chart_truth_error=float(np.max(abs(err))),
            natural_parameter_fit=natural_vector(result.parameters).tolist(),
            **validation,
            **metrics,
        )
        fits.append((result, metrics))
    if len(fits) == 2:
        (a, first), (b, second) = fits
        reference = JointCalibration(
            start,
            data,
            n=args.n,
            pricing_settings=dict(PRICING, log_modes=args.m, propagation="taylor"),
            filter_settings=dict(FILTER, log_modes=args.m, propagation="taylor"),
        )
        checked = reference.evaluate(b.parameters)
        report(
            case="matched_optimizers",
            taylor_over_contour_runtime=first["seconds"] / second["seconds"],
            objective_difference=b.objective - a.objective,
            same_point_objective_difference=b.objective - checked.loss,
            max_chart_difference=float(np.max(abs(a.coordinates - b.coordinates))),
        )
        if not np.isclose(checked.loss, b.objective, rtol=1e-9, atol=1e-9):
            raise ArithmeticError("Finite objectives disagree at the contour optimum")
    if not all(result.success for result, _ in fits):
        raise SystemExit("An optimizer did not converge; inspect the reported status")


if __name__ == "__main__":
    main()
