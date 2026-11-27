"""Joint P/Q correlated double Heston research engine."""

from .admissibility import certify
from .constraints import Coordinates
from .contracts import (
    Asian,
    Barrier,
    Forward,
    Futures,
    InversePerpetual,
    Leg,
    LinearPerpetual,
    Lookback,
    Option,
    VarianceSwap,
    barrier_grid,
)
from .contracts.advanced import Chooser, Compound, GeometricAsian
from .contracts.collateral import MarginLedger, MarginTerms, settle_margin
from .contracts.continuous import ContinuousBarrier
from .contracts.cross_margin import (
    CrossMarginLedger,
    MarginLeg,
    Wallet,
    settle_cross_margin,
)
from .contracts.events import BoundedClaim, CashFlow, ExerciseEvent, StateEvent
from .contracts.extended import (
    American,
    ArithmeticAsian,
    ContinuousAsian,
    ContinuousLookback,
    DiscreteLookback,
    DiscreteVariance,
    VarianceOption,
)
from .contracts.funding_rule import BasisFundingRule, FeedbackPerpetual
from .contracts.quanto import FXOverlay, QuantoEuropean, QuantoPerpetual
from .contracts.settlement import AnchoredInversePerpetual, PeriodicFunding
from .contracts.venue import (
    FundingSchedule,
    FXSweep,
    MarginTier,
    NettingGroup,
    TierSchedule,
    VenueMarginPolicy,
)
from .core import (
    StatePaths,
    drift,
    jump_log_ratio,
    log_density_increment,
    risk_premiums,
    simulate_states,
    state_covariance,
)
from .differentiation import argument_tangents, log_cumulants
from .differentiation.direct_second import direct_second
from .differentiation.killed import continuous_barrier_second
from .differentiation.path_jets import asian_second
from .differentiation.pricing_adjoint import PricingAdjoint, european_adjoint
from .differentiation.realspace import direct_sensitivity
from .differentiation.second_order import (
    SecondSensitivity,
    structural_hessian,
    structural_second,
)
from .direct import DirectEuropean, DirectResult, LogLaguerre, refine_surface
from .engine import Engine, Result
from .estimation import JointObjective, Quote, fit_joint
from .instruments import european, forward, implied_funding, perp_price, variance_swap
from .model import Arguments, Factor, Parameters, benchmark, coefficients
from .numerics.acceptance import NumericalAccuracyError, checked_price, payoff_bounds
from .numerics.adaptive import AccuracyResult, AdaptiveEngine
from .numerics.certified_reduction import CertifiedTucker, CompressionResult
from .numerics.contract_refinement import refine_contract
from .numerics.stability import (
    density_entropies,
    energy_bound,
    inverse_potential_limit,
    radial_fourier_bound,
)
from .observations import DirectReturnFilter, ParticleFilter
from .observations.cell_laguerre import (
    CellDiagnostics,
    CellLaguerreFilter,
    gamma_cell_integrals,
)
from .observations.guarded_grid import (
    ExitDiagnostics,
    FilterAccuracyError,
    GuardedGridFilter,
    variance_grid,
)
from .observations.positive import (
    KernelDiagnostics,
    PositiveHistory,
    PositiveReturnFilter,
)
from .observations.positive_grid import GridDiagnostics, PositiveGridFilter
from .observations.refinement import FilterRefinement, refine_filter
from .observations.smoothing import SpectralHistory, quote_operator
from .pricing import OptionPricer, expected_funding, price_path, simulate_paths
from .pricing.american import AmericanResult, refine_american, solve_american
from .pricing.continuous import ContinuousBarrierPricer
from .pricing.greeks import local_greeks
from .pricing.homogeneous_asian import homogeneous_asian, homogeneous_continuous_asian

# v0.7: implicit stopping, homogeneous path pricing, guarded cell filter and venue policy
from .pricing.implicit_obstacle import (
    ComplementarityError,
    ComplementarityResult,
    ImplicitVI,
    solve_implicit_obstacle,
)

# v0.6: shared obstacle, analytical joint likelihood and acceptance APIs
from .pricing.obstacle import ObstacleResult, solve_obstacle
from .pricing.path_spectral import PathResult
from .pricing.perpetual_rule import (
    FundingTransition,
    RuleValuation,
    funding_transition,
    funding_update,
    solve_funding_rule,
)
from .pricing.positive_stopping import PositiveStoppingResult, positive_american
from .pricing.unified import ForwardStart, PricingEngine, Stock, VolatilitySwap
from .risk.cross_margin import (
    CandidateResult,
    CrossMarginRisk,
    CrossMarginScenarios,
    cross_margin_risk,
    cross_margin_scenarios,
    scenario_marks_rates,
    select_cross_margin,
)
from .risk.margin import MarginScenarios, margin_scenarios
from .risk.scenarios import GainScenarios, Holding, Portfolio, PortfolioSolution
from .spectral import stationary
from .statistics import (
    MomentFeature,
    TransformJet,
    fit_gmm,
    hac_covariance,
    information,
    mixed_jet,
    select_observations,
    stationary_moments,
)
from .workflow import CalibrationResult, JointCalibration, MarketData
from .workflow.basis_fit import BasisFitResult, fit_model_and_basis
from .workflow.csv_data import load_market_data
from .workflow.curvature import Curvature, calibration_curvature
from .workflow.verification import (
    CalibrationVerification,
    ValidationPolicy,
    VerifiedCalibration,
    fit_verified,
    verify_calibration,
)

__all__ = [
    "AccuracyResult",
    "AdaptiveEngine",
    "American",
    "AmericanResult",
    "AnchoredInversePerpetual",
    "Arguments",
    "ArithmeticAsian",
    "Asian",
    "Barrier",
    "BasisFitResult",
    "BasisFundingRule",
    "BoundedClaim",
    "CalibrationResult",
    "CalibrationVerification",
    "CandidateResult",
    "CashFlow",
    "CellDiagnostics",
    "CellLaguerreFilter",
    "CertifiedTucker",
    "Chooser",
    "ComplementarityError",
    "ComplementarityResult",
    "Compound",
    "CompressionResult",
    "ContinuousAsian",
    "ContinuousBarrier",
    "ContinuousBarrierPricer",
    "ContinuousLookback",
    "Coordinates",
    "CrossMarginLedger",
    "CrossMarginRisk",
    "CrossMarginScenarios",
    "Curvature",
    "DirectEuropean",
    "DirectResult",
    "DirectReturnFilter",
    "DiscreteLookback",
    "DiscreteVariance",
    "Engine",
    "ExerciseEvent",
    "ExitDiagnostics",
    "FXOverlay",
    "FXSweep",
    "Factor",
    "FeedbackPerpetual",
    "FilterAccuracyError",
    "FilterRefinement",
    "Forward",
    "ForwardStart",
    "FundingSchedule",
    "FundingTransition",
    "Futures",
    "GainScenarios",
    "GeometricAsian",
    "GridDiagnostics",
    "GuardedGridFilter",
    "Holding",
    "ImplicitVI",
    "InversePerpetual",
    "JointCalibration",
    "JointObjective",
    "KernelDiagnostics",
    "Leg",
    "LinearPerpetual",
    "LogLaguerre",
    "Lookback",
    "MarginLedger",
    "MarginLeg",
    "MarginScenarios",
    "MarginTerms",
    "MarginTier",
    "MarketData",
    "MomentFeature",
    "NettingGroup",
    "NumericalAccuracyError",
    "ObstacleResult",
    "Option",
    "OptionPricer",
    "Parameters",
    "ParticleFilter",
    "PathResult",
    "PeriodicFunding",
    "Portfolio",
    "PortfolioSolution",
    "PositiveGridFilter",
    "PositiveHistory",
    "PositiveReturnFilter",
    "PositiveStoppingResult",
    "PricingAdjoint",
    "PricingEngine",
    "QuantoEuropean",
    "QuantoPerpetual",
    "Quote",
    "Result",
    "RuleValuation",
    "SecondSensitivity",
    "SpectralHistory",
    "StateEvent",
    "StatePaths",
    "Stock",
    "TierSchedule",
    "TransformJet",
    "ValidationPolicy",
    "VarianceOption",
    "VarianceSwap",
    "VenueMarginPolicy",
    "VerifiedCalibration",
    "VolatilitySwap",
    "Wallet",
    "argument_tangents",
    "asian_second",
    "barrier_grid",
    "benchmark",
    "calibration_curvature",
    "certify",
    "checked_price",
    "coefficients",
    "continuous_barrier_second",
    "cross_margin_risk",
    "cross_margin_scenarios",
    "density_entropies",
    "direct_second",
    "direct_sensitivity",
    "drift",
    "energy_bound",
    "european",
    "european_adjoint",
    "expected_funding",
    "fit_gmm",
    "fit_joint",
    "fit_model_and_basis",
    "fit_verified",
    "forward",
    "funding_transition",
    "funding_update",
    "gamma_cell_integrals",
    "hac_covariance",
    "homogeneous_asian",
    "homogeneous_continuous_asian",
    "implied_funding",
    "information",
    "inverse_potential_limit",
    "jump_log_ratio",
    "load_market_data",
    "local_greeks",
    "log_cumulants",
    "log_density_increment",
    "margin_scenarios",
    "mixed_jet",
    "payoff_bounds",
    "perp_price",
    "positive_american",
    "price_path",
    "quote_operator",
    "radial_fourier_bound",
    "refine_american",
    "refine_contract",
    "refine_filter",
    "refine_surface",
    "risk_premiums",
    "scenario_marks_rates",
    "select_cross_margin",
    "select_observations",
    "settle_cross_margin",
    "settle_margin",
    "simulate_paths",
    "simulate_states",
    "solve_american",
    "solve_funding_rule",
    "solve_implicit_obstacle",
    "solve_obstacle",
    "state_covariance",
    "stationary",
    "stationary_moments",
    "structural_hessian",
    "structural_second",
    "variance_grid",
    "variance_swap",
    "verify_calibration",
]
