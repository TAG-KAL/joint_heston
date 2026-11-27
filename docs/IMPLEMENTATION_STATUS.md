# v0.7 implementation status

The extended 19-parameter and restricted 18-parameter models are unchanged. Direct Laguerre remains primary. Numerical alternatives are identified explicitly; finite-system tests do not establish continuum convergence.

| Area | New or retained usable capability | Outstanding work |
|---|---|---|
| Model and core | Canonical P/Q, measure change, Möbius and symplectic references, tensor completion | Exact general boundary/moment classification |
| Numerical performance | Vectorized multi-RHS tensor action, normalized Asian state caching, independent axis refinement | Broad matched-accuracy and large-system performance; adaptive compression robustness |
| American | Implicit coefficient-space VI with KKT checks and independent holdout checks; positive-grid stopping bracket | Holdout obstacle violations, continuum space/time convergence and high-cutoff solver performance |
| Asian | Remaining-strike homogeneous recursion, arbitrary positive-weight fixing schedule, continuous-average time refinement, matched first and mixed second derivatives | General cutoff convergence; true continuous average limit |
| Realized variance | Exact Gaussian-square hat insertion, matched structural first/mixed second derivatives | Accumulator and spectral convergence; all discrete-path Greeks |
| Filtering | Integrated Laguerre cell kernels, positivity repair budget, smoothing, independent refinement, occupied-state exit diagnostics | Intrinsic positivity; strict repair limits currently fail tested cells; analytic sensitivities of repaired and positive-grid filters |
| Calibration | Existing joint likelihood and constrained coordinates, new analytic Asian and continuous variance-option quotes | Non-smooth, lookback, quanto, feedback and other unsupported quote curvature; actual market validation by user |
| Perpetual | Supplied periodic feedback rule, conditional mark/basis fixed point, start/end linear/inverse settlement, explicit anchor test | Venue identification, cell transition repair/refinement, continuum transversality, full analytic calibration of feedback-rule parameters |
| Margin | Supplied risk tiers, explicit opposite-side credits, fractional lot liquidation, FX sweep costs and funding schedules | Actual venue rule validation, intragrid events/proration, general nonlinear global portfolio optimization |
| Acceptance | Per-axis price and filter checks; strict acceptance can reject large repair and holdout errors | General mathematical continuum error certificate; legacy pricing remains unchecked unless requested |

Market calibration has not been performed in this release. See [measured results](VALIDATION_V07.md) and the [migration guide](../README.md).
