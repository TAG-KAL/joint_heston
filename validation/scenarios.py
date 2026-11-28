"""Named parameter regimes shared by validation tests and benchmarks.

Every regime has a decoupled twin (a = b = c12 = c21 = 0) with an exact
Fourier reference. Correlated regimes are checked against Monte Carlo.
"""

from dataclasses import dataclass, replace

from joint_heston import Factor, benchmark


@dataclass(frozen=True)
class Scenario:
    name: str
    params: object
    variance: tuple
    spot: float = 100.0
    strikes: tuple = (85.0, 95.0, 100.0, 105.0, 115.0)
    maturities: tuple = (0.04, 0.15, 0.5)
    note: str = ""

    @property
    def decoupled(self):
        return replace(self.params, a=0.0, b=0.0, c12=0.0, c21=0.0)

    @property
    def is_decoupled(self):
        P = self.params
        return P.a == P.b == P.c12 == P.c21 == 0


def _base():
    return benchmark()


def scenarios():
    B = _base()
    low_feller = replace(
        B,
        factor1=Factor.natural(3, 0.6, 0.03, -0.6, 4),
        factor2=Factor.natural(12, 0.45, 0.03, -0.5, 15),
    )
    high_vol_of_vol = replace(
        B,
        factor1=Factor.natural(2, 1.2, 0.06, -0.7, 2.5),
        factor2=Factor.natural(10, 1.1, 0.03, -0.5, 12),
    )
    big_jumps = replace(B, lambda_p=1.0, lambda_q=1.6, sigma_j=0.2, mu_j_q=-0.12)
    strong_cross = replace(B, a=0.35, b=0.3, c12=-0.15, c21=0.15)
    return {
        s.name: s
        for s in (
            Scenario("benchmark", B, (0.028, 0.018), note="library benchmark()"),
            Scenario(
                "benchmark_decoupled",
                replace(B, a=0.0, b=0.0, c12=0.0, c21=0.0),
                (0.028, 0.018),
            ),
            Scenario(
                "low_feller",
                replace(low_feller, a=0.0, b=0.0, c12=0.0, c21=0.0),
                (0.02, 0.012),
                note="k1=0.6, k2=0.45: variance hits zero often",
            ),
            Scenario(
                "high_vol_of_vol",
                replace(high_vol_of_vol, a=0.0, b=0.0, c12=0.0, c21=0.0),
                (0.05, 0.03),
                note="large s, rho=-0.7: heavy skew",
            ),
            Scenario(
                "big_jumps",
                replace(big_jumps, a=0.0, b=0.0, c12=0.0, c21=0.0),
                (0.028, 0.018),
                note="lambda_q=1.6, sigma_j=0.2",
            ),
            Scenario(
                "strong_cross",
                strong_cross,
                (0.028, 0.018),
                note="a=0.35, b=0.3, |c|=0.15: far from affine",
            ),
            Scenario(
                "high_vol_of_vol_corr",
                replace(high_vol_of_vol, a=B.a, b=B.b, c12=B.c12, c21=B.c21),
                (0.05, 0.03),
                note="correlated heavy-skew regime",
            ),
            # A correlated low-Feller regime (k1 + k2 ~ 1) is rejected by the engine:
            # the C.11 equivalent-measure boundary condition is not established there.
        )
    }


def get(name):
    return scenarios()[name]
