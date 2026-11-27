import math
from dataclasses import dataclass

from .options import Option


@dataclass(frozen=True)
class ContinuousBarrier:
    """Continuously monitored European barrier, cash rebate at expiry if knocked out."""

    option: Option
    lower: float | None = None
    upper: float | None = None
    knock: str = "out"
    rebate: float = 0.0

    def __post_init__(self):
        if self.option.exercise:
            raise NotImplementedError(
                "Early exercise combined with continuous barrier not implemented"
            )
        if self.lower is None and self.upper is None:
            raise ValueError("At least one barrier required")
        if any(
            x is not None and (x <= 0 or not math.isfinite(x))
            for x in (self.lower, self.upper)
        ):
            raise ValueError("Positive finite barriers required")
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower >= self.upper
        ):
            raise ValueError("Invalid barrier interval")
        if (
            self.knock not in ("in", "out")
            or not math.isfinite(self.rebate)
            or self.rebate < 0
            or self.knock == "in"
            and self.rebate
        ):
            raise ValueError("Invalid knock/rebate convention")
