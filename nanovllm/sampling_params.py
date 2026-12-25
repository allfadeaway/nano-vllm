from dataclasses import dataclass
from math import isfinite


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    ttft_slo_ms: float | None = None
    itl_slo_ms: float | None = None

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
        for value in (self.ttft_slo_ms, self.itl_slo_ms):
            if value is not None and (not isfinite(value) or value < 0.000001):
                raise ValueError("SLO must be finite and at least one nanosecond")
