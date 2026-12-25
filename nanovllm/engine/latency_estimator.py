"""Scheduler-side latency estimates in milliseconds, keyed by execution shape."""

from collections import defaultdict
import json
from pathlib import Path


def decode_bucket(count):
    return 1 << (count - 1).bit_length()


class LatencyEstimator:
    def __init__(self, profiles=()):
        samples = defaultdict(list)
        for path in profiles:
            report = json.loads(Path(path).read_text(encoding="utf-8"))
            default = report["metadata"]["max_prefill_tokens_per_step"]
            for trial in report["trials"]:
                for row in trial["steps"]:
                    # Only batches with Decode necessarily materialize a token.
                    n = row["decode_input_tokens"]
                    if n and "step_host_ms" in row:
                        budget = row.get("graph_budget", default) if row["prefill_input_tokens"] else 0
                        key = (row["execution"], budget, decode_bucket(n))
                        samples[key].append(row["step_host_ms"])
        if profiles and not samples:
            raise ValueError("calibration requires benchmark JSON with --profile-cpu and Decode steps")
        self.initial = {key: sorted(values)[int(0.9 * (len(values) - 1))]
                        for key, values in samples.items()}
        self.reset()

    def reset(self):
        self.table = self.initial.copy()

    def predict(self, execution, budget, count):
        bucket = decode_bucket(count)
        value = self.table.get((execution, budget, bucket))
        if value is not None:
            return value
        # Prefer a larger observed batch, otherwise use the slowest neighboring sample.
        neighbors = [(n, ms) for (mode, b, n), ms in self.table.items()
                     if mode == execution and b == budget]
        larger = [(n, ms) for n, ms in neighbors if n > bucket]
        if larger:
            return min(larger)[1]
        return max((ms for _, ms in neighbors), default=None)

    def observe(self, execution, budget, count, elapsed_ms):
        key = (execution, budget, decode_bucket(count))
        old = self.table.get(key, elapsed_ms)
        self.table[key] = old + 0.1 * (elapsed_ms - old)
