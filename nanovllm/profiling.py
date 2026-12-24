from dataclasses import dataclass, field
from itertools import pairwise
from math import floor, ceil
from statistics import fmean


def milliseconds(ns):
    return ns / 1_000_000


@dataclass
class RequestTiming:
    seq_id: int
    arrival_ns: int
    enqueue_ns: int
    input_tokens: int
    requested_output_tokens: int
    token_times_ns: list[int] = field(default_factory=list)
    finish_ns: int | None = None

    def row(self, origin_ns):
        times = self.token_times_ns
        count = len(times)
        return {
            "seq_id": self.seq_id,
            "input_tokens": self.input_tokens,
            "requested_output_tokens": self.requested_output_tokens,
            "output_tokens": count,
            "arrival_ms": milliseconds(self.arrival_ns - origin_ns),
            "enqueue_ms": milliseconds(self.enqueue_ns - origin_ns),
            "admission_delay_ms": milliseconds(self.enqueue_ns - self.arrival_ns),
            "finish_ms": milliseconds(self.finish_ns - origin_ns) if self.finish_ns is not None else None,
            "ttft_ms": milliseconds(times[0] - self.arrival_ns) if count else None,
            "tpot_ms": milliseconds(times[-1] - times[0]) / (count - 1) if count > 1 else None,
            "itl_ms": [milliseconds(end - start) for start, end in pairwise(times)],
            "e2e_ms": milliseconds(self.finish_ns - self.arrival_ns) if self.finish_ns is not None else None,
        }


class RequestMetrics:
    def __init__(self):
        self.requests = {}
        self.last_finish_ns = None

    def enqueue(self, seq, enqueue_ns, arrival_ns):
        self.requests[seq.seq_id] = RequestTiming(
            seq.seq_id, enqueue_ns if arrival_ns is None else arrival_ns,
            enqueue_ns, seq.num_prompt_tokens, seq.max_tokens,
        )

    def observe(self, seqs, now_ns):
        for seq in seqs:
            request = self.requests.get(seq.seq_id)
            if request is None or seq.num_completion_tokens == len(request.token_times_ns):
                continue
            # Postprocess appends at most one token per sequence per step.
            request.token_times_ns.append(now_ns)
            if seq.is_finished:
                request.finish_ns = self.last_finish_ns = now_ns

    def rows(self, origin_ns):
        return [request.row(origin_ns) for request in self.requests.values()]


def distribution(samples):
    ordered = sorted(value for value in samples if value is not None)
    result = {"count": len(ordered), "mean": fmean(ordered) if ordered else None}
    for name, quantile in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
        if not ordered:
            result[name] = None
            continue
        index = quantile * (len(ordered) - 1)
        lower = floor(index)
        result[name] = ordered[lower] + (index - lower) * (ordered[ceil(index)] - ordered[lower])
    return result


def summarize_requests(rows, duration_ns):
    seconds = duration_ns / 1_000_000_000
    output_tokens = sum(row["output_tokens"] for row in rows)
    completed = sum(row["e2e_ms"] is not None for row in rows)
    summary = {
        "duration_s": seconds,
        "requests": len(rows),
        "completed_requests": completed,
        "output_tokens": output_tokens,
        "output_tokens_per_s": output_tokens / seconds if seconds > 0 else None,
        "requests_per_s": completed / seconds if seconds > 0 else None,
    }
    for metric in ("ttft_ms", "tpot_ms", "e2e_ms", "admission_delay_ms"):
        summary[metric] = distribution(row[metric] for row in rows)
    summary["itl_ms"] = distribution(interval for row in rows for interval in row["itl_ms"])
    return summary
