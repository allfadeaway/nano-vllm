from contextlib import ExitStack, contextmanager
from time import perf_counter_ns

from nanovllm.profiling import milliseconds


class StepProfiler:
    """Collect rank-zero step statistics and optionally time host and CUDA work."""

    def __init__(self, cpu=False, cuda=False, nvtx=False, torch_trace=False):
        self.cpu = cpu
        self.cuda = cuda
        self.nvtx = nvtx
        self.torch_trace = torch_trace
        self.steps = []
        self.pending = []
        self.events = []
        self.current = None

    def begin(self):
        self.current = {"step": len(self.steps), "rank": 0, "start_ns": perf_counter_ns(),
                        "preemptions": 0, "output_tokens": 0}
        return self.current

    @contextmanager
    def span(self, name, gpu=False):
        use_events = gpu and self.cuda
        if use_events:
            from torch.cuda import Event

            start = self.events.pop() if self.events else Event(enable_timing=True)
            end = self.events.pop() if self.events else Event(enable_timing=True)
            start.record()
        host_start = perf_counter_ns() if self.cpu else None
        try:
            if self.nvtx or self.torch_trace:
                with self.ranges(name):
                    yield
            else:
                yield
        finally:
            if self.cpu:
                key = f"{name}_host_ms"
                self.current[key] = self.current.get(key, 0) + milliseconds(perf_counter_ns() - host_start)
            if use_events:
                end.record()
                self.pending.append((self.current, f"{name}_gpu_ms", start, end))

    @contextmanager
    def ranges(self, name):
        with ExitStack() as stack:
            if self.nvtx:
                from torch.cuda import nvtx

                stack.enter_context(nvtx.range(f"nanovllm.{name}"))
            if self.torch_trace:
                from torch.profiler import record_function

                stack.enter_context(record_function(f"nanovllm.{name}"))
            yield

    def end(self):
        if self.cpu:
            self.current["step_host_ms"] = milliseconds(perf_counter_ns() - self.current["start_ns"])
        self.steps.append(self.current)
        self.current = None
        if len(self.steps) % 32 == 0:
            self._resolve_events()

    def _resolve_events(self, wait=False):
        if not self.pending:
            return
        last_end = self.pending[-1][3]
        # All pairs are recorded on the same rank-zero stream.
        if not last_end.query():
            if not wait:
                return
            last_end.synchronize()
        for row, key, start, end in self.pending:
            row[key] = row.get(key, 0) + start.elapsed_time(end)
            self.events.extend((start, end))
        self.pending.clear()

    def rows(self, origin_ns):
        self._resolve_events(wait=True)
        rows = []
        for step in self.steps:
            row = dict(step)
            row["start_ms"] = milliseconds(row.pop("start_ns") - origin_ns)
            rows.append(row)
        return rows
