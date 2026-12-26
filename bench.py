import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter_ns, sleep


WORKLOADS = {
    "prefill-heavy": (2048, 128),
    "decode-heavy": (128, 1024),
    "balanced": (512, 512),
}


def add_prefill_arguments(parser):
    parser.add_argument("--serving-mode", choices=("colocated", "pd_local"), default="colocated")
    parser.add_argument("--scheduling-policy", choices=("static", "dynamic", "dynamic_priority"), default="static")
    parser.add_argument("--latency-profile", nargs="+", default=[], help="calibration benchmark JSON files")
    parser.add_argument("--safety-margin-ms", type=float, default=0.5)
    parser.add_argument("--max-prefill-skips", type=int, default=4)
    parser.add_argument("--priority-aging-steps", type=int, default=64)
    parser.add_argument("--prefill-budgets", type=int, nargs="+", default=[], help="positive budget levels")
    parser.add_argument("--ttft-slo-ms", type=float)
    parser.add_argument("--itl-slo-ms", type=float)
    parser.add_argument("--prefill-mode", choices=("mixed",), default="mixed")
    parser.add_argument("--no-prefill-graph", dest="prefill_graph", action="store_false",
                        help="disable chunk graph replay while keeping Decode graphs available")
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--max-prefill-tokens-per-step", type=int)


def prefill_options(args):
    return {"serving_mode": args.serving_mode, "prefill_mode": args.prefill_mode, "prefill_graph": args.prefill_graph,
            "scheduling_policy": args.scheduling_policy, "latency_profiles": tuple(args.latency_profile),
            "safety_margin_ms": args.safety_margin_ms, "max_prefill_skips": args.max_prefill_skips,
            "priority_aging_steps": args.priority_aging_steps,
            "prefill_budgets": tuple(args.prefill_budgets),
            "prefill_chunk_size": args.prefill_chunk_size,
            "max_prefill_tokens_per_step": args.max_prefill_tokens_per_step}


@dataclass
class BenchmarkRequest:
    workload: str
    prompt: list[int]
    output_length: int
    arrival_offset_ns: int


def length_range(value):
    try:
        low, *rest = map(int, value.split(":"))
        high = rest[0] if rest else low
        if len(rest) <= 1 and 0 < low <= high:
            return low, high
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a positive length or MIN:MAX")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark nano-vllm with synthetic token IDs")
    parser.add_argument("--model", type=Path, default=Path("~/huggingface/Qwen3-0.6B"))
    parser.add_argument("--workload", choices=(*WORKLOADS, "mixed"), default="mixed")
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--request-rate", type=float, help="online arrivals per second")
    parser.add_argument("--num-requests", type=int, default=256)
    parser.add_argument("--input-length", type=length_range, metavar="N|MIN:MAX")
    parser.add_argument("--output-length", type=length_range, metavar="N|MIN:MAX")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1, help="number of unmeasured workload runs")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    add_prefill_arguments(parser)
    parser.add_argument("--alternate-slo-ms", type=float, nargs=2, metavar=("TTFT", "ITL"),
                        help="override both SLOs for requests 2, 4, 6, ... in arrival order")
    parser.add_argument("--profile-steps", action="store_true", help="collect batch, queue, and KV statistics")
    parser.add_argument("--profile-cpu", action="store_true", help="time step phases on the host")
    parser.add_argument("--profile-cuda", action="store_true", help="time rank-zero CUDA stream intervals")
    parser.add_argument("--profile-nvtx", action="store_true", help="emit NVTX ranges for Nsight Systems")
    parser.add_argument("--torch-profile", type=Path, metavar="TRACE.json", help="export a rank-zero Chrome trace")
    parser.add_argument("--trace-steps", type=int, default=12)
    parser.add_argument("--trace-skip-steps", type=int, default=0)
    parser.add_argument("--output", type=Path, help="JSON file or CSV directory for results")
    parser.add_argument("--output-format", choices=("json", "csv"), default="json")
    args = parser.parse_args(argv)
    if args.warmup < 0 or min(args.num_requests, args.repeats, args.max_model_len,
                              args.max_num_batched_tokens, args.max_num_seqs) < 1:
        parser.error("warm-up must be non-negative and counts and engine limits must be positive")
    if not 0 < args.gpu_memory_utilization <= 1 or not 1 <= args.tensor_parallel_size <= 8:
        parser.error("invalid GPU memory utilization or tensor parallel size")
    if args.trace_steps < 1 or args.trace_skip_steps < 0:
        parser.error("trace steps must be positive and skipped steps non-negative")
    if args.cuda_graph:
        batch_size = min(args.max_num_seqs, 512)
        if batch_size > 8 and batch_size % 16:
            parser.error("with CUDA Graph, --max-num-seqs must be at most 8, a multiple of 16, or at least 512")
    if args.mode == "online":
        rate = args.request_rate
        if rate is None or not isfinite(rate) or rate <= 0 or not isfinite(args.num_requests * 1e9 / rate):
            parser.error("online mode requires a finite positive --request-rate")
    elif args.request_rate is not None:
        parser.error("--request-rate requires online mode")
    return args


def make_workload(args, seed, vocab_size, max_model_len):
    rng = Random(seed)
    if args.workload == "mixed":
        workloads = [tuple(WORKLOADS)[i % len(WORKLOADS)] for i in range(args.num_requests)]
        rng.shuffle(workloads)
    else:
        workloads = [args.workload] * args.num_requests
    requests = []
    for index, workload in enumerate(workloads):
        default_input, default_output = WORKLOADS[workload]
        input_range = args.input_length or (default_input, default_input)
        output_range = args.output_length or (default_output, default_output)
        if input_range[1] + output_range[1] > max_model_len:
            raise ValueError(f"{workload} input + output can exceed max_model_len={max_model_len}")
        input_length = rng.randint(*input_range)
        output_length = rng.randint(*output_range)
        prompt = [rng.randrange(vocab_size) for _ in range(input_length)]
        offset = round(index * 1e9 / args.request_rate) if args.mode == "online" else 0
        requests.append(BenchmarkRequest(workload, prompt, output_length, offset))
    return requests


def drive(engine, requests, sampling_params, trace=None):
    start_ns = perf_counter_ns()
    next_request = 0
    while next_request < len(requests) or not engine.is_finished():
        while next_request < len(requests):
            request = requests[next_request]
            arrival_ns = start_ns + request.arrival_offset_ns
            if request.arrival_offset_ns and perf_counter_ns() < arrival_ns:
                break
            engine.add_request(request.prompt, sampling_params[next_request], arrival_ns=arrival_ns)
            next_request += 1
        if not engine.is_finished():
            engine.step()
            if trace is not None:
                trace.step()
        elif next_request < len(requests):
            next_arrival_ns = start_ns + requests[next_request].arrival_offset_ns
            sleep(max(0, (next_arrival_ns - perf_counter_ns()) / 1e9))
    return start_ns


@contextmanager
def chrome_trace(path, skip_steps, trace_steps):
    from torch.profiler import ProfilerActivity, profile, schedule

    path.parent.mkdir(parents=True, exist_ok=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=skip_steps, warmup=0, active=trace_steps, repeat=1)) as trace:
        yield trace
    if trace.step_num <= skip_steps:
        raise ValueError(f"trace skips {skip_steps} steps but the trial ran only {trace.step_num}")
    trace.export_chrome_trace(str(path))


def run_trial(engine, args, seed, metrics, steps=None, trace_path=None):
    import torch
    from nanovllm import SamplingParams

    requests = make_workload(args, seed, engine.config.hf_config.vocab_size, engine.config.max_model_len)
    capacity = engine.config.num_kvcache_blocks * engine.config.kvcache_block_size
    if any(len(request.prompt) + request.output_length - 1 > capacity for request in requests):
        raise ValueError(f"a request exceeds the KV cache capacity of {capacity} tokens")
    params = []
    for i, request in enumerate(requests):
        ttft, itl = args.ttft_slo_ms, args.itl_slo_ms
        if i % 2 and args.alternate_slo_ms:
            ttft, itl = args.alternate_slo_ms
        params.append(SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=request.output_length,
                                     ttft_slo_ms=ttft, itl_slo_ms=itl))
    torch.manual_seed(seed)
    engine.scheduler.reset_policy()
    engine.request_metrics = metrics
    engine.step_profiler = steps
    try:
        trace_window = chrome_trace(trace_path, args.trace_skip_steps, args.trace_steps) if trace_path else nullcontext()
        with trace_window as trace:
            start_ns = drive(engine, requests, params, trace)
    finally:
        engine.request_metrics = None
        engine.step_profiler = None
    if metrics is None:
        return None
    rows = metrics.rows(start_ns)
    if len(rows) != len(requests) or any(row["e2e_ms"] is None for row in rows):
        raise RuntimeError("benchmark ended with incomplete request metrics")
    for index, (row, request) in enumerate(zip(rows, requests)):
        row.update(request_index=index, workload=request.workload)
    return rows, metrics.last_finish_ns - start_ns, steps.rows(start_ns) if steps is not None else []


def main():
    args = parse_args()
    args.model = args.model.expanduser().resolve()
    if not args.model.is_dir():
        raise SystemExit(f"Local model directory does not exist: {args.model}")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < args.tensor_parallel_size:
        raise SystemExit("Benchmark requires a CUDA device for each tensor parallel rank")
    from nanovllm import LLM
    from nanovllm.benchmark_report import metadata, summarize_steps, write_report
    from nanovllm.profiling import RequestMetrics, summarize_requests
    from nanovllm.step_profiler import StepProfiler

    seeds = Random(args.seed)
    torch.manual_seed(seeds.getrandbits(63))
    warmup_seeds = Random(seeds.getrandbits(63))
    engine = LLM(str(args.model), enforce_eager=not args.cuda_graph,
                 max_model_len=args.max_model_len, max_num_batched_tokens=args.max_num_batched_tokens,
                 max_num_seqs=args.max_num_seqs, gpu_memory_utilization=args.gpu_memory_utilization,
                 tensor_parallel_size=args.tensor_parallel_size, profile_nvtx=args.profile_nvtx,
                 **prefill_options(args))
    for _ in range(args.warmup):
        run_trial(engine, args, warmup_seeds.getrandbits(63), None)
    trials = []
    for repeat in range(args.repeats):
        seed = seeds.getrandbits(63)
        trace_path = args.torch_profile
        if trace_path and args.repeats > 1:
            trace_path = trace_path.with_name(f"{trace_path.stem}-{repeat:02d}{trace_path.suffix}")
        steps = None
        if args.profile_steps or args.profile_cpu or args.profile_cuda or args.profile_nvtx or trace_path:
            steps = StepProfiler(cpu=args.profile_cpu, cuda=args.profile_cuda, nvtx=args.profile_nvtx,
                                 torch_trace=trace_path is not None)
        requests, duration_ns, step_rows = run_trial(engine, args, seed, RequestMetrics(), steps, trace_path)
        summary = {"repeat": repeat, "trial_seed": seed, "mode": args.mode, "workload": args.workload,
                   **summarize_requests(requests, duration_ns)}
        print(json.dumps(summary), flush=True)
        if args.output:
            if step_rows:
                summary["step_diagnostics"] = summarize_steps(step_rows, duration_ns)
            trials.append({"summary": summary, "requests": requests, "steps": step_rows})
    if args.output:
        write_report(args.output, args.output_format, metadata(args, engine), trials)


if __name__ == "__main__":
    main()
