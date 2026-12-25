"""Run from the repository root with Matplotlib installed.

python -m experiments.prefill_decode_interference --model /path/to/Qwen3-0.6B
"""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

from bench import add_prefill_arguments, prefill_options


A_INPUT = 128
A_OUTPUT = 512
B_INPUT = 2048
INSERT_AFTER = 100


def run_case(engine, prompt_a, prompt_b=None, *, itl_slo_ms=None, ttft_slo_ms=None):
    from nanovllm import SamplingParams
    from nanovllm.profiling import RequestMetrics
    from nanovllm.step_profiler import StepProfiler

    requests = RequestMetrics()
    engine.scheduler.reset_policy()
    steps = StepProfiler(cpu=True, cuda=True)
    params_a = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=A_OUTPUT, itl_slo_ms=itl_slo_ms)
    params_b = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=1, ttft_slo_ms=ttft_slo_ms)
    engine.request_metrics = requests
    engine.step_profiler = steps
    inserted_at = None
    try:
        origin_ns = perf_counter_ns()
        engine.add_request(prompt_a, params_a)
        request_a = next(iter(requests.requests.values()))
        while not engine.is_finished():
            if prompt_b is not None and inserted_at is None and len(request_a.token_times_ns) == INSERT_AFTER:
                inserted_at = len(steps.steps)
                engine.add_request(prompt_b, params_b)
            engine.step()
    finally:
        engine.request_metrics = None
        engine.step_profiler = None

    rows = requests.rows(origin_ns)
    if rows[0]["output_tokens"] != A_OUTPUT or request_a.finish_ns is None:
        raise RuntimeError("A did not complete all 512 output tokens")
    step_rows = steps.rows(origin_ns)
    event = None
    if prompt_b is not None:
        if inserted_at is None or len(rows) != 2 or rows[1]["output_tokens"] != 1:
            raise RuntimeError("B was not inserted or did not complete")
        b = list(requests.requests.values())[1]
        if b.finish_ns is None or b.enqueue_ns < request_a.token_times_ns[INSERT_AFTER - 1]:
            raise RuntimeError("B did not complete after A's token 100")
        prefill = [step for step in step_rows[inserted_at:] if step["start_ms"] <= rows[1]["finish_ms"]
                   and step.get("prefill_input_tokens", step["input_tokens"] if step["phase"] == "prefill" else 0)]
        if sum(step.get("prefill_input_tokens", step["input_tokens"]) for step in prefill) != B_INPUT:
            raise RuntimeError("B did not execute exactly 2048 Prefill tokens")
        times = request_a.token_times_ns
        indices = [i for i in range(len(times) - 1) if times[i] < b.finish_ns and times[i + 1] > b.enqueue_ns]
        event = {"b_ttft_ms": rows[1]["ttft_ms"], "b_prefill_steps": prefill, "itl_indices": indices,
                 "a_itl_slo_met": rows[0]["request_itl_slo_met"], "b_ttft_slo_met": rows[1]["ttft_slo_met"],
                 "window_steps": [s for s in step_rows[inserted_at:] if s["start_ms"] <= rows[1]["finish_ms"]]}
    return rows[0]["itl_ms"], event


def plot_itl(path, curves):
    from matplotlib import pyplot as plt

    tokens = range(2, A_OUTPUT + 1)
    fig, (full, zoom) = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    for ax, window in ((full, slice(None)), (zoom, slice(88, 124))):
        visible_tokens = tokens[window]
        for label, repeats, color in zip(("A only", "A + B"), curves, ("#3267a8", "#c43b27")):
            for itl in repeats:
                ax.plot(visible_tokens, itl[window], color=color, alpha=0.16, linewidth=0.8)
            medians = [median(values) for values in zip(*repeats)]
            ax.plot(visible_tokens, medians[window], color=color, label=label)
        ax.axvline(INSERT_AFTER + 1, color="0.4", linestyle="--", linewidth=0.9, label="First ITL after B arrives")
        ax.set_ylabel("A ITL (ms)")
        ax.grid(alpha=0.2)
    full.set_title("Prefill interference with A's Decode")
    full.set_xlim(2, A_OUTPUT)
    full.legend()
    zoom.set_xlim(90, 125)
    zoom.set_xlabel("A output token index (interval ends at this token)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_budget(path, steps, itl, itl_slo_ms):
    """Show one measured pair without mixing decisions across different trials."""
    from matplotlib import pyplot as plt

    elapsed = [row["start_ms"] - steps[0]["start_ms"] for row in steps]
    end = [t + row["step_host_ms"] for t, row in zip(elapsed, steps)]
    fig, (latency, budget) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
    latency.set_title("First measured pair during B's prefill")
    completions = [t for t, row in zip(end, steps) if row["decode_input_tokens"]]
    latency.plot(completions, itl[INSERT_AFTER - 1:INSERT_AFTER - 1 + len(completions)],
                 "o-", color="#3267a8", label="A ITL")
    if itl_slo_ms is not None:
        latency.axhline(itl_slo_ms, color="#c43b27", linestyle="--", label="ITL SLO")
    latency.set_ylabel("Milliseconds")
    for field, label, color in (("prefill_budget", "Selected", "#208879"),
                                ("prefill_input_tokens", "Executed", "#283b55")):
        budget.stairs([row[field] for row in steps], [*elapsed, end[-1]], label=label,
                      color=color, linewidth=2 if field == "prefill_budget" else 1,
                      linestyle="-" if field == "prefill_budget" else "--")
    budget.set_ylabel("Prefill tokens")
    budget.set_xlabel("Time from first scheduling step after B arrived (ms)")
    for ax in (latency, budget):
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/prefill-decode-interference"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3, help="measured pairs after one warm-up pair")
    add_prefill_arguments(parser)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    import torch
    from nanovllm import LLM
    from nanovllm.benchmark_report import metadata, write_csv

    engine = LLM(str(args.model.expanduser().resolve()), max_model_len=4096,
                 max_num_batched_tokens=4096, max_num_seqs=args.max_num_seqs, gpu_memory_utilization=0.75,
                 **prefill_options(args))
    rng = Random(args.seed)
    vocab_size = engine.config.hf_config.vocab_size
    curves = ([], [])
    samples, pairs = [], []
    for repeat in range(args.repeats + 1):
        prompt_a = [rng.randrange(vocab_size) for _ in range(A_INPUT)]
        prompt_b = [rng.randrange(vocab_size) for _ in range(B_INPUT)]
        seed = rng.getrandbits(63)
        cases = {}
        for inject in (False, True) if repeat % 2 else (True, False):
            torch.manual_seed(seed)
            cases[inject] = run_case(engine, prompt_a, prompt_b if inject else None,
                                     itl_slo_ms=args.itl_slo_ms, ttft_slo_ms=args.ttft_slo_ms)
        if repeat == 0:
            continue
        baseline, _ = cases[False]
        interference, event = cases[True]
        curves[0].append(baseline)
        curves[1].append(interference)
        target = INSERT_AFTER - 1  # ITL[0] ends at token 2.
        indices = event.pop("itl_indices")
        baseline_peak = max(baseline[i] for i in indices)
        interference_peak = max(interference[i] for i in indices)
        pairs.append({"repeat": repeat, "trial_seed": seed, "a_only_ms": baseline[target],
                      "a_plus_b_ms": interference[target], "extra_ms": interference[target] - baseline[target],
                      "a_only_window_peak_ms": baseline_peak, "a_plus_b_window_peak_ms": interference_peak,
                      "window_peak_extra_ms": interference_peak - baseline_peak,
                      "affected_interval_ends": [i + 2 for i in indices], **event})
        samples.extend({"repeat": repeat, "a_token": token, "a_only_ms": alone, "a_plus_b_ms": injected}
                       for token, (alone, injected) in enumerate(zip(baseline, interference), start=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "a_itl.csv", samples)
    metrics = ("a_only_ms", "a_plus_b_ms", "extra_ms", "a_only_window_peak_ms", "a_plus_b_window_peak_ms",
               "window_peak_extra_ms", "b_ttft_ms")
    medians = {key: median(pair[key] for pair in pairs) for key in metrics}
    report = {"metadata": metadata(args, engine), "a_tokens": [A_INPUT, A_OUTPUT], "b_tokens": [B_INPUT, 1],
              "injected_after_a_token": INSERT_AFTER, "itl_ends_at_a_token": INSERT_AFTER + 1,
              "median_ms": medians, "pairs": pairs}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    plot_itl(args.output_dir / "a_itl.png", curves)
    plot_budget(args.output_dir / "budget.png", pairs[0]["window_steps"], curves[1][0], args.itl_slo_ms)
    print(json.dumps(medians))


if __name__ == "__main__":
    main()
