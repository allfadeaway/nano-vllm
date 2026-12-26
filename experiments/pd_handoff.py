"""Offline, paired-seed single-GPU handoff cost sweep using bench.py."""

import argparse
from pathlib import Path
from random import Random

import torch

from bench import parse_args, prefill_options, run_trial
from nanovllm import LLM
from nanovllm.benchmark_report import metadata, summarize_steps, write_report
from nanovllm.profiling import RequestMetrics, summarize_requests
from nanovllm.step_profiler import StepProfiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--serving-mode", required=True, choices=("colocated", "pd_local"))
    parser.add_argument("--output-dir", type=Path, required=True)
    opts = parser.parse_args()
    flags = ["--model", opts.model, "--serving-mode", opts.serving_mode,
             "--max-num-seqs", "32", "--max-num-batched-tokens", "4096",
             "--gpu-memory-utilization", "0.75", "--prefill-chunk-size", "256",
             "--profile-cpu", "--profile-cuda", "--output-length", "128", "--workload", "balanced"]
    engine = LLM(opts.model, max_num_seqs=32, max_num_batched_tokens=4096,
                 gpu_memory_utilization=0.75, **prefill_options(parse_args(flags)))
    cases = [(n, 1) for n in (128, 256, 512, 1024, 2048, 3072)]
    cases += [(1024, count) for count in (2, 4, 8, 16)]
    cases += [(16, 16)]  # All 16 requests complete Prefill in the same 256-token step.
    for i, (length, count) in enumerate(cases):
        path = opts.output_dir / opts.serving_mode / f"{length}x{count}.json"
        args = parse_args(flags + ["--num-requests", str(count), "--input-length", str(length),
                                   "--seed", str(123 + i), "--output", str(path)])
        seeds = Random(args.seed)
        seeds.getrandbits(63)  # Same trial seed sequence as bench.main.
        warmup = Random(seeds.getrandbits(63))
        run_trial(engine, args, warmup.getrandbits(63), None)
        trials = []
        for repeat in range(args.repeats):
            seed = seeds.getrandbits(63)
            rows, ns, steps = run_trial(engine, args, seed, RequestMetrics(), StepProfiler(cpu=True, cuda=True))
            stats = summarize_steps(steps, ns)
            expected = count if opts.serving_mode == "pd_local" else 0
            assert stats["handoff_count"] == expected and stats["kv_transfer_tokens"] == expected * length
            assert stats["kv_transfer_bytes"] == sum(r["kv_transfer_bytes"] for r in rows)
            assert all(r["output_tokens"] == 128 for r in rows)
            summary = dict(repeat=repeat, trial_seed=seed, mode=args.mode, workload=args.workload,
                           step_diagnostics=stats, **summarize_requests(rows, ns))
            trials.append(dict(summary=summary, requests=rows, steps=steps))
        write_report(path, "json", metadata(args, engine), trials)
        print(path, flush=True)


if __name__ == "__main__":
    main()
