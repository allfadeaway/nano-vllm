"""Compare fixed-continuation logits and KV handoffs on one CUDA device."""

import argparse
from random import Random

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.pd_coordinator import PDCoordinator
from nanovllm.engine.scheduler import Scheduler
from nanovllm.profiling import RequestMetrics
from nanovllm.step_profiler import StepProfiler


def run(engine, prompts, chunk, pd):
    # Use fresh block metadata on each run and the same weights and captured graphs.
    s = engine.scheduler = Scheduler(engine.config)
    s.prefill_chunk_size = s.max_prefill_tokens_per_step = chunk
    runner = engine.model_runner
    moved = []
    cache = runner.kv_cache
    if pd:
        s.pd = PDCoordinator(s, cache)
        copy = s.pd.transfer.copy

        def checked_copy(src, dst, n, profiler):
            total = copy(src, dst, n, profiler)
            moved.append(n)
            for i, (a, b) in enumerate(zip(src, dst, strict=True)):
                valid = min(s.block_size, n - i * s.block_size)
                assert torch.equal(cache[:, :, a, :valid], cache[:, :, b, :valid])
            return total

        s.pd.transfer.copy = checked_copy

    metrics = engine.request_metrics = RequestMetrics()
    profiler = engine.step_profiler = StepProfiler(cpu=True, cuda=True)
    logits, samples, finished = {}, [], {}
    ids = {}
    for i, prompt in enumerate(prompts):
        engine.add_request(prompt, SamplingParams(temperature=0.7, max_tokens=5, ignore_eos=True,
                                                 ttft_slo_ms=500, itl_slo_ms=10000), arrival_ns=0)
        ids[s.waiting[-1].seq_id] = i

    def sample(rows, temperatures):
        assert len(samples) == len(rows) == len(temperatures)
        logits.update(zip(samples, rows.float().cpu().unbind(), strict=True))
        return torch.tensor([42 + i + 10*j for i, j in samples], device=rows.device)

    original, sampler = runner.run, runner.sampler

    def check_run(seqs, phase):
        samples[:] = [(ids[x.seq_id], x.num_completion_tokens) for x in seqs
                      if x.num_cached_tokens + x.num_scheduled_tokens == len(x)]
        for x in seqs:
            if not x.is_prefill:
                assert x.num_cached_tokens == len(x) - 1 and len(x.block_table) == x.num_blocks
        return original(seqs, phase)

    runner.run, runner.sampler = check_run, sample
    try:
        while not engine.is_finished():
            outputs, _ = engine.step()
            finished.update((ids[key], tokens) for key, tokens in outputs)
            assert len(profiler.steps) < 200
    finally:
        runner.run, runner.sampler = original, sampler
    assert finished == {i: [42 + i + 10*j for j in range(5)] for i in range(len(prompts))}
    assert all(len(r.token_times_ns) == 5 for r in metrics.requests.values())
    assert not s.block_manager.used_block_ids
    steps = profiler.rows(0)
    execution = "eager" if engine.config.enforce_eager else "cuda_graph"
    assert all(t["execution"] == execution for t in steps)
    if pd:
        assert moved == list(map(len, prompts))
        assert sum(t.get("handoff_count", 0) for t in steps) == len(moved)
        assert sum(t.get("kv_transfer_bytes", 0) for t in steps) == sum(moved) * s.pd.transfer.token_bytes
        for request, n in zip(metrics.requests.values(), moved, strict=True):
            assert request.kv_transfer_bytes == n * s.pd.transfer.token_bytes
        for stage in ("export", "transfer", "import"):
            assert sum(t.get(f"kv_{stage}_gpu_ms", 0) for t in steps) > 0
    else:
        assert not any(t.get("handoff_count") for t in steps)
    return logits, [(t["phase"], t["input_tokens"], t["batch_size"]) for t in steps]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    engine = LLM(args.model, serving_mode="pd_local", max_num_seqs=8, max_num_batched_tokens=4096,
                 gpu_memory_utilization=0.75, enforce_eager=args.eager,
                 prefill_budgets=(128, 256, 512), prefill_chunk_size=512)
    rng = Random(17)
    rows = 0
    phases = set()
    for chunk in (128, 256, 512):
        for lengths in [(1, 127, 128, 255), (256, 257, 511, 512), (513, 1024, 2048, 3073), (512, 513)]:
            prompts = [[rng.randrange(10000) for _ in range(n)] for n in lengths]
            if lengths == (512, 513):
                prompts[1][:512] = prompts[0]
            baseline, ref_steps = run(engine, prompts, chunk, False)
            actual, steps = run(engine, prompts, chunk, True)
            assert steps == ref_steps and actual.keys() == baseline.keys()
            assert len(actual) == 5 * len(lengths)
            for key in actual:
                assert torch.equal(actual[key], baseline[key]), (chunk, lengths, key)
            rows += len(actual)
            phases.update(t[0] for t in steps)
    assert phases == {"prefill", "mixed", "decode"}
    print(f"eager={args.eager} exact KV, {rows} exact logit rows, all phases and output routing passed")


if __name__ == "__main__":
    main()
