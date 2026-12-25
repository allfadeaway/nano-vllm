"""Compare graph replay with a shape-matched eager Qwen forward on CUDA."""

import argparse
from random import Random

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import reset_context


@torch.inference_mode()
def check_step(engine, seqs):
    runner = engine.model_runner
    ids, positions, samples, rows, _ = runner.prepare_run(seqs, True)
    graph = runner.select_graph(len(ids))
    actual = graph.replay(ids, positions)

    # Keep the GEMM shape fixed. The eager reference uses a real, independent
    # sequence instead of the graph's masked slots and static block table.
    pad = graph.capacity - len(ids)
    reference = list(seqs)
    if pad:
        dummy = Sequence([0] * pad)
        dummy.num_scheduled_tokens = pad
        dummy.block_table = [engine.scheduler.block_manager.free_block_ids[-1]]
        reference.append(dummy)
    x, pos = runner.prepare_varlen(reference)
    expected = runner.model(x, pos)[:len(ids)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    tokens = [None] * len(seqs)
    if samples:
        logits = runner.model.compute_logits(actual.index_select(0, rows))
        for index, token in zip(samples, logits.argmax(-1).tolist(), strict=True):
            tokens[index] = token
    reset_context()
    return tokens, graph.budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    engine = LLM(args.model, max_model_len=1024, max_num_seqs=8, max_num_batched_tokens=2048,
                 gpu_memory_utilization=0.75, prefill_mode="mixed", prefill_chunk_size=512,
                 prefill_budgets=(128, 256, 512))
    scheduler = engine.scheduler
    rng = Random(17)
    prompts = [[rng.randrange(10000) for _ in range(n)] for n in (129, 1000)]
    engine.add_request(prompts[0], SamplingParams(ignore_eos=True, max_tokens=16))
    a = scheduler.waiting[0]
    phases, graphs = [], []
    budgets = iter([128, 128, 128, 256, 512, 512])
    while not engine.is_finished():
        if a.num_completion_tokens == 3:
            engine.add_request(prompts[1], SamplingParams(ignore_eos=True, max_tokens=1))
        if scheduler.waiting:
            scheduler.max_prefill_tokens_per_step = next(budgets)
        seqs, phase = scheduler.schedule()
        if phase == "decode":
            tokens = engine.model_runner.run(seqs, phase)
        else:
            tokens, graph_budget = check_step(engine, seqs)
            graphs.append(graph_budget)
            phases.append(phase)
        scheduler.postprocess(seqs, tokens)
    assert phases == ["prefill"] * 2 + ["mixed"] * 4
    assert graphs == [128, 128, 128, 256, 512, 128]
    assert a.num_completion_tokens == 16
    print(f"All {len(phases)} graph forwards match shape-matched eager hidden states exactly")


if __name__ == "__main__":
    main()
