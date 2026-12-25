"""Compare logits and output routing under a fixed continuation on a CUDA device."""

import argparse
from pathlib import Path
from random import Random

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.profiling import RequestMetrics


def fixed_token(prompt_length, completion_index):
    return 42 + (prompt_length + completion_index * 7) % 100


def capture_logits(args):
    engine = LLM(args.model, enforce_eager=args.eager, max_model_len=1024, max_num_seqs=8,
                 max_num_batched_tokens=2048, gpu_memory_utilization=0.75, prefill_mode=args.prefill_mode,
                 prefill_chunk_size=127, scheduling_policy=args.scheduling_policy)
    rng = Random(17)
    prompts = {n: [rng.randrange(10000) for _ in range(n)] for n in (129, 525)}
    lengths = {129: 16, 525: 3}
    requests = engine.request_metrics = RequestMetrics()
    runner = engine.model_runner
    logits_by_token = {}
    run = runner.run
    samples = []

    def sampler(logits, temperatures):
        assert logits.shape[0] == temperatures.shape[0] == len(samples)
        logits_by_token.update(zip(samples, logits.float().cpu().unbind(), strict=True))
        return torch.tensor([fixed_token(*sample) for sample in samples], device=logits.device)

    def check_run(seqs, phase):
        samples[:] = [(seq.num_prompt_tokens, seq.num_completion_tokens) for seq in seqs
                      if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens]
        before = len(logits_by_token)
        tokens = run(seqs, phase)
        assert len(logits_by_token) - before == len(samples)
        return tokens

    runner.sampler = sampler
    runner.run = check_run
    engine.add_request(prompts[129], SamplingParams(max_tokens=lengths[129], ignore_eos=True))
    a = next(iter(requests.requests.values()))
    injected = False
    expected = {n: [fixed_token(n, i) for i in range(length)] for n, length in lengths.items()}
    outputs = {}
    while not engine.is_finished():
        if not injected and len(a.token_times_ns) == 3:
            engine.add_request(prompts[525], SamplingParams(max_tokens=lengths[525], ignore_eos=True))
            injected = True
        finished, _ = engine.step()
        outputs.update((requests.requests[seq_id].input_tokens, tokens) for seq_id, tokens in finished)
    assert outputs == expected
    return logits_by_token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--write-reference", action="store_true")
    parser.add_argument("--prefill-mode", choices=("mixed",), default="mixed")
    parser.add_argument("--scheduling-policy", choices=("static", "dynamic"), default="static")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    actual = capture_logits(args)
    if args.write_reference:
        torch.save(actual, args.reference)
        print(f"Recorded {len(actual)} reference logit rows")
        return
    expected = torch.load(args.reference, map_location="cpu", weights_only=True)
    assert actual.keys() == expected.keys()
    logits = torch.stack(list(actual.values()))
    reference = torch.stack([expected[key] for key in actual])
    error = logits - reference
    max_error = error.abs().max().item()
    max_relative_l2 = (error.norm(dim=1) / reference.norm(dim=1)).max().item()
    max_probability_error = (logits.softmax(-1) - reference.softmax(-1)).abs().sum(-1).max().item() / 2
    print(f"{args.prefill_mode} {args.scheduling_policy}: {len(actual)} logit rows, max abs {max_error:g}, "
          f"max relative L2 {max_relative_l2:.4%}, max probability TV {max_probability_error:.4%}, "
          "exact output routing")
    # Batch shape can change BF16 rounding, especially for logits close to zero.
    assert max_error <= 0.75 and max_relative_l2 <= 0.02 and max_probability_error <= 0.04
    top = reference.topk(2, dim=-1)
    separated = top.values[:, 0] - top.values[:, 1] > 0.5
    assert torch.equal(logits.argmax(dim=-1)[separated], top.indices[:, 0][separated])


if __name__ == "__main__":
    main()
