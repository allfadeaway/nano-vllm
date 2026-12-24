"""Check mixed paged Attention against independent dense causal Attention."""

from types import SimpleNamespace

import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.prefill_graph import PrefillGraph
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.attention import Attention
from nanovllm.utils.context import get_context, reset_context


def main():
    torch.manual_seed(23)
    runner = ModelRunner.__new__(ModelRunner)
    runner.block_size = 256
    runner.rank = 0
    runner.prefill_graph = None
    decode = Sequence(list(range(257)))
    decode.is_prefill = False
    decode.num_cached_tokens, decode.num_scheduled_tokens = 256, 1
    decode.block_table = [1, 3]
    prefill = Sequence(list(range(500)))
    prefill.num_cached_tokens, prefill.num_scheduled_tokens = 175, 129
    prefill.block_table = [2, 0]
    inputs, positions, samples, indices, _ = runner.prepare_run([decode, prefill], use_varlen=True)
    context = get_context()
    assert inputs.tolist() == [256, *range(175, 304)]
    assert positions.tolist() == [256, *range(175, 304)]
    assert samples == [0] and indices.tolist() == [0]
    assert context.cu_seqlens_q.tolist() == [0, 1, 130]
    assert context.cu_seqlens_k.tolist() == [0, 257, 561]
    assert context.block_tables.tolist() == [[1, 3], [2, 0]]

    head_dim = 64
    scale = head_dim ** -0.5
    attention = Attention(4, head_dim, scale, 2)
    attention.k_cache = torch.full((4, 256, 2, head_dim), float("nan"), device="cuda", dtype=torch.bfloat16)
    attention.v_cache = torch.full_like(attention.k_cache, float("nan"))
    k_cache = attention.k_cache.flatten(0, 1)
    v_cache = attention.v_cache.flatten(0, 1)
    queries, keys, values, outputs, write_slots = [], [], [], [], []
    for seq in (decode, prefill):
        start = seq.num_cached_tokens
        end = start + seq.num_scheduled_tokens
        q = torch.randn(end - start, 4, head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(end, 2, head_dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        slots = [seq.block_table[p // 256] * 256 + p % 256 for p in range(end)]
        k_cache[slots[:start]] = k[:start]
        v_cache[slots[:start]] = v[:start]
        queries.append(q)
        keys.append(k[start:])
        values.append(v[start:])
        write_slots.extend(slots[start:])

        scores = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(2, dim=1)) * scale
        causal = torch.arange(end, device="cuda") <= torch.arange(start, end, device="cuda")[:, None]
        weights = scores.masked_fill(~causal, float("-inf")).softmax(-1)
        outputs.append(torch.einsum("hqk,khd->qhd", weights, v.float().repeat_interleave(2, dim=1)))

    assert context.slot_mapping.tolist() == write_slots
    k, v = torch.cat(keys), torch.cat(values)
    actual = attention(torch.cat(queries), k, v).float()
    expected = torch.cat(outputs)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.03)
    torch.testing.assert_close(k_cache[write_slots], k, atol=0, rtol=0)
    torch.testing.assert_close(v_cache[write_slots], v, atol=0, rtol=0)
    print(f"Mixed paged Attention vs dense reference: max abs {(actual - expected).abs().max().item():g}")
    reset_context()

    # Replay the same attention with padding, then reduce the number of rows.
    config = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256, max_model_len=512,
                             max_prefill_tokens_per_step=144, prefill_mode="mixed", kvcache_block_size=256)
    q = torch.cat(queries)
    def forward(ids, positions):
        return attention(q[ids], k[ids], v[ids])

    with torch.device("cuda"):
        graph = PrefillGraph(forward, config)
    ids = torch.arange(len(write_slots), device="cuda")
    for batch, start in (([decode, prefill], 0), ([prefill], 1), ([decode, prefill], 0)):
        _, positions = runner.prepare_varlen(batch)
        assert graph.fits(len(ids) - start, get_context())
        assert not graph.fits(graph.capacity + 1, get_context())
        slots = write_slots[start:]
        k_cache[slots] = v_cache[slots] = float("nan")
        with torch.inference_mode():
            replay = graph.replay(ids[start:], positions).float()
        torch.testing.assert_close(replay, expected[start:], atol=0.01, rtol=0.03)
        torch.testing.assert_close(k_cache[write_slots], k, atol=0, rtol=0)
        torch.testing.assert_close(v_cache[write_slots], v, atol=0, rtol=0)
        assert k_cache[-1].isnan().all() and v_cache[-1].isnan().all()
        reset_context()
    print("Padded CUDA graph replay matches dense attention and preserves KV slots")


if __name__ == "__main__":
    main()
