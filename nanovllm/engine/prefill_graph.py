import torch

from nanovllm.utils.context import get_context, reset_context, set_context


class PrefillGraph:
    """One bounded, paged CUDA graph for chunked and mixed forwards."""

    @torch.inference_mode()
    def __init__(self, model, config, budget=None):
        self.budget = budget or config.max_prefill_tokens_per_step
        self.max_seqs = min(config.max_num_seqs, 32)
        self.max_context = config.max_model_len
        decode = self.max_seqs - 1
        n = min(config.max_num_batched_tokens, config.max_model_len,
                min(self.budget, 1024) + decode)
        self.capacity = n
        blocks = (config.max_model_len + config.kvcache_block_size - 1) // config.kvcache_block_size
        self.ids = torch.zeros(n, dtype=torch.long)
        self.positions = torch.zeros_like(self.ids)
        self.slots = torch.full((n,), -1, dtype=torch.int32)
        # One extra sequence isolates any padding from all real attention rows.
        self.tables = torch.zeros(self.max_seqs + 1, blocks, dtype=torch.int32)
        self.cu_q = torch.full((self.max_seqs + 2,), n, dtype=torch.int32)
        self.cu_q[0] = 0
        self.cu_k = self.cu_q.clone()
        set_context(True, self.cu_q, self.cu_k, n, config.max_model_len, self.slots, None, self.tables)
        self.graph = torch.cuda.CUDAGraph()
        model(self.ids, self.positions)
        with torch.cuda.graph(self.graph):
            self.outputs = model(self.ids, self.positions)
        reset_context()

    def fits(self, tokens, context):
        bs, width = context.block_tables.shape
        return (bs <= self.max_seqs and tokens <= self.capacity
                and context.max_seqlen_k <= self.max_context and width <= self.tables.size(1))

    def replay(self, ids, positions):
        context = get_context()
        n = ids.size(0)
        bs, width = context.block_tables.shape
        self.ids[:n].copy_(ids)
        self.positions[:n].copy_(positions)
        self.slots.fill_(-1)
        self.slots[:n].copy_(context.slot_mapping)
        self.tables[bs].zero_()
        self.tables[:bs, :width].copy_(context.block_tables)
        self.cu_q[:bs + 1].copy_(context.cu_seqlens_q)
        self.cu_q[bs + 1:].fill_(self.capacity)
        self.cu_k[:bs + 1].copy_(context.cu_seqlens_k)
        self.cu_k[bs + 1:].copy_(context.cu_seqlens_k[-1:] + (self.capacity - n))
        self.graph.replay()
        return self.outputs[:n]
