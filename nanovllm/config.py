import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    profile_nvtx: bool = False
    prefill_mode: str = "mixed"
    prefill_graph: bool = True
    prefill_budgets: tuple[int, ...] = ()
    prefill_chunk_size: int | None = None
    max_prefill_tokens_per_step: int | None = None

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.max_num_batched_tokens < 1 or self.max_num_seqs < 1:
            raise ValueError("batch token and sequence limits must be positive")
        if self.prefill_mode != "mixed":
            raise ValueError("only mixed scheduling is supported")
        if self.prefill_chunk_size is None:
            self.prefill_chunk_size = 256
        if self.max_prefill_tokens_per_step is None:
            self.max_prefill_tokens_per_step = self.prefill_chunk_size
        if min(self.prefill_chunk_size, self.max_prefill_tokens_per_step) < 1:
            raise ValueError("Prefill chunk size and budget must be positive")
        if any(not isinstance(b, int) or b <= 0 for b in self.prefill_budgets):
            raise ValueError("budget levels must be positive integers")
        limit = self.max_prefill_tokens_per_step
        self.prefill_budgets = tuple(sorted({limit, *(b for b in self.prefill_budgets if b < limit)}))
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
