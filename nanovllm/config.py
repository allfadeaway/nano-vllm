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
    prefill_mode: str = "legacy"
    prefill_graph: bool = True
    prefill_chunk_size: int | None = None
    max_prefill_tokens_per_step: int | None = None

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.max_num_batched_tokens < 1 or self.max_num_seqs < 1:
            raise ValueError("batch token and sequence limits must be positive")
        if self.prefill_mode not in ("legacy", "interleaved", "mixed"):
            raise ValueError("prefill_mode must be legacy, interleaved, or mixed")
        if self.prefill_mode == "legacy":
            if self.prefill_chunk_size is not None or self.max_prefill_tokens_per_step is not None:
                raise ValueError("Prefill chunk and budget require a chunked mode")
        else:
            if self.prefill_chunk_size is None or self.prefill_chunk_size < 1:
                raise ValueError("prefill_chunk_size must be positive")
            if self.max_prefill_tokens_per_step is None:
                self.max_prefill_tokens_per_step = self.prefill_chunk_size
            if self.max_prefill_tokens_per_step < 1:
                raise ValueError("max_prefill_tokens_per_step must be positive")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
