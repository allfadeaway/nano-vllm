import os
from dataclasses import dataclass
from math import isfinite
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
    serving_mode: str = "colocated"
    prefill_graph: bool = True
    prefill_budgets: tuple[int, ...] = ()
    scheduling_policy: str = "static"
    latency_profiles: tuple[str, ...] = ()
    safety_margin_ms: float = 0.5
    max_prefill_skips: int = 4
    priority_aging_steps: int = 64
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
        if self.serving_mode not in ("colocated", "pd_local"):
            raise ValueError("serving_mode must be colocated or pd_local")
        if self.serving_mode == "pd_local" and self.tensor_parallel_size != 1:
            raise ValueError("pd_local requires tensor_parallel_size=1")
        if self.scheduling_policy not in ("static", "dynamic", "dynamic_priority"):
            raise ValueError("scheduling_policy must be static, dynamic or dynamic_priority")
        if self.max_prefill_skips < 1 or not isfinite(self.safety_margin_ms) or self.safety_margin_ms < 0:
            raise ValueError("max_prefill_skips must be positive and the safety margin finite and nonnegative")
        if self.priority_aging_steps < 1:
            raise ValueError("priority_aging_steps must be positive")
        dynamic = self.scheduling_policy != "static"
        if self.prefill_chunk_size is None:
            self.prefill_chunk_size = 512 if dynamic else 256
        if self.max_prefill_tokens_per_step is None:
            self.max_prefill_tokens_per_step = self.prefill_chunk_size
        if min(self.prefill_chunk_size, self.max_prefill_tokens_per_step) < 1:
            raise ValueError("Prefill chunk size and budget must be positive")
        if dynamic and not self.prefill_budgets:
            self.prefill_budgets = (128, 256, 512)
        if any(not isinstance(b, int) or b <= 0 for b in self.prefill_budgets):
            raise ValueError("budget levels must be positive integers")
        limit = self.max_prefill_tokens_per_step
        self.prefill_budgets = tuple(sorted({min(b, limit) for b in self.prefill_budgets} | {limit}))
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
