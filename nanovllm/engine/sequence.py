from copy import copy
from dataclasses import dataclass
from enum import Enum, auto
from itertools import count
from time import perf_counter_ns

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass(frozen=True)
class RequestState:
    """Logical state after first sampling. Physical block IDs stay at the sender."""
    seq_id: int
    token_ids: tuple[int, ...]
    num_prompt_tokens: int
    num_cached_tokens: int
    sampling: SamplingParams
    arrival_ns: int
    first_token_ns: int
    last_token_ns: int
    num_preemptions: int
    last_served_step: int


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params=SamplingParams(), *, arrival_ns=None, seq_id=None):
        self.seq_id = next(Sequence.counter) if seq_id is None else seq_id
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.num_preemptions = 0
        self.last_served_step = 0
        self.is_prefill = True
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        # Deadlines stay on the scheduler rank, including across KV recomputation.
        self.arrival_ns = perf_counter_ns() if arrival_ns is None else arrival_ns
        self.first_token_ns = self.last_token_ns = None
        self.ttft_slo_ns = round(sampling_params.ttft_slo_ms * 1e6) if sampling_params.ttft_slo_ms else None
        self.itl_slo_ns = round(sampling_params.itl_slo_ms * 1e6) if sampling_params.itl_slo_ms else None

    def export_state(self) -> RequestState:
        if (self.is_finished or self.num_completion_tokens != 1 or self.num_scheduled_tokens
                or self.num_cached_tokens != len(self) - 1 or self.first_token_ns is None):
            raise ValueError("handoff requires one sampled token and a fully cached prompt")
        sampling = SamplingParams(
            temperature=self.temperature, max_tokens=self.max_tokens, ignore_eos=self.ignore_eos,
            ttft_slo_ms=self.ttft_slo_ns / 1e6 if self.ttft_slo_ns is not None else None,
            itl_slo_ms=self.itl_slo_ns / 1e6 if self.itl_slo_ns is not None else None)
        return RequestState(self.seq_id, tuple(self.token_ids), self.num_prompt_tokens, self.num_cached_tokens,
                            sampling, self.arrival_ns, self.first_token_ns, self.last_token_ns,
                            self.num_preemptions, self.last_served_step)

    @classmethod
    def from_state(cls, state: RequestState):
        if not (0 < state.num_cached_tokens == state.num_prompt_tokens == len(state.token_ids) - 1):
            raise ValueError("invalid prompt length or KV progress")
        seq = cls(list(state.token_ids), state.sampling, arrival_ns=state.arrival_ns, seq_id=state.seq_id)
        seq.num_prompt_tokens = state.num_prompt_tokens
        seq.num_cached_tokens = state.num_cached_tokens
        seq.first_token_ns, seq.last_token_ns = state.first_token_ns, state.last_token_ns
        seq.num_preemptions, seq.last_served_step = state.num_preemptions, state.last_served_step
        seq.is_prefill = False
        seq.status = SequenceStatus.RUNNING
        return seq

    def slack_ns(self, now_ns):
        if self.first_token_ns is None:
            return self.arrival_ns + self.ttft_slo_ns - now_ns if self.ttft_slo_ns is not None else None
        return self.last_token_ns + self.itl_slo_ns - now_ns if self.itl_slo_ns is not None else None

    def record_token(self, now_ns):
        if self.first_token_ns is None:
            self.first_token_ns = now_ns
        self.last_token_ns = now_ns

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        self.is_prefill = isinstance(last_state, list)
        if self.is_prefill:
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
