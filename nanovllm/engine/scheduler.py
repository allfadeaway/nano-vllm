from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.prefill_mode = config.prefill_mode
        self.prefill_chunk_size = config.prefill_chunk_size
        self.max_prefill_tokens_per_step = config.max_prefill_tokens_per_step
        self.decode_turn = False
        self.prefill_turn = False
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.step_stats = None

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], str]:
        seq_limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        if self.prefill_mode == "mixed":
            return self.schedule_mixed(seq_limit)
        if self.prefill_mode == "interleaved" and self.decode_turn and self.running:
            decode = self.schedule_decode(seq_limit)
            if decode:
                self.decode_turn = False
                return decode, "decode"
        prefill = self.schedule_prefill(self.max_num_batched_tokens, self.max_num_seqs)
        if prefill:
            self.decode_turn = True
            return prefill, "prefill"
        decode = self.schedule_decode(seq_limit)
        if decode:
            self.decode_turn = False
            return decode, "decode"
        # A failed Decode admission may have released blocks by preempting a request.
        prefill = self.schedule_prefill(self.max_num_batched_tokens, self.max_num_seqs)
        if prefill:
            self.decode_turn = True
            return prefill, "prefill"
        raise RuntimeError("no request can make progress with the available KV cache blocks")

    def schedule_mixed(self, seq_limit):
        reserve = int(self.prefill_turn and bool(self.waiting))
        decode = self.schedule_decode(seq_limit - reserve)
        prefill = self.schedule_prefill(self.max_num_batched_tokens - len(decode), self.max_num_seqs - len(decode))
        if not prefill and not decode and reserve:
            decode = self.schedule_decode(seq_limit)
            if not decode:
                prefill = self.schedule_prefill(self.max_num_batched_tokens, self.max_num_seqs)
        self.prefill_turn = bool(self.waiting and not prefill and len(decode) == seq_limit)
        if decode and prefill:
            return decode + prefill, "mixed"
        if decode:
            return decode, "decode"
        if prefill:
            return prefill, "prefill"
        raise RuntimeError("no request can make progress with the available KV cache blocks")

    def schedule_prefill(self, token_budget, seq_budget):
        scheduled_seqs = []
        legacy = self.prefill_mode == "legacy"
        reserved_blocks = 0
        if not legacy:
            token_budget = min(token_budget, self.max_prefill_tokens_per_step)
            reserved_blocks = sum(len(seq.block_table) < seq.num_blocks or len(seq) % self.block_size == 0
                                  for seq in self.running)
        for seq in self.waiting:
            if not token_budget or len(scheduled_seqs) == seq_budget:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq, reserved_blocks)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if legacy and token_budget < num_tokens and scheduled_seqs:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                if self.step_stats is not None:
                    self.record_prefix_reuse(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, token_budget)
            if not legacy:
                seq.num_scheduled_tokens = min(seq.num_scheduled_tokens, self.prefill_chunk_size)
            token_budget -= seq.num_scheduled_tokens
            scheduled_seqs.append(seq)
            if seq.num_scheduled_tokens < num_tokens:
                break
        return scheduled_seqs

    def schedule_decode(self, seq_budget):
        scheduled_seqs = []
        while self.running and len(scheduled_seqs) < seq_budget:
            seq = self.running.popleft()
            if seq.num_blocks > len(self.block_manager.blocks):
                raise RuntimeError("a Decode request exceeds the KV cache capacity")
            while not self.block_manager.can_append(seq):
                partial = next((p for p in self.waiting if p.block_table), None)
                if partial is not None and self.prefill_mode != "legacy":
                    self.waiting.remove(partial)
                    self.preempt(partial)
                elif self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        if self.prefill_mode == "legacy":
            self.running.extendleft(reversed(scheduled_seqs))
        else:
            self.running.extend(scheduled_seqs)
        return scheduled_seqs

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.num_preemptions += 1
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
        if self.step_stats is not None:
            self.step_stats["preemptions"] += 1

    def record_prefix_reuse(self, seq, hits):
        eligible = seq.num_blocks - 1
        active = self.block_manager.shared_prefix_blocks(seq, hits)
        scope = "reentry" if seq.num_preemptions else "initial"
        counters = {"allocations": 1, "eligible_requests": int(eligible > 0),
                    "hit_requests": int(hits > 0), "eligible_blocks": eligible,
                    "hit_blocks": hits, "active_hit_blocks": active,
                    "reactivated_hit_blocks": hits - active}
        for name, value in counters.items():
            key = f"prefix_{scope}_{name}"
            self.step_stats[key] = self.step_stats.get(key, 0) + value

    def postprocess(self, seqs: list[Sequence], token_ids: list[int | None]):
        for seq, token_id in zip(seqs, token_ids, strict=True):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.num_cached_tokens < seq.num_tokens:
                assert token_id is None
                continue
            assert token_id is not None
            if seq.is_prefill:
                assert self.waiting[0] is seq
                self.waiting.popleft()
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)
            seq.append_token(token_id)
            if self.step_stats is not None:
                self.step_stats["output_tokens"] += 1
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
