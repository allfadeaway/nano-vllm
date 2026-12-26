"""Single-stream ownership transfer around the existing Mixed Scheduler."""

from collections import deque

from nanovllm.engine.kv_transfer import KVTransfer
from nanovllm.engine.sequence import Sequence


class PrefillWorker:
    def __init__(self, blocks):
        self.blocks = blocks
        self.pending = deque()

    def export_request(self):
        src = self.pending[0]
        return src.export_state(), src.block_table

    def release(self):
        self.blocks.deallocate(self.pending.popleft())


class DecodeWorker:
    def __init__(self, blocks, running):
        self.blocks = blocks
        self.running = running

    def prepare(self, state):
        dst = Sequence.from_state(state)
        self.blocks.allocate_import(dst)
        return dst

    def commit(self, dst):
        self.blocks.hash_blocks(dst, imported=True)
        self.running.append(dst)


class PDCoordinator:
    def __init__(self, scheduler, cache, backend=None):
        blocks = scheduler.block_manager
        self.prefill = PrefillWorker(blocks)
        self.decode = DecodeWorker(blocks, scheduler.running)
        self.transfer = KVTransfer(cache, backend)

    def final_blocks(self, seq):
        b = self.prefill.blocks.block_size
        return (seq.num_prompt_tokens + seq.max_tokens - 1 + b - 1) // b

    def peak_blocks(self, seq):
        # During handoff both copies coexist. Thereafter only Decode grows.
        return max(seq.num_blocks * (2 if seq.max_tokens > 1 else 1), self.final_blocks(seq))

    def check_capacity(self, seq):
        if self.peak_blocks(seq) > len(self.prefill.blocks.blocks):
            raise ValueError("request exceeds pd_local KV capacity including handoff and Decode")

    def prefill_limit(self, waiting, limit):
        # Reserve private pages conservatively even for potential prefix hits.
        blocks = self.prefill.blocks
        free = len(blocks.free_block_ids)
        for seq in self.decode.running:
            free -= self.final_blocks(seq) - len(seq.block_table)
        for i, seq in enumerate(waiting):
            if i == limit:
                break
            free -= self.peak_blocks(seq) - len(seq.block_table)
            if free < 0:
                return i
        return limit

    def handoff(self, profiler=None):
        while self.prefill.pending:
            state, src_blocks = self.prefill.export_request()
            dst = self.decode.prepare(state)
            try:
                self.transfer.copy(src_blocks, dst.block_table, state.num_cached_tokens, profiler)
                self.decode.commit(dst)
            except Exception:
                self.decode.blocks.deallocate(dst)
                raise
            # All later reads and page reuse are ordered on this same CUDA stream.
            self.prefill.release()
