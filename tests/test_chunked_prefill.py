from types import SimpleNamespace
import unittest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class ChunkedPrefillTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Sequence, "block_size", Sequence.block_size)
        Sequence.block_size = 4

    def scheduler(self, **overrides):
        config = dict(max_num_seqs=4, max_num_batched_tokens=16, prefill_mode="interleaved",
                      prefill_chunk_size=3, max_prefill_tokens_per_step=3, eos=99,
                      kvcache_block_size=4, num_kvcache_blocks=32)
        config.update(overrides)
        return Scheduler(SimpleNamespace(**config))

    def step(self, scheduler):
        seqs, phase = scheduler.schedule()
        tokens = [10 if s.num_cached_tokens + s.num_scheduled_tokens == s.num_tokens else None for s in seqs]
        scheduler.postprocess(seqs, tokens)
        return seqs, phase, tokens

    def test_interleave_and_commit_across_unaligned_blocks(self):
        scheduler = self.scheduler()
        a = Sequence([1, 2], SamplingParams(max_tokens=10))
        b = Sequence(list(range(8)), SamplingParams(max_tokens=1))
        scheduler.add(a)
        self.step(scheduler)
        scheduler.add(b)
        for consumed in (3, 6):
            self.assertEqual(self.step(scheduler), ([a], False, [10]))
            self.assertEqual(self.step(scheduler), ([b], True, [None]))
            self.assertEqual(b.num_cached_tokens, consumed)
            self.assertEqual(b.num_completion_tokens, 0)
        self.assertNotEqual(scheduler.block_manager.blocks[b.block_table[0]].hash, -1)
        self.assertEqual(scheduler.block_manager.blocks[b.block_table[1]].hash, -1)
        self.step(scheduler)
        self.assertEqual(self.step(scheduler), ([b], True, [10]))
        self.assertTrue(b.is_finished)
        self.assertFalse(b.block_table)

    def test_prefix_hit_and_prefill_budget(self):
        scheduler = self.scheduler(max_prefill_tokens_per_step=2)
        prompt = list(range(9))
        params = SamplingParams(max_tokens=1)
        scheduler.add(Sequence(prompt, params))
        while not scheduler.is_finished():
            self.step(scheduler)
        reused = Sequence(prompt, params)
        scheduler.add(reused)
        scheduled, phase = scheduler.schedule()
        self.assertEqual((scheduled, phase), ([reused], True))
        self.assertEqual((reused.num_cached_tokens, reused.num_scheduled_tokens), (8, 1))
        scheduler.postprocess(scheduled, [10])
        self.assertTrue(reused.is_finished)

    def test_preempt_replays_history_without_duplicate_output(self):
        scheduler = self.scheduler()
        seq = Sequence([1, 2, 3, 4, 5], SamplingParams(max_tokens=3))
        scheduler.add(seq)
        self.step(scheduler)
        self.step(scheduler)
        self.assertEqual(seq.completion_token_ids, [10])
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
        self.assertEqual(seq.completion_token_ids, [10])
        while not scheduler.is_finished():
            self.step(scheduler)
        self.assertEqual(seq.completion_token_ids, [10, 10, 10])
