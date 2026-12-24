import pickle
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
            self.assertEqual(self.step(scheduler), ([a], "decode", [10]))
            self.assertEqual(self.step(scheduler), ([b], "prefill", [None]))
            self.assertEqual(b.num_cached_tokens, consumed)
            self.assertEqual(b.num_completion_tokens, 0)
        self.assertNotEqual(scheduler.block_manager.blocks[b.block_table[0]].hash, -1)
        self.assertEqual(scheduler.block_manager.blocks[b.block_table[1]].hash, -1)
        self.step(scheduler)
        self.assertEqual(self.step(scheduler), ([b], "prefill", [10]))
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
        self.assertEqual((scheduled, phase), ([reused], "prefill"))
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

    def test_final_chunk_can_stop_on_eos(self):
        scheduler = self.scheduler()
        seq = Sequence([1, 2, 3, 4], SamplingParams(max_tokens=3))
        scheduler.add(seq)
        self.assertEqual(self.step(scheduler), ([seq], "prefill", [None]))
        scheduled, phase = scheduler.schedule()
        self.assertEqual((scheduled, phase), ([seq], "prefill"))
        scheduler.postprocess(scheduled, [99])
        self.assertEqual(seq.completion_token_ids, [99])
        self.assertTrue(scheduler.is_finished())
        self.assertFalse(scheduler.block_manager.used_block_ids)

    def test_preempted_partial_prefill_counts_as_reentry(self):
        scheduler = self.scheduler()
        scheduler.step_stats = {"preemptions": 0, "output_tokens": 0}
        seq = Sequence(list(range(10)), SamplingParams(max_tokens=1))
        scheduler.add(seq)
        self.step(scheduler)
        self.step(scheduler)
        scheduler.waiting.remove(seq)
        scheduler.preempt(seq)
        self.step(scheduler)
        self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(scheduler.step_stats["prefix_initial_allocations"], 1)
        self.assertEqual(scheduler.step_stats["prefix_reentry_hit_blocks"], 1)
        self.assertEqual(scheduler.step_stats["preemptions"], 1)

    def test_mixed_step_uses_remaining_token_budget(self):
        scheduler = self.scheduler(prefill_mode="mixed", max_num_batched_tokens=3)
        a = Sequence([1, 2], SamplingParams(max_tokens=5))
        b = Sequence([3, 4, 5], SamplingParams(max_tokens=1))
        scheduler.add(a)
        self.step(scheduler)
        scheduler.add(b)
        batch, phase = scheduler.schedule()
        self.assertEqual((batch, phase), ([a, b], "mixed"))
        self.assertEqual([s.num_scheduled_tokens for s in batch], [1, 2])
        worker_a, worker_b = pickle.loads(pickle.dumps(batch))
        self.assertFalse(worker_a.is_prefill)
        self.assertEqual(worker_a.last_token, a.last_token)
        self.assertTrue(worker_b.is_prefill)
        self.assertEqual(worker_b.token_ids, b.token_ids)
        scheduler.postprocess(batch, [10, None])
        self.assertEqual(self.step(scheduler), ([a, b], "mixed", [10, 10]))
        self.assertTrue(b.is_finished)

    def test_saturated_mixed_scheduler_rotates_decode_and_admits_prefill(self):
        scheduler = self.scheduler(prefill_mode="mixed", max_num_batched_tokens=2)
        a, b, c = [Sequence([n], SamplingParams(max_tokens=5)) for n in (1, 2, 3)]
        scheduler.add(a)
        scheduler.add(b)
        self.assertEqual(self.step(scheduler), ([a, b], "prefill", [10, 10]))
        scheduler.add(c)
        self.assertEqual(self.step(scheduler), ([a, b], "decode", [10, 10]))
        self.assertEqual(self.step(scheduler), ([a, c], "mixed", [10, 10]))
        self.assertEqual(self.step(scheduler), ([b, a], "decode", [10, 10]))
