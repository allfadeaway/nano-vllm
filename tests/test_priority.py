from types import SimpleNamespace
import unittest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def scheduler(policy="dynamic_priority", slots=4, blocks=16, aging=3):
    return Scheduler(SimpleNamespace(
        max_num_seqs=slots, max_num_batched_tokens=512, scheduling_policy=policy,
        priority_aging_steps=aging, latency_profiles=(), prefill_budgets=(128, 256, 512),
        max_prefill_skips=4, safety_margin_ms=0.5, prefill_chunk_size=512,
        max_prefill_tokens_per_step=512, prefill_graph=True, enforce_eager=False,
        eos=-1, kvcache_block_size=256, num_kvcache_blocks=blocks))


def request(ttft=None, itl=None, length=1, output=1, arrival=0):
    return Sequence([7] * length, SamplingParams(max_tokens=output, ttft_slo_ms=ttft,
                                                itl_slo_ms=itl), arrival_ns=arrival)


def step(s):
    s.step_stats = dict(output_tokens=0, preemptions=0)
    batch, _ = s.schedule()
    assert len(batch) <= s.max_num_seqs
    assert sum(x.num_scheduled_tokens for x in batch) <= s.max_num_batched_tokens
    tokens = [i if x.num_cached_tokens + x.num_scheduled_tokens == len(x) else None
              for i, x in enumerate(batch)]
    s.postprocess(batch, tokens)
    for x, token in zip(batch, tokens):
        if token is not None:
            x.record_token(s.step_index * 1_000_000)
    return batch


class PriorityTest(unittest.TestCase):
    def test_absolute_deadlines_and_stable_ties(self):
        for policy in ("static", "dynamic", "dynamic_priority"):
            s = scheduler(policy)
            a, b, c, d = request(), request(2, arrival=9_000_000), request(10), request(10)
            for seq in (a, b, c, d):
                s.add(seq)
            expected = [c, d, b, a] if s.priority else [a, b, c, d]
            self.assertEqual(step(s), expected)
            self.assertEqual([x.last_token for x in expected], list(range(4)))
            self.assertTrue(s.is_finished())

    def test_pin_partial_prompt_and_age_waiting(self):
        s = scheduler(slots=1)
        partial, waiting = request(10, length=513), request()
        s.add(partial)
        s.add(waiting)
        self.assertEqual(step(s), [partial])
        self.assertEqual(partial.num_completion_tokens, 0)
        s.add(request(1))
        self.assertEqual(step(s), [partial])
        self.assertIsNot(step(s)[0], waiting)
        s.add(request(1))
        self.assertEqual(step(s), [waiting])
        self.assertEqual(s.step_stats["aged_served"], 1)
        step(s)
        self.assertFalse(s.block_manager.used_block_ids)

    def test_decode_uses_last_token_and_ages_without_slo(self):
        s = scheduler()
        a, b, c = request(itl=2, output=8), request(itl=5, output=8), request(output=8)
        for seq in (a, b, c):
            s.add(seq)
        step(s)
        a.last_token_ns += 10_000_000
        s.max_num_seqs = 1
        self.assertEqual(step(s), [b])
        self.assertTrue(s.step_stats["decode_reordered"])
        self.assertEqual(step(s), [b])
        self.assertEqual(step(s), [b])
        self.assertEqual(step(s), [a])
        self.assertEqual(step(s), [c])
        self.assertEqual(s.step_stats["aged_served"], 1)

    def test_kv_pressure_and_reentry(self):
        s = scheduler(blocks=2)
        a, b = request(itl=20, length=256, output=2), request(itl=5, length=256, output=2)
        s.add(a)
        s.add(b)
        step(s)
        self.assertEqual(step(s), [b])
        self.assertEqual(a.num_preemptions, 1)
        self.assertFalse(a.block_table)
        self.assertEqual(a.slack_ns(0), 21_000_000)
        s.add(request(30))
        self.assertEqual(step(s), [a])
        self.assertEqual(a.num_completion_tokens, 2)
        step(s)
        self.assertTrue(s.is_finished())
        self.assertFalse(s.block_manager.used_block_ids)
