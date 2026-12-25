from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class DynamicTest(unittest.TestCase):
    def setUp(self):
        cfg = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=1024, scheduling_policy="dynamic",
                              latency_profiles=(), prefill_budgets=(128, 256, 512), max_prefill_skips=4,
                              safety_margin_ms=0.5, prefill_chunk_size=512, max_prefill_tokens_per_step=512,
                              prefill_graph=True, enforce_eager=False, eos=-1, kvcache_block_size=256,
                              num_kvcache_blocks=20)
        self.s = Scheduler(cfg)
        for budget, ms in [(0, 3), (128, 5), (256, 7), (512, 9)]:
            self.s.estimator.observe("cuda_graph", budget, 1, ms)
        self.a = Sequence([1], SamplingParams(max_tokens=40, itl_slo_ms=12), arrival_ns=0)
        self.b = Sequence([2] * 2048, SamplingParams(max_tokens=1, ttft_slo_ms=80), arrival_ns=0)
        self.s.add(self.a)
        seqs, _ = self.s.schedule()
        self.s.postprocess(seqs, [10])
        self.a.record_token(0)
        self.s.add(self.b)

    def test_slack_and_queue_pressure(self):
        self.assertEqual(self.s.select_budget(0, 1), (256, "balanced"))
        self.assertEqual(self.s.select_budget(6_000_000, 1)[0], 128)
        self.assertEqual(self.s.select_budget(7_000_000, 1)[0], 0)
        self.b.ttft_slo_ns = 40_000_000
        self.assertEqual(self.s.select_budget(0, 1), (512, "deadline"))
        self.assertEqual(self.s.select_budget(6_000_000, 1)[0], 128)
        self.b.ttft_slo_ns = None
        self.s.add(Sequence([3]))
        self.assertEqual(self.s.select_budget(0, 1), (512, "backlog"))

    def test_fairness_and_no_early_sampling(self):
        for _ in range(4):
            seqs, phase = self.s.schedule()
            self.assertEqual((seqs, phase), ([self.a], "decode"))
            self.s.postprocess(seqs, [20])
        seqs, phase = self.s.schedule()
        self.assertEqual((seqs, phase), ([self.a, self.b], "mixed"))
        self.s.postprocess(seqs, [22, None])
        self.assertEqual((self.b.num_cached_tokens, self.b.num_completion_tokens), (128, 0))
        self.assertEqual(self.s.prefill_skips, 0)

    @patch("nanovllm.engine.scheduler.perf_counter_ns", return_value=0)
    def test_global_token_limit_and_feedback(self, clock):
        self.s.max_num_batched_tokens = 103
        batch, phase = self.s.schedule()
        self.assertEqual(phase, "mixed")
        self.assertEqual([x.num_scheduled_tokens for x in batch], [1, 102])
        self.s.observe_step(6_000_000, "cuda_graph", 128)
        self.assertEqual(self.s.estimator.predict("cuda_graph", 128, 1), 5.1)

    def test_saturated_single_slot_still_progresses(self):
        self.s.max_num_seqs = 1
        self.s.prefill_skips = 4
        batch, phase = self.s.schedule()
        self.assertEqual((batch, phase), ([self.b], "prefill"))
        self.s.postprocess(batch, [None])
        self.assertEqual(self.s.schedule(), ([self.a], "decode"))

    def test_kv_pressure_preserves_decode(self):
        self.b.token_ids = [2] * (256 * 20)
        self.b.num_tokens = len(self.b.token_ids)
        self.s.prefill_skips = 4
        self.assertEqual(self.s.schedule(), ([self.a], "decode"))
        self.assertFalse(self.b.block_table)

    def test_no_decode_uses_maximum(self):
        self.s.running.clear()
        self.assertEqual(self.s.select_budget(1, 0), (512, "no_decode"))
        self.assertEqual(self.s.schedule(), ([self.b], "prefill"))
        self.assertEqual(self.b.num_scheduled_tokens, 512)
