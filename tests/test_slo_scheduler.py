from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.profiling import RequestMetrics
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

    @patch("nanovllm.engine.scheduler.perf_counter_ns", return_value=0)
    def test_reserved_slot_uses_graph_shape_at_32_rows(self, clock):
        cfg = self.s.config
        cfg.max_num_seqs = 32
        cfg.num_kvcache_blocks = 64
        scheduler = Scheduler(cfg)
        scheduler.estimator = self.s.estimator
        for i in range(32):
            scheduler.add(Sequence([i], SamplingParams(max_tokens=5)))
        seqs, _ = scheduler.schedule()
        scheduler.postprocess(seqs, [1] * 32)
        scheduler.add(self.b)
        seqs, phase = scheduler.schedule()
        self.assertEqual(phase, "decode")
        scheduler.postprocess(seqs, [1] * 32)
        batch, phase = scheduler.schedule()
        self.assertEqual((len(batch), phase), (32, "mixed"))
        self.assertEqual(self.b.num_scheduled_tokens, 256)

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

    def test_preempted_decode_keeps_itl_when_recomputing(self):
        self.s.running.remove(self.a)
        self.s.preempt(self.a)
        self.assertIs(self.s.waiting[0], self.a)
        self.assertEqual(self.a.slack_ns(13_000_000), -1_000_000)
        self.assertEqual(self.a.num_completion_tokens, 1)
        self.assertEqual(self.a.first_token_ns, 0)

    def test_time_boundary_and_partial_prefill_without_profiler(self):
        engine = LLMEngine.__new__(LLMEngine)
        engine.scheduler = Scheduler(self.s.config)
        engine.request_metrics = RequestMetrics()
        engine.step_profiler = None
        tokens = iter([[None], [0], [17]])
        engine.model_runner = SimpleNamespace(call=lambda *args: next(tokens), last_execution="cuda_graph",
                                              last_graph_budget=None)
        params = SamplingParams(max_tokens=2, ttft_slo_ms=10, itl_slo_ms=5)
        with patch("nanovllm.engine.llm_engine.perf_counter_ns", side_effect=[100, 200, 300, 400]):
            engine.add_request([7] * 513, params, arrival_ns=0)
            seq = engine.scheduler.waiting[0]
            engine.step()
            self.assertIsNone(seq.first_token_ns)
            engine.step()
            self.assertEqual((seq.first_token_ns, seq.last_token_ns), (300, 300))
            engine.step()
        self.assertEqual(seq.completion_token_ids, [0, 17])
        self.assertEqual(seq.last_token_ns, 400)
        self.assertEqual(engine.request_metrics.requests[seq.seq_id].token_times_ns, [300, 400])
        self.assertEqual(engine.request_metrics.rows(0)[0]["ttft_ms"], 0.0003)

    def test_long_decode_and_multiple_short_deadlines_make_progress(self):
        self.a.itl_slo_ns = 1
        c = Sequence([3], SamplingParams(max_tokens=2))
        self.s.add(c)
        for _ in range(100):
            if self.s.is_finished():
                break
            batch, phase = self.s.schedule()
            self.assertLessEqual(sum(x.num_scheduled_tokens for x in batch), self.s.max_num_batched_tokens)
            self.assertLessEqual(len(batch), self.s.max_num_seqs)
            tokens = [0 if x.num_cached_tokens + x.num_scheduled_tokens == len(x) else None for x in batch]
            self.s.postprocess(batch, tokens)
        self.assertTrue(self.s.is_finished())
        self.assertEqual([s.num_completion_tokens for s in [self.a, self.b, c]], [40, 1, 2])
        self.assertFalse(self.s.block_manager.used_block_ids)
