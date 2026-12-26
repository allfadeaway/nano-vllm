import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.pd_coordinator import PDCoordinator
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.kv_transfer import LocalKVTransferBackend
from nanovllm.sampling_params import SamplingParams
from nanovllm.step_profiler import StepProfiler
from test_priority import scheduler


def local(blocks=12):
    s = scheduler(blocks=blocks)
    s.pd = PDCoordinator(s, torch.randn(2, 2, blocks, 256, 1, 4))
    return s


def submit(s, n, out=3):
    src = Sequence([7] * n, SamplingParams(max_tokens=out, itl_slo_ms=20))
    s.add(src)
    return src


def advance(s, token=4):
    batch, phase = s.schedule()
    ids = [token if x.num_cached_tokens + x.num_scheduled_tokens == len(x) else None for x in batch]
    s.postprocess(batch, ids)
    for x, t in zip(batch, ids):
        if t is not None:
            x.record_token(s.step_index)
    s.pd.handoff()
    return phase


class CoordinatorTest(unittest.TestCase):
    def test_repeated_spans_accumulate(self):
        p = StepProfiler(cpu=True)
        row = p.begin()
        with patch("nanovllm.step_profiler.perf_counter_ns", side_effect=[0, 1000000, 2000000, 5000000]):
            for _ in range(2):
                with p.span("kv_transfer"):
                    pass
        self.assertEqual(row["kv_transfer_host_ms"], 4)
        for ms in (2, 5):
            event = Mock()
            event.elapsed_time.return_value = ms
            p.pending.append((row, "kv_transfer_gpu_ms", event, Mock()))
        p.end()
        self.assertEqual(p.rows(0)[0]["kv_transfer_gpu_ms"], 7)

    def test_mixed_multiple_and_partial(self):
        s = local()
        a = submit(s, 513)
        self.assertEqual(advance(s), "prefill")
        self.assertFalse(s.running)
        self.assertEqual(a.num_cached_tokens, 512)
        before = set(a.block_table)
        advance(s)
        dst = s.running[0]
        self.assertIsNot(dst, a)
        self.assertFalse(a.block_table)
        self.assertTrue(before.isdisjoint(dst.block_table))
        self.assertEqual((dst.seq_id, dst.first_token_ns, dst.last_token), (a.seq_id, 2, 4))
        b, c = submit(s, 13), submit(s, 21)
        s.estimator.observe("cuda_graph", 128, 1, 1)
        dst.itl_slo_ns = 10**19
        self.assertEqual(advance(s), "mixed")
        self.assertEqual([seq.seq_id for seq in s.running], [a.seq_id, b.seq_id, c.seq_id])
        while not s.is_finished():
            advance(s)
        self.assertEqual(dst.completion_token_ids, [4, 4, 4])
        self.assertFalse(s.block_manager.used_block_ids)

    def test_rollback_and_retry(self):
        s = local()
        a = submit(s, 257)
        s.pd.transfer.backend = Mock()
        s.pd.transfer.backend.transfer.side_effect = [None, RuntimeError("copy failed")]
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            advance(s)
        self.assertFalse(s.is_finished())
        self.assertFalse(s.running)
        self.assertEqual(set(a.block_table), s.block_manager.used_block_ids)
        s.pd.transfer.backend = LocalKVTransferBackend()
        self.assertEqual(advance(s, 9), "decode")
        self.assertEqual(s.running[0].completion_token_ids, [4, 9])
        advance(s)
        self.assertTrue(s.is_finished())

    def test_backpressure_and_no_handoff_on_finish(self):
        s = local(2)
        with self.assertRaisesRegex(ValueError, "capacity"):
            submit(s, 257)
        a, b = submit(s, 256), submit(s, 256)
        advance(s)
        self.assertEqual(list(s.waiting), [b])
        for _ in range(10):
            if s.is_finished():
                break
            advance(s)
        self.assertTrue(s.is_finished())
        self.assertFalse(s.block_manager.used_block_ids)
        s = local(3)
        s.pd.transfer.backend = Mock()
        submit(s, 1, 1)
        submit(s, 1, 4)
        advance(s, s.eos)
        self.assertTrue(s.is_finished())
        s.pd.transfer.backend.transfer.assert_not_called()
