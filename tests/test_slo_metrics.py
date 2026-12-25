import unittest

from nanovllm.engine.sequence import Sequence
from nanovllm.profiling import RequestTiming, summarize_requests
from nanovllm.sampling_params import SamplingParams


class SLOMetricsTest(unittest.TestCase):
    def test_deadline_survives_reentry(self):
        seq = Sequence([1], SamplingParams(ttft_slo_ms=2, itl_slo_ms=1), arrival_ns=0)
        self.assertEqual(seq.slack_ns(500_000), 1_500_000)
        seq.record_token(2_000_000)
        seq.record_token(3_000_000)
        seq.is_prefill = True
        self.assertEqual(seq.first_token_ns, 2_000_000)
        self.assertEqual(seq.slack_ns(4_000_001), -1)

    def test_itl_is_not_tpot(self):
        first = RequestTiming(1, 0, 1_000_000, 128, 3, 2_000_000, 10_000_000,
                              [2_000_000, 3_000_000, 20_000_000], 20_000_000)
        single = RequestTiming(2, 0, 0, 128, 1, 1_000_000, 1_000_000, [1_000_000], 1_000_000)
        rows = [first.row(0), single.row(0)]
        self.assertEqual(rows[0]["tpot_ms"], 9)
        self.assertIsNone(rows[1]["request_itl_slo_met"])
        result = summarize_requests(rows, 20_000_000)
        self.assertEqual(result["ttft_slo_rate"], 1)
        self.assertEqual(result["itl_slo_rate"], 0.5)
        self.assertEqual(result["request_itl_slo_rate"], 0)
        self.assertEqual(result["request_slo_rate"], 0.5)
        self.assertEqual(result["goodput_rps"], 50)

    def test_missing_and_invalid_constraints(self):
        row = RequestTiming(1, 0, 0, 2, 1, token_times_ns=[5], finish_ns=5).row(0)
        result = summarize_requests([row], 5)
        self.assertIsNone(result["request_slo_rate"])
        self.assertIsNone(result["goodput_rps"])
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SamplingParams(itl_slo_ms=value)
