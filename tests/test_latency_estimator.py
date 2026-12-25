import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nanovllm.engine.latency_estimator import LatencyEstimator


class EstimatorTest(unittest.TestCase):
    def test_calibration_and_reset(self):
        steps = [dict(execution="cuda_graph", decode_input_tokens=3, prefill_input_tokens=33,
                      graph_budget=128, step_host_ms=t) for t in range(1, 12)]
        steps.append(dict(execution="cuda_graph", decode_input_tokens=0, prefill_input_tokens=128,
                          step_host_ms=0.01))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.json"
            path.write_text(json.dumps(dict(metadata=dict(max_prefill_tokens_per_step=512),
                                            trials=[dict(steps=steps)])))
            estimator = LatencyEstimator([path])
        self.assertEqual(estimator.predict("cuda_graph", 128, 4), 10)
        self.assertIsNone(estimator.predict("eager", 128, 4))
        self.assertIsNone(estimator.predict("cuda_graph", 512, 4))
        estimator.observe("cuda_graph", 128, 4, 5)
        self.assertEqual(estimator.predict("cuda_graph", 128, 3), 9.5)
        estimator.reset()
        self.assertEqual(estimator.predict("cuda_graph", 128, 1), 10)

    def test_cold_start(self):
        estimator = LatencyEstimator()
        self.assertIsNone(estimator.predict("cuda_graph", 0, 1))
        estimator.observe("cuda_graph", 0, 1, 3)
        self.assertEqual(estimator.predict("cuda_graph", 0, 1), 3)
