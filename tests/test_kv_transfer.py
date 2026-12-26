import unittest

import torch

from nanovllm.engine.kv_transfer import KVTransfer


class TransferTest(unittest.TestCase):
    def check_pages(self, device):
        torch.manual_seed(42)
        cache = torch.randn(2, 3, 32, 256, 2, 16, device=device, dtype=torch.bfloat16)
        transfer = KVTransfer(cache)
        src = [7, 2, 13, 8, 14, 10, 1, 3, 5, 4, 0, 11, 9]
        dst = list(reversed(range(16, 29)))
        for n in (1, 127, 128, 255, 256, 257, 511, 512, 513, 1024, 2048, 3073):
            with self.subTest(n=n):
                pages = (n + 255) // 256
                before = cache.clone()
                total = transfer.copy(src[:pages], dst[:pages], n)
                self.assertEqual(total, 2 * 3 * n * 2 * 16 * 2)
                expected = before.clone()
                for i in range(pages):
                    valid = min(256, n - 256*i)
                    expected[:, :, dst[i], :valid] = before[:, :, src[i], :valid]
                self.assertTrue(torch.equal(cache, expected))
                cache[:, :, dst[0]].zero_()
                self.assertTrue(torch.equal(cache[:, :, src], before[:, :, src]))

    def test_cpu(self):
        self.check_pages("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        self.check_pages("cuda")

    def test_reject_alias(self):
        transfer = KVTransfer(torch.empty(2, 2, 3, 256, 1, 4))
        with self.assertRaises(ValueError):
            transfer.copy([0, 1], [1, 2], 300)
