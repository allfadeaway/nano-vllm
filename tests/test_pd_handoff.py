import unittest
from dataclasses import replace

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def sampled(manager, n):
    seq = Sequence(list(range(n)), SamplingParams(0.7, 12, True, 40, 6.5), arrival_ns=10)
    manager.allocate(seq, 0)
    seq.num_scheduled_tokens = n
    manager.hash_blocks(seq)
    seq.num_cached_tokens, seq.num_scheduled_tokens = n, 0
    seq.append_token(42)
    seq.record_token(200)
    seq.last_served_step = 9
    return seq


class StateTest(unittest.TestCase):
    def test_restore_and_first_decode(self):
        for n in (1, 255, 256, 257, 511, 512, 513):
            with self.subTest(n=n):
                blocks = BlockManager(10, 256)
                src = sampled(blocks, n)
                state = src.export_state()
                dst = Sequence.from_state(state)
                self.assertEqual(dst.export_state(), state)
                self.assertEqual(dst.slack_ns(300), 6_499_900)
                self.assertIsNot(src.token_ids, dst.token_ids)
                self.assertFalse(dst.block_table)
                self.assertFalse(dst.is_prefill)
                blocks.allocate_import(dst)
                self.assertEqual(len(dst.block_table), (n + 255) // 256)
                self.assertTrue(set(dst.block_table).isdisjoint(src.block_table))
                blocks.hash_blocks(dst, imported=True)
                for a, b in zip(src.block_table, dst.block_table):
                    self.assertEqual(blocks.blocks[a].hash, blocks.blocks[b].hash)
                blocks.deallocate(src)
                blocks.may_append(dst)
                self.assertEqual(len(dst.block_table), dst.num_blocks)
                self.assertEqual(dst.last_token, 42)
                blocks.deallocate(dst)
                self.assertFalse(blocks.used_block_ids)

    def test_invalid_state_and_capacity(self):
        with self.assertRaises(ValueError):
            Sequence([1]).export_state()
        blocks = BlockManager(3, 256)
        src = sampled(blocks, 257)
        state = src.export_state()
        with self.assertRaises(ValueError):
            Sequence.from_state(replace(state, num_cached_tokens=258))
        dst = Sequence.from_state(state)
        with self.assertRaises(MemoryError):
            blocks.allocate_import(dst)
        self.assertFalse(dst.block_table)
        self.assertEqual(set(src.block_table), blocks.used_block_ids)
