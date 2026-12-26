"""Ordered KV pages. Only the valid token slice crosses the backend boundary."""

from contextlib import nullcontext
from typing import Protocol

import torch


class KVTransferBackend(Protocol):
    def transfer(self, src: torch.Tensor, dst: torch.Tensor) -> None: ...


class LocalKVTransferBackend:
    def transfer(self, src, dst):
        dst.copy_(src)


class KVTransfer:
    """Use two reusable staging pages, independent of prompt or batch length."""

    def __init__(self, cache, backend=None):
        self.cache = cache  # [K/V, layers, physical blocks, tokens, heads, dim]
        self.backend = backend if backend is not None else LocalKVTransferBackend()
        self.send = torch.empty_like(cache[:, :, 0], memory_format=torch.contiguous_format)
        self.recv = torch.empty_like(self.send)
        self.block_size = cache.size(3)
        self.token_bytes = self.send.numel() * self.send.element_size() // self.block_size

    def export_kv(self, block_id, count):
        page = self.send[:, :, :count]
        page.copy_(self.cache[:, :, block_id, :count])
        return page

    def import_kv(self, block_id, page):
        self.cache[:, :, block_id, :page.size(2)].copy_(page)

    @torch.inference_mode()
    def copy(self, src_blocks, dst_blocks, tokens, profiler=None):
        count = (tokens + self.block_size - 1) // self.block_size
        if (tokens <= 0 or len(src_blocks) != count or len(dst_blocks) != count
                or len(set(dst_blocks)) != count or not set(dst_blocks).isdisjoint(src_blocks)):
            raise ValueError("invalid or overlapping KV block tables")

        def span(name):
            return profiler.span(name, gpu=True) if profiler else nullcontext()

        for i, (src, dst) in enumerate(zip(src_blocks, dst_blocks)):
            n = min(tokens - i * self.block_size, self.block_size)
            with span("kv_export"):
                page = self.export_kv(src, n)
            with span("kv_transfer"):
                received = self.recv[:, :, :n]
                self.backend.transfer(page, received)
            with span("kv_import"):
                self.import_kv(dst, received)
        return tokens * self.token_bytes
