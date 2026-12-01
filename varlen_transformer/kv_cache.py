"""Paged raw KV Cache (`PAGE_SIZE = 16`, `HEAD_DIM = 64`) for causal prefill and decoding."""

from typing import List, Optional

import torch

from varlen_transformer.ops import (
    HAS_CUDA_EXT,
    paged_kv_append,
    prefill_to_paged_kv,
)


class VarlenKVCache:
    """
    Paged raw KV Cache for SM75 Flash Decoding (`PAGE_SIZE = 16`, `head_dim = 64`).

    Shapes:
        k_cache:       (num_pages, 16, H_kv, 64) [FP16] (raw unrotated keys)
        v_cache:       (num_pages, 16, H_kv, 64) [FP16]
        block_table:   (B, max_pages_per_seq)  [Int32]
        cache_seqlens: (B,)                    [Int32]
        offsets:       Optional (B,)           [Int32] base RoPE offset per sequence
    """

    PAGE_SIZE: int = 16
    HEAD_DIM: int = 64

    def __init__(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        seqlens_cpu: Optional[List[int]] = None,
        max_seqlen_k: Optional[int] = None,
        offsets: Optional[torch.Tensor] = None,
    ) -> None:
        self.k_cache = k_cache.contiguous()
        self.v_cache = v_cache.contiguous()
        self.block_table = block_table.to(dtype=torch.int32).contiguous()
        self.cache_seqlens = cache_seqlens.to(dtype=torch.int32).contiguous()
        self.offsets = offsets.to(dtype=torch.int32).contiguous() if offsets is not None else None
        if seqlens_cpu is None:
            self._seqlens_cpu = [int(v) for v in self.cache_seqlens.tolist()]
        else:
            self._seqlens_cpu = [int(v) for v in seqlens_cpu]
        if max_seqlen_k is None:
            self.max_seqlen_k = max(self._seqlens_cpu) if self._seqlens_cpu else 0
        else:
            self.max_seqlen_k = int(max_seqlen_k)

    @property
    def batch_size(self) -> int:
        return int(self.cache_seqlens.shape[0])

    @property
    def num_heads_kv(self) -> int:
        return int(self.k_cache.shape[2])

    @property
    def num_pages(self) -> int:
        return int(self.k_cache.shape[0])

    @property
    def max_pages_per_seq(self) -> int:
        return int(self.block_table.shape[1])

    @property
    def seqlens_cpu(self) -> List[int]:
        return list(self._seqlens_cpu)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        max_seqlen: int,
        num_heads_kv: int,
        head_dim: int = 64,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
        offsets: Optional[torch.Tensor] = None,
        seqlens_cpu: Optional[List[int]] = None,
    ) -> "VarlenKVCache":
        """Pre-allocate Paged KV pool and linear block_table for `batch_size` sequences."""
        if head_dim != cls.HEAD_DIM:
            raise ValueError(f"Paged VarlenKVCache requires head_dim == {cls.HEAD_DIM}, got {head_dim}")
        cols = max(1, (max_seqlen + cls.PAGE_SIZE - 1) // cls.PAGE_SIZE)
        total_pages = max(1, batch_size * cols)
        k_cache = torch.empty(
            (total_pages, cls.PAGE_SIZE, num_heads_kv, head_dim),
            device=device,
            dtype=dtype,
        )
        v_cache = torch.empty(
            (total_pages, cls.PAGE_SIZE, num_heads_kv, head_dim),
            device=device,
            dtype=dtype,
        )
        if batch_size > 0:
            block_table = torch.arange(
                batch_size * cols,
                device=device,
                dtype=torch.int32,
            ).view(batch_size, cols)
        else:
            block_table = torch.empty((0, cols), device=device, dtype=torch.int32)

        if seqlens_cpu is None:
            init_seqlens = [0] * batch_size
            cache_seqlens = torch.zeros((batch_size,), device=device, dtype=torch.int32)
        else:
            init_seqlens = [int(v) for v in seqlens_cpu]
            cache_seqlens = torch.tensor(init_seqlens, device=device, dtype=torch.int32)

        return cls(
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            seqlens_cpu=init_seqlens,
            max_seqlen_k=max(init_seqlens) if init_seqlens else 0,
            offsets=offsets,
        )

    @classmethod
    def for_prefill(
        cls,
        cu_seqlens_k: torch.Tensor,
        num_heads_kv: int,
        head_dim: int = 64,
        max_seqlen_k: Optional[int] = None,
        max_seqlen_capacity: Optional[int] = None,
        extra_pages_per_seq: int = 4,
        offsets: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
    ) -> "VarlenKVCache":
        """Allocate a Paged VarlenKVCache sized for prefill + decode headroom."""
        cu_k = cu_seqlens_k.to(dtype=torch.int32).contiguous()
        batch_size = max(0, int(cu_k.shape[0]) - 1)
        seqlens_cpu = [int(v) for v in (cu_k[1:] - cu_k[:-1]).tolist()] if batch_size > 0 else []
        eff_max_k = max(seqlens_cpu) if seqlens_cpu else 0
        if max_seqlen_k is not None:
            eff_max_k = max(eff_max_k, int(max_seqlen_k))

        target_cap = eff_max_k + extra_pages_per_seq * cls.PAGE_SIZE
        if max_seqlen_capacity is not None:
            target_cap = max(target_cap, int(max_seqlen_capacity))

        target_device = device if device is not None else cu_k.device
        cache = cls.allocate(
            batch_size=batch_size,
            max_seqlen=target_cap,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            device=target_device,
            dtype=dtype,
            offsets=offsets,
            seqlens_cpu=seqlens_cpu,
        )
        cache.max_seqlen_k = max(seqlens_cpu) if seqlens_cpu else 0
        return cache

    @classmethod
    def from_packed(
        cls,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_k: Optional[int] = None,
        offsets: Optional[torch.Tensor] = None,
        max_seqlen_capacity: Optional[int] = None,
        extra_pages_per_seq: int = 4,
    ) -> "VarlenKVCache":
        """Create Paged VarlenKVCache from packed raw THD `(Total_Lk, H_kv, 64)` tensors."""
        if k.dim() != 3 or v.dim() != 3 or k.shape != v.shape:
            raise ValueError(
                f"Expected matching 3D (Total_Lk, H_kv, 64) k/v, got {tuple(k.shape)} vs {tuple(v.shape)}"
            )
        cu_k = cu_seqlens_k.to(dtype=torch.int32).contiguous()
        cache = cls.for_prefill(
            cu_seqlens_k=cu_k,
            num_heads_kv=int(k.shape[1]),
            head_dim=int(k.shape[2]),
            max_seqlen_k=max_seqlen_k,
            max_seqlen_capacity=max_seqlen_capacity,
            extra_pages_per_seq=extra_pages_per_seq,
            offsets=offsets,
            device=k.device,
            dtype=k.dtype,
        )
        batch_size = cache.batch_size
        if batch_size == 0 or cache.max_seqlen_k == 0 or k.shape[0] == 0:
            if batch_size > 0:
                cache.cache_seqlens.zero_()
            return cache

        k_src = k.detach()
        v_src = v.detach()
        if k_src.is_cuda and HAS_CUDA_EXT:
            prefill_to_paged_kv(
                k_src,
                v_src,
                cu_k,
                cache.k_cache,
                cache.v_cache,
                cache.block_table,
                cache.cache_seqlens,
                cache.max_seqlen_k,
            )
        else:
            cu_list = cu_k.tolist()
            for b in range(batch_size):
                k_start, k_end = cu_list[b], cu_list[b + 1]
                lk = k_end - k_start
                if lk <= 0:
                    continue
                n_pages = (lk + cls.PAGE_SIZE - 1) // cls.PAGE_SIZE
                for p in range(n_pages):
                    t0 = p * cls.PAGE_SIZE
                    t1 = min(lk, t0 + cls.PAGE_SIZE)
                    phys = int(cache.block_table[b, p].item())
                    cache.k_cache[phys, : (t1 - t0)].copy_(k_src[k_start + t0 : k_start + t1])
                    cache.v_cache[phys, : (t1 - t0)].copy_(v_src[k_start + t0 : k_start + t1])
        return cache

    def ensure_capacity_for_append(self) -> None:
        """Grow Paged pool and block_table only when decode exceeds allocated page columns."""
        batch_size = self.batch_size
        if batch_size == 0 or self.max_seqlen_k < self.block_table.shape[1] * self.PAGE_SIZE:
            return

        add_cols = max(4, self.block_table.shape[1])
        old_num_pages = self.k_cache.shape[0]
        extra_pages = batch_size * add_cols
        new_k = torch.empty(
            (extra_pages, self.PAGE_SIZE, self.num_heads_kv, self.HEAD_DIM),
            device=self.k_cache.device,
            dtype=self.k_cache.dtype,
        )
        new_v = torch.empty_like(new_k)
        self.k_cache = torch.cat([self.k_cache, new_k], dim=0)
        self.v_cache = torch.cat([self.v_cache, new_v], dim=0)

        new_cols = torch.arange(
            old_num_pages,
            old_num_pages + extra_pages,
            device=self.block_table.device,
            dtype=torch.int32,
        ).view(batch_size, add_cols)
        self.block_table = torch.cat([self.block_table, new_cols], dim=1)

    def advance_seqlens_cpu(self, delta: int = 1) -> None:
        """Advance CPU shadow seqlens after an in-place GPU cache_seqlens increment."""
        if self._seqlens_cpu:
            self._seqlens_cpu = [v + delta for v in self._seqlens_cpu]
            self.max_seqlen_k += delta

    def append(self, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        """
        Append one new decode token per sequence in O(B) into Paged KV pool.

        Args:
            new_k: (B, H_kv, 64) raw unrotated key for the current token
            new_v: (B, H_kv, 64) value for the current token
        """
        batch_size = self.batch_size
        if new_k.dim() != 3 or new_v.dim() != 3 or new_k.shape[0] != batch_size or new_v.shape[0] != batch_size:
            raise ValueError(
                f"Expected new_k/new_v shape ({batch_size}, H_kv, 64), "
                f"got {tuple(new_k.shape)} and {tuple(new_v.shape)}"
            )
        if batch_size == 0:
            return

        self.ensure_capacity_for_append()
        if new_k.is_cuda and HAS_CUDA_EXT:
            paged_kv_append(
                new_k,
                new_v,
                self.k_cache,
                self.v_cache,
                self.block_table,
                self.cache_seqlens,
            )
        else:
            for b in range(batch_size):
                pos = self._seqlens_cpu[b]
                phys = int(self.block_table[b, pos // self.PAGE_SIZE].item())
                slot = pos % self.PAGE_SIZE
                self.k_cache[phys, slot].copy_(new_k[b])
                self.v_cache[phys, slot].copy_(new_v[b])
            self.cache_seqlens.add_(1)
        self.advance_seqlens_cpu(1)


try:
    from torch.utils._pytree import register_pytree_node

    def _varlen_kv_cache_flatten(cache: "VarlenKVCache"):
        flat_tensors = [cache.k_cache, cache.v_cache, cache.block_table, cache.cache_seqlens]
        if cache.offsets is not None:
            flat_tensors.append(cache.offsets)
        context = (cache.seqlens_cpu, cache.max_seqlen_k, cache.offsets is not None)
        return flat_tensors, context

    def _varlen_kv_cache_unflatten(flat_tensors, context):
        seqlens_cpu, max_seqlen_k, has_offsets = context
        k_cache, v_cache, block_table, cache_seqlens = flat_tensors[:4]
        offsets = flat_tensors[4] if has_offsets else None
        return VarlenKVCache(
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            seqlens_cpu=seqlens_cpu,
            max_seqlen_k=max_seqlen_k,
            offsets=offsets,
        )

    register_pytree_node(VarlenKVCache, _varlen_kv_cache_flatten, _varlen_kv_cache_unflatten)
except Exception:
    pass


__all__ = ["VarlenKVCache"]
