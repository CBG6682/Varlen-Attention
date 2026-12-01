"""Dedicated single-responsibility 1D Varlen Attention modules (bias-free, SM75 / CuTe)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from varlen_transformer.kv_cache import VarlenKVCache
from varlen_transformer.ops import (
    _infer_max_seqlen,
    varlen_cross_gqa_attention,
    varlen_gqa_attention,
    varlen_gqa_decode,
    varlen_gqa_prefill,
)
from varlen_transformer.rope import RoPE1D


def _validate_gqa_dims(d_model: int, num_heads_q: int, num_heads_kv: Optional[int]) -> int:
    if num_heads_q <= 0 or d_model != num_heads_q * 64:
        raise ValueError(
            f"SM75 kernels fix head_dim == 64: expected d_model == num_heads_q * 64, "
            f"got d_model={d_model}, num_heads_q={num_heads_q}"
        )
    h_kv = num_heads_q if num_heads_kv is None else int(num_heads_kv)
    if h_kv <= 0 or num_heads_q % h_kv != 0:
        raise ValueError(
            f"num_heads_q ({num_heads_q}) must be a positive multiple of num_heads_kv ({h_kv})"
        )
    return h_kv


class VarlenSelfAttention1D(nn.Module):
    """
    1D Variable-Length Self-Attention (Encoder or Causal Training, GQA, optional 1D RoPE).

    Accepts packed THD input `x: (Total_L, d_model)` and always returns `Tensor (Total_L, d_model)`.
    """

    HEAD_DIM: int = 64

    def __init__(
        self,
        d_model: int,
        num_heads_q: int,
        num_heads_kv: Optional[int] = None,
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        h_kv = _validate_gqa_dims(d_model, num_heads_q, num_heads_kv)
        self.d_model = int(d_model)
        self.num_heads_q = int(num_heads_q)
        self.num_heads_kv = h_kv
        self.head_dim = self.HEAD_DIM
        self.is_causal = bool(is_causal)

        qkv_dim = (self.num_heads_q + 2 * self.num_heads_kv) * self.HEAD_DIM
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: Optional[int] = None,
        rope_1d: Optional[RoPE1D] = None,
        offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cu = cu_seqlens.contiguous()
        eff_max = max_seqlen if max_seqlen is not None else _infer_max_seqlen(cu)
        if rope_1d is not None:
            seq_hint = eff_max if offsets is None else None
            cos, sin = rope_1d.get_cos_sin(seq_len=seq_hint, device=x.device, dtype=x.dtype)
        else:
            cos, sin = None, None

        return varlen_gqa_attention(
            x=x,
            w_qkv=self.qkv_proj.weight,
            w_out=self.out_proj.weight,
            cu_seqlens_q=cu,
            max_seqlen_q=eff_max,
            h_q=self.num_heads_q,
            h_kv=self.num_heads_kv,
            cos=cos,
            sin=sin,
            is_causal=self.is_causal,
            offsets=offsets,
        )


class VarlenCrossAttention1D(nn.Module):
    """
    1D Variable-Length Cross-Attention (`Total_Lq != Total_Lk`, GQA, no RoPE).

    Accepts `x_q: (Total_Lq, d_model)` and `x_kv: (Total_Lk, context_dim)` and always
    returns `Tensor (Total_Lq, d_model)`.
    """

    HEAD_DIM: int = 64

    def __init__(
        self,
        d_model: int,
        num_heads_q: int,
        num_heads_kv: Optional[int] = None,
        context_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        h_kv = _validate_gqa_dims(d_model, num_heads_q, num_heads_kv)
        self.d_model = int(d_model)
        self.context_dim = self.d_model if context_dim is None else int(context_dim)
        self.num_heads_q = int(num_heads_q)
        self.num_heads_kv = h_kv
        self.head_dim = self.HEAD_DIM

        kv_dim = 2 * self.num_heads_kv * self.HEAD_DIM
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.context_dim, kv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x_q: torch.Tensor,
        x_kv: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
    ) -> torch.Tensor:
        return varlen_cross_gqa_attention(
            x=x_q,
            context=x_kv,
            w_q=self.q_proj.weight,
            w_kv=self.kv_proj.weight,
            w_out=self.out_proj.weight,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            h_q=self.num_heads_q,
            h_kv=self.num_heads_kv,
            cos=None,
            sin=None,
            offsets=None,
        )


class VarlenCausalDecoderAttention1D(nn.Module):
    """
    1D Variable-Length Autoregressive Causal Decoder Attention with explicit Paged KV Cache.

    Separates `.prefill(...) -> (Tensor, VarlenKVCache)` and `.decode(...) -> Tensor`
    so each stage keeps an invariant signature and return type.
    """

    HEAD_DIM: int = 64

    def __init__(
        self,
        d_model: int,
        num_heads_q: int,
        num_heads_kv: Optional[int] = None,
    ) -> None:
        super().__init__()
        h_kv = _validate_gqa_dims(d_model, num_heads_q, num_heads_kv)
        self.d_model = int(d_model)
        self.num_heads_q = int(num_heads_q)
        self.num_heads_kv = h_kv
        self.head_dim = self.HEAD_DIM

        qkv_dim = (self.num_heads_q + 2 * self.num_heads_kv) * self.HEAD_DIM
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "Use explicit .prefill(...) and .decode(...) methods on VarlenCausalDecoderAttention1D."
        )

    def prefill(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: Optional[int] = None,
        rope_1d: Optional[RoPE1D] = None,
        offsets: Optional[torch.Tensor] = None,
        kv_cache: Optional[VarlenKVCache] = None,
        extra_pages_per_seq: int = 4,
    ) -> Tuple[torch.Tensor, VarlenKVCache]:
        cu = cu_seqlens.contiguous()
        eff_max = max_seqlen if max_seqlen is not None else _infer_max_seqlen(cu)

        if kv_cache is None:
            kv_cache = VarlenKVCache.for_prefill(
                cu_seqlens_k=cu,
                num_heads_kv=self.num_heads_kv,
                head_dim=self.HEAD_DIM,
                max_seqlen_k=eff_max,
                extra_pages_per_seq=extra_pages_per_seq,
                offsets=offsets,
                device=x.device,
                dtype=x.dtype,
            )

        if rope_1d is not None:
            seq_hint = eff_max if offsets is None else None
            cos, sin = rope_1d.get_cos_sin(seq_len=seq_hint, device=x.device, dtype=x.dtype)
        else:
            cos, sin = None, None

        out = varlen_gqa_prefill(
            x=x,
            w_qkv=self.qkv_proj.weight,
            w_out=self.out_proj.weight,
            cu_seqlens_q=cu,
            k_cache=kv_cache.k_cache,
            v_cache=kv_cache.v_cache,
            block_table=kv_cache.block_table,
            cache_seqlens=kv_cache.cache_seqlens,
            max_seqlen_q=eff_max,
            h_q=self.num_heads_q,
            h_kv=self.num_heads_kv,
            cos=cos,
            sin=sin,
            is_causal=True,
            offsets=offsets,
        )
        return out, kv_cache

    def decode(
        self,
        x_step: torch.Tensor,
        kv_cache: VarlenKVCache,
        rope_1d: Optional[RoPE1D] = None,
        offsets: Optional[torch.Tensor] = None,
        use_splitk: Optional[bool] = None,
    ) -> torch.Tensor:
        kv_cache.ensure_capacity_for_append()
        new_max_seqlen_k = kv_cache.max_seqlen_k + 1
        rope_offsets = offsets if offsets is not None else kv_cache.offsets

        if rope_1d is not None:
            seq_hint = new_max_seqlen_k if rope_offsets is None else None
            cos, sin = rope_1d.get_cos_sin(seq_len=seq_hint, device=x_step.device, dtype=x_step.dtype)
        else:
            cos, sin = None, None

        out = varlen_gqa_decode(
            x=x_step,
            w_qkv=self.qkv_proj.weight,
            w_out=self.out_proj.weight,
            k_cache=kv_cache.k_cache,
            v_cache=kv_cache.v_cache,
            block_table=kv_cache.block_table,
            cache_seqlens=kv_cache.cache_seqlens,
            max_seqlen_k=new_max_seqlen_k,
            h_q=self.num_heads_q,
            h_kv=self.num_heads_kv,
            cos=cos,
            sin=sin,
            offsets=rope_offsets,
            use_splitk=use_splitk,
        )
        kv_cache.advance_seqlens_cpu(1)
        return out


__all__ = [
    "VarlenSelfAttention1D",
    "VarlenCrossAttention1D",
    "VarlenCausalDecoderAttention1D",
]
