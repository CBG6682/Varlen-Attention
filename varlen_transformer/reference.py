"""Pure-PyTorch Reference (`Ref*`) and Native SDPA (`SDPA*`) baselines sharing exact `state_dict` keys."""

import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from varlen_transformer.attention_1d import _validate_gqa_dims
from varlen_transformer.kv_cache import VarlenKVCache
from varlen_transformer.rope import RoPE1D, RoPE2D, rotate_half
from varlen_transformer.vision import (
    PackedVisionBatch,
    ZOrderPatchEmbed,
    ZOrderPatchMerging,
    ZOrderSpatialReduction,
    _is_power_of_two,
)


# =========================================================================================
# Shared PyTorch Attention Helpers & Reference Functions
# =========================================================================================

def _repeat_kv(x: torch.Tensor, rep: int) -> torch.Tensor:
    if rep == 1:
        return x
    shape = x.shape
    return (
        x.unsqueeze(-3)
        .expand(*shape[:-2], rep, shape[-2], shape[-1])
        .reshape(*shape[:-3], shape[-3] * rep, shape[-2], shape[-1])
    )


def _add_causal_mask(mask: torch.Tensor, seq_len_q: int, seq_len_k: int) -> torch.Tensor:
    device = mask.device
    if mask.dtype == torch.bool:
        causal_mask = torch.tril(
            torch.ones((seq_len_q, seq_len_k), device=device, dtype=torch.bool)
        )
        return causal_mask.unsqueeze(0).unsqueeze(0) & mask
    causal_mask = torch.full(
        (seq_len_q, seq_len_k),
        float("-inf"),
        device=device,
        dtype=mask.dtype,
    )
    causal_mask = torch.triu(causal_mask, diagonal=1)
    return causal_mask.unsqueeze(0).unsqueeze(0) + mask


def build_sdpa_padding_mask(
    seqlens_k: torch.Tensor,
    max_len_k: int,
    num_heads_q: int = 1,
    seqlen_q: int = 1,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """
    Build padding mask for padded batched `F.scaled_dot_product_attention`.

    - When `dtype is None`: returns boolean `(B, 1, 1, max_len_k)` mask (True = valid token).
    - When `dtype` is floating point (e.g. `torch.float16`): returns strided additive mask
      `(B, num_heads_q, seqlen_q, max_len_k)` with stride `(max_len_k, 0, 0, 1)` (0.0 = valid, -inf = masked).
    """
    batch_size = int(seqlens_k.shape[0])
    positions = torch.arange(max_len_k, device=seqlens_k.device, dtype=seqlens_k.dtype)
    valid = positions.unsqueeze(0) < seqlens_k.unsqueeze(1)
    if dtype is None:
        return valid.unsqueeze(1).unsqueeze(1)

    base_mask = torch.zeros((batch_size, max_len_k), device=seqlens_k.device, dtype=dtype)
    base_mask.masked_fill_(~valid, float("-inf"))
    return torch.as_strided(
        base_mask,
        size=(batch_size, num_heads_q, seqlen_q, max_len_k),
        stride=(max_len_k, 0, 0, 1),
    )


def _run_sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rep: int,
    scale: float,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
) -> torch.Tensor:
    k_exp = _repeat_kv(k, rep)
    v_exp = _repeat_kv(v, rep)

    actual_is_causal = is_causal
    if attn_mask is not None:
        batch_size = q.shape[0]
        seq_len_q = q.shape[2]
        seq_len_k = k_exp.shape[2]
        if attn_mask.dim() == 2:
            attn_mask = attn_mask.view(batch_size, 1, 1, -1)
        if is_causal:
            attn_mask = _add_causal_mask(attn_mask, seq_len_q, seq_len_k)
        actual_is_causal = False

    return F.scaled_dot_product_attention(
        q,
        k_exp,
        v_exp,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=actual_is_causal,
        scale=scale,
    )


def _varlen_attention_seq_loop(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    is_causal: bool,
    rope_mode: str,
    cos_q: Optional[torch.Tensor] = None,
    sin_q: Optional[torch.Tensor] = None,
    cos_k: Optional[torch.Tensor] = None,
    sin_k: Optional[torch.Tensor] = None,
    offsets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    total_lq, h_q, head_dim = q.shape
    h_kv = k.shape[1]
    rep = h_q // h_kv
    batch_size = int(cu_seqlens_q.shape[0]) - 1
    scale = 1.0 / math.sqrt(head_dim)

    if total_lq == 0 or batch_size <= 0:
        return torch.zeros_like(q), q.new_empty((h_q, total_lq), dtype=torch.float32)

    out_chunks: List[torch.Tensor] = []
    lse_chunks: List[torch.Tensor] = []

    for i in range(batch_size):
        q_start = int(cu_seqlens_q[i].item())
        q_end = int(cu_seqlens_q[i + 1].item())
        k_start = int(cu_seqlens_k[i].item())
        k_end = int(cu_seqlens_k[i + 1].item())
        lq_i = q_end - q_start
        lk_i = k_end - k_start

        if lq_i == 0:
            continue

        if lk_i == 0:
            out_chunks.append(q.new_zeros((lq_i, h_q, head_dim)))
            lse_chunks.append(
                torch.full((h_q, lq_i), float("-inf"), dtype=torch.float32, device=q.device)
            )
            continue

        q_i = q[q_start:q_end].transpose(0, 1)  # (H_q, lq_i, D)
        k_i = k[k_start:k_end].transpose(0, 1)  # (H_kv, lk_i, D)
        v_i = v[k_start:k_end].transpose(0, 1)  # (H_kv, lk_i, D)

        if rope_mode == "1d" and cos_q is not None and sin_q is not None:
            off_i = int(offsets[i].item()) if offsets is not None else 0
            cq = cos_q[off_i : off_i + lq_i].to(dtype=q_i.dtype).unsqueeze(0)
            sq = sin_q[off_i : off_i + lq_i].to(dtype=q_i.dtype).unsqueeze(0)
            ck = cos_q[off_i : off_i + lk_i].to(dtype=k_i.dtype).unsqueeze(0)
            sk = sin_q[off_i : off_i + lk_i].to(dtype=k_i.dtype).unsqueeze(0)
            q_i = (q_i * cq) + (rotate_half(q_i) * sq)
            k_i = (k_i * ck) + (rotate_half(k_i) * sk)
        elif rope_mode == "2d" and cos_q is not None and sin_q is not None and cos_k is not None and sin_k is not None:
            cq = cos_q[q_start:q_end].to(dtype=q_i.dtype).unsqueeze(0)
            sq = sin_q[q_start:q_end].to(dtype=q_i.dtype).unsqueeze(0)
            ck = cos_k[k_start:k_end].to(dtype=k_i.dtype).unsqueeze(0)
            sk = sin_k[k_start:k_end].to(dtype=k_i.dtype).unsqueeze(0)
            q_i = (q_i * cq) + (rotate_half(q_i) * sq)
            k_i = (k_i * ck) + (rotate_half(k_i) * sk)

        k_exp = _repeat_kv(k_i, rep)
        v_exp = _repeat_kv(v_i, rep)

        scores = torch.matmul(q_i.float(), k_exp.float().transpose(-2, -1)) * scale
        if is_causal:
            causal_mask = torch.triu(
                torch.ones((lq_i, lk_i), device=q.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))

        lse_i = torch.logsumexp(scores, dim=-1)
        valid_rows = (scores > float("-inf")).any(dim=-1, keepdim=True)
        safe_scores = torch.where(valid_rows, scores, torch.zeros_like(scores))
        probs = torch.where(valid_rows, torch.softmax(safe_scores, dim=-1), torch.zeros_like(scores))

        out_i = torch.matmul(probs, v_exp.float()).to(dtype=q.dtype).transpose(0, 1)
        out_chunks.append(out_i)
        lse_chunks.append(lse_i)

    if not out_chunks:
        return torch.zeros_like(q), q.new_empty((h_q, total_lq), dtype=torch.float32)

    return torch.cat(out_chunks, dim=0), torch.cat(lse_chunks, dim=1)


def varlen_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    offsets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch autograd reference for packed varlen GQA + optional 1D RoPE (THD layout)."""
    cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    return _varlen_attention_seq_loop(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_k,
        is_causal=is_causal,
        rope_mode="1d",
        cos_q=cos,
        sin_q=sin,
        offsets=offsets,
    )


def varlen_attention_2d_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cos_k: Optional[torch.Tensor] = None,
    sin_k: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch autograd reference for packed varlen GQA + per-token 2D RoPE (THD layout)."""
    cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    ck = cos_q if cos_k is None else cos_k
    sk = sin_q if sin_k is None else sin_k
    return _varlen_attention_seq_loop(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_k,
        is_causal=is_causal,
        rope_mode="2d",
        cos_q=cos_q,
        sin_q=sin_q,
        cos_k=ck,
        sin_k=sk,
    )


def varlen_decode_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for Paged Flash Decoding (`Lq = 1`) on raw unrotated KV pool."""
    batch_size, h_q, head_dim = q.shape
    page_size = k_cache.shape[1]
    h_kv = k_cache.shape[2]
    rep = h_q // h_kv
    scale = 1.0 / math.sqrt(head_dim)

    if batch_size == 0:
        return torch.zeros_like(q)

    out_chunks: List[torch.Tensor] = []
    for i in range(batch_size):
        lk_i = int(cache_seqlens[i].item())
        if lk_i <= 0:
            out_chunks.append(q.new_zeros((1, h_q, head_dim)))
            continue

        n_pages = (lk_i + page_size - 1) // page_size
        page_ids = block_table[i, :n_pages].to(dtype=torch.int64)
        k_flat = k_cache.index_select(0, page_ids).reshape(n_pages * page_size, h_kv, head_dim)[:lk_i]
        v_flat = v_cache.index_select(0, page_ids).reshape(n_pages * page_size, h_kv, head_dim)[:lk_i]

        q_i = q[i : i + 1].transpose(0, 1)  # (H_q, 1, D)
        k_i = k_flat.transpose(0, 1)        # (H_kv, lk_i, D)
        v_i = v_flat.transpose(0, 1)        # (H_kv, lk_i, D)

        if cos is not None and sin is not None:
            off_i = int(offsets[i].item()) if offsets is not None else 0
            cq = cos[off_i + lk_i - 1].to(dtype=q_i.dtype).view(1, 1, head_dim)
            sq = sin[off_i + lk_i - 1].to(dtype=q_i.dtype).view(1, 1, head_dim)
            ck = cos[off_i : off_i + lk_i].to(dtype=k_i.dtype).unsqueeze(0)
            sk = sin[off_i : off_i + lk_i].to(dtype=k_i.dtype).unsqueeze(0)
            q_i = (q_i * cq) + (rotate_half(q_i) * sq)
            k_i = (k_i * ck) + (rotate_half(k_i) * sk)

        k_exp = _repeat_kv(k_i, rep)
        v_exp = _repeat_kv(v_i, rep)

        scores = torch.matmul(q_i.float(), k_exp.float().transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        out_i = torch.matmul(probs, v_exp.float()).to(dtype=q.dtype).transpose(0, 1)
        out_chunks.append(out_i)

    return torch.cat(out_chunks, dim=0)


# =========================================================================================
# 1D Reference (Ref*) & SDPA (SDPA*) Modules
# =========================================================================================

class RefSelfAttention1D(nn.Module):
    """Pure-PyTorch Reference matching `VarlenSelfAttention1D` (`state_dict` identical)."""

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
        del max_seqlen
        total_l = x.shape[0]
        qkv = self.qkv_proj(x).view(total_l, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM)
        q, k, v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)
        cos, sin = (
            rope_1d.get_cos_sin(seq_len=None, device=x.device, dtype=x.dtype)
            if rope_1d is not None
            else (None, None)
        )
        attn_out, _ = varlen_attention_ref(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            cos=cos,
            sin=sin,
            is_causal=self.is_causal,
            offsets=offsets,
        )
        return self.out_proj(attn_out.reshape(total_l, self.d_model))


class SDPASelfAttention1D(nn.Module):
    """Padded Batched SDPA Baseline matching `VarlenSelfAttention1D` (`state_dict` identical)."""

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
        self.rep = self.num_heads_q // self.num_heads_kv
        self.scale = 1.0 / math.sqrt(self.HEAD_DIM)
        self.is_causal = bool(is_causal)

        qkv_dim = (self.num_heads_q + 2 * self.num_heads_kv) * self.HEAD_DIM
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x_pad: torch.Tensor,
        rope_1d: Optional[RoPE1D] = None,
        attn_mask: Optional[torch.Tensor] = None,
        offset: Union[int, torch.Tensor] = 0,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x_pad.shape
        qkv = self.qkv_proj(x_pad).view(
            batch_size, seq_len, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM
        ).transpose(1, 2)
        q, k, v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)

        if rope_1d is not None:
            q = rope_1d.apply(q, offset=offset)
            k = rope_1d.apply(k, offset=offset)

        out = _run_sdpa_attention(
            q=q,
            k=k,
            v=v,
            rep=self.rep,
            scale=self.scale,
            attn_mask=attn_mask,
            is_causal=self.is_causal,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model))


class RefCrossAttention1D(nn.Module):
    """Pure-PyTorch Reference matching `VarlenCrossAttention1D` (`state_dict` identical)."""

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
        del max_seqlen_q, max_seqlen_k
        total_lq = x_q.shape[0]
        total_lk = x_kv.shape[0]
        q = self.q_proj(x_q).view(total_lq, self.num_heads_q, self.HEAD_DIM)
        kv = self.kv_proj(x_kv).view(total_lk, 2 * self.num_heads_kv, self.HEAD_DIM)
        k, v = kv.split([self.num_heads_kv, self.num_heads_kv], dim=1)
        attn_out, _ = varlen_attention_ref(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cos=None,
            sin=None,
            is_causal=False,
            offsets=None,
        )
        return self.out_proj(attn_out.reshape(total_lq, self.d_model))


class SDPACrossAttention1D(nn.Module):
    """Padded Batched SDPA Baseline matching `VarlenCrossAttention1D` (`state_dict` identical)."""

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
        self.rep = self.num_heads_q // self.num_heads_kv
        self.scale = 1.0 / math.sqrt(self.HEAD_DIM)

        kv_dim = 2 * self.num_heads_kv * self.HEAD_DIM
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.context_dim, kv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x_q_pad: torch.Tensor,
        x_kv_pad: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len_q, _ = x_q_pad.shape
        seq_len_k = x_kv_pad.shape[1]
        q = self.q_proj(x_q_pad).view(batch_size, seq_len_q, self.num_heads_q, self.HEAD_DIM).transpose(1, 2)
        kv = self.kv_proj(x_kv_pad).view(
            batch_size, seq_len_k, 2 * self.num_heads_kv, self.HEAD_DIM
        ).transpose(1, 2)
        k, v = kv.split([self.num_heads_kv, self.num_heads_kv], dim=1)
        out = _run_sdpa_attention(
            q=q,
            k=k,
            v=v,
            rep=self.rep,
            scale=self.scale,
            attn_mask=attn_mask,
            is_causal=False,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.d_model))


class RefCausalDecoderAttention1D(nn.Module):
    """Pure-PyTorch Paged KV Reference matching `VarlenCausalDecoderAttention1D` (`state_dict` identical)."""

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
            "Use explicit .prefill(...) and .decode(...) methods on RefCausalDecoderAttention1D."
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
        del max_seqlen
        total_l = x.shape[0]
        qkv = self.qkv_proj(x).view(total_l, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM)
        q, k, v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)
        cos, sin = (
            rope_1d.get_cos_sin(seq_len=None, device=x.device, dtype=x.dtype)
            if rope_1d is not None
            else (None, None)
        )
        attn_out, _ = varlen_attention_ref(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            cos=cos,
            sin=sin,
            is_causal=True,
            offsets=offsets,
        )
        out = self.out_proj(attn_out.reshape(total_l, self.d_model))

        if kv_cache is None:
            kv_cache = VarlenKVCache.from_packed(
                k=k,
                v=v,
                cu_seqlens_k=cu_seqlens,
                offsets=offsets,
                extra_pages_per_seq=extra_pages_per_seq,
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
        del use_splitk
        batch_size = x_step.shape[0]
        qkv = self.qkv_proj(x_step).view(
            batch_size, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM
        )
        q, new_k, new_v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)
        kv_cache.append(new_k, new_v)
        rope_offsets = offsets if offsets is not None else kv_cache.offsets
        cos, sin = (
            rope_1d.get_cos_sin(seq_len=None, device=x_step.device, dtype=x_step.dtype)
            if rope_1d is not None
            else (None, None)
        )
        attn_out = varlen_decode_ref(
            q=q,
            k_cache=kv_cache.k_cache,
            v_cache=kv_cache.v_cache,
            block_table=kv_cache.block_table,
            cache_seqlens=kv_cache.cache_seqlens,
            cos=cos,
            sin=sin,
            offsets=rope_offsets,
        )
        return self.out_proj(attn_out.reshape(batch_size, self.d_model))


class SDPACausalDecoderAttention1D(nn.Module):
    """Padded Batched SDPA Decoder Baseline matching `VarlenCausalDecoderAttention1D` (`state_dict` identical)."""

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
        self.rep = self.num_heads_q // self.num_heads_kv
        self.scale = 1.0 / math.sqrt(self.HEAD_DIM)

        qkv_dim = (self.num_heads_q + 2 * self.num_heads_kv) * self.HEAD_DIM
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "Use explicit .prefill(...) and .decode(...) methods on SDPACausalDecoderAttention1D."
        )

    def prefill(
        self,
        x_pad: torch.Tensor,
        rope_1d: Optional[RoPE1D] = None,
        attn_mask: Optional[torch.Tensor] = None,
        offset: Union[int, torch.Tensor] = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, _ = x_pad.shape
        qkv = self.qkv_proj(x_pad).view(
            batch_size, seq_len, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM
        ).transpose(1, 2)
        q, k, v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)

        if rope_1d is not None:
            q = rope_1d.apply(q, offset=offset)
            k = rope_1d.apply(k, offset=offset)

        out = _run_sdpa_attention(
            q=q,
            k=k,
            v=v,
            rep=self.rep,
            scale=self.scale,
            attn_mask=attn_mask,
            is_causal=True,
        )
        final_out = self.out_proj(out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model))
        return final_out, (k.detach(), v.detach())

    def decode(
        self,
        x_step_pad: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        rope_1d: Optional[RoPE1D] = None,
        attn_mask: Optional[torch.Tensor] = None,
        offset: Union[int, torch.Tensor] = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        squeeze_out = x_step_pad.dim() == 2
        x_step = x_step_pad.unsqueeze(1) if squeeze_out else x_step_pad
        batch_size, seq_len, _ = x_step.shape

        qkv = self.qkv_proj(x_step).view(
            batch_size, seq_len, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM
        ).transpose(1, 2)
        q, k, v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)

        if rope_1d is not None:
            q = rope_1d.apply(q, offset=offset)
            k = rope_1d.apply(k, offset=offset)

        past_k, past_v = kv_cache
        k_all = torch.cat([past_k, k], dim=2)
        v_all = torch.cat([past_v, v], dim=2)

        out = _run_sdpa_attention(
            q=q,
            k=k_all,
            v=v_all,
            rep=self.rep,
            scale=self.scale,
            attn_mask=attn_mask,
            is_causal=False,
        )
        final_out = self.out_proj(out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model))
        if squeeze_out:
            final_out = final_out.squeeze(1)
        return final_out, (k_all.detach(), v_all.detach())


# =========================================================================================
# 2D Vision Reference (Ref*) & SDPA (SDPA*) Modules
# =========================================================================================

class RefVisionSelfAttention2D(nn.Module):
    """Pure-PyTorch Reference matching `VarlenVisionSelfAttention2D` (`state_dict` identical)."""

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

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        coords: torch.Tensor,
        rope_2d: RoPE2D,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:
        del max_seqlen
        total_l = x.shape[0]
        cos, sin = rope_2d(coords, dtype=x.dtype)
        qkv = self.qkv_proj(x).view(total_l, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM)
        q, k, v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)
        attn_out, _ = varlen_attention_2d_ref(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens,
            cos_q=cos,
            sin_q=sin,
            cu_seqlens_k=cu_seqlens,
            cos_k=cos,
            sin_k=sin,
            is_causal=False,
        )
        return self.out_proj(attn_out.reshape(total_l, self.d_model))


class SDPAVisionSelfAttention2D(nn.Module):
    """Padded Batched SDPA Baseline matching `VarlenVisionSelfAttention2D` (`state_dict` identical)."""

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
        self.rep = self.num_heads_q // self.num_heads_kv
        self.scale = 1.0 / math.sqrt(self.HEAD_DIM)

        qkv_dim = (self.num_heads_q + 2 * self.num_heads_kv) * self.HEAD_DIM
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x_pad: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope_2d: Optional[RoPE2D] = None,
    ) -> torch.Tensor:
        del rope_2d
        batch_size, seq_len, _ = x_pad.shape
        qkv = self.qkv_proj(x_pad).view(
            batch_size, seq_len, self.num_heads_q + 2 * self.num_heads_kv, self.HEAD_DIM
        ).transpose(1, 2)
        q, k, v = qkv.split([self.num_heads_q, self.num_heads_kv, self.num_heads_kv], dim=1)

        cos_4d = cos.unsqueeze(1).to(dtype=q.dtype)
        sin_4d = sin.unsqueeze(1).to(dtype=q.dtype)
        q = (q * cos_4d) + (rotate_half(q) * sin_4d)
        k = (k * cos_4d) + (rotate_half(k) * sin_4d)

        out = _run_sdpa_attention(
            q=q,
            k=k,
            v=v,
            rep=self.rep,
            scale=self.scale,
            attn_mask=attn_mask,
            is_causal=False,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model))


class RefVisionSRAAttention2D(nn.Module):
    """Pure-PyTorch Reference matching `VarlenVisionSRAAttention2D` (`state_dict` identical)."""

    HEAD_DIM: int = 64

    def __init__(
        self,
        d_model: int,
        num_heads_q: int,
        num_heads_kv: Optional[int] = None,
        sr_ratio: int = 2,
    ) -> None:
        super().__init__()
        h_kv = _validate_gqa_dims(d_model, num_heads_q, num_heads_kv)
        self.d_model = int(d_model)
        self.num_heads_q = int(num_heads_q)
        self.num_heads_kv = h_kv
        self.head_dim = self.HEAD_DIM
        self.sr_ratio = int(sr_ratio)

        self.sr = ZOrderSpatialReduction(self.d_model, sr_ratio=self.sr_ratio)
        kv_dim = 2 * self.num_heads_kv * self.HEAD_DIM
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        coords: torch.Tensor,
        rope_2d: RoPE2D,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:
        del max_seqlen
        x_sr, cu_k, coords_k, _ = self.sr(x, cu_seqlens, coords)
        cos_q, sin_q = rope_2d(coords, dtype=x.dtype)
        cos_k, sin_k = rope_2d(coords_k, dtype=x.dtype)

        total_lq = x.shape[0]
        total_lk = x_sr.shape[0]
        q = self.q_proj(x).view(total_lq, self.num_heads_q, self.HEAD_DIM)
        kv = self.kv_proj(x_sr).view(total_lk, 2 * self.num_heads_kv, self.HEAD_DIM)
        k, v = kv.split([self.num_heads_kv, self.num_heads_kv], dim=1)

        attn_out, _ = varlen_attention_2d_ref(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens,
            cos_q=cos_q,
            sin_q=sin_q,
            cu_seqlens_k=cu_k,
            cos_k=cos_k,
            sin_k=sin_k,
            is_causal=False,
        )
        return self.out_proj(attn_out.reshape(total_lq, self.d_model))


class SDPAVisionSRAAttention2D(nn.Module):
    """Padded Batched SDPA Baseline matching `VarlenVisionSRAAttention2D` (`state_dict` identical)."""

    HEAD_DIM: int = 64

    def __init__(
        self,
        d_model: int,
        num_heads_q: int,
        num_heads_kv: Optional[int] = None,
        sr_ratio: int = 2,
    ) -> None:
        super().__init__()
        h_kv = _validate_gqa_dims(d_model, num_heads_q, num_heads_kv)
        self.d_model = int(d_model)
        self.num_heads_q = int(num_heads_q)
        self.num_heads_kv = h_kv
        self.head_dim = self.HEAD_DIM
        self.sr_ratio = int(sr_ratio)
        self.rep = self.num_heads_q // self.num_heads_kv
        self.scale = 1.0 / math.sqrt(self.HEAD_DIM)

        self.sr = ZOrderSpatialReduction(self.d_model, sr_ratio=self.sr_ratio)
        kv_dim = 2 * self.num_heads_kv * self.HEAD_DIM
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x_pad: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len_q, _ = x_pad.shape
        group_size = self.sr.group_size
        seq_len_k = seq_len_q // group_size

        x_sr = self.sr.norm(self.sr.reduction(x_pad.reshape(batch_size, seq_len_k, group_size * self.d_model)))

        q = self.q_proj(x_pad).view(batch_size, seq_len_q, self.num_heads_q, self.HEAD_DIM).transpose(1, 2)
        kv = self.kv_proj(x_sr).view(
            batch_size, seq_len_k, 2 * self.num_heads_kv, self.HEAD_DIM
        ).transpose(1, 2)
        k, v = kv.split([self.num_heads_kv, self.num_heads_kv], dim=1)

        cq = cos_q.unsqueeze(1).to(dtype=q.dtype)
        sq = sin_q.unsqueeze(1).to(dtype=q.dtype)
        ck = cos_k.unsqueeze(1).to(dtype=k.dtype)
        sk = sin_k.unsqueeze(1).to(dtype=k.dtype)
        q = (q * cq) + (rotate_half(q) * sq)
        k = (k * ck) + (rotate_half(k) * sk)

        out = _run_sdpa_attention(
            q=q,
            k=k,
            v=v,
            rep=self.rep,
            scale=self.scale,
            attn_mask=attn_mask,
            is_causal=False,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.d_model))


class RefVisionBlock(nn.Module):
    """Pure-PyTorch Reference matching `VarlenVisionBlock` (`state_dict` identical)."""

    def __init__(
        self,
        d_model: int,
        num_heads_q: int,
        num_heads_kv: Optional[int] = None,
        sr_ratio: int = 1,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.sr_ratio = int(sr_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        if self.sr_ratio > 1:
            self.attn = RefVisionSRAAttention2D(
                d_model=d_model,
                num_heads_q=num_heads_q,
                num_heads_kv=num_heads_kv,
                sr_ratio=self.sr_ratio,
            )
        else:
            self.attn = RefVisionSelfAttention2D(
                d_model=d_model,
                num_heads_q=num_heads_q,
                num_heads_kv=num_heads_kv,
            )

        mlp_hidden = int(d_model * mlp_ratio)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_hidden, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        coords: torch.Tensor,
        rope_2d: RoPE2D,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cu_seqlens, coords, rope_2d, max_seqlen=max_seqlen)
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class SDPAVisionBlock(nn.Module):
    """Padded Batched SDPA Baseline matching `VarlenVisionBlock` (`state_dict` identical)."""

    def __init__(
        self,
        d_model: int,
        num_heads_q: int,
        num_heads_kv: Optional[int] = None,
        sr_ratio: int = 1,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.sr_ratio = int(sr_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        if self.sr_ratio > 1:
            self.attn = SDPAVisionSRAAttention2D(
                d_model=d_model,
                num_heads_q=num_heads_q,
                num_heads_kv=num_heads_kv,
                sr_ratio=self.sr_ratio,
            )
        else:
            self.attn = SDPAVisionSelfAttention2D(
                d_model=d_model,
                num_heads_q=num_heads_q,
                num_heads_kv=num_heads_kv,
            )

        mlp_hidden = int(d_model * mlp_ratio)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_hidden, d_model, bias=False)

    def forward(
        self,
        x_pad: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: Optional[torch.Tensor] = None,
        sin_k: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.sr_ratio > 1:
            attn_res = self.attn(self.norm1(x_pad), cos_q, sin_q, cos_k, sin_k, attn_mask=attn_mask)
        else:
            attn_res = self.attn(self.norm1(x_pad), cos_q, sin_q, attn_mask=attn_mask)
        x_pad = x_pad + attn_res
        x_pad = x_pad + self.fc2(self.act(self.fc1(self.norm2(x_pad))))
        return x_pad


class RefHierarchicalVisionEncoder(nn.Module):
    """Pure-PyTorch Reference matching `VarlenHierarchicalVisionEncoder` (`state_dict` identical)."""

    HEAD_DIM: int = 64

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 4,
        stage_dims: Sequence[int] = (128, 256, 512),
        stage_depths: Sequence[int] = (2, 2, 2),
        stage_num_heads_q: Sequence[int] = (2, 4, 8),
        stage_num_heads_kv: Optional[Sequence[int]] = None,
        stage_sr_ratios: Sequence[int] = (4, 2, 1),
        mlp_ratio: float = 4.0,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        num_stages = len(stage_dims)
        kv_heads = list(stage_num_heads_q if stage_num_heads_kv is None else stage_num_heads_kv)
        self.patch_size = int(patch_size)
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.stage_sr_ratios = tuple(int(sr) for sr in stage_sr_ratios)
        self.required_block_align = max(
            [1 << max(0, num_stages - 1)] + [sr * (1 << s) for s, sr in enumerate(self.stage_sr_ratios)]
        )
        self.downsample_factor = 1 << max(0, num_stages - 1)

        self.patch_embed = ZOrderPatchEmbed(
            in_channels=in_channels,
            d_model=self.stage_dims[0],
            patch_size=self.patch_size,
        )
        self.rope_2d = RoPE2D(head_dim=self.HEAD_DIM, base=rope_base)

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for s in range(num_stages):
            blocks = nn.ModuleList(
                [
                    RefVisionBlock(
                        d_model=self.stage_dims[s],
                        num_heads_q=int(stage_num_heads_q[s]),
                        num_heads_kv=int(kv_heads[s]),
                        sr_ratio=self.stage_sr_ratios[s],
                        mlp_ratio=mlp_ratio,
                    )
                    for _ in range(int(stage_depths[s]))
                ]
            )
            self.stages.append(blocks)
            if s < num_stages - 1:
                self.downsamples.append(
                    ZOrderPatchMerging(self.stage_dims[s], self.stage_dims[s + 1])
                )

        self.final_norm = nn.LayerNorm(self.stage_dims[-1])

    def forward(
        self,
        patches: torch.Tensor,
        cu_seqlens: torch.Tensor,
        coords: torch.Tensor,
        max_seqlen: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del max_seqlen
        cu = cu_seqlens.contiguous()
        x = self.patch_embed(patches)
        cur_coords = coords
        num_stages = len(self.stages)
        for s, stage in enumerate(self.stages):
            for block in stage:
                x = block(x, cu, cur_coords, self.rope_2d)
            if s < num_stages - 1:
                x, cu, cur_coords, _ = self.downsamples[s](x, cu, cur_coords)
        x = self.final_norm(x)
        return x, cu, cur_coords

    def encode_batch(
        self,
        batch: PackedVisionBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(batch.patches, batch.cu_seqlens, batch.coords, max_seqlen=batch.max_seqlen)


class SDPAHierarchicalVisionEncoder(nn.Module):
    """Padded Batched SDPA Baseline matching `VarlenHierarchicalVisionEncoder` (`state_dict` identical)."""

    HEAD_DIM: int = 64

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 4,
        stage_dims: Sequence[int] = (128, 256, 512),
        stage_depths: Sequence[int] = (2, 2, 2),
        stage_num_heads_q: Sequence[int] = (2, 4, 8),
        stage_num_heads_kv: Optional[Sequence[int]] = None,
        stage_sr_ratios: Sequence[int] = (4, 2, 1),
        mlp_ratio: float = 4.0,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        num_stages = len(stage_dims)
        kv_heads = list(stage_num_heads_q if stage_num_heads_kv is None else stage_num_heads_kv)
        for s, sr in enumerate(stage_sr_ratios):
            if sr < 1 or not _is_power_of_two(sr):
                raise ValueError(f"stage_sr_ratios[{s}] must be a power of 2 >= 1, got {sr}")

        self.patch_size = int(patch_size)
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.stage_num_heads_q = tuple(int(h) for h in stage_num_heads_q)
        self.stage_sr_ratios = tuple(int(sr) for sr in stage_sr_ratios)
        self.required_block_align = max(
            [1 << max(0, num_stages - 1)] + [sr * (1 << s) for s, sr in enumerate(self.stage_sr_ratios)]
        )
        self.downsample_factor = 1 << max(0, num_stages - 1)

        self.patch_embed = ZOrderPatchEmbed(
            in_channels=in_channels,
            d_model=self.stage_dims[0],
            patch_size=self.patch_size,
        )
        self.rope_2d = RoPE2D(head_dim=self.HEAD_DIM, base=rope_base)

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for s in range(num_stages):
            blocks = nn.ModuleList(
                [
                    SDPAVisionBlock(
                        d_model=self.stage_dims[s],
                        num_heads_q=self.stage_num_heads_q[s],
                        num_heads_kv=int(kv_heads[s]),
                        sr_ratio=self.stage_sr_ratios[s],
                        mlp_ratio=mlp_ratio,
                    )
                    for _ in range(int(stage_depths[s]))
                ]
            )
            self.stages.append(blocks)
            if s < num_stages - 1:
                self.downsamples.append(
                    ZOrderPatchMerging(self.stage_dims[s], self.stage_dims[s + 1])
                )

        self.final_norm = nn.LayerNorm(self.stage_dims[-1])

    def forward(
        self,
        patches_pad: torch.Tensor,
        seqlens: Optional[torch.Tensor],
        coords_pad: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = patches_pad.shape[0]
        cur_seqlens = (
            torch.full((batch_size,), patches_pad.shape[1], device=patches_pad.device, dtype=torch.int32)
            if seqlens is None
            else seqlens
        )
        has_mask = seqlens is not None
        cur_coords = coords_pad
        x = self.patch_embed(patches_pad)

        num_stages = len(self.stages)
        for s, stage in enumerate(self.stages):
            seq_len_q = x.shape[1]
            sr_ratio = self.stage_sr_ratios[s]
            cos_q, sin_q = self.rope_2d(cur_coords, dtype=x.dtype)

            if sr_ratio > 1:
                group_size = sr_ratio * sr_ratio
                seq_len_k = seq_len_q // group_size
                coords_k = cur_coords.reshape(batch_size, seq_len_k, group_size, 2).mean(dim=2)
                cos_k, sin_k = self.rope_2d(coords_k, dtype=x.dtype)
                seqlens_k = torch.div(cur_seqlens, group_size, rounding_mode="floor")
                if has_mask:
                    mask_dtype = x.dtype if (type(seq_len_k) is int and seq_len_k % 8 == 0) else None
                    mask_s = build_sdpa_padding_mask(
                        seqlens_k, seq_len_k, num_heads_q=self.stage_num_heads_q[s], seqlen_q=seq_len_q, dtype=mask_dtype
                    )
                else:
                    mask_s = None
            else:
                cos_k, sin_k = None, None
                if has_mask:
                    mask_dtype = x.dtype if (type(seq_len_q) is int and seq_len_q % 8 == 0) else None
                    mask_s = build_sdpa_padding_mask(
                        cur_seqlens, seq_len_q, num_heads_q=self.stage_num_heads_q[s], seqlen_q=seq_len_q, dtype=mask_dtype
                    )
                else:
                    mask_s = None

            for block in stage:
                x = block(x, cos_q, sin_q, cos_k, sin_k, attn_mask=mask_s)

            if s < num_stages - 1:
                ds = self.downsamples[s]
                x = ds.reduction(ds.norm(x.reshape(batch_size, seq_len_q // 4, 4 * ds.in_dim)))
                cur_coords = cur_coords.reshape(batch_size, seq_len_q // 4, 4, 2).mean(dim=2)
                cur_seqlens = torch.div(cur_seqlens, 4, rounding_mode="floor")

        x = self.final_norm(x)
        return x, cur_seqlens, cur_coords

    def encode_batch(
        self,
        batch: PackedVisionBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = int(batch.cu_seqlens.shape[0]) - 1
        max_len = batch.max_seqlen
        patches_pad = batch.patches.new_zeros((batch_size, max_len, batch.patches.shape[-1]))
        coords_pad = batch.coords.new_zeros((batch_size, max_len, 2))
        seqlens = batch.cu_seqlens[1:] - batch.cu_seqlens[:-1]
        cu_list = batch.cu_seqlens.tolist()
        for b in range(batch_size):
            start, end = cu_list[b], cu_list[b + 1]
            length = end - start
            if length > 0:
                patches_pad[b, :length].copy_(batch.patches[start:end])
                coords_pad[b, :length].copy_(batch.coords[start:end])
        return self.forward(patches_pad, seqlens, coords_pad)


__all__ = [
    "build_sdpa_padding_mask",
    "varlen_attention_ref",
    "varlen_attention_2d_ref",
    "varlen_decode_ref",
    "RefSelfAttention1D",
    "SDPASelfAttention1D",
    "RefCrossAttention1D",
    "SDPACrossAttention1D",
    "RefCausalDecoderAttention1D",
    "SDPACausalDecoderAttention1D",
    "RefVisionSelfAttention2D",
    "SDPAVisionSelfAttention2D",
    "RefVisionSRAAttention2D",
    "SDPAVisionSRAAttention2D",
    "RefVisionBlock",
    "SDPAVisionBlock",
    "RefHierarchicalVisionEncoder",
    "SDPAHierarchicalVisionEncoder",
]
