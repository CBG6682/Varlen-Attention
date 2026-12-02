"""Dedicated 1D and 2D Rotary Positional Embedding modules for SM75 kernels and PyTorch baselines."""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from varlen_transformer.ops import HAS_CUDA_EXT, fused_rope2d_cos_sin


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return bool(compiler.is_compiling())
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "is_compiling"):
        return bool(dynamo.is_compiling())
    return False


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Non-interleaved half rotation pairing `[0..D/2-1]` with `[D/2..D-1]`."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RoPE1D(nn.Module):
    """
    1D Non-Interleaved Rotary Positional Embedding.

    Provides contiguous `(L_max, head_dim)` cos/sin lookup tables for 1D CUDA kernels
    (`get_cos_sin` / `forward`) and PyTorch reference rotation (`apply`).
    """

    def __init__(
        self,
        head_dim: int = 64,
        max_seq_len: int = 4096,
        base: float = 10000.0,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"RoPE1D requires positive even head_dim, got {head_dim}")

        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.base = float(base)

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._seq_len_cached = 0
        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)
        self._cos_fp16_cache: Optional[torch.Tensor] = None
        self._sin_fp16_cache: Optional[torch.Tensor] = None

        if device is not None:
            self._build_cache(self.max_seq_len, device=device)

    def _build_cache(self, seq_len: int, device: Optional[torch.device] = None) -> None:
        if seq_len > self.max_seq_len:
            self.max_seq_len = seq_len

        target_device = device if device is not None else self.inv_freq.device
        inv_freq = self.inv_freq.to(device=target_device, dtype=torch.float32)
        t = torch.arange(seq_len, device=target_device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self._seq_len_cached = seq_len
        self._cos_fp16_cache = None
        self._sin_fp16_cache = None

    def _ensure_cache(self, min_len: Optional[int], device: Optional[torch.device]) -> None:
        target_device = device if device is not None else self.inv_freq.device
        exact_int = min_len if (type(min_len) is int and min_len > 0) else None
        if self.cos_cached is None or self.cos_cached.device != target_device:
            build_len = self.max_seq_len if exact_int is None else max(exact_int, self.max_seq_len)
            self._build_cache(build_len, device=target_device)
        elif exact_int is not None and exact_int > self._seq_len_cached:
            self._build_cache(max(exact_int, self.max_seq_len), device=target_device)

    def get_cos_sin(
        self,
        seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous `(L_cache, head_dim)` cos/sin tables suitable for SM75 CUDA kernels."""
        self._ensure_cache(seq_len, device)
        target_device = self.cos_cached.device

        if dtype == torch.float16:
            if (
                self._cos_fp16_cache is None
                or self._cos_fp16_cache.device != target_device
                or self._cos_fp16_cache.shape[0] != self.cos_cached.shape[0]
            ):
                self._cos_fp16_cache = self.cos_cached.to(dtype=torch.float16).contiguous()
                self._sin_fp16_cache = self.sin_cached.to(dtype=torch.float16).contiguous()
            return self._cos_fp16_cache, self._sin_fp16_cache

        return (
            self.cos_cached.to(dtype=dtype).contiguous(),
            self.sin_cached.to(dtype=dtype).contiguous(),
        )

    def forward(
        self,
        seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Alias of `get_cos_sin` returning 1D RoPE tables `(L_cache, head_dim)`."""
        return self.get_cos_sin(seq_len=seq_len, device=device, dtype=dtype)

    def apply(
        self,
        x: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        offset: Union[int, torch.Tensor] = 0,
    ) -> torch.Tensor:
        """
        Apply 1D rotary embedding in PyTorch (for Reference and SDPA baselines).

        Supported forms:
            - Packed THD `x: (Total_L, H, D)` with `positions: (Total_L,)`
            - Batched `x: (B, H, L, D)` with `positions: (B, L)` or `positions=None` (`offset` int or `(B,)`).
            - Sequence `x: (..., L, D)` with `positions=None` and integer/scalar `offset`.
        """
        if positions is not None:
            min_len = None
            if not _is_compiling() and positions.numel() > 0:
                min_len = int(positions.max().item()) + 1
            self._ensure_cache(min_len, x.device)
            pos = positions.to(device=self.cos_cached.device, dtype=torch.int64)
            if pos.dim() == 1:
                cos = self.cos_cached.index_select(0, pos)
                sin = self.sin_cached.index_select(0, pos)
                if x.dim() == 3:
                    cos = cos.unsqueeze(1)
                    sin = sin.unsqueeze(1)
                else:
                    while cos.dim() < x.dim():
                        cos = cos.unsqueeze(0)
                        sin = sin.unsqueeze(0)
            elif pos.dim() == 2:
                b_sz, l_sz = pos.shape
                cos = self.cos_cached.index_select(0, pos.reshape(-1)).view(b_sz, l_sz, self.head_dim)
                sin = self.sin_cached.index_select(0, pos.reshape(-1)).view(b_sz, l_sz, self.head_dim)
                if x.dim() == 4:
                    cos = cos.unsqueeze(1)
                    sin = sin.unsqueeze(1)
                else:
                    while cos.dim() < x.dim():
                        cos = cos.unsqueeze(0)
                        sin = sin.unsqueeze(0)
            else:
                raise ValueError(f"Expected 1D or 2D positions tensor, got shape {tuple(pos.shape)}")
        else:
            seq_len = x.shape[-2]
            if isinstance(offset, torch.Tensor):
                min_len = None
                if not _is_compiling() and offset.numel() > 0:
                    min_len = int(offset.max().item()) + (seq_len if type(seq_len) is int else 1)
                self._ensure_cache(min_len, x.device)
                off = offset.to(device=self.cos_cached.device, dtype=torch.int64)
                if off.dim() == 0 or (off.numel() == 1 and (x.dim() != 4 or off.shape[0] != x.shape[0])):
                    pos = off.reshape(()) + torch.arange(seq_len, device=off.device, dtype=torch.int64)
                    cos = self.cos_cached.index_select(0, pos)
                    sin = self.sin_cached.index_select(0, pos)
                    while cos.dim() < x.dim():
                        cos = cos.unsqueeze(0)
                        sin = sin.unsqueeze(0)
                elif off.dim() == 1:
                    b_sz = off.shape[0]
                    pos = off.view(b_sz, 1) + torch.arange(
                        seq_len, device=off.device, dtype=torch.int64
                    ).view(1, seq_len)
                    cos = self.cos_cached.index_select(0, pos.reshape(-1)).view(b_sz, seq_len, self.head_dim)
                    sin = self.sin_cached.index_select(0, pos.reshape(-1)).view(b_sz, seq_len, self.head_dim)
                    if x.dim() == 4:
                        cos = cos.unsqueeze(1)
                        sin = sin.unsqueeze(1)
                    else:
                        while cos.dim() < x.dim():
                            cos = cos.unsqueeze(0)
                            sin = sin.unsqueeze(0)
                else:
                    raise ValueError(f"Expected 0D or 1D offset tensor, got shape {tuple(off.shape)}")
            else:
                off_int = int(offset)
                needed = off_int + seq_len if type(seq_len) is int else None
                self._ensure_cache(needed, x.device)
                cos = self.cos_cached[off_int : off_int + seq_len]
                sin = self.sin_cached[off_int : off_int + seq_len]
                while cos.dim() < x.dim():
                    cos = cos.unsqueeze(0)
                    sin = sin.unsqueeze(0)

        cos_d = cos.to(dtype=x.dtype)
        sin_d = sin.to(dtype=x.dtype)
        return (x * cos_d) + (rotate_half(x) * sin_d)


class RoPE2D(nn.Module):
    """
    2D Non-Interleaved Rotary Positional Embedding (zero-overhead SM75 channel layout).

    Maps Y-axis frequencies to channel pairs `(0..D/4-1, D/2..3D/4-1)` and X-axis
    frequencies to `(D/4..D/2-1, 3D/4..D-1)` so existing `(d, d + D/2)` warp-shuffle
    rotations remain mathematically exact for 2D relative coordinates `(y_q - y_k, x_q - x_k)`.
    """

    def __init__(
        self,
        head_dim: int = 64,
        base: float = 10000.0,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 4 != 0:
            raise ValueError(f"RoPE2D requires positive head_dim divisible by 4, got {head_dim}")

        self.head_dim = int(head_dim)
        self.axis_dim = self.head_dim // 2
        self.base = float(base)

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.axis_dim, 2, dtype=torch.float32, device=device) / self.axis_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        coords: torch.Tensor,
        dtype: torch.dtype = torch.float16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute contiguous per-token 2D RoPE cos/sin tables from `(..., 2)` coordinates `(y, x)`.
        Supports both integer patch grid coordinates and fractional pooled centers (SRA / PatchMerging).
        """
        if coords.shape[-1] != 2:
            raise ValueError(f"Expected coords last dimension == 2 (y, x), got shape {tuple(coords.shape)}")

        inv_freq = (
            self.inv_freq
            if (self.inv_freq.device == coords.device and self.inv_freq.dtype == torch.float32)
            else self.inv_freq.to(device=coords.device, dtype=torch.float32)
        )

        if HAS_CUDA_EXT and self.head_dim == 64 and dtype == torch.float16 and coords.is_cuda:
            lead_shape = coords.shape[:-1]
            coords_2d = coords.to(dtype=torch.float32).reshape(-1, 2).contiguous()
            cos_2d, sin_2d = fused_rope2d_cos_sin(coords_2d, inv_freq)
            return cos_2d.view(*lead_shape, 64), sin_2d.view(*lead_shape, 64)

        coords_f = coords.to(dtype=torch.float32)
        freqs_y = coords_f[..., 0].unsqueeze(-1) * inv_freq
        freqs_x = coords_f[..., 1].unsqueeze(-1) * inv_freq
        freqs = torch.cat((freqs_y, freqs_x), dim=-1)
        cos_h = freqs.cos().to(dtype=dtype)
        sin_h = freqs.sin().to(dtype=dtype)
        return torch.cat((cos_h, cos_h), dim=-1).contiguous(), torch.cat((sin_h, sin_h), dim=-1).contiguous()

    def apply(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply precomputed per-token 2D RoPE tables in PyTorch (for Reference and SDPA baselines).

        Supports `x: (Total_L, H, D)` with `cos/sin: (Total_L, D)` and
        `x: (B, H, L, D)` with `cos/sin: (B, L, D)`.
        """
        if x.dim() == 3 and cos.dim() == 2:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        elif x.dim() == 4 and cos.dim() == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        else:
            while cos.dim() < x.dim():
                cos = cos.unsqueeze(0)
                sin = sin.unsqueeze(0)

        cos_d = cos.to(dtype=x.dtype)
        sin_d = sin.to(dtype=x.dtype)
        return (x * cos_d) + (rotate_half(x) * sin_d)


__all__ = [
    "rotate_half",
    "RoPE1D",
    "RoPE2D",
]
