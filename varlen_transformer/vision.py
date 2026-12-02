"""Pure-Sequence Hierarchical Vision modules: Z-order patchify, 2D Self/SRA Attention & Encoder."""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from varlen_transformer.attention_1d import _validate_gqa_dims
from varlen_transformer.ops import (
    _infer_max_seqlen,
    _preserve_symint,
    varlen_vision_self_gqa,
    varlen_vision_sra_gqa,
)
from varlen_transformer.rope import RoPE2D


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _grid_to_zorder(grid: torch.Tensor, block_align: int) -> torch.Tensor:
    """
    Reorder a 2D patch grid `(H_p, W_p, F)` into hierarchical Z-order macro-block sequence `(H_p*W_p, F)`.

    Every group of `4` contiguous tokens forms a `2x2` spatial tile, and every `R*R` (`R = 2^m <= block_align`)
    contiguous tokens forms an exact `RxR` spatial tile.
    """
    h_p, w_p, feat_dim = grid.shape
    if not _is_power_of_two(block_align):
        raise ValueError(f"block_align must be a power of 2, got {block_align}")
    if h_p % block_align != 0 or w_p % block_align != 0:
        raise ValueError(
            f"Patch grid ({h_p}, {w_p}) must be divisible by block_align={block_align}"
        )
    if block_align == 1:
        return grid.reshape(h_p * w_p, feat_dim).contiguous()

    k_bits = block_align.bit_length() - 1
    m_h = h_p // block_align
    m_w = w_p // block_align

    view_shape = (m_h,) + (2,) * k_bits + (m_w,) + (2,) * k_bits + (feat_dim,)
    perm = [0, k_bits + 1]
    for bit in range(k_bits):
        perm.append(1 + bit)
        perm.append(k_bits + 2 + bit)
    perm.append(2 * k_bits + 2)

    return grid.reshape(view_shape).permute(perm).reshape(h_p * w_p, feat_dim).contiguous()


def _zorder_to_grid(tokens: torch.Tensor, h_grid: int, w_grid: int, block_align: int) -> torch.Tensor:
    """Exact inverse of `_grid_to_zorder`: unpack `(h_grid * w_grid, F)` back into `(h_grid, w_grid, F)`."""
    feat_dim = tokens.shape[-1]
    if not _is_power_of_two(block_align):
        raise ValueError(f"block_align must be a power of 2, got {block_align}")
    if h_grid % block_align != 0 or w_grid % block_align != 0:
        raise ValueError(
            f"Target grid ({h_grid}, {w_grid}) must be divisible by block_align={block_align}"
        )
    if tokens.shape[0] != h_grid * w_grid:
        raise ValueError(
            f"Token count {tokens.shape[0]} does not match grid area {h_grid}x{w_grid}={h_grid * w_grid}"
        )
    if block_align == 1:
        return tokens.reshape(h_grid, w_grid, feat_dim).contiguous()

    k_bits = block_align.bit_length() - 1
    m_h = h_grid // block_align
    m_w = w_grid // block_align

    view_shape = (m_h, m_w) + (2,) * (2 * k_bits) + (feat_dim,)
    perm = (
        [0]
        + [2 + 2 * bit for bit in range(k_bits)]
        + [1]
        + [3 + 2 * bit for bit in range(k_bits)]
        + [2 + 2 * k_bits]
    )
    return tokens.reshape(view_shape).permute(perm).reshape(h_grid, w_grid, feat_dim).contiguous()


@dataclass
class PackedVisionBatch:
    """Container for packed multi-resolution Z-order Vision batches."""

    patches: torch.Tensor
    cu_seqlens: torch.Tensor
    coords: torch.Tensor
    max_seqlen: int
    patch_size: int
    block_align: int
    grid_shapes: List[Tuple[int, int]]
    orig_grid_shapes: List[Tuple[int, int]]
    orig_image_sizes: List[Tuple[int, int]]


def pack_images_zorder(
    images: Sequence[torch.Tensor],
    patch_size: int = 4,
    block_align: int = 8,
    dtype: Optional[torch.dtype] = None,
) -> PackedVisionBatch:
    """
    Pack a batch of variable-resolution rectangular `(C, H_i, W_i)` images into Z-order patch tokens.

    Each image is minimally zero-padded on bottom/right so its patch grid `(H_p, W_p)` is a multiple of
    `block_align = 2^K`, reordered via recursive `2x2` Z-order within `G x G` macro-blocks, and concatenated
    into `(Total_patch, P*P*C)` with exact float32 `(Total_patch, 2)` `(y, x)` coordinates.
    """
    if len(images) == 0:
        raise ValueError("images sequence must be non-empty")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if not _is_power_of_two(block_align):
        raise ValueError(f"block_align must be a power of 2, got {block_align}")

    first = images[0]
    if first.dim() != 3:
        raise ValueError(f"Each image must have shape (C, H, W), got {tuple(first.shape)}")
    channels = first.shape[0]
    device = first.device
    target_dtype = first.dtype if dtype is None else dtype

    patch_chunks: List[torch.Tensor] = []
    coord_chunks: List[torch.Tensor] = []
    seqlens: List[int] = [0]
    grid_shapes: List[Tuple[int, int]] = []
    orig_grid_shapes: List[Tuple[int, int]] = []
    orig_image_sizes: List[Tuple[int, int]] = []
    max_seqlen = 0

    for img in images:
        if img.dim() != 3 or img.shape[0] != channels:
            raise ValueError(
                f"Expected image shape ({channels}, H, W), got {tuple(img.shape)}"
            )
        if img.device != device:
            raise ValueError("All images in a batch must reside on the same device")

        _, h_img, w_img = img.shape
        h_p0 = (h_img + patch_size - 1) // patch_size
        w_p0 = (w_img + patch_size - 1) // patch_size
        h_p = max(block_align, ((h_p0 + block_align - 1) // block_align) * block_align)
        w_p = max(block_align, ((w_p0 + block_align - 1) // block_align) * block_align)

        pad_h = h_p * patch_size - h_img
        pad_w = w_p * patch_size - w_img
        img_padded = F.pad(img.to(dtype=target_dtype), (0, pad_w, 0, pad_h))

        # (C, H_p, P, W_p, P) -> (H_p, W_p, P*P*C)
        patch_grid = (
            img_padded.reshape(channels, h_p, patch_size, w_p, patch_size)
            .permute(1, 3, 2, 4, 0)
            .reshape(h_p, w_p, patch_size * patch_size * channels)
        )
        ys = torch.arange(h_p, device=device, dtype=torch.float32)
        xs = torch.arange(w_p, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coord_grid = torch.stack((grid_y, grid_x), dim=-1)

        z_patches = _grid_to_zorder(patch_grid, block_align)
        z_coords = _grid_to_zorder(coord_grid, block_align)

        n_tok = h_p * w_p
        patch_chunks.append(z_patches)
        coord_chunks.append(z_coords)
        seqlens.append(seqlens[-1] + n_tok)
        max_seqlen = max(max_seqlen, n_tok)
        grid_shapes.append((h_p, w_p))
        orig_grid_shapes.append((h_p0, w_p0))
        orig_image_sizes.append((int(h_img), int(w_img)))

    return PackedVisionBatch(
        patches=torch.cat(patch_chunks, dim=0).contiguous(),
        cu_seqlens=torch.tensor(seqlens, device=device, dtype=torch.int32),
        coords=torch.cat(coord_chunks, dim=0).contiguous(),
        max_seqlen=max_seqlen,
        patch_size=int(patch_size),
        block_align=int(block_align),
        grid_shapes=grid_shapes,
        orig_grid_shapes=orig_grid_shapes,
        orig_image_sizes=orig_image_sizes,
    )


def unpack_tokens_zorder(
    tokens: torch.Tensor,
    batch: PackedVisionBatch,
    downsample_factor: int = 1,
    crop_valid: bool = False,
) -> List[torch.Tensor]:
    """
    Restore per-image 2D feature grids `(H_stage, W_stage, D)` from packed Z-order sequence tokens.
    """
    if not _is_power_of_two(downsample_factor) or downsample_factor > batch.block_align:
        raise ValueError(
            f"downsample_factor ({downsample_factor}) must be a power of 2 <= batch.block_align ({batch.block_align})"
        )
    if tokens.dim() != 2:
        raise ValueError(f"Expected 2D packed tokens (Total_L, D), got {tuple(tokens.shape)}")

    eff_align = batch.block_align // downsample_factor
    area_div = downsample_factor * downsample_factor
    cu_list = batch.cu_seqlens.tolist()
    outputs: List[torch.Tensor] = []

    for idx, (h_p, w_p) in enumerate(batch.grid_shapes):
        start = cu_list[idx] // area_div
        end = cu_list[idx + 1] // area_div
        h_s = h_p // downsample_factor
        w_s = w_p // downsample_factor
        grid = _zorder_to_grid(tokens[start:end], h_s, w_s, eff_align)
        if crop_valid:
            h_p0, w_p0 = batch.orig_grid_shapes[idx]
            valid_h = (h_p0 + downsample_factor - 1) // downsample_factor
            valid_w = (w_p0 + downsample_factor - 1) // downsample_factor
            grid = grid[:valid_h, :valid_w].contiguous()
        outputs.append(grid)

    return outputs


class ZOrderPatchEmbed(nn.Module):
    """Bias-free linear patch projection followed by LayerNorm over packed `(Total_patch, P*P*C)` tokens."""

    def __init__(self, in_channels: int, d_model: int, patch_size: int = 4) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.patch_size = int(patch_size)
        self.patch_dim = self.patch_size * self.patch_size * self.in_channels

        self.proj = nn.Linear(self.patch_dim, self.d_model, bias=False)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(patches))


class ZOrderPatchMerging(nn.Module):
    """Hierarchical 2x2 Z-order patch merging (`4` contiguous tokens -> `1` downscaled token)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.norm = nn.LayerNorm(4 * self.in_dim)
        self.reduction = nn.Linear(4 * self.in_dim, self.out_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        coords: torch.Tensor,
        max_seqlen: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        if type(x.shape[0]) is int and x.shape[0] % 4 != 0:
            raise ValueError(f"Expected token count divisible by 4, got {x.shape[0]}")

        x_merged = self.reduction(self.norm(x.reshape(-1, 4 * self.in_dim)))
        cu_next = torch.div(cu_seqlens, 4, rounding_mode="floor").to(dtype=torch.int32)
        coords_next = coords.reshape(-1, 4, 2).mean(dim=1)
        if max_seqlen is None:
            max_next = _infer_max_seqlen(cu_next)
        else:
            max_next = _preserve_symint(max_seqlen) // 4
        return x_merged, cu_next, coords_next, max_next


class ZOrderSpatialReduction(nn.Module):
    """Pure-sequence linear spatial reduction (`R*R` contiguous Z-order tokens -> `1` KV token)."""

    def __init__(self, d_model: int, sr_ratio: int) -> None:
        super().__init__()
        if sr_ratio < 2 or not _is_power_of_two(sr_ratio):
            raise ValueError(f"sr_ratio must be a power of 2 >= 2, got {sr_ratio}")
        self.d_model = int(d_model)
        self.sr_ratio = int(sr_ratio)
        self.group_size = self.sr_ratio * self.sr_ratio

        self.reduction = nn.Linear(self.group_size * self.d_model, self.d_model, bias=False)
        self.norm = nn.LayerNorm(self.d_model)

    def reduce_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Project `group_size` contiguous Z-order tokens into one reduced-resolution token."""
        if type(x.shape[0]) is int and x.shape[0] % self.group_size != 0:
            raise ValueError(
                f"Expected token count divisible by {self.group_size}, got {x.shape[0]}"
            )
        return self.norm(self.reduction(x.reshape(-1, self.group_size * self.d_model)))

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        coords_q: torch.Tensor,
        max_seqlen_q: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        x_sr = self.reduce_tokens(x)
        cu_k = torch.div(cu_seqlens_q, self.group_size, rounding_mode="floor").to(dtype=torch.int32)
        coords_k = coords_q.reshape(-1, self.group_size, 2).mean(dim=1)
        if max_seqlen_q is None:
            max_k = _infer_max_seqlen(cu_k)
        else:
            max_k = _preserve_symint(max_seqlen_q) // self.group_size
        return x_sr, cu_k, coords_k, max_k


class VarlenVisionSelfAttention2D(nn.Module):
    """2D Bidirectional Self-Attention over packed Z-order tokens with Fused 2D RoPE (SM75)."""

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
        coords: Optional[torch.Tensor] = None,
        rope_2d: Optional[RoPE2D] = None,
        max_seqlen: Optional[int] = None,
        *,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if cos is None or sin is None:
            if coords is None or rope_2d is None:
                raise ValueError(
                    "Either precomputed `(cos, sin)` or both `(coords, rope_2d)` must be provided."
                )
            cos, sin = rope_2d(coords, dtype=x.dtype)
        return varlen_vision_self_gqa(
            x=x,
            w_qkv=self.qkv_proj.weight,
            w_out=self.out_proj.weight,
            cu_seqlens=cu_seqlens,
            cos=cos,
            sin=sin,
            max_seqlen=max_seqlen,
            h_q=self.num_heads_q,
            h_kv=self.num_heads_kv,
        )


class VarlenVisionSRAAttention2D(nn.Module):
    """2D Spatial-Reduction Attention over packed Z-order tokens with Fused 2D RoPE (SM75)."""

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
        coords: Optional[torch.Tensor] = None,
        rope_2d: Optional[RoPE2D] = None,
        max_seqlen: Optional[int] = None,
        *,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        max_seqlen_k: Optional[int] = None,
        cos_q: Optional[torch.Tensor] = None,
        sin_q: Optional[torch.Tensor] = None,
        cos_k: Optional[torch.Tensor] = None,
        sin_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            cu_seqlens_k is not None
            and cos_q is not None
            and sin_q is not None
            and cos_k is not None
            and sin_k is not None
        ):
            x_sr = self.sr.reduce_tokens(x)
            cu_k = cu_seqlens_k
            if max_seqlen_k is not None:
                max_k = _preserve_symint(max_seqlen_k)
            elif max_seqlen is not None:
                max_k = _preserve_symint(max_seqlen) // self.sr.group_size
            else:
                max_k = _infer_max_seqlen(cu_k)
        else:
            if coords is None or rope_2d is None:
                raise ValueError(
                    "Either precomputed `(cu_seqlens_k, cos_q, sin_q, cos_k, sin_k)` "
                    "or both `(coords, rope_2d)` must be provided."
                )
            x_sr, cu_k, coords_k, max_k = self.sr(x, cu_seqlens, coords, max_seqlen_q=max_seqlen)
            cos_q, sin_q = rope_2d(coords, dtype=x.dtype)
            cos_k, sin_k = rope_2d(coords_k, dtype=x.dtype)
        return varlen_vision_sra_gqa(
            x=x,
            x_sr=x_sr,
            w_q=self.q_proj.weight,
            w_kv=self.kv_proj.weight,
            w_out=self.out_proj.weight,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_k,
            cos_q=cos_q,
            sin_q=sin_q,
            cos_k=cos_k,
            sin_k=sin_k,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_k,
            h_q=self.num_heads_q,
            h_kv=self.num_heads_kv,
        )


class VarlenVisionBlock(nn.Module):
    """Pre-Norm Transformer block for 2D Z-order Vision sequences (Self or SRA + bias-free MLP)."""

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
            self.attn = VarlenVisionSRAAttention2D(
                d_model=d_model,
                num_heads_q=num_heads_q,
                num_heads_kv=num_heads_kv,
                sr_ratio=self.sr_ratio,
            )
        else:
            self.attn = VarlenVisionSelfAttention2D(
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
        coords: Optional[torch.Tensor] = None,
        rope_2d: Optional[RoPE2D] = None,
        max_seqlen: Optional[int] = None,
        *,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        max_seqlen_k: Optional[int] = None,
        cos_q: Optional[torch.Tensor] = None,
        sin_q: Optional[torch.Tensor] = None,
        cos_k: Optional[torch.Tensor] = None,
        sin_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.sr_ratio > 1:
            attn_out = self.attn(
                self.norm1(x),
                cu_seqlens,
                coords,
                rope_2d,
                max_seqlen=max_seqlen,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_k=max_seqlen_k,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
            )
        else:
            attn_out = self.attn(
                self.norm1(x),
                cu_seqlens,
                coords,
                rope_2d,
                max_seqlen=max_seqlen,
                cos=cos_q,
                sin=sin_q,
            )
        x = x + attn_out
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class VarlenHierarchicalVisionEncoder(nn.Module):
    """
    Pure-Sequence Hierarchical Vision Encoder combining Z-order Patchify, SRA/Self 2D Attention,
    Fused 2D RoPE, and 2x2 Z-order Patch Merging across arbitrary-resolution image batches.
    """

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
        if num_stages == 0:
            raise ValueError("stage_dims must be non-empty")
        if (
            len(stage_depths) != num_stages
            or len(stage_num_heads_q) != num_stages
            or len(stage_sr_ratios) != num_stages
        ):
            raise ValueError("stage_dims, stage_depths, stage_num_heads_q, stage_sr_ratios must have matching lengths")

        kv_heads = list(stage_num_heads_q if stage_num_heads_kv is None else stage_num_heads_kv)
        if len(kv_heads) != num_stages:
            raise ValueError("stage_num_heads_kv must have the same length as stage_dims")

        for s, sr in enumerate(stage_sr_ratios):
            if sr < 1 or not _is_power_of_two(sr):
                raise ValueError(f"stage_sr_ratios[{s}] must be a power of 2 >= 1, got {sr}")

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
                    VarlenVisionBlock(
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
        cu = cu_seqlens.contiguous()
        eff_max = _infer_max_seqlen(cu) if max_seqlen is None else _preserve_symint(max_seqlen)
        x = self.patch_embed(patches)
        cur_coords = coords

        num_stages = len(self.stages)
        for s, stage in enumerate(self.stages):
            cos_q, sin_q = self.rope_2d(cur_coords, dtype=x.dtype)
            sr_ratio = self.stage_sr_ratios[s]
            if sr_ratio > 1:
                group_size = sr_ratio * sr_ratio
                cu_k = torch.div(cu, group_size, rounding_mode="floor").to(dtype=torch.int32)
                coords_k = cur_coords.reshape(-1, group_size, 2).mean(dim=1)
                cos_k, sin_k = self.rope_2d(coords_k, dtype=x.dtype)
                max_k = eff_max // group_size
            else:
                cu_k = None
                max_k = None
                cos_k = None
                sin_k = None

            for block in stage:
                x = block(
                    x,
                    cu,
                    cur_coords,
                    self.rope_2d,
                    max_seqlen=eff_max,
                    cu_seqlens_k=cu_k,
                    max_seqlen_k=max_k,
                    cos_q=cos_q,
                    sin_q=sin_q,
                    cos_k=cos_k,
                    sin_k=sin_k,
                )
            if s < num_stages - 1:
                x, cu, cur_coords, eff_max = self.downsamples[s](
                    x, cu, cur_coords, max_seqlen=eff_max
                )

        x = self.final_norm(x)
        return x, cu, cur_coords

    def encode_batch(
        self,
        batch: PackedVisionBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if batch.patch_size != self.patch_size:
            raise ValueError(
                f"Batch patch_size ({batch.patch_size}) != encoder patch_size ({self.patch_size})"
            )
        if batch.block_align < self.required_block_align or batch.block_align % self.required_block_align != 0:
            raise ValueError(
                f"Batch block_align ({batch.block_align}) must be a multiple of encoder.required_block_align ({self.required_block_align})"
            )
        return self.forward(
            batch.patches,
            batch.cu_seqlens,
            batch.coords,
            max_seqlen=batch.max_seqlen,
        )


__all__ = [
    "PackedVisionBatch",
    "pack_images_zorder",
    "unpack_tokens_zorder",
    "ZOrderPatchEmbed",
    "ZOrderPatchMerging",
    "ZOrderSpatialReduction",
    "VarlenVisionSelfAttention2D",
    "VarlenVisionSRAAttention2D",
    "VarlenVisionBlock",
    "VarlenHierarchicalVisionEncoder",
]
