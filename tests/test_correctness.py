"""Numerical correctness suite comparing Varlen Attention CUDA kernels & modules vs Ref* / SDPA*."""

import argparse
import os
import sys
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from tests.utils import (
    check_allclose,
    pack_varlen_tensor,
    seed_everything,
    unpack_varlen_tensor,
)
from varlen_transformer import (
    HAS_CUDA_EXT,
    RefCausalDecoderAttention1D,
    RefCrossAttention1D,
    RefHierarchicalVisionEncoder,
    RefSelfAttention1D,
    RefVisionBlock,
    RefVisionSRAAttention2D,
    RefVisionSelfAttention2D,
    RoPE1D,
    RoPE2D,
    SDPACausalDecoderAttention1D,
    SDPACrossAttention1D,
    SDPAHierarchicalVisionEncoder,
    SDPASelfAttention1D,
    SDPAVisionBlock,
    SDPAVisionSRAAttention2D,
    SDPAVisionSelfAttention2D,
    VarlenCausalDecoderAttention1D,
    VarlenCrossAttention1D,
    VarlenHierarchicalVisionEncoder,
    VarlenKVCache,
    VarlenSelfAttention1D,
    VarlenVisionBlock,
    VarlenVisionSRAAttention2D,
    VarlenVisionSelfAttention2D,
    ZOrderPatchMerging,
    ZOrderSpatialReduction,
    build_sdpa_padding_mask,
    fused_mha_varlen_bwd,
    fused_mha_varlen_decode,
    fused_mha_varlen_fwd,
    fused_mha_varlen_rope2d_bwd,
    fused_mha_varlen_rope2d_fwd,
    fused_rope2d_cos_sin,
    pack_images_zorder,
    paged_kv_append,
    prefill_to_paged_kv,
    unpack_tokens_zorder,
    varlen_attention_2d_ref,
    varlen_attention_ref,
    varlen_decode_ref,
    varlen_flash_attention,
    varlen_flash_attention_2d,
    varlen_flash_decode,
)
from varlen_transformer import _C as _C_ext


def _make_cu_seqlens(lengths: Sequence[int], device: torch.device) -> Tuple[torch.Tensor, int]:
    lens_t = torch.tensor(list(lengths), dtype=torch.int32, device=device)
    cu = torch.zeros((len(lengths) + 1,), dtype=torch.int32, device=device)
    if len(lengths) > 0:
        torch.cumsum(lens_t, dim=0, out=cu[1:])
    max_len = max(lengths) if lengths else 0
    return cu, max_len


def _require_gpu_and_ext() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run varlen_transformer correctness tests.")
    if not HAS_CUDA_EXT:
        raise RuntimeError(
            "varlen_transformer._C extension is not compiled. "
            "Run `FORCE_REBUILD=1 pip install -e . --no-build-isolation`."
        )
    return torch.device("cuda")


def _assert_no_bias(mod: nn.Module, label: str) -> bool:
    for name, sub in mod.named_modules():
        if isinstance(sub, nn.Linear) and sub.bias is not None:
            print(f"[FAIL] {label}.{name} unexpectedly has bias=True")
            return False
    return True


def _check_module_grads(
    prefix: str,
    actual_mod: nn.Module,
    ref_mod: nn.Module,
    atol: float = 5e-2,
    rtol: float = 5e-2,
) -> bool:
    passed = True
    actual_params = dict(actual_mod.named_parameters())
    ref_params = dict(ref_mod.named_parameters())
    if list(actual_params.keys()) != list(ref_params.keys()):
        print(f"[FAIL] {prefix} state_dict param key mismatch!")
        return False

    for name, p_act in actual_params.items():
        p_ref = ref_params[name]
        if p_act.grad is None or p_ref.grad is None:
            print(f"[FAIL] {prefix}.{name}.grad missing (act={p_act.grad is not None}, ref={p_ref.grad is not None})")
            passed = False
            continue
        if not (torch.isfinite(p_act.grad).all().item() and torch.isfinite(p_ref.grad).all().item()):
            print(f"[FAIL] {prefix}.{name}.grad contains non-finite values")
            passed = False
            continue
        passed &= check_allclose(f"{prefix}.{name}.grad", p_act.grad, p_ref.grad, atol=atol, rtol=rtol)[0]
    return passed


def _check_grad_cosine_rel(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    min_cos: float = 0.995,
    max_rel_l2: float = 5e-2,
) -> bool:
    a = actual.detach().float().reshape(-1)
    e = expected.detach().float().reshape(-1)
    finite_ok = bool(torch.isfinite(a).all().item() and torch.isfinite(e).all().item())
    e_norm = float(e.norm().item())
    a_norm = float(a.norm().item())
    if e_norm < 1e-6 and a_norm < 1e-6:
        cos_sim = 1.0
        rel_l2 = 0.0
    else:
        cos_sim = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
        rel_l2 = float((a - e).norm().item() / max(e_norm, 1e-6))
    ok = finite_ok and (cos_sim >= min_cos) and (rel_l2 <= max_rel_l2)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name:<36} cos_sim={cos_sim:.6f}  rel_l2={rel_l2:.6f}")
    return ok


def _pad_2d_vision_tensors(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    coords: torch.Tensor,
    max_seqlen: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(dtype=torch.int32)
    x_pad = unpack_varlen_tensor(x, cu_seqlens, max_seqlen)
    coords_pad = unpack_varlen_tensor(coords, cu_seqlens, max_seqlen)
    return x_pad, coords_pad, seqlens


# =========================================================================================
# Group 1: RoPE1D / RoPE2D & Core 2D CUDA Kernels
# =========================================================================================

def test_rope_and_2d_kernels(quick: bool = False, device: Optional[torch.device] = None) -> bool:
    """Test standalone RoPE1D, RoPE2D, and core 2D CUDA kernels (`fused_mha_varlen_rope2d_*`)."""
    print("\n" + "=" * 84)
    print("1. Testing RoPE1D, RoPE2D & Core 2D RoPE CUDA Kernels vs Reference")
    print("=" * 84)
    dev = device or _require_gpu_and_ext()
    head_dim = 64
    all_passed = True

    # --- 1A. RoPE1D Standalone ---
    rope1 = RoPE1D(head_dim=head_dim, max_seq_len=256, device=dev)
    c1, s1 = rope1.get_cos_sin(seq_len=128, device=dev, dtype=torch.float32)
    unit1 = c1 * c1 + s1 * s1
    all_passed &= (c1.shape[0] >= 128 and c1.shape[1] == head_dim)
    all_passed &= check_allclose("rope1d.unit_norm", unit1, torch.ones_like(unit1), atol=1e-5, rtol=1e-5)[0]

    # Relative 1D invariance in float32
    q_u = torch.randn((1, 4, 2, head_dim), device=dev, dtype=torch.float32)
    k_u = torch.randn((1, 4, 2, head_dim), device=dev, dtype=torch.float32)
    pos_a = torch.tensor([[3, 19]], device=dev, dtype=torch.int64)
    pos_b = pos_a + 47
    q_ra = rope1.apply(q_u, positions=pos_a)
    k_ra = rope1.apply(k_u, positions=pos_a)
    q_rb = rope1.apply(q_u, positions=pos_b)
    k_rb = rope1.apply(k_u, positions=pos_b)
    dot_a = (q_ra[:, :, 0:1] * k_ra[:, :, 1:2]).sum(dim=-1)
    dot_b = (q_rb[:, :, 0:1] * k_rb[:, :, 1:2]).sum(dim=-1)
    all_passed &= check_allclose("rope1d.rel_pos_invariance", dot_a, dot_b, atol=1e-4, rtol=1e-4)[0]

    # Apply parity across THD positions vs batched offsets
    cu_r, max_r = _make_cu_seqlens([5, 9], dev)
    x_bat = torch.randn((2, 4, 9, head_dim), device=dev, dtype=torch.float16)
    offs = torch.tensor([10, 23], device=dev, dtype=torch.int64)
    y_bat = rope1.apply(x_bat, offset=offs)
    pos_thd = torch.cat(
        [
            offs[0] + torch.arange(5, device=dev, dtype=torch.int64),
            offs[1] + torch.arange(9, device=dev, dtype=torch.int64),
        ]
    )
    x_thd = torch.cat([x_bat[0, :, :5].transpose(0, 1), x_bat[1, :, :9].transpose(0, 1)], dim=0)
    y_thd = rope1.apply(x_thd, positions=pos_thd)
    y_bat_packed = torch.cat([y_bat[0, :, :5].transpose(0, 1), y_bat[1, :, :9].transpose(0, 1)], dim=0)
    all_passed &= check_allclose("rope1d.thd_vs_batched_apply", y_thd, y_bat_packed, atol=1e-3, rtol=1e-3)[0]

    # --- 1B. RoPE2D Standalone ---
    rope2 = RoPE2D(head_dim=head_dim, base=10000.0, device=dev)
    coords_demo = torch.tensor([[0.0, 0.0], [3.0, 7.0], [12.5, 4.25]], device=dev, dtype=torch.float32)
    c2, s2 = rope2(coords_demo, dtype=torch.float32)
    layout_ok = bool(
        torch.allclose(c2[:, 0:16], c2[:, 32:48], atol=1e-6)
        and torch.allclose(c2[:, 16:32], c2[:, 48:64], atol=1e-6)
        and torch.allclose(s2[:, 0:16], s2[:, 32:48], atol=1e-6)
        and torch.allclose(s2[:, 16:32], s2[:, 48:64], atol=1e-6)
    )
    print(f"[{'PASS' if layout_ok else 'FAIL'}] rope2d.channel_layout                ok={layout_ok}")
    all_passed &= layout_ok

    # 2D translation invariance (integer + fractional coordinates)
    coords_q = torch.tensor([[1.5, 2.25], [8.0, 3.5]], device=dev, dtype=torch.float32)
    coords_k = torch.tensor([[4.0, 7.75], [2.5, 1.0]], device=dev, dtype=torch.float32)
    shift = torch.tensor([11.5, -3.25], device=dev, dtype=torch.float32)
    cq0, sq0 = rope2(coords_q, dtype=torch.float32)
    ck0, sk0 = rope2(coords_k, dtype=torch.float32)
    cq1, sq1 = rope2(coords_q + shift, dtype=torch.float32)
    ck1, sk1 = rope2(coords_k + shift, dtype=torch.float32)
    q_2d = torch.randn((2, 4, head_dim), device=dev, dtype=torch.float32)
    k_2d = torch.randn((2, 4, head_dim), device=dev, dtype=torch.float32)
    dot2_0 = torch.einsum("qhd,khd->qkh", rope2.apply(q_2d, cq0, sq0), rope2.apply(k_2d, ck0, sk0))
    dot2_1 = torch.einsum("qhd,khd->qkh", rope2.apply(q_2d, cq1, sq1), rope2.apply(k_2d, ck1, sk1))
    all_passed &= check_allclose("rope2d.translation_invariance", dot2_0, dot2_1, atol=1e-4, rtol=1e-4)[0]

    # CUDA fused_rope2d_cos_sin FP16 parity (1D packed, 3D batched, fractional, empty)
    def _rope2d_ref_fp32(coords_t: torch.Tensor, inv_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c_f = coords_t.float()
        f_f = inv_f.float()
        fy = c_f[..., 0:1] * f_f
        fx = c_f[..., 1:2] * f_f
        fr = torch.cat((fy, fx), dim=-1)
        emb = torch.cat((fr, fr), dim=-1)
        return emb.cos().half(), emb.sin().half()

    for r_tag, c_shape in [("odd_17", (17, 2)), ("large_1025", (1025, 2)), ("batched_3x25", (3, 25, 2))]:
        coords_t = (torch.rand(c_shape, device=dev, dtype=torch.float32) - 0.25) * 64.0
        c_act, s_act = rope2(coords_t, dtype=torch.float16)
        c_ref, s_ref = _rope2d_ref_fp32(coords_t, rope2.inv_freq)
        all_passed &= check_allclose(f"rope2d.cuda_{r_tag}_cos", c_act, c_ref, atol=2e-3, rtol=2e-3)[0]
        all_passed &= check_allclose(f"rope2d.cuda_{r_tag}_sin", s_act, s_ref, atol=2e-3, rtol=2e-3)[0]
        if coords_t.dim() == 2:
            c_dir, s_dir = fused_rope2d_cos_sin(coords_t, rope2.inv_freq)
            all_passed &= bool(torch.equal(c_act, c_dir) and torch.equal(s_act, s_dir))

    coords_emp = torch.empty((0, 2), device=dev, dtype=torch.float32)
    c_emp, s_emp = rope2(coords_emp, dtype=torch.float16)
    all_passed &= (c_emp.shape == (0, head_dim)) and (s_emp.shape == (0, head_dim))

    # --- 1C. Core 2D RoPE CUDA Kernels ---
    if quick:
        cases_2d = [
            ("2d_self_gqa", [17, 64, 129], [17, 64, 129], 8, 2, False),
            ("2d_sra_gqa", [64, 256, 16], [16, 64, 4], 8, 2, False),
        ]
    else:
        cases_2d = [
            ("2d_self_odd_gqa", [1, 17, 63, 64, 65, 129], [1, 17, 63, 64, 65, 129], 8, 2, False),
            ("2d_self_mha", [15, 64, 127], [15, 64, 127], 8, 8, False),
            ("2d_self_causal", [17, 64, 129], [17, 64, 129], 8, 2, True),
            ("2d_sra_gqa_8_2", [64, 256, 16], [16, 64, 4], 8, 2, False),
            ("2d_sra_gqa_8_1", [32, 128], [8, 32], 8, 1, False),
        ]

    for name, q_lens, k_lens, h_q, h_kv, is_causal in cases_2d:
        cu_q, max_q = _make_cu_seqlens(q_lens, dev)
        cu_k, max_k = _make_cu_seqlens(k_lens, dev)
        total_lq = int(cu_q[-1].item())
        total_lk = int(cu_k[-1].item())

        q = torch.randn((total_lq, h_q, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
        k = torch.randn((total_lk, h_kv, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
        v = torch.randn((total_lk, h_kv, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
        go = torch.randn_like(q) * 0.25

        coords_q = torch.rand((total_lq, 2), device=dev, dtype=torch.float32) * 32.0
        coords_k = coords_q if q_lens == k_lens else torch.rand((total_lk, 2), device=dev, dtype=torch.float32) * 32.0
        cos_q, sin_q = rope2(coords_q, dtype=torch.float16)
        cos_k, sin_k = (cos_q, sin_q) if q_lens == k_lens else rope2(coords_k, dtype=torch.float16)

        with torch.no_grad():
            o_raw, lse_raw = fused_mha_varlen_rope2d_fwd(
                q.detach(), k.detach(), v.detach(), cu_q, cu_k, max_q, cos_q, sin_q, cos_k, sin_k, is_causal=is_causal
            )
            dq_raw, dk_raw, dv_raw = fused_mha_varlen_rope2d_bwd(
                go, q.detach(), k.detach(), v.detach(), o_raw, lse_raw,
                cu_q, cu_k, max_k, cos_q, sin_q, cos_k, sin_k, is_causal=is_causal,
            )

        o_ag = varlen_flash_attention_2d(
            q, k, v, cu_q, cos_q, sin_q,
            cu_seqlens_k=cu_k, cos_k=cos_k, sin_k=sin_k,
            max_seqlen_q=max_q, max_seqlen_k=max_k, is_causal=is_causal,
        )
        o_ag.backward(go)

        q_ref = q.detach().clone().requires_grad_(True)
        k_ref = k.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)
        o_ref, lse_ref = varlen_attention_2d_ref(
            q_ref, k_ref, v_ref, cu_q, cos_q, sin_q, cu_seqlens_k=cu_k, cos_k=cos_k, sin_k=sin_k, is_causal=is_causal
        )
        o_ref.backward(go)

        print(f"\n-- Case [{name}] q_lens={q_lens}, k_lens={k_lens}, H=({h_q},{h_kv}), causal={is_causal} --")
        all_passed &= check_allclose(f"{name}.fwd_o", o_raw, o_ref, atol=2e-2, rtol=2e-2)[0]
        all_passed &= check_allclose(f"{name}.fwd_lse", lse_raw, lse_ref, atol=1e-2, rtol=1e-2)[0]
        all_passed &= check_allclose(f"{name}.bwd_dq", q.grad, q_ref.grad, atol=5e-2, rtol=5e-2)[0]
        all_passed &= check_allclose(f"{name}.bwd_dk", k.grad, k_ref.grad, atol=5e-2, rtol=5e-2)[0]
        all_passed &= check_allclose(f"{name}.bwd_dv", v.grad, v_ref.grad, atol=5e-2, rtol=5e-2)[0]
        all_passed &= check_allclose(f"{name}.raw_vs_auto_dq", dq_raw, q.grad, atol=1e-4, rtol=1e-4)[0]
        all_passed &= check_allclose(f"{name}.raw_vs_auto_dk", dk_raw, k.grad, atol=1e-4, rtol=1e-4)[0]
        all_passed &= check_allclose(f"{name}.raw_vs_auto_dv", dv_raw, v.grad, atol=1e-4, rtol=1e-4)[0]

    # Strided zero-copy QKV + edge zero-len + empty batch on varlen_flash_attention_2d
    cu_s, max_s = _make_cu_seqlens([16, 65], dev)
    tot_s = int(cu_s[-1].item())
    qkv_s = torch.randn((tot_s, 12, head_dim), device=dev, dtype=torch.float16)
    qs, ks, vs = qkv_s[:, :8, :], qkv_s[:, 8:10, :], qkv_s[:, 10:, :]
    cs, ss = rope2(torch.rand((tot_s, 2), device=dev, dtype=torch.float32) * 16.0, dtype=torch.float16)
    with torch.no_grad():
        os_2d = varlen_flash_attention_2d(qs, ks, vs, cu_s, cs, ss, max_seqlen_q=max_s, max_seqlen_k=max_s)
        os_ref, _ = varlen_attention_2d_ref(qs.contiguous(), ks.contiguous(), vs.contiguous(), cu_s, cs, ss)
    all_passed &= check_allclose("2d_strided_qkv.fwd", os_2d, os_ref, atol=2e-2, rtol=2e-2)[0]

    cu_ez, max_ez = _make_cu_seqlens([0, 16, 0, 32], dev)
    tot_ez = int(cu_ez[-1].item())
    qe = torch.randn((tot_ez, 8, head_dim), device=dev, dtype=torch.float16)
    ke = torch.randn((tot_ez, 2, head_dim), device=dev, dtype=torch.float16)
    ve = torch.randn((tot_ez, 2, head_dim), device=dev, dtype=torch.float16)
    ce, se = rope2(torch.rand((tot_ez, 2), device=dev, dtype=torch.float32) * 8.0, dtype=torch.float16)
    with torch.no_grad():
        oe_z = varlen_flash_attention_2d(qe, ke, ve, cu_ez, ce, se, max_seqlen_q=max_ez, max_seqlen_k=max_ez)
        oe_ref, _ = varlen_attention_2d_ref(qe, ke, ve, cu_ez, ce, se)
    all_passed &= check_allclose("2d_edge_zero_seq.fwd", oe_z, oe_ref, atol=2e-2, rtol=2e-2)[0]

    cu_emp = torch.zeros((1,), dtype=torch.int32, device=dev)
    o_emp = varlen_flash_attention_2d(
        torch.empty((0, 8, head_dim), device=dev, dtype=torch.float16),
        torch.empty((0, 2, head_dim), device=dev, dtype=torch.float16),
        torch.empty((0, 2, head_dim), device=dev, dtype=torch.float16),
        cu_emp,
        torch.empty((0, head_dim), device=dev, dtype=torch.float16),
        torch.empty((0, head_dim), device=dev, dtype=torch.float16),
    )
    emp_ok = o_emp.shape == (0, 8, head_dim)
    print(f"[{'PASS' if emp_ok else 'FAIL'}] 2d_empty_batch.shape                shape={tuple(o_emp.shape)}")
    all_passed &= emp_ok
    return all_passed


# =========================================================================================
# Group 2: Z-Order Vision Packing, Unpacking & Downsampling
# =========================================================================================

def test_zorder_vision_ops(quick: bool = False, device: Optional[torch.device] = None) -> bool:
    """Test Z-order multi-resolution packing, tile locality, ZOrderPatchMerging & ZOrderSpatialReduction."""
    del quick
    print("\n" + "=" * 84)
    print("2. Testing Z-Order Packing, Unpacking, PatchMerging & Linear SpatialReduction")
    print("=" * 84)
    dev = device or _require_gpu_and_ext()
    all_passed = True

    shapes = [(3, 29, 43), (3, 64, 32), (3, 100, 75), (3, 13, 19)]
    images = [torch.randn(s, device=dev, dtype=torch.float16) for s in shapes]
    batch = pack_images_zorder(images, patch_size=4, block_align=8)

    total_expected = sum(hp * wp for hp, wp in batch.grid_shapes)
    meta_ok = (
        batch.patches.shape == (total_expected, 48)
        and batch.coords.shape == (total_expected, 2)
        and batch.coords.dtype == torch.float32
        and batch.cu_seqlens.dtype == torch.int32
    )
    print(f"[{'PASS' if meta_ok else 'FAIL'}] zorder_pack.metadata                shape={tuple(batch.patches.shape)}")
    all_passed &= meta_ok

    # Unpack round-trip (padded & cropped)
    unpacked_full = unpack_tokens_zorder(batch.patches, batch, downsample_factor=1, crop_valid=False)
    unpacked_crop = unpack_tokens_zorder(batch.patches, batch, downsample_factor=1, crop_valid=True)

    for idx, (img, (hp, wp), (hp0, wp0)) in enumerate(zip(images, batch.grid_shapes, batch.orig_grid_shapes)):
        pad_h = hp * 4 - img.shape[1]
        pad_w = wp * 4 - img.shape[2]
        img_pad = F.pad(img, (0, pad_w, 0, pad_h))
        ref_grid = img_pad.reshape(3, hp, 4, wp, 4).permute(1, 3, 2, 4, 0).reshape(hp, wp, 48)
        all_passed &= check_allclose(f"zorder_roundtrip.img_{idx}", unpacked_full[idx], ref_grid, atol=0.0, rtol=0.0)[0]
        crop_ok = unpacked_crop[idx].shape == (hp0, wp0, 48) and bool(
            torch.equal(unpacked_crop[idx], ref_grid[:hp0, :wp0])
        )
        print(f"[{'PASS' if crop_ok else 'FAIL'}] zorder_crop_valid.img_{idx}           shape={tuple(unpacked_crop[idx].shape)}")
        all_passed &= crop_ok

    # Verify exact Z-order spatial tile locality for R in (2, 4, 8)
    cu_list = batch.cu_seqlens.tolist()
    loc_ok = True
    for r in (2, 4, 8):
        g = r * r
        for i in range(len(images)):
            tiles = batch.coords[cu_list[i] : cu_list[i + 1]].reshape(-1, g, 2)
            span_y = (tiles[..., 0].max(dim=1).values - tiles[..., 0].min(dim=1).values == float(r - 1)).all()
            span_x = (tiles[..., 1].max(dim=1).values - tiles[..., 1].min(dim=1).values == float(r - 1)).all()
            if not (bool(span_y.item()) and bool(span_x.item())):
                loc_ok = False
    print(f"[{'PASS' if loc_ok else 'FAIL'}] zorder_locality_R_2_4_8            ok={loc_ok}")
    all_passed &= loc_ok

    # ZOrderPatchMerging
    d_model = 64
    x_feat = torch.randn((total_expected, d_model), device=dev, dtype=torch.float16)
    pm = ZOrderPatchMerging(d_model, d_model * 2).to(device=dev, dtype=torch.float16)
    all_passed &= _assert_no_bias(pm, "ZOrderPatchMerging")
    x_m, cu_m, coords_m, max_m = pm(x_feat, batch.cu_seqlens, batch.coords, max_seqlen=batch.max_seqlen)
    pm_ok = (
        x_m.shape == (total_expected // 4, d_model * 2)
        and torch.equal(cu_m, torch.div(batch.cu_seqlens, 4, rounding_mode="floor").to(torch.int32))
        and max_m == batch.max_seqlen // 4
    )
    coords_m_grids = unpack_tokens_zorder(coords_m, batch, downsample_factor=2, crop_valid=False)
    for g in coords_m_grids:
        dy = (g[1:, :, 0] - g[:-1, :, 0] > 0).all()
        dx = (g[:, 1:, 1] - g[:, :-1, 1] > 0).all()
        pm_ok &= bool(dy.item()) and bool(dx.item())
    print(f"[{'PASS' if pm_ok else 'FAIL'}] zorder_patch_merging.2x2_grid       ok={pm_ok}")
    all_passed &= pm_ok

    # ZOrderSpatialReduction (linear-only, no bias, no mode attr)
    for sr_ratio in (2, 4, 8):
        sra_red = ZOrderSpatialReduction(d_model, sr_ratio=sr_ratio).to(device=dev, dtype=torch.float16)
        all_passed &= _assert_no_bias(sra_red, f"ZOrderSpatialReduction(sr={sr_ratio})")
        linear_only_ok = not hasattr(sra_red, "mode")
        x_sr, cu_k, coords_k, max_k = sra_red(x_feat, batch.cu_seqlens, batch.coords, max_seqlen_q=batch.max_seqlen)
        g = sr_ratio * sr_ratio
        expected_ck = batch.coords.reshape(-1, g, 2).mean(dim=1)
        sr_ok = (
            linear_only_ok
            and x_sr.shape == (total_expected // g, d_model)
            and torch.equal(cu_k, torch.div(batch.cu_seqlens, g, rounding_mode="floor").to(torch.int32))
            and max_k == batch.max_seqlen // g
            and torch.allclose(coords_k, expected_ck, atol=1e-6)
        )
        print(f"[{'PASS' if sr_ok else 'FAIL'}] zorder_spatial_reduction.sr_{sr_ratio}       ok={sr_ok}")
        all_passed &= sr_ok

    return all_passed


# =========================================================================================
# Group 3: Core 1D Kernels & VarlenSelfAttention1D
# =========================================================================================

def test_1d_core_and_self_attention(quick: bool = False, device: Optional[torch.device] = None) -> bool:
    """Test core 1D kernels and `VarlenSelfAttention1D` vs `RefSelfAttention1D` & `SDPASelfAttention1D`."""
    print("\n" + "=" * 84)
    print("3. Testing Core 1D Kernels & VarlenSelfAttention1D vs RefSelfAttention1D / SDPA")
    print("=" * 84)
    dev = device or _require_gpu_and_ext()
    head_dim = 64
    all_passed = True

    if quick:
        kernel_cases = [
            ("1d_gqa_causal_rope", [1, 17, 65, 129], [1, 17, 65, 129], 8, 2, True, True, [0, 5, 12, 3]),
            ("1d_mha_noncausal_norope", [15, 64, 127], [15, 64, 127], 8, 8, False, False, None),
            ("1d_cross_rope_off", [19, 70], [45, 130], 8, 2, False, True, [4, 11]),
        ]
    else:
        kernel_cases = [
            ("1d_mha_causal_rope_odd", [1, 17, 63, 64, 65, 129], [1, 17, 63, 64, 65, 129], 8, 8, True, True, None),
            ("1d_gqa_8_2_causal_off", [1, 17, 63, 64, 65, 127, 257], [1, 17, 63, 64, 65, 127, 257], 8, 2, True, True, [0, 3, 17, 5, 29, 8, 13]),
            ("1d_gqa_16_4_noncausal", [31, 64, 128, 193], [31, 64, 128, 193], 16, 4, False, True, [7, 0, 15, 3]),
            ("1d_gqa_8_1_causal_norope", [9, 64, 130], [9, 64, 130], 8, 1, True, False, None),
            ("1d_cross_rope_off", [19, 65, 3], [80, 129, 33], 8, 2, False, True, [0, 11, 6]),
            ("1d_cross_norope", [32, 77], [16, 129], 8, 4, False, False, None),
        ]

    for name, q_lens, k_lens, h_q, h_kv, is_causal, use_rope, offset_list in kernel_cases:
        cu_q, max_q = _make_cu_seqlens(q_lens, dev)
        cu_k, max_k = _make_cu_seqlens(k_lens, dev)
        total_lq = int(cu_q[-1].item())
        total_lk = int(cu_k[-1].item())

        q = torch.randn((total_lq, h_q, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
        k = torch.randn((total_lk, h_kv, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
        v = torch.randn((total_lk, h_kv, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
        grad_o = torch.randn_like(q) * 0.25

        offsets = torch.tensor(offset_list, dtype=torch.int32, device=dev) if offset_list is not None else None
        cos = sin = None
        if use_rope:
            max_off = max(offset_list) if offset_list is not None else 0
            rope = RoPE1D(head_dim, max_seq_len=max(max_q, max_k) + max_off + 64, device=dev)
            cos, sin = rope.get_cos_sin(device=dev, dtype=torch.float16)

        with torch.no_grad():
            o_raw, lse_raw = fused_mha_varlen_fwd(
                q.detach(), k.detach(), v.detach(), cu_q, cu_k, max_q,
                cos=cos, sin=sin, is_causal=is_causal, offsets=offsets,
            )
            dq_raw, dk_raw, dv_raw = fused_mha_varlen_bwd(
                grad_o, q.detach(), k.detach(), v.detach(), o_raw, lse_raw,
                cu_q, cu_k, offsets, max_k, cos=cos, sin=sin, is_causal=is_causal,
            )

        o_auto = varlen_flash_attention(
            q, k, v, cu_q, cu_k, max_q, max_k, cos=cos, sin=sin, is_causal=is_causal, offsets=offsets
        )
        o_auto.backward(grad_o)

        q_ref = q.detach().clone().requires_grad_(True)
        k_ref = k.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)
        o_ref, lse_ref = varlen_attention_ref(
            q_ref, k_ref, v_ref, cu_q, cu_k, cos=cos, sin=sin, is_causal=is_causal, offsets=offsets
        )
        o_ref.backward(grad_o)

        all_passed &= check_allclose(f"{name}.fwd_o", o_raw, o_ref, atol=1.5e-2, rtol=1.5e-2)[0]
        all_passed &= check_allclose(f"{name}.fwd_lse", lse_raw, lse_ref, atol=1e-2, rtol=1e-2)[0]
        all_passed &= check_allclose(f"{name}.bwd_dq", q.grad, q_ref.grad, atol=2.5e-2, rtol=2.5e-2)[0]
        all_passed &= check_allclose(f"{name}.bwd_dk", k.grad, k_ref.grad, atol=2.5e-2, rtol=2.5e-2)[0]
        all_passed &= check_allclose(f"{name}.bwd_dv", v.grad, v_ref.grad, atol=2e-2, rtol=2e-2)[0]
        all_passed &= check_allclose(f"{name}.raw_vs_auto_dq", dq_raw, q.grad, atol=1e-4, rtol=1e-4)[0]
        all_passed &= check_allclose(f"{name}.raw_vs_auto_dk", dk_raw, k.grad, atol=1e-4, rtol=1e-4)[0]
        all_passed &= check_allclose(f"{name}.raw_vs_auto_dv", dv_raw, v.grad, atol=1e-4, rtol=1e-4)[0]

    # Strided QKV + edge zero-len + empty batch for 1D kernels
    cu_s, max_s = _make_cu_seqlens([19, 65, 130], dev)
    tot_s = int(cu_s[-1].item())
    qkv_s = torch.randn((tot_s, 12, head_dim), device=dev, dtype=torch.float16)
    qs, ks, vs = qkv_s[:, :8, :], qkv_s[:, 8:10, :], qkv_s[:, 10:, :]
    go_s = torch.randn((tot_s, 8, head_dim), device=dev, dtype=torch.float16) * 0.25
    rope_s = RoPE1D(head_dim, max_seq_len=max_s + 32, device=dev)
    cos_s, sin_s = rope_s.get_cos_sin(device=dev, dtype=torch.float16)
    with torch.no_grad():
        os_r, lses_r = fused_mha_varlen_fwd(qs, ks, vs, cu_s, cu_s, max_s, cos=cos_s, sin=sin_s, is_causal=True)
        dqs_r, dks_r, dvs_r = fused_mha_varlen_bwd(
            go_s, qs, ks, vs, os_r, lses_r, cu_s, cu_s, None, max_s, cos=cos_s, sin=sin_s, is_causal=True
        )
    qs_ref = qs.contiguous().detach().requires_grad_(True)
    ks_ref = ks.contiguous().detach().requires_grad_(True)
    vs_ref = vs.contiguous().detach().requires_grad_(True)
    os_ref, _ = varlen_attention_ref(qs_ref, ks_ref, vs_ref, cu_s, cu_s, cos=cos_s, sin=sin_s, is_causal=True)
    os_ref.backward(go_s)
    all_passed &= check_allclose("1d_strided_qkv.fwd", os_r, os_ref, atol=1.5e-2, rtol=1.5e-2)[0]
    all_passed &= check_allclose("1d_strided_qkv.dq", dqs_r, qs_ref.grad, atol=2.5e-2, rtol=2.5e-2)[0]

    cu_ez, max_ez = _make_cu_seqlens([0, 17, 0, 65], dev)
    tot_ez = int(cu_ez[-1].item())
    q_ez = torch.randn((tot_ez, 8, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
    k_ez = torch.randn((tot_ez, 2, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
    v_ez = torch.randn((tot_ez, 2, head_dim), device=dev, dtype=torch.float16, requires_grad=True)
    go_ez = torch.randn_like(q_ez) * 0.25
    o_ez = varlen_flash_attention(q_ez, k_ez, v_ez, cu_ez, cu_ez, max_ez, max_ez, is_causal=True)
    o_ez.backward(go_ez)
    q_ez_r = q_ez.detach().clone().requires_grad_(True)
    k_ez_r = k_ez.detach().clone().requires_grad_(True)
    v_ez_r = v_ez.detach().clone().requires_grad_(True)
    o_ez_r, _ = varlen_attention_ref(q_ez_r, k_ez_r, v_ez_r, cu_ez, cu_ez, is_causal=True)
    o_ez_r.backward(go_ez)
    all_passed &= check_allclose("1d_edge_zero_seq.fwd", o_ez, o_ez_r, atol=1.5e-2, rtol=1.5e-2)[0]
    all_passed &= check_allclose("1d_edge_zero_seq.dq", q_ez.grad, q_ez_r.grad, atol=2.5e-2, rtol=2.5e-2)[0]

    cu_emp = torch.zeros((1,), dtype=torch.int32, device=dev)
    o_emp, lse_emp = fused_mha_varlen_fwd(
        torch.empty((0, 8, head_dim), device=dev, dtype=torch.float16),
        torch.empty((0, 2, head_dim), device=dev, dtype=torch.float16),
        torch.empty((0, 2, head_dim), device=dev, dtype=torch.float16),
        cu_emp,
        cu_emp,
        0,
    )
    all_passed &= (o_emp.shape == (0, 8, head_dim)) and (lse_emp.shape == (8, 0))

    # --- VarlenSelfAttention1D vs RefSelfAttention1D vs SDPASelfAttention1D ---
    self_configs = [
        ("self1d_encoder_gqa_rope", 512, 8, 2, False, True, [19, 64, 130, 45], None),
        ("self1d_causal_gqa_rope", 512, 8, 2, True, True, [19, 64, 130, 45], None),
        ("self1d_causal_gqa_offsets", 512, 8, 2, True, True, [17, 65, 33], [5, 19, 2]),
        ("self1d_encoder_mha_norope", 512, 8, 8, False, False, [15, 64, 128], None),
    ]
    if quick:
        self_configs = self_configs[:2]

    rope_self = RoPE1D(head_dim=head_dim, max_seq_len=512, device=dev)
    for cname, d_mod, hq, hkv, causal, use_rope, lens, off_list in self_configs:
        m_var = VarlenSelfAttention1D(d_mod, hq, hkv, is_causal=causal).to(device=dev, dtype=torch.float16)
        m_ref = RefSelfAttention1D(d_mod, hq, hkv, is_causal=causal).to(device=dev, dtype=torch.float16)
        m_sdpa = SDPASelfAttention1D(d_mod, hq, hkv, is_causal=causal).to(device=dev, dtype=torch.float16)
        m_ref.load_state_dict(m_var.state_dict())
        m_sdpa.load_state_dict(m_var.state_dict())
        all_passed &= _assert_no_bias(m_var, cname)

        cu, max_l = _make_cu_seqlens(lens, dev)
        tot_l = int(cu[-1].item())
        offs_t = torch.tensor(off_list, device=dev, dtype=torch.int32) if off_list is not None else None
        r1 = rope_self if use_rope else None

        x_v = torch.randn((tot_l, d_mod), device=dev, dtype=torch.float16, requires_grad=True)
        x_r = x_v.detach().clone().requires_grad_(True)
        go = torch.randn_like(x_v) * 0.1

        out_v = m_var(x_v, cu, max_seqlen=max_l, rope_1d=r1, offsets=offs_t)
        out_v.backward(go)
        out_r = m_ref(x_r, cu, max_seqlen=max_l, rope_1d=r1, offsets=offs_t)
        out_r.backward(go)

        all_passed &= check_allclose(f"{cname}.ref_out", out_v, out_r, atol=2e-2, rtol=2e-2)[0]
        all_passed &= check_allclose(f"{cname}.ref_dx", x_v.grad, x_r.grad, atol=3e-2, rtol=3e-2)[0]
        all_passed &= _check_module_grads(f"{cname}.ref", m_var, m_ref, atol=4e-2, rtol=4e-2)

        if off_list is None:
            seqlens_t = (cu[1:] - cu[:-1]).to(dtype=torch.int32)
            x_pad_base = unpack_varlen_tensor(x_v.detach(), cu, max_l)
            x_pad = x_pad_base.clone().requires_grad_(True)
            go_pad = unpack_varlen_tensor(go, cu, max_l)
            mask_dtype = torch.float16 if (max_l % 8 == 0) else None
            attn_mask = None if causal else build_sdpa_padding_mask(
                seqlens_t, max_l, num_heads_q=hq, seqlen_q=max_l, dtype=mask_dtype
            )
            m_sdpa.zero_grad(set_to_none=True)
            out_s_pad = m_sdpa(x_pad, rope_1d=r1, attn_mask=attn_mask)
            out_s_pad.backward(go_pad)
            out_s_packed = pack_varlen_tensor(out_s_pad, cu)
            dx_s_packed = pack_varlen_tensor(x_pad.grad, cu)
            all_passed &= check_allclose(f"{cname}.sdpa_out", out_v, out_s_packed, atol=2e-2, rtol=2e-2)[0]
            all_passed &= check_allclose(f"{cname}.sdpa_dx", x_v.grad, dx_s_packed, atol=3e-2, rtol=3e-2)[0]
            all_passed &= _check_module_grads(f"{cname}.sdpa", m_var, m_sdpa, atol=4e-2, rtol=4e-2)

    return all_passed


# =========================================================================================
# Group 4: 1D Cross-Attention
# =========================================================================================

def test_1d_cross_attention(quick: bool = False, device: Optional[torch.device] = None) -> bool:
    """Test `VarlenCrossAttention1D` vs `RefCrossAttention1D` and `SDPACrossAttention1D`."""
    print("\n" + "=" * 84)
    print("4. Testing VarlenCrossAttention1D vs RefCrossAttention1D & SDPACrossAttention1D")
    print("=" * 84)
    dev = device or _require_gpu_and_ext()
    all_passed = True

    cases = [
        ("cross1d_gqa_8_2_same_dim", 512, 512, 8, 2, [13, 64, 19, 1], [45, 130, 8, 97]),
        ("cross1d_gqa_8_4_diff_ctx", 512, 384, 8, 4, [32, 77, 5], [16, 129, 64]),
    ]
    if quick:
        cases = cases[:1]

    for cname, d_mod, ctx_dim, hq, hkv, q_lens, k_lens in cases:
        m_var = VarlenCrossAttention1D(d_mod, hq, hkv, context_dim=ctx_dim).to(device=dev, dtype=torch.float16)
        m_ref = RefCrossAttention1D(d_mod, hq, hkv, context_dim=ctx_dim).to(device=dev, dtype=torch.float16)
        m_sdpa = SDPACrossAttention1D(d_mod, hq, hkv, context_dim=ctx_dim).to(device=dev, dtype=torch.float16)
        m_ref.load_state_dict(m_var.state_dict())
        m_sdpa.load_state_dict(m_var.state_dict())
        all_passed &= _assert_no_bias(m_var, cname)

        cu_q, max_q = _make_cu_seqlens(q_lens, dev)
        cu_k, max_k = _make_cu_seqlens(k_lens, dev)
        tot_q, tot_k = int(cu_q[-1].item()), int(cu_k[-1].item())

        xq_v = torch.randn((tot_q, d_mod), device=dev, dtype=torch.float16, requires_grad=True)
        xkv_v = torch.randn((tot_k, ctx_dim), device=dev, dtype=torch.float16, requires_grad=True)
        xq_r = xq_v.detach().clone().requires_grad_(True)
        xkv_r = xkv_v.detach().clone().requires_grad_(True)
        go = torch.randn_like(xq_v) * 0.1

        out_v = m_var(xq_v, xkv_v, cu_q, cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k)
        out_v.backward(go)

        out_r = m_ref(xq_r, xkv_r, cu_q, cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k)
        out_r.backward(go)

        all_passed &= check_allclose(f"{cname}.ref_out", out_v, out_r, atol=2e-2, rtol=2e-2)[0]
        all_passed &= check_allclose(f"{cname}.ref_dxq", xq_v.grad, xq_r.grad, atol=3e-2, rtol=3e-2)[0]
        all_passed &= check_allclose(f"{cname}.ref_dxkv", xkv_v.grad, xkv_r.grad, atol=3e-2, rtol=3e-2)[0]
        all_passed &= _check_module_grads(f"{cname}.ref", m_var, m_ref, atol=4e-2, rtol=4e-2)

        xq_pad = unpack_varlen_tensor(xq_v.detach(), cu_q, max_q).requires_grad_(True)
        xkv_pad = unpack_varlen_tensor(xkv_v.detach(), cu_k, max_k).requires_grad_(True)
        go_pad = unpack_varlen_tensor(go, cu_q, max_q)
        seqlens_k = (cu_k[1:] - cu_k[:-1]).to(dtype=torch.int32)
        mask_dtype = torch.float16 if (max_k % 8 == 0) else None
        attn_mask = build_sdpa_padding_mask(seqlens_k, max_k, num_heads_q=hq, seqlen_q=max_q, dtype=mask_dtype)

        m_sdpa.zero_grad(set_to_none=True)
        out_s_pad = m_sdpa(xq_pad, xkv_pad, attn_mask=attn_mask)
        out_s_pad.backward(go_pad)

        all_passed &= check_allclose(f"{cname}.sdpa_out", out_v, pack_varlen_tensor(out_s_pad, cu_q), atol=2e-2, rtol=2e-2)[0]
        all_passed &= check_allclose(f"{cname}.sdpa_dxq", xq_v.grad, pack_varlen_tensor(xq_pad.grad, cu_q), atol=3e-2, rtol=3e-2)[0]
        all_passed &= check_allclose(f"{cname}.sdpa_dxkv", xkv_v.grad, pack_varlen_tensor(xkv_pad.grad, cu_k), atol=3e-2, rtol=3e-2)[0]
        all_passed &= _check_module_grads(f"{cname}.sdpa", m_var, m_sdpa, atol=4e-2, rtol=4e-2)

    return all_passed


# =========================================================================================
# Group 5: 1D Paged KV & VarlenCausalDecoderAttention1D
# =========================================================================================

def test_1d_paged_kv_and_causal_decoder(quick: bool = False, device: Optional[torch.device] = None) -> bool:
    """Test Paged KV kernels and `VarlenCausalDecoderAttention1D` `.prefill`/`.decode` vs `Ref*` & `SDPA*`."""
    print("\n" + "=" * 84)
    print("5. Testing Paged KV Kernels & VarlenCausalDecoderAttention1D (.prefill / .decode)")
    print("=" * 84)
    dev = device or _require_gpu_and_ext()
    head_dim = 64
    all_passed = True

    if quick:
        decode_cases = [
            ("decode_short_rope", [1, 16, 17, 65], 8, 2, True, [0, 3, 9, 4], False),
            ("decode_multisplit_shuffled", [19, 257, 1025], 16, 4, True, None, True),
            ("decode_no_rope", [31, 513], 8, 8, False, None, False),
        ]
    else:
        decode_cases = [
            ("decode_short_no_rope", [1, 7, 15, 16, 17], 8, 8, False, None, False),
            ("decode_gqa_rope_off_shuf", [1, 15, 16, 17, 64, 127, 255], 8, 2, True, [2, 0, 11, 5, 19, 3, 8], True),
            ("decode_multisplit_long", [1, 65, 257, 513, 1025], 16, 4, True, [0, 12, 4, 33, 7], False),
            ("decode_gqa_8_1_long", [129, 769, 1537], 8, 1, True, None, True),
            ("decode_edge_zero_seq", [0, 33, 0, 260], 8, 2, True, [0, 5, 0, 10], False),
        ]

    for name, k_lens, h_q, h_kv, use_rope, offset_list, shuffle_pages in decode_cases:
        cu_k, max_k = _make_cu_seqlens(k_lens, dev)
        bsz = len(k_lens)
        total_lk = int(cu_k[-1].item())

        q = torch.randn((bsz, h_q, head_dim), device=dev, dtype=torch.float16)
        k_raw = torch.randn((total_lk, h_kv, head_dim), device=dev, dtype=torch.float16)
        v_raw = torch.randn((total_lk, h_kv, head_dim), device=dev, dtype=torch.float16)

        offsets = torch.tensor(offset_list, dtype=torch.int32, device=dev) if offset_list is not None else None
        cos = sin = None
        if use_rope:
            max_off = max(offset_list) if offset_list is not None else 0
            rope = RoPE1D(head_dim, max_seq_len=max_k + max_off + 64, device=dev)
            cos, sin = rope.get_cos_sin(device=dev, dtype=torch.float16)

        cache = VarlenKVCache.for_prefill(
            cu_seqlens_k=cu_k,
            num_heads_kv=h_kv,
            head_dim=head_dim,
            max_seqlen_k=max_k,
            offsets=offsets,
            device=dev,
            dtype=torch.float16,
        )
        if shuffle_pages and cache.num_pages > 1:
            perm = torch.randperm(cache.num_pages, device=dev, dtype=torch.int32)
            cache.block_table = perm.view(bsz, cache.max_pages_per_seq).contiguous()

        with torch.no_grad():
            prefill_to_paged_kv(
                k_raw, v_raw, cu_k,
                cache.k_cache, cache.v_cache, cache.block_table, cache.cache_seqlens,
                max_k,
            )
            o_raw = fused_mha_varlen_decode(
                q, cache.k_cache, cache.v_cache, cache.block_table, cache.cache_seqlens, max_k,
                cos=cos, sin=sin, offsets=offsets,
            )
            o_hi = varlen_flash_decode(
                q, cache.k_cache, cache.v_cache, cache.block_table, cache.cache_seqlens, max_k,
                cos=cos, sin=sin, offsets=offsets,
            )
            o_dir = varlen_flash_decode(
                q, cache.k_cache, cache.v_cache, cache.block_table, cache.cache_seqlens, max_k,
                cos=cos, sin=sin, offsets=offsets, use_splitk=False,
            )
            o_spk = varlen_flash_decode(
                q, cache.k_cache, cache.v_cache, cache.block_table, cache.cache_seqlens, max_k,
                cos=cos, sin=sin, offsets=offsets, use_splitk=True,
            )
            o_ref = varlen_decode_ref(
                q, cache.k_cache, cache.v_cache, cache.block_table, cache.cache_seqlens,
                cos=cos, sin=sin, offsets=offsets,
            )

        no_nan = bool(torch.isfinite(o_raw).all().item() and torch.isfinite(o_dir).all().item() and torch.isfinite(o_spk).all().item())
        all_passed &= no_nan
        all_passed &= check_allclose(f"{name}.auto", o_raw, o_ref, atol=1e-2, rtol=1e-2)[0]
        all_passed &= check_allclose(f"{name}.hi", o_hi, o_ref, atol=1e-2, rtol=1e-2)[0]
        all_passed &= check_allclose(f"{name}.direct", o_dir, o_ref, atol=1e-2, rtol=1e-2)[0]
        all_passed &= check_allclose(f"{name}.splitk", o_spk, o_ref, atol=1e-2, rtol=1e-2)[0]

    # Explicit page-boundary crossing 14 -> 18 with strided new_k/new_v
    init_lens = [14, 15, 16, 31]
    cu_b, max_b = _make_cu_seqlens(init_lens, dev)
    tot_b = int(cu_b[-1].item())
    cache_b = VarlenKVCache.from_packed(
        torch.randn((tot_b, 2, head_dim), device=dev, dtype=torch.float16),
        torch.randn((tot_b, 2, head_dim), device=dev, dtype=torch.float16),
        cu_b,
        max_seqlen_k=max_b,
    )
    rope_b = RoPE1D(head_dim, max_seq_len=64, device=dev)
    cos_b, sin_b = rope_b.get_cos_sin(device=dev, dtype=torch.float16)
    for step in range(4):
        qkv_step = torch.randn((len(init_lens), 12, head_dim), device=dev, dtype=torch.float16)
        qs, nks, nvs = qkv_step[:, :8, :], qkv_step[:, 8:10, :], qkv_step[:, 10:, :]
        with torch.no_grad():
            cache_b.ensure_capacity_for_append()
            paged_kv_append(nks, nvs, cache_b.k_cache, cache_b.v_cache, cache_b.block_table, cache_b.cache_seqlens)
            cache_b.advance_seqlens_cpu(1)
            out_s = fused_mha_varlen_decode(
                qs, cache_b.k_cache, cache_b.v_cache, cache_b.block_table, cache_b.cache_seqlens,
                cache_b.max_seqlen_k, cos=cos_b, sin=sin_b,
            )
            ref_s = varlen_decode_ref(
                qs, cache_b.k_cache, cache_b.v_cache, cache_b.block_table, cache_b.cache_seqlens,
                cos=cos_b, sin=sin_b,
            )
        all_passed &= check_allclose(f"append_cross_step_{step}", out_s, ref_s, atol=1e-2, rtol=1e-2)[0]

    # --- VarlenCausalDecoderAttention1D ---
    embed_dim, h_q, h_kv = 512, 8, 2
    dec_var = VarlenCausalDecoderAttention1D(embed_dim, h_q, h_kv).to(device=dev, dtype=torch.float16)
    dec_ref = RefCausalDecoderAttention1D(embed_dim, h_q, h_kv).to(device=dev, dtype=torch.float16)
    dec_sdpa = SDPACausalDecoderAttention1D(embed_dim, h_q, h_kv).to(device=dev, dtype=torch.float16)
    dec_ref.load_state_dict(dec_var.state_dict())
    dec_sdpa.load_state_dict(dec_var.state_dict())
    all_passed &= _assert_no_bias(dec_var, "VarlenCausalDecoderAttention1D")

    # Verify forward() raises NotImplementedError on all 3 decoder classes
    for label, mod in [("VarlenDec", dec_var), ("RefDec", dec_ref), ("SDPADec", dec_sdpa)]:
        raised = False
        try:
            mod(torch.empty((1, embed_dim), device=dev, dtype=torch.float16))
        except NotImplementedError:
            raised = True
        print(f"[{'PASS' if raised else 'FAIL'}] {label}.forward_raises_NotImplementedError ok={raised}")
        all_passed &= raised

    prompt_lens = [14, 15, 16, 33, 64]
    cu_p, max_p = _make_cu_seqlens(prompt_lens, dev)
    seqlens_p = (cu_p[1:] - cu_p[:-1]).to(dtype=torch.int32)
    tot_p = int(cu_p[-1].item())
    rope_dec = RoPE1D(head_dim, max_seq_len=256, device=dev)

    with torch.no_grad():
        for use_rope in ([True, False] if not quick else [True]):
            r1 = rope_dec if use_rope else None
            tag = "rope" if use_rope else "norope"
            x_pre = torch.randn((tot_p, embed_dim), device=dev, dtype=torch.float16)
            x_pre_pad = unpack_varlen_tensor(x_pre, cu_p, max_p)

            pre_v, cache_v = dec_var.prefill(x_pre, cu_p, max_seqlen=max_p, rope_1d=r1)
            pre_r, cache_r = dec_ref.prefill(x_pre, cu_p, max_seqlen=max_p, rope_1d=r1)
            pre_s_pad, sdpa_cache = dec_sdpa.prefill(x_pre_pad, rope_1d=r1)

            all_passed &= check_allclose(f"causal_dec_{tag}.prefill_vs_ref", pre_v, pre_r, atol=2e-2, rtol=2e-2)[0]
            all_passed &= check_allclose(
                f"causal_dec_{tag}.prefill_vs_sdpa", pre_v, pack_varlen_tensor(pre_s_pad, cu_p), atol=2e-2, rtol=2e-2
            )[0]

            for step in range(20):
                x_step = torch.randn((len(prompt_lens), embed_dim), device=dev, dtype=torch.float16)
                dec_v_out = dec_var.decode(x_step, cache_v, rope_1d=r1)
                dec_r_out = dec_ref.decode(x_step, cache_r, rope_1d=r1)

                kv_len = max_p + step + 1
                pos = torch.arange(kv_len, device=dev, dtype=torch.int32).unsqueeze(0)
                valid_mask = (pos < seqlens_p.unsqueeze(1)) | (pos >= max_p)
                step_mask = valid_mask.unsqueeze(1).unsqueeze(1)
                step_offsets = (seqlens_p + step).to(dtype=torch.int64)
                dec_s_out, sdpa_cache = dec_sdpa.decode(
                    x_step, sdpa_cache, rope_1d=r1, attn_mask=step_mask, offset=step_offsets
                )

                if step in (0, 1, 15, 16, 19):
                    all_passed &= check_allclose(f"causal_dec_{tag}.step{step}_vs_ref", dec_v_out, dec_r_out, atol=2e-2, rtol=2e-2)[0]
                    all_passed &= check_allclose(f"causal_dec_{tag}.step{step}_vs_sdpa", dec_v_out, dec_s_out, atol=2e-2, rtol=2e-2)[0]
                else:
                    all_passed &= bool(torch.allclose(dec_v_out.float(), dec_r_out.float(), atol=2e-2, rtol=2e-2))
                    all_passed &= bool(torch.allclose(dec_v_out.float(), dec_s_out.float(), atol=2e-2, rtol=2e-2))

        # Per-sequence RoPE offsets check vs RefCausalDecoderAttention1D
        offs_dec = torch.tensor([5, 17, 3, 29, 8], device=dev, dtype=torch.int32)
        x_pre_o = torch.randn((tot_p, embed_dim), device=dev, dtype=torch.float16)
        pv_o, cv_o = dec_var.prefill(x_pre_o, cu_p, max_seqlen=max_p, rope_1d=rope_dec, offsets=offs_dec)
        pr_o, cr_o = dec_ref.prefill(x_pre_o, cu_p, max_seqlen=max_p, rope_1d=rope_dec, offsets=offs_dec)
        all_passed &= check_allclose("causal_dec_offsets.prefill_ref", pv_o, pr_o, atol=2e-2, rtol=2e-2)[0]
        for s_o in range(3):
            xs_o = torch.randn((len(prompt_lens), embed_dim), device=dev, dtype=torch.float16)
            dv_o = dec_var.decode(xs_o, cv_o, rope_1d=rope_dec, offsets=offs_dec)
            dr_o = dec_ref.decode(xs_o, cr_o, rope_1d=rope_dec, offsets=offs_dec)
            all_passed &= check_allclose(f"causal_dec_offsets.step{s_o}_ref", dv_o, dr_o, atol=2e-2, rtol=2e-2)[0]

    return all_passed


# =========================================================================================
# Group 6: 2D Vision Modules (Self2D, SRA2D, VisionBlock, HierarchicalEncoder)
# =========================================================================================

def test_2d_vision_modules(quick: bool = False, device: Optional[torch.device] = None) -> bool:
    """Test all 2D Vision modules vs `Ref*` (Fwd+Bwd) and `SDPA*` baselines."""
    print("\n" + "=" * 84)
    print("6. Testing 2D Vision Modules (Self2D, SRA2D, Block, HierarchicalEncoder)")
    print("=" * 84)
    dev = device or _require_gpu_and_ext()
    all_passed = True

    d_model, h_q, h_kv = 256, 4, 2
    rope2 = RoPE2D(head_dim=64, device=dev)

    # --- 6a. VarlenVisionSelfAttention2D ---
    img_shapes_a = [(3, 16, 32), (3, 32, 32), (3, 48, 32)]
    imgs_a = [torch.randn(s, device=dev, dtype=torch.float16) for s in img_shapes_a]
    batch_a = pack_images_zorder(imgs_a, patch_size=4, block_align=4)
    tot_a = batch_a.patches.shape[0]

    vself_var = VarlenVisionSelfAttention2D(d_model, h_q, h_kv).to(device=dev, dtype=torch.float16)
    vself_ref = RefVisionSelfAttention2D(d_model, h_q, h_kv).to(device=dev, dtype=torch.float16)
    vself_sdpa = SDPAVisionSelfAttention2D(d_model, h_q, h_kv).to(device=dev, dtype=torch.float16)
    vself_ref.load_state_dict(vself_var.state_dict())
    vself_sdpa.load_state_dict(vself_var.state_dict())
    all_passed &= _assert_no_bias(vself_var, "VarlenVisionSelfAttention2D")

    x_a_v = torch.randn((tot_a, d_model), device=dev, dtype=torch.float16, requires_grad=True)
    x_a_r = x_a_v.detach().clone().requires_grad_(True)
    go_a = torch.randn_like(x_a_v) * 0.1

    out_av = vself_var(x_a_v, batch_a.cu_seqlens, batch_a.coords, rope2, max_seqlen=batch_a.max_seqlen)
    out_av.backward(go_a)
    out_ar = vself_ref(x_a_r, batch_a.cu_seqlens, batch_a.coords, rope2, max_seqlen=batch_a.max_seqlen)
    out_ar.backward(go_a)

    all_passed &= check_allclose("vision_self2d.ref_out", out_av, out_ar, atol=2e-2, rtol=2e-2)[0]
    all_passed &= check_allclose("vision_self2d.ref_dx", x_a_v.grad, x_a_r.grad, atol=4e-2, rtol=4e-2)[0]
    all_passed &= _check_module_grads("vision_self2d.ref", vself_var, vself_ref, atol=5e-2, rtol=5e-2)

    x_a_pad, coords_a_pad, seqlens_a = _pad_2d_vision_tensors(
        x_a_v.detach(), batch_a.cu_seqlens, batch_a.coords, batch_a.max_seqlen
    )
    x_a_pad.requires_grad_(True)
    cos_ap, sin_ap = rope2(coords_a_pad, dtype=torch.float16)
    mask_dtype_a = torch.float16 if (batch_a.max_seqlen % 8 == 0) else None
    mask_a = build_sdpa_padding_mask(seqlens_a, batch_a.max_seqlen, num_heads_q=h_q, seqlen_q=batch_a.max_seqlen, dtype=mask_dtype_a)
    go_a_pad = unpack_varlen_tensor(go_a, batch_a.cu_seqlens, batch_a.max_seqlen)
    vself_sdpa.zero_grad(set_to_none=True)
    out_as_pad = vself_sdpa(x_a_pad, cos_ap, sin_ap, attn_mask=mask_a)
    out_as_pad.backward(go_a_pad)

    all_passed &= check_allclose(
        "vision_self2d.sdpa_out", out_av, pack_varlen_tensor(out_as_pad, batch_a.cu_seqlens), atol=2e-2, rtol=2e-2
    )[0]
    all_passed &= check_allclose(
        "vision_self2d.sdpa_dx", x_a_v.grad, pack_varlen_tensor(x_a_pad.grad, batch_a.cu_seqlens), atol=4e-2, rtol=4e-2
    )[0]
    all_passed &= _check_module_grads("vision_self2d.sdpa", vself_var, vself_sdpa, atol=5e-2, rtol=5e-2)

    # Precomputed (cos, sin) path parity on VarlenVisionSelfAttention2D
    cos_a_pre, sin_a_pre = rope2(batch_a.coords, dtype=torch.float16)
    grads_a_coords = [p.grad.detach().clone() for p in vself_var.parameters()]
    dx_a_coords = x_a_v.grad.detach().clone()
    vself_var.zero_grad(set_to_none=True)
    x_a_v.grad = None
    out_a_pre = vself_var(x_a_v, batch_a.cu_seqlens, max_seqlen=batch_a.max_seqlen, cos=cos_a_pre, sin=sin_a_pre)
    out_a_pre.backward(go_a)
    all_passed &= check_allclose("vision_self2d.precomp_out", out_a_pre, out_av, atol=1e-6, rtol=1e-6)[0]
    all_passed &= check_allclose("vision_self2d.precomp_dx", x_a_v.grad, dx_a_coords, atol=1e-6, rtol=1e-6)[0]
    for p_idx, (p, g_prev) in enumerate(zip(vself_var.parameters(), grads_a_coords)):
        all_passed &= check_allclose(f"vision_self2d.precomp_pg{p_idx}", p.grad, g_prev, atol=1e-6, rtol=1e-6)[0]

    # --- 6b. VarlenVisionSRAAttention2D (sr_ratio in (2, 4[, 8])) ---
    sr_ratios = (2, 4) if quick else (2, 4, 8)
    for sr_r in sr_ratios:
        b_align = max(4, sr_r)
        shapes_sr = [(3, 32, 32), (3, 64, 32), (3, 32, 64)]
        imgs_sr = [torch.randn(s, device=dev, dtype=torch.float16) for s in shapes_sr]
        batch_sr = pack_images_zorder(imgs_sr, patch_size=4, block_align=b_align)
        tot_sr = batch_sr.patches.shape[0]
        g_size = sr_r * sr_r

        vsra_var = VarlenVisionSRAAttention2D(d_model, h_q, h_kv, sr_ratio=sr_r).to(device=dev, dtype=torch.float16)
        vsra_ref = RefVisionSRAAttention2D(d_model, h_q, h_kv, sr_ratio=sr_r).to(device=dev, dtype=torch.float16)
        vsra_sdpa = SDPAVisionSRAAttention2D(d_model, h_q, h_kv, sr_ratio=sr_r).to(device=dev, dtype=torch.float16)
        vsra_ref.load_state_dict(vsra_var.state_dict())
        vsra_sdpa.load_state_dict(vsra_var.state_dict())
        all_passed &= _assert_no_bias(vsra_var, f"VarlenVisionSRA(sr={sr_r})")

        xs_v = (torch.randn((tot_sr, d_model), device=dev, dtype=torch.float16) * 0.5).requires_grad_(True)
        xs_r = xs_v.detach().clone().requires_grad_(True)
        go_s = torch.randn_like(xs_v) * 0.1

        out_sv = vsra_var(xs_v, batch_sr.cu_seqlens, batch_sr.coords, rope2, max_seqlen=batch_sr.max_seqlen)
        out_sv.backward(go_s)
        out_sr = vsra_ref(xs_r, batch_sr.cu_seqlens, batch_sr.coords, rope2, max_seqlen=batch_sr.max_seqlen)
        out_sr.backward(go_s)

        all_passed &= check_allclose(f"vision_sra{sr_r}.ref_out", out_sv, out_sr, atol=2.5e-2, rtol=2.5e-2)[0]
        all_passed &= check_allclose(f"vision_sra{sr_r}.ref_dx", xs_v.grad, xs_r.grad, atol=5e-2, rtol=5e-2)[0]
        all_passed &= _check_module_grads(f"vision_sra{sr_r}.ref", vsra_var, vsra_ref, atol=6e-2, rtol=6e-2)

        xs_pad, coords_s_pad, seqlens_s = _pad_2d_vision_tensors(
            xs_v.detach(), batch_sr.cu_seqlens, batch_sr.coords, batch_sr.max_seqlen
        )
        xs_pad.requires_grad_(True)
        max_lk = batch_sr.max_seqlen // g_size
        coords_sk_pad = coords_s_pad.reshape(len(shapes_sr), max_lk, g_size, 2).mean(dim=2)
        cq_p, sq_p = rope2(coords_s_pad, dtype=torch.float16)
        ck_p, sk_p = rope2(coords_sk_pad, dtype=torch.float16)
        seqlens_k = torch.div(seqlens_s, g_size, rounding_mode="floor")
        mask_dtype_s = torch.float16 if (max_lk % 8 == 0) else None
        mask_s = build_sdpa_padding_mask(
            seqlens_k, max_lk, num_heads_q=h_q, seqlen_q=batch_sr.max_seqlen, dtype=mask_dtype_s
        )
        go_s_pad = unpack_varlen_tensor(go_s, batch_sr.cu_seqlens, batch_sr.max_seqlen)

        vsra_sdpa.zero_grad(set_to_none=True)
        out_ss_pad = vsra_sdpa(xs_pad, cq_p, sq_p, ck_p, sk_p, attn_mask=mask_s)
        out_ss_pad.backward(go_s_pad)

        all_passed &= check_allclose(
            f"vision_sra{sr_r}.sdpa_out", out_sv, pack_varlen_tensor(out_ss_pad, batch_sr.cu_seqlens), atol=2.5e-2, rtol=2.5e-2
        )[0]
        all_passed &= check_allclose(
            f"vision_sra{sr_r}.sdpa_dx", xs_v.grad, pack_varlen_tensor(xs_pad.grad, batch_sr.cu_seqlens), atol=5e-2, rtol=5e-2
        )[0]
        all_passed &= _check_module_grads(f"vision_sra{sr_r}.sdpa", vsra_var, vsra_sdpa, atol=6e-2, rtol=6e-2)

        # Precomputed RoPE2D path parity on VarlenVisionSRAAttention2D
        cu_k_pre = torch.div(batch_sr.cu_seqlens, g_size, rounding_mode="floor").to(dtype=torch.int32)
        coords_k_pre = batch_sr.coords.reshape(-1, g_size, 2).mean(dim=1)
        cq_pre, sq_pre = rope2(batch_sr.coords, dtype=torch.float16)
        ck_pre, sk_pre = rope2(coords_k_pre, dtype=torch.float16)
        grads_s_coords = [p.grad.detach().clone() for p in vsra_var.parameters()]
        dx_s_coords = xs_v.grad.detach().clone()
        vsra_var.zero_grad(set_to_none=True)
        xs_v.grad = None
        out_s_pre = vsra_var(
            xs_v,
            batch_sr.cu_seqlens,
            max_seqlen=batch_sr.max_seqlen,
            cu_seqlens_k=cu_k_pre,
            max_seqlen_k=max_lk,
            cos_q=cq_pre,
            sin_q=sq_pre,
            cos_k=ck_pre,
            sin_k=sk_pre,
        )
        out_s_pre.backward(go_s)
        all_passed &= check_allclose(f"vision_sra{sr_r}.precomp_out", out_s_pre, out_sv, atol=1e-6, rtol=1e-6)[0]
        all_passed &= check_allclose(f"vision_sra{sr_r}.precomp_dx", xs_v.grad, dx_s_coords, atol=1e-6, rtol=1e-6)[0]
        for p_idx, (p, g_prev) in enumerate(zip(vsra_var.parameters(), grads_s_coords)):
            all_passed &= check_allclose(f"vision_sra{sr_r}.precomp_pg{p_idx}", p.grad, g_prev, atol=1e-6, rtol=1e-6)[0]

    # --- 6c. VarlenVisionBlock (sr=1 Self and sr=2 SRA) ---
    for sr_blk in (1, 2):
        b_v = VarlenVisionBlock(d_model, h_q, h_kv, sr_ratio=sr_blk, mlp_ratio=4.0).to(device=dev, dtype=torch.float16)
        b_r = RefVisionBlock(d_model, h_q, h_kv, sr_ratio=sr_blk, mlp_ratio=4.0).to(device=dev, dtype=torch.float16)
        b_s = SDPAVisionBlock(d_model, h_q, h_kv, sr_ratio=sr_blk, mlp_ratio=4.0).to(device=dev, dtype=torch.float16)
        b_r.load_state_dict(b_v.state_dict())
        b_s.load_state_dict(b_v.state_dict())
        all_passed &= _assert_no_bias(b_v, f"VarlenVisionBlock(sr={sr_blk})")

        xb_v = (torch.randn((tot_a, d_model), device=dev, dtype=torch.float16) * 0.5).requires_grad_(True)
        xb_r = xb_v.detach().clone().requires_grad_(True)
        go_b = torch.randn_like(xb_v) * 0.1
        out_bv = b_v(xb_v, batch_a.cu_seqlens, batch_a.coords, rope2, max_seqlen=batch_a.max_seqlen)
        out_bv.backward(go_b)
        out_br = b_r(xb_r, batch_a.cu_seqlens, batch_a.coords, rope2, max_seqlen=batch_a.max_seqlen)
        out_br.backward(go_b)
        all_passed &= check_allclose(f"vision_block_sr{sr_blk}.ref_out", out_bv, out_br, atol=2.5e-2, rtol=2.5e-2)[0]
        all_passed &= check_allclose(f"vision_block_sr{sr_blk}.ref_dx", xb_v.grad, xb_r.grad, atol=5e-2, rtol=5e-2)[0]
        all_passed &= _check_module_grads(f"vision_block_sr{sr_blk}.ref", b_v, b_r, atol=6e-2, rtol=6e-2)

        # Precomputed RoPE2D path parity on VarlenVisionBlock
        grads_b_coords = [p.grad.detach().clone() for p in b_v.parameters()]
        dx_b_coords = xb_v.grad.detach().clone()
        b_v.zero_grad(set_to_none=True)
        xb_v.grad = None
        cq_bv, sq_bv = rope2(batch_a.coords, dtype=torch.float16)
        if sr_blk > 1:
            gs_bv = sr_blk * sr_blk
            cuk_bv = torch.div(batch_a.cu_seqlens, gs_bv, rounding_mode="floor").to(dtype=torch.int32)
            ck_bv, sk_bv = rope2(batch_a.coords.reshape(-1, gs_bv, 2).mean(dim=1), dtype=torch.float16)
            out_b_pre = b_v(
                xb_v,
                batch_a.cu_seqlens,
                max_seqlen=batch_a.max_seqlen,
                cu_seqlens_k=cuk_bv,
                max_seqlen_k=batch_a.max_seqlen // gs_bv,
                cos_q=cq_bv,
                sin_q=sq_bv,
                cos_k=ck_bv,
                sin_k=sk_bv,
            )
        else:
            out_b_pre = b_v(
                xb_v,
                batch_a.cu_seqlens,
                max_seqlen=batch_a.max_seqlen,
                cos_q=cq_bv,
                sin_q=sq_bv,
            )
        out_b_pre.backward(go_b)
        all_passed &= check_allclose(f"vision_block_sr{sr_blk}.precomp_out", out_b_pre, out_bv, atol=1e-6, rtol=1e-6)[0]
        all_passed &= check_allclose(f"vision_block_sr{sr_blk}.precomp_dx", xb_v.grad, dx_b_coords, atol=1e-6, rtol=1e-6)[0]
        for p_idx, (p, g_prev) in enumerate(zip(b_v.parameters(), grads_b_coords)):
            all_passed &= check_allclose(f"vision_block_sr{sr_blk}.precomp_pg{p_idx}", p.grad, g_prev, atol=1e-6, rtol=1e-6)[0]

        with torch.no_grad():
            xb_pad, cb_pad, sb_len = _pad_2d_vision_tensors(
                xb_v.detach(), batch_a.cu_seqlens, batch_a.coords, batch_a.max_seqlen
            )
            cqb, sqb = rope2(cb_pad, dtype=torch.float16)
            if sr_blk > 1:
                gs = sr_blk * sr_blk
                lk_b = batch_a.max_seqlen // gs
                cb_k = cb_pad.reshape(len(img_shapes_a), lk_b, gs, 2).mean(dim=2)
                ckb, skb = rope2(cb_k, dtype=torch.float16)
                mask_b = build_sdpa_padding_mask(
                    torch.div(sb_len, gs, rounding_mode="floor"),
                    lk_b,
                    num_heads_q=h_q,
                    seqlen_q=batch_a.max_seqlen,
                    dtype=torch.float16 if lk_b % 8 == 0 else None,
                )
                out_bs_pad = b_s(xb_pad, cqb, sqb, ckb, skb, attn_mask=mask_b)
            else:
                mask_b = build_sdpa_padding_mask(
                    sb_len,
                    batch_a.max_seqlen,
                    num_heads_q=h_q,
                    seqlen_q=batch_a.max_seqlen,
                    dtype=torch.float16 if batch_a.max_seqlen % 8 == 0 else None,
                )
                out_bs_pad = b_s(xb_pad, cqb, sqb, attn_mask=mask_b)
            all_passed &= check_allclose(
                f"vision_block_sr{sr_blk}.sdpa_out", out_bv, pack_varlen_tensor(out_bs_pad, batch_a.cu_seqlens), atol=2.5e-2, rtol=2.5e-2
            )[0]

    # --- 6d. VarlenHierarchicalVisionEncoder (3-stage) ---
    depths = (1, 1, 1) if quick else (2, 1, 1)
    enc_kwargs = dict(
        in_channels=3,
        patch_size=4,
        stage_dims=(64, 128, 256),
        stage_depths=depths,
        stage_num_heads_q=(1, 2, 4),
        stage_num_heads_kv=(1, 1, 2),
        stage_sr_ratios=(4, 2, 1),
        mlp_ratio=2.0,
    )
    enc_var = VarlenHierarchicalVisionEncoder(**enc_kwargs).to(device=dev, dtype=torch.float16)
    enc_ref = RefHierarchicalVisionEncoder(**enc_kwargs).to(device=dev, dtype=torch.float16)
    enc_sdpa = SDPAHierarchicalVisionEncoder(**enc_kwargs).to(device=dev, dtype=torch.float16)
    enc_ref.load_state_dict(enc_var.state_dict())
    enc_sdpa.load_state_dict(enc_var.state_dict())
    all_passed &= _assert_no_bias(enc_var, "VarlenHierarchicalVisionEncoder")

    imgs_enc = [torch.randn(s, device=dev, dtype=torch.float16) * 0.5 for s in [(3, 32, 32), (3, 64, 32), (3, 48, 80)]]
    batch_enc = pack_images_zorder(imgs_enc, patch_size=4, block_align=enc_var.required_block_align)
    p_v = batch_enc.patches.clone().requires_grad_(True)
    p_r = batch_enc.patches.clone().requires_grad_(True)

    xv_out, cu_v_out, coords_v_out = enc_var(p_v, batch_enc.cu_seqlens, batch_enc.coords, max_seqlen=batch_enc.max_seqlen)
    xr_out, cu_r_out, coords_r_out = enc_ref(p_r, batch_enc.cu_seqlens, batch_enc.coords, max_seqlen=batch_enc.max_seqlen)
    go_enc = torch.randn_like(xv_out) * 0.1
    xv_out.backward(go_enc)
    xr_out.backward(go_enc)

    all_passed &= torch.equal(cu_v_out, cu_r_out)
    all_passed &= torch.allclose(coords_v_out, coords_r_out, atol=1e-6)
    all_passed &= check_allclose("vision_encoder.ref_out", xv_out, xr_out, atol=5e-2, rtol=5e-2)[0]
    all_passed &= _check_grad_cosine_rel("vision_encoder.patches.grad", p_v.grad, p_r.grad)
    var_p = dict(enc_var.named_parameters())
    ref_p = dict(enc_ref.named_parameters())
    for pname in var_p:
        all_passed &= _check_grad_cosine_rel(f"enc.{pname}", var_p[pname].grad, ref_p[pname].grad)

    with torch.no_grad():
        xv_b, cu_b_out, _ = enc_var.encode_batch(batch_enc)
        xs_pad_out, seq_s_out, _ = enc_sdpa.encode_batch(batch_enc)
        all_passed &= check_allclose(
            "vision_encoder.sdpa_out", xv_b, pack_varlen_tensor(xs_pad_out, cu_b_out), atol=5e-2, rtol=5e-2
        )[0]
        all_passed &= torch.equal(seq_s_out, (cu_b_out[1:] - cu_b_out[:-1]).to(dtype=seq_s_out.dtype))

    return all_passed


# =========================================================================================
# Group 7: All 18 TORCH_LIBRARY FakeTensors & torch.compile(fullgraph=True)
# =========================================================================================

def test_torch_library_and_compile(quick: bool = False, device: Optional[torch.device] = None) -> bool:
    """Verify all 18 TORCH_LIBRARY ops, FakeTensor specs, and `torch.compile(fullgraph=True)`."""
    del quick
    print("\n" + "=" * 84)
    print("7. Testing All 18 TORCH_LIBRARY FakeTensors & torch.compile(fullgraph=True)")
    print("=" * 84)
    dev = device or _require_gpu_and_ext()
    all_passed = True

    expected_ops = (
        "fused_mha_varlen_fwd",
        "fused_mha_varlen_bwd",
        "fused_mha_varlen_rope2d_fwd",
        "fused_mha_varlen_rope2d_bwd",
        "fused_rope2d_cos_sin",
        "prefill_to_paged_kv",
        "paged_kv_append",
        "fused_mha_varlen_decode",
        "fused_gqa_varlen_fwd",
        "fused_gqa_varlen_prefill",
        "fused_gqa_varlen_bwd",
        "fused_cross_gqa_varlen_fwd",
        "fused_cross_gqa_varlen_bwd",
        "fused_gqa_varlen_decode",
        "fused_vision_self_gqa_fwd",
        "fused_vision_self_gqa_bwd",
        "fused_vision_sra_gqa_fwd",
        "fused_vision_sra_gqa_bwd",
    )

    ns = torch.ops.varlen_transformer
    missing_c = [op for op in expected_ops if not hasattr(_C_ext, op)]
    missing_ns = [op for op in expected_ops if not hasattr(ns, op)]
    ops_present_ok = (len(missing_c) == 0) and (len(missing_ns) == 0)
    print(f"[{'PASS' if ops_present_ok else 'FAIL'}] all_18_ops_registered               missing_C={missing_c} missing_ns={missing_ns}")
    all_passed &= ops_present_ok

    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        FakeTensorMode = None
        print("[WARN] FakeTensorMode unavailable; skipping FakeTensor assertions.")

    if FakeTensorMode is not None:
        with FakeTensorMode():
            B, tot_l, tot_lk, hq, hkv, d = 3, 96, 128, 8, 2, 64
            emb, ctx_d = hq * d, 384
            cu_q = torch.empty((B + 1,), device=dev, dtype=torch.int32)
            cu_k = torch.empty((B + 1,), device=dev, dtype=torch.int32)
            cos1 = torch.empty((256, d), device=dev, dtype=torch.float16)
            sin1 = torch.empty((256, d), device=dev, dtype=torch.float16)
            offs = torch.empty((B,), device=dev, dtype=torch.int32)
            cos2_q = torch.empty((tot_l, d), device=dev, dtype=torch.float16)
            sin2_q = torch.empty((tot_l, d), device=dev, dtype=torch.float16)
            cos2_k = torch.empty((tot_lk, d), device=dev, dtype=torch.float16)
            sin2_k = torch.empty((tot_lk, d), device=dev, dtype=torch.float16)
            coords2_in = torch.empty((tot_l, 2), device=dev, dtype=torch.float32)
            inv_f2 = torch.empty((16,), device=dev, dtype=torch.float32)

            q = torch.empty((tot_l, hq, d), device=dev, dtype=torch.float16)
            k = torch.empty((tot_lk, hkv, d), device=dev, dtype=torch.float16)
            v = torch.empty((tot_lk, hkv, d), device=dev, dtype=torch.float16)

            o1, lse1 = ns.fused_mha_varlen_fwd(q, k, v, cu_q, cu_k, 48, cos1, sin1, False, offs)
            dq1, dk1, dv1 = ns.fused_mha_varlen_bwd(o1, q, k, v, o1, lse1, cu_q, cu_k, offs, 64, cos1, sin1, False)
            o2, lse2 = ns.fused_mha_varlen_rope2d_fwd(q, k, v, cu_q, cu_k, 48, cos2_q, sin2_q, cos2_k, sin2_k, False)
            dq2, dk2, dv2 = ns.fused_mha_varlen_rope2d_bwd(
                o2, q, k, v, o2, lse2, cu_q, cu_k, 64, cos2_q, sin2_q, cos2_k, sin2_k, False
            )
            cr2, sr2 = ns.fused_rope2d_cos_sin(coords2_in, inv_f2)

            kc = torch.empty((24, 16, hkv, d), device=dev, dtype=torch.float16)
            vc = torch.empty((24, 16, hkv, d), device=dev, dtype=torch.float16)
            bt = torch.empty((B, 8), device=dev, dtype=torch.int32)
            sl = torch.empty((B,), device=dev, dtype=torch.int32)
            qd = torch.empty((B, hq, d), device=dev, dtype=torch.float16)
            nk = torch.empty((B, hkv, d), device=dev, dtype=torch.float16)
            nv = torch.empty((B, hkv, d), device=dev, dtype=torch.float16)
            ns.prefill_to_paged_kv(k, v, cu_k, kc, vc, bt, sl, 64)
            ns.paged_kv_append(nk, nv, kc, vc, bt, sl)
            od = ns.fused_mha_varlen_decode(qd, kc, vc, bt, sl, 64, cos1, sin1, offs, None)

            x = torch.empty((tot_l, emb), device=dev, dtype=torch.float16)
            ctx = torch.empty((tot_lk, ctx_d), device=dev, dtype=torch.float16)
            xsr = torch.empty((tot_lk, emb), device=dev, dtype=torch.float16)
            w_qkv = torch.empty(((hq + 2 * hkv) * d, emb), device=dev, dtype=torch.float16)
            w_out = torch.empty((emb, emb), device=dev, dtype=torch.float16)
            w_q = torch.empty((emb, emb), device=dev, dtype=torch.float16)
            w_kv_ctx = torch.empty((2 * hkv * d, ctx_d), device=dev, dtype=torch.float16)
            w_kv_vis = torch.empty((2 * hkv * d, emb), device=dev, dtype=torch.float16)
            xd = torch.empty((B, emb), device=dev, dtype=torch.float16)

            go, gqkv, gao, glse = ns.fused_gqa_varlen_fwd(x, w_qkv, w_out, cu_q, 48, hq, hkv, cos1, sin1, True, offs, True)
            gdx, gdwqkv, gdwout = ns.fused_gqa_varlen_bwd(
                go, x, gqkv, gao, glse, w_qkv, w_out, cu_q, offs, 48, hq, hkv, cos1, sin1, True, True, True, True
            )
            gp = ns.fused_gqa_varlen_prefill(x, w_qkv, w_out, cu_q, 48, hq, hkv, kc, vc, bt, sl, cos1, sin1, True, offs)
            gd = ns.fused_gqa_varlen_decode(xd, w_qkv, w_out, kc, vc, bt, sl, 65, hq, hkv, cos1, sin1, offs, None)

            co, cq, ckv, cao, clse = ns.fused_cross_gqa_varlen_fwd(
                x, ctx, w_q, w_kv_ctx, w_out, cu_q, cu_k, 48, hq, hkv, cos1, sin1, offs, True
            )
            cdx, cdctx, cdwq, cdwkv, cdwout = ns.fused_cross_gqa_varlen_bwd(
                co, x, ctx, cq, ckv, cao, clse, w_q, w_kv_ctx, w_out, cu_q, cu_k, offs, 64, hq, hkv, cos1, sin1,
                True, True, True, True, True,
            )

            vo, vqkv, vao, vlse = ns.fused_vision_self_gqa_fwd(x, w_qkv, w_out, cu_q, 48, hq, hkv, cos2_q, sin2_q, True)
            vdx, vdwqkv, vdwout = ns.fused_vision_self_gqa_bwd(
                vo, x, vqkv, vao, vlse, w_qkv, w_out, cu_q, 48, hq, hkv, cos2_q, sin2_q, True, True, True
            )
            so, sq, skv, sao, slse = ns.fused_vision_sra_gqa_fwd(
                x, xsr, w_q, w_kv_vis, w_out, cu_q, cu_k, 48, hq, hkv, cos2_q, sin2_q, cos2_k, sin2_k, True
            )
            sdx, sdsr, sdwq, sdwkv, sdwout = ns.fused_vision_sra_gqa_bwd(
                so, x, xsr, sq, skv, sao, slse, w_q, w_kv_vis, w_out, cu_q, cu_k, 64, hq, hkv,
                cos2_q, sin2_q, cos2_k, sin2_k, True, True, True, True, True,
            )

            fake_ok = (
                o1.shape == (tot_l, hq, d)
                and lse1.shape == (hq, tot_l)
                and dq1.shape == q.shape and dk1.shape == k.shape and dv1.shape == v.shape
                and o2.shape == (tot_l, hq, d)
                and lse2.shape == (hq, tot_l)
                and dq2.shape == q.shape and dk2.shape == k.shape and dv2.shape == v.shape
                and cr2.shape == (tot_l, d) and sr2.shape == (tot_l, d)
                and cr2.dtype == torch.float16 and sr2.dtype == torch.float16
                and od.shape == (B, hq, d)
                and go.shape == x.shape and gdx.shape == x.shape
                and gdwqkv.shape == w_qkv.shape and gdwout.shape == w_out.shape
                and gp.shape == x.shape and gd.shape == xd.shape
                and co.shape == x.shape and cdx.shape == x.shape and cdctx.shape == ctx.shape
                and cdwq.shape == w_q.shape and cdwkv.shape == w_kv_ctx.shape and cdwout.shape == w_out.shape
                and vo.shape == x.shape and vdx.shape == x.shape
                and vdwqkv.shape == w_qkv.shape and vdwout.shape == w_out.shape
                and so.shape == x.shape and sdx.shape == x.shape and sdsr.shape == xsr.shape
                and sdwq.shape == w_q.shape and sdwkv.shape == w_kv_vis.shape and sdwout.shape == w_out.shape
            )
            print(f"[{'PASS' if fake_ok else 'FAIL'}] faketensor.all_18_ops                ok={fake_ok}")
            all_passed &= fake_ok

    # torch.compile(fullgraph=True) parity test on 1D & 2D modules (explicit max_seqlen)
    if not hasattr(torch, "compile"):
        print("[WARN] torch.compile unavailable in this PyTorch build; skipping compile smoke check.")
        return all_passed

    d_c, hq_c, hkv_c = 256, 4, 2
    cu_c, max_c = _make_cu_seqlens([16, 32], dev)
    tot_c = int(cu_c[-1].item())
    rope1_c = RoPE1D(64, max_seq_len=128, device=dev)
    rope1_c.get_cos_sin(seq_len=max_c, device=dev, dtype=torch.float16)
    rope2_c = RoPE2D(64, device=dev)

    mod_s1 = VarlenSelfAttention1D(d_c, hq_c, hkv_c, is_causal=True).to(device=dev, dtype=torch.float16)
    mod_c1 = VarlenCrossAttention1D(d_c, hq_c, hkv_c).to(device=dev, dtype=torch.float16)
    mod_v2 = VarlenVisionSelfAttention2D(d_c, hq_c, hkv_c).to(device=dev, dtype=torch.float16)
    mod_sr = VarlenVisionSRAAttention2D(d_c, hq_c, hkv_c, sr_ratio=2).to(device=dev, dtype=torch.float16)
    mod_enc = VarlenHierarchicalVisionEncoder(
        in_channels=3,
        patch_size=4,
        stage_dims=(64, 128),
        stage_depths=(1, 1),
        stage_num_heads_q=(1, 2),
        stage_num_heads_kv=(1, 1),
        stage_sr_ratios=(2, 1),
        mlp_ratio=2.0,
    ).to(device=dev, dtype=torch.float16)

    xc = torch.randn((tot_c, d_c), device=dev, dtype=torch.float16)
    cu_kc, max_kc = _make_cu_seqlens([8, 24], dev)
    xkc = torch.randn((int(cu_kc[-1].item()), d_c), device=dev, dtype=torch.float16)
    coords_c = torch.rand((tot_c, 2), device=dev, dtype=torch.float32) * 16.0
    go_c = torch.randn_like(xc) * 0.1

    imgs_ec = [torch.randn((3, 16, 16), device=dev, dtype=torch.float16) * 0.5, torch.randn((3, 16, 32), device=dev, dtype=torch.float16) * 0.5]
    batch_ec = pack_images_zorder(imgs_ec, patch_size=4, block_align=mod_enc.required_block_align)
    go_ec = torch.randn((batch_ec.patches.shape[0] // 4, 128), device=dev, dtype=torch.float16) * 0.1

    compile_targets = [
        ("compile.Self1D", mod_s1, lambda fn: fn(xc, cu_c, max_seqlen=max_c, rope_1d=rope1_c), go_c, 1e-3, 2e-3),
        ("compile.Cross1D", mod_c1, lambda fn: fn(xc, xkc, cu_c, cu_kc, max_seqlen_q=max_c, max_seqlen_k=max_kc), go_c, 1e-3, 2e-3),
        ("compile.VisionSelf2D", mod_v2, lambda fn: fn(xc, cu_c, coords_c, rope2_c, max_seqlen=max_c), go_c, 1e-3, 2e-3),
        ("compile.VisionSRA2D", mod_sr, lambda fn: fn(xc, cu_c, coords_c, rope2_c, max_seqlen=max_c), go_c, 1e-3, 2e-3),
        (
            "compile.VisionEncoder",
            mod_enc,
            lambda fn: fn(batch_ec.patches, batch_ec.cu_seqlens, batch_ec.coords, max_seqlen=batch_ec.max_seqlen)[0],
            go_ec,
            2e-3,
            5e-3,
        ),
    ]

    for label, mod, caller, grad_out_t, fwd_tol, grad_tol in compile_targets:
        try:
            comp_mod = torch.compile(mod, fullgraph=True, dynamic=False)
            # Run reference eager Fwd+Bwd first (cloned inputs/grads)
            mod.zero_grad(set_to_none=True)
            out_e = caller(mod)
            out_e.backward(grad_out_t)
            grads_e = [p.grad.detach().clone() for p in mod.parameters()]

            mod.zero_grad(set_to_none=True)
            out_c = caller(comp_mod)
            out_c.backward(grad_out_t)
            grads_c = [p.grad.detach().clone() for p in mod.parameters()]
        except (RuntimeError, ImportError) as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("triton", "inductor", "compile", "compiler")):
                print(f"[WARN] Skipping {label} (compiler backend unavailable): {exc}")
                continue
            raise

        all_passed &= check_allclose(f"{label}.fwd", out_c, out_e, atol=fwd_tol, rtol=fwd_tol)[0]
        for idx, (gc, ge) in enumerate(zip(grads_c, grads_e)):
            all_passed &= check_allclose(f"{label}.pgrad_{idx}", gc, ge, atol=grad_tol, rtol=grad_tol)[0]

    return all_passed


# =========================================================================================
# Runner
# =========================================================================================

def run_all_tests(quick: bool = False, seed: int = 42) -> bool:
    """Run all 7 correctness verification groups and return True if all pass."""
    seed_everything(seed)
    dev = _require_gpu_and_ext()

    ok_1 = test_rope_and_2d_kernels(quick=quick, device=dev)
    ok_2 = test_zorder_vision_ops(quick=quick, device=dev)
    ok_3 = test_1d_core_and_self_attention(quick=quick, device=dev)
    ok_4 = test_1d_cross_attention(quick=quick, device=dev)
    ok_5 = test_1d_paged_kv_and_causal_decoder(quick=quick, device=dev)
    ok_6 = test_2d_vision_modules(quick=quick, device=dev)
    ok_7 = test_torch_library_and_compile(quick=quick, device=dev)

    overall = ok_1 and ok_2 and ok_3 and ok_4 and ok_5 and ok_6 and ok_7
    print("\n" + "=" * 84)
    print(f"FINAL CORRECTNESS RESULT: {'ALL 7 TEST GROUPS PASSED' if overall else 'SOME TESTS FAILED'}")
    print("=" * 84)
    if not overall:
        raise AssertionError("Correctness suite failed! See FAIL entries above.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7-group correctness suite for Varlen Attention.")
    parser.add_argument("--quick", action="store_true", help="Run compact fast subset of test cases.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    run_all_tests(quick=args.quick, seed=args.seed)


if __name__ == "__main__":
    main()
