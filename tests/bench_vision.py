"""2D Vision benchmark: VarlenVisionSelfAttention2D, VarlenVisionSRAAttention2D & HierarchicalEncoder vs SDPA."""

import argparse
import gc
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from tests.utils import (
    compute_attention_flops,
    compute_tflops,
    cuda_benchmark,
    format_markdown_table,
    measure_peak_memory_mb,
    pack_varlen_tensor,
    seed_everything,
    unpack_varlen_tensor,
)
from varlen_transformer import (
    HAS_CUDA_EXT,
    PackedVisionBatch,
    RoPE2D,
    SDPAHierarchicalVisionEncoder,
    SDPAVisionSRAAttention2D,
    SDPAVisionSelfAttention2D,
    VarlenHierarchicalVisionEncoder,
    VarlenVisionSRAAttention2D,
    VarlenVisionSelfAttention2D,
    build_sdpa_padding_mask,
    pack_images_zorder,
)


def _compile_or_warn(target: Any, label: str, dynamic: bool = True):
    """Compile a baseline module with TorchInductor; return None on failure."""
    try:
        return torch.compile(target, backend="inductor", dynamic=dynamic)
    except Exception as exc:
        print(f"[WARN] Could not torch.compile({label}): {exc}")
        return None


def _prepare_vision_scenario(
    resolutions: Sequence[Tuple[int, int]],
    patch_size: int,
    block_align: int,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
) -> Tuple[PackedVisionBatch, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    images = [torch.randn((3, h, w), device=device, dtype=dtype) * 0.5 for h, w in resolutions]
    batch = pack_images_zorder(images, patch_size=patch_size, block_align=block_align, dtype=dtype)
    seqlens = (batch.cu_seqlens[1:] - batch.cu_seqlens[:-1]).to(dtype=torch.int32)
    b_sz = len(resolutions)
    total_tokens = int(batch.cu_seqlens[-1].item())
    pad_waste_pct = (1.0 - float(total_tokens) / float(b_sz * batch.max_seqlen)) * 100.0
    patches_pad = unpack_varlen_tensor(batch.patches, batch.cu_seqlens, batch.max_seqlen)
    coords_pad = unpack_varlen_tensor(batch.coords, batch.cu_seqlens, batch.max_seqlen)
    return batch, patches_pad, coords_pad, seqlens, pad_waste_pct


def _plot_vision_subplot(
    ax: Any,
    rows: List[Dict[str, Any]],
    metric_base_comp: str,
    metric_base_eager: str,
    metric_varlen: str,
    title: str,
    ylabel: str,
    higher_ratio_is_better: bool = True,
    comp_label: str = "SDPA + Compile",
    varlen_label: str = "Varlen Vision (Eager)",
    metric_varlen_comp: Optional[str] = None,
    varlen_comp_label: Optional[str] = None,
) -> None:
    if not rows:
        ax.set_visible(False)
        return
    labels = [r["name"] for r in rows]
    x_idx = list(range(len(labels)))
    width = 0.36
    has_comp = all(r.get(metric_base_comp) is not None for r in rows)
    has_var_comp = metric_varlen_comp is not None and all(r.get(metric_varlen_comp) is not None for r in rows)
    if has_comp and has_var_comp:
        v_vals = [r[metric_varlen_comp] for r in rows]
        v_lbl = varlen_comp_label or varlen_label
    else:
        v_vals = [r[metric_varlen] for r in rows]
        v_lbl = varlen_label
    b_vals = [r[metric_base_comp] for r in rows] if has_comp else [r[metric_base_eager] for r in rows]
    b_lbl = comp_label if has_comp else f"{comp_label} [Eager]"

    ax.bar([i - width / 2 for i in x_idx], b_vals, width, label=b_lbl, color="#e63946")
    ax.bar([i + width / 2 for i in x_idx], v_vals, width, label=v_lbl, color="#2a9d8f")
    for i in x_idx:
        if higher_ratio_is_better:
            ann = f"{b_vals[i] / max(v_vals[i], 1e-6):.2f}x"
        else:
            delta_pct = (v_vals[i] / max(b_vals[i], 1e-6) - 1.0) * 100.0
            ann = f"{delta_pct:+.0f}%" if abs(delta_pct) >= 0.5 else "0%"
        ax.annotate(
            ann,
            xy=(i + width / 2, v_vals[i]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            fontweight="bold",
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8)


def _save_vision_plot(
    self2d_results: List[Dict[str, Any]],
    sra2d_results: List[Dict[str, Any]],
    enc_results: List[Dict[str, Any]],
    save_path: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping vision plot.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    _plot_vision_subplot(
        axes[0, 0],
        self2d_results,
        metric_base_comp="sdpa_comp_fwdbwd_ms",
        metric_base_eager="sdpa_eager_fwdbwd_ms",
        metric_varlen="varlen_fwdbwd_ms",
        title="VisionSelfAttention2D Fwd+Bwd Latency (Lower is Better)",
        ylabel="Latency (ms)",
        varlen_label="Varlen Vision",
    )
    _plot_vision_subplot(
        axes[0, 1],
        sra2d_results,
        metric_base_comp="sdpa_comp_fwdbwd_ms",
        metric_base_eager="sdpa_eager_fwdbwd_ms",
        metric_varlen="varlen_fwdbwd_ms",
        metric_varlen_comp="var_comp_fwdbwd_ms",
        title="VisionSRAAttention2D Fwd+Bwd Latency (Lower is Better)",
        ylabel="Latency (ms)",
        varlen_label="Varlen Vision (Eager)",
        varlen_comp_label="Varlen Vision + Compile",
    )
    _plot_vision_subplot(
        axes[1, 0],
        enc_results,
        metric_base_comp="sdpa_comp_fwdbwd_ms",
        metric_base_eager="sdpa_eager_fwdbwd_ms",
        metric_varlen="varlen_fwdbwd_ms",
        metric_varlen_comp="var_comp_fwdbwd_ms",
        title="3-Stage Hierarchical Vision Encoder Fwd+Bwd Latency",
        ylabel="Latency (ms)",
        varlen_label="Varlen Vision (Eager)",
        varlen_comp_label="Varlen Vision + Compile",
    )
    _plot_vision_subplot(
        axes[1, 1],
        enc_results,
        metric_base_comp="sdpa_vram_mb",
        metric_base_eager="sdpa_vram_mb",
        metric_varlen="var_eager_vram_mb",
        metric_varlen_comp="var_comp_vram_mb",
        title="Hierarchical Vision Encoder Peak VRAM (Lower is Better)",
        ylabel="Peak Memory (MB)",
        higher_ratio_is_better=False,
        comp_label="SDPA (Batched)",
        varlen_label="Varlen Vision (Packed)",
        varlen_comp_label="Varlen Vision + Compile (Packed)",
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f"[INFO] Saved 2D vision benchmark plot -> {save_path}")


def _benchmark_self2d(
    quick: bool,
    include_compile: bool,
    warmup: int,
    rep: int,
    dev: torch.device,
) -> List[Dict[str, Any]]:
    d_model, h_q, h_kv, patch_size, block_align = 512, 8, 2, 16, 4
    rope2 = RoPE2D(head_dim=64, device=dev)
    mod_var = VarlenVisionSelfAttention2D(d_model, h_q, h_kv).to(device=dev, dtype=torch.float16)
    mod_sdpa = SDPAVisionSelfAttention2D(d_model, h_q, h_kv).to(device=dev, dtype=torch.float16)
    mod_sdpa.load_state_dict(mod_var.state_dict())
    mod_sdpa_comp = _compile_or_warn(mod_sdpa, "SDPAVisionSelfAttention2D", dynamic=True) if include_compile else None

    scenarios = [
        ("128x128 (B=16)", [(128, 128)] * 16),
        ("256x256 (B=16)", [(256, 256)] * 16),
        ("256x384 (B=12)", [(256, 384)] * 12),
        ("384x384 (B=8)", [(384, 384)] * 8),
        ("512x512 (B=8)", [(512, 512)] * 8),
        ("768x768 (B=4)", [(768, 768)] * 4),
    ]
    if quick:
        scenarios = [scenarios[1], scenarios[3], scenarios[4]]

    results: List[Dict[str, Any]] = []
    rows: List[List[str]] = []

    print("\n" + "=" * 95)
    print(" PART A: 2D Vision Self-Attention (VarlenVisionSelfAttention2D vs SDPAVisionSelfAttention2D)")
    print(f" Config: d_model={d_model}, H_q={h_q}, H_kv={h_kv}, patch_size={patch_size}")
    print("=" * 95)

    for sname, res_list in scenarios:
        batch, _, coords_pad, seqlens, pad_waste_pct = _prepare_vision_scenario(
            res_list, patch_size, block_align, dev
        )
        b_sz = len(res_list)
        max_len = batch.max_seqlen
        tot_tok = int(batch.cu_seqlens[-1].item())

        try:
            pos = torch.arange(max_len, device=dev, dtype=torch.int32).unsqueeze(0)
            valid_tok = (pos < seqlens.unsqueeze(1)).unsqueeze(-1).to(dtype=torch.float16)
            x_pad_raw = torch.randn((b_sz, max_len, d_model), device=dev, dtype=torch.float16) * valid_tok * 0.5
            go_pad = (torch.randn_like(x_pad_raw) * 0.1) * valid_tok
            cos_pad, sin_pad = rope2(coords_pad, dtype=torch.float16)

            if pad_waste_pct <= 1e-6:
                attn_mask = None
            else:
                mask_dtype = torch.float16 if (max_len % 8 == 0) else None
                attn_mask = build_sdpa_padding_mask(
                    seqlens, max_len, num_heads_q=h_q, seqlen_q=max_len, dtype=mask_dtype
                )

            x_p_cpu = pack_varlen_tensor(x_pad_raw, batch.cu_seqlens).cpu()
            go_p_cpu = pack_varlen_tensor(go_pad, batch.cu_seqlens).cpu()
            x_pad = x_pad_raw.requires_grad_(True)
            del x_pad_raw, pos, valid_tok, batch.patches
            gc.collect()
            torch.cuda.empty_cache()

            flops_fwdbwd = compute_attention_flops(
                seqlens, seqlens, num_heads_q=h_q, head_dim=64, is_causal=False, include_backward=True
            )

            sdpa_comp_fwd_ms: Optional[float] = None
            sdpa_comp_fwdbwd_ms: Optional[float] = None
            sdpa_vram_mb = 0.0
            if mod_sdpa_comp is not None:
                def _c_fwd():
                    with torch.no_grad():
                        return mod_sdpa_comp(x_pad, cos_pad, sin_pad, attn_mask=attn_mask)

                def _c_fwdbwd():
                    mod_sdpa.zero_grad(set_to_none=True)
                    x_pad.grad = None
                    o = mod_sdpa_comp(x_pad, cos_pad, sin_pad, attn_mask=attn_mask)
                    o.backward(go_pad)
                    return o

                sdpa_comp_fwd_ms, _, _ = cuda_benchmark(_c_fwd, warmup=max(6, warmup // 2), rep=rep)
                sdpa_comp_fwdbwd_ms, _, _ = cuda_benchmark(_c_fwdbwd, warmup=max(6, warmup // 2), rep=rep)
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None
                torch.cuda.empty_cache()
                _, sdpa_vram_mb = measure_peak_memory_mb(_c_fwdbwd)
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None

            def _e_fwd():
                with torch.no_grad():
                    return mod_sdpa(x_pad, cos_pad, sin_pad, attn_mask=attn_mask)

            def _e_fwdbwd():
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None
                o = mod_sdpa(x_pad, cos_pad, sin_pad, attn_mask=attn_mask)
                o.backward(go_pad)
                return o

            sdpa_eager_fwd_ms, _, _ = cuda_benchmark(_e_fwd, warmup=warmup, rep=rep)
            sdpa_eager_fwdbwd_ms, _, _ = cuda_benchmark(_e_fwdbwd, warmup=warmup, rep=rep)
            if mod_sdpa_comp is None:
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None
                torch.cuda.empty_cache()
                _, sdpa_vram_mb = measure_peak_memory_mb(_e_fwdbwd)

            mod_sdpa.zero_grad(set_to_none=True)
            del x_pad, go_pad, cos_pad, sin_pad, coords_pad, attn_mask
            gc.collect()
            torch.cuda.empty_cache()

            x_p = x_p_cpu.to(device=dev).requires_grad_(True)
            go_p = go_p_cpu.to(device=dev)
            cos_v, sin_v = rope2(batch.coords, dtype=torch.float16)
            del x_p_cpu, go_p_cpu

            def _v_fwd():
                with torch.no_grad():
                    return mod_var(x_p, batch.cu_seqlens, max_seqlen=max_len, cos=cos_v, sin=sin_v)

            def _v_fwdbwd():
                mod_var.zero_grad(set_to_none=True)
                x_p.grad = None
                o = mod_var(x_p, batch.cu_seqlens, max_seqlen=max_len, cos=cos_v, sin=sin_v)
                o.backward(go_p)
                return o

            var_fwd_ms, _, _ = cuda_benchmark(_v_fwd, warmup=warmup, rep=rep)
            var_fwdbwd_ms, _, _ = cuda_benchmark(_v_fwdbwd, warmup=warmup, rep=rep)
            mod_var.zero_grad(set_to_none=True)
            x_p.grad = None
            torch.cuda.empty_cache()
            _, var_vram_mb = measure_peak_memory_mb(_v_fwdbwd)
            mod_var.zero_grad(set_to_none=True)
            del x_p, go_p, cos_v, sin_v
            gc.collect()
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[WARN] Part A skipped (OOM) for {sname}")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise

        sp_comp = sdpa_comp_fwdbwd_ms / max(var_fwdbwd_ms, 1e-6) if sdpa_comp_fwdbwd_ms is not None else None
        sp_eager = sdpa_eager_fwdbwd_ms / max(var_fwdbwd_ms, 1e-6)
        tflops = compute_tflops(flops_fwdbwd, var_fwdbwd_ms)
        del sdpa_comp_fwd_ms

        results.append(
            {
                "name": sname,
                "pad_waste_pct": pad_waste_pct,
                "total_tokens": tot_tok,
                "sdpa_comp_fwdbwd_ms": sdpa_comp_fwdbwd_ms,
                "sdpa_eager_fwd_ms": sdpa_eager_fwd_ms,
                "sdpa_eager_fwdbwd_ms": sdpa_eager_fwdbwd_ms,
                "varlen_fwd_ms": var_fwd_ms,
                "varlen_fwdbwd_ms": var_fwdbwd_ms,
                "tflops_fwdbwd": tflops,
                "sdpa_vram_mb": sdpa_vram_mb,
                "varlen_vram_mb": var_vram_mb,
            }
        )
        rows.append(
            [
                sname,
                str(tot_tok),
                f"{pad_waste_pct:.1f}%",
                f"{sdpa_comp_fwdbwd_ms:.3f}" if sdpa_comp_fwdbwd_ms is not None else "N/A",
                f"{var_fwdbwd_ms:.3f}",
                f"{sp_comp:.2f}x" if sp_comp is not None else "N/A",
                f"{sdpa_eager_fwdbwd_ms:.3f}",
                f"{sp_eager:.2f}x",
                f"{tflops:.2f}",
                f"{var_vram_mb:.1f} / {sdpa_vram_mb:.1f}",
            ]
        )

    headers = [
        "Scenario",
        "Tokens",
        "Pad%",
        "SDPA+Comp(ms)",
        "Varlen(ms)",
        "vs Comp",
        "SDPA Eager",
        "vs Eager",
        "TFLOP/s",
        "VRAM MB (V/B)",
    ]
    print("\n### VisionSelfAttention2D Fwd+Bwd\n" + format_markdown_table(headers, rows))
    mod_var.cpu()
    mod_sdpa.cpu()
    del mod_var, mod_sdpa, mod_sdpa_comp
    gc.collect()
    torch.cuda.empty_cache()
    return results


def _benchmark_sra2d(
    quick: bool,
    include_compile: bool,
    warmup: int,
    rep: int,
    dev: torch.device,
) -> List[Dict[str, Any]]:
    d_model, h_q, h_kv, patch_size, block_align = 256, 4, 2, 4, 8
    rope2 = RoPE2D(head_dim=64, device=dev)

    scenarios = [
        ("SR4 128x128 (B=16)", 4, [(128, 128)] * 16),
        ("SR4 192x256 (B=12)", 4, [(192, 256)] * 12),
        ("SR4 256x256 (B=8)", 4, [(256, 256)] * 8),
        ("SR4 384x384 (B=4)", 4, [(384, 384)] * 4),
        ("SR2 128x128 (B=16)", 2, [(128, 128)] * 16),
        ("SR2 256x256 (B=8)", 2, [(256, 256)] * 8),
    ]
    if quick:
        scenarios = [scenarios[0], scenarios[2], scenarios[5]]

    results: List[Dict[str, Any]] = []
    rows: List[List[str]] = []

    print("\n" + "=" * 95)
    print(" PART B: 2D Spatial-Reduction Attention (VarlenVisionSRAAttention2D vs SDPAVisionSRAAttention2D)")
    print(f" Config: d_model={d_model}, H_q={h_q}, H_kv={h_kv}, patch_size={patch_size}")
    print("=" * 95)

    for sname, sr_ratio, res_list in scenarios:
        g_size = sr_ratio * sr_ratio
        mod_var = VarlenVisionSRAAttention2D(d_model, h_q, h_kv, sr_ratio=sr_ratio).to(device=dev, dtype=torch.float16)
        mod_sdpa = SDPAVisionSRAAttention2D(d_model, h_q, h_kv, sr_ratio=sr_ratio).to(device=dev, dtype=torch.float16)
        mod_sdpa.load_state_dict(mod_var.state_dict())
        mod_sdpa_comp = (
            _compile_or_warn(mod_sdpa, f"SDPAVisionSRA_sr{sr_ratio}", dynamic=True) if include_compile else None
        )
        mod_var_comp = (
            _compile_or_warn(mod_var, f"VarlenVisionSRA_sr{sr_ratio}", dynamic=False) if include_compile else None
        )

        batch, _, coords_pad, seqlens_q, pad_waste_pct = _prepare_vision_scenario(
            res_list, patch_size, block_align, dev
        )
        b_sz = len(res_list)
        max_lq = batch.max_seqlen
        max_lk = max_lq // g_size
        tot_tok = int(batch.cu_seqlens[-1].item())
        seqlens_k = torch.div(seqlens_q, g_size, rounding_mode="floor").to(dtype=torch.int32)

        try:
            pos = torch.arange(max_lq, device=dev, dtype=torch.int32).unsqueeze(0)
            valid_tok = (pos < seqlens_q.unsqueeze(1)).unsqueeze(-1).to(dtype=torch.float16)
            x_pad_raw = torch.randn((b_sz, max_lq, d_model), device=dev, dtype=torch.float16) * valid_tok * 0.5
            go_pad = (torch.randn_like(x_pad_raw) * 0.1) * valid_tok

            coords_k_pad = coords_pad.reshape(b_sz, max_lk, g_size, 2).mean(dim=2)
            cos_qp, sin_qp = rope2(coords_pad, dtype=torch.float16)
            cos_kp, sin_kp = rope2(coords_k_pad, dtype=torch.float16)
            if pad_waste_pct <= 1e-6:
                attn_mask = None
            else:
                mask_dtype = torch.float16 if (max_lk % 8 == 0) else None
                attn_mask = build_sdpa_padding_mask(
                    seqlens_k, max_lk, num_heads_q=h_q, seqlen_q=max_lq, dtype=mask_dtype
                )

            x_p_cpu = pack_varlen_tensor(x_pad_raw, batch.cu_seqlens).cpu()
            go_p_cpu = pack_varlen_tensor(go_pad, batch.cu_seqlens).cpu()
            x_pad = x_pad_raw.requires_grad_(True)
            del x_pad_raw, pos, valid_tok, batch.patches
            gc.collect()
            torch.cuda.empty_cache()

            flops_fwdbwd = compute_attention_flops(
                seqlens_q, seqlens_k, num_heads_q=h_q, head_dim=64, is_causal=False, include_backward=True
            )

            sdpa_comp_fwdbwd_ms: Optional[float] = None
            sdpa_vram_mb = 0.0
            if mod_sdpa_comp is not None:
                def _c_fwdbwd():
                    mod_sdpa.zero_grad(set_to_none=True)
                    x_pad.grad = None
                    o = mod_sdpa_comp(x_pad, cos_qp, sin_qp, cos_kp, sin_kp, attn_mask=attn_mask)
                    o.backward(go_pad)
                    return o

                sdpa_comp_fwdbwd_ms, _, _ = cuda_benchmark(_c_fwdbwd, warmup=max(6, warmup // 2), rep=rep)
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None
                torch.cuda.empty_cache()
                _, sdpa_vram_mb = measure_peak_memory_mb(_c_fwdbwd)
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None

            def _e_fwd():
                with torch.no_grad():
                    return mod_sdpa(x_pad, cos_qp, sin_qp, cos_kp, sin_kp, attn_mask=attn_mask)

            def _e_fwdbwd():
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None
                o = mod_sdpa(x_pad, cos_qp, sin_qp, cos_kp, sin_kp, attn_mask=attn_mask)
                o.backward(go_pad)
                return o

            sdpa_eager_fwd_ms, _, _ = cuda_benchmark(_e_fwd, warmup=warmup, rep=rep)
            sdpa_eager_fwdbwd_ms, _, _ = cuda_benchmark(_e_fwdbwd, warmup=warmup, rep=rep)
            if mod_sdpa_comp is None:
                mod_sdpa.zero_grad(set_to_none=True)
                x_pad.grad = None
                torch.cuda.empty_cache()
                _, sdpa_vram_mb = measure_peak_memory_mb(_e_fwdbwd)

            mod_sdpa.zero_grad(set_to_none=True)
            del x_pad, go_pad, coords_pad, coords_k_pad, cos_qp, sin_qp, cos_kp, sin_kp, attn_mask
            gc.collect()
            torch.cuda.empty_cache()

            x_p = x_p_cpu.to(device=dev).requires_grad_(True)
            go_p = go_p_cpu.to(device=dev)
            del x_p_cpu, go_p_cpu
            cu_kv = torch.div(batch.cu_seqlens, g_size, rounding_mode="floor").to(dtype=torch.int32)
            coords_kv = batch.coords.reshape(-1, g_size, 2).mean(dim=1)
            cos_qv, sin_qv = rope2(batch.coords, dtype=torch.float16)
            cos_kv, sin_kv = rope2(coords_kv, dtype=torch.float16)
            del coords_kv

            var_comp_fwdbwd_ms: Optional[float] = None
            var_comp_vram_mb: Optional[float] = None
            if mod_var_comp is not None:
                def _vc_fwdbwd():
                    mod_var.zero_grad(set_to_none=True)
                    x_p.grad = None
                    o = mod_var_comp(
                        x_p,
                        batch.cu_seqlens,
                        max_seqlen=max_lq,
                        cu_seqlens_k=cu_kv,
                        max_seqlen_k=max_lk,
                        cos_q=cos_qv,
                        sin_q=sin_qv,
                        cos_k=cos_kv,
                        sin_k=sin_kv,
                    )
                    o.backward(go_p)
                    return o

                var_comp_fwdbwd_ms, _, _ = cuda_benchmark(_vc_fwdbwd, warmup=max(6, warmup // 2), rep=rep)
                mod_var.zero_grad(set_to_none=True)
                x_p.grad = None
                torch.cuda.empty_cache()
                _, var_comp_vram_mb = measure_peak_memory_mb(_vc_fwdbwd)
                mod_var.zero_grad(set_to_none=True)
                x_p.grad = None

            def _v_fwd():
                with torch.no_grad():
                    return mod_var(
                        x_p,
                        batch.cu_seqlens,
                        max_seqlen=max_lq,
                        cu_seqlens_k=cu_kv,
                        max_seqlen_k=max_lk,
                        cos_q=cos_qv,
                        sin_q=sin_qv,
                        cos_k=cos_kv,
                        sin_k=sin_kv,
                    )

            def _v_fwdbwd():
                mod_var.zero_grad(set_to_none=True)
                x_p.grad = None
                o = mod_var(
                    x_p,
                    batch.cu_seqlens,
                    max_seqlen=max_lq,
                    cu_seqlens_k=cu_kv,
                    max_seqlen_k=max_lk,
                    cos_q=cos_qv,
                    sin_q=sin_qv,
                    cos_k=cos_kv,
                    sin_k=sin_kv,
                )
                o.backward(go_p)
                return o

            var_fwd_ms, _, _ = cuda_benchmark(_v_fwd, warmup=warmup, rep=rep)
            var_fwdbwd_ms, _, _ = cuda_benchmark(_v_fwdbwd, warmup=warmup, rep=rep)
            mod_var.zero_grad(set_to_none=True)
            x_p.grad = None
            torch.cuda.empty_cache()
            _, var_eager_vram_mb = measure_peak_memory_mb(_v_fwdbwd)
            mod_var.zero_grad(set_to_none=True)
            del x_p, go_p, cu_kv, cos_qv, sin_qv, cos_kv, sin_kv
            gc.collect()
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[WARN] Part B skipped (OOM) for {sname}")
                mod_var.cpu()
                mod_sdpa.cpu()
                del mod_var, mod_sdpa, mod_sdpa_comp, mod_var_comp
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise

        mod_var.cpu()
        mod_sdpa.cpu()
        del mod_var, mod_sdpa, mod_sdpa_comp, mod_var_comp
        gc.collect()
        torch.cuda.empty_cache()

        var_vram_mb = var_comp_vram_mb if var_comp_vram_mb is not None else var_eager_vram_mb
        sp_comp = (
            sdpa_comp_fwdbwd_ms / max(var_comp_fwdbwd_ms, 1e-6)
            if (sdpa_comp_fwdbwd_ms is not None and var_comp_fwdbwd_ms is not None)
            else None
        )
        sp_eager = sdpa_eager_fwdbwd_ms / max(var_fwdbwd_ms, 1e-6)
        best_var_ms = var_comp_fwdbwd_ms if var_comp_fwdbwd_ms is not None else var_fwdbwd_ms
        tflops = compute_tflops(flops_fwdbwd, best_var_ms)

        results.append(
            {
                "name": sname,
                "sr_ratio": sr_ratio,
                "pad_waste_pct": pad_waste_pct,
                "sdpa_comp_fwdbwd_ms": sdpa_comp_fwdbwd_ms,
                "sdpa_eager_fwd_ms": sdpa_eager_fwd_ms,
                "sdpa_eager_fwdbwd_ms": sdpa_eager_fwdbwd_ms,
                "var_comp_fwdbwd_ms": var_comp_fwdbwd_ms,
                "varlen_fwd_ms": var_fwd_ms,
                "varlen_fwdbwd_ms": var_fwdbwd_ms,
                "tflops_fwdbwd": tflops,
                "sdpa_vram_mb": sdpa_vram_mb,
                "var_comp_vram_mb": var_comp_vram_mb,
                "var_eager_vram_mb": var_eager_vram_mb,
                "varlen_vram_mb": var_vram_mb,
            }
        )
        rows.append(
            [
                sname,
                f"{tot_tok}->{int(seqlens_k.sum().item())}",
                f"{pad_waste_pct:.1f}%",
                f"{sdpa_comp_fwdbwd_ms:.3f}" if sdpa_comp_fwdbwd_ms is not None else "N/A",
                f"{var_comp_fwdbwd_ms:.3f}" if var_comp_fwdbwd_ms is not None else "N/A",
                f"{sp_comp:.2f}x" if sp_comp is not None else "N/A",
                f"{sdpa_eager_fwdbwd_ms:.3f}",
                f"{var_fwdbwd_ms:.3f}",
                f"{sp_eager:.2f}x",
                f"{tflops:.2f}",
                f"{var_vram_mb:.1f} / {sdpa_vram_mb:.1f}",
            ]
        )

    headers = [
        "Scenario",
        "Lq->Lk",
        "Pad%",
        "SDPA+Comp(ms)",
        "Var+Comp(ms)",
        "Comp Speedup",
        "SDPA Eager",
        "Var Eager",
        "Eager Speedup",
        "TFLOP/s",
        "VRAM MB (V/B)",
    ]
    print("\n### VisionSRAAttention2D Fwd+Bwd\n" + format_markdown_table(headers, rows))
    return results


def _benchmark_encoder(
    quick: bool,
    include_compile: bool,
    warmup: int,
    rep: int,
    dev: torch.device,
) -> List[Dict[str, Any]]:
    enc_kwargs = dict(
        in_channels=3,
        patch_size=4,
        stage_dims=(128, 256, 512),
        stage_depths=(2, 2, 2),
        stage_num_heads_q=(2, 4, 8),
        stage_num_heads_kv=(2, 2, 2),
        stage_sr_ratios=(4, 2, 1),
        mlp_ratio=4.0,
    )
    mod_var = VarlenHierarchicalVisionEncoder(**enc_kwargs).to(device=dev, dtype=torch.float16)
    mod_sdpa = SDPAHierarchicalVisionEncoder(**enc_kwargs).to(device=dev, dtype=torch.float16)
    mod_sdpa.load_state_dict(mod_var.state_dict())
    # dynamic=False preserves static seq_len int checks so SDPAHierarchicalVisionEncoder uses aligned FP16 masks
    mod_sdpa_comp = (
        _compile_or_warn(mod_sdpa, "SDPAHierarchicalVisionEncoder", dynamic=False) if include_compile else None
    )
    mod_var_comp = (
        _compile_or_warn(mod_var, "VarlenHierarchicalVisionEncoder", dynamic=False) if include_compile else None
    )

    scenarios = [
        ("128x128 (B=16)", [(128, 128)] * 16),
        ("192x256 (B=12)", [(192, 256)] * 12),
        ("256x256 (B=8)", [(256, 256)] * 8),
        ("384x384 (B=4)", [(384, 384)] * 4),
    ]
    if quick:
        scenarios = [scenarios[0], scenarios[2], scenarios[3]]

    results: List[Dict[str, Any]] = []
    rows: List[List[str]] = []

    print("\n" + "=" * 95)
    print(" PART C: 3-Stage Hierarchical Vision Encoder (128->256->512, sr=(4,2,1))")
    print("=" * 95)

    ds_factor_sq = 16  # 2 stages of 2x2 patch merging -> 4^2 token reduction
    for sname, res_list in scenarios:
        batch, patches_pad_raw, coords_pad, seqlens, pad_waste_pct = _prepare_vision_scenario(
            res_list, patch_size=4, block_align=8, device=dev
        )
        sdpa_seqlens = None if pad_waste_pct <= 1e-6 else seqlens
        b_sz = len(res_list)
        max_len = batch.max_seqlen
        cu_out = torch.div(batch.cu_seqlens, ds_factor_sq, rounding_mode="floor").to(dtype=torch.int32)
        seqlens_out = (cu_out[1:] - cu_out[:-1]).to(dtype=torch.int32)
        max_out = max_len // ds_factor_sq

        try:
            pos_out = torch.arange(max_out, device=dev, dtype=torch.int32).unsqueeze(0)
            valid_out = (pos_out < seqlens_out.unsqueeze(1)).unsqueeze(-1).to(dtype=torch.float16)
            go_pad = torch.randn((b_sz, max_out, 512), device=dev, dtype=torch.float16) * valid_out * 0.1
            patches_p_cpu = batch.patches.cpu()
            go_p_cpu = pack_varlen_tensor(go_pad, cu_out).cpu()
            patches_pad = patches_pad_raw.requires_grad_(True)
            del patches_pad_raw, pos_out, valid_out, batch.patches
            gc.collect()
            torch.cuda.empty_cache()

            sdpa_comp_fwd_ms: Optional[float] = None
            sdpa_comp_fwdbwd_ms: Optional[float] = None
            sdpa_vram_mb = 0.0
            if mod_sdpa_comp is not None:
                def _c_fwd():
                    with torch.no_grad():
                        x_o, _, _ = mod_sdpa_comp(patches_pad, sdpa_seqlens, coords_pad)
                        return x_o

                def _c_fwdbwd():
                    mod_sdpa.zero_grad(set_to_none=True)
                    patches_pad.grad = None
                    x_o, _, _ = mod_sdpa_comp(patches_pad, sdpa_seqlens, coords_pad)
                    x_o.backward(go_pad)
                    return x_o

                sdpa_comp_fwd_ms, _, _ = cuda_benchmark(_c_fwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
                sdpa_comp_fwdbwd_ms, _, _ = cuda_benchmark(_c_fwdbwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
                mod_sdpa.zero_grad(set_to_none=True)
                patches_pad.grad = None
                torch.cuda.empty_cache()
                _, sdpa_vram_mb = measure_peak_memory_mb(_c_fwdbwd)
                mod_sdpa.zero_grad(set_to_none=True)
                patches_pad.grad = None

            def _e_fwd():
                with torch.no_grad():
                    x_o, _, _ = mod_sdpa(patches_pad, sdpa_seqlens, coords_pad)
                    return x_o

            def _e_fwdbwd():
                mod_sdpa.zero_grad(set_to_none=True)
                patches_pad.grad = None
                x_o, _, _ = mod_sdpa(patches_pad, sdpa_seqlens, coords_pad)
                x_o.backward(go_pad)
                return x_o

            sdpa_eager_fwd_ms, _, _ = cuda_benchmark(_e_fwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
            sdpa_eager_fwdbwd_ms, _, _ = cuda_benchmark(_e_fwdbwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
            if mod_sdpa_comp is None:
                mod_sdpa.zero_grad(set_to_none=True)
                patches_pad.grad = None
                torch.cuda.empty_cache()
                _, sdpa_vram_mb = measure_peak_memory_mb(_e_fwdbwd)

            mod_sdpa.zero_grad(set_to_none=True)
            del patches_pad, go_pad, coords_pad, seqlens, seqlens_out, cu_out
            gc.collect()
            torch.cuda.empty_cache()

            patches_p = patches_p_cpu.to(device=dev).requires_grad_(True)
            go_p = go_p_cpu.to(device=dev)
            del patches_p_cpu, go_p_cpu

            var_comp_fwd_ms: Optional[float] = None
            var_comp_fwdbwd_ms: Optional[float] = None
            var_comp_vram_mb: Optional[float] = None
            if mod_var_comp is not None:
                def _vc_fwd():
                    with torch.no_grad():
                        x_o, _, _ = mod_var_comp(patches_p, batch.cu_seqlens, batch.coords, max_seqlen=max_len)
                        return x_o

                def _vc_fwdbwd():
                    mod_var.zero_grad(set_to_none=True)
                    patches_p.grad = None
                    x_o, _, _ = mod_var_comp(patches_p, batch.cu_seqlens, batch.coords, max_seqlen=max_len)
                    x_o.backward(go_p)
                    return x_o

                var_comp_fwd_ms, _, _ = cuda_benchmark(_vc_fwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
                var_comp_fwdbwd_ms, _, _ = cuda_benchmark(_vc_fwdbwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
                mod_var.zero_grad(set_to_none=True)
                patches_p.grad = None
                torch.cuda.empty_cache()
                _, var_comp_vram_mb = measure_peak_memory_mb(_vc_fwdbwd)
                mod_var.zero_grad(set_to_none=True)
                patches_p.grad = None

            def _v_fwd():
                with torch.no_grad():
                    x_o, _, _ = mod_var(patches_p, batch.cu_seqlens, batch.coords, max_seqlen=max_len)
                    return x_o

            def _v_fwdbwd():
                mod_var.zero_grad(set_to_none=True)
                patches_p.grad = None
                x_o, _, _ = mod_var(patches_p, batch.cu_seqlens, batch.coords, max_seqlen=max_len)
                x_o.backward(go_p)
                return x_o

            var_fwd_ms, _, _ = cuda_benchmark(_v_fwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
            var_fwdbwd_ms, _, _ = cuda_benchmark(_v_fwdbwd, warmup=max(4, warmup // 3), rep=max(10, rep // 2))
            mod_var.zero_grad(set_to_none=True)
            patches_p.grad = None
            torch.cuda.empty_cache()
            _, var_eager_vram_mb = measure_peak_memory_mb(_v_fwdbwd)
            mod_var.zero_grad(set_to_none=True)
            del patches_p, go_p
            gc.collect()
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[WARN] Part C skipped (OOM) for {sname}")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise

        var_vram_mb = var_comp_vram_mb if var_comp_vram_mb is not None else var_eager_vram_mb
        sp_comp = (
            sdpa_comp_fwdbwd_ms / max(var_comp_fwdbwd_ms, 1e-6)
            if (sdpa_comp_fwdbwd_ms is not None and var_comp_fwdbwd_ms is not None)
            else None
        )
        sp_eager = sdpa_eager_fwdbwd_ms / max(var_fwdbwd_ms, 1e-6)
        best_var_ms = var_comp_fwdbwd_ms if var_comp_fwdbwd_ms is not None else var_fwdbwd_ms
        img_per_s = b_sz / (best_var_ms * 1e-3)

        results.append(
            {
                "name": sname,
                "B": b_sz,
                "pad_waste_pct": pad_waste_pct,
                "sdpa_comp_fwd_ms": sdpa_comp_fwd_ms,
                "sdpa_comp_fwdbwd_ms": sdpa_comp_fwdbwd_ms,
                "sdpa_eager_fwd_ms": sdpa_eager_fwd_ms,
                "sdpa_eager_fwdbwd_ms": sdpa_eager_fwdbwd_ms,
                "var_comp_fwd_ms": var_comp_fwd_ms,
                "var_comp_fwdbwd_ms": var_comp_fwdbwd_ms,
                "varlen_fwd_ms": var_fwd_ms,
                "varlen_fwdbwd_ms": var_fwdbwd_ms,
                "img_per_s": img_per_s,
                "sdpa_vram_mb": sdpa_vram_mb,
                "var_comp_vram_mb": var_comp_vram_mb,
                "var_eager_vram_mb": var_eager_vram_mb,
                "varlen_vram_mb": var_vram_mb,
            }
        )
        vc_mem_str = f"{var_comp_vram_mb:.1f}" if var_comp_vram_mb is not None else "N/A"
        rows.append(
            [
                sname,
                f"{pad_waste_pct:.1f}%",
                f"{sdpa_comp_fwdbwd_ms:.3f}" if sdpa_comp_fwdbwd_ms is not None else "N/A",
                f"{var_comp_fwdbwd_ms:.3f}" if var_comp_fwdbwd_ms is not None else "N/A",
                f"{sp_comp:.2f}x" if sp_comp is not None else "N/A",
                f"{sdpa_eager_fwdbwd_ms:.3f}",
                f"{var_fwdbwd_ms:.3f}",
                f"{sp_eager:.2f}x",
                f"{img_per_s:,.1f}",
                f"{vc_mem_str} / {var_eager_vram_mb:.1f} / {sdpa_vram_mb:.1f}",
            ]
        )

    headers = [
        "Scenario",
        "Pad%",
        "SDPA+Comp(ms)",
        "Var+Comp(ms)",
        "Comp Speedup",
        "SDPA Eager",
        "Var Eager",
        "Eager Speedup",
        "Img/s (Train)",
        "VRAM MB (Vc/Ve/B)",
    ]
    print("\n### 3-Stage Hierarchical Vision Encoder Fwd+Bwd\n" + format_markdown_table(headers, rows))
    mod_var.cpu()
    mod_sdpa.cpu()
    del mod_var, mod_sdpa, mod_sdpa_comp, mod_var_comp
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_vision_benchmark(
    include_compile: bool = True,
    quick: bool = False,
    warmup: int = 12,
    rep: int = 40,
    save_plot: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run all 3 2D Vision benchmarks (`Self2D`, `SRA2D`, `HierarchicalEncoder`) vs SDPA baselines."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for vision benchmark.")
    if not HAS_CUDA_EXT:
        raise RuntimeError("varlen_transformer._C extension is not compiled.")

    seed_everything(seed)
    dev = torch.device("cuda")

    self2d_results = _benchmark_self2d(quick, include_compile, warmup, rep, dev)
    sra2d_results = _benchmark_sra2d(quick, include_compile, warmup, rep, dev)
    enc_results = _benchmark_encoder(quick, include_compile, warmup, rep, dev)

    if save_plot:
        _save_vision_plot(self2d_results, sra2d_results, enc_results, save_plot)

    return {"self2d": self2d_results, "sra2d": sra2d_results, "encoder": enc_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Vision benchmark for Varlen Attention vs SDPA.")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--rep", type=int, default=40)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--save-plot", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_vision_benchmark(
        include_compile=not args.no_compile,
        quick=args.quick,
        warmup=args.warmup,
        rep=args.rep,
        save_plot=args.save_plot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
