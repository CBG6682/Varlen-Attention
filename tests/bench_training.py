"""Training (Forward & Fwd+Bwd) speed and VRAM benchmark: Varlen Attention (Eager) vs SDPA (+ torch.compile)."""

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
    generate_varlen_seqlens,
    measure_peak_memory_mb,
    pack_varlen_tensor,
    seed_everything,
)
from varlen_transformer import (
    HAS_CUDA_EXT,
    RefSelfAttention1D,
    RoPE1D,
    SDPACrossAttention1D,
    SDPASelfAttention1D,
    VarlenCrossAttention1D,
    VarlenSelfAttention1D,
    build_sdpa_padding_mask,
)


def _compile_or_warn(target: Any, label: str, dynamic: bool = True):
    """Compile a baseline module with TorchInductor; return None on failure."""
    try:
        return torch.compile(target, backend="inductor", dynamic=dynamic)
    except Exception as exc:
        print(f"[WARN] Could not torch.compile({label}): {exc}")
        return None


def _plot_panel_pair(
    ax_lat: Any,
    ax_mem: Any,
    rows: List[Dict[str, Any]],
    labels: List[str],
    title_prefix: str,
) -> None:
    x_idx = list(range(len(labels)))
    width = 0.35
    has_comp = all(r.get("batched_comp_fwdbwd_ms") is not None for r in rows)
    t_varlen = [r["varlen_fwdbwd_ms"] for r in rows]

    if has_comp:
        t_base = [r["batched_comp_fwdbwd_ms"] for r in rows]
        ax_lat.bar([i - width / 2 for i in x_idx], t_base, width, label="SDPA + torch.compile (Baseline)", color="#e63946")
        ax_lat.bar([i + width / 2 for i in x_idx], t_varlen, width, label="Varlen Attention (Eager)", color="#2a9d8f")
        for i, r in enumerate(rows):
            sp = r.get("speedup_vs_comp_fwdbwd", 1.0)
            ax_lat.annotate(
                f"{sp:.2f}x",
                xy=(i + width / 2, t_varlen[i]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
        ax_lat.set_title(f"{title_prefix} Fwd+Bwd Latency vs Compiled SDPA")
    else:
        t_base = [r["batched_fwdbwd_ms"] for r in rows]
        ax_lat.bar([i - width / 2 for i in x_idx], t_base, width, label="SDPA (Eager)", color="#6c757d")
        ax_lat.bar([i + width / 2 for i in x_idx], t_varlen, width, label="Varlen Attention (Eager)", color="#0d6efd")
        for i, r in enumerate(rows):
            sp = r.get("speedup_eager_fwdbwd", 1.0)
            ax_lat.annotate(
                f"{sp:.2f}x",
                xy=(i + width / 2, t_varlen[i]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
        ax_lat.set_title(f"{title_prefix} Fwd+Bwd Latency (Lower is Better)")

    ax_lat.set_ylabel("Latency (ms)")
    ax_lat.set_xticks(x_idx)
    ax_lat.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.4)
    ax_lat.legend(loc="upper left", fontsize=8)

    m_varlen = [r["varlen_vram_mb"] for r in rows]
    m_batched = [r["batched_vram_mb"] for r in rows]
    ax_mem.bar([i - width / 2 for i in x_idx], m_batched, width, label="SDPA (Batched)", color="#f4a261")
    ax_mem.bar([i + width / 2 for i in x_idx], m_varlen, width, label="Varlen Attention (Packed)", color="#264653")
    for i in x_idx:
        delta_pct = (m_varlen[i] / max(m_batched[i], 1e-6) - 1.0) * 100.0
        ann = f"{delta_pct:+.0f}%" if abs(delta_pct) >= 0.5 else "0%"
        ax_mem.annotate(
            ann,
            xy=(i + width / 2, m_varlen[i]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    ax_mem.set_title(f"{title_prefix} Peak VRAM during Fwd+Bwd (Lower is Better)")
    ax_mem.set_ylabel("Peak Memory (MB)")
    ax_mem.set_xticks(x_idx)
    ax_mem.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
    ax_mem.grid(axis="y", linestyle="--", alpha=0.4)
    ax_mem.legend(loc="upper left", fontsize=8)


def _save_training_plot(
    self_results: List[Dict[str, Any]],
    cross_results: List[Dict[str, Any]],
    save_path: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping training plot.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    self_rows = [r for r in self_results if r["dist"] == "skewed"] or self_results
    self_labels = [f"B={r['B']}\nL={r['max_len']}" for r in self_rows]

    if cross_results:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
        _plot_panel_pair(axes[0, 0], axes[0, 1], self_rows, self_labels, "1D Self-Attention")
        cross_labels = [f"B={r['B']}\nLq={r['max_len_q']}\nLk={r['max_len_k']}" for r in cross_results]
        _plot_panel_pair(axes[1, 0], axes[1, 1], cross_results, cross_labels, "1D Cross-Attention")
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
        _plot_panel_pair(ax1, ax2, self_rows, self_labels, "1D Self-Attention")

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f"[INFO] Saved 1D training benchmark plot -> {save_path}")


def _benchmark_cross_training(
    cross_configs: Sequence[Tuple[int, int, int]],
    embed_dim: int,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    distribution: str,
    include_compile: bool,
    warmup: int,
    rep: int,
    dev: torch.device,
) -> List[Dict[str, Any]]:
    mod_var = VarlenCrossAttention1D(
        embed_dim, num_heads_q, num_heads_kv, context_dim=embed_dim
    ).to(device=dev, dtype=torch.float16)
    mod_sdpa = SDPACrossAttention1D(
        embed_dim, num_heads_q, num_heads_kv, context_dim=embed_dim
    ).to(device=dev, dtype=torch.float16)
    mod_sdpa.load_state_dict(mod_var.state_dict())
    mod_sdpa_comp = _compile_or_warn(mod_sdpa, "SDPACrossAttention1D") if include_compile else None

    results: List[Dict[str, Any]] = []
    rows: List[List[str]] = []

    print("\n" + "=" * 95)
    print(" 1D CROSS-ATTENTION TRAINING BENCHMARK: VarlenCrossAttention1D (Eager) vs SDPACrossAttention1D")
    print(f" Config: H_q={num_heads_q}, H_kv={num_heads_kv}, D={head_dim}, context_dim={embed_dim}, dist={distribution}")
    print("=" * 95)

    for b_sz, max_len_q, max_len_k in cross_configs:
        min_q = max_len_q if distribution == "fixed" else max(16, max_len_q // 16)
        min_k = max_len_k if distribution == "fixed" else max(16, max_len_k // 16)
        seqlens_q, cu_q, act_q = generate_varlen_seqlens(b_sz, min_q, max_len_q, distribution=distribution, device=dev)
        seqlens_k, cu_k, act_k = generate_varlen_seqlens(b_sz, min_k, max_len_k, distribution=distribution, device=dev)
        tot_q = int(cu_q[-1].item())
        tot_k = int(cu_k[-1].item())
        pad_q_pct = (1.0 - float(tot_q) / float(b_sz * act_q)) * 100.0
        pad_k_pct = (1.0 - float(tot_k) / float(b_sz * act_k)) * 100.0
        avg_pad_pct = 0.5 * (pad_q_pct + pad_k_pct)

        try:
            pos_q = torch.arange(act_q, device=dev, dtype=torch.int32).unsqueeze(0)
            valid_q = (pos_q < seqlens_q.unsqueeze(1)).unsqueeze(-1).to(dtype=torch.float16)
            pos_k = torch.arange(act_k, device=dev, dtype=torch.int32).unsqueeze(0)
            valid_k = (pos_k < seqlens_k.unsqueeze(1)).unsqueeze(-1).to(dtype=torch.float16)

            xq_pad_raw = torch.randn((b_sz, act_q, embed_dim), device=dev, dtype=torch.float16) * valid_q
            xkv_pad_raw = torch.randn((b_sz, act_k, embed_dim), device=dev, dtype=torch.float16) * valid_k
            go_pad = (torch.randn_like(xq_pad_raw) * 0.1) * valid_q

            if avg_pad_pct <= 1e-6:
                attn_mask = None
            else:
                mask_dtype = torch.float16 if (act_k % 8 == 0) else None
                attn_mask = build_sdpa_padding_mask(
                    seqlens_k, act_k, num_heads_q=num_heads_q, seqlen_q=act_q, dtype=mask_dtype
                )

            xq_packed_cpu = pack_varlen_tensor(xq_pad_raw, cu_q).cpu()
            xkv_packed_cpu = pack_varlen_tensor(xkv_pad_raw, cu_k).cpu()
            go_packed_cpu = pack_varlen_tensor(go_pad, cu_q).cpu()

            xq_pad = xq_pad_raw.requires_grad_(True)
            xkv_pad = xkv_pad_raw.requires_grad_(True)
            del xq_pad_raw, xkv_pad_raw, pos_q, valid_q, pos_k, valid_k
            gc.collect()
            torch.cuda.empty_cache()

            flops_fwd = compute_attention_flops(
                seqlens_q, seqlens_k, num_heads_q=num_heads_q, head_dim=head_dim, is_causal=False, include_backward=False
            )
            flops_fwdbwd = compute_attention_flops(
                seqlens_q, seqlens_k, num_heads_q=num_heads_q, head_dim=head_dim, is_causal=False, include_backward=True
            )

            # SDPA Compiled & Eager
            b_comp_fwd_ms: Optional[float] = None
            b_comp_fwdbwd_ms: Optional[float] = None
            b_vram_mb = 0.0
            if mod_sdpa_comp is not None:
                def _sdpa_comp_fwd():
                    with torch.no_grad():
                        return mod_sdpa_comp(xq_pad, xkv_pad, attn_mask=attn_mask)

                def _sdpa_comp_fwdbwd():
                    mod_sdpa.zero_grad(set_to_none=True)
                    xq_pad.grad = None
                    xkv_pad.grad = None
                    out = mod_sdpa_comp(xq_pad, xkv_pad, attn_mask=attn_mask)
                    out.backward(go_pad)
                    return out

                b_comp_fwd_ms, _, _ = cuda_benchmark(_sdpa_comp_fwd, warmup=max(6, warmup // 2), rep=rep)
                b_comp_fwdbwd_ms, _, _ = cuda_benchmark(_sdpa_comp_fwdbwd, warmup=max(6, warmup // 2), rep=rep)
                mod_sdpa.zero_grad(set_to_none=True)
                xq_pad.grad = None
                xkv_pad.grad = None
                torch.cuda.empty_cache()
                _, b_vram_mb = measure_peak_memory_mb(_sdpa_comp_fwdbwd)
                mod_sdpa.zero_grad(set_to_none=True)
                xq_pad.grad = None
                xkv_pad.grad = None

            def _sdpa_eager_fwd():
                with torch.no_grad():
                    return mod_sdpa(xq_pad, xkv_pad, attn_mask=attn_mask)

            def _sdpa_eager_fwdbwd():
                mod_sdpa.zero_grad(set_to_none=True)
                xq_pad.grad = None
                xkv_pad.grad = None
                out = mod_sdpa(xq_pad, xkv_pad, attn_mask=attn_mask)
                out.backward(go_pad)
                return out

            b_eager_fwd_ms, _, _ = cuda_benchmark(_sdpa_eager_fwd, warmup=warmup, rep=rep)
            b_eager_fwdbwd_ms, _, _ = cuda_benchmark(_sdpa_eager_fwdbwd, warmup=warmup, rep=rep)
            if mod_sdpa_comp is None:
                mod_sdpa.zero_grad(set_to_none=True)
                xq_pad.grad = None
                xkv_pad.grad = None
                torch.cuda.empty_cache()
                _, b_vram_mb = measure_peak_memory_mb(_sdpa_eager_fwdbwd)

            mod_sdpa.zero_grad(set_to_none=True)
            del xq_pad, xkv_pad, go_pad, attn_mask
            gc.collect()
            torch.cuda.empty_cache()

            # VarlenCrossAttention1D Eager
            xq_p = xq_packed_cpu.to(device=dev).requires_grad_(True)
            xkv_p = xkv_packed_cpu.to(device=dev).requires_grad_(True)
            go_p = go_packed_cpu.to(device=dev)
            del xq_packed_cpu, xkv_packed_cpu, go_packed_cpu

            def _var_fwd():
                with torch.no_grad():
                    return mod_var(xq_p, xkv_p, cu_q, cu_k, max_seqlen_q=act_q, max_seqlen_k=act_k)

            def _var_fwdbwd():
                mod_var.zero_grad(set_to_none=True)
                xq_p.grad = None
                xkv_p.grad = None
                out = mod_var(xq_p, xkv_p, cu_q, cu_k, max_seqlen_q=act_q, max_seqlen_k=act_k)
                out.backward(go_p)
                return out

            v_fwd_ms, _, _ = cuda_benchmark(_var_fwd, warmup=warmup, rep=rep)
            v_fwdbwd_ms, _, _ = cuda_benchmark(_var_fwdbwd, warmup=warmup, rep=rep)
            mod_var.zero_grad(set_to_none=True)
            xq_p.grad = None
            xkv_p.grad = None
            torch.cuda.empty_cache()
            _, v_vram_mb = measure_peak_memory_mb(_var_fwdbwd)
            mod_var.zero_grad(set_to_none=True)
            del xq_p, xkv_p, go_p
            gc.collect()
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[WARN] Cross benchmark skipped (OOM) for B={b_sz}, Lq={max_len_q}, Lk={max_len_k}")
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise

        sp_comp_fwdbwd = b_comp_fwdbwd_ms / max(v_fwdbwd_ms, 1e-6) if b_comp_fwdbwd_ms is not None else None
        sp_eager_fwdbwd = b_eager_fwdbwd_ms / max(v_fwdbwd_ms, 1e-6)
        tflops_fwdbwd = compute_tflops(flops_fwdbwd, v_fwdbwd_ms)
        del flops_fwd

        results.append(
            {
                "B": b_sz,
                "max_len_q": act_q,
                "max_len_k": act_k,
                "pad_waste_pct": avg_pad_pct,
                "batched_comp_fwd_ms": b_comp_fwd_ms,
                "batched_comp_fwdbwd_ms": b_comp_fwdbwd_ms,
                "speedup_vs_comp_fwdbwd": sp_comp_fwdbwd,
                "batched_fwd_ms": b_eager_fwd_ms,
                "varlen_fwd_ms": v_fwd_ms,
                "batched_fwdbwd_ms": b_eager_fwdbwd_ms,
                "varlen_fwdbwd_ms": v_fwdbwd_ms,
                "speedup_eager_fwdbwd": sp_eager_fwdbwd,
                "tflops_fwdbwd": tflops_fwdbwd,
                "varlen_vram_mb": v_vram_mb,
                "batched_vram_mb": b_vram_mb,
            }
        )

        rows.append(
            [
                str(b_sz),
                f"{act_q}/{act_k}",
                f"{avg_pad_pct:.1f}%",
                f"{b_comp_fwdbwd_ms:.3f}" if b_comp_fwdbwd_ms is not None else "N/A",
                f"{v_fwdbwd_ms:.3f}",
                f"{sp_comp_fwdbwd:.2f}x" if sp_comp_fwdbwd is not None else "N/A",
                f"{b_eager_fwdbwd_ms:.3f}",
                f"{sp_eager_fwdbwd:.2f}x",
                f"{tflops_fwdbwd:.2f}",
                f"{v_vram_mb:.1f} / {b_vram_mb:.1f}",
            ]
        )

    headers = [
        "B",
        "MaxLq/Lk",
        "Pad%",
        "SDPA+Comp(ms)",
        "Varlen(ms)",
        "vs Comp",
        "SDPA Eager",
        "vs Eager",
        "TFLOP/s",
        "VRAM MB (V/B)",
    ]
    print("\n### Cross-Attention 1D Forward + Backward (Speed & Peak VRAM)\n" + format_markdown_table(headers, rows))
    return results


def run_training_benchmark(
    batch_sizes: Sequence[int] = (4, 8, 16),
    max_lens: Sequence[int] = (512, 1024, 2048),
    distributions: Sequence[str] = ("fixed",),
    cross_configs: Sequence[Tuple[int, int, int]] = ((4, 512, 1024), (8, 512, 1024), (8, 1024, 2048), (16, 512, 1024)),
    num_heads_q: int = 16,
    num_heads_kv: int = 4,
    head_dim: int = 64,
    is_causal: bool = True,
    use_rope: bool = True,
    include_compile: bool = True,
    include_cross: bool = True,
    include_varlen_ref: bool = False,
    warmup: int = 15,
    rep: int = 50,
    save_plot: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run 1D Self-Attention & Cross-Attention training benchmarks vs SDPA (+ torch.compile)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training benchmark.")
    if not HAS_CUDA_EXT:
        raise RuntimeError("varlen_transformer._C extension is not compiled.")

    seed_everything(seed)
    dev = torch.device("cuda")
    embed_dim = num_heads_q * head_dim

    max_table_len = max(max_lens) + 64
    rope = RoPE1D(head_dim, max_seq_len=max_table_len, device=dev) if use_rope else None

    mod_varlen = VarlenSelfAttention1D(
        embed_dim, num_heads_q, num_heads_kv, is_causal=is_causal
    ).to(device=dev, dtype=torch.float16)
    mod_batched = SDPASelfAttention1D(
        embed_dim, num_heads_q, num_heads_kv, is_causal=is_causal
    ).to(device=dev, dtype=torch.float16)
    mod_batched.load_state_dict(mod_varlen.state_dict())

    mod_vref = None
    if include_varlen_ref:
        mod_vref = RefSelfAttention1D(
            embed_dim, num_heads_q, num_heads_kv, is_causal=is_causal
        ).to(device=dev, dtype=torch.float16)
        mod_vref.load_state_dict(mod_varlen.state_dict())

    mod_batched_comp = _compile_or_warn(mod_batched, "SDPASelfAttention1D") if include_compile else None

    self_results: List[Dict[str, Any]] = []
    table_rows: List[List[str]] = []
    fwd_rows: List[List[str]] = []

    print("\n" + "=" * 95)
    print(" 1D SELF-ATTENTION TRAINING BENCHMARK: VarlenSelfAttention1D (Eager) vs SDPASelfAttention1D")
    print(f" Config: H_q={num_heads_q}, H_kv={num_heads_kv}, D={head_dim}, causal={is_causal}, rope={use_rope}")
    print(" Baseline: SDPASelfAttention1D + torch.compile(backend='inductor', dynamic=True)")
    print("=" * 95)

    for dist in distributions:
        for b_sz in batch_sizes:
            for max_len in max_lens:
                min_len = max(16, max_len // 16)
                seqlens, cu_seqlens, actual_max = generate_varlen_seqlens(
                    b_sz, min_len, max_len, distribution=dist, device=dev
                )
                total_tokens = int(cu_seqlens[-1].item())
                pad_waste_pct = (1.0 - float(total_tokens) / float(b_sz * actual_max)) * 100.0

                pos_ids = torch.arange(actual_max, device=dev, dtype=torch.int32).unsqueeze(0)
                valid_tok_mask = (pos_ids < seqlens.unsqueeze(1)).unsqueeze(-1).to(dtype=torch.float16)

                x_padded_raw = torch.randn((b_sz, actual_max, embed_dim), device=dev, dtype=torch.float16) * valid_tok_mask
                go_padded = (torch.randn_like(x_padded_raw) * 0.1) * valid_tok_mask
                mask_dtype = torch.float16 if (actual_max % 8 == 0) else None
                attn_mask = (
                    None
                    if (is_causal or pad_waste_pct <= 1e-6)
                    else build_sdpa_padding_mask(
                        seqlens, actual_max, num_heads_q=num_heads_q, seqlen_q=actual_max, dtype=mask_dtype
                    )
                )

                x_packed_cpu = pack_varlen_tensor(x_padded_raw, cu_seqlens).cpu()
                go_packed_cpu = pack_varlen_tensor(go_padded, cu_seqlens).cpu()

                x_padded = x_padded_raw.requires_grad_(True)
                del x_padded_raw, pos_ids, valid_tok_mask
                gc.collect()
                torch.cuda.empty_cache()

                active_flops_fwd = compute_attention_flops(
                    seqlens, seqlens, num_heads_q=num_heads_q, head_dim=head_dim, is_causal=is_causal, include_backward=False
                )
                active_flops_fwdbwd = compute_attention_flops(
                    seqlens, seqlens, num_heads_q=num_heads_q, head_dim=head_dim, is_causal=is_causal, include_backward=True
                )

                try:
                    b_comp_fwd_ms: Optional[float] = None
                    b_comp_fwdbwd_ms: Optional[float] = None
                    b_vram_mb = 0.0
                    if mod_batched_comp is not None:
                        def _batched_comp_fwd():
                            with torch.no_grad():
                                return mod_batched_comp(x_padded, rope_1d=rope, attn_mask=attn_mask)

                        def _batched_comp_fwdbwd():
                            mod_batched.zero_grad(set_to_none=True)
                            x_padded.grad = None
                            out = mod_batched_comp(x_padded, rope_1d=rope, attn_mask=attn_mask)
                            out.backward(go_padded)
                            return out

                        b_comp_fwd_ms, _, _ = cuda_benchmark(_batched_comp_fwd, warmup=max(6, warmup // 2), rep=rep)
                        b_comp_fwdbwd_ms, _, _ = cuda_benchmark(_batched_comp_fwdbwd, warmup=max(6, warmup // 2), rep=rep)
                        mod_batched.zero_grad(set_to_none=True)
                        x_padded.grad = None
                        torch.cuda.empty_cache()
                        _, b_vram_mb = measure_peak_memory_mb(_batched_comp_fwdbwd)
                        mod_batched.zero_grad(set_to_none=True)
                        x_padded.grad = None

                    def _batched_eager_fwd():
                        with torch.no_grad():
                            return mod_batched(x_padded, rope_1d=rope, attn_mask=attn_mask)

                    def _batched_eager_fwdbwd():
                        mod_batched.zero_grad(set_to_none=True)
                        x_padded.grad = None
                        out = mod_batched(x_padded, rope_1d=rope, attn_mask=attn_mask)
                        out.backward(go_padded)
                        return out

                    b_eager_fwd_ms, _, _ = cuda_benchmark(_batched_eager_fwd, warmup=warmup, rep=rep)
                    b_eager_fwdbwd_ms, _, _ = cuda_benchmark(_batched_eager_fwdbwd, warmup=warmup, rep=rep)
                    if mod_batched_comp is None:
                        mod_batched.zero_grad(set_to_none=True)
                        x_padded.grad = None
                        torch.cuda.empty_cache()
                        _, b_vram_mb = measure_peak_memory_mb(_batched_eager_fwdbwd)

                    mod_batched.zero_grad(set_to_none=True)
                    del x_padded, go_padded, attn_mask
                    gc.collect()
                    torch.cuda.empty_cache()

                    x_packed = x_packed_cpu.to(device=dev).requires_grad_(True)
                    go_packed = go_packed_cpu.to(device=dev)
                    del x_packed_cpu, go_packed_cpu

                    def _varlen_eager_fwd():
                        with torch.no_grad():
                            return mod_varlen(x_packed, cu_seqlens, max_seqlen=actual_max, rope_1d=rope)

                    def _varlen_eager_fwdbwd():
                        mod_varlen.zero_grad(set_to_none=True)
                        x_packed.grad = None
                        out = mod_varlen(x_packed, cu_seqlens, max_seqlen=actual_max, rope_1d=rope)
                        out.backward(go_packed)
                        return out

                    v_eager_fwd_ms, _, _ = cuda_benchmark(_varlen_eager_fwd, warmup=warmup, rep=rep)
                    v_eager_fwdbwd_ms, _, _ = cuda_benchmark(_varlen_eager_fwdbwd, warmup=warmup, rep=rep)
                    mod_varlen.zero_grad(set_to_none=True)
                    x_packed.grad = None
                    torch.cuda.empty_cache()
                    _, v_vram_mb = measure_peak_memory_mb(_varlen_eager_fwdbwd)

                    vref_fwdbwd_ms: Optional[float] = None
                    if mod_vref is not None and actual_max <= 1024:
                        def _vref_fwdbwd():
                            mod_vref.zero_grad(set_to_none=True)
                            x_packed.grad = None
                            out = mod_vref(x_packed, cu_seqlens, max_seqlen=actual_max, rope_1d=rope)
                            out.backward(go_packed)
                            return out

                        vref_fwdbwd_ms, _, _ = cuda_benchmark(_vref_fwdbwd, warmup=3, rep=15)
                        mod_vref.zero_grad(set_to_none=True)

                    mod_varlen.zero_grad(set_to_none=True)
                    del x_packed, go_packed
                    gc.collect()
                    torch.cuda.empty_cache()
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        print(f"[WARN] Self benchmark skipped (OOM) for dist={dist}, B={b_sz}, L={max_len}")
                        mod_batched.zero_grad(set_to_none=True)
                        mod_varlen.zero_grad(set_to_none=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                    raise

                speedup_vs_comp_fwdbwd = (
                    b_comp_fwdbwd_ms / max(v_eager_fwdbwd_ms, 1e-6) if b_comp_fwdbwd_ms is not None else None
                )
                speedup_vs_comp_fwd = (
                    b_comp_fwd_ms / max(v_eager_fwd_ms, 1e-6) if b_comp_fwd_ms is not None else None
                )
                speedup_eager_fwdbwd = b_eager_fwdbwd_ms / max(v_eager_fwdbwd_ms, 1e-6)
                speedup_eager_fwd = b_eager_fwd_ms / max(v_eager_fwd_ms, 1e-6)

                tflops_fwd = compute_tflops(active_flops_fwd, v_eager_fwd_ms)
                tflops_fwdbwd = compute_tflops(active_flops_fwdbwd, v_eager_fwdbwd_ms)

                self_results.append(
                    {
                        "dist": dist,
                        "B": b_sz,
                        "max_len": actual_max,
                        "total_tokens": total_tokens,
                        "pad_waste_pct": pad_waste_pct,
                        "batched_comp_fwd_ms": b_comp_fwd_ms,
                        "speedup_vs_comp_fwd": speedup_vs_comp_fwd,
                        "batched_comp_fwdbwd_ms": b_comp_fwdbwd_ms,
                        "speedup_vs_comp_fwdbwd": speedup_vs_comp_fwdbwd,
                        "batched_fwd_ms": b_eager_fwd_ms,
                        "varlen_fwd_ms": v_eager_fwd_ms,
                        "speedup_eager_fwd": speedup_eager_fwd,
                        "batched_fwdbwd_ms": b_eager_fwdbwd_ms,
                        "varlen_fwdbwd_ms": v_eager_fwdbwd_ms,
                        "speedup_eager_fwdbwd": speedup_eager_fwdbwd,
                        "vref_fwdbwd_ms": vref_fwdbwd_ms,
                        "tflops_fwd": tflops_fwd,
                        "tflops_fwdbwd": tflops_fwdbwd,
                        "varlen_vram_mb": v_vram_mb,
                        "batched_vram_mb": b_vram_mb,
                    }
                )

                comp_sp_str = f"{speedup_vs_comp_fwdbwd:.2f}x" if speedup_vs_comp_fwdbwd is not None else "N/A"
                b_comp_str = f"{b_comp_fwdbwd_ms:.3f}" if b_comp_fwdbwd_ms is not None else "N/A"
                table_rows.append(
                    [
                        dist,
                        str(b_sz),
                        str(actual_max),
                        f"{pad_waste_pct:.1f}%",
                        b_comp_str,
                        f"{v_eager_fwdbwd_ms:.3f}",
                        comp_sp_str,
                        f"{b_eager_fwdbwd_ms:.3f}",
                        f"{speedup_eager_fwdbwd:.2f}x",
                        f"{tflops_fwdbwd:.2f}",
                        f"{v_vram_mb:.1f} / {b_vram_mb:.1f}",
                    ]
                )

                comp_fwd_sp_str = f"{speedup_vs_comp_fwd:.2f}x" if speedup_vs_comp_fwd is not None else "N/A"
                b_comp_fwd_str = f"{b_comp_fwd_ms:.3f}" if b_comp_fwd_ms is not None else "N/A"
                fwd_rows.append(
                    [
                        dist,
                        str(b_sz),
                        str(actual_max),
                        f"{pad_waste_pct:.1f}%",
                        b_comp_fwd_str,
                        f"{v_eager_fwd_ms:.3f}",
                        comp_fwd_sp_str,
                        f"{b_eager_fwd_ms:.3f}",
                        f"{speedup_eager_fwd:.2f}x",
                        f"{tflops_fwd:.2f}",
                    ]
                )

    headers_fwdbwd = [
        "Dist",
        "B",
        "MaxLen",
        "Pad%",
        "SDPA+Comp(ms) [Base]",
        "Varlen Eager(ms) [Ours]",
        "vs Comp",
        "SDPA Eager",
        "vs Eager",
        "TFLOP/s",
        "VRAM MB (V/B)",
    ]
    headers_fwd = [
        "Dist",
        "B",
        "MaxLen",
        "Pad%",
        "SDPA+Comp Fwd(ms)",
        "Varlen Eager Fwd(ms)",
        "vs Comp",
        "SDPA Eager Fwd",
        "vs Eager",
        "Fwd TFLOP/s",
    ]

    print("\n### Self-Attention 1D Forward + Backward (Speed & Peak VRAM)\n" + format_markdown_table(headers_fwdbwd, table_rows))
    print("\n### Self-Attention 1D Forward-Only (Speed & TFLOP/s)\n" + format_markdown_table(headers_fwd, fwd_rows))

    cross_results: List[Dict[str, Any]] = []
    if include_cross:
        mod_varlen.cpu()
        mod_batched.cpu()
        del mod_varlen, mod_batched, mod_batched_comp
        gc.collect()
        torch.cuda.empty_cache()
        cross_dist = distributions[0] if distributions else "fixed"
        cross_results = _benchmark_cross_training(
            cross_configs=cross_configs,
            embed_dim=embed_dim,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            distribution=cross_dist,
            include_compile=include_compile,
            warmup=warmup,
            rep=rep,
            dev=dev,
        )

    if save_plot:
        _save_training_plot(self_results, cross_results, save_plot)

    return {"self": self_results, "cross": cross_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="1D Training benchmark for Varlen Attention vs SDPA.")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--max-lens", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--distributions", nargs="+", default=["fixed"])
    parser.add_argument("--num-heads-q", type=int, default=16)
    parser.add_argument("--num-heads-kv", type=int, default=4)
    parser.add_argument("--no-causal", action="store_true")
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--skip-cross", action="store_true")
    parser.add_argument("--include-varlen-ref", action="store_true")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--rep", type=int, default=50)
    parser.add_argument("--save-plot", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training_benchmark(
        batch_sizes=args.batch_sizes,
        max_lens=args.max_lens,
        distributions=args.distributions,
        num_heads_q=args.num_heads_q,
        num_heads_kv=args.num_heads_kv,
        is_causal=not args.no_causal,
        use_rope=not args.no_rope,
        include_compile=not args.no_compile,
        include_cross=not args.skip_cross,
        include_varlen_ref=args.include_varlen_ref,
        warmup=args.warmup,
        rep=args.rep,
        save_plot=args.save_plot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
