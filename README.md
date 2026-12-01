<h1 align="center">
  <img src="docs/images/title.svg" alt="Varlen-Attention" width="720">
</h1>

<p align="center"><em>Pure THD 1D and 2D Z-order variable-length FlashAttention, fused RoPE1D and RoPE2D, Paged KV Cache, and C++ fused GQA projections for NVIDIA Turing (SM75).</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/Varlen-Attention?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=E91E63" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Varlen-Attention?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Varlen-Attention?style=flat&logo=nvidia&logoColor=white&labelColor=454545&color=E91E63" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/Varlen-Attention?style=flat&logo=github&logoColor=white&labelColor=454545&color=E91E63" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/C%2B%2B20-00599C.svg?style=flat&logo=cplusplus&logoColor=white" alt="C++20">
</p>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Architecture and module design](#architecture-and-module-design)
- [Requirements](#requirements)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Benchmarks](#benchmarks)
- [Demo and verification](#demo-and-verification)
- [Project structure](#project-structure)
- [License](#license)

</details>

---

## Overview

**Varlen Attention** (`varlen_transformer`) provides zero-padding variable-length FlashAttention in pure packed `THD` (`(Total_L, H, 64)`) layout, fused non-interleaved `RoPE1D` and `RoPE2D`, Paged KV Cache (`PAGE_SIZE = 16`), Pure-Sequence Z-order Hierarchical Vision with Spatial-Reduction Attention (`SRA`), and bias-free C++ fused GQA linear projections for NVIDIA Turing (`SM75`). All 17 CUDA operators are registered through both direct `PYBIND11_MODULE` eager bindings and `TORCH_LIBRARY` + `FakeTensor` specs so every module runs in pure eager mode and under `torch.compile`.

- 🎯 **Built for Turing (`SM75`):** Targets Tesla T4 and RTX 20 series GPUs using CuTe `SM75_16x8x8_F32F16F16F32_TN` MMA atoms within a `16 KB` forward and `56.25 KB` (`57,600 B`) backward dynamic shared memory budget.
- ⚡ **Zero-compile eager fusion:** Executes bias-free QKV/output `Linear` projections, GQA attention, RoPE rotation, and Paged KV cache operations inside C++ (`src/gqa_fused.cu`, `src/kv_cache.cu`).
- 🧭 **Dedicated single-responsibility modules:** Separates `VarlenSelfAttention1D`, `VarlenCrossAttention1D`, `VarlenCausalDecoderAttention1D`, `VarlenVisionSelfAttention2D`, `VarlenVisionSRAAttention2D`, `RoPE1D`, and `RoPE2D` into focused classes with invariant signatures and return types.
- 🧩 **Pure-sequence Z-order vision:** Packs variable-resolution rectangular images into `(Total_patch, P*P*C)` Z-order tokens (`pack_images_zorder`) so linear `ZOrderSpatialReduction` and `2x2` `ZOrderPatchMerging` run as contiguous slices without zero-padding or image-grid reshaping.

---

## Architecture and module design

### Core CUDA kernels and 2D RoPE channel layout

The core attention kernels (`src/mha_fwd.cu`, `src/mha_bwd.cu`) parameterize `RopeMode::{None, RoPE1D, RoPE2D}` at compile time while keeping SMEM consumption invariant. For `head_dim = 64`, `RoPE2D` packs Y-axis frequencies into channels `(0..15, 32..47)` and X-axis frequencies into `(16..31, 48..63)`, matching the warp-shuffle `(d, d + 32)` rotation so per-token `cos_q`/`sin_q` and `cos_k`/`sin_k` tables require zero extra registers or shared memory in either `Self2D` (`Lq == Lk`) or `SRA` (`Lq != Lk`).

### Module inventory (bias-free, `head_dim = 64`)

| Module | File | Purpose and contract |
| :--- | :--- | :--- |
| `RoPE1D`, `RoPE2D` | `varlen_transformer/rope.py` | Separated 1D sequence table cache and 2D `(y, x)` frequency generator (`forward` / `apply`) |
| `VarlenKVCache` | `varlen_transformer/kv_cache.py` | Paged raw KV pool (`PAGE_SIZE = 16`, `head_dim = 64`) with `for_prefill`, `from_packed`, `append`, and PyTree support |
| `VarlenSelfAttention1D` | `varlen_transformer/attention_1d.py` | 1D GQA encoder or causal training attention (`Tensor -> Tensor`, optional `RoPE1D` + per-sequence `offsets`) |
| `VarlenCrossAttention1D` | `varlen_transformer/attention_1d.py` | 1D GQA cross-attention (`Total_Lq != Total_Lk`, configurable `context_dim`) |
| `VarlenCausalDecoderAttention1D` | `varlen_transformer/attention_1d.py` | Explicit `.prefill(...) -> (Tensor, VarlenKVCache)` and `.decode(...) -> Tensor` (`forward` raises `NotImplementedError`) |
| `pack_images_zorder`, `unpack_tokens_zorder` | `varlen_transformer/vision.py` | Variable-resolution rectangular image packing `(Total_patch, P*P*C)` and inverse spatial unpacking |
| `ZOrderPatchEmbed`, `ZOrderPatchMerging`, `ZOrderSpatialReduction` | `varlen_transformer/vision.py` | Bias-free patch embedding, `2x2` hierarchical downsampling, and linear `R*R -> 1` spatial reduction |
| `VarlenVisionSelfAttention2D`, `VarlenVisionSRAAttention2D` | `varlen_transformer/vision.py` | 2D bidirectional self-attention and SRA cross-attention with fused `RoPE2D` |
| `VarlenVisionBlock`, `VarlenHierarchicalVisionEncoder` | `varlen_transformer/vision.py` | Pre-norm Z-order vision block and multi-stage hierarchical encoder |
| `Ref*`, `SDPA*` baselines | `varlen_transformer/reference.py` | Pure-PyTorch loop references (`Ref*`) and padded `SDPA*` baselines sharing identical `state_dict` keys |

---

## Requirements

| Component | Minimum | Notes |
| :--- | :--- | :--- |
| GPU | NVIDIA Turing (`SM75`) | Targets Tesla T4 / RTX 20 series; builds with `compute_75` PTX forward compatibility |
| CUDA Toolkit | CUDA `11.8+` | Compiled with `nvcc` and CUTLASS/CuTe (`third_party/cutlass`) |
| PyTorch | `2.0.0+` | C++20 default (`setup.py` falls back to C++17 on legacy PyTorch `< 2.1`) |
| Python | `3.10+` | Requires `setuptools>=61.0`, `wheel`, `ninja` |

---

## Getting started

```bash
git clone --recursive https://github.com/CBG6682/Varlen-Attention.git
cd Varlen-Attention
pip install -r requirements.txt
```

Build and install the CUDA extension in editable mode from source (set `FORCE_REBUILD=1` whenever CUDA kernels change):

```bash
FORCE_REBUILD=1 pip install --no-deps --no-build-isolation -e .
```

Optional reusable wheel packaging into `wheels/`:

```bash
FORCE_REBUILD=1 python -m pip wheel --no-deps --no-build-isolation -w wheels .
```

---

## Usage

### 1D Self-Attention, Cross-Attention, and Causal Decoder

```python
import torch
from varlen_transformer import (
    RoPE1D,
    VarlenCausalDecoderAttention1D,
    VarlenCrossAttention1D,
    VarlenSelfAttention1D,
)

device, dtype = "cuda", torch.float16
d_model, h_q, h_kv = 1024, 16, 4

rope_1d = RoPE1D(head_dim=64, max_seq_len=2048, device=device)
cu_seqlens = torch.tensor([0, 128, 640, 705], dtype=torch.int32, device=device)
x = torch.randn((705, d_model), device=device, dtype=dtype, requires_grad=True)

# 1) 1D Self-Attention (Causal or Encoder training)
self_attn = VarlenSelfAttention1D(d_model, h_q, h_kv, is_causal=True).to(device=device, dtype=dtype)
out_self = self_attn(x, cu_seqlens, max_seqlen=512, rope_1d=rope_1d)
out_self.sum().backward()

# 2) 1D Cross-Attention (Total_Lq != Total_Lk, custom context_dim)
cross_attn = VarlenCrossAttention1D(d_model, h_q, h_kv, context_dim=512).to(device=device, dtype=dtype)
x_kv = torch.randn((320, 512), device=device, dtype=dtype, requires_grad=True)
cu_k = torch.tensor([0, 100, 220, 320], dtype=torch.int32, device=device)
out_cross = cross_attn(x.detach().requires_grad_(True), x_kv, cu_seqlens, cu_k, max_seqlen_q=512, max_seqlen_k=120)
out_cross.sum().backward()

# 3) 1D Causal Decoder (Prefill + Paged KV Decode)
decoder = VarlenCausalDecoderAttention1D(d_model, h_q, h_kv).to(device=device, dtype=dtype)
with torch.no_grad():
    prefill_out, kv_cache = decoder.prefill(x.detach(), cu_seqlens, max_seqlen=512, rope_1d=rope_1d)
    x_step = torch.randn((3, d_model), device=device, dtype=dtype)
    step_out = decoder.decode(x_step, kv_cache, rope_1d=rope_1d)
```

### 2D Z-Order Vision Attention and Hierarchical Encoder

```python
import torch
from varlen_transformer import (
    RoPE2D,
    VarlenHierarchicalVisionEncoder,
    VarlenVisionSRAAttention2D,
    VarlenVisionSelfAttention2D,
    pack_images_zorder,
    unpack_tokens_zorder,
)

device, dtype = "cuda", torch.float16
images = [
    torch.randn((3, 64, 96), device=device, dtype=dtype),
    torch.randn((3, 128, 128), device=device, dtype=dtype),
    torch.randn((3, 192, 160), device=device, dtype=dtype),
]

encoder = VarlenHierarchicalVisionEncoder(
    in_channels=3,
    patch_size=4,
    stage_dims=(128, 256, 512),
    stage_depths=(2, 2, 2),
    stage_num_heads_q=(2, 4, 8),
    stage_num_heads_kv=(2, 2, 2),
    stage_sr_ratios=(4, 2, 1),
).to(device=device, dtype=dtype)

batch = pack_images_zorder(images, patch_size=4, block_align=encoder.required_block_align, dtype=dtype)
features, cu_out, coords_out = encoder.encode_batch(batch)
feature_grids = unpack_tokens_zorder(features, batch, downsample_factor=encoder.downsample_factor, crop_valid=True)

# Standalone 2D Self-Attention & 2D SRA Attention
rope_2d = RoPE2D(head_dim=64, device=device)
tokens = torch.randn((batch.patches.shape[0], 256), device=device, dtype=dtype)
self_2d = VarlenVisionSelfAttention2D(256, num_heads_q=4, num_heads_kv=2).to(device=device, dtype=dtype)
sra_2d = VarlenVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).to(device=device, dtype=dtype)

out_self_2d = self_2d(tokens, batch.cu_seqlens, batch.coords, rope_2d, max_seqlen=batch.max_seqlen)
out_sra_2d = sra_2d(tokens, batch.cu_seqlens, batch.coords, rope_2d, max_seqlen=batch.max_seqlen)
```

### Weight-matched Reference and SDPA Baselines

Every `Varlen*` module pairs with `Ref*` and `SDPA*` classes that share exact `state_dict` keys for numerical parity checking and fair benchmarking:

```python
from varlen_transformer import RefVisionSRAAttention2D, SDPAVisionSRAAttention2D, VarlenVisionSRAAttention2D

varlen_mod = VarlenVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).cuda().half()
ref_mod = RefVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).cuda().half()
sdpa_mod = SDPAVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).cuda().half()

ref_mod.load_state_dict(varlen_mod.state_dict())
sdpa_mod.load_state_dict(varlen_mod.state_dict())
```

---

## Benchmarks

The benchmark scripts compare each pure-eager `Varlen*` module against native PyTorch `SDPA*` baselines (both eager and `torch.compile(backend="inductor")`, using `8`-element aligned FP16 additive masks to activate `SDPBackend.EFFICIENT_ATTENTION` on `SM75`).

| Benchmark suite | Script | Covered modules | Default plot output |
| :--- | :--- | :--- | :--- |
| 1D Training | `tests/bench_training.py` | `VarlenSelfAttention1D`, `VarlenCrossAttention1D` vs `SDPA*` | `assets/bench_1d_training.png` |
| 1D Inference | `tests/bench_inference.py` | Paged Decode `Lq=1`, `VarlenCausalDecoderAttention1D` E2E Prefill + 32-step Decode vs `SDPA*` | `assets/bench_1d_inference.png` |
| 2D Vision | `tests/bench_vision.py` | `VarlenVisionSelfAttention2D`, `VarlenVisionSRAAttention2D`, `VarlenHierarchicalVisionEncoder` vs `SDPA*` | `assets/bench_vision.png` |

> [!NOTE]
> Updated Tesla T4 (`SM75`) benchmark tables and plots for all 1D and 2D Vision modules are generated directly by executing [benchmark/demo.ipynb](benchmark/demo.ipynb) (or the commands below) on an NVIDIA Turing GPU.

```bash
# 1D Training (Self + Cross)
python tests/bench_training.py --batch-sizes 4 8 16 --max-lens 512 1024 2048 --distributions skewed uniform --save-plot assets/bench_1d_training.png

# 1D Inference (Cold-L2 Paged Decode + E2E Prefill/Generation)
python tests/bench_inference.py --batch-sizes 1 8 32 64 --max-lens 128 256 1024 2048 4096 --num-heads-q 32 --num-heads-kv 8 --distributions skewed uniform --gen-steps 32 --save-plot assets/bench_1d_inference.png

# 2D Vision (Self2D, SRA2D, 3-Stage Hierarchical Encoder)
python tests/bench_vision.py --save-plot assets/bench_vision.png
```

---

## Demo and verification

Run the 7-group numerical correctness suite (`RoPE1D`/`RoPE2D` + 2D kernels, Z-order packing & downsampling, 1D Self & Core, 1D Cross, Paged KV & Causal Decoder, 2D Vision modules vs `Ref*`/`SDPA*`, and all 17 `TORCH_LIBRARY` `FakeTensor` + `torch.compile(fullgraph=True)` checks) or open the interactive Colab notebook [benchmark/demo.ipynb](benchmark/demo.ipynb):

```bash
python tests/test_correctness.py
```

Pass `--quick` for a fast compact subset:

```bash
python tests/test_correctness.py --quick
```

---

## Project structure

```text
Varlen-Attention/
├── include/                  # CUDA/CuTe headers (mha_common.cuh, mha_ops.cuh)
├── src/                      # CUDA/C++ kernels & bindings (mha_fwd, mha_bwd, kv_cache, mha_decode, gqa_fused, binding)
├── varlen_transformer/       # Python package (ops, rope, kv_cache, attention_1d, vision, reference, __init__)
├── tests/                    # Correctness & benchmark suites (utils, test_correctness, bench_training, bench_inference, bench_vision)
├── benchmark/                # End-to-end Colab demo notebook (demo.ipynb) and Nsight profiles
├── assets/                   # Benchmark chart output directory
├── docs/images/              # Animated SVG title (title.svg)
├── wheels/                   # Optional locally packaged wheel directory
├── setup.py
├── requirements.txt
└── LICENSE                   # Apache License 2.0
```

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
