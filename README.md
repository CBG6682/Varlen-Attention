<h1 align="center">
  <img src="docs/images/title.svg" alt="Varlen-Attention" width="720">
</h1>

<p align="center"><em>Zero-padding 1D sequence and 2D Z-order hierarchical vision FlashAttention with fused RoPE1D/RoPE2D and Paged KV Cache for NVIDIA Turing (SM75).</em></p>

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

<div align="center">

| **6.37x** | **20.39x** | **8.82x** | **8.54x** |
|:---:|:---:|:---:|:---:|
| faster 1D cross-attn training | faster paged `L_q=1` decode | faster E2E generation TPOT | faster 2D vision SRA (-91% VRAM) |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Benchmarks](#benchmarks)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Demo and verification](#demo-and-verification)
- [Project structure](#project-structure)
- [License](#license)

</details>

---

## Overview

**Varlen Attention** (`varlen_transformer`) provides variable-length FlashAttention without padding waste across both 1D sequences and 2D multi-resolution vision batches on NVIDIA Turing (`SM75`). Every task is exposed as a standalone bias-free module (`head_dim = 64`) with separated `RoPE1D` and `RoPE2D`, native PyTorch autograd, `torch.compile` compatibility, and exact weight-matched `Ref*` and `SDPA*` baselines.

- 🎯 **Zero-padding 1D & 2D execution:** Operates directly on packed `(Total_L, H, 64)` sequences and Z-order image patch streams `(Total_patch, P*P*C)` instead of padded rectangular batches.
- 🧩 **Separated single-purpose modules:** Dedicated classes for 1D self-attention (`VarlenSelfAttention1D`), 1D cross-attention (`VarlenCrossAttention1D`), autoregressive causal decoding (`VarlenCausalDecoderAttention1D` with Paged `VarlenKVCache`), 2D self/SRA attention (`VarlenVisionSelfAttention2D`, `VarlenVisionSRAAttention2D`), and multi-stage vision backbones (`VarlenHierarchicalVisionEncoder`).
- ⚡ **Pure eager speed with `torch.compile` support:** Runs out of the box in eager mode while remaining compatible with `torch.compile(fullgraph=True)`.

---

## Benchmarks

> [!NOTE]
> **Environment:** Measured on **NVIDIA Tesla T4 (15 GB, `SM75`)** with **PyTorch `2.14.1+cu130`**, **CUDA `13.0`**, Driver `580.82.07`, FP16 precision, `head_dim = 64`, `bias = False`.
> **Baseline:** Weight-matched `SDPA*` modules compiled with `torch.compile(backend="inductor")`, using `8`-element aligned FP16 additive padding masks (`SDPBackend.EFFICIENT_ATTENTION` verified) on padded batches. All `Varlen*` modules run in **pure Eager** mode.

### 1D Self-Attention and Cross-Attention training (`bench_training.py`)

**Self-Attention 1D (`Fwd+Bwd`, `H_q = 16, H_kv = 4, D = 64, causal = True, RoPE1D`)**

| Dist | `B` | `MaxLen` | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| skewed | 4 | 508 | 39.8% | 2.922 | **1.580** | 1.85x | 3.269 | 2.27 | **54.1** / 79.4 (-32%) |
| skewed | 4 | 1945 | 59.9% | 16.214 | **5.883** | 2.76x | 18.771 | 5.24 | **90.9** / 235.9 (-61%) |
| skewed | 8 | 481 | 61.7% | 4.654 | **1.926** | 2.42x | 5.871 | 1.87 | **58.8** / 127.0 (-54%) |
| skewed | 8 | 2020 | 59.2% | 33.410 | **12.305** | 2.72x | 39.132 | 5.44 | **160.6** / 445.4 (-64%) |
| skewed | 16 | 471 | 72.1% | 8.577 | **2.403** | **3.57x** | 10.965 | 1.63 | **71.0** / 222.7 (**-68%**) |
| skewed | 16 | 1015 | 53.8% | 24.123 | **10.646** | 2.27x | 29.745 | 4.10 | **177.5** / 445.6 (-60%) |
| skewed | 16 | 2041 | 52.0% | 71.063 | **31.988** | 2.22x | 82.823 | **5.65** | **337.9** / 863.7 (-61%) |
| uniform | 8 | 1381 | 41.3% | 20.441 | **11.258** | 1.82x | 24.522 | 4.52 | **157.4** / 314.8 (-50%) |
| uniform | 16 | 1794 | 50.3% | 62.461 | **25.233** | 2.48x | 74.383 | 4.55 | **310.7** / 764.5 (-59%) |

*(Forward-only Self-Attention reaches **5.59x** speedup over compiled SDPA at `B=16, MaxLen=471` and up to **7.10 TFLOP/s** at `B=4, MaxLen=1945`.)*

**Cross-Attention 1D (`Fwd+Bwd`, `H_q = 16, H_kv = 4, D = 64, context_dim = 1024`)**

| `B` | `MaxLq` / `Lk` | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 104 / 301 | 18.2% | 1.927 | **0.987** | 1.95x | 1.636 | 1.20 | **127.3** / 131.4 (-3%) |
| 8 | 495 / 1009 | 55.9% | 10.127 | **3.325** | 3.05x | 10.416 | 3.76 | **162.2** / 262.5 (-38%) |
| 8 | 992 / 1940 | 61.8% | 30.149 | **4.731** | **6.37x** | 30.757 | **4.17** | **192.3** / 408.4 (**-53%**) |
| 16 | 512 / 1017 | 60.4% | 20.015 | **4.670** | 4.29x | 20.221 | 2.89 | **198.1** / 416.9 (-52%) |

<p align="center">
  <img src="assets/bench_1d_training.png" alt="1D Self-Attention and Cross-Attention training latency and peak VRAM comparison on Tesla T4" width="90%">
</p>

**Result analysis:** Padded `SDPA` wastes quadratic compute across both query and key padding tokens (`B * MaxLen` or `B * MaxLq * MaxLk`) and materializes full padded activation tensors for backward pass. Packing sequences eliminates padding computation and cuts activation memory by **50–68%** in Self-Attention and **38–53%** in Cross-Attention at high skew. Cross-Attention gains an even larger speedup (**6.37x**) than causal Self-Attention because every padded `(query, key)` pair in bidirectional cross-attention contributes full attention work in the baseline.

---

### 1D Inference — Paged Decode and End-to-End Generation (`bench_inference.py`)

**Cold-L2 Paged Decode Attention (`L_q = 1`, `H_q = 32, H_kv = 8, D = 64, RoPE1D`)**

| Dist | `B` | `MaxK` | `TotalLk` | `SDPA+Comp` (ms) ↓ | `Paged Eager` (ms) ↓ | vs Comp ↑ | vs Eager ↑ | BW (GB/s) ↑ | Throughput (tok/s) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 1 | 38 | 38 | 0.159 | **0.008** | **20.39x** | 7.10x | 11.0 | 128,074 |
| skewed | 1 | 68 | 68 | 0.395 | **0.020** | 19.34x | 8.64x | 7.2 | 48,905 |
| skewed | 1 | 3712 | 3712 | 0.943 | **0.109** | 8.62x | 7.64x | 69.6 | 9,145 |
| skewed | 8 | 996 | 5286 | 1.057 | **0.098** | 10.80x | 9.81x | 111.3 | 81,726 |
| skewed | 8 | 3923 | 11989 | 1.959 | **0.186** | 10.52x | 10.68x | 132.1 | 42,941 |
| skewed | 32 | 126 | 1546 | 0.270 | **0.033** | 8.26x | 6.33x | 104.9 | 979,432 |
| skewed | 32 | 1018 | 15593 | 1.731 | **0.173** | 10.02x | 10.75x | **186.4** | 185,219 |
| skewed | 64 | 128 | 3970 | 0.503 | **0.065** | 7.73x | 7.71x | 133.0 | **983,284** |
| skewed | 64 | 1021 | 17934 | 3.829 | **0.205** | 18.71x | **18.13x** | 182.0 | 312,647 |
| skewed | 64 | 4050 | 86245 | 14.720 | **2.487** | 5.92x | 5.89x | 71.2 | 25,735 |
| uniform | 64 | 4080 | 143272 | 15.006 | **4.460** | 3.36x | 3.36x | 65.9 | 14,350 |

**End-to-End Prefill (`TTFT`) + 32-Step Generation (`TPOT`) + Peak VRAM (`H_q = 32, H_kv = 8, embed_dim = 2048`)**

| `B` | `MaxL` | Pad (%) | Base TTFT (ms) ↓ | Ours TTFT (ms) ↓ | Base TPOT (ms) ↓ | Ours TPOT (ms) ↓ | Base E2E (ms) ↓ | Ours E2E (ms) ↓ | E2E VRAM (`Ours` / `Base`, MB) ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 207 | 0.0% | **0.46** | 0.61 (0.75x) | 0.463 | **0.119** (3.90x) | 15.38 | **4.22** (3.65x) | **55.4** / 56.7 (-2%) |
| 1 | 1002 | 0.0% | 2.23 | **1.13** (1.98x) | 0.468 | **0.136** (3.43x) | 15.73 | **5.92** (2.66x) | **72.0** / 77.9 (-8%) |
| 4 | 1988 | 41.3% | 14.21 | **8.05** (1.77x) | 1.313 | **0.219** (5.99x) | 56.69 | **14.87** (3.81x) | **150.1** / 265.7 (-43%) |
| 16 | 998 | 56.6% | 22.54 | **11.37** (1.98x) | 2.356 | **0.303** (7.78x) | 98.10 | **21.05** (4.66x) | **209.4** / 473.2 (-56%) |
| 32 | 125 | 65.4% | 4.29 | **1.18** (**3.64x**) | 0.835 | **0.200** (4.18x) | 31.02 | **8.67** (3.58x) | **88.8** / 159.3 (-44%) |
| 32 | 511 | 65.4% | 19.38 | **8.02** (2.42x) | 2.391 | **0.302** (7.91x) | 96.30 | **17.99** (5.35x) | **187.7** / 483.4 (-61%) |
| 64 | 510 | 65.6% | 39.64 | **15.01** (2.64x) | 4.646 | **0.527** (**8.82x**) | 188.12 | **32.33** (**5.82x**) | **321.6** / 915.6 (**-65%**) |
| 96 | 255 | 62.1% | 27.60 | **11.65** (2.37x) | 3.769 | **0.502** (7.51x) | 149.42 | **27.87** (5.36x) | **274.8** / 699.7 (-61%) |

<p align="center">
  <img src="assets/bench_1d_inference.png" alt="Inference paged decode latency, E2E TTFT/TPOT, and peak VRAM comparison on Tesla T4" width="90%">
</p>

**Result analysis:** In `L_q = 1` decoding, speedups reach **18.7x–20.4x** for short-to-medium contexts because paged decoding removes Python dispatch overhead and avoids concatenating or expanding GQA key/value heads across steps. At very large KV lengths (`TotalLk > 86K` at `B = 64, MaxK = 4080`), decode becomes memory-bandwidth bound on T4 (`3.36x–5.92x`), matching the active-token reduction ratio between paged reads and padded GQA expansion. End-to-end generation (`32` steps) achieves up to **8.82x** faster TPOT and **5.82x** lower total latency with **65%** lower peak VRAM, while only a single short prompt (`B = 1, MaxL = 207, Pad = 0%`) shows slightly slower prefill (`0.61 ms` vs `0.46 ms`) yet still finishes `3.65x` faster end-to-end thanks to fast decode steps.

---

### 2D Vision Attention and Hierarchical Encoder (`bench_vision.py`)

**`VarlenVisionSelfAttention2D` (`Fwd+Bwd`, `d_model = 512, H_q = 8, H_kv = 2, patch_size = 16`)**

| Scenario | Tokens | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mix 128-384 (B=16)` | 2432 | 73.6% | 8.700 | **1.684** | 5.17x | 8.121 | 3.59 | **43.7** / 220.8 (-80%) |
| `Mix 128-512 (B=16)` | 3584 | 78.1% | 22.796 | **3.144** | **7.25x** | 19.228 | 5.57 | **55.3** / 490.0 (**-89%**) |
| `Mix Rect (B=12)` | 3136 | 66.0% | 10.767 | **2.446** | 4.40x | 9.693 | 4.33 | **50.8** / 249.7 (-80%) |
| `Unif 384 (B=8)` | 4608 | 0.0% | 3.697 | **3.671** | 1.01x | 4.541 | 5.18 | **66.2** / 79.4 (-17%) |
| `Unif 512 (B=8)` | 8192 | 0.0% | **8.980** | 9.200 | 0.98x | 10.436 | **6.54** | **101.6** / 125.4 (-19%) |

**`VarlenVisionSRAAttention2D` (`Fwd+Bwd`, `d_model = 256, H_q = 4, H_kv = 2, patch_size = 4`)**

| Scenario | `Lq -> Lk` | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SR4 Mix 64-256 (B=12)` | 8448 -> 528 | 82.8% | 9.660 | **2.912** | 3.32x | 12.784 | 1.50 | **61.7** / 261.8 (-76%) |
| `SR4 Mix 64-384 (B=8)` | 13056 -> 816 | 82.3% | 29.697 | **5.384** | 5.52x | 27.502 | 3.77 | **85.5** / 709.8 (-88%) |
| `SR4 Unif 256 (B=8)` | 32768 -> 2048 | 0.0% | **7.234** | 7.831 | 0.92x | 9.363 | 3.84 | **178.4** / 181.8 (-2%) |
| `SR2 Mix 64-256 (B=12)` | 8448 -> 2112 | 82.8% | 31.926 | **3.738** | **8.54x** | 27.025 | 4.67 | **63.2** / 676.2 (**-91%**) |
| `SR2 Unif 256 (B=8)` | 32768 -> 8192 | 0.0% | **16.957** | 18.610 | 0.91x | 19.959 | **6.46** | **188.9** / 197.7 (-4%) |

**`VarlenHierarchicalVisionEncoder` (`Fwd+Bwd`, 3 stages `128 -> 256 -> 512`, `sr = (4, 2, 1)`, depths `(2, 2, 2)`)**

| Scenario | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | Img/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mix MultiRes (B=16)` | 79.7% | 53.158 | **15.613** | 3.40x | 70.330 | **1,024.8** | **255.4** / 964.9 (-74%) |
| `Mix HighRes (B=8)` | 79.5% | 74.015 | **19.793** | **3.74x** | 92.492 | 404.2 | **274.8** / 1080.5 (**-75%**) |
| `Mix Rect (B=12)` | 70.0% | 52.980 | **19.812** | 2.67x | 68.852 | 605.7 | **329.4** / 925.7 (-64%) |
| `Unif 256 (B=8)` | 0.0% | **30.743** | 34.150 | 0.90x | 39.056 | 234.3 | 534.6 / **513.2** (+4%) |

<p align="center">
  <img src="assets/bench_vision.png" alt="2D Vision Self2D, SRA2D, and 3-Stage Hierarchical Encoder latency and VRAM on Tesla T4" width="90%">
</p>

**Result analysis:** Multi-resolution and rectangular vision batches exhibit extreme quadratic token imbalance (`66–83%` padding waste in standard batched attention). Z-order packed execution avoids computing attention over dummy patches, yielding **4.40x–8.54x** speedups on standalone layers (**80–91%** less VRAM) and **2.67x–3.74x** speedups across the full 3-stage encoder (**64–75%** less VRAM, saving ~`806 MB` on `Mix HighRes`). On fixed-resolution `Unif 256/512` batches (`0%` padding), packed varlen still beats eager `SDPA` (`1.07x–1.24x`), while `torch.compile` edges slightly ahead (`0.90x–0.98x`) because Inductor fuses surrounding `LayerNorm`, `GELU`, and MLP ops when zero padding is present.

---

## Getting started

### Requirements

- **GPU:** NVIDIA Turing (`SM75`) or newer CUDA GPU (tested on Tesla T4, CUDA `13.0`, PyTorch `2.14.1+cu130`).
- **Software:** Python `3.10+`, PyTorch `2.0.0+` with CUDA, `ninja`, `wheel`, `setuptools`.

### Installation

```bash
git clone --recursive https://github.com/CBG6682/Varlen-Attention.git
cd Varlen-Attention
pip install -r requirements.txt
FORCE_REBUILD=1 pip install --no-deps --no-build-isolation -e .
```

To also package a reusable wheel into `wheels/`:

```bash
FORCE_REBUILD=1 python setup.py build_ext --inplace
FORCE_REBUILD=0 python -m pip wheel --no-deps --no-build-isolation -w wheels .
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

# 2) 1D Cross-Attention (Total_Lq != Total_Lk, configurable context_dim)
cross_attn = VarlenCrossAttention1D(d_model, h_q, h_kv, context_dim=512).to(device=device, dtype=dtype)
x_kv = torch.randn((320, 512), device=device, dtype=dtype, requires_grad=True)
cu_k = torch.tensor([0, 100, 220, 320], dtype=torch.int32, device=device)
out_cross = cross_attn(x.detach().requires_grad_(True), x_kv, cu_seqlens, cu_k, max_seqlen_q=512, max_seqlen_k=120)
out_cross.sum().backward()

# 3) 1D Causal Decoder (explicit .prefill and .decode with Paged KV Cache)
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

# Standalone 2D Self-Attention & Spatial-Reduction Attention
rope_2d = RoPE2D(head_dim=64, device=device)
tokens = torch.randn((batch.patches.shape[0], 256), device=device, dtype=dtype)
self_2d = VarlenVisionSelfAttention2D(256, num_heads_q=4, num_heads_kv=2).to(device=device, dtype=dtype)
sra_2d = VarlenVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).to(device=device, dtype=dtype)

out_self_2d = self_2d(tokens, batch.cu_seqlens, batch.coords, rope_2d, max_seqlen=batch.max_seqlen)
out_sra_2d = sra_2d(tokens, batch.cu_seqlens, batch.coords, rope_2d, max_seqlen=batch.max_seqlen)
```

### Weight-matched Reference and SDPA Baselines

Every `Varlen*` module shares identical `state_dict` keys with its `Ref*` (pure-PyTorch) and `SDPA*` (padded batched SDPA) counterparts:

```python
from varlen_transformer import RefVisionSRAAttention2D, SDPAVisionSRAAttention2D, VarlenVisionSRAAttention2D

varlen_mod = VarlenVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).cuda().half()
ref_mod = RefVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).cuda().half()
sdpa_mod = SDPAVisionSRAAttention2D(256, num_heads_q=4, num_heads_kv=2, sr_ratio=4).cuda().half()

ref_mod.load_state_dict(varlen_mod.state_dict())
sdpa_mod.load_state_dict(varlen_mod.state_dict())
```

---

## Demo and verification

Run the full 7-group correctness test suite or open the executed Colab notebook [benchmark/demo.ipynb](benchmark/demo.ipynb):

```bash
python tests/test_correctness.py
```

Reproduce the benchmark tables and plots:

```bash
python tests/bench_training.py --batch-sizes 4 8 16 --max-lens 512 1024 2048 --distributions skewed uniform --save-plot assets/bench_1d_training.png
python tests/bench_inference.py --batch-sizes 1 8 32 64 --max-lens 128 256 1024 2048 4096 --num-heads-q 32 --num-heads-kv 8 --distributions skewed uniform --gen-steps 32 --save-plot assets/bench_1d_inference.png
python tests/bench_vision.py --save-plot assets/bench_vision.png
```

---

## Project structure

```text
Varlen-Attention/
├── include/                  # C++/CUDA headers
├── src/                      # CUDA kernels & PyTorch bindings
├── varlen_transformer/       # Separated 1D, 2D Vision, RoPE1D/2D, KV cache & Ref/SDPA modules
├── tests/                    # 7-group correctness tests & 1D/2D benchmarks
├── benchmark/                # Colab notebook (demo.ipynb)
├── assets/                   # Benchmark charts (bench_1d_training.png, bench_1d_inference.png, bench_vision.png)
├── docs/images/              # Title SVG
├── wheels/                   # Optional packaged wheel output directory
├── setup.py
├── requirements.txt
└── LICENSE                   # Apache License 2.0
```

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
