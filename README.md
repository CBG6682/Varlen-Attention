<h1 align="center">
  <img src="Assets/title.svg" alt="Varlen-Attention" width="720">
</h1>

<p align="center"><em>Zero-padding 1D sequence and 2D Z-order vision FlashAttention benchmarks on NVIDIA Turing (SM75).</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/Varlen-Attention?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=E91E63" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Varlen-Attention?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Varlen-Attention?style=flat&logoColor=white&labelColor=454545&color=E91E63" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/Varlen-Attention?style=flat&logoColor=white&labelColor=454545&color=E91E63" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/C%2B%2B-00599C.svg?style=flat&logo=cplusplus&logoColor=white" alt="C++">
</p>

<div align="center">

| **2.83x** | **13.48x** | **4.41x** | **1.66x** |
|:---:|:---:|:---:|:---:|
| faster 1D fwd (`1.57x` Fwd+Bwd) | faster paged `L_q=1` decode | faster E2E generation TPOT | faster 2D vision (`1.07x` encoder) |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Benchmarks](#benchmarks)
- [Performance analysis and limitations](#performance-analysis-and-limitations)
- [Installation and quick start](#installation-and-quick-start)
- [License](#license)

</details>

---

## Overview

**Varlen-Attention** (`varlen_transformer`) provides variable-length FlashAttention modules for 1D sequences and 2D multi-resolution vision batches on NVIDIA Turing (`SM75`). This README reports verified latency, throughput, effective bandwidth, and peak VRAM measurements against weight-matched `SDPA*` baselines.

- **Target hardware and precision:** NVIDIA Tesla T4 (`15 GB`, `SM75`), `FP16`, `head_dim = 64`, `bias = False`.
- **Benchmarked workloads:** 1D causal Self-Attention and Cross-Attention training, 1D cold-L2 paged decode and end-to-end generation (`TTFT` + 32-step `TPOT`), 2D Self-Attention, 2D Spatial-Reduction Attention (`SRA`), and a 3-stage Hierarchical Vision Encoder.
- **Baseline protocol:** All comparisons run at `0.0%` padding (`attn_mask = None` on `SDPA*`) against both eager `SDPA` and `torch.compile(backend="inductor")` `SDPA` (`SDPBackend.EFFICIENT_ATTENTION`).

---

## Benchmarks

> [!NOTE]
> **Environment:** NVIDIA Tesla T4 (`15 GB`, `SM75`), PyTorch `2.14.1+cu130`, CUDA `13.0`, Driver `580.82.07`, `FP16`, `head_dim = 64`, `bias = False`.
> **Baseline:** `SDPA*` baselines run weight-matched with `0.0%` padding (equal lengths or resolutions per batch) in both eager and compiled (`torch.compile(backend="inductor")`) modes; `Varlen*` runs in pure eager mode unless noted (`Var+Comp` on 2D `SRA` and the 3-stage encoder). All numbers match the executed notebook [benchmark/demo.ipynb](benchmark/demo.ipynb).

### 1D self-attention and cross-attention training

**Self-Attention 1D (`Fwd+Bwd`, `H_q = 16`, `H_kv = 4`, `D = 64`, `causal = True`, `RoPE1D`)**

| Dist | `B` | `MaxLen` | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | vs Eager ↑ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 4 | 512 | 0.0% | 3.984 | **2.544** | **1.57x** | 3.431 | **1.35x** | 2.96 | **70.0** / 79.5 (-12%) |
| fixed | 4 | 1024 | 0.0% | 6.761 | **6.437** | 1.05x | 8.139 | 1.26x | 4.67 | **110.3** / 132.3 (-17%) |
| fixed | 4 | 2048 | 0.0% | 18.978 | **18.068** | 1.05x | 21.664 | 1.20x | **6.66** | **190.8** / 236.8 (-19%) |
| fixed | 8 | 512 | 0.0% | 5.388 | **4.973** | 1.08x | 6.697 | 1.35x | 3.03 | **110.3** / 132.3 (-17%) |
| fixed | 8 | 1024 | 0.0% | 13.594 | **12.933** | 1.05x | 16.328 | 1.26x | 4.65 | **190.8** / 236.8 (-19%) |
| fixed | 8 | 2048 | 0.0% | 38.280 | **36.450** | 1.05x | 43.962 | 1.21x | 6.60 | **351.8** / 445.9 (-21%) |
| fixed | 16 | 512 | 0.0% | 10.949 | **10.386** | 1.05x | 13.812 | 1.33x | 2.90 | **190.8** / 236.8 (-19%) |
| fixed | 16 | 1024 | 0.0% | 27.237 | **26.688** | 1.02x | 33.596 | 1.26x | 4.51 | **351.8** / 445.9 (-21%) |
| fixed | 16 | 2048 | 0.0% | 81.138 | **80.801** | 1.00x | 94.320 | 1.17x | 5.96 | **673.8** / 863.9 (**-22%**) |

Forward-only 1D Self-Attention reaches **1.09x–2.83x** speedup over compiled `SDPA`, **1.43x–2.22x** over eager `SDPA`, and up to **8.01 TFLOP/s** at `B = 4, MaxLen = 2048`.

**Cross-Attention 1D (`Fwd+Bwd`, `H_q = 16`, `H_kv = 4`, `D = 64`, `context_dim = 1024`)**

| `B` | `MaxLq` / `Lk` | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | vs Eager ↑ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 512 / 1024 | 0.0% | 5.274 | **4.323** | **1.22x** | 5.365 | 1.24x | 6.95 | **276.9** / 296.1 (-6%) |
| 8 | 512 / 1024 | 0.0% | 10.474 | **8.781** | 1.19x | 10.787 | 1.23x | 6.85 | **329.1** / 372.3 (-12%) |
| 8 | 1024 / 2048 | 0.0% | 32.199 | **26.718** | 1.21x | 33.461 | **1.25x** | **9.00** | **433.3** / 524.8 (**-17%**) |
| 16 | 512 / 1024 | 0.0% | 20.218 | **19.502** | 1.04x | 21.869 | 1.12x | 6.17 | **433.3** / 524.8 (**-17%**) |

<p align="center">
  <img src="Assets/bench_1d_training.png" alt="1D Self-Attention and Cross-Attention training latency and peak VRAM comparison on Tesla T4" width="85%">
</p>

- **1D training summary:** Eager `Varlen` outperforms compiled `SDPA` across all tested `Fwd+Bwd` shapes (**1.00x–1.57x** Self-Attention, **1.04x–1.22x** Cross-Attention) with **12–22%** and **6–17%** lower peak VRAM, respectively.

### 1D inference: paged decode and end-to-end generation

**Cold-L2 Paged Decode Attention (`L_q = 1`, `H_q = 32`, `H_kv = 8`, `D = 64`, `RoPE1D`, `Pad = 0.0%`)**

| Dist | `B` | `MaxK` | `TotalLk` | `SDPA+Comp` (ms) ↓ | `Paged Eager` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | vs Eager ↑ | BW (GB/s) ↑ | Throughput (tok/s) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 1 | 128 | 128 | 0.385 | **0.037** | 10.35x | 0.130 | 3.49x | 7.3 | 26,916 |
| fixed | 1 | 256 | 256 | 0.359 | **0.027** | **13.48x** | 0.088 | 3.31x | 20.0 | 37,560 |
| fixed | 1 | 1024 | 1024 | 0.377 | **0.049** | 7.73x | 0.219 | 4.50x | 43.2 | 20,519 |
| fixed | 1 | 4096 | 4096 | 0.911 | **0.117** | 7.80x | 0.757 | 6.48x | 71.9 | 8,559 |
| fixed | 8 | 128 | 1024 | 0.238 | **0.036** | 6.56x | 0.116 | 3.20x | 59.6 | 220,459 |
| fixed | 8 | 2048 | 16384 | 1.518 | **0.191** | 7.94x | 1.473 | **7.70x** | 175.8 | 41,841 |
| fixed | 8 | 4096 | 32768 | 1.718 | **0.371** | 4.63x | 1.764 | 4.75x | 180.8 | 21,537 |
| fixed | 32 | 128 | 4096 | 0.358 | **0.062** | 5.80x | 0.205 | 3.31x | 140.1 | **518,135** |
| fixed | 32 | 1024 | 32768 | 1.605 | **0.348** | 4.62x | 1.662 | 4.78x | **193.8** | 92,073 |
| fixed | 32 | 4096 | 131072 | 6.815 | **4.095** | 1.66x | 6.900 | 1.68x | 65.6 | 7,815 |
| fixed | 64 | 128 | 8192 | 0.580 | **0.145** | 3.99x | 0.457 | 3.15x | 119.0 | 440,044 |
| fixed | 64 | 1024 | 65536 | 3.457 | **0.702** | 4.92x | 3.445 | 4.90x | 191.8 | 91,108 |
| fixed | 64 | 2048 | 131072 | 7.002 | **3.715** | 1.88x | 6.986 | 1.88x | 72.4 | 17,226 |
| fixed | 64 | 4096 | 262144 | 14.103 | **8.923** | 1.58x | 14.318 | 1.60x | 60.2 | 7,172 |

**End-to-End Prefill (`TTFT`) + 32-Step Generation (`TPOT`) + Peak VRAM (`H_q = 32`, `H_kv = 8`, `embed_dim = 2048`)**

| `B` | `MaxL` | Pad (%) | Base TTFT (ms) ↓ | Ours TTFT (ms) ↓ | Base TPOT (ms) ↓ | Ours TPOT (ms) ↓ | Base E2E (ms) ↓ | Ours E2E (ms) ↓ | E2E VRAM (`Ours` / `Base`, MB) ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1024 | 0.0% | 2.28 | **0.99** (2.31x) | 0.413 | **0.137** (3.02x) | 15.86 | **6.02** (**2.63x**) | **71.4** / 78.3 (-9%) |
| 1 | 2048 | 0.0% | 3.18 | **2.48** (1.28x) | 0.462 | **0.181** (2.55x) | 18.68 | **9.59** (1.95x) | **91.4** / 105.3 (-13%) |
| 4 | 1024 | 0.0% | 7.35 | 7.35 (1.00x) | 0.718 | **0.207** (3.46x) | 29.20 | **13.52** (2.16x) | **131.8** / 159.3 (-17%) |
| 4 | 2048 | 0.0% | 17.97 | **16.48** (1.09x) | 1.288 | **0.314** (4.10x) | 58.38 | **26.71** (2.19x) | **211.8** / 267.3 (-21%) |
| 8 | 1024 | 0.0% | 14.94 | **13.51** (1.11x) | 1.240 | **0.308** (4.03x) | 54.03 | **23.55** (2.29x) | **212.3** / 267.3 (-21%) |
| 16 | 256 | 0.0% | 6.21 | **3.79** (1.64x) | 0.724 | **0.216** (3.36x) | 28.35 | **12.64** (2.24x) | **133.3** / 159.3 (-16%) |
| 16 | 1024 | 0.0% | 25.26 | **22.70** (1.11x) | 2.233 | **0.507** (**4.41x**) | 97.19 | **39.13** (2.48x) | **375.3** / 483.3 (-22%) |
| 32 | 512 | 0.0% | 22.31 | **21.03** (1.06x) | 2.312 | **0.573** (4.04x) | 96.45 | **39.72** (2.43x) | **375.4** / 483.4 (-22%) |
| 64 | 256 | 0.0% | 21.42 | **20.18** (1.06x) | 2.486 | **0.650** (3.83x) | 102.14 | **40.16** (2.54x) | **379.5** / 483.5 (-22%) |
| 64 | 512 | 0.0% | 46.83 | **42.56** (1.10x) | 4.564 | **1.090** (4.19x) | 194.67 | **78.09** (2.49x) | **699.5** / 915.5 (**-24%**) |
| 96 | 256 | 0.0% | 31.89 | **29.65** (1.08x) | 3.623 | **0.895** (4.05x) | 148.72 | **58.56** (2.54x) | **543.6** / 699.6 (-22%) |

<p align="center">
  <img src="Assets/bench_1d_inference.png" alt="Inference paged decode latency, E2E TTFT/TPOT, and peak VRAM comparison on Tesla T4" width="85%">
</p>

- **1D inference summary:** Cold-L2 `L_q = 1` paged decode runs **1.58x–13.48x** faster than compiled `SDPA`, peaking at **193.8 GB/s** effective bandwidth and **518,135 tok/s**. End-to-end generation accelerates `TPOT` by **2.55x–4.41x** and total latency by **1.95x–2.63x** with **9–24%** lower peak VRAM.

### 2D vision attention and hierarchical encoder

**`VarlenVisionSelfAttention2D` (`Fwd+Bwd`, `d_model = 512`, `H_q = 8`, `H_kv = 2`, `patch_size = 16`)**

| Scenario | Tokens | Pad (%) | `SDPA+Comp` (ms) ↓ | `Varlen` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | vs Eager ↑ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `128x128 (B=16)` | 1024 | 0.0% | 1.254 | **0.760** | 1.65x | 1.610 | **2.12x** | 0.62 | **29.3** / 33.8 (-13%) |
| `256x256 (B=16)` | 4096 | 0.0% | 3.209 | **1.934** | **1.66x** | 2.888 | 1.49x | 3.89 | **61.3** / 72.8 (-16%) |
| `256x384 (B=12)` | 4608 | 0.0% | 2.957 | **2.606** | 1.13x | 3.719 | 1.43x | 4.87 | **66.4** / 80.5 (-18%) |
| `384x384 (B=8)` | 4608 | 0.0% | 3.616 | **3.158** | 1.14x | 4.381 | 1.39x | 6.02 | **66.4** / 79.5 (-16%) |
| `512x512 (B=8)` | 8192 | 0.0% | 8.739 | **7.631** | 1.15x | 10.451 | 1.37x | 7.88 | **102.6** / 126.1 (**-19%**) |
| `768x768 (B=4)` | 9216 | 0.0% | 18.343 | **16.128** | 1.14x | 20.197 | 1.25x | **9.44** | **114.8** / 140.3 (-18%) |

**`VarlenVisionSRAAttention2D` (`Fwd+Bwd`, `d_model = 256`, `H_q = 4`, `H_kv = 2`, `patch_size = 4`)**

| Scenario | `Lq -> Lk` | Pad (%) | `SDPA+Comp` (ms) ↓ | `Var Eager` (ms) ↓ | vs Comp ↑ | `SDPA Eager` (ms) ↓ | vs Eager ↑ | `Var+Comp` (ms) ↓ | TFLOP/s ↑ | VRAM (`V` / `B`, MB) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SR4 128x128 (B=16)` | 16384 -> 1024 | 0.0% | 3.038 | **2.201** | 1.38x | 3.365 | **1.53x** | 2.963 | 1.71 | **86.8** / 102.8 (**-16%**) |
| `SR4 192x256 (B=12)` | 36864 -> 2304 | 0.0% | 7.181 | 7.253 | 0.99x | 9.859 | 1.36x | **7.107** | 3.50 | **182.4** / 203.1 (-10%) |
| `SR4 256x256 (B=8)` | 32768 -> 2048 | 0.0% | 7.418 | 6.988 | 1.06x | 10.039 | 1.44x | **6.836** | 4.30 | **164.6** / 182.8 (-10%) |
| `SR4 384x384 (B=4)` | 36864 -> 2304 | 0.0% | 12.810 | 12.360 | 1.04x | 15.582 | 1.26x | **12.118** | 6.16 | **182.9** / 203.3 (-10%) |
| `SR2 128x128 (B=16)` | 16384 -> 4096 | 0.0% | 5.560 | **3.643** | **1.53x** | 5.159 | 1.42x | 4.998 | 4.13 | **97.5** / 109.6 (-11%) |
| `SR2 256x256 (B=8)` | 32768 -> 8192 | 0.0% | 16.662 | 14.739 | 1.13x | 19.159 | 1.30x | **14.622** | **8.16** | **174.2** / 198.4 (-12%) |

**`VarlenHierarchicalVisionEncoder` (`Fwd+Bwd`, 3 stages `128 -> 256 -> 512`, `sr = (4, 2, 1)`, depths `(2, 2, 2)`)**

| Scenario | Pad (%) | `SDPA+Comp` (ms) ↓ | `Var+Comp` (ms) ↓ | Comp Speedup ↑ | `SDPA Eager` (ms) ↓ | `Var Eager` (ms) ↓ | Eager Speedup ↑ | Img/s ↑ | VRAM (`Vc` / `Ve` / `B`, MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `128x128 (B=16)` | 0.0% | 12.750 | **12.448** | 1.02x | 17.316 | 14.818 | 1.17x | **1,285.4** | **282.3** / 289.8 / 288.4 (-2%) |
| `192x256 (B=12)` | 0.0% | 32.154 | **30.102** | **1.07x** | 41.597 | 34.628 | **1.20x** | 398.6 | **574.1** / 591.7 / 586.8 (-2%) |
| `256x256 (B=8)` | 0.0% | 29.864 | **28.528** | 1.05x | 38.674 | 32.760 | 1.18x | 280.4 | **508.5** / 524.9 / 520.8 (-2%) |
| `384x384 (B=4)` | 0.0% | 40.849 | **38.832** | 1.05x | 50.583 | 43.384 | 1.17x | 103.0 | **574.1** / 591.7 / 584.5 (-2%) |

<p align="center">
  <img src="Assets/bench_vision.png" alt="2D Vision Self2D, SRA2D, and 3-Stage Hierarchical Encoder latency and VRAM comparison on Tesla T4" width="85%">
</p>

- **2D vision summary:** `VarlenVisionSelfAttention2D` delivers **1.13x–1.66x** speedup over compiled `SDPA` (up to **9.44 TFLOP/s**) with **13–19%** lower VRAM. `VarlenVisionSRAAttention2D` reaches **1.26x–1.53x** vs eager `SDPA` (**0.99x–1.53x** vs compiled) with **10–16%** VRAM savings, and the 3-stage encoder achieves **1.02x–1.07x** vs compiled `SDPA` (**1.17x–1.20x** vs eager, up to **1,285.4 img/s**) with **~2%** lower VRAM.

---

## Performance analysis and limitations

- **Hardware, dtype, and shape scope:** All measurements target NVIDIA Tesla T4 (`SM75`, `15 GB`) in `FP16` with `head_dim = 64` and `bias = False`. Results on newer GPU architectures, `BF16`/`FP32`, or other head dimensions are not benchmarked here.
- **Zero-padding lower bound:** Every table uses `0.0%` padding (`attn_mask = None` on `SDPA*`). These figures measure baseline runtime without variable-length padding overhead; variable-length batches are not included in the tables above.
- **1D training scaling trade-off:** As total tokens rise from `B = 4, MaxLen = 512` to `B = 16, MaxLen = 2048`, 1D causal Self-Attention `Fwd+Bwd` speedup over compiled `SDPA` narrows from **1.57x** to **1.00x**, while peak VRAM savings widen from **12%** to **22%**. Compute throughput peaks at **6.66 TFLOP/s** (`Fwd+Bwd`), **8.01 TFLOP/s** (`Fwd`), and **9.00 TFLOP/s** (Cross-Attention `Fwd+Bwd`).
- **Large-KV decode bandwidth drop:** Cold-L2 `L_q = 1` paged decode peaks at **193.8 GB/s** (`B = 32, MaxK = 1024, TotalLk = 32768`) and **191.8 GB/s** (`B = 64, MaxK = 1024, TotalLk = 65536`), then drops to **60.2–72.4 GB/s** at `TotalLk >= 131072`. In that regime, speedup over compiled `SDPA` narrows from **4.62x–13.48x** down to **1.58x–1.88x**.
- **2D eager vs compiled crossover:** On `VarlenVisionSRAAttention2D`, eager mode trails compiled `SDPA` slightly at `SR4 192x256 (B=12)` (`7.253 ms` vs `7.181 ms`, `0.99x`), whereas `Var+Comp` improves it to **7.107 ms** (`1.01x`). At `SR4 128x128 (B=16)` and `SR2 128x128 (B=16)`, eager mode outperforms `Var+Comp` (`2.201 ms` vs `2.963 ms`, and `3.643 ms` vs `4.998 ms`).
- **Full-encoder VRAM margin:** In the 3-stage `VarlenHierarchicalVisionEncoder`, attention accounts for a smaller share of total footprint than in standalone layers, so peak VRAM savings settle at **~2%** (`282.3–574.1 MB` vs `288.4–586.8 MB`).

---

## Installation and quick start

### Requirements

- **GPU:** NVIDIA Turing (`SM75`) or newer CUDA GPU (benchmarked on Tesla T4, CUDA `13.0`, PyTorch `2.14.1+cu130`).
- **Software:** Python `3.10+`, PyTorch `2.0.0+` with CUDA, `ninja`, `wheel`, `setuptools`.

### Installation

```bash
git clone --recursive https://github.com/CBG6682/Varlen-Attention.git
cd Varlen-Attention
pip install -r requirements.txt
FORCE_REBUILD=1 pip install --no-deps --no-build-isolation -e .
```

To build a reusable wheel in `wheels/`:

```bash
FORCE_REBUILD=1 python setup.py build_ext --inplace
FORCE_REBUILD=0 python -m pip wheel --no-deps --no-build-isolation -w wheels .
```

### Minimal verification and benchmark reproduction

Run the correctness suite, or inspect the executed notebook [benchmark/demo.ipynb](benchmark/demo.ipynb):

```bash
python tests/test_correctness.py
```

Reproduce the benchmark tables and plots in `Assets/`:

```bash
python tests/bench_training.py --batch-sizes 4 8 16 --max-lens 512 1024 2048 --distributions fixed --save-plot Assets/bench_1d_training.png
python tests/bench_inference.py --batch-sizes 1 8 32 64 --max-lens 128 256 1024 2048 4096 --num-heads-q 32 --num-heads-kv 8 --distributions fixed --gen-steps 32 --save-plot Assets/bench_1d_inference.png
python tests/bench_vision.py --save-plot Assets/bench_vision.png
```

Minimal Python smoke call:

```python
import torch
from varlen_transformer import RoPE1D, VarlenSelfAttention1D

device, dtype = "cuda", torch.float16
rope_1d = RoPE1D(head_dim=64, max_seq_len=2048, device=device)
cu_seqlens = torch.tensor([0, 128, 640, 705], dtype=torch.int32, device=device)
x = torch.randn((705, 1024), device=device, dtype=dtype, requires_grad=True)

attn = VarlenSelfAttention1D(1024, 16, 4, is_causal=True).to(device=device, dtype=dtype)
out = attn(x, cu_seqlens, max_seqlen=512, rope_1d=rope_1d)
out.sum().backward()
```

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
