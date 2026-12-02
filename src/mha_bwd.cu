// Varlen FlashAttention + Fused RoPE Backward CUDA/CuTe kernels for SM75 (Turing)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm75.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "mha_common.cuh"
#include "mha_ops.cuh"

using namespace cute;

namespace mha_bwd_detail {

// =================================================================================================
// 1. Device Helpers
// =================================================================================================

// Apply forward RoPE in registers (32x8 thread layout, 8 half elements per step).
template <int TILE_K, typename FragFP16>
__device__ __forceinline__ void apply_rope_fwd_32x8(
    FragFP16& rTile,                              // ((1,8), m_steps, 1) [FP16]
    const cutlass::half_t* __restrict__ cos_ptr,  // (L_max, 64) [FP16]
    const cutlass::half_t* __restrict__ sin_ptr,  // (L_max, 64) [FP16]
    int tile_start_pos,                           // scalar: int
    int offset,                                   // scalar: int
    int valid_rows,                               // scalar: int
    int row_m0_g2r,                               // scalar: int
    int row_m1_g2r,                               // scalar: int
    int col_vec_g2r,                              // scalar: int
    bool is_second_half_g2r                       // scalar: bool
) {
    CUTE_UNROLL
    for (int m = 0; m < size<1>(rTile); ++m) {
        const int row_in_tile = (m == 0) ? row_m0_g2r : row_m1_g2r;
        const bool valid_row = (row_in_tile < valid_rows);
        const int64_t rope_pos = valid_row
            ? (static_cast<int64_t>(offset) + tile_start_pos + row_in_tile)
            : int64_t{0};
        const __half2* cos_h2 = reinterpret_cast<const __half2*>(
            cos_ptr + rope_pos * TILE_K + col_vec_g2r * 8);
        const __half2* sin_h2 = reinterpret_cast<const __half2*>(
            sin_ptr + rope_pos * TILE_K + col_vec_g2r * 8);
        apply_rope_fwd_8elem_shfl(&rTile(0, m, 0), cos_h2, sin_h2, is_second_half_g2r);
        if (!valid_row) {
            clear(rTile(_, m, 0));
        }
    }
}

// Apply backward RoPE in-place on FP32 register fragment (16x16 thread layout, 4 floats per step).
template <int TILE_K, typename FragF32>
__device__ __forceinline__ void apply_rope_bwd_f32_16x16(
    FragF32& rF32,                                // ((1,4), m_steps, 1) [FP32]
    const cutlass::half_t* __restrict__ cos_ptr,  // (L_max, 64) [FP16]
    const cutlass::half_t* __restrict__ sin_ptr,  // (L_max, 64) [FP16]
    int tile_start_pos,                           // scalar: int
    int offset,                                   // scalar: int
    int valid_rows,                               // scalar: int
    int row_in_step_f32,                          // scalar: int
    int col_vec_f32,                              // scalar: int
    bool is_second_half_f32                       // scalar: bool
) {
    CUTE_UNROLL
    for (int m = 0; m < size<1>(rF32); ++m) {
        const int row_in_tile = m * 16 + row_in_step_f32;
        const bool valid_row = (row_in_tile < valid_rows);
        const int64_t rope_pos = valid_row
            ? (static_cast<int64_t>(offset) + tile_start_pos + row_in_tile)
            : int64_t{0};
        const __half2* cos_h2 = reinterpret_cast<const __half2*>(
            cos_ptr + rope_pos * TILE_K + col_vec_f32 * 4);
        const __half2* sin_h2 = reinterpret_cast<const __half2*>(
            sin_ptr + rope_pos * TILE_K + col_vec_f32 * 4);

        float c_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (valid_row) {
            const __half2 c01 = cos_h2[0];
            const __half2 c23 = cos_h2[1];
            const __half2 s01 = sin_h2[0];
            const __half2 s23 = sin_h2[1];
            c_arr[0] = __low2float(c01);
            c_arr[1] = __high2float(c01);
            c_arr[2] = __low2float(c23);
            c_arr[3] = __high2float(c23);
            s_arr[0] = __low2float(s01);
            s_arr[1] = __high2float(s01);
            s_arr[2] = __low2float(s23);
            s_arr[3] = __high2float(s23);
        }

        // All warp lanes must execute __shfl_xor_sync unconditionally before valid_row guard.
        CUTE_UNROLL
        for (int v = 0; v < size<0>(rF32); ++v) {
            const float g_val = rF32(v, m, 0);
            const float partner_g = __shfl_xor_sync(0xffffffff, g_val, 8);
            if (valid_row) {
                rF32(v, m, 0) = is_second_half_f32
                    ? fmaf(g_val, c_arr[v], -partner_g * s_arr[v])
                    : fmaf(g_val, c_arr[v],  partner_g * s_arr[v]);
            }
        }
    }
}

// Compile-time 2-stage S2R software-pipelined GEMM step.
template <
    int K_STEPS,
    int STEP = 0,
    typename TiledMMAType,
    typename S2RCopyA,
    typename TensorSA,
    typename TensorRA,
    typename S2RCopyB,
    typename TensorSB,
    typename TensorRB,
    typename FragA,
    typename FragB,
    typename FragAcc
>
__device__ __forceinline__ void gemm_s2r_pipelined_step(
    TiledMMAType const& tiled_mma,
    S2RCopyA const& s2r_a,
    TensorSA const& tAs,
    TensorRA& tArA,
    S2RCopyB const& s2r_b,
    TensorSB const& tBs,
    TensorRB& tBrB,
    FragA const& tCrA,
    FragB const& tCrB,
    FragAcc& tCrAcc
) {
    constexpr int CURR = STEP & 1;
    if constexpr (STEP + 1 < K_STEPS) {
        constexpr int NEXT = (STEP + 1) & 1;
        cute::copy(s2r_a, tAs(_, _, Int<STEP + 1>{}), tArA(_, _, Int<NEXT>{}));
        cute::copy(s2r_b, tBs(_, _, Int<STEP + 1>{}), tBrB(_, _, Int<NEXT>{}));
    }
    cute::gemm(tiled_mma, tCrA(_, _, Int<CURR>{}), tCrB(_, _, Int<CURR>{}), tCrAcc);
    if constexpr (STEP + 1 < K_STEPS) {
        gemm_s2r_pipelined_step<K_STEPS, STEP + 1>(
            tiled_mma, s2r_a, tAs, tArA, s2r_b, tBs, tBrB, tCrA, tCrB, tCrAcc);
    }
}

template <
    int K_STEPS,
    typename TiledMMAType,
    typename S2RCopyA,
    typename TensorSA,
    typename TensorRA,
    typename S2RCopyB,
    typename TensorSB,
    typename TensorRB,
    typename FragA,
    typename FragB,
    typename FragAcc
>
__device__ __forceinline__ void gemm_s2r_pipelined(
    TiledMMAType const& tiled_mma,
    S2RCopyA const& s2r_a,
    TensorSA const& tAs,
    TensorRA& tArA,
    S2RCopyB const& s2r_b,
    TensorSB const& tBs,
    TensorRB& tBrB,
    FragA const& tCrA,
    FragB const& tCrB,
    FragAcc& tCrAcc
) {
    cute::copy(s2r_a, tAs(_, _, Int<0>{}), tArA(_, _, Int<0>{}));
    cute::copy(s2r_b, tBs(_, _, Int<0>{}), tBrB(_, _, Int<0>{}));
    gemm_s2r_pipelined_step<K_STEPS, 0>(
        tiled_mma, s2r_a, tAs, tArA, s2r_b, tBs, tBrB, tCrA, tCrB, tCrAcc);
}

// =================================================================================================
// 2. Global Kernels (Preprocess D_i, Main Backward, Unified Epilogue Cast + Deferred RoPE Bwd)
// =================================================================================================

// Compute D[h_q, t] = sum_d (dO[t, h_q, d] * O[t, h_q, d]) once prior to the O(L^2) backward loop.
template <
    int TILE_TOKENS = 16,
    int HEAD_DIM = 64,
    int NUM_THREADS = 128
>
__global__ void __launch_bounds__(NUM_THREADS)
kernel_bwd_preprocess_do_o(
    const cutlass::half_t* __restrict__ dO_ptr,  // (Total_Lq, H_q, 64) [FP16]
    const cutlass::half_t* __restrict__ O_ptr,   // (Total_Lq, H_q, 64) [FP16]
    float* __restrict__ D_ptr,                   // (H_q, Total_Lq) [FP32]
    int64_t Total_Lq,                            // scalar: int64
    int64_t do_stride_l,                         // scalar: int64
    int64_t do_stride_h,                         // scalar: int64
    int64_t o_stride_l,                          // scalar: int64
    int64_t o_stride_h                           // scalar: int64
) {
    static_assert(TILE_TOKENS == 16 && HEAD_DIM == 64 && NUM_THREADS == 128,
                  "kernel_bwd_preprocess_do_o requires TILE_TOKENS=16, HEAD_DIM=64, NUM_THREADS=128");

    const int tid = static_cast<int>(threadIdx.x);
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int head_q_idx = static_cast<int>(blockIdx.y);
    const int64_t token_start = static_cast<int64_t>(tile_idx) * TILE_TOKENS;
    if (token_start >= Total_Lq) {
        return;
    }

    const int row_in_tile = tid >> 3;
    const int col_grp = tid & 7;
    const int64_t valid_rows = Total_Lq - token_start;
    const bool tile_in_bounds = (valid_rows >= TILE_TOKENS);

    using Element = cutlass::half_t;
    using TiledCopyFP16 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, Element>{},
        make_layout(Shape<_16, _8>{}, LayoutRight{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    TiledCopyFP16 tiled_copy_fp16;
    auto thr_copy_fp16 = tiled_copy_fp16.get_thread_slice(tid);

    const int64_t do_off = token_start * do_stride_l + static_cast<int64_t>(head_q_idx) * do_stride_h;
    const int64_t o_off  = token_start * o_stride_l  + static_cast<int64_t>(head_q_idx) * o_stride_h;

    Tensor gDO = make_tensor(
        make_gmem_ptr(dO_ptr + do_off),
        make_shape(Int<TILE_TOKENS>{}, Int<HEAD_DIM>{}),
        make_stride(do_stride_l, _1{}));
    Tensor gO = make_tensor(
        make_gmem_ptr(O_ptr + o_off),
        make_shape(Int<TILE_TOKENS>{}, Int<HEAD_DIM>{}),
        make_stride(o_stride_l, _1{}));

    Tensor tDOgDO = thr_copy_fp16.partition_S(gDO);
    Tensor tOgO   = thr_copy_fp16.partition_S(gO);
    Tensor rDO = make_fragment_like(tDOgDO);
    Tensor rO  = make_fragment_like(tOgO);
    CUTE_STATIC_ASSERT_V(size(rDO) == Int<8>{});
    CUTE_STATIC_ASSERT_V(size(rO) == Int<8>{});

    if (tile_in_bounds) {
        cute::copy(tiled_copy_fp16, tDOgDO, rDO);
        cute::copy(tiled_copy_fp16, tOgO, rO);
    } else {
        Tensor tPred = make_tensor<bool>(make_shape(size<1>(tDOgDO), size<2>(tDOgDO)));
        tPred(0, 0) = (row_in_tile < valid_rows);
        clear(rDO);
        clear(rO);
        cute::copy_if(tiled_copy_fp16, tPred, tDOgDO, rDO);
        cute::copy_if(tiled_copy_fp16, tPred, tOgO, rO);
    }

    float partial_d = 0.0f;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
        partial_d = fmaf(half_to_float(rDO(i)), half_to_float(rO(i)), partial_d);
    }
    partial_d = octet_reduce_sum_f32(partial_d);

    const bool valid_leader = (col_grp == 0) && (row_in_tile < valid_rows);
    const int64_t safe_tok = (row_in_tile < valid_rows) ? (token_start + row_in_tile) : (Total_Lq - 1);
    Tensor tDgD = make_tensor(
        make_gmem_ptr(D_ptr + static_cast<int64_t>(head_q_idx) * Total_Lq + safe_tok),
        make_shape(Int<1>{}),
        make_stride(Int<1>{}));
    Tensor tDrD = make_tensor<float>(make_shape(Int<1>{}), make_stride(Int<1>{}));
    Tensor tDpD = make_tensor<bool>(make_shape(Int<1>{}), make_stride(Int<1>{}));
    tDrD(0) = partial_d;
    tDpD(0) = valid_leader;
    cute::copy_if(Copy_Atom<UniversalCopy<float>, float>{}, tDpD, tDrD, tDgD);
}

// Unified FP32 gradient epilogue: scale, optional deferred RoPE backward, and FP16 vectorized store.
template <
    int TILE_TOKENS = 16,
    int HEAD_DIM = 64,
    int NUM_THREADS = 128,
    RopeMode ROPE_MODE = RopeMode::None
>
__global__ void __launch_bounds__(NUM_THREADS)
kernel_cast_grad_f32_to_f16(
    const float* __restrict__ grad_fp32_ptr,     // (H, Total_L, 64) [FP32]
    cutlass::half_t* __restrict__ grad_out_ptr,  // (Total_L, H, 64) [FP16]
    const int32_t* __restrict__ cu_seqlens_ptr,  // (B + 1,) [Int32]
    const int32_t* __restrict__ offsets_ptr,     // (B,) [Int32] (nullable, RoPE1D only)
    const cutlass::half_t* __restrict__ cos_ptr, // (L_max, 64) or (Total_L, 64) [FP16]
    const cutlass::half_t* __restrict__ sin_ptr, // (L_max, 64) or (Total_L, 64) [FP16]
    int B,                                       // scalar: int
    int64_t Total_L,                             // scalar: int64
    int64_t out_stride_l,                        // scalar: int64
    int64_t out_stride_h,                        // scalar: int64
    float scale                                  // scalar: float
) {
    static_assert(TILE_TOKENS == 16 && HEAD_DIM == 64 && NUM_THREADS == 128,
                  "kernel_cast_grad_f32_to_f16 requires TILE_TOKENS=16, HEAD_DIM=64, NUM_THREADS=128");

    const int tid = static_cast<int>(threadIdx.x);
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int head_idx = static_cast<int>(blockIdx.y);
    const int64_t token_start = static_cast<int64_t>(tile_idx) * TILE_TOKENS;
    if (token_start >= Total_L) {
        return;
    }

    const int row_in_tile = tid >> 3;
    const int col_grp = tid & 7;
    const bool is_second_half = (col_grp >= 4);
    const int64_t valid_rows = Total_L - token_start;
    const bool tile_in_bounds = (valid_rows >= TILE_TOKENS);
    const bool valid_row = (row_in_tile < valid_rows);

    using Element = cutlass::half_t;
    using TiledCopyF32 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, float>{},
        make_layout(Shape<_16, _8>{}, LayoutRight{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));
    using TiledCopyFP16 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, Element>{},
        make_layout(Shape<_16, _8>{}, LayoutRight{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    TiledCopyF32 tiled_copy_f32;
    auto thr_copy_f32 = tiled_copy_f32.get_thread_slice(tid);
    TiledCopyFP16 tiled_copy_fp16;
    auto thr_copy_fp16 = tiled_copy_fp16.get_thread_slice(tid);

    const int64_t src_off = (static_cast<int64_t>(head_idx) * Total_L + token_start) * HEAD_DIM;
    const int64_t dst_off = token_start * out_stride_l + static_cast<int64_t>(head_idx) * out_stride_h;

    Tensor gGrad_f32 = make_tensor(
        make_gmem_ptr(grad_fp32_ptr + src_off),
        make_shape(Int<TILE_TOKENS>{}, Int<HEAD_DIM>{}),
        make_stride(Int<HEAD_DIM>{}, _1{}));
    Tensor gGrad_out = make_tensor(
        make_gmem_ptr(grad_out_ptr + dst_off),
        make_shape(Int<TILE_TOKENS>{}, Int<HEAD_DIM>{}),
        make_stride(out_stride_l, _1{}));

    Tensor tGgG_f32 = thr_copy_f32.partition_S(gGrad_f32);
    Tensor tGgG_out = thr_copy_fp16.partition_D(gGrad_out);

    Tensor rF32  = make_fragment_like(tGgG_f32);
    Tensor rFP16 = make_fragment_like(tGgG_out);
    CUTE_STATIC_ASSERT_V(size(rF32) == Int<8>{});
    CUTE_STATIC_ASSERT_V(size(rFP16) == Int<8>{});

    Tensor tPred = make_tensor<bool>(make_shape(size<1>(tGgG_out), size<2>(tGgG_out)));
    tPred(0, 0) = valid_row;

    if (tile_in_bounds) {
        cute::copy(tiled_copy_f32, tGgG_f32, rF32);
    } else {
        clear(rF32);
        cute::copy_if(tiled_copy_f32, tPred, tGgG_f32, rF32);
    }

    if constexpr (ROPE_MODE != RopeMode::None) {
        int64_t rope_pos = 0;
        if (valid_row) {
            const int64_t token_idx = token_start + row_in_tile;
            if constexpr (ROPE_MODE == RopeMode::RoPE2D) {
                rope_pos = token_idx;
            } else {
                int lo = 0;
                int hi = B;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (cu_seqlens_ptr[mid] <= token_idx) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const int seq_start = cu_seqlens_ptr[lo];
                const int seq_off = (offsets_ptr != nullptr) ? offsets_ptr[lo] : 0;
                rope_pos = static_cast<int64_t>(seq_off) + (token_idx - seq_start);
            }
        }

        float c_arr[8];
        float s_arr[8];
        if (valid_row) {
            const uint4 c_u4 = *reinterpret_cast<const uint4*>(
                cos_ptr + rope_pos * HEAD_DIM + col_grp * 8);
            const uint4 s_u4 = *reinterpret_cast<const uint4*>(
                sin_ptr + rope_pos * HEAD_DIM + col_grp * 8);
            const __half2* c_h2 = reinterpret_cast<const __half2*>(&c_u4);
            const __half2* s_h2 = reinterpret_cast<const __half2*>(&s_u4);
            CUTE_UNROLL
            for (int k = 0; k < 4; ++k) {
                c_arr[2 * k]     = __low2float(c_h2[k]);
                c_arr[2 * k + 1] = __high2float(c_h2[k]);
                s_arr[2 * k]     = __low2float(s_h2[k]);
                s_arr[2 * k + 1] = __high2float(s_h2[k]);
            }
        } else {
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i) {
                c_arr[i] = 0.0f;
                s_arr[i] = 0.0f;
            }
        }

        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
            const float g_val = rF32(i) * scale;
            const float partner_g = __shfl_xor_sync(0xffffffff, g_val, 4);
            if (valid_row) {
                rF32(i) = is_second_half
                    ? fmaf(g_val, c_arr[i], -partner_g * s_arr[i])
                    : fmaf(g_val, c_arr[i],  partner_g * s_arr[i]);
            }
        }
    } else if (scale != 1.0f) {
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
            rF32(i) *= scale;
        }
    }

    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
        rFP16(i) = float_to_out<Element>(rF32(i));
    }

    if (tile_in_bounds) {
        cute::copy(tiled_copy_fp16, rFP16, tGgG_out);
    } else {
        cute::copy_if(tiled_copy_fp16, tPred, rFP16, tGgG_out);
    }
}

// Main Fused Varlen FlashAttention + RoPE Backward kernel (TILE_M=32, TILE_N=64, SMEM=32 KB).
template <
    int TILE_M = 32,
    int TILE_N = 64,
    int TILE_K = 64,
    int NUM_THREADS = 256,
    RopeMode ROPE_MODE = RopeMode::RoPE1D,
    bool IS_CAUSAL = false,
    bool DIRECT_DQ_FP16 = false
>
__global__ void __launch_bounds__(NUM_THREADS, 2)
kernel_fused_mha_varlen_bwd(
    const cutlass::half_t* __restrict__ dO_ptr,     // (Total_Lq, H_q, 64) [FP16]
    const cutlass::half_t* __restrict__ Q_ptr,      // (Total_Lq, H_q, 64) [FP16]
    const cutlass::half_t* __restrict__ K_ptr,      // (Total_Lk, H_kv, 64) [FP16]
    const cutlass::half_t* __restrict__ V_ptr,      // (Total_Lk, H_kv, 64) [FP16]
    const float* __restrict__ LSE_ptr,              // (H_q, Total_Lq) [FP32]
    const float* __restrict__ D_ptr,                // (H_q, Total_Lq) [FP32]
    float* __restrict__ dQ_fp32_ptr,                // (H_q, Total_Lq, 64) [FP32] (nullable)
    cutlass::half_t* __restrict__ dQ_out_ptr,       // (Total_Lq, H_q, 64) [FP16] (DIRECT_DQ_FP16)
    float* __restrict__ dK_fp32_ptr,                // (H_kv, Total_Lk, 64) [FP32] (split_kv)
    float* __restrict__ dV_fp32_ptr,                // (H_kv, Total_Lk, 64) [FP32] (split_kv)
    cutlass::half_t* __restrict__ dK_out_ptr,       // (Total_Lk, H_kv, 64) [FP16] (!split_kv)
    cutlass::half_t* __restrict__ dV_out_ptr,       // (Total_Lk, H_kv, 64) [FP16] (!split_kv)
    const int32_t* __restrict__ cu_seqlens_q_ptr,   // (B + 1,) [Int32]
    const int32_t* __restrict__ cu_seqlens_k_ptr,   // (B + 1,) [Int32]
    const int32_t* __restrict__ offsets_ptr,        // (B,) [Int32] (nullable)
    const cutlass::half_t* __restrict__ cos_q_ptr,  // (L_max, 64) or (Total_Lq, 64) [FP16]
    const cutlass::half_t* __restrict__ sin_q_ptr,  // (L_max, 64) or (Total_Lq, 64) [FP16]
    const cutlass::half_t* __restrict__ cos_k_ptr,  // (L_max, 64) or (Total_Lk, 64) [FP16]
    const cutlass::half_t* __restrict__ sin_k_ptr,  // (L_max, 64) or (Total_Lk, 64) [FP16]
    int64_t do_stride_l,                            // scalar: int64
    int64_t do_stride_h,                            // scalar: int64
    int64_t q_stride_l,                             // scalar: int64
    int64_t q_stride_h,                             // scalar: int64
    int64_t k_stride_l,                             // scalar: int64
    int64_t k_stride_h,                             // scalar: int64
    int64_t v_stride_l,                             // scalar: int64
    int64_t v_stride_h,                             // scalar: int64
    int64_t dq_stride_l,                            // scalar: int64
    int64_t dq_stride_h,                            // scalar: int64
    int64_t dk_stride_l,                            // scalar: int64
    int64_t dk_stride_h,                            // scalar: int64
    int64_t dv_stride_l,                            // scalar: int64
    int64_t dv_stride_h,                            // scalar: int64
    int H_q,                                        // scalar: int
    int H_kv,                                       // scalar: int
    int64_t Total_Lq,                               // scalar: int64
    int64_t Total_Lk,                               // scalar: int64
    int split_q,                                    // scalar: int
    bool split_kv,                                  // scalar: bool
    float sm_scale,                                 // scalar: float (1 / sqrt(64))
    float sm_scale_log2e                            // scalar: float (sm_scale * LOG2E)
) {
    // 1. Coordinates, G1 grid partitioning, SMEM & tensor setup
    static_assert(TILE_M == 32 && TILE_N == 64 && TILE_K == 64 && NUM_THREADS == 256,
                  "kernel_fused_mha_varlen_bwd requires TILE_M=32, TILE_N=64, TILE_K=64, NUM_THREADS=256");

    constexpr bool HAS_ROPE = (ROPE_MODE != RopeMode::None);
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int Q_PER_K = TILE_N / TILE_M;

    const int tid = static_cast<int>(threadIdx.x);
    const int block_k_idx = split_kv ? (static_cast<int>(blockIdx.x) / split_q) : static_cast<int>(blockIdx.x);
    const int split_idx   = split_kv ? (static_cast<int>(blockIdx.x) % split_q) : 0;
    const int batch_idx   = static_cast<int>(blockIdx.y);

    const int num_groups = H_q / H_kv;
    const int h_kv       = split_kv ? (static_cast<int>(blockIdx.z) / num_groups) : static_cast<int>(blockIdx.z);
    const int h_q_begin  = split_kv ? static_cast<int>(blockIdx.z) : (h_kv * num_groups);
    const int h_q_end    = split_kv ? (h_q_begin + 1) : (h_q_begin + num_groups);

    const int q_start_seq = cu_seqlens_q_ptr[batch_idx];
    const int q_end_seq   = cu_seqlens_q_ptr[batch_idx + 1];
    const int lq_i        = q_end_seq - q_start_seq;

    const int k_start_seq = cu_seqlens_k_ptr[batch_idx];
    const int k_end_seq   = cu_seqlens_k_ptr[batch_idx + 1];
    const int lk_i        = k_end_seq - k_start_seq;

    const int num_q_blocks = (lq_i + TILE_M - 1) / TILE_M;
    const int k_start_col  = block_k_idx * TILE_N;

    using Element = cutlass::half_t;
    using TiledCopyG2R = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, Element>{},
        make_layout(Shape<_32, _8>{}, LayoutRight{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    TiledCopyG2R tiled_copy_g2r;
    auto thr_copy_g2r = tiled_copy_g2r.get_thread_slice(tid);

    const int row_m0_g2r = tid >> 3;
    const int row_m1_g2r = 32 + row_m0_g2r;
    const int col_vec_g2r = tid & 7;
    const bool is_second_half_g2r = (col_vec_g2r >= 4);

    if (k_start_col >= lk_i) {
        if constexpr (DIRECT_DQ_FP16) {
            if (block_k_idx == 0 && lq_i > 0) {
                const int z_chunk = split_kv ? ((num_q_blocks + split_q - 1) / split_q) : num_q_blocks;
                const int z_begin = split_idx * z_chunk;
                const int z_end   = min(num_q_blocks, z_begin + z_chunk);
                if (z_begin < z_end) {
                    Tensor gDQ_tmpl = make_tensor(
                        make_gmem_ptr(dQ_out_ptr),
                        make_shape(Int<TILE_M>{}, Int<TILE_K>{}),
                        make_stride(dq_stride_l, _1{}));
                    Tensor rZero = make_fragment_like(thr_copy_g2r.partition_D(gDQ_tmpl));
                    clear(rZero);
                    for (int h_q = h_q_begin; h_q < h_q_end; ++h_q) {
                        const int64_t dq_head_base =
                            static_cast<int64_t>(q_start_seq) * dq_stride_l +
                            static_cast<int64_t>(h_q) * dq_stride_h;
                        for (int bq = z_begin; bq < z_end; ++bq) {
                            const int q_row = bq * TILE_M;
                            const int valid_q = lq_i - q_row;
                            Tensor gDQ_z = make_tensor(
                                make_gmem_ptr(dQ_out_ptr + dq_head_base + static_cast<int64_t>(q_row) * dq_stride_l),
                                make_shape(Int<TILE_M>{}, Int<TILE_K>{}),
                                make_stride(dq_stride_l, _1{}));
                            Tensor tDQ_z = thr_copy_g2r.partition_D(gDQ_z);
                            if (valid_q >= TILE_M) {
                                cute::copy(tiled_copy_g2r, rZero, tDQ_z);
                            } else {
                                Tensor tPredZ = make_tensor<bool>(
                                    make_shape(size<1>(tDQ_z), size<2>(tDQ_z)));
                                tPredZ(0, 0) = (row_m0_g2r < valid_q);
                                cute::copy_if(tiled_copy_g2r, tPredZ, rZero, tDQ_z);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    const int start_q_block = IS_CAUSAL ? (block_k_idx * Q_PER_K) : 0;
    const int total_q_work = max(0, num_q_blocks - start_q_block);
    int q_begin = start_q_block;
    int q_end   = num_q_blocks;
    if (split_kv) {
        const int chunk = (total_q_work + split_q - 1) / split_q;
        q_begin = start_q_block + split_idx * chunk;
        q_end   = min(num_q_blocks, q_begin + chunk);
        if (q_begin >= q_end) {
            return;
        }
    }

    int q_rope_offset = 0;
    int k_rope_offset = 0;
    if constexpr (ROPE_MODE == RopeMode::RoPE1D) {
        q_rope_offset = (offsets_ptr != nullptr) ? offsets_ptr[batch_idx] : 0;
        k_rope_offset = q_rope_offset;
    } else if constexpr (ROPE_MODE == RopeMode::RoPE2D) {
        q_rope_offset = q_start_seq;
        k_rope_offset = k_start_seq;
    }
    const cutlass::half_t* cos_k_active = (ROPE_MODE == RopeMode::RoPE2D) ? cos_k_ptr : cos_q_ptr;
    const cutlass::half_t* sin_k_active = (ROPE_MODE == RopeMode::RoPE2D) ? sin_k_ptr : sin_q_ptr;

    const int valid_k_rows = lk_i - k_start_col;
    const bool k_tile_in_bounds = (valid_k_rows >= TILE_N);

    // 32 KB dynamic shared memory layout
    extern __shared__ __align__(16) uint8_t smem_raw[];
    cutlass::half_t* sK_ptr  = reinterpret_cast<cutlass::half_t*>(smem_raw);       // [ 0 ..  8 KB)
    cutlass::half_t* sV_ptr  = sK_ptr  + TILE_N * TILE_K;                          // [ 8 .. 16 KB)
    cutlass::half_t* sQ_ptr  = sV_ptr  + TILE_N * TILE_K;                          // [16 .. 20 KB)
    cutlass::half_t* sDO_ptr = sQ_ptr  + TILE_M * TILE_K;                          // [20 .. 24 KB)
    cutlass::half_t* sP_ptr  = sDO_ptr + TILE_M * TILE_K;                          // [24 .. 28 KB)
    cutlass::half_t* sdS_ptr = sP_ptr  + TILE_M * TILE_N;                          // [28 .. 32 KB)

    // Epilogue SMEM aliases (main loop done when !split_kv)
    float* sStaging_fp32_ptr           = reinterpret_cast<float*>(sK_ptr);         // [ 0 .. 16 KB)
    cutlass::half_t* sStaging_fp16_ptr = sQ_ptr;                                   // [16 .. 24 KB)
    // Direct-dQ SMEM aliases (during DIRECT_DQ_FP16 epilogue per Q block)
    float* sDQ_fp32_ptr                = reinterpret_cast<float*>(sQ_ptr);         // [16 .. 24 KB)
    cutlass::half_t* sDQ_fp16_ptr      = sP_ptr;                                   // [24 .. 28 KB)

    // CuTe SMEM layouts with conflict-free Swizzle<3, 3, 3> (row width >= 128 B)
    using SmemLayoutKV_KMajor = decltype(composition(
        Swizzle<3, 3, 3>{},
        Layout<Shape<Int<TILE_N>, Int<TILE_K>>, Stride<Int<TILE_K>, _1>>{}));
    using SmemLayoutKV_MNMajor = decltype(composition(
        Swizzle<3, 3, 3>{},
        Layout<Shape<Int<TILE_N>, Int<TILE_K>>, Stride<_1, Int<TILE_N>>>{}));
    using SmemLayoutQ_KMajor = decltype(composition(
        Swizzle<3, 3, 3>{},
        Layout<Shape<Int<TILE_M>, Int<TILE_K>>, Stride<Int<TILE_K>, _1>>{}));
    using SmemLayoutQ_MNMajor = decltype(composition(
        Swizzle<3, 3, 3>{},
        Layout<Shape<Int<TILE_K>, Int<TILE_M>>, Stride<_1, Int<TILE_K>>>{}));
    using SmemLayoutP_MNMajor = decltype(composition(
        Swizzle<3, 3, 3>{},
        Layout<Shape<Int<TILE_N>, Int<TILE_M>>, Stride<_1, Int<TILE_N>>>{}));

    using SmemLayoutKV_F32 = decltype(composition(
        Swizzle<3, 2, 4>{},
        Layout<Shape<Int<TILE_N>, Int<TILE_K>>, Stride<Int<TILE_K>, _1>>{}));
    using SmemLayoutQ_F32 = decltype(composition(
        Swizzle<3, 2, 4>{},
        Layout<Shape<Int<TILE_M>, Int<TILE_K>>, Stride<Int<TILE_K>, _1>>{}));

    Tensor sK        = make_tensor(make_smem_ptr(sK_ptr),  SmemLayoutKV_KMajor{});
    Tensor sK_mn     = make_tensor(make_smem_ptr(sK_ptr),  SmemLayoutKV_MNMajor{});
    Tensor sV        = make_tensor(make_smem_ptr(sV_ptr),  SmemLayoutKV_KMajor{});
    Tensor sQ        = make_tensor(make_smem_ptr(sQ_ptr),  SmemLayoutQ_KMajor{});
    Tensor sQ_mn     = make_tensor(make_smem_ptr(sQ_ptr),  SmemLayoutQ_MNMajor{});
    Tensor sDO       = make_tensor(make_smem_ptr(sDO_ptr), SmemLayoutQ_KMajor{});
    Tensor sDO_mn    = make_tensor(make_smem_ptr(sDO_ptr), SmemLayoutQ_MNMajor{});
    Tensor sP        = make_tensor(make_smem_ptr(sP_ptr),  SmemLayoutQ_KMajor{});
    Tensor sP_mn     = make_tensor(make_smem_ptr(sP_ptr),  SmemLayoutP_MNMajor{});
    Tensor sdS       = make_tensor(make_smem_ptr(sdS_ptr), SmemLayoutQ_KMajor{});
    Tensor sdS_mn    = make_tensor(make_smem_ptr(sdS_ptr), SmemLayoutP_MNMajor{});

    Tensor sStaging_fp32 = make_tensor(make_smem_ptr(sStaging_fp32_ptr), SmemLayoutKV_F32{});
    Tensor sStaging_fp16 = make_tensor(make_smem_ptr(sStaging_fp16_ptr), SmemLayoutKV_KMajor{});
    Tensor sDQ_fp32      = make_tensor(make_smem_ptr(sDQ_fp32_ptr),      SmemLayoutQ_F32{});
    Tensor sDQ_fp16      = make_tensor(make_smem_ptr(sDQ_fp16_ptr),      SmemLayoutQ_KMajor{});

    using TiledCopyF32 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, float>{},
        make_layout(Shape<_16, _16>{}, LayoutRight{}),
        make_layout(Shape<_1, _4>{}, LayoutRight{})));
    using TiledCopyFP16_16x16 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint2>, Element>{},
        make_layout(Shape<_16, _16>{}, LayoutRight{}),
        make_layout(Shape<_1, _4>{}, LayoutRight{})));

    using MMA_Op = MMA_Atom<SM75_16x8x8_F32F16F16F32_TN>;
    using TiledMMA_Q  = decltype(make_tiled_mma(MMA_Op{}, Layout<Shape<_2, _4, _1>, Stride<_1, _2, _8>>{}));
    using TiledMMA_KV = decltype(make_tiled_mma(MMA_Op{}, Layout<Shape<_4, _2, _1>, Stride<_1, _4, _8>>{}));

    using S2RCopyAtomA_KMajor  = Copy_Atom<SM75_U32x2_LDSM_N, Element>;
    using S2RCopyAtomA_MNMajor = Copy_Atom<SM75_U16x4_LDSM_T, Element>;
    using S2RCopyAtomB_KMajor  = Copy_Atom<SM75_U32x1_LDSM_N, Element>;
    using S2RCopyAtomB_MNMajor = Copy_Atom<SM75_U16x2_LDSM_T, Element>;

    // SMEM partitions for G2R / R2S
    Tensor tKsK      = thr_copy_g2r.partition_D(sK);
    Tensor tVsV      = thr_copy_g2r.partition_D(sV);
    Tensor tQsQ      = thr_copy_g2r.partition_D(sQ);
    Tensor tDOsDO    = thr_copy_g2r.partition_D(sDO);
    Tensor tDQ_S_f16 = thr_copy_g2r.partition_S(sDQ_fp16);
    Tensor tStg_S    = thr_copy_g2r.partition_S(sStaging_fp16);

    Tensor tKpK = make_tensor<bool>(make_shape(size<1>(tKsK), size<2>(tKsK)));
    tKpK(0, 0) = (row_m0_g2r < valid_k_rows);
    tKpK(1, 0) = (row_m1_g2r < valid_k_rows);
    Tensor tQpQ = make_tensor<bool>(make_shape(size<1>(tQsQ), size<2>(tQsQ)));

    // Aligned G2R staging buffers for Q and dO (8 halves per thread each)
    constexpr int FRAG_Q_ELEMS = (TILE_M * TILE_K) / NUM_THREADS;
    alignas(16) Element buf_q[FRAG_Q_ELEMS];
    alignas(16) Element buf_do[FRAG_Q_ELEMS];
    Tensor rQ  = make_tensor(make_rmem_ptr(buf_q),  make_layout(shape(tQsQ)));
    Tensor rDO = make_tensor(make_rmem_ptr(buf_do), make_layout(shape(tDOsDO)));

    auto r2s_store = [](auto const& rSrc, auto& tSmemD) {
        CUTE_UNROLL
        for (int m = 0; m < size<1>(rSrc); ++m) {
            CUTE_UNROLL
            for (int n = 0; n < size<2>(rSrc); ++n) {
                *reinterpret_cast<uint4*>(&tSmemD(0, m, n)) =
                    *reinterpret_cast<const uint4*>(&rSrc(0, m, n));
            }
        }
    };

    // TiledMMA partitions and 2-stage S2R operand buffers (K = 16)
    TiledMMA_Q tiled_mma_q;
    auto thr_mma_q = tiled_mma_q.get_thread_slice(tid);

    TiledMMA_KV tiled_mma_kv;
    auto thr_mma_kv = tiled_mma_kv.get_thread_slice(tid);

    Tensor tCrC    = thr_mma_q.partition_fragment_C(sP);
    Tensor rC_fp16 = make_tensor_like<Element>(tCrC);
    Tensor tCrDK   = thr_mma_kv.partition_fragment_C(sK);
    Tensor tCrDV   = thr_mma_kv.partition_fragment_C(sV);

    using DummyA_Q  = Layout<Shape<Int<TILE_M>, Int<16>>, Stride<Int<16>, _1>>;
    using DummyB_Q  = Layout<Shape<Int<TILE_N>, Int<16>>, Stride<Int<16>, _1>>;
    using DummyA_KV = Layout<Shape<Int<TILE_N>, Int<16>>, Stride<Int<16>, _1>>;
    using DummyB_KV = Layout<Shape<Int<TILE_K>, Int<16>>, Stride<Int<16>, _1>>;

    Tensor tCrA_q  = thr_mma_q.partition_fragment_A(make_tensor(make_smem_ptr(sQ_ptr), DummyA_Q{}));
    Tensor tCrB_q  = thr_mma_q.partition_fragment_B(make_tensor(make_smem_ptr(sK_ptr), DummyB_Q{}));
    Tensor tCrA_kv = thr_mma_kv.partition_fragment_A(make_tensor(make_smem_ptr(sK_ptr), DummyA_KV{}));
    Tensor tCrB_kv = thr_mma_kv.partition_fragment_B(make_tensor(make_smem_ptr(sK_ptr), DummyB_KV{}));

    auto s2r_copy_A_q_k = make_tiled_copy_A(S2RCopyAtomA_KMajor{}, tiled_mma_q);
    auto s2r_thr_A_q_k  = s2r_copy_A_q_k.get_thread_slice(tid);
    Tensor tArA_q_k     = s2r_thr_A_q_k.retile_D(tCrA_q);

    auto s2r_copy_B_q_k = make_tiled_copy_B(S2RCopyAtomB_KMajor{}, tiled_mma_q);
    auto s2r_thr_B_q_k  = s2r_copy_B_q_k.get_thread_slice(tid);
    Tensor tBrB_q_k     = s2r_thr_B_q_k.retile_D(tCrB_q);

    auto s2r_copy_B_q_mn = make_tiled_copy_B(S2RCopyAtomB_MNMajor{}, tiled_mma_q);
    auto s2r_thr_B_q_mn  = s2r_copy_B_q_mn.get_thread_slice(tid);
    Tensor tBrB_q_mn     = s2r_thr_B_q_mn.retile_D(tCrB_q);

    auto s2r_copy_A_kv_mn = make_tiled_copy_A(S2RCopyAtomA_MNMajor{}, tiled_mma_kv);
    auto s2r_thr_A_kv_mn  = s2r_copy_A_kv_mn.get_thread_slice(tid);
    Tensor tArA_kv_mn     = s2r_thr_A_kv_mn.retile_D(tCrA_kv);

    auto s2r_copy_B_kv_mn = make_tiled_copy_B(S2RCopyAtomB_MNMajor{}, tiled_mma_kv);
    auto s2r_thr_B_kv_mn  = s2r_copy_B_kv_mn.get_thread_slice(tid);
    Tensor tBrB_kv_mn     = s2r_thr_B_kv_mn.retile_D(tCrB_kv);

    Tensor tAsQ     = s2r_thr_A_q_k.partition_S(sQ);
    Tensor tAsDO    = s2r_thr_A_q_k.partition_S(sDO);
    Tensor tAsDS    = s2r_thr_A_q_k.partition_S(sdS);
    Tensor tBsK     = s2r_thr_B_q_k.partition_S(sK);
    Tensor tBsV     = s2r_thr_B_q_k.partition_S(sV);
    Tensor tBsK_mn  = s2r_thr_B_q_mn.partition_S(sK_mn);

    Tensor tAsP_mn  = s2r_thr_A_kv_mn.partition_S(sP_mn);
    Tensor tAsDS_mn = s2r_thr_A_kv_mn.partition_S(sdS_mn);
    Tensor tBsDO_mn = s2r_thr_B_kv_mn.partition_S(sDO_mn);
    Tensor tBsQ_mn  = s2r_thr_B_kv_mn.partition_S(sQ_mn);

    Tensor tCsP_C      = thr_mma_q.partition_C(sP);
    Tensor tCsDS_C     = thr_mma_q.partition_C(sdS);
    Tensor tCsDQ_fp16_C = thr_mma_q.partition_C(sDQ_fp16);
    Tensor tCsDQ_f32_C = thr_mma_q.partition_C(sDQ_fp32);
    Tensor tCsStg_C    = thr_mma_kv.partition_C(sStaging_fp16);
    Tensor tCsStgF32_C = thr_mma_kv.partition_C(sStaging_fp32);

    Tensor cC_q = thr_mma_q.partition_C(
        make_identity_tensor(make_shape(Int<TILE_M>{}, Int<TILE_N>{})));
    const int q_mma_row_a = get<0>(cC_q(0, 0, 0));
    const int q_mma_row_b = get<0>(cC_q(2, 0, 0));

    // 2. Prologue: load K, V (register buffer scoped so rK/rV free before main loop)
    clear(tCrDK);
    clear(tCrDV);
    const int64_t k_row_idx = static_cast<int64_t>(k_start_seq) + k_start_col;
    {
        constexpr int FRAG_K_ELEMS = (TILE_N * TILE_K) / NUM_THREADS;
        alignas(16) Element buf_k[FRAG_K_ELEMS];
        alignas(16) Element buf_v[FRAG_K_ELEMS];

        const int64_t k_off = k_row_idx * k_stride_l + static_cast<int64_t>(h_kv) * k_stride_h;
        const int64_t v_off = k_row_idx * v_stride_l + static_cast<int64_t>(h_kv) * v_stride_h;

        Tensor gK = make_tensor(make_gmem_ptr(K_ptr + k_off),
                                make_shape(Int<TILE_N>{}, Int<TILE_K>{}),
                                make_stride(k_stride_l, _1{}));
        Tensor gV = make_tensor(make_gmem_ptr(V_ptr + v_off),
                                make_shape(Int<TILE_N>{}, Int<TILE_K>{}),
                                make_stride(v_stride_l, _1{}));

        Tensor tKgK = thr_copy_g2r.partition_S(gK);
        Tensor tVgV = thr_copy_g2r.partition_S(gV);
        Tensor rK = make_tensor(make_rmem_ptr(buf_k), make_layout(shape(tKsK)));
        Tensor rV = make_tensor(make_rmem_ptr(buf_v), make_layout(shape(tVsV)));

        if (k_tile_in_bounds) {
            cute::copy(tiled_copy_g2r, tKgK, rK);
            cute::copy(tiled_copy_g2r, tVgV, rV);
        } else {
            clear(rK);
            clear(rV);
            cute::copy_if(tiled_copy_g2r, tKpK, tKgK, rK);
            cute::copy_if(tiled_copy_g2r, tKpK, tVgV, rV);
        }

        if constexpr (HAS_ROPE) {
            apply_rope_fwd_32x8<TILE_K>(
                rK, cos_k_active, sin_k_active, k_start_col, k_rope_offset, valid_k_rows,
                row_m0_g2r, row_m1_g2r, col_vec_g2r, is_second_half_g2r);
        }

        r2s_store(rK, tKsK);
        r2s_store(rV, tVsV);
    }
    __syncthreads();

    auto load_q_do_tile = [&](int block_q_idx, int64_t q_head_base, int64_t do_head_base) {
        const int q_row = block_q_idx * TILE_M;
        const int valid_q = lq_i - q_row;
        Tensor gQ = make_tensor(
            make_gmem_ptr(Q_ptr + q_head_base + static_cast<int64_t>(q_row) * q_stride_l),
            make_shape(Int<TILE_M>{}, Int<TILE_K>{}),
            make_stride(q_stride_l, _1{}));
        Tensor gDO = make_tensor(
            make_gmem_ptr(dO_ptr + do_head_base + static_cast<int64_t>(q_row) * do_stride_l),
            make_shape(Int<TILE_M>{}, Int<TILE_K>{}),
            make_stride(do_stride_l, _1{}));
        Tensor tQgQ   = thr_copy_g2r.partition_S(gQ);
        Tensor tDOgDO = thr_copy_g2r.partition_S(gDO);
        if (valid_q >= TILE_M) {
            cute::copy(tiled_copy_g2r, tQgQ, rQ);
            cute::copy(tiled_copy_g2r, tDOgDO, rDO);
        } else {
            tQpQ(0, 0) = (row_m0_g2r < valid_q);
            clear(rQ);
            clear(rDO);
            cute::copy_if(tiled_copy_g2r, tQpQ, tQgQ, rQ);
            cute::copy_if(tiled_copy_g2r, tQpQ, tDOgDO, rDO);
        }
    };

    // 3. Main loop over GQA Q-heads and Q blocks
    for (int h_q = h_q_begin; h_q < h_q_end; ++h_q) {
        if (q_begin >= q_end) {
            continue;
        }

        const int64_t q_seq_l = static_cast<int64_t>(q_start_seq);
        const int64_t q_head_base  = q_seq_l * q_stride_l  + static_cast<int64_t>(h_q) * q_stride_h;
        const int64_t do_head_base = q_seq_l * do_stride_l + static_cast<int64_t>(h_q) * do_stride_h;
        const int64_t dq_head_base = q_seq_l * dq_stride_l + static_cast<int64_t>(h_q) * dq_stride_h;
        const int64_t dq_f32_head_base = static_cast<int64_t>(h_q) * Total_Lq * TILE_K + q_seq_l * TILE_K;
        const float* lse_base = LSE_ptr + static_cast<int64_t>(h_q) * Total_Lq + q_start_seq;
        const float* d_base   = D_ptr   + static_cast<int64_t>(h_q) * Total_Lq + q_start_seq;

        // Head prologue: load initial Q and dO tile into sQ and sDO
        load_q_do_tile(q_begin, q_head_base, do_head_base);
        if constexpr (HAS_ROPE) {
            const int first_q_row = q_begin * TILE_M;
            apply_rope_fwd_32x8<TILE_K>(
                rQ, cos_q_ptr, sin_q_ptr, first_q_row, q_rope_offset, lq_i - first_q_row,
                row_m0_g2r, row_m1_g2r, col_vec_g2r, is_second_half_g2r);
        }
        r2s_store(rQ, tQsQ);
        r2s_store(rDO, tDOsDO);
        __syncthreads();

        for (int block_q_idx = q_begin; block_q_idx < q_end; ++block_q_idx) {
            const int q_start_row = block_q_idx * TILE_M;
            const int valid_q_rows = lq_i - q_start_row;
            const bool has_next = (block_q_idx + 1 < q_end);

            // 3.1 GEMM 1: S = Q @ K^T -> P = exp2(S * scale_log2e - LSE * log2e) -> sP
            clear(tCrC);
            gemm_s2r_pipelined<8>(
                tiled_mma_q,
                s2r_copy_A_q_k, tAsQ, tArA_q_k,
                s2r_copy_B_q_k, tBsK, tBrB_q_k,
                tCrA_q, tCrB_q, tCrC);

            const int global_row_a = q_start_row + q_mma_row_a;
            const int global_row_b = q_start_row + q_mma_row_b;
            const bool valid_qa = (global_row_a < lq_i);
            const bool valid_qb = (global_row_b < lq_i);

            const float lse_a_log2 = (valid_qa ? lse_base[global_row_a] : 0.0f) * LOG2E;
            const float lse_b_log2 = (valid_qb ? lse_base[global_row_b] : 0.0f) * LOG2E;

            const bool is_full_interior =
                (valid_q_rows >= TILE_M) &&
                k_tile_in_bounds &&
                (!IS_CAUSAL || (q_start_row >= k_start_col + TILE_N - 1));

            if (is_full_interior) {
                CUTE_UNROLL
                for (int ni = 0; ni < size<2>(tCrC); ++ni) {
                    const float p_00 = exp2f(fmaf(tCrC(0, 0, ni), sm_scale_log2e, -lse_a_log2));
                    const float p_01 = exp2f(fmaf(tCrC(1, 0, ni), sm_scale_log2e, -lse_a_log2));
                    const float p_10 = exp2f(fmaf(tCrC(2, 0, ni), sm_scale_log2e, -lse_b_log2));
                    const float p_11 = exp2f(fmaf(tCrC(3, 0, ni), sm_scale_log2e, -lse_b_log2));
                    rC_fp16(0, 0, ni) = float_to_out<Element>(p_00);
                    rC_fp16(1, 0, ni) = float_to_out<Element>(p_01);
                    rC_fp16(2, 0, ni) = float_to_out<Element>(p_10);
                    rC_fp16(3, 0, ni) = float_to_out<Element>(p_11);
                }
            } else {
                CUTE_UNROLL
                for (int ni = 0; ni < size<2>(tCrC); ++ni) {
                    const int col_0 = get<1>(cC_q(0, 0, ni));
                    const int col_1 = get<1>(cC_q(1, 0, ni));
                    const int global_col_0 = k_start_col + col_0;
                    const int global_col_1 = k_start_col + col_1;

                    const bool mask_00 = (!valid_qa) || (global_col_0 >= lk_i) ||
                                         (IS_CAUSAL && (global_col_0 > global_row_a));
                    const bool mask_01 = (!valid_qa) || (global_col_1 >= lk_i) ||
                                         (IS_CAUSAL && (global_col_1 > global_row_a));
                    const bool mask_10 = (!valid_qb) || (global_col_0 >= lk_i) ||
                                         (IS_CAUSAL && (global_col_0 > global_row_b));
                    const bool mask_11 = (!valid_qb) || (global_col_1 >= lk_i) ||
                                         (IS_CAUSAL && (global_col_1 > global_row_b));

                    const float p_00 = mask_00 ? 0.0f : exp2f(fmaf(tCrC(0, 0, ni), sm_scale_log2e, -lse_a_log2));
                    const float p_01 = mask_01 ? 0.0f : exp2f(fmaf(tCrC(1, 0, ni), sm_scale_log2e, -lse_a_log2));
                    const float p_10 = mask_10 ? 0.0f : exp2f(fmaf(tCrC(2, 0, ni), sm_scale_log2e, -lse_b_log2));
                    const float p_11 = mask_11 ? 0.0f : exp2f(fmaf(tCrC(3, 0, ni), sm_scale_log2e, -lse_b_log2));

                    rC_fp16(0, 0, ni) = float_to_out<Element>(p_00);
                    rC_fp16(1, 0, ni) = float_to_out<Element>(p_01);
                    rC_fp16(2, 0, ni) = float_to_out<Element>(p_10);
                    rC_fp16(3, 0, ni) = float_to_out<Element>(p_11);
                }
            }

            cute::copy(rC_fp16, tCsP_C);
            __syncthreads();

            // 3.2 GEMM 2: dV += P^T @ dO
            gemm_s2r_pipelined<4>(
                tiled_mma_kv,
                s2r_copy_A_kv_mn, tAsP_mn, tArA_kv_mn,
                s2r_copy_B_kv_mn, tBsDO_mn, tBrB_kv_mn,
                tCrA_kv, tCrB_kv, tCrDV);

            // 3.3 GEMM 3: dP = dO @ V^T -> dS = P * (dP - D) -> sdS (rC_fp16 still holds P)
            clear(tCrC);
            gemm_s2r_pipelined<8>(
                tiled_mma_q,
                s2r_copy_A_q_k, tAsDO, tArA_q_k,
                s2r_copy_B_q_k, tBsV, tBrB_q_k,
                tCrA_q, tCrB_q, tCrC);

            const float D_a = valid_qa ? d_base[global_row_a] : 0.0f;
            const float D_b = valid_qb ? d_base[global_row_b] : 0.0f;

            CUTE_UNROLL
            for (int ni = 0; ni < size<2>(tCrC); ++ni) {
                const float dS_00 = half_to_float(rC_fp16(0, 0, ni)) * (tCrC(0, 0, ni) - D_a);
                const float dS_01 = half_to_float(rC_fp16(1, 0, ni)) * (tCrC(1, 0, ni) - D_a);
                const float dS_10 = half_to_float(rC_fp16(2, 0, ni)) * (tCrC(2, 0, ni) - D_b);
                const float dS_11 = half_to_float(rC_fp16(3, 0, ni)) * (tCrC(3, 0, ni) - D_b);

                rC_fp16(0, 0, ni) = float_to_out<Element>(dS_00);
                rC_fp16(1, 0, ni) = float_to_out<Element>(dS_01);
                rC_fp16(2, 0, ni) = float_to_out<Element>(dS_10);
                rC_fp16(3, 0, ni) = float_to_out<Element>(dS_11);
            }

            cute::copy(rC_fp16, tCsDS_C);
            __syncthreads();

            // 3.4 Prefetch next Q & dO GMEM -> registers overlapped with GEMM 4
            if constexpr (!DIRECT_DQ_FP16) {
                if (has_next) {
                    load_q_do_tile(block_q_idx + 1, q_head_base, do_head_base);
                }
            }

            // 3.5 GEMM 4: dK += dS^T @ Q
            gemm_s2r_pipelined<4>(
                tiled_mma_kv,
                s2r_copy_A_kv_mn, tAsDS_mn, tArA_kv_mn,
                s2r_copy_B_kv_mn, tBsQ_mn, tBrB_kv_mn,
                tCrA_kv, tCrB_kv, tCrDK);

            // 3.6 Overlap next Q/dO RoPE + SMEM write with GEMM 5 (dQ = dS @ K), then store dQ
            if constexpr (!DIRECT_DQ_FP16) {
                if (has_next) {
                    if constexpr (HAS_ROPE) {
                        const int next_q_row = (block_q_idx + 1) * TILE_M;
                        apply_rope_fwd_32x8<TILE_K>(
                            rQ, cos_q_ptr, sin_q_ptr, next_q_row, q_rope_offset, lq_i - next_q_row,
                            row_m0_g2r, row_m1_g2r, col_vec_g2r, is_second_half_g2r);
                    }
                    __syncthreads();
                    r2s_store(rQ, tQsQ);
                    r2s_store(rDO, tDOsDO);
                }

                clear(tCrC);
                gemm_s2r_pipelined<8>(
                    tiled_mma_q,
                    s2r_copy_A_q_k, tAsDS, tArA_q_k,
                    s2r_copy_B_q_mn, tBsK_mn, tBrB_q_mn,
                    tCrA_q, tCrB_q, tCrC);

                // Direct atomicAdd to FP32 dQ (sm_scale and RoPE bwd deferred to cast kernel)
                float* dq_row_a_ptr = valid_qa
                    ? (dQ_fp32_ptr + dq_f32_head_base + static_cast<int64_t>(global_row_a) * TILE_K)
                    : nullptr;
                float* dq_row_b_ptr = valid_qb
                    ? (dQ_fp32_ptr + dq_f32_head_base + static_cast<int64_t>(global_row_b) * TILE_K)
                    : nullptr;

                CUTE_UNROLL
                for (int ni = 0; ni < size<2>(tCrC); ++ni) {
                    const int col_0 = get<1>(cC_q(0, 0, ni));
                    const int col_1 = get<1>(cC_q(1, 0, ni));
                    if (valid_qa) {
                        atomicAdd(dq_row_a_ptr + col_0, tCrC(0, 0, ni));
                        atomicAdd(dq_row_a_ptr + col_1, tCrC(1, 0, ni));
                    }
                    if (valid_qb) {
                        atomicAdd(dq_row_b_ptr + col_0, tCrC(2, 0, ni));
                        atomicAdd(dq_row_b_ptr + col_1, tCrC(3, 0, ni));
                    }
                }
                __syncthreads();
            } else {
                // Single K-block fast path: write final FP16 dQ directly (zero dq_fp32)
                clear(tCrC);
                gemm_s2r_pipelined<8>(
                    tiled_mma_q,
                    s2r_copy_A_q_k, tAsDS, tArA_q_k,
                    s2r_copy_B_q_mn, tBsK_mn, tBrB_q_mn,
                    tCrA_q, tCrB_q, tCrC);

                CUTE_UNROLL
                for (int i = 0; i < size(tCrC); ++i) {
                    tCrC(i) *= sm_scale;
                }

                if constexpr (HAS_ROPE) {
                    __syncthreads(); // Wait for GEMM 4 reads of sQ before aliasing [16..24 KB)
                    cute::copy(tCrC, tCsDQ_f32_C);
                    __syncthreads();

                    {
                        TiledCopyF32 tiled_copy_f32;
                        auto thr_copy_f32 = tiled_copy_f32.get_thread_slice(tid);
                        TiledCopyFP16_16x16 tiled_copy_fp16_16x16;
                        auto thr_copy_fp16_16x16 = tiled_copy_fp16_16x16.get_thread_slice(tid);

                        Tensor tDQ_S_f32   = thr_copy_f32.partition_S(sDQ_fp32);
                        Tensor tDQ_D_16x16 = thr_copy_fp16_16x16.partition_D(sDQ_fp16);
                        Tensor rF32_dq     = make_fragment_like(tDQ_S_f32);
                        Tensor rF32_dq_f16 = make_tensor_like<Element>(rF32_dq);

                        const int row_in_step_f32  = tid >> 4;
                        const int col_vec_f32      = tid & 15;
                        const bool is_second_h_f32 = (col_vec_f32 >= 8);

                        cute::copy(tiled_copy_f32, tDQ_S_f32, rF32_dq);
                        apply_rope_bwd_f32_16x16<TILE_K>(
                            rF32_dq, cos_q_ptr, sin_q_ptr, q_start_row, q_rope_offset, valid_q_rows,
                            row_in_step_f32, col_vec_f32, is_second_h_f32);

                        CUTE_UNROLL
                        for (int i = 0; i < size(rF32_dq); ++i) {
                            rF32_dq_f16(i) = float_to_out<Element>(rF32_dq(i));
                        }
                        cute::copy(tiled_copy_fp16_16x16, rF32_dq_f16, tDQ_D_16x16);
                    }
                    __syncthreads();
                } else {
                    CUTE_UNROLL
                    for (int i = 0; i < size(tCrC); ++i) {
                        rC_fp16(i) = float_to_out<Element>(tCrC(i));
                    }
                    cute::copy(rC_fp16, tCsDQ_fp16_C);
                    __syncthreads();
                }

                Tensor gDQ_out = make_tensor(
                    make_gmem_ptr(dQ_out_ptr + dq_head_base + static_cast<int64_t>(q_start_row) * dq_stride_l),
                    make_shape(Int<TILE_M>{}, Int<TILE_K>{}),
                    make_stride(dq_stride_l, _1{}));
                Tensor tDQgDQ_out = thr_copy_g2r.partition_D(gDQ_out);
                cute::copy(tiled_copy_g2r, tDQ_S_f16, rQ);
                if (valid_q_rows >= TILE_M) {
                    cute::copy(tiled_copy_g2r, rQ, tDQgDQ_out);
                } else {
                    tQpQ(0, 0) = (row_m0_g2r < valid_q_rows);
                    cute::copy_if(tiled_copy_g2r, tQpQ, rQ, tDQgDQ_out);
                }

                __syncthreads();
                if (has_next) {
                    load_q_do_tile(block_q_idx + 1, q_head_base, do_head_base);
                    if constexpr (HAS_ROPE) {
                        const int next_q_row = (block_q_idx + 1) * TILE_M;
                        apply_rope_fwd_32x8<TILE_K>(
                            rQ, cos_q_ptr, sin_q_ptr, next_q_row, q_rope_offset, lq_i - next_q_row,
                            row_m0_g2r, row_m1_g2r, col_vec_g2r, is_second_half_g2r);
                    }
                    r2s_store(rQ, tQsQ);
                    r2s_store(rDO, tDOsDO);
                    __syncthreads();
                }
            }
        }
    }

    // 4. Epilogue: accumulate dV & dK (FP32 atomicAdd if split_kv, else direct FP16 store)
    Tensor cC_kv = thr_mma_kv.partition_C(
        make_identity_tensor(make_shape(Int<TILE_N>{}, Int<TILE_K>{})));

    if (split_kv) {
        const int kv_mma_row_a = get<0>(cC_kv(0, 0, 0));
        const int kv_mma_row_b = get<0>(cC_kv(2, 0, 0));
        const bool valid_ka = (kv_mma_row_a < valid_k_rows);
        const bool valid_kb = (kv_mma_row_b < valid_k_rows);

        const int64_t kv_f32_base = static_cast<int64_t>(h_kv) * Total_Lk * TILE_K + k_row_idx * TILE_K;
        float* dv_row_a = valid_ka ? (dV_fp32_ptr + kv_f32_base + static_cast<int64_t>(kv_mma_row_a) * TILE_K) : nullptr;
        float* dv_row_b = valid_kb ? (dV_fp32_ptr + kv_f32_base + static_cast<int64_t>(kv_mma_row_b) * TILE_K) : nullptr;
        float* dk_row_a = valid_ka ? (dK_fp32_ptr + kv_f32_base + static_cast<int64_t>(kv_mma_row_a) * TILE_K) : nullptr;
        float* dk_row_b = valid_kb ? (dK_fp32_ptr + kv_f32_base + static_cast<int64_t>(kv_mma_row_b) * TILE_K) : nullptr;

        CUTE_UNROLL
        for (int ni = 0; ni < size<2>(tCrDV); ++ni) {
            const int col_0 = get<1>(cC_kv(0, 0, ni));
            const int col_1 = get<1>(cC_kv(1, 0, ni));
            if (valid_ka) {
                atomicAdd(dv_row_a + col_0, tCrDV(0, 0, ni));
                atomicAdd(dv_row_a + col_1, tCrDV(1, 0, ni));
                atomicAdd(dk_row_a + col_0, tCrDK(0, 0, ni));
                atomicAdd(dk_row_a + col_1, tCrDK(1, 0, ni));
            }
            if (valid_kb) {
                atomicAdd(dv_row_b + col_0, tCrDV(2, 0, ni));
                atomicAdd(dv_row_b + col_1, tCrDV(3, 0, ni));
                atomicAdd(dk_row_b + col_0, tCrDK(2, 0, ni));
                atomicAdd(dk_row_b + col_1, tCrDK(3, 0, ni));
            }
        }
        return;
    }

    __syncthreads(); // Protect [0..24 KB) if main loop was skipped due to causal bounds
    {
        const int64_t dk_off = k_row_idx * dk_stride_l + static_cast<int64_t>(h_kv) * dk_stride_h;
        const int64_t dv_off = k_row_idx * dv_stride_l + static_cast<int64_t>(h_kv) * dv_stride_h;

        Tensor gDK = make_tensor(make_gmem_ptr(dK_out_ptr + dk_off),
                                 make_shape(Int<TILE_N>{}, Int<TILE_K>{}),
                                 make_stride(dk_stride_l, _1{}));
        Tensor gDV = make_tensor(make_gmem_ptr(dV_out_ptr + dv_off),
                                 make_shape(Int<TILE_N>{}, Int<TILE_K>{}),
                                 make_stride(dv_stride_l, _1{}));
        Tensor tDKgDK = thr_copy_g2r.partition_D(gDK);
        Tensor tDVgDV = thr_copy_g2r.partition_D(gDV);

        Tensor rC_kv_fp16 = make_tensor_like<Element>(tCrDV);
        constexpr int FRAG_K_ELEMS = (TILE_N * TILE_K) / NUM_THREADS;
        alignas(16) Element buf_kv_out[FRAG_K_ELEMS];
        Tensor rKV_out = make_tensor(make_rmem_ptr(buf_kv_out), make_layout(shape(tKsK)));

        // Store dV -> sStaging_fp16 -> gDV
        CUTE_UNROLL
        for (int i = 0; i < size(tCrDV); ++i) {
            rC_kv_fp16(i) = float_to_out<Element>(tCrDV(i));
        }
        cute::copy(rC_kv_fp16, tCsStg_C);
        __syncthreads();

        cute::copy(tiled_copy_g2r, tStg_S, rKV_out);
        if (k_tile_in_bounds) {
            cute::copy(tiled_copy_g2r, rKV_out, tDVgDV);
        } else {
            cute::copy_if(tiled_copy_g2r, tKpK, rKV_out, tDVgDV);
        }
        __syncthreads();

        // Scale dK -> optional RoPE backward -> sStaging_fp16 -> gDK
        CUTE_UNROLL
        for (int i = 0; i < size(tCrDK); ++i) {
            tCrDK(i) *= sm_scale;
        }

        if constexpr (HAS_ROPE) {
            TiledCopyF32 tiled_copy_f32;
            auto thr_copy_f32 = tiled_copy_f32.get_thread_slice(tid);
            TiledCopyFP16_16x16 tiled_copy_fp16_16x16;
            auto thr_copy_fp16_16x16 = tiled_copy_fp16_16x16.get_thread_slice(tid);

            Tensor tStgF32_S   = thr_copy_f32.partition_S(sStaging_fp32);
            Tensor tStg_D_16x16 = thr_copy_fp16_16x16.partition_D(sStaging_fp16);
            Tensor rF32        = make_fragment_like(tStgF32_S);
            Tensor rF32_fp16   = make_tensor_like<Element>(rF32);

            const int row_in_step_f32  = tid >> 4;
            const int col_vec_f32      = tid & 15;
            const bool is_second_h_f32 = (col_vec_f32 >= 8);

            cute::copy(tCrDK, tCsStgF32_C);
            __syncthreads();

            cute::copy(tiled_copy_f32, tStgF32_S, rF32);
            apply_rope_bwd_f32_16x16<TILE_K>(
                rF32, cos_k_active, sin_k_active, k_start_col, k_rope_offset, valid_k_rows,
                row_in_step_f32, col_vec_f32, is_second_h_f32);

            CUTE_UNROLL
            for (int i = 0; i < size(rF32); ++i) {
                rF32_fp16(i) = float_to_out<Element>(rF32(i));
            }
            cute::copy(tiled_copy_fp16_16x16, rF32_fp16, tStg_D_16x16);
            __syncthreads();
        } else {
            CUTE_UNROLL
            for (int i = 0; i < size(tCrDK); ++i) {
                rC_kv_fp16(i) = float_to_out<Element>(tCrDK(i));
            }
            cute::copy(rC_kv_fp16, tCsStg_C);
            __syncthreads();
        }

        cute::copy(tiled_copy_g2r, tStg_S, rKV_out);
        if (k_tile_in_bounds) {
            cute::copy(tiled_copy_g2r, rKV_out, tDKgDK);
        } else {
            cute::copy_if(tiled_copy_g2r, tKpK, rKV_out, tDKgDK);
        }
    }
}

// =================================================================================================
// 3. Internal Host Coordinator
// =================================================================================================

void launch_fused_mha_varlen_bwd_impl(
    const at::Tensor& do_grad,                        // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& q,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& o,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& lse,                            // (H_q, Total_Lq) [FP32]
    const at::Tensor& cu_seqlens_q,                   // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                   // (B + 1,) [Int32]
    const std::optional<at::Tensor>& offsets,         // (B,) [Int32] (optional, RoPE1D only)
    int64_t max_seqlen_k,                             // scalar [int64]
    at::Tensor& dq_out,                               // (Total_Lq, H_q, 64) [FP16]
    at::Tensor& dk_out,                               // (Total_Lk, H_kv, 64) [FP16]
    at::Tensor& dv_out,                               // (Total_Lk, H_kv, 64) [FP16]
    RopeMode rope_mode,                               // positional encoding dispatch mode
    const std::optional<at::Tensor>& cos_q,           // (L_max, 64) or (Total_Lq, 64) [FP16]
    const std::optional<at::Tensor>& sin_q,           // (L_max, 64) or (Total_Lq, 64) [FP16]
    const std::optional<at::Tensor>& cos_k,           // (Total_Lk, 64) [FP16] (RoPE2D only)
    const std::optional<at::Tensor>& sin_k,           // (Total_Lk, 64) [FP16] (RoPE2D only)
    bool is_causal                                    // scalar [bool]
) {
    // 1. Input validation & alignment guards
    at::cuda::CUDAGuard device_guard(q.device());

    TORCH_CHECK(do_grad.is_cuda() && q.is_cuda() && k.is_cuda() && v.is_cuda() && o.is_cuda(),
                "do_grad, q, k, v, o must be CUDA tensors");
    TORCH_CHECK(lse.is_cuda() && cu_seqlens_q.is_cuda() && cu_seqlens_k.is_cuda(),
                "lse, cu_seqlens_q, cu_seqlens_k must be CUDA tensors");
    TORCH_CHECK(dq_out.is_cuda() && dk_out.is_cuda() && dv_out.is_cuda(),
                "dq_out, dk_out, dv_out must be CUDA tensors");

    TORCH_CHECK(
        do_grad.device() == q.device() && k.device() == q.device() && v.device() == q.device() &&
        o.device() == q.device() && lse.device() == q.device() && cu_seqlens_q.device() == q.device() &&
        cu_seqlens_k.device() == q.device() && dq_out.device() == q.device() &&
        dk_out.device() == q.device() && dv_out.device() == q.device(),
        "All input and output tensors must reside on the same CUDA device"
    );

    TORCH_CHECK(
        do_grad.scalar_type() == at::kHalf && q.scalar_type() == at::kHalf &&
        k.scalar_type() == at::kHalf && v.scalar_type() == at::kHalf &&
        o.scalar_type() == at::kHalf && dq_out.scalar_type() == at::kHalf &&
        dk_out.scalar_type() == at::kHalf && dv_out.scalar_type() == at::kHalf,
        "do_grad, q, k, v, o, dq_out, dk_out, dv_out must be float16"
    );
    TORCH_CHECK(lse.scalar_type() == at::kFloat, "lse must be float32");
    TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt && cu_seqlens_k.scalar_type() == at::kInt,
                "cu_seqlens_q and cu_seqlens_k must be int32");

    TORCH_CHECK(lse.is_contiguous(), "lse must be contiguous");
    TORCH_CHECK(cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(),
                "cu_seqlens_q and cu_seqlens_k must be contiguous");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && o.dim() == 3 &&
                do_grad.dim() == 3 && dq_out.dim() == 3 && dk_out.dim() == 3 && dv_out.dim() == 3,
                "All Q/K/V/O/grad tensors must have shape (Total_L, H, 64)");
    TORCH_CHECK(q.size(2) == 64 && k.size(2) == 64 && v.size(2) == 64 &&
                o.size(2) == 64 && do_grad.size(2) == 64 &&
                dq_out.size(2) == 64 && dk_out.size(2) == 64 && dv_out.size(2) == 64,
                "Head dimension must be 64");

    const int64_t Total_Lq = q.size(0);
    const int64_t H_q      = q.size(1);
    const int64_t Total_Lk = k.size(0);
    const int64_t H_kv     = k.size(1);

    TORCH_CHECK(do_grad.sizes() == q.sizes() && o.sizes() == q.sizes() && dq_out.sizes() == q.sizes(),
                "do_grad, o, dq_out shapes must match q shape (Total_Lq, H_q, 64)");
    TORCH_CHECK(v.sizes() == k.sizes() && dk_out.sizes() == k.sizes() && dv_out.sizes() == k.sizes(),
                "v, dk_out, dv_out shapes must match k shape (Total_Lk, H_kv, 64)");
    TORCH_CHECK(H_q > 0 && H_kv > 0 && (H_q % H_kv == 0),
                "H_q must be a positive multiple of H_kv");
    TORCH_CHECK(lse.dim() == 2 && lse.size(0) == H_q && lse.size(1) == Total_Lq,
                "lse must have shape (H_q, Total_Lq)");

    TORCH_CHECK(
        do_grad.stride(2) == 1 && q.stride(2) == 1 && k.stride(2) == 1 &&
        v.stride(2) == 1 && o.stride(2) == 1 && dq_out.stride(2) == 1 &&
        dk_out.stride(2) == 1 && dv_out.stride(2) == 1,
        "Last dimension stride must be 1 for all THD tensors"
    );
    TORCH_CHECK(
        (do_grad.stride(0) % 8 == 0) && (do_grad.stride(1) % 8 == 0) &&
        (q.stride(0) % 8 == 0)       && (q.stride(1) % 8 == 0)       &&
        (k.stride(0) % 8 == 0)       && (k.stride(1) % 8 == 0)       &&
        (v.stride(0) % 8 == 0)       && (v.stride(1) % 8 == 0)       &&
        (o.stride(0) % 8 == 0)       && (o.stride(1) % 8 == 0)       &&
        (dq_out.stride(0) % 8 == 0)  && (dq_out.stride(1) % 8 == 0)  &&
        (dk_out.stride(0) % 8 == 0)  && (dk_out.stride(1) % 8 == 0)  &&
        (dv_out.stride(0) % 8 == 0)  && (dv_out.stride(1) % 8 == 0),
        "Token and head strides must be multiples of 8 for 128-bit vector access"
    );
    TORCH_CHECK(
        (do_grad.numel() == 0 || is_aligned_16(do_grad.data_ptr<at::Half>())) &&
        (q.numel() == 0       || is_aligned_16(q.data_ptr<at::Half>()))       &&
        (k.numel() == 0       || is_aligned_16(k.data_ptr<at::Half>()))       &&
        (v.numel() == 0       || is_aligned_16(v.data_ptr<at::Half>()))       &&
        (o.numel() == 0       || is_aligned_16(o.data_ptr<at::Half>()))       &&
        (dq_out.numel() == 0  || is_aligned_16(dq_out.data_ptr<at::Half>()))  &&
        (dk_out.numel() == 0  || is_aligned_16(dk_out.data_ptr<at::Half>()))  &&
        (dv_out.numel() == 0  || is_aligned_16(dv_out.data_ptr<at::Half>())),
        "All tensor data pointers must be 16-byte aligned for 128-bit vector access"
    );

    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1 &&
                cu_seqlens_q.size(0) >= 1 && cu_seqlens_q.size(0) == cu_seqlens_k.size(0),
                "cu_seqlens_q and cu_seqlens_k must be 1D tensors of identical length >= 1");
    TORCH_CHECK(max_seqlen_k >= 0, "max_seqlen_k must be non-negative");

    const int64_t B = cu_seqlens_q.size(0) - 1;

    if (offsets.has_value()) {
        TORCH_CHECK(offsets->is_cuda() && offsets->device() == q.device() &&
                    offsets->is_contiguous() && offsets->scalar_type() == at::kInt &&
                    offsets->dim() == 1 && offsets->size(0) == B,
                    "offsets must be a contiguous CUDA int32 tensor of shape (B,)");
    }

    const cutlass::half_t* cos_q_ptr = nullptr;
    const cutlass::half_t* sin_q_ptr = nullptr;
    const cutlass::half_t* cos_k_ptr = nullptr;
    const cutlass::half_t* sin_k_ptr = nullptr;

    auto validate_rope_table = [&](const at::Tensor& t, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == q.device(), name, " must be a CUDA tensor on the same device as q");
        TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(t.scalar_type() == at::kHalf, name, " must be float16");
        TORCH_CHECK(t.dim() == 2 && t.size(1) == 64, name, " must be a 2D tensor of shape (L, 64)");
        TORCH_CHECK(t.numel() == 0 || is_aligned_16(t.data_ptr<at::Half>()), name, " data pointer must be 16-byte aligned");
    };

    if (rope_mode == RopeMode::RoPE1D) {
        TORCH_CHECK(cos_q.has_value() && sin_q.has_value(),
                    "cos and sin must both be provided for RoPE1D");
        TORCH_CHECK(!cos_k.has_value() && !sin_k.has_value(),
                    "cos_k and sin_k must not be passed separately for RoPE1D");
        validate_rope_table(*cos_q, "cos");
        validate_rope_table(*sin_q, "sin");
        TORCH_CHECK(cos_q->sizes() == sin_q->sizes(),
                    "cos and sin must have matching shape (L_max, 64)");
        if (Total_Lq > 0 || Total_Lk > 0) {
            TORCH_CHECK(cos_q->size(0) > 0, "cos/sin table must have L_max > 0 for non-empty sequences");
        }
        cos_q_ptr = reinterpret_cast<const cutlass::half_t*>(cos_q->data_ptr<at::Half>());
        sin_q_ptr = reinterpret_cast<const cutlass::half_t*>(sin_q->data_ptr<at::Half>());
        cos_k_ptr = cos_q_ptr;
        sin_k_ptr = sin_q_ptr;
    } else if (rope_mode == RopeMode::RoPE2D) {
        TORCH_CHECK(cos_q.has_value() && sin_q.has_value() && cos_k.has_value() && sin_k.has_value(),
                    "cos_q, sin_q, cos_k, and sin_k must all be provided for RoPE2D");
        TORCH_CHECK(!offsets.has_value(), "offsets is not supported in RoPE2D mode");
        validate_rope_table(*cos_q, "cos_q");
        validate_rope_table(*sin_q, "sin_q");
        validate_rope_table(*cos_k, "cos_k");
        validate_rope_table(*sin_k, "sin_k");
        TORCH_CHECK(cos_q->size(0) == Total_Lq && sin_q->size(0) == Total_Lq,
                    "cos_q and sin_q must have shape (Total_Lq, 64) for RoPE2D");
        TORCH_CHECK(cos_k->size(0) == Total_Lk && sin_k->size(0) == Total_Lk,
                    "cos_k and sin_k must have shape (Total_Lk, 64) for RoPE2D");
        cos_q_ptr = reinterpret_cast<const cutlass::half_t*>(cos_q->data_ptr<at::Half>());
        sin_q_ptr = reinterpret_cast<const cutlass::half_t*>(sin_q->data_ptr<at::Half>());
        cos_k_ptr = reinterpret_cast<const cutlass::half_t*>(cos_k->data_ptr<at::Half>());
        sin_k_ptr = reinterpret_cast<const cutlass::half_t*>(sin_k->data_ptr<at::Half>());
    } else {
        TORCH_CHECK(!cos_q.has_value() && !sin_q.has_value() && !cos_k.has_value() && !sin_k.has_value(),
                    "RoPE tables must be omitted when RopeMode::None is active");
    }

    // 2. Empty / zero-grid guard
    if (B == 0 || max_seqlen_k == 0 || Total_Lq == 0 || Total_Lk == 0) {
        if (Total_Lq > 0) dq_out.zero_();
        if (Total_Lk > 0) {
            dk_out.zero_();
            dv_out.zero_();
        }
        return;
    }

    // 3. Adaptive G1 dispatch & buffer allocation
    constexpr int TILE_M = 32;
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 64;
    constexpr int NUM_THREADS = 256;
    constexpr int smem_size =
        (2 * TILE_N * TILE_K + 2 * TILE_M * TILE_K + 2 * TILE_M * TILE_N) *
        static_cast<int>(sizeof(cutlass::half_t));
    static_assert(smem_size == 32768 && smem_size <= 49152,
                  "SM75 BWD SMEM budget must stay 32 KB (2 CTAs/SM, no opt-in needed)");

    const int64_t num_k_blocks = (max_seqlen_k + TILE_N - 1) / TILE_N;
    const int64_t num_groups = H_q / H_kv;
    const int64_t base_ctas = num_k_blocks * B * H_kv;
    const bool parallel_hq = (base_ctas < 64) && (num_groups > 1);
    const int64_t hq_ctas = num_k_blocks * B * (parallel_hq ? H_q : H_kv);

    int split_q = 1;
    if ((base_ctas < 64) && (hq_ctas < 80) && B > 0) {
        const int64_t avg_lq = (Total_Lq + B - 1) / B;
        const int64_t avg_q_blocks = (avg_lq + TILE_M - 1) / TILE_M;
        const int64_t max_splits = std::max<int64_t>(1, std::min<int64_t>(8, avg_q_blocks / 4));
        const int64_t needed_splits = (80 + hq_ctas - 1) / hq_ctas;
        split_q = static_cast<int>(std::min(max_splits, needed_splits));
    }
    const bool split_kv = parallel_hq || (split_q > 1);
    const bool dq_aliases_do = (dq_out.data_ptr() == do_grad.data_ptr());
    const bool direct_dq_fp16 = (num_k_blocks == 1) && (!dq_aliases_do);

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    constexpr float LOG2E = 1.4426950408889634f;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(TILE_K));
    const float sm_scale_log2e = sm_scale * LOG2E;

    const auto* do_ptr = reinterpret_cast<const cutlass::half_t*>(do_grad.data_ptr<at::Half>());
    const auto* q_ptr  = reinterpret_cast<const cutlass::half_t*>(q.data_ptr<at::Half>());
    const auto* k_ptr  = reinterpret_cast<const cutlass::half_t*>(k.data_ptr<at::Half>());
    const auto* v_ptr  = reinterpret_cast<const cutlass::half_t*>(v.data_ptr<at::Half>());
    const auto* o_ptr  = reinterpret_cast<const cutlass::half_t*>(o.data_ptr<at::Half>());
    const float* lse_ptr = lse.data_ptr<float>();
    auto* dk_ptr = reinterpret_cast<cutlass::half_t*>(dk_out.data_ptr<at::Half>());
    auto* dv_ptr = reinterpret_cast<cutlass::half_t*>(dv_out.data_ptr<at::Half>());
    auto* dq_out_ptr = reinterpret_cast<cutlass::half_t*>(dq_out.data_ptr<at::Half>());
    const int32_t* cu_q_ptr = cu_seqlens_q.data_ptr<int32_t>();
    const int32_t* cu_k_ptr = cu_seqlens_k.data_ptr<int32_t>();
    const int32_t* offsets_ptr = (rope_mode == RopeMode::RoPE1D && offsets.has_value())
        ? offsets->data_ptr<int32_t>()
        : nullptr;

    const int64_t do_stride_l = do_grad.stride(0);
    const int64_t do_stride_h = do_grad.stride(1);
    const int64_t q_stride_l  = q.stride(0);
    const int64_t q_stride_h  = q.stride(1);
    const int64_t k_stride_l  = k.stride(0);
    const int64_t k_stride_h  = k.stride(1);
    const int64_t v_stride_l  = v.stride(0);
    const int64_t v_stride_h  = v.stride(1);
    const int64_t o_stride_l  = o.stride(0);
    const int64_t o_stride_h  = o.stride(1);
    const int64_t dk_stride_l = dk_out.stride(0);
    const int64_t dk_stride_h = dk_out.stride(1);
    const int64_t dv_stride_l = dv_out.stride(0);
    const int64_t dv_stride_h = dv_out.stride(1);
    const int64_t dq_stride_l = dq_out.stride(0);
    const int64_t dq_stride_h = dq_out.stride(1);

    // 4. Preprocess D = rowsum(dO * O) once in O(Total_Lq)
    at::Tensor d_buf = at::empty({H_q, Total_Lq}, q.options().dtype(at::kFloat));
    float* d_buf_ptr = d_buf.data_ptr<float>();
    {
        constexpr int PRE_TILE_TOKENS = 16;
        constexpr int PRE_THREADS = 128;
        const int64_t num_pre_tiles = (Total_Lq + PRE_TILE_TOKENS - 1) / PRE_TILE_TOKENS;
        const dim3 grid_pre(
            static_cast<unsigned int>(num_pre_tiles),
            static_cast<unsigned int>(H_q),
            1U);
        const dim3 block_pre(PRE_THREADS);
        kernel_bwd_preprocess_do_o<PRE_TILE_TOKENS, TILE_K, PRE_THREADS>
            <<<grid_pre, block_pre, 0, stream>>>(
                do_ptr,
                o_ptr,
                d_buf_ptr,
                Total_Lq,
                do_stride_l,
                do_stride_h,
                o_stride_l,
                o_stride_h);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 5. Launch main backward kernel (32 KB SMEM -> 2 CTAs/SM)
    at::Tensor dq_fp32 = direct_dq_fp16 ? at::Tensor() : at::zeros({H_q, Total_Lq, 64}, q.options().dtype(at::kFloat));
    at::Tensor dk_fp32 = split_kv ? at::zeros({H_kv, Total_Lk, 64}, k.options().dtype(at::kFloat)) : at::Tensor();
    at::Tensor dv_fp32 = split_kv ? at::zeros({H_kv, Total_Lk, 64}, v.options().dtype(at::kFloat)) : at::Tensor();

    float* dq_fp32_ptr = direct_dq_fp16 ? nullptr : dq_fp32.data_ptr<float>();
    float* dk_fp32_ptr = split_kv ? dk_fp32.data_ptr<float>() : nullptr;
    float* dv_fp32_ptr = split_kv ? dv_fp32.data_ptr<float>() : nullptr;

    {
        const dim3 grid(
            static_cast<unsigned int>(split_kv ? (num_k_blocks * split_q) : num_k_blocks),
            static_cast<unsigned int>(B),
            static_cast<unsigned int>(split_kv ? H_q : H_kv));
        const dim3 block(NUM_THREADS);

        auto launch_bwd = [&](auto rope_mode_tag, auto is_causal_tag, auto direct_dq_tag) {
            constexpr RopeMode kRopeMode = decltype(rope_mode_tag)::value;
            constexpr bool kIsCausal     = decltype(is_causal_tag)::value;
            constexpr bool kDirectDq     = decltype(direct_dq_tag)::value;

            kernel_fused_mha_varlen_bwd<
                TILE_M, TILE_N, TILE_K, NUM_THREADS, kRopeMode, kIsCausal, kDirectDq
            ><<<grid, block, smem_size, stream>>>(
                do_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                lse_ptr,
                d_buf_ptr,
                dq_fp32_ptr,
                dq_out_ptr,
                dk_fp32_ptr,
                dv_fp32_ptr,
                dk_ptr,
                dv_ptr,
                cu_q_ptr,
                cu_k_ptr,
                offsets_ptr,
                cos_q_ptr,
                sin_q_ptr,
                cos_k_ptr,
                sin_k_ptr,
                do_stride_l,
                do_stride_h,
                q_stride_l,
                q_stride_h,
                k_stride_l,
                k_stride_h,
                v_stride_l,
                v_stride_h,
                dq_stride_l,
                dq_stride_h,
                dk_stride_l,
                dk_stride_h,
                dv_stride_l,
                dv_stride_h,
                static_cast<int>(H_q),
                static_cast<int>(H_kv),
                Total_Lq,
                Total_Lk,
                split_q,
                split_kv,
                sm_scale,
                sm_scale_log2e);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };

        auto dispatch_direct = [&](auto rope_mode_tag, auto is_causal_tag) {
            if (direct_dq_fp16) {
                launch_bwd(rope_mode_tag, is_causal_tag, std::true_type{});
            } else {
                launch_bwd(rope_mode_tag, is_causal_tag, std::false_type{});
            }
        };

        auto dispatch_causal = [&](auto rope_mode_tag) {
            if (is_causal) {
                dispatch_direct(rope_mode_tag, std::true_type{});
            } else {
                dispatch_direct(rope_mode_tag, std::false_type{});
            }
        };

        switch (rope_mode) {
            case RopeMode::None:
                dispatch_causal(std::integral_constant<RopeMode, RopeMode::None>{});
                break;
            case RopeMode::RoPE1D:
                dispatch_causal(std::integral_constant<RopeMode, RopeMode::RoPE1D>{});
                break;
            case RopeMode::RoPE2D:
                dispatch_causal(std::integral_constant<RopeMode, RopeMode::RoPE2D>{});
                break;
        }
    }
    d_buf.reset();

    // 6. Cast FP32 reduction buffers -> FP16 with fused sm_scale & deferred RoPE backward
    constexpr int CAST_TILE_TOKENS = 16;
    constexpr int CAST_NUM_THREADS = 128;

    auto launch_cast = [&](
        RopeMode mode,
        const float* src_fp32_ptr,
        cutlass::half_t* dst_fp16_ptr,
        const int32_t* cu_ptr,
        const cutlass::half_t* cos_t_ptr,
        const cutlass::half_t* sin_t_ptr,
        int64_t total_tokens,
        int64_t num_heads,
        int64_t stride_l,
        int64_t stride_h,
        float scale_val
    ) {
        const int64_t num_tiles = (total_tokens + CAST_TILE_TOKENS - 1) / CAST_TILE_TOKENS;
        const dim3 grid_cast(
            static_cast<unsigned int>(num_tiles),
            static_cast<unsigned int>(num_heads),
            1U);
        const dim3 block_cast(CAST_NUM_THREADS);

        switch (mode) {
            case RopeMode::None:
                kernel_cast_grad_f32_to_f16<CAST_TILE_TOKENS, TILE_K, CAST_NUM_THREADS, RopeMode::None>
                    <<<grid_cast, block_cast, 0, stream>>>(
                        src_fp32_ptr, dst_fp16_ptr, cu_ptr, offsets_ptr, cos_t_ptr, sin_t_ptr,
                        static_cast<int>(B), total_tokens, stride_l, stride_h, scale_val);
                break;
            case RopeMode::RoPE1D:
                kernel_cast_grad_f32_to_f16<CAST_TILE_TOKENS, TILE_K, CAST_NUM_THREADS, RopeMode::RoPE1D>
                    <<<grid_cast, block_cast, 0, stream>>>(
                        src_fp32_ptr, dst_fp16_ptr, cu_ptr, offsets_ptr, cos_t_ptr, sin_t_ptr,
                        static_cast<int>(B), total_tokens, stride_l, stride_h, scale_val);
                break;
            case RopeMode::RoPE2D:
                kernel_cast_grad_f32_to_f16<CAST_TILE_TOKENS, TILE_K, CAST_NUM_THREADS, RopeMode::RoPE2D>
                    <<<grid_cast, block_cast, 0, stream>>>(
                        src_fp32_ptr, dst_fp16_ptr, cu_ptr, offsets_ptr, cos_t_ptr, sin_t_ptr,
                        static_cast<int>(B), total_tokens, stride_l, stride_h, scale_val);
                break;
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (!direct_dq_fp16) {
        launch_cast(
            rope_mode, dq_fp32_ptr, dq_out_ptr, cu_q_ptr, cos_q_ptr, sin_q_ptr,
            Total_Lq, H_q, dq_stride_l, dq_stride_h, sm_scale);
        dq_fp32.reset();
    }

    if (split_kv) {
        const cutlass::half_t* cos_k_cast = (rope_mode == RopeMode::RoPE2D) ? cos_k_ptr : cos_q_ptr;
        const cutlass::half_t* sin_k_cast = (rope_mode == RopeMode::RoPE2D) ? sin_k_ptr : sin_q_ptr;
        launch_cast(
            rope_mode, dk_fp32_ptr, dk_ptr, cu_k_ptr, cos_k_cast, sin_k_cast,
            Total_Lk, H_kv, dk_stride_l, dk_stride_h, sm_scale);
        dk_fp32.reset();

        launch_cast(
            RopeMode::None, dv_fp32_ptr, dv_ptr, cu_k_ptr, nullptr, nullptr,
            Total_Lk, H_kv, dv_stride_l, dv_stride_h, 1.0f);
        dv_fp32.reset();
    }
}

} // namespace mha_bwd_detail

// =================================================================================================
// 4. Public Host Launchers
// =================================================================================================

void launch_fused_mha_varlen_bwd_into(
    const at::Tensor& do_grad,                        // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& q,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& o,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& lse,                            // (H_q, Total_Lq) [FP32]
    const at::Tensor& cu_seqlens_q,                   // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                   // (B + 1,) [Int32]
    const std::optional<at::Tensor>& offsets,         // (B,) [Int32]
    int64_t max_seqlen_k,                             // scalar [int64]
    at::Tensor& dq_out,                               // (Total_Lq, H_q, 64) [FP16]
    at::Tensor& dk_out,                               // (Total_Lk, H_kv, 64) [FP16]
    at::Tensor& dv_out,                               // (Total_Lk, H_kv, 64) [FP16]
    const std::optional<at::Tensor>& cos,             // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& sin,             // (L_max, 64) [FP16] (optional)
    bool is_causal                                    // scalar [bool]
) {
    TORCH_CHECK(cos.has_value() == sin.has_value(),
                "cos and sin must either both be provided or both be omitted");
    const RopeMode rope_mode = cos.has_value() ? RopeMode::RoPE1D : RopeMode::None;
    mha_bwd_detail::launch_fused_mha_varlen_bwd_impl(
        do_grad, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k, offsets, max_seqlen_k,
        dq_out, dk_out, dv_out, rope_mode, cos, sin, std::nullopt, std::nullopt, is_causal
    );
}

void launch_fused_mha_varlen_rope2d_bwd_into(
    const at::Tensor& do_grad,                        // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& q,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& o,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& lse,                            // (H_q, Total_Lq) [FP32]
    const at::Tensor& cu_seqlens_q,                   // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                   // (B + 1,) [Int32]
    int64_t max_seqlen_k,                             // scalar [int64]
    at::Tensor& dq_out,                               // (Total_Lq, H_q, 64) [FP16]
    at::Tensor& dk_out,                               // (Total_Lk, H_kv, 64) [FP16]
    at::Tensor& dv_out,                               // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& cos_q,                          // (Total_Lq, 64) [FP16]
    const at::Tensor& sin_q,                          // (Total_Lq, 64) [FP16]
    const at::Tensor& cos_k,                          // (Total_Lk, 64) [FP16]
    const at::Tensor& sin_k,                          // (Total_Lk, 64) [FP16]
    bool is_causal                                    // scalar [bool]
) {
    mha_bwd_detail::launch_fused_mha_varlen_bwd_impl(
        do_grad, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k, std::nullopt, max_seqlen_k,
        dq_out, dk_out, dv_out, RopeMode::RoPE2D, cos_q, sin_q, cos_k, sin_k, is_causal
    );
}

// Public host wrapper for fused_mha_varlen_bwd.
// Returns (dq: (Total_Lq, H_q, 64) [FP16], dk: (Total_Lk, H_kv, 64) [FP16], dv: (Total_Lk, H_kv, 64) [FP16]).

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_mha_varlen_bwd(
    const at::Tensor& do_grad,                        // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& q,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& o,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& lse,                            // (H_q, Total_Lq) [FP32]
    const at::Tensor& cu_seqlens_q,                   // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                   // (B + 1,) [Int32]
    const std::optional<at::Tensor>& offsets,         // (B,) [Int32]
    int64_t max_seqlen_k,                             // scalar [int64]
    const std::optional<at::Tensor>& cos,             // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& sin,             // (L_max, 64) [FP16] (optional)
    bool is_causal                                    // scalar [bool]
) {
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3, "q and k must be 3D tensors (Total_L, H, 64)");
    const int64_t Total_Lq = q.size(0);
    const int64_t H_q      = q.size(1);
    const int64_t Total_Lk = k.size(0);
    const int64_t H_kv     = k.size(1);

    at::Tensor dq = at::empty({Total_Lq, H_q, 64}, q.options());
    at::Tensor dk = at::empty({Total_Lk, H_kv, 64}, k.options());
    at::Tensor dv = at::empty({Total_Lk, H_kv, 64}, v.options());

    launch_fused_mha_varlen_bwd_into(
        do_grad, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k,
        offsets, max_seqlen_k, dq, dk, dv, cos, sin, is_causal
    );

    return std::make_tuple(dq, dk, dv);
}

// Public host wrapper for fused_mha_varlen_rope2d_bwd.
// Returns (dq: (Total_Lq, H_q, 64) [FP16], dk: (Total_Lk, H_kv, 64) [FP16], dv: (Total_Lk, H_kv, 64) [FP16]).

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_mha_varlen_rope2d_bwd(
    const at::Tensor& do_grad,                        // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& q,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                              // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& o,                              // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& lse,                            // (H_q, Total_Lq) [FP32]
    const at::Tensor& cu_seqlens_q,                   // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                   // (B + 1,) [Int32]
    int64_t max_seqlen_k,                             // scalar [int64]
    const at::Tensor& cos_q,                          // (Total_Lq, 64) [FP16]
    const at::Tensor& sin_q,                          // (Total_Lq, 64) [FP16]
    const at::Tensor& cos_k,                          // (Total_Lk, 64) [FP16]
    const at::Tensor& sin_k,                          // (Total_Lk, 64) [FP16]
    bool is_causal                                    // scalar [bool]
) {
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3, "q and k must be 3D tensors (Total_L, H, 64)");
    const int64_t Total_Lq = q.size(0);
    const int64_t H_q      = q.size(1);
    const int64_t Total_Lk = k.size(0);
    const int64_t H_kv     = k.size(1);

    at::Tensor dq = at::empty({Total_Lq, H_q, 64}, q.options());
    at::Tensor dk = at::empty({Total_Lk, H_kv, 64}, k.options());
    at::Tensor dv = at::empty({Total_Lk, H_kv, 64}, v.options());

    launch_fused_mha_varlen_rope2d_bwd_into(
        do_grad, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_k, dq, dk, dv, cos_q, sin_q, cos_k, sin_k, is_causal
    );

    return std::make_tuple(dq, dk, dv);
}
