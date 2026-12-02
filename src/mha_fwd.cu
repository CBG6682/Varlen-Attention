#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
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
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include "mha_common.cuh"
#include "mha_ops.cuh"

using namespace cute;

// Varlen FlashAttention + Fused RoPE Forward kernel (SM75 64x64x64).

namespace mha_fwd_detail {

// Apply forward RoPE in registers (16x8 thread layout, 8 half elements per row step).
template <int TILE_K, typename Element, typename FragFP16>
__device__ __forceinline__ void apply_rope_fwd_16x8(
    FragFP16& rTile,
    const Element* __restrict__ cos_ptr,
    const Element* __restrict__ sin_ptr,
    int tile_start_pos,
    int offset,
    int valid_rows,
    int row_in_step,
    int col_vec_idx,
    bool is_second_half
) {
    #pragma unroll
    for (int m = 0; m < size<1>(rTile); ++m) {
        const int row_in_tile = m * 16 + row_in_step;
        const bool valid_row = (row_in_tile < valid_rows);
        const int64_t rope_pos = valid_row
            ? (static_cast<int64_t>(offset) + tile_start_pos + row_in_tile)
            : int64_t{0};
        const uint4 cos_u4 = *reinterpret_cast<const uint4*>(
            cos_ptr + rope_pos * TILE_K + col_vec_idx * 8);
        const uint4 sin_u4 = *reinterpret_cast<const uint4*>(
            sin_ptr + rope_pos * TILE_K + col_vec_idx * 8);
        apply_rope_fwd_8elem_shfl(
            &rTile(0, m, 0),
            reinterpret_cast<const __half2*>(&cos_u4),
            reinterpret_cast<const __half2*>(&sin_u4),
            is_second_half
        );
        if (!valid_row) {
            cute::clear(rTile(_, m, 0));
        }
    }
}

// Compile-time 2-stage S2R B-pipelined GEMM step (operand A stays resident in registers).
template <
    int K_STEPS,
    int STEP = 0,
    typename TiledMMAType,
    typename S2RCopyB,
    typename TensorSB,
    typename TensorRB,
    typename FragA,
    typename FragB,
    typename FragAcc
>
__device__ __forceinline__ void gemm_b_pipelined_step(
    TiledMMAType const& tiled_mma,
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
        cute::copy(s2r_b, tBs(_, _, Int<STEP + 1>{}), tBrB(_, _, Int<NEXT>{}));
    }
    cute::gemm(tiled_mma, tCrA(_, _, Int<STEP>{}), tCrB(_, _, Int<CURR>{}), tCrAcc);
    if constexpr (STEP + 1 < K_STEPS) {
        gemm_b_pipelined_step<K_STEPS, STEP + 1>(
            tiled_mma, s2r_b, tBs, tBrB, tCrA, tCrB, tCrAcc);
    }
}

template <
    int K_STEPS,
    typename TiledMMAType,
    typename S2RCopyB,
    typename TensorSB,
    typename TensorRB,
    typename FragA,
    typename FragB,
    typename FragAcc
>
__device__ __forceinline__ void gemm_b_pipelined(
    TiledMMAType const& tiled_mma,
    S2RCopyB const& s2r_b,
    TensorSB const& tBs,
    TensorRB& tBrB,
    FragA const& tCrA,
    FragB const& tCrB,
    FragAcc& tCrAcc
) {
    cute::copy(s2r_b, tBs(_, _, Int<0>{}), tBrB(_, _, Int<0>{}));
    gemm_b_pipelined_step<K_STEPS, 0>(
        tiled_mma, s2r_b, tBs, tBrB, tCrA, tCrB, tCrAcc);
}

template <
    typename Element,
    int TILE_M,
    int TILE_N,
    int TILE_K,
    int NUM_THREADS,
    RopeMode ROPE_MODE,
    bool IS_CAUSAL,
    typename SmemLayoutKMajor,
    typename SmemLayoutMNMajor,
    typename TiledCopyG2R,
    typename CopyAtomLSE,
    typename TiledMMAType,
    typename S2RCopyAtomA,
    typename S2RCopyAtomB_KMajor,
    typename S2RCopyAtomB_MNMajor
>
__global__ void __launch_bounds__(NUM_THREADS, 3) kernel_fused_mha_varlen_fwd(
    const Element* __restrict__ gQ_ptr,          // (Total_Lq, H_q, 64) [FP16]
    const Element* __restrict__ gK_ptr,          // (Total_Lk, H_kv, 64) [FP16]
    const Element* __restrict__ gV_ptr,          // (Total_Lk, H_kv, 64) [FP16]
    const int32_t* __restrict__ cu_seqlens_q,    // (B + 1,) [Int32]
    const int32_t* __restrict__ cu_seqlens_k,    // (B + 1,) [Int32]
    const Element* __restrict__ gCosQ_ptr,       // (L_max, 64) [RoPE1D] or (Total_Lq, 64) [RoPE2D]
    const Element* __restrict__ gSinQ_ptr,       // (L_max, 64) [RoPE1D] or (Total_Lq, 64) [RoPE2D]
    const Element* __restrict__ gCosK_ptr,       // (L_max, 64) [RoPE1D] or (Total_Lk, 64) [RoPE2D]
    const Element* __restrict__ gSinK_ptr,       // (L_max, 64) [RoPE1D] or (Total_Lk, 64) [RoPE2D]
    const int32_t* __restrict__ offsets_ptr,     // (B,) [Int32] (nullptr if !RoPE1D or offset == 0)
    Element*       __restrict__ gO_ptr,          // (Total_Lq, H_q, 64) [FP16]
    float*         __restrict__ gLSE_ptr,        // (H_q, Total_Lq) [FP32] (nullable)
    int64_t q_stride_l,                          // scalar: int64
    int64_t q_stride_h,                          // scalar: int64
    int64_t k_stride_l,                          // scalar: int64
    int64_t k_stride_h,                          // scalar: int64
    int64_t v_stride_l,                          // scalar: int64
    int64_t v_stride_h,                          // scalar: int64
    int64_t o_stride_l,                          // scalar: int64
    int64_t o_stride_h,                          // scalar: int64
    int64_t total_lq,                            // scalar: int64
    int H_q,                                     // scalar: int
    int H_kv,                                    // scalar: int
    float scale                                  // scalar: float (1 / sqrt(64) = 0.125)
) {
    // 1. Varlen sequence bounds & causal-balanced coordinates
    constexpr bool HAS_ROPE = (ROPE_MODE != RopeMode::None);

    const int block_q_idx = IS_CAUSAL
        ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
        : static_cast<int>(blockIdx.x);
    const int head_q_idx  = static_cast<int>(blockIdx.y);
    const int seq_idx     = static_cast<int>(blockIdx.z);

    const int rep         = H_q / H_kv;
    const int head_kv_idx = head_q_idx / rep;

    const int q_start    = cu_seqlens_q[seq_idx];
    const int q_end      = cu_seqlens_q[seq_idx + 1];
    const int lq_i       = q_end - q_start;

    const int k_start    = cu_seqlens_k[seq_idx];
    const int k_end      = cu_seqlens_k[seq_idx + 1];
    const int lk_i       = k_end - k_start;

    const int seq_offset = (ROPE_MODE == RopeMode::RoPE1D && offsets_ptr != nullptr) ? offsets_ptr[seq_idx] : 0;

    const int q_start_row = block_q_idx * TILE_M;
    if (q_start_row >= lq_i) return;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp_id      = tid / 32;
    const int lane_id      = tid % 32;
    const int quad_id      = lane_id / 4;
    const int lane_in_quad = lane_id % 4;

    const int row_a        = warp_id * 16 + quad_id;
    const int row_b        = warp_id * 16 + quad_id + 8;
    const int global_row_a = q_start_row + row_a;
    const int global_row_b = q_start_row + row_b;

    const int  row_in_step    = tid >> 3;
    const int  col_vec_idx    = tid & 7;
    const bool is_second_half = (col_vec_idx >= 4);

    // Offset base pointers to (seq_start, head) in (L, H, D) strided layout
    const Element* q_base_ptr   = gQ_ptr + static_cast<int64_t>(q_start) * q_stride_l + static_cast<int64_t>(head_q_idx)  * q_stride_h;
    const Element* k_base_ptr   = gK_ptr + static_cast<int64_t>(k_start) * k_stride_l + static_cast<int64_t>(head_kv_idx) * k_stride_h;
    const Element* v_base_ptr   = gV_ptr + static_cast<int64_t>(k_start) * v_stride_l + static_cast<int64_t>(head_kv_idx) * v_stride_h;
    Element*       o_base_ptr   = gO_ptr + static_cast<int64_t>(q_start) * o_stride_l + static_cast<int64_t>(head_q_idx)  * o_stride_h;
    float*         lse_head_ptr = (gLSE_ptr != nullptr)
        ? (gLSE_ptr + static_cast<int64_t>(head_q_idx) * total_lq + q_start)
        : nullptr;

    int q_rope_offset = 0;
    int k_rope_offset = 0;
    if constexpr (ROPE_MODE == RopeMode::RoPE1D) {
        q_rope_offset = seq_offset;
        k_rope_offset = seq_offset;
    } else if constexpr (ROPE_MODE == RopeMode::RoPE2D) {
        q_rope_offset = q_start;
        k_rope_offset = k_start;
    }

    // 2. Tensor & SMEM partitioning (16 KB dynamic SMEM split into two 8 KB buffers)
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Element* sBuf0_ptr = reinterpret_cast<Element*>(smem_raw);
    Element* sBuf1_ptr = reinterpret_cast<Element*>(smem_raw + TILE_M * TILE_K * sizeof(Element));

    Tensor sBuf0      = make_tensor(make_smem_ptr(sBuf0_ptr), SmemLayoutKMajor{});
    Tensor sBuf1      = make_tensor(make_smem_ptr(sBuf1_ptr), SmemLayoutKMajor{});
    Tensor sBuf1_V_mn = make_tensor(make_smem_ptr(sBuf1_ptr), SmemLayoutMNMajor{});

    // Strided THD GMEM tensors for current sequence and head
    Tensor mQ = make_tensor(make_gmem_ptr(q_base_ptr), make_shape(lq_i, Int<TILE_K>{}), make_stride(q_stride_l, Int<1>{}));
    Tensor mK = make_tensor(make_gmem_ptr(k_base_ptr), make_shape(lk_i, Int<TILE_K>{}), make_stride(k_stride_l, Int<1>{}));
    Tensor mV = make_tensor(make_gmem_ptr(v_base_ptr), make_shape(lk_i, Int<TILE_K>{}), make_stride(v_stride_l, Int<1>{}));
    Tensor mO = make_tensor(make_gmem_ptr(o_base_ptr), make_shape(lq_i, Int<TILE_K>{}), make_stride(o_stride_l, Int<1>{}));

    // Slice Q and O tiles for current block
    Tensor gQ = local_tile(mQ, make_tile(Int<TILE_M>{}, Int<TILE_K>{}), make_coord(block_q_idx, 0));
    Tensor gO = local_tile(mO, make_tile(Int<TILE_M>{}, Int<TILE_K>{}), make_coord(block_q_idx, 0));

    // 128-bit GMEM <-> SMEM TiledCopy partitions
    TiledCopyG2R tiled_copy_g2r;
    auto thr_copy_g2r = tiled_copy_g2r.get_slice(tid);

    auto tQgQ    = thr_copy_g2r.partition_S(gQ);
    auto tQsBuf0 = thr_copy_g2r.partition_D(sBuf0);
    auto tVsBuf1 = thr_copy_g2r.partition_D(sBuf1);
    auto tOsBuf1 = thr_copy_g2r.partition_S(sBuf1);
    auto tOgO    = thr_copy_g2r.partition_D(gO);

    // 16-byte aligned staging fragment for g2r -> RoPE -> r2s
    constexpr int FRAG_ELEMS = (TILE_M * TILE_K) / NUM_THREADS;
    alignas(16) Element buf_stage[FRAG_ELEMS];
    Tensor rStage = make_tensor(make_rmem_ptr(buf_stage), make_layout(shape(tQgQ)));

    // Compact row predicates for Q and last K/V block
    const int  valid_q_rows = lq_i - q_start_row;
    const bool q_in_bounds  = (valid_q_rows >= TILE_M);
    Tensor tQpQ = make_tensor<bool>(make_shape(size<1>(tQgQ), size<2>(tQgQ)));
    #pragma unroll
    for (int m = 0; m < size<1>(tQgQ); ++m) {
        tQpQ(m, 0) = (m * 16 + row_in_step < valid_q_rows);
    }

    int num_k_blocks      = (lk_i + TILE_N - 1) / TILE_N;
    int num_full_k_blocks = lk_i / TILE_N;
    if constexpr (IS_CAUSAL) {
        num_k_blocks      = min(num_k_blocks, block_q_idx + 1);
        num_full_k_blocks = min(num_full_k_blocks, block_q_idx);
    }

    const int  last_k_block_idx    = (lk_i > 0) ? ((lk_i - 1) / TILE_N) : 0;
    const int  valid_last_k_rows   = lk_i - last_k_block_idx * TILE_N;
    const bool last_k_in_bounds    = (valid_last_k_rows >= TILE_N);
    Tensor tKpK = make_tensor<bool>(make_shape(size<1>(tQgQ), size<2>(tQgQ)));
    #pragma unroll
    for (int m = 0; m < size<1>(tQgQ); ++m) {
        tKpK(m, 0) = (m * 16 + row_in_step < valid_last_k_rows);
    }

    // LSE output tensor and lane-leader predication
    Tensor tLgLSE = make_tensor(
        make_gmem_ptr((lse_head_ptr != nullptr) ? (lse_head_ptr + q_start_row + warp_id * 16 + quad_id) : nullptr),
        make_shape(Int<1>{}, Int<2>{}),
        make_stride(Int<1>{}, Int<8>{})
    );
    Tensor tLrLSE = make_tensor<float>(make_shape(Int<1>{}, Int<2>{}), make_stride(Int<1>{}, Int<1>{}));
    Tensor tLpLSE = make_tensor<bool>(make_shape(Int<1>{}, Int<2>{}), make_stride(Int<1>{}, Int<1>{}));
    tLpLSE(0, 0) = (gLSE_ptr != nullptr) && (lane_in_quad == 0) && (global_row_a < lq_i);
    tLpLSE(0, 1) = (gLSE_ptr != nullptr) && (lane_in_quad == 0) && (global_row_b < lq_i);

    // TiledMMA, S2R copy atoms, and 2-stage K-step B operand fragment
    static_assert(TILE_N == TILE_K, "Forward 2-stage B buffer assumes TILE_N == TILE_K");
    constexpr int K_STEPS_QK = TILE_K / 8;
    constexpr int K_STEPS_PV = TILE_N / 8;

    TiledMMAType tiled_mma;
    auto thr_mma = tiled_mma.get_slice(tid);

    auto s2r_copy_a    = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
    auto s2r_copy_b_km = make_tiled_copy_B(S2RCopyAtomB_KMajor{}, tiled_mma);
    auto s2r_copy_b_mn = make_tiled_copy_B(S2RCopyAtomB_MNMajor{}, tiled_mma);

    auto thr_s2r_a     = s2r_copy_a.get_slice(tid);
    auto thr_s2r_b_km  = s2r_copy_b_km.get_slice(tid);
    auto thr_s2r_b_mn  = s2r_copy_b_mn.get_slice(tid);

    auto tAsBuf0_s2r   = thr_s2r_a.partition_S(sBuf0);
    auto tBsBuf0_s2r   = thr_s2r_b_km.partition_S(sBuf0);
    auto tBsBuf1_s2r   = thr_s2r_b_mn.partition_S(sBuf1_V_mn);
    auto tCsBuf1_C     = thr_mma.partition_C(sBuf1);

    // tCrQ holds Q; tCrA holds P; 2-stage tCrB (K=16) is shared between Q@K^T and P@V
    using SmemLayoutB2 = Layout<Shape<Int<TILE_N>, Int<16>>, Stride<Int<16>, Int<1>>>;
    Tensor tCrQ = thr_mma.partition_fragment_A(sBuf0);
    Tensor tCrA = thr_mma.partition_fragment_A(sBuf0);
    Tensor tCrB = thr_mma.partition_fragment_B(
        make_tensor(make_smem_ptr(sBuf0_ptr), SmemLayoutB2{})
    );

    auto tCrQ_s2r_view = thr_s2r_a.retile_D(tCrQ);
    auto tCrB_km_view  = thr_s2r_b_km.retile_D(tCrB);
    auto tCrB_mn_view  = thr_s2r_b_mn.retile_D(tCrB);

    // -------------------------------------------------------------------------------------
    // 3. Accumulators, Base-2 Online Softmax state & copy helpers
    // -------------------------------------------------------------------------------------
    Tensor tCrO = thr_mma.partition_fragment_C(sBuf1);
    cute::clear(tCrO);

    constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr float LN2     = 0.6931471805599453f;
    const float scale_log2e = scale * LOG2E;

    float m_old_a = NEG_INF;
    float m_old_b = NEG_INF;
    float l_old_a = 0.0f;
    float l_old_b = 0.0f;

    auto g2r_load = [&](auto const& tSrc, auto& rDst, auto const& pred, bool in_bounds) {
        if (in_bounds) {
            cute::copy(tiled_copy_g2r, tSrc, rDst);
        } else {
            cute::clear(rDst);
            cute::copy_if(tiled_copy_g2r, pred, tSrc, rDst);
        }
    };

    auto r2s_store = [](auto const& rSrc, auto& tSmemD) {
        #pragma unroll
        for (int m = 0; m < size<1>(rSrc); ++m) {
            #pragma unroll
            for (int n = 0; n < size<2>(rSrc); ++n) {
                *reinterpret_cast<uint4*>(&tSmemD(0, m, n)) = *reinterpret_cast<const uint4*>(&rSrc(0, m, n));
            }
        }
    };

    // -------------------------------------------------------------------------------------
    // 4. Prologue: load Q (+ RoPE) into tCrQ and prefetch K_0 into sBuf0
    // -------------------------------------------------------------------------------------
    g2r_load(tQgQ, rStage, tQpQ, q_in_bounds);
    if constexpr (HAS_ROPE) {
        apply_rope_fwd_16x8<TILE_K>(
            rStage, gCosQ_ptr, gSinQ_ptr,
            q_start_row, q_rope_offset, valid_q_rows,
            row_in_step, col_vec_idx, is_second_half
        );
    }
    r2s_store(rStage, tQsBuf0);
    __syncthreads();

    cute::copy(s2r_copy_a, tAsBuf0_s2r, tCrQ_s2r_view);
    __syncthreads();

    if (num_k_blocks > 0) {
        const bool k0_in_bounds = (TILE_N <= lk_i);
        Tensor gK_0 = local_tile(mK, make_tile(Int<TILE_N>{}, Int<TILE_K>{}), make_coord(0, 0));
        g2r_load(thr_copy_g2r.partition_S(gK_0), rStage, tKpK, k0_in_bounds);
        if constexpr (HAS_ROPE) {
            apply_rope_fwd_16x8<TILE_K>(
                rStage, gCosK_ptr, gSinK_ptr,
                0, k_rope_offset, lk_i,
                row_in_step, col_vec_idx, is_second_half
            );
        }
        r2s_store(rStage, tQsBuf0);
        __syncthreads();
    }

    // -------------------------------------------------------------------------------------
    // 5. Main loop over K/V blocks (unmasked interior tiles + optional masked tail/diagonal)
    // -------------------------------------------------------------------------------------
    auto run_k_tile = [&](int k_tile, auto is_masked_tag) {
        constexpr bool IS_MASKED = decltype(is_masked_tag)::value;
        const int k_start_col = k_tile * TILE_N;

        // Prefetch V_curr into rStage while computing GEMM 1 (S = Q @ K^T)
        Tensor gV_curr = local_tile(mV, make_tile(Int<TILE_N>{}, Int<TILE_K>{}), make_coord(k_tile, 0));
        if constexpr (!IS_MASKED) {
            cute::copy(tiled_copy_g2r, thr_copy_g2r.partition_S(gV_curr), rStage);
        } else {
            const bool curr_k_in_bounds = (k_start_col + TILE_N <= lk_i);
            g2r_load(thr_copy_g2r.partition_S(gV_curr), rStage, tKpK, curr_k_in_bounds);
        }

        // Scope tCrS lifetime cleanly inside GEMM 1 + Online Softmax
        {
            Tensor tCrS = thr_mma.partition_fragment_C(sBuf1);
            cute::clear(tCrS);
            gemm_b_pipelined<K_STEPS_QK>(
                tiled_mma, s2r_copy_b_km, tBsBuf0_s2r, tCrB_km_view, tCrQ, tCrB, tCrS
            );

            r2s_store(rStage, tVsBuf1);
            __syncthreads();

            float m_new_a = m_old_a;
            float m_new_b = m_old_b;
            float alpha_a = 0.0f;
            float alpha_b = 0.0f;
            float row_sum_a = 0.0f;
            float row_sum_b = 0.0f;

            if constexpr (!IS_MASKED) {
                float tile_max_a = tCrS(0, 0, 0);
                float tile_max_b = tCrS(2, 0, 0);
                #pragma unroll
                for (int n = 0; n < size<2>(tCrS); ++n) {
                    tile_max_a = fmaxf(tile_max_a, fmaxf(tCrS(0, 0, n), tCrS(1, 0, n)));
                    tile_max_b = fmaxf(tile_max_b, fmaxf(tCrS(2, 0, n), tCrS(3, 0, n)));
                }
                tile_max_a = quad_reduce_max_f32(tile_max_a);
                tile_max_b = quad_reduce_max_f32(tile_max_b);

                m_new_a = fmaxf(m_old_a, tile_max_a * scale_log2e);
                m_new_b = fmaxf(m_old_b, tile_max_b * scale_log2e);
                alpha_a = (m_old_a == NEG_INF) ? 0.0f : exp2f(m_old_a - m_new_a);
                alpha_b = (m_old_b == NEG_INF) ? 0.0f : exp2f(m_old_b - m_new_b);

                #pragma unroll
                for (int n = 0; n < size<2>(tCrS); ++n) {
                    tCrO(0, 0, n) *= alpha_a;
                    tCrO(1, 0, n) *= alpha_a;
                    tCrO(2, 0, n) *= alpha_b;
                    tCrO(3, 0, n) *= alpha_b;

                    const float p_a0 = exp2f(fmaf(tCrS(0, 0, n), scale_log2e, -m_new_a));
                    const float p_a1 = exp2f(fmaf(tCrS(1, 0, n), scale_log2e, -m_new_a));
                    const float p_b0 = exp2f(fmaf(tCrS(2, 0, n), scale_log2e, -m_new_b));
                    const float p_b1 = exp2f(fmaf(tCrS(3, 0, n), scale_log2e, -m_new_b));

                    row_sum_a += p_a0 + p_a1;
                    row_sum_b += p_b0 + p_b1;

                    tCrA(0, 0, n) = float_to_out<Element>(p_a0);
                    tCrA(1, 0, n) = float_to_out<Element>(p_a1);
                    tCrA(2, 0, n) = float_to_out<Element>(p_b0);
                    tCrA(3, 0, n) = float_to_out<Element>(p_b1);
                }
            } else {
                float tile_max_a = NEG_INF;
                float tile_max_b = NEG_INF;
                #pragma unroll
                for (int n = 0; n < size<2>(tCrS); ++n) {
                    const int col_0 = k_start_col + n * 8 + lane_in_quad * 2;
                    const int col_1 = col_0 + 1;

                    const float s_a0 = (col_0 >= lk_i || (IS_CAUSAL && col_0 > global_row_a)) ? NEG_INF : tCrS(0, 0, n);
                    const float s_a1 = (col_1 >= lk_i || (IS_CAUSAL && col_1 > global_row_a)) ? NEG_INF : tCrS(1, 0, n);
                    const float s_b0 = (col_0 >= lk_i || (IS_CAUSAL && col_0 > global_row_b)) ? NEG_INF : tCrS(2, 0, n);
                    const float s_b1 = (col_1 >= lk_i || (IS_CAUSAL && col_1 > global_row_b)) ? NEG_INF : tCrS(3, 0, n);

                    tCrS(0, 0, n) = s_a0;
                    tCrS(1, 0, n) = s_a1;
                    tCrS(2, 0, n) = s_b0;
                    tCrS(3, 0, n) = s_b1;

                    tile_max_a = fmaxf(tile_max_a, fmaxf(s_a0, s_a1));
                    tile_max_b = fmaxf(tile_max_b, fmaxf(s_b0, s_b1));
                }
                tile_max_a = quad_reduce_max_f32(tile_max_a);
                tile_max_b = quad_reduce_max_f32(tile_max_b);

                const float m_tile_a = (tile_max_a == NEG_INF) ? NEG_INF : (tile_max_a * scale_log2e);
                const float m_tile_b = (tile_max_b == NEG_INF) ? NEG_INF : (tile_max_b * scale_log2e);
                m_new_a = fmaxf(m_old_a, m_tile_a);
                m_new_b = fmaxf(m_old_b, m_tile_b);
                alpha_a = (m_old_a == NEG_INF || m_new_a == NEG_INF) ? 0.0f : exp2f(m_old_a - m_new_a);
                alpha_b = (m_old_b == NEG_INF || m_new_b == NEG_INF) ? 0.0f : exp2f(m_old_b - m_new_b);

                #pragma unroll
                for (int n = 0; n < size<2>(tCrS); ++n) {
                    tCrO(0, 0, n) *= alpha_a;
                    tCrO(1, 0, n) *= alpha_a;
                    tCrO(2, 0, n) *= alpha_b;
                    tCrO(3, 0, n) *= alpha_b;

                    const float s_a0 = tCrS(0, 0, n);
                    const float s_a1 = tCrS(1, 0, n);
                    const float s_b0 = tCrS(2, 0, n);
                    const float s_b1 = tCrS(3, 0, n);

                    const float p_a0 = (s_a0 == NEG_INF || m_new_a == NEG_INF) ? 0.0f : exp2f(fmaf(s_a0, scale_log2e, -m_new_a));
                    const float p_a1 = (s_a1 == NEG_INF || m_new_a == NEG_INF) ? 0.0f : exp2f(fmaf(s_a1, scale_log2e, -m_new_a));
                    const float p_b0 = (s_b0 == NEG_INF || m_new_b == NEG_INF) ? 0.0f : exp2f(fmaf(s_b0, scale_log2e, -m_new_b));
                    const float p_b1 = (s_b1 == NEG_INF || m_new_b == NEG_INF) ? 0.0f : exp2f(fmaf(s_b1, scale_log2e, -m_new_b));

                    row_sum_a += p_a0 + p_a1;
                    row_sum_b += p_b0 + p_b1;

                    tCrA(0, 0, n) = float_to_out<Element>(p_a0);
                    tCrA(1, 0, n) = float_to_out<Element>(p_a1);
                    tCrA(2, 0, n) = float_to_out<Element>(p_b0);
                    tCrA(3, 0, n) = float_to_out<Element>(p_b1);
                }
            }

            row_sum_a = quad_reduce_sum_f32(row_sum_a);
            row_sum_b = quad_reduce_sum_f32(row_sum_b);

            m_old_a = m_new_a;
            m_old_b = m_new_b;
            l_old_a = fmaf(l_old_a, alpha_a, row_sum_a);
            l_old_b = fmaf(l_old_b, alpha_b, row_sum_b);
        }

        // Compute O += P @ V while prefetching K_next (interior tiles only; masked tile is always last)
        if constexpr (!IS_MASKED) {
            const bool has_next = (k_tile + 1 < num_k_blocks);
            const int next_k_start = (k_tile + 1) * TILE_N;
            if (has_next) {
                const bool next_k_in_bounds = (next_k_start + TILE_N <= lk_i);
                Tensor gK_next = local_tile(mK, make_tile(Int<TILE_N>{}, Int<TILE_K>{}), make_coord(k_tile + 1, 0));
                g2r_load(thr_copy_g2r.partition_S(gK_next), rStage, tKpK, next_k_in_bounds);
            }

            gemm_b_pipelined<K_STEPS_PV>(
                tiled_mma, s2r_copy_b_mn, tBsBuf1_s2r, tCrB_mn_view, tCrA, tCrB, tCrO
            );

            if (has_next) {
                if constexpr (HAS_ROPE) {
                    apply_rope_fwd_16x8<TILE_K>(
                        rStage, gCosK_ptr, gSinK_ptr,
                        next_k_start, k_rope_offset, lk_i - next_k_start,
                        row_in_step, col_vec_idx, is_second_half
                    );
                }
                r2s_store(rStage, tQsBuf0);
            }
        } else {
            gemm_b_pipelined<K_STEPS_PV>(
                tiled_mma, s2r_copy_b_mn, tBsBuf1_s2r, tCrB_mn_view, tCrA, tCrB, tCrO
            );
        }
        __syncthreads();
    };

    for (int k_tile = 0; k_tile < num_full_k_blocks; ++k_tile) {
        run_k_tile(k_tile, std::false_type{});
    }
    if (num_full_k_blocks < num_k_blocks) {
        run_k_tile(num_full_k_blocks, std::true_type{});
    }

    // -------------------------------------------------------------------------------------
    // 6. Epilogue: normalize O, convert base-2 m_old to ln LSE, stage O via sBuf1 -> gO
    // -------------------------------------------------------------------------------------
    const float inv_l_a = (l_old_a > 0.0f && m_old_a != NEG_INF) ? __fdividef(1.0f, l_old_a) : 0.0f;
    const float inv_l_b = (l_old_b > 0.0f && m_old_b != NEG_INF) ? __fdividef(1.0f, l_old_b) : 0.0f;

    #pragma unroll
    for (int n = 0; n < size<2>(tCrO); ++n) {
        tCrO(0, 0, n) *= inv_l_a;
        tCrO(1, 0, n) *= inv_l_a;
        tCrO(2, 0, n) *= inv_l_b;
        tCrO(3, 0, n) *= inv_l_b;
    }

    if (gLSE_ptr != nullptr) {
        tLrLSE(0, 0) = (l_old_a > 0.0f && m_old_a != NEG_INF) ? fmaf(m_old_a, LN2, __logf(l_old_a)) : NEG_INF;
        tLrLSE(0, 1) = (l_old_b > 0.0f && m_old_b != NEG_INF) ? fmaf(m_old_b, LN2, __logf(l_old_b)) : NEG_INF;
        cute::copy_if(CopyAtomLSE{}, tLpLSE, tLrLSE, tLgLSE);
    }

    Tensor rO_fp16 = make_tensor<Element>(shape(tCrO));
    #pragma unroll
    for (int i = 0; i < size(tCrO); ++i) {
        rO_fp16(i) = float_to_out<Element>(tCrO(i));
    }
    cute::copy(rO_fp16, tCsBuf1_C);
    __syncthreads();

    if (q_in_bounds) {
        cute::copy(tiled_copy_g2r, tOsBuf1, tOgO);
    } else {
        cute::copy_if(tiled_copy_g2r, tQpQ, tOsBuf1, tOgO);
    }
}

// Internal host launcher parameterized by RopeMode

void launch_fused_mha_varlen_fwd_impl(
    const at::Tensor& q,                                     // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& cu_seqlens_q,                          // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                          // (B + 1,) [Int32]
    int64_t max_seqlen_q,                                    // scalar [int64]
    at::Tensor& o,                                           // (Total_Lq, H_q, 64) [FP16]
    const std::optional<at::Tensor>& lse_opt,                // (H_q, Total_Lq) [FP32] (optional)
    RopeMode rope_mode,                                      // positional encoding dispatch mode
    const std::optional<at::Tensor>& cos_q,                  // (L_max, 64) or (Total_Lq, 64) [FP16]
    const std::optional<at::Tensor>& sin_q,                  // (L_max, 64) or (Total_Lq, 64) [FP16]
    const std::optional<at::Tensor>& cos_k,                  // (Total_Lk, 64) [FP16] for RoPE2D
    const std::optional<at::Tensor>& sin_k,                  // (Total_Lk, 64) [FP16] for RoPE2D
    bool is_causal,                                          // scalar [bool]
    const std::optional<at::Tensor>& offsets                 // (B,) [Int32] (optional, RoPE1D only)
) {
    // 1. Input validation & alignment guards
    at::cuda::CUDAGuard device_guard(q.device());

    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && o.is_cuda(), "q, k, v, o must be CUDA tensors");
    TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_k.is_cuda(), "cu_seqlens_q and cu_seqlens_k must be CUDA tensors");
    TORCH_CHECK(
        k.device() == q.device() && v.device() == q.device() && o.device() == q.device() &&
        cu_seqlens_q.device() == q.device() && cu_seqlens_k.device() == q.device(),
        "All input tensors must reside on the same CUDA device"
    );

    TORCH_CHECK(cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(), "cu_seqlens_q and cu_seqlens_k must be contiguous");
    TORCH_CHECK(
        q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
        v.scalar_type() == at::kHalf && o.scalar_type() == at::kHalf,
        "q, k, v, o must be float16"
    );
    TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt && cu_seqlens_k.scalar_type() == at::kInt, "cu_seqlens_q and cu_seqlens_k must be int32");

    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && o.dim() == 3, "q, k, v, o must be 3D tensors (Total_L, H, 64)");
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1, "cu_seqlens_q and cu_seqlens_k must be 1D tensors");
    TORCH_CHECK(cu_seqlens_q.size(0) == cu_seqlens_k.size(0) && cu_seqlens_q.size(0) >= 1, "cu_seqlens_q and cu_seqlens_k must have identical length >= 1");

    const int64_t Total_Lq = q.size(0);
    const int64_t H_q      = q.size(1);
    const int64_t head_dim = q.size(2);
    const int64_t Total_Lk = k.size(0);
    const int64_t H_kv     = k.size(1);
    const int64_t B        = cu_seqlens_q.size(0) - 1;

    TORCH_CHECK(head_dim == 64 && k.size(2) == 64 && v.size(2) == 64 && o.size(2) == 64, "head_dim must be fixed to 64");
    TORCH_CHECK(o.size(0) == Total_Lq && o.size(1) == H_q, "o shape must match (Total_Lq, H_q, 64)");
    TORCH_CHECK(v.size(0) == Total_Lk && v.size(1) == H_kv, "v shape must match k shape (Total_Lk, H_kv, 64)");
    TORCH_CHECK(H_q > 0 && H_kv > 0 && (H_q % H_kv == 0), "H_q must be positive and divisible by H_kv for GQA");

    // Verify 128-bit vector strides and 16-byte pointer alignment on strided THD tensors
    TORCH_CHECK(
        q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 && o.stride(2) == 1,
        "q, k, v, o last dimension must have stride 1"
    );
    TORCH_CHECK(
        (q.stride(0) % 8 == 0) && (q.stride(1) % 8 == 0) &&
        (k.stride(0) % 8 == 0) && (k.stride(1) % 8 == 0) &&
        (v.stride(0) % 8 == 0) && (v.stride(1) % 8 == 0) &&
        (o.stride(0) % 8 == 0) && (o.stride(1) % 8 == 0),
        "q, k, v, o token and head strides must be multiples of 8 for 128-bit vector access"
    );
    TORCH_CHECK(
        (q.numel() == 0 || is_aligned_16(q.data_ptr<at::Half>())) &&
        (k.numel() == 0 || is_aligned_16(k.data_ptr<at::Half>())) &&
        (v.numel() == 0 || is_aligned_16(v.data_ptr<at::Half>())) &&
        (o.numel() == 0 || is_aligned_16(o.data_ptr<at::Half>())),
        "q, k, v, o data pointers must be 16-byte aligned for 128-bit vector access"
    );

    const bool has_lse = lse_opt.has_value();
    if (has_lse) {
        TORCH_CHECK(lse_opt->is_cuda() && lse_opt->device() == q.device(), "lse must reside on the same CUDA device as q");
        TORCH_CHECK(lse_opt->is_contiguous(), "lse must be contiguous");
        TORCH_CHECK(lse_opt->scalar_type() == at::kFloat, "lse must be float32");
        TORCH_CHECK(lse_opt->dim() == 2 && lse_opt->size(0) == H_q && lse_opt->size(1) == Total_Lq, "lse must have shape (H_q, Total_Lq)");
    }

    using Element = cutlass::half_t;
    const Element* cos_q_ptr = nullptr;
    const Element* sin_q_ptr = nullptr;
    const Element* cos_k_ptr = nullptr;
    const Element* sin_k_ptr = nullptr;

    auto validate_rope_table = [&](const at::Tensor& t, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == q.device(), name, " must be a CUDA tensor on the same device as q");
        TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(t.scalar_type() == at::kHalf, name, " must be float16");
        TORCH_CHECK(t.dim() == 2 && t.size(1) == 64, name, " must be a 2D tensor of shape (L, 64)");
        TORCH_CHECK(t.numel() == 0 || is_aligned_16(t.data_ptr<at::Half>()), name, " data pointer must be 16-byte aligned");
    };

    if (rope_mode == RopeMode::RoPE1D) {
        TORCH_CHECK(cos_q.has_value() && sin_q.has_value(), "cos and sin must both be provided for RoPE1D");
        TORCH_CHECK(!cos_k.has_value() && !sin_k.has_value(), "cos_k and sin_k must not be passed separately for RoPE1D");
        validate_rope_table(*cos_q, "cos");
        validate_rope_table(*sin_q, "sin");
        TORCH_CHECK(cos_q->size(0) == sin_q->size(0), "cos and sin must have matching L_max");
        if (Total_Lq > 0 || Total_Lk > 0) {
            TORCH_CHECK(cos_q->size(0) > 0, "cos and sin must have positive L_max for non-empty sequences");
        }
        cos_q_ptr = reinterpret_cast<const Element*>(cos_q->data_ptr<at::Half>());
        sin_q_ptr = reinterpret_cast<const Element*>(sin_q->data_ptr<at::Half>());
        cos_k_ptr = cos_q_ptr;
        sin_k_ptr = sin_q_ptr;
    } else if (rope_mode == RopeMode::RoPE2D) {
        TORCH_CHECK(
            cos_q.has_value() && sin_q.has_value() && cos_k.has_value() && sin_k.has_value(),
            "cos_q, sin_q, cos_k, and sin_k must all be provided for RoPE2D"
        );
        TORCH_CHECK(!offsets.has_value(), "offsets is not supported in RoPE2D mode");
        validate_rope_table(*cos_q, "cos_q");
        validate_rope_table(*sin_q, "sin_q");
        validate_rope_table(*cos_k, "cos_k");
        validate_rope_table(*sin_k, "sin_k");
        TORCH_CHECK(
            cos_q->size(0) == Total_Lq && sin_q->size(0) == Total_Lq,
            "cos_q and sin_q must have shape (Total_Lq, 64) for RoPE2D"
        );
        TORCH_CHECK(
            cos_k->size(0) == Total_Lk && sin_k->size(0) == Total_Lk,
            "cos_k and sin_k must have shape (Total_Lk, 64) for RoPE2D"
        );
        cos_q_ptr = reinterpret_cast<const Element*>(cos_q->data_ptr<at::Half>());
        sin_q_ptr = reinterpret_cast<const Element*>(sin_q->data_ptr<at::Half>());
        cos_k_ptr = reinterpret_cast<const Element*>(cos_k->data_ptr<at::Half>());
        sin_k_ptr = reinterpret_cast<const Element*>(sin_k->data_ptr<at::Half>());
    } else {
        TORCH_CHECK(
            !cos_q.has_value() && !sin_q.has_value() && !cos_k.has_value() && !sin_k.has_value(),
            "RoPE tables must be omitted when RopeMode::None is active"
        );
    }

    const bool has_offsets = offsets.has_value();
    if (has_offsets) {
        TORCH_CHECK(offsets->is_cuda() && offsets->device() == q.device(), "offsets must reside on the same CUDA device as q");
        TORCH_CHECK(offsets->is_contiguous(), "offsets must be contiguous");
        TORCH_CHECK(offsets->scalar_type() == at::kInt, "offsets must be int32");
        TORCH_CHECK(offsets->dim() == 1 && offsets->size(0) == B, "offsets must be a 1D tensor of shape (B,)");
    }

    // Empty / zero-grid early return
    if (Total_Lq == 0 || max_seqlen_q <= 0 || B <= 0) {
        if (Total_Lq > 0) {
            o.zero_();
        }
        if (has_lse && lse_opt->numel() > 0) {
            lse_opt->fill_(-std::numeric_limits<float>::infinity());
        }
        return;
    }

    // 2. Kernel launch setup (16 KB SMEM <= 48 KB SM75 default opt-in threshold)
    constexpr int TILE_M      = 64;
    constexpr int TILE_N      = 64;
    constexpr int TILE_K      = 64;
    constexpr int NUM_THREADS = 128;
    constexpr int smem_size   = 2 * TILE_M * TILE_K * static_cast<int>(sizeof(Element)); // 16 KB
    static_assert(smem_size <= 65536, "SM75 dynamic SMEM exceeds 64 KB cap");
    const float scale         = 1.0f / std::sqrt(static_cast<float>(TILE_K));

    const int64_t num_q_blocks = (max_seqlen_q + TILE_M - 1) / TILE_M;
    dim3 grid(
        static_cast<unsigned int>(num_q_blocks),
        static_cast<unsigned int>(H_q),
        static_cast<unsigned int>(B)
    );
    dim3 block(NUM_THREADS, 1, 1);

    using SmemLayoutKMajor = decltype(composition(
        Swizzle<3, 3, 3>{},
        make_layout(make_shape(Int<TILE_M>{}, Int<TILE_K>{}), make_stride(Int<TILE_K>{}, Int<1>{}))
    ));
    using SmemLayoutMNMajor = decltype(composition(
        Swizzle<3, 3, 3>{},
        make_layout(make_shape(Int<TILE_K>{}, Int<TILE_N>{}), make_stride(Int<1>{}, Int<TILE_K>{}))
    ));

    using CopyAtomG2R = Copy_Atom<UniversalCopy<uint4>, Element>;
    using TiledCopyG2R = decltype(make_tiled_copy(
        CopyAtomG2R{},
        make_layout(make_shape(Int<16>{}, Int<TILE_K / 8>{}), LayoutRight{}),
        make_layout(make_shape(Int<1>{}, Int<8>{}), LayoutRight{})
    ));
    using CopyAtomLSE = Copy_Atom<UniversalCopy<float>, float>;

    using S2RCopyAtomA         = Copy_Atom<SM75_U32x2_LDSM_N, Element>;
    using S2RCopyAtomB_KMajor  = Copy_Atom<SM75_U32x1_LDSM_N, Element>;
    using S2RCopyAtomB_MNMajor = Copy_Atom<SM75_U16x2_LDSM_T, Element>;

    using MMAAtom      = MMA_Atom<SM75_16x8x8_F32F16F16F32_TN>;
    using TiledMMAType = TiledMMA<MMAAtom, Layout<Shape<_4, _1, _1>, Stride<_1, _4, _4>>>;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const Element* q_ptr       = reinterpret_cast<const Element*>(q.data_ptr<at::Half>());
    const Element* k_ptr       = reinterpret_cast<const Element*>(k.data_ptr<at::Half>());
    const Element* v_ptr       = reinterpret_cast<const Element*>(v.data_ptr<at::Half>());
    const int32_t* cu_q_ptr    = cu_seqlens_q.data_ptr<int32_t>();
    const int32_t* cu_k_ptr    = cu_seqlens_k.data_ptr<int32_t>();
    const int32_t* offsets_ptr = (rope_mode == RopeMode::RoPE1D && has_offsets) ? offsets->data_ptr<int32_t>() : nullptr;
    Element*       o_ptr       = reinterpret_cast<Element*>(o.data_ptr<at::Half>());
    float*         lse_ptr     = has_lse ? lse_opt->data_ptr<float>() : nullptr;

    const int64_t q_stride_l = q.stride(0);
    const int64_t q_stride_h = q.stride(1);
    const int64_t k_stride_l = k.stride(0);
    const int64_t k_stride_h = k.stride(1);
    const int64_t v_stride_l = v.stride(0);
    const int64_t v_stride_h = v.stride(1);
    const int64_t o_stride_l = o.stride(0);
    const int64_t o_stride_h = o.stride(1);

    {
        auto launch_fwd = [&](auto rope_mode_tag, auto is_causal_tag) {
            constexpr RopeMode kRopeMode = decltype(rope_mode_tag)::value;
            constexpr bool     kIsCausal = decltype(is_causal_tag)::value;

            kernel_fused_mha_varlen_fwd<
                Element,
                TILE_M,
                TILE_N,
                TILE_K,
                NUM_THREADS,
                kRopeMode,
                kIsCausal,
                SmemLayoutKMajor,
                SmemLayoutMNMajor,
                TiledCopyG2R,
                CopyAtomLSE,
                TiledMMAType,
                S2RCopyAtomA,
                S2RCopyAtomB_KMajor,
                S2RCopyAtomB_MNMajor
            ><<<grid, block, smem_size, stream>>>(
                q_ptr,
                k_ptr,
                v_ptr,
                cu_q_ptr,
                cu_k_ptr,
                cos_q_ptr,
                sin_q_ptr,
                cos_k_ptr,
                sin_k_ptr,
                offsets_ptr,
                o_ptr,
                lse_ptr,
                q_stride_l,
                q_stride_h,
                k_stride_l,
                k_stride_h,
                v_stride_l,
                v_stride_h,
                o_stride_l,
                o_stride_h,
                Total_Lq,
                static_cast<int>(H_q),
                static_cast<int>(H_kv),
                scale
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };

        auto dispatch_causal = [&](auto rope_mode_tag) {
            if (is_causal) {
                launch_fwd(rope_mode_tag, std::true_type{});
            } else {
                launch_fwd(rope_mode_tag, std::false_type{});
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
}

} // namespace mha_fwd_detail

// Host launchers writing directly into preallocated o (and optional lse)

void launch_fused_mha_varlen_fwd_into(
    const at::Tensor& q,                                     // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& cu_seqlens_q,                          // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                          // (B + 1,) [Int32]
    int64_t max_seqlen_q,                                    // scalar [int64]
    at::Tensor& o,                                           // (Total_Lq, H_q, 64) [FP16]
    const std::optional<at::Tensor>& lse_opt,                // (H_q, Total_Lq) [FP32] (optional)
    const std::optional<at::Tensor>& cos,                    // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& sin,                    // (L_max, 64) [FP16] (optional)
    bool is_causal,                                          // scalar [bool]
    const std::optional<at::Tensor>& offsets                 // (B,) [Int32] (optional)
) {
    TORCH_CHECK(cos.has_value() == sin.has_value(), "cos and sin must either both be provided or both be None");
    const RopeMode rope_mode = cos.has_value() ? RopeMode::RoPE1D : RopeMode::None;
    mha_fwd_detail::launch_fused_mha_varlen_fwd_impl(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        o, lse_opt, rope_mode, cos, sin, std::nullopt, std::nullopt,
        is_causal, offsets
    );
}

void launch_fused_mha_varlen_rope2d_fwd_into(
    const at::Tensor& q,                                     // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& cu_seqlens_q,                          // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                          // (B + 1,) [Int32]
    int64_t max_seqlen_q,                                    // scalar [int64]
    at::Tensor& o,                                           // (Total_Lq, H_q, 64) [FP16]
    const std::optional<at::Tensor>& lse_opt,                // (H_q, Total_Lq) [FP32] (optional)
    const at::Tensor& cos_q,                                 // (Total_Lq, 64) [FP16]
    const at::Tensor& sin_q,                                 // (Total_Lq, 64) [FP16]
    const at::Tensor& cos_k,                                 // (Total_Lk, 64) [FP16]
    const at::Tensor& sin_k,                                 // (Total_Lk, 64) [FP16]
    bool is_causal                                           // scalar [bool]
) {
    mha_fwd_detail::launch_fused_mha_varlen_fwd_impl(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        o, lse_opt, RopeMode::RoPE2D, cos_q, sin_q, cos_k, sin_k,
        is_causal, std::nullopt
    );
}

// Public host wrapper for fused_mha_varlen_fwd.
// Returns (o: (Total_Lq, H_q, 64) [FP16], lse: (H_q, Total_Lq) [FP32]).

std::tuple<at::Tensor, at::Tensor> fused_mha_varlen_fwd(
    const at::Tensor& q,                                     // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& cu_seqlens_q,                          // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                          // (B + 1,) [Int32]
    int64_t max_seqlen_q,                                    // scalar [int64]
    const std::optional<at::Tensor>& cos,                    // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& sin,                    // (L_max, 64) [FP16] (optional)
    bool is_causal,                                          // scalar [bool]
    const std::optional<at::Tensor>& offsets                 // (B,) [Int32] (optional)
) {
    TORCH_CHECK(q.dim() == 3, "q must be a 3D tensor (Total_Lq, H_q, 64)");
    const int64_t Total_Lq = q.size(0);
    const int64_t H_q      = q.size(1);

    at::Tensor o   = torch::empty({Total_Lq, H_q, 64}, q.options());
    at::Tensor lse = torch::empty({H_q, Total_Lq}, q.options().dtype(at::kFloat));

    launch_fused_mha_varlen_fwd_into(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        o, lse, cos, sin, is_causal, offsets
    );

    return std::make_tuple(o, lse);
}

// Public host wrapper for fused_mha_varlen_rope2d_fwd.
// Returns (o: (Total_Lq, H_q, 64) [FP16], lse: (H_q, Total_Lq) [FP32]).

std::tuple<at::Tensor, at::Tensor> fused_mha_varlen_rope2d_fwd(
    const at::Tensor& q,                                     // (Total_Lq, H_q, 64) [FP16]
    const at::Tensor& k,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& v,                                     // (Total_Lk, H_kv, 64) [FP16]
    const at::Tensor& cu_seqlens_q,                          // (B + 1,) [Int32]
    const at::Tensor& cu_seqlens_k,                          // (B + 1,) [Int32]
    int64_t max_seqlen_q,                                    // scalar [int64]
    const at::Tensor& cos_q,                                 // (Total_Lq, 64) [FP16]
    const at::Tensor& sin_q,                                 // (Total_Lq, 64) [FP16]
    const at::Tensor& cos_k,                                 // (Total_Lk, 64) [FP16]
    const at::Tensor& sin_k,                                 // (Total_Lk, 64) [FP16]
    bool is_causal                                           // scalar [bool]
) {
    TORCH_CHECK(q.dim() == 3, "q must be a 3D tensor (Total_Lq, H_q, 64)");
    const int64_t Total_Lq = q.size(0);
    const int64_t H_q      = q.size(1);

    at::Tensor o   = torch::empty({Total_Lq, H_q, 64}, q.options());
    at::Tensor lse = torch::empty({H_q, Total_Lq}, q.options().dtype(at::kFloat));

    launch_fused_mha_varlen_rope2d_fwd_into(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        o, lse, cos_q, sin_q, cos_k, sin_k, is_causal
    );

    return std::make_tuple(o, lse);
}
