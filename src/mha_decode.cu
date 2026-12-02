// Varlen Flash Decoding + Fused RoPE CUDA/CuTe kernels (L_q = 1) for SM75 (Turing)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "mha_common.cuh"
#include "mha_ops.cuh"

using namespace cute;

// Finite negative sentinel compatible with --use_fast_math (avoids -inf - (-inf) = NaN)
static constexpr float DECODE_NEG_INF = -1e30f;
static constexpr float DECODE_VALID_THRESH = -1e29f;

// =================================================================================================
// 1. Device Kernels
// =================================================================================================


template <
    int HEAD_DIM = 64,
    int NUM_THREADS = 128,
    int TILE_K_TOKENS = 16,
    bool HAS_ROPE = true,
    bool USE_SPLITK = true
>
__global__ void __launch_bounds__(NUM_THREADS)
kernel_fused_mha_varlen_decode_splitk(
    const cutlass::half_t* __restrict__ Q_ptr,        // (B, H_q, 64) [FP16] - decode query
    const cutlass::half_t* __restrict__ K_ptr,        // (num_pages, 16, H_kv, 64) [FP16] - Paged Key cache
    const cutlass::half_t* __restrict__ V_ptr,        // (num_pages, 16, H_kv, 64) [FP16] - Paged Value cache
    const int32_t* __restrict__ block_table_ptr,      // (B, max_pages_per_seq) [Int32] - page table
    const int32_t* __restrict__ cache_seqlens_ptr,    // (B,) [Int32] - sequence lengths in cache
    const cutlass::half_t* __restrict__ cos_ptr,      // (L_max, 64) [FP16] - RoPE cos table (or nullptr)
    const cutlass::half_t* __restrict__ sin_ptr,      // (L_max, 64) [FP16] - RoPE sin table (or nullptr)
    const int32_t* __restrict__ offsets_ptr,          // (B,) [Int32] - per-sequence RoPE offset (or nullptr)
    float* __restrict__ O_part_ptr,                   // (H_q, B, num_splits, 64) [FP32] - partial split outputs (nullptr if !USE_SPLITK)
    float* __restrict__ LSE_part_ptr,                 // (H_q, B, num_splits) [FP32] - partial split LSE (nullptr if !USE_SPLITK)
    cutlass::half_t* __restrict__ O_direct_ptr,       // (B, H_q, 64) [FP16] - direct output (when !USE_SPLITK)
    int64_t q_stride_b,                               // scalar [int64] - query batch stride
    int64_t q_stride_h,                               // scalar [int64] - query head stride
    int64_t o_stride_b,                               // scalar [int64] - direct output batch stride
    int64_t o_stride_h,                               // scalar [int64] - direct output head stride
    int H_q,                                          // scalar [int] - number of Q heads
    int H_kv,                                         // scalar [int] - number of K/V heads
    int B,                                            // scalar [int] - Batch size
    int max_pages_per_seq,                            // scalar [int] - block_table column stride
    int num_splits,                                   // scalar [int] - number of Split-K chunks
    float sm_scale                                    // scalar [float] - 1 / sqrt(64) softmax scale
) {
    // 1. Initialization & tensor setup
    const int tid = static_cast<int>(threadIdx.x);
    const int split_idx = USE_SPLITK ? static_cast<int>(blockIdx.x) : 0;
    const int head_q_idx = static_cast<int>(blockIdx.y);
    const int seq_idx = static_cast<int>(blockIdx.z);
    const int head_kv_idx = head_q_idx / (H_q / H_kv);

    const int lk_i = cache_seqlens_ptr[seq_idx];
    const int num_pages_i = (lk_i + TILE_K_TOKENS - 1) / TILE_K_TOKENS;
    const int pages_per_split = USE_SPLITK ? ((num_pages_i + num_splits - 1) / num_splits) : num_pages_i;
    const int split_start_page = USE_SPLITK ? (split_idx * pages_per_split) : 0;
    const int split_start = split_start_page * TILE_K_TOKENS;
    const int split_end = USE_SPLITK ? min(split_start + pages_per_split * TILE_K_TOKENS, lk_i) : lk_i;
    const int split_len = split_end - split_start;

    // Dynamic shared memory (4,224 B) for Epilogue 16->1 reduction
    extern __shared__ uint8_t smem_raw[];
    float* sO_ptr = reinterpret_cast<float*>(smem_raw);                    // 16 x 64 floats (4,096 B)
    float* sM_ptr = sO_ptr + TILE_K_TOKENS * HEAD_DIM;                     // 16 floats (64 B)
    float* sL_ptr = sM_ptr + TILE_K_TOKENS;                                // 16 floats (64 B)

    using Element = cutlass::half_t;
    using SmemLayoutReduceO = decltype(composition(
        Swizzle<3, 2, 4>{},
        Layout<Shape<Int<TILE_K_TOKENS>, Int<HEAD_DIM>>, Stride<Int<HEAD_DIM>, _1>>{}));

    // 16x8 LayoutRight CopyAtom: 8 threads per row (8 halfs = 1 uint4/thread)
    using TiledCopyKV = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, Element>{},
        make_layout(Shape<_16, _8>{}, LayoutRight{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    // 16x8 FP32 CopyAtom writing o_acc from registers to sO
    using TiledCopyF32_16x8 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, float>{},
        make_layout(Shape<_16, _8>{}, LayoutRight{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    // 8x16 LayoutLeft CopyAtom reading sO for 16->1 reduction and storing gO_part
    using TiledCopyReduceRead = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, float>{},
        make_layout(Shape<_8, _16>{}, LayoutLeft{}),
        make_layout(Shape<_1, _4>{}, LayoutRight{})));

    // 1D CopyAtom for LSE_part with leader predication
    using TiledCopyStoreLSE = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<float>, float>{},
        make_layout(Shape<Int<NUM_THREADS>, _1>{}, LayoutRight{}),
        make_layout(Shape<_1, _1>{}, LayoutRight{})));

    // 16x8 LayoutLeft CopyAtom for direct 128-bit FP16 output when !USE_SPLITK
    using TiledCopyStoreO_FP16 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, Element>{},
        make_layout(Shape<_16, _8>{}, LayoutLeft{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    TiledCopyKV tiled_copy_kv;
    auto thr_copy_kv = tiled_copy_kv.get_thread_slice(tid);

    TiledCopyF32_16x8 tiled_copy_f32_16x8;
    auto thr_copy_f32_16x8 = tiled_copy_f32_16x8.get_thread_slice(tid);

    TiledCopyReduceRead tiled_copy_reduce;
    auto thr_copy_reduce = tiled_copy_reduce.get_thread_slice(tid);

    TiledCopyStoreLSE tiled_copy_lse;
    auto thr_copy_lse = tiled_copy_lse.get_thread_slice(tid);

    TiledCopyStoreO_FP16 tiled_copy_store_fp16;
    auto thr_copy_store_fp16 = tiled_copy_store_fp16.get_thread_slice(tid);

    const int row_in_tile = tid >> 3;      // 0..15
    const int col_vec = tid & 7;           // 0..7 (8 FP16 elements per thread/row)
    const bool is_second_half = (col_vec >= 4);
    const int row8 = tid & 7;              // 0..7 (8x16 Epilogue reduction index)

    Tensor sO = make_tensor(make_smem_ptr(sO_ptr), SmemLayoutReduceO{});
    Tensor tOsO_W = thr_copy_f32_16x8.partition_D(sO);
    Tensor tOsO_R = thr_copy_reduce.partition_S(sO);

    // GMEM output buffers for Split-K vs Direct FP16
    const int64_t head_seq_idx = static_cast<int64_t>(head_q_idx) * B + seq_idx;
    const int64_t lse_part_offset = head_seq_idx * num_splits + split_idx;
    const int64_t o_part_offset = lse_part_offset * HEAD_DIM;

    Tensor gO_part_bcast = make_tensor(
        make_gmem_ptr(USE_SPLITK ? (O_part_ptr + o_part_offset) : nullptr),
        make_shape(_8{}, Int<HEAD_DIM>{}),
        make_stride(_0{}, _1{}));
    Tensor tOgO_part = thr_copy_reduce.partition_D(gO_part_bcast);
    Tensor rO_out = make_fragment_like(tOgO_part);

    Tensor tPredStoreO = make_tensor<bool>(make_shape(size<1>(tOgO_part), size<2>(tOgO_part)));
    tPredStoreO(0, 0) = (row8 == 0);

    Tensor gLSE_bcast = make_tensor(
        make_gmem_ptr(USE_SPLITK ? (LSE_part_ptr + lse_part_offset) : nullptr),
        make_shape(Int<NUM_THREADS>{}, _1{}),
        make_stride(_0{}, _1{}));
    Tensor tLgLSE = thr_copy_lse.partition_D(gLSE_bcast);
    Tensor rLSE = make_fragment_like(tLgLSE);

    Tensor tPredLeader = make_tensor<bool>(make_shape(size<1>(tLgLSE), size<2>(tLgLSE)));
    tPredLeader(0, 0) = (tid == 0);

    const int64_t o_direct_off =
        static_cast<int64_t>(seq_idx) * o_stride_b + static_cast<int64_t>(head_q_idx) * o_stride_h;
    Tensor gO_direct_bcast = make_tensor(
        make_gmem_ptr(USE_SPLITK ? nullptr : (O_direct_ptr + o_direct_off)),
        make_shape(_16{}, Int<HEAD_DIM>{}),
        make_stride(_0{}, _1{}));
    Tensor tOgO_direct = thr_copy_store_fp16.partition_D(gO_direct_bcast);
    Tensor rO_fp16 = make_fragment_like(tOgO_direct);
    Tensor tPredStoreFP16 = make_tensor<bool>(make_shape(size<1>(tOgO_direct), size<2>(tOgO_direct)));
    tPredStoreFP16(0, 0) = ((tid & 15) == 0);
    CUTE_STATIC_ASSERT_V(size(rO_fp16) == Int<8>{});

    // Uniform early exit if this split is empty or lk_i == 0
    if (split_len <= 0) {
        if constexpr (USE_SPLITK) {
            clear(rO_out);
            rLSE(0) = DECODE_NEG_INF;
            cute::copy_if(tiled_copy_reduce, tPredStoreO, rO_out, tOgO_part);
            cute::copy_if(tiled_copy_lse, tPredLeader, rLSE, tLgLSE);
        } else {
            clear(rO_fp16);
            cute::copy_if(tiled_copy_store_fp16, tPredStoreFP16, rO_fp16, tOgO_direct);
        }
        return;
    }

    const int offset = (HAS_ROPE && offsets_ptr != nullptr) ? offsets_ptr[seq_idx] : 0;

    // Predeclare fragments for 2-stage register prefetch
    const int64_t q_off =
        static_cast<int64_t>(seq_idx) * q_stride_b + static_cast<int64_t>(head_q_idx) * q_stride_h;
    Tensor gQ_bcast = make_tensor(
        make_gmem_ptr(Q_ptr + q_off),
        make_shape(Int<TILE_K_TOKENS>{}, Int<HEAD_DIM>{}),
        make_stride(_0{}, _1{}));
    Tensor tQgQ = thr_copy_kv.partition_S(gQ_bcast);
    Tensor rQ = make_fragment_like(tQgQ);

    Tensor rK_s0 = make_fragment_like(tQgQ);
    Tensor rV_s0 = make_fragment_like(tQgQ);
    Tensor rCos_s0 = make_fragment_like(tQgQ);
    Tensor rSin_s0 = make_fragment_like(tQgQ);

    Tensor rK_s1 = make_fragment_like(tQgQ);
    Tensor rV_s1 = make_fragment_like(tQgQ);
    Tensor rCos_s1 = make_fragment_like(tQgQ);
    Tensor rSin_s1 = make_fragment_like(tQgQ);

    Tensor rO_acc = make_fragment_like(tOsO_W);
    Tensor rO_pair = make_fragment_like(tOsO_R);
    CUTE_STATIC_ASSERT_V(size(rK_s0) == Int<8>{});
    CUTE_STATIC_ASSERT_V(size(rO_acc) == Int<8>{});

    // Broadcast-load q vector (16 rows share address for L1/LSU coalescing)
    cute::copy(tiled_copy_kv, tQgQ, rQ);
    if constexpr (HAS_ROPE) {
        const int64_t q_rope_offset = static_cast<int64_t>(offset + lk_i - 1) * HEAD_DIM;
        Tensor gCos_q_bcast = make_tensor(
            make_gmem_ptr(cos_ptr + q_rope_offset),
            make_shape(Int<TILE_K_TOKENS>{}, Int<HEAD_DIM>{}),
            make_stride(_0{}, _1{}));
        Tensor gSin_q_bcast = make_tensor(
            make_gmem_ptr(sin_ptr + q_rope_offset),
            make_shape(Int<TILE_K_TOKENS>{}, Int<HEAD_DIM>{}),
            make_stride(_0{}, _1{}));
        cute::copy(tiled_copy_kv, thr_copy_kv.partition_S(gCos_q_bcast), rCos_s0);
        cute::copy(tiled_copy_kv, thr_copy_kv.partition_S(gSin_q_bcast), rSin_s0);

        apply_rope_fwd_8elem_shfl(
            &rQ(0, 0, 0),
            reinterpret_cast<const __half2*>(&rCos_s0(0, 0, 0)),
            reinterpret_cast<const __half2*>(&rSin_s0(0, 0, 0)),
            is_second_half);
    }

    float rQ_f32[8];
    CUTE_UNROLL
    for (int v = 0; v < 8; ++v) {
        rQ_f32[v] = half_to_float(rQ(v)) * sm_scale;
    }

    // Loop bounds for 16-token KV tiles and tail predication
    const int num_tiles = (split_len + TILE_K_TOKENS - 1) / TILE_K_TOKENS;
    const int last_valid_rows = split_end - (split_start + (num_tiles - 1) * TILE_K_TOKENS);
    Tensor tPredLast = make_tensor<bool>(make_shape(size<1>(tQgQ), size<2>(tQgQ)));
    tPredLast(0, 0) = (row_in_tile < last_valid_rows);

    const int32_t* block_table_seq =
        block_table_ptr + static_cast<int64_t>(seq_idx) * max_pages_per_seq;
    const int64_t kv_row_stride = static_cast<int64_t>(H_kv) * HEAD_DIM;

    // 2. Main loop (2-stage register prefetch)
    clear(rO_acc);
    float m_local = DECODE_NEG_INF;
    float l_local = 0.0f;

    auto load_tile = [&](int tile_idx, auto& rK_buf, auto& rV_buf, auto& rCos_buf, auto& rSin_buf) {
        const int physical_page = block_table_seq[split_start_page + tile_idx];
        const int64_t kv_page_off =
            (static_cast<int64_t>(physical_page) * TILE_K_TOKENS * H_kv + head_kv_idx) * HEAD_DIM;

        Tensor gK_tile = make_tensor(
            make_gmem_ptr(K_ptr + kv_page_off),
            make_shape(Int<TILE_K_TOKENS>{}, Int<HEAD_DIM>{}),
            make_stride(kv_row_stride, _1{}));
        Tensor gV_tile = make_tensor(
            make_gmem_ptr(V_ptr + kv_page_off),
            make_shape(Int<TILE_K_TOKENS>{}, Int<HEAD_DIM>{}),
            make_stride(kv_row_stride, _1{}));

        Tensor tKgK = thr_copy_kv.partition_S(gK_tile);
        Tensor tVgV = thr_copy_kv.partition_S(gV_tile);

        const bool is_last_tile = (tile_idx == num_tiles - 1);
        if (!is_last_tile) {
            cute::copy(tiled_copy_kv, tKgK, rK_buf);
            cute::copy(tiled_copy_kv, tVgV, rV_buf);
        } else {
            clear(rK_buf);
            clear(rV_buf);
            cute::copy_if(tiled_copy_kv, tPredLast, tKgK, rK_buf);
            cute::copy_if(tiled_copy_kv, tPredLast, tVgV, rV_buf);
        }

        if constexpr (HAS_ROPE) {
            const int token_base = split_start + tile_idx * TILE_K_TOKENS;
            const int64_t rope_tile_off = static_cast<int64_t>(offset + token_base) * HEAD_DIM;
            Tensor gCos_tile = make_tensor(
                make_gmem_ptr(cos_ptr + rope_tile_off),
                make_shape(Int<TILE_K_TOKENS>{}, Int<HEAD_DIM>{}),
                make_stride(Int<HEAD_DIM>{}, _1{}));
            Tensor gSin_tile = make_tensor(
                make_gmem_ptr(sin_ptr + rope_tile_off),
                make_shape(Int<TILE_K_TOKENS>{}, Int<HEAD_DIM>{}),
                make_stride(Int<HEAD_DIM>{}, _1{}));

            Tensor tCos = thr_copy_kv.partition_S(gCos_tile);
            Tensor tSin = thr_copy_kv.partition_S(gSin_tile);

            if (!is_last_tile) {
                cute::copy(tiled_copy_kv, tCos, rCos_buf);
                cute::copy(tiled_copy_kv, tSin, rSin_buf);
            } else {
                clear(rCos_buf);
                clear(rSin_buf);
                cute::copy_if(tiled_copy_kv, tPredLast, tCos, rCos_buf);
                cute::copy_if(tiled_copy_kv, tPredLast, tSin, rSin_buf);
            }
        }
    };

    auto consume_tile = [&](auto& rK_buf, auto& rV_buf, auto& rCos_buf, auto& rSin_buf, bool is_last_tile) {
        if constexpr (HAS_ROPE) {
            // All 8 lanes execute __shfl_xor_sync(..., 4) unconditionally inside helper
            apply_rope_fwd_8elem_shfl(
                &rK_buf(0, 0, 0),
                reinterpret_cast<const __half2*>(&rCos_buf(0, 0, 0)),
                reinterpret_cast<const __half2*>(&rSin_buf(0, 0, 0)),
                is_second_half);
        }

        float partial_dot = 0.0f;
        CUTE_UNROLL
        for (int v = 0; v < 8; ++v) {
            partial_dot = fmaf(rQ_f32[v], half_to_float(rK_buf(v)), partial_dot);
        }
        const float s_t = octet_reduce_sum_f32(partial_dot);

        if (!is_last_tile || tPredLast(0, 0)) {
            const float m_new = fmaxf(m_local, s_t);
            const float alpha = (l_local == 0.0f) ? 0.0f : expf(m_local - m_new);
            const float p_t = expf(s_t - m_new);
            l_local = fmaf(l_local, alpha, p_t);
            CUTE_UNROLL
            for (int v = 0; v < 8; ++v) {
                rO_acc(v) = fmaf(rO_acc(v), alpha, p_t * half_to_float(rV_buf(v)));
            }
            m_local = m_new;
        }
    };

    // Issue first 2 GMEM prefetch stages
    load_tile(0, rK_s0, rV_s0, rCos_s0, rSin_s0);
    if (num_tiles > 1) {
        load_tile(1, rK_s1, rV_s1, rCos_s1, rSin_s1);
    }

    for (int tile_idx = 0; tile_idx + 1 < num_tiles; tile_idx += 2) {
        consume_tile(rK_s0, rV_s0, rCos_s0, rSin_s0, false);
        if (tile_idx + 2 < num_tiles) {
            load_tile(tile_idx + 2, rK_s0, rV_s0, rCos_s0, rSin_s0);
        }

        consume_tile(rK_s1, rV_s1, rCos_s1, rSin_s1, (tile_idx + 1 == num_tiles - 1));
        if (tile_idx + 3 < num_tiles) {
            load_tile(tile_idx + 3, rK_s1, rV_s1, rCos_s1, rSin_s1);
        }
    }

    if (num_tiles & 1) {
        consume_tile(rK_s0, rV_s0, rCos_s0, rSin_s0, true);
    }

    // 3. Epilogue: row reduction & GMEM store
    cute::copy(tiled_copy_f32_16x8, rO_acc, tOsO_W);
    if (col_vec == 0) {
        sM_ptr[row_in_tile] = m_local;
        sL_ptr[row_in_tile] = l_local;
    }
    __syncthreads();

    // Read rows row8 and row8 + 8 in bank-conflict-free 8x16 LayoutLeft
    cute::copy(tiled_copy_reduce, tOsO_R, rO_pair);

    const float m0 = sM_ptr[row8];
    const float l0 = sL_ptr[row8];
    const float m1 = sM_ptr[row8 + 8];
    const float l1 = sL_ptr[row8 + 8];

    const float m_global = octet_reduce_max_f32(fmaxf(m0, m1));
    const float w0 = (l0 > 0.0f) ? expf(m0 - m_global) : 0.0f;
    const float w1 = (l1 > 0.0f) ? expf(m1 - m_global) : 0.0f;

    const float l_global = octet_reduce_sum_f32(fmaf(l0, w0, l1 * w1));
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    if constexpr (USE_SPLITK) {
        CUTE_UNROLL
        for (int v = 0; v < 4; ++v) {
            rO_out(v, 0, 0) = octet_reduce_sum_f32(
                fmaf(rO_pair(v, 0, 0), w0, rO_pair(v, 1, 0) * w1)) * inv_l;
        }
        rLSE(0) = (l_global > 0.0f) ? (m_global + logf(l_global)) : DECODE_NEG_INF;

        cute::copy_if(tiled_copy_reduce, tPredStoreO, rO_out, tOgO_part);
        cute::copy_if(tiled_copy_lse, tPredLeader, rLSE, tLgLSE);
    } else {
        float o_final[4];
        CUTE_UNROLL
        for (int v = 0; v < 4; ++v) {
            o_final[v] = octet_reduce_sum_f32(
                fmaf(rO_pair(v, 0, 0), w0, rO_pair(v, 1, 0) * w1)) * inv_l;
        }

        // Pair even/odd col16 lanes via __shfl_xor_sync(..., 8) and convert to FP16 in registers
        CUTE_UNROLL
        for (int v = 0; v < 4; ++v) {
            const float partner_v = __shfl_xor_sync(0xffffffff, o_final[v], 8);
            rO_fp16(v) = float_to_out<Element>(o_final[v]);
            rO_fp16(v + 4) = float_to_out<Element>(partner_v);
        }
        cute::copy_if(tiled_copy_store_fp16, tPredStoreFP16, rO_fp16, tOgO_direct);
    }
}


template <
    int HEAD_DIM = 64,
    int NUM_THREADS = 128,
    int SPLIT_TILE = 8
>
__global__ void __launch_bounds__(NUM_THREADS)
kernel_fused_mha_varlen_decode_reduce(
    const float* __restrict__ O_part_ptr,   // (H_q, B, num_splits, 64) [FP32]
    const float* __restrict__ LSE_part_ptr, // (H_q, B, num_splits) [FP32]
    cutlass::half_t* __restrict__ O_ptr,    // (B, H_q, 64) [FP16]
    int64_t o_stride_b,                     // scalar [int64] - output batch stride
    int64_t o_stride_h,                     // scalar [int64] - output head stride
    int B,                                  // scalar [int] - Batch size
    int num_splits                          // scalar [int] - number of Split-K chunks
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int head_q_idx = static_cast<int>(blockIdx.x);
    const int seq_idx = static_cast<int>(blockIdx.y);

    const int row8 = tid & 7; // 0..7: 8 lanes sharing col16 group (tid >> 3) within one warp

    using Element = cutlass::half_t;
    using TiledCopyOpartF32 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, float>{},
        make_layout(Shape<Int<SPLIT_TILE>, _16>{}, LayoutLeft{}),
        make_layout(Shape<_1, _4>{}, LayoutRight{})));
    using TiledCopyStoreO_FP16 = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, Element>{},
        make_layout(Shape<_16, _8>{}, LayoutLeft{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    TiledCopyOpartF32 tiled_copy_opart;
    auto thr_copy_opart = tiled_copy_opart.get_thread_slice(tid);

    TiledCopyStoreO_FP16 tiled_copy_store_fp16;
    auto thr_copy_store_fp16 = tiled_copy_store_fp16.get_thread_slice(tid);

    // Output tensor & prefetch fragments
    const int64_t head_seq_idx = static_cast<int64_t>(head_q_idx) * B + seq_idx;
    const int64_t o_out_off =
        static_cast<int64_t>(seq_idx) * o_stride_b + static_cast<int64_t>(head_q_idx) * o_stride_h;
    const float* lse_part_base = LSE_part_ptr + head_seq_idx * num_splits;
    const float* o_part_base = O_part_ptr + head_seq_idx * num_splits * HEAD_DIM;

    Tensor gO_bcast = make_tensor(
        make_gmem_ptr(O_ptr + o_out_off),
        make_shape(_16{}, Int<HEAD_DIM>{}),
        make_stride(_0{}, _1{}));
    Tensor tOgO = thr_copy_store_fp16.partition_D(gO_bcast);
    Tensor rO_fp16 = make_fragment_like(tOgO);
    Tensor tPredStoreFP16 = make_tensor<bool>(make_shape(size<1>(tOgO), size<2>(tOgO)));
    tPredStoreFP16(0, 0) = ((tid & 15) == 0);

    Tensor gO_part_dummy = make_tensor(
        make_gmem_ptr(o_part_base),
        make_shape(Int<SPLIT_TILE>{}, Int<HEAD_DIM>{}),
        make_stride(Int<HEAD_DIM>{}, _1{}));
    Tensor tOgO_part_dummy = thr_copy_opart.partition_S(gO_part_dummy);
    Tensor rO_s0 = make_fragment_like(tOgO_part_dummy);
    Tensor rO_s1 = make_fragment_like(tOgO_part_dummy);
    CUTE_STATIC_ASSERT_V(size(rO_s0) == Int<4>{});
    CUTE_STATIC_ASSERT_V(size(rO_fp16) == Int<8>{});

    const int num_split_tiles = (num_splits + SPLIT_TILE - 1) / SPLIT_TILE;
    const int last_valid_splits = num_splits - (num_split_tiles - 1) * SPLIT_TILE;
    Tensor tPredLastSplit = make_tensor<bool>(
        make_shape(size<1>(tOgO_part_dummy), size<2>(tOgO_part_dummy)));
    tPredLastSplit(0, 0) = (row8 < last_valid_splits);

    // 1. Find global lse_max across splits for (head_q_idx, seq_idx)
    float lse_max_local = DECODE_NEG_INF;
    for (int s = row8; s < num_splits; s += SPLIT_TILE) {
        lse_max_local = fmaxf(lse_max_local, lse_part_base[s]);
    }
    const float lse_max = octet_reduce_max_f32(lse_max_local);

    // 2. Normalized accumulation via 2-stage register prefetch
    float Z_local = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto load_split_tile = [&](int tile_idx, auto& rO_buf) {
        const int split_base = tile_idx * SPLIT_TILE;
        Tensor gO_part_tile = make_tensor(
            make_gmem_ptr(o_part_base + static_cast<int64_t>(split_base) * HEAD_DIM),
            make_shape(Int<SPLIT_TILE>{}, Int<HEAD_DIM>{}),
            make_stride(Int<HEAD_DIM>{}, _1{}));
        Tensor tOgO_part = thr_copy_opart.partition_S(gO_part_tile);

        if (tile_idx < num_split_tiles - 1) {
            cute::copy(tiled_copy_opart, tOgO_part, rO_buf);
        } else {
            clear(rO_buf);
            cute::copy_if(tiled_copy_opart, tPredLastSplit, tOgO_part, rO_buf);
        }
    };

    auto consume_split_tile = [&](int tile_idx, const auto& rO_buf) {
        const int split_pos = tile_idx * SPLIT_TILE + row8;
        const bool valid_split = (split_pos < num_splits);
        const float lse_s = valid_split ? lse_part_base[split_pos] : DECODE_NEG_INF;
        const float w_s = (valid_split && lse_max > DECODE_VALID_THRESH && lse_s > DECODE_VALID_THRESH)
            ? expf(lse_s - lse_max)
            : 0.0f;

        Z_local += w_s;
        CUTE_UNROLL
        for (int v = 0; v < 4; ++v) {
            o_acc[v] = fmaf(rO_buf(v), w_s, o_acc[v]);
        }
    };

    load_split_tile(0, rO_s0);
    if (num_split_tiles > 1) {
        load_split_tile(1, rO_s1);
    }

    for (int tile_idx = 0; tile_idx + 1 < num_split_tiles; tile_idx += 2) {
        consume_split_tile(tile_idx, rO_s0);
        if (tile_idx + 2 < num_split_tiles) {
            load_split_tile(tile_idx + 2, rO_s0);
        }

        consume_split_tile(tile_idx + 1, rO_s1);
        if (tile_idx + 3 < num_split_tiles) {
            load_split_tile(tile_idx + 3, rO_s1);
        }
    }

    if (num_split_tiles & 1) {
        consume_split_tile(num_split_tiles - 1, rO_s0);
    }

    // 3. Normalize by Z, pack 4+4 = 8 elements via warp shuffle, and store uint4 to GMEM
    const float Z_global = octet_reduce_sum_f32(Z_local);
    const float inv_Z = (Z_global > 0.0f) ? (1.0f / Z_global) : 0.0f;

    float o_norm[4];
    CUTE_UNROLL
    for (int v = 0; v < 4; ++v) {
        o_norm[v] = octet_reduce_sum_f32(o_acc[v]) * inv_Z;
    }

    // Pair even col16 [0..3] with odd col16+1 [4..7] via tid ^ 8 and convert to FP16
    CUTE_UNROLL
    for (int v = 0; v < 4; ++v) {
        const float partner_v = __shfl_xor_sync(0xffffffff, o_norm[v], 8);
        rO_fp16(v) = float_to_out<Element>(o_norm[v]);
        rO_fp16(v + 4) = float_to_out<Element>(partner_v);
    }

    cute::copy_if(tiled_copy_store_fp16, tPredStoreFP16, rO_fp16, tOgO);
}

// =================================================================================================
// 2. Host Function
// =================================================================================================


void launch_fused_mha_varlen_decode_into(
    const at::Tensor& q,                              // (B, H_q, 64) [FP16]
    const at::Tensor& k_cache,                        // (num_pages, 16, H_kv, 64) [FP16]
    const at::Tensor& v_cache,                        // (num_pages, 16, H_kv, 64) [FP16]
    const at::Tensor& block_table,                    // (B, max_pages_per_seq) [Int32]
    const at::Tensor& cache_seqlens,                  // (B,) [Int32]
    int64_t max_seqlen_k,                             // scalar [int64] - max K sequence length
    at::Tensor& o,                                    // (B, H_q, 64) [FP16]
    const std::optional<at::Tensor>& cos,             // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& sin,             // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& offsets,         // (B,) [Int32] (optional)
    std::optional<bool> use_splitk                    // scalar [optional<bool>] - force Split-K or Auto
) {
    // 1. Torch Checks
    TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() && o.is_cuda(),
                "q, k_cache, v_cache, o must be CUDA tensors");
    TORCH_CHECK(block_table.is_cuda() && cache_seqlens.is_cuda(),
                "block_table and cache_seqlens must be CUDA tensors");

    TORCH_CHECK(k_cache.device() == q.device() && v_cache.device() == q.device() &&
                block_table.device() == q.device() && cache_seqlens.device() == q.device() &&
                o.device() == q.device(),
                "All input and output tensors must reside on the same CUDA device");

    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() &&
                block_table.is_contiguous() && cache_seqlens.is_contiguous(),
                "k_cache, v_cache, block_table, and cache_seqlens must be contiguous");

    TORCH_CHECK(q.scalar_type() == at::kHalf && k_cache.scalar_type() == at::kHalf &&
                v_cache.scalar_type() == at::kHalf && o.scalar_type() == at::kHalf,
                "q, k_cache, v_cache, o must be float16");
    TORCH_CHECK(block_table.scalar_type() == at::kInt && cache_seqlens.scalar_type() == at::kInt,
                "block_table and cache_seqlens must be int32");

    TORCH_CHECK(q.dim() == 3 && o.dim() == 3, "q and o must be 3D tensors (B, H_q, 64)");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
                "k_cache and v_cache must have identical 4D shape (num_pages, 16, H_kv, 64)");
    TORCH_CHECK(q.size(2) == 64 && o.size(2) == 64 && k_cache.size(3) == 64,
                "Head dimension must be 64");
    TORCH_CHECK(k_cache.size(1) == 16, "Paged KV cache page size must be 16");
    TORCH_CHECK(o.sizes() == q.sizes(), "o shape must match q shape (B, H_q, 64)");
    TORCH_CHECK(
        q.stride(2) == 1 && o.stride(2) == 1 &&
        (q.stride(0) % 8 == 0) && (q.stride(1) % 8 == 0) &&
        (o.stride(0) % 8 == 0) && (o.stride(1) % 8 == 0),
        "q and o must have stride(-1) == 1 and batch/head strides divisible by 8"
    );

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t H_kv = k_cache.size(2);
    const int64_t num_pages = k_cache.size(0);

    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == B,
                "block_table must have shape (B, max_pages_per_seq)");
    TORCH_CHECK(cache_seqlens.dim() == 1 && cache_seqlens.size(0) == B,
                "cache_seqlens must have shape (B,)");
    TORCH_CHECK(max_seqlen_k >= 0, "max_seqlen_k must be non-negative");
    TORCH_CHECK(H_q > 0 && H_kv > 0 && (H_q % H_kv == 0),
                "H_q must be a positive multiple of H_kv");

    if (B > 0 && max_seqlen_k > 0) {
        const int64_t required_pages = (max_seqlen_k + 15) / 16;
        TORCH_CHECK(block_table.size(1) >= required_pages,
                    "block_table has fewer columns than required by max_seqlen_k");
    }

    if (offsets.has_value()) {
        TORCH_CHECK(offsets->is_cuda() && offsets->device() == q.device() &&
                    offsets->is_contiguous() && offsets->scalar_type() == at::kInt &&
                    offsets->dim() == 1 && offsets->size(0) == B,
                    "offsets must be a contiguous CUDA int32 tensor of shape (B,)");
    }

    TORCH_CHECK(cos.has_value() == sin.has_value(),
                "cos and sin must either both be provided or both be omitted");
    const bool has_rope = cos.has_value();
    if (has_rope) {
        TORCH_CHECK(cos->is_cuda() && sin->is_cuda() &&
                    cos->device() == q.device() && sin->device() == q.device() &&
                    cos->is_contiguous() && sin->is_contiguous() &&
                    cos->scalar_type() == at::kHalf && sin->scalar_type() == at::kHalf &&
                    cos->dim() == 2 && sin->dim() == 2 &&
                    cos->size(1) == 64 && cos->sizes() == sin->sizes(),
                    "cos and sin must be contiguous CUDA float16 tensors of identical shape (L_max, 64)");
        if (B > 0 && max_seqlen_k > 0) {
            TORCH_CHECK(cos->size(0) > 0,
                        "cos/sin table must have L_max > 0 for non-empty KV cache");
        }
    }

    // 2. GPU resource query & adaptive dispatch (Direct 1-Block vs Split-K)
    const c10::cuda::CUDAGuard device_guard(q.device());

    if (B == 0 || max_seqlen_k == 0 || num_pages == 0) {
        if (B > 0) {
            o.zero_();
        }
        return;
    }

    constexpr int HEAD_DIM = 64;
    constexpr int NUM_THREADS = 128;
    constexpr int TILE_K_TOKENS = 16;
    constexpr int SPLIT_TILE = 8;
    constexpr int64_t SPLIT_MIN_LEN = 64;
    constexpr int smem_size_splitk =
        (TILE_K_TOKENS * HEAD_DIM + 2 * TILE_K_TOKENS) * static_cast<int>(sizeof(float));

    const int64_t max_possible_splits =
        std::max<int64_t>(1, (max_seqlen_k + SPLIT_MIN_LEN - 1) / SPLIT_MIN_LEN);

    int64_t target_splits = 1;
    if (!use_splitk.has_value() || use_splitk.value()) {
        const int dev_id = q.get_device();
        static int cached_sm_count[64] = {};
        static int cached_max_blocks[64][2] = {};

        int sm_count = (dev_id >= 0 && dev_id < 64) ? cached_sm_count[dev_id] : 0;
        if (sm_count <= 0) {
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));
            if (dev_id >= 0 && dev_id < 64) {
                cached_sm_count[dev_id] = sm_count;
            }
        }

        const int rope_idx = has_rope ? 1 : 0;
        int max_blocks_per_sm = (dev_id >= 0 && dev_id < 64) ? cached_max_blocks[dev_id][rope_idx] : 0;
        if (max_blocks_per_sm <= 0) {
            if (has_rope) {
                auto kernel_occ = kernel_fused_mha_varlen_decode_splitk<
                    HEAD_DIM, NUM_THREADS, TILE_K_TOKENS, true, true>;
                C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_blocks_per_sm, kernel_occ, NUM_THREADS, smem_size_splitk));
            } else {
                auto kernel_occ = kernel_fused_mha_varlen_decode_splitk<
                    HEAD_DIM, NUM_THREADS, TILE_K_TOKENS, false, true>;
                C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_blocks_per_sm, kernel_occ, NUM_THREADS, smem_size_splitk));
            }
            if (dev_id >= 0 && dev_id < 64) {
                cached_max_blocks[dev_id][rope_idx] = max_blocks_per_sm;
            }
        }

        const int64_t max_concurrent_blocks =
            std::max<int64_t>(1, static_cast<int64_t>(sm_count) * std::max(1, max_blocks_per_sm));
        const int64_t base_blocks = B * H_q;
        target_splits =
            std::max<int64_t>(1, max_concurrent_blocks / std::max<int64_t>(1, base_blocks));
    }

    const bool run_splitk = use_splitk.has_value()
        ? use_splitk.value()
        : ((target_splits >= 2) && (max_possible_splits >= 2));

    const int num_splits = run_splitk
        ? static_cast<int>(std::clamp<int64_t>(target_splits, 1, max_possible_splits))
        : 1;

    at::Tensor o_part;
    at::Tensor lse_part;
    float* o_part_ptr = nullptr;
    float* lse_part_ptr = nullptr;
    if (run_splitk) {
        o_part = at::empty({H_q, B, num_splits, HEAD_DIM}, q.options().dtype(at::kFloat));
        lse_part = at::empty({H_q, B, num_splits}, q.options().dtype(at::kFloat));
        o_part_ptr = o_part.data_ptr<float>();
        lse_part_ptr = lse_part.data_ptr<float>();
    }

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));

    const auto* q_ptr = reinterpret_cast<const cutlass::half_t*>(q.data_ptr<at::Half>());
    const auto* k_ptr = reinterpret_cast<const cutlass::half_t*>(k_cache.data_ptr<at::Half>());
    const auto* v_ptr = reinterpret_cast<const cutlass::half_t*>(v_cache.data_ptr<at::Half>());
    const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
    const int32_t* seqlens_ptr = cache_seqlens.data_ptr<int32_t>();
    const cutlass::half_t* cos_ptr = has_rope
        ? reinterpret_cast<const cutlass::half_t*>(cos->data_ptr<at::Half>())
        : nullptr;
    const cutlass::half_t* sin_ptr = has_rope
        ? reinterpret_cast<const cutlass::half_t*>(sin->data_ptr<at::Half>())
        : nullptr;
    const int32_t* offsets_ptr = offsets.has_value() ? offsets->data_ptr<int32_t>() : nullptr;
    auto* o_ptr = reinterpret_cast<cutlass::half_t*>(o.data_ptr<at::Half>());

    const int64_t q_stride_b = q.stride(0);
    const int64_t q_stride_h = q.stride(1);
    const int64_t o_stride_b = o.stride(0);
    const int64_t o_stride_h = o.stride(1);
    const int max_pages_per_seq = static_cast<int>(block_table.size(1));

    auto launch_decode_main = [&](auto has_rope_tag, auto use_splitk_tag) {
        constexpr bool K_ROPE = decltype(has_rope_tag)::value;
        constexpr bool K_SPLITK = decltype(use_splitk_tag)::value;
        const dim3 grid_main(
            static_cast<unsigned int>(K_SPLITK ? num_splits : 1),
            static_cast<unsigned int>(H_q),
            static_cast<unsigned int>(B));
        const dim3 block_main(NUM_THREADS);
        auto kernel_main = kernel_fused_mha_varlen_decode_splitk<
            HEAD_DIM, NUM_THREADS, TILE_K_TOKENS, K_ROPE, K_SPLITK>;
        kernel_main<<<grid_main, block_main, smem_size_splitk, stream>>>(
            q_ptr,
            k_ptr,
            v_ptr,
            bt_ptr,
            seqlens_ptr,
            cos_ptr,
            sin_ptr,
            offsets_ptr,
            o_part_ptr,
            lse_part_ptr,
            o_ptr,
            q_stride_b,
            q_stride_h,
            o_stride_b,
            o_stride_h,
            static_cast<int>(H_q),
            static_cast<int>(H_kv),
            static_cast<int>(B),
            max_pages_per_seq,
            num_splits,
            sm_scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    // Kernel 1: Direct 1-Block FP16 (!run_splitk) or Split-K Flash Decoding (run_splitk)
    {
        if (has_rope && run_splitk) {
            launch_decode_main(std::true_type{}, std::true_type{});
        } else if (has_rope && !run_splitk) {
            launch_decode_main(std::true_type{}, std::false_type{});
        } else if (!has_rope && run_splitk) {
            launch_decode_main(std::false_type{}, std::true_type{});
        } else {
            launch_decode_main(std::false_type{}, std::false_type{});
        }
    }

    // Kernel 2: Split-K LSE reduction (only launched when run_splitk)
    if (run_splitk) {
        const dim3 grid_reduce(
            static_cast<unsigned int>(H_q),
            static_cast<unsigned int>(B),
            1U);
        const dim3 block_reduce(NUM_THREADS);

        auto kernel_reduce = kernel_fused_mha_varlen_decode_reduce<
            HEAD_DIM, NUM_THREADS, SPLIT_TILE>;
        kernel_reduce<<<grid_reduce, block_reduce, 0, stream>>>(
            o_part_ptr,
            lse_part_ptr,
            o_ptr,
            o_stride_b,
            o_stride_h,
            static_cast<int>(B),
            num_splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        o_part = at::Tensor();
        lse_part = at::Tensor();
    }
}

// Public host wrapper for fused_mha_varlen_decode.
// Returns o: (B, H_q, 64) [FP16].

at::Tensor fused_mha_varlen_decode(
    const at::Tensor& q,                              // (B, H_q, 64) [FP16]
    const at::Tensor& k_cache,                        // (num_pages, 16, H_kv, 64) [FP16]
    const at::Tensor& v_cache,                        // (num_pages, 16, H_kv, 64) [FP16]
    const at::Tensor& block_table,                    // (B, max_pages_per_seq) [Int32]
    const at::Tensor& cache_seqlens,                  // (B,) [Int32]
    int64_t max_seqlen_k,                             // scalar [int64]
    const std::optional<at::Tensor>& cos,             // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& sin,             // (L_max, 64) [FP16] (optional)
    const std::optional<at::Tensor>& offsets,         // (B,) [Int32] (optional)
    std::optional<bool> use_splitk                    // scalar [optional<bool>]
) {
    TORCH_CHECK(q.dim() == 3, "q must be a 3D tensor (B, H_q, 64)");
    at::Tensor o = at::empty({q.size(0), q.size(1), 64}, q.options());

    launch_fused_mha_varlen_decode_into(
        q, k_cache, v_cache, block_table, cache_seqlens,
        max_seqlen_k, o, cos, sin, offsets, use_splitk
    );

    return o;
}
