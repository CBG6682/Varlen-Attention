// Fused 2D Rotary Positional Embedding (cos/sin table) CUDA kernel for SM75

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <tuple>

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

namespace rope2d_fwd_detail {

inline bool is_aligned_8(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 7u) == 0u;
}

// 1. Device Kernel
template <
    int TILE_TOKENS = 32,
    int HEAD_DIM = 64,
    int NUM_THREADS = 128
>
__global__ void __launch_bounds__(NUM_THREADS)
kernel_fused_rope2d_cos_sin(
    const float* __restrict__ coords_ptr,    // (Total_L, 2) [FP32]
    const float* __restrict__ inv_freq_ptr,  // (16,) [FP32]
    cutlass::half_t* __restrict__ cos_ptr,   // (Total_L, 64) [FP16]
    cutlass::half_t* __restrict__ sin_ptr,   // (Total_L, 64) [FP16]
    int64_t Total_L                          // scalar: int64
) {
    static_assert(HEAD_DIM == 64 && TILE_TOKENS == 32 && NUM_THREADS == 128,
                  "kernel_fused_rope2d_cos_sin requires TILE_TOKENS=32, HEAD_DIM=64, NUM_THREADS=128");

    using Element = cutlass::half_t;
    constexpr int HALF_DIM = HEAD_DIM / 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int row_in_tile = tid >> 2;
    const int col_grp = tid & 3;
    const int axis_idx = col_grp >> 1;
    const int freq_base = (col_grp & 1) * 8;

    const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * TILE_TOKENS;
    if (tile_start >= Total_L) {
        return;
    }

    const int64_t token_idx = tile_start + row_in_tile;
    const bool valid_row = (token_idx < Total_L);
    const bool tile_in_bounds = (tile_start + TILE_TOKENS <= Total_L);

    // Broadcast-load 8 inverse frequencies for this thread's axis segment
    float freq_reg[8];
    const float4 f0 = *reinterpret_cast<const float4*>(inv_freq_ptr + freq_base);
    const float4 f1 = *reinterpret_cast<const float4*>(inv_freq_ptr + freq_base + 4);
    freq_reg[0] = f0.x;
    freq_reg[1] = f0.y;
    freq_reg[2] = f0.z;
    freq_reg[3] = f0.w;
    freq_reg[4] = f1.x;
    freq_reg[5] = f1.y;
    freq_reg[6] = f1.z;
    freq_reg[7] = f1.w;

    // Partition lower [0..31] and upper [32..63] channel halves using 128-bit stores
    const int64_t base_off = tile_start * HEAD_DIM;
    Tensor gCos_lo = make_tensor(
        make_gmem_ptr(cos_ptr + base_off),
        make_shape(Int<TILE_TOKENS>{}, Int<HALF_DIM>{}),
        make_stride(Int<HEAD_DIM>{}, _1{}));
    Tensor gCos_hi = make_tensor(
        make_gmem_ptr(cos_ptr + base_off + HALF_DIM),
        make_shape(Int<TILE_TOKENS>{}, Int<HALF_DIM>{}),
        make_stride(Int<HEAD_DIM>{}, _1{}));
    Tensor gSin_lo = make_tensor(
        make_gmem_ptr(sin_ptr + base_off),
        make_shape(Int<TILE_TOKENS>{}, Int<HALF_DIM>{}),
        make_stride(Int<HEAD_DIM>{}, _1{}));
    Tensor gSin_hi = make_tensor(
        make_gmem_ptr(sin_ptr + base_off + HALF_DIM),
        make_shape(Int<TILE_TOKENS>{}, Int<HALF_DIM>{}),
        make_stride(Int<HEAD_DIM>{}, _1{}));

    using TiledCopyStore = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<uint4>, Element>{},
        make_layout(Shape<_32, _4>{}, LayoutRight{}),
        make_layout(Shape<_1, _8>{}, LayoutRight{})));

    TiledCopyStore tiled_copy_store;
    auto thr_copy_store = tiled_copy_store.get_thread_slice(tid);

    Tensor tCosLo = thr_copy_store.partition_D(gCos_lo);
    Tensor tCosHi = thr_copy_store.partition_D(gCos_hi);
    Tensor tSinLo = thr_copy_store.partition_D(gSin_lo);
    Tensor tSinHi = thr_copy_store.partition_D(gSin_hi);

    Tensor rCos = make_fragment_like(tCosLo);
    Tensor rSin = make_fragment_like(tSinLo);
    CUTE_STATIC_ASSERT_V(size(rCos) == Int<8>{});
    CUTE_STATIC_ASSERT_V(size(rSin) == Int<8>{});

    Tensor tPred = make_tensor<bool>(make_shape(size<1>(tCosLo), size<2>(tCosLo)));
    tPred(0, 0) = valid_row;

    // 2. Compute FP32 cos/sin pairs and cast to FP16 fragments
    if (valid_row) {
        const float2 yx = *reinterpret_cast<const float2*>(coords_ptr + token_idx * 2);
        const float coord_val = (axis_idx == 0) ? yx.x : yx.y;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s_val = 0.0f;
            float c_val = 0.0f;
            sincosf(coord_val * freq_reg[i], &s_val, &c_val);
            rCos(i) = float_to_out<Element>(c_val);
            rSin(i) = float_to_out<Element>(s_val);
        }
    } else {
        clear(rCos);
        clear(rSin);
    }

    // 3. Vectorized 128-bit stores to both channel halves ([Y, X, Y, X])
    if (tile_in_bounds) {
        cute::copy(tiled_copy_store, rCos, tCosLo);
        cute::copy(tiled_copy_store, rCos, tCosHi);
        cute::copy(tiled_copy_store, rSin, tSinLo);
        cute::copy(tiled_copy_store, rSin, tSinHi);
    } else {
        cute::copy_if(tiled_copy_store, tPred, rCos, tCosLo);
        cute::copy_if(tiled_copy_store, tPred, rCos, tCosHi);
        cute::copy_if(tiled_copy_store, tPred, rSin, tSinLo);
        cute::copy_if(tiled_copy_store, tPred, rSin, tSinHi);
    }
}

} // namespace rope2d_fwd_detail

// 2. Host Function

std::tuple<at::Tensor, at::Tensor> fused_rope2d_cos_sin(
    const at::Tensor& coords,   // (Total_L, 2) [FP32]
    const at::Tensor& inv_freq  // (16,) [FP32]
) {
    const c10::cuda::CUDAGuard device_guard(coords.device());

    TORCH_CHECK(coords.is_cuda() && inv_freq.is_cuda(),
                "coords and inv_freq must be CUDA tensors");
    TORCH_CHECK(inv_freq.device() == coords.device(),
                "coords and inv_freq must reside on the same CUDA device");
    TORCH_CHECK(coords.is_contiguous() && inv_freq.is_contiguous(),
                "coords and inv_freq must be contiguous");
    TORCH_CHECK(coords.scalar_type() == at::kFloat && inv_freq.scalar_type() == at::kFloat,
                "coords and inv_freq must be float32");
    TORCH_CHECK(coords.dim() == 2 && coords.size(1) == 2,
                "coords must have shape (Total_L, 2)");
    TORCH_CHECK(inv_freq.dim() == 1 && inv_freq.size(0) == 16,
                "inv_freq must have shape (16,) for head_dim=64");
    TORCH_CHECK(is_aligned_16(inv_freq.data_ptr<float>()),
                "inv_freq data pointer must be 16-byte aligned");

    const int64_t Total_L = coords.size(0);
    TORCH_CHECK(Total_L == 0 || rope2d_fwd_detail::is_aligned_8(coords.data_ptr<float>()),
                "coords data pointer must be 8-byte aligned");

    at::Tensor cos_out = at::empty({Total_L, 64}, coords.options().dtype(at::kHalf));
    at::Tensor sin_out = at::empty({Total_L, 64}, coords.options().dtype(at::kHalf));

    if (Total_L == 0) {
        return std::make_tuple(cos_out, sin_out);
    }

    TORCH_CHECK(is_aligned_16(cos_out.data_ptr<at::Half>()) &&
                is_aligned_16(sin_out.data_ptr<at::Half>()),
                "cos_out and sin_out data pointers must be 16-byte aligned");

    {
        constexpr int TILE_TOKENS = 32;
        constexpr int HEAD_DIM    = 64;
        constexpr int NUM_THREADS = 128;

        const dim3 grid(
            static_cast<unsigned int>((Total_L + TILE_TOKENS - 1) / TILE_TOKENS),
            1U,
            1U
        );
        const dim3 block(NUM_THREADS, 1U, 1U);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

        rope2d_fwd_detail::kernel_fused_rope2d_cos_sin<TILE_TOKENS, HEAD_DIM, NUM_THREADS>
            <<<grid, block, 0, stream>>>(
                coords.data_ptr<float>(),
                inv_freq.data_ptr<float>(),
                reinterpret_cast<cutlass::half_t*>(cos_out.data_ptr<at::Half>()),
                reinterpret_cast<cutlass::half_t*>(sin_out.data_ptr<at::Half>()),
                Total_L
            );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return std::make_tuple(cos_out, sin_out);
}
