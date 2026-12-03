#pragma once
// src/qwen35_common/qwen35_math.cuh - inline device helpers shared by the kernels of every qwen35 engine (no kernel, no state).
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace strata::qwen35_common {

static constexpr int kThreads = 256;

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    const float res = sh[0];
    __syncthreads();
    return res;
}

inline unsigned grid1(int64_t n, int blk = kThreads) {
    return (unsigned) ((n + blk - 1) / blk);
}

inline unsigned rows8(int n) {
    return (unsigned) ((n + 7) / 8);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + r) >> 16);
}

}  // namespace strata::qwen35_common
