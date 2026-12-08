// dense_q8_quant.cuh - Load-time GPU quantization of FP16 / BF16 dense weight matrices to GGUF Q8_0
// (34 bytes per 32 elements: FP16 scale d + 32x int8 qs) via a reusable 96 MiB GPU staging buffer.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace q36_dense_q8 {

constexpr size_t kBlockElems = 32;
constexpr size_t kBlockBytes = 34;   // 2-byte FP16 scale d + 32-byte int8_t qs[32]
constexpr size_t kStagingBytes = 96ull * 1024 * 1024;   // 96 MiB (exact multiple of 32 * 2 B = 64 B)
constexpr size_t kStagingMaxBlocks = kStagingBytes / (kBlockElems * sizeof(uint16_t));

// 1 warp (32 lanes) quantizes 1 Q8_0 block (32 FP16/BF16 elements -> 34 bytes).
// 256 threads per CTA = 8 warps = 8 Q8_0 blocks per grid-stride iteration.
template <bool IS_BF16>
__global__ void k_quantize_16_to_q8_0(const uint16_t* __restrict__ src,
                                      uint8_t* __restrict__ dst,
                                      size_t n_blocks) {
    constexpr int kWarpsPerBlock = 8;
    const int warp_in_cta = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const size_t stride = (size_t) gridDim.x * (size_t) kWarpsPerBlock;

    for (size_t blk = (size_t) blockIdx.x * (size_t) kWarpsPerBlock + (size_t) warp_in_cta;
         blk < n_blocks;
         blk += stride) {
        const uint16_t raw = src[blk * kBlockElems + (size_t) lane];
        float v;
        if constexpr (IS_BF16) {
            v = __uint_as_float((uint32_t) raw << 16);
        } else {
            v = __half2float(__ushort_as_half(raw));
        }
        if (!isfinite(v)) v = 0.0f;

        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
        }

        const float d_raw = fminf(amax / 127.0f, 65504.0f);
        const __half d_h = __float2half_rn(d_raw);
        const float d_q = __half2float(d_h);
        const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;

        uint8_t* out = dst + blk * kBlockBytes;
        if (lane == 0) {
            const uint16_t d_bits = __half_as_ushort(d_h);
            out[0] = (uint8_t) (d_bits & 0xFFu);
            out[1] = (uint8_t) (d_bits >> 8);
        }
        out[2 + lane] = (uint8_t) (int8_t) q;
    }
}

struct DenseQ8Quantizer {
    uint16_t* staging = nullptr;
    size_t staging_blocks = 0;

    DenseQ8Quantizer() = default;
    DenseQ8Quantizer(const DenseQ8Quantizer&) = delete;
    DenseQ8Quantizer& operator=(const DenseQ8Quantizer&) = delete;
    ~DenseQ8Quantizer() { release(); }

    cudaError_t release(cudaStream_t stream = nullptr) {
        cudaError_t err = cudaSuccess;
        if (staging) {
            err = cudaStreamSynchronize(stream);
            cudaFree(staging);
            staging = nullptr;
            staging_blocks = 0;
        }
        return err;
    }

    // Upload host FP16 (ggml_type == 1) or BF16 (ggml_type == 30) matrix [n_out, n_in]
    // in chunks through the 96 MiB GPU staging buffer and quantize directly into a newly
    // allocated Q8_0 device buffer (`*out_dev`, `*out_bytes`).
    cudaError_t quantize_host_to_device(const void* host_src, int src_ggml_type,
                                        int n_in, int n_out,
                                        uint8_t** out_dev, size_t* out_bytes,
                                        cudaStream_t stream = nullptr) {
        if (!host_src || n_in <= 0 || n_out <= 0 || (n_in % (int) kBlockElems) != 0 ||
            (src_ggml_type != 1 && src_ggml_type != 30)) {
            return cudaErrorInvalidValue;
        }
        const size_t n_blocks = ((size_t) n_in / kBlockElems) * (size_t) n_out;
        const size_t q8_bytes = n_blocks * kBlockBytes;
        if (!staging) {
            cudaError_t err = cudaMalloc(&staging, kStagingMaxBlocks * kBlockElems * sizeof(uint16_t));
            if (err != cudaSuccess) return err;
            staging_blocks = kStagingMaxBlocks;
        }
        uint8_t* dst = nullptr;
        cudaError_t err = cudaMalloc(&dst, q8_bytes);
        if (err != cudaSuccess) return err;

        const uint16_t* hsrc = reinterpret_cast<const uint16_t*>(host_src);
        size_t done = 0;
        while (done < n_blocks) {
            const size_t chunk = std::min(staging_blocks, n_blocks - done);
            const size_t chunk_in_bytes = chunk * kBlockElems * sizeof(uint16_t);
            err = cudaMemcpyAsync(staging, hsrc + done * kBlockElems, chunk_in_bytes,
                                  cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) {
                cudaFree(dst);
                return err;
            }
            const unsigned grid = (unsigned) std::min<size_t>((chunk + 7) / 8, 65535u);
            if (src_ggml_type == 30) {
                k_quantize_16_to_q8_0<true><<<grid, 256, 0, stream>>>(
                    staging, dst + done * kBlockBytes, chunk);
            } else {
                k_quantize_16_to_q8_0<false><<<grid, 256, 0, stream>>>(
                    staging, dst + done * kBlockBytes, chunk);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                cudaFree(dst);
                return err;
            }
            done += chunk;
        }
        *out_dev = dst;
        *out_bytes = q8_bytes;
        return cudaSuccess;
    }
};

}   // namespace q36_dense_q8
