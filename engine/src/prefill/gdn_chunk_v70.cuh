#pragma once
// Wave2-C: Volta (sm_70) PTX HMMA.884 2-Stage WY Chunked Gated DeltaNet (C=64) for Strata Prefill.
//
// Reference: engine/src/gigachat4/gigachat4_gdn_chunk.cuh (Volta production-verified HMMA.884 WY kernel),
// adapted to Strata's prefill GDN contract (docs/GDN_CONTRACT.md & engine/src/prefill/kernels.cu):
//   1. Head mapping: qk_head = head % h_k (NOT head / (h_v / h_k)).
//   2. State layout: [S=128][HV][S=128], indexed as k_row * HV * 128 + head * 128 + v_col.
//   3. Log-space gate (<= 0) prefix-summed directly + chunk-level power-of-2 dynamic scaling of
//      T = (I + A)^-1 in FP32 prior to FP16 staging (prevents FP16 overflow/underflow).
//   4. Architecture guard: device bodies strictly guarded by #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
//      (zero impact on non-Volta builds); reusable super-block scratch capped at <= 48 MiB per device.

#if !defined(__HIPCC__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::prefill::gdn_chunk_v70 {

constexpr int kChunkSize = 64;
constexpr int kHeadDim   = 128;
constexpr int kMaxSbTokens = 2048;                        // upper bound on super-block tokens (32 chunks)
constexpr size_t kMaxScratchBytes = 48ull * 1024ull * 1024ull; // 48 MiB VRAM budget per device

// Stage 1 dynamic shared memory layout (all offsets 16-byte aligned):
//   sh_k[64 * 136] (__half)  = 17,408 B
//   sh_qv[64 * 136] (__half) = 17,408 B
//   sh_A[64 * 64] (float)    = 16,384 B
//   sh_T[64 * 72] (__half)   =  9,216 B
//   sh_L[64] (float)         =    256 B
//   sh_beta[64] (float)      =    256 B
//   sh_kd[64] (float)        =    256 B
//   sh_tmax[8] (float)       =     32 B
//   sh_tscale[4] (float)     =     16 B  (t_scale = 2^e, t_inv_scale = 2^-e, 2 pad)
constexpr size_t kPrepSmemBytes = 17408 + 17408 + 16384 + 9216 + 256 + 256 + 256 + 32 + 16; // 61,232 B

__device__ __forceinline__ void hmma_m8n8k4_rc(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d;
    (void) a0;
    (void) a1;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ void hmma_16x16_gemm(float acc[8],
                                                const __half* __restrict__ A_row, int LDA,
                                                const __half* __restrict__ B_row, int LDB,
                                                int K) {
    (void) LDA;
    (void) LDB;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    #pragma unroll
    for (int kk = 0; kk < K; kk += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(A_row + kk);
        const uint4 b = *reinterpret_cast<const uint4*>(B_row + kk);
        hmma_m8n8k4_rc(acc, a.x, a.y, b.x, b.y);
        hmma_m8n8k4_rc(acc, a.z, a.w, b.z, b.w);
    }
#else
    (void) acc;
    (void) A_row;
    (void) B_row;
    (void) K;
#endif
}

// Stage 1: Fully parallel across ALL (head, chunk) pairs within a super-block.
// Grid: dim3(h_v, n_chunks), Block: 256 (8 warps), Dynamic Smem: kPrepSmemBytes
__global__ void __launch_bounds__(256, 1)
k_gdn_chunk64_wy_prep(const float* __restrict__ conv_out,
                      const float* __restrict__ log_gate,
                      const float* __restrict__ beta,
                      __half* __restrict__ buf_W,
                      __half* __restrict__ buf_U,
                      __half* __restrict__ buf_K_dec_T, // [n_chunks, h_v, 128_k, 64_t] pre-transposed
                      __half* __restrict__ buf_M,
                      float* __restrict__ buf_L,
                      float* __restrict__ buf_gamma_end,
                      int conv_channels, int h_k, int h_v, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int head    = blockIdx.x;
    const int ch      = blockIdx.y;
    const int c0      = ch * 64;
    const int len     = min(64, T - c0);
    if (len <= 0) return;

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;   // 0..7
    const int lane    = tid & 31;
    const int qk_head = head % h_k; // Strata contract: qh = vh % HK
    const int key_dim = h_k * 128;

    const int qa_row = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 3);
    const int kb_row = ((lane & 16) >> 2) + (lane & 8) + (lane & 3);
    const int acc_r0 = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 1);
    const int acc_r1 = acc_r0 + 2;
    const int acc_c0 = (lane & 8) + (lane & 2);
    const int acc_c1 = acc_c0 + 4;

    constexpr int LD128 = 136;
    constexpr int LD64  = 72;
    extern __shared__ __align__(16) char smem_raw[];
    __half* sh_k      = reinterpret_cast<__half*>(smem_raw);          // 17,408 B
    __half* sh_qv     = sh_k + 64 * LD128;                            // 17,408 B
    float*  sh_A      = reinterpret_cast<float*>(sh_qv + 64 * LD128); // 16,384 B
    __half* sh_T      = reinterpret_cast<__half*>(sh_A + 64 * 64);    //  9,216 B
    float*  sh_L      = reinterpret_cast<float*>(sh_T + 64 * LD64);   //    256 B
    float*  sh_beta   = sh_L + 64;                                    //    256 B
    float*  sh_kd     = sh_beta + 64;                                 //    256 B
    float*  sh_tmax   = sh_kd + 64;                                   //     32 B
    float*  sh_tscale = sh_tmax + 8;                                  //     16 B

    // 1. Load log-space gate (<= 0) directly and prefix-sum into sh_L[64], plus sh_beta[64] and sh_kd[64]
    if (tid < 64) {
        if (tid < len) {
            sh_L[tid]    = log_gate[(size_t) (c0 + tid) * h_v + head];
            sh_beta[tid] = beta[(size_t) (c0 + tid) * h_v + head];
        } else {
            sh_L[tid]    = 0.0f;
            sh_beta[tid] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float acc_l = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc_l += sh_L[i];
            sh_L[i] = acc_l;
        }
        buf_gamma_end[(size_t) ch * h_v + head] = __expf(sh_L[len - 1]);
    }
    __syncthreads();
    const float L_end = sh_L[len - 1];
    if (tid < 64) {
        buf_L[((size_t) ch * h_v + head) * 64 + tid] = sh_L[tid];
        sh_kd[tid] = (tid < len) ? __expf(L_end - sh_L[tid]) : 0.0f;
    }
    __syncthreads();

    const size_t chunk_off128 = ((size_t) ch * h_v + head) * 64 * 128;
    const size_t chunk_off64  = ((size_t) ch * h_v + head) * 64 * 64;

    // 2. Load K[64, 128] into sh_k and Q[64, 128] into sh_qv
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int r  = idx >> 5;
        const int c4 = idx & 31;
        if (r < len) {
            const float* row = conv_out + (size_t) (c0 + r) * conv_channels;
            const float4 kv  = __ldg(reinterpret_cast<const float4*>(row + key_dim + qk_head * 128) + c4);
            const float4 qv  = __ldg(reinterpret_cast<const float4*>(row + qk_head * 128) + c4);
            *reinterpret_cast<__half2*>(sh_k  + r * LD128 + c4 * 4)     = __halves2half2(__float2half_rn(kv.x), __float2half_rn(kv.y));
            *reinterpret_cast<__half2*>(sh_k  + r * LD128 + c4 * 4 + 2) = __halves2half2(__float2half_rn(kv.z), __float2half_rn(kv.w));
            *reinterpret_cast<__half2*>(sh_qv + r * LD128 + c4 * 4)     = __halves2half2(__float2half_rn(qv.x), __float2half_rn(qv.y));
            *reinterpret_cast<__half2*>(sh_qv + r * LD128 + c4 * 4 + 2) = __halves2half2(__float2half_rn(qv.z), __float2half_rn(qv.w));
        } else {
            *reinterpret_cast<uint2*>(sh_k  + r * LD128 + c4 * 4) = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(sh_qv + r * LD128 + c4 * 4) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    // 3. Compute A = I + strict_tril(beta * (K @ K^T) * gamma) AND M = tril((Q @ K^T) * gamma)
    {
        const int tm      = warp >> 1;
        const int tn_base = (warp & 1) * 2;
        const int r0      = tm * 16 + acc_r0;
        const int r1      = tm * 16 + acc_r1;
        const float br0   = sh_beta[r0], br1 = sh_beta[r1];
        const float Lr0   = sh_L[r0],    Lr1 = sh_L[r1];

        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int tn = tn_base + dt;
            float acc_kk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float acc_qk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (tm >= tn) {
                hmma_16x16_gemm(acc_kk, sh_k  + (tm * 16 + qa_row) * LD128, LD128, sh_k + (tn * 16 + kb_row) * LD128, LD128, 128);
                hmma_16x16_gemm(acc_qk, sh_qv + (tm * 16 + qa_row) * LD128, LD128, sh_k + (tn * 16 + kb_row) * LD128, LD128, 128);
            }
            const int   c_arr[4] = {tn * 16 + acc_c0, tn * 16 + acc_c0 + 1, tn * 16 + acc_c1, tn * 16 + acc_c1 + 1};
            const float kk_r0[4] = {acc_kk[0], acc_kk[1], acc_kk[4], acc_kk[5]};
            const float kk_r1[4] = {acc_kk[2], acc_kk[3], acc_kk[6], acc_kk[7]};
            const float qk_r0[4] = {acc_qk[0], acc_qk[1], acc_qk[4], acc_qk[5]};
            const float qk_r1[4] = {acc_qk[2], acc_qk[3], acc_qk[6], acc_qk[7]};

            __half* M_base = buf_M + chunk_off64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int   cc = c_arr[j];
                const float Lc = sh_L[cc];
                const float a0 = (r0 == cc) ? 1.0f : ((r0 > cc && r0 < len) ? (br0 * __expf(Lr0 - Lc) * kk_r0[j]) : 0.0f);
                const float m0 = (r0 >= cc && r0 < len) ? (__expf(Lr0 - Lc) * qk_r0[j]) : 0.0f;
                sh_A[r0 * 64 + cc]   = a0;
                M_base[r0 * 64 + cc] = __float2half_rn(m0);

                const float a1 = (r1 == cc) ? 1.0f : ((r1 > cc && r1 < len) ? (br1 * __expf(Lr1 - Lc) * kk_r1[j]) : 0.0f);
                const float m1 = (r1 >= cc && r1 < len) ? (__expf(Lr1 - Lc) * qk_r1[j]) : 0.0f;
                sh_A[r1 * 64 + cc]   = a1;
                M_base[r1 * 64 + cc] = __float2half_rn(m1);
            }
        }
    }
    __syncthreads();

    // 4. 2-Level 16->32->64 Parallel Block Triangular Inversion T = (I + A)^-1 in FP32
    // Level 1: Warps 0..3 invert the four 16x16 diagonal blocks in parallel
    if (warp < 4) {
        const int b0 = warp * 16;
        for (int i = 1; i < 16; ++i) {
            float val = 0.0f;
            if (lane < i) {
                float s = 0.0f;
                for (int m = lane; m < i; ++m) {
                    s += sh_A[(b0 + i) * 64 + (b0 + m)] * sh_A[(b0 + m) * 64 + (b0 + lane)];
                }
                val = -s;
            }
            __syncwarp();
            if (lane < i) sh_A[(b0 + i) * 64 + (b0 + lane)] = val;
            __syncwarp();
        }
    }
    __syncthreads();

    // Level 2: T_10 = -T_11 @ (A_10 @ T_00) and T_32 = -T_33 @ (A_32 @ T_22)
    {
        const int r = tid >> 4; // 0..15
        const int c = tid & 15; // 0..15
        float p10 = 0.0f, p32 = 0.0f;
        #pragma unroll
        for (int m = c; m < 16; ++m) {
            p10 += sh_A[(16 + r) * 64 + m]        * sh_A[m * 64 + c];
            p32 += sh_A[(48 + r) * 64 + (32 + m)] * sh_A[(32 + m) * 64 + (32 + c)];
        }
        __syncthreads();
        sh_A[(16 + r) * 64 + c]        = p10;
        sh_A[(48 + r) * 64 + (32 + c)] = p32;
        __syncthreads();

        float t10 = 0.0f, t32 = 0.0f;
        #pragma unroll
        for (int m = 0; m <= r; ++m) {
            t10 += sh_A[(16 + r) * 64 + (16 + m)] * sh_A[(16 + m) * 64 + c];
            t32 += sh_A[(48 + r) * 64 + (48 + m)] * sh_A[(48 + m) * 64 + (32 + c)];
        }
        __syncthreads();
        sh_A[(16 + r) * 64 + c]        = -t10;
        sh_A[(48 + r) * 64 + (32 + c)] = -t32;
        __syncthreads();
    }

    // Level 3: Bottom-left 32x32 block T_{32:64, 0:32} = -T_{bot} @ (A_{32:64, 0:32} @ T_{top})
    {
        const int c  = tid & 31; // 0..31
        const int r0 = tid >> 5; // 0..7
        float p[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = r0 + k * 8;
            float s = 0.0f;
            for (int m = c; m < 32; ++m) {
                s += sh_A[(32 + r) * 64 + m] * sh_A[m * 64 + c];
            }
            p[k] = s;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) sh_A[(32 + r0 + k * 8) * 64 + c] = p[k];
        __syncthreads();

        float t[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = r0 + k * 8;
            float s = 0.0f;
            for (int m = 0; m <= r; ++m) {
                s += sh_A[(32 + r) * 64 + (32 + m)] * sh_A[(32 + m) * 64 + c];
            }
            t[k] = -s;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) sh_A[(32 + r0 + k * 8) * 64 + c] = t[k];
        __syncthreads();
    }

    // 4b. Chunk-level dynamic power-of-2 scaling of T before FP16 staging (prevents FP16 overflow/underflow)
    {
        float local_max = 0.0f;
        for (int idx = tid; idx < 64 * 64; idx += 256) {
            local_max = fmaxf(local_max, fabsf(sh_A[idx]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        }
        if (lane == 0) sh_tmax[warp] = local_max;
        __syncthreads();
        if (tid == 0) {
            float t_max = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) t_max = fmaxf(t_max, sh_tmax[w]);
            int e = 0;
            if (t_max > 0.0f && isfinite(t_max)) {
                const int exp_max = (int) ((__float_as_uint(t_max) >> 23) & 0xffu) - 127;
                // Place max |T * 2^e| in [2^10, 2^11) = [1024, 2048): safe below FP16 max (65504),
                // while keeping small off-diagonal entries well above FP16 subnormal threshold.
                e = 10 - exp_max;
                if (e < -120) e = -120;
                if (e >  120) e =  120;
            }
            sh_tscale[0] = __uint_as_float((uint32_t) (127 + e) << 23); // 2^e
            sh_tscale[1] = __uint_as_float((uint32_t) (127 - e) << 23); // 2^-e
        }
        __syncthreads();
    }
    const float t_scale     = sh_tscale[0];
    const float t_inv_scale = sh_tscale[1];

    // Cast scaled T[64, 64] -> sh_T[64, LD64] (__half)
    for (int idx = tid; idx < 64 * 64; idx += 256) {
        const int r = idx >> 6;
        const int c = idx & 63;
        sh_T[r * LD64 + c] = __float2half_rn(sh_A[idx] * t_scale);
    }

    // 5a. Write pre-transposed K_dec_T[128_k, 64_t] via sh_qv -> coalesced uint4 store to buf_K_dec_T
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        const int r  = idx >> 7;
        const int c  = idx & 127;
        const float kv = __half2float(sh_k[r * LD128 + c]);
        sh_qv[c * 64 + r] = __float2half_rn(kv * sh_kd[r]);
    }
    __syncthreads();
    {
        __half* Kdst = buf_K_dec_T + chunk_off128;
        for (int idx = tid; idx < 128 * 8; idx += 256) {
            reinterpret_cast<uint4*>(Kdst)[idx] = reinterpret_cast<const uint4*>(sh_qv)[idx];
        }
    }
    __syncthreads();

    // 5b. Transpose (beta * exp(L) * K) into sh_qv[128, 64] -> compute W = (sh_T @ sh_qv^T) * t_inv_scale
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        const int r = idx >> 7;
        const int c = idx & 127;
        const float scale_k = (r < len) ? (sh_beta[r] * __expf(sh_L[r])) : 0.0f;
        const float kv = __half2float(sh_k[r * LD128 + c]);
        sh_qv[c * 64 + r] = __float2half_rn(kv * scale_k);
    }
    __syncthreads();

    {
        const int tm      = warp >> 1;
        const int tn_base = (warp & 1) * 4;
        const int r0      = tm * 16 + acc_r0;
        const int r1      = tm * 16 + acc_r1;
        __half* W_base    = buf_W + chunk_off128;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int tn = tn_base + dt;
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            hmma_16x16_gemm(acc, sh_T + (tm * 16 + qa_row) * LD64, LD64, sh_qv + (tn * 16 + kb_row) * 64, 64, 64);
            const int c0_o = tn * 16 + acc_c0;
            const int c1_o = tn * 16 + acc_c1;
            *reinterpret_cast<__half2*>(W_base + r0 * 128 + c0_o) = __halves2half2(__float2half_rn(acc[0] * t_inv_scale), __float2half_rn(acc[1] * t_inv_scale));
            *reinterpret_cast<__half2*>(W_base + r0 * 128 + c1_o) = __halves2half2(__float2half_rn(acc[4] * t_inv_scale), __float2half_rn(acc[5] * t_inv_scale));
            *reinterpret_cast<__half2*>(W_base + r1 * 128 + c0_o) = __halves2half2(__float2half_rn(acc[2] * t_inv_scale), __float2half_rn(acc[3] * t_inv_scale));
            *reinterpret_cast<__half2*>(W_base + r1 * 128 + c1_o) = __halves2half2(__float2half_rn(acc[6] * t_inv_scale), __float2half_rn(acc[7] * t_inv_scale));
        }
    }
    __syncthreads();

    // 6. Load V[64, 128] scaled by beta[r], transposed into sh_qv[128, 64] -> compute U = (sh_T @ sh_qv^T) * t_inv_scale
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int r  = idx >> 5;
        const int c4 = idx & 31;
        if (r < len) {
            const float* row = conv_out + (size_t) (c0 + r) * conv_channels + 2 * key_dim + head * 128;
            const float4 vv  = __ldg(reinterpret_cast<const float4*>(row) + c4);
            const float  b   = sh_beta[r];
            sh_qv[(c4 * 4 + 0) * 64 + r] = __float2half_rn(vv.x * b);
            sh_qv[(c4 * 4 + 1) * 64 + r] = __float2half_rn(vv.y * b);
            sh_qv[(c4 * 4 + 2) * 64 + r] = __float2half_rn(vv.z * b);
            sh_qv[(c4 * 4 + 3) * 64 + r] = __float2half_rn(vv.w * b);
        } else {
            sh_qv[(c4 * 4 + 0) * 64 + r] = __float2half(0.0f);
            sh_qv[(c4 * 4 + 1) * 64 + r] = __float2half(0.0f);
            sh_qv[(c4 * 4 + 2) * 64 + r] = __float2half(0.0f);
            sh_qv[(c4 * 4 + 3) * 64 + r] = __float2half(0.0f);
        }
    }
    __syncthreads();

    {
        const int tm      = warp >> 1;
        const int tn_base = (warp & 1) * 4;
        const int r0      = tm * 16 + acc_r0;
        const int r1      = tm * 16 + acc_r1;
        __half* U_base    = buf_U + chunk_off128;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int tn = tn_base + dt;
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            hmma_16x16_gemm(acc, sh_T + (tm * 16 + qa_row) * LD64, LD64, sh_qv + (tn * 16 + kb_row) * 64, 64, 64);
            const int c0_o = tn * 16 + acc_c0;
            const int c1_o = tn * 16 + acc_c1;
            *reinterpret_cast<__half2*>(U_base + r0 * 128 + c0_o) = __halves2half2(__float2half_rn(acc[0] * t_inv_scale), __float2half_rn(acc[1] * t_inv_scale));
            *reinterpret_cast<__half2*>(U_base + r0 * 128 + c1_o) = __halves2half2(__float2half_rn(acc[4] * t_inv_scale), __float2half_rn(acc[5] * t_inv_scale));
            *reinterpret_cast<__half2*>(U_base + r1 * 128 + c0_o) = __halves2half2(__float2half_rn(acc[2] * t_inv_scale), __float2half_rn(acc[3] * t_inv_scale));
            *reinterpret_cast<__half2*>(U_base + r1 * 128 + c1_o) = __halves2half2(__float2half_rn(acc[6] * t_inv_scale), __float2half_rn(acc[7] * t_inv_scale));
        }
    }
#else
    (void) conv_out; (void) log_gate; (void) beta; (void) buf_W; (void) buf_U;
    (void) buf_K_dec_T; (void) buf_M; (void) buf_L; (void) buf_gamma_end;
    (void) conv_channels; (void) h_k; (void) h_v; (void) T;
#endif
}

// Stage 2: Inter-chunk state recurrence & output via Volta PTX HMMA.884.
// State layout (Strata contract): [S=128][HV][S=128], i.e. k_row * h_v * 128 + head * 128 + v_col.
// Grid: dim3(h_v, 2), Block: 256 (8 warps)
__global__ void __launch_bounds__(256, 2)
k_gdn_chunk64_state_recur(float* __restrict__ state,
                          const float* __restrict__ conv_out,
                          const __half* __restrict__ buf_W,
                          const __half* __restrict__ buf_U,
                          const __half* __restrict__ buf_K_dec_T, // [n_chunks, h_v, 128_k, 64_t]
                          const __half* __restrict__ buf_M,
                          const float* __restrict__ buf_L,
                          const float* __restrict__ buf_gamma_end,
                          float* __restrict__ output,
                          int conv_channels, int h_k, int h_v, int T, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int head     = blockIdx.x;
    const int c_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qk_head  = head % h_k; // Strata contract: qh = vh % HK
    const int n_chunks = (T + 63) / 64;

    const int qa_row = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 3);
    const int kb_row = ((lane & 16) >> 2) + (lane & 8) + (lane & 3);
    const int acc_r0 = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 1);
    const int acc_r1 = acc_r0 + 2;
    const int acc_c0 = (lane & 8) + (lane & 2);
    const int acc_c1 = acc_c0 + 4;

    const int wm_s      = warp >> 1;
    const int wn_s_base = (warp & 1) * 4;
    const int tm_o      = warp >> 1;
    const int tn_o_base = (warp & 1) * 2;

    constexpr int LD128 = 136;
    constexpr int LD64  = 72;
    __shared__ __align__(16) __half sh_S[64 * LD128];   // 17,408 B
    __shared__ __align__(16) __half sh_D_T[64 * LD64];  //  9,216 B
    __shared__ __align__(16) union {
        __half x128[64 * LD128];                        // 17,408 B
        __half kt[128 * LD64];                          // 18,432 B
        __half m64[64 * LD64];                          //  9,216 B
    } sh_u;
    __shared__ float sh_expL[64];

    // Load initial FP32 state from Strata layout [S=128][HV][S=128] into register-resident s_acc[4][8].
    // s_acc stores S^T[v_local, k_row] = state[k_row * (h_v * 128) + head * 128 + (c_base + v_local)].
    const size_t stride_k = (size_t) h_v * 128;
    float* st_head = state + (size_t) head * 128 + c_base;
    float s_acc[4][8];
    {
        const int r0 = wm_s * 16 + acc_r0; // v_local in 0..63
        const int r1 = wm_s * 16 + acc_r1; // v_local in 0..63
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int c0 = (wn_s_base + kt) * 16 + acc_c0; // k_row in 0..127
            const int c1 = (wn_s_base + kt) * 16 + acc_c1; // k_row in 0..127
            s_acc[kt][0] = st_head[(size_t) (c0 + 0) * stride_k + r0];
            s_acc[kt][1] = st_head[(size_t) (c0 + 1) * stride_k + r0];
            s_acc[kt][4] = st_head[(size_t) (c1 + 0) * stride_k + r0];
            s_acc[kt][5] = st_head[(size_t) (c1 + 1) * stride_k + r0];
            s_acc[kt][2] = st_head[(size_t) (c0 + 0) * stride_k + r1];
            s_acc[kt][3] = st_head[(size_t) (c0 + 1) * stride_k + r1];
            s_acc[kt][6] = st_head[(size_t) (c1 + 0) * stride_k + r1];
            s_acc[kt][7] = st_head[(size_t) (c1 + 1) * stride_k + r1];
        }
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int    t0           = ch * 64;
        const int    len          = min(64, T - t0);
        const size_t chunk_off128 = ((size_t) ch * h_v + head) * 64 * 128;
        const size_t chunk_off64  = ((size_t) ch * h_v + head) * 64 * 64;

        // 1. Store FP32 s_acc -> sh_S + load W -> sh_u.x128 + precompute sh_expL[64]
        {
            const int r0 = wm_s * 16 + acc_r0;
            const int r1 = wm_s * 16 + acc_r1;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int c0 = (wn_s_base + kt) * 16 + acc_c0;
                const int c1 = (wn_s_base + kt) * 16 + acc_c1;
                *reinterpret_cast<__half2*>(sh_S + r0 * LD128 + c0) = __halves2half2(__float2half_rn(s_acc[kt][0]), __float2half_rn(s_acc[kt][1]));
                *reinterpret_cast<__half2*>(sh_S + r0 * LD128 + c1) = __halves2half2(__float2half_rn(s_acc[kt][4]), __float2half_rn(s_acc[kt][5]));
                *reinterpret_cast<__half2*>(sh_S + r1 * LD128 + c0) = __halves2half2(__float2half_rn(s_acc[kt][2]), __float2half_rn(s_acc[kt][3]));
                *reinterpret_cast<__half2*>(sh_S + r1 * LD128 + c1) = __halves2half2(__float2half_rn(s_acc[kt][6]), __float2half_rn(s_acc[kt][7]));
            }
        }
        const __half* W_src = buf_W + chunk_off128;
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            const int r  = idx >> 4;
            const int c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(sh_u.x128 + r * LD128 + c8) = __ldg(reinterpret_cast<const uint4*>(W_src + r * 128 + c8));
        }
        if (tid < 64) sh_expL[tid] = __expf(__ldg(buf_L + ((size_t) ch * h_v + head) * 64 + tid));
        __syncthreads();

        // 2. D = U - W @ sh_S^T -> sh_D_T[64_v, 64_t]
        {
            const __half* U_src = buf_U + chunk_off128;
            const int   r0    = tm_o * 16 + acc_r0;
            const int   r1    = tm_o * 16 + acc_r1;
            const float m0_ok = (r0 < len) ? 1.0f : 0.0f;
            const float m1_ok = (r1 < len) ? 1.0f : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int tn = tn_o_base + dt;
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                hmma_16x16_gemm(acc, sh_u.x128 + (tm_o * 16 + qa_row) * LD128, LD128, sh_S + (tn * 16 + kb_row) * LD128, LD128, 128);
                const int v0 = tn * 16 + acc_c0;
                const int v1 = tn * 16 + acc_c1;
                const float2 fu00 = __half22float2(__ldg(reinterpret_cast<const __half2*>(U_src + r0 * 128 + c_base + v0)));
                const float2 fu01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(U_src + r0 * 128 + c_base + v1)));
                const float2 fu10 = __half22float2(__ldg(reinterpret_cast<const __half2*>(U_src + r1 * 128 + c_base + v0)));
                const float2 fu11 = __half22float2(__ldg(reinterpret_cast<const __half2*>(U_src + r1 * 128 + c_base + v1)));
                sh_D_T[(v0 + 0) * LD64 + r0] = __float2half_rn((fu00.x - acc[0]) * m0_ok);
                sh_D_T[(v0 + 1) * LD64 + r0] = __float2half_rn((fu00.y - acc[1]) * m0_ok);
                sh_D_T[(v1 + 0) * LD64 + r0] = __float2half_rn((fu01.x - acc[4]) * m0_ok);
                sh_D_T[(v1 + 1) * LD64 + r0] = __float2half_rn((fu01.y - acc[5]) * m0_ok);
                sh_D_T[(v0 + 0) * LD64 + r1] = __float2half_rn((fu10.x - acc[2]) * m1_ok);
                sh_D_T[(v0 + 1) * LD64 + r1] = __float2half_rn((fu10.y - acc[3]) * m1_ok);
                sh_D_T[(v1 + 0) * LD64 + r1] = __float2half_rn((fu11.x - acc[6]) * m1_ok);
                sh_D_T[(v1 + 1) * LD64 + r1] = __float2half_rn((fu11.y - acc[7]) * m1_ok);
            }
        }
        __syncthreads();

        // 3. Load Q_dec -> sh_u.x128, compute O_inter = Q_dec @ sh_S^T
        for (int idx = tid; idx < 64 * 32; idx += 256) {
            const int r  = idx >> 5;
            const int c4 = idx & 31;
            if (r < len) {
                const float* row = conv_out + (size_t) (t0 + r) * conv_channels + qk_head * 128;
                const float4 qv  = __ldg(reinterpret_cast<const float4*>(row) + c4);
                const float  qd  = sh_expL[r];
                *reinterpret_cast<__half2*>(sh_u.x128 + r * LD128 + c4 * 4)     = __halves2half2(__float2half_rn(qv.x * qd), __float2half_rn(qv.y * qd));
                *reinterpret_cast<__half2*>(sh_u.x128 + r * LD128 + c4 * 4 + 2) = __halves2half2(__float2half_rn(qv.z * qd), __float2half_rn(qv.w * qd));
            } else {
                *reinterpret_cast<uint2*>(sh_u.x128 + r * LD128 + c4 * 4) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        float o_acc[2][8];
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] = 0.0f;
            const int tn = tn_o_base + dt;
            hmma_16x16_gemm(o_acc[dt], sh_u.x128 + (tm_o * 16 + qa_row) * LD128, LD128, sh_S + (tn * 16 + kb_row) * LD128, LD128, 128);
        }
        __syncthreads();

        // 4. Load M -> sh_u.m64, accumulate O_intra = M @ sh_D_T^T, write output y[t, head, v]
        const __half* M_src = buf_M + chunk_off64;
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            const int r  = idx >> 3;
            const int c8 = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(sh_u.m64 + r * LD64 + c8) = __ldg(reinterpret_cast<const uint4*>(M_src + r * 64 + c8));
        }
        __syncthreads();

        {
            const int r0 = tm_o * 16 + acc_r0;
            const int r1 = tm_o * 16 + acc_r1;
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int tn = tn_o_base + dt;
                hmma_16x16_gemm(o_acc[dt], sh_u.m64 + (tm_o * 16 + qa_row) * LD64, LD64, sh_D_T + (tn * 16 + kb_row) * LD64, LD64, 64);
                const int v0 = c_base + tn * 16 + acc_c0;
                const int v1 = c_base + tn * 16 + acc_c1;
                if (r0 < len) {
                    float* oh = output + ((size_t) (t0 + r0) * h_v + head) * 128;
                    *reinterpret_cast<float2*>(oh + v0) = make_float2(o_acc[dt][0] * scale, o_acc[dt][1] * scale);
                    *reinterpret_cast<float2*>(oh + v1) = make_float2(o_acc[dt][4] * scale, o_acc[dt][5] * scale);
                }
                if (r1 < len) {
                    float* oh = output + ((size_t) (t0 + r1) * h_v + head) * 128;
                    *reinterpret_cast<float2*>(oh + v0) = make_float2(o_acc[dt][2] * scale, o_acc[dt][3] * scale);
                    *reinterpret_cast<float2*>(oh + v1) = make_float2(o_acc[dt][6] * scale, o_acc[dt][7] * scale);
                }
            }
        }
        __syncthreads();

        // 5. Update FP32 state in registers using 128-bit uint4 coalesced loads of pre-transposed buf_K_dec_T
        const float g_end = __ldg(buf_gamma_end + (size_t) ch * h_v + head);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_acc[kt][i] *= g_end;
        }
        const __half* KT_src = buf_K_dec_T + chunk_off128;
        for (int idx = tid; idx < 128 * 8; idx += 256) {
            const int r  = idx >> 3;        // 0..127 (k-dim)
            const int c8 = (idx & 7) * 8;   // 0..56 (time)
            *reinterpret_cast<uint4*>(sh_u.kt + r * LD64 + c8) = __ldg(reinterpret_cast<const uint4*>(KT_src + r * 64 + c8));
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kn = wn_s_base + kt;
            hmma_16x16_gemm(s_acc[kt], sh_D_T + (wm_s * 16 + qa_row) * LD64, LD64, sh_u.kt + (kn * 16 + kb_row) * LD64, LD64, 64);
        }
        __syncthreads();
    }

    // Write final FP32 state back to Strata layout [S=128][HV][S=128] once per super-block
    {
        const int r0 = wm_s * 16 + acc_r0;
        const int r1 = wm_s * 16 + acc_r1;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int c0 = (wn_s_base + kt) * 16 + acc_c0;
            const int c1 = (wn_s_base + kt) * 16 + acc_c1;
            st_head[(size_t) (c0 + 0) * stride_k + r0] = s_acc[kt][0];
            st_head[(size_t) (c0 + 1) * stride_k + r0] = s_acc[kt][1];
            st_head[(size_t) (c1 + 0) * stride_k + r0] = s_acc[kt][4];
            st_head[(size_t) (c1 + 1) * stride_k + r0] = s_acc[kt][5];
            st_head[(size_t) (c0 + 0) * stride_k + r1] = s_acc[kt][2];
            st_head[(size_t) (c0 + 1) * stride_k + r1] = s_acc[kt][3];
            st_head[(size_t) (c1 + 0) * stride_k + r1] = s_acc[kt][6];
            st_head[(size_t) (c1 + 1) * stride_k + r1] = s_acc[kt][7];
        }
    }
#else
    (void) state; (void) conv_out; (void) buf_W; (void) buf_U; (void) buf_K_dec_T;
    (void) buf_M; (void) buf_L; (void) buf_gamma_end; (void) output;
    (void) conv_channels; (void) h_k; (void) h_v; (void) T; (void) scale;
#endif
}

// Runtime check: true only on Volta (compute capability 7.0), cached per device.
inline bool is_sm70() {
    static int cached[64] = {}; // 0: unknown, 1: cc 7.0, 2: other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (cached[dev] == 0) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        major == 7 && minor == 0;
        if (!ok) cudaGetLastError();
        cached[dev] = ok ? 1 : 2;
    }
    return cached[dev] == 1;
}

struct ScratchView {
    __half* buf_W;
    __half* buf_U;
    __half* buf_K_dec_T;
    __half* buf_M;
    float*  buf_L;
    float*  buf_gamma_end;
    int     sb_chunks;
};

inline size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

// Per-device reusable super-block scratch, strictly bounded by kMaxScratchBytes (<= 48 MiB).
inline bool get_scratch(int h_v, ScratchView& out) {
    static unsigned char* bufs[64] = {};
    static size_t         caps[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || h_v <= 0) {
        cudaGetLastError();
        return false;
    }

    constexpr size_t kPerSlotBytes =
        (64 * 128 + 64 * 128 + 128 * 64 + 64 * 64) * sizeof(__half) + (64 + 1) * sizeof(float); // 57,604 B
    const size_t per_chunk_bytes = (size_t) h_v * kPerSlotBytes + 128u; // margin for 16B alignments
    const int    max_chunks_vram = std::max(1, (int) (kMaxScratchBytes / per_chunk_bytes));
    const int    sb_chunks       = std::min(kMaxSbTokens / kChunkSize, max_chunks_vram);

    const size_t n_slot  = (size_t) sb_chunks * (size_t) h_v;
    const size_t bytes_W = align16(n_slot * 64 * 128 * sizeof(__half));
    const size_t bytes_U = align16(n_slot * 64 * 128 * sizeof(__half));
    const size_t bytes_K = align16(n_slot * 128 * 64 * sizeof(__half));
    const size_t bytes_M = align16(n_slot * 64 * 64 * sizeof(__half));
    const size_t bytes_L = align16(n_slot * 64 * sizeof(float));
    const size_t bytes_G = align16(n_slot * sizeof(float));
    const size_t total   = bytes_W + bytes_U + bytes_K + bytes_M + bytes_L + bytes_G;

    if (bufs[dev] == nullptr || caps[dev] < total) {
        if (bufs[dev] != nullptr) {
            cudaFree(bufs[dev]);
            bufs[dev] = nullptr;
            caps[dev] = 0;
        }
        if (cudaMalloc((void**) &bufs[dev], total) != cudaSuccess) {
            cudaGetLastError();
            bufs[dev] = nullptr;
            caps[dev] = 0;
            return false;
        }
        caps[dev] = total;
    }

    unsigned char* p = bufs[dev];
    out.buf_W         = reinterpret_cast<__half*>(p); p += bytes_W;
    out.buf_U         = reinterpret_cast<__half*>(p); p += bytes_U;
    out.buf_K_dec_T   = reinterpret_cast<__half*>(p); p += bytes_K;
    out.buf_M         = reinterpret_cast<__half*>(p); p += bytes_M;
    out.buf_L         = reinterpret_cast<float*>(p);  p += bytes_L;
    out.buf_gamma_end = reinterpret_cast<float*>(p);
    out.sb_chunks     = sb_chunks;
    return true;
}

// Host entry point matching Strata's prefill GDN recurrence buffers.
// Returns true if executed; returns false BEFORE touching `state` if ineligible or setup fails.
inline bool run(float* state,
                const float* h,
                const float* gate,
                const float* beta,
                float* y,
                int conv_channels,
                int h_k,
                int h_v,
                int D,
                int64_t T,
                cudaStream_t stream) {
    if (D != kHeadDim || T < kChunkSize || h_k <= 0 || h_v <= 0 || !is_sm70()) return false;

    static bool smem_attr_set[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (!smem_attr_set[dev]) {
        if (cudaFuncSetAttribute(k_gdn_chunk64_wy_prep,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) kPrepSmemBytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        smem_attr_set[dev] = true;
    }

    ScratchView sc{};
    if (!get_scratch(h_v, sc)) return false;

    const int64_t sb_tokens = (int64_t) sc.sb_chunks * kChunkSize;
    const float   scale     = 1.0f / std::sqrt((float) kHeadDim); // rsqrt(128)

    for (int64_t t0 = 0; t0 < T; t0 += sb_tokens) {
        const int cur_T    = (int) std::min<int64_t>(sb_tokens, T - t0);
        const int n_chunks = (cur_T + kChunkSize - 1) / kChunkSize;

        const float* h_ptr    = h    + (size_t) t0 * (size_t) conv_channels;
        const float* gate_ptr = gate + (size_t) t0 * (size_t) h_v;
        const float* beta_ptr = beta + (size_t) t0 * (size_t) h_v;
        float*       y_ptr    = y    + (size_t) t0 * (size_t) h_v * (size_t) kHeadDim;

        k_gdn_chunk64_wy_prep<<<dim3((unsigned) h_v, (unsigned) n_chunks), 256, kPrepSmemBytes, stream>>>(
            h_ptr, gate_ptr, beta_ptr,
            sc.buf_W, sc.buf_U, sc.buf_K_dec_T, sc.buf_M, sc.buf_L, sc.buf_gamma_end,
            conv_channels, h_k, h_v, cur_T);

        k_gdn_chunk64_state_recur<<<dim3((unsigned) h_v, 2), 256, 0, stream>>>(
            state, h_ptr,
            sc.buf_W, sc.buf_U, sc.buf_K_dec_T, sc.buf_M, sc.buf_L, sc.buf_gamma_end,
            y_ptr,
            conv_channels, h_k, h_v, cur_T, scale);
    }
    return true;
}

}  // namespace strata::prefill::gdn_chunk_v70

#endif  // !defined(__HIPCC__)
