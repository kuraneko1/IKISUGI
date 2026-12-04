// src/kernels/cuda/q8_sm60.cuh - a Q8_0 decode GEMV for Pascal GP100 (compute capability 6.0), opt-in with
// STRATA_Q8_SM60=1.  Included by native_mmvq.cu, and by a standalone parity/speed check, so both run this code.
//
// Reads the packed planes of STRATA_Q8_PACKED (the SAME int8 values row-major, n_in bytes per row, then one fp16 scale
// per 32 of them) for every Q8_0 dense matrix and the head, whatever their shape.  Why the packed kernel above is slow
// on a GP100 die (measured on PH402, 1050 MHz: ~137 GB/s for the dense projections, ~160 for the head, against
// 220-270 for this layout): one workgroup per row, eight bytes per thread per pass and a __syncthreads() per row - a
// 2560-wide row is 80 blocks, so the reduction costs more than the row - and the window's activations read as single
// ints, because a q8_1 block is 36 bytes and its values start at byte 4.
//
// Here:
//   * a workgroup first copies the window's activations into shared memory as an int8 plane per column and a float
//     scale per 32 (once; the workgroup then loops over rows), so every activation read is a 16-byte shared load;
//   * TPR threads own a row (a whole warp for n_in >= 2048, a half or a quarter for narrower rows) and read its
//     weights 16 bytes at a time through the read-only cache; the dot of 4 ints is STRATA_DP4A (vmad on sm_60);
//   * the sum is a shuffle within those TPR lanes - no shared memory, no barrier per row.
// The per-32 products are added in another order than the exact kernels', so outputs are not bitwise theirs (float
// rounding only; the int8 dots are exact).
#pragma once

namespace q8sm60 {

constexpr int THREADS = 256;
constexpr std::size_t MAX_SMEM = 48 * 1024;   // a Pascal workgroup's static + dynamic limit
constexpr int MAX_COLS = 8;                        // columns of one launch (a window of 9..16 rows runs in passes)

inline std::size_t smem_bytes(int ncols, int n_in) {
    return std::size_t(ncols) * std::size_t(n_in) + std::size_t(ncols) * std::size_t(n_in / 32) * sizeof(float);
}

template<int NCOLS, int TPR>
__launch_bounds__(THREADS)
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);                         // [NCOLS][n_in]
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);       // [NCOLS][n_in / 32]
    const int nb = n_in / 32;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {               // column j = b / nb, block b % nb
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int nch = n_in / 16;                                                   // 16-byte chunks, two per block
    const int groups = (n_out + RPB - 1) / RPB;
    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        if (row < n_out) {
            const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
            const half* d = dpl + std::size_t(row) * nb;
            for (int c = lane; c < nch; c += TPR) {
                const int4 wv = __ldg(w + c);
                const float dw = __half2float(d[c >> 1]);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
                    int s = STRATA_DP4A(wv.x, xv.x, 0);
                    s = STRATA_DP4A(wv.y, xv.y, s);
                    s = STRATA_DP4A(wv.z, xv.z, s);
                    s = STRATA_DP4A(wv.w, xv.w, s);
                    acc[j] += dw * sd[j * nb + (c >> 1)] * float(s);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {                                       // every lane takes part, row or not
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// One workgroup per SM would leave too few rows in flight on a 48-SM die; four per SM is what the shapes of
// Qwen3.8-Flash-Next measured best (STRATA_Q8_SM60_BPS overrides it).
inline int blocks_per_sm() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8_SM60_BPS");
        const int n = e ? std::atoi(e) : 0;
        return n > 0 ? n : 4;
    }();
    return v;
}

inline int sm_count() {
    int dev = 0, n = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return 48;
    return n > 0 ? n : 48;
}

template<int NCOLS, int TPR>
void launch_one(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    constexpr int RPB = THREADS / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (std::min)(groups, sm_count() * blocks_per_sm());
    kernel<NCOLS, TPR><<<unsigned(grid), THREADS, smem_bytes(NCOLS, n_in), s>>>(qs, d, x, y, n_in, n_out);
}

template<int NCOLS>
void launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in >= 2048) launch_one<NCOLS, 32>(qs, d, x, y, n_in, n_out, s);
    else if (n_in >= 1024) launch_one<NCOLS, 16>(qs, d, x, y, n_in, n_out, s);
    else launch_one<NCOLS, 8>(qs, d, x, y, n_in, n_out, s);
}

// false: a shape this kernel does not take (the caller runs its usual kernel)
inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
    if (n_in % 32 != 0 || n_in < 128 || ncols < 1 || ncols > MAX_COLS || smem_bytes(ncols, n_in) > MAX_SMEM) return false;
    switch (ncols) {
        case 1: launch_cols<1>(qs, d, x, y, n_in, n_out, s); break;
        case 2: launch_cols<2>(qs, d, x, y, n_in, n_out, s); break;
        case 3: launch_cols<3>(qs, d, x, y, n_in, n_out, s); break;
        case 4: launch_cols<4>(qs, d, x, y, n_in, n_out, s); break;
        case 5: launch_cols<5>(qs, d, x, y, n_in, n_out, s); break;
        case 6: launch_cols<6>(qs, d, x, y, n_in, n_out, s); break;
        case 7: launch_cols<7>(qs, d, x, y, n_in, n_out, s); break;
        default: launch_cols<8>(qs, d, x, y, n_in, n_out, s); break;
    }
    return true;
}

// GGUF Q8_0 blocks (34 bytes, 2-byte aligned) -> the packed planes, on the device (the head's 0.6 GiB stays off the host)
__global__ void pack_kernel(const Q80Block* __restrict__ blocks, int8_t* __restrict__ qs, half* __restrict__ d,
                            std::size_t count) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const Q80Block& src = blocks[b];
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src.qs);
    uint16_t* out = reinterpret_cast<uint16_t*>(qs + b * 32);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = in[i];
    d[b] = src.d;
}

} // namespace q8sm60

// Volta (sm_70: 80 SMs, native __dp4a, 96 KB dynamic SMEM) 32B-block Q8_0 decode GEMV kernel.
// Reuses the exact same q8sm60 packed planes (qs: [n_out][n_in] int8, d: [n_out][n_in/32] half):
//   * 32B (1 Q8_0 block = int4 x 2) per lane per iteration: loads dw once, runs 8x __dp4a into one int32 sumi,
//     and executes one dw * xd * float(sumi) FMA per block (halving d/sd loads and I2F/FMUL/FFMA, 2x weight MLP).
//   * T=1 bypasses SMEM (USE_SMEM=false), reading Q81Block directly via __ldg with zero SMEM copy / barrier / occupancy hit.
//   * T=2..8 uses a bank-conflict-free SoA SMEM layout (sx0[NCOLS][nb], sx1[NCOLS][nb] as int4 + sd[NCOLS][nb] as float)
//     with 96 KB dynamic SMEM configured once per device, keeping 2+ blocks/SM even at n_in=4096, T>=5.
//   * Shape-tuned TPR / THREADS / ROWS_PER_GROUP (TPR=8 for n_in<=512; TPR=16, THREADS=64 for n_in>=2048, n_out<=1024;
//     TPR=32, THREADS=128 with ROWS_PER_GROUP=2 for n_in>=2048, n_out>=4096, T<=4).
namespace q8sm70 {

constexpr std::size_t MAX_SMEM = 96 * 1024;   // 98304 bytes: Volta dynamic SMEM limit
constexpr int MAX_COLS = 8;

inline std::size_t smem_bytes(int ncols, int n_in) {
    const std::size_t nb = std::size_t(n_in / 32);
    return std::size_t(ncols) * nb * (2 * sizeof(int4) + sizeof(float));
}

template<int NCOLS, int TPR, int THREADS, int ROWS_PER_GROUP, bool USE_SMEM>
__launch_bounds__(THREADS, THREADS == 128 ? 8 : 4)
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                       const Q81Block* __restrict__ x, float* __restrict__ y,
                       int n_in, int n_out) {
    const int nb = n_in / 32;
    int4* sx0 = nullptr;
    int4* sx1 = nullptr;
    float* sd = nullptr;
    if constexpr (USE_SMEM) {
        extern __shared__ int4 q8sm70_smem[];
        // Split each 32B block into two 16B planes so consecutive lanes (b = lane + k*TPR) hit distinct 4-bank
        // slices on LDS.128 / STS.128 with zero bank conflicts and zero padding overhead.
        sx0 = q8sm70_smem;                                                // [NCOLS][nb]
        sx1 = sx0 + std::size_t(NCOLS) * nb;                              // [NCOLS][nb]
        sd  = reinterpret_cast<float*>(sx1 + std::size_t(NCOLS) * nb);    // [NCOLS][nb]
        for (int idx = int(threadIdx.x); idx < NCOLS * nb; idx += THREADS) {
            const Q81Block* xb = x + idx;
            const int* src = reinterpret_cast<const int*>(xb->qs);
            sx0[idx] = make_int4(__ldg(src + 0), __ldg(src + 1), __ldg(src + 2), __ldg(src + 3));
            sx1[idx] = make_int4(__ldg(src + 4), __ldg(src + 5), __ldg(src + 6), __ldg(src + 7));
            sd[idx]  = __low2float(__ldg(&xb->ds));
        }
        __syncthreads();
    }

    constexpr int GROUPS_PER_BLOCK = THREADS / TPR;
    constexpr int RPB = GROUPS_PER_BLOCK * ROWS_PER_GROUP;
    const int lane = int(threadIdx.x) % TPR;
    const int gloc = int(threadIdx.x) / TPR;
    const int total_blocks = (n_out + RPB - 1) / RPB;

    for (int g = int(blockIdx.x); g < total_blocks; g += int(gridDim.x)) {
        const int row_base = g * RPB + gloc * ROWS_PER_GROUP;
        float acc[ROWS_PER_GROUP][NCOLS];
#pragma unroll
        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[r][j] = 0.0f;
        }

        if (row_base + ROWS_PER_GROUP <= n_out) {
            const int4* w_ptr[ROWS_PER_GROUP];
            const half* d_ptr[ROWS_PER_GROUP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                const int row = row_base + r;
                w_ptr[r] = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
                d_ptr[r] = dpl + std::size_t(row) * nb;
            }

#pragma unroll 2
            for (int b = lane; b < nb; b += TPR) {
                int4 w0[ROWS_PER_GROUP], w1[ROWS_PER_GROUP];
                float dw[ROWS_PER_GROUP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    w0[r] = __ldg(w_ptr[r] + b * 2);
                    w1[r] = __ldg(w_ptr[r] + b * 2 + 1);
                    dw[r] = __half2float(__ldg(d_ptr[r] + b));
                }

                if constexpr (USE_SMEM) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const std::size_t xidx = std::size_t(j) * nb + b;
                        const int4 xv0 = sx0[xidx];
                        const int4 xv1 = sx1[xidx];
                        const float xd = sd[xidx];
#pragma unroll
                        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                            int sumi = STRATA_DP4A(w0[r].x, xv0.x, 0);
                            sumi = STRATA_DP4A(w0[r].y, xv0.y, sumi);
                            sumi = STRATA_DP4A(w0[r].z, xv0.z, sumi);
                            sumi = STRATA_DP4A(w0[r].w, xv0.w, sumi);
                            sumi = STRATA_DP4A(w1[r].x, xv1.x, sumi);
                            sumi = STRATA_DP4A(w1[r].y, xv1.y, sumi);
                            sumi = STRATA_DP4A(w1[r].z, xv1.z, sumi);
                            sumi = STRATA_DP4A(w1[r].w, xv1.w, sumi);
                            acc[r][j] += dw[r] * xd * float(sumi);
                        }
                    }
                } else {
                    // T=1 SMEM bypass: Q81Block::qs is 4-byte aligned (36-byte stride, offset 4), so load 8x int32 via __ldg.
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const Q81Block* xb = x + std::size_t(j) * nb + b;
                        const int* xq = reinterpret_cast<const int*>(xb->qs);
                        const int x0 = __ldg(xq + 0);
                        const int x1 = __ldg(xq + 1);
                        const int x2 = __ldg(xq + 2);
                        const int x3 = __ldg(xq + 3);
                        const int x4 = __ldg(xq + 4);
                        const int x5 = __ldg(xq + 5);
                        const int x6 = __ldg(xq + 6);
                        const int x7 = __ldg(xq + 7);
                        const float xd = __low2float(__ldg(&xb->ds));
#pragma unroll
                        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                            int sumi = STRATA_DP4A(w0[r].x, x0, 0);
                            sumi = STRATA_DP4A(w0[r].y, x1, sumi);
                            sumi = STRATA_DP4A(w0[r].z, x2, sumi);
                            sumi = STRATA_DP4A(w0[r].w, x3, sumi);
                            sumi = STRATA_DP4A(w1[r].x, x4, sumi);
                            sumi = STRATA_DP4A(w1[r].y, x5, sumi);
                            sumi = STRATA_DP4A(w1[r].z, x6, sumi);
                            sumi = STRATA_DP4A(w1[r].w, x7, sumi);
                            acc[r][j] += dw[r] * xd * float(sumi);
                        }
                    }
                }
            }
        } else if constexpr (ROWS_PER_GROUP > 1) {
            if (row_base < n_out) {
                const int4* w_ptr[ROWS_PER_GROUP];
                const half* d_ptr[ROWS_PER_GROUP];
                bool valid[ROWS_PER_GROUP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    const int row = row_base + r;
                    valid[r] = (row < n_out);
                    const int safe_row = valid[r] ? row : 0;
                    w_ptr[r] = reinterpret_cast<const int4*>(qs + std::size_t(safe_row) * n_in);
                    d_ptr[r] = dpl + std::size_t(safe_row) * nb;
                }

#pragma unroll 1
                for (int b = lane; b < nb; b += TPR) {
                    int4 w0[ROWS_PER_GROUP], w1[ROWS_PER_GROUP];
                    float dw[ROWS_PER_GROUP];
#pragma unroll
                    for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                        if (r == 0 || valid[r]) {
                            w0[r] = __ldg(w_ptr[r] + b * 2);
                            w1[r] = __ldg(w_ptr[r] + b * 2 + 1);
                            dw[r] = __half2float(__ldg(d_ptr[r] + b));
                        }
                    }

                    if constexpr (USE_SMEM) {
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const std::size_t xidx = std::size_t(j) * nb + b;
                            const int4 xv0 = sx0[xidx];
                            const int4 xv1 = sx1[xidx];
                            const float xd = sd[xidx];
#pragma unroll
                            for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                                if (r == 0 || valid[r]) {
                                    int sumi = STRATA_DP4A(w0[r].x, xv0.x, 0);
                                    sumi = STRATA_DP4A(w0[r].y, xv0.y, sumi);
                                    sumi = STRATA_DP4A(w0[r].z, xv0.z, sumi);
                                    sumi = STRATA_DP4A(w0[r].w, xv0.w, sumi);
                                    sumi = STRATA_DP4A(w1[r].x, xv1.x, sumi);
                                    sumi = STRATA_DP4A(w1[r].y, xv1.y, sumi);
                                    sumi = STRATA_DP4A(w1[r].z, xv1.z, sumi);
                                    sumi = STRATA_DP4A(w1[r].w, xv1.w, sumi);
                                    acc[r][j] += dw[r] * xd * float(sumi);
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const Q81Block* xb = x + std::size_t(j) * nb + b;
                            const int* xq = reinterpret_cast<const int*>(xb->qs);
                            const int x0 = __ldg(xq + 0);
                            const int x1 = __ldg(xq + 1);
                            const int x2 = __ldg(xq + 2);
                            const int x3 = __ldg(xq + 3);
                            const int x4 = __ldg(xq + 4);
                            const int x5 = __ldg(xq + 5);
                            const int x6 = __ldg(xq + 6);
                            const int x7 = __ldg(xq + 7);
                            const float xd = __low2float(__ldg(&xb->ds));
#pragma unroll
                            for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                                if (r == 0 || valid[r]) {
                                    int sumi = STRATA_DP4A(w0[r].x, x0, 0);
                                    sumi = STRATA_DP4A(w0[r].y, x1, sumi);
                                    sumi = STRATA_DP4A(w0[r].z, x2, sumi);
                                    sumi = STRATA_DP4A(w0[r].w, x3, sumi);
                                    sumi = STRATA_DP4A(w1[r].x, x4, sumi);
                                    sumi = STRATA_DP4A(w1[r].y, x5, sumi);
                                    sumi = STRATA_DP4A(w1[r].z, x6, sumi);
                                    sumi = STRATA_DP4A(w1[r].w, x7, sumi);
                                    acc[r][j] += dw[r] * xd * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
            const int row = row_base + r;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                float v = acc[r][j];
#pragma unroll
                for (int o = TPR / 2; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
                }
                if (lane == 0 && row < n_out) {
                    y[std::size_t(j) * n_out + row] = v;
                }
            }
        }
    }
}

inline int blocks_per_sm_override() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8_SM70_BPS");
        const int n = e ? std::atoi(e) : 0;
        return n > 0 ? n : 0;
    }();
    return v;
}

inline int sm_count() {
    static int cached[16];   // 0 = unknown
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 80;
    if (dev >= 0 && dev < 16 && cached[dev] > 0) return cached[dev];
    int n = 0;
    if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) n = 80;
    if (dev >= 0 && dev < 16) cached[dev] = n;
    return n;
}

template<int NCOLS, int TPR, int THREADS, int ROWS_PER_GROUP, bool USE_SMEM>
inline bool ensure_smem_96k() {
    static uint64_t configured_mask = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const bool trackable = (dev >= 0 && dev < 64);
    if (trackable && (configured_mask & (1ULL << dev))) return true;
    const cudaError_t err = cudaFuncSetAttribute(
        kernel<NCOLS, TPR, THREADS, ROWS_PER_GROUP, USE_SMEM>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, int(MAX_SMEM));
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (trackable) configured_mask |= (1ULL << dev);
    return true;
}

template<int NCOLS, int TPR, int THREADS, int ROWS_PER_GROUP, bool USE_SMEM>
inline bool launch_one(const int8_t* qs, const half* d, const Q81Block* x, float* y,
                       int n_in, int n_out, cudaStream_t s) {
    constexpr int RPB = (THREADS / TPR) * ROWS_PER_GROUP;
    const int total_blocks = (n_out + RPB - 1) / RPB;
    const std::size_t smem = USE_SMEM ? smem_bytes(NCOLS, n_in) : 0;
    if constexpr (USE_SMEM) {
        if (smem > MAX_SMEM) return false;
        if (smem > 48 * 1024) {
            if (!ensure_smem_96k<NCOLS, TPR, THREADS, ROWS_PER_GROUP, USE_SMEM>()) return false;
        }
    }
    int grid = total_blocks;
    const int ov = blocks_per_sm_override();
    if constexpr (USE_SMEM) {
        constexpr int TARGET_BPS = 1024 / THREADS;
        const int max_by_smem = smem > 0 ? int(MAX_SMEM / smem) : TARGET_BPS;
        const int default_bps = (std::max)(1, (std::min)(TARGET_BPS, max_by_smem));
        const int bps = ov > 0 ? ov : default_bps;
        grid = (std::min)(total_blocks, sm_count() * bps);
    } else if (ov > 0) {
        grid = (std::min)(total_blocks, sm_count() * ov);
    }
    kernel<NCOLS, TPR, THREADS, ROWS_PER_GROUP, USE_SMEM><<<unsigned(grid), THREADS, smem, s>>>(
        qs, d, x, y, n_in, n_out);
    return true;
}

template<int NCOLS>
inline bool launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y,
                        int n_in, int n_out, cudaStream_t s) {
    constexpr bool USE_SMEM = (NCOLS > 1);
    if (n_in <= 512) {
        return launch_one<NCOLS, 8, 128, 1, USE_SMEM>(qs, d, x, y, n_in, n_out, s);
    }
    if (n_in < 2048) {
        return launch_one<NCOLS, 16, 128, 1, USE_SMEM>(qs, d, x, y, n_in, n_out, s);
    }
    if (n_out <= 1024) {
        return launch_one<NCOLS, 16, 64, 1, USE_SMEM>(qs, d, x, y, n_in, n_out, s);
    }
    if (n_out >= 4096) {
        if constexpr (NCOLS <= 4) {
            return launch_one<NCOLS, 32, 128, 2, USE_SMEM>(qs, d, x, y, n_in, n_out, s);
        } else {
            return launch_one<NCOLS, 32, 128, 1, USE_SMEM>(qs, d, x, y, n_in, n_out, s);
        }
    }
    return launch_one<NCOLS, 32, 128, 1, USE_SMEM>(qs, d, x, y, n_in, n_out, s);
}

inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y,
                   int n_in, int n_out, int ncols, cudaStream_t s) {
    if (n_in % 32 != 0 || n_in < 128 || n_out <= 0 || ncols < 1 || ncols > MAX_COLS) return false;
    if (ncols > 1 && smem_bytes(ncols, n_in) > MAX_SMEM) return false;
    switch (ncols) {
        case 1: return launch_cols<1>(qs, d, x, y, n_in, n_out, s);
        case 2: return launch_cols<2>(qs, d, x, y, n_in, n_out, s);
        case 3: return launch_cols<3>(qs, d, x, y, n_in, n_out, s);
        case 4: return launch_cols<4>(qs, d, x, y, n_in, n_out, s);
        case 5: return launch_cols<5>(qs, d, x, y, n_in, n_out, s);
        case 6: return launch_cols<6>(qs, d, x, y, n_in, n_out, s);
        case 7: return launch_cols<7>(qs, d, x, y, n_in, n_out, s);
        default: return launch_cols<8>(qs, d, x, y, n_in, n_out, s);
    }
}

} // namespace q8sm70
