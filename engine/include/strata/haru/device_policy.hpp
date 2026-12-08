// include/strata/haru/device_policy.hpp - Runtime GPU capability & multi-GPU topology policy (SM70..SM120+).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::haru {

constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kUmaZeroCopyMinBytes = 96ULL * kGiB;       // e.g. DGX Spark GB10 128 GiB UMA
constexpr size_t kSingleGraphHighVramBytes = 80ULL * kGiB;  // e.g. RTX PRO 6000 96 GiB / H100 80 GiB
constexpr int kHaruTotalLmLayers = 48;

/// Query Linux `/proc/meminfo` `MemAvailable` in bytes (returns 0 on non-Linux or parse failure).
/// On UMA systems (e.g. DGX Spark GB10), `cudaMemGetInfo` under-reports free memory by subtracting reclaimable OS page cache.
inline size_t query_linux_mem_available_bytes() {
#if defined(__linux__)
    FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    char line[256];
    size_t avail_kib = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long v = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            avail_kib = static_cast<size_t>(v);
            break;
        }
    }
    std::fclose(fp);
    return avail_kib * 1024ULL;
#else
    return 0;
#endif
}

enum class DenseQuantPolicy {
    Q8_0,       // sm_70 (Volta), sm_80/sm_86 (Ampere)
    FP8_OR_Q8,  // sm_89 (Ada), sm_90 (Hopper), sm_100/sm_120/sm_121 (Blackwell)
};

inline const char* dense_quant_policy_name(DenseQuantPolicy p) {
    switch (p) {
        case DenseQuantPolicy::FP8_OR_Q8:
            return "FP8/Q8";
        case DenseQuantPolicy::Q8_0:
        default:
            return "Q8_0";
    }
}

struct GpuInfo {
    int device_id = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    size_t total_vram = 0;
    size_t free_vram = 0;
    size_t total_global_mem = 0;  // cudaDeviceProp::totalGlobalMem
    bool integrated = false;      // cudaDeviceProp::integrated != 0 (UMA / iGPU / GB10)
    bool unified_addressing = false;
    bool managed_memory = false;

    int sm_version() const { return sm_major * 10 + sm_minor; }
    size_t effective_mem_bytes() const { return total_global_mem > total_vram ? total_global_mem : total_vram; }
    bool has_native_bf16() const { return sm_major >= 8; }
    bool has_fp16_tensor_core() const { return sm_major >= 7; }
    bool has_native_fp8() const { return sm_version() >= 89; }  // Ada (SM89) / Hopper (SM90) / Blackwell (SM100/SM120+)
    bool has_native_fp4() const { return sm_major >= 10; }      // Blackwell (SM100/SM120/SM121)
    bool is_large_uma() const { return integrated && effective_mem_bytes() >= kUmaZeroCopyMinBytes; }
    bool is_high_vram_single_gpu() const { return !integrated && effective_mem_bytes() >= kSingleGraphHighVramBytes; }
};

struct ArchPolicy {
    DenseQuantPolicy dense_quant = DenseQuantPolicy::Q8_0;
    bool use_hot_cache = false;          // sm_70: Q8_0 Dense + Hot Cache
    bool use_uma_zero_copy = false;      // integrated && totalGlobalMem >= 96 GiB (48/48 layers zero-copy GPU)
    bool disable_cpu_offload = false;    // true when all 48/48 layers stay resident on GPU
    bool use_single_cuda_graph = false;  // single 48/48-layer CUDA Graph (PRO 6000 >= 80 GiB or large UMA)
    int recommended_gpu_layers = -1;     // 48 for full GPU placement, -1 for auto VRAM budget
    std::string profile_name;
};

inline ArchPolicy select_arch_policy(const GpuInfo& gpu) {
    ArchPolicy p;
    const int sm = gpu.sm_version();

    // 1. Architecture-specific Dense quantization & cache defaults
    if (sm >= 89) {
        // sm_89 (RTX 4090), sm_90 (H100), sm_120/sm_121 (RTX 5090 / PRO 6000 / GB10)
        p.dense_quant = DenseQuantPolicy::FP8_OR_Q8;
    } else if (sm == 86 || sm == 80) {
        // sm_86 (RTX 3090) / sm_80 (A100)
        p.dense_quant = DenseQuantPolicy::Q8_0;
    } else {
        // sm_70 (V100): Q8_0 Dense + Hot Cache
        p.dense_quant = DenseQuantPolicy::Q8_0;
        p.use_hot_cache = (sm <= 70);
    }

    // 2. Memory-topology overrides (UMA zero-copy vs high-VRAM single GPU vs standard discrete)
    if (gpu.is_large_uma()) {
        p.use_uma_zero_copy = true;
        p.disable_cpu_offload = true;
        p.use_single_cuda_graph = true;
        p.recommended_gpu_layers = kHaruTotalLmLayers;
        p.profile_name = "uma-zero-copy-48L";
    } else if (gpu.is_high_vram_single_gpu()) {
        p.disable_cpu_offload = true;
        p.use_single_cuda_graph = true;
        p.recommended_gpu_layers = kHaruTotalLmLayers;
        p.profile_name = (p.dense_quant == DenseQuantPolicy::FP8_OR_Q8) ? "high-vram-fp8-single-graph-48L"
                                                                        : "high-vram-q8-single-graph-48L";
    } else if (sm >= 120) {
        p.profile_name = "sm120-fp8-q8-dense";
    } else if (sm >= 89) {
        p.profile_name = "sm89-fp8-q8-dense";
    } else if (sm >= 86) {
        p.profile_name = "sm86-q8-dense";
    } else if (sm >= 80) {
        p.profile_name = "sm80-q8-dense";
    } else if (sm <= 70) {
        p.profile_name = "sm70-q8-hot-cache";
    } else {
        p.profile_name = "sm75-q8-dense";
    }

    return p;
}

inline std::string format_arch_policy(const ArchPolicy& p) {
    std::string s = p.profile_name + " [dense=" + dense_quant_policy_name(p.dense_quant);
    if (p.use_hot_cache) s += ", hot_cache=1";
    if (p.use_uma_zero_copy) s += ", uma_zero_copy=1";
    if (p.disable_cpu_offload) s += ", cpu_offload=0";
    if (p.use_single_cuda_graph) s += ", single_cuda_graph=1";
    if (p.recommended_gpu_layers > 0) s += ", gpu_layers=" + std::to_string(p.recommended_gpu_layers);
    s += "]";
    return s;
}

struct TopologyPlan {
    int main_device = 0;
    int peer_device = -1;
    bool peer_p2p = false;
    bool use_fp16_audio = true;  // true on SM70/SM75 (and fast portable default across SM70..SM120)
    bool use_fp16_kv = true;
    bool use_uma_zero_copy = false;
    bool disable_cpu_offload = false;
    bool use_single_cuda_graph = false;
    ArchPolicy policy;
    std::vector<GpuInfo> gpus;
};

inline bool probe_topology(int preferred_main, int preferred_peer, TopologyPlan& out, std::string& err) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        err = "no CUDA-capable GPU detected";
        return false;
    }
    out = TopologyPlan{};
    out.gpus.reserve(static_cast<size_t>(count));
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        size_t fr = 0, tot = 0;
        cudaSetDevice(d);
        cudaMemGetInfo(&fr, &tot);
        GpuInfo info;
        info.device_id = d;
        info.name = prop.name;
        info.sm_major = prop.major;
        info.sm_minor = prop.minor;
        info.total_vram = tot;
        info.free_vram = fr;
        info.total_global_mem = prop.totalGlobalMem;
        info.integrated = (prop.integrated != 0);
        info.unified_addressing = (prop.unifiedAddressing != 0);
        info.managed_memory = (prop.managedMemory != 0);
        if (info.integrated) {
            const size_t host_avail = query_linux_mem_available_bytes();
            if (host_avail > info.free_vram) info.free_vram = host_avail;
        }
        out.gpus.push_back(std::move(info));
    }
    if (out.gpus.empty()) {
        err = "failed to query any CUDA device properties";
        return false;
    }

    if (preferred_main >= 0 && preferred_main < count) {
        out.main_device = preferred_main;
    } else {
        // Pick the GPU with the most free VRAM.
        out.main_device = out.gpus[0].device_id;
        size_t best_free = out.gpus[0].free_vram;
        for (const auto& g : out.gpus) {
            if (g.free_vram > best_free) {
                best_free = g.free_vram;
                out.main_device = g.device_id;
            }
        }
    }

    if (preferred_peer >= 0 && preferred_peer < count && preferred_peer != out.main_device) {
        out.peer_device = preferred_peer;
    } else if (preferred_peer == -2 && count >= 2) {
        // Auto: prefer a peer with P2P access first.
        for (const auto& g : out.gpus) {
            if (g.device_id == out.main_device) continue;
            int can_p2p = 0;
            if (cudaDeviceCanAccessPeer(&can_p2p, out.main_device, g.device_id) == cudaSuccess && can_p2p) {
                out.peer_device = g.device_id;
                out.peer_p2p = true;
                break;
            }
        }
    }

    if (out.peer_device >= 0 && !out.peer_p2p) {
        int can_p2p = 0;
        if (cudaDeviceCanAccessPeer(&can_p2p, out.main_device, out.peer_device) == cudaSuccess && can_p2p) {
            out.peer_p2p = true;
        }
    }

    // Portable FP16 audio/head runs on Tensor Cores on SM70, SM75, SM80, SM86, SM89, SM90, SM120.
    out.use_fp16_audio = true;
    out.use_fp16_kv = true;

    // Resolve architecture & memory-topology policy for the selected main GPU.
    for (const auto& g : out.gpus) {
        if (g.device_id == out.main_device) {
            out.policy = select_arch_policy(g);
            out.use_uma_zero_copy = out.policy.use_uma_zero_copy;
            out.disable_cpu_offload = out.policy.disable_cpu_offload;
            out.use_single_cuda_graph = out.policy.use_single_cuda_graph;
            break;
        }
    }

    cudaSetDevice(out.main_device);
    return true;
}

}  // namespace strata::haru
