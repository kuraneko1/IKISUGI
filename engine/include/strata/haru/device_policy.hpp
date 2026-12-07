// include/strata/haru/device_policy.hpp - Runtime GPU capability & multi-GPU topology policy (SM70..SM120+).
#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace strata::haru {

struct GpuInfo {
    int device_id = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    size_t total_vram = 0;
    size_t free_vram = 0;

    int sm_version() const { return sm_major * 10 + sm_minor; }
    bool has_native_bf16() const { return sm_major >= 8; }
    bool has_fp16_tensor_core() const { return sm_major >= 7; }
    bool has_native_fp4() const { return sm_major >= 10; }  // Blackwell (SM100/SM120)
};

struct TopologyPlan {
    int main_device = 0;
    int peer_device = -1;
    bool peer_p2p = false;
    bool use_fp16_audio = true;  // true on SM70/SM75 (and fast portable default across SM70..SM120)
    bool use_fp16_kv = true;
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
    cudaSetDevice(out.main_device);
    return true;
}

}  // namespace strata::haru
