#pragma once

#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::gpu {

inline constexpr auto k_vision_mode_names =
    std::to_array<std::pair<std::string_view, VisionMode>>({
        {"off", VisionMode::off},
        {"resident", VisionMode::resident},
        {"dynamic", VisionMode::dynamic},
    });
static_assert(k_vision_mode_names.size() == 3);
static_assert(static_cast<std::size_t>(VisionMode::dynamic) + 1 == k_vision_mode_names.size());

inline constexpr auto k_vision_preference_names =
    std::to_array<std::pair<std::string_view, VisionPreference>>({
        {"auto", VisionPreference::auto_pick},
        {"on", VisionPreference::enabled},
        {"resident", VisionPreference::resident},
        {"dynamic", VisionPreference::dynamic},
        {"off", VisionPreference::off},
    });
static_assert(k_vision_preference_names.size() == 5);
static_assert(static_cast<std::size_t>(VisionPreference::off) + 1 ==
              k_vision_preference_names.size());

Facts read(int device_index = 0);
std::vector<std::string> device_pci_bus_ids();

constexpr bool supports_l2_persist(const Facts& facts) noexcept {
    constexpr std::size_t k_min_l2_persist_cache_bytes = std::size_t{32} << 20;
    constexpr std::size_t k_min_l2_persist_max_bytes = std::size_t{16} << 20;
    return facts.l2_bytes >= k_min_l2_persist_cache_bytes &&
           facts.persisting_l2_max_bytes >= k_min_l2_persist_max_bytes;
}

constexpr const char* unsupported_path_reason(const Paths& paths, const Facts& facts) noexcept {
    if (paths.attn == AttnPath::cluster_reduce && !facts.has_clusters) {
        return "mem::pick: cluster_reduce attention requires multi-CTA clusters";
    }
    if (paths.gates_router == GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        return "mem::pick: cluster_reduce gates_router requires multi-CTA clusters";
    }
    if (paths.gates_router == GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        return "mem::pick: coop_grid gates_router requires cooperative launch";
    }
    if (paths.dense_mma == DenseMmaPath::block_scaled_120a && !facts.has_block_scaled_mma) {
        return "mem::pick: dense_mma=block_scaled_120a requires sm_120a";
    }
    if (paths.moe_mma == MoeMmaPath::block_scaled_120a && !facts.has_block_scaled_mma) {
        return "mem::pick: block_scaled_120a requires sm_120a";
    }
    if (paths.l2_evict_first && !facts.has_l2_evict_first) {
        return "mem::pick: l2_hints=evict_first is unsupported on this GPU/driver";
    }
    if (paths.l2_persist_state && !supports_l2_persist(facts)) {
        return "mem::pick: l2_persist=active_state requires >= 32 MiB L2 and >= 16 MiB persisting L2";
    }
    if (paths.pdl && !facts.has_pdl) {
        return "mem::pick: pdl=on requires sm_90+";
    }
    return nullptr;
}

constexpr bool is_supported(kv::Format fmt, const Facts& facts) noexcept {
    return kv::is_supported_format(fmt) && (!kv::spec(fmt).is_hw_fp8_required || facts.has_fp8);
}

constexpr bool is_supported(weights::QuantFormat fmt, weights::Role role,
                            const Facts& facts) noexcept {
    switch (role) {
        case weights::Role::dense:
            if (!weights::has_cap(fmt, weights::QuantCap::dense)) return false;
            return fmt != weights::QuantFormat::fp8 || facts.has_fp8;
        case weights::Role::expert:
            return weights::has_cap(fmt, weights::QuantCap::expert);
        case weights::Role::vision:
            if (!weights::has_cap(fmt, weights::QuantCap::vision)) return false;
            return fmt != weights::QuantFormat::fp8 || facts.has_fp8;
    }
    return false;
}

constexpr bool is_supported(const Paths& paths, const Facts& facts) noexcept {
    return unsupported_path_reason(paths, facts) == nullptr;
}

inline std::string format_cuda_version(int version) {
    if (version <= 0) return {};
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

inline std::string format_bandwidth(std::size_t mem_bw_gbps) {
    if (mem_bw_gbps == 0) return {};
    if (mem_bw_gbps >= 1000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f TB/s", static_cast<double>(mem_bw_gbps) / 1000.0);
        return buf;
    }
    return std::to_string(mem_bw_gbps) + " GB/s";
}

inline std::string l2_hints_build_off_reason(int cuda_toolkit_version) {
    if (cuda_toolkit_version >= 13040) return "disabled at build time (SEPPIA_L2_HINTS=0)";
    if (cuda_toolkit_version <= 0) return "needs CUDA 13.4+ toolkit";
    return "built with CUDA " + format_cuda_version(cuda_toolkit_version) + ", needs 13.4+";
}

inline std::string l2_hints_off_reason(const Facts& facts) {
    if (facts.has_l2_evict_first) return "disabled by profile";
    if (facts.cc() < 80) return "requires sm_80+";
    if (facts.cuda_runtime_version < k_l2_hints_min_runtime) {
        return facts.cuda_runtime_version > 0
                   ? "runtime " + format_cuda_version(facts.cuda_runtime_version) + ", needs 12.4+"
                   : "runtime < 12.4";
    }
    if (facts.cuda_driver_version < k_l2_hints_min_runtime) {
        return facts.cuda_driver_version > 0
                   ? "driver " + format_cuda_version(facts.cuda_driver_version) + ", needs 12.4+"
                   : "driver < 12.4";
    }
    if (!facts.has_l2_hints_compiled) return l2_hints_build_off_reason(facts.cuda_toolkit_version);
    return "unsupported on this GPU/driver";
}

constexpr std::string_view name_of(VisionMode mode) noexcept {
    return lookup_name(k_vision_mode_names, mode);
}
constexpr std::optional<VisionMode> parse_vision_mode(std::string_view s) noexcept {
    return lookup_value(k_vision_mode_names, s);
}
constexpr std::string_view name_of(VisionPreference pref) noexcept {
    return lookup_name(k_vision_preference_names, pref);
}
constexpr VisionPreference vision_preference_from_mode(VisionMode mode) noexcept {
    switch (mode) {
        case VisionMode::off: return VisionPreference::off;
        case VisionMode::resident: return VisionPreference::resident;
        case VisionMode::dynamic: return VisionPreference::dynamic;
    }
    return VisionPreference::off;
}

}  // namespace seppia::gpu
