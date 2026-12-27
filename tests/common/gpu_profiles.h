#pragma once

#include "seppia/gpu_facts.h"

#include <array>
#include <cstddef>
#include <string_view>

namespace seppia::test {

struct GpuProfile {
    std::string_view arch{};
    gpu::Facts facts{};
    gpu::Paths paths{};
};

inline constexpr std::array<std::string_view, 7> k_gpu_profile_archs = {
    "sm_80",
    "sm_86",
    "sm_87",
    "sm_89",
    "sm_120",
    "sm_120a",
    "sm_121",
};

inline std::array<GpuProfile, 7> make_gpu_profiles(int smem_optin_bytes = 101376) noexcept {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    auto make_one = [smem_optin_bytes](std::string_view arch, int major, int minor, int sms,
                                       std::size_t vram_gib, std::size_t l2_mib,
                                       std::size_t persist_l2_mib, bool fp8, bool clusters,
                                       bool pdl, bool bsmma, bool unified) noexcept {
        GpuProfile p{};
        p.arch = arch;
        p.facts.cc_major = major;
        p.facts.cc_minor = minor;
        p.facts.sms = sms;
        p.facts.smem_block_optin_bytes = smem_optin_bytes;
        p.facts.vram_bytes = vram_gib * k_gib;
        p.facts.l2_bytes = l2_mib * k_mib;
        p.facts.persisting_l2_max_bytes = persist_l2_mib * k_mib;
        p.facts.cuda_toolkit_version = 13040;
        p.facts.cuda_runtime_version = 13040;
        p.facts.cuda_driver_version = 13040;
        p.facts.has_fp8 = fp8;
        p.facts.has_clusters = clusters;
        p.facts.has_pdl = pdl;
        p.facts.has_l2_hints_compiled = true;
        p.facts.has_l2_evict_first = true;
        p.facts.has_coop_launch = true;
        p.facts.has_block_scaled_mma = bsmma;
        p.facts.is_unified_memory = unified;
        p.facts.max_cluster_size = clusters ? 8 : 1;

        p.paths.attn = clusters ? gpu::AttnPath::cluster_reduce : gpu::AttnPath::atomic_reduce;
        p.paths.dense_m1 = gpu::DenseM1Path::auto_pick;
        p.paths.dense_mma =
            bsmma ? gpu::DenseMmaPath::block_scaled_120a : gpu::DenseMmaPath::bf16_dequant;
        p.paths.moe_down_nvfp4 =
            (clusters || p.facts.cc() >= 90) ? gpu::MoeDownPath::fused_persistent
                                             : gpu::MoeDownPath::split_k;
        p.paths.moe_down_mxfp8 = gpu::MoeDownPath::fused_persistent;
        p.paths.moe_mma =
            bsmma ? gpu::MoeMmaPath::block_scaled_120a : gpu::MoeMmaPath::bf16_dequant;
        p.paths.prefill_gemm = (p.facts.cc() == 89) ? gpu::PrefillGemmPath::pinned_algo
                                                    : gpu::PrefillGemmPath::heuristic;
        p.paths.sliding_prefill = (l2_mib >= 48) ? gpu::SlidingPrefillPath::split_1024_l2
                                                 : gpu::SlidingPrefillPath::whole_chunk;
        p.paths.gates_router = gpu::GatesRouterPath::non_coop;
        p.paths.l2_hints = gpu::L2HintMode::evict_first;
        p.paths.l2_persist = (l2_mib >= 32 && persist_l2_mib >= 16)
                                 ? gpu::L2PersistMode::active_state
                                 : gpu::L2PersistMode::off;
        p.paths.pdl = pdl ? gpu::PdlMode::on : gpu::PdlMode::off;
        return p;
    };
    return {{
        make_one("sm_80", 8, 0, 108, 80, 40, 20, false, false, false, false, false),
        make_one("sm_86", 8, 6, 82, 24, 6, 0, false, false, false, false, false),
        make_one("sm_87", 8, 7, 16, 64, 4, 0, false, false, false, false, true),
        make_one("sm_89", 8, 9, 128, 24, 72, 48, true, false, false, false, false),
        make_one("sm_120", 12, 0, 170, 32, 96, 64, true, true, true, false, false),
        make_one("sm_120a", 12, 0, 170, 96, 128, 64, true, true, true, true, false),
        make_one("sm_121", 12, 1, 48, 128, 24, 0, true, true, true, true, true),
    }};
}

}  // namespace seppia::test
