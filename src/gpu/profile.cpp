#include "core/math.h"
#include "seppia/gpu.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace seppia::gpu {
namespace {

constexpr std::size_t k_gib = std::size_t{1} << 30;
constexpr std::size_t k_min_l2_persist_cache_bytes = std::size_t{32} << 20;
constexpr std::size_t k_min_l2_persist_max_bytes = std::size_t{16} << 20;
constexpr int k_min_ctx_tokens = 16;
constexpr int k_default_prefill_chunk_tokens = 2048;
constexpr int k_hc_24g_prefill_chunk_tokens = 4096;
constexpr int k_sparse_idx_24g_prefill_chunk_tokens = 8192;
constexpr int k_sparse_idx_120_prefill_chunk_tokens = 16384;

constexpr bool is_static_hc_sparse_idx(const ModelConfig& model) noexcept {
    return model.hc_count > 1 && model.hc_lowrank == 0 && model.indexer_budget > 0;
}

constexpr int default_sub30g_prefill_chunk(const Facts& facts, const ModelConfig& model) noexcept {
    if (is_static_hc_sparse_idx(model) && facts.vram_bytes >= 20 * k_gib) {
        return k_sparse_idx_24g_prefill_chunk_tokens;
    }
    return model.hc_count > 1 ? k_hc_24g_prefill_chunk_tokens : k_default_prefill_chunk_tokens;
}

constexpr int default_120_prefill_chunk(const ModelConfig& model) noexcept {
    if (is_static_hc_sparse_idx(model)) {
        return k_sparse_idx_120_prefill_chunk_tokens;
    }
    return 8192;
}

constexpr bool supports_l2_persist(const Facts& facts) noexcept {
    return facts.l2_bytes >= k_min_l2_persist_cache_bytes &&
           facts.persisting_l2_max_bytes >= k_min_l2_persist_max_bytes;
}
constexpr int moe_down_tiles(const ModelConfig& model) noexcept {
    return model.hidden > 0 ? math::ceil_div(model.hidden, 16) : 0;
}

constexpr std::size_t slide_bias_1024_bytes(const ModelConfig& model) noexcept {
    return std::size_t{1024} * static_cast<std::size_t>(model.q_heads) * std::size_t{1024} *
           sizeof(uint16_t);
}

bool matches_rtx_3090(const Facts& f) noexcept {
    return f.cc() == 86 && f.vram_bytes >= 20 * k_gib && f.vram_bytes <= 28 * k_gib &&
           f.sms >= 78 && f.sms <= 86;
}

bool matches_rtx_4090(const Facts& f) noexcept {
    return f.cc() == 89 && f.vram_bytes >= 20 * k_gib && f.vram_bytes <= 28 * k_gib &&
           f.sms >= 120 && f.sms <= 136;
}

bool matches_rtx_5090(const Facts& f) noexcept {
    return f.cc() == 120 && f.vram_bytes >= 28 * k_gib && f.vram_bytes <= 36 * k_gib &&
           f.sms >= 160 && f.sms <= 180;
}

std::optional<Preset> detect_preset(const Facts& f) noexcept {
    if (matches_rtx_3090(f)) return Preset::rtx_3090;
    if (matches_rtx_4090(f)) return Preset::rtx_4090;
    if (matches_rtx_5090(f)) return Preset::rtx_5090;
    return std::nullopt;
}

bool split_mxfp8_down(const Facts& f, const ModelConfig& model) noexcept {
    if (f.has_clusters || f.cc() >= 90 || f.sms <= 0) return false;
    const int tiles = moe_down_tiles(model);
    return tiles > 0 && (tiles % f.sms) < (f.sms / 2);
}

Paths default_paths(const Facts& facts, const ModelConfig& model) noexcept {
    Paths paths{};
    paths.attn = facts.has_clusters ? AttnPath::cluster_reduce : AttnPath::atomic_reduce;
    paths.dense_m1 = DenseM1Path::auto_pick;
    paths.dense_mma = facts.has_block_scaled_mma ? DenseMmaPath::block_scaled_120a
                                                 : DenseMmaPath::bf16_dequant;
    paths.moe_down_nvfp4 = (facts.has_clusters || facts.cc() >= 90)
                               ? MoeDownPath::fused_persistent
                               : MoeDownPath::split_k;
    paths.moe_down_mxfp8 =
        split_mxfp8_down(facts, model) ? MoeDownPath::split_k : MoeDownPath::fused_persistent;
    paths.moe_mma = facts.has_block_scaled_mma ? MoeMmaPath::block_scaled_120a
                                               : MoeMmaPath::bf16_dequant;
    paths.prefill_gemm =
        prefers_pinned_prefill_gemm(facts) ? PrefillGemmPath::pinned_algo : PrefillGemmPath::heuristic;
    paths.sliding_prefill = (facts.l2_bytes >= slide_bias_1024_bytes(model))
                                ? SlidingPrefillPath::split_1024_l2
                                : SlidingPrefillPath::whole_chunk;
    paths.gates_router = GatesRouterPath::non_coop;
    paths.l2_hints = facts.has_l2_evict_first ? L2HintMode::evict_first : L2HintMode::off;
    paths.l2_persist =
        supports_l2_persist(facts) ? L2PersistMode::active_state : L2PersistMode::off;
    paths.pdl = facts.has_pdl ? PdlMode::on : PdlMode::off;
    return paths;
}

Profile build_preset(const Facts& facts, Preset preset, Support support, const ModelConfig& model) noexcept {
    Profile p{};
    p.support = support;
    p.precision.w13_expert = weights::ExpertFormat::nvfp4;
    p.precision.w2_expert = weights::ExpertFormat::nvfp4;
    p.precision.vision = VisionFormat::auto_pick;

    if (preset == Preset::none) {
        p.precision.dense = weights::DenseFormat::bf16;
        p.precision.kv = facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
        p.precision.paths.gates_router = GatesRouterPath::non_coop;
        p.precision.paths.l2_hints =
            facts.has_l2_evict_first ? L2HintMode::evict_first : L2HintMode::off;
        p.ctx = CtxLimit{CtxMode::fixed, 65536};
        p.prefill_chunk_tokens = 2048;
        p.drafter = draft::Kind::none;
        p.is_embed_host = false;
        p.vision_mode = VisionMode::resident;
        return p;
    }

    p.precision.paths = default_paths(facts, model);

    switch (preset) {
        case Preset::rtx_3090:
            p.precision.dense = weights::DenseFormat::int8;
            p.precision.kv = kv::Format::k8v4;
            p.precision.paths.moe_down_nvfp4 = MoeDownPath::split_k;
            p.precision.paths.moe_down_mxfp8 = MoeDownPath::fused_persistent;
            p.precision.paths.prefill_gemm = PrefillGemmPath::heuristic;
            p.precision.paths.sliding_prefill = SlidingPrefillPath::whole_chunk;
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = default_sub30g_prefill_chunk(facts, model);
            p.drafter = draft::Kind::dspark;
            p.is_embed_host = true;
            p.vision_mode = VisionMode::resident;
            break;

        case Preset::rtx_4090:
            p.precision.dense = weights::DenseFormat::int8;
            p.precision.kv = kv::Format::k8v4;
            p.precision.paths.moe_down_nvfp4 = MoeDownPath::split_k;
            p.precision.paths.moe_down_mxfp8 = MoeDownPath::split_k;
            p.precision.paths.prefill_gemm = PrefillGemmPath::pinned_algo;
            p.precision.paths.sliding_prefill = SlidingPrefillPath::split_1024_l2;
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = default_sub30g_prefill_chunk(facts, model);
            p.drafter = draft::Kind::dspark;
            p.is_embed_host = true;
            p.vision_mode = VisionMode::resident;
            break;

        case Preset::rtx_5090:
            p.precision.dense = weights::DenseFormat::fp8;
            p.precision.kv = kv::Format::fp8;
            p.precision.paths.moe_down_nvfp4 = MoeDownPath::fused_persistent;
            p.precision.paths.moe_down_mxfp8 = MoeDownPath::fused_persistent;
            p.precision.paths.prefill_gemm = PrefillGemmPath::heuristic;
            p.precision.paths.sliding_prefill =
                (facts.l2_bytes == 0 || facts.l2_bytes >= slide_bias_1024_bytes(model))
                    ? SlidingPrefillPath::split_1024_l2
                    : SlidingPrefillPath::whole_chunk;
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = default_120_prefill_chunk(model);
            p.drafter = draft::Kind::dspark;
            p.is_embed_host = false;
            p.vision_mode = VisionMode::resident;
            break;

        case Preset::auto_pick:
            if (facts.vram_bytes >= 30 * k_gib) {
                p.precision.dense =
                    facts.has_fp8 ? weights::DenseFormat::fp8 : weights::DenseFormat::bf16;
                p.precision.kv = facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
                p.ctx = CtxLimit::auto_uncapped();
                p.prefill_chunk_tokens = (facts.cc() >= 120)
                                             ? default_120_prefill_chunk(model)
                                             : (facts.vram_bytes >= 48 * k_gib ? 4096 : 2048);
                p.drafter = draft::Kind::dspark;
                p.is_embed_host = false;
                p.vision_mode = VisionMode::resident;
            } else {
                p.precision.dense = (facts.cc() >= 120 && facts.has_fp8)
                                        ? weights::DenseFormat::fp8
                                        : weights::DenseFormat::int8;
                p.precision.kv = kv::Format::k8v4;
                p.ctx = CtxLimit::auto_uncapped();
                p.prefill_chunk_tokens = default_sub30g_prefill_chunk(facts, model);
                p.drafter = draft::Kind::dspark;
                p.is_embed_host = true;
                p.vision_mode = VisionMode::resident;
            }
            break;

        case Preset::none:
            break;
    }
    return p;
}

const char* unsupported_path_reason(const Paths& paths, const Facts& facts) noexcept {
    if (paths.attn == AttnPath::cluster_reduce && !facts.has_clusters) {
        return "gpu::pick: cluster_reduce attention requires multi-CTA clusters";
    }
    if (paths.gates_router == GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        return "gpu::pick: cluster_reduce gates_router requires multi-CTA clusters";
    }
    if (paths.gates_router == GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        return "gpu::pick: coop_grid gates_router requires cooperative launch";
    }
    if (paths.dense_mma == DenseMmaPath::block_scaled_120a && !facts.has_block_scaled_mma) {
        return "gpu::pick: dense_mma=block_scaled_120a requires sm_120a";
    }
    if (paths.moe_mma == MoeMmaPath::block_scaled_120a && !facts.has_block_scaled_mma) {
        return "gpu::pick: block_scaled_120a requires sm_120a";
    }
    if (paths.l2_hints == L2HintMode::evict_first && !facts.has_l2_evict_first) {
        return "gpu::pick: l2_hints=evict_first is unsupported on this GPU/driver";
    }
    if (paths.l2_persist == L2PersistMode::active_state && !supports_l2_persist(facts)) {
        return "gpu::pick: l2_persist=active_state requires >= 32 MiB L2 and >= 16 MiB persisting L2";
    }
    if (paths.pdl == PdlMode::on && !facts.has_pdl) {
        return "gpu::pick: pdl=on requires sm_90+";
    }
    return nullptr;
}

}  // namespace

bool is_supported(kv::Format fmt, const Facts& facts) noexcept {
    return !kv::spec(fmt).is_hw_fp8_required || facts.has_fp8;
}

bool is_supported(weights::DenseFormat fmt, const Facts& facts) noexcept {
    if (fmt == weights::DenseFormat::fp8) return facts.has_fp8;
    return true;
}

bool is_supported(weights::ExpertFormat fmt, const Facts& facts) noexcept {
    (void)fmt;
    (void)facts;
    return true;
}

bool is_supported(VisionFormat fmt, const Facts& facts) noexcept {
    if (fmt == VisionFormat::fp8) return facts.has_fp8;
    return true;
}

bool is_supported(const Paths& paths, const Facts& facts) noexcept {
    return unsupported_path_reason(paths, facts) == nullptr;
}

Profile pick(const Facts& facts, Preset preset, const Overrides& overrides, const ModelConfig& model) {
    Profile p{};
    if (preset == Preset::auto_pick) {
        if (const auto detected = detect_preset(facts)) {
            p = build_preset(facts, *detected, Support::tested, model);
        } else {
            p = build_preset(facts, Preset::auto_pick, Support::untested, model);
        }
    } else if (preset == Preset::none) {
        p = build_preset(facts, Preset::none, Support::untested, model);
    } else {
        const auto detected = detect_preset(facts);
        const Support sup = (detected && *detected == preset) ? Support::tested : Support::untested;
        p = build_preset(facts, preset, sup, model);
    }

    if (overrides.dense) {
        if (!is_supported(*overrides.dense, facts)) {
            throw std::invalid_argument("gpu::pick: unsupported dense format '" +
                                        std::string(weights::name_of(*overrides.dense)) + "'");
        }
        p.precision.dense = *overrides.dense;
    } else if (overrides.dense_repack == DenseRepackMode::native) {
        p.precision.dense = weights::DenseFormat::bf16;
    }
    if (overrides.kv) {
        if (!is_supported(*overrides.kv, facts)) {
            throw std::invalid_argument("gpu::pick: unsupported KV format '" +
                                        std::string(kv::name_of(*overrides.kv)) + "'");
        }
        p.precision.kv = *overrides.kv;
    }
    if (overrides.vision) {
        if (!is_supported(*overrides.vision, facts)) {
            throw std::invalid_argument("gpu::pick: unsupported vision format '" +
                                        std::string(name_of(*overrides.vision)) + "'");
        }
        p.precision.vision = *overrides.vision;
    }
    if (overrides.exl3_dense) {
        p.precision.exl3_dense = *overrides.exl3_dense;
    }
    if (overrides.draft) {
        p.precision.draft = *overrides.draft;
    }
    if (overrides.ctx) {
        if (!overrides.ctx->is_uncapped_auto() && overrides.ctx->tokens < k_min_ctx_tokens) {
            throw std::invalid_argument("gpu::pick: ctx tokens must be >= 16");
        }
        p.ctx = *overrides.ctx;
    }
    if (overrides.prefill_chunk_tokens) {
        if (*overrides.prefill_chunk_tokens <= 0) {
            throw std::invalid_argument("gpu::pick: prefill_chunk_tokens must be positive");
        }
        p.prefill_chunk_tokens = *overrides.prefill_chunk_tokens;
    }
    if (overrides.drafter) p.drafter = *overrides.drafter;
    if (overrides.is_embed_host) p.is_embed_host = *overrides.is_embed_host;
    switch (overrides.vision_preference) {
        case VisionPreference::auto_pick: break;
        case VisionPreference::enabled:
        case VisionPreference::resident: p.vision_mode = VisionMode::resident; break;
        case VisionPreference::dynamic: p.vision_mode = VisionMode::dynamic; break;
        case VisionPreference::off: p.vision_mode = VisionMode::off; break;
    }

    const PathOverrides& po = overrides.paths;
    if (po.attn) p.precision.paths.attn = *po.attn;
    if (po.dense_m1) p.precision.paths.dense_m1 = *po.dense_m1;
    if (po.dense_mma) p.precision.paths.dense_mma = *po.dense_mma;
    if (po.moe_down_nvfp4) p.precision.paths.moe_down_nvfp4 = *po.moe_down_nvfp4;
    if (po.moe_down_mxfp8) p.precision.paths.moe_down_mxfp8 = *po.moe_down_mxfp8;
    if (po.moe_mma) p.precision.paths.moe_mma = *po.moe_mma;
    if (po.prefill_gemm) p.precision.paths.prefill_gemm = *po.prefill_gemm;
    if (po.sliding_prefill) p.precision.paths.sliding_prefill = *po.sliding_prefill;
    if (po.gates_router) p.precision.paths.gates_router = *po.gates_router;
    if (po.l2_hints) p.precision.paths.l2_hints = *po.l2_hints;
    if (po.pdl) p.precision.paths.pdl = *po.pdl;

    if (!is_supported(p.precision.dense, facts)) {
        throw std::invalid_argument("gpu::pick: unsupported dense format '" +
                                    std::string(weights::name_of(p.precision.dense)) +
                                    "' on sm_" + std::to_string(facts.cc()));
    }
    if (!is_supported(p.precision.kv, facts)) {
        throw std::invalid_argument("gpu::pick: unsupported KV format '" +
                                    std::string(kv::name_of(p.precision.kv)) +
                                    "' on sm_" + std::to_string(facts.cc()));
    }
    if (!is_supported(p.precision.vision, facts)) {
        throw std::invalid_argument("gpu::pick: unsupported vision format '" +
                                    std::string(name_of(p.precision.vision)) +
                                    "' on sm_" + std::to_string(facts.cc()));
    }
    if (p.precision.paths.l2_hints == L2HintMode::evict_first && !facts.has_l2_evict_first) {
        throw std::invalid_argument("gpu::pick: l2_hints=evict_first is unsupported (" +
                                    l2_hints_off_reason(facts) + ")");
    }
    if (const char* err = unsupported_path_reason(p.precision.paths, facts)) {
        throw std::invalid_argument(err);
    }
    return p;
}

void compute_facts_flags(Facts& facts, const FactsFlagInput& in) noexcept {
    constexpr int k_min_cluster_size = 16;
    constexpr int k_graph_cond_min_cuda = 12080;
    facts.cc_major = in.cc_major;
    facts.cc_minor = in.cc_minor;
    const int cc = facts.cc();
    facts.cuda_toolkit_version = in.cuda_toolkit_version;
    facts.cuda_runtime_version = in.cuda_runtime_version;
    facts.cuda_driver_version = in.cuda_driver_version;
    facts.has_coop_launch = in.has_coop_launch;
    facts.has_fp8 = (cc >= 89);
    facts.has_pdl = (cc >= 90);
    facts.has_l2_hints_compiled = in.has_l2_hints_compiled;
    facts.has_l2_evict_first = in.has_l2_hints_compiled && (cc >= 80) &&
                               (in.cuda_runtime_version >= k_l2_hints_min_runtime) &&
                               (in.cuda_driver_version >= k_l2_hints_min_runtime);
    const int max_cluster =
        (cc >= 90 && in.has_cluster_attr) ? std::max(1, in.max_potential_cluster_size) : 1;
    facts.max_cluster_size = max_cluster;
    facts.has_clusters = (max_cluster >= k_min_cluster_size);
    facts.has_graph_conditionals = in.has_graph_conditionals_compiled &&
                                   (in.cuda_runtime_version >= k_graph_cond_min_cuda) &&
                                   (in.cuda_driver_version >= k_graph_cond_min_cuda);
    facts.has_block_scaled_mma = in.has_sm120a_image;
}

std::string format_cuda_version(int version) {
    if (version <= 0) return {};
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

std::string l2_hints_build_off_reason(int cuda_toolkit_version) {
    if (cuda_toolkit_version >= 13040) return "disabled at build time (SEPPIA_L2_HINTS=0)";
    if (cuda_toolkit_version <= 0) return "needs CUDA 13.4+ toolkit";
    return "built with CUDA " + format_cuda_version(cuda_toolkit_version) + ", needs 13.4+";
}

std::string l2_hints_off_reason(const Facts& facts) {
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

std::string describe(const Precision& p) {
    std::string out = "dense=";
    out.append(weights::name_of(p.dense));
    out.append(" expert=");
    out.append(weights::name_of(p.w13_expert));
    if (p.w2_expert != p.w13_expert) {
        out.push_back('/');
        out.append(weights::name_of(p.w2_expert));
    }
    out.append(" kv=");
    out.append(kv::name_of(p.kv));
    if (p.w13_expert == weights::ExpertFormat::exl3 || p.dense == weights::DenseFormat::exl3 ||
        p.exl3_dense != weights::Exl3DenseMode::native) {
        out.append(" exl3_dense=");
        out.append(weights::name_of(p.exl3_dense));
    }
    if (p.paths.moe_mma == MoeMmaPath::block_scaled_120a) {
        out.append(" [sm120a]");
    }
    return out;
}

}  // namespace seppia::gpu
