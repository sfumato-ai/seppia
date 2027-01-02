#include "seppia/gpu.h"
#include "seppia/gpu_facts.h"
#include "seppia/mem.h"

#include "core/math.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

bool seppia::gpu::has_sm120a_image(int cc) noexcept {
#if defined(SEPPIA_HAS_SM120F)
    return cc >= 120 && cc < 130;
#elif defined(SEPPIA_HAS_SM120A)
    return
#if defined(SEPPIA_HAS_SM120A_ARCH)
        (cc == 120) ||
#endif
#if defined(SEPPIA_HAS_SM121A_ARCH)
        (cc == 121) ||
#endif
        false;
#else
    (void)cc;
    return false;
#endif
}

namespace seppia::mem {

namespace {

constexpr std::size_t k_gib = std::size_t{1} << 30;
constexpr int k_min_ctx_tokens = 16;
constexpr int k_default_prefill_chunk_tokens = 2048;
constexpr int k_hc_24g_prefill_chunk_tokens = 4096;
constexpr int k_sparse_idx_24g_prefill_chunk_tokens = 8192;
constexpr int k_sparse_idx_120_prefill_chunk_tokens = 16384;
constexpr int k_4090d_prefill_chunk_tokens = 4096;

constexpr bool is_static_hc_sparse_idx(const ModelConfig& model) noexcept {
    return model.hc_count > 1 && model.hc_lowrank == 0 && model.indexer_budget > 0;
}

constexpr std::size_t effective_vram_bytes(
    const gpu::Facts& facts, std::optional<std::size_t> vram_budget_bytes) noexcept {
    if (vram_budget_bytes.has_value() && *vram_budget_bytes > 0) {
        return facts.vram_bytes > 0 ? std::min(facts.vram_bytes, *vram_budget_bytes)
                                    : *vram_budget_bytes;
    }
    return facts.vram_bytes;
}

constexpr int default_sub30g_prefill_chunk(std::size_t vram_bytes,
                                           const ModelConfig& model) noexcept {
    if (is_static_hc_sparse_idx(model) && vram_bytes >= 20 * k_gib) {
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

constexpr int default_prefill_chunk(const gpu::Facts& facts, std::size_t vram_bytes,
                                    const ModelConfig& model) noexcept {
    const int base = default_sub30g_prefill_chunk(vram_bytes, model);
    if (vram_bytes < 30 * k_gib) return base;
    if (facts.cc() >= 120) return std::max(base, default_120_prefill_chunk(model));
    const int large_vram = vram_bytes >= 48 * k_gib ? 4096 : 2048;
    return std::max(base, large_vram);
}

constexpr std::size_t slide_bias_1024_bytes(const ModelConfig& model) noexcept {
    return std::size_t{1024} * static_cast<std::size_t>(model.q_heads) * std::size_t{1024} *
           sizeof(uint16_t);
}

constexpr bool is_tested_arch(const gpu::Facts& f) noexcept {
    const int cc = f.cc();
    return cc == 86 || cc == 89 || cc == 120;
}

gpu::Paths default_paths(const gpu::Facts& facts, const ModelConfig& model) noexcept {
    gpu::Paths paths{};
    paths.attn = facts.has_clusters ? gpu::AttnPath::cluster_reduce : gpu::AttnPath::atomic_reduce;
    paths.dense_m1 = gpu::DenseM1Path::auto_pick;
    paths.dense_mma = facts.has_block_scaled_mma ? gpu::DenseMmaPath::block_scaled_120a
                                                 : gpu::DenseMmaPath::bf16_dequant;
    paths.moe_down = (facts.has_clusters || facts.cc() >= 90) ? gpu::MoeDownPath::fused_persistent
                                                              : gpu::MoeDownPath::split_k;
    paths.moe_mma = facts.has_block_scaled_mma ? gpu::MoeMmaPath::block_scaled_120a
                                               : gpu::MoeMmaPath::bf16_dequant;
    paths.prefill_gemm = gpu::prefers_pinned_prefill_gemm(facts)
                             ? gpu::PrefillGemmPath::pinned_algo
                             : gpu::PrefillGemmPath::heuristic;
    paths.sliding_prefill = (facts.l2_bytes >= slide_bias_1024_bytes(model))
                                ? gpu::SlidingPrefillPath::split_1024_l2
                                : gpu::SlidingPrefillPath::whole_chunk;
    paths.gates_router = gpu::GatesRouterPath::non_coop;
    paths.l2_evict_first = facts.has_l2_evict_first;
    paths.l2_persist_state = gpu::supports_l2_persist(facts);
    paths.pdl = facts.has_pdl;
    return paths;
}

Profile build_preset(const gpu::Facts& facts, Preset preset, Support support,
                     const ModelConfig& model,
                     std::optional<std::size_t> vram_budget_bytes) noexcept {
    Profile p{};
    p.support = support;
    p.precision.is_moe = model.experts > 0;
    p.precision.w13_expert = weights::QuantFormat::nvfp4;
    p.precision.w2_expert = weights::QuantFormat::nvfp4;
    p.precision.kv = facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    p.precision.vision = std::nullopt;

    if (preset == Preset::none) {
        p.precision.dense = weights::QuantFormat::bf16;
        p.precision.paths.gates_router = gpu::GatesRouterPath::non_coop;
        p.precision.paths.l2_evict_first = facts.has_l2_evict_first;
        p.ctx = CtxLimit{CtxMode::fixed, 65536};
        p.prefill_chunk_tokens = 2048;
        p.drafter = spec::Kind::none;
        p.is_embed_host = false;
        p.vision_mode = gpu::VisionMode::resident;
        return p;
    }

    p.precision.paths = default_paths(facts, model);
    const std::size_t eff_vram_bytes = effective_vram_bytes(facts, vram_budget_bytes);

    switch (preset) {
        case Preset::rtx_3090:
            p.precision.dense = weights::QuantFormat::int8;
            p.precision.paths.moe_down = gpu::MoeDownPath::split_k;
            p.precision.paths.prefill_gemm = gpu::PrefillGemmPath::heuristic;
            p.precision.paths.sliding_prefill = gpu::SlidingPrefillPath::whole_chunk;
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = default_sub30g_prefill_chunk(eff_vram_bytes, model);
            p.drafter = spec::Kind::dspark;
            p.is_embed_host = true;
            p.vision_mode = gpu::VisionMode::resident;
            break;

        case Preset::rtx_4090:
            p.precision.dense = weights::QuantFormat::int8;
            p.precision.paths.moe_down = gpu::MoeDownPath::split_k;
            p.precision.paths.prefill_gemm = gpu::PrefillGemmPath::pinned_algo;
            p.precision.paths.sliding_prefill = gpu::SlidingPrefillPath::split_1024_l2;
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = default_sub30g_prefill_chunk(eff_vram_bytes, model);
            p.drafter = spec::Kind::dspark;
            p.is_embed_host = true;
            p.vision_mode = gpu::VisionMode::resident;
            break;

        case Preset::rtx_4090d:
            p.precision.dense = weights::QuantFormat::fp8;
            p.precision.paths.moe_down = gpu::MoeDownPath::split_k;
            p.precision.paths.prefill_gemm = gpu::PrefillGemmPath::pinned_algo;
            p.precision.paths.sliding_prefill = gpu::SlidingPrefillPath::split_1024_l2;
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = is_static_hc_sparse_idx(model)
                                         ? k_sparse_idx_24g_prefill_chunk_tokens
                                         : k_4090d_prefill_chunk_tokens;
            p.drafter = spec::Kind::dspark;
            p.is_embed_host = false;
            p.vision_mode = gpu::VisionMode::resident;
            break;

        case Preset::rtx_5090:
            p.precision.dense = weights::QuantFormat::fp8;
            p.precision.paths.moe_down = gpu::MoeDownPath::fused_persistent;
            p.precision.paths.prefill_gemm = gpu::PrefillGemmPath::heuristic;
            p.precision.paths.sliding_prefill =
                (facts.l2_bytes == 0 || facts.l2_bytes >= slide_bias_1024_bytes(model))
                    ? gpu::SlidingPrefillPath::split_1024_l2
                    : gpu::SlidingPrefillPath::whole_chunk;
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = (eff_vram_bytes < 30 * k_gib)
                                         ? default_sub30g_prefill_chunk(eff_vram_bytes, model)
                                         : default_120_prefill_chunk(model);
            p.drafter = spec::Kind::dspark;
            p.is_embed_host = false;
            p.vision_mode = gpu::VisionMode::resident;
            break;

        case Preset::auto_pick: {
            const std::size_t card_vram_bytes =
                facts.vram_bytes > 0 ? facts.vram_bytes : eff_vram_bytes;
            const bool is_high_vram = card_vram_bytes >= 30 * k_gib;
            p.precision.dense =
                is_high_vram
                    ? (facts.has_fp8 ? weights::QuantFormat::fp8 : weights::QuantFormat::bf16)
                    : ((facts.cc() >= 120 && facts.has_fp8) ? weights::QuantFormat::fp8
                                                            : weights::QuantFormat::int8);
            p.ctx = CtxLimit::auto_uncapped();
            p.prefill_chunk_tokens = default_prefill_chunk(facts, eff_vram_bytes, model);
            p.drafter = spec::Kind::dspark;
            p.is_embed_host = !is_high_vram;
            p.vision_mode = gpu::VisionMode::resident;
            break;
        }

        case Preset::none:
            break;
    }
    return p;
}

}  // namespace

Profile pick(const gpu::Facts& facts, Preset preset, const Overrides& overrides,
             const ModelConfig& model, std::optional<std::size_t> vram_budget_bytes) {
    const Support sup = (preset != Preset::none && is_tested_arch(facts)) ? Support::tested
                                                                          : Support::untested;
    Profile p = build_preset(facts, preset, sup, model, vram_budget_bytes);

    if (overrides.dense) {
        if (!gpu::is_supported(*overrides.dense, weights::Role::dense, facts)) {
            throw std::invalid_argument("mem::pick: unsupported dense format '" +
                                        std::string(weights::name_of(*overrides.dense)) + "'");
        }
        p.precision.dense = *overrides.dense;
    } else if (overrides.dense_repack == DenseRepackMode::native) {
        p.precision.dense = weights::QuantFormat::bf16;
    }
    if (overrides.kv) {
        if (!gpu::is_supported(*overrides.kv, facts)) {
            throw std::invalid_argument("mem::pick: unsupported KV format '" +
                                        std::string(kv::name_of(*overrides.kv)) + "'");
        }
        p.precision.kv = *overrides.kv;
    }
    if (overrides.vision) {
        if (!gpu::is_supported(*overrides.vision, weights::Role::vision, facts)) {
            throw std::invalid_argument("mem::pick: unsupported vision format '" +
                                        std::string(weights::name_of(*overrides.vision)) + "'");
        }
        p.precision.vision = *overrides.vision;
    }
    if (overrides.exl3_dense) p.precision.exl3_dense = *overrides.exl3_dense;
    if (overrides.draft) p.precision.draft = *overrides.draft;
    if (overrides.ctx) {
        if (!overrides.ctx->is_uncapped_auto() && overrides.ctx->tokens < k_min_ctx_tokens) {
            throw std::invalid_argument("mem::pick: ctx tokens must be >= 16");
        }
        p.ctx = *overrides.ctx;
    }
    if (overrides.prefill_chunk_tokens) {
        if (*overrides.prefill_chunk_tokens <= 0) {
            throw std::invalid_argument("mem::pick: prefill_chunk_tokens must be positive");
        }
        p.prefill_chunk_tokens = *overrides.prefill_chunk_tokens;
    }
    if (overrides.drafter) p.drafter = *overrides.drafter;
    if (overrides.is_embed_host) p.is_embed_host = *overrides.is_embed_host;
    switch (overrides.vision_preference) {
        case gpu::VisionPreference::auto_pick: break;
        case gpu::VisionPreference::enabled:
        case gpu::VisionPreference::resident: p.vision_mode = gpu::VisionMode::resident; break;
        case gpu::VisionPreference::dynamic: p.vision_mode = gpu::VisionMode::dynamic; break;
        case gpu::VisionPreference::off: p.vision_mode = gpu::VisionMode::off; break;
    }

    const PathOverrides& po = overrides.paths;
    if (po.attn) p.precision.paths.attn = *po.attn;
    if (po.dense_m1) p.precision.paths.dense_m1 = *po.dense_m1;
    if (po.dense_mma) p.precision.paths.dense_mma = *po.dense_mma;
    if (po.moe_down) p.precision.paths.moe_down = *po.moe_down;
    if (po.moe_mma) p.precision.paths.moe_mma = *po.moe_mma;
    if (po.prefill_gemm) p.precision.paths.prefill_gemm = *po.prefill_gemm;
    if (po.sliding_prefill) p.precision.paths.sliding_prefill = *po.sliding_prefill;
    if (po.gates_router) p.precision.paths.gates_router = *po.gates_router;
    if (po.l2_evict_first) p.precision.paths.l2_evict_first = *po.l2_evict_first;
    if (po.pdl) p.precision.paths.pdl = *po.pdl;

    if (!gpu::is_supported(p.precision.dense, weights::Role::dense, facts)) {
        throw std::invalid_argument("mem::pick: unsupported dense format '" +
                                    std::string(weights::name_of(p.precision.dense)) +
                                    "' on sm_" + std::to_string(facts.cc()));
    }
    if (!gpu::is_supported(p.precision.kv, facts)) {
        throw std::invalid_argument("mem::pick: unsupported KV format '" +
                                    std::string(kv::name_of(p.precision.kv)) +
                                    "' on sm_" + std::to_string(facts.cc()));
    }
    if (p.precision.vision &&
        !gpu::is_supported(*p.precision.vision, weights::Role::vision, facts)) {
        throw std::invalid_argument("mem::pick: unsupported vision format '" +
                                    std::string(weights::name_of(*p.precision.vision)) +
                                    "' on sm_" + std::to_string(facts.cc()));
    }
    if (p.precision.paths.l2_evict_first && !facts.has_l2_evict_first) {
        throw std::invalid_argument("mem::pick: l2_hints=evict_first is unsupported (" +
                                    gpu::l2_hints_off_reason(facts) + ")");
    }
    if (const char* err = gpu::unsupported_path_reason(p.precision.paths, facts)) {
        throw std::invalid_argument(err);
    }
    return p;
}

std::string describe(const Precision& p) {
    std::string out = "dense=";
    out.append(weights::name_of(p.dense));
    if (p.is_moe) {
        out.append(" expert=");
        out.append(weights::name_of(p.w13_expert));
        if (p.w2_expert != p.w13_expert) {
            out.push_back('/');
            out.append(weights::name_of(p.w2_expert));
        }
    }
    out.append(" kv=");
    out.append(kv::name_of(p.kv));
    const bool has_exl3_expert = p.is_moe && (p.w13_expert == weights::QuantFormat::exl3 ||
                                              p.w2_expert == weights::QuantFormat::exl3);
    if (has_exl3_expert || p.dense == weights::QuantFormat::exl3 ||
        p.exl3_dense != weights::Exl3DenseMode::native) {
        out.append(" exl3_dense=");
        out.append(weights::name_of(p.exl3_dense));
    }
    if (p.is_moe && p.paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a) {
        out.append(" [sm120a]");
    }
    return out;
}

}  // namespace seppia::mem
