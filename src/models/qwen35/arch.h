#pragma once

#include "core/bump.h"
#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/dense.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/moe_host.h"
#include "models/common/weight_layout.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::models::qwen35 {

inline constexpr int k_full_interval = 4;

inline constexpr int k_gdn_k_heads = 16;
inline constexpr int k_gdn_v_heads = 32;
inline constexpr int k_gdn_head_dim = 128;
inline constexpr int k_gdn_conv_k = 4;

inline constexpr int k_top_k = 8;
inline constexpr int k_shared_inter = 512;
inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_step_rows = 128;
inline constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;
inline constexpr int k_max_prefill_chunk_tokens = 16384;
inline constexpr int k_min_vram_clamped_chunk = 512;

inline constexpr std::string_view k_supported_kv_formats =
    "bf16, fp8, int8, seal4, seal42, seal3, seal2";

inline int effective_full_interval(const ModelConfig& m) noexcept {
    return m.full_attn_interval > 0 ? m.full_attn_interval : k_full_interval;
}

constexpr bool is_full_layer(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 && ((layer + 1) % interval) == 0;
}

constexpr int full_layer_slot(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer / interval) : layer;
}

constexpr int gdn_layer_slot(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer - (layer + 1) / interval) : 0;
}

constexpr int full_layer_count(const ModelConfig& cfg) noexcept {
    const int iv = cfg.full_attn_interval > 0 ? cfg.full_attn_interval : k_full_interval;
    return cfg.num_layers / iv;
}

constexpr int gdn_layer_count(const ModelConfig& cfg) noexcept {
    return cfg.num_layers - full_layer_count(cfg);
}

constexpr bool supports_kv_format(kv::Format fmt) noexcept {
    return kernels::attn::gqa_supports_kv_format(fmt);
}

inline kv::Format require_kv_format(kv::Format requested) {
    if (supports_kv_format(requested)) return requested;
    throw std::invalid_argument(
        "qwen35: unsupported KV format '" + std::string(kv::name_of(requested)) +
        "' (supported: " + std::string(k_supported_kv_formats) + ")");
}

struct KvPlaneBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;

    constexpr std::size_t total() const noexcept { return k + v + aux; }
};

constexpr KvPlaneBytes layer_kv_bytes(kv::Format fmt, int tokens,
                                      const ModelConfig& cfg) noexcept {
    if (!supports_kv_format(fmt) || tokens <= 0) return {};
    return {
        kernels::attn::gqa_k_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
        kernels::attn::gqa_v_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
        kernels::attn::gqa_aux_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
    };
}

constexpr std::size_t total_kv_bytes(kv::Format fmt, int max_ctx_tokens,
                                     const ModelConfig& cfg) noexcept {
    if (!supports_kv_format(fmt) || max_ctx_tokens <= 0) return 0;
    const KvPlaneBytes pb = layer_kv_bytes(fmt, max_ctx_tokens, cfg);
    return static_cast<std::size_t>(full_layer_count(cfg)) * pb.total() +
           kv::fixed_bytes(fmt, cfg);
}

constexpr std::size_t gdn_conv_elems(const ModelConfig& cfg) noexcept {
    const int kh = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int ck = cfg.gdn_conv_k > 0 ? cfg.gdn_conv_k : k_gdn_conv_k;
    return static_cast<std::size_t>(ck - 1) * static_cast<std::size_t>(2 * kh * hd + vh * hd);
}

constexpr std::size_t gdn_rec_elems(const ModelConfig& cfg) noexcept {
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    return static_cast<std::size_t>(vh) * static_cast<std::size_t>(hd) *
           static_cast<std::size_t>(hd);
}

constexpr std::size_t gdn_state_bytes(const ModelConfig& cfg) noexcept {
    return static_cast<std::size_t>(gdn_layer_count(cfg)) *
           (gdn_conv_elems(cfg) + gdn_rec_elems(cfg)) * sizeof(float);
}

constexpr bool fits_moe_decode_cache(bool cache_active, int live_slots, int fetch_scratch_slots,
                                     int experts, int tokens, int top_k) noexcept {
    if (!cache_active || live_slots >= experts) return true;
    return static_cast<int64_t>(tokens) * top_k <=
           static_cast<int64_t>(live_slots) + fetch_scratch_slots;
}

constexpr bool use_prefill_moe_path(bool is_prefill, int tokens, int decode_limit,
                                    bool cache_active, int live_slots, int fetch_scratch_slots,
                                    int experts, int top_k,
                                    bool allow_chunked_decode = false) noexcept {
    const bool fits = fits_moe_decode_cache(cache_active, live_slots, fetch_scratch_slots, experts,
                                            tokens, top_k);
    if (is_prefill || !fits) return true;
    if (allow_chunked_decode && tokens <= 64) return false;
    return tokens > decode_limit;
}

struct FixedArenaLayout {
    kernels::dense::WorkspaceBytes router_ws{};
    kernels::moe::WorkspaceBytes moe_ws{};
    std::size_t off_in = 0;
    std::size_t off_out = 0;
    std::size_t off_logits = 0;
    std::size_t off_final_h = 0;
    std::size_t emb_stage_bytes = 0;
    std::size_t off_emb_stage = 0;
    std::size_t off_bt = 0;
    std::size_t off_slots = 0;
    std::size_t off_trees = 0;
    std::size_t off_tree_spec = 0;
    std::size_t off_flush_tree_commit = 0;
    std::size_t off_flush_slots = 0;
    std::size_t off_flush_acc = 0;
    std::size_t off_flush_commits = 0;
    std::size_t off_gdn_cnt = 0;
    std::size_t off_r_ws = 0;
    std::size_t off_r_cnt = 0;
    std::size_t off_m_ws = 0;
    std::size_t off_m_cnt = 0;
    std::size_t off_topk_ids = 0;
    std::size_t off_topk_vals = 0;
    std::size_t total_bytes = 0;
};

inline FixedArenaLayout plan_fixed_arena(const ModelConfig& model, const gpu::Facts& facts,
                                         const gpu::Paths& paths, bool embed_on_host, int rows,
                                         int max_slots, int max_pages_per_slot,
                                         bool include_pool_tables,
                                         std::size_t step_in_bytes = 4096u,
                                         std::size_t step_out_bytes = 1024u) noexcept {
    constexpr std::size_t k_align = model::k_align_bytes;
    FixedArenaLayout out{};
    const int v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const kernels::moe::Shape mshape{
        .hidden = model.hidden,
        .inter = model.inter_size,
        .experts = model.experts,
        .top_k = model.top_k,
        .softcap_act = false,
        .swiglu_limit = model.swiglu_limit,
    };
    const kernels::moe::LaunchPolicy mpol{
        .cc = facts.cc(),
        .sms = facts.sms,
        .smem_block_optin_bytes = facts.smem_block_optin_bytes,
        .has_fp8 = facts.has_fp8,
        .has_clusters = facts.has_clusters,
        .pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl,
        .l2_evict_first =
            paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first,
        .block_scaled_mma =
            paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a && facts.has_block_scaled_mma,
        .split_down_nvfp4 = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k,
        .split_down_mxfp8 = paths.moe_down_mxfp8 == gpu::MoeDownPath::split_k,
    };
    out.router_ws = kernels::dense::router_workspace_bytes(
        kernels::dense::k_max_batch_decode_m, std::max(1, mshape.experts));
    const int moe_ws_rows = std::max(rows, k_max_step_rows);
    out.moe_ws = kernels::moe::workspace_bytes(mpol, moe_ws_rows, 0, mshape);
    out.moe_ws.scratch_bytes =
        std::max(out.moe_ws.scratch_bytes,
                 kernels::moe::nvfp4_bf16tc_scratch_bytes(moe_ws_rows, mshape));

    Bump fb = Bump::measure();
    out.off_in = model::bump_offset(fb, step_in_bytes, k_align);
    out.off_out = model::bump_offset(fb, step_out_bytes, k_align);
    if (include_pool_tables) {
        out.off_logits =
            model::bump_offset(fb, static_cast<std::size_t>(rows) *
                                       static_cast<std::size_t>(model.vocab_size) * sizeof(float),
                               k_align);
    }
    out.off_final_h =
        model::bump_offset(fb, static_cast<std::size_t>(rows) *
                                   static_cast<std::size_t>(model.hidden) * sizeof(uint16_t),
                           k_align);
    out.emb_stage_bytes =
        embed_on_host ? (static_cast<std::size_t>(rows) * static_cast<std::size_t>(model.hidden) *
                         sizeof(uint16_t))
                      : 0u;
    out.off_emb_stage =
        out.emb_stage_bytes > 0 ? model::bump_offset(fb, out.emb_stage_bytes, k_align) : 0u;
    if (include_pool_tables) {
        out.off_bt = model::bump_offset(
            fb, static_cast<std::size_t>(max_slots) *
                    static_cast<std::size_t>(max_pages_per_slot) * sizeof(int32_t),
            k_align);
    }
    out.off_slots = model::bump_offset(
        fb, static_cast<std::size_t>(kernels::k_max_active_slots) * sizeof(kernels::SlotInput),
        k_align);
    out.off_trees = model::bump_offset(
        fb, static_cast<std::size_t>(kernels::k_max_active_slots) * sizeof(kernels::TreeSpec),
        k_align);
    out.off_tree_spec = model::bump_offset(fb, sizeof(kernels::TreeSpec), k_align);
    out.off_flush_tree_commit = model::bump_offset(fb, sizeof(kernels::TreeCommit), k_align);
    out.off_flush_slots = model::bump_offset(
        fb, static_cast<std::size_t>(kernels::k_max_active_slots) * sizeof(kernels::SlotInput),
        k_align);
    out.off_flush_acc = model::bump_offset(
        fb, static_cast<std::size_t>(kernels::k_max_active_slots) * sizeof(int32_t), k_align);
    out.off_flush_commits = model::bump_offset(
        fb,
        static_cast<std::size_t>(kernels::k_max_active_slots) * sizeof(kernels::SlotTreeCommit),
        k_align);
    out.off_gdn_cnt = model::bump_offset(
        fb, static_cast<std::size_t>(rows) * static_cast<std::size_t>(v_heads) * sizeof(int32_t),
        k_align);
    out.off_r_ws = model::bump_offset(fb, out.router_ws.scratch_bytes, k_align);
    out.off_r_cnt = model::bump_offset(fb, out.router_ws.counter_bytes, k_align);
    out.off_m_ws = model::bump_offset(fb, out.moe_ws.scratch_bytes, k_align);
    out.off_m_cnt = model::bump_offset(fb, out.moe_ws.counter_bytes, k_align);
    out.off_topk_ids = model::bump_offset(
        fb, static_cast<std::size_t>(rows) * k_graph_top_k * sizeof(int32_t), k_align);
    out.off_topk_vals = model::bump_offset(
        fb, static_cast<std::size_t>(rows) * k_graph_top_k * sizeof(float), k_align);
    out.total_bytes = fb.used_bytes(k_align);
    return out;
}

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                      int max_pages_per_slot = 1) noexcept;
std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                           int num_taps = 0) noexcept;

}  // namespace seppia::models::qwen35
