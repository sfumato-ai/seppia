#pragma once

#include "core/bump.h"
#include "core/math.h"
#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/dense.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/moe.h"
#include "weights/layout.h"
#include "seppia/function_ref.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <array>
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
inline constexpr std::array<std::uint8_t, 19> k_step_row_buckets = {
    1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};
static_assert(k_step_row_buckets.back() == k_max_step_rows);
inline constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;
inline constexpr int k_min_vram_clamped_chunk = 512;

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

struct KvPlaneBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;

    constexpr std::size_t total() const noexcept { return k + v + aux; }
};

constexpr KvPlaneBytes layer_kv_bytes(kv::Format fmt, int tokens,
                                      const ModelConfig& cfg) noexcept {
    if (!kv::is_supported_format(fmt) || tokens <= 0) return {};
    return {
        kernels::attn::gqa_k_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
        kernels::attn::gqa_v_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
        kernels::attn::gqa_aux_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
    };
}

constexpr std::size_t total_kv_bytes(kv::Format fmt, int max_ctx_tokens,
                                     const ModelConfig& cfg) noexcept {
    if (!kv::is_supported_format(fmt) || max_ctx_tokens <= 0) return 0;
    const KvPlaneBytes pb = layer_kv_bytes(fmt, max_ctx_tokens, cfg);
    return static_cast<std::size_t>(full_layer_count(cfg)) * pb.total() +
           kv::fixed_bytes(fmt, cfg);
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
    constexpr std::size_t k_align = weights::k_align_bytes;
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
    const kernels::moe::LaunchConfig mpol{
        .cc = facts.cc(),
        .sms = facts.sms,
        .smem_block_optin_bytes = facts.smem_block_optin_bytes,
        .has_fp8 = facts.has_fp8,
        .has_clusters = facts.has_clusters,
        .pdl = paths.pdl && facts.has_pdl,
        .l2_evict_first =
            paths.l2_evict_first && facts.has_l2_evict_first,
        .block_scaled_mma =
            paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a && facts.has_block_scaled_mma,
        .split_down = paths.moe_down == gpu::MoeDownPath::split_k,
    };
    out.router_ws = kernels::dense::router_workspace_bytes(
        kernels::dense::k_max_batch_decode_m, std::max(1, mshape.experts));
    const int moe_ws_rows = std::max(rows, k_max_step_rows);
    out.moe_ws = kernels::moe::workspace_bytes(mpol, moe_ws_rows, 0, mshape);
    out.moe_ws.scratch_bytes =
        std::max(out.moe_ws.scratch_bytes,
                 kernels::moe::nvfp4_bf16tc_scratch_bytes(moe_ws_rows, mshape));

    Bump fb = Bump::measure();
    out.off_in = weights::bump_offset(fb, step_in_bytes, k_align);
    out.off_out = weights::bump_offset(fb, step_out_bytes, k_align);
    if (include_pool_tables) {
        out.off_logits =
            weights::bump_offset(fb, static_cast<std::size_t>(rows) *
                                       static_cast<std::size_t>(model.vocab_size) * sizeof(float),
                               k_align);
    }
    out.off_final_h =
        weights::bump_offset(fb, static_cast<std::size_t>(rows) *
                                   static_cast<std::size_t>(model.hidden) * sizeof(uint16_t),
                           k_align);
    out.emb_stage_bytes =
        embed_on_host ? (static_cast<std::size_t>(rows) * static_cast<std::size_t>(model.hidden) *
                         sizeof(uint16_t))
                      : 0u;
    out.off_emb_stage =
        out.emb_stage_bytes > 0 ? weights::bump_offset(fb, out.emb_stage_bytes, k_align) : 0u;
    if (include_pool_tables) {
        out.off_bt = weights::bump_offset(
            fb, static_cast<std::size_t>(max_slots) *
                    static_cast<std::size_t>(max_pages_per_slot) * sizeof(int32_t),
            k_align);
    }
    out.off_slots = weights::bump_offset(
        fb, static_cast<std::size_t>(kernels::k_max_active_slots) * sizeof(kernels::SlotInput),
        k_align);
    out.off_trees = weights::bump_offset(
        fb, static_cast<std::size_t>(kernels::k_max_active_slots) * sizeof(kernels::TreeSpec),
        k_align);
    out.off_tree_spec = weights::bump_offset(fb, sizeof(kernels::TreeSpec), k_align);
    out.off_gdn_cnt = weights::bump_offset(
        fb, static_cast<std::size_t>(rows) * static_cast<std::size_t>(v_heads) * sizeof(int32_t),
        k_align);
    out.off_r_ws = weights::bump_offset(fb, out.router_ws.scratch_bytes, k_align);
    out.off_r_cnt = weights::bump_offset(fb, out.router_ws.counter_bytes, k_align);
    out.off_m_ws = weights::bump_offset(fb, out.moe_ws.scratch_bytes, k_align);
    out.off_m_cnt = weights::bump_offset(fb, out.moe_ws.counter_bytes, k_align);
    out.off_topk_ids = weights::bump_offset(
        fb, static_cast<std::size_t>(rows) * k_graph_top_k * sizeof(int32_t), k_align);
    out.off_topk_vals = weights::bump_offset(
        fb, static_cast<std::size_t>(rows) * k_graph_top_k * sizeof(float), k_align);
    out.total_bytes = fb.used_bytes(k_align);
    return out;
}

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                      int max_pages_per_slot = 1) noexcept;
std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                           int num_taps = 0) noexcept;

inline constexpr int k_evict_tree_m = 5;

constexpr uint8_t step_row_bucket_for(int rows) noexcept {
    if (rows <= 1) return 1;
    if (rows <= k_max_decode_m) return static_cast<uint8_t>(rows);
    if (rows <= 12) return 12;
    if (rows <= 16) return 16;
    if (rows <= 20) return 20;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    if (rows <= 48) return 48;
    if (rows <= 64) return 64;
    if (rows <= 80) return 80;
    if (rows <= 96) return 96;
    if (rows <= 112) return 112;
    return 128;
}

inline constexpr uint8_t k_step_flag_paged = 1u << 0;
inline constexpr uint8_t k_step_flag_cvec_steer = 1u << 1;
inline constexpr uint8_t k_step_flag_batch_tree = 1u << 2;
inline constexpr uint8_t k_step_flag_draft_ctx_proj = 1u << 3;
inline constexpr uint8_t k_step_flag_solo_tree = 1u << 4;
inline constexpr uint8_t k_step_flag_prefill_last = 1u << 5;

constexpr bool has_step_flag(const nn::StepKey& k, uint8_t bit) noexcept {
    return (k.flags & bit) != 0u;
}

constexpr uint8_t make_step_flags(bool paged, bool has_edit, bool draft_ctx_proj,
                                  bool solo_tree = false, bool batch_tree = false) noexcept {
    return (paged ? k_step_flag_paged : uint8_t{0}) |
           (has_edit ? k_step_flag_cvec_steer : uint8_t{0}) |
           (draft_ctx_proj ? k_step_flag_draft_ctx_proj : uint8_t{0}) |
           (solo_tree ? k_step_flag_solo_tree : uint8_t{0}) |
           (batch_tree ? k_step_flag_batch_tree : uint8_t{0});
}

struct StepKeyContext {
    kv::Format kv_format = kv::Format::bf16;
    uint32_t kv_generation = 0;
    int32_t device_index = 0;
    uint64_t active_lora_hash = 0;
    uint64_t edit_plan_hash = 0;
    bool has_taps = false;
    bool wants_final_h = false;
    bool direct_experts = false;
};

constexpr nn::StepKey make_step_key(const StepKeyContext& ctx, uint16_t bucket_rows,
                                    uint16_t bucket_slots, nn::StepHeadKind head_kind,
                                    nn::StepKind step_kind, uint8_t flags) noexcept {
    const uint64_t fam_bits =
        (ctx.has_taps ? uint64_t{1} : uint64_t{0}) | (ctx.wants_final_h ? uint64_t{2} : uint64_t{0});
    return nn::StepKey{
        .bucket_rows = bucket_rows,
        .bucket_slots = bucket_slots,
        .head_kind = static_cast<uint8_t>(head_kind),
        .step_kind = static_cast<uint8_t>(step_kind),
        .kv_format = static_cast<uint8_t>(ctx.kv_format),
        .flags = flags,
        .kv_generation = ctx.kv_generation,
        .device_index = ctx.device_index,
        .active_lora_hash = ctx.active_lora_hash,
        .edit_plan_hash = ctx.edit_plan_hash,
        .family_bits = fam_bits,
        .direct_experts = ctx.direct_experts,
    };
}

struct SoloWarmSpec {
    int rows = 1;
    nn::StepKind mode = nn::StepKind::solo_verify_only;
    nn::StepHeadKind head = nn::StepHeadKind::dense_logits;
    bool with_solo_tree = false;
    bool overlap_ctx = false;
};

struct SoloWarmConfig {
    bool fast_head = false;
    bool has_drafter = false;
    bool supports_tree = false;
    bool embed_on_host = false;
    bool kv_is_sealed = false;
    bool can_overlap_ctx = false;
    int linear_limit = k_max_decode_m;
    int cap = k_max_step_rows;
    mem::SoloWideMode solo_wide = mem::SoloWideMode::none;
};

inline void for_each_solo_warm_spec(const SoloWarmConfig& cfg,
                                    FunctionRef<bool(int)> can_overlap_for_rows,
                                    FunctionRef<void(const SoloWarmSpec&)> emit) {
    if (!cfg.has_drafter || cfg.embed_on_host || cfg.kv_is_sealed) return;
    const auto emit_one = [&](int rows, nn::StepKind mode, nn::StepHeadKind head,
                              bool with_solo_tree) {
        if (rows < 1 || rows > cfg.cap) return;
        emit({rows, mode, head, with_solo_tree, false});
        if (cfg.can_overlap_ctx && can_overlap_for_rows(rows)) {
            emit({rows, mode, head, with_solo_tree, true});
        }
    };
    const int limit = std::min(cfg.linear_limit, k_max_decode_m);
    const std::array<nn::StepHeadKind, 3> all_heads = {
        nn::StepHeadKind::pruned_argmax, nn::StepHeadKind::pruned_topk,
        nn::StepHeadKind::dense_logits};
    const std::array<nn::StepHeadKind, 1> dense_only = {nn::StepHeadKind::dense_logits};
    const std::span<const nn::StepHeadKind> heads =
        cfg.fast_head ? std::span<const nn::StepHeadKind>(all_heads)
                      : std::span<const nn::StepHeadKind>(dense_only);
    for (nn::StepHeadKind head : heads) {
        if (cfg.supports_tree) {
            for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                if (head != nn::StepHeadKind::dense_logits) {
                    emit_one(rows, nn::StepKind::solo_drafter_mega, head, true);
                }
                emit_one(rows, nn::StepKind::solo_verify_only, head, true);
            }
        }
        for (int rows = 2; rows <= limit; ++rows) {
            emit_one(rows, nn::StepKind::solo_verify_only, head, false);
        }
        for (int rows : mem::solo_wide_warm_buckets(cfg.solo_wide)) {
            if (rows > k_max_decode_m) {
                emit_one(rows, nn::StepKind::solo_verify_only, head, false);
            }
        }
    }
}

inline constexpr mem::WarmFlags k_base_warm_flags =
    mem::k_warm_second_slot | mem::k_warm_topk_verify | mem::k_warm_seal_after;

constexpr mem::WarmGraphProfile warm_graph_profile(const mem::WarmGraphProfileInput& in) noexcept {
    mem::WarmFlags flags = k_base_warm_flags;
    if (in.fast_head) flags |= mem::k_warm_fast_head;
    if (in.record_taps) flags |= mem::k_warm_record_taps;
    if (in.use_trees) flags |= mem::k_warm_trees;
    int extra_verify_solo = 0;
    int extra_verify_solo_gpu_embed = 0;
    std::uint8_t solo_wide_per_bucket = 0;
    if (in.has_drafter) {
        const int per_verify = in.record_taps ? (in.fast_head ? 6 : 2) : (in.fast_head ? 3 : 1);
        int unbucketed_linear_widths = 0;
        for (int rows = 2; rows <= k_max_decode_m; ++rows) {
            bool in_verify_buckets = false;
            for (int vb : mem::k_verify_bucket_rows) {
                if (vb == rows) {
                    in_verify_buckets = true;
                    break;
                }
            }
            if (!in_verify_buckets) ++unbucketed_linear_widths;
        }
        extra_verify_solo += unbucketed_linear_widths * per_verify;
        const int heads = in.fast_head ? 3 : 1;
        const int overlap_mult = in.record_taps ? 2 : 1;
        solo_wide_per_bucket = static_cast<std::uint8_t>(heads * overlap_mult);
        const int tree_solo = in.use_trees ? (2 * (in.fast_head ? 5 : 1)) : 0;
        const int linear_solo = (k_max_decode_m - 1) * heads;
        extra_verify_solo_gpu_embed += (tree_solo + linear_solo) * overlap_mult;
    }
    mem::WarmGraphProfile profile{
        .flags = flags,
        .max_decode_m = k_max_decode_m,
        .extra_verify_solo_graphs = extra_verify_solo,
        .extra_verify_solo_gpu_embed_graphs = extra_verify_solo_gpu_embed,
        .solo_wide_graphs_per_bucket = solo_wide_per_bucket,
        .solo_wide_requires_gpu_embed = true,
        .solo_requires_unsealed_kv = true,
    };
    mem::set_step_row_buckets(profile, k_step_row_buckets);
    return profile;
}

}  // namespace seppia::models::qwen35
