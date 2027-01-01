#pragma once

#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "seppia/engine.h"
#include "seppia/model_config.h"
#include "vision/image.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::deepseek {

inline constexpr std::string_view k_default_model_id = "deepseek-v4.1-flash";

inline constexpr int k_vocab_size = 129280;
inline constexpr int k_hidden_dim = 5120;
inline constexpr int k_num_layers = 40;
inline constexpr int k_mtp_layers = 3;
inline constexpr int k_q_heads = 64;
inline constexpr int k_head_dim = 512;
inline constexpr int k_nope_dim = 448;
inline constexpr int k_rope_dim = 64;
inline constexpr int k_q_lora_rank = 1280;
inline constexpr int k_o_lora_rank = 1024;
inline constexpr int k_o_groups = 8;
inline constexpr int k_window_tokens = 128;
inline constexpr int k_window_ring_slots = 136;
inline constexpr int k_experts = 384;
inline constexpr int k_top_k = 6;
inline constexpr int k_mtp_experts = 128;
inline constexpr int k_mtp_top_k = 3;
inline constexpr int k_moe_inter_dim = 2304;
inline constexpr int k_shared_inter_dim = 2304;
inline constexpr int k_hc_count = 4;
inline constexpr int k_hc_sinkhorn_iters = 20;
inline constexpr int k_indexer_heads = 32;
inline constexpr int k_indexer_head_dim = 128;
inline constexpr int k_indexer_topk = 512;
inline constexpr int k_candidate_block_size = 8;
inline constexpr int k_candidate_topk_blocks = 2048;
inline constexpr int k_prompt_skip_layer = 20;
inline constexpr int k_prompt_skip_tail_tokens = 2668;
inline constexpr int32_t k_dspark_noise_token_id = 128799;
inline constexpr int32_t k_image_token_id = 129264;
inline constexpr int32_t k_pad_token_id = 2;
inline constexpr int k_kv_bytes_fp8 = 920;
inline constexpr int k_kv_bytes_fp16 = 3200;
inline constexpr int k_max_context_tokens = 1048576;
inline constexpr int k_orig_max_pos = 65536;
inline constexpr int k_prefill_chunk_tokens = 256;
inline constexpr int k_max_prefill_chunk_tokens = 512;

constexpr int resolve_prefill_chunk_tokens(int profile_chunk_tokens) noexcept {
    return profile_chunk_tokens > 0
               ? std::min(profile_chunk_tokens, k_max_prefill_chunk_tokens)
               : k_prefill_chunk_tokens;
}

constexpr int resolve_window_ring_slots(int prefill_chunk_tokens) noexcept {
    return std::max(k_window_ring_slots, k_window_tokens + std::max(prefill_chunk_tokens, 0));
}

inline constexpr float k_rms_norm_eps = 1e-6f;
inline constexpr float k_mhc_rms_eps = 1e-20f;
inline constexpr float k_hc_eps = 1e-6f;
inline constexpr float k_routed_scaling_factor = 1.5f;
inline constexpr float k_swiglu_limit = 10.0f;
inline constexpr float k_rope_theta_local = 10000.0f;
inline constexpr float k_rope_theta_yarn = 160000.0f;
inline constexpr float k_yarn_factor = 16.0f;
inline constexpr float k_yarn_beta_fast = 32.0f;
inline constexpr float k_yarn_beta_slow = 1.0f;
inline constexpr float k_yarn_mscale = 1.0f;

inline constexpr int k_engram_max_ngram = 4;
inline constexpr int k_engram_heads_per_ngram = 8;
inline constexpr int k_engram_total_heads = 24;
inline constexpr int k_engram_head_dim = 256;
inline constexpr int k_engram_embed_dim = 6144;
inline constexpr int k_engram_vocab_base = 16000000;
inline constexpr std::array<int, 2> k_default_engram_layers = {1, 14};
inline constexpr std::array<int, 4> k_default_kv_sources = {2, 8, 14, 20};
inline constexpr std::array<int, 3> k_default_tap_layers = {37, 38, 39};

inline constexpr int k_vit_hidden = 1024;
inline constexpr int k_vit_layers = 32;
inline constexpr int k_vit_heads = 16;
inline constexpr int k_vit_head_dim = 64;
inline constexpr int k_vit_inter = 2816;
inline constexpr int k_vit_patch_size = 14;
inline constexpr int k_vit_merge_size = 3;

inline constexpr vision::GridSpec k_vision_grid{
    .tile_px = k_vit_patch_size * k_vit_merge_size,
    .row_extra_tokens = 1,
    .image_extra_tokens = 2,
    .min_pixels = 295936,
    .max_tokens = 1024,
};

constexpr ModelConfig default_config() noexcept {
    return ModelConfig{
        .hidden = k_hidden_dim,
        .num_layers = k_num_layers,
        .num_visits = k_num_layers,
        .full_visits = k_num_layers,
        .sliding_visits = 0,
        .q_heads = k_q_heads,
        .kv_heads = 1,
        .head_dim = k_head_dim,
        .sliding_window = k_window_tokens,
        .inter_size = k_moe_inter_dim,
        .experts = k_experts,
        .top_k = k_top_k,
        .vocab_size = k_vocab_size,
        .vocab_padded = k_vocab_size,
        .rotary_dim = k_rope_dim,
        .shared_inter_size = k_shared_inter_dim,
        .hc_count = k_hc_count,
        .hc_lowrank = 0,
        .full_attn_interval = 0,
        .gdn_k_heads = 0,
        .gdn_v_heads = 0,
        .gdn_head_dim = 0,
        .gdn_conv_k = 0,
        .indexer_q_heads = k_indexer_heads,
        .indexer_kv_heads = 1,
        .indexer_head_dim = k_indexer_head_dim,
        .indexer_budget = k_indexer_topk,
        .indexer_compress_ratio = 2,
        .ple_layer_idx = 1,
        .ple_embed_dim = k_engram_embed_dim,
        .ple_ngram_size = k_engram_max_ngram,
        .ple_heads_per_ngram = k_engram_heads_per_ngram,
        .ple_conv_k = 0,
        .ple_eos_token_id = 1,
        .ple_image_token_id = k_image_token_id,
        .ple_vocab_base = k_engram_vocab_base,
        .ple_vocab_divisor = 0,
        .q_lora_rank = k_q_lora_rank,
        .o_lora_rank = k_o_lora_rank,
        .o_groups = k_o_groups,
        .num_nextn_predict_layers = k_mtp_layers,
        .candidate_topk_blocks = k_candidate_topk_blocks,
        .candidate_block_size = k_candidate_block_size,
        .hc_sinkhorn_iters = k_hc_sinkhorn_iters,
        .kv_bytes_per_token_fp8 = k_kv_bytes_fp8,
        .kv_bytes_per_token_fp16 = k_kv_bytes_fp16,
        .routed_scaling_factor = k_routed_scaling_factor,
        .swiglu_limit = k_swiglu_limit,
        .hc_eps = k_hc_eps,
        .yarn_rope_theta = k_rope_theta_yarn,
        .yarn_factor = k_yarn_factor,
        .yarn_beta_fast = k_yarn_beta_fast,
        .yarn_beta_slow = k_yarn_beta_slow,
        .yarn_mscale = k_yarn_mscale,
        .orig_max_pos = k_orig_max_pos,
        .max_position_embeddings = k_max_context_tokens,
        .rope_theta = k_rope_theta_local,
        .rms_norm_eps = k_rms_norm_eps,
        .rope_kind = RopeKind::interleaved,
        .router_score = RouterScore::softplus_sqrt,
        .has_vision = true,
        .has_mtp = true,
        .max_mtp_depth = k_mtp_layers,
    };
}

enum ForwardFlag : std::uint32_t {
    k_fwd_none = 0u,
    k_fwd_embed = 1u << 0,
    k_fwd_head = 1u << 1,
    k_fwd_preuploaded_engram = 1u << 2,
    k_fwd_record_verify_history = 1u << 3,
    k_fwd_skip_ffn = 1u << 4,
    k_fwd_prefill = 1u << 5,
    k_fwd_record_taps = 1u << 6,
    k_fwd_logits_last_row_only = 1u << 7,
    k_fwd_allow_prompt_skip = 1u << 8,
    k_fwd_kv_resident = 1u << 9,
};
using ForwardFlags = std::uint32_t;

constexpr bool has_forward_flag(ForwardFlags flags, ForwardFlag f) noexcept {
    return (flags & static_cast<ForwardFlags>(f)) != 0u;
}

inline constexpr std::array<int, 5> k_verify_widths = {1, 2, 3, 4, 5};
inline constexpr int k_verify_width_count = static_cast<int>(k_verify_widths.size());

struct StepKeySpec {
    int m = 1;
    int island = -1;
    int batch_bucket_slots = 1;
    ForwardFlags flags = k_fwd_none;
    bool is_multi_slot = false;
};

struct StepKeyContext {
    std::uint8_t kv_format = 0;
    std::uint32_t kv_generation = 0;
    int device_index = 0;
    std::uint64_t active_lora_hash = 0;
    std::uint64_t edit_plan_hash = 0;
    bool kv_resident_active = false;
    int pending_pos = 0;
    int max_compress_ratio = 1;
    std::uint32_t source_mode_mask = 0u;
};

constexpr int l2_select_threshold(const ModelConfig& cfg) noexcept {
    const int topk_blocks =
        cfg.candidate_topk_blocks > 0 ? cfg.candidate_topk_blocks : k_candidate_topk_blocks;
    const int block_sz =
        cfg.candidate_block_size > 0 ? cfg.candidate_block_size : k_candidate_block_size;
    return topk_blocks * block_sz;
}

constexpr std::uint32_t compute_source_mode_mask(std::span<const int> ratios,
                                                 std::span<const int> compress_lens, int pos, int m,
                                                 int l2_thresh) noexcept {
    std::uint32_t mask = 0u;
    const std::size_t n = std::min<std::size_t>(std::min(ratios.size(), compress_lens.size()), 16u);
    for (std::size_t si = 0; si < n; ++si) {
        const int r = std::max(1, ratios[si]);
        const int delta = (pos + m) / r - pos / r;
        const int post_comp = compress_lens[si] + delta;
        const std::uint32_t mode = (post_comp > l2_thresh) ? 1u : 0u;
        mask |= (mode << (static_cast<unsigned>(si) * 2u));
    }
    return mask;
}

inline std::vector<std::uint32_t> reachable_l2_source_masks(
    std::span<const int> source_ratios, std::span<const int> source_max_comp_rows,
    int l2_thresh) {
    std::vector<std::uint32_t> masks;
    masks.push_back(0u);
    const std::size_t n =
        std::min<std::size_t>(std::min(source_ratios.size(), source_max_comp_rows.size()), 16u);
    std::vector<int> thresholds;
    thresholds.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const int r = std::max(1, source_ratios[i]);
        if (source_max_comp_rows[i] > l2_thresh) {
            thresholds.push_back((l2_thresh + 1) * r);
        }
    }
    std::sort(thresholds.begin(), thresholds.end());
    thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
    for (int thresh_tok : thresholds) {
        std::uint32_t mask = 0u;
        for (std::size_t i = 0; i < n; ++i) {
            const int r = std::max(1, source_ratios[i]);
            if (source_max_comp_rows[i] > l2_thresh && (thresh_tok / r) > l2_thresh) {
                mask |= (1u << (static_cast<unsigned>(i) * 2u));
            }
        }
        if (std::find(masks.begin(), masks.end(), mask) == masks.end()) {
            masks.push_back(mask);
        }
    }
    return masks;
}

constexpr nn::StepKey make_step_key(const StepKeyContext& ctx, const StepKeySpec& spec) noexcept {
    std::uint32_t source_mode_mask = 0u;
    std::uint16_t pos_mode = 0u;
    if (!spec.is_multi_slot && spec.batch_bucket_slots <= 1) {
        const int max_r = std::max(1, ctx.max_compress_ratio);
        pos_mode = static_cast<std::uint16_t>(ctx.pending_pos % max_r);
        source_mode_mask = ctx.source_mode_mask;
    }
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (has_forward_flag(spec.flags, k_fwd_record_taps) ? 1u : 0u) |
        (has_forward_flag(spec.flags, k_fwd_record_verify_history) ? 2u : 0u) | 4u |
        (ctx.kv_resident_active ? 8u : 0u) | (spec.is_multi_slot ? 16u : 0u));
    const std::uint8_t step_kind =
        static_cast<std::uint8_t>((!spec.is_multi_slot && spec.batch_bucket_slots <= 1 && spec.m > 1)
                                      ? nn::StepKind::solo_verify_only
                                      : nn::StepKind::linear_decode);
    const std::uint64_t family_bits =
        static_cast<std::uint64_t>(source_mode_mask) |
        (static_cast<std::uint64_t>(pos_mode) << 32u) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(spec.island + 1)) << 48u);
    return nn::StepKey{
        .bucket_rows = static_cast<std::uint16_t>(spec.m),
        .bucket_slots = static_cast<std::uint16_t>(spec.batch_bucket_slots),
        .head_kind = static_cast<std::uint8_t>(nn::StepHeadKind::dense_logits),
        .step_kind = step_kind,
        .kv_format = ctx.kv_format,
        .flags = flags,
        .kv_generation = ctx.kv_generation,
        .device_index = ctx.device_index,
        .active_lora_hash = ctx.active_lora_hash,
        .edit_plan_hash = ctx.edit_plan_hash,
        .family_bits = family_bits,
    };
}

struct SoloWarmSpec {
    int width = 1;
    int pos = 0;
    bool record_verify_history = false;
    std::uint32_t source_mode_mask = 0u;
};

struct SoloWarmConfig {
    bool decode1 = true;
    bool has_drafter = false;
    int max_compress_ratio = 1;
    std::span<const int> verify_row_buckets{};
    std::span<const std::uint32_t> source_mode_masks{};
};

template <typename Fn>
inline void for_each_solo_warm_spec(const SoloWarmConfig& cfg, Fn&& emit) {
    const int max_r = std::max(1, cfg.max_compress_ratio);
    const std::array<std::uint32_t, 1> default_masks{0u};
    const std::span<const std::uint32_t> masks =
        cfg.source_mode_masks.empty() ? std::span<const std::uint32_t>(default_masks)
                                      : cfg.source_mode_masks;
    for (std::uint32_t mask : masks) {
        for (int width : k_verify_widths) {
            const bool requested =
                std::ranges::find(cfg.verify_row_buckets, width) != cfg.verify_row_buckets.end();
            if (width == 1 ? !cfg.decode1 : (!requested && !cfg.has_drafter)) continue;
            for (int pos = 0; pos < max_r; ++pos) {
                emit({width, pos, width > 1, mask});
                if (width == 1 && cfg.has_drafter) {
                    emit({1, pos, true, mask});
                }
            }
        }
    }
}

inline constexpr mem::WarmFlags k_base_warm_flags =
    mem::k_warm_second_slot | mem::k_warm_seal_after;

constexpr mem::WarmGraphProfile warm_graph_profile(const mem::WarmGraphProfileInput& in) noexcept {
    const int r = in.max_compress_ratio > 1 ? in.max_compress_ratio : 1;
    const int l2_masks = in.has_sparse_attn ? (r >= 4 ? 4 : 3) : 1;
    const int islands =
        in.staged_ple ? static_cast<int>(k_default_engram_layers.size()) + 1 : 1;
    const int width_variants = in.has_drafter ? (k_verify_width_count + 1) : 1;
    const int extra_solo = std::max(0, width_variants * r * l2_masks * islands - 1);
    return mem::WarmGraphProfile{
        .flags = k_base_warm_flags,
        .max_decode_m = 0,
        .max_verify_rows_cap = 0,
        .extra_solo_graphs = extra_solo,
    };
}

}  // namespace seppia::models::deepseek
