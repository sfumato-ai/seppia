#pragma once

#include "core/math.h"
#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "models/qwen4/kernels/ple_tree.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "seppia/function_ref.h"
#include "seppia/gpu_facts.h"
#include "nn/dispatch.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "spec/round.h"
#include "weights/io/wire_type.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::models::qwen4 {

inline constexpr int k_hidden = 2048;
inline constexpr int k_layers = 40;
inline constexpr int k_full_interval = 4;
inline constexpr int k_full_layers = 10;
inline constexpr int k_gdn_layers = 30;
inline constexpr int k_hc_count = 4;
inline constexpr int k_hc_lowrank = 256;
inline constexpr int k_hc_dim = k_hc_count * k_hidden;

inline constexpr int k_q_heads = 16;
inline constexpr int k_kv_heads = 2;
inline constexpr int k_head_dim = 256;
inline constexpr int k_rotary_dim = 64;

inline constexpr int k_gdn_k_heads = 16;
inline constexpr int k_gdn_v_heads = 32;
inline constexpr int k_gdn_head_dim = 128;
inline constexpr int k_gdn_conv_k = 4;
inline constexpr int k_gdn_key_dim = k_gdn_k_heads * k_gdn_head_dim;
inline constexpr int k_gdn_val_dim = k_gdn_v_heads * k_gdn_head_dim;
inline constexpr int k_gdn_qkv_dim = 2 * k_gdn_key_dim + k_gdn_val_dim;

inline constexpr int k_idx_q_heads = 4;
inline constexpr int k_idx_kv_heads = 1;
inline constexpr int k_idx_head_dim = 128;
inline constexpr int k_idx_budget = 2048;
inline constexpr int k_idx_compress = 4;
inline constexpr int k_idx_top_blocks = k_idx_budget / k_idx_compress;

inline constexpr int k_experts = 256;
inline constexpr int k_top_k = 8;
inline constexpr int k_moe_inter = 512;
inline constexpr int k_shared_inter = 512;

inline constexpr int k_ple_layer = 1;
inline constexpr int k_ple_embed_dim = 2048;
inline constexpr int k_ple_ngram_size = 3;
inline constexpr int k_ple_heads_per_ngram = 8;
inline constexpr int k_ple_n_heads = (k_ple_ngram_size - 1) * k_ple_heads_per_ngram;
inline constexpr int k_ple_head_dim = k_ple_embed_dim / k_ple_n_heads;
inline constexpr int k_ple_conv_k = 4;
inline constexpr int k_ple_conv_hist = (k_ple_conv_k - 1) * k_ple_ngram_size;

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_evict_tree_m = 5;
inline constexpr int k_max_ple_ngram = 4;
inline constexpr int k_max_ple_heads = 32;
inline constexpr int k_max_prefill_chunk_tokens = 16384;
inline constexpr int k_min_vram_clamped_chunk = 2048;
inline constexpr std::size_t k_ple_ring_floor_bytes = std::size_t{8} << 20;
inline constexpr std::size_t k_ple_ring_default_cap_bytes = std::size_t{32} << 20;
inline constexpr std::size_t k_ple_ring_max_cap_bytes = std::size_t{128} << 20;
inline constexpr std::size_t k_ple_ring_align_bytes = 256;
inline constexpr int k_ple_async_min_tokens = 256;
inline constexpr std::size_t k_qwen4_base_pinned_ram_bytes = std::size_t{192} << 20;

constexpr bool needs_ple_staging_ring(bool has_ple, bool ple_uva_active,
                                      int prefill_chunk_tokens) noexcept {
    return has_ple && (!ple_uva_active || prefill_chunk_tokens >= k_ple_async_min_tokens);
}

constexpr bool should_note_ple_mmap_fallback(PleIoPreference requested_io,
                                             PleIoPreference resolved_io,
                                             const gpu::Facts& facts) noexcept {
    return !facts.is_unified_memory && requested_io == PleIoPreference::auto_pick &&
           resolved_io == PleIoPreference::mmap;
}

struct PleRingBudget {
    int chunk_tokens = 0;
    int min_step_rows = 1;
    std::size_t per_tok_bytes = 0;
    std::size_t vram_bytes = 0;
    std::size_t ram_avail_bytes = 0;
    std::size_t ram_headroom_bytes = 0;
    std::size_t host_pin_limit_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<PleRingBudget>);

constexpr std::size_t choose_ple_ring_bytes(const PleRingBudget& in) noexcept {
    if (in.per_tok_bytes == 0u) return 0u;
    const int min_rows = std::max(1, in.min_step_rows);
    const int chunk = std::max(min_rows, std::min(in.chunk_tokens, k_max_prefill_chunk_tokens));
    const std::size_t max_aligned =
        std::numeric_limits<std::size_t>::max() - (k_ple_ring_align_bytes - 1u);
    const std::size_t min_bytes =
        in.per_tok_bytes > max_aligned / static_cast<std::size_t>(min_rows)
            ? max_aligned
            : static_cast<std::size_t>(min_rows) * in.per_tok_bytes;
    const std::size_t want_bytes =
        in.per_tok_bytes > max_aligned / static_cast<std::size_t>(chunk)
            ? max_aligned
            : static_cast<std::size_t>(chunk) * in.per_tok_bytes;

    std::size_t cap_bytes =
        in.vram_bytes > 0u
            ? std::clamp(in.vram_bytes / std::size_t{768}, k_ple_ring_floor_bytes,
                         k_ple_ring_max_cap_bytes)
            : k_ple_ring_default_cap_bytes;

    if (in.ram_avail_bytes > 0u || in.ram_headroom_bytes > 0u) {
        const std::size_t ram_excess =
            in.ram_avail_bytes > in.ram_headroom_bytes
                ? (in.ram_avail_bytes - in.ram_headroom_bytes)
                : std::size_t{0};
        const std::size_t ram_slot_cap = ram_excess / std::size_t{2};
        cap_bytes = std::min(cap_bytes, std::max(k_ple_ring_floor_bytes, ram_slot_cap));
    }
    if (in.host_pin_limit_bytes > 0u) {
        const std::size_t pin_slot_cap = in.host_pin_limit_bytes / std::size_t{16};
        cap_bytes = std::min(cap_bytes, std::max(k_ple_ring_floor_bytes, pin_slot_cap));
    }

    const std::size_t bounded = std::max(min_bytes, std::min(want_bytes, cap_bytes));
    return math::align_up(bounded, k_ple_ring_align_bytes);
}

constexpr bool is_full_attn(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 && ((layer + 1) % interval) == 0;
}

constexpr int full_attn_index(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer / interval) : layer;
}

constexpr int gdn_index(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer - (layer + 1) / interval) : 0;
}

constexpr int num_full_layers(const ModelConfig& cfg) noexcept {
    const int iv = cfg.full_attn_interval > 0 ? cfg.full_attn_interval : k_full_interval;
    return cfg.num_layers / iv;
}

constexpr int num_gdn_layers(const ModelConfig& cfg) noexcept {
    return cfg.num_layers - num_full_layers(cfg);
}

struct KvLayerBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;

    constexpr std::size_t sum() const noexcept { return k + v + aux + pool; }
};

constexpr std::size_t qsa_pool_bytes_per_token(const ModelConfig& cfg) noexcept {
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    return static_cast<std::size_t>(num_full_layers(cfg)) *
           static_cast<std::size_t>(hd / ratio);
}

constexpr KvLayerBytes single_layer_kv_bytes(kv::Format fmt, int tokens,
                                             const ModelConfig& cfg) noexcept {
    if (!kv::is_supported_format(fmt) || tokens <= 0) return {};
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    return {seppia::kernels::attn::gqa_k_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            seppia::kernels::attn::gqa_v_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            seppia::kernels::attn::gqa_aux_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

constexpr std::size_t kv_cache_bytes(kv::Format fmt, int max_ctx_tokens,
                                     const ModelConfig& cfg) noexcept {
    if (!kv::is_supported_format(fmt) || max_ctx_tokens <= 0) return 0;
    const KvLayerBytes lb = single_layer_kv_bytes(fmt, max_ctx_tokens, cfg);
    return static_cast<std::size_t>(num_full_layers(cfg)) * (lb.k + lb.v + lb.aux) +
           kv::fixed_bytes(fmt, cfg);
}

constexpr std::size_t qsa_index_bytes(int max_ctx_tokens, const ModelConfig& cfg) noexcept {
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t max_blocks = static_cast<std::size_t>((max_ctx_tokens + ratio - 1) / ratio);
    const std::size_t tail_bytes = static_cast<std::size_t>(ratio) * static_cast<std::size_t>(hd) *
                                   sizeof(float);
    const std::size_t pool_bytes = max_blocks * static_cast<std::size_t>(hd);
    return static_cast<std::size_t>(num_full_layers(cfg)) * (tail_bytes + pool_bytes);
}

constexpr std::size_t ple_conv_state_elems(const ModelConfig& cfg) noexcept {
    if (cfg.ple_layer_idx < 0) return 0;
    const int ck = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    const int ng = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    const int hc = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    return static_cast<std::size_t>((ck - 1) * ng) * static_cast<std::size_t>(hc * cfg.hidden);
}

constexpr std::size_t ple_conv_state_bytes(const ModelConfig& cfg) noexcept {
    return ple_conv_state_elems(cfg) * sizeof(float);
}

constexpr std::size_t qsa_tail_slot_stride_elems(const ModelConfig& cfg) noexcept {
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    return math::align_up(static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd),
                          std::size_t{64});
}

constexpr std::size_t ple_conv_slot_stride_elems(const ModelConfig& cfg, bool has_ple) noexcept {
    return has_ple ? math::align_up(ple_conv_state_elems(cfg), std::size_t{64}) : std::size_t{0};
}

struct MegaRollbackLayout {
    static constexpr std::size_t k_align_bytes = 256;
    std::size_t ple_bytes = 0;
    std::size_t qsa_layer_bytes = 0;
    std::size_t seal_bytes = 0;
    std::size_t ple_offset = 0;
    std::array<std::size_t, kv::k_max_full_visits> qsa_offsets{};
    std::size_t seal_offset = 0;
    std::size_t total_bytes = 0;
};

constexpr MegaRollbackLayout plan_mega_rollback_arena(const ModelConfig& cfg, kv::Format kv_fmt,
                                                      bool has_ple) noexcept {
    MegaRollbackLayout out{};
    const int full_layers = std::clamp(num_full_layers(cfg), 0, kv::k_max_full_visits);
    out.ple_bytes = ple_conv_slot_stride_elems(cfg, has_ple) * sizeof(float);
    out.qsa_layer_bytes =
        full_layers > 0 ? qsa_tail_slot_stride_elems(cfg) * sizeof(float) : std::size_t{0};
    out.seal_bytes =
        (kv::is_sealed(kv_fmt) && full_layers > 0)
            ? static_cast<std::size_t>(full_layers) * 2u *
                  static_cast<std::size_t>(std::max(0, cfg.kv_heads)) *
                  static_cast<std::size_t>(kv::k_seal_ring_tokens) *
                  static_cast<std::size_t>(std::max(0, cfg.head_dim)) * sizeof(uint16_t)
            : std::size_t{0};
    if (out.ple_bytes == 0 && out.qsa_layer_bytes == 0 && out.seal_bytes == 0) return out;
    std::size_t cursor = 0;
    auto push = [&](std::size_t bytes) noexcept {
        const std::size_t off = math::align_up(cursor, MegaRollbackLayout::k_align_bytes);
        cursor = off + bytes;
        return off;
    };
    if (out.ple_bytes > 0) out.ple_offset = push(out.ple_bytes);
    if (out.qsa_layer_bytes > 0) {
        for (int f = 0; f < full_layers; ++f) {
            out.qsa_offsets[static_cast<std::size_t>(f)] = push(out.qsa_layer_bytes);
        }
    }
    if (out.seal_bytes > 0) out.seal_offset = push(out.seal_bytes);
    out.total_bytes = math::align_up(cursor, MegaRollbackLayout::k_align_bytes);
    return out;
}

constexpr std::size_t mega_rollback_arena_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                                bool has_ple) noexcept {
    return plan_mega_rollback_arena(cfg, kv_fmt, has_ple).total_bytes;
}

struct Fp8BlockExpertPlanes {
    std::size_t gate_w_bytes = 0;
    std::size_t gate_sc_bytes = 0;
    std::size_t down_w_bytes = 0;
    std::size_t down_sc_bytes = 0;
    std::size_t w13_total_bytes = 0;
    std::size_t w13_scale_total_bytes = 0;
    std::size_t w2_total_bytes = 0;
    std::size_t w2_scale_total_bytes = 0;

    constexpr std::size_t aligned_total_bytes() const noexcept {
        return math::align_up(w13_total_bytes, std::size_t{256}) +
               math::align_up(w13_scale_total_bytes, std::size_t{256}) +
               math::align_up(w2_total_bytes, std::size_t{256}) +
               math::align_up(w2_scale_total_bytes, std::size_t{256});
    }
};

constexpr Fp8BlockExpertPlanes fp8_block_expert_planes(int num_experts, int inter,
                                                       int hidden) noexcept {
    Fp8BlockExpertPlanes p{};
    if (num_experts <= 0 || inter <= 0 || hidden <= 0 || (inter % 128) != 0 ||
        (hidden % 128) != 0) {
        return p;
    }
    const auto e = static_cast<std::size_t>(num_experts);
    const auto i = static_cast<std::size_t>(inter);
    const auto h = static_cast<std::size_t>(hidden);
    p.gate_w_bytes = i * h;
    p.gate_sc_bytes = (i / 128u) * (h / 128u) * sizeof(float);
    p.down_w_bytes = h * i;
    p.down_sc_bytes = (h / 128u) * (i / 128u) * sizeof(float);
    p.w13_total_bytes = e * 2u * p.gate_w_bytes;
    p.w13_scale_total_bytes = e * 2u * p.gate_sc_bytes;
    p.w2_total_bytes = e * p.down_w_bytes;
    p.w2_scale_total_bytes = e * p.down_sc_bytes;
    return p;
}

inline constexpr int k_max_step_rows = 128;
inline constexpr int k_tight_gdn_stash_rows = 48;

constexpr std::size_t gdn_stash_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                          bool has_ple) noexcept {
    const int k_heads = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int hidden = std::max(1, cfg.hidden);
    const int hc_dim = hc_count * hidden;
    const int idx_kv_heads =
        cfg.indexer_kv_heads > 0 ? cfg.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t gdn_layers = static_cast<std::size_t>(std::max(0, num_gdn_layers(cfg)));
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, num_full_layers(cfg)));

    const std::size_t gdn_row =
        2u * gdn_layers * static_cast<std::size_t>(2 * qkv_dim + 2 * v_heads) * sizeof(uint16_t);
    const std::size_t ple_row =
        has_ple ? static_cast<std::size_t>(hc_dim) * sizeof(uint16_t) : std::size_t{0};
    const std::size_t qsa_row =
        full_layers * static_cast<std::size_t>(idx_kv_heads * idx_hd) * sizeof(uint16_t);
    const std::size_t seal_row =
        kv::is_sealed(kv_fmt)
            ? full_layers * 2u * static_cast<std::size_t>(cfg.kv_heads * cfg.head_dim) *
                  sizeof(uint16_t)
            : std::size_t{0};
    return gdn_row + ple_row + qsa_row + seal_row;
}

constexpr int resolve_gdn_stash_rows(int max_slots, int fitted_spec_verify_rows,
                                     bool has_drafter) noexcept {
    const int clamped_slots = std::max(1, max_slots);
    const int base_rows = std::max(clamped_slots, fitted_spec_verify_rows);
    const int target = has_drafter ? std::max(base_rows, k_tight_gdn_stash_rows) : base_rows;
    return target > k_max_step_rows ? k_max_step_rows : target;
}

inline constexpr std::array<uint8_t, 13> k_step_row_buckets = {
    1, 4, 8, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};

constexpr uint8_t pick_step_row_bucket(int rows) noexcept {
    for (auto bucket : k_step_row_buckets) {
        if (rows <= bucket) return bucket;
    }
    return k_step_row_buckets.back();
}

constexpr uint8_t pick_solo_verify_rows(int rows) noexcept {
    if (rows <= k_max_decode_m) {
        return static_cast<uint8_t>(rows > 1 ? rows : 1);
    }
    return pick_step_row_bucket(rows);
}

inline constexpr uint8_t k_head_prefill_last = 3u;

inline constexpr uint8_t k_step_flag_paged = 1u << 0;
inline constexpr uint8_t k_step_flag_cvec_steer = 1u << 1;
inline constexpr uint8_t k_step_flag_has_modifiers = 1u << 2;
inline constexpr uint8_t k_step_flag_has_bitmask = 1u << 3;
inline constexpr uint8_t k_step_flag_sparse_qsa = 1u << 4;
inline constexpr uint8_t k_step_flag_draft_ctx_proj = 1u << 5;
inline constexpr uint8_t k_step_flag_batch_tree = 1u << 6;
inline constexpr uint8_t k_step_flag_kv_resident = 1u << 7;

constexpr bool step_key_paged(const nn::StepKey& k) noexcept {
    return (k.flags & k_step_flag_paged) != 0u;
}
constexpr bool step_key_uses_solo_stash(const nn::StepKey& k, kv::Format format,
                                        int full_layers) noexcept {
    return k.step_kind == static_cast<uint8_t>(nn::StepKind::solo_verify_only) &&
           k.bucket_rows > k_qwen4_max_tree_nodes && step_key_paged(k) &&
           kv::is_sealed(format) && full_layers > 0;
}
constexpr bool step_key_sparse_qsa(const nn::StepKey& k) noexcept {
    return (k.flags & k_step_flag_sparse_qsa) != 0u;
}
constexpr bool step_key_draft_ctx_proj(const nn::StepKey& k) noexcept {
    return (k.flags & k_step_flag_draft_ctx_proj) != 0u;
}
constexpr bool step_key_batch_tree(const nn::StepKey& k) noexcept {
    return (k.flags & k_step_flag_batch_tree) != 0u;
}
constexpr uint8_t step_key_ple_slot(const nn::StepKey& k) noexcept {
    return static_cast<uint8_t>(k.family_bits & 0xFFu);
}

static_assert(k_qwen4_max_tree_nodes == k_max_decode_m);
static_assert(k_step_row_buckets.back() == k_max_step_rows);

constexpr bool valid_solo_commit(int live_rows, int keep_rows) noexcept {
    return keep_rows > 0 && keep_rows <= live_rows && live_rows <= k_max_step_rows;
}

inline constexpr int k_fp8_decode_strip_m = seppia::kernels::dense::k_fp8_decode_strip_m;

constexpr bool should_chunk_fp8_decode_a16(bool is_prefill, bool is_fp8, int rows,
                                           int fp8_a16_max_m = k_fp8_decode_strip_m) noexcept {
    return !is_prefill && is_fp8 && rows > fp8_a16_max_m && rows <= k_max_step_rows;
}

constexpr int decode_linear_chunk_rows(bool is_prefill, weights::QuantFormat fmt,
                                       int rows) noexcept {
    if (is_prefill || rows <= 0 || rows > k_max_step_rows) return 0;
    if (fmt == weights::QuantFormat::fp8 && rows > k_fp8_decode_strip_m) {
        return k_fp8_decode_strip_m;
    }
    if (rows > seppia::kernels::dense::k_max_batch_decode_m) {
        return seppia::kernels::dense::k_max_batch_decode_m;
    }
    return 0;
}

struct MropeImageSpan {
    int token_pos = 0;
    int grid_h = 0;
    int grid_w = 0;
};

struct MropePositions {
    int base_pos = 0;
    int64_t rope_pos_delta = 0;
    std::vector<int32_t> thw;
};

inline MropePositions build_mrope_positions(int start_pos, int total_tokens, int64_t prev_delta,
                                            std::span<const MropeImageSpan> images) {
    if (total_tokens <= 0) return MropePositions{std::max(0, start_pos), prev_delta, {}};
    const int full_len = start_pos + total_tokens;
    const bool incremental =
        (start_pos > 0 && (images.empty() || images[0].token_pos >= start_pos));
    const int base_pos = incremental ? start_pos : 0;
    int p = incremental ? static_cast<int>(static_cast<int64_t>(start_pos) + prev_delta) : 0;
    MropePositions out{};
    out.base_pos = base_pos;
    out.thw.resize(static_cast<std::size_t>(full_len - base_pos) * 3u);
    std::size_t img_idx = 0;
    for (int pos = base_pos; pos < full_len;) {
        if (img_idx < images.size() && pos == images[img_idx].token_pos) {
            const MropeImageSpan& image = images[img_idx++];
            if (image.grid_h <= 0 || image.grid_w <= 0) continue;
            const int image_tokens = image.grid_h * image.grid_w;
            for (int j = 0; j < image_tokens && pos + j < full_len; ++j) {
                const std::size_t offset = static_cast<std::size_t>(pos + j - base_pos) * 3u;
                out.thw[offset + 0] = p;
                out.thw[offset + 1] = p + j / image.grid_w;
                out.thw[offset + 2] = p + j % image.grid_w;
            }
            pos += image_tokens;
            p += std::max(image.grid_w, image.grid_h);
        } else {
            const std::size_t offset = static_cast<std::size_t>(pos - base_pos) * 3u;
            out.thw[offset + 0] = out.thw[offset + 1] = out.thw[offset + 2] = p++;
            ++pos;
        }
    }
    out.rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    return out;
}

inline constexpr std::size_t k_decode_scratch_bf16_hidden_vecs = 176u;

constexpr std::size_t decode_scratch_row_bytes(const ModelConfig& cfg) noexcept {
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t logits_row =
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);
    return logits_row + hidden * k_decode_scratch_bf16_hidden_vecs * sizeof(uint16_t);
}

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                      int max_pages_per_slot = 1) noexcept;
std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                           int num_taps = 0) noexcept;

namespace kernels {

constexpr bool supports_ple_uva_storage(weights::Storage storage) noexcept {
    return storage == weights::Storage::f32 || storage == weights::Storage::f16 ||
           storage == weights::Storage::bf16 || storage == weights::Storage::fp8_e4m3 ||
           storage == weights::Storage::q4_0 || storage == weights::Storage::q4_1 ||
           storage == weights::Storage::q5_0 || storage == weights::Storage::q5_1 ||
           storage == weights::Storage::q8_0 || storage == weights::Storage::iq4_nl;
}

}  // namespace kernels

constexpr bool can_map_ple(weights::Storage storage, int head_dim) noexcept {
    return head_dim > 0 && head_dim % 32 == 0 && kernels::supports_ple_uva_storage(storage);
}

constexpr bool supports_device_drafts(bool embed_on_host, bool has_ple, bool ple_uva) noexcept {
    return !embed_on_host && (!has_ple || ple_uva);
}

struct SoloTreeVerifyInput {
    bool kv_resident_active = false;
    bool drafter_supports_tree = false;
    bool embed_on_host = false;
    bool tree_ple_ok = false;
    bool tree_kv_ok = false;
    bool has_modifiers = false;
    nn::HeadSampleQuery head_query{};
    bool dense_tree = false;
};

constexpr bool can_solo_tree_verify(const SoloTreeVerifyInput& in) noexcept {
    return !in.kv_resident_active && in.drafter_supports_tree && !in.embed_on_host &&
           in.tree_ple_ok && in.tree_kv_ok && !in.has_modifiers &&
           nn::supports_graphed_tree_verify(in.head_query, in.dense_tree);
}

constexpr bool allows_solo_fastpath(const SoloTreeVerifyInput& in) noexcept {
    if (in.kv_resident_active) return false;
    if (!in.drafter_supports_tree) return true;
    return can_solo_tree_verify(in);
}

struct SoloVerifyModeInput {
    bool supports_tree = false;
    bool fast_greedy = false;
    bool fast_topk = false;
    bool dense_tree = false;
    bool sealed_kv_wide_ready = false;
    int pos = 0;
    int indexer_compress_ratio = k_idx_compress;
    bool wants_sparse_qsa = false;
};

constexpr spec::VerifyMode plan_solo_verify_mode(const SoloVerifyModeInput& in) noexcept {
    spec::VerifyCaps caps = spec::VerifyCaps::none;
    if (in.supports_tree) {
        if (in.fast_greedy) caps = caps | spec::VerifyCaps::tree_greedy;
        if (in.fast_topk) caps = caps | spec::VerifyCaps::tree_topk;
        if (in.dense_tree) caps = caps | spec::VerifyCaps::tree_dense;
        if (in.fast_greedy || in.fast_topk) caps = caps | spec::VerifyCaps::solo_mega_graph;
    }
    if (in.fast_greedy || in.fast_topk) {
        caps = caps | spec::VerifyCaps::wide_linear_verify | spec::VerifyCaps::cascade_two_pass;
        if (in.fast_topk) caps = caps | spec::VerifyCaps::wide_sampled;
        if (in.sealed_kv_wide_ready) caps = caps | spec::VerifyCaps::sealed_kv_wide;
    }
    bool allow_branch = in.supports_tree;
    if (allow_branch && in.wants_sparse_qsa) {
        const int ratio =
            in.indexer_compress_ratio > 0 ? in.indexer_compress_ratio : k_idx_compress;
        if (ratio > 1) {
            const int rem = ratio - (in.pos >= 0 ? (in.pos % ratio) : 0);
            if (rem <= k_max_decode_m) allow_branch = false;
        }
    }
    const int wide_rows = (!in.fast_greedy && in.fast_topk) ? mem::k_max_pruned_batch_rows : -1;
    return spec::VerifyMode{.caps = caps,
                            .allow_branching_tree = allow_branch,
                            .prepared_wide_rows = wide_rows};
}

constexpr bool dense_no_splitk_non_fp8(const weights::Dense& w, int tokens, int eff_sms) noexcept {
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        return tokens > 32 || ((w.rows + 15) / 16) >= eff_sms || (w.cols >> 5) < 32;
    }
    return ((w.rows + 15) / 16) >= eff_sms;
}

constexpr int balanced_chunk_count(int total, int max_chunk) noexcept {
    if (total <= 0) return 0;
    const int cap = max_chunk > 0 ? max_chunk : total;
    return math::ceil_div(total, cap);
}

constexpr int balanced_chunk_size(int total, int max_chunk, int chunk_index) noexcept {
    const int chunks = balanced_chunk_count(total, max_chunk);
    if (chunks <= 0 || chunk_index < 0 || chunk_index >= chunks) return 0;
    return total / chunks + (chunk_index < (total % chunks) ? 1 : 0);
}

struct StepKeyContext {
    kv::Format kv_format = kv::Format::bf16;
    uint32_t kv_generation = 0;
    int32_t device_index = 0;
    uint64_t active_lora_hash = 0;
    uint64_t edit_plan_hash = 0;
    bool direct_experts = false;
};

constexpr nn::StepKey make_step_key(const StepKeyContext& ctx, int bucket_rows, uint8_t head_kind,
                                    nn::StepKind mode, uint8_t flags, int bucket_slots = 1,
                                    uint8_t ple_active_slot = 0) noexcept {
    return nn::StepKey{
        .bucket_rows = static_cast<uint16_t>(bucket_rows),
        .bucket_slots = static_cast<uint16_t>(bucket_slots),
        .head_kind = head_kind,
        .step_kind = static_cast<uint8_t>(mode),
        .kv_format = static_cast<uint8_t>(ctx.kv_format),
        .flags = flags,
        .kv_generation = ctx.kv_generation,
        .device_index = ctx.device_index,
        .active_lora_hash = ctx.active_lora_hash,
        .edit_plan_hash = ctx.edit_plan_hash,
        .family_bits = static_cast<uint64_t>(ple_active_slot),
        .direct_experts = ctx.direct_experts,
    };
}

constexpr uint8_t make_step_flags(bool paged, bool has_edit, bool sparse_qsa, bool draft_ctx_proj,
                                  bool kv_resident, bool batch_tree = false) noexcept {
    return (paged ? k_step_flag_paged : uint8_t{0}) |
           (has_edit ? k_step_flag_cvec_steer : uint8_t{0}) |
           (sparse_qsa ? k_step_flag_sparse_qsa : uint8_t{0}) |
           (draft_ctx_proj ? k_step_flag_draft_ctx_proj : uint8_t{0}) |
           (batch_tree ? k_step_flag_batch_tree : uint8_t{0}) |
           (kv_resident ? k_step_flag_kv_resident : uint8_t{0});
}

struct SoloWarmSpec {
    int rows = 1;
    nn::StepKind mode = nn::StepKind::linear_decode;
    nn::StepHeadKind head = nn::StepHeadKind::dense_logits;
    bool sparse_qsa = false;
    bool overlap_ctx = false;
    uint8_t ple_slot = 0;
};

struct SoloWarmConfig {
    bool fast_head = false;
    bool has_drafter = false;
    bool supports_tree = false;
    bool warm_sparse_qsa = false;
    bool warm_ple_slot1 = false;
    bool kv_resident = false;
    int linear_limit = k_max_decode_m;
    int solo_cap = k_max_step_rows;
    bool can_overlap_ctx = false;
};

inline void for_each_solo_warm_spec(const SoloWarmConfig& cfg,
                                    FunctionRef<bool(int)> wants_sparse_for_rows,
                                    FunctionRef<bool(int)> can_overlap_for_rows,
                                    FunctionRef<void(const SoloWarmSpec&)> emit) {
    if (cfg.kv_resident) return;
    const auto emit_one = [&](int rows, nn::StepKind mode, nn::StepHeadKind head, bool sparse,
                              uint8_t ple_slot) {
        if (rows < 1 || rows > cfg.solo_cap) return;
        if (head == nn::StepHeadKind::dense_logits && rows > k_max_decode_m) return;
        const bool overlap_ctx = (mode != nn::StepKind::linear_decode && rows <= k_max_decode_m &&
                                  cfg.can_overlap_ctx && can_overlap_for_rows(rows));
        emit({rows, mode, head, sparse, overlap_ctx, ple_slot});
    };
    const auto emit_variants = [&](int rows, nn::StepKind mode, nn::StepHeadKind head,
                                   bool with_ple_slot1 = false) {
        const bool base_sparse = wants_sparse_for_rows(rows);
        emit_one(rows, mode, head, base_sparse, 0);
        if (with_ple_slot1) emit_one(rows, mode, head, base_sparse, 1);
        if (cfg.warm_sparse_qsa && !base_sparse) {
            emit_one(rows, mode, head, true, 0);
            if (with_ple_slot1) emit_one(rows, mode, head, true, 1);
        }
    };

    if (cfg.warm_sparse_qsa) {
        if (cfg.fast_head) {
            for (nn::StepHeadKind head :
                 {nn::StepHeadKind::pruned_argmax, nn::StepHeadKind::pruned_topk}) {
                emit_one(1, nn::StepKind::linear_decode, head, true, 0);
            }
        }
        emit_one(1, nn::StepKind::linear_decode, nn::StepHeadKind::dense_logits, true, 0);
    }
    if (!cfg.has_drafter) return;

    const int limit = std::min(cfg.linear_limit, k_max_decode_m);
    if (cfg.fast_head) {
        for (nn::StepHeadKind head :
             {nn::StepHeadKind::pruned_argmax, nn::StepHeadKind::pruned_topk}) {
            if (cfg.supports_tree) {
                for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                    emit_variants(rows, nn::StepKind::solo_drafter_mega, head, cfg.warm_ple_slot1);
                    emit_variants(rows, nn::StepKind::solo_verify_only, head, cfg.warm_ple_slot1);
                }
            } else {
                for (int rows = 2; rows <= limit; ++rows) {
                    emit_variants(rows, nn::StepKind::solo_verify_only, head, false);
                }
            }
            for (std::uint8_t br : k_step_row_buckets) {
                const int rows = static_cast<int>(br);
                if (rows <= k_max_decode_m) continue;
                if (head == nn::StepHeadKind::pruned_topk &&
                    rows > mem::k_max_pruned_batch_rows) {
                    continue;
                }
                emit_variants(rows, nn::StepKind::solo_verify_only, head, false);
            }
        }
    }
    if (cfg.supports_tree) {
        for (int rows : {k_evict_tree_m, k_max_decode_m}) {
            emit_variants(rows, nn::StepKind::solo_verify_only, nn::StepHeadKind::dense_logits,
                          cfg.warm_ple_slot1);
        }
    } else {
        for (int rows = 2; rows <= limit; ++rows) {
            emit_variants(rows, nn::StepKind::solo_verify_only, nn::StepHeadKind::dense_logits,
                          false);
        }
    }
}

inline constexpr int k_short_prefill_tokens = 16;
inline constexpr mem::WarmFlags k_base_warm_flags =
    mem::k_warm_second_slot | mem::k_warm_topk_verify | mem::k_warm_seal_after;

constexpr mem::WarmGraphProfile warm_graph_profile(const mem::WarmGraphProfileInput& in) noexcept {
    mem::WarmFlags flags = k_base_warm_flags;
    if (in.fast_head) flags |= mem::k_warm_fast_head;
    if (in.use_trees) flags |= mem::k_warm_trees;
    int extra_solo = 0;
    int extra_verify_solo = 0;
    if (in.has_sparse_attn) {
        extra_solo += in.fast_head ? 3 : 1;
    }
    if (!in.staged_ple) {
        extra_solo += 1 + (in.has_sparse_attn ? 1 : 0);
        for (std::uint8_t br : k_step_row_buckets) {
            const int rows = static_cast<int>(br);
            if (rows > 1 && rows <= k_short_prefill_tokens) ++extra_verify_solo;
        }
    }
    if (in.has_drafter) {
        const int sparse_mult = in.has_sparse_attn ? 2 : 1;
        const int ple_slot_mult = in.staged_ple ? 2 : 1;
        int wide_step_graphs = 0;
        if (in.fast_head) {
            for (std::uint8_t br : k_step_row_buckets) {
                const int rows = static_cast<int>(br);
                if (rows > k_max_decode_m) {
                    wide_step_graphs += (rows <= mem::k_max_pruned_batch_rows) ? 2 : 1;
                }
            }
            wide_step_graphs *= sparse_mult;
        }
        const int solo_verify =
            in.use_trees ? (2 * (in.fast_head ? 5 : 1) * ple_slot_mult * sparse_mult)
                         : ((k_max_decode_m - 1) * (in.fast_head ? 3 : 1) * sparse_mult);
        extra_verify_solo += solo_verify + wide_step_graphs;
    }
    mem::WarmGraphProfile profile{
        .flags = flags,
        .max_decode_m = k_max_decode_m,
        .extra_solo_graphs = extra_solo,
        .extra_verify_solo_graphs = extra_verify_solo,
        .doubles_sparse_batches = in.has_sparse_attn,
    };
    mem::set_step_row_buckets(profile, k_step_row_buckets);
    return profile;
}

}  // namespace seppia::models::qwen4
