#pragma once

#include "core/math.h"
#include "models/qwen4/kernels/ple_tree.h"
#include "kernels/attn/gqa_qsa.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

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
inline constexpr int k_max_ple_ngram = 4;
inline constexpr int k_max_ple_heads = 32;
inline constexpr int k_max_prefill_chunk_tokens = 16384;
inline constexpr int k_min_vram_clamped_chunk = 2048;
inline constexpr std::size_t k_ple_ring_floor_bytes = std::size_t{8} << 20;
inline constexpr std::size_t k_ple_ring_default_cap_bytes = std::size_t{32} << 20;
inline constexpr std::size_t k_ple_ring_max_cap_bytes = std::size_t{128} << 20;
inline constexpr std::size_t k_ple_ring_align_bytes = 256;
inline constexpr int k_ple_async_min_tokens = 256;
inline constexpr std::size_t k_qwen4_base_pinned_ram_bytes = std::size_t{64} << 20;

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

inline constexpr std::string_view k_supported_kv_formats =
    "bf16, fp8, int8, seal4, seal42, seal3, seal2";

constexpr std::optional<kv::Format> resolve_kv_format(kv::Format requested) noexcept {
    switch (requested) {
        case kv::Format::bf16:
        case kv::Format::fp8:
        case kv::Format::int8:
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            return requested;
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            return std::nullopt;
    }
    return std::nullopt;
}

constexpr bool is_supported_kv_format(kv::Format fmt) noexcept {
    return resolve_kv_format(fmt).has_value();
}

inline kv::Format require_kv_format(kv::Format requested) {
    if (const auto ok = resolve_kv_format(requested); ok.has_value()) return *ok;
    throw std::invalid_argument(
        "qwen4: unsupported KV format '" + std::string(kv::name_of(requested)) +
        "' (supported: " + std::string(k_supported_kv_formats) + ")");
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
    if (!is_supported_kv_format(fmt) || tokens <= 0) return {};
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    return {kernels::attn::gqa_k_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            kernels::attn::gqa_v_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            kernels::attn::gqa_aux_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

constexpr std::size_t kv_cache_bytes(kv::Format fmt, int max_ctx_tokens,
                                     const ModelConfig& cfg) noexcept {
    if (!is_supported_kv_format(fmt) || max_ctx_tokens <= 0) return 0;
    const KvLayerBytes lb = single_layer_kv_bytes(fmt, max_ctx_tokens, cfg);
    return static_cast<std::size_t>(num_full_layers(cfg)) * (lb.k + lb.v + lb.aux) +
           kv::fixed_bytes(fmt, cfg);
}

constexpr std::size_t gdn_conv_layer_elems(const ModelConfig& cfg) noexcept {
    const int kh = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int ck = cfg.gdn_conv_k > 0 ? cfg.gdn_conv_k : k_gdn_conv_k;
    const std::size_t qkv_dim = static_cast<std::size_t>(2 * kh * hd + vh * hd);
    return static_cast<std::size_t>(ck - 1) * qkv_dim;
}

constexpr std::size_t gdn_rec_layer_elems(const ModelConfig& cfg) noexcept {
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    return static_cast<std::size_t>(vh) * static_cast<std::size_t>(hd) *
           static_cast<std::size_t>(hd);
}

constexpr std::size_t gdn_state_bytes(const ModelConfig& cfg) noexcept {
    const std::size_t layers = static_cast<std::size_t>(num_gdn_layers(cfg));
    return layers * (gdn_conv_layer_elems(cfg) + gdn_rec_layer_elems(cfg)) * sizeof(float);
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

constexpr bool moe_cache_fits_decode(bool cache_active, int live_slots, int fetch_scratch_slots,
                                     int experts, int tokens, int top_k) noexcept {
    if (!cache_active || live_slots >= experts) return true;
    return static_cast<int64_t>(tokens) * top_k <=
           static_cast<int64_t>(live_slots) + fetch_scratch_slots;
}

constexpr bool should_use_prefill_moe(bool is_prefill, int tokens, int decode_limit,
                                      bool cache_active, int live_slots, int fetch_scratch_slots,
                                      int experts, int top_k,
                                      bool allow_chunked_decode = false) noexcept {
    const bool fits_cache =
        moe_cache_fits_decode(cache_active, live_slots, fetch_scratch_slots, experts, tokens, top_k);
    if (is_prefill || !fits_cache) return true;
    if (allow_chunked_decode && tokens <= 128) return false;
    return tokens > decode_limit;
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

enum class StepHeadKind : uint8_t {
    pruned_argmax = 0,
    pruned_topk = 1,
    dense_logits = 2,
    prefill_last = 3,
};

enum class StepKind : uint8_t {
    linear_decode = 0,
    solo_verify_only = 1,
    solo_drafter_mega = 2,
    batch_verify = 3,
};

inline constexpr uint8_t k_step_flag_paged = 1u << 0;
inline constexpr uint8_t k_step_flag_cvec_steer = 1u << 1;
inline constexpr uint8_t k_step_flag_has_modifiers = 1u << 2;
inline constexpr uint8_t k_step_flag_has_bitmask = 1u << 3;
inline constexpr uint8_t k_step_flag_sparse_qsa = 1u << 4;
inline constexpr uint8_t k_step_flag_draft_ctx_proj = 1u << 5;
inline constexpr uint8_t k_step_flag_batch_tree = 1u << 6;
inline constexpr uint8_t k_step_flag_kv_resident = 1u << 7;

struct StepGraphKey {
    uint8_t bucket_rows = 1;
    StepHeadKind head_kind = StepHeadKind::dense_logits;
    StepKind mode = StepKind::linear_decode;
    uint8_t flags = 0;
    uint8_t bucket_slots = 1;
    uint8_t ple_active_slot = 0;

    constexpr bool paged() const noexcept { return (flags & k_step_flag_paged) != 0u; }
    constexpr bool uses_solo_stash(kv::Format format, int full_layers) const noexcept {
        return mode == StepKind::solo_verify_only && bucket_rows > k_qwen4_max_tree_nodes &&
               paged() && kv::is_sealed(format) && full_layers > 0;
    }
    constexpr bool has_cvec_steer() const noexcept {
        return (flags & k_step_flag_cvec_steer) != 0u;
    }
    constexpr bool has_modifiers() const noexcept {
        return (flags & k_step_flag_has_modifiers) != 0u;
    }
    constexpr bool has_bitmask() const noexcept {
        return (flags & k_step_flag_has_bitmask) != 0u;
    }
    constexpr bool sparse_qsa() const noexcept {
        return (flags & k_step_flag_sparse_qsa) != 0u;
    }
    constexpr bool draft_ctx_proj() const noexcept {
        return (flags & k_step_flag_draft_ctx_proj) != 0u;
    }
    constexpr bool batch_tree() const noexcept { return (flags & k_step_flag_batch_tree) != 0u; }
    constexpr bool operator==(const StepGraphKey&) const noexcept = default;
};

static_assert(k_qwen4_max_tree_nodes == k_max_decode_m);
static_assert(k_step_row_buckets.back() == k_max_step_rows);

constexpr bool valid_solo_commit(int live_rows, int keep_rows) noexcept {
    return keep_rows > 0 && keep_rows <= live_rows && live_rows <= k_max_step_rows;
}

constexpr bool should_chunk_fp8_decode_a16(bool is_prefill, bool is_fp8, int rows,
                                           int fp8_a16_max_m) noexcept {
    return !is_prefill && is_fp8 && rows > fp8_a16_max_m && rows <= k_max_step_rows;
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

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                      int max_pages_per_slot = 1) noexcept;
std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                           int num_taps = 0) noexcept;

namespace kernels_q4 {

constexpr bool supports_ple_uva_storage(weights::Storage storage) noexcept {
    return storage == weights::Storage::f32 || storage == weights::Storage::f16 ||
           storage == weights::Storage::bf16 || storage == weights::Storage::fp8_e4m3 ||
           storage == weights::Storage::q4_0 || storage == weights::Storage::q4_1 ||
           storage == weights::Storage::q5_0 || storage == weights::Storage::q5_1 ||
           storage == weights::Storage::q8_0 || storage == weights::Storage::iq4_nl;
}

}  // namespace kernels_q4

constexpr bool can_map_ple(weights::Storage storage, int head_dim) noexcept {
    return head_dim > 0 && head_dim % 32 == 0 && kernels_q4::supports_ple_uva_storage(storage);
}

constexpr bool supports_device_drafts(bool embed_on_host, bool has_ple, bool ple_uva) noexcept {
    return !embed_on_host && (!has_ple || ple_uva);
}

}  // namespace seppia::models::qwen4
