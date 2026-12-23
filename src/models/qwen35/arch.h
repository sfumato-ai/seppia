#pragma once

#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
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
inline constexpr int k_max_prefill_chunk_tokens = 16384;
inline constexpr int k_min_vram_clamped_chunk = 512;

inline constexpr std::string_view k_supported_kv_formats =
    "bf16, fp8, int8, seal4, seal42, seal3, seal2";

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

constexpr std::size_t kv_vmm_mapped_bytes(kv::Format fmt, int pages, const ModelConfig& cfg,
                                          std::size_t gran_bytes) noexcept {
    const int full_layers = full_layer_count(cfg);
    if (full_layers <= 0 || pages <= 0 || gran_bytes == 0) return 0;
    const KvPlaneBytes pb = layer_kv_bytes(fmt, kernels::attn::k_kv_page_tokens, cfg);
    const auto map_plane = [&](std::size_t stride) noexcept -> std::size_t {
        return stride > 0
                   ? math::align_up(static_cast<std::size_t>(pages) * stride, gran_bytes)
                   : std::size_t{0};
    };
    return static_cast<std::size_t>(full_layers) *
           (map_plane(pb.k) + map_plane(pb.v) + map_plane(pb.aux));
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

struct FinalizeReserveInput {
    ModelConfig model{};
    kv::Format kv_fmt = kv::Format::fp8;
    int max_ctx_tokens = 0;
    int prefill_chunk_tokens = 2048;
    int kv_initial_mapped_pages = 0;
    std::size_t est_free_bytes = 0;
    std::size_t plan_scratch_bytes = 0;
    std::size_t vram_floor_bytes = 0;
    std::size_t pruned_unembed_bytes = 0;
    std::size_t slot_state_bytes = 0;
    std::size_t spec_verify_row_bytes = 0;
    std::size_t measured_decode_scratch_bytes = 0;
    std::size_t measured_prefill_scratch_bytes = 0;
    std::size_t measured_fixed_overhead_bytes = 0;
    bool batch_pool_initialized = false;
    bool enable_spec = false;
    bool kv_grow = true;
    bool use_cuda_graphs = true;
};

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                      int max_pages_per_slot = 1) noexcept;
std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                           int num_taps = 0) noexcept;
std::size_t estimate_non_prefill_reserve_bytes(const FinalizeReserveInput& in) noexcept;
int resolve_finalize_prefill_chunk(const FinalizeReserveInput& in) noexcept;
std::size_t estimate_finalize_reserve_bytes(const FinalizeReserveInput& in) noexcept;

}  // namespace seppia::models::qwen35
