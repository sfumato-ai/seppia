#pragma once

#include "kernels/attn/gqa_qsa.h"
#include "models/nemotronh/mamba.h"
#include "seppia/model_config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace seppia::models::nemotronh {

inline constexpr std::string_view k_pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
inline constexpr int k_layers = static_cast<int>(k_pattern.size());
inline constexpr int k_ssm_layers = static_cast<int>(std::count(k_pattern.begin(), k_pattern.end(), 'M'));
inline constexpr int k_attention_layers = static_cast<int>(std::count(k_pattern.begin(), k_pattern.end(), '*'));
inline constexpr int k_hidden = 2688;
inline constexpr int k_vocab = 131072;
inline constexpr int k_heads = 32;
inline constexpr int k_kv_heads = 2;
inline constexpr int k_head_dim = 128;
inline constexpr int k_query = k_heads * k_head_dim;
inline constexpr int k_kv = k_kv_heads * k_head_dim;
inline constexpr auto k_expert_layers =
    static_cast<std::size_t>(std::count(k_pattern.begin(), k_pattern.end(), 'E'));
inline constexpr int k_experts = 128;
inline constexpr int k_top_k = 6;
inline constexpr int k_inter = 1856;
inline constexpr int k_padded_inter = (k_inter + 127) & ~127;
inline constexpr int k_shared_inter = 3712;
inline constexpr int k_max_ctx = 1048576;
inline constexpr int k_max_chunk = 2048;
inline constexpr int k_page = 16;
inline constexpr float k_eps = 1.0e-5f;
inline constexpr float k_routed_scale = 2.5f;
inline constexpr auto k_router_score = RouterScore::normalized_sigmoid_score_bias;
inline constexpr std::size_t k_recurrent_bytes =
    k_ssm_layers * (k_mamba_history_elems * sizeof(uint16_t) + k_mamba_temporal_elems * sizeof(float));
inline constexpr std::size_t k_logits_bytes = k_vocab * sizeof(float);
inline constexpr std::size_t k_slot_bytes = k_recurrent_bytes + k_logits_bytes;
inline constexpr int k_verify_rows = 8;
inline constexpr int k_expert_verify_rows = k_verify_rows / 2;
inline constexpr std::size_t k_window_header_bytes = 4096;
inline constexpr std::array k_tap_layers{20, 27, 34, 43, 49};
inline constexpr int k_tap_cols = static_cast<int>(k_tap_layers.size()) * k_hidden;
inline constexpr std::size_t k_replay_bytes =
    k_ssm_layers * k_verify_rows * k_mamba_projection_cols * sizeof(uint16_t);
inline constexpr std::size_t k_verify_bytes =
    k_recurrent_bytes + k_replay_bytes + k_verify_rows * k_logits_bytes + (1u << 20);

constexpr std::size_t tap_bytes(int chunk) noexcept {
    return static_cast<std::size_t>(std::max(chunk, k_verify_rows)) * k_tap_cols * sizeof(uint16_t);
}

inline constexpr int k_max_checkpoints = 32;
constexpr std::size_t graph_reserve(bool speculative) noexcept {
    return (speculative ? 96u : 64u) << 20;
}
inline constexpr std::array k_kv_formats{kv::Format::bf16, kv::Format::int8, kv::Format::fp8};

constexpr bool supports_kv(kv::Format fmt) noexcept {
    return std::ranges::find(k_kv_formats, fmt) != k_kv_formats.end();
}

constexpr std::size_t scratch_bound(int rows) noexcept {
    return (32u << 20) + static_cast<std::size_t>(rows) * (192u << 10);
}

constexpr ModelConfig default_config() noexcept {
    ModelConfig cfg{};
    cfg.hidden = k_hidden;
    cfg.num_layers = cfg.num_visits = k_layers;
    cfg.full_visits = k_attention_layers;
    cfg.q_heads = k_heads;
    cfg.kv_heads = k_kv_heads;
    cfg.head_dim = k_head_dim;
    cfg.inter_size = k_inter;
    cfg.vocab_size = cfg.vocab_padded = k_vocab;
    cfg.experts = k_experts;
    cfg.top_k = k_top_k;
    cfg.shared_inter_size = k_shared_inter;
    cfg.routed_scaling_factor = k_routed_scale;
    cfg.max_position_embeddings = k_max_ctx;
    cfg.rms_norm_eps = k_eps;
    cfg.rope_kind = RopeKind::none;
    cfg.router_score = k_router_score;
    return cfg;
}

struct PageLayout {
    std::size_t k;
    std::size_t v;
    std::size_t aux;

    constexpr std::size_t bytes() const noexcept { return k_attention_layers * (k + v + aux); }
};

constexpr PageLayout page_layout(kv::Format fmt) noexcept {
    return {kernels::attn::gqa_k_bytes(fmt, k_page, k_kv_heads, k_head_dim),
            kernels::attn::gqa_v_bytes(fmt, k_page, k_kv_heads, k_head_dim),
            kernels::attn::gqa_aux_bytes(fmt, k_page, k_kv_heads, k_head_dim)};
}

constexpr int chunk_size(int requested) noexcept {
    return requested > 0 ? std::min(k_max_chunk, requested) : k_max_chunk;
}

}  // namespace seppia::models::nemotronh
