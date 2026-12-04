#pragma once

#include <cstdint>
#include <type_traits>

namespace seppia {

enum class RopeKind : uint8_t {
    none = 0,
    neox,
    interleaved,
    alibi_rel,
};

struct ModelConfig {
    int hidden = 0;
    int num_layers = 0;
    int num_visits = 0;
    int full_visits = 0;
    int sliding_visits = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int d_rel = 0;
    int rel_extent = 0;
    int sliding_window = 0;
    int inter_size = 0;
    int experts = 0;
    int top_k = 0;
    int vocab_size = 0;
    int vocab_padded = 0;
    int loop_start = 0;
    int loop_end = 0;
    int loop_passes = 1;
    int gate_rank = 0;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;
    RopeKind rope_kind = RopeKind::neox;
    bool has_vision = false;
    bool has_mtp = false;

    constexpr int gqa() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
    constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
    constexpr bool is_moe() const noexcept { return experts > 0 && top_k > 0; }
    constexpr bool is_looped() const noexcept { return loop_passes > 1 && loop_end > loop_start; }
    constexpr int effective_visits() const noexcept {
        return num_visits > 0 ? num_visits : num_layers;
    }
    constexpr int effective_full_visits() const noexcept {
        return full_visits > 0 ? full_visits : effective_visits();
    }
    constexpr int effective_vocab_padded() const noexcept {
        return vocab_padded > 0 ? vocab_padded : vocab_size;
    }

    static constexpr ModelConfig inkling2_mini() noexcept {
        return ModelConfig{
            .hidden = 2304,
            .num_layers = 24,
            .num_visits = 48,
            .full_visits = 8,
            .sliding_visits = 40,
            .q_heads = 24,
            .kv_heads = 8,
            .head_dim = 128,
            .d_rel = 16,
            .rel_extent = 1024,
            .sliding_window = 1024,
            .inter_size = 1152,
            .experts = 128,
            .top_k = 8,
            .vocab_size = 200058,
            .vocab_padded = 201024,
            .loop_start = 6,
            .loop_end = 18,
            .loop_passes = 3,
            .gate_rank = 64,
            .rope_theta = 0.0f,
            .rms_norm_eps = 1e-6f,
            .rope_kind = RopeKind::alibi_rel,
            .has_vision = true,
            .has_mtp = true,
        };
    }

    constexpr bool operator==(const ModelConfig&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<ModelConfig>);
static_assert(!std::is_polymorphic_v<ModelConfig>);

}  // namespace seppia
