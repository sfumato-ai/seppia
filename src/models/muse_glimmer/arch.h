#pragma once

#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "models/common/batch.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::muse_glimmer {

inline constexpr std::string_view k_family_name = "muse_glimmer";
inline constexpr std::string_view k_supported_kv_formats =
    "bf16, fp8, int8, seal4, seal42, seal3, seal2";

inline constexpr int k_default_hidden = 6656;
inline constexpr int k_default_layers = 52;
inline constexpr int k_default_q_heads = 32;
inline constexpr int k_default_kv_heads = 2;
inline constexpr int k_default_head_dim = 128;
inline constexpr int k_default_inter_size = 19968;
inline constexpr int k_default_vocab_size = 202048;
inline constexpr int k_default_sliding_window_tokens = 2048;
inline constexpr int k_default_full_attn_interval = 4;
inline constexpr int k_default_max_pos_tokens = 1048576;

inline constexpr float k_default_rope_theta = 500000.0f;
inline constexpr float k_default_rms_norm_eps = 1e-5f;
inline constexpr float k_default_post_norm_eps = 1e-8f;
inline constexpr float k_default_qk_scale_factor = 3.87f;
inline constexpr float k_default_output_multiplier = 0.19611613513818404f;
inline constexpr float k_default_final_logit_softcapping = 20.0f;

inline constexpr float k_default_temperature = 1.0f;
inline constexpr float k_default_top_p = 0.95f;
inline constexpr int k_default_top_k = 64;

inline constexpr int32_t k_bos_token_id = 200000;
inline constexpr int32_t k_eos_token_id = 200001;
inline constexpr int32_t k_eom_token_id = 200007;
inline constexpr int32_t k_eot_token_id = 200008;
inline constexpr int32_t k_pad_token_id = 200018;
inline constexpr int32_t k_start_token_id = 200022;
inline constexpr int32_t k_message_token_id = 200023;
inline constexpr int32_t k_image_start_token_id = 200080;
inline constexpr int32_t k_image_end_token_id = 200081;
inline constexpr int32_t k_video_start_token_id = 200082;
inline constexpr int32_t k_video_end_token_id = 200083;
inline constexpr int32_t k_video_sep_token_id = 200086;
inline constexpr int32_t k_video_token_id = 200091;
inline constexpr int32_t k_image_token_id = 200092;
inline constexpr int32_t k_mask_token_id = 201818;

inline constexpr int k_vision_layers = 50;
inline constexpr int k_vision_hidden = 1536;
inline constexpr int k_vision_heads = 16;
inline constexpr int k_vision_head_dim = 96;
inline constexpr int k_vision_inter_size = 8960;
inline constexpr int k_vision_patch_size = 14;
inline constexpr int k_vision_patch_temporal = 2;
inline constexpr int k_vision_merge_size = 2;
inline constexpr int k_vision_pos_emb_size = 32;
inline constexpr int k_vision_max_tokens = 4096;
inline constexpr float k_vision_rope_theta = 10000.0f;
inline constexpr float k_vision_norm_eps = 1e-5f;

inline constexpr bool k_final_norm_is_centered = false;
inline constexpr int k_default_checkpoint_slots = 16;

constexpr BranchMode batch_branch_mode(int num_swa, kv::Format kv_fmt) noexcept {
    return (num_swa > 0 || kv::is_sealed(kv_fmt)) ? BranchMode::checkpointed
                                                  : BranchMode::any_page;
}

constexpr int batch_checkpoint_slots(bool pool_initialized, int allocated_checkpoint_slots,
                                     int num_swa, kv::Format kv_fmt) noexcept {
    if (pool_initialized) return allocated_checkpoint_slots;
    return batch_branch_mode(num_swa, kv_fmt) == BranchMode::checkpointed
               ? k_default_checkpoint_slots
               : 0;
}

constexpr bool is_default_sliding_layer(int layer_idx,
                                        int full_interval = k_default_full_attn_interval) noexcept {
    if (layer_idx < 0) return false;
    return full_interval > 0 ? (((layer_idx + 1) % full_interval) != 0) : true;
}

constexpr bool is_supported_kv_format(kv::Format fmt) noexcept {
    return kernels::attn::gqa_supports_kv_format(fmt);
}

constexpr kv::Format default_kv_format(bool has_fp8) noexcept {
    return has_fp8 ? kv::Format::fp8 : kv::Format::int8;
}

constexpr std::size_t swa_ring_slot_bytes(int sliding_layers, int sliding_window_tokens,
                                          int kv_heads, int head_dim) noexcept {
    if (sliding_layers <= 0 || sliding_window_tokens <= 0 || kv_heads <= 0 || head_dim <= 0) {
        return 0;
    }
    return static_cast<std::size_t>(sliding_layers) * std::size_t{2} *
           static_cast<std::size_t>(sliding_window_tokens) * static_cast<std::size_t>(kv_heads) *
           static_cast<std::size_t>(head_dim) * sizeof(uint16_t);
}

constexpr ModelConfig default_model_config() noexcept {
    ModelConfig cfg{};
    cfg.hidden = k_default_hidden;
    cfg.num_layers = k_default_layers;
    cfg.num_visits = k_default_layers;
    cfg.full_visits = k_default_layers / k_default_full_attn_interval;
    cfg.sliding_visits = k_default_layers - cfg.full_visits;
    cfg.q_heads = k_default_q_heads;
    cfg.kv_heads = k_default_kv_heads;
    cfg.head_dim = k_default_head_dim;
    cfg.sliding_window = k_default_sliding_window_tokens;
    cfg.inter_size = k_default_inter_size;
    cfg.vocab_size = k_default_vocab_size;
    cfg.vocab_padded = k_default_vocab_size;
    cfg.rotary_dim = k_default_head_dim;
    cfg.full_attn_interval = k_default_full_attn_interval;
    cfg.max_position_embeddings = k_default_max_pos_tokens;
    cfg.orig_max_pos = k_default_max_pos_tokens;
    cfg.rope_theta = k_default_rope_theta;
    cfg.rms_norm_eps = k_default_rms_norm_eps;
    cfg.rope_kind = RopeKind::neox;
    cfg.has_vision = true;
    return cfg;
}

inline Sampling default_sampling() noexcept {
    Sampling sampling{};
    sampling.temperature = k_default_temperature;
    sampling.top_p = k_default_top_p;
    sampling.top_k = k_default_top_k;
    return sampling;
}

struct ArchParams {
    int hidden = k_default_hidden;
    int num_layers = k_default_layers;
    int q_heads = k_default_q_heads;
    int kv_heads = k_default_kv_heads;
    int head_dim = k_default_head_dim;
    int inter_size = k_default_inter_size;
    int vocab_size = k_default_vocab_size;
    int sliding_window_tokens = k_default_sliding_window_tokens;
    int full_attn_interval = k_default_full_attn_interval;
    int max_pos_tokens = k_default_max_pos_tokens;
    float rope_theta = k_default_rope_theta;
    float rms_norm_eps = k_default_rms_norm_eps;
    float post_norm_eps = k_default_post_norm_eps;
    float qk_scale_factor = k_default_qk_scale_factor;
    float output_multiplier = k_default_output_multiplier;
    float final_logit_softcapping = k_default_final_logit_softcapping;
    RopeKind rope_kind = RopeKind::neox;
    bool has_centered_layer_norms = true;
    bool has_vision = false;
    int32_t image_token_id = k_image_token_id;
    std::vector<uint8_t> is_sliding;
    std::vector<float> layer_rope_theta;

    int q_dim() const noexcept { return q_heads * head_dim; }
    int kv_dim() const noexcept { return kv_heads * head_dim; }
    int qkvg_dim() const noexcept { return 2 * q_dim() + 2 * kv_dim(); }
    int gqa() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }

    void populate_default_schedule() {
        const int count = num_layers > 0 ? num_layers : 0;
        is_sliding.resize(static_cast<std::size_t>(count));
        layer_rope_theta.resize(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const bool sliding = is_default_sliding_layer(i, full_attn_interval);
            is_sliding[static_cast<std::size_t>(i)] = sliding ? 1u : 0u;
            layer_rope_theta[static_cast<std::size_t>(i)] = sliding ? rope_theta : 0.0f;
        }
    }

    int num_sliding_layers() const noexcept {
        int count = 0;
        for (const uint8_t flag : is_sliding) {
            if (flag != 0) ++count;
        }
        return count;
    }

    int num_full_layers() const noexcept {
        return static_cast<int>(is_sliding.size()) - num_sliding_layers();
    }

    bool layer_is_sliding(int layer_idx) const noexcept {
        if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= is_sliding.size()) {
            return false;
        }
        return is_sliding[static_cast<std::size_t>(layer_idx)] != 0;
    }

    float rope_theta_for(int layer_idx) const noexcept {
        if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= layer_rope_theta.size()) {
            return 0.0f;
        }
        return layer_rope_theta[static_cast<std::size_t>(layer_idx)];
    }

    bool layer_uses_rope(int layer_idx) const noexcept {
        return rope_theta_for(layer_idx) > 0.0f;
    }

    void validate() const {
        if (hidden <= 0 || num_layers <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
            inter_size <= 0 || vocab_size <= 0 || max_pos_tokens <= 0) {
            throw std::invalid_argument("muse_glimmer: non-positive architecture dimension");
        }
        if ((q_heads % kv_heads) != 0) {
            throw std::invalid_argument("muse_glimmer: q_heads must be divisible by kv_heads");
        }
        if ((head_dim % 2) != 0) {
            throw std::invalid_argument("muse_glimmer: head_dim must be even");
        }
        if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f) {
            throw std::invalid_argument("muse_glimmer: rms_norm_eps must be positive and finite");
        }
        if (!std::isfinite(post_norm_eps) || post_norm_eps <= 0.0f) {
            throw std::invalid_argument("muse_glimmer: post_norm_eps must be positive and finite");
        }
        if (!std::isfinite(qk_scale_factor) || qk_scale_factor <= 0.0f) {
            throw std::invalid_argument("muse_glimmer: qk_scale_factor must be positive and finite");
        }
        if (!std::isfinite(output_multiplier) || output_multiplier <= 0.0f) {
            throw std::invalid_argument(
                "muse_glimmer: output_multiplier must be positive and finite");
        }
        if (!std::isfinite(final_logit_softcapping) || final_logit_softcapping < 0.0f) {
            throw std::invalid_argument(
                "muse_glimmer: final_logit_softcapping must be non-negative and finite");
        }
        if (!std::isfinite(rope_theta) || rope_theta < 0.0f) {
            throw std::invalid_argument("muse_glimmer: rope_theta must be non-negative and finite");
        }
        if (rope_kind != RopeKind::neox && rope_kind != RopeKind::interleaved) {
            throw std::invalid_argument("muse_glimmer: unsupported rope_kind");
        }
        if (is_sliding.size() != static_cast<std::size_t>(num_layers)) {
            throw std::invalid_argument("muse_glimmer: is_sliding length must equal num_layers");
        }
        if (layer_rope_theta.size() != static_cast<std::size_t>(num_layers)) {
            throw std::invalid_argument(
                "muse_glimmer: layer_rope_theta length must equal num_layers");
        }
        for (int i = 0; i < num_layers; ++i) {
            const uint8_t flag = is_sliding[static_cast<std::size_t>(i)];
            const float theta = layer_rope_theta[static_cast<std::size_t>(i)];
            if (flag > 1u) {
                throw std::invalid_argument("muse_glimmer: invalid is_sliding flag");
            }
            if (!std::isfinite(theta) || theta < 0.0f) {
                throw std::invalid_argument(
                    "muse_glimmer: layer_rope_theta must be non-negative and finite");
            }
            if (flag != 0u) {
                if (sliding_window_tokens <= 0) {
                    throw std::invalid_argument(
                        "muse_glimmer: sliding_window_tokens must be positive for SWA layers");
                }
                if (theta <= 0.0f) {
                    throw std::invalid_argument(
                        "muse_glimmer: SWA layer " + std::to_string(i) +
                        " requires positive rope_theta");
                }
            } else if (theta != 0.0f) {
                throw std::invalid_argument(
                    "muse_glimmer: global attention layer " + std::to_string(i) +
                    " must use NoPE (rope_theta == 0)");
            }
        }
    }

    ModelConfig to_model_config() const noexcept {
        ModelConfig cfg{};
        cfg.hidden = hidden;
        cfg.num_layers = num_layers;
        cfg.num_visits = num_layers;
        cfg.full_visits = num_full_layers();
        cfg.sliding_visits = num_sliding_layers();
        cfg.q_heads = q_heads;
        cfg.kv_heads = kv_heads;
        cfg.head_dim = head_dim;
        cfg.sliding_window = sliding_window_tokens;
        cfg.inter_size = inter_size;
        cfg.vocab_size = vocab_size;
        cfg.vocab_padded = vocab_size;
        cfg.rotary_dim = head_dim;
        cfg.full_attn_interval = full_attn_interval;
        cfg.max_position_embeddings = max_pos_tokens;
        cfg.orig_max_pos = max_pos_tokens;
        cfg.rope_theta = rope_theta;
        cfg.rms_norm_eps = rms_norm_eps;
        cfg.rope_kind = rope_kind;
        cfg.has_vision = has_vision;
        return cfg;
    }
};

inline ArchParams default_arch_params() {
    ArchParams arch{};
    arch.has_vision = true;
    arch.populate_default_schedule();
    return arch;
}

inline std::size_t swa_ring_slot_bytes(const ArchParams& arch) noexcept {
    return swa_ring_slot_bytes(arch.num_sliding_layers(), arch.sliding_window_tokens,
                               arch.kv_heads, arch.head_dim);
}

}  // namespace seppia::models::muse_glimmer
