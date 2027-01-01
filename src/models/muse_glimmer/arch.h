#pragma once

#include "core/bump.h"
#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/pruned_unembed.h"
#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "nn/dispatch.h"
#include "seppia/function_ref.h"
#include "weights/layout.h"
#include "models/muse_glimmer/kernels.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::models::muse_glimmer {

inline constexpr std::string_view k_family_name = "muse_glimmer";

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
inline constexpr int k_max_decode_m = 16;
inline constexpr int k_max_step_rows = 128;
inline constexpr int k_max_tree_nodes = seppia::kernels::k_max_tree_nodes;
inline constexpr int k_max_seal_verify_nodes = kv::k_seal_max_exact_verify_rows;

constexpr int max_solo_tree_nodes(kv::Format kv_fmt) noexcept {
    return kv::is_sealed(kv_fmt)
               ? std::min(k_max_tree_nodes, k_max_seal_verify_nodes)
               : k_max_tree_nodes;
}

inline constexpr std::array<std::uint8_t, 12> k_step_row_buckets{
    1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128};

constexpr uint8_t pick_step_row_bucket(int rows) noexcept {
    for (std::uint8_t bucket : k_step_row_buckets) {
        if (rows <= static_cast<int>(bucket)) return bucket;
    }
    return k_step_row_buckets.back();
}

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t active_rows = 1;
    int32_t active_slots = 1;
    const int32_t* dev_draft_tokens = nullptr;
    int32_t dev_draft_stride = 0;
    const seppia::kernels::TreeSpec* dev_draft_slot_trees = nullptr;
    int8_t draft_src_idx[nn::k_max_active_slots]{};
};
static_assert(std::is_trivially_copyable_v<StepInDev>);

struct PrefillIoLayout {
    std::size_t tok_off = 0;
    std::size_t emb_off = 0;
    std::size_t total_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<PrefillIoLayout>);

inline PrefillIoLayout layout_prefill_io(int target, int hidden) noexcept {
    const int rows = std::max(target, 64);
    const std::size_t row_bytes =
        static_cast<std::size_t>(std::max(1, hidden)) * sizeof(uint16_t);
    Bump pb;
    PrefillIoLayout l{};
    l.tok_off = weights::bump_offset(pb, static_cast<std::size_t>(rows) * sizeof(int32_t));
    l.emb_off = weights::bump_offset(pb, static_cast<std::size_t>(rows) * row_bytes);
    l.total_bytes = pb.offset;
    return l;
}

constexpr nn::BranchMode batch_branch_mode(int num_swa, kv::Format kv_fmt) noexcept {
    return (num_swa > 0 || kv::is_sealed(kv_fmt)) ? nn::BranchMode::checkpointed
                                                  : nn::BranchMode::any_page;
}

constexpr int batch_checkpoint_slots(bool pool_initialized, int allocated_checkpoint_slots,
                                     int num_swa, kv::Format kv_fmt) noexcept {
    if (pool_initialized) return allocated_checkpoint_slots;
    return batch_branch_mode(num_swa, kv_fmt) == nn::BranchMode::checkpointed
               ? k_default_checkpoint_slots
               : 0;
}

constexpr bool is_default_sliding_layer(int layer_idx,
                                        int full_interval = k_default_full_attn_interval) noexcept {
    if (layer_idx < 0) return false;
    return full_interval > 0 ? (((layer_idx + 1) % full_interval) != 0) : true;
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

inline std::size_t estimate_seal_stash_arena_bytes(const ArchParams& arch,
                                                   kv::Format fmt) noexcept {
    const int num_full = arch.num_full_layers();
    if (!kv::is_sealed(fmt) || num_full <= 0) return 0;
    constexpr std::size_t k_align = 256;
    const std::size_t seal_row_bytes =
        std::size_t{2} * static_cast<std::size_t>(arch.kv_heads) *
        static_cast<std::size_t>(arch.head_dim) * sizeof(uint16_t);
    const std::size_t seal_layer_bytes =
        math::align_up(static_cast<std::size_t>(k_max_step_rows) * seal_row_bytes, k_align);
    return static_cast<std::size_t>(num_full) * seal_layer_bytes;
}

inline std::size_t estimate_swa_stash_arena_bytes(const ArchParams& arch) noexcept {
    const int num_swa = arch.num_sliding_layers();
    if (num_swa <= 0) return 0;
    constexpr std::size_t k_align = 256;
    const std::size_t stash_plane_b = math::align_up(
        static_cast<std::size_t>(k_max_step_rows) * static_cast<std::size_t>(arch.kv_dim()) *
            sizeof(uint16_t),
        k_align);
    const std::size_t desc_b = math::align_up(
        static_cast<std::size_t>(num_swa) * sizeof(kernels::SwaLayerRingArgs), k_align);
    return static_cast<std::size_t>(num_swa) * 2u * stash_plane_b + desc_b;
}

inline std::size_t estimate_slot_meta_fixed_bytes() noexcept {
    Bump mb;
    (void)weights::bump_offset(mb, k_max_step_rows * sizeof(int32_t));
    (void)weights::bump_offset(mb, seppia::kernels::k_max_batch_tree_slots * sizeof(seppia::kernels::TreeSpec));
    return mb.offset;
}

inline std::size_t estimate_fixed_io_arena_bytes(const ArchParams& arch) noexcept {
    const int v = std::max(0, arch.vocab_size);
    const int hidden = std::max(1, arch.hidden);
    const int bitmask_words = math::ceil_div(v, 32);
    const int bitmask_stride_words = math::align_up(bitmask_words, 8);
    const auto head_ws = seppia::kernels::head::workspace_bytes(k_max_step_rows);
    const std::size_t head_scratch_bytes = std::max<std::size_t>(head_ws.scratch_bytes, 4096);
    const std::size_t head_counter_bytes = std::max<std::size_t>(head_ws.counter_bytes, 256);

    Bump fb;
    (void)weights::bump_offset(fb, sizeof(StepInDev));
    (void)weights::bump_offset(fb, 2u * sizeof(int64_t));
    (void)weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                     static_cast<std::size_t>(hidden) * sizeof(uint16_t));
    (void)weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                     static_cast<std::size_t>(hidden) * sizeof(uint16_t));
    (void)weights::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(v) * sizeof(float));
    (void)weights::bump_offset(fb, k_max_step_rows * sizeof(int32_t));
    (void)weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                     seppia::kernels::head::pruned::k_max_top_k * sizeof(int32_t));
    (void)weights::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                     seppia::kernels::head::pruned::k_max_top_k * sizeof(float));
    (void)weights::bump_offset(fb, sizeof(seppia::kernels::head::Acceptance));
    (void)weights::bump_offset(fb, head_scratch_bytes);
    (void)weights::bump_offset(fb, head_counter_bytes);
    (void)weights::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bitmask_stride_words) *
                                     sizeof(uint32_t));
    (void)weights::bump_offset(fb, sizeof(seppia::kernels::TreeSpec));
    (void)weights::bump_offset(fb, sizeof(seppia::kernels::TreeCommit));
    (void)weights::bump_offset(fb, seppia::kernels::k_max_commit_tokens * sizeof(int32_t));
    return fb.offset;
}

inline std::size_t estimate_taps_arena_bytes(const ArchParams& arch, int tap_count,
                                             int max_rows = k_max_step_rows) noexcept {
    if (tap_count <= 0) return 0;
    constexpr std::size_t k_align = 256;
    const int rows = std::max(k_max_step_rows, max_rows);
    const std::size_t row_bytes = static_cast<std::size_t>(tap_count) *
                                  static_cast<std::size_t>(std::max(1, arch.hidden)) *
                                  sizeof(uint16_t);
    return math::align_up(static_cast<std::size_t>(rows) * row_bytes, k_align);
}

inline std::size_t estimate_prefill_taps_arena_bytes(const ArchParams& arch, int chunk_tokens,
                                                     int tap_count) noexcept {
    if (tap_count <= 0 || chunk_tokens <= 0) return 0;
    return static_cast<std::size_t>(chunk_tokens) * static_cast<std::size_t>(tap_count) *
           static_cast<std::size_t>(std::max(1, arch.hidden)) * sizeof(uint16_t);
}

inline std::size_t estimate_bound_arena_bytes(const ArchParams& arch, int prefill_chunk_tokens,
                                              int tap_count) noexcept {
    const std::size_t swa_stash = estimate_swa_stash_arena_bytes(arch);
    const std::size_t slot_meta = estimate_slot_meta_fixed_bytes();
    const std::size_t fixed_io = estimate_fixed_io_arena_bytes(arch);
    const std::size_t prefill_io =
        layout_prefill_io(std::max(1, prefill_chunk_tokens), arch.hidden).total_bytes;
    const std::size_t taps = estimate_taps_arena_bytes(arch, tap_count);
    const std::size_t prefill_taps =
        estimate_prefill_taps_arena_bytes(arch, std::max(1, prefill_chunk_tokens), tap_count);
    return swa_stash + slot_meta + fixed_io + prefill_io + taps + prefill_taps;
}

inline constexpr std::array<int, 6> k_wide_solo_widths{24, 32, 48, 64, 96, 128};
inline constexpr std::array<int, 7> k_solo_tree_widths{8, 12, 16, 24, 32, 48, 64};

enum StepFlags : uint8_t {
    k_step_paged_kv = 1u << 0,
    k_step_has_edit = 1u << 1,
    k_step_defer_swa = 1u << 2,
    k_step_tree_verify = 1u << 3,
    k_step_record_taps = 1u << 4,
    k_step_swa_staged = 1u << 5,
    k_step_batch_tree = 1u << 6,
    k_step_device_handoff = 1u << 7,
};

constexpr uint8_t make_solo_step_flags(bool paged_kv, bool has_edit, int rows, bool record_taps,
                                       bool is_tree, bool is_device_handoff,
                                       bool defer_swa = true) noexcept {
    return (paged_kv ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
           (has_edit ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
           (rows > 1 ? static_cast<uint8_t>((defer_swa ? static_cast<uint8_t>(k_step_defer_swa)
                                                       : uint8_t{0}) |
                                            static_cast<uint8_t>(k_step_swa_staged))
                     : uint8_t{0}) |
           (record_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
           (is_tree ? static_cast<uint8_t>(k_step_tree_verify) : uint8_t{0}) |
           (is_device_handoff ? static_cast<uint8_t>(k_step_device_handoff) : uint8_t{0});
}

constexpr uint8_t make_batch_step_flags(bool has_edit, bool defer_swa, bool record_taps,
                                        bool use_batch_tree) noexcept {
    return static_cast<uint8_t>(k_step_paged_kv) |
           (has_edit ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
           (defer_swa ? static_cast<uint8_t>(k_step_defer_swa) : uint8_t{0}) |
           (record_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
           (use_batch_tree ? static_cast<uint8_t>(k_step_batch_tree) : uint8_t{0});
}

struct StepKeyContext {
    kv::Format kv_format = kv::Format::bf16;
    uint32_t kv_generation = 0;
    int32_t device_index = 0;
    uint64_t active_lora_hash = 0;
    uint64_t edit_plan_hash = 0;
};

constexpr nn::StepKey make_step_key(const StepKeyContext& ctx, int bucket_rows, int bucket_slots,
                                    nn::HeadSamplePath head_path, nn::StepKind step_kind,
                                    uint8_t flags, uint64_t family_bits = 0) noexcept {
    return nn::StepKey{
        .bucket_rows = static_cast<uint16_t>(bucket_rows),
        .bucket_slots = static_cast<uint16_t>(bucket_slots),
        .head_kind = static_cast<uint8_t>(head_path),
        .step_kind = static_cast<uint8_t>(step_kind),
        .kv_format = static_cast<uint8_t>(ctx.kv_format),
        .flags = flags,
        .kv_generation = ctx.kv_generation,
        .device_index = ctx.device_index,
        .active_lora_hash = ctx.active_lora_hash,
        .edit_plan_hash = ctx.edit_plan_hash,
        .family_bits = family_bits,
    };
}

struct SoloWarmSpec {
    int rows = 1;
    bool is_tree = false;
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    bool record_taps = false;
    bool is_device_handoff = false;
};

struct SoloWarmConfig {
    bool fast_head = false;
    bool has_drafter = false;
    bool has_taps = false;
    bool supports_tree = false;
    bool embed_on_host = false;
    bool kv_is_sealed = false;
    int verify_cap = k_max_decode_m;
    int max_ctx = 0;
};

inline void for_each_solo_warm_spec(const SoloWarmConfig& cfg,
                                    FunctionRef<void(const SoloWarmSpec&)> emit) {
    if (cfg.max_ctx >= 1) {
        emit({.rows = 1,
              .is_tree = false,
              .head_path = nn::HeadSamplePath::dense_logits,
              .record_taps = false,
              .is_device_handoff = false});
    }
    if (!cfg.has_drafter) return;
    const int cap = std::min(cfg.max_ctx, cfg.verify_cap);
    const nn::HeadSamplePath fast_path =
        cfg.fast_head ? nn::HeadSamplePath::pruned_argmax : nn::HeadSamplePath::dense_logits;
    const auto emit_taps_pair = [&](int rows, bool is_tree, nn::HeadSamplePath hp, bool handoff) {
        if (rows < 1 || rows > cap) return;
        if (cfg.kv_is_sealed && rows > (is_tree ? k_max_seal_verify_nodes : k_max_decode_m)) return;
        if (hp == nn::HeadSamplePath::dense_logits && rows > k_max_decode_m) return;
        emit({rows, is_tree, hp, false, handoff});
        if (cfg.has_taps) emit({rows, is_tree, hp, true, handoff});
    };
    for (int rows = 1; rows <= k_max_decode_m; ++rows) {
        emit_taps_pair(rows, false, fast_path, false);
        if (cfg.fast_head) {
            emit_taps_pair(rows, false, nn::HeadSamplePath::dense_logits, false);
            if (rows > 1 && !cfg.embed_on_host) {
                emit_taps_pair(rows, false, nn::HeadSamplePath::pruned_argmax, true);
            }
        }
    }
    if (cfg.fast_head && !cfg.kv_is_sealed) {
        for (int rows : k_wide_solo_widths) {
            emit_taps_pair(rows, false, nn::HeadSamplePath::pruned_argmax, false);
            if (!cfg.embed_on_host) {
                emit_taps_pair(rows, false, nn::HeadSamplePath::pruned_argmax, true);
            }
        }
    }
    if (cfg.fast_head && cfg.has_taps && cfg.supports_tree && !cfg.embed_on_host) {
        for (int rows : k_solo_tree_widths) {
            emit_taps_pair(rows, true, nn::HeadSamplePath::pruned_argmax, false);
        }
    }
}

inline constexpr mem::WarmFlags k_base_warm_flags =
    mem::k_warm_topk_verify | mem::k_warm_seal_after;

constexpr mem::WarmGraphProfile warm_graph_profile(const mem::WarmGraphProfileInput& in) noexcept {
    mem::WarmFlags flags = k_base_warm_flags;
    if (in.fast_head) flags |= mem::k_warm_fast_head;
    if (in.record_taps) flags |= mem::k_warm_record_taps;
    if (in.use_trees) flags |= mem::k_warm_trees;
    const int tap_mult = in.record_taps ? 2 : 1;
    int extra_verify_solo = 0;
    int extra_verify_solo_gpu_embed = 0;
    if (in.has_drafter) {
        extra_verify_solo = (tap_mult - 1) + (in.fast_head ? tap_mult : 0) +
                            (k_max_decode_m - 1) * (in.fast_head ? 2 : 1) * tap_mult +
                            (in.fast_head ? static_cast<int>(k_wide_solo_widths.size()) * tap_mult
                                          : 0);
        if (in.fast_head) {
            extra_verify_solo_gpu_embed =
                (k_max_decode_m - 1 + static_cast<int>(k_wide_solo_widths.size())) * tap_mult;
            if (in.record_taps && in.use_trees) {
                extra_verify_solo_gpu_embed +=
                    static_cast<int>(k_solo_tree_widths.size()) * tap_mult;
            }
        }
    }
    mem::WarmGraphProfile profile{
        .flags = flags,
        .max_decode_m = k_max_decode_m,
        .extra_solo_graphs = 1,
        .extra_verify_solo_graphs = extra_verify_solo,
        .extra_verify_solo_gpu_embed_graphs = extra_verify_solo_gpu_embed,
    };
    mem::set_step_row_buckets(profile, k_step_row_buckets);
    return profile;
}

}  // namespace seppia::models::muse_glimmer
