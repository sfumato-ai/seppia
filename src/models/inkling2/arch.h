#pragma once

#include "core/bump.h"
#include "core/math.h"
#include "kernels/attn/attn.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "nn/dispatch.h"
#include "seppia/model_config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models::inkling2 {

inline constexpr int k_max_layers = 64;
inline constexpr int k_max_visits = 128;
inline constexpr int k_max_loop_passes = 8;

inline constexpr int k_layers = 24;
inline constexpr int k_loop_start = 6;
inline constexpr int k_loop_end = 18;
inline constexpr int k_loop_passes = 3;
inline constexpr int k_visits = 48;
inline constexpr int k_full_visits = 8;
inline constexpr int k_sliding_visits = 40;
inline constexpr int k_hidden = 2304;
inline constexpr int k_q_heads = 24;
inline constexpr int k_kv_heads = 8;
inline constexpr int k_head_dim = 128;
inline constexpr int k_kv_dim = k_kv_heads * k_head_dim;
inline constexpr int k_d_rel = 16;
inline constexpr int k_rel_extent = 1024;
inline constexpr int k_window = 1024;
inline constexpr int k_max_prefill_chunk_tokens =
    seppia::kernels::attn::k_prefill_max_tiles * seppia::kernels::attn::k_prefill_key_tile - k_window;
inline constexpr int k_default_prefill_chunk_tokens = 2048;

constexpr int resolve_prefill_chunk_tokens(int profile_chunk_tokens,
                                           int window = k_window) noexcept {
    const int eff_win = window > 0 ? window : k_window;
    const int max_chunk =
        eff_win < k_window
            ? std::max(576, eff_win * 2)
            : std::max(1, seppia::kernels::attn::k_prefill_max_tiles * seppia::kernels::attn::k_prefill_key_tile -
                              eff_win);
    const int def_chunk =
        eff_win < k_window ? max_chunk : k_default_prefill_chunk_tokens;
    const int req = profile_chunk_tokens > 0 ? profile_chunk_tokens : def_chunk;
    return std::clamp(req, 1, max_chunk);
}
inline constexpr int k_conv_k = 4;
inline constexpr int k_inter = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_top_k = 8;
inline constexpr int k_gate_rank = 64;
inline constexpr int k_block_layers = 6;
inline constexpr int k_vocab_padded = 201024;
inline constexpr int k_vocab_unpadded = 200058;
inline constexpr int k_logits_stride = math::align_up(k_vocab_unpadded, 16);
inline constexpr int k_num_taps = 4;
inline constexpr int32_t k_image_placeholder_token_id = 200054;
inline constexpr float k_default_spec_threshold = 0.8f;
inline constexpr float k_logit_softcap = 30.0f;
inline constexpr int k_page_tokens = 16;

inline constexpr std::array<int, 5> k_decode_widths = {1, 2, 4, 6, 8};
inline constexpr std::array<int, 4> k_verify_widths = {2, 4, 6, 8};
inline constexpr std::array<int, 3> k_tap_visits = {5, 23, 41};

constexpr bool is_full_layer(int layer) noexcept {
    return layer == 5 || layer == 11 || layer == 17 || layer == 23;
}

constexpr bool is_loop_layer(int layer) noexcept {
    return layer >= k_loop_start && layer < k_loop_end;
}

struct Visit {
    int layer = 0;
    int pass = 0;
};

inline constexpr std::array<Visit, k_visits> k_visit_plan = [] {
    std::array<Visit, k_visits> plan{};
    int v = 0;
    for (int l = 0; l < k_loop_start; ++l) plan[v++] = {l, 0};
    for (int p = 0; p < k_loop_passes; ++p) {
        for (int l = k_loop_start; l < k_loop_end; ++l) plan[v++] = {l, p};
    }
    for (int l = k_loop_end; l < k_layers; ++l) plan[v++] = {l, 0};
    return plan;
}();

inline constexpr std::array<int, k_visits> k_ring_index = [] {
    std::array<int, k_visits> out{};
    int next = 0;
    for (int v = 0; v < k_visits; ++v) {
        out[v] = is_full_layer(k_visit_plan[v].layer) ? -1 : next++;
    }
    return out;
}();

inline constexpr std::array<int, k_visits> k_full_index = [] {
    std::array<int, k_visits> out{};
    int next = 0;
    for (int v = 0; v < k_visits; ++v) {
        out[v] = is_full_layer(k_visit_plan[v].layer) ? next++ : -1;
    }
    return out;
}();

enum class Seg : int {
    q = 0,
    gate = 1,
    rel = 2,
    sink = 3,
    k = 4,
    v = 5,
    k_dyn = 6,
    v_dyn = 7,
    count = 8,
};

inline constexpr int k_num_segs = static_cast<int>(Seg::count);

constexpr int seg_index(Seg s) noexcept { return static_cast<int>(s); }

inline constexpr std::array<int, k_num_segs> k_seg_rows = {
    k_q_heads * k_head_dim,
    k_q_heads * k_head_dim,
    k_q_heads * k_d_rel,
    k_q_heads,
    k_kv_dim,
    k_kv_dim,
    k_kv_heads * k_conv_k,
    k_kv_heads * k_conv_k,
};

inline constexpr std::array<int, k_num_segs> k_seg_input = {0, 0, 0, 0, 1, 2, 1, 2};

inline constexpr std::array<int, k_num_segs + 1> k_seg_begin = [] {
    std::array<int, k_num_segs + 1> b{};
    for (int s = 0; s < k_num_segs; ++s) b[s + 1] = b[s] + k_seg_rows[s];
    return b;
}();

inline constexpr int k_proj_rows_sliding = k_seg_begin[seg_index(Seg::k_dyn)];
inline constexpr int k_proj_rows_full = k_seg_begin[k_num_segs];

constexpr int num_segs(bool full) noexcept { return full ? k_num_segs : seg_index(Seg::k_dyn); }
constexpr int proj_rows(bool full) noexcept { return full ? k_proj_rows_full : k_proj_rows_sliding; }

struct ArchParams {
    int layers = k_layers;
    int loop_start = k_loop_start;
    int loop_end = k_loop_end;
    int loop_passes = k_loop_passes;
    int block_layers = k_block_layers;
    int hidden = k_hidden;
    int q_heads = k_q_heads;
    int kv_heads = k_kv_heads;
    int head_dim = k_head_dim;
    int d_rel = k_d_rel;
    int rel_extent = k_rel_extent;
    int window = k_window;
    int conv_k = k_conv_k;
    int inter = k_inter;
    int experts = k_experts;
    int top_k = k_top_k;
    int gate_rank = k_gate_rank;
    int vocab_padded = k_vocab_padded;
    int vocab_unpadded = k_vocab_unpadded;
    int logits_stride = k_logits_stride;
    int32_t image_placeholder_token_id = k_image_placeholder_token_id;

    int visits = k_visits;
    int full_visits = k_full_visits;
    int sliding_visits = k_sliding_visits;
    std::array<int, 3> tap_visits = k_tap_visits;
    std::array<uint8_t, k_max_layers> layer_is_full{};
    std::array<Visit, k_max_visits> visit_plan{};
    std::array<int, k_max_visits> ring_index{};
    std::array<int, k_max_visits> full_index{};
    std::array<int, k_num_segs> seg_rows{};
    std::array<int, k_num_segs + 1> seg_begin{};

    constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
    constexpr int q_dim() const noexcept { return q_heads * head_dim; }
    constexpr int loop_layer_count() const noexcept {
        return loop_end > loop_start ? (loop_end - loop_start) : 0;
    }

    constexpr bool is_full_layer(int layer) const noexcept {
        return layer >= 0 && layer < layers && layer < k_max_layers &&
               layer_is_full[static_cast<std::size_t>(layer)] != 0;
    }

    constexpr bool is_loop_layer(int layer) const noexcept {
        return layer >= loop_start && layer < loop_end;
    }

    constexpr int proj_rows(bool full) const noexcept {
        return full ? seg_begin[k_num_segs] : seg_begin[seg_index(Seg::k_dyn)];
    }

    constexpr int seg_begin_of(Seg s) const noexcept {
        return seg_begin[static_cast<std::size_t>(seg_index(s))];
    }

    constexpr bool is_prod() const noexcept {
        if (layers != k_layers || loop_start != k_loop_start || loop_end != k_loop_end ||
            loop_passes != k_loop_passes || block_layers != k_block_layers ||
            hidden != k_hidden || q_heads != k_q_heads || kv_heads != k_kv_heads ||
            head_dim != k_head_dim || d_rel != k_d_rel || rel_extent != k_rel_extent ||
            window != k_window || conv_k != k_conv_k || inter != k_inter ||
            experts != k_experts || top_k != k_top_k || gate_rank != k_gate_rank ||
            vocab_unpadded != k_vocab_unpadded || visits != k_visits ||
            full_visits != k_full_visits || sliding_visits != k_sliding_visits) {
            return false;
        }
        for (int l = 0; l < k_layers; ++l) {
            if (is_full_layer(l) != inkling2::is_full_layer(l)) return false;
        }
        return true;
    }

    constexpr ModelConfig to_model_config() const noexcept {
        ModelConfig mc = ModelConfig::inkling2_mini();
        mc.hidden = hidden;
        mc.num_layers = layers;
        mc.num_visits = visits;
        mc.full_visits = full_visits;
        mc.sliding_visits = sliding_visits;
        mc.q_heads = q_heads;
        mc.kv_heads = kv_heads;
        mc.head_dim = head_dim;
        mc.d_rel = d_rel;
        mc.rel_extent = rel_extent;
        mc.sliding_window = window;
        mc.inter_size = inter;
        mc.experts = experts;
        mc.top_k = top_k;
        mc.vocab_size = vocab_unpadded;
        mc.vocab_padded = vocab_padded;
        mc.loop_start = loop_start;
        mc.loop_end = loop_end;
        mc.loop_passes = loop_passes;
        mc.gate_rank = gate_rank;
        return mc;
    }

    constexpr void rebuild_derived() noexcept {
        seg_rows = {
            q_heads * head_dim,
            q_heads * head_dim,
            q_heads * d_rel,
            q_heads,
            kv_heads * head_dim,
            kv_heads * head_dim,
            kv_heads * conv_k,
            kv_heads * conv_k,
        };
        seg_begin[0] = 0;
        for (int s = 0; s < k_num_segs; ++s) {
            seg_begin[static_cast<std::size_t>(s + 1)] =
                seg_begin[static_cast<std::size_t>(s)] + seg_rows[static_cast<std::size_t>(s)];
        }
        logits_stride = math::align_up(vocab_unpadded, 16);

        int v = 0;
        const int ls = std::clamp(loop_start, 0, layers);
        const int le = std::clamp(loop_end, ls, layers);
        const int lp = std::clamp(loop_passes, 1, k_max_loop_passes);
        for (int l = 0; l < ls && v < k_max_visits; ++l) {
            visit_plan[static_cast<std::size_t>(v++)] = Visit{l, 0};
        }
        for (int p = 0; p < lp; ++p) {
            for (int l = ls; l < le && v < k_max_visits; ++l) {
                visit_plan[static_cast<std::size_t>(v++)] = Visit{l, p};
            }
        }
        for (int l = le; l < layers && v < k_max_visits; ++l) {
            visit_plan[static_cast<std::size_t>(v++)] = Visit{l, 0};
        }
        visits = v;

        int next_ring = 0;
        int next_full = 0;
        for (int vi = 0; vi < visits; ++vi) {
            const auto vu = static_cast<std::size_t>(vi);
            if (is_full_layer(visit_plan[vu].layer)) {
                ring_index[vu] = -1;
                full_index[vu] = next_full++;
            } else {
                ring_index[vu] = next_ring++;
                full_index[vu] = -1;
            }
        }
        full_visits = next_full;
        sliding_visits = next_ring;

        if (visits == k_visits && layers == k_layers && loop_start == k_loop_start &&
            loop_end == k_loop_end && loop_passes == k_loop_passes) {
            tap_visits = k_tap_visits;
        } else if (visits >= 3) {
            const int t0 = std::max(0, std::min(block_layers - 1, visits - 3));
            const int t2 = std::max(t0 + 2, visits - 2);
            const int t1 = std::clamp((t0 + t2) / 2, t0 + 1, t2 - 1);
            tap_visits = {t0, t1, t2};
        } else {
            tap_visits = {0, std::max(0, visits - 1), std::max(0, visits - 1)};
        }
    }

    static constexpr ArchParams production() noexcept {
        ArchParams a{};
        for (int l = 0; l < k_layers; ++l) {
            a.layer_is_full[static_cast<std::size_t>(l)] =
                inkling2::is_full_layer(l) ? uint8_t{1} : uint8_t{0};
        }
        a.rebuild_derived();
        return a;
    }

    static ArchParams from_config(const ModelConfig& cfg,
                                  const std::vector<bool>& swa_pattern = {},
                                  int block_layers_override = 0,
                                  int32_t image_placeholder_override = -1) noexcept {
        ArchParams a = production();
        if (cfg.num_layers > 0) a.layers = std::min(cfg.num_layers, k_max_layers);
        if (cfg.hidden > 0) a.hidden = cfg.hidden;
        if (cfg.q_heads > 0) a.q_heads = cfg.q_heads;
        if (cfg.kv_heads > 0) a.kv_heads = cfg.kv_heads;
        if (cfg.head_dim > 0) a.head_dim = cfg.head_dim;
        if (cfg.d_rel > 0) a.d_rel = cfg.d_rel;
        if (cfg.rel_extent > 0) a.rel_extent = cfg.rel_extent;
        if (cfg.sliding_window > 0) a.window = cfg.sliding_window;
        if (cfg.inter_size > 0) a.inter = cfg.inter_size;
        if (cfg.experts > 0) a.experts = cfg.experts;
        if (cfg.top_k > 0) a.top_k = cfg.top_k;
        if (cfg.gate_rank > 0) a.gate_rank = cfg.gate_rank;
        if (cfg.vocab_size > 0) a.vocab_unpadded = cfg.vocab_size;
        a.vocab_padded = cfg.vocab_padded > 0 ? cfg.vocab_padded : a.vocab_unpadded;
        if (cfg.loop_passes > 0) a.loop_passes = std::min(cfg.loop_passes, k_max_loop_passes);
        if (cfg.loop_end > cfg.loop_start) {
            a.loop_start = cfg.loop_start;
            a.loop_end = cfg.loop_end;
        } else if (a.layers != k_layers) {
            a.loop_start = a.layers / 4;
            a.loop_end = (a.layers * 3) / 4;
        }
        if (block_layers_override > 0) {
            a.block_layers = block_layers_override;
        } else if (a.layers != k_layers) {
            a.block_layers = std::max(1, a.layers / 4);
        }
        if (image_placeholder_override >= 0) {
            a.image_placeholder_token_id = image_placeholder_override;
        } else if (a.vocab_unpadded <= k_image_placeholder_token_id) {
            a.image_placeholder_token_id = std::max(0, a.vocab_unpadded - 4);
        }

        a.layer_is_full.fill(0);
        if (!swa_pattern.empty()) {
            const int n = std::min(a.layers, static_cast<int>(swa_pattern.size()));
            for (int l = 0; l < n; ++l) {
                a.layer_is_full[static_cast<std::size_t>(l)] =
                    swa_pattern[static_cast<std::size_t>(l)] ? uint8_t{0} : uint8_t{1};
            }
        } else if (a.layers == k_layers && a.block_layers == k_block_layers) {
            for (int l = 0; l < k_layers; ++l) {
                a.layer_is_full[static_cast<std::size_t>(l)] =
                    inkling2::is_full_layer(l) ? uint8_t{1} : uint8_t{0};
            }
        } else {
            const int stride = std::max(1, a.block_layers > 1 ? a.block_layers : 2);
            for (int l = 0; l < a.layers; ++l) {
                const bool full = ((l + 1) % stride == 0) || (l == a.layers - 1);
                a.layer_is_full[static_cast<std::size_t>(l)] = full ? uint8_t{1} : uint8_t{0};
            }
        }
        a.rebuild_derived();
        return a;
    }
};
static_assert(std::is_trivially_copyable_v<ArchParams>);

struct VisionArch {
    int layers = 23;
    int hidden = 1024;
    int heads = 16;
    int head_dim = 64;
    int patch_px = 20;
    int patch_dim = 1200;
    int pos_grid = 32;
    int mlp_dim = 4096;
    int merged = 4096;
    int rope_freqs = 16;
    int weight_group = 128;
    int llm_hidden = k_hidden;

    constexpr int tile_px() const noexcept { return patch_px * 2; }

    constexpr bool is_prod() const noexcept {
        return layers == 23 && hidden == 1024 && heads == 16 && head_dim == 64 &&
               patch_px == 20 && patch_dim == 1200 && pos_grid == 32 && mlp_dim == 4096 &&
               merged == 4096 && rope_freqs == 16 && weight_group == 128 &&
               llm_hidden == k_hidden;
    }

    static constexpr VisionArch production() noexcept { return VisionArch{}; }
};
static_assert(std::is_trivially_copyable_v<VisionArch>);

constexpr int width_slot(int m) noexcept {
    switch (m) {
        case 1: return 0;
        case 2: return 1;
        case 4: return 2;
        case 6: return 3;
        case 8: return 4;
        default: return -1;
    }
}

constexpr int plan_dspark_ctx_tokens(int max_ctx_tokens, std::size_t usable_vram_bytes,
                                     std::size_t bytes_per_token,
                                     int align_tokens = 8) noexcept {
    const int eff_align = align_tokens > 0 ? align_tokens : 8;
    const int min_ctx = 2 * eff_align;
    const int target = max_ctx_tokens > min_ctx ? max_ctx_tokens : min_ctx;
    if (bytes_per_token == 0 || usable_vram_bytes == 0) return target;
    const std::size_t kv_budget = usable_vram_bytes / 4u;
    const std::size_t fit_raw = kv_budget / bytes_per_token;
    if (fit_raw >= static_cast<std::size_t>(target)) return target;
    const std::size_t aligned = (fit_raw / static_cast<std::size_t>(eff_align)) *
                                static_cast<std::size_t>(eff_align);
    const std::size_t clamped = aligned < static_cast<std::size_t>(min_ctx)
                                    ? static_cast<std::size_t>(min_ctx)
                                    : aligned;
    return static_cast<int>(clamped);
}

inline constexpr int k_inkling2_max_tree_nodes = 8;
inline constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;

inline constexpr std::uint8_t k_step_solo_decode =
    static_cast<std::uint8_t>(nn::StepKind::linear_decode);
inline constexpr std::uint8_t k_step_dflash_tree =
    static_cast<std::uint8_t>(nn::StepKind::wide_verify);
inline constexpr std::uint8_t k_step_batch_solo =
    static_cast<std::uint8_t>(nn::StepKind::solo_verify_only);
inline constexpr std::uint8_t k_step_batch_multi =
    static_cast<std::uint8_t>(nn::StepKind::batch_verify);

inline constexpr std::uint8_t k_step_flag_history = 1u << 0;
inline constexpr std::uint8_t k_step_flag_record_taps = 1u << 1;
inline constexpr std::uint8_t k_step_flag_is_spec = 1u << 2;
inline constexpr std::uint8_t k_step_flag_copy_in_graph = 1u << 3;
inline constexpr std::uint8_t k_step_flag_pruned_ready = 1u << 4;
inline constexpr std::uint8_t k_step_flag_paged_slot0 = 1u << 5;

constexpr bool supports_paged_solo_spec(bool kv_resident_active) noexcept {
    return !kv_resident_active;
}

constexpr std::uint64_t pack_step_family_bits(int top_k, int solo_slot_id,
                                              int max_ctx_tokens) noexcept {
    return static_cast<std::uint64_t>(static_cast<std::uint16_t>(top_k)) |
           (static_cast<std::uint64_t>(static_cast<std::uint16_t>(solo_slot_id + 1)) << 16) |
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(max_ctx_tokens)) << 32);
}

constexpr int unpack_step_top_k(std::uint64_t bits) noexcept {
    return static_cast<int>(static_cast<std::uint16_t>(bits & 0xFFFFu));
}

constexpr int unpack_step_solo_slot(std::uint64_t bits) noexcept {
    return static_cast<int>(static_cast<std::uint16_t>((bits >> 16) & 0xFFFFu)) - 1;
}

struct StepKeyContext {
    bool pruned_ready = false;
    kv::Format kv_format = kv::Format::bf16;
    std::uint32_t kv_generation = 0;
    std::uint64_t edit_plan_hash = 0;
    int max_ctx_tokens = 0;
    bool paged_slot0 = false;
};

constexpr nn::StepKey make_step_key(const StepKeyContext& ctx, std::uint8_t step_kind,
                                    nn::HeadSamplePath head_path, int bucket_slots, int rows,
                                    std::uint8_t flags, int top_k = 0,
                                    int solo_slot_id = -1) noexcept {
    if (ctx.pruned_ready) flags |= k_step_flag_pruned_ready;
    if (ctx.paged_slot0) flags |= k_step_flag_paged_slot0;
    return nn::StepKey{
        .bucket_rows = static_cast<std::uint16_t>(rows),
        .bucket_slots = static_cast<std::uint16_t>(bucket_slots),
        .head_kind = static_cast<std::uint8_t>(head_path),
        .step_kind = step_kind,
        .kv_format = static_cast<std::uint8_t>(ctx.kv_format),
        .flags = flags,
        .kv_generation = ctx.kv_generation,
        .device_index = 0,
        .active_lora_hash = 0,
        .edit_plan_hash = ctx.edit_plan_hash,
        .family_bits = pack_step_family_bits(top_k, solo_slot_id, ctx.max_ctx_tokens),
    };
}

struct SoloWarmSpec {
    std::uint8_t step_kind = k_step_solo_decode;
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    int rows = 1;
    std::uint8_t flags = 0;
    int top_k = 0;
};

struct SoloWarmConfig {
    bool enable_spec = false;
    bool pruned_ready = false;
    bool record_taps = false;
    bool supports_tree = false;
    bool tree_copy_in_graph = false;
};

template <typename Fn>
inline void for_each_solo_warm_spec(const SoloWarmConfig& cfg, Fn&& emit) {
    const std::uint8_t tap_flag = cfg.record_taps ? k_step_flag_record_taps : 0u;
    for (std::size_t slot = 0; slot < k_decode_widths.size(); ++slot) {
        if (slot > 0 && !cfg.enable_spec) break;
        const int m = k_decode_widths[slot];
        const std::uint8_t hist_flag = (slot > 0) ? k_step_flag_history : 0u;
        emit({k_step_solo_decode, nn::HeadSamplePath::dense_logits, m,
              static_cast<std::uint8_t>(hist_flag | tap_flag), 0});
        if (slot == 0 && cfg.pruned_ready) {
            emit({k_step_solo_decode, nn::HeadSamplePath::pruned_argmax, 1, tap_flag, 0});
            emit({k_step_solo_decode, nn::HeadSamplePath::pruned_topk, 1, tap_flag, k_graph_top_k});
        }
    }
    if (cfg.enable_spec && cfg.supports_tree) {
        const auto emit_tree = [&](bool rec_taps) {
            const std::uint8_t rt_flag = rec_taps ? k_step_flag_record_taps : 0u;
            const std::uint8_t copy_flag = cfg.tree_copy_in_graph ? k_step_flag_copy_in_graph : 0u;
            const nn::HeadSamplePath greedy_hp = cfg.pruned_ready
                                                     ? nn::HeadSamplePath::pruned_argmax
                                                     : nn::HeadSamplePath::dense_logits;
            emit({k_step_dflash_tree, greedy_hp, k_inkling2_max_tree_nodes,
                  static_cast<std::uint8_t>(k_step_flag_history | rt_flag | copy_flag), 0});
            if (cfg.pruned_ready) {
                emit({k_step_dflash_tree, nn::HeadSamplePath::pruned_topk,
                      k_inkling2_max_tree_nodes,
                      static_cast<std::uint8_t>(k_step_flag_history | rt_flag), k_graph_top_k});
            }
        };
        emit_tree(false);
        if (cfg.record_taps) emit_tree(true);
    }
}

inline constexpr std::size_t k_scratch_align_bytes = 256;
inline constexpr std::size_t k_scratch_counters_reserve_bytes = std::size_t{64} << 10;

inline std::size_t blas_ws_bytes(const ArchParams& arch) noexcept {
    return arch.is_prod() ? seppia::kernels::blas::k_default_workspace_bytes
                          : (std::size_t{2} << 20);
}

struct CtrlUndoLayout {
    float* conv = nullptr;
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    int64_t* pos = nullptr;
};

struct CtrlBackupLayout {
    std::array<float*, 4> conv{};
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    int64_t* pos = nullptr;
};

struct CtrlLayout {
    int64_t* pos_dev = nullptr;
    int64_t* token_dev = nullptr;
    int32_t* sampled_dev = nullptr;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;
    int32_t* verify_width_dev = nullptr;
    int32_t* host_draft_tokens_dev = nullptr;
    seppia::kernels::head::Acceptance* accept_result_dev = nullptr;
    std::array<CtrlUndoLayout, 2> undo{};
    CtrlBackupLayout backup{};
};

inline CtrlLayout layout_ctrl(Bump& b, const ArchParams& arch, bool enable_spec) {
    constexpr std::size_t k_align = k_scratch_align_bytes;
    const int max_topk = std::max(seppia::kernels::head::pruned::k_max_top_k,
                                  seppia::kernels::dense::k_gemv_topk_max_k);
    CtrlLayout lo{};
    lo.pos_dev = b.alloc<int64_t>(1, k_align);
    lo.token_dev = b.alloc<int64_t>(8, k_align);
    lo.sampled_dev = b.alloc<int32_t>(8, k_align);
    lo.topk_ids_dev = b.alloc<int32_t>(static_cast<std::size_t>(max_topk), k_align);
    lo.topk_vals_dev = b.alloc<float>(static_cast<std::size_t>(max_topk), k_align);
    lo.verify_width_dev = b.alloc<int32_t>(1, k_align);
    lo.host_draft_tokens_dev = b.alloc<int32_t>(8, k_align);
    lo.accept_result_dev = b.alloc<seppia::kernels::head::Acceptance>(1, k_align);

    const std::size_t conv_row_floats =
        2u * static_cast<std::size_t>(arch.kv_dim()) + 2u * static_cast<std::size_t>(arch.hidden);
    for (int i = 0; i < 2; ++i) {
        auto& u = lo.undo[static_cast<std::size_t>(i)];
        u.conv = b.alloc<float>(static_cast<std::size_t>(arch.visits) * conv_row_floats, k_align);
        u.k = b.alloc<uint16_t>(static_cast<std::size_t>(arch.sliding_visits) *
                                    static_cast<std::size_t>(arch.kv_dim()),
                                k_align);
        u.v = b.alloc<uint16_t>(static_cast<std::size_t>(arch.sliding_visits) *
                                    static_cast<std::size_t>(arch.kv_dim()),
                                k_align);
        u.pos = b.alloc<int64_t>(static_cast<std::size_t>(arch.sliding_visits), k_align);
    }
    if (enable_spec) {
        const std::array<int, 4> conv_cols{arch.kv_dim(), arch.kv_dim(), arch.hidden, arch.hidden};
        for (int i = 0; i < 4; ++i) {
            lo.backup.conv[static_cast<std::size_t>(i)] = b.alloc<float>(
                static_cast<std::size_t>(arch.visits) * 3u *
                    static_cast<std::size_t>(conv_cols[static_cast<std::size_t>(i)]),
                k_align);
        }
        lo.backup.k = b.alloc<uint16_t>(static_cast<std::size_t>(arch.sliding_visits) * 8u *
                                            static_cast<std::size_t>(arch.kv_dim()),
                                        k_align);
        lo.backup.v = b.alloc<uint16_t>(static_cast<std::size_t>(arch.sliding_visits) * 8u *
                                            static_cast<std::size_t>(arch.kv_dim()),
                                        k_align);
        lo.backup.pos =
            b.alloc<int64_t>(static_cast<std::size_t>(arch.sliding_visits) * 8u, k_align);
    }
    return lo;
}

inline std::size_t measure_ctrl_bytes(const ArchParams& arch, bool enable_spec) {
    Bump b = Bump::measure();
    (void)layout_ctrl(b, arch, enable_spec);
    return b.used_bytes(k_scratch_align_bytes);
}

inline std::size_t count_block_ptrs_per_set(
    const ArchParams& arch = ArchParams::production()) noexcept {
    const int blk = std::max(1, arch.block_layers);
    std::size_t total = 0;
    for (int v = 0; v < arch.visits; ++v) {
        const int l = arch.visit_plan[static_cast<std::size_t>(v)].layer;
        const int nb = l < 1 ? 0 : l <= blk ? 1 : l <= 2 * blk ? 2 : l <= 3 * blk ? 3 : 4;
        total += static_cast<std::size_t>(nb);
        total += static_cast<std::size_t>(nb + (l % blk == 0 ? 1 : 0));
    }
    total += static_cast<std::size_t>(arch.loop_passes) + 4u;
    return total;
}

inline std::size_t measure_decode_out(int m, bool has_history, const ArchParams& arch) noexcept {
    constexpr std::size_t k_align = k_scratch_align_bytes;
    const std::size_t mh = static_cast<std::size_t>(m) * static_cast<std::size_t>(arch.hidden);
    std::size_t bytes =
        math::align_up(mh * sizeof(uint16_t), k_align) +
        math::align_up(static_cast<std::size_t>(m) * static_cast<std::size_t>(arch.logits_stride) *
                           sizeof(float),
                       k_align) +
        math::align_up(static_cast<std::size_t>(m) * k_num_taps *
                           static_cast<std::size_t>(arch.hidden) * sizeof(uint16_t),
                       k_align);
    if (has_history) {
        bytes += 2u * math::align_up(static_cast<std::size_t>(arch.visits) * mh * sizeof(float),
                                     k_align) +
                 2u * math::align_up(static_cast<std::size_t>(arch.visits) *
                                         static_cast<std::size_t>(m) *
                                         static_cast<std::size_t>(arch.kv_dim()) * sizeof(float),
                                     k_align);
    }
    return math::align_up(bytes, k_align);
}

inline std::size_t measure_scratch_fixed_bytes(const ArchParams& arch, bool enable_spec,
                                               std::size_t counters_total_bytes) {
    constexpr std::size_t k_align = k_scratch_align_bytes;
    const int max_m = enable_spec ? k_decode_widths.back() : 1;
    const std::size_t active_sets = 1u + (enable_spec ? k_decode_widths.size() : 1u);
    const std::size_t ptr_pool_bytes = math::align_up(
        active_sets * count_block_ptrs_per_set(arch) * sizeof(const float*), k_align);
    const std::size_t ctrl_bytes = measure_ctrl_bytes(arch, enable_spec);
    const std::size_t ckpt_logits_bytes =
        math::align_up(static_cast<std::size_t>(arch.logits_stride) * sizeof(float), k_align);
    const std::size_t bm_stride = seppia::kernels::head::bitmask_stride_words(arch.vocab_unpadded);
    const std::size_t bitmask_bytes =
        math::align_up(static_cast<std::size_t>(max_m) * bm_stride * sizeof(uint32_t), k_align);
    std::size_t total = math::align_up(counters_total_bytes, k_align) + ctrl_bytes +
                        ptr_pool_bytes + ckpt_logits_bytes + bitmask_bytes;
    for (std::size_t s = 0; s < k_decode_widths.size(); ++s) {
        if (s == 0 || enable_spec) {
            total += measure_decode_out(k_decode_widths[s], s > 0, arch);
        }
    }
    return total;
}

inline std::size_t step_scratch_bytes(const ArchParams& arch, int max_m,
                                      std::size_t attn_ws_bytes) noexcept {
    constexpr std::size_t k_align = k_scratch_align_bytes;
    const std::size_t m = static_cast<std::size_t>(std::max(1, max_m));
    const std::size_t h = static_cast<std::size_t>(std::max(1, arch.hidden));
    const std::size_t q_dim = static_cast<std::size_t>(std::max(1, arch.q_dim()));
    const std::size_t resid_and_act = math::align_up(
        (16u + 2u * static_cast<std::size_t>(std::max(1, arch.loop_passes))) * m * h *
                sizeof(float) +
            m * static_cast<std::size_t>(std::max(1, arch.proj_rows(true))) * sizeof(float) +
            m * q_dim * 4u * sizeof(float),
        k_align);
    const std::size_t attn_ws = math::align_up(attn_ws_bytes, k_align);
    const std::size_t moe_ws = math::align_up(
        m * static_cast<std::size_t>(std::max(1, arch.top_k)) *
                static_cast<std::size_t>(std::max(1, arch.inter)) * 8u * sizeof(float) +
            m * static_cast<std::size_t>(std::max(1, arch.experts)) * 8u * sizeof(float) +
            (std::size_t{16} << 20),
        k_align);
    const std::size_t head_ws = math::align_up(
        blas_ws_bytes(arch) +
            m * static_cast<std::size_t>(std::max(1, arch.logits_stride)) * 2u * sizeof(float) +
            seppia::kernels::head::workspace_bytes(std::max(1, max_m)).scratch_bytes +
            (std::size_t{16} << 20),
        k_align);
    return math::align_up(resid_and_act + std::max(attn_ws + moe_ws + blas_ws_bytes(arch), head_ws),
                          k_align);
}

inline std::size_t estimate_decode_scratch_bytes(const ArchParams& arch, int max_m) noexcept {
    const std::size_t m = static_cast<std::size_t>(std::max(1, max_m));
    const std::size_t kv_h = static_cast<std::size_t>(std::max(1, arch.kv_heads));
    const std::size_t q_h = static_cast<std::size_t>(std::max(1, arch.q_heads));
    const std::size_t gqa = std::max<std::size_t>(1u, q_h / kv_h);
    const std::size_t hd = static_cast<std::size_t>(std::max(1, arch.head_dim));
    const std::size_t attn_ws =
        kv_h * static_cast<std::size_t>(seppia::kernels::attn::k_max_splits) * gqa * m *
            (hd + 4u) * sizeof(float) +
        kv_h * 2u * m * hd * sizeof(uint16_t);
    return step_scratch_bytes(arch, max_m, attn_ws);
}

inline std::size_t estimate_batch_scratch_base_bytes(const ArchParams& arch, int sms) noexcept {
    const seppia::kernels::attn::Shape shape =
        seppia::kernels::attn::Shape::from(arch.to_model_config());
    const int base_rows = k_decode_widths.back();
    const int split_rows = std::max(base_rows, nn::k_max_spec_verify_rows);
    std::size_t paged_attn_ws = 0;
    if (sms > 0) {
        paged_attn_ws = std::max(
            seppia::kernels::attn::decode_paged_scratch_bytes_for(1, base_rows, sms, 0, shape),
            seppia::kernels::attn::decode_paged_scratch_bytes_for(1, split_rows, sms, 0, shape));
    } else {
        const std::size_t max_splits_bytes = seppia::kernels::attn::decode_paged_scratch_bytes(
            split_rows, seppia::kernels::attn::k_decode_paged_max_splits, shape);
        paged_attn_ws =
            std::min(max_splits_bytes, seppia::kernels::attn::k_decode_paged_max_scratch_bytes);
    }
    return step_scratch_bytes(arch, base_rows, paged_attn_ws);
}

inline constexpr mem::WarmFlags k_base_warm_flags =
    mem::k_warm_topk_verify | mem::k_warm_seal_after;

constexpr mem::WarmGraphProfile warm_graph_profile(const mem::WarmGraphProfileInput& in) noexcept {
    mem::WarmFlags flags = k_base_warm_flags | mem::k_warm_second_slot;
    if (in.fast_head) flags |= mem::k_warm_fast_head;
    if (in.record_taps) flags |= mem::k_warm_record_taps;
    const int extra_solo = 1 + (in.fast_head ? 2 : 0);
    const int tree_graphs =
        in.use_trees ? ((1 + (in.fast_head ? 1 : 0)) * (in.record_taps ? 2 : 1)) : 0;
    const int extra_verify_solo =
        in.has_drafter ? (static_cast<int>(k_decode_widths.size()) - 1 + tree_graphs) : 0;
    return mem::WarmGraphProfile{
        .flags = flags,
        .max_decode_m = k_decode_widths.back(),
        .graph_layers = in.graph_layers,
        .extra_solo_graphs = extra_solo,
        .extra_verify_solo_graphs = extra_verify_solo,
    };
}

}
