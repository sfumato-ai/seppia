#pragma once

#include "core/bump.h"
#include "core/checked.h"
#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/head/pruned_unembed.h"
#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "nn/dispatch.h"
#include "seppia/engine.h"
#include "seppia/function_ref.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "vision/image.h"
#include "weights/layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::nemochonk {

inline constexpr std::string_view k_nano_pattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline constexpr std::string_view k_flash_pattern =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";

inline constexpr int k_hidden = 3072;
inline constexpr int k_num_blocks = 40;
inline constexpr int k_num_gdp = 32;
inline constexpr int k_num_dsa = 8;
inline constexpr int k_num_moe = 28;
inline constexpr int k_hc_count = 3;
inline constexpr int k_q_heads = 16;
inline constexpr int k_kv_heads = 1;
inline constexpr int k_head_dim = 256;
inline constexpr int k_dense_inter = 12288;
inline constexpr int k_moe_inter = 4096;
inline constexpr int k_moe_latent = 768;
inline constexpr int k_experts = 512;
inline constexpr int k_top_k = 10;
inline constexpr int k_shared_experts = 1;
inline constexpr float k_routed_scale = 3.16f;
inline constexpr float k_act_clamp = 16.0f;
inline constexpr float k_rms_norm_eps = 1e-5f;
inline constexpr float k_indexer_norm_eps = 1e-6f;
inline constexpr float k_wide_max_forget = 0.1f;

inline constexpr int k_gdp_heads = 24;
inline constexpr int k_gdp_qk_dim = 128;
inline constexpr int k_gdp_v_dim = 64;
inline constexpr int k_gdp_householder = 3;
inline constexpr int k_gdp_conv_k = 4;

inline constexpr int k_idx_heads = 4;
inline constexpr int k_idx_dim = 128;
inline constexpr int k_idx_topk = 2048;
inline constexpr int k_idx_compress = 1;

inline constexpr int k_vocab_size = 262144;
inline constexpr int k_max_ctx_tokens = 1048576;
inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_wide_verify_m = 64;
inline constexpr int k_mtp_default_depth = 2;
inline constexpr int k_mtp_narrow_vocab = 65536;
inline constexpr int k_mtp_wide_vocab = 131072;

inline constexpr int k_vision_layers = 30;
inline constexpr int k_vision_hidden = 2048;
inline constexpr int k_vision_heads = 16;
inline constexpr int k_vision_head_dim = 128;
inline constexpr int k_vision_ffn = 6144;
inline constexpr int k_vision_patch_size = 14;
inline constexpr int k_vision_spatial_merge = 2;
inline constexpr int k_vision_max_image_size = 1540;
inline constexpr float k_vision_rope_theta = 10000.0f;
inline constexpr float k_vision_norm_eps = 1e-5f;
inline constexpr int k_img_token_id = 10;
inline constexpr int k_img_break_token_id = 12;
inline constexpr int k_img_end_token_id = 13;

inline constexpr float k_clip_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float k_clip_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};

enum class MixerKind : uint8_t {
    gdp = 0,
    dsa = 1,
};

enum class FfnKind : uint8_t {
    none = 0,
    dense = 1,
    moe = 2,
};

enum class MtpNormMode : uint8_t {
    megatron = 0,
    eagle = 1,
};

struct BlockSpec {
    MixerKind mixer = MixerKind::gdp;
    FfnKind ffn = FfnKind::none;
    int mixer_sublayer = -1;
    int ffn_sublayer = -1;
    int gdp_index = -1;
    int dsa_index = -1;
    int moe_index = -1;
};

struct Schedule {
    std::string pattern;
    std::vector<BlockSpec> blocks;
    std::vector<int> sublayer_to_block;
    int num_gdp = 0;
    int num_dsa = 0;
    int num_moe = 0;
    int num_dense_ffn = 0;

    int num_blocks() const noexcept { return static_cast<int>(blocks.size()); }
    int num_sublayers() const noexcept { return static_cast<int>(sublayer_to_block.size()); }
};

struct VisionConfig {
    int num_layers = k_vision_layers;
    int hidden = k_vision_hidden;
    int heads = k_vision_heads;
    int head_dim = k_vision_head_dim;
    int ffn_hidden = k_vision_ffn;
    int patch_size = k_vision_patch_size;
    int spatial_merge = k_vision_spatial_merge;
    int max_image_size = k_vision_max_image_size;
    float rope_theta = k_vision_rope_theta;
    float norm_eps = k_vision_norm_eps;
    int image_token_id = k_img_token_id;
    int image_break_id = k_img_break_token_id;
    int image_end_id = k_img_end_token_id;
    bool gelu_tanh = true;
};

struct MtpConfig {
    bool enabled = false;
    int n_layers = 1;
    int depth = k_mtp_default_depth;
    bool is_moe = true;
    bool shortcut_moe = true;
    MtpNormMode norm_strategy = MtpNormMode::megatron;
    bool index_share_for_mtp_iteration = false;
    bool fp8_kv_cache = true;
    int dsa_heads = 0;
    int dsa_head_dim = k_idx_dim;
    int dsa_topk = k_idx_topk;
    float dsa_norm_eps = k_indexer_norm_eps;
};

struct ArchConfig {
    ModelConfig base{};
    Schedule schedule{};
    int dense_inter_size = k_dense_inter;
    int moe_inter_size = k_moe_inter;
    int moe_latent_dim = k_moe_latent;
    int num_shared_experts = k_shared_experts;
    int num_householder = k_gdp_householder;
    int gdp_v_head_dim = k_gdp_v_dim;
    float gdp_decay_min = 0.0f;
    float act_clamp = k_act_clamp;
    float wide_max_forget = k_wide_max_forget;
    float indexer_norm_eps = k_indexer_norm_eps;
    float softmax_tanh_gating = 0.0f;
    bool expert_weights_norm = true;
    bool shortcut_moe_pos1 = true;
    bool fp8_kv_cache = true;
    bool has_vision = false;
    VisionConfig vision{};
    MtpConfig mtp{};
};

inline Schedule parse_hybrid_pattern(std::string_view pattern) {
    if (pattern.empty()) {
        throw std::invalid_argument("nemochonk: empty hybrid_layer_pattern");
    }
    Schedule sched{};
    sched.pattern.assign(pattern.data(), pattern.size());
    sched.sublayer_to_block.resize(pattern.size(), -1);

    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        if (ch == 'M' || ch == '*') {
            BlockSpec blk{};
            blk.mixer = (ch == 'M') ? MixerKind::gdp : MixerKind::dsa;
            blk.mixer_sublayer = static_cast<int>(i);
            if (blk.mixer == MixerKind::gdp) {
                blk.gdp_index = sched.num_gdp++;
            } else {
                blk.dsa_index = sched.num_dsa++;
            }
            const int bid = static_cast<int>(sched.blocks.size());
            sched.blocks.push_back(blk);
            sched.sublayer_to_block[i] = bid;
        } else if (ch == '-' || ch == 'E') {
            if (sched.blocks.empty()) {
                throw std::invalid_argument(
                    "nemochonk: hybrid_layer_pattern cannot start with FFN token");
            }
            BlockSpec& cur = sched.blocks.back();
            if (cur.ffn != FfnKind::none) {
                throw std::invalid_argument(
                    "nemochonk: consecutive FFN tokens in hybrid_layer_pattern");
            }
            cur.ffn = (ch == '-') ? FfnKind::dense : FfnKind::moe;
            cur.ffn_sublayer = static_cast<int>(i);
            if (cur.ffn == FfnKind::moe) {
                cur.moe_index = sched.num_moe++;
            } else {
                ++sched.num_dense_ffn;
            }
            sched.sublayer_to_block[i] = static_cast<int>(sched.blocks.size()) - 1;
        } else {
            throw std::invalid_argument(
                std::string("nemochonk: invalid character '") + ch +
                "' in hybrid_layer_pattern");
        }
    }

    if (sched.blocks.empty()) {
        throw std::invalid_argument("nemochonk: hybrid_layer_pattern has zero blocks");
    }
    if (sched.num_dsa > kv::k_max_full_visits) {
        throw std::invalid_argument("nemochonk: DSA block count exceeds k_max_full_visits");
    }
    return sched;
}

inline Schedule schedule_from_gguf_arrays(int block_count,
                                          const std::vector<uint64_t>& kv_heads_arr,
                                          const std::vector<uint64_t>& ffn_arr,
                                          const std::vector<uint64_t>& exp_ffn_arr) {
    if (block_count <= 0) {
        throw std::invalid_argument("nemochonk: block_count must be > 0");
    }
    const auto n = static_cast<std::size_t>(block_count);
    std::string pattern;
    pattern.reserve(n * 2);
    for (std::size_t b = 0; b < n; ++b) {
        const uint64_t kv_h = b < kv_heads_arr.size() ? kv_heads_arr[b] : 0u;
        const uint64_t d_ffn = b < ffn_arr.size() ? ffn_arr[b] : 0u;
        const uint64_t e_ffn = b < exp_ffn_arr.size() ? exp_ffn_arr[b] : 0u;
        if (d_ffn > 0 && e_ffn > 0) {
            throw std::invalid_argument(
                "nemochonk: GGUF block has both dense and MoE feed_forward_length");
        }
        pattern.push_back(kv_h > 0 ? '*' : 'M');
        if (e_ffn > 0) {
            pattern.push_back('E');
        } else if (d_ffn > 0) {
            pattern.push_back('-');
        }
    }
    return parse_hybrid_pattern(pattern);
}

constexpr ModelConfig default_nano_model_config() noexcept {
    return ModelConfig{
        .hidden = k_hidden,
        .num_layers = k_num_blocks,
        .num_visits = k_num_blocks,
        .full_visits = k_num_dsa,
        .sliding_visits = 0,
        .q_heads = k_q_heads,
        .kv_heads = k_kv_heads,
        .head_dim = k_head_dim,
        .inter_size = k_moe_inter,
        .experts = k_experts,
        .top_k = k_top_k,
        .vocab_size = k_vocab_size,
        .vocab_padded = k_vocab_size,
        .rotary_dim = 0,
        .shared_inter_size = k_moe_inter,
        .hc_count = k_hc_count,
        .gdn_k_heads = k_gdp_heads,
        .gdn_v_heads = k_gdp_heads,
        .gdn_head_dim = k_gdp_qk_dim,
        .gdn_conv_k = k_gdp_conv_k,
        .indexer_q_heads = k_idx_heads,
        .indexer_kv_heads = 1,
        .indexer_head_dim = k_idx_dim,
        .indexer_budget = k_idx_topk,
        .indexer_compress_ratio = k_idx_compress,
        .routed_scaling_factor = k_routed_scale,
        .max_position_embeddings = k_max_ctx_tokens,
        .rope_theta = 10000.0f,
        .rms_norm_eps = k_rms_norm_eps,
        .rope_kind = RopeKind::none,
        .router_score = RouterScore::normalized_sigmoid_score_bias,
        .has_vision = true,
        .has_mtp = true,
        .max_mtp_depth = 6,
    };
}

constexpr int gdp_channels(int heads, int qk_dim = k_gdp_qk_dim, int v_dim = k_gdp_v_dim,
                           int r = k_gdp_householder) noexcept {
    return heads * (qk_dim + r * (qk_dim + v_dim));
}

constexpr std::size_t gdp_conv_layer_elems(int heads, int qk_dim = k_gdp_qk_dim,
                                           int v_dim = k_gdp_v_dim, int conv_k = k_gdp_conv_k,
                                           int r = k_gdp_householder) noexcept {
    if (heads <= 0 || conv_k <= 1) return 0;
    return static_cast<std::size_t>(conv_k - 1) *
           static_cast<std::size_t>(gdp_channels(heads, qk_dim, v_dim, r));
}

constexpr std::size_t gdp_rec_layer_elems(int heads, int qk_dim = k_gdp_qk_dim,
                                          int v_dim = k_gdp_v_dim) noexcept {
    if (heads <= 0 || qk_dim <= 0 || v_dim <= 0) return 0;
    return static_cast<std::size_t>(heads) * static_cast<std::size_t>(v_dim) *
           static_cast<std::size_t>(qk_dim);
}

constexpr std::size_t gdp_state_bytes(int num_gdp_layers, int heads, int qk_dim = k_gdp_qk_dim,
                                      int v_dim = k_gdp_v_dim, int conv_k = k_gdp_conv_k,
                                      int r = k_gdp_householder) noexcept {
    if (num_gdp_layers <= 0) return 0;
    return static_cast<std::size_t>(num_gdp_layers) *
           (gdp_conv_layer_elems(heads, qk_dim, v_dim, conv_k, r) +
            gdp_rec_layer_elems(heads, qk_dim, v_dim)) *
           sizeof(float);
}

struct KvLayerBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;

    constexpr std::size_t sum() const noexcept { return k + v + aux + pool; }
};

constexpr KvLayerBytes single_layer_kv_bytes(kv::Format fmt, int tokens,
                                             const ModelConfig& cfg) noexcept {
    if (!kv::is_supported_format(fmt) || tokens <= 0) return {};
    const int kvh = cfg.kv_heads > 0 ? cfg.kv_heads : k_kv_heads;
    const int hd = cfg.head_dim > 0 ? cfg.head_dim : k_head_dim;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_dim;
    const int ratio = cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    return {seppia::kernels::attn::gqa_k_bytes(fmt, tokens, kvh, hd),
            seppia::kernels::attn::gqa_v_bytes(fmt, tokens, kvh, hd),
            seppia::kernels::attn::gqa_aux_bytes(fmt, tokens, kvh, hd),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

constexpr kv::Format resolve_mtp_kv_format(kv::Format trunk_fmt, bool has_fp8) noexcept {
    if (kv::is_sealed(trunk_fmt)) return has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    return trunk_fmt;
}

constexpr int adaptive_mtp_depth(int base_depth, int64_t ctx_tokens,
                                 bool max_tokens_explicit) noexcept {
    if (base_depth <= 0) return 0;
    if (max_tokens_explicit) return base_depth;
    if (ctx_tokens >= 262144) return 0;
    if (ctx_tokens >= 131072) return base_depth < 2 ? base_depth : 2;
    return base_depth;
}

struct PrefillChunkDecision {
    int exec_chunk_cap = 64;
    int updated_ceiling = 0;
};

constexpr PrefillChunkDecision resolve_prefill_chunk_decision(int profile_chunk_tokens,
                                                              int vram_fitted_cap,
                                                              int current_ceiling,
                                                              bool unstaged_spill,
                                                              int spill_decode_cap) noexcept {
    const int base_cap = profile_chunk_tokens > 64 ? profile_chunk_tokens : 64;
    if (unstaged_spill) {
        const int decode_cap = spill_decode_cap > 1 ? spill_decode_cap : 1;
        return PrefillChunkDecision{
            .exec_chunk_cap = base_cap < decode_cap ? base_cap : decode_cap,
            .updated_ceiling = current_ceiling,
        };
    }
    const int fitted =
        (vram_fitted_cap > 0 && vram_fitted_cap < base_cap) ? vram_fitted_cap : base_cap;
    int new_ceiling = current_ceiling;
    if (fitted < base_cap && (new_ceiling <= 0 || fitted < new_ceiling)) {
        new_ceiling = fitted;
    }
    return PrefillChunkDecision{
        .exec_chunk_cap = fitted,
        .updated_ceiling = new_ceiling,
    };
}

constexpr vision::GridSpec vision_grid_spec(const VisionConfig& vc = {}) noexcept {
    const int tile_px = vc.patch_size * vc.spatial_merge;
    const int max_side = vc.max_image_size;
    const int max_grid = tile_px > 0 ? (max_side / tile_px) : 0;
    const int max_toks = max_grid * (max_grid + 1);
    return vision::GridSpec{
        .tile_px = tile_px,
        .row_extra_tokens = 1,
        .image_extra_tokens = 0,
        .min_pixels = 0,
        .max_tokens = max_toks > 0 ? max_toks : 3080,
        .max_side_px = max_side,
        .resize_policy = vision::ResizePolicy::max_side_deferred_f32,
        .alpha_bg = vision::AlphaBg::white,
    };
}

inline void validate_vision_config(const VisionConfig& vc) {
    if (vc.num_layers <= 0 || vc.hidden <= 0 || vc.heads <= 0 || (vc.hidden % vc.heads) != 0 ||
        vc.head_dim != vc.hidden / vc.heads || vc.ffn_hidden <= 0 || vc.patch_size <= 0 ||
        vc.spatial_merge <= 0 || vc.max_image_size <= 0 || !std::isfinite(vc.rope_theta) ||
        vc.rope_theta <= 0.0f || !std::isfinite(vc.norm_eps) || vc.norm_eps <= 0.0f) {
        throw std::invalid_argument("nemochonk: invalid Pixtral vision config");
    }
}

inline void validate_arch_config(const ArchConfig& arch) {
    const ModelConfig& cfg = arch.base;
    if (cfg.hidden <= 0 || (cfg.hidden % 4) != 0) {
        throw std::invalid_argument("nemochonk: hidden dim must be positive and divisible by 4");
    }
    if (arch.schedule.blocks.empty()) {
        throw std::invalid_argument("nemochonk: schedule has zero blocks");
    }
    if (cfg.num_layers != arch.schedule.num_blocks()) {
        throw std::invalid_argument("nemochonk: num_layers must equal schedule block count");
    }
    if (arch.schedule.num_dsa > kv::k_max_full_visits) {
        throw std::invalid_argument("nemochonk: DSA layer count exceeds k_max_full_visits");
    }
    if (cfg.hc_count != k_hc_count) {
        throw std::invalid_argument("nemochonk: num_residuals must be 3");
    }
    if (arch.num_householder != k_gdp_householder) {
        throw std::invalid_argument("nemochonk: num_householder must be 3");
    }
    if (cfg.gdn_conv_k != k_gdp_conv_k) {
        throw std::invalid_argument("nemochonk: conv_kernel_size must be 4");
    }
    if (cfg.gdn_head_dim != k_gdp_qk_dim) {
        throw std::invalid_argument("nemochonk: qk_head_dim must be 128");
    }
    if (arch.gdp_v_head_dim != k_gdp_v_dim) {
        throw std::invalid_argument("nemochonk: v_head_dim must be 64");
    }
    if (cfg.gdn_k_heads <= 0 || cfg.gdn_k_heads > 256 || cfg.gdn_k_heads != cfg.gdn_v_heads) {
        throw std::invalid_argument(
            "nemochonk: n_qk_heads must equal n_v_heads and be in [1, 256]");
    }
    if (!std::isfinite(arch.act_clamp) || arch.act_clamp != k_act_clamp) {
        throw std::invalid_argument("nemochonk: squared_relu_tanh_clamp_scale must be 16.0");
    }
    if (!arch.expert_weights_norm) {
        throw std::invalid_argument("nemochonk: expert_weights_norm must be true");
    }
    if (arch.schedule.num_moe > 0 && arch.num_shared_experts != 1) {
        throw std::invalid_argument("nemochonk: n_expert_shared must be 1");
    }
    if (!std::isfinite(arch.gdp_decay_min) || arch.gdp_decay_min > 0.0f) {
        throw std::invalid_argument("nemochonk: gdp decay_min must be finite and <= 0");
    }
    if (arch.schedule.num_dsa > 0) {
        if (cfg.kv_heads != 1) {
            throw std::invalid_argument("nemochonk: DSA blocks require n_kv_heads == 1");
        }
        if (cfg.q_heads <= 0 || cfg.head_dim != k_head_dim) {
            throw std::invalid_argument("nemochonk: DSA blocks require head_dim == 256");
        }
        if (cfg.indexer_q_heads <= 0 || cfg.indexer_head_dim != k_idx_dim ||
            cfg.indexer_budget <= 0 || cfg.indexer_budget > seppia::kernels::attn::k_qsa_max_top_blocks) {
            throw std::invalid_argument("nemochonk: invalid DSA indexer geometry");
        }
    }
    if (cfg.router_score != RouterScore::normalized_sigmoid_score_bias &&
        cfg.router_score != RouterScore::normalized_sigmoid_logit_bias) {
        throw std::invalid_argument("nemochonk: invalid router_score");
    }
    if (!std::isfinite(arch.softmax_tanh_gating) || arch.softmax_tanh_gating < 0.0f) {
        throw std::invalid_argument("nemochonk: softmax_tanh_gating must be finite and >= 0");
    }
    if (arch.mtp.enabled) {
        if (arch.mtp.n_layers != 1) {
            throw std::invalid_argument("nemochonk: mtp.n_layers must be 1");
        }
        if (arch.mtp.index_share_for_mtp_iteration) {
            throw std::invalid_argument(
                "nemochonk: mtp.index_share_for_mtp_iteration=true is unsupported");
        }
        if (arch.mtp.depth < 1 || arch.mtp.depth > k_max_decode_m) {
            throw std::invalid_argument("nemochonk: invalid mtp.depth");
        }
    }
    if (arch.has_vision) {
        validate_vision_config(arch.vision);
    }
    (void)checked::mul_bytes(static_cast<std::size_t>(std::max(1, cfg.vocab_size)),
                             static_cast<std::size_t>(cfg.hidden), "nemochonk: vocab*hidden");
    (void)checked::mul_bytes(static_cast<std::size_t>(arch.schedule.num_gdp),
                             gdp_rec_layer_elems(cfg.gdn_k_heads, cfg.gdn_head_dim,
                                                 arch.gdp_v_head_dim) *
                                 sizeof(float),
                             "nemochonk: gdp_state");
}

inline constexpr int k_nemochonk_max_tree_nodes = 8;
inline constexpr int k_max_step_rows = 128;
static_assert(k_max_step_rows == nn::k_max_spec_verify_rows);
inline constexpr std::array<uint8_t, 13> k_step_row_buckets{
    1, 4, 8, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};
inline constexpr std::array<int, 3> k_wide_solo_widths{16, 32, 64};

constexpr uint8_t pick_step_row_bucket(int rows) noexcept {
    for (uint8_t b : k_step_row_buckets) {
        if (rows <= static_cast<int>(b)) return b;
    }
    return k_step_row_buckets.back();
}

enum StepFlags : uint8_t {
    k_step_paged_kv = 1u << 0,
    k_step_sparse_dsa = 1u << 1,
    k_step_has_edit = 1u << 2,
    k_step_defer_gdp = 1u << 3,
    k_step_tree_verify = 1u << 4,
    k_step_record_taps = 1u << 5,
    k_step_kv_resident = 1u << 6,
    k_step_device_handoff = 1u << 7,
};

constexpr uint8_t make_solo_step_flags(bool paged_kv, bool sparse_dsa, bool has_edit, int rows,
                                       bool record_taps, bool is_tree,
                                       bool is_device_handoff,
                                       bool defer_gdp = true) noexcept {
    return (paged_kv ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
           (sparse_dsa ? static_cast<uint8_t>(k_step_sparse_dsa) : uint8_t{0}) |
           (has_edit ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
           ((rows > 1 && defer_gdp) ? static_cast<uint8_t>(k_step_defer_gdp) : uint8_t{0}) |
           (record_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
           (is_tree ? static_cast<uint8_t>(k_step_tree_verify) : uint8_t{0}) |
           (is_device_handoff ? static_cast<uint8_t>(k_step_device_handoff) : uint8_t{0});
}

struct StepKeyContext {
    kv::Format kv_format = kv::Format::bf16;
    bool kv_resident = false;
    uint32_t kv_generation = 0;
    int32_t device_index = 0;
    uint64_t active_lora_hash = 0;
    uint64_t edit_plan_hash = 0;
    bool direct_experts = false;
};

constexpr nn::StepKey make_step_key(const StepKeyContext& ctx, int bucket_rows, int bucket_slots,
                                    uint8_t head_kind, uint8_t step_kind, uint8_t flags,
                                    uint64_t family_bits = 0) noexcept {
    return nn::StepKey{
        .bucket_rows = static_cast<uint16_t>(bucket_rows),
        .bucket_slots = static_cast<uint16_t>(bucket_slots),
        .head_kind = head_kind,
        .step_kind = step_kind,
        .kv_format = static_cast<uint8_t>(ctx.kv_format),
        .flags = static_cast<uint8_t>(
            flags | (ctx.kv_resident ? static_cast<uint8_t>(k_step_kv_resident) : uint8_t{0})),
        .kv_generation = ctx.kv_generation,
        .device_index = ctx.device_index,
        .active_lora_hash = ctx.active_lora_hash,
        .edit_plan_hash = ctx.edit_plan_hash,
        .family_bits = family_bits,
        .direct_experts = ctx.direct_experts,
    };
}

struct SoloWarmSpec {
    int rows = 1;
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    bool sparse_dsa = false;
    bool record_taps = false;
    bool is_tree = false;
    bool is_device_handoff = false;
};

struct SoloWarmConfig {
    bool fast_head = false;
    bool has_drafter = false;
    bool has_taps = false;
    bool supports_tree = false;
    bool warm_sparse_dsa = false;
    bool embed_on_host = false;
    bool kv_is_sealed = false;
    int solo_cap = k_max_decode_m;
    int wide_cap = k_max_wide_verify_m;
    int max_ctx = 0;
};

inline void for_each_solo_warm_spec(const SoloWarmConfig& cfg,
                                    FunctionRef<void(const SoloWarmSpec&)> emit) {
    const auto emit_sparse = [&](int rows, nn::HeadSamplePath hp, bool rec_taps, bool is_tree,
                                 bool handoff) {
        if (rows < 1 || rows > cfg.max_ctx) return;
        emit({rows, hp, false, rec_taps, is_tree, handoff});
        if (cfg.warm_sparse_dsa) emit({rows, hp, true, rec_taps, is_tree, handoff});
    };
    const auto emit_row = [&](int rows, bool rec_taps) {
        emit_sparse(rows, nn::HeadSamplePath::dense_logits, rec_taps, false, false);
        if (cfg.fast_head) {
            const nn::HeadSamplePath hp = nn::pick_head_path(nn::HeadSampleQuery{
                .m = rows,
                .top_k = 1,
                .pruned_max_m = seppia::kernels::head::pruned::k_max_rows,
                .pruned_max_k = seppia::kernels::head::pruned::k_max_top_k,
                .has_pruned = true,
            });
            if (hp != nn::HeadSamplePath::dense_logits) {
                emit_sparse(rows, hp, rec_taps, false, false);
                if (rows > 1 && rows <= k_max_decode_m && cfg.has_drafter && !cfg.embed_on_host) {
                    emit_sparse(rows, hp, rec_taps, false, true);
                }
            }
        }
    };

    emit_row(1, false);
    if (cfg.has_taps) emit_row(1, true);
    if (cfg.solo_cap <= 1) return;
    for (int rows = 2; rows <= std::min(k_max_decode_m, cfg.solo_cap); ++rows) {
        emit_row(rows, false);
        if (cfg.has_taps) emit_row(rows, true);
    }
    if (!cfg.kv_is_sealed) {
        const int wide_limit = std::min({cfg.max_ctx, cfg.wide_cap, k_max_wide_verify_m});
        for (int rows : k_wide_solo_widths) {
            if (rows > wide_limit) break;
            if (cfg.fast_head) {
                emit_sparse(rows, nn::HeadSamplePath::pruned_argmax, false, false, false);
                if (cfg.has_taps) {
                    emit_sparse(rows, nn::HeadSamplePath::pruned_argmax, true, false, false);
                }
                if (!cfg.embed_on_host && cfg.has_drafter) {
                    emit_sparse(rows, nn::HeadSamplePath::pruned_argmax, false, false, true);
                    if (cfg.has_taps) {
                        emit_sparse(rows, nn::HeadSamplePath::pruned_argmax, true, false, true);
                    }
                }
            } else {
                emit_sparse(rows, nn::HeadSamplePath::dense_logits, false, false, false);
                if (cfg.has_taps) {
                    emit_sparse(rows, nn::HeadSamplePath::dense_logits, true, false, false);
                }
            }
        }
    }
    if (cfg.fast_head && cfg.has_taps && cfg.supports_tree && !cfg.embed_on_host &&
        k_nemochonk_max_tree_nodes <= cfg.max_ctx) {
        emit_sparse(k_nemochonk_max_tree_nodes, nn::HeadSamplePath::pruned_argmax, false, true,
                    false);
        emit_sparse(k_nemochonk_max_tree_nodes, nn::HeadSamplePath::pruned_argmax, true, true,
                    false);
    }
}

struct PrefillIoLayout {
    std::size_t tok_off = 0;
    std::size_t emb_off = 0;
    std::size_t y_off = 0;
    std::size_t brk_off = 0;
    std::size_t end_off = 0;
    std::size_t st_off = 0;
    std::size_t total_bytes = 0;
};

inline PrefillIoLayout layout_prefill_io(int target, int hidden) {
    const int rows = std::max(target, 64);
    const std::size_t row_bytes =
        checked::mul(checked::narrow<std::size_t>(std::max(1, hidden)), sizeof(uint16_t));
    Bump pb;
    PrefillIoLayout l{};
    l.tok_off =
        weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), sizeof(int32_t)));
    l.emb_off = weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.y_off = weights::bump_offset(pb, checked::mul(static_cast<std::size_t>(rows), row_bytes));
    l.brk_off = weights::bump_offset(pb, row_bytes);
    l.end_off = weights::bump_offset(pb, row_bytes);
    l.st_off = weights::bump_offset(pb, 2u * sizeof(int32_t));
    l.total_bytes = pb.offset;
    return l;
}

inline constexpr int k_dsa_select_subchunk = 64;

constexpr uint8_t pick_dsa_horizon_bucket(int needed_tokens, int max_ctx) noexcept {
    const int capped = needed_tokens < max_ctx ? needed_tokens : max_ctx;
    int lim = 4096;
    uint8_t b = 0;
    while (lim < capped && b < 10) {
        lim <<= 1;
        ++b;
    }
    return b;
}

constexpr int dsa_horizon_from_bucket(uint8_t bucket, int max_ctx) noexcept {
    const int lim = 4096 << (bucket < 10 ? bucket : 10);
    return lim < max_ctx ? lim : max_ctx;
}

constexpr int dsa_mtp_warm_plan_count(int max_ctx, int indexer_budget) noexcept {
    if (indexer_budget <= 0 || max_ctx <= indexer_budget) return 1;
    const uint8_t min_bucket = pick_dsa_horizon_bucket(indexer_budget + 1, max_ctx);
    const uint8_t max_bucket = pick_dsa_horizon_bucket(max_ctx, max_ctx);
    return 1 + static_cast<int>(max_bucket - min_bucket) + 1;
}

inline std::size_t estimate_unstaged_prefill_bytes(const ArchConfig& arch, int tap_count,
                                                   int min_chunk_tokens = 64,
                                                   int ctx_tokens = 0) noexcept {
    constexpr std::size_t k_align = weights::k_align_bytes;
    const ModelConfig& cfg = arch.base;
    const int rows_i = std::max(min_chunk_tokens, 64);
    const std::size_t rows = static_cast<std::size_t>(rows_i);
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, cfg.hidden));
    const std::size_t hc = static_cast<std::size_t>(std::max(1, cfg.hc_count));
    const std::size_t q_dim = static_cast<std::size_t>(std::max(1, cfg.q_heads)) *
                              static_cast<std::size_t>(std::max(1, cfg.head_dim));
    const std::size_t kv_dim = static_cast<std::size_t>(std::max(1, cfg.kv_heads)) *
                               static_cast<std::size_t>(std::max(1, cfg.head_dim));
    const std::size_t blas_ws = seppia::kernels::blas::k_default_workspace_bytes;
    auto aligned = [](std::size_t bytes) noexcept { return math::align_up(bytes, k_align); };

    const std::size_t io_bytes = layout_prefill_io(rows_i, cfg.hidden).total_bytes;
    const std::size_t outer_bytes =
        mem::sat_add(aligned(rows * hc * hidden * sizeof(float)),
                     8u * aligned(rows * hidden * sizeof(uint16_t)));

    const std::size_t g_ch = static_cast<std::size_t>(
        std::max(1, gdp_channels(cfg.gdn_k_heads, cfg.gdn_head_dim, arch.gdp_v_head_dim,
                                 arch.num_householder)));
    const std::size_t g_out = static_cast<std::size_t>(std::max(1, cfg.gdn_k_heads)) *
                              static_cast<std::size_t>(std::max(1, arch.gdp_v_head_dim));
    const std::size_t g_gates = static_cast<std::size_t>(std::max(1, cfg.gdn_k_heads)) *
                                static_cast<std::size_t>(1 + std::max(1, arch.num_householder));
    const std::size_t gdp_peak =
        aligned(rows * (g_ch + g_out + g_gates) * sizeof(uint16_t)) +
        aligned(rows * g_ch * sizeof(uint16_t)) + aligned(rows * g_out * sizeof(float)) + blas_ws;

    const std::size_t idx_dim = static_cast<std::size_t>(std::max(1, cfg.indexer_q_heads)) *
                                static_cast<std::size_t>(std::max(1, cfg.indexer_head_dim));
    const std::size_t idx_topk = static_cast<std::size_t>(std::max(1, cfg.indexer_budget));
    const int idx_ratio = std::max(
        1, cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress);
    const int eff_ctx =
        ctx_tokens > 0 ? ctx_tokens : std::max(rows_i, cfg.max_position_embeddings);
    const int max_blocks = math::ceil_div(eff_ctx, idx_ratio);
    const std::size_t sel_ws =
        (arch.schedule.num_dsa > 0 && cfg.indexer_budget > 0)
            ? aligned(seppia::kernels::attn::qsa_index_select_scratch_bytes(
                  std::min(rows_i, k_dsa_select_subchunk), max_blocks))
            : std::size_t{0};
    const std::size_t dsa_peak =
        aligned(rows * (q_dim + 2u * kv_dim +
                        static_cast<std::size_t>(std::max(1, cfg.indexer_head_dim)) +
                        static_cast<std::size_t>(std::max(1, cfg.indexer_q_heads))) *
                sizeof(uint16_t)) +
        aligned(rows * hidden * sizeof(uint16_t)) +
        aligned(rows * q_dim * sizeof(uint16_t)) + aligned(rows * idx_dim * sizeof(uint16_t)) +
        aligned(rows * idx_topk * sizeof(int32_t)) + aligned(rows * sizeof(int32_t)) +
        sel_ws + blas_ws;

    const std::size_t dense_inter = static_cast<std::size_t>(std::max(1, arch.dense_inter_size));
    const std::size_t moe_inter = static_cast<std::size_t>(std::max(1, arch.moe_inter_size));
    const std::size_t moe_latent = static_cast<std::size_t>(std::max(1, arch.moe_latent_dim));
    const std::size_t top_k = static_cast<std::size_t>(std::max(1, cfg.top_k));
    const std::size_t experts = static_cast<std::size_t>(std::max(1, cfg.experts));
    const std::size_t ffn_peak =
        2u * aligned(rows * dense_inter * sizeof(uint16_t)) +
        aligned(rows * top_k * (moe_inter + moe_latent) * sizeof(uint16_t)) +
        aligned(rows * experts * sizeof(float)) +
        2u * aligned(moe_inter * moe_latent * sizeof(uint16_t)) +
        aligned(rows * moe_latent * sizeof(float)) + blas_ws;

    const std::size_t head_peak =
        aligned(static_cast<std::size_t>(std::max(1, cfg.vocab_size)) * sizeof(float)) + blas_ws;
    const std::size_t taps_bytes =
        (tap_count > 0 && cfg.hidden > 0)
            ? aligned(rows * static_cast<std::size_t>(tap_count) * hidden * sizeof(uint16_t))
            : std::size_t{0};

    const std::size_t block_peak = std::max({gdp_peak, dsa_peak, ffn_peak, head_peak});
    return mem::sat_add(mem::sat_add(io_bytes, outer_bytes), mem::sat_add(block_peak, taps_bytes));
}

inline constexpr mem::WarmFlags k_base_warm_flags =
    mem::k_warm_topk_verify | mem::k_warm_seal_after;

constexpr mem::WarmGraphProfile warm_graph_profile(const mem::WarmGraphProfileInput& in) noexcept {
    mem::WarmFlags flags = k_base_warm_flags;
    if (in.fast_head) flags |= mem::k_warm_fast_head;
    if (in.record_taps) flags |= mem::k_warm_record_taps;
    const int sparse_mult = in.has_sparse_attn ? 2 : 1;
    const int tap_mult = in.record_taps ? 2 : 1;
    const int solo_1 = (1 + (in.fast_head ? 1 : 0)) * sparse_mult * tap_mult;
    const int base_verify_heads = 1 + (in.fast_head ? 1 : 0);
    const int wide_n = static_cast<int>(k_wide_solo_widths.size());
    const int extra_verify_solo =
        in.has_drafter
            ? (((k_max_decode_m - 1) * base_verify_heads + wide_n) * sparse_mult * tap_mult)
            : 0;
    const int extra_verify_solo_gpu_embed =
        (in.has_drafter && in.fast_head)
            ? (((k_max_decode_m - 1 + wide_n) + (in.record_taps && in.use_trees ? 1 : 0)) *
               sparse_mult * tap_mult)
            : 0;
    const std::uint8_t drafter_plans =
        (in.has_drafter && in.has_sparse_attn && in.drafter_warm_plans > 1)
            ? static_cast<std::uint8_t>(std::min(in.drafter_warm_plans, 16))
            : std::uint8_t{1};
    mem::WarmGraphProfile profile{
        .flags = flags,
        .max_decode_m = k_max_decode_m,
        .max_pruned_batch_rows = k_max_step_rows,
        .extra_solo_graphs = solo_1,
        .extra_verify_solo_graphs = extra_verify_solo,
        .extra_verify_solo_gpu_embed_graphs = extra_verify_solo_gpu_embed,
        .drafter_warm_plans = drafter_plans,
        .doubles_sparse_batches = in.has_sparse_attn,
    };
    mem::set_step_row_buckets(profile, k_step_row_buckets);
    return profile;
}

}  // namespace seppia::models::nemochonk
