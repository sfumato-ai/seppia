#pragma once

#include "core/check.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/topk_lm_head.h"
#include "seppia/spec.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "spec/suffix.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::weights::checkpoint {
class Bundle;
struct TensorInfo;
}  // namespace seppia::weights::checkpoint

namespace seppia::weights::gguf {
class File;
}  // namespace seppia::weights::gguf

namespace seppia::spec::dflash2 {

inline constexpr int k_max_block_size = 16;
inline constexpr int k_max_batch_draft_slots = 64;
inline constexpr int k_min_full_ring_tokens = 4096;
inline constexpr int k_max_batch_draft_rows = 128;
inline constexpr int k_max_batch_layers = 16;
inline constexpr float k_draft_temp_scale = 0.80f;
inline constexpr float k_slot_tau_slope = 0.02f;
inline constexpr float k_default_step_cost_ratio = 0.095f;
inline constexpr float k_default_c0_ratio = 0.80f;

constexpr float solo_linear_step_cost_ratio(bool supports_tree_mode,
                                            float configured_ratio) noexcept {
    return supports_tree_mode ? 0.0f : configured_ratio;
}

constexpr int pick_commit_proj_bucket(int rows, int max_rows) noexcept {
    constexpr std::array<int, 11> k_buckets = {4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128};
    for (int b : k_buckets) {
        if (rows <= b && b <= max_rows) return b;
    }
    return max_rows;
}
inline constexpr int k_max_top_k = seppia::kernels::head::k_topk_max_k;
inline constexpr int k_max_selector_rank = 1024;
inline constexpr int k_max_conv_taps = 4;
inline constexpr int k_ctx_chunk_rows = 256;
inline constexpr int k_topk_chunks = seppia::kernels::head::k_topk_chunks;
inline constexpr int k_q6k_topk_max_blocks = seppia::kernels::head::k_q6k_topk_max_blocks;
inline constexpr std::size_t k_q4_tile_bytes = 288;
inline constexpr int k_q4_topk_max_blocks = 256;
inline constexpr int k_q4_max_top_k = 32;
inline constexpr int k_shortlist_tier0 = 98304;
inline constexpr int k_shortlist_hot_slots = 512;
inline constexpr int k_max_shortlist_tiers = 4;
inline constexpr int k_exl3_shortlist_hot_strips = 64;
inline constexpr int k_exl3_shortlist_tail_strips = 4;
inline constexpr int k_exl3_shortlist_tier0_strips = 324;
inline constexpr int k_exl3_shortlist_tier1_strips = 640;
inline constexpr int k_exl3_shortlist_tier2_strips = 1152;
static_assert((k_exl3_shortlist_hot_strips & (k_exl3_shortlist_hot_strips - 1)) == 0,
              "k_exl3_shortlist_hot_strips must be a power of two");
static_assert(k_exl3_shortlist_hot_strips <= k_shortlist_hot_slots,
              "k_exl3_shortlist_hot_strips must fit inside hot_ring_");

using seppia::kernels::head::q6k_topk_blocks;

constexpr std::size_t q4_lm_head_bytes(int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0;
    return ((static_cast<std::size_t>(rows) + 15) / 16) * static_cast<std::size_t>(cols / 32) *
           k_q4_tile_bytes;
}

constexpr int q4_topk_blocks(int prefix_vocab) noexcept {
    if (prefix_vocab <= 0) return 0;
    const int tiles = (prefix_vocab - 1) / 16 + 1;
    return tiles < k_q4_topk_max_blocks ? tiles : k_q4_topk_max_blocks;
}

constexpr int q4_hot_tail_blocks(int hot_count) noexcept {
    if (hot_count <= 0) return 0;
    const int blocks = (hot_count - 1) / 4 + 1;
    return blocks < 128 ? blocks : 128;
}

enum class ShortlistMode : uint8_t { full, rows, compact_q4, strips };

struct CompactQ4 {
    int tier = -1;
    int rows = 0;
    std::size_t bytes = 0;
};

inline constexpr std::size_t k_shortlist_graph_headroom_bytes = std::size_t{8} << 20;

constexpr bool is_boundary_shortlist_tier(int tier, int tier_count) noexcept {
    return tier_count <= 2 || tier == 0 || tier == tier_count - 1;
}

constexpr bool should_warm_middle_shortlist_tiers(int tier_count,
                                                  std::size_t avail_vram_above_floor_bytes,
                                                  int extra_graphs,
                                                  int remaining_graph_slots = 1) noexcept {
    if (tier_count <= 2 || extra_graphs <= 0) return false;
    if (remaining_graph_slots < extra_graphs) return false;
    const std::size_t needed_bytes =
        static_cast<std::size_t>(extra_graphs) * k_shortlist_graph_headroom_bytes;
    return avail_vram_above_floor_bytes >= needed_bytes;
}

constexpr bool should_build_compact_q4(std::size_t avail_vram_bytes,
                                       std::size_t vram_reserve_bytes,
                                       std::size_t compact_q4_bytes) noexcept {
    return compact_q4_bytes > 0 && avail_vram_bytes >= vram_reserve_bytes &&
           compact_q4_bytes <= avail_vram_bytes - vram_reserve_bytes;
}

struct ShortlistTierPlan {
    std::array<int, k_max_shortlist_tiers> vocabs{};
    int count = 0;
    std::size_t map_elems = 0;
    int total_strips = 0;
    std::array<CompactQ4, 2> compact{};

    constexpr std::size_t map_bytes() const noexcept { return map_elems * sizeof(int32_t); }
    constexpr int map_length(std::size_t tier) const noexcept {
        return total_strips ? vocabs[tier] / 128 : vocabs[tier];
    }
    constexpr int tail_count() const noexcept {
        return total_strips ? k_exl3_shortlist_tail_strips : 0;
    }
    void fill_map(std::span<int32_t> map) const;
    constexpr int hot_slots() const noexcept {
        return total_strips ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    }
    constexpr std::size_t hot_pin_bytes() const noexcept {
        return count > 1 ? static_cast<std::size_t>(count - 1) * (total_strips ? 2u : 1u) *
                               static_cast<std::size_t>(hot_slots()) * sizeof(int32_t)
                         : 0;
    }
    constexpr CompactQ4 preferred(std::size_t free_bytes = SIZE_MAX,
                                  std::size_t reserve_bytes = 0) const noexcept {
        for (auto it = compact.rbegin(); it != compact.rend(); ++it) {
            if (should_build_compact_q4(free_bytes, reserve_bytes, it->bytes)) return *it;
        }
        return {};
    }
};

static_assert(std::is_trivially_copyable_v<ShortlistTierPlan>);

constexpr ShortlistTierPlan plan_shortlist_tiers(int valid_vocab, int selector_top_k,
                                                int cols = 0, int vocab_override = 0,
                                                ShortlistMode mode = ShortlistMode::compact_q4) noexcept {
    ShortlistTierPlan plan{};
    if (valid_vocab <= 0 || selector_top_k <= 0 || selector_top_k > valid_vocab) return plan;
    constexpr int k_min_margin = 4096;
    constexpr int k_min_step = 8192;
    constexpr int k_align = 4096;
    if (vocab_override > 0 || mode == ShortlistMode::full ||
        (mode != ShortlistMode::strips &&
         (valid_vocab <= k_shortlist_tier0 + k_min_margin ||
          selector_top_k >= k_shortlist_tier0 - k_shortlist_hot_slots))) {
        plan.vocabs[0] = vocab_override > 0
                             ? std::clamp(vocab_override, selector_top_k, valid_vocab)
                             : valid_vocab;
        plan.count = 1;
        return plan;
    }
    if (mode == ShortlistMode::strips) {
        static_assert(k_exl3_shortlist_tier0_strips >
                      k_exl3_shortlist_hot_strips + k_exl3_shortlist_tail_strips);
        plan.total_strips = (valid_vocab - 1) / 128 + 1;
        for (int strips : {k_exl3_shortlist_tier0_strips, k_exl3_shortlist_tier1_strips,
                           k_exl3_shortlist_tier2_strips}) {
            if (strips >= plan.total_strips - 32) break;
            plan.vocabs[static_cast<std::size_t>(plan.count++)] = strips * 128;
            plan.map_elems += static_cast<std::size_t>(strips);
        }
        plan.vocabs[static_cast<std::size_t>(plan.count++)] = valid_vocab;
        return plan;
    }
    auto push_tier = [&](int v) {
        if (plan.count >= k_max_shortlist_tiers - 1) return;
        if (v <= k_shortlist_hot_slots + selector_top_k) return;
        if (v > valid_vocab - k_min_margin) return;
        if (plan.count > 0 &&
            v < plan.vocabs[static_cast<std::size_t>(plan.count - 1)] + k_min_step) {
            return;
        }
        const auto tier = static_cast<std::size_t>(plan.count);
        plan.vocabs[tier] = v;
        plan.map_elems += static_cast<std::size_t>(v);
        if (mode == ShortlistMode::compact_q4 && tier < plan.compact.size() &&
            selector_top_k <= k_q4_max_top_k) {
            const int rows = v - k_shortlist_hot_slots;
            const std::size_t bytes = q4_lm_head_bytes(rows, cols);
            if (bytes > 0) plan.compact[tier] = {plan.count, rows, bytes};
        }
        ++plan.count;
    };
    const int t0 = k_shortlist_tier0;
    const int t1 = t0 * 2;
    push_tier(t0);
    push_tier(t1);
    const int prev = plan.vocabs[static_cast<std::size_t>(plan.count - 1)];
    const int mid = (prev + (valid_vocab - prev) / 2) & ~(k_align - 1);
    push_tier(mid);
    plan.vocabs[static_cast<std::size_t>(plan.count++)] = valid_vocab;
    return plan;
}

constexpr int bucket_batch_slots(int active_slots, int max_slots) noexcept {
    if (active_slots <= 0 || max_slots <= 0) return 0;
    int b = 1;
    if (active_slots <= 1) b = 1;
    else if (active_slots <= 2) b = 2;
    else if (active_slots <= 4) b = 4;
    else if (active_slots <= 8) b = 8;
    else if (active_slots <= 16) b = 16;
    else if (active_slots <= 32) b = 32;
    else b = k_max_batch_draft_slots;
    if (b > max_slots) b = max_slots;
    return b < active_slots ? active_slots : b;
}

constexpr int effective_draft_row_cap(int exec_slots, int verify_row_cap) noexcept {
    const int raw = (verify_row_cap > 0) ? verify_row_cap : k_max_batch_draft_rows;
    const int clamped = raw < k_max_batch_draft_rows ? raw : k_max_batch_draft_rows;
    return (exec_slots >= 5 && clamped > 32) ? 32 : clamped;
}

constexpr bool ring_prefix_overwritten(int slot_length, int prefix_tokens,
                                       int min_ring_slots) noexcept {
    if (prefix_tokens <= 0 || min_ring_slots <= 0) return true;
    const int safe_end = min_ring_slots > prefix_tokens ? min_ring_slots : prefix_tokens;
    return slot_length > safe_end;
}

struct BgCtxLayerSpec {
    weights::Dense kv_proj{};
    weights::Dense k_proj{};
    weights::Dense v_proj{};
    bool split_qkv = false;
    bool kv_has_bias = false;
    bool k_has_bias = false;
    bool v_has_bias = false;
};

constexpr bool can_bg_ctx_proj_weight(const weights::Dense& w, bool has_bias, int rows,
                                      bool require_pointers = true) noexcept {
    if (rows <= 0 || has_bias || w.rows <= 0 || w.cols <= 0) return false;
    if (require_pointers && w.data == nullptr) return false;
    if (w.format == weights::QuantFormat::int4) {
        return rows <= k_max_batch_draft_rows && (w.group_elems == 128 || w.group_elems == 32) &&
               w.zeros == nullptr && w.row_map == nullptr && (w.cols % 128) == 0;
    }
    if (w.format == weights::QuantFormat::fp8) {
        return w.layout == weights::DenseLayout::row_major &&
               (!require_pointers || w.scales != nullptr) && (w.cols % 16) == 0;
    }
    return false;
}

constexpr int compute_bg_ctx_proj_max_rows(const weights::Dense& fc, bool fc_has_bias,
                                           std::span<const BgCtxLayerSpec> layers, int max_rows,
                                           bool require_pointers = true) noexcept {
    if (layers.empty() || max_rows <= 0) return 0;
    int contiguous = 0;
    for (int r = 1; r <= max_rows; ++r) {
        if (!can_bg_ctx_proj_weight(fc, fc_has_bias, r, require_pointers)) break;
        bool all_ok = true;
        for (const BgCtxLayerSpec& ly : layers) {
            const bool ok = ly.split_qkv
                                ? (can_bg_ctx_proj_weight(ly.k_proj, ly.k_has_bias, r,
                                                          require_pointers) &&
                                   can_bg_ctx_proj_weight(ly.v_proj, ly.v_has_bias, r,
                                                          require_pointers))
                                : can_bg_ctx_proj_weight(ly.kv_proj, ly.kv_has_bias, r,
                                                         require_pointers);
            if (!ok) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) break;
        contiguous = r;
    }
    return contiguous;
}

constexpr int batch_block_size(int active_slots, int verify_row_cap, int max_block,
                               bool has_offloaded_experts = false) noexcept {
    if (active_slots <= 1) return max_block;
    const int eff_cap_rows = (verify_row_cap > 0) ? verify_row_cap : 48;
    int want = eff_cap_rows / active_slots;
    const int slot_cap = active_slots >= 9 ? (has_offloaded_experts ? 3 : 4)
                       : active_slots >= 5 ? (has_offloaded_experts ? 4 : 6)
                       : active_slots == 4 ? (has_offloaded_experts ? 5 : 7)
                       : active_slots == 3 ? (has_offloaded_experts ? 6 : 8)
                                           : (has_offloaded_experts ? 7 : 8);
    if (want > slot_cap) want = slot_cap;
    const int row_cap = k_max_batch_draft_rows / active_slots;
    if (want > row_cap) want = row_cap;
    if (want < 2) want = 2;
    return want < max_block ? want : max_block;
}

enum class SoftcapMode : uint8_t {
    before_correction = 0,
    after_correction = 1,
};

enum class TapMode : uint8_t {
    hidden = 0,
    block_readout = 1,
};

struct RingOffsets {
    std::size_t k = 0;
    std::size_t v = 0;
};

struct Config {
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_attention_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int valid_vocab_size = 0;
    int num_target_layers = 0;
    int sliding_window = 0;
    bool use_sliding_window = false;
    bool is_causal = false;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;

    int block_size = 8;
    int32_t mask_token_id = 0;
    int conv_kernel_size = 0;
    int conv_group_size = 0;
    int selector_rank = 0;
    int selector_top_k = 16;
    float final_logit_softcapping = 0.0f;
    float output_multiplier = 1.0f;
    SoftcapMode softcap_mode = SoftcapMode::before_correction;
    TapMode tap_mode = TapMode::hidden;
    bool shift_label = false;
    std::vector<int> target_layer_ids;
    std::vector<uint8_t> layer_is_sliding;
    std::vector<uint8_t> layer_uses_rope;
    std::string target_architecture;

    int effective_vocab(int target_vocab) const noexcept {
        const int rows = target_vocab > 0 ? std::min(vocab_size, target_vocab) : vocab_size;
        return valid_vocab_size > 0 ? std::min(rows, valid_vocab_size) : rows;
    }
    int num_taps() const noexcept { return static_cast<int>(target_layer_ids.size()); }
    int num_draft_tokens() const noexcept { return block_size > 1 ? block_size - 1 : 0; }
    bool supports_tree_mode() const noexcept {
        return block_size >= 4 && selector_rank > 0 && selector_top_k <= k_max_top_k;
    }
    int q_dim() const noexcept { return num_attention_heads * head_dim; }
    int kv_dim() const noexcept { return num_kv_heads * head_dim; }
    int conv_num_groups() const noexcept {
        return conv_group_size > 0 ? hidden_size / conv_group_size : 0;
    }
    int conv_proj_out() const noexcept { return 2 * conv_kernel_size * conv_num_groups(); }
    bool is_sliding_layer(int layer) const noexcept {
        if (layer >= 0 && static_cast<std::size_t>(layer) < layer_is_sliding.size()) {
            return layer_is_sliding[static_cast<std::size_t>(layer)] != 0u;
        }
        return use_sliding_window && sliding_window > 0;
    }
    int sliding_window_for(int layer) const noexcept {
        return is_sliding_layer(layer) ? sliding_window : 0;
    }
    bool uses_rope(int layer) const noexcept {
        if (layer >= 0 && static_cast<std::size_t>(layer) < layer_uses_rope.size()) {
            return layer_uses_rope[static_cast<std::size_t>(layer)] != 0u;
        }
        return true;
    }
    bool has_full_attention_layer() const noexcept {
        for (int l = 0; l < num_layers; ++l) {
            if (!is_sliding_layer(l)) return true;
        }
        return false;
    }
    std::size_t full_attention_ring_bytes_per_token() const;
    int effective_ring_slots_for(int layer, int max_ctx_tokens,
                                 int full_ring_cap = 0) const noexcept;
    int effective_ring_slots(int max_ctx_tokens, int full_ring_cap = 0) const noexcept;
    std::size_t total_kv_ring_bytes(int max_ctx_tokens, int full_ring_cap = 0,
                                    std::span<int> slots = {},
                                    std::span<RingOffsets> offsets = {}) const;
    void validate() const;
};

inline void validate_shared_weights(const Config& cfg, const spec::SharedWeights& shared) {
    SEPPIA_CHECK(shared.embed.data != nullptr && shared.unembed.data != nullptr,
                 "dflash2: missing shared target weights");
    SEPPIA_CHECK(shared.embed.cols == cfg.hidden_size && shared.unembed.cols == cfg.hidden_size,
                 "dflash2: shared target hidden_size mismatch");
    SEPPIA_CHECK(cfg.mask_token_id < shared.embed.rows,
                 "dflash2: mask_token_id exceeds target embedding rows");
    SEPPIA_CHECK(shared.unembed.rows <= cfg.vocab_size,
                 "dflash2: target unembed rows exceed drafter vocab_size");
    SEPPIA_CHECK(!shared.embed_on_host || shared.embed.format == weights::QuantFormat::bf16,
                 "dflash2: host embedding requires bf16 format");
}

struct CodebookLayout {
    std::size_t pred_data_off_bytes = 0;
    std::size_t pred_scale_off_bytes = 0;
    std::size_t succ_data_off_bytes = 0;
    std::size_t succ_scale_off_bytes = 0;
    std::size_t scale_bytes = 0;
    std::size_t total_bytes = 0;
};

CodebookLayout plan_codebook_layout(int rows, int cols, weights::QuantFormat fmt);

struct WeightFormatSpec {
    weights::QuantFormat fc = weights::QuantFormat::bf16;
    weights::QuantFormat qkv = weights::QuantFormat::bf16;
    weights::QuantFormat heavy = weights::QuantFormat::bf16;
    weights::QuantFormat conv_proj = weights::QuantFormat::bf16;
    weights::QuantFormat selector_proj = weights::QuantFormat::bf16;
    int heavy_group_elems = 128;
};

static_assert(std::is_trivially_copyable_v<WeightFormatSpec>);

constexpr int default_full_ring_cap(std::size_t free_above_floor_bytes,
                                    std::size_t full_ring_bytes_per_token = 0,
                                    int max_ctx_tokens = 0) noexcept {
    const std::size_t ring_budget = free_above_floor_bytes / 4u;
    const std::size_t bpt =
        full_ring_bytes_per_token > 0 ? full_ring_bytes_per_token : std::size_t{8192};
    const std::size_t fit_tokens = ring_budget / bpt;
    const std::size_t target =
        max_ctx_tokens > 0 ? static_cast<std::size_t>(max_ctx_tokens) : std::size_t{524288};
    if (fit_tokens >= target) return 0;
    const std::size_t clamped = std::max<std::size_t>(k_min_full_ring_tokens, fit_tokens);
    return static_cast<int>(clamped & ~std::size_t{1023});
}

struct RuntimeFootprint {
    std::size_t bytes = 0;
    std::size_t headroom_bytes = 0;
    std::size_t neural_slot_bytes = 0;
    int max_neural_slots = 0;
};

static_assert(std::is_trivially_copyable_v<RuntimeFootprint>);

std::size_t estimate_dflash2_vram_bytes(const Config& cfg, weights::QuantFormat weight_fmt,
                                        int max_ctx_tokens, bool host_codebooks,
                                        int full_ring_cap = 0,
                                        const WeightFormatSpec* format_spec = nullptr);

RuntimeFootprint estimate_dflash2_runtime_footprint(
    const Config& cfg, weights::QuantFormat weight_fmt,
    ShortlistMode mode = ShortlistMode::compact_q4, int vocab_override = 0, int target_vocab = 0,
    int max_ctx_tokens = 0, int full_ring_cap = k_min_full_ring_tokens);

struct PlacementInput {
    std::filesystem::path drafter_path;
    gpu::Facts facts{};
    weights::Dense unembed{};
    weights::QuantFormat format = weights::QuantFormat::bf16;
    int target_vocab = 0;
    int max_ctx_tokens = 0;
    int full_ring_cap = k_min_full_ring_tokens;
    bool embed_on_host = false;
    std::optional<bool> host_codebooks;
    int max_tokens = 0;
    int vocab_override = 0;

    int effective_max_tokens(const Config& cfg) const noexcept {
        return max_tokens > 0 ? std::min(max_tokens, cfg.num_draft_tokens()) : cfg.num_draft_tokens();
    }
};

enum class PlacementMatchKind : std::uint8_t {
    none,
    exact,
    uva_subset,
    embed_stage_readmit,
};

struct PlacementMatch {
    PlacementMatchKind kind = PlacementMatchKind::none;
    std::size_t index = 0;
};

using MeasurePlacementsFn = std::vector<spec::Placement> (*)(const PlacementInput&);
std::vector<spec::Placement> measure_placements(const PlacementInput& in);
spec::Placement resize_placement(const Config& cfg, spec::Placement choice, int max_ctx_tokens);
std::optional<std::size_t> readmit_placement(std::span<const spec::Placement> layout,
                                             const spec::Placement& grant,
                                             bool allow_host_codebooks) noexcept;
PlacementMatch pick_placement(std::span<const spec::Placement> layout,
                              std::span<const spec::Placement> alt_layout,
                              const spec::Placement& grant, bool runtime_embed_on_host) noexcept;

using ArchMatcherFn = bool (*)(std::string_view lower_arch) noexcept;

Config parse_config_json(std::string_view json_text);
Config parse_config_gguf(const weights::gguf::File& file);
Config load_config(const std::filesystem::path& checkpoint_path);
bool is_compatible(const Config& cfg, const ModelConfig& model_cfg,
                   ArchMatcherFn arch_matcher = nullptr) noexcept;
const weights::checkpoint::TensorInfo* find_tensor(const weights::checkpoint::Bundle& bundle, std::string_view name);
const weights::checkpoint::TensorInfo& require_tensor(const weights::checkpoint::Bundle& bundle,
                                             std::string_view name);
void check_tensor_shape(const weights::checkpoint::TensorInfo& info, std::initializer_list<int64_t> want);
void read_tensor_bf16_into(const weights::checkpoint::Bundle& bundle, const weights::checkpoint::TensorInfo& t,
                           uint16_t* dst, std::size_t expect_elems);
bool is_dflash2_checkpoint(const std::filesystem::path& path);
std::optional<std::filesystem::path> discover_checkpoint(
    const std::filesystem::path& model_path, const ModelConfig* model_cfg = nullptr,
    ArchMatcherFn arch_matcher = nullptr);
bool wants_hybrid_dflash2(spec::Kind kind, const spec::Settings& settings,
                          const std::filesystem::path& model_path);

inline constexpr int k_max_suffix_hint_tokens = k_max_block_size - 1;

struct SuffixHint {
    int32_t match_len = 0;
    int32_t count = 0;
    int32_t tokens[k_max_suffix_hint_tokens]{};
};

static_assert(std::is_trivially_copyable_v<SuffixHint>);

std::optional<spec::Footprint> probe_draft_footprint(
    const std::filesystem::path& drafter_path, weights::QuantFormat weight_fmt,
    bool use_strips_shortlist, int vocab_override, int target_vocab, int ctx_tokens);

}  // namespace seppia::spec::dflash2
