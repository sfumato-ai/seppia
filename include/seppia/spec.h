#pragma once

#include "seppia/function_ref.h"
#include "seppia/gpu_facts.h"
#include "seppia/sampling.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::spec {

inline constexpr int k_max_tree_nodes = 64;

enum class TreeMode : uint8_t {
    auto_pick = 0,
    off = 1,
    fixed = 2,
};

struct TreeCut {
    int32_t target_nodes = 0;
    int32_t alt_nodes = 0;
    int32_t max_width = 4;
    float temperature = 1.25f;
    float depth_decay = 0.95f;
    float min_node_prob = 0.0f;
    float walk_min_cum_prob = 0.0f;
    float walk_step_cost = 0.0f;
    float walk_c0 = 0.0f;
};
static_assert(std::is_trivially_copyable_v<TreeCut>);

struct TreeNodeStats {
    int32_t actual_nodes = 0;
    int32_t spine_len = 0;
    float node_true_prob[k_max_tree_nodes]{};
    int8_t node_depth[k_max_tree_nodes]{};
    int32_t spine_tokens[k_max_tree_nodes]{};
};
static_assert(std::is_trivially_copyable_v<TreeNodeStats>);

struct PassStats {
    int pass_idx = 0;
    int nodes = 0;
    float tail_prob = 0.0f;
    float exp_tokens = 0.0f;
    float draft_ms = 0.0f;
    float draft_step_ms = 0.0f;
    int step_prob_count = 0;
    std::array<float, 16> step_probs{};
};

using ContinueDraftFn = FunctionRef<bool(const PassStats&)>;

struct DraftArgs {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 0;
    uint64_t rng_counter = 0;
    TreeCut tree_cut{};
    int suffix_hint_len = 0;
    std::span<const int32_t> suffix_hint_tokens{};
    ContinueDraftFn should_continue{};
    bool commit_only = false;
};

enum class Kind : uint8_t {
    none,
    dspark,
    dflash2,
    mtp,
    suffix,
    hybrid,
};

inline constexpr auto k_kind_names = std::to_array<std::pair<std::string_view, Kind>>({
    {"none", Kind::none},
    {"dspark", Kind::dspark},
    {"dflash2", Kind::dflash2},
    {"mtp", Kind::mtp},
    {"suffix", Kind::suffix},
    {"hybrid", Kind::hybrid},
});
inline constexpr std::size_t k_kind_count = k_kind_names.size();
static_assert(k_kind_count == 6);
static_assert(static_cast<std::size_t>(Kind::hybrid) + 1 == k_kind_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_kind_count; ++i) {
        if (static_cast<std::size_t>(k_kind_names[i].second) != i) return false;
    }
    return true;
}());

enum class Mode : uint8_t {
    distribution,
    greedy_only,
};

enum class Source : uint8_t {
    none = 0,
    suffix = 1,
    neural = 2,
};

struct SlotCaps {
    int max_neural_slots = 0;
    int max_suffix_slots = 0;
    std::size_t neural_slot_bytes = 0;

    constexpr int max_slots() const noexcept {
        return max_neural_slots > max_suffix_slots ? max_neural_slots : max_suffix_slots;
    }
};
static_assert(std::is_trivially_copyable_v<SlotCaps>);

struct ProposeSlot {
    int32_t slot_id = -1;
    int32_t anchor_token_id = 0;
    int32_t token_pos = 0;
    int32_t max_draft_tokens = 0;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float softcap = 0.0f;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    bool has_gumbel_coupling = false;
    bool want_tree = false;
};
static_assert(std::is_trivially_copyable_v<ProposeSlot>);

struct ObserveSlot {
    int32_t slot_id = -1;
    int32_t start_pos = 0;
    int32_t offset_rows = 0;
    int32_t accepted_tokens = 0;
    bool has_tree_path = false;
    std::array<int8_t, k_max_tree_nodes> tree_path{};
};
static_assert(std::is_trivially_copyable_v<ObserveSlot>);

inline constexpr int k_max_handle_slots = 64;

struct BatchProposeHandle {
    int32_t slot_count = 0;
    int32_t max_draft_tokens = 0;
    bool pending = false;
    bool has_slot_trees = false;
    int32_t tree_nodes = 0;
    const int32_t* draft_tokens_dev = nullptr;
    const void* slot_trees_dev = nullptr;
    int32_t draft_stride_tokens = 0;
    std::array<int8_t, k_max_handle_slots> request_to_batch_idx{};
    std::array<int8_t, k_max_handle_slots> draft_counts{};
    bool has_slot_draft_counts = false;
};
static_assert(std::is_trivially_copyable_v<BatchProposeHandle>);

struct Placement {
    weights::QuantFormat format = weights::QuantFormat::bf16;
    weights::QuantFormat codebook_format = weights::QuantFormat::bf16;
    bool host_codebooks = false;
    bool embed_on_host = false;
    int compact_tier = -1;
    int full_ring_cap = 0;
    std::size_t device_bytes = 0;
    std::size_t load_peak_bytes = 0;
    std::size_t pinned_host_bytes = 0;
    std::size_t neural_slot_bytes = 0;
    int max_neural_slots = 0;
    uint64_t source_id = 0;

    constexpr bool operator==(const Placement&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<Placement>);

struct Settings {
    float min_confidence = 0.8f;
    bool min_confidence_explicit = false;
    std::optional<std::filesystem::path> weights_path;
    std::optional<std::filesystem::path> shortlist_path;
    std::optional<std::filesystem::path> suffix_corpus_path;
    int max_tokens = 7;
    bool max_tokens_explicit = false;
    int max_verify_nodes = 0;
    TreeMode tree_mode = TreeMode::auto_pick;
    int tree_nodes = 0;
    int initial_mtp_depth = 0;
    weights::QuantFormat weight_format = weights::QuantFormat::bf16;
    bool weight_format_explicit = false;
    std::optional<bool> host_codebooks;
    bool has_dflash2_suffix = true;
    int max_active_experts = 0;
    std::optional<std::filesystem::path> expert_profile_path;
    std::size_t vram_reserve_bytes = 0;
    std::optional<Placement> placement;
    int vocab_override = 0;
};

struct Proposal {
    Mode mode = Mode::greedy_only;
    const int32_t* tokens_dev = nullptr;
    const float* logits_dev = nullptr;
    const float* confidences_dev = nullptr;
    const int32_t* count_dev = nullptr;
    int logits_stride_elems = 0;
    int max_tokens = 0;
    int host_count = -1;
    const int32_t* sparse_ids_dev = nullptr;
    const float* sparse_probs_dev = nullptr;
    int sparse_stride_elems = 0;
    int sparse_k_elems = 0;
    const void* tree_spec_dev = nullptr;
    const void* tree_spec_evict_dev = nullptr;
    const TreeNodeStats* tree_stats_dev = nullptr;
    PassStats pass_stats{};
};

struct SharedWeights {
    weights::Dense embed{};
    const float* embed_norm_dev = nullptr;
    weights::Dense unembed{};
    int valid_vocab_size = 0;
    int32_t image_placeholder_token_id = 0;
    bool embed_on_host = false;
    void* q8_workspace_dev = nullptr;
    std::size_t q8_workspace_bytes = 0;
};

struct GraphStepIo {
    const uint16_t* taps_bf16_dev = nullptr;
    const int32_t* anchor_token_dev = nullptr;
    const int32_t* accepted_count_dev = nullptr;
    const int64_t* commit_start_pos_dev = nullptr;
    const int64_t* next_pos_dev = nullptr;
    const void* tree_commit_dev = nullptr;
    const uint64_t* rng_seed_dev = nullptr;
    const uint64_t* rng_counter_dev = nullptr;
    int max_rows = 0;
    int active_slots = 1;
    bool tree_mode = false;
    bool use_preprojected_ctx = false;
    bool skip_draft = false;
};
static_assert(std::is_trivially_copyable_v<GraphStepIo>);

struct Caps {
    Kind kind = Kind::none;
    std::string_view name{};
    std::span<const int> tap_layers{};
    int last_tap_layer = -1;
    int max_tokens = 0;
    int max_verify_nodes = 0;
    int bg_ctx_proj_max_rows = 0;
    int32_t placeholder_token_id = 0;
    int vocab_size = 0;
    uint64_t fingerprint_hash = 0;
    std::size_t workspace_bytes = 0;
    bool has_taps = false;
    bool supports_tree = false;
    bool supports_cascade = false;
    bool supports_device_overlap = false;
    bool supports_graft_suffix = false;
    bool suffix_by_default = false;
    bool allow_stochastic_suffix = false;
    bool supports_calibrated_chain = false;
    int min_stochastic_suffix_len = 14;
    int suffix_max_tokens = 7;
    int max_suffix_hint_tokens = 15;

    constexpr bool supports_bg_ctx_proj(int rows) const noexcept {
        return rows > 0 && rows <= bg_ctx_proj_max_rows;
    }

    constexpr int effective_verify_nodes() const noexcept {
        return max_verify_nodes > 0 ? max_verify_nodes : (max_tokens + 1);
    }
};

struct CheckpointSpans {
    std::vector<ConstDeviceSpan> read;
    std::vector<DeviceSpan> write;
    std::span<const int32_t> context_tokens{};
};

class BatchDrafter {
  public:
    virtual ~BatchDrafter() = default;

    virtual SlotCaps slot_caps() const noexcept = 0;
    virtual void init_slots(int neural_slots, Stream stream) = 0;
    virtual void warm_slots(std::span<const int> /*slot_counts*/, int /*verify_row_cap*/,
                            Stream /*stream*/, std::size_t /*vram_floor_bytes*/ = 0) {}
    virtual void reset_slot(int32_t slot_id, Stream stream) = 0;
    virtual void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) = 0;
    virtual void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) = 0;
    virtual void observe_slots(std::span<const ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
        for (const ObserveSlot& s : slots) {
            if (s.slot_id < 0 || s.accepted_tokens <= 0) continue;
            const std::size_t off = static_cast<std::size_t>(s.offset_rows);
            const std::size_t cnt = static_cast<std::size_t>(s.accepted_tokens);
            if (off + cnt > accepted_token_ids.size()) continue;
            const uint16_t* slot_taps =
                (taps_bf16_dev != nullptr && tap_row_stride_elems > 0)
                    ? taps_bf16_dev + static_cast<std::size_t>(s.offset_rows) *
                                          static_cast<std::size_t>(tap_row_stride_elems)
                    : nullptr;
            observe_slot(s.slot_id, s.start_pos, accepted_token_ids.subspan(off, cnt), slot_taps,
                         stream);
        }
    }
    virtual BatchProposeHandle propose_slots_begin(std::span<const ProposeSlot> slots,
                                                   int verify_row_cap, Stream stream) = 0;
    virtual void propose_slots_end(const BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                                   std::span<float> out_confs, std::span<int32_t> out_counts,
                                   int slot_stride_tokens, Stream stream) = 0;
    virtual void consume_pending_device_draft(const BatchProposeHandle& /*handle*/,
                                              Stream /*stream*/) {}
    virtual void propose_slots(std::span<const ProposeSlot> slots, std::span<int32_t> out_tokens,
                               std::span<float> out_confs, std::span<int32_t> out_counts,
                               int slot_stride_tokens, Stream stream) {
        const BatchProposeHandle h = propose_slots_begin(slots, 0, stream);
        if (h.pending) {
            propose_slots_end(h, out_tokens, out_confs, out_counts, slot_stride_tokens, stream);
        } else {
            for (int32_t& c : out_counts) c = 0;
        }
    }
};

class Drafter {
  public:
    virtual ~Drafter() = default;

    virtual Caps caps() const noexcept = 0;
    virtual Proposal proposal_buffers() const noexcept = 0;

    virtual void reset(Stream stream) = 0;
    virtual void clear_caches() {}

    virtual void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) = 0;

    virtual Proposal propose(int32_t anchor_token, int token_pos, const DraftArgs& args,
                             Stream stream) = 0;

    virtual Proposal advance(std::span<const int32_t> verified_tokens,
                             const int32_t* verified_tokens_dev,
                             const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                             const DraftArgs& args, Stream stream) = 0;

    virtual void finish_round(std::span<const int32_t> accepted_tokens,
                              const int32_t* accepted_tokens_dev,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) = 0;

    virtual void emit_graph_context_proj(const uint16_t* /*taps_dev*/, int /*rows*/,
                                         Stream /*bg_stream*/) {}
    virtual void note_context_preprojected(const uint16_t* /*taps_dev*/, int /*rows*/,
                                           std::span<const int16_t> /*row_indices*/ = {}) noexcept {}
    virtual bool emit_graph_draft_step(const GraphStepIo& /*io*/, Stream /*stream*/) {
        return false;
    }

    virtual int cascade_draft_tokens(int32_t /*anchor_token*/, int /*base_pos*/,
                                     int /*rope_offset*/, const DraftArgs& /*args*/,
                                     std::span<int32_t> /*out_tokens*/,
                                     std::span<float> /*out_confs*/, Stream /*stream*/) {
        return 0;
    }

    virtual void save_checkpoint(Stream stream) = 0;
    virtual void restore_checkpoint(Stream stream) = 0;
    virtual CheckpointSpans checkpoint_spans() = 0;
    virtual bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) = 0;

    virtual BatchDrafter* batch() noexcept { return nullptr; }
    const BatchDrafter* batch() const noexcept { return const_cast<Drafter*>(this)->batch(); }
};

struct Footprint {
    std::size_t bytes = 0;
    std::size_t headroom_bytes = 0;
    std::size_t neural_slot_bytes = 0;
    int max_neural_slots = 0;
    int tap_count = 0;
};
static_assert(std::is_trivially_copyable_v<Footprint>);

struct Stats {
    int generated_tokens = 0;
    int rounds = 0;
    int plain_rounds = 0;
    int draft_tokens = 0;
    int accepted_tokens = 0;
    FinishReason finish = FinishReason::stop;
    bool drafter_synced = true;
};

constexpr std::string_view name_of(Kind kind) noexcept { return lookup_name(k_kind_names, kind); }
constexpr std::optional<Kind> parse(std::string_view s) noexcept {
    return lookup_value(k_kind_names, s);
}

}  // namespace seppia::spec
