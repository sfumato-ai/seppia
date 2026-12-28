#pragma once

#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/batch.h"
#include "models/common/head_policy.h"
#include "models/common/model.h"
#include "models/common/spec/pending_commits.h"
#include "models/common/spec/policy.h"
#include "models/common/spec/round.h"
#include "nn/ctx.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>

namespace seppia::cuda {
class DeviceBuffer;
}

namespace seppia::models {
class Sampler;
}

namespace seppia::models::spec {

inline constexpr float k_cascade_pass2_discount = 0.78f;
inline constexpr double k_min_gate_timing_ms = 0.05;
inline constexpr int k_min_wide_draft_tokens = 15;
inline constexpr int k_max_spec_step_rows = 128;

enum class VerifyCaps : uint32_t {
    none = 0,
    tree_greedy = 1u << 0,
    tree_topk = 1u << 1,
    tree_dense = 1u << 2,
    solo_mega_graph = 1u << 3,
    wide_linear_verify = 1u << 4,
    device_draft_handoff = 1u << 5,
    device_overlap = 1u << 6,
    cascade_two_pass = 1u << 7,
    sealed_kv_wide = 1u << 8,
    wide_sampled = 1u << 9,
};

constexpr VerifyCaps operator|(VerifyCaps a, VerifyCaps b) noexcept {
    return static_cast<VerifyCaps>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

constexpr VerifyCaps operator&(VerifyCaps a, VerifyCaps b) noexcept {
    return static_cast<VerifyCaps>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

constexpr bool has_cap(VerifyCaps caps, VerifyCaps bit) noexcept {
    return (static_cast<uint32_t>(caps) & static_cast<uint32_t>(bit)) != 0u;
}

struct TreeMetaEma {
    draft::TreeDraftMeta last{};
    float ema_exp_5 = 0.0f;
    float ema_exp_8 = 0.0f;
    float ema_depth7 = 0.0f;
    bool has_meta = false;

    static constexpr float k_alpha = 0.35f;

    static constexpr float meta_evict_exp(const draft::TreeDraftMeta& meta) noexcept {
        return meta.probe_count > 0 ? meta.probe_exp_tokens[0] : 0.0f;
    }

    static constexpr float meta_full_exp(const draft::TreeDraftMeta& meta) noexcept {
        return (meta.probe_count > 0 && meta.probe_count <= draft::k_max_tree_probes)
                   ? meta.probe_exp_tokens[meta.probe_count - 1]
                   : 0.0f;
    }

    void reset() noexcept { *this = {}; }

    void harvest(const draft::TreeDraftMeta& meta) noexcept {
        const float exp_evict = meta_evict_exp(meta);
        const float exp_full = meta_full_exp(meta);
        if (exp_evict <= 0.0f || exp_full <= 0.0f) return;
        last = meta;
        if (!has_meta) {
            ema_exp_5 = exp_evict;
            ema_exp_8 = exp_full;
            ema_depth7 = meta.deep_prob;
            has_meta = true;
        } else {
            ema_exp_5 += k_alpha * (exp_evict - ema_exp_5);
            ema_exp_8 += k_alpha * (exp_full - ema_exp_8);
            ema_depth7 += k_alpha * (meta.deep_prob - ema_depth7);
        }
    }
};
static_assert(std::is_trivially_copyable_v<TreeMetaEma>);
static_assert(!std::is_polymorphic_v<TreeMetaEma>);

struct StateCommit {
    int round_pos = 0;
    int verified_rows = 1;
    int raw_accepted_rows = 1;
    int keep_rows = 1;
    int keep_emitted = 1;
    bool is_tree = false;
    bool is_mega = false;
    bool is_wide = false;
    bool is_cascade = false;
    bool is_terminal = false;
    bool record_taps = false;
    bool truncated = false;
    bool used_device_overlap = false;
    kernels::TreeCommit tree_commit{};
    std::span<const int32_t> batch_tokens{};
    std::span<const int32_t> committed_tokens{};
};
static_assert(!std::is_polymorphic_v<StateCommit>);

struct VerifyStepRequest {
    int pos = 0;
    int m = 1;
    int exec_rows = 1;
    int generated_tokens = 0;
    std::span<const int32_t> tokens{};
    const int32_t* dev_draft_tokens = nullptr;
    const void* tree_spec_dev = nullptr;
    const draft::Proposal* proposal = nullptr;
    bool is_tree = false;
    bool is_mega = false;
    bool is_wide = false;
    bool is_cascade = false;
    bool is_forced = false;
    bool is_device_handoff = false;
    bool is_device_overlap = false;
    bool record_taps = false;
    bool allow_bg_ctx_proj = false;
    bool snap_mega_rollback = false;
    bool constrain_round = false;
    bool has_modifiers = false;
    HeadPath head_path = HeadPath::dense_logits;
    kernels::head::SamplingParams sampling{};
    kernels::head::SamplerRng rng{};
    TokenConstraint* constraint = nullptr;
    std::span<const int32_t> forced_tokens{};
};
static_assert(!std::is_polymorphic_v<VerifyStepRequest>);

struct VerifyStepOutcome {
    int accepted = 0;
    int verified_rows = 0;
    int32_t next_token = 0;
    std::array<int32_t, k_max_spec_step_rows + 1> emitted{};
    bool emitted_filled = false;
    kernels::TreeCommit commit{};
    const uint16_t* taps_dev = nullptr;
    uint64_t rng_counter_after = 0;
    bool was_graph_capture = false;
    bool used_device_overlap = false;
    bool is_tree_actual = false;
    bool tree_meta_ready = false;
    draft::TreeDraftMeta tree_meta{};
    draft::Proposal overlapped_prop{};
};
static_assert(!std::is_polymorphic_v<VerifyStepOutcome>);

struct Target {
    void* self = nullptr;
    Stream stream = nullptr;
    int vocab_size = 0;
    int max_ctx_tokens = 0;
    int max_decode_m = 8;
    int max_wide_rows = 0;
    int max_tree_nodes = 0;
    int evict_tree_nodes = 0;
    bool has_taps = false;
    bool seal_wide_ready = true;
    bool has_offloaded_experts = false;
    bool sample_single_commits_modifiers = false;
    float tree_temp_greedy = 1.25f;
    float tree_temp_sampled = 1.60f;
    float tree_depth_decay = 0.95f;
    int tree_max_width = 4;
    models::Sampler* sampler = nullptr;
    int64_t logits_stride_elems = 0;

    VerifyCaps (*verify_caps)(void* self, const Sampling& s, bool has_modifiers,
                              const draft::Drafter& d) noexcept = nullptr;
    int32_t (*sample_single)(const Target& tgt, const float* logits_dev,
                             const kernels::head::SamplingParams& sp,
                             kernels::head::SamplerRng& rng, TokenConstraint* constraint,
                             bool has_modifiers) = nullptr;
    void (*begin_modifiers)(const Target& tgt, const Sampling& sampling,
                            std::span<const int32_t> prompt_ids) = nullptr;
    bool (*has_active_modifiers)(const Target& tgt) noexcept = nullptr;
    void (*commit_modifiers)(const Target& tgt, std::span<const int32_t> tokens) = nullptr;
    const float* (*decode_single_logits)(void* self, int32_t anchor, int pos) = nullptr;
    PrefillResult (*prefill_forced)(void* self, std::span<const int32_t> feed_tokens, int start_pos,
                                    bool record_taps, bool wants_logits, CancelToken cancel,
                                    draft::Drafter* drafter) = nullptr;
    VerifyStepOutcome (*verify_step)(void* self, const VerifyStepRequest& req,
                                     draft::Drafter& d) = nullptr;
    void (*commit_or_rollback)(void* self, const StateCommit& commit) = nullptr;
    int (*download_draft)(void* self, const draft::Proposal& prop, int max_tokens,
                          std::span<int32_t> out_tokens) = nullptr;
    const uint16_t* (*taps_dev)(void* self) noexcept = nullptr;

    int (*live_max_ctx_tokens)(void* self) noexcept = nullptr;
    void (*on_spec_enter)(void* self, int start_pos, draft::Drafter& d) = nullptr;
    void (*on_spec_exit)(void* self) noexcept = nullptr;
    int (*prepare_wide_verify)(void* self, int want_tokens) = nullptr;
    bool (*allow_branching_tree)(void* self, int pos) noexcept = nullptr;
    void (*queue_tree_meta)(void* self, const draft::Proposal& prop) = nullptr;
    bool (*sync_and_read_tree_meta)(void* self, draft::TreeDraftMeta& out) = nullptr;
    void (*sync_draft_prompt)(void* self) noexcept = nullptr;
    draft::DraftCostModel* (*solo_draft_cost)(void* self) noexcept = nullptr;
    float (*observe_spill_miss_rate)(void* self, int accepted_tokens) = nullptr;
    void (*update_slot0_pos)(void* self, int pos) noexcept = nullptr;
    void (*on_proposal_ready)(void* self, const draft::Proposal& prop) = nullptr;
    void (*before_propose)(void* self, int pos) = nullptr;
};
static_assert(!std::is_polymorphic_v<Target>);

struct Verify {
    static SpecStats run(const Target& target, const float* first_logits_dev, int start_pos,
                         int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens,
                         CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                         const SpecRoundHook* hook = nullptr);
};
static_assert(!std::is_polymorphic_v<Verify>);

void bind_sampler_slot0(Target& target, models::Sampler& sampler, int64_t logits_stride_elems = 0);

inline bool match_forced_draft(std::span<const int32_t> tokens, int k_draft,
                               std::span<const int32_t> forced_tokens, int generated_tokens,
                               VerifyStepOutcome& out) noexcept {
    int acc = 0;
    const int base = std::max(0, generated_tokens);
    const int lim = std::min(std::max(0, k_draft), std::max(0, static_cast<int>(tokens.size()) - 1));
    while (acc < lim && static_cast<std::size_t>(base + acc) < forced_tokens.size() &&
           tokens[static_cast<std::size_t>(acc + 1)] ==
               forced_tokens[static_cast<std::size_t>(base + acc)]) {
        out.emitted[static_cast<std::size_t>(acc)] = tokens[static_cast<std::size_t>(acc + 1)];
        ++acc;
    }
    out.accepted = acc;
    if (static_cast<std::size_t>(base + acc) < forced_tokens.size()) {
        out.next_token = forced_tokens[static_cast<std::size_t>(base + acc)];
        out.emitted[static_cast<std::size_t>(acc)] = out.next_token;
        out.emitted_filled = true;
        return true;
    }
    return false;
}

struct GqaCommitTarget {
    kv::Format format = kv::Format::int8;
    int num_full_layers = 0;
    kernels::attn::GqaShape shape{};
    void* const* kv_k = nullptr;
    void* const* kv_v = nullptr;
    void* const* kv_aux = nullptr;
    void* const* kv_k_sink = nullptr;
    void* const* kv_v_sink = nullptr;
    void* const* kv_k_win = nullptr;
    void* const* kv_v_win = nullptr;
    void* const* seal_kv_stash = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int64_t sink_slot_stride_bytes = 0;
    int64_t win_slot_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<GqaCommitTarget>);
static_assert(!std::is_polymorphic_v<GqaCommitTarget>);

void commit_gqa_solo(const GqaCommitTarget& tgt, int64_t pos0, const int64_t* pos_dev,
                     int keep_rows, bool compact_tree, bool seal_step,
                     const kernels::TreeCommit* tc_dev, const int32_t* bt_dev, int max_pages,
                     Stream stream);

void commit_gqa_batch(const GqaCommitTarget& tgt, const kernels::SlotInput* slots_dev,
                      const int32_t* accepted_dev, const kernels::SlotTreeCommit* commits_dev,
                      int bucket_slots, bool use_batch_tree, const int32_t* bt_dev, int max_pages,
                      Stream stream);

struct WideVerifyPlan {
    int chunk_cap = 128;
    std::size_t vram_floor_bytes = 0;
    std::size_t headroom_bytes = 0;
    std::size_t align_bytes = 256;
    const char* oom_note_detail = "insufficient free VRAM for wide suffix verify buffers";
};
static_assert(std::is_trivially_copyable_v<WideVerifyPlan>);
static_assert(!std::is_polymorphic_v<WideVerifyPlan>);

int init_wide_verify(const WideVerifyPlan& plan, Stream stream, cuda::DeviceBuffer& out_buf,
                     const std::function<void(nn::Ctx&, int)>& measure_fn,
                     const std::function<void(int, nn::Ctx&)>& bind_fn);

struct BatchStepPlan {
    int exec_rows = 1;
    int capture_slots = 1;
    bool use_batch_tree = false;
    bool use_device_trees = false;
    bool use_device_drafts = false;
    BatchRequest effective_req{};
};
static_assert(!std::is_polymorphic_v<BatchStepPlan>);

BatchStepPlan plan_batch_step(const BatchRequest& req, int max_slots, int max_logits_rows,
                              bool supports_batch_trees, bool supports_device_drafts,
                              std::span<const uint8_t> row_buckets = {}) noexcept;

struct BatchStepStage {
    models::Sampler* sampler = nullptr;
    Stream stream = nullptr;
    int32_t* host_tokens_pinned = nullptr;
    int32_t* dev_tokens = nullptr;
    kernels::TreeSpec* host_trees_pinned = nullptr;
    kernels::TreeSpec* dev_trees = nullptr;
    const int32_t* const* dev_src_tokens_ptr = nullptr;
    const int32_t* dev_src_stride = nullptr;
    const kernels::TreeSpec* const* dev_src_trees_ptr = nullptr;
    const int8_t* dev_src_slot_idx = nullptr;
    int max_tree_nodes = kernels::k_max_tree_nodes;
};
static_assert(std::is_trivially_copyable_v<BatchStepStage>);
static_assert(!std::is_polymorphic_v<BatchStepStage>);

bool fill_batch_step_host_inputs(const BatchStepPlan& plan, int32_t* host_tokens,
                                 kernels::TreeSpec* host_trees, int max_tree_nodes) noexcept;

void stage_batch_step_inputs(const BatchStepPlan& plan, const BatchStepStage& stage);

void emit_batch_step_patch(const BatchStepPlan& plan, const BatchStepStage& stage);

BatchResult finalize_batch_step(const BatchStepPlan& plan, models::Sampler& sampler,
                                HeadPath head_path, const int32_t* argmax_dev,
                                const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                                float* logits_dev, int64_t logits_stride_elems, bool has_modifiers,
                                const kernels::TreeSpec* slot_trees_dev, Stream stream);

}  // namespace seppia::models::spec
