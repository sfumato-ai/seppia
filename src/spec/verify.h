#pragma once

#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/batch.h"
#include "models/common/model.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "spec/gate.h"
#include "spec/pending_commits.h"
#include "spec/round.h"

#if defined(SEPPIA_HAS_CUDA)
#include "cuda/buffer.h"
#endif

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
class SpillMoe;
}

namespace seppia::spec {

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
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    kernels::head::SamplingParams sampling{};
    kernels::head::SamplerRng rng{};
    TokenConstraint* constraint = nullptr;
    std::span<const int32_t> forced_tokens{};
};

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

struct VerifyMode {
    VerifyCaps caps = VerifyCaps::none;
    bool allow_branching_tree = true;
    int prepared_wide_rows = -1;
};
static_assert(std::is_trivially_copyable_v<VerifyMode>);

class DraftHostIo {
  public:
    DraftHostIo() noexcept = default;
    ~DraftHostIo() noexcept = default;
    DraftHostIo(const DraftHostIo&) = delete;
    DraftHostIo& operator=(const DraftHostIo&) = delete;
    DraftHostIo(DraftHostIo&&) noexcept = default;
    DraftHostIo& operator=(DraftHostIo&&) noexcept = default;

    int download_draft(const draft::Proposal& prop, int max_tokens, std::span<int32_t> out_tokens,
                       Stream stream);
    void queue_tree_meta(const draft::Proposal& prop, Stream stream);
    bool sync_and_read_tree_meta(draft::TreeDraftMeta& out, Stream stream);

  private:
    struct Block {
        int32_t count = 0;
        int32_t tokens[k_max_spec_step_rows]{};
        draft::TreeDraftMeta tree_meta{};
    };
#if defined(SEPPIA_HAS_CUDA)
    void ensure_pinned();
    cuda::PinnedHost pinned_;
#endif
    Block* block_ = nullptr;
    const draft::TreeDraftMeta* last_tree_meta_dev_ = nullptr;
    bool tree_meta_queued_ = false;
};

struct VerifyConfig {
    models::Model* model = nullptr;
    models::Sampler* sampler = nullptr;
    DraftCostModel* solo_draft_cost = nullptr;
    models::SpillMoe* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    int* slot0_pos = nullptr;
    int* cur_pos = nullptr;
    const uint16_t* taps_dev = nullptr;
    std::span<const int32_t> slot0_pages{};
    Stream stream = nullptr;
    int vocab_size = 0;
    int max_ctx_tokens = 0;
    int64_t logits_stride_elems = 0;
    int max_decode_m = 8;
    int max_wide_rows = 0;
    int max_tree_nodes = 0;
    int evict_tree_nodes = 0;
    bool has_taps = false;
    bool seal_wide_ready = true;
    bool has_offloaded_experts = false;
    bool use_decode_logits_for_m1 = false;
    float tree_temp_greedy = 1.25f;
    float tree_temp_sampled = 1.60f;
    float tree_depth_decay = 0.95f;
    int tree_max_width = 4;
};

class VerifyModel {
  public:
    virtual ~VerifyModel() = default;

    virtual VerifyMode mode(const Sampling& sampling, bool has_modifiers,
                            const draft::Drafter& drafter, int pos, int want_wide_tokens) = 0;
    virtual VerifyStepOutcome verify_step(const VerifyStepRequest& req,
                                          draft::Drafter& drafter) = 0;
    virtual void commit_or_rollback(const StateCommit& commit) = 0;
};

struct Verify {
    static models::SpecStats run(VerifyModel& vm, const VerifyConfig& cfg,
                                 const float* first_logits_dev, int start_pos, int max_new_tokens,
                                 const Sampling& sampling, std::span<const int32_t> stop_ids,
                                 draft::Drafter& drafter,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                 CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                                 models::SpecRoundSink* sink = nullptr,
                                 DraftHostIo* host_io = nullptr);
};

inline bool match_forced_draft(std::span<const int32_t> tokens, int k_draft,
                               std::span<const int32_t> forced_tokens, int generated_tokens,
                               VerifyStepOutcome& out) noexcept {
    int acc = 0;
    const int base = std::max(0, generated_tokens);
    const int lim =
        std::min(std::max(0, k_draft), std::max(0, static_cast<int>(tokens.size()) - 1));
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

struct WideVerifyPlan {
    int chunk_cap = 128;
    std::size_t vram_floor_bytes = 0;
    std::size_t headroom_bytes = 0;
    std::size_t align_bytes = 256;
    const char* oom_note_detail = "insufficient free VRAM for wide suffix verify buffers";
};
static_assert(std::is_trivially_copyable_v<WideVerifyPlan>);

struct BatchStepPlan {
    int exec_rows = 1;
    int capture_slots = 1;
    bool use_batch_tree = false;
    bool use_device_trees = false;
    bool use_device_drafts = false;
    models::BatchRequest effective_req{};
};

BatchStepPlan plan_batch_step(const models::BatchRequest& req, int max_slots, int max_logits_rows,
                              bool supports_batch_trees, bool supports_device_drafts,
                              std::span<const uint8_t> row_buckets = {}) noexcept;

bool fill_batch_step_host_inputs(const BatchStepPlan& plan, int32_t* host_tokens,
                                 kernels::TreeSpec* host_trees, int max_tree_nodes) noexcept;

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

#if defined(SEPPIA_HAS_CUDA)
void commit_gqa_solo(const GqaCommitTarget& tgt, int64_t pos0, const int64_t* pos_dev,
                     int keep_rows, bool compact_tree, bool seal_step,
                     const kernels::TreeCommit* tc_dev, const int32_t* bt_dev, int max_pages,
                     Stream stream);

void commit_gqa_batch(const GqaCommitTarget& tgt, const kernels::SlotInput* slots_dev,
                      const int32_t* accepted_dev, const kernels::SlotTreeCommit* commits_dev,
                      int bucket_slots, bool use_batch_tree, const int32_t* bt_dev, int max_pages,
                      Stream stream);

int init_wide_verify(const WideVerifyPlan& plan, Stream stream, cuda::DeviceBuffer& out_buf,
                     const std::function<void(nn::Ctx&, int)>& measure_fn,
                     const std::function<void(int, nn::Ctx&)>& bind_fn);

void stage_batch_step_inputs(const BatchStepPlan& plan, const BatchStepStage& stage);

void emit_batch_step_patch(const BatchStepPlan& plan, const BatchStepStage& stage);

models::BatchResult finalize_batch_step(const BatchStepPlan& plan, models::Sampler& sampler,
                                        nn::HeadSamplePath head_path, const int32_t* argmax_dev,
                                        const int32_t* topk_ids_dev, const float* topk_vals_dev,
                                        int top_k, float* logits_dev, int64_t logits_stride_elems,
                                        bool has_modifiers,
                                        const kernels::TreeSpec* slot_trees_dev, Stream stream);

int32_t sample_slot0_single(models::Sampler& sampler, int vocab_size, int64_t logits_stride_elems,
                            const float* logits_dev, const kernels::head::SamplingParams& sp,
                            kernels::head::SamplerRng& rng, TokenConstraint* constraint,
                            bool has_modifiers, Stream stream);
#endif

}  // namespace seppia::spec
