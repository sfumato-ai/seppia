#pragma once

#include "core/perf.h"
#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/graph_cache.h"
#include "cuda/stream.h"
#include "kernels/common/slot_input.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "moe/spill.h"
#include "nn/ctx.h"
#include "nn/pruned_head.h"
#include "seppia/function_ref.h"
#include "seppia/gpu_facts.h"
#include "seppia/spec.h"
#include "seppia/weights.h"
#include "spec/plan.h"
#include "spec/suffix.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::spec {

class MtpDrafter;

inline constexpr int k_mtp_staging_max_steps = 7;

struct MtpSlotView {
    void* kv_k = nullptr;
    void* kv_v = nullptr;
    void* kv_aux = nullptr;
    void* extra_plane = nullptr;
    uint16_t* pending_h_bf16 = nullptr;
    MtpWindow window{};
    int pending_h_pos = -1;
    int base_page = 0;
};

class MtpSlotPool {
  public:
    MtpSlotPool() = default;
    MtpSlotPool(const MtpSlotPool&) = delete;
    MtpSlotPool& operator=(const MtpSlotPool&) = delete;
    MtpSlotPool(MtpSlotPool&&) noexcept = default;
    MtpSlotPool& operator=(MtpSlotPool&&) noexcept = default;

    void init(const MtpSlotPoolSpec& spec, int requested_slots, std::size_t usable_vram_bytes,
              Stream stream);
    void reset_slot(int32_t slot_id, Stream stream) noexcept;
    void zero_slot_kv(int32_t slot_id, Stream stream);
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, const uint16_t* last_h_bf16_dev,
                            Stream stream);

    bool initialized() const noexcept { return initialized_; }
    int slot_count() const noexcept { return slot_count_; }
    spec::SlotCaps slot_caps() const noexcept { return caps_; }
    const MtpSlotPoolSpec& spec() const noexcept { return spec_; }
    MtpSlotView& slot(int32_t slot_id) noexcept {
        return slots_[static_cast<std::size_t>(slot_id)];
    }
    const MtpSlotView& slot(int32_t slot_id) const noexcept {
        return slots_[static_cast<std::size_t>(slot_id)];
    }

    void* kv_k_slab() const noexcept { return kv_k_slab_; }
    void* kv_v_slab() const noexcept { return kv_v_slab_; }
    void* kv_aux_slab() const noexcept { return kv_aux_slab_; }
    void* extra_plane_slab() const noexcept { return extra_plane_slab_; }
    uint16_t* pending_h_table_dev() const noexcept { return pending_h_table_dev_; }
    const int32_t* block_tables_dev() const noexcept { return block_tables_dev_; }

    int max_pages_per_slot() const noexcept { return max_pages_per_slot_; }
    int slot0_pages() const noexcept { return slot0_pages_; }
    int extra_slot_pages() const noexcept {  // dead-wiring-ok: test-hook
        return extra_slot_pages_;
    }
    int64_t k_page_stride_bytes() const noexcept { return k_page_stride_bytes_; }
    int64_t v_page_stride_bytes() const noexcept { return v_page_stride_bytes_; }
    int64_t aux_page_stride_bytes() const noexcept { return aux_page_stride_bytes_; }
    int64_t extra_plane_page_stride_bytes() const noexcept {  // dead-wiring-ok: test-hook
        return extra_plane_page_stride_bytes_;
    }
    std::size_t pool_bytes() const noexcept { return arena_.capacity_bytes(); }
    void append_slot0_checkpoint_spans(std::vector<ConstDeviceSpan>& out) const;
    static std::vector<DeviceSpan> to_write_spans(std::span<const ConstDeviceSpan> rd);

  private:
    MtpSlotPoolSpec spec_{};
    spec::SlotCaps caps_{};
    bool initialized_ = false;
    int slot_count_ = 0;
    int slot0_pages_ = 0;
    int extra_slot_pages_ = 0;
    int max_pages_per_slot_ = 0;
    int64_t k_page_stride_bytes_ = 0;
    int64_t v_page_stride_bytes_ = 0;
    int64_t aux_page_stride_bytes_ = 0;
    int64_t extra_plane_page_stride_bytes_ = 0;
    cuda::Arena arena_;
    void* kv_k_slab_ = nullptr;
    void* kv_v_slab_ = nullptr;
    void* kv_aux_slab_ = nullptr;
    void* extra_plane_slab_ = nullptr;
    uint16_t* pending_h_table_dev_ = nullptr;
    int32_t* block_tables_dev_ = nullptr;
    std::vector<MtpSlotView> slots_;
};

struct MtpBatchDeviceInputs {
    int32_t active_slots = 0;
    int32_t exec_slots = 0;
    int32_t steps = 0;
    int32_t anchor_tokens[k_mtp_max_batch_slots]{};
    int32_t pending_h_slots[k_mtp_max_batch_slots]{};
    int64_t slot_rope_pos_offset[k_mtp_max_neural_slots]{};
    int32_t top_k[k_mtp_max_batch_slots]{};
    float temperature[k_mtp_max_batch_slots]{};
    float top_p[k_mtp_max_batch_slots]{};
    uint64_t seed[k_mtp_max_batch_slots]{};
    kernels::SlotInput step_slots[k_mtp_staging_max_steps][k_mtp_max_batch_slots]{};
};

struct MtpBatchDeviceOutputs {
    int32_t draft_tokens[k_mtp_max_batch_slots * k_mtp_staging_max_steps]{};
    int32_t draft_counts[k_mtp_max_batch_slots]{};
};

struct MtpBatchParams {
    MtpBatchDeviceInputs in{};
    MtpBatchDeviceOutputs out{};
};
static_assert(std::is_trivially_copyable_v<MtpBatchParams>);

class MtpBatchStaging {
  public:
    static constexpr int k_max_batch_slots = k_mtp_max_batch_slots;
    static constexpr int k_max_steps = k_mtp_staging_max_steps;

    MtpBatchStaging() = default;
    ~MtpBatchStaging() noexcept { drain_teardown(); }
    MtpBatchStaging(const MtpBatchStaging&) = delete;
    MtpBatchStaging& operator=(const MtpBatchStaging&) = delete;
    MtpBatchStaging(MtpBatchStaging&& other) noexcept;
    MtpBatchStaging& operator=(MtpBatchStaging&& other) noexcept;

    void init(Stream stream);
    bool initialized() const noexcept { return dev_params_ != nullptr; }
    void drain_in_flight();
    void drain_teardown() noexcept;

    struct FilteredBatch {
        int active_count = 0;
        int exec_slots = 0;
        int max_effective_steps = 0;
        bool has_stochastic = false;
        std::array<int, k_max_batch_slots> request_indices{};
        std::array<int, k_max_batch_slots> effective_steps{};
    };
    static_assert(std::is_trivially_copyable_v<FilteredBatch>);

    struct ObservePlan {
        int valid_slots = 0;
        int total_rows = 0;
        bool can_batch = false;
    };
    static_assert(std::is_trivially_copyable_v<ObservePlan>);

    FilteredBatch filter_slots(std::span<const spec::ProposeSlot> slots, const MtpSlotPool& pool,
                               int max_steps) const noexcept;
    ObservePlan analyze_observe_slots(std::span<const spec::ObserveSlot> slots,
                                      std::span<const int32_t> accepted_token_ids,
                                      const MtpSlotPool& pool, int tap_row_stride_elems,
                                      int row_elems, bool extra_can_batch) const noexcept;

    static int collect_warm_buckets(std::span<const int> slot_counts,
                                    std::span<const int> base_buckets, int pool_slots,
                                    std::span<int> out_buckets) noexcept;
    void stage_warm_inputs_and_upload(int exec_slots, int steps, Stream stream);
    void clear_warm_inputs(MtpSlotPool& pool, int touched_slots, Stream stream);

    template <class Cache, class KeyFn, class EmitFn>
    void warm_batch_graphs(Cache& cache, std::span<const int> slot_counts,
                           std::span<const int> base_buckets, MtpSlotPool& pool, int steps,
                           std::size_t vram_floor_bytes, Stream stream, KeyFn&& make_key,
                           EmitFn&& emit_pass) {
        std::array<int, 8> bucket_list{};
        const int bucket_count =
            collect_warm_buckets(slot_counts, base_buckets, pool.slot_count(), bucket_list);
        if (bucket_count == 0) return;

        cache.prepare(vram_floor_bytes, [&] {
            int touched_slots = 0;
            try {
                for (int bi = 0; bi < bucket_count; ++bi) {
                    const int exec_slots = bucket_list[static_cast<std::size_t>(bi)];
                    const auto key = make_key(exec_slots);
                    const auto* entry = cache.find(key);
                    if (entry && entry->is_required && entry->graph.has_replayed()) continue;
                    touched_slots = std::max(touched_slots, exec_slots);
                    stage_warm_inputs_and_upload(exec_slots, steps, stream);
                    auto run_pass = [&] { emit_pass(exec_slots); };
                    if (!entry) {
                        run_pass();
                        cuda::sync_setup(stream);
                    }
                    (void)cuda::prepare_graph(cache, key, stream, run_pass);
                }
            } catch (...) {
                clear_warm_inputs(pool, touched_slots, stream);
                throw;
            }
            clear_warm_inputs(pool, touched_slots, stream);
        });
    }

    int stage_propose_inputs(std::span<const spec::ProposeSlot> slots, const FilteredBatch& batch,
                             const MtpSlotPool& pool, std::span<const int64_t> rope_pos_deltas,
                             int32_t sanitize_placeholder_id, Stream stream);
    int stage_observe_batch(std::span<const spec::ObserveSlot> slots,
                            std::span<const int32_t> accepted_token_ids,
                            const uint16_t* taps_bf16_dev, int row_elems, MtpSlotPool& pool,
                            std::span<const int64_t> rope_pos_deltas,
                            int32_t sanitize_placeholder_id, void* h_in_bf16_dev,
                            int32_t* host_toks_out, Stream stream,
                            bool* out_touched_slot0 = nullptr);
    void gather_slot_hidden(const MtpSlotPool& pool, int exec_slots, int row_elems,
                            void* first_h_bf16_dev, Stream stream) const;
    const int32_t* prepare_step_tokens(int exec_slots, int step_idx, Stream stream) const;
    void download_step_tokens(int exec_slots, int step_idx, int32_t* host_stage,
                              Stream stream) const;

    MtpBatchParams* host_params() noexcept {
        return reinterpret_cast<MtpBatchParams*>(params_pinned_.data());
    }
    const MtpBatchParams* host_params() const noexcept {
        return reinterpret_cast<const MtpBatchParams*>(params_pinned_.data());
    }
    MtpBatchParams* device_params() const noexcept { return dev_params_; }

    void upload_inputs(Stream stream);
    spec::BatchProposeHandle launch_d2h_and_build_handle(const FilteredBatch& batch, Stream stream);
    void finish_outputs(const spec::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                        std::span<float> out_confidences, std::span<int32_t> out_counts,
                        int slot_stride_tokens, float default_confidence = 0.75f);
    void consume_device_draft(const spec::BatchProposeHandle& handle) noexcept;
    std::size_t workspace_bytes() const noexcept { return dev_arena_.capacity_bytes(); }

    template <class BeginFn, class EndFn>
    static void run_chunked_propose(std::span<const spec::ProposeSlot> slots,
                                    std::span<int32_t> out_tokens, std::span<float> out_confidences,
                                    std::span<int32_t> out_counts, int slot_stride_tokens,
                                    BeginFn&& begin_fn, EndFn&& end_fn) {
        std::fill(out_counts.begin(), out_counts.end(), 0);
        if (slots.empty() || slot_stride_tokens <= 0) return;
        for (std::size_t off = 0; off < slots.size(); off += k_max_batch_slots) {
            const std::size_t n = std::min<std::size_t>(k_max_batch_slots, slots.size() - off);
            const spec::BatchProposeHandle h = begin_fn(slots.subspan(off, n));
            if (!h.pending) continue;
            const std::size_t tok_off = off * static_cast<std::size_t>(slot_stride_tokens);
            const std::size_t tok_n = n * static_cast<std::size_t>(slot_stride_tokens);
            end_fn(
                h,
                tok_off < out_tokens.size()
                    ? out_tokens.subspan(tok_off, std::min(tok_n, out_tokens.size() - tok_off))
                    : std::span<int32_t>{},
                tok_off < out_confidences.size()
                    ? out_confidences.subspan(tok_off,
                                              std::min(tok_n, out_confidences.size() - tok_off))
                    : std::span<float>{},
                off < out_counts.size()
                    ? out_counts.subspan(off, std::min(n, out_counts.size() - off))
                    : std::span<int32_t>{});
        }
    }

    template <class BeginFn, class EndFn>
    static void dispatch_propose_slots(std::span<const spec::ProposeSlot> slots,
                                       std::span<int32_t> out_tokens,
                                       std::span<float> out_confidences,
                                       std::span<int32_t> out_counts, int slot_stride_tokens,
                                       const char* chunk_note_msg, BeginFn&& begin_fn,
                                       EndFn&& end_fn) {
        if (slots.size() > k_max_batch_slots) {
            perf::state().note("mtp_batch_slot_chunk_fallback", chunk_note_msg);
        }
        run_chunked_propose(slots, out_tokens, out_confidences, out_counts, slot_stride_tokens,
                            std::forward<BeginFn>(begin_fn), std::forward<EndFn>(end_fn));
    }

  private:
    cuda::Arena dev_arena_;
    MtpBatchParams* dev_params_ = nullptr;
    int32_t* dev_step_tokens_ = nullptr;
    cuda::PinnedHost params_pinned_;
    cuda::Event h2d_done_;
    cuda::Event draft_done_;
    bool h2d_in_flight_ = false;
    bool draft_in_flight_ = false;
    int pending_slots_ = 0;
    std::array<int, k_max_batch_slots> request_indices_{};
    std::array<int, k_max_batch_slots> max_draft_tokens_{};
};

struct MtpConfig {
    int hidden_row_elems = 0;
    int max_steps = 4;
    int kv_chunk_tokens = 64;
    int max_decode_m = 8;
    int32_t sanitize_placeholder_id = -1;
    int32_t vocab_size = 0;
    bool zero_kv_on_reset = false;
    bool embed_on_host = false;
    bool graphs_enabled = true;
    bool has_taps = true;
    bool enable_calibrated_chain = false;
    bool max_tokens_explicit = false;
    bool min_confidence_explicit = false;
    bool suffix_by_default = false;
    bool allow_stochastic_suffix = false;
    int min_stochastic_suffix_len = 14;
    int suffix_max_tokens = k_suffix_max_tokens;
    float min_confidence = 0.0f;
    float default_confidence = 0.75f;
    std::string_view display_name{};
    std::string_view family_tag{};
    uint64_t fingerprint_hash = 0;
    std::span<const int> requested_tap_layers{};
};

struct MtpKvArgs {
    int32_t slot_id = 0;
    int tokens = 0;
    int bucket_slots = 1;
    const int32_t* tok_dev = nullptr;
    std::span<const int32_t> host_tokens{};
    nn::Tensor<const nn::TapScalar> h_in{};
    int cell0 = 0;
    int rope_pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const kernels::SlotInput* slots_dev = nullptr;
    const int64_t* rope_off_dev = nullptr;
};

struct MtpStepArgs {
    int exec_slots = 1;
    int step_idx = 0;
    const int32_t* tok_dev = nullptr;
    const nn::TapScalar* host_embed_dev = nullptr;
    nn::Tensor<const nn::TapScalar> h_in{};
    const int64_t* solo_pos_dev = nullptr;
    const kernels::SlotInput* slots_dev = nullptr;
    const int64_t* rope_off_dev = nullptr;
    int draft_vocab = 0;
    bool stochastic = false;
    uint64_t graph_flags = 0;
    nn::TapScalar* h_out_dev = nullptr;
    int32_t* solo_tok_out_dev = nullptr;
    float* solo_prob_out_dev = nullptr;
};

struct MtpBuffers {
    MtpConfig cfg{};
    std::size_t vram_floor_bytes = 0;
    std::size_t extra_workspace_bytes = 0;
    std::span<const int64_t> slot_rope_deltas{};
    int32_t* dev_draft_tokens = nullptr;
    const float* dev_logits = nullptr;
    const int32_t* dev_sparse_ids = nullptr;
    const float* dev_sparse_probs = nullptr;
    int sparse_stride_elems = 0;
    nn::TapScalar* dev_h_cur = nullptr;
    nn::TapScalar* dev_embed_stage = nullptr;
    const void* stable_taps_ptr = nullptr;
    void* scratch_base = nullptr;
    std::size_t scratch_bytes = 0;
    void* q8_workspace = nullptr;
    std::size_t q8_workspace_bytes = 0;
    const uint16_t* prev_chunk_last_h = nullptr;
    std::span<const int> prev_chunk_last_pos{};
    moe::Spill* spill_moe = nullptr;
    bool can_batch_observe = true;
    bool has_pruned_head = false;
};

class MtpBackend {
  public:
    virtual ~MtpBackend() = default;

    virtual MtpSlotPoolSpec plan_pool(int ctx_tokens, std::size_t usable_vram_bytes,
                                      int target_slots) const noexcept = 0;
    virtual void bind_pool(const MtpSlotPool& rebuilt) = 0;
    virtual void emit_kv_only(nn::Ctx& c, const MtpKvArgs& args) = 0;
    virtual void emit_step(nn::Ctx& c, const MtpStepArgs& args) = 0;

    virtual MtpGraphPlan plan_graph(int /*steps*/, bool /*stochastic*/, int /*max_end_cell*/) {
        return {.flags = 0, .draft_vocab = buffers_.cfg.vocab_size, .extra_bucket = 0};
    }
    virtual std::size_t plan_warm_graphs(int steps, bool stochastic, std::span<MtpGraphPlan> out) {
        if (out.empty()) return 0;
        out[0] = plan_graph(steps, stochastic, steps);
        return 1;
    }
    virtual void observe_tokens(std::span<const int32_t> /*tokens*/) noexcept {}
    virtual void stage_host_embed(nn::Ctx& /*c*/, std::span<const int32_t> /*toks*/,
                                  nn::TapScalar* /*dst_dev*/) {}
    virtual void stage_solo_sampling(float /*temperature*/, uint64_t /*seed*/, int /*steps*/,
                                     int32_t /*top_k*/, float /*top_p*/, Stream /*s*/) {}
    virtual void on_reset(Stream /*s*/) noexcept {}
    virtual void on_clear_caches() noexcept {}

    virtual MtpBuffers buffers() const noexcept { return buffers_; }
    void bind_drafter(const MtpDrafter* d) noexcept { drafter_ = d; }

  protected:
    MtpBuffers buffers_{};
    const MtpDrafter* drafter_ = nullptr;
};

struct MtpStepOut {
    int32_t tok = 0;
    float prob = 0.0f;
};
static_assert(std::is_trivially_copyable_v<MtpStepOut>);

struct MtpSoloStage {
    int32_t anchor_tok = 0;
    int32_t kv_toks[k_mtp_max_batch_observe_rows]{};
    int64_t kv_pos[2]{};
    int64_t step_pos[k_mtp_staging_max_steps * 2]{};
    int32_t override_toks[k_mtp_staging_max_steps]{};
};
static_assert(std::is_trivially_copyable_v<MtpSoloStage>);
static_assert(k_mtp_staging_max_steps <= k_suffix_max_tokens);

class MtpDrafter final : public spec::Drafter, public spec::BatchDrafter {
  public:
    MtpDrafter(std::unique_ptr<MtpBackend> backend, int max_ctx_tokens, Stream stream);
    ~MtpDrafter() noexcept override;

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    spec::Caps caps() const noexcept override;
    spec::Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
    void clear_caches() override;

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    spec::Proposal propose(int32_t anchor_token, int token_pos, const spec::DraftArgs& args,
                           Stream stream) override;
    spec::Proposal advance(std::span<const int32_t> verified_tokens,
                           const int32_t* verified_tokens_dev,
                           const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                           const spec::DraftArgs& args, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override;

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    spec::CheckpointSpans checkpoint_spans() override;
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    spec::BatchDrafter* batch() noexcept override { return this; }

    spec::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;
    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override;
    void observe_slots(std::span<const spec::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override;
    spec::BatchProposeHandle propose_slots_begin(std::span<const spec::ProposeSlot> slots,
                                                 int verify_row_cap, Stream stream) override;
    void propose_slots_end(const spec::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override;
    void consume_pending_device_draft(const spec::BatchProposeHandle& handle,
                                      Stream stream) override;
    void propose_slots(std::span<const spec::ProposeSlot> slots, std::span<int32_t> out_tokens,
                       std::span<float> out_confs, std::span<int32_t> out_counts,
                       int slot_stride_tokens, Stream stream) override;

    const MtpSlotPool& slot_pool() const noexcept { return slot_pool_; }
    const MtpBatchStaging& batch_staging() const noexcept { return batch_staging_; }
    MtpBackend& backend() noexcept { return *backend_; }
    const MtpBackend& backend() const noexcept { return *backend_; }

  private:
    MtpBuffers buf() const noexcept { return backend_->buffers(); }
    MtpConfig cfg() const noexcept { return backend_->buffers().cfg; }
    int max_tokens_impl() const noexcept;
    nn::Ctx scratch_ctx(Stream s) const noexcept;
    int32_t maybe_sanitize(int32_t tok, const MtpConfig& c) const noexcept;
    int64_t rope_delta_for(int32_t slot_id) const noexcept;
    void wait_tok_stage();
    void init_pool(int ctx_tokens, int target_slots, Stream stream);
    void stage_solo_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens, int kv_pos0,
                           int chain_pos0, int steps, const spec::DraftArgs& args, Stream stream);
    void run_kv_pairs_slot(int32_t slot_id, std::span<const int32_t> tokens,
                           const uint16_t* h_rows_dev, int abs_pos0, Stream stream);
    void commit_pending_kv(int32_t anchor_token, int abs_pos0, Stream stream);
    void commit_verified_kv(std::span<const int32_t> verified_tokens,
                            const uint16_t* verified_taps_bf16_dev, int abs_pos0, Stream stream);
    void note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                          const uint16_t* taps_bf16_dev, int start_token_pos, Stream stream);
    void finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream);
    void emit_chain(nn::Ctx& c, int start_step, int end_step,
                    nn::Tensor<const nn::TapScalar> first_h, int draft_vocab, bool stochastic,
                    uint64_t graph_flags);
    void emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, int draft_vocab, bool stochastic,
                            uint64_t graph_flags);
    spec::Proposal run_chain(int32_t anchor_token, int abs_pos0,
                             nn::Tensor<const nn::TapScalar> first_h, const spec::DraftArgs& args,
                             Stream stream);
    spec::Proposal run_calibrated_chain(int32_t anchor_token, int abs_pos0,
                                        nn::Tensor<const nn::TapScalar> first_h, int steps,
                                        const spec::DraftArgs& args, Stream stream);
    bool should_run_calibrated_chain(bool stochastic, int steps,
                                     const spec::DraftArgs& args) const noexcept;
    spec::Proposal make_proposal(int count, bool stochastic, int draft_vocab) const noexcept;

    std::unique_ptr<MtpBackend> backend_;
    int max_ctx_tokens_ = 4096;
    Stream init_stream_ = nullptr;
    bool slots_initialized_ = false;
    MtpSlotPool slot_pool_{};
    MtpBatchStaging batch_staging_{};
    cuda::GraphCache<MtpGraphKey> draft_graphs_{128};

    cuda::Arena solo_dev_arena_;
    cuda::PinnedHost solo_host_pinned_;
    MtpSoloStage* host_solo_stage_ = nullptr;
    MtpSoloStage* dev_solo_stage_ = nullptr;
    int32_t* host_tok_stage_ = nullptr;
    int32_t* dev_tok_in_ = nullptr;
    int32_t* host_step_tok_ = nullptr;
    MtpStepOut* dev_step_out_ = nullptr;
    MtpStepOut* host_step_out_ = nullptr;
    uint16_t* dev_ckpt_h_ = nullptr;
    std::size_t ckpt_row_bytes_ = 0;
    cuda::Event tok_stage_done_;
    bool tok_stage_in_flight_ = false;

    int ckpt_h_pos_ = -1;
    int ckpt_pos_base_ = 0;
    bool has_checkpoint_ = false;
    std::vector<int32_t> ckpt_ctx_meta_;
};

struct MtpHeadArgs {
    int rows = 1;
    int hidden = 0;
    int step_idx = 0;
    int draft_vocab = 0;
    int max_sparse_k = kernels::head::k_max_sparse_topk;
    int pruned_vocab_limit = 0;
    int pruned_max_top_k = 0;
    float softcap = 0.0f;
    bool stochastic = false;
    bool batched = false;
    bool allow_pruned_argmax = true;
    bool allow_pruned_topk = false;
    nn::Tensor<const __nv_bfloat16> final_h{};
    weights::Dense lm_head{};
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    const nn::PrunedHead* pruned = nullptr;
    const kernels::head::Workspace* argmax_ws = nullptr;
    int32_t* solo_tokens_dev = nullptr;
    int32_t* solo_tok_out_dev = nullptr;
    float* solo_prob_out_dev = nullptr;
    int32_t* solo_sparse_ids_dev = nullptr;
    float* solo_sparse_probs_dev = nullptr;
    const float* solo_temp_dev = nullptr;
    const int32_t* solo_top_k_dev = nullptr;
    const float* solo_top_p_dev = nullptr;
    const uint64_t* solo_seed_dev = nullptr;
    const MtpDrafter* drafter = nullptr;
};

void emit_mtp_head(nn::Ctx& c, const MtpHeadArgs& args);

}  // namespace seppia::spec
