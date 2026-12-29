#pragma once

#include "cuda/stream.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/model.h"
#include "models/common/sampler.h"
#include "models/common/step_graph.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/deepseek.h"
#include "models/deepseek/dspark.h"
#include "models/deepseek/load.h"
#include "models/deepseek/probe.h"
#include "models/deepseek/state.h"
#include "models/deepseek/vision.h"
#include "seppia/edit.h"
#include "spec/verify.h"
#include "vision/encode.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::models::deepseek {

class DeepseekVerify;

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const weights::edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_ ? weights_->resolved_policy : cfg_.policy;
    }
    uint64_t model_hash() const noexcept override { return model_hash_; }
    std::string_view family_name() const noexcept override { return "deepseek"; }
    std::string_view default_model_id() const noexcept override { return k_default_model_id; }
    FamilyCaps family_caps() const noexcept override { return family().caps; }
    int vocab_size() const noexcept override { return cfg_.model.vocab_size; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    kv::Format kv_format() const noexcept override { return kv_format_; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override;
    bool has_vision() const noexcept override { return vision_ != nullptr && vision_->loaded(); }
    vision::GridSpec vision_grid() const noexcept override { return schedule_.vision.grid; }
    std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const override;
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override {
        return cfg_.model.has_mtp && weights_ != nullptr && weights_->has_dspark_weights;
    }
    bool pruned_unembed_active() const noexcept override {
        return state_ != nullptr && state_->pruned_head.ready;
    }
    bool has_width(int m) const noexcept override;
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }
    bool supports_paged_solo_spec() const noexcept override {
        return !(state_ && state_->kv_resident_active());
    }
    int effective_prefill_chunk_tokens() const noexcept override {
        return resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens);
    }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(draft::Kind kind,
                                                        const draft::Settings& settings,
                                                        int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override { drafter_ = drafter; }
    BatchSpec batch_spec() const noexcept override;
    std::vector<mem::Backing> working_arenas() const override {
        return state_ ? arena_backings(state_->scratch) : std::vector<mem::Backing>{};
    }
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages, int min_target_pages = 0) override;
    int shrink_kv_pages(int target_pages, bool release_to_driver = false) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    bool slot_has_modifiers(int32_t slot_id) const noexcept override {
        return sampler_.is_initialized() && sampler_.slot_has_modifiers(slot_id);
    }
    void commit_slot_tokens(int32_t slot_id, std::span<const int32_t> tokens) override {
        if (sampler_.is_initialized()) sampler_.commit_slot_tokens(slot_id, tokens, stream_.get());
    }
    void copy_slot(SlotRef dst, SlotRef src) override;
    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override;
    void invalidate_kv_pages(std::span<const int32_t> page_ids) override;
    std::size_t host_kv_pages_bytes(std::span<const int32_t> page_ids) const override;
    void pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                            std::size_t len_bytes, std::byte* dst) const override;
    void unpack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                              std::size_t len_bytes, const std::byte* src) override;
    KvResidentStats kv_resident_stats() const noexcept override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    SlotSampleResult sample_logits_row(int32_t slot_id, const float* logits_dev,
                                       int64_t logits_stride_elems, int row_idx,
                                       const SlotSampling& sampling,
                                       const uint32_t* bitmask_host = nullptr,
                                       int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;
    void prepare_transfer(Stream stream, std::optional<SlotRef> state_slot) override;
    bool describe_state_bundle(std::span<const int32_t> page_ids,
                               std::optional<SlotRef> state_slot,
                               StateBundle& out_bundle) const override;
    void finalize_unpack(Stream stream, std::optional<SlotRef> state_slot) override;
    bool apply_slot_metadata(SlotRef state_slot, std::span<const int32_t> metadata) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;

    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                              SpecRoundSink* sink = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

    bool can_sleep_to_ram() const noexcept override {
        return weights_ != nullptr && weights_->weight_heap.can_park_to_host();
    }
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    void clear_caches() override;
    void invalidate_graphs() override { step_graphs_.clear(stream_.get()); }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens, int checkpoint_tail_pages = 0) override;
    KvMemoryStats kv_memory_stats() const noexcept override;
    std::size_t graph_cache_size() const noexcept {  // dead-wiring-ok: test-hook
        return step_graphs_.entries.size();
    }

  private:
    friend class DeepseekVerify;

    const float* run_step_impl(int m, bool allow_graph, bool record_verify_history = false);
    bool prepare_batch_step_state(const spec::BatchStepPlan& plan, Stream s);
    spec::VerifyStepOutcome spec_verify_step(const spec::VerifyStepRequest& req);
    PrefillResult prefill_layer_major(const PrefillRequest& req,
                                      const std::vector<vision::EncodedImage>& img_embs);
    models::StepKey make_step_key(int m, bool record_taps, bool record_verify_history,
                                  int island = -1, int batch_bucket_slots = 1, bool is_paged = true,
                                  bool is_multi_slot = false) const noexcept;
    int max_compress_ratio() const noexcept;
    std::size_t estimate_slot_state_bytes(bool bf16_kv) const noexcept;
    std::size_t estimate_checkpoint_slot_bytes(bool bf16_kv) const noexcept;
    void reserve_state_engram_stages();
    void ensure_state();
    void ensure_spec_buffers();

    RuntimeConfig cfg_{};
    weights::edit::Plan edit_plan_{};
    Schedule schedule_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<LoadedWeights> weights_;
    std::unique_ptr<RuntimeState> state_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    kv::Format kv_format_ = kv::Format::fp8;
    int max_ctx_ = 0;
    uint64_t model_hash_ = 0;
    std::vector<int> verify_widths_{1, 2, 3, 4, 5};
    std::vector<int32_t> pending_tokens_;
    int pending_pos_ = 0;
    std::vector<int32_t> h_comp_len_stage_;
    std::vector<int32_t> h_post_comp_len_stage_;
    std::array<int64_t, 8> h_comp_pos64_stage_{};
    std::vector<int32_t> h_prefill_safe_toks_;
    std::vector<uint8_t> h_prefill_mask_;
    cuda::DeviceBuffer q8_workspace_;
    mutable models::Sampler sampler_;
    models::StepGraphCache<std::monostate, 128> step_graphs_;
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_;
    cuda::Arena spec_buf_dev_;
    cuda::PinnedHost spec_buf_host_;
    std::vector<std::byte> spec_buf_pageable_;
    BitmaskBuf bitmask_buf_{};
    int32_t* spec_out_tokens_host_ = nullptr;
    int32_t* spec_out_accepted_host_ = nullptr;
    SlotError* spec_out_error_host_ = nullptr;
    int max_slots_ = 1;
    int checkpoint_slots_ = 1;
    int reserved_kv_pages_ = 0;
    int init_kv_pages_ = 0;
    int mapped_kv_pages_ = 0;
    int device_index_ = 0;
    bool batch_pool_initialized_ = false;
};

}  // namespace seppia::models::deepseek
