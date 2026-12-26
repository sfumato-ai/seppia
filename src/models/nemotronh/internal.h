#pragma once

#include "core/arena.h"
#include "core/checkpoint.h"
#include "core/dma_batch.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/stream.h"
#include "kernels/dense/mul1.h"
#include "kernels/moe/cache.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/common/sampler.h"
#include "models/nemotronh/arch.h"
#include "models/nemotronh/window.h"
#include "nn/ctx.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace seppia::models::nemotronh {

using Bf = __nv_bfloat16;
using Matrix = kernels::mul1::Matrix;

struct Layer {
    const Bf* norm = nullptr;
    Matrix in{};
    Matrix out{};
    Matrix k{};
    Matrix v{};
    Matrix shared_up{};
    Matrix shared_down{};
    const Bf* gate = nullptr;
    const float* correction = nullptr;
    MambaWeights ssm{};
    kernels::moe::cache::Table experts{};
    std::unique_ptr<ExpertWindow> window;
};

struct Cache {
    void* k = nullptr;
    void* v = nullptr;
    void* aux = nullptr;
};

class Runtime final : public ModelRuntime {
  public:
    Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Runtime() override;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return cfg_.policy; }
    uint64_t model_hash() const noexcept override { return hash_; }
    std::string_view family_name() const noexcept override { return "nemotronh"; }
    std::string_view default_model_id() const noexcept override {
        return "Nemotron-Labs-Cascade-3-30B-A3B";
    }
    int vocab_size() const noexcept override { return k_vocab; }
    int max_ctx_tokens() const noexcept override { return ctx_tokens_; }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens) override;
    kv::Format kv_format() const noexcept override { return cfg_.profile.precision.kv; }
    std::size_t kv_bytes_for(int tokens) const noexcept override;
    int effective_prefill_chunk_tokens() const noexcept override { return chunk_; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override;
    draft::SharedWeights shared_drafter_weights() const noexcept override;
    void bind_drafter(draft::Drafter* drafter) override;
    SpillStats spill_stats() const noexcept override { return spill_; }
    BatchSpec batch_spec() const noexcept override;
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t) override {}
    void reset_state() override;
    void reset_slot(int32_t id) override;
    void copy_slot(SlotRef dst, SlotRef src) override;
    void prepare_page_transfer(Stream s, std::optional<SlotRef> state) override;
    bool describe_page_segments(std::span<const int32_t> pages, std::optional<SlotRef> state,
                                cuda::PackPlan& plan) const override;
    void finalize_page_unpack(Stream s, std::optional<SlotRef> state) override;
    std::vector<int32_t> pack_slot_metadata(SlotRef state) const override;
    void unpack_slot_metadata(SlotRef state, std::span<const int32_t> metadata) override;
    void copy_kv_pages(std::span<const int32_t> dst, std::span<const int32_t> src) override;
    void set_slot_pages(int32_t id, std::span<const int32_t> pages) override;
    void set_slot_modifiers(int32_t id, const Sampling& sampling,
                            std::span<const int32_t> history) override;
    SlotSampleResult sample_slot_logits(int32_t id, const SlotSampling& sampling,
                                        const uint32_t* bitmask, int stride) override;
    BatchResult step_batch(const BatchRequest& req) override;
    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;
    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter) override;
    SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                              std::span<const int32_t>, draft::Drafter&,
                              const std::function<bool(std::span<const int32_t>)>&,
                              CancelToken, std::span<const int32_t>, const SpecRoundHook*) override;
    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    bool supports_paged_solo_spec() const noexcept override { return true; }
    bool supports_solo_sampling(const Sampling& s) const noexcept override {
        return !s.has_logit_modifiers() && !s.constraint && s.forced.empty() && !s.logprobs;
    }
    bool supports_logprobs() const noexcept override { return true; }
    void clear_caches() override { graphs_.clear(stream()); }
    KvMemoryStats kv_memory_stats() const noexcept override {
        return {caches_.bytes(), caches_.bytes()};
    }

  private:
    void load_weights();
    void check_staging() const;
    void upload_pages(std::size_t first, auto ids);
    void forward(nn::Ctx& c, int rows, bool want_logits, bool verify = false);
    void stage_inputs(std::span<const int32_t> tokens, int position, int max_rows);
    void verify(int rows);
    void commit_verified(int start, int rows, int kept);
    struct StateView {
        void* data;
        int& pos;
        std::vector<int32_t>& draft;
    };
    struct ConstStateView {
        const void* data;
        int pos;
        std::span<const int32_t> draft;
    };
    struct DraftSnapshot {
        void* ring;
        std::vector<int32_t> meta;
    };
    void* state_data(SlotRef ref) const;
    StateView state_view(SlotRef ref);
    ConstStateView state_view(SlotRef ref) const;
    void* draft_ring(SlotRef ref) const;
    DraftSnapshot draft_snapshot(SlotRef ref, Stream save_stream);
    void restore_draft();
    std::size_t checkpoint_bytes() const noexcept { return k_slot_bytes + ring_bytes_; }
    uint16_t* taps() const noexcept { return static_cast<uint16_t*>(taps_.data()); }
    float* verified() const noexcept { return static_cast<float*>(verified_.data()); }
    Bf* projection(int index) const noexcept {
        return static_cast<Bf*>(projections_.data()) + index * k_verify_rows * k_mamba_projection_cols;
    }
    const float* step(int rows, bool want_logits, bool graph);
    float* logits() const noexcept {
        return reinterpret_cast<float*>(static_cast<std::byte*>(active_.data()) + k_recurrent_bytes);
    }

    RuntimeConfig cfg_;
    edit::Plan edit_plan_;
    cuda::OwnedStream stream_;
    uint64_t hash_ = 0;
    int ctx_tokens_ = 0;
    int chunk_ = 0;
    int position_ = 0;
    int pending_rows_ = 0;
    bool warmed_ = false;
    cuda::Arena weights_;
    cuda::Arena tables_;
    std::unique_ptr<checkpoint::Bundle> expert_files_;
    std::atomic_bool stage_failed_{false};
    cuda::PinnedHost expert_host_;
    SpillStats spill_{};
    std::size_t stage_bytes_ = 0;
    const Bf* embed_ = nullptr;
    std::array<Layer, k_layers> layers_{};
    const Bf* final_norm_ = nullptr;
    Matrix head_{};
    cuda::Arena scratch_;
    cuda::DeviceBuffer caches_;
    cuda::DeviceBuffer page_table_;
    cuda::DeviceBuffer active_;
    draft::Drafter* drafter_ = nullptr;
    cuda::DeviceBuffer taps_;
    cuda::DeviceBuffer pre_round_;
    cuda::DeviceBuffer projections_;
    cuda::DeviceBuffer verified_;
    cuda::DeviceBuffer accept_;
    cuda::PinnedHost result_;
    std::size_t ring_bytes_ = 0;
    std::vector<int32_t> pending_restore_;
    std::vector<std::vector<int32_t>> draft_meta_;
    cuda::DeviceBuffer checkpoints_;
    std::vector<int> checkpoint_positions_;
    cuda::DeviceBuffer inputs_;
    cuda::PinnedHost staging_;
    cuda::Event staged_;
    cuda::Event pages_staged_;
    std::span<int32_t> page_ids_;
    std::array<Cache, k_attention_layers> kv_{};
    std::array<MambaState, k_ssm_layers> states_{};
    Sampler sampler_;
    model::GraphCache<int, std::monostate, 2 * k_verify_rows> graphs_;
};

}  // namespace seppia::models::nemotronh
