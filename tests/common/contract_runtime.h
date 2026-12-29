#pragma once

#include "engine/loop.h"
#include "models/common/model.h"
#include "seppia/engine.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test {

struct ContractConfig {
    std::string model_id = "inkling-2-mini-contract";
    int max_ctx_tokens = 65536;
    int max_batch_slots = 1;
    int device_index = 0;
    bool has_vision = true;
    vision::GridSpec vision_grid{};
    bool supports_sliced_vision = false;
    bool supports_prompt_logprobs = false;
    bool supports_ram_park = false;
    bool enforce_constraints = false;
    int max_batch = 1;
    std::size_t resident_vram_bytes = 0;
    double prefill_delay_s = 0.0;
    double token_delay_s = 0.0;
    int chunk_tokens = 1;
    std::vector<int32_t> default_tokens = {101, 102, 103, 104};
    std::function<std::vector<int32_t>(const Prompt&)> responder;
    std::function<TokenLogprob(int32_t token, int top_k)> logprob_fn;
    std::function<void()> on_prefill_start;
    std::function<void()> on_start;
    LiveStats initial_stats{};
};

class ContractRuntime : public models::Model {
  public:
    explicit ContractRuntime(const ContractConfig& cfg);
    ~ContractRuntime() override { stop_waits(); }

    class CancelScope {
      public:
        CancelScope(ContractRuntime& rt, CancelToken c);
        CancelScope(const CancelScope&) = delete;
        CancelScope& operator=(const CancelScope&) = delete;
        ~CancelScope() noexcept;

      private:
        ContractRuntime* rt_ = nullptr;
        uint64_t id_ = 0;
    };

    void stop_waits() noexcept;
    void set_supports_logprobs(bool v) noexcept { supports_logprobs_.store(v, std::memory_order_release); }
    bool in_prefill() const noexcept { return in_prefill_.load(std::memory_order_acquire); }
    bool in_decode() const noexcept { return in_decode_.load(std::memory_order_acquire); }
    void set_in_decode(bool v) noexcept { in_decode_.store(v, std::memory_order_release); }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const weights::edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0xC0472AC7ULL; }
    std::string_view family_name() const noexcept override { return "contract"; }
    std::string_view default_model_id() const noexcept override { return opt_.model_id; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return opt_.max_ctx_tokens; }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens, int checkpoint_tail_pages = 0) override {
        opt_.max_ctx_tokens = std::max(1, std::min(opt_.max_ctx_tokens, new_max_ctx_tokens));
        const int pt = std::max(1, spec_.page_tokens);
        const int new_max_pages =
            std::max(1, (opt_.max_ctx_tokens + pt - 1) / pt + std::max(0, checkpoint_tail_pages));
        if (spec_.max_kv_pages > new_max_pages) spec_.max_kv_pages = new_max_pages;
        if (spec_.mapped_kv_pages > spec_.max_kv_pages) spec_.mapped_kv_pages = spec_.max_kv_pages;
    }
    kv::Format kv_format() const noexcept override { return kv::Format::k8v4; }
    bool has_vision() const noexcept override { return opt_.has_vision; }
    vision::GridSpec vision_grid() const noexcept override { return opt_.vision_grid; }
    bool supports_sliced_vision() const noexcept override { return opt_.supports_sliced_vision; }
    std::size_t vision_encode_scratch_bytes(std::span<const PromptImage>) const noexcept override { return 0; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    models::BatchSpec batch_spec() const noexcept override { return spec_; }
    void init_batch_pool(const models::PoolConfig&) override {}
    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
    int grow_kv_pages(int target, int min_target_pages = 0) override;
    int shrink_kv_pages(int target, bool release_to_driver = false) override;
    void reset_state() override {}
    void reset_slot(int32_t) override {}
    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}
    void copy_slot(models::SlotRef, models::SlotRef) override {}
    models::SlotSampleResult sample_slot_logits(int32_t, const models::SlotSampling& s, const uint32_t* = nullptr, int = 0) override;
    models::BatchResult step_batch(const models::BatchRequest& req) override;
    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logit_; }
    const float* run_step_eager(int) override { return &dummy_logit_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return &dummy_logit_; }
    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter* = nullptr) override;
    models::FamilyCaps family_caps() const noexcept override {
        models::FamilyCaps caps{};
        caps.has_runtime = true;
        caps.supports_logprobs = supports_logprobs_.load(std::memory_order_acquire);
        return caps;
    }
    models::SpecStats run_spec_decode(const float*, int, int, const Sampling&, std::span<const int32_t>, draft::Drafter&, const std::function<bool(std::span<const int32_t>)>&, CancelToken, std::span<const int32_t>, models::SpecRoundSink*) override { return {}; }
    void copy_logits_to_host(const float*, std::span<float> out) const override { std::fill(out.begin(), out.end(), 0.0f); }
    void clear_caches() override {}
    models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }

  private:
    struct ActiveCancel {
        uint64_t id = 0;
        CancelToken token{};
    };
    bool wait_cancellable(double delay_s, CancelToken cancel);
    bool wait_decode_delay();
    uint64_t add_cancel(CancelToken c);
    void remove_cancel(uint64_t id) noexcept;
    models::SlotSampleResult make_sample(const models::SlotSampling& s);
    ContractConfig opt_; ModelConfig cfg_{}; gpu::Facts facts_{}; gpu::Paths paths_{};
    weights::edit::Plan edit_{}; weights::Policy policy_{}; models::BatchSpec spec_{};
    std::array<int, 1> widths_{1}; float dummy_logit_ = 0.0f;
    std::vector<int32_t> batch_tokens_;
    std::vector<models::SlotError> batch_errors_;
    std::vector<TokenLogprob> batch_logprobs_;
    std::atomic<bool> supports_logprobs_{true}, in_prefill_{false}, in_decode_{false}, stopping_{false};
    std::mutex delay_mu_; std::condition_variable delay_cv_;
    uint64_t next_cancel_id_ = 1;
    std::vector<ActiveCancel> active_cancels_;
};

class ContractEngine final : public Engine {
  public:
    struct Call {
        std::vector<int32_t> prompt_ids; int max_new_tokens = 0; Sampling sampling{};
        int image_count = 0, image_tokens = 0; std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
        int checkpoint_split_count = 0; uint64_t tenant_ns = 0; bool cache_parkable = true;
        int yielded_tokens = 0; FinishReason finish = FinishReason::stop;
        bool cancelled = false, done = false, cache_prompt = true;
    };

    explicit ContractEngine(ContractConfig config = {}, tier::Store* store = nullptr,
                            std::unique_ptr<engine::LoopDevice> device = {},
                            engine::ClockFn clock = {});
    ~ContractEngine() override;

    std::string_view model_id() const noexcept override { return config_.model_id; }
    int max_ctx_tokens() const noexcept override { return config_.max_ctx_tokens; }
    int max_batch_slots() const noexcept override { return std::max(1, config_.max_batch_slots); }
    bool has_vision() const noexcept override { return config_.has_vision; }
    vision::GridSpec vision_grid() const noexcept override { return config_.vision_grid; }
    bool supports_sliced_vision() const noexcept override { return config_.supports_sliced_vision; }
    bool supports_logprobs() const noexcept override { return runtime_->supports_logprobs(); }
    bool supports_prompt_logprobs() const noexcept override { return config_.supports_prompt_logprobs; }
    bool is_healthy() const noexcept override { return loop_->is_healthy(); }
    std::size_t resident_vram_bytes() const noexcept override;
    bool can_sleep_to_ram() const noexcept override;
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    bool is_parked() const noexcept override;
    void clear_caches(tier::TierMask mask = tier::TierMask::all) override;
    int max_batch() const noexcept override { return std::max(1, config_.max_batch); }
    bool set_max_batch_limit(int max_batch) noexcept override;
    LiveStats live_stats() const override;
    MemoryMap memory_map() const override { std::lock_guard lk(mu_); return stats_.memory_map; }
    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel = {},
                           const std::function<void(int, int)>& on_prefill = {},
                           const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs = {},
                           const std::function<void(int, int)>& on_prefill_progress = {}) override;

    void set_supports_logprobs(bool v) noexcept { runtime_->set_supports_logprobs(v); }
    std::vector<Call> calls() const { std::lock_guard lk(mu_); return calls_; }
    int sleep_count() const noexcept { std::lock_guard lk(mu_); return sleep_count_; }
    int wake_count() const noexcept { std::lock_guard lk(mu_); return wake_count_; }
    int clear_cache_count() const noexcept { std::lock_guard lk(mu_); return clear_cache_count_; }
    tier::TierMask last_clear_mask() const noexcept { std::lock_guard lk(mu_); return last_clear_mask_; }
    engine::Loop& loop() noexcept { return *loop_; }
    ContractRuntime& runtime() noexcept { return *runtime_; }

  private:
    ContractConfig config_;
    std::unique_ptr<ContractRuntime> runtime_;
    std::unique_ptr<engine::Loop> loop_;
    mutable std::mutex mu_; LiveStats stats_;
    bool parked_ = false; int sleep_count_ = 0, wake_count_ = 0, clear_cache_count_ = 0;
    tier::TierMask last_clear_mask_ = tier::TierMask::none; int max_batch_limit_ = 1;
    std::vector<Call> calls_;
};

}  // namespace seppia::test
