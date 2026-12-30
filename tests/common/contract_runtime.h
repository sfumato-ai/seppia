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
    std::function<void(int32_t lora, int32_t token)> on_slot_run;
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
    void set_supports_logprobs(bool v) noexcept {
        supports_logprobs_.store(v, std::memory_order_release);
        info_.caps.supports_logprobs = v;
    }
    bool supports_logprobs() const noexcept {
        return supports_logprobs_.load(std::memory_order_acquire);
    }
    bool in_prefill() const noexcept { return in_prefill_.load(std::memory_order_acquire); }
    bool in_decode() const noexcept { return in_decode_.load(std::memory_order_acquire); }
    void set_in_decode(bool v) noexcept { in_decode_.store(v, std::memory_order_release); }

    std::size_t vision_encode_scratch_bytes(std::span<const PromptImage>) const noexcept override { return 0; }
    void init_batch_pool(const mem::PoolConfig&) override {}
    void warm_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
    int resize_kv(const models::KvResizeRequest& req) override;
    void reset_slot(int32_t) override {}
    void set_slot_lora(int32_t slot_id, int32_t lora) override {
        slot_loras_.at(static_cast<std::size_t>(slot_id)) = lora;
    }
    void copy_slot(nn::SlotRef, nn::SlotRef) override {}
    nn::SlotSample sample_logits(const models::SampleRequest& req) override;
    nn::BatchOut step_batch(const nn::BatchRequest& req) override;
    const float* step_logits(std::span<const int32_t>, int) override { return &dummy_logit_; }
    void prefill(std::span<const models::PrefillRequest> reqs, std::span<models::PrefillOut> out,
                 spec::Drafter* = nullptr) override;
    spec::Stats run_spec_decode(const models::SpecRequest&,
                                FunctionRef<bool(std::span<const int32_t>)>) override {
        return {};
    }
    void clear_caches(bool = false) override {}

  private:
    struct ActiveCancel {
        uint64_t id = 0;
        CancelToken token{};
    };
    bool wait_cancellable(double delay_s, CancelToken cancel);
    bool wait_decode_delay();
    uint64_t add_cancel(CancelToken c);
    void remove_cancel(uint64_t id) noexcept;
    nn::SlotSample make_sample(const nn::SlotSampling& s);
    ContractConfig opt_; ModelConfig cfg_{}; gpu::Facts facts_{}; gpu::Paths paths_{};
    weights::edit::Plan edit_{}; weights::Policy policy_{};
    std::array<int, 1> widths_{1}; float dummy_logit_ = 0.0f;
    std::vector<int32_t> batch_tokens_;
    std::vector<int32_t> slot_loras_;
    std::vector<nn::SlotError> batch_errors_;
    std::vector<TokenLogprob> batch_logprobs_;
    std::atomic<bool> in_prefill_{false}, in_decode_{false}, stopping_{false},
        supports_logprobs_{true};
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
        int32_t lora = k_no_lora;
    };

    explicit ContractEngine(ContractConfig config = {}, tier::Store* store = nullptr,
                            std::unique_ptr<engine::LoopDevice> device = {});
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
                           std::span<const int32_t> stop_ids, TokenStream& stream,
                           CancelToken cancel = {}) override;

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
