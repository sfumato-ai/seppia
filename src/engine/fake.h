#pragma once

#include "seppia/engine.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia {

struct FakeConfig {
    std::string model_id = "inkling-2-mini-fake";
    int max_ctx_tokens = 65536;
    bool has_vision = true;
    double token_delay_s = 0.0;
    int chunk_tokens = 1;
    std::vector<int32_t> default_tokens = {101, 102, 103, 104};
    std::function<std::vector<int32_t>(const Prompt&)> responder;
    std::function<TokenLogprob(int32_t token, int top_k)> logprob_fn;
    std::function<void()> on_start;
    LiveStats initial_stats{};
};

class FakeEngine final : public Engine {
  public:
    struct Call {
        std::vector<int32_t> prompt_ids;
        int max_new_tokens = 0;
        Sampling sampling{};
        int image_count = 0;
        int image_tokens = 0;
        int checkpoint_split = 0;
        int yielded_tokens = 0;
        FinishReason finish = FinishReason::stop;
        bool cancelled = false;
        bool done = false;
    };

    explicit FakeEngine(FakeConfig config = {});

    std::string_view model_id() const noexcept override { return config_.model_id; }
    int max_ctx_tokens() const noexcept override { return config_.max_ctx_tokens; }
    bool has_vision() const noexcept override { return config_.has_vision; }
    bool supports_logprobs() const noexcept override { return supports_logprobs_; }
    LiveStats live_stats() const override;

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens,
        CancelToken cancel = {},
        const std::function<void(int)>& on_prefill = {},
        const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs =
            {}) override;

    void set_supports_logprobs(bool v) noexcept { supports_logprobs_ = v; }

    std::vector<Call> calls() const;

  private:
    static bool sleep_cancellable(double delay_s, CancelToken cancel);
    static int image_tile_tokens(const PromptImage& img) noexcept;

    FakeConfig config_;
    bool supports_logprobs_ = true;
    mutable std::mutex mu_;
    LiveStats stats_;
    std::vector<int32_t> last_seq_;
    std::vector<Call> calls_;
};

}  // namespace seppia
