#pragma once

#include "seppia/engine.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace seppia::models {
class ModelRuntime;
}

namespace seppia::validate {

class LogitsSession {
  public:
    explicit LogitsSession(const Options& options);
    ~LogitsSession() noexcept;

    LogitsSession(const LogitsSession&) = delete;
    LogitsSession& operator=(const LogitsSession&) = delete;

    int max_ctx_tokens() const noexcept;
    int vocab_size() const noexcept;

    std::vector<float> prefill_logits(std::span<const int32_t> ids);
    std::vector<float> decode_logits(int32_t token, int pos);

  private:
    std::unique_ptr<models::ModelRuntime> runtime_;
};

}  // namespace seppia::validate
