#pragma once

#include "core/memory.h"
#include "core/stream.h"
#include "seppia/engine.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace seppia::models {

class LogprobCapture {
  public:
    LogprobCapture() = default;
    ~LogprobCapture() = default;

    LogprobCapture(const LogprobCapture&) = delete;
    LogprobCapture& operator=(const LogprobCapture&) = delete;

    bool active() const noexcept { return active_; }

    bool init(int vocab, int k, int rows, int stride, std::string* error_out = nullptr);

    void capture(const float* logits_dev, cudaStream_t stream);

    void drain(std::span<const int32_t> tokens,
               const std::function<void(std::span<const TokenLogprob>)>& emit);

  private:
    int vocab_ = 0;
    int k_ = 0;
    int rows_ = 0;
    int stride_ = 0;
    bool active_ = false;
    cuda::PinnedHost ring_;
    cuda::Event event_;
    int head_ = 0;
    int pending_ = 0;
    std::vector<TokenLogprob> stats_;
};

}  // namespace seppia::models
