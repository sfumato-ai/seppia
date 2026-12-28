#pragma once

#include "cuda/pinned_ring.h"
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
    ~LogprobCapture() noexcept = default;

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
    cuda::PinnedRing<float> ring_;
    std::vector<std::size_t> pending_slots_;
    std::vector<TokenLogprob> stats_;
};

}  // namespace seppia::models
