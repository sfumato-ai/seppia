#include "models/common/logprob_capture.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/os.h"
#include "models/common/logprob_math.h"

#include <algorithm>
#include <optional>
#include <utility>

namespace seppia::models {

LogprobCapture::~LogprobCapture() noexcept {
    if (pending_ > 0 && event_) {
        cuda::drain_teardown(event_);
        pending_ = 0;
    }
}

bool LogprobCapture::init(int vocab, int k, int rows, int stride, std::string* error_out) {
    if (pending_ > 0 && event_) {
        cuda::drain_teardown(event_);
        pending_ = 0;
    }
    vocab_ = vocab;
    k_ = k > 0 ? k : 0;
    rows_ = rows > 0 ? rows : 0;
    stride_ = stride > 0 ? stride : vocab;
    active_ = false;
    head_ = 0;
    pending_ = 0;
    if (vocab_ <= 0 || rows_ <= 0) {
        if (error_out != nullptr) *error_out = "invalid logprobs dimensions";
        return false;
    }

    const std::size_t ring_bytes =
        static_cast<std::size_t>(rows_) * static_cast<std::size_t>(stride_) * sizeof(float);
    std::optional<cuda::PinnedHost> pinned =
        cuda::try_pin(ring_bytes, os::host_pin_headroom_bytes(), error_out);
    if (!pinned.has_value()) {
        if (error_out != nullptr && error_out->empty()) *error_out = "pinned ring allocation failed";
        return false;
    }
    ring_ = std::move(*pinned);
    try {
        event_ = cuda::Event::create(cudaEventDisableTiming);
    } catch (...) {
        (void)cudaGetLastError();
        ring_.reset();
        if (error_out != nullptr) *error_out = "capture event creation failed";
        return false;
    }
    active_ = true;
    return true;
}

void LogprobCapture::capture(const float* logits_dev, cudaStream_t stream) {
    if (!active_ || logits_dev == nullptr) return;
    SEPPIA_CHECK(pending_ < rows_, "logprobs capture ring overflow");
    const int slot = head_;
    float* dst = reinterpret_cast<float*>(ring_.data()) +
                 static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride_);
    CUDA_CHECK(cudaMemcpyAsync(dst, logits_dev,
                               static_cast<std::size_t>(vocab_) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    try {
        event_.record(stream);
        head_ = (head_ + 1) % rows_;
        ++pending_;
    } catch (...) {
        cuda::drain_teardown(stream);
        throw;
    }
}

void LogprobCapture::drain(std::span<const int32_t> tokens,
                           const std::function<void(std::span<const TokenLogprob>)>& emit) {
    if (!active_ || pending_ == 0 || !emit) return;
    cuda::sync_download(event_);
    const float* base = reinterpret_cast<const float*>(ring_.data());
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(pending_), tokens.size());
    const int start = (head_ - pending_ + rows_ * 2) % rows_;

    stats_.clear();
    stats_.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        const int slot = (start + static_cast<int>(j)) % rows_;
        const float* row = base + static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride_);
        std::span<const int32_t> one(tokens.data() + j, 1);
        stats_[j] = compute_token_logprob(row, vocab_, one, k_);
    }
    pending_ = 0;
    emit(std::span<const TokenLogprob>(stats_));
}

}  // namespace seppia::models
