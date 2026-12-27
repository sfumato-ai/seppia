#include "models/common/logprob_capture.h"

#include "core/check.h"
#include "core/os.h"
#include "models/common/logprob_math.h"

#include <algorithm>
#include <utility>

namespace seppia::models {

bool LogprobCapture::init(int vocab, int k, int rows, int stride, std::string* error_out) {
    ring_.reset();
    pending_slots_.clear();
    vocab_ = vocab;
    k_ = k > 0 ? k : 0;
    rows_ = rows > 0 ? rows : 0;
    stride_ = stride > 0 ? stride : vocab;
    active_ = false;
    if (vocab_ <= 0 || rows_ <= 0) {
        if (error_out != nullptr) *error_out = "invalid logprobs dimensions";
        return false;
    }

    try {
        ring_ = cuda::PinnedRing<float>::create(
            static_cast<std::size_t>(rows_), static_cast<std::size_t>(stride_), -1,
            cuda::PinMode::allow_empty, os::host_pin_headroom_bytes(), "host_pin_pageable",
            error_out);
    } catch (const std::exception& e) {
        ring_.reset();
        if (error_out != nullptr && error_out->empty()) *error_out = e.what();
        return false;
    }
    if (!ring_) {
        if (error_out != nullptr && error_out->empty()) *error_out = "pinned ring allocation failed";
        return false;
    }
    pending_slots_.reserve(static_cast<std::size_t>(rows_));
    active_ = true;
    return true;
}

void LogprobCapture::capture(const float* logits_dev, cudaStream_t stream) {
    if (!active_ || logits_dev == nullptr) return;
    SEPPIA_CHECK(static_cast<int>(pending_slots_.size()) < rows_, "logprobs capture ring overflow");
    auto slot = ring_.acquire();
    const std::size_t idx = slot.slot_index();
    slot.copy_d2h_and_commit(logits_dev, static_cast<std::size_t>(vocab_), stream);
    pending_slots_.push_back(idx);
}

void LogprobCapture::drain(std::span<const int32_t> tokens,
                           const std::function<void(std::span<const TokenLogprob>)>& emit) {
    if (!active_ || pending_slots_.empty() || !emit) return;
    const std::size_t n = std::min<std::size_t>(pending_slots_.size(), tokens.size());

    stats_.clear();
    stats_.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        const std::span<const float> row = ring_.wait_slot_read(pending_slots_[j]);
        std::span<const int32_t> one(tokens.data() + j, 1);
        stats_[j] = compute_token_logprob(row.data(), vocab_, one, k_);
    }
    for (std::size_t j = n; j < pending_slots_.size(); ++j) {
        (void)ring_.wait_slot_read(pending_slots_[j]);
    }
    pending_slots_.clear();
    emit(std::span<const TokenLogprob>(stats_));
}

}  // namespace seppia::models
