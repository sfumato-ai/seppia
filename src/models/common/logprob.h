#pragma once

#include "seppia/engine.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(SEPPIA_HAS_CUDA)
#include "cuda/pinned_ring.h"

#include <cuda_runtime.h>
#endif

namespace seppia::models {

inline TokenLogprob compute_token_logprob(const float* row, int vocab,
                                          std::span<const int32_t> tokens, int k) {
    TokenLogprob out;
    if (row == nullptr || vocab <= 0 || tokens.empty()) return out;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    float m = neg_inf;
    for (int i = 0; i < vocab; ++i) {
        const float v = row[i];
        if (std::isfinite(v) && v > m) m = v;
    }
    if (!std::isfinite(m)) return out;
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const float v = row[i];
        if (std::isfinite(v)) sum += std::exp(static_cast<double>(v) - static_cast<double>(m));
    }
    const float lse = m + static_cast<float>(std::log(sum));

    if (k > 0) {
        using Item = std::pair<float, int>;
        struct WorstFirst {
            bool operator()(const Item& a, const Item& b) const noexcept {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            }
        };
        std::priority_queue<Item, std::vector<Item>, WorstFirst> heap;
        for (int i = 0; i < vocab; ++i) {
            const float v = row[i];
            if (!std::isfinite(v)) continue;
            if (static_cast<int>(heap.size()) < k) {
                heap.emplace(v, i);
            } else if (v > heap.top().first) {
                heap.pop();
                heap.emplace(v, i);
            }
        }
        std::vector<Item> top;
        top.reserve(heap.size());
        while (!heap.empty()) {
            top.push_back(heap.top());
            heap.pop();
        }
        std::sort(top.begin(), top.end(), [](const Item& a, const Item& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        out.top.reserve(top.size());
        for (const Item& it : top) {
            out.top.push_back(TokenLogprob::Alt{it.second, it.first - lse});
        }
    }

    const int32_t chosen = tokens.front();
    if (chosen >= 0 && chosen < vocab && std::isfinite(row[chosen])) {
        out.token_id = chosen;
        out.logprob = row[chosen] - lse;
    }
    return out;
}

#if defined(SEPPIA_HAS_CUDA)

class LogprobCapture {
  public:
    LogprobCapture() = default;
    ~LogprobCapture() noexcept = default;

    LogprobCapture(const LogprobCapture&) = delete;
    LogprobCapture& operator=(const LogprobCapture&) = delete;

    bool active() const noexcept { return active_; }

    bool init(int vocab, int k, int rows, int stride, std::string* error_out = nullptr);

    void capture(const float* logits_dev, cudaStream_t stream);

    std::span<const TokenLogprob> drain(std::span<const int32_t> tokens);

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

#endif

}  // namespace seppia::models
