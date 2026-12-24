#include "models/qwen4/tp_agree.h"

#include "core/check.h"

namespace seppia::models::qwen4 {

void TpAgree::publish(std::uint64_t value) {
    {
        std::lock_guard lk(mu_);
        for (int r = 1; r < ranks_; ++r) queues_[static_cast<std::size_t>(r)].push_back(value);
    }
    cv_.notify_all();
}

std::uint64_t TpAgree::follow(int rank) {
    SEPPIA_CHECK(rank > 0 && rank < ranks_, "TpAgree: bad follower");
    std::unique_lock lk(mu_);
    auto& q = queues_[static_cast<std::size_t>(rank)];
    cv_.wait(lk, [&] { return aborted_ || !q.empty(); });
    if (aborted_) throw TpAborted();
    const std::uint64_t v = q.front();
    q.pop_front();
    return v;
}

void TpAgree::abort() noexcept {
    {
        std::lock_guard lk(mu_);
        aborted_ = true;
    }
    cv_.notify_all();
}

void TpAgree::clear() noexcept {
    std::lock_guard lk(mu_);
    for (auto& q : queues_) q.clear();
    aborted_ = false;
}

}  // namespace seppia::models::qwen4
