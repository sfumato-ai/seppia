#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stdexcept>

namespace seppia::models::qwen4 {

inline constexpr int k_tp_max_ranks = 4;

// race: thrown on a rank that was waiting for a peer that has already failed.
class TpAborted : public std::runtime_error {
  public:
    TpAborted() : std::runtime_error("qwen4 tp: aborted because another rank failed") {}
};

// race: rank 0 publishes every host-side decision (cancel, callbacks, timings) in program order
// and each peer consumes the same sequence, so all ranks take identical control flow and issue
// identical collectives. abort() wakes every follower with TpAborted; clear() re-arms the channel.
class TpAgree {
  public:
    explicit TpAgree(int ranks = 1) noexcept
        : ranks_(ranks < 1 ? 1 : (ranks < k_tp_max_ranks ? ranks : k_tp_max_ranks)) {}
    void publish(std::uint64_t value);
    std::uint64_t follow(int rank);
    void abort() noexcept;
    void clear() noexcept;

  private:
    int ranks_ = 1;
    bool aborted_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::array<std::deque<std::uint64_t>, k_tp_max_ranks> queues_{};
};

}  // namespace seppia::models::qwen4
