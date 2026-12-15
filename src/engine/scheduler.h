#pragma once

#include "seppia/engine.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace seppia {

using Clock = std::chrono::steady_clock;

struct JobBatch {
    std::vector<int32_t> tokens;
    std::vector<TokenLogprob> logprobs;
    std::optional<std::string> failure;
    bool end = false;

    bool empty() const noexcept {
        return tokens.empty() && logprobs.empty() && !failure.has_value() && !end;
    }
};

class Job {
  public:
    Job(std::vector<int32_t>&& prompt_ids, int max_new_tokens, Sampling sampling,
        std::vector<PromptImage>&& images = {}, int checkpoint_split = 0);

    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    const std::string id;
    const std::vector<int32_t> prompt_ids;
    const std::vector<PromptImage> images;
    const int checkpoint_split;
    const int max_new_tokens;
    const Sampling sampling;
    const Clock::time_point submitted_at;

    void cancel() noexcept { cancel_.store(true, std::memory_order_release); }
    bool is_cancelled() const noexcept { return cancel_.load(std::memory_order_acquire); }
    CancelToken cancel_token() const noexcept { return CancelToken{&cancel_}; }

    std::optional<Clock::time_point> started_at() const;
    int reused_tokens() const noexcept { return reused_tokens_.load(std::memory_order_acquire); }
    GenerateStats wait_stats() const;
    JobBatch take(Clock::duration timeout);

  private:
    friend class Scheduler;

    void mark_started();
    void record_reused_tokens(int reused) noexcept {
        reused_tokens_.store(reused > 0 ? reused : 0, std::memory_order_release);
    }
    void record_stats(const GenerateStats& stats);
    void push(std::span<const int32_t> tokens, std::span<TokenLogprob> logprobs = {});
    void fail(std::string message);
    void finish();

    std::atomic<bool> cancel_{false};
    std::atomic<int> reused_tokens_{0};
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    std::deque<int32_t> tokens_;
    std::deque<TokenLogprob> logprobs_;
    std::optional<std::string> failure_;
    std::optional<Clock::time_point> started_at_;
    std::optional<GenerateStats> stats_;
    bool end_ = false;
    bool finished_ = false;
};

struct SchedulerStats {
    int waiting = 0;
    bool running = false;
    int max_queue = 0;
};

class Scheduler {
  public:
    Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    bool submit(std::shared_ptr<Job> job);
    void withdraw(const std::shared_ptr<Job>& job);
    SchedulerStats stats() const;
    void close();

  private:
    void worker_loop();
    void run_job(Job& job);

    Engine& engine_;
    const std::vector<int32_t> stop_list_;
    const std::unordered_set<int32_t> stop_set_;
    const int max_queue_;
    std::mutex close_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> waiting_;
    std::shared_ptr<Job> active_;
    bool closed_ = false;
    std::thread worker_;
};

}  // namespace seppia
