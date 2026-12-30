#include "engine/scheduler.h"

#include "core/log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <utility>

namespace seppia::engine {
namespace {

std::string random_hex32() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return std::string(buf, 32);
}

JobSpec make_simple_spec(std::vector<int32_t>&& prompt_ids, int max_new_tokens,
                         Sampling sampling) {
    JobSpec spec{};
    spec.prompt_ids = std::move(prompt_ids);
    spec.max_new_tokens = max_new_tokens;
    spec.sampling = std::move(sampling);
    return spec;
}

void invoke_wake_noexcept(Job::WakeFn fn, const std::weak_ptr<void>& ctx) noexcept {
    if (fn == nullptr) return;
    if (auto strong = ctx.lock()) fn(strong);
}

}  // namespace

Job::Job(JobSpec spec)
    : id("chatcmpl-" + random_hex32()),
      request_id(std::move(spec.request_id)),
      prefix_hash_hex(std::move(spec.prefix_hash_hex)),
      trace_id(std::move(spec.trace_id)),
      span_id(std::move(spec.span_id)),
      model_id(std::move(spec.model_id)),
      prompt_ids(std::move(spec.prompt_ids)),
      images(std::move(spec.images)),
      checkpoint_splits(spec.checkpoint_splits),
      checkpoint_split_count(std::clamp(spec.checkpoint_split_count, 0, 4)),
      tenant_ns(spec.tenant_ns),
      cache_parkable(spec.cache_parkable),
      max_new_tokens(spec.max_new_tokens),
      sampling(std::move(spec.sampling)),
      submitted_at(Clock::now()),
      cache_prompt(spec.cache_prompt),
      lora(spec.lora) {}

Job::Job(std::vector<int32_t>&& prompt_ids_in, int max_new_tokens_in, Sampling sampling_in)
    : Job(make_simple_spec(std::move(prompt_ids_in), max_new_tokens_in, std::move(sampling_in))) {}

void Job::set_wake(WakeFn fn, std::weak_ptr<void> ctx) noexcept {
    bool should_fire = false;
    WakeFn fire_fn = nullptr;
    std::weak_ptr<void> fire_ctx;
    {
        std::lock_guard lock(mu_);
        if (finished_) {
            should_fire = (fn != nullptr);
            fire_fn = fn;
            fire_ctx = std::move(ctx);
            wake_fn_ = nullptr;
            wake_ctx_.reset();
        } else {
            wake_fn_ = fn;
            wake_ctx_ = std::move(ctx);
            should_fire = wake_fn_ != nullptr && (!tokens_.empty() || !logprobs_.empty() ||
                                                  failure_.has_value() || end_ ||
                                                  prefill_done_.load(std::memory_order_acquire));
            if (should_fire) {
                fire_fn = wake_fn_;
                fire_ctx = wake_ctx_;
            }
        }
    }
    if (should_fire) invoke_wake_noexcept(fire_fn, fire_ctx);
}

void Job::clear_wake() noexcept {
    std::lock_guard lock(mu_);
    wake_fn_ = nullptr;
    wake_ctx_.reset();
}

void Job::set_completion_sentinel(std::shared_ptr<void> sentinel) {
    std::shared_ptr<void> drop;
    {
        std::lock_guard lock(mu_);
        if (finished_) {
            drop = std::move(sentinel);
        } else {
            drop = std::exchange(completion_sentinel_, std::move(sentinel));
        }
    }
    drop.reset();
}

void Job::release_completion_sentinel() noexcept {
    std::shared_ptr<void> local;
    {
        std::lock_guard lock(mu_);
        local = std::move(completion_sentinel_);
    }
    local.reset();
}

std::optional<Clock::time_point> Job::started_at() const {
    std::lock_guard lock(mu_);
    return started_at_;
}

GenerateStats Job::wait_stats() const {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return finished_; });
    if (stats_.has_value()) return *stats_;
    GenerateStats fallback{};
    fallback.prompt_tokens = static_cast<int>(prompt_ids.size());
    fallback.reused_tokens = reused_tokens_.load(std::memory_order_acquire);
    fallback.cache_created_tokens = cache_created_tokens_.load(std::memory_order_acquire);
    if (is_cancelled()) fallback.finish = FinishReason::cancelled;
    return fallback;
}

std::optional<GenerateStats> Job::try_stats() const {
    std::lock_guard lock(mu_);
    if (!finished_) return std::nullopt;
    if (stats_.has_value()) return stats_;
    GenerateStats fallback{};
    fallback.prompt_tokens = static_cast<int>(prompt_ids.size());
    fallback.reused_tokens = reused_tokens_.load(std::memory_order_acquire);
    fallback.cache_created_tokens = cache_created_tokens_.load(std::memory_order_acquire);
    if (is_cancelled()) fallback.finish = FinishReason::cancelled;
    return fallback;
}

JobBatch Job::drain_locked() {
    JobBatch batch;
    batch.tokens.assign(tokens_.begin(), tokens_.end());
    tokens_.clear();
    batch.logprobs.assign(std::make_move_iterator(logprobs_.begin()),
                          std::make_move_iterator(logprobs_.end()));
    logprobs_.clear();
    batch.failure = std::exchange(failure_, std::nullopt);
    batch.failure_status = std::exchange(failure_status_, 500);
    batch.end = std::exchange(end_, false);
    return batch;
}

JobBatch Job::take(Clock::duration timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] {
        return !tokens_.empty() || !logprobs_.empty() || failure_.has_value() || end_;
    });
    return drain_locked();
}

JobBatch Job::try_take() {
    std::lock_guard lock(mu_);
    return drain_locked();
}

void Job::mark_started() {
    std::lock_guard lock(mu_);
    started_at_ = Clock::now();
}

void Job::record_prefill_progress(int done, int total) noexcept {
    prefill_done_tokens_.store(done > 0 ? done : 0, std::memory_order_release);
    prefill_total_tokens_.store(total > 0 ? total : 0, std::memory_order_release);
}

void Job::record_prefill(int reused, int created) {
    reused_tokens_.store(reused > 0 ? reused : 0, std::memory_order_release);
    cache_created_tokens_.store(created > 0 ? created : 0, std::memory_order_release);
    const int prompt_n = static_cast<int>(prompt_ids.size());
    const int to_prefill = std::max(0, prompt_n - std::max(0, reused));
    prefill_total_tokens_.store(to_prefill, std::memory_order_release);
    prefill_done_tokens_.store(to_prefill, std::memory_order_release);
    prefill_done_.store(true, std::memory_order_release);
    WakeFn wake_fn = nullptr;
    std::weak_ptr<void> wake_ctx;
    {
        std::lock_guard lock(mu_);
        wake_fn = wake_fn_;
        wake_ctx = wake_ctx_;
    }
    cv_.notify_all();
    invoke_wake_noexcept(wake_fn, wake_ctx);
}

void Job::record_generated(int count) noexcept {
    generated_tokens_.store(count > 0 ? count : 0, std::memory_order_release);
}

void Job::record_stats(const GenerateStats& stats) {
    std::lock_guard lock(mu_);
    stats_ = stats;
    reused_tokens_.store(stats.reused_tokens > 0 ? stats.reused_tokens : 0,
                         std::memory_order_release);
    cache_created_tokens_.store(stats.cache_created_tokens > 0 ? stats.cache_created_tokens : 0,
                                std::memory_order_release);
}

void Job::push(std::span<const int32_t> tokens, std::span<TokenLogprob> logprobs) {
    (void)push_bounded(tokens, logprobs);
}

bool Job::push_bounded(std::span<const int32_t> tokens, std::span<TokenLogprob> logprobs) {
    if (tokens.empty() && logprobs.empty()) return true;
    WakeFn wake_fn = nullptr;
    std::weak_ptr<void> wake_ctx;
    bool overflow = false;
    {
        std::lock_guard lock(mu_);
        if (tokens_.size() + tokens.size() > k_max_buffered_tokens ||
            logprobs_.size() + logprobs.size() > k_max_buffered_tokens) {
            overflow = true;
            cancel(CancelReason::client_disconnect);
            if (!failure_.has_value()) failure_ = "slow_loris_cancel";
        } else {
            if (!first_token_at_.has_value() && !tokens.empty()) {
                first_token_at_ = Clock::now();
            }
            tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
            logprobs_.insert(logprobs_.end(), std::make_move_iterator(logprobs.begin()),
                             std::make_move_iterator(logprobs.end()));
        }
        wake_fn = wake_fn_;
        wake_ctx = wake_ctx_;
    }
    cv_.notify_all();
    invoke_wake_noexcept(wake_fn, wake_ctx);
    return !overflow;
}

void Job::fail(std::string message, int status) {
    WakeFn wake_fn = nullptr;
    std::weak_ptr<void> wake_ctx;
    {
        std::lock_guard lock(mu_);
        failure_ = std::move(message);
        failure_status_ = status;
        wake_fn = wake_fn_;
        wake_ctx = wake_ctx_;
    }
    cv_.notify_all();
    invoke_wake_noexcept(wake_fn, wake_ctx);
}

void Job::finish() {
    WakeFn wake_fn = nullptr;
    std::weak_ptr<void> wake_ctx;
    {
        std::lock_guard lock(mu_);
        end_ = true;
        finished_ = true;
        wake_fn = std::exchange(wake_fn_, nullptr);
        wake_ctx = std::move(wake_ctx_);
    }
    cv_.notify_all();
    invoke_wake_noexcept(wake_fn, wake_ctx);
}

JobSnapshot Job::snapshot(bool is_active, Clock::time_point now) const {
    JobSnapshot s{};
    s.job_id = id;
    s.request_id = request_id;
    s.trace_id = trace_id;
    s.model_id = model_id;
    s.prompt_tokens = static_cast<int>(prompt_ids.size());
    s.reused_tokens = reused_tokens_.load(std::memory_order_acquire);
    s.prefill_done = prefill_done_tokens_.load(std::memory_order_acquire);
    s.prefill_total = prefill_total_tokens_.load(std::memory_order_acquire);
    s.generated_tokens = generated_tokens_.load(std::memory_order_acquire);
    s.cancel_requested = is_cancelled();
    s.elapsed_s = std::max(0.0, std::chrono::duration<double>(now - submitted_at).count());

    std::optional<Clock::time_point> started;
    std::optional<Clock::time_point> first_tok;
    {
        std::lock_guard lock(mu_);
        started = started_at_;
        first_tok = first_token_at_;
    }
    if (!is_active) {
        s.phase = "queued";
        s.queue_wait_s = s.elapsed_s;
    } else {
        s.queue_wait_s = started.has_value()
                             ? std::max(0.0, std::chrono::duration<double>(*started - submitted_at).count())
                             : 0.0;
        s.phase = prefill_done_.load(std::memory_order_acquire) ? "decode" : "prefill";
        if (first_tok.has_value() && s.generated_tokens > 1) {
            const double dec_s =
                std::max(1e-6, std::chrono::duration<double>(now - *first_tok).count());
            s.tok_s = static_cast<double>(s.generated_tokens - 1) / dec_s;
        }
    }
    return s;
}

Scheduler::Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue)
    : engine_(engine),
      stop_list_(std::move(stop_ids)),
      stop_set_(stop_list_.begin(), stop_list_.end()),
      max_slots_(std::clamp(engine.max_batch_slots(), 1, 64)),
      max_queue_(std::max(0, max_queue)) {
    workers_.reserve(static_cast<std::size_t>(max_slots_));
    try {
        for (int i = 0; i < max_slots_; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    } catch (...) {
        close();
        throw;
    }
}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
    if (!job) return false;
    {
        std::lock_guard lock(mu_);
        const int cap = max_queue_.load(std::memory_order_acquire);
        const int in_flight =
            static_cast<int>(waiting_.size()) + static_cast<int>(active_.size());
        if (closed_ || in_flight >= max_slots_ + cap) return false;
        waiting_.push_back(std::move(job));
    }
    cv_.notify_one();
    return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job, CancelReason reason) {
    if (!job) return;
    job->cancel(reason);
    bool removed = false;
    {
        std::lock_guard lock(mu_);
        auto it = std::find(waiting_.begin(), waiting_.end(), job);
        if (it != waiting_.end()) {
            waiting_.erase(it);
            removed = true;
        }
    }
    if (removed) {
        job->finish();
        job->release_completion_sentinel();
    }
}

bool Scheduler::cancel_by_id(std::string_view id, CancelReason reason) {
    if (id.empty()) return false;
    std::shared_ptr<Job> removed_queued;
    std::shared_ptr<Job> matched_active;
    {
        std::lock_guard lock(mu_);
        for (const auto& j : active_) {
            if (j && (j->id == id || (!j->request_id.empty() && j->request_id == id))) {
                matched_active = j;
                break;
            }
        }
        if (!matched_active) {
            for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
                if ((*it)->id == id) {
                    removed_queued = *it;
                    waiting_.erase(it);
                    break;
                }
            }
            if (!removed_queued) {
                for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
                    if (!(*it)->request_id.empty() && (*it)->request_id == id) {
                        removed_queued = *it;
                        waiting_.erase(it);
                        break;
                    }
                }
            }
        }
    }
    if (matched_active) {
        matched_active->cancel(reason);
        return true;
    }
    if (removed_queued) {
        removed_queued->cancel(reason);
        try {
            removed_queued->fail("request cancelled by admin");
        } catch (...) {
        }
        removed_queued->finish();
        removed_queued->release_completion_sentinel();
        return true;
    }
    return false;
}

std::vector<JobSnapshot> Scheduler::in_flight() const {
    std::vector<std::shared_ptr<Job>> active_copy;
    std::vector<std::shared_ptr<Job>> waiting_copy;
    {
        std::lock_guard lock(mu_);
        active_copy = active_;
        waiting_copy.assign(waiting_.begin(), waiting_.end());
    }
    const Clock::time_point now = Clock::now();
    std::vector<JobSnapshot> out;
    out.reserve(active_copy.size() + waiting_copy.size());
    for (const auto& j : active_copy) {
        if (j) out.push_back(j->snapshot(true, now));
    }
    for (const auto& j : waiting_copy) {
        if (j) out.push_back(j->snapshot(false, now));
    }
    return out;
}

void Scheduler::set_max_queue(int max_queue) noexcept {
    max_queue_.store(std::max(0, max_queue), std::memory_order_release);
}

SchedulerStats Scheduler::stats() const {
    std::lock_guard lock(mu_);
    return SchedulerStats{
        static_cast<int>(waiting_.size()),
        static_cast<int>(active_.size()),
        max_queue_.load(std::memory_order_acquire),
    };
}

void Scheduler::close() {
    std::lock_guard close_lock(close_mu_);
    std::deque<std::shared_ptr<Job>> drained;
    {
        std::lock_guard lock(mu_);
        closed_ = true;
        drained.swap(waiting_);
        for (auto& job : active_) {
            if (job) job->cancel(CancelReason::shutdown);
        }
    }
    for (auto& job : drained) {
        job->cancel(CancelReason::shutdown);
        try {
            job->fail("server shutting down");
        } catch (...) {
        }
        job->finish();
        job->release_completion_sentinel();
    }
    cv_.notify_all();
    for (std::thread& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void Scheduler::worker_loop() {
    try {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
                if (closed_) return;
                job = waiting_.front();
                waiting_.pop_front();
                active_.push_back(job);
            }
            try {
                run_job(*job);
            } catch (const std::exception& e) {
                if (!log::is_zdr()) {
                    log::error(std::string("scheduler worker exception: ") + e.what());
                }
                job->fail(std::string("generation failed: ") + e.what());
            } catch (...) {
                if (!log::is_zdr()) log::error("scheduler worker exception: unknown");
                job->fail("generation failed: unknown exception");
            }
            {
                std::lock_guard lock(mu_);
                auto it = std::find(active_.begin(), active_.end(), job);
                if (it != active_.end()) active_.erase(it);
            }
            job->finish();
            job->release_completion_sentinel();
        }
    } catch (const std::exception& e) {
        if (!log::is_zdr()) log::error(std::string("scheduler fatal worker error: ") + e.what());
    } catch (...) {
        if (!log::is_zdr()) log::error("scheduler fatal worker error: unknown");
    }
}

void Scheduler::run_job(Job& job) {
    log::Scope log_ctx(log::Fields{
        .request_id = job.request_id,
        .trace_id = job.trace_id,
        .span_id = job.span_id,
        .model = job.model_id,
    });
    if (job.is_cancelled()) return;
    job.mark_started();
    const double queue_wait_s =
        std::chrono::duration<double>(job.started_at().value_or(Clock::now()) - job.submitted_at)
            .count();

    {
        char started[128];
        std::snprintf(started, sizeof(started), "id=%s prompt=%zu", job.id.c_str(),
                      job.prompt_ids.size());
        log::emit("start", started);
    }

    struct JobTokenStream final : TokenStream {
        Job& job;
        const std::unordered_set<int32_t>& stop_set;
        const bool want_lp;
        int emitted = 0;
        std::vector<int32_t> batch;
        std::vector<TokenLogprob> lp_batch;
        std::vector<TokenLogprob> pending_lp;
        std::size_t lp_idx = 0;
        std::chrono::steady_clock::time_point last_report = std::chrono::steady_clock::now();

        JobTokenStream(Job& j, const std::unordered_set<int32_t>& stops)
            : job(j), stop_set(stops), want_lp(j.sampling.logprobs) {
            batch.reserve(16);
            if (want_lp) lp_batch.reserve(16);
        }

        void on_prefill(int reused, int created) override {
            job.record_prefill(reused, created);
            char done[128];
            std::snprintf(done, sizeof(done), "id=%s reused=%d created=%d", job.id.c_str(), reused,
                          created);
            log::progress("prefilled", done);
        }

        void on_prefill_progress(int done, int total) override {
            job.record_prefill_progress(done, total);
        }

        void on_token_logprobs(std::span<const TokenLogprob> rows) override {
            if (want_lp) pending_lp.insert(pending_lp.end(), rows.begin(), rows.end());
        }

        bool on_tokens(std::span<const int32_t> tokens) override {
            batch.clear();
            lp_batch.clear();
            if (tokens.size() > batch.capacity()) batch.reserve(tokens.size());
            if (want_lp && tokens.size() > lp_batch.capacity()) lp_batch.reserve(tokens.size());
            bool keep_going = true;
            for (int32_t tok : tokens) {
                if (job.is_cancelled()) {
                    keep_going = false;
                    break;
                }
                batch.push_back(tok);
                ++emitted;
                const bool is_stop = stop_set.contains(tok);
                const bool have_lp =
                    want_lp && lp_idx < pending_lp.size() && pending_lp[lp_idx].token_id == tok;
                if (is_stop) {
                    if (have_lp) ++lp_idx;
                    keep_going = false;
                    break;
                }
                if (have_lp) {
                    lp_batch.push_back(std::move(pending_lp[lp_idx]));
                    ++lp_idx;
                }
                if (emitted >= job.max_new_tokens || job.is_cancelled()) {
                    keep_going = false;
                    break;
                }
            }
            job.record_generated(emitted);
            if (!batch.empty() && keep_going) {
                const auto now = std::chrono::steady_clock::now();
                if (now - last_report >= std::chrono::milliseconds(200)) {
                    last_report = now;
                    char progress[96];
                    std::snprintf(progress, sizeof(progress), "id=%s generated=%d", job.id.c_str(),
                                  emitted);
                    log::progress("decode", progress);
                }
            }
            if (want_lp) {
                if (keep_going) {
                    pending_lp.erase(pending_lp.begin(),
                                     pending_lp.begin() + static_cast<std::ptrdiff_t>(lp_idx));
                } else {
                    pending_lp.clear();
                }
                lp_idx = 0;
            }
            if (!batch.empty() && job.sampling.constraint != nullptr) {
                job.sampling.constraint->commit();
            }
            if (!job.push_bounded(batch, lp_batch)) {
                keep_going = false;
            }
            return keep_going;
        }
    } stream(job, stop_set_);

    try {
        const Prompt prompt{job.prompt_ids, job.images, job.checkpoint_splits,
                            job.checkpoint_split_count, job.tenant_ns, job.cache_parkable,
                            job.cache_prompt, job.lora};
        GenerateStats st = engine_.generate(prompt, job.max_new_tokens, job.sampling, stop_list_,
                                            stream, job.cancel_token());
        st.queue_wait_s = queue_wait_s;
        job.record_stats(st);
        char fields[256];
        const int safe_prompt = std::max(0, st.prompt_tokens);
        const int safe_reused = std::clamp(st.reused_tokens, 0, safe_prompt);
        std::snprintf(fields, sizeof(fields),
                      "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d prefill_s=%.3f decode_s=%.3f",
                      job.id.c_str(),
                      static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
                      safe_reused, safe_prompt - safe_reused, st.generated_tokens,
                      st.prefill_s, st.decode_s);
        log::emit("request", fields);
    } catch (const std::invalid_argument& e) {
        log::warn(std::string("invalid generation request: ") + e.what());
        job.fail(e.what(), 400);
    } catch (const std::exception& e) {
        log::error(std::string("generation failed: ") + e.what());
        job.fail(std::string("generation failed: ") + e.what(), 500);
    } catch (...) {
        log::error("generation failed: unknown exception");
        job.fail("generation failed: unknown exception", 500);
    }
}

}  // namespace seppia::engine
