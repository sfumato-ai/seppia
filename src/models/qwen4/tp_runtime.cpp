#include "models/qwen4/tp_runtime.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::int64_t k_comm_max_elems = std::int64_t{1} << 20;

std::uint64_t hash_tokens(std::span<const int32_t> t, std::uint64_t seed = 0) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL ^ seed ^ t.size();
    for (const int32_t v : t) {
        h ^= static_cast<std::uint32_t>(v);
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::uint64_t round_key(int pos, int rows) noexcept {
    const std::uint64_t key =
        (static_cast<std::uint64_t>(pos) << 20) ^ static_cast<std::uint64_t>(rows);
    return hash_tokens({}, key);
}

// race: the request's TokenConstraint is one stateful host object; only rank 0 may touch it.
// LeadConstraint forwards to it and publishes every query result through TpAgree; each peer's
// FollowConstraint replays those results in the same program order and ignores mutations.
class LeadConstraint final : public TokenConstraint {
  public:
    LeadConstraint(std::shared_ptr<TokenConstraint> inner, TpAgree& agree)
        : inner_(std::move(inner)), agree_(agree) {}

    bool is_active() const noexcept override { return put(inner_->is_active()); }
    bool may_activate_mid_round() const noexcept override {
        return put(inner_->may_activate_mid_round());
    }
    bool may_activate_within(int tokens) const noexcept override {
        return put(inner_->may_activate_within(tokens));
    }
    int remaining_before_forced_close() const noexcept override {
        return put_int(inner_->remaining_before_forced_close());
    }
    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        const std::span<const int32_t> t = inner_->pending_forced_tokens();
        agree_.publish(t.size());
        for (const int32_t v : t) agree_.publish(static_cast<std::uint32_t>(v));
        return t;
    }
    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        const bool ok = put(inner_->fill_bitmask(dst_words, word_count));
        if (ok) {
            for (int i = 0; i < word_count; i += 2) {
                const std::uint64_t hi = i + 1 < word_count ? dst_words[i + 1] : 0U;
                agree_.publish((hi << 32) | dst_words[i]);
            }
        }
        return ok;
    }
    bool try_accept(int32_t token) override { return put(inner_->try_accept(token)); }
    void accept(int32_t token) override { inner_->accept(token); }
    int checkpoint() const override { return put_int(inner_->checkpoint()); }
    void rollback_to(int mark) override { inner_->rollback_to(mark); }
    void commit() override { inner_->commit(); }

  private:
    bool put(bool v) const {
        agree_.publish(v ? 1U : 0U);
        return v;
    }
    int put_int(int v) const {
        agree_.publish(static_cast<std::uint32_t>(v));
        return v;
    }

    std::shared_ptr<TokenConstraint> inner_;
    TpAgree& agree_;
};

class FollowConstraint final : public TokenConstraint {
  public:
    FollowConstraint(TpAgree& agree, int rank) : agree_(agree), rank_(rank) {}

    bool is_active() const noexcept override { return get_or(0) != 0; }
    bool may_activate_mid_round() const noexcept override { return get_or(0) != 0; }
    bool may_activate_within(int) const noexcept override { return get_or(0) != 0; }
    int remaining_before_forced_close() const noexcept override {
        return static_cast<int>(static_cast<std::uint32_t>(get_or(0xFFFFFFFFULL)));
    }
    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        forced_.resize(static_cast<std::size_t>(get_or(0)));
        for (int32_t& v : forced_) v = static_cast<int32_t>(static_cast<std::uint32_t>(get_or(0)));
        return forced_;
    }
    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        const bool ok = get() != 0;
        if (ok) {
            for (int i = 0; i < word_count; i += 2) {
                const std::uint64_t w = get();
                dst_words[i] = static_cast<uint32_t>(w);
                if (i + 1 < word_count) dst_words[i + 1] = static_cast<uint32_t>(w >> 32);
            }
        }
        return ok;
    }
    bool try_accept(int32_t) override { return get() != 0; }
    void accept(int32_t) override {}
    int checkpoint() const override { return get_int(); }
    void rollback_to(int) override {}

  private:
    std::uint64_t get() const { return agree_.follow(rank_); }
    int get_int() const { return static_cast<int>(static_cast<std::uint32_t>(get())); }
    // race: noexcept overrides cannot throw TpAborted; they return an inert value and the peer
    // unwinds at its next throwing agree point.
    std::uint64_t get_or(std::uint64_t inert) const noexcept {
        try {
            return get();
        } catch (...) {
            return inert;
        }
    }

    TpAgree& agree_;
    int rank_;
    mutable std::vector<int32_t> forced_;
};

std::string join_devices(const std::vector<int>& devices) {
    std::string out;
    for (int d : devices) out += (out.empty() ? "" : ",") + std::to_string(d);
    return out;
}

}  // namespace

TpWorker::TpWorker(int device) : device_(device), thread_([this] { loop(); }) {}

TpWorker::~TpWorker() noexcept {
    {
        std::lock_guard lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void TpWorker::post(std::function<void()> job) {
    {
        std::lock_guard lk(mu_);
        jobs_.push_back(std::move(job));
        ++pending_;
    }
    cv_.notify_all();
}

void TpWorker::wait() {
    std::unique_lock lk(mu_);
    cv_.wait(lk, [&] { return pending_ == 0; });
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

void TpWorker::loop() {
    if (cudaSetDevice(device_) != cudaSuccess) (void)cudaGetLastError();
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        try {
            job();
        } catch (...) {
            std::lock_guard lk(mu_);
            if (!error_) error_ = std::current_exception();
        }
        {
            std::lock_guard lk(mu_);
            --pending_;
        }
        cv_.notify_all();
    }
}

void TpRuntime::join_peers(std::exception_ptr lead_error) {
    std::exception_ptr peer_error;
    for (auto& w : workers_) {
        try {
            w->wait();
        } catch (...) {
            if (!peer_error) peer_error = std::current_exception();
        }
    }
    if (!lead_error && !peer_error) return;
    recover_after_failure();
    auto is_abort = [](const std::exception_ptr& e) {
        try {
            std::rethrow_exception(e);
        } catch (const TpAborted&) {
            return true;
        } catch (...) {
            return false;
        }
    };
    if (lead_error && (!peer_error || !is_abort(lead_error))) std::rethrow_exception(lead_error);
    std::rethrow_exception(peer_error);
}

void TpRuntime::poison() noexcept {
    aborted_.store(true, std::memory_order_release);
    agree_.abort();
    for (NestedQueue& q : nested_) {
        { std::lock_guard lk(q.mu); }
        q.cv.notify_all();
    }
}

void TpRuntime::recover_after_failure() {
    using clock = std::chrono::steady_clock;
    // race: a rank may still spin in a collective its peer never issued; the all-reduce traps
    // after its timeout, so waiting past that bound tells a drained group from a lost one.
    const auto deadline = clock::now() + std::chrono::seconds(30);
    std::string lost;
    for (std::size_t r = 0; r < ranks_.size() && lost.empty(); ++r) {
        cuda::NothrowDeviceGuard guard(devices_[r]);
        cudaError_t err = cudaErrorNotReady;
        while ((err = cudaStreamQuery(ranks_[r]->stream())) == cudaErrorNotReady) {
            if (clock::now() > deadline) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            lost = "rank " + std::to_string(r) + " (device " + std::to_string(devices_[r]) +
                   "): " + cudaGetErrorString(err);
        }
    }
    if (!lost.empty()) {
        log::error("qwen4 tp: collective state lost after a failed call, " + lost +
                   "; aborting so a supervisor can restart the server");
        std::abort();
    }
    group_.clear_state();
    agree_.clear();
    for (NestedQueue& q : nested_) {
        std::lock_guard lk(q.mu);
        q.items.clear();
        q.sent = 0;
        q.done = 0;
    }
    aborted_.store(false, std::memory_order_release);
}

void TpRuntime::end_callback(bool go, std::uint64_t tokens_hash) {
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        NestedQueue& q = nested_[r];
        {
            std::lock_guard lk(q.mu);
            q.items.push_back(NestedItem{{}, go, tokens_hash});
        }
        q.cv.notify_all();
    }
}

bool TpRuntime::follow_callback(int rank, std::uint64_t tokens_hash) {
    NestedQueue& q = nested_[static_cast<std::size_t>(rank)];
    for (;;) {
        NestedItem item;
        {
            std::unique_lock lk(q.mu);
            q.cv.wait(lk, [&] {
                return aborted_.load(std::memory_order_acquire) || !q.items.empty();
            });
            if (aborted_.load(std::memory_order_acquire)) throw TpAborted();
            item = std::move(q.items.front());
            q.items.pop_front();
        }
        if (item.op) {
            item.op(*ranks_[static_cast<std::size_t>(rank)], rank);
            {
                std::lock_guard lk(q.mu);
                ++q.done;
            }
            q.cv.notify_all();
            continue;
        }
        if (item.tokens_hash != tokens_hash) {
            // race: diverged token streams would feed mismatched partial sums into every later
            // all-reduce; rank 0 is already past this point, so stop instead of hanging.
            log::error("qwen4 tp: rank " + std::to_string(rank) +
                       " token stream diverged from rank 0; aborting");
            std::abort();
        }
        return item.go;
    }
}

void TpRuntime::wait_nested_done() {
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        NestedQueue& q = nested_[r];
        std::unique_lock lk(q.mu);
        q.cv.wait(lk, [&] { return aborted_.load(std::memory_order_acquire) || q.done >= q.sent; });
        if (aborted_.load(std::memory_order_acquire)) throw TpAborted();
    }
}

template <class Fn>
auto TpRuntime::on_all_nestable(Fn fn) {
    using R = std::invoke_result_t<Fn&, Qwen4Runtime&, int>;
    if (lead_depth_ == 0) return on_all(fn);
    SEPPIA_CHECK(callback_depth_ > 0,
                 "qwen4 tp: runtime call from rank 0 work that peers cannot replay");
    const std::size_t n = ranks_.size();
    using Out = std::conditional_t<std::is_void_v<R>, int, std::vector<std::optional<R>>>;
    auto out = std::make_shared<Out>();
    if constexpr (!std::is_void_v<R>) out->resize(n);
    for (std::size_t r = 1; r < n; ++r) {
        NestedQueue& q = nested_[r];
        {
            std::lock_guard lk(q.mu);
            q.items.push_back(NestedItem{[fn, out](Qwen4Runtime& rt, int rank) mutable {
                if constexpr (std::is_void_v<R>) {
                    fn(rt, rank);
                } else {
                    (*out)[static_cast<std::size_t>(rank)].emplace(fn(rt, rank));
                }
            }});
            ++q.sent;
        }
        q.cv.notify_all();
    }
    {
        cuda::DeviceGuard guard(devices_.front());
        if constexpr (std::is_void_v<R>) {
            fn(*ranks_.front(), 0);
        } else {
            out->front().emplace(fn(*ranks_.front(), 0));
        }
    }
    wait_nested_done();
    if constexpr (!std::is_void_v<R>) return std::move(*out);
}

template <class Fn>
auto TpRuntime::on_all(Fn&& fn) {
    using R = std::invoke_result_t<Fn&, Qwen4Runtime&, int>;
    SEPPIA_CHECK(lead_depth_ == 0, "qwen4 tp: runtime call nested in a rank 0 callback");
    fence_peers_on_lead();
    const int n = static_cast<int>(ranks_.size());
    using Out = std::conditional_t<std::is_void_v<R>, int, std::vector<std::optional<R>>>;
    Out out{};
    if constexpr (!std::is_void_v<R>) out.resize(static_cast<std::size_t>(n));
    auto run = [&](int r) {
        Qwen4Runtime& rt = *ranks_[static_cast<std::size_t>(r)];
        if constexpr (std::is_void_v<R>) {
            fn(rt, r);
        } else {
            out[static_cast<std::size_t>(r)].emplace(fn(rt, r));
        }
    };
    for (int r = 1; r < n; ++r) {
        workers_[static_cast<std::size_t>(r - 1)]->post([this, r, &run] {
            try {
                run(r);
            } catch (...) {
                poison();
                throw;
            }
        });
    }
    std::exception_ptr err;
    try {
        cuda::DeviceGuard guard(devices_.front());
        DepthScope lead(lead_depth_);
        run(0);
    } catch (...) {
        err = std::current_exception();
        poison();
    }
    join_peers(err);
    if constexpr (!std::is_void_v<R>) return out;
}

TpRuntime::TpRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : devices_(cfg.tp_devices), agree_(static_cast<int>(cfg.tp_devices.size())) {
    const int n = static_cast<int>(devices_.size());
    SEPPIA_CHECK(n >= 2 && n <= kernels::comm::k_max_ranks,
                 "qwen4 tp: need 2..4 devices, got " + std::to_string(n));
    SEPPIA_CHECK(!edit_plan.is_active(), "qwen4 tp: steering is not supported");
    const std::unordered_set<int> distinct(devices_.begin(), devices_.end());
    SEPPIA_CHECK(distinct.size() == devices_.size(),
                 "qwen4 tp: every rank needs its own GPU, got " + join_devices(devices_));
    ranks_.resize(static_cast<std::size_t>(n));
    for (int r = 1; r < n; ++r) {
        workers_.push_back(std::make_unique<TpWorker>(devices_[static_cast<std::size_t>(r)]));
    }
    auto make_rank = [&](int r) {
        RuntimeConfig rc = cfg;
        rc.tp_rank = r;
        rc.tp_ranks = n;
        rc.vision_mode = gpu::VisionMode::off;
        ranks_[static_cast<std::size_t>(r)] = std::make_unique<Qwen4Runtime>(rc, edit::Plan{});
    };
    for (int r = 1; r < n; ++r) {
        workers_[static_cast<std::size_t>(r - 1)]->post([&make_rank, r] { make_rank(r); });
    }
    std::exception_ptr err;
    try {
        cuda::DeviceGuard guard(devices_.front());
        make_rank(0);
    } catch (...) {
        err = std::current_exception();
    }
    join_peers(err);

    group_ = gpu::PeerGroup::create(devices_, k_comm_max_elems);
    peer_drafters_.assign(static_cast<std::size_t>(n), nullptr);
    for (int r = 0; r < n; ++r) {
        cuda::DeviceGuard guard(devices_[static_cast<std::size_t>(r)]);
        auto& rt = *ranks_[static_cast<std::size_t>(r)];
        rt.bind_tp(TpBinding{.view = &group_.view(r),
                             .agree = &agree_,
                             .rank = r,
                             .ranks = n,
                             .experts = rt.tp_split()->shard.experts,
                             .vocab = rt.tp_split()->shard.vocab,
                             .attn_cols = tp_col_spans(rt.tp_split()->shard.attn_o_cols),
                             .gdn_cols = tp_col_spans(rt.tp_split()->shard.gdn_out_cols)});
    }
    {
        cuda::DeviceGuard guard(devices_.front());
        for (int r = 1; r < n; ++r) lead_ready_.push_back(cuda::Event::create());
        transfer_done_ = cuda::Event::create(cudaEventDisableTiming);
    }
    for (int r = 1; r < n; ++r) {
        cuda::DeviceGuard guard(devices_[static_cast<std::size_t>(r)]);
        peer_ready_.push_back(cuda::Event::create(cudaEventDisableTiming));
        ranks_[static_cast<std::size_t>(r)]->grant_kv_peer_access(devices_.front());
    }
    log::info("qwen4 tp: ranks=" + std::to_string(n) + " devices=" + join_devices(devices_) +
              " links: " + gpu::describe_peer_links(devices_));
}

TpRuntime::~TpRuntime() noexcept {
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        if (!ranks_[r]) continue;
        cuda::NothrowDeviceGuard guard(devices_[r]);
        cuda::drain_teardown(ranks_[r]->stream());
    }
}

draft::Drafter* TpRuntime::peer_drafter(int rank, draft::Drafter* lead_drafter) const {
    if (lead_drafter == nullptr) return nullptr;
    draft::Drafter* d = peer_drafters_[static_cast<std::size_t>(rank)];
    SEPPIA_CHECK(d != nullptr, "qwen4 tp: peer drafter not bound");
    return d;
}

void TpRuntime::note_alias(const void* lead_ptr, int rank, const void* rank_ptr) {
    if (lead_ptr == nullptr) return;
    std::lock_guard lk(alias_mu_);
    for (auto& a : buffer_alias_) {
        if (a[0] == lead_ptr) {
            a[static_cast<std::size_t>(rank)] = rank_ptr;
            return;
        }
    }
    std::array<const void*, kernels::comm::k_max_ranks> a{};
    a[0] = lead_ptr;
    a[static_cast<std::size_t>(rank)] = rank_ptr;
    buffer_alias_.push_back(a);
}

const void* TpRuntime::peer_alias(int rank, const void* lead_ptr) const {
    if (lead_ptr == nullptr) return nullptr;
    std::lock_guard lk(alias_mu_);
    for (const auto& a : buffer_alias_) {
        if (a[0] == lead_ptr) return a[static_cast<std::size_t>(rank)];
    }
    SEPPIA_CHECK(false, "qwen4 tp: no peer buffer for the lead device buffer");
    return nullptr;
}

const float* TpRuntime::peer_logits(int rank, const float* lead_logits) const {
    return static_cast<const float*>(peer_alias(rank, lead_logits));
}

void TpRuntime::fence_peers_on_lead() {
    if (lead_ready_.size() + 1 != ranks_.size()) return;
    cuda::DeviceGuard guard(devices_.front());
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        cuda::Event& ev = lead_ready_[r - 1];
        ev.record(lead().stream());
        CUDA_CHECK(cudaStreamWaitEvent(ranks_[r]->stream(), ev.get(), 0));
    }
}

void TpRuntime::prepare_page_transfer(Stream stream, std::optional<SlotRef> state_slot) {
    on_all_nestable([stream, state_slot](Qwen4Runtime& rt, int r) {
        rt.prepare_page_transfer(r == 0 ? stream : rt.stream(), state_slot);
    });
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        cuda::DeviceGuard guard(devices_[r]);
        peer_ready_[r - 1].record(ranks_[r]->stream());
        CUDA_CHECK(cudaStreamWaitEvent(stream, peer_ready_[r - 1].get(), 0));
    }
}

bool TpRuntime::describe_page_segments(std::span<const int32_t> page_ids,
                                       std::optional<SlotRef> state_slot,
                                       cuda::PackPlan& plan) const {
    plan.clear();
    cuda::PackPlan rank_plan;
    for (const auto& rt : ranks_) {
        if (!rt->describe_page_segments(page_ids, state_slot, rank_plan)) return false;
        for (const cuda::DeviceSegment& seg : rank_plan.segments) plan.push(seg.ptr, seg.bytes);
    }
    return true;
}

void TpRuntime::finalize_page_unpack(Stream stream, std::optional<SlotRef> state_slot) {
    {
        cuda::DeviceGuard guard(devices_.front());
        transfer_done_.record(stream);
    }
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        cuda::DeviceGuard guard(devices_[r]);
        CUDA_CHECK(cudaStreamWaitEvent(ranks_[r]->stream(), transfer_done_.get(), 0));
    }
    on_all_nestable([stream, state_slot](Qwen4Runtime& rt, int r) {
        rt.finalize_page_unpack(r == 0 ? stream : rt.stream(), state_slot);
    });
}

std::size_t TpRuntime::pack_pages(std::span<const int32_t> page_ids,
                                  std::optional<SlotRef> state_slot, void* dst_dev,
                                  std::size_t dst_cap_bytes, std::size_t byte_offset,
                                  Stream aux_stream) {
    return pack_runtime_pages(*this, park_dma_, page_ids, state_slot, dst_dev, dst_cap_bytes,
                              byte_offset, aux_stream);
}

void TpRuntime::unpack_pages(std::span<const int32_t> page_ids, std::optional<SlotRef> state_slot,
                             const void* src_dev, std::size_t src_bytes, std::size_t byte_offset,
                             Stream aux_stream) {
    unpack_runtime_pages(*this, park_dma_, page_ids, state_slot, src_dev, src_bytes, byte_offset,
                         aux_stream);
}

void TpRuntime::sync_pending_draft_prompt() noexcept {
    try {
        on_all_nestable([](Qwen4Runtime& rt, int) {
            static_cast<ModelRuntime&>(rt).sync_pending_draft_prompt();
        });
    } catch (...) {
    }
}

int TpRuntime::peer_device(int peer) const noexcept {
    return devices_[static_cast<std::size_t>(peer + 1)];
}

Stream TpRuntime::peer_stream(int peer) const noexcept {
    return ranks_[static_cast<std::size_t>(peer + 1)]->stream();
}

draft::SharedWeights TpRuntime::peer_shared_drafter_weights(int peer) const noexcept {
    return ranks_[static_cast<std::size_t>(peer + 1)]->shared_drafter_weights();
}

void TpRuntime::bind_drafter(draft::Drafter* drafter) { lead().bind_drafter(unwrap(drafter)); }

void TpRuntime::bind_peer_drafter(int peer, draft::Drafter* drafter) {
    const int r = peer + 1;
    peer_drafters_[static_cast<std::size_t>(r)] = drafter;
    TpWorker& w = *workers_[static_cast<std::size_t>(peer)];
    w.post([this, r, drafter] { ranks_[static_cast<std::size_t>(r)]->bind_drafter(drafter); });
    w.wait();
}

void TpRuntime::init_batch_pool(const PoolConfig& cfg) {
    on_all([&](Qwen4Runtime& rt, int) { rt.init_batch_pool(cfg); });
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        ranks_[r]->grant_kv_peer_access(devices_.front());
    }
}

void TpRuntime::warm_batch_graphs(std::span<const int> slot_buckets,
                                  std::span<const int> verify_row_buckets,
                                  std::size_t vram_floor_bytes) {
    on_all([&](Qwen4Runtime& rt, int) {
        rt.warm_batch_graphs(slot_buckets, verify_row_buckets, vram_floor_bytes);
    });
}

// layout: a rank that maps fewer pages (VRAM-clamped grow) bounds the pool; pages mapped only on
// other ranks stay unused, so no rank ever touches a page id it has not mapped.
int TpRuntime::grow_kv_pages(int target_pages) {
    const auto got = on_all_nestable(
        [target_pages](Qwen4Runtime& rt, int) { return rt.grow_kv_pages(target_pages); });
    int pages = *got.front();
    for (const auto& g : got) pages = std::min(pages, g.value());
    return pages;
}

int TpRuntime::shrink_kv_pages(int target_pages) {
    const auto got = on_all_nestable(
        [target_pages](Qwen4Runtime& rt, int) { return rt.shrink_kv_pages(target_pages); });
    int pages = *got.front();
    for (const auto& g : got) pages = std::min(pages, g.value());
    return pages;
}

void TpRuntime::reset_state() {
    on_all_nestable([](Qwen4Runtime& rt, int) { rt.reset_state(); });
}

void TpRuntime::reset_slot(int32_t slot_id) {
    on_all_nestable([slot_id](Qwen4Runtime& rt, int) { rt.reset_slot(slot_id); });
}

void TpRuntime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    on_all_nestable([slot_id, pages = std::vector<int32_t>(page_ids.begin(), page_ids.end())](
                        Qwen4Runtime& rt, int) { rt.set_slot_pages(slot_id, pages); });
}

void TpRuntime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                   std::span<const int32_t> history_tokens) {
    on_all_nestable(
        [slot_id, sampling,
         history = std::vector<int32_t>(history_tokens.begin(), history_tokens.end())](
            Qwen4Runtime& rt, int) { rt.set_slot_modifiers(slot_id, sampling, history); });
}

void TpRuntime::copy_slot(SlotRef dst, SlotRef src) {
    on_all_nestable([dst, src](Qwen4Runtime& rt, int) { rt.copy_slot(dst, src); });
}

void TpRuntime::copy_kv_pages(std::span<const int32_t> dst_pages,
                              std::span<const int32_t> src_pages) {
    on_all_nestable([dst = std::vector<int32_t>(dst_pages.begin(), dst_pages.end()),
                     src = std::vector<int32_t>(src_pages.begin(), src_pages.end())](
                        Qwen4Runtime& rt, int) { rt.copy_kv_pages(dst, src); });
}

SlotSampleResult TpRuntime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                               const uint32_t* bitmask_host,
                                               int bitmask_stride_words) {
    auto got = on_all([&](Qwen4Runtime& rt, int) {
        return rt.sample_slot_logits(slot_id, sampling, bitmask_host, bitmask_stride_words);
    });
    return std::move(*got.front());
}

BatchResult TpRuntime::step_batch(const BatchRequest& req) {
    fence_peers_on_lead();
    // layout: device drafts live in each rank's own drafter (the TpDrafter replays proposals),
    // so peers read their local copies instead of the lead's buffers.
    std::vector<BatchRequest> rank_req(ranks_.size(), req);
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        DeviceDraftSource& dd = rank_req[r].dev_drafts;
        const int ri = static_cast<int>(r);
        dd.tokens_dev = static_cast<const int32_t*>(peer_alias(ri, dd.tokens_dev));
        dd.slot_trees_dev =
            static_cast<const kernels::TreeSpec*>(peer_alias(ri, dd.slot_trees_dev));
    }
    auto got = on_all([&](Qwen4Runtime& rt, int r) {
        return rt.step_batch(rank_req[static_cast<std::size_t>(r)]);
    });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_alias(got.front()->logits_dev, static_cast<int>(r), got[r]->logits_dev);
        note_alias(got.front()->verified_taps_bf16_dev, static_cast<int>(r),
                    got[r]->verified_taps_bf16_dev);
    }
    return std::move(*got.front());
}

void TpRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    on_all([&](Qwen4Runtime& rt, int) { rt.set_inputs(tokens, position); });
}

const float* TpRuntime::run_step(int m) {
    const auto got = on_all([&](Qwen4Runtime& rt, int) { return rt.run_step(m); });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_alias(*got.front(), static_cast<int>(r), *got[r]);
    }
    return *got.front();
}

const float* TpRuntime::run_step_eager(int m) {
    const auto got = on_all([&](Qwen4Runtime& rt, int) { return rt.run_step_eager(m); });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_alias(*got.front(), static_cast<int>(r), *got[r]);
    }
    return *got.front();
}

void TpRuntime::run_greedy_step1() {
    on_all([](Qwen4Runtime& rt, int) { rt.run_greedy_step1(); });
}

const float* TpRuntime::decode_logits(int32_t token, int position) {
    const auto got =
        on_all([&](Qwen4Runtime& rt, int) { return rt.decode_logits(token, position); });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_alias(*got.front(), static_cast<int>(r), *got[r]);
    }
    return *got.front();
}

PrefillResult TpRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    const auto got = on_all([&](Qwen4Runtime& rt, int r) {
        return rt.prefill(req, r == 0 ? unwrap(drafter) : peer_drafter(r, drafter));
    });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_alias(got.front()->last_logits_dev, static_cast<int>(r), got[r]->last_logits_dev);
    }
    return *got.front();
}

std::vector<PrefillResult> TpRuntime::prefill_batch(std::span<const PrefillRequest> reqs,
                                                    draft::Drafter* drafter) {
    auto got = on_all([&](Qwen4Runtime& rt, int r) {
        return rt.prefill_batch(reqs, r == 0 ? unwrap(drafter) : peer_drafter(r, drafter));
    });
    for (std::size_t r = 1; r < got.size(); ++r) {
        for (std::size_t i = 0; i < got.front()->size(); ++i) {
            note_alias((*got.front())[i].last_logits_dev, static_cast<int>(r),
                        (*got[r])[i].last_logits_dev);
        }
    }
    return std::move(*got.front());
}

SpecStats TpRuntime::run_spec_decode(const float* first_logits_dev, int start_pos,
                                     int max_new_tokens, const Sampling& sampling,
                                     std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                     const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                     CancelToken cancel, std::span<const int32_t> prompt_ids,
                                     const SpecRoundHook* hook) {
    using TokensFn = std::function<bool(std::span<const int32_t>)>;
    TokensFn lead_tokens;
    if (on_tokens) {
        lead_tokens = [&](std::span<const int32_t> t) {
            const DepthScope in_callback(callback_depth_);
            const bool go = on_tokens(t);
            end_callback(go, hash_tokens(t));
            return go;
        };
    }
    SpecRoundHook lead_hook{};
    if (hook != nullptr) {
        lead_hook = *hook;
        if (hook->before_round) {
            lead_hook.before_round = [&](int pos, int rows) {
                const DepthScope in_callback(callback_depth_);
                const bool go = hook->before_round(pos, rows);
                end_callback(go, round_key(pos, rows));
                return go;
            };
        }
        if (hook->after_round) {
            lead_hook.after_round = [&](int pos, std::span<const int32_t> t) {
                const DepthScope in_callback(callback_depth_);
                const bool go = hook->after_round(pos, t);
                end_callback(go, hash_tokens(t, static_cast<std::uint64_t>(pos) << 20));
                return go;
            };
        }
    }
    std::vector<Sampling> rank_sampling(ranks_.size(), sampling);
    if (sampling.constraint != nullptr) {
        rank_sampling.front().constraint =
            std::make_shared<LeadConstraint>(sampling.constraint, agree_);
        for (std::size_t r = 1; r < ranks_.size(); ++r) {
            rank_sampling[r].constraint =
                std::make_shared<FollowConstraint>(agree_, static_cast<int>(r));
        }
    }
    const auto got = on_all([&](Qwen4Runtime& rt, int r) {
        const Sampling& rank_samp = rank_sampling[static_cast<std::size_t>(r)];
        if (r == 0) {
            return rt.run_spec_decode(first_logits_dev, start_pos, max_new_tokens, rank_samp,
                                      stop_ids, *unwrap(&drafter), lead_tokens, cancel, prompt_ids,
                                      hook != nullptr ? &lead_hook : nullptr);
        }
        TokensFn follow_tokens;
        if (on_tokens) {
            follow_tokens = [this, r](std::span<const int32_t> t) {
                return follow_callback(r, hash_tokens(t));
            };
        }
        SpecRoundHook follow_hook{};
        if (hook != nullptr && hook->before_round) {
            follow_hook.before_round = [this, r](int pos, int rows) {
                return follow_callback(r, round_key(pos, rows));
            };
        }
        if (hook != nullptr && hook->after_round) {
            follow_hook.after_round = [this, r](int pos, std::span<const int32_t> t) {
                return follow_callback(r, hash_tokens(t, static_cast<std::uint64_t>(pos) << 20));
            };
        }
        return rt.run_spec_decode(peer_logits(r, first_logits_dev), start_pos, max_new_tokens,
                                  rank_samp, stop_ids, *peer_drafter(r, &drafter), follow_tokens,
                                  CancelToken{}, prompt_ids,
                                  hook != nullptr ? &follow_hook : nullptr);
    });
    return *got.front();
}

void TpRuntime::clear_caches() {
    on_all_nestable([](Qwen4Runtime& rt, int) { rt.clear_caches(); });
}

void TpRuntime::on_peer_drafters(PeerDrafterOp op) {
    on_all_nestable([this, op](Qwen4Runtime& rt, int r) {
        if (r == 0) return;
        draft::Drafter* d = peer_drafters_[static_cast<std::size_t>(r)];
        if (d != nullptr) op(*d, rt.stream(), r);
    });
}

// race: the engine drives drafter slot state (reset, observe, batch proposals) outside the runtime;
// every mutating call runs on the lead drafter and is replayed on each peer replica in the same
// order, so peer drafters see identical state and propose identical drafts. Peers read their own
// device buffers: lead tap pointers are translated through the runtime alias table.
class TpDrafter final : public draft::Drafter {
  public:
    TpDrafter(TpRuntime& rt, std::unique_ptr<draft::Drafter> lead)
        : rt_(rt), lead_(std::move(lead)) {}

    draft::Drafter& lead() noexcept { return *lead_; }

    draft::Kind kind() const noexcept override { return lead_->kind(); }
    std::string_view display_name() const noexcept override { return lead_->display_name(); }
    bool has_taps() const noexcept override { return lead_->has_taps(); }
    std::span<const int> requested_tap_layers() const noexcept override {
        return lead_->requested_tap_layers();
    }
    int last_tap_layer() const noexcept override { return lead_->last_tap_layer(); }
    bool supports_bg_context_proj(int rows) const noexcept override {
        return lead_->supports_bg_context_proj(rows);
    }
    void emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) override {
        lead_->emit_graph_context_proj(taps_dev, rows, bg_stream);
    }
    void note_context_preprojected(const uint16_t* taps_dev, int rows,
                                   std::span<const int16_t> row_indices) noexcept override {
        lead_->note_context_preprojected(taps_dev, rows, row_indices);
    }
    bool emit_graph_draft_step(const draft::GraphStepIo& io, Stream stream) override {
        return lead_->emit_graph_draft_step(io, stream);
    }
    int max_tokens() const noexcept override { return lead_->max_tokens(); }
    int max_verify_nodes() const noexcept override { return lead_->max_verify_nodes(); }
    uint64_t fingerprint_hash() const noexcept override { return lead_->fingerprint_hash(); }
    draft::Proposal proposal_buffers() const noexcept override { return lead_->proposal_buffers(); }
    void set_sampling(int32_t top_k, float top_p) noexcept override {
        lead_->set_sampling(top_k, top_p);
    }
    bool supports_tree_mode() const noexcept override { return lead_->supports_tree_mode(); }
    void set_tree_config(const draft::TreeConfig& cfg) noexcept override {
        lead_->set_tree_config(cfg);
    }
    void set_max_verify_nodes(int max_nodes) noexcept override {
        lead_->set_max_verify_nodes(max_nodes);
    }
    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override {
        lead_->set_suffix_hint(match_len, tokens);
    }
    bool supports_device_overlap() const noexcept override {
        return lead_->supports_device_overlap();
    }
    const void* native_tree_proposal_dev() const noexcept override {
        return lead_->native_tree_proposal_dev();
    }
    bool native_tree_enabled_at(int pos) const noexcept override {
        return lead_->native_tree_enabled_at(pos);
    }
    bool has_round_binding(const draft::RoundBinding& in) const noexcept override {
        return lead_->has_round_binding(in);
    }
    void bind_round(const draft::RoundBinding& in, Stream stream) override {
        lead_->bind_round(in, stream);
    }
    draft::Proposal advance_device(int round_start_pos, Stream stream) override {
        return lead_->advance_device(round_start_pos, stream);
    }
    void finish_overlapped(std::span<const int32_t> tokens, int committed_rows,
                           Stream stream) override {
        lead_->finish_overlapped(tokens, committed_rows, stream);
    }
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        lead_->note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
    }
    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override {
        return lead_->propose(anchor_token, token_pos, temperature, seed, stream);
    }
    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override {
        return lead_->advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                              first_verified_pos, temperature, seed, stream);
    }
    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        lead_->finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                            first_accepted_pos, stream);
    }
    int wide_draft_tokens(std::span<int32_t> out, float temperature) const noexcept override {
        return lead_->wide_draft_tokens(out, temperature);
    }
    void on_wide_round(int a, int b) noexcept override { lead_->on_wide_round(a, b); }
    int cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset,
                             float temperature, uint64_t seed, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream stream) override {
        return lead_->cascade_draft_tokens(anchor_token, base_pos, rope_offset, temperature, seed,
                                           out_tokens, out_confs, stream);
    }
    draft::SlotCaps slot_caps() const noexcept override { return lead_->slot_caps(); }
    int extend_slot_suffix(int32_t slot_id, std::span<const int32_t> neural_draft,
                           std::span<int32_t> out_extra,
                           std::span<float> out_confs) const noexcept override {
        return lead_->extend_slot_suffix(slot_id, neural_draft, out_extra, out_confs);
    }
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return lead_->checkpoint_read_spans();
    }
    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return lead_->checkpoint_write_spans();
    }
    std::span<const int32_t> context_tokens() const noexcept override {
        return lead_->context_tokens();
    }
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override {
        return lead_->can_adopt_checkpoint(ctx_tokens);
    }
    std::size_t workspace_bytes() const noexcept override { return lead_->workspace_bytes(); }

    void reset(Stream stream) override {
        lead_->reset(stream);
        rt_.on_peer_drafters([](draft::Drafter& d, Stream s, int) { d.reset(s); });
    }
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override {
        lead_->init_slots(neural_slots, suffix_slots, stream);
        rt_.on_peer_drafters([neural_slots, suffix_slots](draft::Drafter& d, Stream s, int) {
            d.init_slots(neural_slots, suffix_slots, s);
        });
    }
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes) override {
        lead_->warm_slots(slot_counts, verify_row_cap, stream, vram_floor_bytes);
        rt_.on_peer_drafters([counts = std::vector<int>(slot_counts.begin(), slot_counts.end()),
                              verify_row_cap, vram_floor_bytes](draft::Drafter& d, Stream s, int) {
            d.warm_slots(counts, verify_row_cap, s, vram_floor_bytes);
        });
    }
    void reset_slot(int32_t slot_id, Stream stream) override {
        lead_->reset_slot(slot_id, stream);
        rt_.on_peer_drafters(
            [slot_id](draft::Drafter& d, Stream s, int) { d.reset_slot(slot_id, s); });
    }
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override {
        lead_->retain_slot_prefix(slot_id, prefix_tokens, stream);
        rt_.on_peer_drafters([slot_id, prefix_tokens](draft::Drafter& d, Stream s, int) {
            d.retain_slot_prefix(slot_id, prefix_tokens, s);
        });
    }
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override {
        lead_->observe_slot(slot_id, start_pos, tokens, taps_bf16_dev, stream);
        rt_.on_peer_drafters([this, slot_id, start_pos,
                              toks = std::vector<int32_t>(tokens.begin(), tokens.end()),
                              taps_bf16_dev](draft::Drafter& d, Stream s, int r) {
            d.observe_slot(slot_id, start_pos, toks, peer_taps(r, taps_bf16_dev), s);
        });
    }
    void observe_slots(std::span<const draft::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids, const uint16_t* taps_bf16_dev,
                       int tap_row_stride_elems, Stream stream) override {
        lead_->observe_slots(slots, accepted_token_ids, taps_bf16_dev, tap_row_stride_elems,
                             stream);
        rt_.on_peer_drafters(
            [this, sl = std::vector<draft::ObserveSlot>(slots.begin(), slots.end()),
             ids = std::vector<int32_t>(accepted_token_ids.begin(), accepted_token_ids.end()),
             taps_bf16_dev, tap_row_stride_elems](draft::Drafter& d, Stream s, int r) {
                d.observe_slots(sl, ids, peer_taps(r, taps_bf16_dev), tap_row_stride_elems, s);
            });
    }
    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override {
        const draft::BatchProposeHandle h =
            lead_->propose_slots_begin(source, slots, verify_row_cap, stream);
        auto peers = std::make_shared<PeerHandles>();
        remember(h, peers);
        rt_.on_peer_drafters(
            [this, source, sl = std::vector<draft::ProposeSlot>(slots.begin(), slots.end()),
             verify_row_cap, peers, h](draft::Drafter& d, Stream s, int r) {
                const draft::BatchProposeHandle ph =
                    d.propose_slots_begin(source, sl, verify_row_cap, s);
                (*peers)[static_cast<std::size_t>(r)] = ph;
                rt_.note_alias(h.draft_tokens_dev, r, ph.draft_tokens_dev);
                rt_.note_alias(h.slot_trees_dev, r, ph.slot_trees_dev);
            });
        return h;
    }
    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override {
        lead_->propose_slots_end(handle, out_tokens, out_confs, out_counts, slot_stride_tokens,
                                 stream);
        const auto peers = take(handle);
        if (!peers) return;
        rt_.on_peer_drafters([peers, nt = out_tokens.size(), nc = out_confs.size(),
                              nn = out_counts.size(),
                              slot_stride_tokens](draft::Drafter& d, Stream s, int r) {
            std::vector<int32_t> toks(nt);
            std::vector<float> confs(nc);
            std::vector<int32_t> counts(nn);
            d.propose_slots_end((*peers)[static_cast<std::size_t>(r)], toks, confs, counts,
                                slot_stride_tokens, s);
        });
    }
    void consume_pending_device_draft(const draft::BatchProposeHandle& handle,
                                      Stream stream) override {
        lead_->consume_pending_device_draft(handle, stream);
        const auto peers = take(handle);
        if (!peers) return;
        rt_.on_peer_drafters([peers](draft::Drafter& d, Stream s, int r) {
            d.consume_pending_device_draft((*peers)[static_cast<std::size_t>(r)], s);
        });
    }
    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override {
        lead_->propose_slots(source, slots, out_tokens, out_confs, out_counts, slot_stride_tokens,
                             stream);
        rt_.on_peer_drafters(
            [source, sl = std::vector<draft::ProposeSlot>(slots.begin(), slots.end()),
             nt = out_tokens.size(), nc = out_confs.size(), nn = out_counts.size(),
             slot_stride_tokens](draft::Drafter& d, Stream s, int) {
                std::vector<int32_t> toks(nt);
                std::vector<float> confs(nc);
                std::vector<int32_t> counts(nn);
                d.propose_slots(source, sl, toks, confs, counts, slot_stride_tokens, s);
            });
    }
    void save_checkpoint(Stream stream) override {
        lead_->save_checkpoint(stream);
        rt_.on_peer_drafters([](draft::Drafter& d, Stream s, int) { d.save_checkpoint(s); });
    }
    void restore_checkpoint(Stream stream) override {
        lead_->restore_checkpoint(stream);
        rt_.on_peer_drafters([](draft::Drafter& d, Stream s, int) { d.restore_checkpoint(s); });
    }
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        const bool ok = lead_->adopt_checkpoint(ctx_tokens, stream);
        if (ok) {
            rt_.on_peer_drafters([ctx = std::vector<int32_t>(ctx_tokens.begin(), ctx_tokens.end())](
                                     draft::Drafter& d, Stream s, int) {
                SEPPIA_CHECK(d.adopt_checkpoint(ctx, s),
                             "qwen4 tp: peer drafter checkpoint diverged");
            });
        }
        return ok;
    }
    bool sleep_to_ram(std::size_t ram_floor_bytes) override {
        const bool ok = lead_->sleep_to_ram(ram_floor_bytes);
        if (ok) {
            rt_.on_peer_drafters([ram_floor_bytes](draft::Drafter& d, Stream, int) {
                (void)d.sleep_to_ram(ram_floor_bytes);
            });
        }
        return ok;
    }
    bool wake_from_ram() override {
        const bool ok = lead_->wake_from_ram();
        rt_.on_peer_drafters([](draft::Drafter& d, Stream, int) { (void)d.wake_from_ram(); });
        return ok;
    }
    void clear_caches() override {
        lead_->clear_caches();
        rt_.on_peer_drafters([](draft::Drafter& d, Stream, int) { d.clear_caches(); });
    }

  private:
    using PeerHandles = std::array<draft::BatchProposeHandle, kernels::comm::k_max_ranks>;

    const uint16_t* peer_taps(int rank, const uint16_t* lead_taps) const {
        return static_cast<const uint16_t*>(rt_.peer_alias(rank, lead_taps));
    }
    static bool same(const draft::BatchProposeHandle& a, const draft::BatchProposeHandle& b) {
        return a.draft_tokens_dev == b.draft_tokens_dev && a.slot_trees_dev == b.slot_trees_dev &&
               a.slot_count == b.slot_count && a.max_draft_tokens == b.max_draft_tokens &&
               a.pending == b.pending && a.has_slot_trees == b.has_slot_trees &&
               a.tree_nodes == b.tree_nodes && a.draft_stride_tokens == b.draft_stride_tokens &&
               a.request_to_batch_idx == b.request_to_batch_idx;
    }
    void remember(const draft::BatchProposeHandle& h, std::shared_ptr<PeerHandles> peers) {
        std::erase_if(handles_, [&](const auto& e) { return same(e.first, h); });
        if (handles_.size() >= 8) handles_.erase(handles_.begin());
        handles_.emplace_back(h, std::move(peers));
    }
    std::shared_ptr<PeerHandles> take(const draft::BatchProposeHandle& h) {
        for (auto it = handles_.begin(); it != handles_.end(); ++it) {
            if (same(it->first, h)) {
                auto peers = std::move(it->second);
                handles_.erase(it);
                return peers;
            }
        }
        return nullptr;
    }

    TpRuntime& rt_;
    std::unique_ptr<draft::Drafter> lead_;
    std::vector<std::pair<draft::BatchProposeHandle, std::shared_ptr<PeerHandles>>> handles_;
};

std::unique_ptr<draft::Drafter> TpRuntime::wrap_peer_drafters(
    std::unique_ptr<draft::Drafter> lead) {
    if (lead == nullptr) return lead;
    auto tee = std::make_unique<TpDrafter>(*this, std::move(lead));
    lead_drafter_ = &tee->lead();
    tee_ = tee.get();
    return tee;
}

}  // namespace seppia::models::qwen4
