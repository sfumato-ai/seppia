#include "contract_runtime.h"
#include "core/fault.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/loop.h"
#include "qwen4_chat_fixture.h"
#include "serve/router.h"
#include "test_support.h"
#include "tier/disk.h"
#include "tier/slab.h"

#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

class VoprSession {
  public:
    VoprSession(engine::Loop& loop, std::size_t thread_count)
        : loop_(&loop), cancel_flags_(thread_count) {
        for (auto& f : cancel_flags_) f.store(0, std::memory_order_relaxed);
    }

    VoprSession(const VoprSession&) = delete;
    VoprSession& operator=(const VoprSession&) = delete;
    VoprSession(VoprSession&& other) noexcept
        : loop_(std::exchange(other.loop_, nullptr)),
          cancel_flags_(std::move(other.cancel_flags_)),
          threads_(std::move(other.threads_)),
          errors_(std::move(other.errors_)) {}

    VoprSession& operator=(VoprSession&& other) noexcept {
        if (this != &other) {
            teardown();
            loop_ = std::exchange(other.loop_, nullptr);
            cancel_flags_ = std::move(other.cancel_flags_);
            threads_ = std::move(other.threads_);
            errors_ = std::move(other.errors_);
        }
        return *this;
    }

    ~VoprSession() noexcept { teardown(); }

    CancelToken cancel_token(std::size_t idx) noexcept {
        return CancelToken{&cancel_flags_[idx]};
    }

    void cancel_slot(std::size_t idx) noexcept {
        cancel_flags_[idx].store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                 std::memory_order_release);
    }

    template <class Fn>
    void spawn(Fn&& fn) {
        threads_.emplace_back([this, f = std::forward<Fn>(fn)]() mutable {
            try {
                f();
            } catch (...) {
                std::lock_guard lk(err_mu_);
                errors_.push_back(std::current_exception());
            }
        });
    }

    void join_and_check() {
        for (std::thread& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
        std::lock_guard lk(err_mu_);
        if (!errors_.empty()) std::rethrow_exception(errors_.front());
    }

  private:
    void teardown() noexcept {
        for (auto& f : cancel_flags_) {
            f.store(static_cast<uint8_t>(CancelReason::shutdown), std::memory_order_release);
        }
        if (loop_ != nullptr) loop_->stop();
        for (std::thread& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
    }

    engine::Loop* loop_ = nullptr;
    std::vector<std::atomic<uint8_t>> cancel_flags_;
    std::vector<std::thread> threads_;
    mutable std::mutex err_mu_;
    std::vector<std::exception_ptr> errors_;
};

void test_vopr_mt_loop_tier_router_globals() {
    constexpr int k_threads = 12;
    test::TempDir tmp("vopr_mt_disk");
    tier::Fingerprint fp{};
    fp.model_hash = 0x75A70001ULL;
    auto disk_store = tier::disk::open(tmp.path(), std::size_t{256} << 10, fp);

    test::ContractConfig cfg{};
    cfg.model_id = "vopr-mt";
    cfg.max_ctx_tokens = 1024;
    cfg.max_batch_slots = 8;
    cfg.max_batch = 8;
    cfg.default_tokens = {21, 22, 23, 24, 25, 26};
    test::ContractRuntime rt(cfg);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 32;
    lcfg.min_park_tokens = 16;
    engine::Loop loop(rt, nullptr, disk_store.get(), lcfg);

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ModelSpec spec_a{};
    spec_a.id = "vopr-router-a";
    spec_a.device_indices = {0};
    spec_a.max_model_len = 2048;
    serve::ModelSpec spec_b = spec_a;
    spec_b.id = "vopr-router-b";
    serve::RouterOptions ropts{};
    ropts.max_loaded_models = 2;
    ropts.queue_timeout_s = 0.05;
    serve::ModelRouter router({spec_a, spec_b}, ropts, [&](const serve::ModelSpec& s) {
        test::ContractConfig mc{};
        mc.model_id = s.id;
        mc.max_ctx_tokens = s.max_model_len;
        mc.supports_ram_park = true;
        mc.default_tokens = {31, 32};
        return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(mc)), fmt};
    });

    std::barrier gate(k_threads);
    std::atomic<int> completed_reqs{0};
    std::atomic<int> stats_reads{0};
    VoprSession session(loop, static_cast<std::size_t>(k_threads));

    for (int tid = 0; tid < k_threads; ++tid) {
        session.spawn([&, tid] {
            gate.arrive_and_wait();
            if (tid < 6) {
                for (int i = 0; i < 20; ++i) {
                    std::vector<int32_t> pids(24);
                    for (int k = 0; k < 24; ++k) {
                        pids[static_cast<std::size_t>(k)] = (k < 16 ? k + 1 : tid * 100 + i + k);
                    }
                    Prompt p{};
                    p.ids = pids;
                    p.tenant_ns = static_cast<uint64_t>(tid % 3);
                    const bool do_cancel = ((i + tid) % 7 == 0);
                    std::atomic<uint8_t> local_cancel{0};
                    int seen = 0;
                    struct CancelStream final : engine::TokenStream {
                        int& seen;
                        bool do_cancel;
                        std::atomic<uint8_t>& local_cancel;
                        CancelStream(int& s, bool dc, std::atomic<uint8_t>& lc)
                            : seen(s), do_cancel(dc), local_cancel(lc) {}
                        bool on_tokens(std::span<const int32_t> toks) override {
                            seen += static_cast<int>(toks.size());
                            if (do_cancel && seen >= 2) {
                                local_cancel.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                                   std::memory_order_release);
                                return false;
                            }
                            return true;
                        }
                    } stream(seen, do_cancel, local_cancel);
                    const GenerateStats st =
                        loop.generate(p, 6, Sampling{}, {}, stream, CancelToken{&local_cancel});
                    if (!do_cancel) {
                        SEPPIA_TEST_CHECK(st.generated_tokens >= 1);
                    }
                    completed_reqs.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (tid < 8) {
                for (int i = 0; i < 24; ++i) {
                    const engine::LoopStats snap = loop.stats();
                    SEPPIA_TEST_CHECK(snap.active_slots >= 0);
                    SEPPIA_TEST_CHECK(snap.kv.mapped_pages <= snap.kv.reserved_max_pages);
                    if (i % 6 == 0) {
                        (void)loop.set_max_active_slots((i % 12 == 0) ? 4 : 8);
                    }
                    if (i % 8 == 0) loop.clear_caches(tier::TierMask::l1_vram);
                    stats_reads.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (tid < 10) {
                for (int i = 0; i < 12; ++i) {
                    const std::string& id = (i % 2 == 0) ? spec_a.id : spec_b.id;
                    auto acq = router.acquire(id);
                    if (acq.status.ok() && acq.pin) {
                        const std::array<int32_t, 4> rids{1, 2, 3, 4};
                        Prompt p{};
                        p.ids = rids;
                        (void)acq.pin->engine->generate(
                            p, 2, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
                    }
                    if (i % 4 == 0) (void)router.sleep(id);
                    if (i % 4 == 1) (void)router.wake(id);
                }
            } else {
                const std::vector<std::byte> blob(1024, static_cast<std::byte>(0xA0 + tid));
                std::vector<std::byte> out(blob.size());
                for (int i = 0; i < 16; ++i) {
                    tier::Entry e{};
                    e.tokens = {tid, i, tid + i};
                    if (auto id = disk_store->park_bytes(e, blob)) {
                        (void)disk_store->restore_bytes(*id, out);
                    }
                    {
                        fault::Scope local_f(fault::Point::clock_jump, /*thread_local_only=*/true);
                        (void)fault::should_fail(fault::Point::clock_jump);
                    }
                    perf::state().note("vopr_mt_probe", "concurrent perf note exercise",
                                       perf::NoteSeverity::info);
                }
            }
        });
    }

    session.join_and_check();
    router.close();
    loop.clear_caches(tier::TierMask::all);
    const engine::LoopStats final_stats = loop.stats();
    SEPPIA_TEST_EQ(final_stats.active_slots, 0);
    SEPPIA_TEST_EQ(final_stats.kv.active_pages, 0);
    SEPPIA_TEST_EQ(final_stats.kv.free_pages, final_stats.kv.mapped_pages);
    SEPPIA_TEST_EQ(final_stats.kv.radix_nodes, 1);
    SEPPIA_TEST_CHECK(loop.kv_pool().evict_heap_size() <= std::size_t{66});
    SEPPIA_TEST_CHECK(loop.kv_pool().nodes_vector_size() <= std::size_t{260});
    loop.kv_pool().verify_invariants();
    SEPPIA_TEST_CHECK(completed_reqs.load(std::memory_order_relaxed) == 6 * 20);
    SEPPIA_TEST_CHECK(stats_reads.load(std::memory_order_relaxed) == 2 * 24);
    SEPPIA_TEST_CHECK(loop.max_zero_progress_streak() <= 16);
    loop.stop();

    test::emit_matrix_ledger("seppia_vopr_mt", "M6_mt", "vopr_mt_12threads",
                             "loop_router_disk_fault_tsan", true, "state_conservation",
                             completed_reqs.load(std::memory_order_relaxed));
}

void test_contract_runtime_concurrent_cancel_no_uaf() {
    test::ContractConfig cfg{};
    cfg.model_id = "cancel-uaf-guard";
    cfg.max_ctx_tokens = 256;
    cfg.max_batch_slots = 2;
    cfg.max_batch = 2;
    cfg.token_delay_s = 0.004;
    cfg.default_tokens.assign(16, 7);
    test::ContractEngine eng(std::move(cfg));

    for (int round = 0; round < 6; ++round) {
        std::barrier start_gate(2);
        std::atomic<int> errs{0};
        std::thread long_req([&] {
            try {
                start_gate.arrive_and_wait();
                auto cancel_long = std::make_unique<std::atomic<uint8_t>>(0);
                const std::array<int32_t, 4> ids{10, 11, 12, round};
                Prompt p{};
                p.ids = ids;
                const GenerateStats st = eng.generate(
                    p, 10, Sampling{}, {}, [](std::span<const int32_t>) { return true; },
                    CancelToken{cancel_long.get()});
                if (st.generated_tokens != 10) errs.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
        std::thread short_req([&] {
            try {
                start_gate.arrive_and_wait();
                auto cancel_short = std::make_unique<std::atomic<uint8_t>>(0);
                const std::array<int32_t, 4> ids{20, 21, 22, round};
                Prompt p{};
                p.ids = ids;
                const GenerateStats st = eng.generate(
                    p, 1, Sampling{}, {}, [](std::span<const int32_t>) { return true; },
                    CancelToken{cancel_short.get()});
                cancel_short.reset();
                if (st.generated_tokens != 1) errs.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
        short_req.join();
        long_req.join();
        SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
    }
}

void test_fault_concurrency_and_nesting_proofs() {
    {
        std::barrier installed(3);
        std::barrier finished(3);
        std::atomic<int> errs{0};
        auto run_isolated = [&](int64_t expected_param) {
            try {
                fault::Scope sc(fault::Rule{.point = fault::Point::clock_jump,
                                            .param = expected_param,
                                            .thread_local_only = true});
                installed.arrive_and_wait();
                for (int i = 0; i < 500; ++i) {
                    int64_t got = -1;
                    if (!fault::should_fail(fault::Point::clock_jump, 0, &got) ||
                        got != expected_param) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                finished.arrive_and_wait();
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        };
        std::thread t1(run_isolated, int64_t{101});
        std::thread t2(run_isolated, int64_t{202});
        std::thread t3([&] {
            try {
                installed.arrive_and_wait();
                for (int i = 0; i < 500; ++i) {
                    int64_t got = -1;
                    if (fault::should_fail(fault::Point::clock_jump, 0, &got)) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                finished.arrive_and_wait();
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
        t1.join();
        t2.join();
        t3.join();
        SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
    }

    {
        fault::Scope outer(fault::Rule{
            .point = fault::Point::vram_oom, .max_triggers = 1, .param = 11, .thread_local_only = true});
        int64_t param = 0;
        SEPPIA_TEST_CHECK(fault::should_fail(fault::Point::vram_oom, 0, &param));
        SEPPIA_TEST_EQ(param, int64_t{11});
        SEPPIA_TEST_CHECK(!fault::should_fail(fault::Point::vram_oom, 0, &param));
        {
            fault::Scope inner(fault::Rule{.point = fault::Point::vram_oom,
                                           .max_triggers = 1,
                                           .param = 22,
                                           .thread_local_only = true});
            SEPPIA_TEST_CHECK(fault::should_fail(fault::Point::vram_oom, 0, &param));
            SEPPIA_TEST_EQ(param, int64_t{22});
        }
        SEPPIA_TEST_CHECK(!fault::should_fail(fault::Point::vram_oom, 0, &param));
    }

    {
        constexpr int k_stress_threads = 4;
        constexpr int k_iters = 10000;
        std::barrier gate(k_stress_threads);
        std::atomic<int> torn_or_stolen{0};
        std::vector<std::thread> workers;
        workers.reserve(k_stress_threads);
        for (int tid = 0; tid < k_stress_threads; ++tid) {
            workers.emplace_back([&, tid] {
                try {
                    const int64_t mine = int64_t{0x1000} + tid;
                    gate.arrive_and_wait();
                    for (int i = 0; i < k_iters; ++i) {
                        int64_t got = -1;
                        if (fault::should_fail(fault::Point::clock_jump, 0, &got)) {
                            torn_or_stolen.fetch_add(1, std::memory_order_relaxed);
                        }
                        {
                            fault::Scope sc(fault::Rule{.point = fault::Point::clock_jump,
                                                        .param = mine,
                                                        .thread_local_only = true});
                            got = -1;
                            if (!fault::should_fail(fault::Point::clock_jump, 0, &got) ||
                                got != mine) {
                                torn_or_stolen.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                } catch (...) {
                    torn_or_stolen.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : workers) th.join();
        SEPPIA_TEST_EQ(torn_or_stolen.load(std::memory_order_acquire), 0);
    }
}

}  // namespace

int main() {
    return seppia::test::run("seppia_vopr_mt", [] {
        test_vopr_mt_loop_tier_router_globals();
        test_contract_runtime_concurrent_cancel_no_uaf();
        test_fault_concurrency_and_nesting_proofs();
    });
}
