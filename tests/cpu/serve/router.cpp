#include "contract_runtime.h"
#include "qwen4_chat_fixture.h"
#include "serve/router.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

serve::ModelSpec make_spec(std::string id, std::vector<int> devices = {0}, int max_len = 4096) {
    serve::ModelSpec spec;
    spec.id = std::move(id);
    spec.device_indices = std::move(devices);
    spec.max_model_len = max_len;
    return spec;
}

serve::LoadedModel make_fake_loaded(const serve::ModelSpec& spec, const text::ChatFormat& fmt,
                                    std::size_t vram_bytes = std::size_t{1} << 28) {
    test::ContractConfig cfg;
    cfg.model_id = spec.id;
    cfg.max_ctx_tokens = spec.max_model_len > 0 ? spec.max_model_len : 4096;
    cfg.device_index = spec.device_indices.empty() ? 0 : spec.device_indices.front();
    cfg.resident_vram_bytes = vram_bytes;
    cfg.supports_ram_park = true;
    return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
}

void test_card_exclusivity_and_lru_eviction() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::atomic<int> live_opens{0};
    std::atomic<int> max_concurrent_opens{0};
    std::atomic<int> open_calls{0};

    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    opts.queue_timeout_s = 5.0;

    std::vector<serve::ModelSpec> specs = {
        make_spec("model-a", {0}),
        make_spec("model-b", {0}),
    };
    serve::ModelRouter router(specs, opts, [&](const serve::ModelSpec& spec) {
        const int cur = live_opens.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_concurrent_opens.load(std::memory_order_relaxed);
        while (cur > prev && !max_concurrent_opens.compare_exchange_weak(prev, cur)) {
        }
        open_calls.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        live_opens.fetch_sub(1, std::memory_order_acq_rel);
        return make_fake_loaded(spec, fmt);
    });

    {
        auto acq = router.acquire("model-a");
        SEPPIA_TEST_CHECK(acq.status.ok() && acq.lease);
        SEPPIA_TEST_EQ(router.ready_count(), 1);
    }
    {
        auto acq = router.acquire("model-b");
        SEPPIA_TEST_CHECK(acq.status.ok() && acq.lease);
        SEPPIA_TEST_EQ(router.ready_count(), 1);
        SEPPIA_TEST_CHECK(router.is_ready("model-b"));
        SEPPIA_TEST_CHECK(!router.is_ready("model-a"));
    }
    SEPPIA_TEST_EQ(max_concurrent_opens.load(std::memory_order_acquire), 1);
    SEPPIA_TEST_EQ(open_calls.load(std::memory_order_acquire), 2);

    serve::RouterOptions lru_opts;
    lru_opts.max_loaded_models = 2;
    std::vector<serve::ModelSpec> lru_specs = {
        make_spec("m0", {0}),
        make_spec("m1", {1}),
        make_spec("m2", {2}),
    };
    serve::ModelRouter lru_router(
        lru_specs, lru_opts, [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });
    SEPPIA_TEST_CHECK(lru_router.load("m0").ok());
    SEPPIA_TEST_CHECK(lru_router.load("m1").ok());
    {
        auto touch = lru_router.acquire("m0");
        SEPPIA_TEST_CHECK(touch.status.ok());
    }
    SEPPIA_TEST_CHECK(lru_router.load("m2").ok());
    SEPPIA_TEST_CHECK(lru_router.is_ready("m0"));
    SEPPIA_TEST_CHECK(!lru_router.is_ready("m1"));
    SEPPIA_TEST_CHECK(lru_router.is_ready("m2"));
}

void test_anti_thrash_cancel_timeout_and_lease_lifetime() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    opts.queue_timeout_s = 0.08;

    serve::ModelRouter router(
        {make_spec("m-a", {0}), make_spec("m-b", {0})}, opts,
        [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });

    auto held = router.acquire("m-a");
    SEPPIA_TEST_CHECK(held.status.ok() && held.lease);

    std::atomic<uint8_t> cancel_flag{0};
    std::thread cancel_trigger([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                          std::memory_order_release);
    });
    auto cancelled_acq = router.acquire("m-b", CancelToken{&cancel_flag});
    cancel_trigger.join();
    SEPPIA_TEST_CHECK(!cancelled_acq.status.ok());

    auto timed_out = router.acquire("m-b");
    SEPPIA_TEST_EQ(timed_out.status.error, serve::RouterError::queue_timeout);

    serve::RouterOptions slow_opts;
    slow_opts.max_loaded_models = 1;
    slow_opts.queue_timeout_s = 5.0;
    serve::ModelRouter slow_router(
        {make_spec("m-a", {0}), make_spec("m-b", {0})}, slow_opts,
        [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });
    auto slow_held = slow_router.acquire("m-a");
    SEPPIA_TEST_CHECK(slow_held.status.ok() && slow_held.lease);

    std::atomic<bool> swap_started{false};
    std::atomic<bool> swap_done{false};
    serve::RouterResult swap_res{};
    std::thread swapper([&] {
        swap_started.store(true, std::memory_order_release);
        swap_res = slow_router.load("m-b");
        swap_done.store(true, std::memory_order_release);
    });
    while (!swap_started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    SEPPIA_TEST_CHECK(!swap_done.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(slow_held.lease->model_id, std::string("m-a"));
    slow_held.lease.release();
    swapper.join();
    SEPPIA_TEST_CHECK(swap_res.ok());
    SEPPIA_TEST_CHECK(swap_done.load(std::memory_order_acquire));
    SEPPIA_TEST_CHECK(slow_router.is_ready("m-b"));
    SEPPIA_TEST_CHECK(!slow_router.is_ready("m-a"));
}

void test_factory_throw_rollback() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::atomic<bool> should_throw{true};
    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    serve::ModelRouter router({make_spec("flaky", {0})}, opts, [&](const serve::ModelSpec& spec) {
        if (should_throw.load(std::memory_order_acquire)) {
            throw std::runtime_error("simulated load failure");
        }
        return make_fake_loaded(spec, fmt);
    });

    const auto fail_res = router.load("flaky");
    SEPPIA_TEST_EQ(fail_res.error, serve::RouterError::load_failed);
    const auto snap1 = router.find("flaky");
    SEPPIA_TEST_CHECK(snap1.has_value());
    SEPPIA_TEST_EQ(snap1->state, serve::ModelState::unloaded);

    should_throw.store(false, std::memory_order_release);
    const auto ok_res = router.load("flaky");
    SEPPIA_TEST_CHECK(ok_res.ok());
    SEPPIA_TEST_CHECK(router.is_ready("flaky"));
}

void test_ram_park_and_watchdog() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::atomic<std::size_t> fake_avail_bytes{std::size_t{64} << 30};

    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    opts.ram_park_budget_bytes = std::size_t{2} << 30;
    opts.ram_floor_bytes = std::size_t{8} << 30;
    opts.park_monitor_interval_ms = 20;
    opts.mem_avail_fn = [&]() noexcept { return fake_avail_bytes.load(std::memory_order_acquire); };

    if (!os::supports_vmm_ram_parking()) {
        SEPPIA_TEST_THROWS(
            serve::ModelRouter(
                {make_spec("p-a", {0}), make_spec("p-b", {0})}, opts,
                [&](const serve::ModelSpec& spec) {
                    return make_fake_loaded(spec, fmt, std::size_t{512} << 20);
                }),
            std::invalid_argument);
        return;
    }

    serve::ModelRouter router(
        {make_spec("p-a", {0}), make_spec("p-b", {0})}, opts,
        [&](const serve::ModelSpec& spec) {
            return make_fake_loaded(spec, fmt, std::size_t{512} << 20);
        });

    SEPPIA_TEST_CHECK(router.load("p-a").ok());
    SEPPIA_TEST_CHECK(router.load("p-b").ok());
    if (os::supports_vmm_ram_parking()) {
        const auto sa = router.find("p-a");
        SEPPIA_TEST_CHECK(sa.has_value());
        SEPPIA_TEST_EQ(sa->state, serve::ModelState::parked);
        SEPPIA_TEST_CHECK(router.parked_bytes() > 0);

        SEPPIA_TEST_CHECK(router.wake("p-a").ok());
        SEPPIA_TEST_CHECK(router.is_ready("p-a"));
        const auto sb = router.find("p-b");
        SEPPIA_TEST_CHECK(sb.has_value() && sb->state == serve::ModelState::parked);

        fake_avail_bytes.store(std::size_t{2} << 30, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (router.parked_bytes() > 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        SEPPIA_TEST_EQ(router.parked_bytes(), std::size_t{0});
        const auto sb2 = router.find("p-b");
        SEPPIA_TEST_CHECK(sb2.has_value() && sb2->state == serve::ModelState::unloaded);
    }
}

void test_validate_router_options_wddm_and_duplicates() {
    {
        std::vector<serve::ModelSpec> specs = {make_spec("a"), make_spec("a")};
        serve::RouterOptions opts;
        SEPPIA_TEST_THROWS(serve::validate_router_options(specs, opts, true), std::invalid_argument);
    }
    {
        std::vector<serve::ModelSpec> specs = {make_spec("a")};
        serve::RouterOptions opts;
        opts.ram_park_budget_bytes = std::size_t{1} << 30;
        SEPPIA_TEST_THROWS(serve::validate_router_options(specs, opts, false), std::invalid_argument);
    }
}

void test_concurrent_16_thread_tsan_hammer() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::RouterOptions opts;
    opts.max_loaded_models = 2;
    opts.queue_timeout_s = 5.0;

    serve::ModelRouter router(
        {make_spec("c0", {0}), make_spec("c1", {1}), make_spec("c2", {0})}, opts,
        [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });

    constexpr int k_threads = 16;
    std::barrier gate(k_threads);
    std::atomic<int> ok_leases{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    static constexpr const char* k_ids[3] = {"c0", "c1", "c2"};
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int iter = 0; iter < 6; ++iter) {
                const char* id = k_ids[(t + iter) % 3];
                auto acq = router.acquire(id);
                if (acq.status.ok() && acq.lease) {
                    SEPPIA_TEST_EQ(acq.lease->model_id, std::string(id));
                    ok_leases.fetch_add(1, std::memory_order_relaxed);
                }
                (void)router.list();
            }
        });
    }
    for (auto& th : workers) th.join();
    SEPPIA_TEST_CHECK(ok_leases.load(std::memory_order_acquire) > 0);
    router.close();
}

void test_router_concurrent_sleep_lora_reload_and_error_epoch() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();

    if (os::supports_vmm_ram_parking()) {
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.ram_park_budget_bytes = std::size_t{2} << 30;
        opts.queue_timeout_s = 5.0;

        serve::ModelRouter router(
            {make_spec("b1-m0", {0})}, opts,
            [&](const serve::ModelSpec& spec) {
                return make_fake_loaded(spec, fmt, std::size_t{256} << 20);
            });
        SEPPIA_TEST_CHECK(router.load("b1-m0").ok());

        constexpr int k_threads = 5;
        std::barrier gate(k_threads);
        std::atomic<bool> done{false};
        std::atomic<int> errs{0};
        std::vector<std::thread> threads;
        threads.reserve(k_threads);

        threads.emplace_back([&] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 20; ++i) {
                    (void)router.sleep("b1-m0");
                    (void)router.wake("b1-m0");
                }
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
            done.store(true, std::memory_order_release);
        });
        for (int t = 1; t < k_threads; ++t) {
            threads.emplace_back([&, t] {
                try {
                    gate.arrive_and_wait();
                    while (!done.load(std::memory_order_acquire)) {
                        (void)router.in_flight_requests();
                        (void)router.cancel_request("nonexistent-req");
                        router.set_max_queue(32 + (t & 3));
                        (void)router.list();
                    }
                } catch (...) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : threads) th.join();
        SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
        router.close();
    }

    if (os::supports_vmm_ram_parking()) {
        std::atomic<int> factory_opens{0};
        std::mutex spec_mu;
        std::vector<LoraAdapterSpec> last_loaded_loras;
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.ram_park_budget_bytes = std::size_t{2} << 30;

        serve::ModelRouter router(
            {make_spec("b8-m0", {0})}, opts,
            [&](const serve::ModelSpec& spec) {
                factory_opens.fetch_add(1, std::memory_order_acq_rel);
                {
                    std::lock_guard<std::mutex> lk(spec_mu);
                    last_loaded_loras = spec.engine_options.loras;
                }
                return make_fake_loaded(spec, fmt, std::size_t{256} << 20);
            });
        SEPPIA_TEST_CHECK(router.load("b8-m0").ok());
        SEPPIA_TEST_EQ(factory_opens.load(std::memory_order_acquire), 1);
        SEPPIA_TEST_CHECK(router.sleep("b8-m0").ok());
        const auto parked_snap = router.find("b8-m0");
        SEPPIA_TEST_CHECK(parked_snap.has_value() &&
                          parked_snap->state == serve::ModelState::parked);
        SEPPIA_TEST_CHECK(router.parked_bytes() > 0);

        std::vector<LoraAdapterSpec> new_loras = {
            LoraAdapterSpec{.path = "/tmp/adapter_a.gguf", .strength = 0.75f}};
        const auto rel = router.reload_with_loras("b8-m0", new_loras);
        SEPPIA_TEST_CHECK(rel.ok());
        SEPPIA_TEST_EQ(router.parked_bytes(), std::size_t{0});
        const auto acq = router.acquire("b8-m0");
        SEPPIA_TEST_CHECK(acq.status.ok() && acq.lease);
        SEPPIA_TEST_EQ(factory_opens.load(std::memory_order_acquire), 2);
        {
            std::lock_guard<std::mutex> lk(spec_mu);
            SEPPIA_TEST_EQ(last_loaded_loras.size(), std::size_t{1});
            SEPPIA_TEST_EQ(last_loaded_loras[0].path, std::filesystem::path("/tmp/adapter_a.gguf"));
        }
        router.close();
    }

    {
        std::atomic<bool> fail_b{true};
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.queue_timeout_s = 5.0;

        serve::ModelRouter router(
            {make_spec("rec-a", {0}), make_spec("rec-b", {0})}, opts,
            [&](const serve::ModelSpec& spec) {
                if (spec.id == "rec-b" && fail_b.load(std::memory_order_acquire)) {
                    throw std::runtime_error("simulated OOM on rec-b");
                }
                return make_fake_loaded(spec, fmt);
            });
        SEPPIA_TEST_CHECK(router.load("rec-a").ok());
        const auto fail_res = router.load("rec-b");
        SEPPIA_TEST_CHECK(!fail_res.ok());
        SEPPIA_TEST_CHECK(fail_res.error == serve::RouterError::load_failed);

        auto hold_a = router.acquire("rec-a");
        SEPPIA_TEST_CHECK(hold_a.status.ok() && hold_a.lease);
        fail_b.store(false, std::memory_order_release);

        std::atomic<bool> retry_ok{false};
        std::barrier waiter_started(2);
        std::thread waiter([&] {
            waiter_started.arrive_and_wait();
            auto r = router.acquire("rec-b");
            retry_ok.store(r.status.ok() && static_cast<bool>(r.lease), std::memory_order_release);
        });
        waiter_started.arrive_and_wait();
        std::atomic<uint8_t> already_cancelled{1};
        while (router.acquire("rec-a", CancelToken{&already_cancelled}).status.ok()) {
            std::this_thread::yield();
        }
        hold_a.lease.release();
        waiter.join();
        SEPPIA_TEST_CHECK(retry_ok.load(std::memory_order_acquire));
        router.close();
    }

    {
        std::barrier in_factory(2);
        std::barrier release_factory(2);
        std::atomic<int> calls{0};
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.queue_timeout_s = 5.0;

        serve::ModelRouter router(
            {make_spec("co-m", {0})}, opts,
            [&](const serve::ModelSpec&) -> serve::LoadedModel {
                if (calls.fetch_add(1, std::memory_order_acq_rel) == 0) {
                    in_factory.arrive_and_wait();
                    release_factory.arrive_and_wait();
                }
                throw std::runtime_error("concurrent load failure");
            });

        serve::RouterError err1 = serve::RouterError::none;
        serve::RouterError err2 = serve::RouterError::none;
        std::thread t1([&] { err1 = router.acquire("co-m").status.error; });
        in_factory.arrive_and_wait();
        std::barrier t2_started(2);
        std::thread t2([&] {
            t2_started.arrive_and_wait();
            err2 = router.acquire("co-m").status.error;
        });
        t2_started.arrive_and_wait();
        std::this_thread::yield();
        release_factory.arrive_and_wait();
        t1.join();
        t2.join();
        SEPPIA_TEST_CHECK(err1 == serve::RouterError::load_failed);
        SEPPIA_TEST_CHECK(err2 == serve::RouterError::load_failed);
        router.close();
    }
}

class BatchCapEngine final : public Engine {
  public:
    BatchCapEngine(std::string id, int cap, std::atomic<int>* applied_out,
                   bool fail_sleep = false, std::size_t vram_bytes = std::size_t{256} << 20)
        : id_(std::move(id)),
          cap_(cap),
          applied_out_(applied_out),
          fail_sleep_(fail_sleep),
          vram_bytes_(vram_bytes) {}

    std::string_view model_id() const noexcept override { return id_; }
    int max_ctx_tokens() const noexcept override { return 4096; }
    int max_batch() const noexcept override { return cap_; }
    int max_batch_slots() const noexcept override { return cap_; }
    bool has_vision() const noexcept override { return false; }
    std::size_t resident_vram_bytes() const noexcept override { return vram_bytes_; }
    bool set_max_batch_limit(int limit) noexcept override {
        const int eff = (limit > 0) ? std::min(limit, cap_) : cap_;
        if (applied_out_ != nullptr) applied_out_->store(eff, std::memory_order_release);
        return true;
    }
    bool can_sleep_to_ram() const noexcept override { return true; }
    bool sleep_to_ram(std::size_t) override {
        if (fail_sleep_) {
            if (on_sleep_entered) on_sleep_entered();
            return false;
        }
        return true;
    }
    bool wake_from_ram() override { return true; }
    LiveStats live_stats() const override {
        LiveStats st{};
        st.model_id = id_;
        st.max_ctx_tokens = 4096;
        return st;
    }
    GenerateStats generate(const Prompt&, int, const Sampling&, std::span<const int32_t>,
                           const std::function<bool(std::span<const int32_t>)>&, CancelToken,
                           const std::function<void(int, int)>&,
                           const std::function<void(std::span<const TokenLogprob>)>&,
                           const std::function<void(int, int)>&) override {
        return {};
    }

    std::function<void()> on_sleep_entered;

  private:
    std::string id_;
    int cap_ = 4;
    std::atomic<int>* applied_out_ = nullptr;
    bool fail_sleep_ = false;
    std::size_t vram_bytes_ = 0;
};

void test_wave_r4_reload_sleep_close_races_park_budget_and_max_batch_clamp() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();

    {
        std::atomic<int> applied_a{0};
        std::atomic<int> applied_b{0};
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        serve::ModelRouter router(
            {make_spec("cap-a", {0}), make_spec("cap-b", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                if (spec.id == "cap-a") {
                    return {std::make_unique<BatchCapEngine>("cap-a", 4, &applied_a), fmt};
                }
                return {std::make_unique<BatchCapEngine>("cap-b", 2, &applied_b), fmt};
            });

        SEPPIA_TEST_CHECK(router.load("cap-a").ok());
        SEPPIA_TEST_CHECK(router.set_max_batch_limit(3));
        SEPPIA_TEST_EQ(applied_a.load(std::memory_order_acquire), 3);

        SEPPIA_TEST_CHECK(router.load("cap-b").ok());
        SEPPIA_TEST_EQ(applied_b.load(std::memory_order_acquire), 2);

        SEPPIA_TEST_CHECK(router.load("cap-a").ok());
        SEPPIA_TEST_EQ(applied_a.load(std::memory_order_acquire), 3);
        router.close();
    }

    {
        std::promise<void> in_reload_p;
        auto in_reload_f = in_reload_p.get_future();
        std::promise<void> release_reload_p;
        auto release_reload_f = release_reload_p.get_future().share();
        std::atomic<int> loads{0};

        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        serve::ModelRouter router(
            {make_spec("rl-close", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                const int n = loads.fetch_add(1, std::memory_order_acq_rel);
                if (n == 1) {
                    in_reload_p.set_value();
                    (void)release_reload_f.wait_for(std::chrono::seconds(5));
                    throw std::runtime_error("injected reload failure");
                }
                return make_fake_loaded(spec, fmt);
            });
        SEPPIA_TEST_CHECK(router.load("rl-close").ok());

        serve::RouterResult reload_st{};
        std::thread reloader([&] { reload_st = router.reload_with_loras("rl-close", {}); });
        SEPPIA_TEST_CHECK(in_reload_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        router.begin_drain();
        std::thread closer([&] { router.close(); });
        release_reload_p.set_value();
        reloader.join();
        closer.join();
        SEPPIA_TEST_CHECK(!reload_st.ok());
        SEPPIA_TEST_EQ(loads.load(std::memory_order_acquire), 2);
    }

    if (os::supports_vmm_ram_parking()) {
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.ram_park_budget_bytes = std::size_t{128} << 20;
        serve::ModelRouter router(
            {make_spec("budget-m", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                return make_fake_loaded(spec, fmt, std::size_t{256} << 20);
            });
        SEPPIA_TEST_CHECK(router.load("budget-m").ok());
        const auto sleep_res = router.sleep("budget-m");
        SEPPIA_TEST_CHECK(!sleep_res.ok());
        SEPPIA_TEST_EQ(sleep_res.error, serve::RouterError::busy);
        SEPPIA_TEST_CHECK(router.is_ready("budget-m"));
        router.close();
    }

    if (os::supports_vmm_ram_parking()) {
        std::promise<void> in_sleep_p;
        auto in_sleep_f = in_sleep_p.get_future();
        std::promise<void> release_sleep_p;
        auto release_sleep_f = release_sleep_p.get_future().share();
        std::atomic<int> applied{0};

        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.ram_park_budget_bytes = std::size_t{1} << 30;
        serve::ModelRouter router(
            {make_spec("sleep-close", {0})}, opts,
            [&](const serve::ModelSpec&) -> serve::LoadedModel {
                auto eng = std::make_unique<BatchCapEngine>("sleep-close", 2, &applied, true,
                                                            std::size_t{64} << 20);
                eng->on_sleep_entered = [&] {
                    in_sleep_p.set_value();
                    (void)release_sleep_f.wait_for(std::chrono::seconds(5));
                };
                return {std::move(eng), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("sleep-close").ok());
        serve::RouterResult sleep_st{};
        std::thread sleeper([&] { sleep_st = router.sleep("sleep-close"); });
        SEPPIA_TEST_CHECK(in_sleep_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);
        std::thread closer([&] { router.close(); });
        release_sleep_p.set_value();
        sleeper.join();
        closer.join();
        SEPPIA_TEST_CHECK(!sleep_st.ok());
    }
}

class TrackingEngine final : public Engine {
  public:
    TrackingEngine(std::string id, int dev, std::atomic<int>& live_count,
                   std::atomic<int>& max_live, int max_batch_val = 4, bool reject_batch = false,
                   std::size_t vram_bytes = std::size_t{64} << 20)
        : id_(std::move(id)),
          live_count_(live_count),
          max_live_(max_live),
          max_batch_(max_batch_val),
          reject_batch_(reject_batch),
          vram_bytes_(vram_bytes) {
        device_index_ = dev;
        const int cur = live_count_.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_live_.load(std::memory_order_relaxed);
        while (cur > prev && !max_live_.compare_exchange_weak(prev, cur)) {
        }
    }

    ~TrackingEngine() override {
        if (on_destroy) on_destroy();
        live_count_.fetch_sub(1, std::memory_order_acq_rel);
    }

    std::string_view model_id() const noexcept override { return id_; }
    int max_ctx_tokens() const noexcept override { return 4096; }
    bool has_vision() const noexcept override { return false; }
    std::size_t resident_vram_bytes() const noexcept override { return vram_bytes_; }
    bool can_sleep_to_ram() const noexcept override { return true; }
    bool sleep_to_ram(std::size_t) override {
        if (on_sleep) on_sleep();
        if (throw_on_sleep) throw std::runtime_error("injected sleep_to_ram failure");
        parked_ = true;
        return true;
    }
    bool wake_from_ram() override {
        parked_ = false;
        return true;
    }
    bool is_parked() const noexcept override { return parked_; }
    int max_batch() const noexcept override { return max_batch_; }
    bool set_max_batch_limit(int n) noexcept override {
        if (reject_batch_) return false;
        cur_batch_.store(n, std::memory_order_release);
        return true;
    }
    int current_batch_limit() const noexcept { return cur_batch_.load(std::memory_order_acquire); }
    MemoryMap memory_map() const override {
        if (on_memory_map) on_memory_map();
        return MemoryMap{};
    }
    LiveStats live_stats() const override {
        if (on_live_stats) on_live_stats();
        LiveStats st{};
        st.model_id = id_;
        return st;
    }
    GenerateStats generate(const Prompt& p, int, const Sampling&, std::span<const int32_t>,
                           const std::function<bool(std::span<const int32_t>)>&, CancelToken,
                           const std::function<void(int, int)>&,
                           const std::function<void(std::span<const TokenLogprob>)>&,
                           const std::function<void(int, int)>&) override {
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(p.ids.size());
        return st;
    }

    bool throw_on_sleep = false;
    std::function<void()> on_live_stats;
    std::function<void()> on_memory_map;
    std::function<void()> on_sleep;
    std::function<void()> on_destroy;

  private:
    std::string id_;
    std::atomic<int>& live_count_;
    std::atomic<int>& max_live_;
    int max_batch_ = 4;
    bool reject_batch_ = false;
    std::size_t vram_bytes_ = 0;
    bool parked_ = false;
    std::atomic<int> cur_batch_{4};
};

void test_f4d_router_c02_c05_invariants() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();

    // C02-01: Throwing evict_or_park_victim rolls back cleanly without deadlocking target/victim.
    {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.queue_timeout_s = 5.0;
        if (os::supports_vmm_ram_parking()) {
            opts.ram_park_budget_bytes = std::size_t{1} << 30;
            opts.ram_floor_bytes = 0;
        }
        serve::ModelRouter router(
            {make_spec("v-a", {0}), make_spec("v-b", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                auto eng = std::make_unique<TrackingEngine>(spec.id, 0, live, max_live);
                if (spec.id == "v-a") eng->throw_on_sleep = true;
                return {std::move(eng), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("v-a").ok());
        // Evicting v-a throws in sleep_to_ram -> falls back to full unload cleanly and loads v-b.
        SEPPIA_TEST_CHECK(router.load("v-b").ok());
        SEPPIA_TEST_CHECK(router.is_ready("v-b"));
        SEPPIA_TEST_CHECK(!router.is_ready("v-a"));
        SEPPIA_TEST_EQ(max_live.load(std::memory_order_acquire), 1);
        router.close();
    }

    // C02-02 + C02-03 + C05-02: SlotPin blocks reload_with_loras until list() exits,
    // and old Engine destructor completes BEFORE factory_(next_spec) runs (live <= 1 always).
    {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        std::promise<void> in_stats_p;
        auto in_stats_f = in_stats_p.get_future();
        std::promise<void> release_stats_p;
        auto release_stats_f = release_stats_p.get_future().share();
        std::atomic<bool> hooked{false};
        std::atomic<bool> first_destroyed{false};
        std::atomic<bool> saw_old_alive_in_factory{false};
        std::atomic<int> build_idx{0};

        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.queue_timeout_s = 5.0;
        serve::ModelRouter router(
            {make_spec("lease-m", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                const int idx = build_idx.fetch_add(1, std::memory_order_acq_rel);
                if (idx > 0 && !first_destroyed.load(std::memory_order_acquire)) {
                    saw_old_alive_in_factory.store(true, std::memory_order_release);
                }
                auto eng = std::make_unique<TrackingEngine>(spec.id, 0, live, max_live);
                if (idx == 0) {
                    eng->on_live_stats = [&] {
                        if (!hooked.exchange(true, std::memory_order_acq_rel)) {
                            in_stats_p.set_value();
                            (void)release_stats_f.wait_for(std::chrono::seconds(5));
                        }
                    };
                    eng->on_destroy = [&] {
                        first_destroyed.store(true, std::memory_order_release);
                    };
                }
                return {std::move(eng), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("lease-m").ok());

        std::thread reader([&] { (void)router.list(); });
        SEPPIA_TEST_CHECK(in_stats_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        serve::RouterResult reload_res{};
        std::thread reloader([&] {
            reload_res = router.reload_with_loras(
                "lease-m", {LoraAdapterSpec{"a1", "a1.safetensors", 1.0f}});
        });
        release_stats_p.set_value();
        reader.join();
        reloader.join();
        SEPPIA_TEST_CHECK(reload_res.ok());
        SEPPIA_TEST_CHECK(!saw_old_alive_in_factory.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(max_live.load(std::memory_order_acquire), 1);
        router.close();
    }

    // C02-04 + C05-03: ~ModelRouter / close() waits for in-flight factory_() (in_flight_ops_ barrier).
    {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        std::promise<void> in_factory_p;
        auto in_factory_f = in_factory_p.get_future();
        std::promise<void> release_factory_p;
        auto release_factory_f = release_factory_p.get_future().share();
        std::atomic<int> call_n{0};

        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.queue_timeout_s = 5.0;
        auto router = std::make_unique<serve::ModelRouter>(
            std::vector<serve::ModelSpec>{make_spec("close-uaf", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                if (call_n.fetch_add(1, std::memory_order_acq_rel) == 1) {
                    in_factory_p.set_value();
                    (void)release_factory_f.wait_for(std::chrono::seconds(5));
                }
                return {std::make_unique<TrackingEngine>(spec.id, 0, live, max_live), fmt};
            });
        SEPPIA_TEST_CHECK(router->load("close-uaf").ok());

        serve::RouterResult reload_res{};
        std::thread reloader([&] {
            reload_res = router->reload_with_loras(
                "close-uaf", {LoraAdapterSpec{"l1", "l1.safetensors", 1.0f}});
        });
        SEPPIA_TEST_CHECK(in_factory_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        serve::ModelRouter* raw_router = router.get();
        std::atomic<bool> destroyed{false};
        std::thread destroyer([&] {
            router.reset();
            destroyed.store(true, std::memory_order_release);
        });
        const auto wait_dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < wait_dl) {
            if (raw_router->try_acquire_ready("close-uaf").status.error ==
                serve::RouterError::server_draining) {
                break;
            }
            std::this_thread::yield();
        }
        SEPPIA_TEST_CHECK(!destroyed.load(std::memory_order_acquire));
        release_factory_p.set_value();
        reloader.join();
        destroyer.join();
        SEPPIA_TEST_CHECK(destroyed.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(reload_res.error, serve::RouterError::server_draining);
        SEPPIA_TEST_EQ(live.load(std::memory_order_acquire), 0);
    }

    // C02-06: Per-device PendingSwapGuard does NOT freeze disjoint card 0 when card 1 swaps,
    // and concurrent acquire() waiter classifies begin_drain() as server_draining (not load_failed).
    {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        std::promise<void> card1_loading_p;
        auto card1_loading_f = card1_loading_p.get_future();
        std::promise<void> release_card1_p;
        auto release_card1_f = release_card1_p.get_future().share();

        serve::RouterOptions opts;
        opts.max_loaded_models = 2;
        opts.queue_timeout_s = 5.0;
        serve::ModelRouter router(
            {make_spec("c0-a", {0}), make_spec("c1-a", {1}), make_spec("c1-b", {1})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                if (spec.id == "c1-b") {
                    card1_loading_p.set_value();
                    (void)release_card1_f.wait_for(std::chrono::seconds(5));
                }
                return {std::make_unique<TrackingEngine>(spec.id, spec.device_indices[0], live,
                                                         max_live),
                        fmt};
            });
        SEPPIA_TEST_CHECK(router.load("c0-a").ok());
        SEPPIA_TEST_CHECK(router.load("c1-a").ok());

        serve::AcquireResult c1b_res{};
        std::thread swapper([&] { c1b_res = router.acquire("c1-b"); });
        SEPPIA_TEST_CHECK(card1_loading_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        // Card 0 MUST remain immediately acquirable while card 1 swaps c1-a -> c1-b!
        auto c0_fast = router.try_acquire_ready("c0-a");
        SEPPIA_TEST_CHECK(c0_fast.status.ok() && c0_fast.lease);
        c0_fast.lease.release();

        serve::AcquireResult waiter_res{};
        std::thread waiter([&] { waiter_res = router.acquire("c1-b"); });
        router.begin_drain();
        release_card1_p.set_value();
        swapper.join();
        waiter.join();
        SEPPIA_TEST_EQ(c1b_res.status.error, serve::RouterError::server_draining);
        SEPPIA_TEST_EQ(waiter_res.status.error, serve::RouterError::server_draining);
        router.close();
    }

    // C02-07: set_max_batch_limit rolls back engine 0 if engine 1 rejects.
    {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        TrackingEngine* eng0_ptr = nullptr;
        serve::RouterOptions opts;
        opts.max_loaded_models = 2;
        serve::ModelRouter router(
            {make_spec("mb-0", {0}), make_spec("mb-1", {1})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                const bool reject = (spec.id == "mb-1");
                auto eng = std::make_unique<TrackingEngine>(spec.id, spec.device_indices[0], live,
                                                            max_live, 4, reject);
                if (spec.id == "mb-0") eng0_ptr = eng.get();
                return {std::move(eng), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("mb-0").ok());
        SEPPIA_TEST_CHECK(router.load("mb-1").ok());
        SEPPIA_TEST_CHECK(eng0_ptr != nullptr);
        SEPPIA_TEST_CHECK(!router.set_max_batch_limit(2));
        SEPPIA_TEST_EQ(eng0_ptr->current_batch_limit(), 4);
        router.close();
    }

    // C02-05: Concurrent multi-card RAM parking atomically enforces ram_park_budget_bytes.
    if (os::supports_vmm_ram_parking()) {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        std::barrier sleep_gate(2);
        serve::RouterOptions opts;
        opts.max_loaded_models = 2;
        opts.ram_park_budget_bytes = std::size_t{96} << 20;
        opts.ram_floor_bytes = 0;
        opts.mem_avail_fn = [] { return std::size_t{16} << 30; };
        serve::ModelRouter router(
            {make_spec("pk-0", {0}), make_spec("pk-1", {1})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                auto eng = std::make_unique<TrackingEngine>(spec.id, spec.device_indices[0], live,
                                                            max_live, 4, false,
                                                            std::size_t{64} << 20);
                return {std::move(eng), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("pk-0").ok());
        SEPPIA_TEST_CHECK(router.load("pk-1").ok());
        serve::RouterResult r0{};
        serve::RouterResult r1{};
        std::thread t0([&] {
            sleep_gate.arrive_and_wait();
            r0 = router.sleep("pk-0");
        });
        std::thread t1([&] {
            sleep_gate.arrive_and_wait();
            r1 = router.sleep("pk-1");
        });
        t0.join();
        t1.join();
        const int ok_count = (r0.ok() ? 1 : 0) + (r1.ok() ? 1 : 0);
        SEPPIA_TEST_EQ(ok_count, 1);
        SEPPIA_TEST_CHECK(router.parked_bytes() <= opts.ram_park_budget_bytes);
        router.close();
    }

    {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        std::promise<void> in_read_p;
        auto in_read_f = in_read_p.get_future();
        std::promise<void> release_read_p;
        auto release_read_f = release_read_p.get_future().share();
        std::atomic<bool> read_entered{false};

        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.queue_timeout_s = 5.0;
        serve::ModelRouter router(
            {make_spec("np-a", {0}), make_spec("np-b", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                auto eng = std::make_unique<TrackingEngine>(spec.id, spec.device_indices[0], live,
                                                            max_live);
                if (spec.id == "np-a") {
                    eng->on_memory_map = [&] {
                        if (!read_entered.exchange(true, std::memory_order_acq_rel)) {
                            in_read_p.set_value();
                        }
                        (void)release_read_f.wait_for(std::chrono::seconds(5));
                    };
                }
                return {std::move(eng), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("np-a").ok());

        std::thread reader([&] { (void)router.memory_map("np-a"); });
        SEPPIA_TEST_CHECK(in_read_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        std::atomic<uint8_t> cancel_1{0};
        serve::AcquireResult res_1{};
        std::thread t1([&] { res_1 = router.acquire("np-b", CancelToken{&cancel_1}); });

        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < dl) {
            const auto snap = router.find("np-b");
            if (snap.has_value() && snap->state == serve::ModelState::loading) break;
            std::this_thread::yield();
        }
        const auto snap_loading = router.find("np-b");
        SEPPIA_TEST_CHECK(snap_loading.has_value() &&
                          snap_loading->state == serve::ModelState::loading);

        serve::AcquireResult res_2{};
        std::thread t2([&] { res_2 = router.acquire("np-b"); });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        cancel_1.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                       std::memory_order_release);
        t1.join();
        SEPPIA_TEST_EQ(res_1.status.error, serve::RouterError::queue_timeout);

        release_read_p.set_value();
        reader.join();
        t2.join();
        SEPPIA_TEST_CHECK(res_2.status.ok() && res_2.lease);
        res_2.lease.release();
        router.close();
    }

    if (os::supports_vmm_ram_parking()) {
        serve::RouterOptions opts;
        opts.max_loaded_models = 1;
        opts.ram_park_budget_bytes = 1;
        opts.ram_floor_bytes = std::size_t{1} << 50;
        serve::ModelRouter router(
            {make_spec("no-park", {0})}, opts,
            [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                test::ContractConfig cfg;
                cfg.model_id = spec.id;
                cfg.device_index = 0;
                cfg.resident_vram_bytes = std::size_t{20} << 30;
                cfg.supports_ram_park = false;
                return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("no-park").ok());
        const auto sr = router.sleep("no-park");
        SEPPIA_TEST_EQ(sr.error, serve::RouterError::unsupported);
        const auto snap = router.find("no-park");
        SEPPIA_TEST_CHECK(snap.has_value() && snap->state == serve::ModelState::ready);
        router.close();
    }
}

void test_dynamic_lora_names() {
    const auto fmt = test::make_qwen4_chat_format();
    const auto open = [&](std::vector<serve::ModelSpec> specs) {
        return std::make_unique<serve::ModelRouter>(
            std::move(specs), serve::RouterOptions{},
            [&](const serve::ModelSpec& spec) { return make_fake_loaded(spec, fmt); });
    };
    serve::ModelSpec base = make_spec("base");
    base.engine_options.loras = {{"poet", "/tmp/p.gguf"}, {"coder", "/tmp/c.gguf"}};
    SEPPIA_TEST_CHECK(!open({base})->serves("poet") && open({base})->has_single_name());

    base.engine_options.lora_mode = LoraMode::dynamic;
    const auto router = open({base, make_spec("other")});
    for (const auto& [name, lora] : {std::pair{"coder", 1}, std::pair{"base", -1}, std::pair{"poet", 0}}) {
        const auto acquired = router->acquire(name);
        SEPPIA_TEST_CHECK(acquired.status.ok());
        SEPPIA_TEST_EQ(acquired.lease->model_id, std::string("base"));
        SEPPIA_TEST_EQ(acquired.lease.lora_of(name).value(), lora);
        SEPPIA_TEST_CHECK(!acquired.lease.lora_of("poet2").has_value());
        SEPPIA_TEST_EQ(router->find(name).value().id, std::string("base"));
    }
    SEPPIA_TEST_CHECK(router->acquire("poet2").status.error == serve::RouterError::unknown_model);
    SEPPIA_TEST_CHECK(!router->has_model("poet") && !open({base})->has_single_name());

    SEPPIA_TEST_CHECK(router->reload_with_loras("base", {{"coder", "/tmp/c.gguf"}}).ok());
    SEPPIA_TEST_CHECK(!router->serves("poet"));
    SEPPIA_TEST_EQ(router->acquire("coder").lease.lora_of("coder").value(), 0);
    for (const char* taken : {"base", "other"}) {
        SEPPIA_TEST_CHECK(!router->reload_with_loras("base", {{taken, "/tmp/c.gguf"}}).ok());
    }

    SEPPIA_TEST_THROWS((void)open({base, make_spec("poet")}), std::invalid_argument);

    serve::ModelSpec second = base;
    second.id = "second";
    second.engine_options.loras.clear();
    int opens = 0;
    bool is_healthy = true;
    serve::ModelRouter swapping({base}, serve::RouterOptions{}, [&](const serve::ModelSpec& spec) {
        ++opens;
        test::ContractConfig config;
        config.model_id = spec.id;
        is_healthy = true;
        config.is_healthy = [&] { return is_healthy; };
        config.on_set_loras = [&](std::span<const LoraAdapterSpec> loras) {
            if (!loras.empty() && loras[0].id == "broken") throw std::runtime_error("bad adapter");
            if (!loras.empty() && loras[0].id == "fatal") {
                is_healthy = false;
                throw std::runtime_error("device lost");
            }
            return true;
        };
        return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(config)), fmt};
    });
    const auto hash = [&] { return swapping.acquire("base").lease->model_hash; };
    const uint64_t before = hash();
    SEPPIA_TEST_CHECK(swapping.reload_with_loras("base", {{"novel", "/tmp/n.gguf"}}).ok());
    SEPPIA_TEST_CHECK(swapping.serves("novel") && !swapping.serves("poet") && hash() == before);
    SEPPIA_TEST_CHECK(!swapping.reload_with_loras("base", {{"broken", "/tmp/b.gguf"}}).ok());
    SEPPIA_TEST_CHECK(swapping.serves("novel") && !swapping.serves("broken") && hash() == before);
    SEPPIA_TEST_EQ(opens, 1);
    SEPPIA_TEST_CHECK(!swapping.reload_with_loras("base", {{"fatal", "/tmp/f.gguf"}}).ok());
    SEPPIA_TEST_CHECK(swapping.serves("novel") && !swapping.serves("fatal") && is_healthy);
    SEPPIA_TEST_EQ(opens, 2);

    std::promise<void> loading, release;
    std::atomic<int> loads{0};
    serve::ModelRouter racing({base, second}, serve::RouterOptions{}, [&](const serve::ModelSpec& spec) {
        if (loads.fetch_add(1) == 1) {
            loading.set_value();
            release.get_future().wait();
        }
        return make_fake_loaded(spec, fmt);
    });
    SEPPIA_TEST_CHECK(racing.load("base").ok());
    std::thread first([&] {
        SEPPIA_TEST_CHECK(racing.reload_with_loras("base", {{"novel", "/tmp/n.gguf"}}).ok());
    });
    loading.get_future().wait();
    SEPPIA_TEST_CHECK(!racing.reload_with_loras("second", {{"novel", "/tmp/n.gguf"}}).ok());
    release.set_value();
    first.join();
    SEPPIA_TEST_CHECK(!racing.reload_with_loras("second", {{"novel", "/tmp/n.gguf"}}).ok());
    SEPPIA_TEST_CHECK(racing.reload_with_loras("second", {{"other", "/tmp/n.gguf"}}).ok());
}

}  // namespace

int main() {
    return seppia::test::run("serve_router", [] {
        test_card_exclusivity_and_lru_eviction();
        test_anti_thrash_cancel_timeout_and_lease_lifetime();
        test_factory_throw_rollback();
        test_ram_park_and_watchdog();
        test_validate_router_options_wddm_and_duplicates();
        test_concurrent_16_thread_tsan_hammer();
        test_router_concurrent_sleep_lora_reload_and_error_epoch();
        test_wave_r4_reload_sleep_close_races_park_budget_and_max_batch_clamp();
        test_f4d_router_c02_c05_invariants();
        test_dynamic_lora_names();
    });
}
