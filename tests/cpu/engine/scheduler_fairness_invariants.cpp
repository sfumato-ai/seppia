#include "core/admission.h"
#include "engine/loop.h"
#include "engine/plan.h"
#include "engine/scheduler.h"
#include "seppia/model_config.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

class VirtualClock {
  public:
    std::chrono::steady_clock::time_point now() const noexcept {
        return std::chrono::steady_clock::time_point(
            std::chrono::microseconds(us_.load(std::memory_order_acquire)));
    }
    void advance_us(int64_t delta_us) noexcept {
        us_.fetch_add(delta_us, std::memory_order_acq_rel);
    }
    int64_t current_us() const noexcept { return us_.load(std::memory_order_acquire); }

  private:
    std::atomic<int64_t> us_{1'000'000};
};

class TimedMockRuntime final : public models::ModelRuntime {
  public:
    TimedMockRuntime(VirtualClock& clk, int max_slots, int max_pages, double prefill_us_per_tok,
                     int64_t decode_step_us)
        : clock_(clk),
          prefill_us_per_tok_(prefill_us_per_tok),
          decode_step_us_(decode_step_us) {
        cfg_ = ModelConfig::qwen4_35b_a3b();
        cfg_.vocab_size = 1024;
        spec_.max_slots = max_slots;
        spec_.recommended_max_slots = max_slots;
        spec_.page_tokens = 16;
        spec_.kv_page_bytes = 64 * std::size_t{1024};
        spec_.max_kv_pages = max_pages;
        spec_.mapped_kv_pages = max_pages;
        spec_.checkpoint_slots = 0;
        spec_.max_spec_verify_rows = 0;
        slot_pos_.assign(static_cast<std::size_t>(max_slots), 0);
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x43700001ULL; }
    std::string_view family_name() const noexcept override { return "timed_mock"; }
    std::string_view default_model_id() const noexcept override { return "timed-mock"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return spec_.max_kv_pages * spec_.page_tokens; }
    void clamp_max_ctx_tokens(int) override {}
    kv::Format kv_format() const noexcept override { return kv_format_override_; }
    void set_kv_format(kv::Format fmt) noexcept { kv_format_override_ = fmt; }
    void set_branch_mode(models::BranchMode mode, int ckpt_slots) noexcept {
        spec_.branch_mode = mode;
        spec_.checkpoint_slots = ckpt_slots;
    }
    void set_vmm_grow(int initial_pages, int reserved_pages, bool exhaust_on_grow) noexcept {
        spec_.mapped_kv_pages = initial_pages;
        spec_.max_kv_pages = reserved_pages;
        exhaust_on_grow_.store(exhaust_on_grow, std::memory_order_release);
    }
    int grow_kv_pages(int target_pages, int = 0) override {
        if (exhaust_on_grow_.load(std::memory_order_acquire)) {
            throw admission::Exhausted({}, "synthetic VMM exhaustion");
        }
        spec_.mapped_kv_pages =
            std::min(spec_.max_kv_pages, std::max(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    int shrink_kv_pages(int target_pages, bool = false) override {
        spec_.mapped_kv_pages = std::max(0, std::min(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    models::BatchSpec batch_spec() const noexcept override { return spec_; }
    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
    void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}
    void copy_slot(models::SlotRef, models::SlotRef) override {}
    void clear_caches() override {}
    models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }
    void init_batch_pool(const models::PoolConfig& cfg) override {
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        slot_pos_.assign(static_cast<std::size_t>(cfg.max_slots), 0);
    }
    void reset_state() override { std::fill(slot_pos_.begin(), slot_pos_.end(), 0); }
    void reset_slot(int32_t slot_id) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_pos_.size()) {
            slot_pos_[static_cast<std::size_t>(slot_id)] = 0;
        }
    }

    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        const int n = static_cast<int>(req.tokens.size());
        if (n >= 128) huge_prefill_chunks_.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard lk(rec_mu_);
            recorded_chunks_.push_back(n);
        }
        clock_.advance_us(static_cast<int64_t>(static_cast<double>(n) * prefill_us_per_tok_));
        slot_pos_[static_cast<std::size_t>(req.slot_id)] = req.start_pos + n;
        return models::PrefillResult{
            .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
            .processed_tokens = n,
            .cancelled = false,
        };
    }

    models::SlotSampleResult sample_slot_logits(int32_t slot_id, const models::SlotSampling&,
                                                const uint32_t*, int) override {
        const int p = slot_pos_[static_cast<std::size_t>(slot_id)];
        return models::SlotSampleResult{(p % 500) + 1, models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        clock_.advance_us(decode_step_us_);
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 1);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 1);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            slot_pos_[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + 1;
            sampled_out_[static_cast<std::size_t>(si.offset_rows)] = (si.seq_tokens % 500) + 1;
        }
        return models::BatchResult{
            .sampled_tokens = sampled_out_,
            .slot_accepted_tokens = accepted_out_,
            .slot_errors = errors_out_,
        };
    }

    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logit_; }
    const float* run_step_eager(int) override { return &dummy_logit_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return &dummy_logit_; }
    models::SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                                      std::span<const int32_t>, draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>&,
                                      CancelToken, std::span<const int32_t>,
                                      const models::SpecRoundHook*) override {
        return {};
    }
    void copy_logits_to_host(const float*, std::span<float> out) const override {
        std::fill(out.begin(), out.end(), 0.0f);
    }
    int effective_prefill_chunk_tokens() const noexcept override { return effective_chunk_override_; }
    void set_effective_chunk_override(int v) noexcept { effective_chunk_override_ = v; }

    std::vector<int> recorded_chunks() const {
        std::lock_guard lk(rec_mu_);
        return recorded_chunks_;
    }
    int huge_prefill_chunks() const noexcept {
        return huge_prefill_chunks_.load(std::memory_order_acquire);
    }

  private:
    VirtualClock& clock_;
    std::atomic<int> huge_prefill_chunks_{0};
    int effective_chunk_override_ = 0;
    double prefill_us_per_tok_ = 250.0;
    int64_t decode_step_us_ = 10'000;
    kv::Format kv_format_override_ = kv::Format::fp8;
    std::atomic<bool> exhaust_on_grow_{false};
    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    std::array<int, 1> widths_{1};
    models::BatchSpec spec_{};
    std::vector<int> slot_pos_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<models::SlotError> errors_out_;
    mutable std::mutex rec_mu_;
    std::vector<int> recorded_chunks_;
    float dummy_logit_ = 0.0f;
};

void run_c3_fairness_case(int itl_target_ms, double max_p95_ms) {
    VirtualClock clk;
    // 4,000 tok/s prefill (250 us/tok), 100 tok/s decode (10 ms/step), 4096 prefill chunk
    TimedMockRuntime rt(clk, /*max_slots=*/4, /*max_pages=*/12288, 250.0, 10'000);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 4096;
    lcfg.itl_target_ms = itl_target_ms;
    engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, [&] { return clk.now(); });

    std::mutex mu;
    std::condition_variable cv;
    bool decoder_started = false;
    bool prefills_admitted = false;
    std::vector<int64_t> token_times_us;
    int64_t overlap_start_us = 0;
    int64_t overlap_end_us = 0;
    int overlap_tokens = 0;
    std::atomic<int> prefills_done{0};

    std::vector<int32_t> dec_prompt(64, 42);
    std::thread dec_thread([&] {
        (void)loop.generate(
            Prompt{dec_prompt, {}}, /*max_new_tokens=*/10000, Sampling{}, {},
            [&](std::span<const int32_t> toks) {
                const int64_t now_us = clk.current_us();
                std::unique_lock lk(mu);
                if (!decoder_started) {
                    decoder_started = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return prefills_admitted; });
                } else if (rt.huge_prefill_chunks() >= 1 &&
                           prefills_done.load(std::memory_order_acquire) < 2) {
                    if (overlap_start_us == 0) {
                        overlap_start_us = now_us;
                    } else {
                        overlap_tokens += static_cast<int>(toks.size());
                        overlap_end_us = now_us;
                    }
                    token_times_us.push_back(now_us);
                }
                return prefills_done.load(std::memory_order_acquire) < 2;
            });
    });

    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return decoder_started; });
    }

    std::vector<int32_t> huge_a(65536, 100);
    std::vector<int32_t> huge_b(65536, 200);
    std::atomic<int> last_prog_a{0};
    std::atomic<int> last_prog_b{0};
    bool mono_a = true;
    bool mono_b = true;

    std::thread pre_a([&] {
        (void)loop.generate(
            Prompt{huge_a, {}}, 1, Sampling{}, {}, {}, {}, {}, {},
            [&](int done, int) {
                if (done < last_prog_a.exchange(done)) mono_a = false;
            });
        prefills_done.fetch_add(1, std::memory_order_acq_rel);
    });
    std::thread pre_b([&] {
        (void)loop.generate(
            Prompt{huge_b, {}}, 1, Sampling{}, {}, {}, {}, {}, {},
            [&](int done, int) {
                if (done < last_prog_b.exchange(done)) mono_b = false;
            });
        prefills_done.fetch_add(1, std::memory_order_acq_rel);
    });

    {
        std::lock_guard lk(mu);
        prefills_admitted = true;
    }
    cv.notify_all();

    pre_a.join();
    pre_b.join();
    dec_thread.join();

    SEPPIA_TEST_CHECK(mono_a && mono_b);
    SEPPIA_TEST_CHECK(overlap_tokens >= 10);
    const double overlap_s =
        static_cast<double>(overlap_end_us - overlap_start_us) / 1'000'000.0;
    const double decode_tok_s = overlap_s > 0.0 ? (static_cast<double>(overlap_tokens) / overlap_s)
                                                : 0.0;
    std::vector<double> itls_ms;
    for (std::size_t i = 1; i < token_times_us.size(); ++i) {
        itls_ms.push_back(static_cast<double>(token_times_us[i] - token_times_us[i - 1]) / 1000.0);
    }
    std::sort(itls_ms.begin(), itls_ms.end());
    const double p95_ms =
        itls_ms.empty() ? 0.0
                        : itls_ms[std::min(itls_ms.size() - 1, (itls_ms.size() * 95) / 100)];

    std::cerr << "[INFO #437] itl_target_ms=" << itl_target_ms
              << " overlap_tokens=" << overlap_tokens << " overlap_s=" << overlap_s
              << " decode_tok_s=" << decode_tok_s << " p95_itl_ms=" << p95_ms << "\n";

    SEPPIA_TEST_CHECK(decode_tok_s >= 25.0);
    SEPPIA_TEST_CHECK(p95_ms <= max_p95_ms);
}

void test_solo_prefill_zero_regression() {
    VirtualClock clk;
    TimedMockRuntime rt(clk, /*max_slots=*/4, /*max_pages=*/2048, 250.0, 10'000);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 4096;
    lcfg.itl_target_ms = 0;
    engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, [&] { return clk.now(); });

    std::vector<int32_t> solo_prompt(16384, 7);
    const GenerateStats st = loop.generate(Prompt{solo_prompt, {}}, 1, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(st.generated_tokens, 1);
    const std::vector<int> chunks = rt.recorded_chunks();
    SEPPIA_TEST_EQ(chunks.size(), std::size_t{4});
    for (int c : chunks) SEPPIA_TEST_EQ(c, 4096);
}

void test_concurrency_matrix_and_cancel() {
    for (int concurrency : {2, 4, 8}) {
        VirtualClock clk;
        TimedMockRuntime rt(clk, /*max_slots=*/8, /*max_pages=*/8192, 250.0, 10'000);
        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 2048;
        lcfg.itl_target_ms = 0;
        engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, [&] { return clk.now(); });

        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(concurrency));
        std::atomic<int> completed{0};
        for (int i = 0; i < concurrency; ++i) {
            threads.emplace_back([&, i] {
                const std::size_t plen = (i % 2 == 0) ? 4096u : 64u;
                std::vector<int32_t> prompt(plen, 10 + i);
                std::atomic<uint8_t> cancel_flag{0};
                const bool cancel_early = (concurrency == 4 && i == 2);
                const GenerateStats st = loop.generate(
                    Prompt{prompt, {}}, 12, Sampling{}, {},
                    [&](std::span<const int32_t>) {
                        if (cancel_early) {
                            cancel_flag.store(
                                static_cast<uint8_t>(CancelReason::client_disconnect),
                                std::memory_order_release);
                            return false;
                        }
                        return true;
                    },
                    CancelToken{&cancel_flag});
                if (!cancel_early) SEPPIA_TEST_EQ(st.generated_tokens, 12);
                completed.fetch_add(1, std::memory_order_acq_rel);
            });
        }
        for (auto& th : threads) th.join();
        SEPPIA_TEST_EQ(completed.load(std::memory_order_acquire), concurrency);
    }
}

void test_effective_prefill_chunk_cap_propagation() {
    VirtualClock clk;
    TimedMockRuntime rt(clk, /*max_slots=*/4, /*max_pages=*/2048, 250.0, 10'000);
    rt.set_effective_chunk_override(2048);
    const int profile_chunk = 4096;
    const int rt_chunk = rt.effective_prefill_chunk_tokens();
    const int eff_chunk = rt_chunk > 0 ? std::min(profile_chunk, rt_chunk) : profile_chunk;
    SEPPIA_TEST_EQ(eff_chunk, 2048);

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = eff_chunk;
    engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, [&] { return clk.now(); });

    std::vector<int32_t> prompt(6144, 55);
    const GenerateStats st = loop.generate(Prompt{prompt, {}}, 1, Sampling{}, {}, {});
    SEPPIA_TEST_EQ(st.generated_tokens, 1);
    const std::vector<int> chunks = rt.recorded_chunks();
    SEPPIA_TEST_EQ(chunks.size(), std::size_t{3});
    for (int c : chunks) SEPPIA_TEST_EQ(c, 2048);
}

class LoopBackedEngine final : public Engine {
  public:
    LoopBackedEngine(engine::Loop& loop, int max_ctx, int max_slots)
        : loop_(loop), max_ctx_(max_ctx), max_slots_(max_slots) {}

    std::string_view model_id() const noexcept override { return "loop-backed-mock"; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    bool has_vision() const noexcept override { return false; }
    int max_batch_slots() const noexcept override { return max_slots_; }
    LiveStats live_stats() const override { return {}; }

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        const std::function<void(int, int)>& on_prefill,
        const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs,
        const std::function<void(int, int)>& on_prefill_progress) override {
        return loop_.generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel,
                              on_prefill, on_token_logprobs, on_prefill_progress);
    }

  private:
    engine::Loop& loop_;
    int max_ctx_ = 0;
    int max_slots_ = 1;
};

void test_issue604_scheduler_close_with_real_loop() {
    VirtualClock clk;
    TimedMockRuntime rt(clk, /*max_slots=*/2, /*max_pages=*/64, 50.0, 2'000);
    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 256;
    lcfg.idle_vmm_reclaim_ms = 0;
    engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, [&] { return clk.now(); });
    LoopBackedEngine engine(loop, rt.max_ctx_tokens(), 2);
    Scheduler sched(engine, {}, 4);

    std::vector<std::shared_ptr<Job>> jobs;
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> prompt(i == 0 ? 640u : 256u, 20 + i);
        auto job = std::make_shared<Job>(std::move(prompt), 100000, Sampling{.temperature = 0.0f});
        SEPPIA_TEST_CHECK(sched.submit(job));
        jobs.push_back(std::move(job));
    }

    int got_tokens = 0;
    bool job0_saw_end = false;
    const auto wait_start = std::chrono::steady_clock::now();
    while (got_tokens == 0 && !job0_saw_end &&
           std::chrono::steady_clock::now() - wait_start < std::chrono::seconds(5)) {
        const JobBatch b = jobs[0]->take(std::chrono::milliseconds(50));
        got_tokens += static_cast<int>(b.tokens.size());
        if (b.end) job0_saw_end = true;
    }
    SEPPIA_TEST_CHECK(got_tokens >= 1);

    const auto close_t0 = std::chrono::steady_clock::now();
    auto close_fut = std::async(std::launch::async, [&] { sched.close(); });
    const bool closed_fast =
        (close_fut.wait_for(std::chrono::milliseconds(2000)) == std::future_status::ready);
    if (!closed_fast) loop.stop();
    close_fut.get();
    const double close_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - close_t0)
            .count();

    SEPPIA_TEST_CHECK(closed_fast);
    SEPPIA_TEST_CHECK(close_ms < 2000.0);
    for (std::size_t idx = 0; idx < jobs.size(); ++idx) {
        bool saw_end = (idx == 0) && job0_saw_end;
        const auto d_start = std::chrono::steady_clock::now();
        while (!saw_end && std::chrono::steady_clock::now() - d_start < std::chrono::seconds(1)) {
            const JobBatch b = jobs[idx]->take(std::chrono::milliseconds(20));
            if (b.end) saw_end = true;
        }
        SEPPIA_TEST_CHECK(saw_end);
    }
    loop.kv_pool().verify_invariants();
}

void test_issue604_generative_64_seed_bounded_progress() {
    for (uint32_t seed = 0; seed < 64; ++seed) {
        std::mt19937 rng(0x60400000u + seed);
        const kv::Format fmt = ((seed & 1u) == 0u) ? kv::Format::fp8 : kv::Format::k8v4;
        const bool checkpointed = ((seed & 2u) != 0u);
        const bool vmm_exhaust = ((seed & 4u) != 0u);
        const int scenario = static_cast<int>((seed >> 3u) % 3u);

        const int max_slots = (scenario == 2) ? 4 : 2;
        const int mapped_pages = 256;
        const int reserved_pages = vmm_exhaust ? 512 : 256;

        VirtualClock clk;
        TimedMockRuntime rt(clk, max_slots, reserved_pages, 20.0, 500);
        rt.set_kv_format(fmt);
        rt.set_branch_mode(
            checkpointed ? models::BranchMode::checkpointed : models::BranchMode::any_page,
            checkpointed ? 2 : 0);
        rt.set_vmm_grow(mapped_pages, reserved_pages, /*exhaust_on_grow=*/false);

        engine::LoopConfig lcfg{};
        lcfg.prefill_chunk_tokens = 256;
        lcfg.min_park_tokens = 128;
        lcfg.idle_vmm_reclaim_ms = 0;
        engine::Loop loop(rt, nullptr, nullptr, lcfg, {}, [&] { return clk.now(); });

        if (scenario == 0) {
            const int base_len = 3600 + static_cast<int>(rng() % 384u);
            std::vector<int32_t> p1(static_cast<std::size_t>(base_len));
            for (int i = 0; i < base_len; ++i) {
                p1[static_cast<std::size_t>(i)] = static_cast<int32_t>(100 + (i % 700));
            }
            std::vector<int32_t> gen1;
            const GenerateStats s1 = loop.generate(
                Prompt{.ids = p1}, 16, Sampling{.temperature = 0.0f}, {},
                [&](std::span<const int32_t> t) {
                    gen1.insert(gen1.end(), t.begin(), t.end());
                    return true;
                });
            SEPPIA_TEST_CHECK(s1.generated_tokens >= 1);

            if (vmm_exhaust) rt.set_vmm_grow(mapped_pages, reserved_pages, true);
            std::vector<int32_t> p2 = p1;
            p2.insert(p2.end(), gen1.begin(), gen1.end());
            const int delta = 64 + static_cast<int>(rng() % 384u);
            for (int i = 0; i < delta; ++i) p2.push_back(4000 + i);
            bool threw = false;
            GenerateStats s2{};
            try {
                s2 = loop.generate(Prompt{.ids = p2}, 16, Sampling{.temperature = 0.0f}, {},
                                   [](std::span<const int32_t>) { return true; });
            } catch (const std::exception&) {
                threw = true;
            }
            SEPPIA_TEST_CHECK(threw || s2.generated_tokens >= 1);
            SEPPIA_TEST_CHECK(loop.kv_pool().stats().preemptions <= 4u);
        } else {
            const int n_reqs = (scenario == 1) ? 2 : 4;
            if (vmm_exhaust) rt.set_vmm_grow(mapped_pages, reserved_pages, true);
            std::vector<std::future<std::pair<bool, GenerateStats>>> futs;
            futs.reserve(static_cast<std::size_t>(n_reqs));
            for (int r = 0; r < n_reqs; ++r) {
                const int plen = (scenario == 1 && r == 0)
                                     ? (3200 + static_cast<int>(rng() % 320u))
                                     : (256 + static_cast<int>(rng() % 512u));
                const int glen = 16 + static_cast<int>(rng() % 48u);
                std::vector<int32_t> p(static_cast<std::size_t>(plen));
                for (int i = 0; i < plen; ++i) {
                    p[static_cast<std::size_t>(i)] = static_cast<int32_t>(r * 1000 + (i % 700));
                }
                futs.push_back(std::async(std::launch::async, [&, p = std::move(p), glen] {
                    try {
                        const GenerateStats st = loop.generate(
                            Prompt{.ids = p}, glen, Sampling{.temperature = 0.0f}, {},
                            [](std::span<const int32_t>) { return true; });
                        return std::make_pair(false, st);
                    } catch (const std::exception&) {
                        return std::make_pair(true, GenerateStats{});
                    }
                }));
            }
            for (auto& f : futs) {
                SEPPIA_TEST_CHECK(f.wait_for(std::chrono::seconds(5)) ==
                                  std::future_status::ready);
                const auto [threw, st] = f.get();
                SEPPIA_TEST_CHECK(threw || st.generated_tokens >= 1);
            }
            SEPPIA_TEST_CHECK(loop.kv_pool().stats().preemptions <=
                              static_cast<uint64_t>(2 * n_reqs));
        }
        SEPPIA_TEST_CHECK(loop.max_zero_progress_streak() <= 2u);
        loop.kv_pool().verify_invariants();
    }
}

}  // namespace

int main() {
    return seppia::test::run("scheduler_fairness_invariants", [] {
        test_solo_prefill_zero_regression();
        run_c3_fairness_case(/*itl_target_ms=*/0, /*max_p95_ms=*/300.0);
        run_c3_fairness_case(/*itl_target_ms=*/50, /*max_p95_ms=*/120.0);
        test_concurrency_matrix_and_cancel();
        test_effective_prefill_chunk_cap_propagation();
        test_issue604_scheduler_close_with_real_loop();
        test_issue604_generative_64_seed_bounded_progress();
    });
}
