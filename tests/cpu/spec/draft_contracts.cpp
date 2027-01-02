#include "models/common/step_plan.h"
#include "spec/plan/verify.h"
#include "spec/suffix.h"
#ifdef SEPPIA_HAS_CUDA
#include "spec/verify.h"
#endif
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace seppia {
namespace {

using namespace seppia::nn;
using namespace seppia::spec;
using seppia::kernels::SlotInput;

static_assert(std::is_trivially_copyable_v<TreeCut>);
static_assert(std::is_trivially_copyable_v<TreeNodeStats>);
static_assert(std::is_trivially_copyable_v<PassStats>);
static_assert(std::is_trivially_copyable_v<TreeMetaEma>);
static_assert(std::is_trivially_copyable_v<StateCommit>);
static_assert(std::is_trivially_copyable_v<VerifyStepRequest>);
static_assert(std::is_trivially_copyable_v<VerifyStepOutcome>);

class HostMockDrafter final : public spec::Drafter {
  public:
    bool tree_supported = false;
    int max_toks = 4;
    int max_verify = 16;
    spec::TreeCut last_tree_cut{};
    std::vector<int32_t> draft_seq{11, 12, 13};
    int propose_calls = 0;
    int advance_calls = 0;
    int commit_only_calls = 0;
    int finish_calls = 0;
    int dummy_tree_spec = 1;

    spec::Caps caps() const noexcept override {
        spec::Caps c{};
        c.kind = spec::Kind::dflash2;
        c.name = "host-mock";
        c.fingerprint_hash = 0x1234u;
        c.max_tokens = max_toks;
        c.max_verify_nodes = max_verify;
        c.has_taps = true;
        c.supports_tree = tree_supported;
        return c;
    }
    spec::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    spec::Proposal propose(int32_t, int, const spec::DraftArgs& args, Stream) override {
        ++propose_calls;
        last_tree_cut = args.tree_cut;
        if (args.commit_only) {
            ++commit_only_calls;
            return {};
        }
        spec::Proposal p{};
        p.max_tokens = std::min(max_toks, static_cast<int>(draft_seq.size()));
        p.host_count = p.max_tokens;
        if (tree_supported && last_tree_cut.target_nodes >= 4) {
            p.tree_spec_dev = &dummy_tree_spec;
        }
        return p;
    }
    spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                           const spec::DraftArgs& args, Stream) override {
        ++advance_calls;
        last_tree_cut = args.tree_cut;
        if (args.commit_only) {
            ++commit_only_calls;
            return {};
        }
        spec::Proposal p{};
        p.max_tokens = std::min(max_toks, static_cast<int>(draft_seq.size()));
        p.host_count = p.max_tokens;
        if (tree_supported && last_tree_cut.target_nodes >= 4) {
            p.tree_spec_dev = &dummy_tree_spec;
        }
        return p;
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {
        ++finish_calls;
    }
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    spec::CheckpointSpans checkpoint_spans() override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
};

void test_plan_batch_step_and_forced_match() {
    std::array<SlotInput, 2> slots{};
    slots[0].slot_id = 0;
    slots[0].token_id = 10;
    slots[0].offset_rows = 0;
    slots[0].draft_tokens = 2;
    slots[1].slot_id = 1;
    slots[1].token_id = 20;
    slots[1].offset_rows = 3;
    slots[1].draft_tokens = 1;
    const std::array<int32_t, 3> drafts{11, 12, 21};

    BatchRequest req{};
    req.slots = slots;
    req.draft_token_ids = drafts;
    req.active_slots = 2;
    req.bucket_slots = 2;
    req.total_rows = 5;
    req.verify_bucket_rows = 8;

    const models::BatchStepPlan plan = models::plan_batch_step(req, 4, 32, true, false);
    SEPPIA_TEST_EQ(plan.exec_rows, 8);
    SEPPIA_TEST_EQ(plan.capture_slots, 2);
    SEPPIA_TEST_CHECK(!plan.use_batch_tree);

    std::array<int32_t, 8> host_toks{};
    SEPPIA_TEST_CHECK(!models::fill_batch_step_host_inputs(plan, host_toks.data(), nullptr, 8));
    SEPPIA_TEST_EQ(host_toks[0], 10);
    SEPPIA_TEST_EQ(host_toks[1], 11);
    SEPPIA_TEST_EQ(host_toks[2], 12);
    SEPPIA_TEST_EQ(host_toks[3], 20);
    SEPPIA_TEST_EQ(host_toks[4], 21);

    int32_t dummy_dev_tok = 0;
    BatchRequest mixed_req = req;
    mixed_req.dev_drafts.tokens_dev = &dummy_dev_tok;
    mixed_req.dev_drafts.stride_tokens = 4;
    mixed_req.dev_drafts.slot_src_idx.fill(-1);
    mixed_req.dev_drafts.slot_src_idx[0] = 0;
    const models::BatchStepPlan mixed_plan = models::plan_batch_step(mixed_req, 4, 32, true, true);
    SEPPIA_TEST_CHECK(mixed_plan.use_device_drafts);
    std::array<int32_t, 8> mixed_toks{};
    SEPPIA_TEST_CHECK(!models::fill_batch_step_host_inputs(mixed_plan, mixed_toks.data(), nullptr, 8));
    SEPPIA_TEST_EQ(mixed_toks[0], 10);
    SEPPIA_TEST_EQ(mixed_toks[1], 0);
    SEPPIA_TEST_EQ(mixed_toks[2], 0);
    SEPPIA_TEST_EQ(mixed_toks[3], 20);
    SEPPIA_TEST_EQ(mixed_toks[4], 21);

    const std::array<int32_t, 4> batch{10, 11, 12, 99};
    const std::array<int32_t, 5> forced{10, 11, 12, 13, 14};
    VerifyStepOutcome out{};
    SEPPIA_TEST_CHECK(match_forced_draft(batch, 3, forced, 1, out));
    SEPPIA_TEST_EQ(out.accepted, 2);
    SEPPIA_TEST_EQ(out.next_token, 13);
    SEPPIA_TEST_CHECK(out.emitted_filled);
    SEPPIA_TEST_CHECK(is_tree_path(VerifyPath::tree));
    SEPPIA_TEST_CHECK(is_tree_path(VerifyPath::mega));
    SEPPIA_TEST_CHECK(!is_tree_path(VerifyPath::wide));
}

void test_flat_sources_and_suffix_pool() {
    HostMockDrafter mock;
    spec::SuffixPool suffix;
    suffix.init(2);

    SEPPIA_TEST_EQ(mock.caps().kind, spec::Kind::dflash2);
    SEPPIA_TEST_EQ(mock.caps().name, std::string_view("host-mock"));
    SEPPIA_TEST_CHECK(mock.caps().has_taps);

    const std::array<int32_t, 12> prompt{1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5};
    mock.note_prompt(prompt, nullptr, 0, nullptr);
    suffix.observe_slot(0, 0, prompt);
    const SuffixMatch m = suffix.slot(0).lookup();
    SEPPIA_TEST_CHECK(m.count >= 2 && m.tokens[0] == 6 && m.tokens[1] == 7);

    spec::DraftArgs commit_args{};
    commit_args.commit_only = true;
    (void)mock.propose(5, 12, commit_args, nullptr);
    SEPPIA_TEST_EQ(mock.propose_calls, 1);
    SEPPIA_TEST_EQ(mock.commit_only_calls, 1);

    spec::DraftArgs normal_args{};
    const spec::Proposal p = mock.propose(5, 12, normal_args, nullptr);
    SEPPIA_TEST_EQ(p.host_count, 3);
    mock.reset(nullptr);
    suffix.reset_all();
}

struct RollbackTrackingConstraint final : public TokenConstraint {
    std::vector<int32_t> pending;
    std::vector<std::vector<int32_t>> snapshots;
    int accepted_total = 0;

    bool is_active() const noexcept override { return !pending.empty(); }
    std::span<const int32_t> pending_forced_tokens() const noexcept override { return pending; }
    bool fill_bitmask(uint32_t*, int) override { return false; }
    bool try_accept(int32_t tok) override {
        snapshots.push_back(pending);
        if (!pending.empty() && pending.front() == tok) {
            pending.erase(pending.begin());
            ++accepted_total;
            return true;
        }
        return pending.empty();
    }
    void accept(int32_t tok) override { SEPPIA_TEST_CHECK(try_accept(tok)); }
    int checkpoint() const override { return static_cast<int>(snapshots.size()); }
    void rollback_to(int mark) override {
        SEPPIA_TEST_CHECK(mark >= 0 && mark <= static_cast<int>(snapshots.size()));
        if (mark < static_cast<int>(snapshots.size())) {
            pending = snapshots[static_cast<std::size_t>(mark)];
            snapshots.resize(static_cast<std::size_t>(mark));
        }
    }
};

void test_constraint_forced_rollback_and_cascade_contracts() {
    RollbackTrackingConstraint c;
    c.pending = {101, 102, 103};
    const int mark = c.checkpoint();
    const PendingForcedStep pf = take_pending_forced_tokens(&c, 50, 10, 64, {});
    SEPPIA_TEST_EQ(pf.emitted.size(), std::size_t{3});
    SEPPIA_TEST_CHECK(c.pending.empty());
    c.rollback_to(mark);
    SEPPIA_TEST_EQ(c.pending.size(), std::size_t{3});
    SEPPIA_TEST_EQ(c.pending[0], 101);
    SEPPIA_TEST_EQ(c.pending[2], 103);

    spec::TreeNodeStats st{};
    st.actual_nodes = 8;
    st.spine_len = 6;
    for (int i = 0; i < 8; ++i) {
        st.node_true_prob[i] = (i == 0) ? 1.0f : (0.95f - 0.05f * static_cast<float>(i));
        st.node_depth[i] = static_cast<int8_t>(std::min(i, 5));
        st.spine_tokens[i] = 200 + i;
    }
    TreeMetaEma meta{};
    meta.harvest(st, 5);
    SEPPIA_TEST_CHECK(meta.has_meta);
    SEPPIA_TEST_CHECK(meta.ema_exp_alt > 1.0f && meta.ema_exp_alt < meta.ema_exp_full);
    SEPPIA_TEST_CHECK(tree_deep_prob(st) >= 0.65f);

    Timing timing{};
    timing.configure(false, false);
    for (int i = 0; i < 4; ++i) {
        timing.observe_latency(1, 5, true, 10.0f);
        timing.observe_latency(1, 8, true, 12.0f);
        timing.observe_latency(1, 16, false, 14.0f);
    }
    DraftBudget b_cas{};
    b_cas.timing = &timing;
    b_cas.stops = make_stop_config(SpecMode::auto_pick, 32, 0.05f, 1.05f);
    SEPPIA_TEST_CHECK(should_try_cascade(b_cas, tree_deep_prob(st), meta.ema_exp_full, 8, 16));
    SEPPIA_TEST_CHECK(should_commit_cascade(b_cas, meta.ema_exp_full, meta.ema_exp_full + 2.5f, 8, 16));
    SEPPIA_TEST_CHECK(!should_commit_cascade(b_cas, meta.ema_exp_full, meta.ema_exp_full + 0.1f, 8, 16));
}

#ifdef SEPPIA_HAS_CUDA
void test_run_verify_raii_unwind_and_commit_only_cpu() {
    class MockVerifyModel final : public VerifyModel {
      public:
        int throw_on_step = -1;
        int throw_on_commit = -1;
        int step_calls = 0;
        int commit_calls = 0;

        VerifyCaps caps(const Sampling&, bool) const noexcept override { return VerifyCaps::none; }
        VerifyStepOutcome verify_step(const VerifyStepRequest& req, Drafter*) override {
            ++step_calls;
            if (throw_on_step > 0 && step_calls == throw_on_step) {
                throw std::runtime_error("injected_verify_step_throw");
            }
            VerifyStepOutcome out{};
            out.verified_rows = req.m;
            if (!match_forced_draft(req.tokens, std::max(0, req.m - 1), req.forced_tokens,
                                    req.generated_tokens, out)) {
                out.next_token = 1;
                out.emitted[0] = 1;
                out.emitted_filled = true;
            }
            return out;
        }
        void commit_and_overlap(const StateCommit&, FunctionRef<void()> overlap_fn) override {
            ++commit_calls;
            if (throw_on_commit > 0 && commit_calls == throw_on_commit) {
                throw std::runtime_error("injected_commit_throw");
            }
            if (overlap_fn) overlap_fn();
        }
    };

    const std::array<int32_t, 8> forced{10, 11, 12, 13, 14, 15, 16, 17};
    Sampling sp{};
    sp.temperature = 0.0f;
    sp.forced = forced;

    {
        HostMockDrafter mock;
        MockVerifyModel vm;
        vm.throw_on_step = 1;
        DraftBudget b{};
        b.stops = make_stop_config(SpecMode::auto_pick, 16);
        const VerifyConfig cfg{.budget = &b, .vocab_size = 100, .max_ctx_tokens = 64, .max_decode_m = 4};
        SEPPIA_TEST_THROWS(
            (void)run_verify(vm, cfg, nullptr, 4, 8, sp, {}, Sources{&mock, nullptr}, {}, {}, {}),
            std::runtime_error);
        SEPPIA_TEST_CHECK(b.timing == nullptr);
    }

    {
        HostMockDrafter mock;
        MockVerifyModel vm;
        DraftBudget b{};
        b.stops = make_stop_config(SpecMode::auto_pick, 16);
        const VerifyConfig cfg{.budget = &b, .vocab_size = 100, .max_ctx_tokens = 64, .max_decode_m = 4};
        int cb_calls = 0;
        auto throw_cb = [&](std::span<const int32_t>) {
            if (++cb_calls == 2) throw std::runtime_error("injected_on_tokens_throw");
            return true;
        };
        SEPPIA_TEST_THROWS(
            (void)run_verify(vm, cfg, nullptr, 4, 8, sp, {}, Sources{&mock, nullptr}, throw_cb, {},
                             {}),
            std::runtime_error);
        SEPPIA_TEST_CHECK(b.timing == nullptr);
    }

    {
        HostMockDrafter mock;
        MockVerifyModel vm;
        std::atomic<uint8_t> stop_flag{0};
        CancelToken cancel{&stop_flag};
        DraftBudget b{};
        b.stops = make_stop_config(SpecMode::auto_pick, 16);
        const VerifyConfig cfg{.budget = &b, .vocab_size = 100, .max_ctx_tokens = 64, .max_decode_m = 4};
        int seen = 0;
        auto cancel_cb = [&](std::span<const int32_t> toks) {
            seen += static_cast<int>(toks.size());
            CancelToken::request(stop_flag, CancelReason::client_disconnect);
            return true;
        };
        const Stats st =
            run_verify(vm, cfg, nullptr, 4, 8, sp, {}, Sources{&mock, nullptr}, cancel_cb, cancel,
                       {});
        SEPPIA_TEST_EQ(st.finish, FinishReason::cancelled);
        SEPPIA_TEST_CHECK(seen >= 1);
    }

    {
        struct FakeClockSink final : public RoundSink {
            std::chrono::steady_clock::time_point cur{std::chrono::milliseconds(1000)};
            std::chrono::steady_clock::time_point now() override { return cur; }
            void advance_ms(int ms) noexcept { cur += std::chrono::milliseconds(ms); }
        };

        class OffloadedMtpMock final : public spec::Drafter {
          public:
            std::array<int32_t, 2> dummy_toks{21, 22};
            int propose_commit_only = 0;
            int advance_commit_only = 0;
            int advance_neural = 0;
            int expected_next_pos = 4;
            bool kv_hole_detected = false;

            spec::Caps caps() const noexcept override {
                spec::Caps c{};
                c.kind = spec::Kind::mtp;
                c.name = "mock-mtp";
                c.max_tokens = 2;
                c.max_verify_nodes = 3;
                c.has_taps = true;
                return c;
            }
            spec::Proposal proposal_buffers() const noexcept override { return {}; }
            void reset(Stream) override {}
            void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
            spec::Proposal propose(int32_t, int token_pos, const spec::DraftArgs& args,
                                   Stream) override {
                expected_next_pos = token_pos;
                if (args.commit_only) {
                    ++propose_commit_only;
                    return spec::Proposal{.mode = spec::Mode::greedy_only,
                                          .max_tokens = 0,
                                          .host_count = 0};
                }
                return spec::Proposal{.mode = spec::Mode::greedy_only,
                                      .tokens_dev = dummy_toks.data(),
                                      .max_tokens = 2,
                                      .host_count = 2};
            }
            FakeClockSink* clock = nullptr;
            int commit_only_ms = 0;
            spec::Proposal advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                   const uint16_t*, int first_verified_pos,
                                   const spec::DraftArgs& args, Stream) override {
                if (first_verified_pos != expected_next_pos + 1) {
                    kv_hole_detected = true;
                }
                expected_next_pos = first_verified_pos + static_cast<int>(verified_tokens.size()) - 1;
                if (args.commit_only) {
                    ++advance_commit_only;
                    if (clock != nullptr && commit_only_ms > 0) clock->advance_ms(commit_only_ms);
                    return spec::Proposal{.mode = spec::Mode::greedy_only,
                                          .max_tokens = 0,
                                          .host_count = 0};
                }
                ++advance_neural;
                return spec::Proposal{.mode = spec::Mode::greedy_only,
                                      .tokens_dev = dummy_toks.data(),
                                      .max_tokens = 2,
                                      .host_count = 2};
            }
            void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                              Stream) override {}
            void save_checkpoint(Stream) override {}
            void restore_checkpoint(Stream) override {}
            spec::CheckpointSpans checkpoint_spans() override { return {}; }
            bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
        };

        class OffloadedVerifyModel final : public VerifyModel {
          public:
            FakeClockSink* clock = nullptr;
            int slow_verify_ms = 35;
            int flip_step = 67;
            int step_idx = 0;
            std::vector<int> seen_m;
            bool fast_phase = false;

            VerifyCaps caps(const Sampling&, bool) const noexcept override {
                return VerifyCaps::device_draft_handoff;
            }
            VerifyStepOutcome verify_step(const VerifyStepRequest& req, Drafter*) override {
                ++step_idx;
                seen_m.push_back(req.m);
                if (step_idx >= flip_step) fast_phase = true;
                VerifyStepOutcome out{};
                out.verified_rows = req.m;
                out.emitted_filled = true;
                if (req.m <= 1) {
                    clock->advance_ms(10);
                    out.accepted = 0;
                    out.next_token = 30;
                    out.emitted[0] = 30;
                } else if (!fast_phase) {
                    clock->advance_ms(slow_verify_ms);
                    out.accepted = 1;
                    out.next_token = 31;
                    out.emitted[0] = 21;
                    out.emitted[1] = 31;
                } else {
                    clock->advance_ms(16);
                    out.accepted = 2;
                    out.next_token = 32;
                    out.emitted[0] = 21;
                    out.emitted[1] = 22;
                    out.emitted[2] = 32;
                }
                return out;
            }
            void commit_and_overlap(const StateCommit&, FunctionRef<void()> overlap_fn) override {
                if (overlap_fn) overlap_fn();
            }
        };

        const std::array<int32_t, 128> forced_seq = [] {
            std::array<int32_t, 128> a{};
            a.fill(30);
            return a;
        }();
        auto run_offloaded_case = [&](int slow_verify_ms, int flip_step, int max_new_tokens,
                                      int min_commit_only, int max_commit_only) {
            FakeClockSink case_sink;
            OffloadedMtpMock case_dr;
            case_dr.clock = &case_sink;
            case_dr.commit_only_ms = 3;
            OffloadedVerifyModel vm;
            vm.clock = &case_sink;
            vm.slow_verify_ms = slow_verify_ms;
            vm.flip_step = flip_step;

            Timing off_timing{};
            off_timing.configure(true, true);
            DraftBudget b{};
            b.timing = &off_timing;
            b.reset_slot(SpecMode::auto_pick, 16, 0.05f);

            Sampling sp_off{};
            sp_off.temperature = 0.0f;
            sp_off.forced = forced_seq;
            const VerifyConfig cfg{
                .budget = &b,
                .vocab_size = 100,
                .max_ctx_tokens = 256,
                .max_decode_m = 3,
                .max_wide_rows = 3,
                .has_offloaded_experts = true,
            };
            const Stats st = run_verify(vm, cfg, nullptr, 4, max_new_tokens, sp_off, {},
                                        Sources{&case_dr, nullptr}, {}, {}, {}, &case_sink);
            SEPPIA_TEST_EQ(st.generated_tokens, max_new_tokens);
            SEPPIA_TEST_CHECK(!case_dr.kv_hole_detected);
            SEPPIA_TEST_EQ(case_dr.propose_commit_only, 1);
            SEPPIA_TEST_CHECK(off_timing.latency.is_measured({1, 1, false, true}));
            SEPPIA_TEST_CHECK(off_timing.latency.lookup({1, 1, false, true}) >= 12.5f);
            SEPPIA_TEST_CHECK(vm.seen_m.size() > static_cast<std::size_t>(flip_step) &&
                              vm.seen_m[0] == 1 && vm.seen_m[1] == 1 && vm.seen_m[2] == 3);
            SEPPIA_TEST_CHECK(case_dr.advance_commit_only >= min_commit_only);
            if (max_commit_only > 0) {
                SEPPIA_TEST_CHECK(case_dr.advance_commit_only <= max_commit_only);
            }
            int late_neural_steps = 0;
            for (std::size_t i = static_cast<std::size_t>(flip_step); i < vm.seen_m.size(); ++i) {
                if (vm.seen_m[i] == 3) ++late_neural_steps;
            }
            SEPPIA_TEST_CHECK(late_neural_steps >= 3);
        };

        run_offloaded_case(35, 67, 96, 64, 0);
        run_offloaded_case(28, 19, 40, 16, 32);
    }
}
#endif

void test_multi_slot_shared_timing_and_suffix_pool_tsan() {
    constexpr int k_threads = 8;
    SuffixPool pool;
    pool.init(k_threads);
    Timing shared_timing{};
    shared_timing.configure(true, false);
    std::mutex timing_mu;
    std::array<DraftBudget, k_threads> budgets{};
    for (int i = 0; i < k_threads; ++i) {
        budgets[static_cast<std::size_t>(i)].timing = &shared_timing;
        budgets[static_cast<std::size_t>(i)].reset_slot(SpecMode::auto_pick, 64, 0.05f);
    }

    std::barrier sync_point(k_threads);
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t]() {
            sync_point.arrive_and_wait();
            try {
                const int32_t base_tok = 1000 + t * 100;
                std::vector<int32_t> seq;
                seq.reserve(32);
                for (int k = 0; k < 16; ++k) seq.push_back(base_tok + (k % 8));
                pool.slot(t).append(0, seq);
                std::array<int32_t, k_suffix_wide_max_tokens> probe{};
                DraftBudget& b = budgets[static_cast<std::size_t>(t)];
                for (int r = 0; r < 48; ++r) {
                    const int32_t next_tok = base_tok + (r % 8);
                    pool.slot(t).append(static_cast<int>(seq.size()) + r,
                                        std::span<const int32_t>(&next_tok, 1));
                    const SuffixWideMatch m = pool.slot(t).lookup_wide(probe);
                    std::lock_guard<std::mutex> lk(timing_mu);
                    const RoundPlan rp = pick_round(
                        b, RoundInput{.has_neural = (t % 2) == 0,
                                      .can_wide_verify = true,
                                      .max_decode_m = 8,
                                      .max_wide_rows = 64,
                                      .rem_ctx_tokens = 256,
                                      .rem_gen_tokens = 256,
                                      .suffix_match = m});
                    SEPPIA_TEST_CHECK(rp.verify_rows >= 1);
                    observe_round(b, RoundObs{.slots = 1,
                                              .verify_rows = rp.verify_rows,
                                              .draft_tokens = rp.draft_tokens,
                                              .accepted_tokens = std::min(2, rp.draft_tokens),
                                              .verify_ms = 9.0f + static_cast<float>(r % 4),
                                              .kind = rp.draft_tokens > 0
                                                          ? RoundKind::neural_linear
                                                          : RoundKind::plain});
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    if (err) std::rethrow_exception(err);
    SEPPIA_TEST_CHECK(shared_timing.latency.round_count > 0);
}

void test_zero_accept_streak_loopy_and_auto_pick() {
    for (SpecMode mode : {SpecMode::loopy, SpecMode::auto_pick}) {
        Timing timing{};
        timing.configure(false, false);
        DraftBudget b{};
        b.timing = &timing;
        b.reset_slot(mode, 64, 0.05f);

        for (int r = 0; r < 8; ++r) {
            const RoundPlan rp = pick_round(
                b, RoundInput{.has_neural = true,
                              .can_wide_verify = false,
                              .max_decode_m = 8,
                              .max_wide_rows = 16,
                              .rem_ctx_tokens = 256,
                              .rem_gen_tokens = 256});
            SEPPIA_TEST_CHECK(rp.verify_rows >= 1);
            observe_round(b, RoundObs{.slots = 1,
                                      .verify_rows = std::max(2, rp.verify_rows),
                                      .draft_tokens = std::max(1, rp.draft_tokens),
                                      .accepted_tokens = 0,
                                      .round_ms = 12.0f,
                                      .verify_ms = 10.0f,
                                      .kind = RoundKind::neural_linear});
            SEPPIA_TEST_CHECK(b.cooldown_rounds >= 0);
            SEPPIA_TEST_CHECK(std::isfinite(timing.verify_ms(1, 8, false)));
        }

        for (int r = 0; r < 4; ++r) {
            observe_round(b, RoundObs{.slots = 1,
                                      .verify_rows = 8,
                                      .draft_tokens = 7,
                                      .accepted_tokens = 5,
                                      .round_ms = 10.0f,
                                      .verify_ms = 8.0f,
                                      .kind = RoundKind::neural_linear});
        }
        const RoundPlan post_rp = pick_round(
            b, RoundInput{.has_neural = true,
                          .can_wide_verify = false,
                          .max_decode_m = 8,
                          .max_wide_rows = 16,
                          .rem_ctx_tokens = 256,
                          .rem_gen_tokens = 256});
        SEPPIA_TEST_CHECK(post_rp.verify_rows >= 1);
    }
}

}  // namespace
}  // namespace seppia

int main() {
    return seppia::test::run("models_spec_stage1", [] {
        seppia::test_plan_batch_step_and_forced_match();
        seppia::test_flat_sources_and_suffix_pool();
        seppia::test_constraint_forced_rollback_and_cascade_contracts();
        seppia::test_zero_accept_streak_loopy_and_auto_pick();
#ifdef SEPPIA_HAS_CUDA
        seppia::test_run_verify_raii_unwind_and_commit_only_cpu();
#endif
        seppia::test_multi_slot_shared_timing_and_suffix_pool_tsan();
    });
}
