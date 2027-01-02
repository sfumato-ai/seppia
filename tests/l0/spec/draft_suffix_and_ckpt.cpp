#include "l0_harness.h"

#include "cuda/check.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/model.h"
#include "models/common/step.h"
#include "models/common/warm.h"
#include "nn/sampler.h"
#include "seppia/spec.h"
#include "spec/pending_commits.h"
#include "spec/suffix_hybrid.h"
#include "spec/verify.h"
#include "contract_runtime.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;

namespace {

void test_draft_make_all_six_kinds(const GpuContext& ctx) {
    spec::Settings settings{};
    settings.max_tokens = 4;

    {
        auto d = spec::make(spec::Kind::none, settings, ctx.facts, false, {}, nullptr, 4096,
                             ctx.stream.get());
        SEPPIA_TEST_CHECK(d == nullptr);
    }

    {
        auto d = spec::make(spec::Kind::suffix, settings, ctx.facts, false, {}, nullptr, 4096,
                             ctx.stream.get());
        SEPPIA_TEST_CHECK(d != nullptr);
        SEPPIA_TEST_EQ(d->kind(), spec::Kind::suffix);
    }

    for (spec::Kind k :
         {spec::Kind::dspark, spec::Kind::dflash2, spec::Kind::mtp, spec::Kind::hybrid}) {
        SEPPIA_TEST_THROWS(
            (void)spec::make(k, settings, ctx.facts, false, {}, nullptr, 4096, ctx.stream.get()),
            std::exception);
    }
    std::printf("PASS draft_make_all_six_kinds (none/suffix ok, 4 neural kinds fail closed)\n");
}

void test_suffix_drafter_c4_slots_and_cuda_checkpoint_roundtrip(const GpuContext& ctx) {
    spec::Settings settings{};
    settings.max_tokens = 4;

    auto drafter = spec::make(spec::Kind::suffix, settings, ctx.facts, false, {}, nullptr, 4096,
                               ctx.stream.get());
    SEPPIA_TEST_CHECK(drafter != nullptr);

    const spec::SlotCaps caps = drafter->slot_caps();
    SEPPIA_TEST_CHECK(caps.max_suffix_slots >= 4);
    drafter->init_slots(0, 4, ctx.stream.get());

    constexpr int k_stride = 4;
    for (int s = 0; s < 4; ++s) {
        const int32_t base = 1000 * (s + 1);
        const std::vector<int32_t> seq = {
            base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 99,
            base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 98,
            base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 97,
            base + 1, base + 2, base + 3,
        };
        drafter->observe_slot(s, 0, seq, nullptr, ctx.stream.get());
    }

    std::array<spec::ProposeSlot, 4> reqs{};
    for (int s = 0; s < 4; ++s) {
        reqs[static_cast<std::size_t>(s)] = spec::ProposeSlot{
            .slot_id = s,
            .anchor_token_id = 1000 * (s + 1) + 3,
            .token_pos = 24,
            .max_draft_tokens = k_stride,
        };
    }
    std::vector<int32_t> out_toks(4u * k_stride, -1);
    std::vector<float> out_confs(4u * k_stride, 0.0f);
    std::array<int32_t, 4> out_counts{};

    drafter->propose_slots(spec::Source::suffix, reqs, out_toks, out_confs, out_counts, k_stride,
                           ctx.stream.get());
    ctx.sync();
    for (int s = 0; s < 4; ++s) {
        const int32_t base = 1000 * (s + 1);
        SEPPIA_TEST_CHECK(out_counts[static_cast<std::size_t>(s)] >= 3);
        SEPPIA_TEST_EQ(out_toks[static_cast<std::size_t>(s * k_stride + 0)], base + 4);
        SEPPIA_TEST_EQ(out_toks[static_cast<std::size_t>(s * k_stride + 1)], base + 5);
        SEPPIA_TEST_EQ(out_toks[static_cast<std::size_t>(s * k_stride + 2)], base + 6);
    }

    drafter->reset_slot(0, ctx.stream.get());
    std::fill(out_toks.begin(), out_toks.end(), -1);
    std::fill(out_counts.begin(), out_counts.end(), 0);
    drafter->propose_slots(spec::Source::suffix, reqs, out_toks, out_confs, out_counts, k_stride,
                           ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(out_counts[0], 0);
    for (int s = 1; s < 4; ++s) {
        const int32_t base = 1000 * (s + 1);
        SEPPIA_TEST_CHECK(out_counts[static_cast<std::size_t>(s)] >= 3);
        SEPPIA_TEST_EQ(out_toks[static_cast<std::size_t>(s * k_stride + 0)], base + 4);
    }

    const std::vector<int32_t> ckpt_prompt = {
        70, 71, 72, 73, 74, 75, 76, 900,
        70, 71, 72, 73, 74, 75, 76, 901,
        70, 71, 72, 73, 74, 75, 76, 902,
        70, 71, 72,
    };
    drafter->reset(ctx.stream.get());
    drafter->note_prompt(ckpt_prompt, nullptr, 0, ctx.stream.get());
    drafter->save_checkpoint(ctx.stream.get());
    ctx.sync();

    SEPPIA_TEST_CHECK(drafter->checkpoint_read_spans().empty());
    SEPPIA_TEST_CHECK(drafter->checkpoint_write_spans().empty());

    const std::vector<int32_t> unrelated = {1, 2, 3, 4, 5, 6, 7, 8};
    drafter->reset(ctx.stream.get());
    drafter->note_prompt(unrelated, nullptr, 0, ctx.stream.get());
    ctx.sync();
    const spec::Proposal p_empty =
        drafter->propose(73, static_cast<int>(unrelated.size()), 0.0f, 42u, ctx.stream.get());
    ctx.sync();
    int32_t cnt_empty = p_empty.host_count;
    if (cnt_empty < 0 && p_empty.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpy(&cnt_empty, p_empty.count_dev, sizeof(cnt_empty),
                              cudaMemcpyDeviceToHost));
    }
    SEPPIA_TEST_EQ(cnt_empty, 0);

    drafter->restore_checkpoint(ctx.stream.get());
    ctx.sync();

    const spec::Proposal p =
        drafter->propose(73, static_cast<int>(ckpt_prompt.size()), 0.0f, 42u, ctx.stream.get());
    ctx.sync();
    int32_t cnt = p.host_count;
    if (cnt < 0 && p.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpy(&cnt, p.count_dev, sizeof(cnt), cudaMemcpyDeviceToHost));
    }
    SEPPIA_TEST_CHECK(cnt >= 3);
    std::array<int32_t, 4> got{};
    CUDA_CHECK(cudaMemcpy(got.data(), p.tokens_dev, static_cast<std::size_t>(cnt) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    SEPPIA_TEST_EQ(got[0], 74);
    SEPPIA_TEST_EQ(got[1], 75);
    SEPPIA_TEST_EQ(got[2], 76);

    SEPPIA_TEST_CHECK(drafter->adopt_checkpoint(ckpt_prompt, ctx.stream.get()));
    ctx.sync();
    const auto adopted_ctx = drafter->context_tokens();
    SEPPIA_TEST_EQ(adopted_ctx.size(), ckpt_prompt.size());
    for (std::size_t i = 0; i < ckpt_prompt.size(); ++i) {
        SEPPIA_TEST_EQ(adopted_ctx[i], ckpt_prompt[i]);
    }
    const spec::Proposal p_adopted =
        drafter->propose(73, static_cast<int>(ckpt_prompt.size()), 0.0f, 42u, ctx.stream.get());
    ctx.sync();
    int32_t cnt_adopted = p_adopted.host_count;
    if (cnt_adopted < 0 && p_adopted.count_dev != nullptr) {
        CUDA_CHECK(cudaMemcpy(&cnt_adopted, p_adopted.count_dev, sizeof(cnt_adopted),
                              cudaMemcpyDeviceToHost));
    }
    SEPPIA_TEST_CHECK(cnt_adopted >= 3);

    std::printf("PASS suffix_drafter_c4_slots_and_cuda_checkpoint_roundtrip\n");
}

void test_suffix_and_hybrid_retain_slot_prefix(const GpuContext& ctx) {
    class StubNeuralDrafter final : public spec::Drafter {
      public:
        spec::Kind kind() const noexcept override { return spec::Kind::mtp; }
        bool has_taps() const noexcept override { return false; }
        int max_tokens() const noexcept override { return 4; }
        uint64_t fingerprint_hash() const noexcept override { return 1ULL; }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                                float, uint64_t, Stream) override {
            return {};
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
        std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
        std::span<const int32_t> context_tokens() const noexcept override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return false; }
        void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream) override {
            last_slot = slot_id;
            last_prefix = prefix_tokens;
        }
        int32_t last_slot = -1;
        int last_prefix = -1;
    };

    const auto verify_drafter = [&](spec::Drafter& d, const char* label) {
        d.init_slots(1, 2, ctx.stream.get());
        d.reset_slot(0, ctx.stream.get());
        const std::array<int32_t, 16> req1 = {
            10, 20, 30, 40, 50, 60, 70, 80,
            101, 102, 103, 104, 105, 106, 107, 108,
        };
        d.observe_slot(0, 0, req1, nullptr, ctx.stream.get());
        d.retain_slot_prefix(0, 8, ctx.stream.get());

        const std::array<int32_t, 3> probe_tail = {101, 102, 103};
        d.observe_slot(0, 8, probe_tail, nullptr, ctx.stream.get());
        const spec::ProposeSlot req_tail{
            .slot_id = 0,
            .anchor_token_id = 103,
            .token_pos = 11,
            .max_draft_tokens = 4,
        };
        std::array<int32_t, 4> toks{};
        std::array<float, 4> confs{};
        std::array<int32_t, 1> cnt{-1};
        d.propose_slots(spec::Source::suffix, std::span<const spec::ProposeSlot>(&req_tail, 1),
                        toks, confs, cnt, 4, ctx.stream.get());
        SEPPIA_TEST_EQ(cnt[0], 0);

        const std::array<int32_t, 3> probe_pfx = {20, 30, 40};
        d.observe_slot(0, 11, probe_pfx, nullptr, ctx.stream.get());
        const spec::ProposeSlot req_pfx{
            .slot_id = 0,
            .anchor_token_id = 40,
            .token_pos = 14,
            .max_draft_tokens = 4,
        };
        d.propose_slots(spec::Source::suffix, std::span<const spec::ProposeSlot>(&req_pfx, 1),
                        toks, confs, cnt, 4, ctx.stream.get());
        SEPPIA_TEST_CHECK(cnt[0] >= 3);
        SEPPIA_TEST_EQ(toks[0], 50);
        SEPPIA_TEST_EQ(toks[1], 60);
        SEPPIA_TEST_EQ(toks[2], 70);
        std::printf("PASS retain_slot_prefix drops tail on %s\n", label);
    };

    spec::Settings settings{};
    settings.max_tokens = 4;
    auto suffix_only = spec::make(spec::Kind::suffix, settings, ctx.facts, false, {}, nullptr,
                                   4096, ctx.stream.get());
    SEPPIA_TEST_CHECK(suffix_only != nullptr);
    verify_drafter(*suffix_only, "SuffixDrafter");

    auto inner = std::make_unique<StubNeuralDrafter>();
    auto* inner_ptr = inner.get();
    spec::SuffixHybridDrafter hybrid(std::move(inner), "stub", "stub", spec::HybridConfig{},
                                     settings, 4096, spec::k_suffix_placeholder_sentinel);
    verify_drafter(hybrid, "SuffixHybridDrafter");
    SEPPIA_TEST_EQ(inner_ptr->last_slot, 0);
    SEPPIA_TEST_EQ(inner_ptr->last_prefix, 8);
}

void test_run_verify_and_pending_commits(const GpuContext& ctx) {
    struct MockVerifyModel final : public spec::VerifyModel {
        int verify_calls = 0;
        int commit_calls = 0;
        int next_tok = 100;

        spec::VerifyMode mode(const Sampling&, bool, const spec::Drafter&, int, int) override {
            return spec::VerifyMode{};
        }

        spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                            spec::Drafter&) override {
            ++verify_calls;
            spec::VerifyStepOutcome out{};
            out.verified_rows = req.m;
            out.accepted = std::max(0, req.m - 1);
            out.next_token = next_tok++;
            out.rng_counter_after = req.rng.counter;
            return out;
        }

        void commit_or_rollback(const spec::StateCommit&) override { ++commit_calls; }
    };

    spec::Settings settings{};
    settings.max_tokens = 4;
    auto drafter = spec::make_suffix_drafter(settings, 256, ctx.stream.get(), 1024);
    MockVerifyModel vm;
    spec::DraftCostModel cost{};
    int cur_pos = 4;
    int slot0_pos = 4;
    const spec::VerifyConfig cfg{
        .solo_draft_cost = &cost,
        .slot0_pos = &slot0_pos,
        .cur_pos = &cur_pos,
        .stream = ctx.stream.get(),
        .vocab_size = 1024,
        .max_ctx_tokens = 256,
        .max_decode_m = 8,
        .max_wide_rows = 8,
    };

    Sampling sampling{};
    sampling.temperature = 0.0f;
    const std::array<int32_t, 6> forced{11, 12, 13, 14, 15, 16};
    sampling.forced = forced;
    std::vector<int32_t> emitted;
    const auto collect_emitted = [&](std::span<const int32_t> toks) {
        emitted.insert(emitted.end(), toks.begin(), toks.end());
        return true;
    };
    const spec::Stats stats = spec::run_verify(
        vm, cfg, nullptr, 4, 6, sampling, {}, *drafter, collect_emitted, CancelToken{},
        std::span<const int32_t>{});
    SEPPIA_TEST_EQ(stats.generated_tokens, 6);
    SEPPIA_TEST_EQ(static_cast<int>(emitted.size()), 6);
    SEPPIA_TEST_CHECK(vm.verify_calls > 0);
    SEPPIA_TEST_CHECK(vm.commit_calls > 0);
    SEPPIA_TEST_EQ(cur_pos, 9);
    SEPPIA_TEST_EQ(slot0_pos, 9);

    spec::PendingCommits pc;
    pc.init(4, ctx.stream.get());
    SEPPIA_TEST_CHECK(!pc.has_pending());
    kernels::TreeCommit tc{};
    tc.count = 3;
    pc.arm_solo(0, tc, 12);
    SEPPIA_TEST_CHECK(pc.has_pending());
    SEPPIA_TEST_CHECK(pc.solo_active());
    SEPPIA_TEST_EQ(pc.solo_commit().count, 3);
    const auto solo_up = pc.take_solo(ctx.stream.get());
    SEPPIA_TEST_CHECK(solo_up.has_value());
    SEPPIA_TEST_EQ(solo_up->count, 3);
    SEPPIA_TEST_CHECK(!pc.has_pending());

    std::array<kernels::SlotInput, 2> slots{};
    slots[0].slot_id = 0;
    slots[1].slot_id = 1;
    const std::array<int32_t, 2> acc{2, 1};
    pc.arm_batch(0, 2, 2, false, 4, slots, acc, {});
    SEPPIA_TEST_CHECK(pc.has_pending());
    SEPPIA_TEST_CHECK(pc.batch_active());
    SEPPIA_TEST_EQ(pc.batch_bucket_slots(), 2);
    const auto batch_up = pc.take_batch(ctx.stream.get());
    SEPPIA_TEST_CHECK(batch_up.has_value());
    SEPPIA_TEST_EQ(batch_up->bucket_slots, 2);
    pc.wait_h2d_done();
    SEPPIA_TEST_CHECK(!pc.has_pending());
}

void test_issue_696_verify_slot0_pages_live_and_self_aliasing(const GpuContext& ctx) {
    struct ForcedConstraint final : public TokenConstraint {
        std::vector<int32_t> pending;
        bool armed = false;
        bool is_active() const noexcept override { return true; }
        std::span<const int32_t> pending_forced_tokens() const noexcept override { return pending; }
        bool fill_bitmask(uint32_t* words, int n) override {
            for (int i = 0; i < n; ++i) words[i] = 0xFFFFFFFFu;
            return true;
        }
        bool try_accept(int32_t) override { return true; }
        void accept(int32_t) override {
            if (!armed) {
                armed = true;
                pending = {77, 88};
            } else if (!pending.empty()) {
                pending.erase(pending.begin());
            }
        }
        int checkpoint() const override { return static_cast<int>(pending.size()); }
        void rollback_to(int mark) override {
            pending.resize(static_cast<std::size_t>(std::max(0, mark)));
        }
    };

    struct CapturePrefillModel final : public test::ContractRuntime {
        std::vector<int32_t> captured_pages;
        CapturePrefillModel() : test::ContractRuntime(test::ContractConfig{.max_ctx_tokens = 1024}) {}
        void prefill(std::span<const models::PrefillRequest> reqs,
                     std::span<models::PrefillOut> out, spec::Drafter*) override {
            for (std::size_t i = 0; i < reqs.size(); ++i) {
                captured_pages.assign(reqs[i].page_ids.begin(), reqs[i].page_ids.end());
                out[i] = models::PrefillOut{};
            }
        }
    };

    struct ReallocatingSink final : public spec::RoundSink {
        std::vector<int32_t>& pages;
        int rounds = 0;
        explicit ReallocatingSink(std::vector<int32_t>& p) : pages(p) {}
        bool before_round(int, int) override {
            ++rounds;
            for (int i = 0; i < 64; ++i) pages.push_back(100 + i);
            return true;
        }
        bool after_round(int, std::span<const int32_t>, int) override { return true; }
    };

    struct StubVerifyModel final : public models::ModelVerify {
        StubVerifyModel(models::Model& m, const std::vector<int32_t>* pages) noexcept
            : models::ModelVerify(m, pages) {}
        spec::VerifyMode mode(const Sampling&, bool, const spec::Drafter&, int, int) override {
            return spec::VerifyMode{};
        }
        spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                            spec::Drafter&) override {
            spec::VerifyStepOutcome out{};
            out.verified_rows = req.m;
            out.accepted = 0;
            out.next_token = 5;
            out.rng_counter_after = req.rng.counter;
            return out;
        }
        void commit_or_rollback(const spec::StateCommit&) override {}
    };

    spec::Settings settings{};
    settings.max_tokens = 4;
    auto drafter = spec::make_suffix_drafter(settings, 256, ctx.stream.get(), 1024);
    CapturePrefillModel model;
    std::vector<int32_t> slot0_pages{1};
    StubVerifyModel vm(model, &slot0_pages);
    spec::DraftCostModel cost{};
    ReallocatingSink sink(slot0_pages);
    int cur_pos = 4;
    int slot0_pos = 4;

    nn::SlotSampler sampler;
    sampler.init(1024, 1, 8, ctx.stream.get(), 0.0f, 0, 0);
    std::vector<float> host_logits(1024, 0.0f);
    host_logits[5] = 10.0f;
    DeviceArray<float> dev_logits(1024);
    dev_logits.upload(host_logits);

    const spec::VerifyConfig cfg{
        .sampler = &sampler,
        .solo_draft_cost = &cost,
        .slot0_pos = &slot0_pos,
        .cur_pos = &cur_pos,
        .stream = ctx.stream.get(),
        .vocab_size = 1024,
        .max_ctx_tokens = 1024,
        .max_decode_m = 8,
        .max_wide_rows = 8,
    };

    Sampling sampling{};
    sampling.temperature = 0.0f;
    sampling.constraint = std::make_shared<ForcedConstraint>();
    std::vector<int32_t> emitted;
    const auto collect_emitted = [&](std::span<const int32_t> toks) {
        emitted.insert(emitted.end(), toks.begin(), toks.end());
        return true;
    };
    const spec::Stats st = spec::run_verify(
        vm, cfg, dev_logits.get(), 4, 3, sampling, {}, *drafter, collect_emitted, CancelToken{},
        std::span<const int32_t>{}, &sink);
    SEPPIA_TEST_EQ(st.generated_tokens, 3);
    SEPPIA_TEST_EQ(emitted.size(), std::size_t{3});
    SEPPIA_TEST_EQ(emitted[0], 5);
    SEPPIA_TEST_EQ(emitted[1], 77);
    SEPPIA_TEST_EQ(emitted[2], 88);
    SEPPIA_TEST_EQ(sink.rounds, 1);
    SEPPIA_TEST_EQ(model.captured_pages.size(), std::size_t{65});
    SEPPIA_TEST_CHECK(model.captured_pages == slot0_pages);

    auto dev_tables = DeviceArray<int32_t>::zeroed(16);
    models::KvSlots kv_slots;
    kv_slots.init(1, 0, 16, dev_tables.get());
    const std::array<int32_t, 5> init_pages{10, 20, 30, 40, 50};
    kv_slots.set_slot_pages(0, init_pages, ctx.stream.get());
    const std::span<const int32_t> self_full(kv_slots.host_slot_pages[0]);
    kv_slots.set_slot_pages(0, self_full, ctx.stream.get());
    SEPPIA_TEST_EQ(kv_slots.host_slot_pages[0].size(), std::size_t{5});
    SEPPIA_TEST_EQ(kv_slots.host_slot_pages[0][0], 10);
    SEPPIA_TEST_EQ(kv_slots.host_slot_pages[0][4], 50);

    const std::span<const int32_t> self_sub =
        std::span<const int32_t>(kv_slots.host_slot_pages[0]).subspan(1, 3);
    kv_slots.set_slot_pages(0, self_sub, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(kv_slots.host_slot_pages[0].size(), std::size_t{3});
    SEPPIA_TEST_EQ(kv_slots.host_slot_pages[0][0], 20);
    SEPPIA_TEST_EQ(kv_slots.host_slot_pages[0][1], 30);
    SEPPIA_TEST_EQ(kv_slots.host_slot_pages[0][2], 40);
    const auto dev_out = dev_tables.download();
    SEPPIA_TEST_EQ(dev_out[0], 20);
    SEPPIA_TEST_EQ(dev_out[1], 30);
    SEPPIA_TEST_EQ(dev_out[2], 40);
    kv_slots.drain_uploads();

    models::PagedKv kv;
    kv.format = kv::Format::seal4;
    kv.page_tokens = 16;
    kv.max_ctx = 16384;
    kv.max_pages = 1024 + 15;
    kv.mapped_pages = 256;
    kv.mapped_ctx = 256 * 16;
    kv.init_mapped_pages = 256;
    kv.init_mapped_ctx = 256 * 16;
    kv.clamp_max_ctx(500 * 16, 15);
    SEPPIA_TEST_EQ(kv.max_ctx, 500 * 16);
    SEPPIA_TEST_EQ(kv.max_pages, 515);
    SEPPIA_TEST_EQ(kv.mapped_pages, 256);
}

void test_pending_commits_discard_slot(const GpuContext& ctx) {
    spec::PendingCommits pending;
    pending.init(4, ctx.stream.get());

    kernels::TreeCommit solo_commit{};
    solo_commit.count = 2;
    solo_commit.path[0] = 0;
    solo_commit.path[1] = 1;
    pending.arm_solo(1, solo_commit, 8);
    SEPPIA_TEST_CHECK(pending.solo_active());
    pending.discard_slot(1);
    SEPPIA_TEST_CHECK(pending.solo_active());
    pending.discard_slot(0);
    SEPPIA_TEST_CHECK(!pending.has_pending());
    SEPPIA_TEST_EQ(pending.cur_bank(), 0);

    std::array<kernels::SlotInput, 2> slots{{
        kernels::SlotInput{.slot_id = 0, .token_id = 1, .seq_tokens = 4, .offset_rows = 0},
        kernels::SlotInput{.slot_id = 2, .token_id = 2, .seq_tokens = 6, .offset_rows = 2},
    }};
    std::array<int32_t, 2> accepted{2, 3};
    pending.arm_batch(1, 2, 2, false, 4, slots, accepted, {});
    SEPPIA_TEST_CHECK(pending.batch_active());
    pending.discard_slot(0);
    SEPPIA_TEST_CHECK(pending.batch_active());
    SEPPIA_TEST_EQ(pending.batch_slots()[0].slot_id, -1);
    SEPPIA_TEST_EQ(pending.batch_slots()[1].slot_id, 2);
    pending.discard_slot(2);
    SEPPIA_TEST_CHECK(!pending.has_pending());
    SEPPIA_TEST_EQ(pending.cur_bank(), 0);
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("draft_suffix_and_ckpt", [] {
        GpuContext ctx;
        VramScope vram;
        test_draft_make_all_six_kinds(ctx);
        test_suffix_drafter_c4_slots_and_cuda_checkpoint_roundtrip(ctx);
        test_suffix_and_hybrid_retain_slot_prefix(ctx);
        test_run_verify_and_pending_commits(ctx);
        test_issue_696_verify_slot0_pages_live_and_self_aliasing(ctx);
        test_pending_commits_discard_slot(ctx);
        ctx.sync();
        vram.check_clean("draft_suffix_and_ckpt");
    });
}
