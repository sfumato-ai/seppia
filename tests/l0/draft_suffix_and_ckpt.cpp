#include "l0_common.h"

#include "core/cuda_check.h"
#include "seppia/draft.h"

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
    draft::Settings settings{};
    settings.max_tokens = 4;

    {
        auto d = draft::make(draft::Kind::none, settings, ctx.facts, false, {}, nullptr, 4096,
                             ctx.stream.get());
        SEPPIA_TEST_CHECK(d == nullptr);
    }

    {
        auto d = draft::make(draft::Kind::suffix, settings, ctx.facts, false, {}, nullptr, 4096,
                             ctx.stream.get());
        SEPPIA_TEST_CHECK(d != nullptr);
        SEPPIA_TEST_EQ(d->kind(), draft::Kind::suffix);
    }

    for (draft::Kind k :
         {draft::Kind::dspark, draft::Kind::dflash2, draft::Kind::mtp, draft::Kind::hybrid}) {
        SEPPIA_TEST_THROWS(
            (void)draft::make(k, settings, ctx.facts, false, {}, nullptr, 4096, ctx.stream.get()),
            std::exception);
    }
    std::printf("PASS draft_make_all_six_kinds (none/suffix ok, 4 neural kinds fail closed)\n");
}

void test_suffix_drafter_c4_slots_and_cuda_checkpoint_roundtrip(const GpuContext& ctx) {
    draft::Settings settings{};
    settings.max_tokens = 4;

    auto drafter = draft::make(draft::Kind::suffix, settings, ctx.facts, false, {}, nullptr, 4096,
                               ctx.stream.get());
    SEPPIA_TEST_CHECK(drafter != nullptr);

    const draft::SlotCaps caps = drafter->slot_caps();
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

    std::array<draft::ProposeSlot, 4> reqs{};
    for (int s = 0; s < 4; ++s) {
        reqs[static_cast<std::size_t>(s)] = draft::ProposeSlot{
            .slot_id = s,
            .anchor_token_id = 1000 * (s + 1) + 3,
            .token_pos = 24,
            .max_draft_tokens = k_stride,
        };
    }
    std::vector<int32_t> out_toks(4u * k_stride, -1);
    std::vector<float> out_confs(4u * k_stride, 0.0f);
    std::array<int32_t, 4> out_counts{};

    drafter->propose_slots(draft::Source::suffix, reqs, out_toks, out_confs, out_counts, k_stride,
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
    drafter->propose_slots(draft::Source::suffix, reqs, out_toks, out_confs, out_counts, k_stride,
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
    const draft::Proposal p_empty =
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

    const draft::Proposal p =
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
    const draft::Proposal p_adopted =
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

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("draft_suffix_and_ckpt", [] {
        GpuContext ctx;
        VramScope vram;
        test_draft_make_all_six_kinds(ctx);
        test_suffix_drafter_c4_slots_and_cuda_checkpoint_roundtrip(ctx);
        ctx.sync();
        vram.check_clean("draft_suffix_and_ckpt");
    });
}
