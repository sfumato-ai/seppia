#include "spec/pending_commits.h"
#include "spec/suffix_hybrid.h"
#include "spec/verify.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace seppia {
namespace {

using namespace seppia::models;
using namespace seppia::spec;

static_assert(std::is_trivially_copyable_v<VerifyMode>);
static_assert(std::is_trivially_copyable_v<HybridConfig>);
static_assert(std::is_trivially_copyable_v<TreeMetaEma>);
static_assert(std::is_trivially_copyable_v<StateCommit>);
static_assert(std::is_trivially_copyable_v<VerifyStepRequest>);
static_assert(std::is_trivially_copyable_v<VerifyStepOutcome>);

class HostMockDrafter final : public draft::Drafter {
  public:
    bool tree_supported = false;
    int max_toks = 4;
    int max_verify = 16;
    draft::TreeConfig last_tree_cfg{};
    std::vector<int32_t> draft_seq{11, 12, 13};
    int propose_calls = 0;
    int advance_calls = 0;
    int finish_calls = 0;
    int override_calls = 0;
    std::vector<int32_t> last_override;
    int dummy_tree_spec = 1;

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    std::string_view display_name() const noexcept override { return "host-mock"; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return max_toks; }
    int max_verify_nodes() const noexcept override { return max_verify; }
    uint64_t fingerprint_hash() const noexcept override { return 0x1234u; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    bool supports_tree_mode() const noexcept override { return tree_supported; }
    void set_tree_config(const draft::TreeConfig& cfg) noexcept override { last_tree_cfg = cfg; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int max_n, float, uint64_t, Stream) override {
        ++propose_calls;
        draft::Proposal p{};
        p.max_tokens = std::min(max_n, static_cast<int>(draft_seq.size()));
        p.host_count = p.max_tokens;
        if (tree_supported && last_tree_cfg.enabled) {
            p.tree_spec_dev = &dummy_tree_spec;
        }
        return p;
    }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int max_n,
                            float, uint64_t, Stream) override {
        ++advance_calls;
        draft::Proposal p{};
        p.max_tokens = std::min(max_n, static_cast<int>(draft_seq.size()));
        p.host_count = p.max_tokens;
        if (tree_supported && last_tree_cfg.enabled) {
            p.tree_spec_dev = &dummy_tree_spec;
        }
        return p;
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {
        ++finish_calls;
    }
    draft::Proposal override_proposal(std::span<const int32_t> tokens, Stream) override {
        ++override_calls;
        last_override.assign(tokens.begin(), tokens.end());
        return {};
    }
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
};

class HostMockVerifyModel final : public VerifyModel {
  public:
    VerifyCaps caps = VerifyCaps::none;
    int verify_calls = 0;
    int commit_calls = 0;
    int next_tok = 100;

    VerifyMode mode(const Sampling&, bool, const draft::Drafter&, int, int) override {
        return VerifyMode{.caps = caps};
    }

    VerifyStepOutcome verify_step(const VerifyStepRequest& req, draft::Drafter&) override {
        ++verify_calls;
        VerifyStepOutcome out{};
        out.verified_rows = req.m;
        const int k_draft = std::max(0, req.m - 1);
        out.accepted = k_draft;
        out.next_token = next_tok++;
        out.rng_counter_after = req.rng.counter;
        return out;
    }

    void commit_or_rollback(const StateCommit&) override { ++commit_calls; }
};

void test_verify_model_basic_round() {
    HostMockDrafter drafter;
    HostMockVerifyModel vm;
    DraftCostModel cost{};
    int cur_pos = 4;
    int slot0_pos = 4;
    const VerifyConfig cfg{
        .solo_draft_cost = &cost,
        .slot0_pos = &slot0_pos,
        .cur_pos = &cur_pos,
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
    const SpecStats stats = Verify::run(
        vm, cfg, nullptr, 4, 6, sampling, {}, drafter,
        [&](std::span<const int32_t> toks) {
            emitted.insert(emitted.end(), toks.begin(), toks.end());
            return true;
        },
        CancelToken{}, std::span<const int32_t>{});

    SEPPIA_TEST_EQ(stats.generated_tokens, 6);
    SEPPIA_TEST_EQ(static_cast<int>(emitted.size()), 6);
    SEPPIA_TEST_CHECK(vm.verify_calls > 0);
    SEPPIA_TEST_CHECK(vm.commit_calls > 0);
    SEPPIA_TEST_EQ(cur_pos, 9);
    SEPPIA_TEST_EQ(slot0_pos, 9);
}

void test_suffix_hybrid_drafter_flat() {
    auto mock = std::make_unique<HostMockDrafter>();
    auto* raw_mock = mock.get();
    HybridConfig hcfg{};
    hcfg.override_mode = HybridOverride::strong_or_cost;
    hcfg.min_t1_suffix_len = 4;
    draft::Settings settings{};
    SuffixHybridDrafter hybrid(std::move(mock), "test-hybrid", "test-tag", hcfg, settings, 512, -1);

    SEPPIA_TEST_EQ(hybrid.kind(), draft::Kind::hybrid);
    SEPPIA_TEST_EQ(hybrid.display_name(), std::string_view("test-hybrid"));
    SEPPIA_TEST_CHECK(hybrid.has_taps());

    const std::array<int32_t, 12> prompt{1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5};
    hybrid.note_prompt(prompt, nullptr, 0, nullptr);
    const draft::Proposal p = hybrid.propose(5, 4, 0.0f, 1u, nullptr);
    SEPPIA_TEST_CHECK(p.host_count > 0);
    SEPPIA_TEST_CHECK(raw_mock->propose_calls >= 0);
    hybrid.reset(nullptr);
}

void test_pending_commits_solo_and_batch_state() {
    PendingCommits pc;
    SEPPIA_TEST_CHECK(!pc.has_pending());
    kernels::TreeCommit tc{};
    tc.count = 3;
    pc.arm_solo(0, tc, 12);
    SEPPIA_TEST_CHECK(pc.has_pending());
    SEPPIA_TEST_CHECK(pc.solo_active());
    SEPPIA_TEST_EQ(pc.solo_commit().count, 3);
    pc.reset();
    SEPPIA_TEST_CHECK(!pc.has_pending());

    std::array<SlotInput, 2> slots{};
    slots[0].slot_id = 0;
    slots[1].slot_id = 1;
    const std::array<int32_t, 2> acc{2, 1};
    pc.arm_batch(0, 2, 2, false, 4, slots, acc, {});
    SEPPIA_TEST_CHECK(pc.has_pending());
    SEPPIA_TEST_CHECK(pc.batch_active());
    SEPPIA_TEST_EQ(pc.batch_bucket_slots(), 2);
    pc.reset();
    SEPPIA_TEST_CHECK(!pc.has_pending());
}

}  // namespace
}  // namespace seppia

int main() {
    return seppia::test::run("models_spec_stage1", [] {
        seppia::test_verify_model_basic_round();
        seppia::test_suffix_hybrid_drafter_flat();
        seppia::test_pending_commits_solo_and_batch_state();
    });
}
