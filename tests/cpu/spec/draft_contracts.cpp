#include "spec/round.h"
#include "spec/suffix_hybrid.h"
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

    const BatchStepPlan plan = plan_batch_step(req, 4, 32, true, false);
    SEPPIA_TEST_EQ(plan.exec_rows, 8);
    SEPPIA_TEST_EQ(plan.capture_slots, 2);
    SEPPIA_TEST_CHECK(!plan.use_batch_tree);

    std::array<int32_t, 8> host_toks{};
    SEPPIA_TEST_CHECK(!fill_batch_step_host_inputs(plan, host_toks.data(), nullptr, 8));
    SEPPIA_TEST_EQ(host_toks[0], 10);
    SEPPIA_TEST_EQ(host_toks[1], 11);
    SEPPIA_TEST_EQ(host_toks[2], 12);
    SEPPIA_TEST_EQ(host_toks[3], 20);
    SEPPIA_TEST_EQ(host_toks[4], 21);

    // Mixed device + host/suffix batch: when use_device_drafts is true, slots with
    // slot_src_idx[b] < 0 still receive host draft_token_ids (regression guard for C1 batch-3).
    int32_t dummy_dev_tok = 0;
    BatchRequest mixed_req = req;
    mixed_req.dev_drafts.tokens_dev = &dummy_dev_tok;
    mixed_req.dev_drafts.stride_tokens = 4;
    mixed_req.dev_drafts.slot_src_idx.fill(-1);
    mixed_req.dev_drafts.slot_src_idx[0] = 0;
    const BatchStepPlan mixed_plan = plan_batch_step(mixed_req, 4, 32, true, true);
    SEPPIA_TEST_CHECK(mixed_plan.use_device_drafts);
    std::array<int32_t, 8> mixed_toks{};
    SEPPIA_TEST_CHECK(!fill_batch_step_host_inputs(mixed_plan, mixed_toks.data(), nullptr, 8));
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

}  // namespace
}  // namespace seppia

int main() {
    return seppia::test::run("models_spec_stage1", [] {
        seppia::test_plan_batch_step_and_forced_match();
        seppia::test_suffix_hybrid_drafter_flat();
    });
}
