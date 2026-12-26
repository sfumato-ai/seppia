#include "l1_common.h"

#include "core/perf.h"
#include "engine/live.h"
#include "engine/options.h"
#include "models/common/registry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

constexpr std::array<int32_t, 24> k_prompt{
    10, 25708, 1010, 11, 1010, 10, 3263, 1010, 31106, 1294, 17616, 1058,
    1032, 1050, 1043, 1050, 11, 1010, 10, 1503, 19464, 1010, 12, 13};
constexpr std::array<int32_t, 8> k_answer{1975, 29896, 1010, 3312, 1040, 1050, 1867, 1032};

void check_pages(const Options& options) {
    const MemoryPlanResult selection = plan_engine_memory(options, false);
    SEPPIA_TEST_CHECK(selection.plan.is_feasible);
    auto cfg = make_runtime_config(selection, false, false);
    auto rt = models::open_model(cfg, edit::Plan{});
    const auto& policy = rt->resolved_policy();
    SEPPIA_TEST_EQ(policy.num_layers(), 52);
    SEPPIA_TEST_CHECK(policy.head == weights::DenseFormat::exl3);
    SEPPIA_TEST_CHECK(policy.embed == weights::DenseFormat::bf16);
    SEPPIA_TEST_CHECK(policy.w13_expert.at(1) == weights::ExpertFormat::exl3);
    SEPPIA_TEST_CHECK(policy.w2_expert.at(1) == weights::ExpertFormat::exl3);
    SEPPIA_TEST_THROWS(rt->init_batch_pool({.max_slots = 2, .reserved_kv_pages = 32}),
                       std::invalid_argument);
    // Grow the pool with an outstanding table copy, then overwrite mappings without a host wait.
    rt->init_batch_pool({.reserved_kv_pages = 8, .initial_kv_pages = 8});
    rt->set_slot_pages(0, std::array<int32_t, 2>{1, 0});
    rt->init_batch_pool({.reserved_kv_pages = 32, .initial_kv_pages = 32, .checkpoint_slots = 2});
    rt->clamp_max_ctx_tokens(159);
    rt->clamp_max_ctx_tokens(0);
    rt->clamp_max_ctx_tokens(512);
    SEPPIA_TEST_EQ(rt->max_ctx_tokens(), 159);
    SEPPIA_TEST_EQ(rt->batch_spec().max_kv_pages, 10);
    SEPPIA_TEST_EQ(rt->batch_spec().mapped_kv_pages, 10);
    SEPPIA_TEST_THROWS(rt->set_slot_pages(0, std::array<int32_t, 1>{10}), std::out_of_range);
    const models::SlotRef active{0}, saved{0, models::SlotKind::checkpoint};
    SEPPIA_TEST_THROWS(rt->copy_slot(active, saved), std::invalid_argument);
    constexpr std::array<int32_t, 4> orig{0, 1, 2, 3}, moved{7, 6, 5, 4};
    constexpr std::array<int32_t, 6> table{7, 6, 5, 4, 9, 8};
    constexpr std::array<int32_t, 1> invalid{-2};
    SEPPIA_TEST_THROWS(rt->copy_kv_pages(orig, table), std::invalid_argument);
    SEPPIA_TEST_THROWS(rt->copy_kv_pages(invalid, invalid), std::out_of_range);
    SEPPIA_TEST_THROWS(rt->set_slot_pages(0, invalid), std::out_of_range);
    SEPPIA_TEST_THROWS(rt->set_inputs(invalid, 0), std::invalid_argument);
    std::array<models::SlotInput, 1> slots{};
    slots.front().slot_id = 0;
    std::array<models::SlotSampling, 1> sampling{};
    models::BatchRequest request{.active_slots = 1, .total_rows = 2,
                                 .slots = slots, .sampling = sampling};
    SEPPIA_TEST_THROWS(rt->step_batch(request), std::invalid_argument);
    request.total_rows = 1;
    slots.front().offset_rows = 1;
    SEPPIA_TEST_THROWS(rt->step_batch(request), std::invalid_argument);
    slots.front().offset_rows = 0;
    request.draft_token_ids = invalid;
    SEPPIA_TEST_THROWS(rt->step_batch(request), std::invalid_argument);
    const auto prefix = make_random_ids(123, 64);
    const auto suffix = make_random_ids(456, 17);
    const auto first = rt->prefill({.tokens = prefix, .images = {}});
    SEPPIA_TEST_EQ(first.processed_tokens, 64);
    SEPPIA_TEST_THROWS(rt->clamp_max_ctx_tokens(63), std::invalid_argument);
    rt->copy_slot(saved, active);
    rt->copy_kv_pages(moved, orig);
    const auto continuation = [&] {
        std::vector<float> out(rt->vocab_size());
        for (int i = 0; i < static_cast<int>(suffix.size()); ++i) {
            const float* row = rt->decode_logits(suffix[i], 64 + i);
            rt->copy_logits_to_host(row, out);
        }
        SEPPIA_TEST_CHECK(std::ranges::all_of(out, [](float f) { return std::isfinite(f); }));
        return out;
    };
    rt->set_slot_pages(0, std::array<int32_t, 6>{0, 1, 2, 3, 8, 9});
    const auto ref = continuation();
    rt->reset_slot(0);
    const auto unrelated = make_random_ids(789, 64);
    (void)rt->prefill({.tokens = unrelated, .images = {}});
    rt->copy_slot(active, saved);
    rt->set_slot_pages(0, moved);
    rt->set_slot_pages(0, orig);
    rt->set_slot_pages(0, table);
    SEPPIA_TEST_CHECK(continuation() == ref);
    SEPPIA_TEST_THROWS(rt->copy_slot(saved, active), std::invalid_argument);
    rt->reset_slot(0);
    rt->clamp_max_ctx_tokens(63);
    SEPPIA_TEST_THROWS(rt->copy_slot(active, saved), std::invalid_argument);
}

void check_engine(const Options& options) {
    const auto layout = plan_engine_memory(options, true).plan;
    SEPPIA_TEST_CHECK(layout.is_feasible);
    const bool has_two_checkpoints = layout.pool.checkpoint_slots >= 2;
    const auto engine = open_engine(options);
    const Sampling greedy = greedy_sampling();
    SEPPIA_TEST_EQ(engine->max_batch_slots(), 1);
    SEPPIA_TEST_CHECK(!engine->has_vision());
    const auto before = run_generate(*engine, k_prompt, 8, greedy);
    SEPPIA_TEST_CHECK(std::ranges::equal(before.tokens, k_answer));
    Sampling biased = greedy;
    biased.logit_bias = {{1846, 100.0f}};
    const auto biased_run = run_generate(*engine, k_prompt, 4, biased);
    SEPPIA_TEST_EQ(biased_run.tokens.size(), 4u);
    SEPPIA_TEST_CHECK(std::ranges::all_of(biased_run.tokens, [](int id) { return id == 1846; }));
    SEPPIA_TEST_CHECK(run_generate(*engine, k_prompt, 8, greedy).tokens == before.tokens);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.replays.load() > 0);
    const auto run = [&](const std::vector<int32_t>& ids, uint64_t tenant) {
        Prompt prompt{ids, {}};
        prompt.checkpoint_splits[0] = 128;
        prompt.checkpoint_splits[1] = 144;
        prompt.checkpoint_split_count = 2;
        prompt.tenant_ns = tenant;
        GenOut out;
        std::vector<int> splits;
        out.stats = engine->generate(
            prompt, 16, greedy, {}, [&](std::span<const int32_t> chunk) {
                out.tokens.insert(out.tokens.end(), chunk.begin(), chunk.end());
                return true;
            }, {}, {}, {}, [&](int done, int) { splits.push_back(done); });
        const auto expected = out.stats.reused_tokens > 0 ? std::vector<int>{16, 23}
                                                          : std::vector<int>{128, 144, 151};
        SEPPIA_TEST_CHECK(splits == expected);
        return out;
    };
    auto a = make_random_ids(1, 151);
    auto b = a;
    b[128] += 1;
    const auto base = run(a, 10);
    const auto sibling = run(b, 10);
    SEPPIA_TEST_EQ(base.stats.reused_tokens, 0);
    SEPPIA_TEST_EQ(sibling.stats.reused_tokens, has_two_checkpoints ? 128 : 0);
    SEPPIA_TEST_EQ(sibling.stats.reuse,
                   has_two_checkpoints ? ReuseMode::checkpoint : ReuseMode::none);
    const auto cold = run(b, 11);
    SEPPIA_TEST_EQ(cold.stats.reused_tokens, 0);
    SEPPIA_TEST_CHECK(sibling.tokens == cold.tokens);
    SEPPIA_TEST_EQ(cold.tokens.size(), std::size_t{16});

    const auto longer = make_random_ids(2, 385);
    std::atomic<uint8_t> cancel{0};
    const auto interrupted = engine->generate(
        Prompt{longer, {}}, 32, greedy, {}, {}, CancelToken{&cancel}, {}, {},
        [&](int done, int total) {
            if (done > 0 && done < total) cancel.store(static_cast<uint8_t>(CancelReason::admin_cancel));
        });
    SEPPIA_TEST_EQ(interrupted.finish, FinishReason::cancelled);
    SEPPIA_TEST_EQ(interrupted.generated_tokens, 0);
    const auto stopped = engine->generate(Prompt{k_prompt, {}}, 32, greedy, {},
                                          [](std::span<const int32_t>) { return false; });
    SEPPIA_TEST_EQ(stopped.finish, FinishReason::cancelled);
    SEPPIA_TEST_CHECK(run_generate(*engine, k_prompt, 8, greedy).tokens == before.tokens);
    VramScope vram;
    for (int i = 0; i < 3; ++i) {
        SEPPIA_TEST_CHECK(run_generate(*engine, k_prompt, 8, greedy).tokens == before.tokens);
    }
    vram.check_clean("nemotronh repeated generation");
}

}  // namespace

int main() {
    const auto path = skip_unless_gpu_and_model();
    if (!path) return seppia::test::k_skip_code;
    const auto detected = models::detect_model(*path);
    if (detected.family != models::ArchFamily::nemotronh) return seppia::test::k_skip_code;
    return seppia::test::run("model_contract_nemotronh", [&] {
        Options options = make_base_options(*path);
        if (const auto v = os::env_var("SEPPIA_VRAM_BUDGET"); !v.empty()) {
            options.vram_budget_bytes = parse_vram_budget("SEPPIA_VRAM_BUDGET", v);
        }
        if (const auto v = os::env_var("SEPPIA_MOE_HOST_BUDGET"); !v.empty()) {
            options.moe_host_bytes = parse_moe_host("SEPPIA_MOE_HOST_BUDGET", v);
        }
        options.cache_isolation = tier::CacheIsolation::tenant;
        options.overrides.prefill_chunk_tokens = 128;
        options.overrides.kv = kv::Format::bf16;
        options.checkpoint_slots = 4;
        check_pages(options);
        check_engine(options);
        options.overrides.kv = kv::Format::int8;
        check_pages(options);
        options.overrides.kv = kv::Format::fp8;
        check_pages(options);
    });
}
