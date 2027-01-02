#include "models/common/elastic_plan.h"
#include "models/common/registry.h"
#include "models/deepseek/arch.h"
#include "models/inkling2/arch.h"
#include "models/muse_glimmer/arch.h"
#include "models/nemochonk/arch.h"
#include "models/qwen35/arch.h"
#include "models/qwen4/arch.h"
#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "nn/dispatch.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using namespace seppia;

struct StepKeyHash {
    std::size_t operator()(const nn::StepKey& k) const noexcept {
        std::size_t h = std::hash<std::uint64_t>{}(k.family_bits);
        auto mix = [&](std::uint64_t v) noexcept {
            h ^= std::hash<std::uint64_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix((static_cast<std::uint64_t>(k.bucket_rows) << 48) |
            (static_cast<std::uint64_t>(k.bucket_slots) << 32) |
            (static_cast<std::uint64_t>(k.head_kind) << 24) |
            (static_cast<std::uint64_t>(k.step_kind) << 16) |
            (static_cast<std::uint64_t>(k.kv_format) << 8) | static_cast<std::uint64_t>(k.flags));
        mix((static_cast<std::uint64_t>(k.kv_generation) << 32) |
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.device_index)) << 1) |
            (k.direct_experts ? 1ull : 0ull));
        mix(k.active_lora_hash);
        mix(k.edit_plan_hash);
        return h;
    }
};

using KeySet = std::unordered_set<nn::StepKey, StepKeyHash>;

std::string fmt_key(const nn::StepKey& k) {
    char buf[256]{};
    const std::size_t n = nn::format_graph_key(k, buf, sizeof(buf));
    return std::string(buf, n);
}

std::vector<int> build_slot_buckets(int max_slots) {
    std::vector<int> out;
    for (int b : mem::k_slot_buckets) {
        const int s = std::min(b, max_slots);
        if (out.empty() || out.back() != s) out.push_back(s);
    }
    return out;
}

std::vector<int> build_verify_buckets(int max_verify_rows) {
    std::vector<int> out;
    for (int r : mem::k_verify_bucket_rows) {
        if (r <= max_verify_rows) out.push_back(r);
    }
    return out;
}

void assert_closure_and_budget(std::string_view label, const KeySet& warmed,
                               const std::vector<nn::StepKey>& live,
                               const mem::WarmGraphProfile& profile, const mem::PoolConfig& pool,
                               bool has_drafter, mem::GraphCostFlags cost_flags,
                               bool dual_dispatch) {
    for (const nn::StepKey& k : live) {
        if (!warmed.contains(k)) {
            throw std::runtime_error(std::string(label) + ": live key missing from warm set: " +
                                     fmt_key(k));
        }
    }
    const std::size_t budgeted = mem::count_warm_graphs(profile, pool, has_drafter, cost_flags);
    const std::size_t per_mode = dual_dispatch ? (warmed.size() / 2u) : warmed.size();
    if (budgeted < per_mode) {
        throw std::runtime_error(std::string(label) + ": count_warm_graphs (" +
                                 std::to_string(budgeted) + ") < unique warmed keys per mode (" +
                                 std::to_string(per_mode) + ")");
    }
    const std::size_t cap = mem::step_graph_cache_capacity(budgeted, dual_dispatch);
    if (warmed.size() > cap) {
        throw std::runtime_error(std::string(label) + ": total warmed keys (" +
                                 std::to_string(warmed.size()) +
                                 ") > step_graph_cache_capacity (" + std::to_string(cap) + ")");
    }
}

void test_step_key_adl_and_dual_dispatch_contracts() {
    nn::StepKey k{};
    k.bucket_rows = 16;
    k.bucket_slots = 2;
    k.head_kind = static_cast<std::uint8_t>(nn::HeadSamplePath::pruned_topk);
    k.step_kind = static_cast<std::uint8_t>(nn::StepKind::batch_verify);
    k.kv_format = static_cast<std::uint8_t>(kv::Format::int8);
    k.flags = 0x5u;
    k.kv_generation = 7u;
    k.direct_experts = false;
    k.family_bits = 0x1234ull;
    SEPPIA_TEST_EQ(nn::graph_key_partition(k), std::uint8_t{0});
    k.direct_experts = true;
    SEPPIA_TEST_EQ(nn::graph_key_partition(k), std::uint8_t{1});

    char buf[256]{};
    const std::size_t n = nn::format_graph_key(k, buf, sizeof(buf));
    SEPPIA_TEST_CHECK(n > 0 && n < sizeof(buf));
    const std::string_view sv(buf, n);
    SEPPIA_TEST_CHECK(sv.find("rows=16") != std::string_view::npos);
    SEPPIA_TEST_CHECK(sv.find("slots=2") != std::string_view::npos);
    SEPPIA_TEST_CHECK(sv.find("gen=7") != std::string_view::npos);
    SEPPIA_TEST_CHECK(sv.find("direct=1") != std::string_view::npos);
    SEPPIA_TEST_CHECK(sv.find("fam=0x1234") != std::string_view::npos);

    char tiny[8]{};
    const std::size_t tn = nn::format_graph_key(k, tiny, sizeof(tiny));
    SEPPIA_TEST_CHECK(tn < sizeof(tiny));
    SEPPIA_TEST_EQ(tiny[tn], '\0');
    SEPPIA_TEST_EQ(nn::format_graph_key(k, nullptr, 0), std::size_t{0});

    SEPPIA_TEST_CHECK(!models::should_retain_dual_dispatch_graphs(false, false));
    SEPPIA_TEST_CHECK(models::should_retain_dual_dispatch_graphs(true, false));
    SEPPIA_TEST_CHECK(models::should_retain_dual_dispatch_graphs(false, true));
    SEPPIA_TEST_CHECK(models::should_retain_dual_dispatch_graphs(true, true));
    SEPPIA_TEST_CHECK(mem::step_graph_cache_capacity(200, false) >= std::size_t{200});
    SEPPIA_TEST_CHECK(mem::step_graph_cache_capacity(200, true) >= std::size_t{400});
}

void verify_muse_glimmer_closure() {
    namespace mg = seppia::models::muse_glimmer;
    constexpr int k_max_slots = 8;
    constexpr int k_max_verify = 64;
    const auto slot_buckets = build_slot_buckets(k_max_slots);
    const auto verify_buckets = build_verify_buckets(k_max_verify);

    for (const bool fast_head : {false, true}) {
        for (const bool has_drafter : {false, true}) {
            for (const bool record_taps : {false, true}) {
                if (record_taps && !has_drafter) continue;
                const bool use_tree = has_drafter && record_taps;
                const mem::WarmGraphProfile profile = mg::warm_graph_profile({
                    .fast_head = fast_head,
                    .has_drafter = has_drafter,
                    .record_taps = record_taps,
                    .use_trees = use_tree,
                });
                for (const bool kv_is_sealed : {false, true}) {
                    for (const bool embed_on_host : {false, true}) {
                        for (const mem::SoloWideMode solo_wide :
                             {mem::SoloWideMode::none, mem::SoloWideMode::wide_suffix}) {
                            if (!has_drafter && solo_wide != mem::SoloWideMode::none) continue;
                            const mem::PoolConfig pool{
                                .max_slots = k_max_slots,
                                .max_spec_verify_rows = has_drafter ? k_max_verify : 0,
                                .suffix_slots = has_drafter ? 1 : 0,
                            };
                            const mem::WarmGraphPlan plan{
                                .flags = profile.flags | mem::k_warm_graphs_enabled |
                                         mem::k_warm_pool_ready |
                                         (pool.suffix_slots > 0 ? mem::k_warm_suffix_burst
                                                                : mem::k_warm_none),
                                .max_slots = k_max_slots,
                                .max_verify_rows = has_drafter ? k_max_verify : 0,
                                .max_decode_m = mg::k_max_decode_m,
                            };
                            const mg::StepKeyContext ctx{
                                .kv_format = kv_is_sealed ? kv::Format::seal4 : kv::Format::int8,
                                .kv_generation = 1u,
                            };

                            KeySet warmed;
                            const auto record_mg_batch = [&](const mem::WarmBatch& b) {
                                const int eff_rows = mg::pick_step_row_bucket(b.rows);
                                const bool is_verify = (b.rows > b.slots) || b.force_verify;
                                const nn::HeadSamplePath hp =
                                    (!fast_head || eff_rows > mem::k_max_pruned_batch_rows ||
                                     b.head == mem::WarmHead::dense ||
                                     b.head == mem::WarmHead::masked)
                                        ? nn::HeadSamplePath::dense_logits
                                        : (b.head == mem::WarmHead::topk
                                               ? nn::HeadSamplePath::pruned_topk
                                               : nn::HeadSamplePath::pruned_argmax);
                                const std::uint8_t flags = mg::make_batch_step_flags(
                                    false, is_verify, b.record_taps, b.use_tree);
                                warmed.insert(mg::make_step_key(ctx, eff_rows, b.slots, hp,
                                                                nn::StepKind::batch_verify, flags));
                            };
                            mem::for_each_warm_graph(plan, slot_buckets, verify_buckets,
                                                     record_mg_batch);
                            const int solo_cap =
                                has_drafter ? std::max(k_max_verify, k_max_slots) : 1;
                            const mg::SoloWarmConfig solo_cfg{
                                .fast_head = fast_head,
                                .has_drafter = has_drafter,
                                .has_taps = record_taps,
                                .supports_tree = use_tree,
                                .embed_on_host = embed_on_host,
                                .kv_is_sealed = kv_is_sealed,
                                .verify_cap = solo_cap,
                                .max_ctx = 4096,
                                .solo_wide = solo_wide,
                            };
                            const auto record_mg_solo = [&](const mg::SoloWarmSpec& s) {
                                const std::uint8_t flags = mg::make_solo_step_flags(
                                    true, false, s.rows, s.record_taps, s.is_tree,
                                    s.is_device_handoff);
                                const nn::StepKind sk =
                                    (s.rows > 1) ? nn::StepKind::wide_verify
                                                 : nn::StepKind::linear_decode;
                                warmed.insert(
                                    mg::make_step_key(ctx, s.rows, 1, s.head_path, sk, flags));
                            };
                            mg::for_each_solo_warm_spec(solo_cfg, record_mg_solo);

                            std::vector<nn::StepKey> live;
                            for (int slots : slot_buckets) {
                                for (int req_rows :
                                     {slots, slots * 2, slots * 4, slots * 8, slots * 16}) {
                                    const int max_r = std::min(
                                        pool.max_spec_verify_rows,
                                        mem::pick_verify_bucket_rows(
                                            slots * std::max(mg::k_max_decode_m,
                                                             1 + mem::k_batch_suffix_burst_tokens)));
                                    const bool is_v = req_rows > slots;
                                    if (is_v && (req_rows > max_r || max_r == 0)) continue;
                                    const int r_bucket =
                                        is_v ? mem::pick_verify_bucket_rows(req_rows) : slots;
                                    if (is_v && r_bucket > pool.max_spec_verify_rows) continue;
                                    const int eff_r = mg::pick_step_row_bucket(r_bucket);
                                    const bool can_fast =
                                        fast_head && eff_r <= mem::k_max_pruned_batch_rows;
                                    const bool suffix_only =
                                        is_v && r_bucket > slots * mg::k_max_decode_m;
                                    const bool can_tree = is_v && use_tree && !suffix_only &&
                                                          slots >= 2 &&
                                                          slots <= mem::k_max_batch_tree_slots &&
                                                          r_bucket >= slots * 4;
                                    for (const bool rt : {false, true}) {
                                        if (rt && !record_taps) continue;
                                        if (!is_v && rt != record_taps) continue;
                                        for (const bool tr : {false, true}) {
                                            if (tr && !can_tree) continue;
                                            const std::uint8_t f =
                                                mg::make_batch_step_flags(false, is_v, rt, tr);
                                            if (!can_fast || (!tr && !suffix_only)) {
                                                live.push_back(mg::make_step_key(
                                                    ctx, eff_r, slots,
                                                    nn::HeadSamplePath::dense_logits,
                                                    nn::StepKind::batch_verify, f));
                                            }
                                            if (can_fast) {
                                                live.push_back(mg::make_step_key(
                                                    ctx, eff_r, slots,
                                                    nn::HeadSamplePath::pruned_argmax,
                                                    nn::StepKind::batch_verify, f));
                                                if (!suffix_only) {
                                                    live.push_back(mg::make_step_key(
                                                        ctx, eff_r, slots,
                                                        nn::HeadSamplePath::pruned_topk,
                                                        nn::StepKind::batch_verify, f));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            live.push_back(mg::make_step_key(
                                ctx, 1, 1, nn::HeadSamplePath::dense_logits,
                                nn::StepKind::linear_decode,
                                mg::make_solo_step_flags(true, false, 1, false, false, false)));
                            if (has_drafter) {
                                for (int m = 1; m <= mg::k_max_decode_m; ++m) {
                                    const nn::StepKind sk =
                                        (m > 1) ? nn::StepKind::wide_verify
                                                : nn::StepKind::linear_decode;
                                    live.push_back(mg::make_step_key(
                                        ctx, m, 1, nn::HeadSamplePath::dense_logits, sk,
                                        mg::make_solo_step_flags(true, false, m, record_taps,
                                                                 false, false)));
                                    if (fast_head) {
                                        live.push_back(mg::make_step_key(
                                            ctx, m, 1, nn::HeadSamplePath::pruned_argmax, sk,
                                            mg::make_solo_step_flags(true, false, m, record_taps,
                                                                     false, false)));
                                        if (m > 1 && !embed_on_host) {
                                            live.push_back(mg::make_step_key(
                                                ctx, m, 1, nn::HeadSamplePath::pruned_argmax, sk,
                                                mg::make_solo_step_flags(true, false, m,
                                                                         record_taps, false,
                                                                         true)));
                                        }
                                    }
                                }
                                if (fast_head && !kv_is_sealed &&
                                    solo_wide != mem::SoloWideMode::none) {
                                    for (int w : mem::solo_wide_warm_buckets(solo_wide)) {
                                        if (w <= mg::k_max_decode_m || w > solo_cap) continue;
                                        live.push_back(mg::make_step_key(
                                            ctx, w, 1, nn::HeadSamplePath::pruned_argmax,
                                            nn::StepKind::wide_verify,
                                            mg::make_solo_step_flags(true, false, w, record_taps,
                                                                     false, false)));
                                    }
                                }
                                if (fast_head && use_tree && !embed_on_host) {
                                    for (int tw : mg::k_solo_tree_widths) {
                                        live.push_back(mg::make_step_key(
                                            ctx, tw, 1, nn::HeadSamplePath::pruned_argmax,
                                            nn::StepKind::wide_verify,
                                            mg::make_solo_step_flags(true, false, tw, record_taps,
                                                                     true, false)));
                                    }
                                }
                            }
                            assert_closure_and_budget("muse_glimmer", warmed, live, profile, pool,
                                                      has_drafter,
                                                      {.embed_on_host = embed_on_host,
                                                       .kv_is_sealed = kv_is_sealed,
                                                       .solo_wide = solo_wide},
                                                      false);
                        }
                    }
                }
            }
        }
    }
}

void verify_qwen4_closure() {
    namespace q4 = seppia::models::qwen4;
    constexpr int k_max_slots = 8;
    constexpr int k_max_verify = 128;
    const auto slot_buckets = build_slot_buckets(k_max_slots);
    const auto verify_buckets = build_verify_buckets(k_max_verify);
    const auto wants_sparse = [](int) noexcept { return false; };
    const auto can_overlap = [](int rows) noexcept { return rows <= q4::k_max_decode_m; };

    for (const bool fast_head : {false, true}) {
        for (const bool has_drafter : {false, true}) {
            for (const bool record_taps : {false, true}) {
                if (record_taps && !has_drafter) continue;
                for (const bool has_sparse : {false, true}) {
                    for (const bool staged_ple : {false, true}) {
                        const bool use_tree = has_drafter && record_taps;
                        const mem::WarmGraphProfile profile = q4::warm_graph_profile({
                            .fast_head = fast_head,
                            .has_drafter = has_drafter,
                            .record_taps = record_taps,
                            .use_trees = use_tree,
                            .has_sparse_attn = has_sparse,
                            .staged_ple = staged_ple,
                        });
                        const mem::SoloWideMode solo_wide =
                            has_drafter ? mem::SoloWideMode::wide_suffix : mem::SoloWideMode::none;
                        const mem::PoolConfig pool{
                            .max_slots = k_max_slots,
                            .max_spec_verify_rows = has_drafter ? k_max_verify : 0,
                            .suffix_slots = has_drafter ? 1 : 0,
                        };
                        const mem::WarmGraphPlan plan{
                            .flags = profile.flags | mem::k_warm_graphs_enabled |
                                     mem::k_warm_pool_ready |
                                     (pool.suffix_slots > 0 ? mem::k_warm_suffix_burst
                                                            : mem::k_warm_none),
                            .max_slots = k_max_slots,
                            .max_verify_rows = has_drafter ? k_max_verify : 0,
                            .max_decode_m = q4::k_max_decode_m,
                        };
                        const q4::SoloWarmConfig solo_cfg{
                            .fast_head = fast_head,
                            .has_drafter = has_drafter,
                            .supports_tree = use_tree,
                            .warm_sparse_qsa = has_sparse,
                            .warm_ple_slot1 = staged_ple,
                            .kv_resident = false,
                            .linear_limit = has_drafter ? q4::k_max_decode_m : 1,
                            .solo_cap = has_drafter ? q4::k_max_step_rows : 1,
                            .can_overlap_ctx = record_taps,
                            .solo_wide = solo_wide,
                        };

                        KeySet warmed;
                        std::vector<nn::StepKey> live;
                        for (const bool direct : {false, true}) {
                            const q4::StepKeyContext ctx{
                                .kv_format = kv::Format::int8,
                                .kv_generation = 1u,
                                .direct_experts = direct,
                            };
                            const auto emit_batch_warm = [&](bool sparse) {
                                const auto record_q4_batch = [&](const mem::WarmBatch& b) {
                                    const bool is_verify = (b.rows > b.slots) || b.force_verify;
                                    const bool solo_c1 =
                                        !is_verify && b.slots == 1 && b.first_slot == 0;
                                    const int eff_rows =
                                        solo_c1 ? 1 : q4::pick_step_row_bucket(b.rows);
                                    const nn::StepHeadKind hk =
                                        (!fast_head || eff_rows > mem::k_max_pruned_batch_rows ||
                                         b.head == mem::WarmHead::dense ||
                                         b.head == mem::WarmHead::masked)
                                            ? nn::StepHeadKind::dense_logits
                                            : (b.head == mem::WarmHead::topk
                                                   ? nn::StepHeadKind::pruned_topk
                                                   : nn::StepHeadKind::pruned_argmax);
                                    const nn::StepKind kind =
                                        solo_c1 ? nn::StepKind::linear_decode
                                                : nn::StepKind::batch_verify;
                                    const bool can_ov =
                                        !solo_c1 && record_taps &&
                                        eff_rows <= b.slots * q4::k_max_decode_m &&
                                        can_overlap(eff_rows);
                                    const std::uint8_t flags = q4::make_step_flags(
                                        true, false, sparse, can_ov, false, b.use_tree);
                                    warmed.insert(q4::make_step_key(
                                        ctx, eff_rows, static_cast<std::uint8_t>(hk), kind, flags,
                                        b.slots, 0));
                                };
                                mem::for_each_warm_graph(plan, slot_buckets, verify_buckets,
                                                         record_q4_batch);
                            };
                            emit_batch_warm(false);
                            if (has_sparse) emit_batch_warm(true);
                            const auto record_q4_solo = [&](const q4::SoloWarmSpec& s) {
                                const std::uint8_t flags = q4::make_step_flags(
                                    true, false, s.sparse_qsa, s.overlap_ctx, false, false);
                                warmed.insert(q4::make_step_key(
                                    ctx, s.rows, static_cast<std::uint8_t>(s.head), s.mode, flags,
                                    1, s.ple_slot));
                            };
                            q4::for_each_solo_warm_spec(solo_cfg, wants_sparse, can_overlap,
                                                        record_q4_solo);

                            for (const bool sparse : {false, true}) {
                                if (sparse && !has_sparse) continue;
                                for (int slots : slot_buckets) {
                                    for (int slot0 : {0, 1}) {
                                        if (slots > 1 && slot0 > 0) continue;
                                        const bool solo_c1 = (slots == 1 && slot0 == 0);
                                        const nn::StepKind dk = solo_c1
                                                                    ? nn::StepKind::linear_decode
                                                                    : nn::StepKind::batch_verify;
                                        const int eff_r =
                                            solo_c1 ? 1 : q4::pick_step_row_bucket(slots);
                                        const bool ov =
                                            !solo_c1 && record_taps && can_overlap(eff_r);
                                        const std::uint8_t df = q4::make_step_flags(
                                            true, false, sparse, ov, false, false);
                                        live.push_back(q4::make_step_key(
                                            ctx, eff_r,
                                            static_cast<std::uint8_t>(
                                                nn::StepHeadKind::dense_logits),
                                            dk, df, slots, 0));
                                        if (fast_head) {
                                            live.push_back(q4::make_step_key(
                                                ctx, eff_r,
                                                static_cast<std::uint8_t>(
                                                    nn::StepHeadKind::pruned_argmax),
                                                dk, df, slots, 0));
                                            live.push_back(q4::make_step_key(
                                                ctx, eff_r,
                                                static_cast<std::uint8_t>(
                                                    nn::StepHeadKind::pruned_topk),
                                                dk, df, slots, 0));
                                        }
                                    }
                                    if (!has_drafter) continue;
                                    const int max_r = std::min(
                                        pool.max_spec_verify_rows,
                                        mem::pick_verify_bucket_rows(
                                            slots *
                                            std::max(q4::k_max_decode_m,
                                                     1 + mem::k_batch_suffix_burst_tokens)));
                                    for (int vb : verify_buckets) {
                                        if (vb <= slots || vb > max_r) continue;
                                        const int eff_r = q4::pick_step_row_bucket(vb);
                                        const bool suffix_only = vb > slots * q4::k_max_decode_m;
                                        const bool can_tree = !suffix_only && use_tree &&
                                                              slots >= 2 &&
                                                              slots <= mem::k_max_batch_tree_slots &&
                                                              vb >= slots * 4;
                                        for (const bool tr : {false, true}) {
                                            if (tr && !can_tree) continue;
                                            const bool ov =
                                                record_taps && !suffix_only && can_overlap(eff_r);
                                            const bool can_fast =
                                                fast_head && eff_r <= mem::k_max_pruned_batch_rows;
                                            const std::uint8_t vf = q4::make_step_flags(
                                                true, false, sparse, ov, false, tr);
                                            if (!can_fast || (!tr && !suffix_only)) {
                                                live.push_back(q4::make_step_key(
                                                    ctx, eff_r,
                                                    static_cast<std::uint8_t>(
                                                        nn::StepHeadKind::dense_logits),
                                                    nn::StepKind::batch_verify, vf, slots, 0));
                                            }
                                            if (can_fast) {
                                                live.push_back(q4::make_step_key(
                                                    ctx, eff_r,
                                                    static_cast<std::uint8_t>(
                                                        nn::StepHeadKind::pruned_argmax),
                                                    nn::StepKind::batch_verify, vf, slots, 0));
                                                if (!suffix_only) {
                                                    live.push_back(q4::make_step_key(
                                                        ctx, eff_r,
                                                        static_cast<std::uint8_t>(
                                                            nn::StepHeadKind::pruned_topk),
                                                        nn::StepKind::batch_verify, vf, slots, 0));
                                                }
                                            }
                                        }
                                    }
                                }
                                if (has_drafter) {
                                    for (int m = 2; m <= q4::k_max_decode_m; ++m) {
                                        if (use_tree && m != q4::k_evict_tree_m &&
                                            m != q4::k_max_decode_m) {
                                            continue;
                                        }
                                        const bool ov = record_taps && can_overlap(m);
                                        const std::uint8_t f = q4::make_step_flags(
                                            true, false, sparse, ov, false, false);
                                        live.push_back(q4::make_step_key(
                                            ctx, m,
                                            static_cast<std::uint8_t>(
                                                nn::StepHeadKind::dense_logits),
                                            nn::StepKind::solo_verify_only, f, 1, 0));
                                        if (fast_head) {
                                            live.push_back(q4::make_step_key(
                                                ctx, m,
                                                static_cast<std::uint8_t>(
                                                    nn::StepHeadKind::pruned_argmax),
                                                nn::StepKind::solo_verify_only, f, 1, 0));
                                            live.push_back(q4::make_step_key(
                                                ctx, m,
                                                static_cast<std::uint8_t>(
                                                    nn::StepHeadKind::pruned_topk),
                                                nn::StepKind::solo_verify_only, f, 1, 0));
                                        }
                                    }
                                    if (fast_head) {
                                        for (int w : mem::solo_wide_warm_buckets(solo_wide)) {
                                            if (w <= q4::k_max_decode_m) continue;
                                            const std::uint8_t wf = q4::make_step_flags(
                                                true, false, sparse, false, false, false);
                                            live.push_back(q4::make_step_key(
                                                ctx, w,
                                                static_cast<std::uint8_t>(
                                                    nn::StepHeadKind::pruned_argmax),
                                                nn::StepKind::solo_verify_only, wf, 1, 0));
                                            if (w <= mem::k_max_pruned_batch_rows) {
                                                live.push_back(q4::make_step_key(
                                                    ctx, w,
                                                    static_cast<std::uint8_t>(
                                                        nn::StepHeadKind::pruned_topk),
                                                    nn::StepKind::solo_verify_only, wf, 1, 0));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        assert_closure_and_budget("qwen4", warmed, live, profile, pool, has_drafter,
                                                  {.solo_wide = solo_wide}, true);
                    }
                }
            }
        }
    }
}

void verify_qwen35_closure() {
    namespace q35 = seppia::models::qwen35;
    constexpr int k_max_slots = 8;
    constexpr int k_max_verify = 64;
    const auto slot_buckets = build_slot_buckets(k_max_slots);
    const auto verify_buckets = build_verify_buckets(k_max_verify);
    const auto can_overlap_rows = [](int rows) noexcept { return rows <= q35::k_max_decode_m; };

    for (const bool fast_head : {false, true}) {
        for (const bool has_drafter : {false, true}) {
            for (const bool record_taps : {false, true}) {
                if (record_taps && !has_drafter) continue;
                const bool use_tree = has_drafter && record_taps;
                const mem::WarmGraphProfile profile = q35::warm_graph_profile({
                    .fast_head = fast_head,
                    .has_drafter = has_drafter,
                    .record_taps = record_taps,
                    .use_trees = use_tree,
                });
                const mem::PoolConfig pool{
                    .max_slots = k_max_slots,
                    .max_spec_verify_rows = has_drafter ? k_max_verify : 0,
                };
                const mem::WarmGraphPlan plan{
                    .flags = profile.flags | mem::k_warm_graphs_enabled | mem::k_warm_pool_ready,
                    .max_slots = k_max_slots,
                    .max_verify_rows = has_drafter ? k_max_verify : 0,
                    .max_decode_m = q35::k_max_decode_m,
                };
                const mem::SoloWideMode solo_wide =
                    has_drafter ? mem::SoloWideMode::wide_suffix : mem::SoloWideMode::none;
                const q35::SoloWarmConfig solo_cfg{
                    .fast_head = fast_head,
                    .has_drafter = has_drafter,
                    .supports_tree = use_tree,
                    .embed_on_host = false,
                    .kv_is_sealed = false,
                    .can_overlap_ctx = record_taps,
                    .linear_limit = has_drafter ? q35::k_max_decode_m : 1,
                    .cap = has_drafter ? k_max_verify : 1,
                    .solo_wide = solo_wide,
                };

                KeySet warmed;
                std::vector<nn::StepKey> live;
                for (const bool direct : {false, true}) {
                    const q35::StepKeyContext ctx{
                        .kv_format = kv::Format::int8,
                        .kv_generation = 1u,
                        .has_taps = record_taps,
                        .direct_experts = direct,
                    };
                    const auto record_q35_batch = [&](const mem::WarmBatch& b) {
                        const bool is_verify = (b.rows > b.slots) || b.force_verify;
                        const bool solo_c1 = !is_verify && b.slots == 1 && b.first_slot == 0;
                        const int eff_rows = solo_c1 ? 1 : q35::step_row_bucket_for(b.rows);
                        const nn::StepHeadKind hk =
                            (!fast_head || eff_rows > mem::k_max_pruned_batch_rows ||
                             b.head == mem::WarmHead::dense || b.head == mem::WarmHead::masked)
                                ? nn::StepHeadKind::dense_logits
                                : (b.head == mem::WarmHead::topk ? nn::StepHeadKind::pruned_topk
                                                                 : nn::StepHeadKind::pruned_argmax);
                        const nn::StepKind kind =
                            solo_c1 ? nn::StepKind::linear_decode : nn::StepKind::batch_verify;
                        const bool can_ov =
                            record_taps && b.record_taps && can_overlap_rows(eff_rows);
                        const std::uint8_t base_f =
                            q35::make_step_flags(true, false, false, false, b.use_tree);
                        warmed.insert(q35::make_step_key(ctx, static_cast<std::uint16_t>(eff_rows),
                                                         static_cast<std::uint16_t>(b.slots), hk,
                                                         kind, base_f));
                        if (can_ov) {
                            warmed.insert(q35::make_step_key(
                                ctx, static_cast<std::uint16_t>(eff_rows),
                                static_cast<std::uint16_t>(b.slots), hk, kind,
                                q35::make_step_flags(true, false, true, false, b.use_tree)));
                        }
                    };
                    mem::for_each_warm_graph(plan, slot_buckets, verify_buckets, record_q35_batch);
                    const auto record_q35_solo = [&](const q35::SoloWarmSpec& s) {
                        const std::uint8_t flags = q35::make_step_flags(
                            true, false, s.overlap_ctx, s.with_solo_tree, false);
                        warmed.insert(q35::make_step_key(
                            ctx, static_cast<std::uint16_t>(s.rows), 1, s.head, s.mode, flags));
                    };
                    q35::for_each_solo_warm_spec(solo_cfg, can_overlap_rows, record_q35_solo);

                    for (int slots : slot_buckets) {
                        for (int slot0 : {0, 1}) {
                            if (slots > 1 && slot0 > 0) continue;
                            const bool solo_c1 = (slots == 1 && slot0 == 0);
                            const nn::StepKind dk =
                                solo_c1 ? nn::StepKind::linear_decode : nn::StepKind::batch_verify;
                            const int eff_r = solo_c1 ? 1 : q35::step_row_bucket_for(slots);
                            const std::uint8_t df =
                                q35::make_step_flags(true, false, false, false, false);
                            live.push_back(q35::make_step_key(
                                ctx, static_cast<std::uint16_t>(eff_r),
                                static_cast<std::uint16_t>(slots), nn::StepHeadKind::dense_logits,
                                dk, df));
                            if (fast_head && eff_r <= mem::k_max_pruned_batch_rows) {
                                live.push_back(q35::make_step_key(
                                    ctx, static_cast<std::uint16_t>(eff_r),
                                    static_cast<std::uint16_t>(slots),
                                    nn::StepHeadKind::pruned_argmax, dk, df));
                                live.push_back(q35::make_step_key(
                                    ctx, static_cast<std::uint16_t>(eff_r),
                                    static_cast<std::uint16_t>(slots),
                                    nn::StepHeadKind::pruned_topk, dk, df));
                            }
                        }
                    }
                    if (has_drafter) {
                        for (int w : mem::solo_wide_warm_buckets(solo_wide)) {
                            if (w <= q35::k_max_decode_m || w > k_max_verify) continue;
                            const nn::StepHeadKind whk = fast_head
                                                             ? nn::StepHeadKind::pruned_argmax
                                                             : nn::StepHeadKind::dense_logits;
                            live.push_back(q35::make_step_key(
                                ctx, static_cast<std::uint16_t>(w), 1, whk,
                                nn::StepKind::solo_verify_only,
                                q35::make_step_flags(true, false, false, false, false)));
                        }
                        if (use_tree) {
                            const std::uint8_t tf =
                                q35::make_step_flags(true, false, true, true, false);
                            live.push_back(q35::make_step_key(
                                ctx, static_cast<std::uint16_t>(q35::k_evict_tree_m), 1,
                                fast_head ? nn::StepHeadKind::pruned_argmax
                                          : nn::StepHeadKind::dense_logits,
                                nn::StepKind::solo_verify_only, tf));
                        }
                    }
                }
                assert_closure_and_budget("qwen35", warmed, live, profile, pool, has_drafter,
                                          {.solo_wide = solo_wide}, true);
            }
        }
    }
}

void verify_nemochonk_closure() {
    namespace nc = seppia::models::nemochonk;
    constexpr int k_max_slots = 8;
    constexpr int k_max_verify = 64;
    const auto slot_buckets = build_slot_buckets(k_max_slots);
    const auto verify_buckets = build_verify_buckets(k_max_verify);

    for (const bool fast_head : {false, true}) {
        for (const bool has_drafter : {false, true}) {
            for (const bool record_taps : {false, true}) {
                if (record_taps && !has_drafter) continue;
                for (const bool has_sparse : {false, true}) {
                    for (const bool embed_on_host : {false, true}) {
                        const bool use_tree = has_drafter && record_taps;
                        const mem::WarmGraphProfile profile = nc::warm_graph_profile({
                            .fast_head = fast_head,
                            .has_drafter = has_drafter,
                            .record_taps = record_taps,
                            .use_trees = use_tree,
                            .has_sparse_attn = has_sparse,
                        });
                        const mem::PoolConfig pool{
                            .max_slots = k_max_slots,
                            .max_spec_verify_rows = has_drafter ? k_max_verify : 0,
                        };
                        const mem::WarmGraphPlan plan{
                            .flags = profile.flags | mem::k_warm_graphs_enabled |
                                     mem::k_warm_pool_ready,
                            .max_slots = k_max_slots,
                            .max_verify_rows = has_drafter ? k_max_verify : 0,
                            .max_decode_m = nc::k_max_decode_m,
                        };
                        const nc::SoloWarmConfig solo_cfg{
                            .fast_head = fast_head,
                            .has_drafter = has_drafter,
                            .has_taps = record_taps,
                            .supports_tree = use_tree,
                            .warm_sparse_dsa = has_sparse,
                            .embed_on_host = embed_on_host,
                            .kv_is_sealed = false,
                            .solo_cap = has_drafter ? nc::k_max_decode_m : 1,
                            .wide_cap = has_drafter ? nc::k_max_wide_verify_m : 0,
                            .max_ctx = 4096,
                        };

                        KeySet warmed;
                        std::vector<nn::StepKey> live;
                        for (const bool direct : {false, true}) {
                            const nc::StepKeyContext ctx{
                                .kv_format = kv::Format::fp8,
                                .kv_generation = 1u,
                                .direct_experts = direct,
                            };
                            const auto emit_batch_warm = [&](bool sparse) {
                                const auto record_nc_batch = [&](const mem::WarmBatch& b) {
                                    const bool is_verify = (b.rows > b.slots) || b.force_verify;
                                    const int eff_rows = nc::pick_step_row_bucket(b.rows);
                                    const nn::HeadSamplePath hp =
                                        (!fast_head || eff_rows > nc::k_max_step_rows ||
                                         b.head == mem::WarmHead::dense ||
                                         b.head == mem::WarmHead::masked)
                                            ? nn::HeadSamplePath::dense_logits
                                            : (b.head == mem::WarmHead::topk
                                                   ? nn::HeadSamplePath::pruned_topk
                                                   : nn::HeadSamplePath::pruned_argmax);
                                    const std::uint8_t flags = nc::make_solo_step_flags(
                                        true, sparse, false, is_verify ? 2 : 1, b.record_taps,
                                        b.use_tree, false);
                                    warmed.insert(nc::make_step_key(
                                        ctx, eff_rows, b.slots, static_cast<std::uint8_t>(hp),
                                        static_cast<std::uint8_t>(nn::StepKind::batch_verify),
                                        flags));
                                };
                                mem::for_each_warm_graph(plan, slot_buckets, verify_buckets,
                                                         record_nc_batch);
                            };
                            emit_batch_warm(false);
                            if (has_sparse) emit_batch_warm(true);
                            const auto record_nc_solo = [&](const nc::SoloWarmSpec& s) {
                                const nn::StepKind kind =
                                    (s.is_tree || s.rows > nc::k_max_decode_m)
                                        ? nn::StepKind::wide_verify
                                        : nn::StepKind::linear_decode;
                                const std::uint8_t flags = nc::make_solo_step_flags(
                                    true, s.sparse_dsa, false, s.rows, s.record_taps, s.is_tree,
                                    s.is_device_handoff);
                                warmed.insert(nc::make_step_key(
                                    ctx, s.rows, 1, static_cast<std::uint8_t>(s.head_path),
                                    static_cast<std::uint8_t>(kind), flags));
                            };
                            nc::for_each_solo_warm_spec(solo_cfg, record_nc_solo);

                            for (const bool sparse : {false, true}) {
                                if (sparse && !has_sparse) continue;
                                if (has_drafter) {
                                    for (int w : nc::k_wide_solo_widths) {
                                        const nn::HeadSamplePath whp =
                                            fast_head ? nn::HeadSamplePath::pruned_argmax
                                                      : nn::HeadSamplePath::dense_logits;
                                        for (const bool rt : {false, true}) {
                                            if (rt && !record_taps) continue;
                                            live.push_back(nc::make_step_key(
                                                ctx, w, 1, static_cast<std::uint8_t>(whp),
                                                static_cast<std::uint8_t>(
                                                    nn::StepKind::wide_verify),
                                                nc::make_solo_step_flags(true, sparse, false, w, rt,
                                                                         false, false)));
                                            if (fast_head && !embed_on_host) {
                                                live.push_back(nc::make_step_key(
                                                    ctx, w, 1, static_cast<std::uint8_t>(whp),
                                                    static_cast<std::uint8_t>(
                                                        nn::StepKind::wide_verify),
                                                    nc::make_solo_step_flags(true, sparse, false, w,
                                                                             rt, false, true)));
                                            }
                                        }
                                    }
                                    if (fast_head && use_tree && !embed_on_host) {
                                        for (const bool rt : {false, true}) {
                                            live.push_back(nc::make_step_key(
                                                ctx, nc::k_nemochonk_max_tree_nodes, 1,
                                                static_cast<std::uint8_t>(
                                                    nn::HeadSamplePath::pruned_argmax),
                                                static_cast<std::uint8_t>(
                                                    nn::StepKind::wide_verify),
                                                nc::make_solo_step_flags(
                                                    true, sparse, false,
                                                    nc::k_nemochonk_max_tree_nodes, rt, true,
                                                    false)));
                                        }
                                    }
                                }
                            }
                        }
                        const mem::GraphCostFlags cflags{.embed_on_host = embed_on_host};
                        assert_closure_and_budget("nemochonk", warmed, live, profile, pool,
                                                  has_drafter, cflags, true);
                    }
                }
            }
        }
    }
}

void verify_inkling2_closure() {
    namespace ik = seppia::models::inkling2;
    constexpr int k_max_slots = 8;
    constexpr int k_max_verify = 64;
    const auto slot_buckets = build_slot_buckets(k_max_slots);
    const auto verify_buckets = build_verify_buckets(k_max_verify);

    for (const bool fast_head : {false, true}) {
        for (const bool enable_spec : {false, true}) {
            for (const bool record_taps : {false, true}) {
                if (record_taps && !enable_spec) continue;
                const bool use_tree = enable_spec;
                const mem::WarmGraphProfile profile = ik::warm_graph_profile({
                    .fast_head = fast_head,
                    .has_drafter = enable_spec,
                    .record_taps = record_taps,
                    .use_trees = use_tree,
                    .graph_layers = ik::k_visits,
                });
                const mem::PoolConfig pool{
                    .max_slots = k_max_slots,
                    .max_spec_verify_rows = enable_spec ? k_max_verify : 0,
                };
                const mem::WarmGraphPlan plan{
                    .flags = profile.flags | mem::k_warm_graphs_enabled | mem::k_warm_pool_ready,
                    .max_slots = k_max_slots,
                    .max_verify_rows = enable_spec ? k_max_verify : 0,
                    .max_decode_m = ik::k_decode_widths.back(),
                };
                const ik::StepKeyContext ctx{
                    .pruned_ready = fast_head,
                    .kv_format = kv::Format::int8,
                    .kv_generation = 1u,
                    .max_ctx_tokens = 4096,
                };

                KeySet warmed;
                const auto record_ik_batch = [&](const mem::WarmBatch& b) {
                    const bool is_verify = (b.rows > b.slots) || b.force_verify;
                    const bool solo_c1 = !is_verify && b.slots == 1 && b.first_slot == 0;
                    const nn::HeadSamplePath hp =
                        (!fast_head || b.rows > mem::k_max_pruned_batch_rows ||
                         b.head == mem::WarmHead::dense || b.head == mem::WarmHead::masked)
                            ? nn::HeadSamplePath::dense_logits
                            : (b.head == mem::WarmHead::topk ? nn::HeadSamplePath::pruned_topk
                                                             : nn::HeadSamplePath::pruned_argmax);
                    const int top_k = (hp == nn::HeadSamplePath::dense_logits)
                                          ? 0
                                          : (hp == nn::HeadSamplePath::pruned_argmax
                                                 ? 1
                                                 : ik::k_graph_top_k);
                    const std::uint8_t flags = static_cast<std::uint8_t>(
                        (b.record_taps ? ik::k_step_flag_record_taps : 0u) |
                        (is_verify ? ik::k_step_flag_is_spec : 0u));
                    warmed.insert(ik::make_step_key(
                        ctx, solo_c1 ? ik::k_step_batch_solo : ik::k_step_batch_multi, hp, b.slots,
                        b.rows, flags, top_k, solo_c1 ? 0 : -1));
                };
                mem::for_each_warm_graph(plan, slot_buckets, verify_buckets, record_ik_batch);
                const ik::SoloWarmConfig solo_cfg{
                    .enable_spec = enable_spec,
                    .pruned_ready = fast_head,
                    .record_taps = record_taps,
                    .supports_tree = use_tree,
                    .tree_copy_in_graph = true,
                };
                const auto record_ik_solo = [&](const ik::SoloWarmSpec& s) {
                    warmed.insert(ik::make_step_key(ctx, s.step_kind, s.head_path, 1, s.rows,
                                                    s.flags, s.top_k, -1));
                };
                ik::for_each_solo_warm_spec(solo_cfg, record_ik_solo);

                std::vector<nn::StepKey> live;
                for (int slot_id : {0, 1, 2, 7}) {
                    const bool is_solo_c1 = (slot_id == 0);
                    const std::uint8_t df = record_taps ? ik::k_step_flag_record_taps : 0u;
                    live.push_back(ik::make_step_key(
                        ctx, is_solo_c1 ? ik::k_step_batch_solo : ik::k_step_batch_multi,
                        nn::HeadSamplePath::dense_logits, 1, 1, df, 0, is_solo_c1 ? 0 : -1));
                    if (fast_head) {
                        live.push_back(ik::make_step_key(
                            ctx, is_solo_c1 ? ik::k_step_batch_solo : ik::k_step_batch_multi,
                            nn::HeadSamplePath::pruned_argmax, 1, 1, df, 1, is_solo_c1 ? 0 : -1));
                        live.push_back(ik::make_step_key(
                            ctx, is_solo_c1 ? ik::k_step_batch_solo : ik::k_step_batch_multi,
                            nn::HeadSamplePath::pruned_topk, 1, 1, df, ik::k_graph_top_k,
                            is_solo_c1 ? 0 : -1));
                    }
                }
                if (fast_head) {
                    for (int sp_top_k : {1, 10, 20, 64}) {
                        (void)sp_top_k;
                        const std::uint8_t f = record_taps ? ik::k_step_flag_record_taps : 0u;
                        live.push_back(ik::make_step_key(ctx, ik::k_step_solo_decode,
                                                         nn::HeadSamplePath::pruned_topk, 1, 1, f,
                                                         ik::k_graph_top_k));
                        if (use_tree) {
                            for (const bool rt : {false, true}) {
                                if (rt && !record_taps) continue;
                                live.push_back(ik::make_step_key(
                                    ctx, ik::k_step_dflash_tree, nn::HeadSamplePath::pruned_topk, 1,
                                    ik::k_inkling2_max_tree_nodes,
                                    static_cast<std::uint8_t>(
                                        ik::k_step_flag_history |
                                        (rt ? ik::k_step_flag_record_taps : 0u)),
                                    ik::k_graph_top_k));
                            }
                        }
                    }
                }
                assert_closure_and_budget("inkling2", warmed, live, profile, pool, enable_spec,
                                          mem::GraphCostFlags{}, false);
            }
        }
    }

    SEPPIA_TEST_CHECK(ik::supports_paged_solo_spec(false));
    SEPPIA_TEST_CHECK(!ik::supports_paged_solo_spec(true));

    const ik::StepKeyContext unpaged_ctx{
        .pruned_ready = true,
        .kv_format = kv::Format::int8,
        .kv_generation = 1u,
        .max_ctx_tokens = 4096,
        .paged_slot0 = false,
    };
    const ik::StepKeyContext paged_ctx{
        .pruned_ready = true,
        .kv_format = kv::Format::int8,
        .kv_generation = 1u,
        .max_ctx_tokens = 4096,
        .paged_slot0 = true,
    };
    const nn::StepKey k_unpaged = ik::make_step_key(
        unpaged_ctx, ik::k_step_solo_decode, nn::HeadSamplePath::dense_logits, 1, 1, 0u, 0);
    const nn::StepKey k_paged = ik::make_step_key(
        paged_ctx, ik::k_step_solo_decode, nn::HeadSamplePath::dense_logits, 1, 1, 0u, 0);
    SEPPIA_TEST_CHECK(!(k_unpaged == k_paged));
    SEPPIA_TEST_EQ(static_cast<std::uint8_t>(k_unpaged.flags & ik::k_step_flag_paged_slot0),
                   std::uint8_t{0});
    SEPPIA_TEST_EQ(static_cast<std::uint8_t>(k_paged.flags & ik::k_step_flag_paged_slot0),
                   ik::k_step_flag_paged_slot0);
}

void verify_deepseek_closure() {
    namespace ds = seppia::models::deepseek;
    constexpr int k_max_slots = 8;
    const auto slot_buckets = build_slot_buckets(k_max_slots);
    const std::array<int, 0> no_verify{};
    const ModelConfig cfg = ds::default_config();
    const int l2_thresh = ds::l2_select_threshold(cfg);

    for (const bool has_drafter : {false, true}) {
        for (const int max_ctx : {4096, 24576, 65536}) {
            for (const bool has_engram : {false, true}) {
                const std::array<int, 4> ratios = {2, 2, 2, 1};
                std::array<int, 4> max_comp{};
                for (std::size_t i = 0; i < ratios.size(); ++i) {
                    max_comp[i] = max_ctx / ratios[i];
                }
                const std::vector<std::uint32_t> masks =
                    ds::reachable_l2_source_masks(ratios, max_comp, l2_thresh);
                const int islands =
                    has_engram ? static_cast<int>(ds::k_default_engram_layers.size()) + 1 : 1;

                const mem::WarmGraphProfile profile = ds::warm_graph_profile({
                    .has_drafter = has_drafter,
                    .has_sparse_attn = masks.size() > 1u,
                    .staged_ple = has_engram,
                    .max_compress_ratio = 2,
                });
                const mem::PoolConfig pool{.max_slots = k_max_slots, .max_spec_verify_rows = 0};
                const mem::WarmGraphPlan plan{
                    .flags = profile.flags | mem::k_warm_graphs_enabled | mem::k_warm_pool_ready,
                    .max_slots = k_max_slots,
                    .max_verify_rows = 0,
                };

                KeySet warmed;
                auto make_ctx = [&](int pos, std::uint32_t mask) {
                    return ds::StepKeyContext{
                        .kv_format = 0u,
                        .kv_generation = 1u,
                        .pending_pos = pos,
                        .max_compress_ratio = 2,
                        .source_mode_mask = mask,
                    };
                };
                const ds::ForwardFlags tap_flags =
                    has_drafter ? ds::k_fwd_record_taps : ds::k_fwd_none;

                const auto record_ds_batch = [&](const mem::WarmBatch& b) {
                    const bool solo_c1 = (b.slots == 1 && b.first_slot == 0);
                    if (solo_c1) {
                        if (islands == 1) {
                            warmed.insert(ds::make_step_key(
                                make_ctx(0, 0u),
                                {.m = 1, .batch_bucket_slots = 1, .flags = tap_flags}));
                        } else {
                            for (int isl = 0; isl < islands; ++isl) {
                                warmed.insert(ds::make_step_key(make_ctx(0, 0u),
                                                                {.m = 1,
                                                                 .island = isl,
                                                                 .batch_bucket_slots = 1,
                                                                 .flags = tap_flags}));
                            }
                        }
                    } else {
                        warmed.insert(ds::make_step_key(make_ctx(0, 0u),
                                                        {.m = b.slots,
                                                         .batch_bucket_slots = b.slots,
                                                         .is_multi_slot = true}));
                    }
                };
                mem::for_each_warm_graph(plan, slot_buckets, no_verify, record_ds_batch);
                const ds::SoloWarmConfig solo_cfg{
                    .decode1 = true,
                    .has_drafter = has_drafter,
                    .max_compress_ratio = 2,
                    .verify_row_buckets = no_verify,
                    .source_mode_masks = masks,
                };
                const auto record_ds_solo = [&](const ds::SoloWarmSpec& s) {
                    const ds::ForwardFlags f =
                        tap_flags |
                        (s.record_verify_history ? ds::k_fwd_record_verify_history
                                                 : ds::k_fwd_none);
                    if (islands == 1) {
                        warmed.insert(ds::make_step_key(
                            make_ctx(s.pos, s.source_mode_mask),
                            {.m = s.width, .batch_bucket_slots = 1, .flags = f}));
                    } else {
                        for (int isl = 0; isl < islands; ++isl) {
                            warmed.insert(ds::make_step_key(make_ctx(s.pos, s.source_mode_mask),
                                                            {.m = s.width,
                                                             .island = isl,
                                                             .batch_bucket_slots = 1,
                                                             .flags = f}));
                        }
                    }
                };
                ds::for_each_solo_warm_spec(solo_cfg, record_ds_solo);

                std::vector<nn::StepKey> live;
                for (int pos : {0, 1, 2, 16383, 16384, 16385, 32767, 32768, 32769, 65530}) {
                    for (int width : ds::k_verify_widths) {
                        if (width > 1 && !has_drafter) continue;
                        if (pos + width > max_ctx) continue;
                        std::array<int, 4> lens{};
                        for (std::size_t i = 0; i < ratios.size(); ++i) lens[i] = pos / ratios[i];
                        const std::uint32_t mask =
                            ds::compute_source_mode_mask(ratios, lens, pos, width, l2_thresh);
                        for (const bool rec_hist : {false, true}) {
                            if (width > 1 && !rec_hist) continue;
                            if (width == 1 && rec_hist && !has_drafter) continue;
                            const ds::ForwardFlags f =
                                tap_flags |
                                (rec_hist ? ds::k_fwd_record_verify_history : ds::k_fwd_none);
                            if (islands == 1) {
                                live.push_back(ds::make_step_key(
                                    make_ctx(pos, mask),
                                    {.m = width, .batch_bucket_slots = 1, .flags = f}));
                            } else {
                                for (int isl = 0; isl < islands; ++isl) {
                                    live.push_back(ds::make_step_key(
                                        make_ctx(pos, mask),
                                        {.m = width,
                                         .island = isl,
                                         .batch_bucket_slots = 1,
                                         .flags = f}));
                                }
                            }
                        }
                    }
                }
                for (int slots : slot_buckets) {
                    live.push_back(ds::make_step_key(
                        make_ctx(0, 0u),
                        {.m = slots, .batch_bucket_slots = slots, .is_multi_slot = true}));
                }
                assert_closure_and_budget("deepseek", warmed, live, profile, pool, has_drafter,
                                          mem::GraphCostFlags{}, false);
            }
        }
    }
}

void test_all_registered_runtime_families_covered() {
    int runtime_count = 0;
    for (const models::Family& f : models::families()) {
        if (!f.caps.has_runtime) continue;
        SEPPIA_TEST_CHECK(f.warm_graph_profile != nullptr);
        ++runtime_count;
        switch (f.id) {
            case models::ArchFamily::muse_glimmer:
                verify_muse_glimmer_closure();
                break;
            case models::ArchFamily::qwen4:
                verify_qwen4_closure();
                break;
            case models::ArchFamily::qwen35:
                verify_qwen35_closure();
                break;
            case models::ArchFamily::nemochonk:
                verify_nemochonk_closure();
                break;
            case models::ArchFamily::inkling2:
                verify_inkling2_closure();
                break;
            case models::ArchFamily::deepseek:
                verify_deepseek_closure();
                break;
            default:
                throw std::runtime_error("unhandled runtime family in warm_graph_key_closure: " +
                                         std::string(f.name));
        }
    }
    SEPPIA_TEST_EQ(runtime_count, 6);
}

void test_rtx4090_24gib_qwen4_startup_elastic_retains_dual_dispatch() {
    namespace q4 = seppia::models::qwen4;
    const mem::WarmGraphProfile prof = q4::warm_graph_profile({
        .fast_head = true,
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = false,
        .staged_ple = false,
    });
    const mem::PoolConfig pool{.max_slots = 4, .max_spec_verify_rows = 32};
    const bool retain_dual = models::should_retain_dual_dispatch_graphs(false, true);
    SEPPIA_TEST_CHECK(retain_dual);
    const models::StartupElasticFillInput in{
        .use_cuda_graphs = true,
        .can_become_direct = true,
        .num_layers = 30,
        .has_drafter = true,
        .pool = pool,
        .warm_graphs = prof,
        .bytes_to_full_direct = std::size_t{2400} << 20,
        .steady_primary_floor_bytes = std::size_t{512} << 20,
        .cur_free_bytes = std::size_t{4500} << 20,
        .cur_owned_bytes = std::size_t{19500} << 20,
        .trim_inactive_graphs = !retain_dual,
    };
    const models::StartupElasticFillPlan plan = models::plan_startup_elastic_fill(in);
    SEPPIA_TEST_CHECK(plan.should_fill);
    SEPPIA_TEST_CHECK(plan.allow_direct);
    SEPPIA_TEST_CHECK(plan.expects_dual_dispatch);

    const mem::WarmGraphProfile prof_40l = q4::warm_graph_profile({
        .fast_head = true,
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
        .staged_ple = false,
    });
    const mem::PoolConfig pool_40l{.max_slots = 2, .max_spec_verify_rows = 64};
    const std::size_t q4_40l_graphs = mem::count_warm_graphs(prof_40l, pool_40l, true);
    SEPPIA_TEST_CHECK(q4_40l_graphs <= std::size_t{146});
    const models::StartupElasticFillPlan plan_40l = models::plan_startup_elastic_fill({
        .use_cuda_graphs = true,
        .can_become_direct = true,
        .num_layers = 40,
        .has_drafter = true,
        .pool = pool_40l,
        .warm_graphs = prof_40l,
        .spent_graph_bytes = std::size_t{780} << 20,
        .bytes_to_full_direct = std::size_t{12480} << 20,
        .steady_primary_floor_bytes = std::size_t{256} << 20,
        .cur_free_bytes = std::size_t{14000} << 20,
        .cur_owned_bytes = std::size_t{9500} << 20,
        .trim_inactive_graphs = false,
    });
    SEPPIA_TEST_CHECK(plan_40l.should_fill);
    SEPPIA_TEST_CHECK(plan_40l.allow_direct);
    SEPPIA_TEST_CHECK(plan_40l.expects_dual_dispatch);
}

}  // namespace

int main() {
    return seppia::test::run("warm_graph_key_closure", [] {
        test_step_key_adl_and_dual_dispatch_contracts();
        test_all_registered_runtime_families_covered();
        test_rtx4090_24gib_qwen4_startup_elastic_retains_dual_dispatch();
    });
}
