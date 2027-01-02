#include "cli/args.h"
#include "core/perf.h"
#include "contract_runtime.h"
#include "engine/options.h"
#include "engine/schedule.h"
#include "pool_case.h"
#include "inkling2_chat_fixture.h"
#include "nn/batch.h"
#include "nn/dispatch.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "spec/plan/verify.h"
#include "spec/suffix.h"
#include "models/deepseek/probe.h"
#include "serve/http.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <cstdint>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::engine;
using Json = nlohmann::json;

struct ScopedPerfReset {
    ScopedPerfReset() noexcept {
        perf::set_console_echo(false);
        perf::state().reset();
    }
    ~ScopedPerfReset() noexcept {
        perf::set_console_echo(true);
        perf::state().reset();
    }
};

bool strict_emit_throws(const perf::RequestScope& sc, std::string_view expected_substr) {
    SEPPIA_TEST_CHECK(sc.metrics != nullptr);
    const bool prev = sc.metrics->strict_fastpath.exchange(true, std::memory_order_acq_rel);
    bool threw = false;
    try {
        perf::emit(sc, perf::Summary{});
    } catch (const std::runtime_error& e) {
        threw = std::string_view(e.what()).find(expected_substr) != std::string_view::npos;
    }
    sc.metrics->strict_fastpath.store(prev, std::memory_order_release);
    return threw;
}

void test_registered_model_family_contracts() {
    const std::span<const models::Family> fams = models::families();
    SEPPIA_TEST_CHECK(fams.size() >= 3);

    int checked_default_cfgs = 0;
    for (const models::Family& fam : fams) {
        SEPPIA_TEST_CHECK(fam.id != models::ArchFamily::unknown);
        SEPPIA_TEST_CHECK(!fam.name.empty());
        SEPPIA_TEST_CHECK(fam.matches_arch != nullptr);
        SEPPIA_TEST_CHECK(fam.parse_json != nullptr);
        SEPPIA_TEST_CHECK(fam.parse_gguf != nullptr);
        SEPPIA_TEST_CHECK(models::find_family(fam.id) == &fam);
        SEPPIA_TEST_CHECK(models::classify_arch(fam.name) == fam.id ||
                          fam.matches_arch(fam.name) || fam.id == models::ArchFamily::deepseek);

        if (fam.default_config != nullptr) {
            const ModelConfig cfg = fam.default_config();
            SEPPIA_TEST_CHECK(cfg.hidden > 0);
            SEPPIA_TEST_CHECK(cfg.num_layers > 0);
            SEPPIA_TEST_CHECK(cfg.vocab_size > 0);
            SEPPIA_TEST_CHECK(cfg.q_heads > 0);
            SEPPIA_TEST_CHECK(cfg.kv_heads > 0);
            SEPPIA_TEST_CHECK(cfg.head_dim > 0);
            SEPPIA_TEST_CHECK(cfg.kv_heads <= cfg.q_heads);
            SEPPIA_TEST_EQ(cfg.q_heads % cfg.kv_heads, 0);
            SEPPIA_TEST_CHECK(fam.caps.max_verify_nodes >= 2 &&
                              fam.caps.max_verify_nodes <= spec::k_max_tree_nodes);
            SEPPIA_TEST_CHECK(fam.caps.supports_vision_resident);
            if (cfg.has_mtp) SEPPIA_TEST_CHECK(cfg.max_mtp_depth >= 3);
            if (fam.id == models::ArchFamily::nemochonk) {
                SEPPIA_TEST_EQ(cfg.max_mtp_depth, 6);
                SEPPIA_TEST_EQ(fam.caps.max_verify_nodes, 8);
                SEPPIA_TEST_CHECK(fam.drafter_for_path != nullptr);
            }
            if (!fam.caps.supports_peer_vram_experts) {
                mem::MemoryPlan peer_plan{};
                peer_plan.expert_layers.push_back(mem::LayerExpertPlan{
                    .layer = 0,
                    .peer_device_id = 1,
                    .peer_vram_slots = 8,
                });
                SEPPIA_TEST_THROWS(models::validate_family_plan(fam.id, peer_plan),
                                   std::invalid_argument);
            }
            {
                mem::MemoryPlan empty_plan{};
                weights::Policy pol = weights::resolve(weights::QuantFormat::fp8, false, {}, cfg);
                pol.wproj[0] = weights::QuantFormat::int8;
                if (fam.caps.supports_per_layer_policy) {
                    models::validate_family_plan(fam.id, empty_plan, pol,
                                                 weights::QuantFormat::fp8);
                } else {
                    SEPPIA_TEST_THROWS(
                        models::validate_family_plan(fam.id, empty_plan, pol,
                                                     weights::QuantFormat::fp8),
                        std::invalid_argument);
                }
                weights::Policy ep_pol =
                    weights::resolve(weights::QuantFormat::fp8, false, {}, cfg);
                ep_pol.embed = weights::QuantFormat::int8;
                if (fam.caps.supports_embed_policy) {
                    models::validate_family_plan(fam.id, empty_plan, ep_pol,
                                                 weights::QuantFormat::fp8);
                } else {
                    SEPPIA_TEST_THROWS(
                        models::validate_family_plan(fam.id, empty_plan, ep_pol,
                                                     weights::QuantFormat::fp8),
                        std::invalid_argument);
                }
            }
            ++checked_default_cfgs;
        }
    }
    SEPPIA_TEST_CHECK(checked_default_cfgs >= 5);

    {
        weights::edit::Plan empty_edit{};
        SEPPIA_TEST_EQ(models::deepseek::validate_runtime_contract(kv::Format::fp8, empty_edit),
                       kv::Format::fp8);
        SEPPIA_TEST_EQ(models::deepseek::validate_runtime_contract(kv::Format::bf16, empty_edit),
                       kv::Format::bf16);
        SEPPIA_TEST_THROWS(
            (void)models::deepseek::validate_runtime_contract(kv::Format::int8, empty_edit),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            (void)models::deepseek::validate_runtime_contract(kv::Format::seal4, empty_edit),
            std::invalid_argument);
        weights::edit::Plan ablate_edit{};
        ablate_edit.kind = weights::edit::Kind::ablation;
        SEPPIA_TEST_THROWS(
            (void)models::deepseek::validate_runtime_contract(kv::Format::fp8, ablate_edit),
            std::invalid_argument);
    }

    {
        gpu::Facts f4090{};
        f4090.cc_major = 8;
        f4090.cc_minor = 9;
        f4090.sms = 128;
        f4090.vram_bytes = std::size_t{24} << 30;
        f4090.has_fp8 = true;
        f4090.has_l2_evict_first = true;
        const ResolvedOptions res = resolve_options(Options{}, f4090);
        for (const models::Family& fam : fams) {
            if (fam.default_config == nullptr) continue;
            models::DetectedModel det{};
            det.family = fam.id;
            det.config = fam.default_config();
            const DrafterResolution r_mtp = resolve_drafter(
                res, det, res.options.drafter, false, det.config.has_mtp, true);
            const spec::Kind want =
                (!fam.caps.default_drafter_requires_mtp || det.config.has_mtp)
                    ? fam.caps.default_drafter
                    : spec::Kind::none;
            SEPPIA_TEST_EQ(r_mtp.kind, want);
            if (want == spec::Kind::none) {
                SEPPIA_TEST_EQ(r_mtp.off_reason, std::string("no drafter found"));
            }
            const DrafterResolution r_no_embed = resolve_drafter(
                res, det, res.options.drafter, false, det.config.has_mtp, false);
            SEPPIA_TEST_EQ(r_no_embed.kind, spec::Kind::none);
            if (want != spec::Kind::none) {
                SEPPIA_TEST_EQ(r_no_embed.off_reason, std::string("no shared embeddings"));
            }
        }
    }
}

void test_mega_graph_head_policy_and_strict_fastpath() {
    ScopedPerfReset guard;

    const spec::SoloConstraintGate unconstrained =
        spec::eval_solo_constraint_gate(nullptr, 64, 8, 15, 16);
    SEPPIA_TEST_CHECK(!unconstrained.constrain_round);
    SEPPIA_TEST_CHECK(unconstrained.allow_mega);
    SEPPIA_TEST_CHECK(unconstrained.allow_wide);
    SEPPIA_TEST_CHECK(unconstrained.allow_cascade);

    const spec::SoloConstraintGate short_rem =
        spec::eval_solo_constraint_gate(nullptr, 4, 8, 15, 16);
    SEPPIA_TEST_CHECK(!short_rem.allow_mega);
    SEPPIA_TEST_CHECK(!short_rem.allow_wide);
    SEPPIA_TEST_CHECK(!short_rem.allow_cascade);

    {
        struct ForcedOnlyConstraint final : TokenConstraint {
            std::array<int32_t, 3> forced{10, 11, 12};
            std::size_t pos = 0;
            bool is_active() const noexcept override { return pos < forced.size(); }
            std::span<const int32_t> pending_forced_tokens() const noexcept override {
                return pos < forced.size()
                           ? std::span<const int32_t>(forced.data() + pos, forced.size() - pos)
                           : std::span<const int32_t>{};
            }
            bool fill_bitmask(uint32_t*, int) override { return false; }
            void accept(int32_t tok) override {
                if (pos < forced.size() && tok == forced[pos]) ++pos;
            }
            bool try_accept(int32_t tok) override {
                if (pos < forced.size() && tok != forced[pos]) return false;
                if (pos < forced.size()) ++pos;
                return true;
            }
            int checkpoint() const noexcept override { return static_cast<int>(pos); }
            void rollback_to(int mark) override { pos = static_cast<std::size_t>(mark); }
            void commit() override {}
        };
        const std::array<int32_t, 1> stops{99};
        ForcedOnlyConstraint c1;
        const auto cont = spec::take_pending_forced_tokens(&c1, 7, 10, 64, stops);
        SEPPIA_TEST_EQ(cont.emitted.size(), std::size_t{3});
        SEPPIA_TEST_CHECK(!cont.hit_stop);
        SEPPIA_TEST_EQ(cont.feed.size(), std::size_t{3});
        SEPPIA_TEST_EQ(cont.feed[0], 7);
        SEPPIA_TEST_EQ(cont.feed[1], 10);
        SEPPIA_TEST_EQ(cont.feed[2], 11);

        ForcedOnlyConstraint c2;
        const auto cut_gen = spec::take_pending_forced_tokens(&c2, 7, 2, 64, stops);
        SEPPIA_TEST_EQ(cut_gen.emitted.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(!cut_gen.hit_stop);

        ForcedOnlyConstraint c3;
        const std::array<int32_t, 1> stop_mid{11};
        const auto hit_stop = spec::take_pending_forced_tokens(&c3, 7, 10, 64, stop_mid);
        SEPPIA_TEST_EQ(hit_stop.emitted.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(hit_stop.hit_stop);
    }

    {
        struct BudgetConstraint final : TokenConstraint {
            int budget = 3;
            int seen = 0;
            std::array<int32_t, 2> forced{901, 902};
            std::size_t forced_pos = 0;

            bool is_active() const noexcept override { return seen >= budget && forced_pos < forced.size(); }
            bool may_activate_mid_round() const noexcept override { return seen < budget; }
            bool may_activate_within(int tokens) const noexcept override {
                return seen < budget && (budget - seen) <= std::max(1, tokens);
            }
            int remaining_before_forced_close() const noexcept override {
                return seen < budget ? (budget - seen) : -1;
            }
            std::span<const int32_t> pending_forced_tokens() const noexcept override {
                if (seen >= budget && forced_pos < forced.size()) {
                    return std::span<const int32_t>(forced.data() + forced_pos,
                                                    forced.size() - forced_pos);
                }
                return {};
            }
            bool fill_bitmask(uint32_t*, int) override { return false; }
            void accept(int32_t tok) override { (void)try_accept(tok); }
            bool try_accept(int32_t tok) override {
                if (seen < budget) {
                    ++seen;
                    return true;
                }
                if (forced_pos < forced.size()) {
                    if (tok != forced[forced_pos]) return false;
                    ++forced_pos;
                    return true;
                }
                return true;
            }
            int checkpoint() const noexcept override { return seen * 100 + static_cast<int>(forced_pos); }
            void rollback_to(int mark) override {
                seen = mark / 100;
                forced_pos = static_cast<std::size_t>(mark % 100);
            }
            void commit() override {}
        } bc;

        const auto g_before = spec::eval_solo_constraint_gate(&bc, 64, 8, 15, 16);
        SEPPIA_TEST_EQ(g_before.rem_force, 3);
        SEPPIA_TEST_EQ(g_before.rem_spec, 3);
        SEPPIA_TEST_CHECK(!g_before.allow_mega);
        SEPPIA_TEST_CHECK(!g_before.allow_wide);

        const std::array<int32_t, 5> proposed{5, 6, 7, 8, 9};
        const auto rc = spec::commit_spec_round_tokens(proposed, 64, {}, &bc, false);
        SEPPIA_TEST_EQ(rc.emit_tokens, 3);
        SEPPIA_TEST_EQ(rc.round_tokens, 3);
        SEPPIA_TEST_CHECK(rc.constraint_truncated);
        SEPPIA_TEST_EQ(bc.pending_forced_tokens().size(), std::size_t{2});
    }

    nn::HeadSampleQuery hq{};
    hq.m = 8;
    hq.top_k = 1;
    hq.has_pruned = true;
    SEPPIA_TEST_EQ(nn::pick_head_path(hq), nn::HeadSamplePath::pruned_argmax);
    hq.m = 16;
    hq.has_s8tc_q6k = false;
    SEPPIA_TEST_EQ(nn::pick_head_path(hq), nn::HeadSamplePath::dense_logits);
    hq.has_s8tc_q6k = true;
    SEPPIA_TEST_EQ(nn::pick_head_path(hq), nn::HeadSamplePath::s8tc_q6k_topk);

    {
        perf::Metrics ep{};
        perf::RequestScope sc(&ep);
        perf::state().record_mega_graph(true);
        const std::string line = perf::format_summary(sc, perf::Summary{});
        SEPPIA_TEST_CHECK(line.find("mega_graph=ON(replays=1)") != std::string::npos);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).empty());
        SEPPIA_TEST_CHECK(!strict_emit_throws(sc, "strict_fastpath"));
    }

    {
        perf::Metrics ep{};
        perf::RequestScope sc(&ep);
        perf::state().record_mega_graph(false, "constraint", false);
        const std::string line = perf::format_summary(sc, perf::Summary{});
        SEPPIA_TEST_CHECK(line.find("mega_graph=OFF(constraint)") != std::string::npos);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).empty());
        SEPPIA_TEST_CHECK(!strict_emit_throws(sc, "strict_fastpath"));
    }

    {
        perf::Metrics ep{};
        perf::RequestScope sc(&ep);
        perf::state().record_mega_graph(false, "non_mega_head", true);
        const std::string line = perf::format_summary(sc, perf::Summary{});
        const std::string warns = perf::format_warnings(sc);
        SEPPIA_TEST_CHECK(line.find("mega_graph=OFF(non_mega_head)") != std::string::npos);
        SEPPIA_TEST_CHECK(warns.find("mega_graph=OFF(non_mega_head)") != std::string::npos);
        SEPPIA_TEST_CHECK(strict_emit_throws(sc, "mega_graph=OFF(non_mega_head)"));
    }
}

void test_l2_persist_telemetry_strict_flag_and_http_exposure() {
    ScopedPerfReset guard;

    {
        perf::Metrics ep{};
        perf::RequestScope sc(&ep);
        perf::state().l2_persist().hit(true);
        SEPPIA_TEST_CHECK(perf::format_summary(sc, perf::Summary{}).find("l2_persist=ON") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).empty());

        perf::state().l2_persist().hit(false, "apply_failed", true);
        SEPPIA_TEST_CHECK(
            perf::format_summary(sc, perf::Summary{}).find("l2_persist=OFF(apply_failed)") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).find("l2_persist=OFF(apply_failed)") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(strict_emit_throws(sc, "l2_persist=OFF(apply_failed)"));
    }

    const auto parse_engine = [](std::initializer_list<const char*> args_in) {
        std::vector<std::string> storage;
        storage.emplace_back("seppia");
        for (const char* a : args_in) storage.emplace_back(a);
        std::vector<char*> argv;
        argv.reserve(storage.size());
        for (std::string& s : storage) argv.push_back(s.data());
        cli::EngineFlags flags{};
        cli::ArgParser ap("seppia", "test");
        cli::add_engine_flags(ap, flags);
        ap.parse(static_cast<int>(argv.size()), argv.data());
        return cli::build_engine_options(ap, flags, false);
    };
    SEPPIA_TEST_CHECK(parse_engine({"--strict-fastpath", "on"}).strict_fastpath);
    SEPPIA_TEST_CHECK(parse_engine({"--strict-fastpath"}).strict_fastpath);
    SEPPIA_TEST_CHECK(!parse_engine({"--no-strict-fastpath"}).strict_fastpath);

    {
        const text::ChatFormat fmt = test::make_inkling2_test_format();
        test::ContractConfig cfg = test::make_reply_cfg("contract-test", fmt, "ok", 4096);
        cfg.initial_stats.perf_gates.decode_graph = "ON(replays=12)";
        cfg.initial_stats.perf_gates.spec_graph = "ON(replays=6)";
        cfg.initial_stats.perf_gates.mega_graph = "ON(replays=6)";
        cfg.initial_stats.perf_gates.wide_suffix = "N/A";
        cfg.initial_stats.perf_gates.batch_tree = "ON(replays=2)";
        cfg.initial_stats.perf_gates.l2_hints = "ON";
        cfg.initial_stats.perf_gates.l2_persist = "ON";
        cfg.initial_stats.perf_gates.prefill_gemm_pin = "ON";
        cfg.initial_stats.perf_gates.sliding_l2_split = "ON";
        cfg.initial_stats.perf_gates.moe_mma = "ON";
        cfg.max_batch = 16;
        cfg.max_batch_slots = 16;
        cfg.initial_stats.batch_size_max = 16;

        serve::ServerOptions opts;
        opts.model_id = "contract-test";
        test::TestServer ts(std::move(cfg), fmt, opts);

        const Json stats = test::get_json(ts.cli, "/v1/stats");
        const Json& pg = stats.at("perf_gates");
        SEPPIA_TEST_EQ(pg.at("mega_graph").get<std::string>(), std::string("ON(replays=6)"));
        SEPPIA_TEST_EQ(pg.at("l2_persist").get<std::string>(), std::string("ON"));
        SEPPIA_TEST_EQ(pg.at("batch_tree").get<std::string>(), std::string("ON(replays=2)"));
        SEPPIA_TEST_EQ(stats.at("batch").at("max").get<int>(), 16);

        const auto mres = test::get_raw(ts.cli, "/metrics");
        SEPPIA_TEST_CHECK(
            mres.body.find("seppia_perf_gate_active{model=\"contract-test\",gate=\"mega_graph\"} 1") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            mres.body.find("seppia_perf_gate_active{model=\"contract-test\",gate=\"l2_persist\"} 1") !=
            std::string::npos);
    }
}

void test_batch_spec_contract_invariants() {
    nn::BatchSpec ok{};
    ok.page_tokens = 16;
    ok.min_prefix_align_tokens = 16;
    ok.max_slots = 32;
    ok.recommended_max_slots = 16;
    ok.max_kv_pages = 1024;
    ok.mapped_kv_pages = 256;
    ok.checkpoint_slots = 4;
    ok.kv_page_bytes = 65536;
    ok.supports_device_drafts = true;
    ok.supports_batch_trees = true;
    SEPPIA_TEST_CHECK(nn::validate_batch_spec(ok) == nullptr);
    SEPPIA_TEST_CHECK(ok.supports_batching());

    {
        nn::BatchSpec shrunk = ok;
        shrunk.max_slots = 4;
        shrunk.recommended_max_slots = 32;
        SEPPIA_TEST_CHECK(nn::validate_batch_spec(shrunk) == nullptr);
        testing::PoolCase in{};
        in.spec = shrunk;
        in.target_ctx_tokens = 1024;
        in.free_vram_bytes = std::size_t{1} << 30;
        SEPPIA_TEST_CHECK(testing::resolve(in).max_slots <= shrunk.max_slots);
    }
    {
        nn::BatchSpec bad = ok;
        bad.supports_device_drafts = false;
        bad.supports_batch_trees = true;
        SEPPIA_TEST_CHECK(nn::validate_batch_spec(bad) != nullptr);
    }
    {
        nn::BatchSpec bad = ok;
        bad.recommended_max_slots = 0;
        SEPPIA_TEST_CHECK(nn::validate_batch_spec(bad) != nullptr);
    }
    {
        nn::BatchSpec bad = ok;
        bad.mapped_kv_pages = 2048;
        SEPPIA_TEST_CHECK(nn::validate_batch_spec(bad) != nullptr);
    }
    {
        nn::BatchSpec bad = ok;
        bad.kv_page_bytes = 0;
        SEPPIA_TEST_CHECK(nn::validate_batch_spec(bad) != nullptr);
    }
    {
        nn::BatchSpec bad = ok;
        bad.page_tokens = 12;
        SEPPIA_TEST_CHECK(nn::validate_batch_spec(bad) != nullptr);
    }
    {
        nn::BatchSpec serial{};
        serial.max_slots = 1;
        serial.recommended_max_slots = 1;
        SEPPIA_TEST_CHECK(nn::validate_batch_spec(serial) == nullptr);
        SEPPIA_TEST_CHECK(!serial.supports_batching());
    }
}

void test_perf_gates_multithreaded_tsan() {
    ScopedPerfReset guard;
    perf::Metrics ep_strict{};
    perf::Metrics ep_relaxed{};
    ep_strict.strict_fastpath.store(true, std::memory_order_release);
    ep_relaxed.strict_fastpath.store(false, std::memory_order_release);

    {
        perf::RequestScope init_strict(&ep_strict);
        perf::state().decode_graph().hit(false, "disabled by config", false);
        perf::state().note_engine("auto_embed_host",
                                  "embeddings placed on pinned host RAM by memory planner",
                                  perf::NoteSeverity::info);
        perf::state().note_engine("spill_mode_gpu_fallback",
                                  "host lacks AVX2/FMA/F16C; using gpu spill mode",
                                  perf::NoteSeverity::info);
        SEPPIA_TEST_CHECK(!perf::state().decode_graph().seen.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(ep_strict.decode_graph().seen.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(ep_strict.decode_graph().off.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(!ep_relaxed.decode_graph().seen.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(perf::state().engine_note_count("auto_embed_host"), std::size_t{1});
        SEPPIA_TEST_EQ(perf::state().engine_note_count("spill_mode_gpu_fallback"), std::size_t{1});
        SEPPIA_TEST_CHECK(perf::format_warnings(init_strict).empty());
        perf::emit(init_strict, perf::Summary{});
    }

    {
        perf::Metrics ep_cap{};
        ep_cap.strict_fastpath.store(true, std::memory_order_release);
        perf::RequestScope cap_scope(&ep_cap);
        for (std::size_t i = 0; i <= perf::k_max_perf_note_tags + 4; ++i) {
            const std::string tag = "info_tag_" + std::to_string(i);
            perf::state().note_engine(tag.c_str(), "benign planner note",
                                      perf::NoteSeverity::info);
        }
        SEPPIA_TEST_CHECK(perf::format_warnings(cap_scope).empty());
        perf::emit(cap_scope, perf::Summary{});
    }

    {
        perf::RequestScope init_relaxed(&ep_relaxed);
        perf::state().note_engine("relaxed_engine_only_warn", "simulated relaxed fallback");
        SEPPIA_TEST_EQ(perf::state().engine_note_count("relaxed_engine_only_warn"), std::size_t{1});
        SEPPIA_TEST_EQ(ep_strict.engine_note_count("relaxed_engine_only_warn"), std::size_t{0});
        SEPPIA_TEST_CHECK(perf::format_warnings(init_relaxed).find("relaxed_engine_only_warn") !=
                          std::string::npos);
        perf::emit(init_relaxed, perf::Summary{});
    }

    {
        perf::RequestScope req_strict(&ep_strict);
        perf::state().note("decode_graph_fallback", "unexpected runtime capture failure");
        SEPPIA_TEST_CHECK(perf::format_warnings(req_strict).find("decode_graph_fallback") !=
                          std::string::npos);
        SEPPIA_TEST_THROWS(perf::emit(req_strict, perf::Summary{}), std::runtime_error);
    }

    constexpr int k_threads = 8;
    constexpr int k_iters = 64;
    std::barrier sync_point(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                sync_point.arrive_and_wait();
                const bool is_strict_engine = (t % 2 == 0);
                perf::Metrics& ep = is_strict_engine ? ep_strict : ep_relaxed;
                for (int i = 0; i < k_iters; ++i) {
                    perf::RequestScope sc(&ep);
                    const bool active = ((t + i) % 3) != 0;
                    perf::state().record_mega_graph(active, active ? "" : "constraint", false);
                    perf::state().l2_persist().hit((t & 1) == 0, "disabled by profile", false);
                    if (is_strict_engine) {
                        perf::state().note_engine("auto_embed_host", "planner choice",
                                                  perf::NoteSeverity::info);
                        perf::state().note_engine("spill_mode_gpu_fallback", "boot info",
                                                  perf::NoteSeverity::info);
                        if (!perf::format_warnings(sc).empty()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        perf::emit(sc, perf::Summary{});
                    } else {
                        perf::state().note_engine("relaxed_engine_only_warn", "relaxed fallback");
                        if (perf::format_warnings(sc).find("relaxed_engine_only_warn") ==
                            std::string::npos) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        perf::emit(sc, perf::Summary{});
                    }
                    const std::string s = perf::format_summary(sc, perf::Summary{});
                    if (s.find("mega_graph=") == std::string::npos ||
                        s.find("l2_persist=") == std::string::npos) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) th.join();

    SEPPIA_TEST_EQ(failures.load(std::memory_order_relaxed), 0);
    SEPPIA_TEST_CHECK(ep_strict.mega_graph().replays.load(std::memory_order_relaxed) > 0);
    SEPPIA_TEST_CHECK(ep_relaxed.mega_graph().replays.load(std::memory_order_relaxed) > 0);
    SEPPIA_TEST_CHECK(ep_strict.l2_persist().seen.load(std::memory_order_relaxed));
    SEPPIA_TEST_EQ(ep_strict.engine_note_count("relaxed_engine_only_warn"), std::size_t{0});
    SEPPIA_TEST_EQ(ep_relaxed.engine_note_count("auto_embed_host"), std::size_t{0});
}

void test_loop_startup_exposes_moe_cache_stats_before_first_step() {
    class StartupMoeRuntime final : public seppia::test::ContractRuntime {
      public:
        explicit StartupMoeRuntime(const seppia::test::ContractConfig& config)
            : seppia::test::ContractRuntime(config) {
            moe_ = &moe_tier_;
        }

      private:
        models::MoeTier moe_tier_{};
    };

    class StartupFillDevice final : public engine::LoopDevice {
      public:
        explicit StartupFillDevice(StartupMoeRuntime& runtime) : runtime_(runtime) {}

        void on_worker(engine::WorkerRole role, engine::WorkerEvent event,
                       uint64_t /*tick_id*/) override {
            if (role != engine::WorkerRole::serving || event != engine::WorkerEvent::start) return;
            const moe::CacheSummary summary{
                .live_slots = 48,
                .max_slots = 64,
                .moe_vram_used_bytes = std::size_t{3} << 30,
                .spill_lent_bytes = std::size_t{256} << 20,
                .partial = true,
                .layer_residency = {LayerResidency{.layer_idx = 0, .gpu_slots = 48, .total_slots = 64}},
                .direct_experts = 16,
            };
            const SpillStats spill{
                .is_active = true,
                .mode = SpillMode::gpu,
                .off_gpu_expert_bytes = std::size_t{1} << 30,
                .elastic_layers = 1,
                .spilled_layers = 1,
                .min_layer_live_slots = 48,
                .max_layer_slots = 64,
                .direct_experts = 16,
            };
            runtime_.moe()->set_cached_stats(summary, spill);
        }

      private:
        StartupMoeRuntime& runtime_;
    };

    seppia::test::ContractConfig config{};
    config.max_ctx_tokens = 4096;
    config.max_batch_slots = 2;
    StartupMoeRuntime runtime(config);

    SEPPIA_TEST_EQ(runtime.cache_summary().live_slots, 0);
    SEPPIA_TEST_CHECK(!runtime.spill_stats().is_active);

    engine::LoopConfig loop_config{};
    loop_config.prefill_chunk_tokens = 512;
    loop_config.idle_vmm_reclaim_ms = 0;

    engine::Loop loop(runtime, nullptr, nullptr, loop_config,
                      std::make_unique<StartupFillDevice>(runtime));

    const engine::LoopStats startup_stats = loop.stats();
    SEPPIA_TEST_EQ(startup_stats.moe_cache_live_slots, 48);
    SEPPIA_TEST_EQ(startup_stats.moe_cache_max_slots, 64);
    SEPPIA_TEST_EQ(startup_stats.moe_cache_direct_experts, 16);
    SEPPIA_TEST_EQ(startup_stats.moe_vram_used_bytes, std::size_t{3} << 30);

    const auto residency = loop.layer_residency();
    SEPPIA_TEST_EQ(residency.size(), std::size_t{1});
    SEPPIA_TEST_EQ(residency[0].layer_idx, uint16_t{0});
    SEPPIA_TEST_EQ(residency[0].gpu_slots, uint16_t{48});
    SEPPIA_TEST_EQ(residency[0].total_slots, uint16_t{64});

    const SpillStats spill = runtime.spill_stats();
    SEPPIA_TEST_CHECK(spill.is_active);
    SEPPIA_TEST_EQ(spill.min_layer_live_slots, 48);
    SEPPIA_TEST_EQ(spill.max_layer_slots, 64);
    SEPPIA_TEST_EQ(spill.direct_experts, 16);
    SEPPIA_TEST_EQ(spill.off_gpu_expert_bytes, std::size_t{1} << 30);
}

void test_loop_solo_spec_blocked_when_verify_rows_below_two() {
    class DummyDrafter final : public spec::Drafter {
      public:
        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.fingerprint_hash = 1;
            c.max_tokens = 4;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream) override { return {}; }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                               const spec::DraftArgs&, Stream) override {
            return {};
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    };

    class SoloSpecProbeRuntime final : public seppia::test::ContractRuntime {
      public:
        SoloSpecProbeRuntime(const seppia::test::ContractConfig& config, int caps_verify_rows,
                             int batch_verify_rows)
            : seppia::test::ContractRuntime(config) {
            info_.caps.batch.max_spec_verify_rows = caps_verify_rows;
            info_.batch_spec.max_spec_verify_rows = batch_verify_rows;
            info_.supports_paged_solo_spec = true;
        }

        spec::Stats run_spec_decode(const models::SpecRequest& req,
                                    FunctionRef<bool(std::span<const int32_t>)> emit) override {
            solo_spec_calls_.fetch_add(1, std::memory_order_relaxed);
            spec::Stats st{};
            st.rounds = 1;
            const int n = std::max(0, req.max_new_tokens);
            for (int i = 0; i < n; ++i) {
                const int32_t tok = 7;
                if (emit && !emit(std::span<const int32_t>(&tok, 1))) break;
                ++st.generated_tokens;
            }
            return st;
        }

        int solo_spec_calls() const noexcept {
            return solo_spec_calls_.load(std::memory_order_relaxed);
        }

      private:
        std::atomic<int> solo_spec_calls_{0};
    };

    struct Case {
        int caps_verify_rows;
        int batch_verify_rows;
        bool cfg_allow_solo_spec;
        int expected_calls;
    };
    const std::array<Case, 6> cases = {{
        {128, 0, true, 0},
        {128, 1, true, 0},
        {0, 1, true, 0},
        {128, 16, false, 0},
        {128, 16, true, 1},
        {0, 0, true, 1},
    }};

    for (const Case& tc : cases) {
        seppia::test::ContractConfig config{};
        config.max_ctx_tokens = 256;
        config.max_batch_slots = 1;
        SoloSpecProbeRuntime runtime(config, tc.caps_verify_rows, tc.batch_verify_rows);
        DummyDrafter drafter;

        engine::LoopConfig loop_config{};
        loop_config.prefill_chunk_tokens = 64;
        loop_config.idle_vmm_reclaim_ms = 0;
        loop_config.allow_solo_spec = tc.cfg_allow_solo_spec;

        engine::Loop loop(runtime, &drafter, nullptr, loop_config);
        const std::array<int32_t, 4> prompt_ids{1, 2, 3, 4};
        Prompt prompt{};
        prompt.ids = prompt_ids;
        Sampling sampling{};
        sampling.temperature = 0.0f;
        NullTokenStream sink;
        const GenerateStats stats = loop.generate(prompt, 4, sampling, {}, sink);
        SEPPIA_TEST_EQ(stats.generated_tokens, 4);
        SEPPIA_TEST_EQ(runtime.solo_spec_calls(), tc.expected_calls);
    }
}

void test_loop_solo_non_tree_routes_to_batch_c1_and_before_round_yields_cleanly() {
    class TrackingDrafter final : public spec::Drafter, public spec::BatchDrafter {
      public:
        explicit TrackingDrafter(int suffix_slots = 4, int neural_slots = 4)
            : suffix_slots_(suffix_slots), neural_slots_(neural_slots) {}

        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.fingerprint_hash = 7;
            c.max_tokens = 4;
            c.supports_tree = true;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream) override { return {}; }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                               const spec::DraftArgs&, Stream) override {
            return {};
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
        spec::BatchDrafter* batch() noexcept override { return this; }

        spec::SlotCaps slot_caps() const noexcept override {
            return spec::SlotCaps{neural_slots_, suffix_slots_};
        }
        void init_slots(int, Stream) override {}
        void warm_slots(std::span<const int>, int, Stream, std::size_t) override {}
        void reset_slot(int32_t slot_id, Stream) override {
            std::lock_guard lk(mu_);
            reset_slots_.push_back(slot_id);
        }
        void retain_slot_prefix(int32_t, int, Stream) override {}
        void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                          const uint16_t*, Stream) override {
            std::lock_guard lk(mu_);
            observed_.push_back(ObservedCall{
                .slot_id = slot_id,
                .start_pos = start_pos,
                .tokens = std::vector<int32_t>(tokens.begin(), tokens.end()),
            });
        }
        void observe_slots(std::span<const spec::ObserveSlot>, std::span<const int32_t>,
                           const uint16_t*, int, Stream) override {}
        spec::BatchProposeHandle propose_slots_begin(std::span<const spec::ProposeSlot>, int,
                                                     Stream) override {
            return {};
        }
        void propose_slots_end(const spec::BatchProposeHandle&, std::span<int32_t>,
                               std::span<float>, std::span<int32_t>, int, Stream) override {}

        struct ObservedCall {
            int32_t slot_id = -1;
            int start_pos = 0;
            std::vector<int32_t> tokens;
        };

        std::vector<int32_t> reset_slots() const {
            std::lock_guard lk(mu_);
            return reset_slots_;
        }
        std::vector<ObservedCall> observed_calls() const {
            std::lock_guard lk(mu_);
            return observed_;
        }

      private:
        int suffix_slots_ = 4;
        int neural_slots_ = 4;
        mutable std::mutex mu_;
        std::vector<int32_t> reset_slots_;
        std::vector<ObservedCall> observed_;
    };

    class CollectStream final : public TokenStream {
      public:
        bool on_tokens(std::span<const int32_t> toks) override {
            std::lock_guard lk(mu_);
            tokens_.insert(tokens_.end(), toks.begin(), toks.end());
            return true;
        }
        std::vector<int32_t> tokens() const {
            std::lock_guard lk(mu_);
            return tokens_;
        }

      private:
        mutable std::mutex mu_;
        std::vector<int32_t> tokens_;
    };

    {
        class FastpathSeamRuntime final : public seppia::test::ContractRuntime {
          public:
            FastpathSeamRuntime(const seppia::test::ContractConfig& config, int caps_verify_rows,
                                int batch_verify_rows, bool allow_solo_fastpath)
                : seppia::test::ContractRuntime(config),
                  allow_solo_fastpath_(allow_solo_fastpath) {
                info_.caps.batch.max_spec_verify_rows = caps_verify_rows;
                info_.batch_spec.max_spec_verify_rows = batch_verify_rows;
                info_.supports_paged_solo_spec = true;
            }

            bool supports_solo_fastpath(const spec::Drafter*, const Sampling&) const noexcept override {
                return allow_solo_fastpath_;
            }

            nn::BatchOut step_batch(const nn::BatchRequest& req) override {
                batch_calls_.fetch_add(1, std::memory_order_relaxed);
                int cur = max_batch_seen_.load(std::memory_order_relaxed);
                while (req.active_slots > cur &&
                       !max_batch_seen_.compare_exchange_weak(cur, req.active_slots,
                                                              std::memory_order_relaxed)) {
                }
                return seppia::test::ContractRuntime::step_batch(req);
            }

            spec::Stats run_spec_decode(const models::SpecRequest& req,
                                        FunctionRef<bool(std::span<const int32_t>)> emit) override {
                solo_calls_.fetch_add(1, std::memory_order_relaxed);
                spec::Stats st{};
                st.rounds = 1;
                const int n = std::max(0, req.max_new_tokens);
                for (int i = 0; i < n; ++i) {
                    const int32_t tok = 19;
                    if (emit && !emit(std::span<const int32_t>(&tok, 1))) break;
                    ++st.generated_tokens;
                }
                return st;
            }

            int solo_calls() const noexcept { return solo_calls_.load(std::memory_order_relaxed); }
            int batch_calls() const noexcept { return batch_calls_.load(std::memory_order_relaxed); }

          private:
            bool allow_solo_fastpath_ = true;
            std::atomic<int> solo_calls_{0};
            std::atomic<int> batch_calls_{0};
            std::atomic<int> max_batch_seen_{0};
        };

        struct SeamCase {
            int caps_verify_rows;
            int batch_verify_rows;
            bool allow_fastpath;
            bool suffix_only;
            int expect_solo;
            bool expect_batch;
        };
        const std::array<SeamCase, 5> seam_cases = {{
            {128, 16, false, false, 0, true},
            {128, 16, true, false, 1, false},
            {0, 0, true, false, 1, false},
            {128, 16, false, true, 0, true},
            {128, 16, true, true, 1, false},
        }};
        for (const SeamCase& sc : seam_cases) {
            seppia::test::ContractConfig cfg{};
            cfg.max_ctx_tokens = 256;
            cfg.max_batch_slots = 2;
            cfg.max_batch = 2;
            FastpathSeamRuntime runtime(cfg, sc.caps_verify_rows, sc.batch_verify_rows,
                                        sc.allow_fastpath);
            TrackingDrafter drafter;
            spec::SuffixPool suffix_pool;
            if (sc.suffix_only) suffix_pool.init(2);
            engine::LoopConfig lcfg{};
            lcfg.prefill_chunk_tokens = 64;
            lcfg.idle_vmm_reclaim_ms = 0;
            lcfg.allow_solo_spec = true;
            engine::Loop loop(runtime, sc.suffix_only ? nullptr : &drafter, nullptr, lcfg, nullptr,
                              sc.suffix_only ? &suffix_pool : nullptr);
            const std::array<int32_t, 4> ids{1, 2, 3, 4};
            Prompt prompt{};
            prompt.ids = ids;
            Sampling sampling{};
            sampling.temperature = 0.0f;
            NullTokenStream sink;
            const GenerateStats gs = loop.generate(prompt, 4, sampling, {}, sink);
            SEPPIA_TEST_EQ(gs.generated_tokens, 4);
            SEPPIA_TEST_EQ(runtime.solo_calls(), sc.expect_solo);
            SEPPIA_TEST_EQ(runtime.batch_calls() > 0, sc.expect_batch);
            SEPPIA_TEST_EQ(loop.max_zero_progress_streak(), uint64_t{0});
        }
    }

    {
        class YieldProbeRuntime final : public seppia::test::ContractRuntime {
          public:
            YieldProbeRuntime(const seppia::test::ContractConfig& config,
                              std::promise<void>& entered_solo, bool stop_before_yield)
                : seppia::test::ContractRuntime(config),
                  entered_solo_(entered_solo),
                  stop_before_yield_(stop_before_yield) {
                info_.caps.batch.max_spec_verify_rows = 128;
                info_.batch_spec.max_spec_verify_rows = 16;
                info_.batch_spec.page_tokens = 16;
                info_.batch_spec.min_prefix_align_tokens = 16;
                info_.supports_paged_solo_spec = true;
            }

            void update_kv_pages(const models::KvPageOp& op) override {
                if (op.kind == models::KvPageOpKind::set_slot && op.slot_id == 0) {
                    slot0_page_count_.store(static_cast<int>(op.pages.size()),
                                            std::memory_order_release);
                    set_slot0_calls_.fetch_add(1, std::memory_order_relaxed);
                }
                seppia::test::ContractRuntime::update_kv_pages(op);
            }

            nn::BatchOut step_batch(const nn::BatchRequest& req) override {
                batch_calls_.fetch_add(1, std::memory_order_relaxed);
                int cur = max_observed_batch_.load(std::memory_order_relaxed);
                while (req.active_slots > cur &&
                       !max_observed_batch_.compare_exchange_weak(cur, req.active_slots,
                                                                  std::memory_order_relaxed)) {
                }
                return seppia::test::ContractRuntime::step_batch(req);
            }

            spec::Stats run_spec_decode(const models::SpecRequest& req,
                                        FunctionRef<bool(std::span<const int32_t>)> emit) override {
                const int call_idx = solo_calls_.fetch_add(1, std::memory_order_relaxed);
                spec::Stats st{};
                if (call_idx > 0) {
                    const int n = std::max(0, req.max_new_tokens);
                    for (int i = 0; i < n; ++i) {
                        const int32_t tok = 77;
                        if (emit && !emit(std::span<const int32_t>(&tok, 1))) break;
                        ++st.generated_tokens;
                    }
                    st.rounds = 1;
                    st.drafter_synced = true;
                    st.finish = FinishReason::length;
                    return st;
                }
                const int32_t anchor = 42;
                if (emit) (void)emit(std::span<const int32_t>(&anchor, 1));
                st.generated_tokens = 1;
                if (!signalled_.exchange(true, std::memory_order_acq_rel)) {
                    entered_solo_.set_value();
                }
                if (stop_before_yield_) {
                    while (!req.cancel.is_requested()) {
                        std::this_thread::yield();
                    }
                } else {
                    while (req.sink != nullptr && req.sink->before_round(0, 1)) {
                        std::this_thread::yield();
                    }
                }
                const int pages_before = slot0_page_count_.load(std::memory_order_acquire);
                const int sets_before = set_slot0_calls_.load(std::memory_order_acquire);
                const bool cont = req.sink != nullptr && req.sink->before_round(req.start_pos, 16);
                before_round_returned_false_.store(!cont, std::memory_order_release);
                const int pages_after = slot0_page_count_.load(std::memory_order_acquire);
                const int sets_after = set_slot0_calls_.load(std::memory_order_acquire);
                extra_pages_allocated_.store((pages_after - pages_before) + (sets_after - sets_before),
                                             std::memory_order_release);
                st.drafter_synced = false;
                st.finish = FinishReason::cancelled;
                return st;
            }

            int solo_calls() const noexcept { return solo_calls_.load(std::memory_order_acquire); }
            int batch_calls() const noexcept { return batch_calls_.load(std::memory_order_acquire); }
            int max_observed_batch() const noexcept {
                return max_observed_batch_.load(std::memory_order_acquire);
            }
            bool before_round_returned_false() const noexcept {
                return before_round_returned_false_.load(std::memory_order_acquire);
            }
            int extra_pages_allocated() const noexcept {
                return extra_pages_allocated_.load(std::memory_order_acquire);
            }

          private:
            std::promise<void>& entered_solo_;
            bool stop_before_yield_ = false;
            std::atomic<bool> signalled_{false};
            std::atomic<int> solo_calls_{0};
            std::atomic<int> batch_calls_{0};
            std::atomic<int> max_observed_batch_{0};
            std::atomic<int> slot0_page_count_{0};
            std::atomic<int> set_slot0_calls_{0};
            std::atomic<bool> before_round_returned_false_{false};
            std::atomic<int> extra_pages_allocated_{-1};
        };

        for (int max_slots : {2, 1}) {
            std::promise<void> entered_solo;
            std::future<void> entered_solo_fut = entered_solo.get_future();

            seppia::test::ContractConfig cfg{};
            cfg.max_ctx_tokens = 256;
            cfg.max_batch_slots = max_slots;
            cfg.max_batch = max_slots;
            cfg.default_tokens = {77};
            YieldProbeRuntime runtime(cfg, entered_solo, false);
            TrackingDrafter drafter;
            spec::SuffixPool suffix;
            suffix.init(4);

            engine::LoopConfig lcfg{};
            lcfg.prefill_chunk_tokens = 64;
            lcfg.idle_vmm_reclaim_ms = 0;
            lcfg.allow_solo_spec = true;
            engine::Loop loop(runtime, &drafter, nullptr, lcfg, {}, &suffix);

            std::vector<int32_t> prompt1(16);
            std::vector<int32_t> prompt2(16);
            for (int i = 0; i < 16; ++i) {
                prompt1[static_cast<std::size_t>(i)] = 10 + i;
                prompt2[static_cast<std::size_t>(i)] = 200 + i;
            }
            Sampling sampling{};
            sampling.temperature = 0.0f;

            CollectStream stream1;
            CollectStream stream2;
            GenerateStats stats1{};
            GenerateStats stats2{};

            std::thread t1([&] {
                Prompt p{};
                p.ids = prompt1;
                stats1 = loop.generate(p, 6, sampling, {}, stream1);
            });
            entered_solo_fut.wait();
            std::thread t2([&] {
                Prompt p{};
                p.ids = prompt2;
                stats2 = loop.generate(p, 6, sampling, {}, stream2);
            });

            t1.join();
            t2.join();

            SEPPIA_TEST_CHECK(runtime.before_round_returned_false());
            SEPPIA_TEST_EQ(runtime.extra_pages_allocated(), 0);
            SEPPIA_TEST_EQ(stats1.generated_tokens, 6);
            SEPPIA_TEST_EQ(stats2.generated_tokens, 6);
            const std::vector<int32_t> toks1 = stream1.tokens();
            SEPPIA_TEST_EQ(toks1.size(), std::size_t{6});
            SEPPIA_TEST_EQ(toks1[0], 42);
            for (std::size_t i = 1; i < toks1.size(); ++i) SEPPIA_TEST_EQ(toks1[i], 77);
            SEPPIA_TEST_EQ(loop.max_zero_progress_streak(), uint64_t{0});

            if (max_slots == 2) {
                SEPPIA_TEST_EQ(runtime.max_observed_batch(), 2);
                const std::vector<int32_t> resets = drafter.reset_slots();
                SEPPIA_TEST_CHECK(std::ranges::count(resets, int32_t{0}) >= 2);
                const std::span<const int32_t> slot0_toks = suffix.slot(0).tokens();
                SEPPIA_TEST_CHECK(slot0_toks.size() >= std::size_t{17} && slot0_toks[16] == 42);
            } else {
                SEPPIA_TEST_EQ(runtime.max_observed_batch(), 1);
            }
        }

        {
            std::promise<void> entered_solo;
            std::future<void> entered_solo_fut = entered_solo.get_future();

            seppia::test::ContractConfig cfg{};
            cfg.max_ctx_tokens = 256;
            cfg.max_batch_slots = 2;
            cfg.max_batch = 2;
            YieldProbeRuntime runtime(cfg, entered_solo, true);
            TrackingDrafter drafter;

            engine::LoopConfig lcfg{};
            lcfg.prefill_chunk_tokens = 64;
            lcfg.idle_vmm_reclaim_ms = 0;
            lcfg.allow_solo_spec = true;
            engine::Loop loop(runtime, &drafter, nullptr, lcfg);

            std::vector<int32_t> prompt1(16, 11);
            Sampling sampling{};
            sampling.temperature = 0.0f;
            CollectStream stream1;
            GenerateStats stats1{};

            std::thread t1([&] {
                Prompt p{};
                p.ids = prompt1;
                stats1 = loop.generate(p, 8, sampling, {}, stream1);
            });
            entered_solo_fut.wait();
            loop.stop();
            t1.join();

            SEPPIA_TEST_CHECK(runtime.before_round_returned_false());
            SEPPIA_TEST_EQ(runtime.extra_pages_allocated(), 0);
            SEPPIA_TEST_EQ(runtime.batch_calls(), 0);
            SEPPIA_TEST_EQ(stats1.finish, FinishReason::cancelled);
        }
    }
}

void test_loop_live_spec_draft_k_and_idle_clear() {
    class MinimalDrafter final : public spec::Drafter {
      public:
        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.fingerprint_hash = 7;
            c.max_tokens = 7;
            c.has_taps = false;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream) override { return {}; }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                               const spec::DraftArgs&, Stream) override {
            return {};
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    };

    class LiveDraftProbeRuntime final : public seppia::test::ContractRuntime {
      public:
        explicit LiveDraftProbeRuntime(const seppia::test::ContractConfig& config)
            : seppia::test::ContractRuntime(config) {
            info_.caps.batch.max_spec_verify_rows = 16;
            info_.batch_spec.max_spec_verify_rows = 16;
            info_.supports_paged_solo_spec = true;
        }

        void set_loop(engine::Loop* loop) noexcept { loop_ = loop; }

        spec::Stats run_spec_decode(const models::SpecRequest& req,
                                    FunctionRef<bool(std::span<const int32_t>)> emit) override {
            spec::Stats st{};
            int pos = req.start_pos;

            const std::array<int32_t, 4> spec_chunk{7, 8, 9, 10};
            if (emit) (void)emit(spec_chunk);
            pos += 4;
            if (req.sink != nullptr) (void)req.sink->after_round(pos, spec_chunk, 7);
            if (loop_ != nullptr) snap_spec_ = loop_->stats();

            const std::array<int32_t, 1> plain_tok{11};
            if (emit) (void)emit(plain_tok);
            pos += 1;
            if (req.sink != nullptr) (void)req.sink->after_round(pos, plain_tok, 0);
            if (loop_ != nullptr) snap_plain_ = loop_->stats();

            st.rounds = 1;
            st.plain_rounds = 1;
            st.draft_tokens = 7;
            st.accepted_tokens = 3;
            st.generated_tokens = 5;
            st.finish = FinishReason::length;
            return st;
        }

        const engine::LoopStats& snap_spec() const noexcept { return snap_spec_; }
        const engine::LoopStats& snap_plain() const noexcept { return snap_plain_; }

      private:
        engine::Loop* loop_ = nullptr;
        engine::LoopStats snap_spec_{};
        engine::LoopStats snap_plain_{};
    };

    seppia::test::ContractConfig cfg{};
    cfg.max_ctx_tokens = 256;
    cfg.max_batch_slots = 1;
    LiveDraftProbeRuntime runtime(cfg);
    MinimalDrafter drafter;

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 64;
    lcfg.idle_vmm_reclaim_ms = 0;
    lcfg.allow_solo_spec = true;
    engine::Loop loop(runtime, &drafter, nullptr, lcfg);
    runtime.set_loop(&loop);

    const std::array<int32_t, 4> prompt_ids{1, 2, 3, 4};
    Prompt prompt{};
    prompt.ids = prompt_ids;
    Sampling sampling{};
    sampling.temperature = 0.0f;
    NullTokenStream sink;
    const GenerateStats gs = loop.generate(prompt, 5, sampling, {}, sink);
    SEPPIA_TEST_EQ(gs.generated_tokens, 5);
    SEPPIA_TEST_EQ(gs.spec_draft_tokens, 7);
    SEPPIA_TEST_EQ(runtime.snap_spec().live_spec_draft_k, 7);
    SEPPIA_TEST_CHECK(std::abs(runtime.snap_spec().live_spec_tokens_per_round - 4.0) < 1e-9);
    SEPPIA_TEST_EQ(runtime.snap_plain().live_spec_draft_k, 0);
    SEPPIA_TEST_CHECK(std::abs(runtime.snap_plain().live_spec_tokens_per_round - 4.0) < 1e-9);

    const engine::LoopStats idle = loop.stats();
    SEPPIA_TEST_EQ(idle.live_spec_draft_k, 0);
    SEPPIA_TEST_EQ(idle.live_spec_tokens_per_round, 0.0);
}

void test_loop_batch_c1_plain_timing_not_poisoned_by_drafter_work() {
    class ClockDevice final : public engine::LoopDevice {
      public:
        ClockDevice(std::chrono::steady_clock::time_point epoch, std::atomic<int64_t>* clock_us,
                    std::atomic<std::thread::id>* watch_tid = nullptr,
                    std::atomic<bool>* watch_seen = nullptr)
            : epoch_(epoch),
              clock_us_(clock_us),
              watch_tid_(watch_tid),
              watch_seen_(watch_seen) {}
        std::chrono::steady_clock::time_point now() const override {
            if (watch_tid_ != nullptr && watch_seen_ != nullptr &&
                std::this_thread::get_id() == watch_tid_->load(std::memory_order_acquire)) {
                watch_seen_->store(true, std::memory_order_release);
            }
            return epoch_ + std::chrono::microseconds(clock_us_->load(std::memory_order_acquire));
        }

      private:
        std::chrono::steady_clock::time_point epoch_{};
        std::atomic<int64_t>* clock_us_ = nullptr;
        std::atomic<std::thread::id>* watch_tid_ = nullptr;
        std::atomic<bool>* watch_seen_ = nullptr;
    };

    class SlowDrafter final : public spec::Drafter, public spec::BatchDrafter {
      public:
        explicit SlowDrafter(std::atomic<int64_t>* clock_us) : clock_us_(clock_us) {}

        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.fingerprint_hash = 17;
            c.max_tokens = 3;
            c.has_taps = true;
            c.supports_tree = false;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream) override { return {}; }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                               const spec::DraftArgs&, Stream) override {
            return {};
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
        spec::BatchDrafter* batch() noexcept override { return this; }

        spec::SlotCaps slot_caps() const noexcept override { return spec::SlotCaps{2, 2}; }
        void init_slots(int, Stream) override {}
        void warm_slots(std::span<const int>, int, Stream, std::size_t) override {}
        void reset_slot(int32_t, Stream) override {}
        void retain_slot_prefix(int32_t, int, Stream) override {}
        void observe_slot(int32_t, int, std::span<const int32_t>, const uint16_t*,
                          Stream) override {}
        void observe_slots(std::span<const spec::ObserveSlot>, std::span<const int32_t>,
                           const uint16_t* taps_bf16_dev, int, Stream) override {
            if (taps_bf16_dev != nullptr) {
                observe_taps_calls_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        spec::BatchProposeHandle propose_slots_begin(std::span<const spec::ProposeSlot> slots, int,
                                                     Stream) override {
            propose_calls_.fetch_add(1, std::memory_order_relaxed);
            clock_us_->fetch_add(5000, std::memory_order_acq_rel);
            spec::BatchProposeHandle h{};
            h.pending = !slots.empty();
            return h;
        }
        void propose_slots_end(const spec::BatchProposeHandle&, std::span<int32_t> tokens_out,
                               std::span<float> confs_out, std::span<int32_t> counts_out,
                               int stride_tokens, Stream) override {
            for (std::size_t i = 0; i < counts_out.size(); ++i) {
                const int k = std::min(3, stride_tokens);
                counts_out[i] = k;
                for (int j = 0; j < k; ++j) {
                    tokens_out[i * static_cast<std::size_t>(stride_tokens) +
                               static_cast<std::size_t>(j)] = 99 + j;
                    confs_out[i * static_cast<std::size_t>(stride_tokens) +
                              static_cast<std::size_t>(j)] = 0.99f;
                }
            }
        }

        int propose_calls() const noexcept {
            return propose_calls_.load(std::memory_order_relaxed);
        }
        int observe_taps_calls() const noexcept {
            return observe_taps_calls_.load(std::memory_order_relaxed);
        }

      private:
        std::atomic<int64_t>* clock_us_ = nullptr;
        std::atomic<int> propose_calls_{0};
        std::atomic<int> observe_taps_calls_{0};
    };

    class TimedRejectRuntime final : public seppia::test::ContractRuntime {
      public:
        TimedRejectRuntime(const seppia::test::ContractConfig& config,
                           std::atomic<int64_t>* clock_us)
            : seppia::test::ContractRuntime(config), clock_us_(clock_us) {
            info_.caps.batch.max_spec_verify_rows = 16;
            info_.caps.batch.max_neural_spec_slots = 2;
            info_.batch_spec.max_spec_verify_rows = 16;
            info_.batch_spec.max_neural_spec_slots = 2;
            info_.supports_paged_solo_spec = false;
        }

        void set_first_prefill_hook(std::function<void()> hook) {
            first_prefill_hook_ = std::move(hook);
        }

        void prefill(std::span<const models::PrefillRequest> reqs,
                     std::span<models::PrefillOut> out, spec::Drafter* drafter) override {
            if (first_prefill_hook_ && !first_prefill_fired_.exchange(true)) {
                first_prefill_hook_();
            }
            clock_us_->fetch_add(1000, std::memory_order_acq_rel);
            seppia::test::ContractRuntime::prefill(reqs, out, drafter);
        }

        nn::BatchOut step_batch(const nn::BatchRequest& req) override {
            const bool is_spec = req.verify_bucket_rows > 0;
            clock_us_->fetch_add(2000, std::memory_order_acq_rel);
            int cur_max = max_active_slots_.load(std::memory_order_relaxed);
            while (req.active_slots > cur_max &&
                   !max_active_slots_.compare_exchange_weak(cur_max, req.active_slots,
                                                            std::memory_order_relaxed)) {
            }
            nn::BatchOut out = seppia::test::ContractRuntime::step_batch(req);
            if (is_spec) {
                one_tok_.assign(static_cast<std::size_t>(req.total_rows), 7);
                one_acc_.assign(static_cast<std::size_t>(req.active_slots), 1);
                out.sampled_tokens = one_tok_;
                out.slot_accepted_tokens = one_acc_;
            }
            if (req.record_taps) {
                out.verified_taps_bf16_dev = dummy_taps_.data();
                out.tap_row_stride_elems = 1;
            }
            return out;
        }

        int max_active_slots() const noexcept {
            return max_active_slots_.load(std::memory_order_relaxed);
        }

      private:
        std::atomic<int64_t>* clock_us_ = nullptr;
        std::function<void()> first_prefill_hook_;
        std::atomic<bool> first_prefill_fired_{false};
        std::atomic<int> max_active_slots_{0};
        std::vector<int32_t> one_tok_;
        std::vector<int32_t> one_acc_;
        std::array<uint16_t, 16> dummy_taps_{};
    };

    const auto epoch = std::chrono::steady_clock::now();

    {
        std::atomic<int64_t> clock_us{0};
        seppia::test::ContractConfig config{};
        config.max_ctx_tokens = 256;
        config.max_batch_slots = 2;
        config.max_batch = 2;
        TimedRejectRuntime runtime(config, &clock_us);
        SlowDrafter drafter(&clock_us);

        engine::LoopConfig loop_config{};
        loop_config.prefill_chunk_tokens = 64;
        loop_config.idle_vmm_reclaim_ms = 0;
        loop_config.allow_solo_spec = false;
        loop_config.use_multi_slot_spec = true;
        engine::Loop loop(runtime, &drafter, nullptr, loop_config,
                          std::make_unique<ClockDevice>(epoch, &clock_us));

        const std::array<int32_t, 4> ids{1, 2, 3, 4};
        Prompt prompt{};
        prompt.ids = ids;
        Sampling sampling{};
        sampling.temperature = 0.0f;
        NullTokenStream sink;
        const GenerateStats stats = loop.generate(prompt, 32, sampling, {}, sink);

        SEPPIA_TEST_EQ(stats.generated_tokens, 32);
        SEPPIA_TEST_CHECK(stats.spec_rounds >= 4 && stats.spec_rounds <= 10);
        SEPPIA_TEST_CHECK(stats.spec_plain_rounds >= 20);
        SEPPIA_TEST_CHECK(drafter.propose_calls() <= stats.spec_rounds + 3);
        SEPPIA_TEST_CHECK(drafter.observe_taps_calls() > 0);
        SEPPIA_TEST_CHECK(drafter.observe_taps_calls() <= stats.spec_rounds + 3);
    }

    {
        std::atomic<int64_t> clock_us{0};
        seppia::test::ContractConfig config{};
        config.max_ctx_tokens = 256;
        config.max_batch_slots = 2;
        config.max_batch = 2;
        TimedRejectRuntime runtime(config, &clock_us);
        SlowDrafter drafter(&clock_us);

        engine::LoopConfig loop_config{};
        loop_config.prefill_chunk_tokens = 32;
        loop_config.idle_vmm_reclaim_ms = 0;
        loop_config.allow_solo_spec = false;
        loop_config.use_multi_slot_spec = true;
        std::atomic<std::thread::id> t2_tid{};
        std::atomic<bool> t2_in_generate{false};
        engine::Loop loop(runtime, &drafter, nullptr, loop_config,
                          std::make_unique<ClockDevice>(epoch, &clock_us, &t2_tid,
                                                        &t2_in_generate));

        std::promise<void> req1_prefilling;
        std::future<void> req1_prefilling_fut = req1_prefilling.get_future();
        runtime.set_first_prefill_hook([&] {
            req1_prefilling.set_value();
            while (!t2_in_generate.load(std::memory_order_acquire)) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        });

        const std::vector<int32_t> ids1(64, 11);
        const std::vector<int32_t> ids2(32, 22);
        Sampling sampling{};
        sampling.temperature = 0.0f;
        GenerateStats stats1{};
        GenerateStats stats2{};

        std::thread t1([&] {
            Prompt prompt{};
            prompt.ids = ids1;
            NullTokenStream sink;
            stats1 = loop.generate(prompt, 32, sampling, {}, sink);
        });
        req1_prefilling_fut.wait();
        std::thread t2([&] {
            t2_tid.store(std::this_thread::get_id(), std::memory_order_release);
            Prompt prompt{};
            prompt.ids = ids2;
            NullTokenStream sink;
            stats2 = loop.generate(prompt, 32, sampling, {}, sink);
        });
        t1.join();
        t2.join();

        SEPPIA_TEST_EQ(runtime.max_active_slots(), 2);
        SEPPIA_TEST_EQ(stats1.generated_tokens, 32);
        SEPPIA_TEST_EQ(stats2.generated_tokens, 32);
        SEPPIA_TEST_CHECK(stats1.spec_rounds >= 3 && stats1.spec_rounds <= 12);
        SEPPIA_TEST_CHECK(stats2.spec_rounds >= 3 && stats2.spec_rounds <= 12);
        SEPPIA_TEST_CHECK(stats1.spec_plain_rounds >= 16);
        SEPPIA_TEST_CHECK(stats2.spec_plain_rounds >= 16);
        const int combined_spec_rounds = stats1.spec_rounds + stats2.spec_rounds;
        SEPPIA_TEST_CHECK(drafter.propose_calls() <= combined_spec_rounds + 4);
        SEPPIA_TEST_CHECK(drafter.observe_taps_calls() > 0);
        SEPPIA_TEST_CHECK(drafter.observe_taps_calls() <= combined_spec_rounds + 4);
    }
}

}  // namespace

int main() {
    test_registered_model_family_contracts();
    test_mega_graph_head_policy_and_strict_fastpath();
    test_l2_persist_telemetry_strict_flag_and_http_exposure();
    test_batch_spec_contract_invariants();
    test_perf_gates_multithreaded_tsan();
    test_loop_startup_exposes_moe_cache_stats_before_first_step();
    test_loop_solo_spec_blocked_when_verify_rows_below_two();
    test_loop_solo_non_tree_routes_to_batch_c1_and_before_round_yields_cleanly();
    test_loop_live_spec_draft_k_and_idle_clear();
    test_loop_batch_c1_plain_timing_not_poisoned_by_drafter_work();
    return 0;
}
