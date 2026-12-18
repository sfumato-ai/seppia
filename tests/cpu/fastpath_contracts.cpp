#include "cli/args.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/fake.h"
#include "engine/options.h"
#include "inkling2_chat_fixture.h"
#include "models/common/batch.h"
#include "models/common/head_policy.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/common/spec_helpers.h"
#include "serve/http.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

struct ScopedStrictFastpathReset {
    bool prev = perf::strict_fastpath();
    bool prev_echo = true;
    explicit ScopedStrictFastpathReset(bool strict_val) noexcept {
        perf::set_console_echo(false);
        perf::set_strict_fastpath(strict_val);
    }
    ~ScopedStrictFastpathReset() noexcept {
        perf::set_strict_fastpath(prev);
        perf::set_console_echo(prev_echo);
        perf::state().reset();
    }
};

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
            ++checked_default_cfgs;
        }
    }
    SEPPIA_TEST_CHECK(checked_default_cfgs >= 3);
}

void test_mega_graph_gating_matrix_and_perf_reasons() {
    ScopedStrictFastpathReset guard(false);

    {
        perf::state().reset();
        const models::MegaGraphQuery base{};
        const models::MegaGraphDecision d = models::eval_mega_graph_gate(base);
        SEPPIA_TEST_CHECK(d.allow_mega);
        SEPPIA_TEST_CHECK(!d.is_warn);
        SEPPIA_TEST_EQ(std::string_view(d.reason), std::string_view(""));

        perf::EnginePerf ep{};
        perf::RequestScope sc(&ep);
        models::record_mega_graph_decision(d);
        const std::string line = perf::format_summary(sc, perf::Summary{});
        SEPPIA_TEST_CHECK(line.find("mega_graph=ON(replays=1)") != std::string::npos);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).empty());
    }

    struct DisableCase {
        const char* label;
        models::MegaGraphQuery query;
        const char* expected_reason;
        bool expected_warn;
    };

    const auto make_case = [](const char* label, auto mutate, const char* expected_reason,
                              bool expected_warn) {
        models::MegaGraphQuery q{};
        mutate(q);
        return DisableCase{label, q, expected_reason, expected_warn};
    };

    const std::array<DisableCase, 12> cases = {{
        make_case("embed_on_host", [](auto& q) { q.embed_on_host = true; }, "embed_on_host", true),
        make_case("ple_without_uva", [](auto& q) { q.ple_without_uva = true; }, "ple_without_uva",
                  true),
        make_case("non_mega_head", [](auto& q) { q.can_mega_head = false; }, "non_mega_head", true),
        make_case("softcap", [](auto& q) { q.has_softcap = true; }, "softcap", false),
        make_case("seal_kv", [](auto& q) { q.is_sealed_kv = true; }, "seal_kv", false),
        make_case("logit_modifiers", [](auto& q) { q.has_logit_modifiers = true; },
                  "logit_modifiers", false),
        make_case("top_k_zero_sampled",
                  [](auto& q) {
                      q.temperature = 0.8f;
                      q.top_k = 0;
                  },
                  "top_k_out_of_range", false),
        make_case("top_k_too_large",
                  [](auto& q) {
                      q.temperature = 0.8f;
                      q.top_k = 128;
                  },
                  "top_k_out_of_range", false),
        make_case("width_gt_8", [](auto& q) { q.verify_width = 16; }, "width_exceeds_mega", false),
        make_case("slot_id_gt_0", [](auto& q) { q.slot_id = 1; }, "multislot", false),
        make_case("constraint", [](auto& q) { q.constraint_blocks_mega = true; }, "constraint",
                  false),
        make_case("drafter_no_tree", [](auto& q) { q.drafter_supports_tree = false; },
                  "drafter_no_tree", false),
    }};

    for (const DisableCase& tc : cases) {
        perf::state().reset();
        const models::MegaGraphDecision d = models::eval_mega_graph_gate(tc.query);
        SEPPIA_TEST_CHECK(!d.allow_mega);
        SEPPIA_TEST_CHECK(d.reason != nullptr && std::string_view(d.reason).size() > 0);
        SEPPIA_TEST_EQ(std::string_view(d.reason), std::string_view(tc.expected_reason));
        SEPPIA_TEST_EQ(d.is_warn, tc.expected_warn);

        perf::EnginePerf ep{};
        perf::RequestScope sc(&ep);
        models::record_mega_graph_decision(d);
        const std::string expected_token = std::string("mega_graph=OFF(") + tc.expected_reason + ")";
        const std::string summary = perf::format_summary(sc, perf::Summary{});
        const std::string warns = perf::format_warnings(sc);
        SEPPIA_TEST_CHECK(summary.find(expected_token) != std::string::npos);
        if (tc.expected_warn) {
            SEPPIA_TEST_CHECK(warns.find(expected_token) != std::string::npos);
        } else {
            SEPPIA_TEST_CHECK(warns.empty());
        }

        perf::set_strict_fastpath(true);
        bool threw = false;
        try {
            perf::emit(sc, perf::Summary{});
        } catch (const std::runtime_error& e) {
            threw = std::string_view(e.what()).find("strict_fastpath") != std::string_view::npos;
        }
        perf::set_strict_fastpath(false);
        SEPPIA_TEST_EQ(threw, tc.expected_warn);
    }

    models::MegaGraphQuery sampled_ok{};
    sampled_ok.temperature = 0.7f;
    sampled_ok.top_k = 32;
    SEPPIA_TEST_CHECK(models::eval_mega_graph_gate(sampled_ok).allow_mega);

    models::HeadQuery hq{};
    hq.m = 8;
    hq.top_k = 1;
    hq.has_pruned = true;
    SEPPIA_TEST_EQ(models::select_head_path(hq), models::HeadPath::pruned_argmax);
    hq.m = 16;
    hq.has_s8tc_q6k = false;
    SEPPIA_TEST_EQ(models::select_head_path(hq), models::HeadPath::dense_logits);
    hq.has_s8tc_q6k = true;
    SEPPIA_TEST_EQ(models::select_head_path(hq), models::HeadPath::s8tc_q6k_topk);
}

void test_l2_persist_telemetry_strict_flag_and_http_exposure() {
    ScopedStrictFastpathReset guard(false);

    {
        perf::state().reset();
        perf::EnginePerf ep{};
        perf::RequestScope sc(&ep);
        perf::state().l2_persist.hit(true);
        const std::string line = perf::format_summary(sc, perf::Summary{});
        SEPPIA_TEST_CHECK(line.find("l2_persist=ON") != std::string::npos);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).empty());

        perf::state().l2_persist.hit(false, "apply_failed", true);
        const std::string line_off = perf::format_summary(sc, perf::Summary{});
        const std::string warns = perf::format_warnings(sc);
        SEPPIA_TEST_CHECK(line_off.find("l2_persist=OFF(apply_failed)") != std::string::npos);
        SEPPIA_TEST_CHECK(warns.find("l2_persist=OFF(apply_failed)") != std::string::npos);

        perf::set_strict_fastpath(true);
        bool threw = false;
        try {
            perf::emit(sc, perf::Summary{});
        } catch (const std::runtime_error& e) {
            threw = std::string_view(e.what()).find("l2_persist=OFF(apply_failed)") !=
                    std::string_view::npos;
        }
        perf::set_strict_fastpath(false);
        SEPPIA_TEST_CHECK(threw);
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
        FakeConfig cfg = test::make_reply_cfg("contract-test", fmt, "ok", 4096);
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
        SEPPIA_TEST_CHECK(mres.body.find("seppia_perf_gate_active{model=\"contract-test\",gate=\"mega_graph\"} 1") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(mres.body.find("seppia_perf_gate_active{model=\"contract-test\",gate=\"l2_persist\"} 1") !=
                          std::string::npos);
    }
}

void test_batch_spec_contract_invariants() {
    models::BatchSpec ok{};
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
    SEPPIA_TEST_CHECK(models::validate_batch_spec(ok) == nullptr);
    SEPPIA_TEST_CHECK(ok.supports_batching());

    {
        models::BatchSpec bad = ok;
        bad.supports_device_drafts = false;
        bad.supports_batch_trees = true;
        SEPPIA_TEST_CHECK(models::validate_batch_spec(bad) != nullptr);
    }
    {
        models::BatchSpec bad = ok;
        bad.recommended_max_slots = 64;
        SEPPIA_TEST_CHECK(models::validate_batch_spec(bad) != nullptr);
    }
    {
        models::BatchSpec bad = ok;
        bad.mapped_kv_pages = 2048;
        SEPPIA_TEST_CHECK(models::validate_batch_spec(bad) != nullptr);
    }
    {
        models::BatchSpec bad = ok;
        bad.kv_page_bytes = 0;
        SEPPIA_TEST_CHECK(models::validate_batch_spec(bad) != nullptr);
    }
    {
        models::BatchSpec bad = ok;
        bad.page_tokens = 12;
        SEPPIA_TEST_CHECK(models::validate_batch_spec(bad) != nullptr);
    }
    {
        models::BatchSpec serial{};
        serial.max_slots = 1;
        serial.recommended_max_slots = 1;
        SEPPIA_TEST_CHECK(models::validate_batch_spec(serial) == nullptr);
        SEPPIA_TEST_CHECK(!serial.supports_batching());
    }
}

void test_perf_gates_multithreaded_tsan() {
    ScopedStrictFastpathReset guard(false);
    perf::EnginePerf ep{};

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
                for (int i = 0; i < k_iters; ++i) {
                    perf::RequestScope sc(&ep);
                    models::MegaGraphQuery q{};
                    if ((t + i) % 3 == 0) q.has_softcap = true;
                    const models::MegaGraphDecision d = models::eval_mega_graph_gate(q);
                    models::record_mega_graph_decision(d);
                    perf::state().l2_persist.hit((t & 1) == 0, "disabled by profile", false);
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
    SEPPIA_TEST_CHECK(ep.mega_graph.replays.load(std::memory_order_relaxed) > 0);
    SEPPIA_TEST_CHECK(ep.l2_persist.seen.load(std::memory_order_relaxed));
}

}  // namespace

int main() {
    test_registered_model_family_contracts();
    test_mega_graph_gating_matrix_and_perf_reasons();
    test_l2_persist_telemetry_strict_flag_and_http_exposure();
    test_batch_spec_contract_invariants();
    test_perf_gates_multithreaded_tsan();
    return 0;
}
