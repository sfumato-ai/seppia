#include "core/perf.h"
#include "contract_runtime.h"
#include "qwen4_chat_fixture.h"
#include "serve/auth.h"
#include "serve/http.h"
#include "serve/metrics.h"
#include "serve/router.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void validate_prometheus_004(const std::string& body) {
    SEPPIA_TEST_CHECK(!body.empty());
    std::istringstream iss(body);
    std::string line;
    int metric_lines = 0;
    std::unordered_set<std::string> closed_families;
    std::string active_family;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '#') {
            SEPPIA_TEST_CHECK(line.starts_with("# HELP ") || line.starts_with("# TYPE "));
            const std::size_t name_start = 7;
            const std::size_t name_end = line.find(' ', name_start);
            SEPPIA_TEST_CHECK(name_end != std::string::npos);
            const std::string family = line.substr(name_start, name_end - name_start);
            SEPPIA_TEST_CHECK(!closed_families.contains(family));
            if (!active_family.empty() && active_family != family) {
                closed_families.insert(active_family);
            }
            active_family = family;
            continue;
        }
        const std::size_t sp = line.rfind(' ');
        SEPPIA_TEST_CHECK(sp != std::string::npos);
        const std::string_view name_and_labels(line.data(), sp);
        const std::string_view val_sv(line.data() + sp + 1, line.size() - sp - 1);
        SEPPIA_TEST_CHECK(!name_and_labels.empty());
        SEPPIA_TEST_CHECK(std::isalpha(static_cast<unsigned char>(name_and_labels[0])) ||
                          name_and_labels[0] == '_');
        SEPPIA_TEST_CHECK(!val_sv.empty());
        SEPPIA_TEST_CHECK(val_sv.find("nan") == std::string_view::npos);
        SEPPIA_TEST_CHECK(val_sv.find("NaN") == std::string_view::npos);
        const std::size_t brace = name_and_labels.find('{');
        const std::string_view sample_name =
            brace == std::string_view::npos ? name_and_labels : name_and_labels.substr(0, brace);
        if (!active_family.empty()) {
            const bool matches_family =
                sample_name == active_family ||
                sample_name == active_family + "_bucket" ||
                sample_name == active_family + "_sum" ||
                sample_name == active_family + "_count";
            SEPPIA_TEST_CHECK(matches_family);
        }
        ++metric_lines;
    }
    SEPPIA_TEST_CHECK(metric_lines > 10);
}

void test_metrics_unit_and_cardinality_bound() {
    serve::Metrics m;
    m.register_model("m1");
    m.observe_ttft(0.05);
    m.observe_ttft(-1.0);
    m.observe_ttft(std::numeric_limits<double>::quiet_NaN());
    m.observe_ttft(std::numeric_limits<double>::infinity());
    m.observe_itl(0.012);
    m.observe_queue_wait(0.002);
    m.record_tokens("m1", 100, 40, 20);
    for (int i = 0; i < 500; ++i) {
        m.record_rejection(serve::RejectReason::unknown_model);
    }

    const std::string text = m.format_prometheus(nullptr, {});
    validate_prometheus_004(text);
    SEPPIA_TEST_CHECK(text.find("seppia_ttft_seconds_count 1") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("seppia_requests_rejected_total") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("500") != std::string::npos);

    constexpr int k_threads = 16;
    std::barrier gate(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 50; ++i) {
                m.observe_ttft(0.01 * static_cast<double>((t + i) % 10));
                m.observe_itl(0.005);
                m.record_tokens("m1", 10, 2, 1);
                if (i % 10 == 0) (void)m.format_prometheus(nullptr, {});
            }
        });
    }
    for (auto& th : workers) th.join();
    validate_prometheus_004(m.format_prometheus(nullptr, {}));
}

void test_probes_auth_admin_split_and_drain() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool hold_next = false;
    bool entered_hold = false;
    bool release_hold = false;

    test::ContractConfig cfg;
    cfg.model_id = "metrics-model";
    cfg.max_ctx_tokens = 8192;
    cfg.supports_ram_park = true;
    cfg.responder = [&](const Prompt&) {
        std::unique_lock lk(gate_mu);
        if (hold_next) {
            hold_next = false;
            entered_hold = true;
            gate_cv.notify_all();
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_hold; });
        }
        return fmt.tokenizer().encode("</think>secret-prompt-free<|im_end|>", true);
    };

    serve::ServerOptions opts;
    opts.model_id = "metrics-model";
    opts.api_key = "top-secret-key";
    opts.admin_api_key = "admin-secret-key";
    opts.initially_ready = false;
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;

    test::ContractEngine eng(std::move(cfg));
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    SEPPIA_TEST_CHECK(server.admin_port() > 0);
    SEPPIA_TEST_CHECK(server.admin_port() != server.port());

    httplib::Client pub("127.0.0.1", server.port());
    httplib::Client adm("127.0.0.1", server.admin_port());
    pub.set_keep_alive(true);
    pub.set_read_timeout(5, 0);
    adm.set_read_timeout(5, 0);
    const httplib::Headers auth_bearer{{"Authorization", "Bearer top-secret-key"}};
    const httplib::Headers auth_xkey{{"x-api-key", "top-secret-key"}};
    const httplib::Headers admin_auth{{"X-Admin-Key", "admin-secret-key"}};

    {
        const auto live = test::get_json(pub, "/livez", 200);
        SEPPIA_TEST_EQ(live.at("status").get<std::string>(), "ok");

        const auto r_ready = test::get_raw(pub, "/ready", 503);
        SEPPIA_TEST_EQ(r_ready.get_header_value("Retry-After"), "2");
        const auto j_ready = Json::parse(r_ready.body);
        SEPPIA_TEST_EQ(j_ready.at("status").get<std::string>(), "loading");
        SEPPIA_TEST_CHECK(!j_ready.at("ready").get<bool>());

        const auto r_readyz = test::get_raw(pub, "/readyz", 503);
        SEPPIA_TEST_EQ(Json::parse(r_readyz.body).at("status").get<std::string>(), "loading");
    }

    server.set_ready(true);
    {
        const auto j_ready = test::get_json(pub, "/ready", 200);
        SEPPIA_TEST_EQ(j_ready.at("status").get<std::string>(), "ok");
        SEPPIA_TEST_CHECK(j_ready.at("ready").get<bool>());
        const auto j_readyz = test::get_json(pub, "/readyz", 200);
        SEPPIA_TEST_CHECK(j_readyz.at("ready").get<bool>());
    }

    (void)test::get_raw(pub, "/metrics", 404);
    (void)test::post_raw(pub, "/sleep", "{}", 404, auth_bearer);
    (void)test::post_raw(pub, "/wake", "{}", 404, auth_bearer);
    (void)test::post_raw(pub, "/v1/models/load", "{}", 404, auth_bearer);
    (void)test::post_raw(pub, "/admin/cache/flush", "{}", 404, admin_auth);

    (void)test::get_raw(adm, "/metrics", 401);
    (void)test::get_raw(adm, "/metrics", 401, auth_bearer);
    (void)test::post_raw(adm, "/admin/cache/flush", "{}", 401);
    (void)test::post_raw(pub, "/v1/completions", R"({"model":"metrics-model","prompt":"hi"})", 401);

    const auto comp = test::post_json(
        pub, "/v1/completions",
        {{"model", "metrics-model"}, {"prompt", "PII_CANARY_TOKEN_999"}}, 200, auth_xkey);
    SEPPIA_TEST_EQ(comp.at("object").get<std::string>(), "text_completion");

    const auto clr = test::post_json(adm, "/admin/cache/flush", {{"tier", "l1_vram"}}, 200, admin_auth);
    SEPPIA_TEST_EQ(clr.at("status").get<std::string>(), "ok");
    SEPPIA_TEST_EQ(eng.clear_cache_count(), 1);

    const auto prom = test::get_raw(adm, "/metrics", 200, admin_auth);
    validate_prometheus_004(prom.body);
    SEPPIA_TEST_CHECK(prom.body.find("PII_CANARY_TOKEN_999") == std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("seppia_tokens_prompt_total") != std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("tier=\"l1_vram\"") != std::string::npos);

    {
        std::lock_guard lk(gate_mu);
        hold_next = true;
    }
    std::atomic<int> inflight_status{0};
    std::thread inflight([&] {
        httplib::Client c("127.0.0.1", server.port());
        c.set_read_timeout(5, 0);
        const auto r = c.Post("/v1/chat/completions", auth_bearer,
                              test::chat_req("metrics-model", "in-flight").dump(),
                              "application/json");
        inflight_status.store(r ? r->status : 0, std::memory_order_release);
    });
    {
        std::unique_lock lk(gate_mu);
        SEPPIA_TEST_CHECK(
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return entered_hold; }));
    }

    std::thread drainer([&] { server.start_drain(5.0); });
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (server.phase() != serve::ServerPhase::draining &&
           std::chrono::steady_clock::now() < drain_deadline) {
        std::this_thread::yield();
    }
    SEPPIA_TEST_EQ(server.phase(), serve::ServerPhase::draining);

    const auto draining = test::get_raw(pub, "/ready", 503);
    SEPPIA_TEST_EQ(Json::parse(draining.body).at("status").get<std::string>(), "draining");
    const auto reject_503 = test::post_raw(
        pub, "/v1/chat/completions", test::chat_req("metrics-model", "hi").dump(), 503, auth_bearer);
    SEPPIA_TEST_EQ(reject_503.get_header_value("Retry-After"), "2");

    {
        std::lock_guard lk(gate_mu);
        release_hold = true;
    }
    gate_cv.notify_all();
    inflight.join();
    drainer.join();
    SEPPIA_TEST_EQ(inflight_status.load(std::memory_order_acquire), 200);
    server.stop();
}

void test_cached_tokens_billing_tiers_and_perf_scope() {
    {
        serve::Metrics m;
        m.register_model("tier-m");
        m.record_tokens("tier-m", 100, 0, 10, ReuseMode::none);
        m.record_tokens("tier-m", 120, 64, 15, ReuseMode::extend);
        m.record_tokens("tier-m", 140, 80, 20, ReuseMode::checkpoint);
        m.record_tokens("tier-m", 200, 128, 25, ReuseMode::parked, tier::Location::host_ram);
        m.record_tokens("tier-m", 250, 192, 30, ReuseMode::parked, tier::Location::disk);
        m.record_tokens("tier-m", 50, 999, 5, ReuseMode::extend);
        m.record_tokens("tier-m", 40, -17, 5, ReuseMode::parked, tier::Location::disk);

        const std::string text = m.format_prometheus(nullptr, {});
        validate_prometheus_004(text);
        SEPPIA_TEST_CHECK(
            text.find("seppia_tokens_prompt_total{model=\"tier-m\"} 900\n") != std::string::npos);
        SEPPIA_TEST_CHECK(
            text.find("seppia_tokens_generated_total{model=\"tier-m\"} 110\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            text.find("seppia_prefix_cache_queries_tokens_total{model=\"tier-m\"} 900\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            text.find("seppia_prefix_cache_hits_tokens_total{model=\"tier-m\",tier=\"l1_vram\"} 194\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            text.find("seppia_prefix_cache_hits_tokens_total{model=\"tier-m\",tier=\"l2_ram\"} 128\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            text.find("seppia_prefix_cache_hits_tokens_total{model=\"tier-m\",tier=\"l3_disk\"} 192\n") !=
            std::string::npos);
    }

    {
        class ScriptedReuseEngine final : public Engine {
          public:
            struct Script {
                int reused = 0;
                ReuseMode reuse = ReuseMode::none;
                tier::Location loc = tier::Location::host_ram;
                int created = 0;
                uint64_t preemptions = 0;
            };

            ScriptedReuseEngine(std::string model_id, std::vector<int32_t> reply,
                                std::vector<Script> scripts)
                : model_id_(std::move(model_id)),
                  reply_(std::move(reply)),
                  scripts_(std::move(scripts)) {}

            std::string_view model_id() const noexcept override { return model_id_; }
            int max_ctx_tokens() const noexcept override { return 8192; }
            bool has_vision() const noexcept override { return false; }

            LiveStats live_stats() const override {
                std::lock_guard lk(mu_);
                LiveStats ls{};
                ls.model_id = model_id_;
                ls.max_ctx_tokens = 8192;
                ls.used_ctx_tokens = 2048;
                ls.kv_bytes = std::size_t{256} << 20;
                ls.kv_vmm_committed_bytes = std::size_t{320} << 20;
                ls.kv_vmm_reserved_bytes = std::size_t{1024} << 20;
                ls.preemptions = preemptions_;
                return ls;
            }

            GenerateStats generate(
                const Prompt& prompt, int max_new_tokens, const Sampling&,
                std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
                const std::function<void(int, int)>& on_prefill,
                const std::function<void(std::span<const TokenLogprob>)>&,
                const std::function<void(int, int)>&) override {
                Script sc{};
                {
                    std::lock_guard lk(mu_);
                    if (idx_ < scripts_.size()) sc = scripts_[idx_++];
                    preemptions_ = std::max(preemptions_, sc.preemptions);
                }
                const int prompt_n = static_cast<int>(prompt.ids.size());
                const int safe_reused = std::clamp(sc.reused, 0, prompt_n);
                if (on_prefill) on_prefill(safe_reused, sc.created);
                const int n = std::min<int>(static_cast<int>(reply_.size()), std::max(1, max_new_tokens));
                if (on_tokens && n > 0) {
                    (void)on_tokens(std::span<const int32_t>(reply_.data(), static_cast<std::size_t>(n)));
                }
                GenerateStats st{};
                st.prompt_tokens = prompt_n;
                st.reused_tokens = sc.reused;
                st.cache_created_tokens = sc.created;
                st.generated_tokens = n;
                st.prefill_s = 0.01;
                st.decode_s = 0.02;
                st.ttft_s = 0.01;
                st.reuse = sc.reuse;
                st.reuse_location = sc.loc;
                st.finish = FinishReason::stop;
                return st;
            }

          private:
            std::string model_id_;
            std::vector<int32_t> reply_;
            std::vector<Script> scripts_;
            mutable std::mutex mu_;
            std::size_t idx_ = 0;
            uint64_t preemptions_ = 0;
        };

        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        const std::vector<int32_t> reply = fmt.tokenizer().encode("</think>ok<|im_end|>", true);
        const std::vector<ScriptedReuseEngine::Script> scripts = {
            {.reused = 0, .reuse = ReuseMode::none, .loc = tier::Location::host_ram, .preemptions = 1},
            {.reused = 8, .reuse = ReuseMode::extend, .loc = tier::Location::host_ram, .preemptions = 2},
            {.reused = 10, .reuse = ReuseMode::checkpoint, .loc = tier::Location::host_ram, .preemptions = 2},
            {.reused = 12, .reuse = ReuseMode::parked, .loc = tier::Location::host_ram, .preemptions = 3},
            {.reused = 14, .reuse = ReuseMode::parked, .loc = tier::Location::disk, .preemptions = 4},
            {.reused = 12, .reuse = ReuseMode::parked, .loc = tier::Location::disk, .preemptions = 4},
        };
        ScriptedReuseEngine eng("billing-m", reply, scripts);
        serve::ServerOptions opts;
        opts.model_id = "billing-m";
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);

        const std::string long_msg =
            "hello world prompt billing check for cached tokens across all reuse modes and tiers";

        const auto r0 = test::post_json(cli, "/v1/chat/completions", test::chat_req("billing-m", long_msg), 200);
        const int p0 = r0.at("usage").at("prompt_tokens").get<int>();
        SEPPIA_TEST_CHECK(p0 >= 16);
        SEPPIA_TEST_EQ(r0.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 0);

        const auto r1 = test::post_json(cli, "/v1/chat/completions", test::chat_req("billing-m", long_msg), 200);
        SEPPIA_TEST_EQ(r1.at("usage").at("prompt_tokens").get<int>(), p0);
        SEPPIA_TEST_EQ(r1.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 8);
        SEPPIA_TEST_CHECK(!r1.contains("timings"));

        const auto r2 = test::post_json(
            cli, "/v1/messages",
            Json{{"model", "billing-m"},
                 {"max_tokens", 16},
                 {"messages", Json::array({Json{{"role", "user"}, {"content", long_msg}}})}},
            200);
        SEPPIA_TEST_EQ(r2.at("usage").at("cache_read_input_tokens").get<int>(), 10);
        SEPPIA_TEST_EQ(r2.at("usage").at("input_tokens").get<int>() +
                           r2.at("usage").at("cache_read_input_tokens").get<int>() +
                           r2.at("usage").at("cache_creation_input_tokens").get<int>(),
                       p0);

        const auto r3 = test::post_json(
            cli, "/v1/responses",
            Json{{"model", "billing-m"}, {"input", long_msg}, {"max_output_tokens", 16}}, 200);
        SEPPIA_TEST_EQ(r3.at("usage").at("input_tokens").get<int>(), p0);
        SEPPIA_TEST_EQ(r3.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(), 12);

        const auto r4 = test::post_json(cli, "/v1/chat/completions", test::chat_req("billing-m", long_msg), 200);
        SEPPIA_TEST_EQ(r4.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 14);

        const auto r5 = test::post_json(
            cli, "/v1/messages",
            Json{{"model", "billing-m"},
                 {"max_tokens", 16},
                 {"messages", Json::array({Json{{"role", "user"}, {"content", long_msg}}})}},
            200);
        SEPPIA_TEST_EQ(r5.at("usage").at("cache_read_input_tokens").get<int>(), 12);

        const auto prom = test::get_raw(cli, "/metrics", 200);
        validate_prometheus_004(prom.body);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_prefix_cache_hits_tokens_total{model=\"billing-m\",tier=\"l1_vram\"} 18\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_prefix_cache_hits_tokens_total{model=\"billing-m\",tier=\"l2_ram\"} 12\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_prefix_cache_hits_tokens_total{model=\"billing-m\",tier=\"l3_disk\"} 26\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_preemptions_total{model=\"billing-m\"} 4\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_kv_cache_bytes{model=\"billing-m\",tier=\"l1_vram\"} 335544320\n") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_kv_cache_capacity_bytes{model=\"billing-m\",tier=\"l1_vram\"} 1073741824\n") !=
            std::string::npos);

        server.stop();
    }

    {
        perf::EnginePerf ep;
        {
            perf::RequestScope worker_scope(&ep, true);
            perf::state().note("worker_fallback_test", "worker thread slow path");
            perf::state().note("worker_fallback_test", "worker thread slow path");
        }
        perf::RequestScope req_scope(&ep);
        ep.drain_worker_notes(req_scope);
        const std::string warns = perf::format_warnings(req_scope);
        SEPPIA_TEST_CHECK(warns.find("worker_fallback_test(x2: worker thread slow path)") !=
                          std::string::npos);
        const perf::Summary clamped_sum{
            .kv_format = "k8v4",
            .reuse_mode = "extend",
            .prompt_tokens = 32,
            .reused_tokens = 99,
            .generated_tokens = 4,
        };
        const std::string summary = perf::format_summary(req_scope, clamped_sum);
        SEPPIA_TEST_CHECK(summary.find("reused=32 prefilled=0 ") != std::string::npos);

        perf::set_console_echo(false);
        perf::emit(req_scope, clamped_sum);
        perf::set_console_echo(true);
        const auto snaps = ep.snapshot_fallbacks();
        SEPPIA_TEST_EQ(snaps.size(), std::size_t{1});
        SEPPIA_TEST_EQ(snaps[0].first, std::string("worker_fallback_test"));
        SEPPIA_TEST_EQ(snaps[0].second, uint64_t{2});
    }
}

void test_live_inflight_gauges_mid_stream() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::mutex mu;
    std::condition_variable cv;
    bool in_prefill = false;
    bool release_prefill = false;
    bool in_decode = false;
    bool release_decode = false;

    test::ContractConfig cfg;
    cfg.model_id = "live-gauge-model";
    cfg.max_ctx_tokens = 8192;
    cfg.chunk_tokens = 1;
    cfg.on_prefill_start = [&] {
        std::unique_lock lk(mu);
        in_prefill = true;
        cv.notify_all();
        cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_prefill; });
    };
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("</think>one two three four<|im_end|>", true);
    };
    cfg.on_start = [&] {
        std::unique_lock lk(mu);
        in_decode = true;
        cv.notify_all();
        cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_decode; });
    };

    test::ContractEngine eng(std::move(cfg));
    serve::ServerOptions opts;
    opts.model_id = "live-gauge-model";
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    std::atomic<int> status{0};
    std::thread req_thread([&] {
        httplib::Client c("127.0.0.1", server.port());
        c.set_read_timeout(10, 0);
        auto r = c.Post("/v1/chat/completions", test::chat_req("live-gauge-model", "hello").dump(),
                        "application/json");
        status.store(r ? r->status : 0, std::memory_order_release);
    });

    {
        std::unique_lock lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_prefill; }));
    }

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);
    const auto prom_pre = test::get_raw(cli, "/metrics", 200);
    validate_prometheus_004(prom_pre.body);
    const auto stats_pre = test::get_json(cli, "/v1/stats", 200);

    {
        std::lock_guard lk(mu);
        release_prefill = true;
    }
    cv.notify_all();

    {
        std::unique_lock lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_decode; }));
    }

    const auto prom_dec = test::get_raw(cli, "/metrics", 200);
    validate_prometheus_004(prom_dec.body);
    const auto stats_dec = test::get_json(cli, "/v1/stats", 200);

    {
        std::lock_guard lk(mu);
        release_decode = true;
    }
    cv.notify_all();
    req_thread.join();
    SEPPIA_TEST_EQ(status.load(std::memory_order_acquire), 200);

    const auto stats_idle = test::get_json(cli, "/v1/stats", 200);

    constexpr int k_scrapers = 8;
    std::barrier scrape_gate(k_scrapers);
    std::vector<std::thread> scrapers;
    scrapers.reserve(k_scrapers);
    for (int s = 0; s < k_scrapers; ++s) {
        scrapers.emplace_back([&] {
            httplib::Client sc("127.0.0.1", server.port());
            sc.set_read_timeout(5, 0);
            scrape_gate.arrive_and_wait();
            for (int iter = 0; iter < 10; ++iter) {
                const auto pm = test::get_raw(sc, "/metrics", 200);
                validate_prometheus_004(pm.body);
                const auto sj = test::get_json(sc, "/v1/stats", 200);
                SEPPIA_TEST_CHECK(sj.contains("live"));
                SEPPIA_TEST_CHECK(sj.contains("moe_cache"));
            }
        });
    }
    for (auto& th : scrapers) th.join();
    server.stop();

    SEPPIA_TEST_CHECK(prom_pre.body.find("seppia_live_prefill_tok_s{model=\"live-gauge-model\"}") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom_pre.body.find("seppia_moe_cache_slots_live{model=\"live-gauge-model\"}") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom_pre.body.find("seppia_moe_cache_slots_max{model=\"live-gauge-model\"}") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom_pre.body.find("seppia_kv_mapped_pages{model=\"live-gauge-model\"}") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom_pre.body.find("seppia_kv_reserved_pages{model=\"live-gauge-model\"}") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(stats_pre.contains("live"));
    SEPPIA_TEST_CHECK(stats_pre.at("live").at("prefill_tok_s").get<double>() > 0.0);
    SEPPIA_TEST_CHECK(stats_dec.at("live").at("decode_tok_s").get<double>() > 0.0);
    SEPPIA_TEST_EQ(stats_idle.at("live").at("prefill_tok_s").get<double>(), 0.0);
    SEPPIA_TEST_EQ(stats_idle.at("live").at("decode_tok_s").get<double>(), 0.0);
}

class SpecStatsEngine final : public Engine {
  public:
    SpecStatsEngine(std::string id, std::vector<int32_t> reply, bool flood_slow_loris = false)
        : id_(std::move(id)), reply_(std::move(reply)), flood_slow_loris_(flood_slow_loris) {}

    std::string_view model_id() const noexcept override { return id_; }
    int max_ctx_tokens() const noexcept override { return 4096; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override {
        LiveStats st{};
        st.model_id = id_;
        st.max_ctx_tokens = 4096;
        return st;
    }
    GenerateStats generate(
        const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        const std::function<void(int, int)>& on_prefill,
        const std::function<void(std::span<const TokenLogprob>)>&,
        const std::function<void(int, int)>&) override {
        if (on_prefill) on_prefill(0, 0);
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        if (flood_slow_loris_) {
            const std::vector<int32_t> chunk(1024, reply_.front());
            for (int i = 0; i < 40 && !cancel.is_requested(); ++i) {
                if (!on_tokens(chunk)) break;
            }
            st.finish = FinishReason::cancelled;
            return st;
        }
        (void)on_tokens(reply_);
        st.generated_tokens = static_cast<int>(reply_.size());
        st.spec_rounds = 3;
        st.spec_draft_tokens = 12;
        st.spec_accepted_tokens = 9;
        st.finish = FinishReason::stop;
        return st;
    }

  private:
    std::string id_;
    std::vector<int32_t> reply_;
    bool flood_slow_loris_ = false;
};

void test_wave_r4_rejection_metrics_spec_draft_tokens_and_slow_loris() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> toks = fmt.tokenizer().encode("</think>ok<|im_end|>", true);

    {
        SpecStatsEngine eng("spec-m", toks, false);
        serve::ServerOptions opts;
        opts.model_id = "spec-m";
        opts.http.max_body_bytes = 256;
        opts.http.max_header_bytes = 512;
        opts.http.max_connections = 2;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        const int port = server.port();

        auto raw_req = [&](std::string_view req) {
            test::OwnedSocket s(test::connect_raw(port));
            test::send_all(s.fd, req);
            std::string out;
            char buf[2048];
            for (;;) {
                const auto n = ::recv(s.fd, buf, static_cast<int>(sizeof(buf)), 0);
                if (n <= 0) break;
                out.append(buf, static_cast<std::size_t>(n));
            }
            return out;
        };

        const std::string r411 = raw_req(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        SEPPIA_TEST_CHECK(r411.find("HTTP/1.1 411") == 0);

        const std::string big(400, 'x');
        const std::string r413 = raw_req(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(big.size()) + "\r\nConnection: close\r\n\r\n" + big);
        SEPPIA_TEST_CHECK(r413.find("HTTP/1.1 413") == 0);

        const std::string big_hdr(600, 'a');
        const std::string r431 =
            raw_req("GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + big_hdr + "\r\n\r\n");
        SEPPIA_TEST_CHECK(r431.find("HTTP/1.1 431") == 0);

        {
            test::OwnedSocket h1(test::connect_raw(port));
            test::OwnedSocket h2(test::connect_raw(port));
            const auto wait_conn = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (server.stats().active_connections < 2 &&
                   std::chrono::steady_clock::now() < wait_conn) {
                std::this_thread::yield();
            }
            test::OwnedSocket h3(test::connect_raw(port));
            std::string r503;
            char buf[2048];
            for (;;) {
                const auto n = ::recv(h3.fd, buf, static_cast<int>(sizeof(buf)), 0);
                if (n <= 0) break;
                r503.append(buf, static_cast<std::size_t>(n));
            }
            SEPPIA_TEST_CHECK(r503.find("HTTP/1.1 503") == 0);
            SEPPIA_TEST_CHECK(r503.find("Retry-After: 1") != std::string::npos);
            SEPPIA_TEST_CHECK(r503.find("X-Request-Id: ") != std::string::npos);
        }

        const auto wait_zero = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (server.stats().active_connections > 0 &&
               std::chrono::steady_clock::now() < wait_zero) {
            std::this_thread::yield();
        }
        SEPPIA_TEST_EQ(server.stats().active_connections, 0);

        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(5, 0);
        const auto chat_res = test::post_json(cli, "/v1/chat/completions",
                                              test::chat_req("spec-m", "hi"), 200);
        SEPPIA_TEST_CHECK(chat_res.contains("choices"));

        const auto prom = test::get_raw(cli, "/metrics", 200);
        validate_prometheus_004(prom.body);
        SEPPIA_TEST_CHECK(
            prom.body.find(
                "seppia_requests_rejected_total{code=\"411\",reason=\"length_required\"} 1") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find(
                "seppia_requests_rejected_total{code=\"413\",reason=\"payload_too_large\"} 1") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find(
                "seppia_requests_rejected_total{code=\"431\",reason=\"header_too_large\"} 1") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find(
                "seppia_requests_rejected_total{code=\"503\",reason=\"server_busy\"} 1") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_spec_draft_tokens_total{model=\"spec-m\"} 12") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            prom.body.find("seppia_spec_accepted_tokens_total{model=\"spec-m\"} 9") !=
            std::string::npos);

        server.stop();
    }

    {
        SpecStatsEngine eng("slow-m", toks, true);
        serve::ServerOptions opts;
        opts.model_id = "slow-m";
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);
        (void)cli.Post("/v1/chat/completions",
                       test::chat_req("slow-m", "flood", {{"stream", false}}).dump(),
                       "application/json");
        const auto prom = test::get_raw(cli, "/metrics", 200);
        validate_prometheus_004(prom.body);
        SEPPIA_TEST_CHECK(
            prom.body.find(
                "seppia_requests_cancelled_total{model=\"slow-m\",source=\"client_disconnect\"} 1") !=
            std::string::npos);
        server.stop();
    }
}

void test_issue567_prometheus_and_v1_stats() {
    class ParkedGaugeEngine final : public Engine {
      public:
        ParkedGaugeEngine(std::string model_id, std::vector<int32_t> reply, int target_inflight,
                          int parked_value)
            : model_id_(std::move(model_id)),
              reply_(std::move(reply)),
              target_inflight_(target_inflight),
              parked_value_(parked_value) {}

        std::string_view model_id() const noexcept override { return model_id_; }
        int max_ctx_tokens() const noexcept override { return 4096; }
        bool has_vision() const noexcept override { return false; }
        int max_batch_slots() const noexcept override { return 4; }
        int max_batch() const noexcept override { return 4; }

        LiveStats live_stats() const override {
            LiveStats ls{};
            ls.model_id = model_id_;
            ls.max_ctx_tokens = 4096;
            ls.active_slots = 1;
            ls.max_slots = 4;
            ls.batch_size_current = 1;
            ls.batch_size_max = 4;
            ls.preemptions = 5;
            ls.parked_requests = parked_value_;
            return ls;
        }

        void wait_until_inflight() {
            std::unique_lock<std::mutex> lk(mu_);
            const bool ok = cv_.wait_for(lk, std::chrono::seconds(5),
                                         [&] { return inflight_ >= target_inflight_; });
            SEPPIA_TEST_CHECK(ok);
        }

        void release_all() {
            {
                std::lock_guard<std::mutex> lk(mu_);
                released_ = true;
            }
            cv_.notify_all();
        }

        GenerateStats generate(
            const Prompt& prompt, int max_new_tokens, const Sampling&, std::span<const int32_t>,
            const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
            const std::function<void(int, int)>&,
            const std::function<void(std::span<const TokenLogprob>)>&,
            const std::function<void(int, int)>&) override {
            {
                std::unique_lock<std::mutex> lk(mu_);
                ++inflight_;
                cv_.notify_all();
                cv_.wait(lk, [&] { return released_; });
            }
            const int n =
                std::min<int>(static_cast<int>(reply_.size()), std::max(1, max_new_tokens));
            if (on_tokens && n > 0) {
                (void)on_tokens(
                    std::span<const int32_t>(reply_.data(), static_cast<std::size_t>(n)));
            }
            GenerateStats st{};
            st.prompt_tokens = static_cast<int>(prompt.ids.size());
            st.generated_tokens = n;
            st.prefill_s = 0.01;
            st.decode_s = 0.01;
            st.ttft_s = 0.01;
            st.finish = FinishReason::stop;
            return st;
        }

      private:
        std::string model_id_;
        std::vector<int32_t> reply_;
        int target_inflight_ = 0;
        int parked_value_ = 0;
        mutable std::mutex mu_;
        std::condition_variable cv_;
        int inflight_ = 0;
        bool released_ = false;
    };

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> reply = fmt.tokenizer().encode("ok<|im_end|>", true);
    ParkedGaugeEngine eng("park-m", reply, 3, 2);

    serve::ServerOptions opts;
    opts.model_id = "park-m";
    opts.max_queue = 8;
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    std::array<std::thread, 3> callers;
    std::atomic<int> ok_responses{0};
    for (int i = 0; i < 3; ++i) {
        callers[static_cast<std::size_t>(i)] = std::thread([&, port] {
            httplib::Client cli("127.0.0.1", port);
            cli.set_read_timeout(5, 0);
            const auto res =
                test::post_json(cli, "/v1/chat/completions", test::chat_req("park-m", "hi"), 200);
            if (res.contains("choices")) ok_responses.fetch_add(1, std::memory_order_relaxed);
        });
    }

    eng.wait_until_inflight();

    httplib::Client obs("127.0.0.1", port);
    obs.set_read_timeout(5, 0);
    const auto prom = test::get_raw(obs, "/metrics", 200);
    validate_prometheus_004(prom.body);
    SEPPIA_TEST_CHECK(prom.body.find("# HELP seppia_requests_parked ") != std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("# TYPE seppia_requests_parked gauge\n") != std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("seppia_requests_running{model=\"park-m\"} 3\n") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("seppia_requests_waiting{model=\"park-m\"} 0\n") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(prom.body.find("seppia_requests_parked{model=\"park-m\"} 2\n") !=
                      std::string::npos);

    const auto stats_doc = test::get_json(obs, "/v1/stats", 200);
    SEPPIA_TEST_EQ(stats_doc.at("parked_requests").get<int>(), 2);
    SEPPIA_TEST_EQ(stats_doc.at("queue").at("running").get<int>(), 3);
    SEPPIA_TEST_EQ(stats_doc.at("queue").at("waiting").get<int>(), 0);

    eng.release_all();
    for (auto& t : callers) t.join();
    SEPPIA_TEST_EQ(ok_responses.load(std::memory_order_acquire), 3);
    server.stop();
}

void test_f4e_prometheus_contiguity_escaping_and_auth() {
    serve::Metrics m;
    m.register_model("alpha");
    m.register_model("beta");
    m.record_tokens("alpha", 100, 40, 20, ReuseMode::extend, tier::Location::host_ram);
    m.record_tokens("beta", 200, 50, 30, ReuseMode::checkpoint, tier::Location::host_ram);
    m.record_spec("alpha", 16, 12, 3.25);
    m.record_spec("beta", 8, 6, std::numeric_limits<double>::quiet_NaN());
    m.record_preemptions("alpha", 2);
    m.record_preemptions("beta", 1);
    m.observe_ttft(1e12);
    m.observe_ttft(1e12);

    const std::string prom = m.format_prometheus(nullptr, {});
    validate_prometheus_004(prom);

    const std::string bad_label("a\rb\"\\c\nd" + std::string(1, '\0') + "e");
    const std::string escaped = serve::Metrics::escape_label(bad_label);
    SEPPIA_TEST_CHECK(escaped.find('\r') == std::string::npos);
    SEPPIA_TEST_CHECK(escaped.find('\0') == std::string::npos);
    SEPPIA_TEST_CHECK(escaped.find('\n') == std::string::npos);
    SEPPIA_TEST_CHECK(escaped.find("\\\"") != std::string::npos);
    SEPPIA_TEST_CHECK(escaped.find("\\\\") != std::string::npos);
    SEPPIA_TEST_CHECK(escaped.find("\\n") != std::string::npos);

    auto pub_needs_key = [](std::string_view p) {
        const serve::RouteMatch rm = serve::match_route(p, false, false);
        return rm.route != nullptr && serve::route_needs_key(*rm.route);
    };
    SEPPIA_TEST_CHECK(pub_needs_key("/models"));
    SEPPIA_TEST_CHECK(pub_needs_key("/models/qwen"));
    SEPPIA_TEST_CHECK(pub_needs_key("/v1/models"));
    SEPPIA_TEST_CHECK(!pub_needs_key("/health"));
    SEPPIA_TEST_CHECK(!pub_needs_key("/ready"));

    SEPPIA_TEST_CHECK(serve::is_loopback_host("127.0.0.1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("::1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("::ffff:127.0.0.1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("::ffff:127.1.2.3"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("0:0:0:0:0:0:0:1"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("::ffff:10.0.0.1"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("0.0.0.0"));
}

}  // namespace

int main() {
    return seppia::test::run("serve_metrics", [] {
        test_metrics_unit_and_cardinality_bound();
        test_probes_auth_admin_split_and_drain();
        test_cached_tokens_billing_tiers_and_perf_scope();
        test_live_inflight_gauges_mid_stream();
        test_wave_r4_rejection_metrics_spec_draft_tokens_and_slow_loris();
        test_issue567_prometheus_and_v1_stats();
        test_f4e_prometheus_contiguity_escaping_and_auth();
    });
}
