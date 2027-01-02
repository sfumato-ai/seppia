#include "contract_runtime.h"
#include "gpu_profiles.h"
#include "models/common/model.h"
#include "qwen4_chat_fixture.h"
#include "seppia/mem.h"
#include "serve/http.h"
#include "serve/metrics.h"
#include "serve/history.h"
#include "serve/telemetry.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <barrier>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void test_finish_reason_precedence_186() {
    using seppia::finish_reason_of;
    SEPPIA_TEST_EQ(finish_reason_of(true, true, false, false), FinishReason::stop);
    SEPPIA_TEST_EQ(finish_reason_of(true, false, true, false), FinishReason::length);
    SEPPIA_TEST_EQ(finish_reason_of(true, false, false, true), FinishReason::ctx_limit);
    SEPPIA_TEST_EQ(finish_reason_of(true, false, false, false), FinishReason::cancelled);
    SEPPIA_TEST_EQ(finish_reason_of(false, true, true, true), FinishReason::stop);
    SEPPIA_TEST_EQ(finish_reason_of(false, false, true, true), FinishReason::length);
    SEPPIA_TEST_EQ(finish_reason_of(false, false, false, true), FinishReason::ctx_limit);
    SEPPIA_TEST_EQ(finish_reason_of(false, false, false, false), FinishReason::ctx_limit);
}

void test_throttle_mask_decode_and_stats_json_186() {
    serve::telemetry::GpuMetrics gm{};
    serve::telemetry::decode_throttle_mask(0x0ULL, gm);
    SEPPIA_TEST_CHECK(!gm.throttle_thermal && !gm.throttle_power && !gm.throttle_sw_thermal &&
                      !gm.throttle_hw_slowdown);

    serve::telemetry::decode_throttle_mask(0x04ULL | 0x08ULL | 0x20ULL | 0x40ULL, gm);
    SEPPIA_TEST_CHECK(gm.throttle_power);
    SEPPIA_TEST_CHECK(gm.throttle_hw_slowdown);
    SEPPIA_TEST_CHECK(gm.throttle_sw_thermal);
    SEPPIA_TEST_CHECK(gm.throttle_thermal);

    LiveStats st{};
    st.model_id = "qwen4-test";
    st.max_ctx_tokens = 32768;
    st.used_ctx_tokens = 4096;
    st.kv_vmm_committed_bytes = std::size_t{2} << 30;
    st.kv_vmm_reserved_bytes = std::size_t{8} << 30;
    st.kv_vmm_reservoir_bytes = std::size_t{128} << 20;
    st.drafter_workspace_bytes = std::size_t{64} << 20;
    st.perf_gates.decode_graph = "ON";
    st.perf_gates.spec_graph = "ON";
    st.perf_gates.l2_hints = "ON";
    st.perf_gates.moe_mma = "ON";
    st.active_loras.push_back(
        LoraAdapterInfo{"adapter-a", "/loras/a.safetensors", 0.75f, LoraMode::folded});

    serve::telemetry::Snapshot tel{};
    tel.gpu = gm;
    tel.gpu.vram_used_bytes = uint64_t{19} << 30;
    tel.gpu.process_vram_bytes = uint64_t{18} << 30;
    tel.gpu.ecc_corrected = 3;
    tel.gpu.ecc_uncorrected = 0;
    tel.gpu.mem_util_pct = 55;

    const Json j = serve::stats_json(st, engine::SchedulerStats{1, 2}, &tel);
    SEPPIA_TEST_EQ(j.at("kv").at("vmm_committed_bytes").get<std::size_t>(), st.kv_vmm_committed_bytes);
    SEPPIA_TEST_EQ(j.at("kv").at("vmm_reserved_bytes").get<std::size_t>(), st.kv_vmm_reserved_bytes);
    SEPPIA_TEST_EQ(j.at("kv").at("reservoir_bytes").get<std::size_t>(), st.kv_vmm_reservoir_bytes);

    LiveStats cleared = st;
    cleared.kv_vmm_reservoir_bytes = 0;
    const Json j_cleared = serve::stats_json(cleared, engine::SchedulerStats{1, 2}, &tel);
    SEPPIA_TEST_EQ(j_cleared.at("kv").at("vmm_committed_bytes").get<std::size_t>(),
                   st.kv_vmm_committed_bytes);
    SEPPIA_TEST_EQ(j_cleared.at("kv").at("reservoir_bytes").get<std::size_t>(), std::size_t{0});
    SEPPIA_TEST_EQ(j.at("drafter").at("workspace_bytes").get<std::size_t>(),
                   st.drafter_workspace_bytes);
    SEPPIA_TEST_EQ(j.at("perf_gates").at("decode_graph").get<std::string>(), std::string("ON"));
    SEPPIA_TEST_EQ(j.at("perf_gates").at("moe_mma").get<std::string>(), std::string("ON"));
    SEPPIA_TEST_EQ(j.at("active_loras").size(), std::size_t{1});
    SEPPIA_TEST_EQ(j.at("active_loras")[0].at("id").get<std::string>(), std::string("adapter-a"));
    SEPPIA_TEST_EQ(j.at("gpu").at("vram_used_bytes").get<uint64_t>(), uint64_t{19} << 30);
    SEPPIA_TEST_EQ(j.at("gpu").at("process_vram_bytes").get<uint64_t>(), uint64_t{18} << 30);
    SEPPIA_TEST_EQ(j.at("gpu").at("ecc_corrected").get<uint64_t>(), uint64_t{3});
    SEPPIA_TEST_CHECK(j.at("gpu").at("throttle").at("thermal").get<bool>());

    tel.gpu.process_vram_bytes = std::nullopt;
    const Json j_null = serve::stats_json(st, engine::SchedulerStats{1, 2}, &tel);
    SEPPIA_TEST_CHECK(j_null.at("gpu").at("process_vram_bytes").is_null());

    struct ReaderGuard {
        ~ReaderGuard() { serve::telemetry::set_process_vram_reader(nullptr); }
    } reader_guard;
    serve::telemetry::set_process_vram_reader(
        [](int dev) noexcept -> std::optional<uint64_t> {
            return dev == 0 ? std::optional<uint64_t>{uint64_t{123456789}} : std::nullopt;
        });
    const auto sampled0 = serve::telemetry::sample_gpu(0);
    SEPPIA_TEST_CHECK(sampled0.process_vram_bytes.has_value());
    SEPPIA_TEST_EQ(*sampled0.process_vram_bytes, uint64_t{123456789});
    const auto sampled_oob = serve::telemetry::sample_gpu(serve::telemetry::k_max_gpus);
    SEPPIA_TEST_CHECK(!sampled_oob.process_vram_bytes.has_value());

    serve::StatsHistory proc_hist(4);
    serve::HistorySample proc_sample{};
    proc_sample.ts_ms = 2000;
    proc_sample.gpus.push_back(serve::GpuHistorySample{
        .device_index = 0,
        .vram_used_bytes = uint64_t{19} << 30,
        .process_vram_bytes = uint64_t{18} << 30,
        .vram_total_bytes = uint64_t{24} << 30,
    });
    proc_hist.record_sample(std::move(proc_sample));
    const Json phj = proc_hist.history_json();
    SEPPIA_TEST_EQ(phj.at("samples")[0].at("gpus")[0].at("process_vram_bytes").get<uint64_t>(),
                   uint64_t{18} << 30);
}

void test_stats_history_ring_and_histograms() {
    serve::StatsHistory zero_cap(0);
    serve::HistorySample hs{};
    hs.ts_ms = 1000;
    zero_cap.record_sample(hs);
    SEPPIA_TEST_EQ(zero_cap.history_json().at("samples").size(), std::size_t{0});

    serve::StatsHistory hist(16);
    for (int i = 0; i < 40; ++i) {
        serve::HistorySample s{};
        s.ts_ms = 1000 + i * 1000;
        s.decode_tok_s = 100.0 + static_cast<double>(i);
        hist.record_sample(std::move(s));
    }
    for (int i = 0; i < 130; ++i) {
        serve::RequestRecord r{};
        r.job_id = "job-" + std::to_string(i);
        r.model = "m1";
        r.ttft_s = 0.05 + 0.001 * static_cast<double>(i);
        r.decode_tok_s = 80.0 + static_cast<double>(i);
        r.prefill_tok_s = 1000.0;
        r.reuse = (i % 2 == 0) ? "extend" : "none";
        r.reused_tokens = (i % 2 == 0) ? 16 : 0;
        r.finish = "stop";
        hist.record_request(std::move(r));
    }

    serve::Metrics metrics;
    metrics.register_model("m1");
    for (int i = 1; i <= 100; ++i) {
        metrics.observe_ttft(0.01 * static_cast<double>(i));
        metrics.observe_tpot(0.005 * static_cast<double>(i % 5 + 1));
        metrics.observe_e2e(0.1 * static_cast<double>(i % 10 + 1));
    }
    const double p50 = metrics.ttft_histogram().quantile(0.50);
    const double p95 = metrics.ttft_histogram().quantile(0.95);
    SEPPIA_TEST_CHECK(p50 > 0.0 && p95 >= p50);

    const Json hj = hist.history_json(&metrics);
    SEPPIA_TEST_EQ(hj.at("samples").size(), std::size_t{16});
    SEPPIA_TEST_EQ(hj.at("recent_requests").size(), serve::StatsHistory::k_recent_requests_cap);
    SEPPIA_TEST_CHECK(hj.at("percentiles").at("ttft_s").at("p95").get<double>() > 0.0);
    SEPPIA_TEST_CHECK(hj.at("minmax").at("hot").at("count").get<uint64_t>() == 65);
    SEPPIA_TEST_CHECK(hj.at("minmax").at("cold").at("count").get<uint64_t>() == 65);

    constexpr int k_threads = 6;
    std::barrier gate(k_threads);
    std::vector<std::thread> workers;
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 30; ++i) {
                serve::HistorySample s{};
                s.ts_ms = t * 1000 + i;
                hist.record_sample(std::move(s));
                if (i % 5 == 0) (void)hist.history_json(&metrics);
            }
        });
    }
    for (auto& th : workers) th.join();
}

void test_public_hud_and_history_endpoints() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ServerOptions opts;
    opts.model_id = "hud-model";
    opts.stats_history_capacity = 32;
    opts.stats_history_interval_ms = 50;
    test::TestServer ts(test::make_reply_cfg("hud-model", fmt, "</think>ok<|im_end|>"), fmt, opts);

    const auto hud = test::get_raw(ts.cli, "/hud?lang=fr", 200);
    SEPPIA_TEST_CHECK(hud.body.find("\"readOnly\":true") != std::string::npos);
    SEPPIA_TEST_CHECK(hud.body.find("\"locale\":\"fr\"") != std::string::npos);

    const auto hist = test::get_json(ts.cli, "/v1/stats/history", 200);
    SEPPIA_TEST_CHECK(hist.contains("samples") && hist.at("samples").is_array());
    SEPPIA_TEST_CHECK(hist.contains("recent_requests") && hist.at("recent_requests").is_array());
}

void test_f4d_history_uaf_and_multi_server_log_sink_registry() {
    // C02-13: attach_sse after close_all_sse returns false (no zombie subscriber),
    // and destroying StatsHistory while SSE is active causes zero UAF.
    {
        serve::StatsHistory hist(16, 50, false);
        hist.close_all_sse();
        serve::AsyncResponseHandle empty_handle;
        SEPPIA_TEST_CHECK(!hist.attach_sse(empty_handle, {}, 1));
        SEPPIA_TEST_EQ(hist.sse_subscriber_count(), std::size_t{0});
    }
    {
        auto hist = std::make_unique<serve::StatsHistory>(16, 50, false);
        struct EventsRoutes final : serve::HttpRoutes {
            std::unique_ptr<serve::StatsHistory>& hist;
            explicit EventsRoutes(std::unique_ptr<serve::StatsHistory>& h) : hist(h) {}
            bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
            serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
            void on_async(serve::HttpRequest, serve::AsyncResponseHandle handle) override {
                if (!hist->attach_sse(handle, {}, 0)) {
                    serve::HttpResponse r;
                    r.status = 503;
                    handle.send(std::move(r));
                }
            }
        } routes{hist};
        serve::AsyncServer srv(serve::AsyncServerOptions{}, routes);
        SEPPIA_TEST_CHECK(srv.bind("127.0.0.1", 0));
        srv.start();
        const int port = srv.port();

        test::OwnedSocket sock(test::connect_raw(port));
        const std::string req =
            "GET /events HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        test::send_all(sock.fd, req);
        std::string head;
        char buf[512];
        while (head.find("\r\n\r\n") == std::string::npos) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            head.append(buf, static_cast<std::size_t>(n));
        }
        SEPPIA_TEST_CHECK(head.find("200 OK") != std::string::npos);

        // Destroy StatsHistory BEFORE stopping AsyncServer: callbacks must NOT UAF.
        hist.reset();
        sock.close();
        srv.stop();
    }

    // C02-14: ID-keyed log entry sink registry isolates multiple concurrent Servers.
    {
        std::atomic<int> hits_a{0};
        std::atomic<int> hits_b{0};
        const log::EntrySinkId id_a =
            log::add_entry_sink([&](const log::Entry&) { hits_a.fetch_add(1, std::memory_order_relaxed); });
        const log::EntrySinkId id_b =
            log::add_entry_sink([&](const log::Entry&) { hits_b.fetch_add(1, std::memory_order_relaxed); });
        SEPPIA_TEST_CHECK(id_a != 0 && id_b != 0 && id_a != id_b);
        log::record("info", "sink-test-1");
        SEPPIA_TEST_CHECK(hits_a.load(std::memory_order_relaxed) >= 1);
        SEPPIA_TEST_CHECK(hits_b.load(std::memory_order_relaxed) >= 1);

        log::remove_entry_sink(id_b);
        const int before_a = hits_a.load(std::memory_order_relaxed);
        const int before_b = hits_b.load(std::memory_order_relaxed);
        log::record("info", "sink-test-2");
        SEPPIA_TEST_CHECK(hits_a.load(std::memory_order_relaxed) > before_a);
        SEPPIA_TEST_EQ(hits_b.load(std::memory_order_relaxed), before_b);
        log::remove_entry_sink(id_a);
    }
}

void test_status_json_dense_vs_moe_precision() {
    ModelConfig dense_cfg{};
    dense_cfg.num_layers = 52;
    dense_cfg.experts = 0;

    const ModelConfig moe_cfg = ModelConfig::qwen4_35b_a3b();
    serve::telemetry::Snapshot tel{};

    for (const test::GpuProfile& gp : test::make_gpu_profiles()) {
        mem::Profile dense_prof = mem::pick(gp.facts, mem::Preset::auto_pick, {}, dense_cfg);
        SEPPIA_TEST_CHECK(!dense_prof.precision.is_moe);
        dense_prof.precision.dense = weights::QuantFormat::q5_k;
        dense_prof.precision.w13_expert = weights::QuantFormat::nvfp4;
        dense_prof.precision.w2_expert = weights::QuantFormat::nvfp4;

        LiveStats st{};
        st.model_id = "dense-model";
        st.kv_format = dense_prof.precision.kv;
        st.precision_name = mem::describe(dense_prof.precision);
        st.dense_summary = "L0-51:q5_k,head:q6_k,embed:q5_k";

        const Json dense_json = serve::stats_json(st, engine::SchedulerStats{}, &tel);
        const std::string dense_prec = dense_json.at("precision").get<std::string>();
        SEPPIA_TEST_CHECK(dense_prec.find("dense=q5_k") != std::string::npos);
        SEPPIA_TEST_CHECK(dense_prec.find("expert=") == std::string::npos);
        SEPPIA_TEST_CHECK(dense_prec.find("[sm120a]") == std::string::npos);

        mem::Profile moe_prof = mem::pick(gp.facts, mem::Preset::auto_pick, {}, moe_cfg);
        SEPPIA_TEST_CHECK(moe_prof.precision.is_moe);
        moe_prof.precision.w13_expert = weights::QuantFormat::q4_k;
        moe_prof.precision.w2_expert = weights::QuantFormat::q6_k;

        st.model_id = "qwen4-35b-a3b";
        st.kv_format = moe_prof.precision.kv;
        st.precision_name = mem::describe(moe_prof.precision);

        const Json moe_json = serve::stats_json(st, engine::SchedulerStats{}, &tel);
        const std::string moe_prec = moe_json.at("precision").get<std::string>();
        SEPPIA_TEST_CHECK(moe_prec.find("expert=q4_k/q6_k") != std::string::npos);
        SEPPIA_TEST_EQ(moe_prec.find("[sm120a]") != std::string::npos,
                       gp.facts.has_block_scaled_mma);
    }
}

void test_stats_json_live_and_last_spec_draft_k() {
    serve::telemetry::Snapshot tel{};

    LiveStats active{};
    active.model_id = "spec-model";
    active.drafter = spec::Kind::dflash2;
    active.live_decode_tok_s = 142.5;
    active.live_spec_draft_k = 15;
    active.live_spec_tokens_per_round = 3.5;
    active.last_request.spec_rounds = 3;
    active.last_request.spec_draft_tokens = 12;
    active.last_request.spec_accepted_tokens = 9;
    const Json j_active = serve::stats_json(active, engine::SchedulerStats{1, 0}, &tel);
    SEPPIA_TEST_EQ(j_active.at("live").at("spec_draft_k").get<int>(), 15);
    SEPPIA_TEST_CHECK(
        std::abs(j_active.at("live").at("spec_tokens_per_round").get<double>() - 3.5) < 1e-9);
    SEPPIA_TEST_EQ(j_active.at("last_request").at("spec_draft_tokens").get<int>(), 12);
    SEPPIA_TEST_CHECK(
        std::abs(j_active.at("last_request").at("spec_draft_tokens_per_round").get<double>() -
                 4.0) < 1e-9);
    SEPPIA_TEST_CHECK(
        std::abs(j_active.at("last_request").at("spec_tokens_per_round").get<double>() - 4.0) <
        1e-9);

    LiveStats zero_rounds{};
    zero_rounds.model_id = "spec-model";
    zero_rounds.drafter = spec::Kind::dflash2;
    zero_rounds.live_decode_tok_s = 90.0;
    zero_rounds.live_spec_draft_k = 0;
    zero_rounds.live_spec_tokens_per_round = 0.0;
    zero_rounds.last_request.spec_rounds = 0;
    zero_rounds.last_request.spec_draft_tokens = 7;
    zero_rounds.last_request.spec_accepted_tokens = 5;
    const Json j_zero = serve::stats_json(zero_rounds, engine::SchedulerStats{1, 0}, &tel);
    SEPPIA_TEST_EQ(j_zero.at("live").at("spec_draft_k").get<int>(), 0);
    SEPPIA_TEST_EQ(j_zero.at("live").at("spec_tokens_per_round").get<double>(), 0.0);
    SEPPIA_TEST_EQ(j_zero.at("last_request").at("spec_draft_tokens").get<int>(), 7);
    SEPPIA_TEST_EQ(j_zero.at("last_request").at("spec_draft_tokens_per_round").get<double>(), 0.0);
    SEPPIA_TEST_EQ(j_zero.at("last_request").at("spec_tokens_per_round").get<double>(), 0.0);
}

}  // namespace

int main() {
    return seppia::test::run("serve_stats_history", [] {
        test_finish_reason_precedence_186();
        test_throttle_mask_decode_and_stats_json_186();
        test_stats_history_ring_and_histograms();
        test_public_hud_and_history_endpoints();
        test_f4d_history_uaf_and_multi_server_log_sink_registry();
        test_status_json_dense_vs_moe_precision();
        test_stats_json_live_and_last_spec_draft_k();
    });
}
