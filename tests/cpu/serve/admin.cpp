#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "contract_runtime.h"
#include "lora/lora.h"
#include "qwen4_chat_fixture.h"
#include "serve/admin.h"
#include "serve/auth.h"
#include "serve/chat.h"
#include "serve/http.h"
#include "serve/router.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

void write_minimal_safetensors(const std::filesystem::path& p) {
    const std::string hdr = R"({"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})";
    const uint64_t len = static_cast<uint64_t>(hdr.size());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&len), sizeof(len));
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    const char zeros[2] = {0, 0};
    f.write(zeros, 2);
}

void test_rate_limiter_deterministic_clock() {
    int64_t now_ms = 1000;
    serve::RateLimit rl(2, 100);
    SEPPIA_TEST_CHECK(rl.try_admit(40, now_ms).allowed);
    SEPPIA_TEST_CHECK(rl.try_admit(40, now_ms).allowed);
    const auto rej_rpm = rl.try_admit(10, now_ms);
    SEPPIA_TEST_CHECK(!rej_rpm.allowed);
    SEPPIA_TEST_CHECK(rej_rpm.retry_after_s >= 1);

    now_ms += 60000;
    SEPPIA_TEST_CHECK(rl.try_admit(90, now_ms).allowed);
    const auto rej_tpm = rl.try_admit(20, now_ms);
    SEPPIA_TEST_CHECK(!rej_tpm.allowed);
}

void test_lora_path_jail_security() {
    const auto root = std::filesystem::temp_directory_path() / "seppia_lora_jail_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "valid_dir");
    write_minimal_safetensors(root / "good.safetensors");
    write_minimal_safetensors(root / "valid_dir" / "adapter_model.safetensors");
    {
        std::ofstream bad(root / "corrupt.safetensors", std::ios::binary | std::ios::trunc);
        bad << "not-a-safetensors";
    }
    const auto outside = std::filesystem::temp_directory_path() / "seppia_lora_outside.safetensors";
    write_minimal_safetensors(outside);

    const auto canon_root = std::filesystem::weakly_canonical(root);
    std::filesystem::path out;
    int status = 0;
    std::string err;

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path({}, "good.safetensors", out, status, err));
    SEPPIA_TEST_EQ(status, 403);

    SEPPIA_TEST_CHECK(serve::resolve_lora_path(canon_root, "good.safetensors", out, status, err));
    SEPPIA_TEST_CHECK(serve::resolve_lora_path(canon_root, "valid_dir", out, status, err));

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path(canon_root, "../seppia_lora_outside.safetensors",
                                                out, status, err));
    SEPPIA_TEST_EQ(status, 403);

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path(canon_root, outside.string(), out, status, err));
    SEPPIA_TEST_EQ(status, 403);

    SEPPIA_TEST_CHECK(!serve::resolve_lora_path(canon_root, "corrupt.safetensors", out, status, err));
    SEPPIA_TEST_EQ(status, 400);

    std::filesystem::remove_all(root);
    std::filesystem::remove(outside);
}

void test_admin_auth_cors_csrf_body_cap_and_controls() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const auto lora_root = std::filesystem::temp_directory_path() / "seppia_admin_lora_test";
    std::filesystem::remove_all(lora_root);
    std::filesystem::create_directories(lora_root);
    write_minimal_safetensors(lora_root / "a1.safetensors");

    std::atomic<int> reload_count{0};
    serve::ModelSpec spec;
    spec.id = "admin-m1";
    spec.device_indices = {0};
    spec.max_model_len = 4096;

    auto make_loaded = [&](const serve::ModelSpec& s) -> serve::LoadedModel {
        ++reload_count;
        test::ContractConfig cfg = test::make_reply_cfg(s.id, fmt, "</think>hello stop_here world<|im_end|>");
        cfg.supports_ram_park = true;
        return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
    };

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.max_queue_per_model = 8;
    serve::ModelRouter router({spec}, ropts, make_loaded);
    SEPPIA_TEST_CHECK(router.load("admin-m1").ok());

    serve::ServerOptions opts;
    opts.model_id = "admin-m1";
    opts.api_key = "public-key-1";
    opts.admin_api_key = "admin-key-9";
    opts.cors_origin = "*";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;
    opts.lora_dir = lora_root;
    opts.stats_history_capacity = 32;
    opts.stats_history_interval_ms = 50;

    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    SEPPIA_TEST_CHECK(server.admin_port() > 0 && server.admin_port() != server.port());

    httplib::Client pub("127.0.0.1", server.port());
    httplib::Client adm("127.0.0.1", server.admin_port());
    pub.set_read_timeout(5, 0);
    adm.set_read_timeout(5, 0);
    const httplib::Headers pub_hdr{{"Authorization", "Bearer public-key-1"}};
    const httplib::Headers adm_hdr{{"X-Admin-Key", "admin-key-9"}};

    (void)test::get_raw(pub, "/admin/limits", 404, adm_hdr);
    (void)test::get_raw(pub, "/v1/logs", 404, pub_hdr);
    (void)test::get_raw(adm, "/v1/stats", 401);
    (void)test::get_raw(adm, "/v1/stats", 401, pub_hdr);
    (void)test::get_raw(adm, "/v1/stats?admin_key=admin-key-9", 401, adm_hdr);
    (void)test::get_raw(adm, "/v1/stats?api_key=admin-key-9", 401, adm_hdr);

    const auto adm_html = test::get_raw(adm, "/admin?lang=ja", 200);
    SEPPIA_TEST_CHECK(adm_html.body.find("\"locale\":\"ja\"") != std::string::npos);
    SEPPIA_TEST_CHECK(adm_html.get_header_value("Access-Control-Allow-Origin").empty());
    for (const char* needle : {"view-memory", "mem-ledger", "layer-grid", "renderMem", "synthMap",
                               "slots_used"}) {
        SEPPIA_TEST_CHECK(adm_html.body.find(needle) != std::string::npos);
    }
    SEPPIA_TEST_CHECK(adm_html.body.find("pk.host.entries") == std::string::npos);
    SEPPIA_TEST_CHECK(adm_html.body.find("pk.disk.entries") == std::string::npos);

    const auto st = test::get_raw(adm, "/v1/stats", 200, adm_hdr);
    SEPPIA_TEST_CHECK(st.get_header_value("Access-Control-Allow-Origin").empty());

    const httplib::Headers evil_csrf{{"X-Admin-Key", "admin-key-9"},
                                     {"Origin", "https://evil.example"}};
    (void)test::post_raw(adm, "/admin/cache/flush", R"({"tier":"all"})", 403, evil_csrf);

    const std::string big_body(serve::k_admin_route_max_body_bytes + 32, 'x');
    (void)test::post_raw(adm, "/admin/cache/flush", big_body, 413, adm_hdr);

    (void)test::post_raw(adm, "/admin/cache/flush", R"({"tier":"bogus"})", 400, adm_hdr);
    const auto fl = test::post_json(adm, "/admin/cache/flush", {{"tier", "l1_vram"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(fl.at("status").get<std::string>(), std::string("ok"));

    const auto lim0 = test::get_json(adm, "/admin/limits", 200, adm_hdr);
    SEPPIA_TEST_EQ(lim0.at("rpm_limit").get<int>(), 0);

    const auto bad_lim = adm.Patch("/admin/limits", adm_hdr, R"({"max_queue":-1})", "application/json");
    SEPPIA_TEST_CHECK(bad_lim != nullptr && bad_lim->status == 400);

    const auto ok_lim = adm.Patch("/admin/limits", adm_hdr,
                                  R"({"max_queue":12,"max_connections":512,"rpm_limit":1,"tpm_limit":100000})",
                                  "application/json");
    SEPPIA_TEST_CHECK(ok_lim != nullptr && ok_lim->status == 200);
    const Json lim1 = Json::parse(ok_lim->body);
    SEPPIA_TEST_EQ(lim1.at("max_queue").get<int>(), 12);
    SEPPIA_TEST_EQ(lim1.at("rpm_limit").get<int>(), 1);

    const auto first_chat = test::post_json(
        pub, "/v1/chat/completions",
        test::chat_req("admin-m1", "hi", {{"stop", Json::array({"stop_here"})}}), 200, pub_hdr);
    SEPPIA_TEST_EQ(first_chat.at("choices")[0].at("finish_reason").get<std::string>(),
                   std::string("stop"));

    const auto rl429 = test::post_raw(pub, "/v1/chat/completions",
                                      test::chat_req("admin-m1", "second").dump(), 429, pub_hdr);
    SEPPIA_TEST_CHECK(!rl429.get_header_value("Retry-After").empty());

    const auto clear_rl = adm.Patch("/admin/limits", adm_hdr, R"({"rpm_limit":0,"tpm_limit":0})",
                                    "application/json");
    SEPPIA_TEST_CHECK(clear_rl != nullptr && clear_rl->status == 200);

    const auto dr = test::post_json(adm, "/admin/drain", {{"wait", true}, {"timeout_s", 1.0}}, 200,
                                    adm_hdr);
    SEPPIA_TEST_EQ(dr.at("phase").get<std::string>(), std::string("draining"));
    SEPPIA_TEST_CHECK(!dr.at("timed_out").get<bool>());
    const auto prom_dr = test::get_raw(adm, "/metrics", 200, adm_hdr);
    SEPPIA_TEST_CHECK(prom_dr.body.find("seppia_server_draining 1") != std::string::npos);

    const auto resm = test::post_json(adm, "/admin/resume", Json::object(), 200, adm_hdr);
    SEPPIA_TEST_EQ(resm.at("phase").get<std::string>(), std::string("ready"));
    const auto prom_ok = test::get_raw(adm, "/metrics", 200, adm_hdr);
    SEPPIA_TEST_CHECK(prom_ok.body.find("seppia_server_draining 0") != std::string::npos);

    const auto mlist = test::get_json(adm, "/v1/models", 200, adm_hdr);
    SEPPIA_TEST_EQ(mlist.at("data").size(), std::size_t{1});

    const auto lload = test::post_json(
        adm, "/admin/lora/load",
        {{"adapter_id", "a1"}, {"path", "a1.safetensors"}, {"strength", 0.5}}, 200, adm_hdr);
    SEPPIA_TEST_CHECK(lload.at("status").get<std::string>() == "ok");
    const auto lunload = test::post_json(
        adm, "/admin/lora/unload", {{"adapter_id", "a1"}}, 200, adm_hdr);
    SEPPIA_TEST_CHECK(lunload.at("status").get<std::string>() == "ok");

    const auto ev = test::get_raw(adm, "/admin/events?n=1", 200, adm_hdr);
    SEPPIA_TEST_CHECK(ev.body.find("event: ") != std::string::npos);

    server.stop();
    std::filesystem::remove_all(lora_root);
}

void test_admin_cancel_inflight_sync_and_sse() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::mutex mu;
    std::condition_variable cv;
    bool in_gen = false;

    test::ContractConfig cfg;
    cfg.model_id = "cancel-m1";
    cfg.max_ctx_tokens = 4096;
    cfg.token_delay_s = 0.002;
    cfg.responder = [&](const Prompt&) {
        {
            std::lock_guard lk(mu);
            in_gen = true;
        }
        cv.notify_all();
        std::string rep = "</think>";
        for (int i = 0; i < 400; ++i) rep += " tok";
        rep += "<|im_end|>";
        return fmt.tokenizer().encode(rep, true);
    };

    serve::ServerOptions opts;
    opts.model_id = "cancel-m1";
    opts.admin_api_key = "adm-cancel";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;

    test::ContractEngine eng(std::move(cfg));
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client adm("127.0.0.1", server.admin_port());
    adm.set_read_timeout(5, 0);
    const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-cancel"}};

    std::atomic<int> sync_status{0};
    std::string sync_body;
    std::thread sync_req([&] {
        httplib::Client c("127.0.0.1", server.port());
        c.set_read_timeout(5, 0);
        const auto r = c.Post("/v1/chat/completions",
                              test::chat_req("cancel-m1", "hold").dump(), "application/json");
        if (r) {
            sync_status.store(r->status, std::memory_order_release);
            sync_body = r->body;
        }
    });

    {
        std::unique_lock lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_gen; }));
    }

    std::string active_id;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (active_id.empty() && std::chrono::steady_clock::now() < deadline) {
        const auto reqs = test::get_json(adm, "/admin/requests", 200, adm_hdr);
        if (!reqs.at("requests").empty()) {
            active_id = reqs.at("requests")[0].at("job_id").get<std::string>();
        } else {
            std::this_thread::yield();
        }
    }
    if (active_id.empty()) {
        server.stop();
        sync_req.join();
    }
    SEPPIA_TEST_CHECK(!active_id.empty());

    const auto cancel_res =
        test::post_json(adm, "/admin/requests/" + active_id + "/cancel", Json::object(), 200,
                        adm_hdr);
    SEPPIA_TEST_EQ(cancel_res.at("status").get<std::string>(), std::string("cancelled"));
    sync_req.join();

    SEPPIA_TEST_EQ(sync_status.load(std::memory_order_acquire), 503);
    const Json err_json = Json::parse(sync_body);
    SEPPIA_TEST_EQ(err_json.at("error").at("code").get<std::string>(),
                   std::string("request_cancelled"));

    const auto prom = test::get_raw(adm, "/metrics", 200, adm_hdr);
    SEPPIA_TEST_CHECK(prom.body.find("seppia_requests_cancelled_total{model=\"cancel-m1\",source=\"admin\"} 1") !=
                      std::string::npos);

    const auto park_ok =
        test::post_json(adm, "/admin/cache/park", Json{{"model", "cancel-m1"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(park_ok.at("status").get<std::string>(), std::string("ok"));
    SEPPIA_TEST_EQ(park_ok.at("model").get<std::string>(), std::string("cancel-m1"));
    SEPPIA_TEST_CHECK(park_ok.contains("parked"));

    const auto park_bad =
        test::post_json(adm, "/admin/cache/park", Json{{"model", "no-such-model"}}, 404, adm_hdr);
    SEPPIA_TEST_CHECK(park_bad.contains("error"));

    server.stop();
}

std::string raw_exchange(int port, std::string_view wire) {
    test::OwnedSocket sock(test::connect_raw(port));
    test::send_all(sock.fd, wire);
    std::string resp;
    char buf[1024];
    for (;;) {
        const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    return resp;
}

int status_code_of(std::string_view resp) {
    const std::size_t sp = resp.find(' ');
    if (sp == std::string_view::npos || sp + 4 > resp.size()) return 0;
    return std::atoi(std::string(resp.substr(sp + 1, 3)).c_str());
}

void test_admin_host_zdr_count_tokens_and_tenant_isolation() {
    SEPPIA_TEST_CHECK(serve::is_loopback_host_header("127.0.0.1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host_header("127.0.0.1:8080"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host_header("localhost:9001"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host_header("[::1]:8080"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host_header("localhost.evil.com"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host_header("127.0.0.1.nip.io"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host_header("evil.com/x"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host_header("[::1]:"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host_header("localhost:999999"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host_header("127.0.0.1:0"));

    const tier::TenantKey tk1 =
        serve::derive_tenant_key("shared-ns", "key-alpha", tier::CacheIsolation::tenant);
    const tier::TenantKey tk2 =
        serve::derive_tenant_key("shared-ns", "key-beta", tier::CacheIsolation::tenant);
    SEPPIA_TEST_CHECK(tk1.parkable && tk2.parkable && tk1.ns != 0 && tk2.ns != 0 &&
                      tk1.ns != tk2.ns);
    SEPPIA_TEST_CHECK(
        tk1 == serve::derive_tenant_key("shared-ns", "key-alpha", tier::CacheIsolation::tenant));

    const tier::TenantKey anon1 = serve::derive_tenant_key("", "", tier::CacheIsolation::tenant);
    const tier::TenantKey anon2 = serve::derive_tenant_key("", "", tier::CacheIsolation::tenant);
    SEPPIA_TEST_CHECK(!anon1.parkable && anon1.ns == 0);
    SEPPIA_TEST_CHECK(!anon2.parkable && anon2.ns == 0);

    const tier::TenantKey off_tk =
        serve::derive_tenant_key("shared-ns", "key-alpha", tier::CacheIsolation::off);
    SEPPIA_TEST_CHECK(!off_tk.parkable && off_tk.ns == 0);

    const tier::TenantKey glob_def =
        serve::derive_tenant_key("", "key-alpha", tier::CacheIsolation::global);
    SEPPIA_TEST_CHECK(glob_def.parkable && glob_def.ns == 0);
    const tier::TenantKey glob_hdr =
        serve::derive_tenant_key("ns-a", "key-alpha", tier::CacheIsolation::global);
    SEPPIA_TEST_CHECK(glob_hdr.parkable && glob_hdr.ns != 0);

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::string canary = "ZDR_CANARY_987654";

    {
        test::ContractConfig cfg = test::make_reply_cfg("zdr-m1", fmt, "</think>ok<|im_end|>");
        serve::ServerOptions opts;
        opts.model_id = "zdr-m1";
        opts.api_key = "pub-secret";
        opts.admin_api_key = "adm-secret";
        opts.separate_admin_listener = true;
        opts.admin_host = "127.0.0.1";
        opts.admin_port = 0;
        opts.zdr = true;
        test::TestServer ts(std::move(cfg), fmt, opts);
        const int admin_port = ts.server.admin_port();
        const int pub_port = ts.server.port();

        for (const std::string& good_host :
             {"127.0.0.1:" + std::to_string(admin_port), "localhost:" + std::to_string(admin_port),
              "[::1]:" + std::to_string(admin_port)}) {
            const std::string req = "GET /admin/requests HTTP/1.1\r\nHost: " + good_host +
                                    "\r\nX-Admin-Key: adm-secret\r\nConnection: close\r\n\r\n";
            SEPPIA_TEST_EQ(status_code_of(raw_exchange(admin_port, req)), 200);
        }
        for (const char* bad_host :
             {"localhost.evil.com", "127.0.0.1.nip.io", "evil.com/x", "[::1]:",
              "localhost:999999", "127.0.0.1:0"}) {
            const std::string req = std::string("GET /admin/requests HTTP/1.1\r\nHost: ") +
                                    bad_host +
                                    "\r\nX-Admin-Key: adm-secret\r\nConnection: close\r\n\r\n";
            SEPPIA_TEST_EQ(status_code_of(raw_exchange(admin_port, req)), 403);
        }

        const auto q_api = ts.cli.Get("/v1/models?api_key=pub-secret");
        SEPPIA_TEST_CHECK(q_api && q_api->status == 401);
        const auto q_key = ts.cli.Get("/v1/models?key=pub-secret");
        SEPPIA_TEST_CHECK(q_key && q_key->status == 401);

        const httplib::Headers pub_hdr{{"Authorization", "Bearer pub-secret"}};
        const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-secret"}};
        (void)test::post_json(ts.cli, "/v1/chat/completions",
                              test::chat_req("zdr-m1", "prompt " + canary), 200, pub_hdr);

        httplib::Client adm("127.0.0.1", admin_port);
        adm.set_read_timeout(5, 0);
        const auto hist = test::get_json(adm, "/v1/stats/history", 200, adm_hdr);
        SEPPIA_TEST_CHECK(hist.at("recent_requests").empty());
        SEPPIA_TEST_CHECK(hist.dump().find(canary) == std::string::npos);
        SEPPIA_TEST_CHECK(hist.at("minmax").at("cold").at("count").get<uint64_t>() >= 1u);

        const std::string bad_req =
            "GET /bad\"quote\tpath HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: nope\r\n"
            "Connection: close\r\n\r\n";
        const std::string err_resp = raw_exchange(pub_port, bad_req);
        const std::size_t body_pos = err_resp.find("\r\n\r\n");
        SEPPIA_TEST_CHECK(body_pos != std::string::npos);
        const Json parsed_err = Json::parse(err_resp.substr(body_pos + 4));
        SEPPIA_TEST_CHECK(parsed_err.contains("error"));
    }

    {
        test::ContractConfig cfg = test::make_reply_cfg("ct-rl", fmt, "</think>ok<|im_end|>");
        serve::ServerOptions opts;
        opts.model_id = "ct-rl";
        opts.rpm_limit = 1;
        test::TestServer ts(std::move(cfg), fmt, opts);
        const std::string body =
            Json{{"model", "ct-rl"},
                 {"messages", Json::array({{{"role", "user"}, {"content", "count me"}}})}}
                .dump();
        const auto r1 = ts.cli.Post("/v1/messages/count_tokens", body, "application/json");
        const auto r2 = ts.cli.Post("/v1/messages/count_tokens", body, "application/json");
        SEPPIA_TEST_CHECK(r1 && r1->status == 200);
        SEPPIA_TEST_CHECK(r2 && r2->status == 429);
        SEPPIA_TEST_CHECK(!r2->get_header_value("Retry-After").empty());
    }

    {
        serve::StatsHistory sh(16, 50, /*zdr=*/true);
        serve::RequestRecord rec{};
        rec.job_id = "job-zdr";
        rec.model = "zdr-m1";
        rec.prompt_tokens = 12;
        sh.record_request(rec);
        const Json hj = sh.history_json();
        SEPPIA_TEST_CHECK(hj.at("recent_requests").empty());
        SEPPIA_TEST_EQ(hj.at("minmax").at("cold").at("count").get<uint64_t>(), uint64_t{1});
    }

    {
        std::atomic<int> sink_calls{0};
        log::clear_recent();
        log::set_format(log::Format::json);
        log::set_zdr(true);
        perf::set_sink([&](const perf::Summary&) { sink_calls.fetch_add(1, std::memory_order_relaxed); });
        perf::Summary sum{};
        sum.prompt_tokens = 10;
        sum.generated_tokens = 5;
        perf::state().emit(sum);
        perf::set_sink({});
        log::set_zdr(false);
        log::set_format(log::Format::text);
        SEPPIA_TEST_EQ(sink_calls.load(), 1);
        SEPPIA_TEST_CHECK(log::recent(16).empty());
    }
}

void write_minimal_gguf(const std::filesystem::path& p) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    const char magic[4] = {'G', 'G', 'U', 'F'};
    const uint32_t version = 3;
    const uint64_t zero = 0;
    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(&version), sizeof(version));
    f.write(reinterpret_cast<const char*>(&zero), sizeof(zero));
    f.write(reinterpret_cast<const char*>(&zero), sizeof(zero));
}

void test_wave_r4_two_phase_rl_gguf_lora_concurrency_cache_409_and_max_batch() {
    {
        int64_t now_ms = 1000;
        serve::RateLimit rl(2, 50);
        const auto rpm1 = rl.try_admit_rpm(now_ms);
        SEPPIA_TEST_EQ(rpm1.status, serve::LimitStatus::ok);
        const auto tpm1 = rl.try_admit_tpm(20, now_ms);
        SEPPIA_TEST_EQ(tpm1.status, serve::LimitStatus::ok);

        const auto rpm2 = rl.try_admit_rpm(now_ms);
        SEPPIA_TEST_EQ(rpm2.status, serve::LimitStatus::ok);
        const auto tpm_too_big = rl.try_admit_tpm(60, now_ms);
        SEPPIA_TEST_EQ(tpm_too_big.status, serve::LimitStatus::exceeds_tpm_limit);

        const auto rpm3 = rl.try_admit_rpm(now_ms);
        SEPPIA_TEST_EQ(rpm3.status, serve::LimitStatus::rate_limited);
    }

    const auto lora_root = std::filesystem::temp_directory_path() / "seppia_r4_lora_test";
    std::filesystem::remove_all(lora_root);
    std::filesystem::create_directories(lora_root);
    write_minimal_gguf(lora_root / "good.gguf");
    write_minimal_safetensors(lora_root / "good.safetensors");
    {
        std::ofstream bad(lora_root / "bad.gguf", std::ios::binary | std::ios::trunc);
        bad << "NOT_GGUF_HEADER_AT_ALL";
    }
    const auto canon_root = std::filesystem::weakly_canonical(lora_root);
    std::filesystem::path resolved;
    int st_code = 0;
    std::string err;
    SEPPIA_TEST_CHECK(serve::resolve_lora_path(canon_root, "good.gguf", resolved, st_code, err));
    SEPPIA_TEST_CHECK(!serve::resolve_lora_path(canon_root, "bad.gguf", resolved, st_code, err));
    SEPPIA_TEST_EQ(st_code, 400);

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ModelSpec spec_a;
    spec_a.id = "r4-a";
    spec_a.device_indices = {0};
    spec_a.max_model_len = 4096;
    serve::ModelSpec spec_b;
    spec_b.id = "r4-b";
    spec_b.device_indices = {0};
    spec_b.max_model_len = 4096;

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.queue_timeout_s = 5.0;
    serve::ModelRouter router({spec_a, spec_b}, ropts, [&](const serve::ModelSpec& s) {
        test::ContractConfig cfg = test::make_reply_cfg(s.id, fmt, "</think>ok<|im_end|>");
        cfg.supports_ram_park = true;
        return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
    });
    SEPPIA_TEST_CHECK(router.load("r4-a").ok());

    serve::ServerOptions opts;
    opts.admin_api_key = "adm-r4-key";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;
    opts.lora_dir = lora_root;
    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client pub("127.0.0.1", server.port());
    httplib::Client adm("127.0.0.1", server.admin_port());
    pub.set_read_timeout(5, 0);
    adm.set_read_timeout(5, 0);
    const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-r4-key"}};

    const auto lim_tpm =
        adm.Patch("/admin/limits", adm_hdr, R"({"rpm_limit":10,"tpm_limit":2})", "application/json");
    SEPPIA_TEST_CHECK(lim_tpm != nullptr && lim_tpm->status == 200);
    const auto tpm_400 = test::post_raw(
        pub, "/v1/chat/completions",
        test::chat_req("r4-a", "this prompt definitely exceeds two tokens in length").dump(), 400);
    SEPPIA_TEST_CHECK(tpm_400.body.find("tpm_limit") != std::string::npos);
    const auto lim_reset = adm.Patch("/admin/limits", adm_hdr, R"({"rpm_limit":0,"tpm_limit":0})",
                                     "application/json");
    SEPPIA_TEST_CHECK(lim_reset != nullptr && lim_reset->status == 200);

    (void)test::post_raw(pub, "/v1/chat/completions", R"({"model":"r4-b","messages":"bad"})", 400);
    SEPPIA_TEST_CHECK(router.is_ready("r4-a"));
    SEPPIA_TEST_CHECK(!router.is_ready("r4-b"));

    const auto lim_rpm1 =
        adm.Patch("/admin/limits", adm_hdr, R"({"rpm_limit":1,"tpm_limit":0})", "application/json");
    SEPPIA_TEST_CHECK(lim_rpm1 != nullptr && lim_rpm1->status == 200);
    (void)test::post_json(pub, "/v1/chat/completions", test::chat_req("r4-a", "hi"), 200);
    (void)test::post_raw(pub, "/v1/chat/completions", test::chat_req("r4-b", "hi").dump(), 429);
    SEPPIA_TEST_CHECK(router.is_ready("r4-a"));
    SEPPIA_TEST_CHECK(!router.is_ready("r4-b"));
    const auto lim_rpm0 =
        adm.Patch("/admin/limits", adm_hdr, R"({"rpm_limit":0,"tpm_limit":0})", "application/json");
    SEPPIA_TEST_CHECK(lim_rpm0 != nullptr && lim_rpm0->status == 200);

    std::atomic<uint8_t> pre_cancelled{static_cast<uint8_t>(CancelReason::client_disconnect)};
    const auto cancelled_acq = router.acquire("r4-b", CancelToken{&pre_cancelled});
    SEPPIA_TEST_CHECK(!cancelled_acq.status.ok());
    SEPPIA_TEST_CHECK(router.is_ready("r4-a"));
    SEPPIA_TEST_CHECK(!router.is_ready("r4-b"));

    (void)test::post_raw(adm, "/admin/cache/flush", R"({"model":"r4-b","tier":"l1_vram"})", 409,
                         adm_hdr);
    (void)test::post_raw(adm, "/admin/cache/park", R"({"model":"r4-b"})", 409, adm_hdr);

    const auto load_gguf = test::post_json(
        adm, "/admin/lora/load",
        {{"model", "r4-a"}, {"adapter_id", "g1"}, {"path", "good.gguf"}, {"strength", 0.5}}, 200,
        adm_hdr);
    SEPPIA_TEST_EQ(load_gguf.at("status").get<std::string>(), std::string("ok"));
    const auto unload_gguf = test::post_json(
        adm, "/admin/lora/unload", {{"model", "r4-a"}, {"adapter_id", "g1"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(unload_gguf.at("status").get<std::string>(), std::string("ok"));

    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> unexpected_errors{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            httplib::Client cli("127.0.0.1", server.admin_port());
            cli.set_read_timeout(5, 0);
            gate.arrive_and_wait();
            const std::string aid = "a" + std::to_string(t % 4);
            const auto r1 = cli.Post(
                "/admin/lora/load", adm_hdr,
                Json{{"model", "r4-a"}, {"adapter_id", aid}, {"path", "good.safetensors"}}.dump(),
                "application/json");
            if (!r1 || (r1->status != 200 && r1->status != 409 && r1->status != 503)) {
                unexpected_errors.fetch_add(1, std::memory_order_acq_rel);
            }
            const auto r2 = cli.Post(
                "/admin/lora/unload", adm_hdr,
                Json{{"model", "r4-a"}, {"adapter_id", aid}}.dump(), "application/json");
            if (!r2 || (r2->status != 200 && r2->status != 404 && r2->status != 409)) {
                unexpected_errors.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    }
    for (auto& th : workers) th.join();
    SEPPIA_TEST_EQ(unexpected_errors.load(std::memory_order_acquire), 0);

    const auto lim_mb = adm.Patch("/admin/limits", adm_hdr, R"({"max_batch":1})", "application/json");
    SEPPIA_TEST_CHECK(lim_mb != nullptr && lim_mb->status == 200);
    SEPPIA_TEST_EQ(Json::parse(lim_mb->body).at("max_batch").get<int>(), 1);

    server.stop();
    std::filesystem::remove_all(lora_root);
}

void test_f4d_admin_lora_jail_sigterm_fast_cancel_zdr_and_bias_verify() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const auto lora_root =
        std::filesystem::temp_directory_path() / "seppia_f4d_admin_lora_torture";
    const auto outside_cfg =
        std::filesystem::temp_directory_path() / "seppia_f4d_outside_secret.json";
    std::filesystem::remove_all(lora_root);
    std::filesystem::remove(outside_cfg);
    std::filesystem::create_directories(lora_root / "peft_sym");
    write_minimal_safetensors(lora_root / "a1.safetensors");
    write_minimal_safetensors(lora_root / "a2.safetensors");
    write_minimal_safetensors(lora_root / "a3.safetensors");
    write_minimal_safetensors(lora_root / "a4.safetensors");
    write_minimal_safetensors(lora_root / "a5.safetensors");
    write_minimal_safetensors(lora_root / "peft_sym" / "adapter_model.safetensors");
    {
        std::ofstream out(outside_cfg, std::ios::binary | std::ios::trunc);
        out << R"({"lora_alpha":16})";
    }

    // C05-06: symlinked adapter_config.json escaping --lora-dir MUST be rejected with 403.
    {
        std::error_code ec;
        std::filesystem::create_symlink(outside_cfg, lora_root / "peft_sym" / "adapter_config.json",
                                        ec);
        if (!ec) {
            const auto canon_root = std::filesystem::canonical(lora_root);
            std::filesystem::path resolved;
            int st = 0;
            std::string err;
            SEPPIA_TEST_CHECK(
                !serve::resolve_lora_path(canon_root, "peft_sym", resolved, st, err));
            SEPPIA_TEST_EQ(st, 403);
        }
    }

    // C05-06: 5th stacked adapter rejected with 400 BEFORE draining live slot,
    // and ZDR sanitizes load_failed details (no host paths leaked).
    {
        std::atomic<int> reload_count{0};
        std::atomic<bool> fail_next_load{false};
        serve::ModelSpec spec;
        spec.id = "f4d-lora-m";
        spec.device_indices = {0};
        spec.max_model_len = 4096;
        serve::RouterOptions ropts;
        ropts.max_loaded_models = 1;
        serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) -> serve::LoadedModel {
            const int n = reload_count.fetch_add(1, std::memory_order_acq_rel);
            if (n > 0 && fail_next_load.load(std::memory_order_acquire)) {
                throw std::runtime_error("/secret/host/path/adapter.safetensors: boom");
            }
            test::ContractConfig cfg = test::make_reply_cfg(s.id, fmt, "</think>ok<|im_end|>");
            return {std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
        });
        SEPPIA_TEST_CHECK(router.load("f4d-lora-m").ok());

        serve::ServerOptions sopts;
        sopts.model_id = "f4d-lora-m";
        sopts.separate_admin_listener = true;
        sopts.admin_host = "127.0.0.1";
        sopts.admin_api_key = "k-adm";
        sopts.lora_dir = lora_root;
        sopts.zdr = true;
        serve::Server server(router, sopts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        httplib::Client adm("127.0.0.1", server.admin_port());
        adm.set_read_timeout(5, 0);
        const httplib::Headers adm_hdr = {{"X-Admin-Key", "k-adm"}};

        for (int i = 1; i <= 4; ++i) {
            const auto r = test::post_json(
                adm, "/admin/lora/load",
                {{"model", "f4d-lora-m"},
                 {"adapter_id", "l" + std::to_string(i)},
                 {"path", "a" + std::to_string(i) + ".safetensors"}},
                200, adm_hdr);
            SEPPIA_TEST_EQ(r.at("status").get<std::string>(), std::string("ok"));
        }
        const int reloads_at_4 = reload_count.load(std::memory_order_acquire);
        (void)test::post_raw(
            adm, "/admin/lora/load",
            Json{{"model", "f4d-lora-m"}, {"adapter_id", "l5"}, {"path", "a5.safetensors"}}.dump(),
            400, adm_hdr);
        SEPPIA_TEST_EQ(reload_count.load(std::memory_order_acquire), reloads_at_4);

        // Unload l4, then trigger ZDR-sanitized load_failed.
        (void)test::post_json(adm, "/admin/lora/unload",
                              {{"model", "f4d-lora-m"}, {"adapter_id", "l4"}}, 200, adm_hdr);
        fail_next_load.store(true, std::memory_order_release);
        const auto fail_res = test::post_raw(
            adm, "/admin/lora/load",
            Json{{"model", "f4d-lora-m"}, {"adapter_id", "l4"}, {"path", "a4.safetensors"}}.dump(),
            500, adm_hdr);
        SEPPIA_TEST_CHECK(fail_res.body.find("/secret/host/path") == std::string::npos);
        SEPPIA_TEST_CHECK(fail_res.body.find("boom") == std::string::npos);
        server.stop();
    }

    {
        std::promise<void> in_gen_p;
        auto in_gen_f = in_gen_p.get_future();
        std::atomic<bool> in_gen_set{false};

        class HoldingEngine final : public Engine {
          public:
            HoldingEngine(std::string id, std::function<void()> on_enter, bool throw_park = false)
                : id_(std::move(id)), on_enter_(std::move(on_enter)), throw_park_(throw_park) {}
            std::string_view model_id() const noexcept override { return id_; }
            int max_ctx_tokens() const noexcept override { return 4096; }
            bool has_vision() const noexcept override { return false; }
            LiveStats live_stats() const override { return LiveStats{.model_id = id_}; }
            std::size_t flush_kv_to_disk() override {
                if (throw_park_) throw std::runtime_error("disk full");
                return 0;
            }
            GenerateStats generate(const Prompt& p, int, const Sampling&, std::span<const int32_t>,
                                   TokenStream&, CancelToken cancel) override {
                if (on_enter_) on_enter_();
                const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!cancel.is_requested() && std::chrono::steady_clock::now() < dl) {
                    std::this_thread::yield();
                }
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(p.ids.size());
                st.finish = FinishReason::cancelled;
                return st;
            }

          private:
            std::string id_;
            std::function<void()> on_enter_;
            bool throw_park_ = false;
        };

        serve::ModelSpec spec;
        spec.id = "f4d-sigterm-m";
        spec.device_indices = {0};
        spec.max_model_len = 4096;
        serve::RouterOptions ropts;
        ropts.max_loaded_models = 1;
        serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) -> serve::LoadedModel {
            return {std::make_unique<HoldingEngine>(
                        s.id,
                        [&] {
                            if (!in_gen_set.exchange(true, std::memory_order_acq_rel)) {
                                in_gen_p.set_value();
                            }
                        },
                        true),
                    fmt};
        });
        SEPPIA_TEST_CHECK(router.load("f4d-sigterm-m").ok());

        serve::ServerOptions sopts;
        sopts.model_id = "f4d-sigterm-m";
        sopts.separate_admin_listener = true;
        sopts.admin_host = "127.0.0.1";
        sopts.admin_api_key = "k-adm";
        sopts.lora_dir = lora_root;
        sopts.http.parse_threads = 1;
        serve::Server server(router, sopts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        httplib::Client adm("127.0.0.1", server.admin_port());
        adm.set_read_timeout(5, 0);
        const httplib::Headers adm_hdr = {{"X-Admin-Key", "k-adm"}};

        // C07-04: Throwing flush_kv_to_disk in /admin/cache/park returns HTTP 500 (never hangs).
        (void)test::post_raw(adm, "/admin/cache/park", R"({"model":"f4d-sigterm-m"})", 500,
                             adm_hdr);

        // Start a public request holding a ModelPin.
        std::thread pub_req([&] {
            httplib::Client pub("127.0.0.1", server.port());
            pub.set_read_timeout(5, 0);
            (void)pub.Post(
                "/v1/chat/completions", {{"X-Request-Id", "req-hold-1"}},
                test::chat_req("f4d-sigterm-m", "hi", {{"stream", false}}).dump(),
                "application/json");
        });
        SEPPIA_TEST_CHECK(in_gen_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        // C07-08: /admin/cache/flush with timeout_s returns 409 and restores slot to ready.
        (void)test::post_raw(adm, "/admin/cache/flush",
                             R"({"model":"f4d-sigterm-m","timeout_s":0.03})", 409, adm_hdr);
        SEPPIA_TEST_CHECK(router.is_ready("f4d-sigterm-m"));

        // Saturate admin_server->parse_pool (1 thread) with a blocking /admin/lora/load.
        std::atomic<int> lora_status{0};
        std::thread lora_req([&] {
            httplib::Client adm2("127.0.0.1", server.admin_port());
            adm2.set_read_timeout(5, 0);
            const auto r = adm2.Post(
                "/admin/lora/load", adm_hdr,
                Json{{"model", "f4d-sigterm-m"}, {"adapter_id", "a1"}, {"path", "a1.safetensors"}}
                    .dump(),
                "application/json");
            if (r) lora_status.store(r->status, std::memory_order_release);
        });

        // Wait until slot transitions to draining (wait_slot_drained active on admin parse_pool).
        const auto wait_dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < wait_dl) {
            const auto snap = router.find("f4d-sigterm-m");
            if (snap && snap->phase == serve::ModelPhase::draining) break;
            std::this_thread::yield();
        }

        // Fast-path POST /admin/requests/req-hold-1/cancel MUST succeed even while parse_pool is
        // 100% blocked in wait_slot_drained!
        const auto cancel_res =
            test::post_json(adm, "/admin/requests/req-hold-1/cancel", Json::object(), 200, adm_hdr);
        SEPPIA_TEST_EQ(cancel_res.at("status").get<std::string>(), std::string("cancelled"));

        pub_req.join();
        lora_req.join();
        SEPPIA_TEST_EQ(lora_status.load(std::memory_order_acquire), 200);

        // Now test SIGTERM/stop() while a second /admin/lora/load is blocked on a held ModelPin.
        auto held_lease = router.acquire("f4d-sigterm-m");
        SEPPIA_TEST_CHECK(held_lease.status.ok() && held_lease.pin);
        std::thread blocked_lora([&] {
            httplib::Client adm3("127.0.0.1", server.admin_port());
            adm3.set_read_timeout(5, 0);
            (void)adm3.Post(
                "/admin/lora/load", adm_hdr,
                Json{{"model", "f4d-sigterm-m"}, {"adapter_id", "a2"}, {"path", "a2.safetensors"}}
                    .dump(),
                "application/json");
        });
        const auto wait_dl2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < wait_dl2) {
            const auto snap = router.find("f4d-sigterm-m");
            if (snap && snap->phase == serve::ModelPhase::draining) break;
            std::this_thread::yield();
        }
        // Release lease right after stop() begins draining; stop() must NOT deadlock!
        std::thread stopper([&] { server.stop(); });
        held_lease.pin.release();
        stopper.join();
        blocked_lora.join();
    }

    // C05-08: compute_prefix_hash_hex distinguishes model_hash / edit_hash,
    // and lora::verify_all_applied catches unapplied .diff_b bias targets.
    {
        const std::vector<int32_t> ids = {1, 2, 3, 4};
        const std::string h_base = serve::compute_prefix_hash_hex("m", 0, ids, 100, 0);
        const std::string h_steer1 = serve::compute_prefix_hash_hex("m", 0, ids, 100, 201);
        const std::string h_steer2 = serve::compute_prefix_hash_hex("m", 0, ids, 100, 202);
        const std::string h_lora = serve::compute_prefix_hash_hex("m", 0, ids, 101, 0);
        SEPPIA_TEST_CHECK(h_base != h_steer1);
        SEPPIA_TEST_CHECK(h_steer1 != h_steer2);
        SEPPIA_TEST_CHECK(h_base != h_lora);

        // Build a minimal safetensors file containing ONLY a .diff_b bias tensor.
        const auto bias_st = lora_root / "only_bias.safetensors";
        {
            const std::string hdr =
                R"({"blk.0.p0.diff_b":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
            const uint64_t len = static_cast<uint64_t>(hdr.size());
            const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            std::ofstream f(bias_st, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(&len), sizeof(len));
            f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            f.write(reinterpret_cast<const char*>(vals), sizeof(vals));
        }
        const lora::Linear lin{"blk.0.p0", 4, 4, 4, true, 0};
        const lora::File lf{bias_st, 1.0f};
        const lora::Stack stack = lora::open(std::span(&lf, 1), std::span(&lin, 1));
        std::unordered_set<std::string> empty_applied;
        bool threw = false;
        try {
            lora::verify_all_applied(stack, empty_applied, "bias-check");
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }

    // C02-15: RateLimit extreme custom clock delta has zero signed overflow UB.
    {
        int64_t t = std::numeric_limits<int64_t>::min() / 2;
        serve::RateLimit rl(1, 10);
        SEPPIA_TEST_CHECK(rl.try_admit(10, t).allowed);
        t = std::numeric_limits<int64_t>::max() / 2;
        SEPPIA_TEST_CHECK(rl.try_admit(10, t).allowed);
    }

    std::filesystem::remove_all(lora_root);
    std::filesystem::remove(outside_cfg);
}

void test_admin_direct_boundaries_and_drain_state() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const auto lora_root = std::filesystem::temp_directory_path() / "seppia_admin_direct_lora";
    std::filesystem::remove_all(lora_root);
    std::filesystem::create_directories(lora_root);
    write_minimal_safetensors(lora_root / "ok.safetensors");
    const auto canon_lora = std::filesystem::canonical(lora_root);

    serve::ModelSpec spec;
    spec.id = "direct-m1";
    spec.device_indices = {0};
    spec.max_model_len = 4096;
    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) -> serve::LoadedModel {
        test::ContractConfig cfg = test::make_reply_cfg(s.id, fmt, "</think>ok<|im_end|>");
        return {std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
    });
    SEPPIA_TEST_CHECK(router.load("direct-m1").ok());

    auto make_req = [](std::string method, std::string path, std::string body = {}) {
        serve::HttpRequest req;
        req.method = std::move(method);
        req.path = std::move(path);
        req.body = std::move(body);
        return req;
    };

    serve::ServerGate drain;
    serve::Metrics metrics;
    serve::RateLimit rl;
    serve::AdminConfig no_lora_cfg{
        .canonical_lora_dir = {},
        .initial_limits = {.max_queue = 8, .max_batch = 1, .max_connections = 64},
        .zdr = false,
    };
    serve::Admin admin_no_lora(drain, router, nullptr, nullptr, nullptr, &metrics, &rl,
                               no_lora_cfg);

    // 403 boundaries: LoRA endpoints disabled without --lora-dir.
    SEPPIA_TEST_EQ(
        admin_no_lora.on_request(make_req("POST", "/admin/lora/load",
                                      R"({"adapter_id":"a1","path":"ok.safetensors"})"),
                             {})
            .status,
        403);
    SEPPIA_TEST_EQ(
        admin_no_lora.on_request(make_req("POST", "/admin/lora/unload", R"({"adapter_id":"a1"})"), {})
            .status,
        403);

    serve::AdminConfig with_lora_cfg{
        .canonical_lora_dir = canon_lora,
        .initial_limits = {.max_queue = 8, .max_batch = 1, .max_connections = 64},
        .zdr = false,
    };
    serve::Admin admin(drain, router, nullptr, nullptr, nullptr, &metrics, &rl, with_lora_cfg);

    // 400 boundaries across drain, limits, cache flush, and LoRA load.
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/drain", "{bad json"), {}).status, 400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/drain", R"({"wait":"yes"})"), {}).status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/drain", R"({"timeout_s":-1})"), {}).status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/drain", R"({"timeout_s":301})"), {}).status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/cache/flush", R"({"tier":123})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/cache/flush", R"({"tier":"l99"})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", "{bad"), {}).status, 400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", R"({"unknown_field":1})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", R"({"max_queue":-1})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", R"({"max_queue":4097})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", R"({"max_queue":true})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", R"({"max_connections":0})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(
        admin.on_request(make_req("PATCH", "/admin/limits", R"({"max_connections":65537})"), {}).status,
        400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", R"({"max_batch":0})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", R"({"max_batch":99})"), {})
                       .status,
                   400);
    SEPPIA_TEST_EQ(
        admin.on_request(make_req("POST", "/admin/lora/load", R"({"adapter_id":"","path":"ok.safetensors"})"),
                     {})
            .status,
        400);
    SEPPIA_TEST_EQ(
        admin.on_request(make_req("POST", "/admin/lora/load",
                              R"({"adapter_id":"a1","path":"ok.safetensors","strength":11.0})"),
                     {})
            .status,
        400);
    SEPPIA_TEST_EQ(
        admin.on_request(make_req("POST", "/admin/lora/load",
                              R"({"adapter_id":"a1","path":"ok.safetensors","strength":true})"),
                     {})
            .status,
        400);

    // 403 boundaries: traversal, absolute path, and drive-prefixed path.
    SEPPIA_TEST_EQ(
        admin.on_request(make_req("POST", "/admin/lora/load",
                              R"({"adapter_id":"a1","path":"../escape.safetensors"})"),
                     {})
            .status,
        403);
    SEPPIA_TEST_EQ(
        admin.on_request(make_req("POST", "/admin/lora/load",
                              R"({"adapter_id":"a1","path":"/etc/passwd"})"),
                     {})
            .status,
        403);
    SEPPIA_TEST_EQ(
        admin.on_request(make_req("POST", "/admin/lora/load",
                              R"({"adapter_id":"a1","path":"C:\\evil.safetensors"})"),
                     {})
            .status,
        403);

    // 413 boundaries: exact k_admin_route_max_body_bytes accepted, +1 byte rejected as 413.
    std::string exact_json = "{";
    exact_json.append(serve::k_admin_route_max_body_bytes - 2, ' ');
    exact_json.push_back('}');
    SEPPIA_TEST_EQ(exact_json.size(), serve::k_admin_route_max_body_bytes);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/cache/flush", exact_json), {}).status,
                   200);

    const std::string over_body(serve::k_admin_route_max_body_bytes + 1, ' ');
    for (const char* path :
         {"/admin/drain", "/admin/cache/flush", "/admin/lora/load", "/admin/models/load"}) {
        SEPPIA_TEST_EQ(admin.on_request(make_req("POST", path, over_body), {}).status, 413);
    }
    SEPPIA_TEST_EQ(admin.on_request(make_req("PATCH", "/admin/limits", over_body), {}).status, 413);

    // Direct ServerGate + RequestPin + Admin drain/wait/resume lifecycle (zero callbacks).
    serve::ServerPhase obs = serve::ServerPhase::loading;
    serve::RequestPin pin = drain.try_admit(&obs);
    SEPPIA_TEST_CHECK(static_cast<bool>(pin));
    SEPPIA_TEST_EQ(obs, serve::ServerPhase::ready);
    SEPPIA_TEST_EQ(drain.in_flight(), 1);

    const auto d_timeout =
        admin.on_request(make_req("POST", "/admin/drain", R"({"wait":true,"timeout_s":0.02})"), {});
    SEPPIA_TEST_EQ(d_timeout.status, 200);
    const Json d_timeout_j = Json::parse(d_timeout.body);
    SEPPIA_TEST_EQ(d_timeout_j.at("phase").get<std::string>(), std::string("draining"));
    SEPPIA_TEST_EQ(d_timeout_j.at("in_flight").get<int>(), 1);
    SEPPIA_TEST_CHECK(d_timeout_j.at("timed_out").get<bool>());

    serve::RequestPin rejected = drain.try_admit(&obs);
    SEPPIA_TEST_CHECK(!static_cast<bool>(rejected));
    SEPPIA_TEST_EQ(obs, serve::ServerPhase::draining);

    std::promise<serve::HttpResponse> drain_done_p;
    auto drain_done_f = drain_done_p.get_future();
    std::thread waiter([&] {
        drain_done_p.set_value(
            admin.on_request(make_req("POST", "/admin/drain", R"({"wait":true,"timeout_s":2.0})"), {}));
    });
    pin.release();
    SEPPIA_TEST_CHECK(drain_done_f.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    const serve::HttpResponse d_ok = drain_done_f.get();
    waiter.join();
    SEPPIA_TEST_EQ(d_ok.status, 200);
    const Json d_ok_j = Json::parse(d_ok.body);
    SEPPIA_TEST_CHECK(!d_ok_j.at("timed_out").get<bool>());
    SEPPIA_TEST_EQ(d_ok_j.at("in_flight").get<int>(), 0);

    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/resume", "{}"), {}).status, 200);
    SEPPIA_TEST_EQ(drain.phase(), serve::ServerPhase::ready);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/resume", "{}"), {}).status, 409);

    drain.start_stop(&metrics);
    SEPPIA_TEST_EQ(admin.on_request(make_req("POST", "/admin/resume", "{}"), {}).status, 409);

    std::filesystem::remove_all(lora_root);
}

void test_drain_state_16_thread_concurrent_stress() {
    serve::ServerGate drain(serve::ServerPhase::ready);
    serve::Metrics metrics;

    constexpr int k_admitters = 8;
    constexpr int k_drainers = 4;
    constexpr int k_resumers = 4;
    constexpr int k_total_threads = k_admitters + k_drainers + k_resumers;
    std::barrier gate(k_total_threads);
    std::atomic<int> admitted_total{0};
    std::atomic<int> rejected_total{0};
    std::atomic<int> resumed_total{0};
    std::atomic<int> bad_invariants{0};

    std::vector<std::thread> threads;
    threads.reserve(k_total_threads);

    for (int i = 0; i < k_admitters; ++i) {
        threads.emplace_back([&, i] {
            gate.arrive_and_wait();
            for (int iter = 0; iter < 250; ++iter) {
                serve::ServerPhase obs = serve::ServerPhase::stopped;
                serve::RequestPin pin = drain.try_admit(&obs);
                if (pin) {
                    if (obs != serve::ServerPhase::ready || drain.in_flight() < 1) {
                        bad_invariants.fetch_add(1, std::memory_order_relaxed);
                    }
                    admitted_total.fetch_add(1, std::memory_order_relaxed);
                    serve::RequestPin moved = std::move(pin);
                    if ((i + iter) % 3 == 0) std::this_thread::yield();
                    if ((i + iter) % 2 == 0) moved.release();
                } else {
                    if (obs == serve::ServerPhase::ready) {
                        bad_invariants.fetch_add(1, std::memory_order_relaxed);
                    }
                    rejected_total.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (int i = 0; i < k_drainers; ++i) {
        threads.emplace_back([&, i] {
            gate.arrive_and_wait();
            for (int iter = 0; iter < 80; ++iter) {
                const uint64_t ep = drain.start_drain(&metrics);
                std::atomic<uint8_t> cancel_flag{
                    (i == 0 && iter % 4 == 0)
                        ? static_cast<uint8_t>(CancelReason::client_disconnect)
                        : uint8_t{0}};
                (void)drain.wait_drain(ep, 0.002, CancelToken{&cancel_flag});
            }
        });
    }

    for (int i = 0; i < k_resumers; ++i) {
        threads.emplace_back([&] {
            gate.arrive_and_wait();
            for (int iter = 0; iter < 80; ++iter) {
                if (drain.resume(&metrics)) {
                    resumed_total.fetch_add(1, std::memory_order_relaxed);
                }
                drain.notify_waiters();
                std::this_thread::yield();
            }
        });
    }

    for (auto& th : threads) th.join();

    SEPPIA_TEST_EQ(bad_invariants.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(drain.in_flight(), 0);
    SEPPIA_TEST_CHECK(admitted_total.load(std::memory_order_acquire) +
                          rejected_total.load(std::memory_order_acquire) ==
                      k_admitters * 250);

    const uint64_t final_ep = drain.start_drain(&metrics);
    SEPPIA_TEST_CHECK(!drain.wait_drain(final_ep, 1.0));
    drain.start_stop(&metrics);
    SEPPIA_TEST_CHECK(!drain.resume(&metrics));
    drain.set_cancelling();
    drain.set_stopped();
    SEPPIA_TEST_EQ(drain.phase(), serve::ServerPhase::stopped);
}

void test_drain_state_wait_drain_non_draining_and_zero_timeout() {
    // Case 1: loading -> start_drain -> set_ready(true) -> try_admit -> wait_drain must NOT stall.
    {
        serve::ServerGate drain(serve::ServerPhase::loading);
        const uint64_t ep = drain.start_drain();
        drain.set_ready(true);
        serve::RequestPin pin = drain.try_admit();
        SEPPIA_TEST_CHECK(static_cast<bool>(pin));

        const auto t0 = std::chrono::steady_clock::now();
        const bool timed_out = drain.wait_drain(ep, 2.0);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        SEPPIA_TEST_CHECK(!timed_out);
        SEPPIA_TEST_CHECK(elapsed_ms < 50);
    }

    // Case 2: timeout_s == 0 agrees with timeout_s == 0.01 across active, cancelled, stale epoch,
    // and stopped states.
    {
        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        serve::ModelSpec spec;
        spec.id = "drain-zero-m1";
        spec.device_indices = {0};
        spec.max_model_len = 4096;
        serve::RouterOptions ropts;
        ropts.max_loaded_models = 1;
        serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) -> serve::LoadedModel {
            test::ContractConfig cfg = test::make_reply_cfg(s.id, fmt, "</think>ok<|im_end|>");
            return {std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
        });

        serve::ServerGate drain(serve::ServerPhase::ready);
        serve::Metrics metrics;
        serve::Admin admin(drain, router, nullptr, nullptr, nullptr, &metrics);

        auto post_drain = [&](double timeout_s, CancelToken cancel = {}) {
            serve::HttpRequest req;
            req.method = "POST";
            req.path = "/admin/drain";
            req.body = Json{{"wait", true}, {"timeout_s", timeout_s}}.dump();
            return admin.on_request(req, {}, cancel);
        };

        serve::RequestPin pin = drain.try_admit();
        SEPPIA_TEST_CHECK(static_cast<bool>(pin));
        const uint64_t ep = drain.start_drain(&metrics);

        // Active draining with in-flight request: both 0 and 0.01 report timed_out=true.
        SEPPIA_TEST_CHECK(Json::parse(post_drain(0.0).body).at("timed_out").get<bool>());
        SEPPIA_TEST_CHECK(Json::parse(post_drain(0.01).body).at("timed_out").get<bool>());

        // Cancelled token: both 0 and 0.01 report timed_out=false.
        std::atomic<uint8_t> cancelled{static_cast<uint8_t>(CancelReason::client_disconnect)};
        SEPPIA_TEST_CHECK(
            !Json::parse(post_drain(0.0, CancelToken{&cancelled}).body).at("timed_out").get<bool>());
        SEPPIA_TEST_CHECK(
            !Json::parse(post_drain(0.01, CancelToken{&cancelled}).body).at("timed_out").get<bool>());

        // Stale epoch: both 0 and 0.01 return false.
        SEPPIA_TEST_CHECK(!drain.wait_drain(ep + 99, 0.0));
        SEPPIA_TEST_CHECK(!drain.wait_drain(ep + 99, 0.01));

        // Stopped state with held pin: both 0 and 0.01 report timed_out=false.
        drain.set_stopped();
        SEPPIA_TEST_CHECK(!Json::parse(post_drain(0.0).body).at("timed_out").get<bool>());
        SEPPIA_TEST_CHECK(!Json::parse(post_drain(0.01).body).at("timed_out").get<bool>());
    }
}

void test_dynamic_lora_over_http() {
    const auto fmt = test::make_qwen4_chat_format();
    serve::ModelSpec spec;
    spec.id = "base";
    spec.max_model_len = 4096;
    spec.engine_options.lora_mode = LoraMode::dynamic;
    spec.engine_options.loras = {{"poet", "/tmp/p.gguf"}};
    test::ContractEngine* engine = nullptr;
    serve::ModelRouter router({spec}, {}, [&](const serve::ModelSpec& s) -> serve::LoadedModel {
        auto contract = std::make_unique<test::ContractEngine>(test::make_reply_cfg(s.id, fmt, "</think>hi<|im_end|>"));
        engine = contract.get();
        return {std::move(contract), fmt};
    });
    SEPPIA_TEST_CHECK(router.load("base").ok());
    serve::ServerOptions opts;
    opts.model_id = "base";
    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client client("127.0.0.1", server.port());
    client.set_read_timeout(5, 0);

    const auto models = test::get_json(client, "/v1/models", 200).at("data");
    SEPPIA_TEST_EQ(models.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(!models[0].contains("parent"));
    SEPPIA_TEST_EQ(models[1].at("id").get<std::string>(), std::string("poet"));
    SEPPIA_TEST_EQ(models[1].at("parent").get<std::string>(), std::string("base"));
    SEPPIA_TEST_EQ(test::get_json(client, "/v1/models/poet", 200), models[1]);

    for (const std::string name : {"poet", "base"}) {
        const auto reply = test::post_json(client, "/v1/chat/completions", test::chat_req(name, "hi"), 200);
        SEPPIA_TEST_EQ(reply.at("model").get<std::string>(), name);
        SEPPIA_TEST_EQ(engine->calls().back().lora, name == "poet" ? 0 : -1);
        auto streamed = test::chat_req(name, "hi");
        streamed["stream"] = true;
        const auto sse = test::post_raw(client, "/v1/chat/completions", streamed.dump(), 200);
        SEPPIA_TEST_CHECK(sse.body.find("\"model\":\"" + name + "\"") != std::string::npos);
        (void)test::post_json(client, "/v1/messages/count_tokens", test::chat_req(name, "hi"), 200);
    }
    const auto metrics = client.Get("/metrics");
    SEPPIA_TEST_CHECK(metrics && metrics->body.find("model=\"poet\"") != std::string::npos);
    const auto calls = engine->calls().size();
    (void)test::post_json(client, "/v1/chat/completions", test::chat_req("peot", "hi"), 404);
    (void)test::post_json(client, "/v1/messages/count_tokens", test::chat_req("peot", "hi"), 404);
    SEPPIA_TEST_EQ(engine->calls().size(), calls);
    server.stop();
}

}  // namespace

int main() {
    return seppia::test::run("serve_admin", [] {
        test_rate_limiter_deterministic_clock();
        test_lora_path_jail_security();
        test_admin_auth_cors_csrf_body_cap_and_controls();
        test_admin_cancel_inflight_sync_and_sse();
        test_admin_host_zdr_count_tokens_and_tenant_isolation();
        test_wave_r4_two_phase_rl_gguf_lora_concurrency_cache_409_and_max_batch();
        test_f4d_admin_lora_jail_sigterm_fast_cancel_zdr_and_bias_verify();
        test_admin_direct_boundaries_and_drain_state();
        test_drain_state_16_thread_concurrent_stress();
        test_drain_state_wait_drain_non_draining_and_zero_timeout();
        test_dynamic_lora_over_http();
    });
}
