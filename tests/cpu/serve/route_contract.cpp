#include "core/log.h"
#include "core/os.h"
#include "inkling2_chat_fixture.h"
#include "matrix_ledger.h"
#include "serve/admin.h"
#include "serve/auth.h"
#include "serve/http.h"
#include "serve/pipeline.h"
#include "serve/routes.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
using Json = nlohmann::json;

constexpr std::string_view k_model_id = "route-contract-model";
constexpr std::string_view k_pub_key = "pub-route-secret-123";
constexpr std::string_view k_adm_key = "adm-route-secret-456";

std::string sample_path_for(const serve::RouteSpec& r) {
    switch (r.id) {
        case serve::RouteId::model_card_v1:
            return "/v1/models/" + std::string(k_model_id);
        case serve::RouteId::model_card_legacy:
            return "/models/" + std::string(k_model_id);
        case serve::RouteId::admin_request_cancel:
            return "/admin/requests/nonexistent-job-id/cancel";
        case serve::RouteId::admin_events:
            return "/admin/events?n=1";
        default:
            return std::string(r.pattern);
    }
}

std::string valid_post_body_for(serve::RouteId id) {
    switch (id) {
        case serve::RouteId::chat_completions:
            return Json{{"model", k_model_id},
                        {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                        {"max_tokens", 4}}
                .dump();
        case serve::RouteId::completions:
            return Json{{"model", k_model_id}, {"prompt", "hi"}, {"max_tokens", 4}}.dump();
        case serve::RouteId::responses:
            return Json{{"model", k_model_id}, {"input", "hi"}, {"max_output_tokens", 4}}.dump();
        case serve::RouteId::messages:
            return Json{{"model", k_model_id},
                        {"max_tokens", 4},
                        {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}}
                .dump();
        case serve::RouteId::messages_count_tokens:
            return Json{{"model", k_model_id},
                        {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}}
                .dump();
        case serve::RouteId::admin_drain:
            return Json{{"wait", false}}.dump();
        case serve::RouteId::admin_resume:
        case serve::RouteId::admin_request_cancel:
        case serve::RouteId::admin_cache_flush:
        case serve::RouteId::admin_cache_park:
        case serve::RouteId::admin_models_load:
        case serve::RouteId::admin_models_unload:
        case serve::RouteId::admin_models_sleep:
        case serve::RouteId::admin_models_wake:
            return "{}";
        case serve::RouteId::admin_lora_load:
            return Json{{"adapter_id", "a1"}, {"path", "missing.safetensors"}}.dump();
        case serve::RouteId::admin_lora_unload:
            return Json{{"adapter_id", "a1"}}.dump();
        case serve::RouteId::admin_limits:
            return Json{{"max_queue", 32}}.dump();
        default:
            return "{}";
    }
}

httplib::Result send_method(httplib::Client& cli, std::string_view method, const std::string& path,
                            const std::string& body, const httplib::Headers& hdrs) {
    if (method == "GET") return cli.Get(path, hdrs);
    if (method == "HEAD") return cli.Head(path, hdrs);
    if (method == "POST") return cli.Post(path, hdrs, body, "application/json");
    if (method == "PATCH") return cli.Patch(path, hdrs, body, "application/json");
    if (method == "DELETE") return cli.Delete(path, hdrs);
    if (method == "OPTIONS") return cli.Options(path, hdrs);
    return cli.Get(path, hdrs);
}

std::string_view primary_method_of(const serve::RouteSpec& r) {
    if ((r.methods & serve::k_method_get) != 0) return "GET";
    if ((r.methods & serve::k_method_post) != 0) return "POST";
    if ((r.methods & serve::k_method_patch) != 0) return "PATCH";
    return "GET";
}

std::string_view wrong_method_of(const serve::RouteSpec& r) {
    if ((r.methods & serve::k_method_post) == 0) return "POST";
    if ((r.methods & serve::k_method_get) == 0) return "GET";
    return "DELETE";
}

std::string deep_json_payload(int depth) {
    std::string out;
    out.reserve(static_cast<std::size_t>(depth) * 6 + 16);
    for (int i = 0; i < depth; ++i) out += "{\"a\":";
    out += "1";
    for (int i = 0; i < depth; ++i) out += "}";
    return out;
}

void test_route_table_invariants(MatrixLedger& ledger) {
    std::unordered_set<std::string_view> patterns;
    for (std::size_t i = 0; i < serve::k_http_routes.size(); ++i) {
        const serve::RouteSpec& r = serve::k_http_routes[i];
        SEPPIA_TEST_EQ(static_cast<std::size_t>(r.id), i);
        SEPPIA_TEST_CHECK(patterns.insert(r.pattern).second);
        const std::string sample = sample_path_for(r);
        const std::size_t qpos = sample.find('?');
        const std::string_view clean_path =
            qpos == std::string::npos ? std::string_view(sample)
                                      : std::string_view(sample).substr(0, qpos);
        const serve::RouteMatch m = serve::match_route_any(clean_path);
        SEPPIA_TEST_CHECK(m.route != nullptr && m.route->id == r.id);
        if (r.match == serve::PathMatch::model_card_id) {
            SEPPIA_TEST_EQ(m.param, k_model_id);
        } else if (r.match == serve::PathMatch::admin_request_cancel) {
            SEPPIA_TEST_EQ(m.param, std::string_view("nonexistent-job-id"));
        }
    }
    SEPPIA_TEST_CHECK(serve::match_route_any("/v1/models/load").route == nullptr);
    SEPPIA_TEST_CHECK(serve::match_route_any("/v1/models/unload").route == nullptr);
    SEPPIA_TEST_CHECK(serve::match_route_any("/models/load").route == nullptr);
    SEPPIA_TEST_CHECK(serve::match_route_any("/admin/requests//cancel").route == nullptr);
    SEPPIA_TEST_CHECK(serve::match_route_any("/sleep").route == nullptr);
    SEPPIA_TEST_CHECK(serve::match_route_any("/wake").route == nullptr);
    ledger.record_positive("M3", "routes_ssot", "table_invariants", "state_conservation",
                           static_cast<int>(serve::k_http_routes.size()));
}

void test_openapi_parity(MatrixLedger& ledger) {
    const Json doc = Json::parse(serve::openapi_spec_json());
    SEPPIA_TEST_EQ(doc.at("openapi").get<std::string>(), std::string("3.1.0"));
    const Json& paths = doc.at("paths");
    SEPPIA_TEST_CHECK(paths.is_object());

    std::size_t expected_count = 0;
    for (const serve::RouteSpec& r : serve::k_http_routes) {
        const std::string key(r.pattern);
        if (!r.in_openapi) {
            SEPPIA_TEST_CHECK(!paths.contains(key));
            continue;
        }
        ++expected_count;
        SEPPIA_TEST_CHECK(paths.contains(key));
        const Json& item = paths.at(key);
        std::size_t expected_methods = 0;
        auto check_method = [&](serve::MethodMask bit, const char* lower) {
            if ((r.methods & bit) != 0) {
                ++expected_methods;
                SEPPIA_TEST_CHECK(item.contains(lower));
                const Json& op = item.at(lower);
                const bool has_sec = op.contains("security");
                SEPPIA_TEST_EQ(has_sec, serve::route_needs_key(r));
            } else {
                SEPPIA_TEST_CHECK(!item.contains(lower));
            }
        };
        check_method(serve::k_method_get, "get");
        check_method(serve::k_method_post, "post");
        check_method(serve::k_method_patch, "patch");
        SEPPIA_TEST_EQ(item.size(), expected_methods);
        ledger.record_positive("M3", key, "openapi_parity", "golden_wire", 4);
    }
    SEPPIA_TEST_EQ(paths.size(), expected_count);
}

void test_mode_a_and_mode_b_matrix(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    TempDir lora_dir("route_contract_lora");

    serve::ServerOptions mode_a_opts;
    mode_a_opts.api_key = std::string(k_pub_key);
    mode_a_opts.cors_origin = "*";
    mode_a_opts.lora_dir = lora_dir.path();
    TestServer mode_a(make_reply_cfg(std::string(k_model_id), fmt, "hello"), fmt, mode_a_opts);

    serve::ModelSpec spec;
    spec.id = std::string(k_model_id);
    spec.max_model_len = 8192;
    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    serve::ModelRouter mode_b_router(
        {spec}, ropts,
        [&fmt](const serve::ModelSpec& ms) -> serve::LoadedModel {
            return serve::LoadedModel{
                std::make_unique<ContractEngine>(make_reply_cfg(ms.id, fmt, "hello")),
                fmt,
            };
        });
    SEPPIA_TEST_CHECK(mode_b_router.load(spec.id).ok());

    serve::ServerOptions mode_b_opts;
    mode_b_opts.api_key = std::string(k_pub_key);
    mode_b_opts.admin_api_key = std::string(k_adm_key);
    mode_b_opts.separate_admin_listener = true;
    mode_b_opts.cors_origin = "*";
    mode_b_opts.lora_dir = lora_dir.path();
    serve::Server mode_b_server(mode_b_router, mode_b_opts);
    SEPPIA_TEST_CHECK(mode_b_server.bind("127.0.0.1", 0));
    mode_b_server.start();
    struct StopScope {
        serve::Server& srv;
        ~StopScope() noexcept { srv.stop(); }
    } stop_mode_b{mode_b_server};

    httplib::Client mode_b_pub("127.0.0.1", mode_b_server.port());
    mode_b_pub.set_connection_timeout(10, 0);
    mode_b_pub.set_read_timeout(30, 0);
    httplib::Client admin_cli("127.0.0.1", mode_b_server.admin_port());
    admin_cli.set_connection_timeout(10, 0);
    admin_cli.set_read_timeout(30, 0);

    const httplib::Headers pub_auth{{"Authorization", "Bearer " + std::string(k_pub_key)}};
    const httplib::Headers adm_auth{{"X-Admin-Key", std::string(k_adm_key)}};

    for (const serve::RouteSpec& r : serve::k_http_routes) {
        const std::string path = sample_path_for(r);
        const std::string_view method = primary_method_of(r);
        const std::string_view bad_method = wrong_method_of(r);
        const std::string body = valid_post_body_for(r.id);

        const bool on_a = (r.listeners & serve::k_public_mode_a) != 0;
        const bool on_b_pub = (r.listeners & serve::k_public_mode_b) != 0;
        const bool on_b_adm = (r.listeners & serve::k_admin_mode_b) != 0;

        {
            const auto res_a = send_method(mode_a.cli, method, path, body, pub_auth);
            SEPPIA_TEST_CHECK(res_a != nullptr);
            if (!on_a) {
                SEPPIA_TEST_EQ(res_a->status, 404);
                ledger.record_negative("M7", r.pattern, "mode_a_isolated", "http_status", 1);
            } else {
                SEPPIA_TEST_EQ(res_a->status, 200);
                if (serve::route_needs_key(r)) {
                    const auto unauth = send_method(mode_a.cli, method, path, body, {});
                    SEPPIA_TEST_CHECK(unauth != nullptr && unauth->status == 401);
                    SEPPIA_TEST_EQ(unauth->get_header_value("WWW-Authenticate"),
                                   std::string("Bearer"));
                    const std::string qsep = path.find('?') == std::string::npos ? "?" : "&";
                    const auto qkey =
                        send_method(mode_a.cli, method, path + qsep + "api_key=leak", body, {});
                    SEPPIA_TEST_CHECK(qkey != nullptr && qkey->status == 401);
                    ledger.record_negative("M7", r.pattern, "public_auth_reject", "http_status", 2);
                } else {
                    const auto open = send_method(mode_a.cli, method, path, body, {});
                    SEPPIA_TEST_CHECK(open != nullptr && open->status == 200);
                    ledger.record_positive("M7", r.pattern, "public_no_auth", "golden_wire", 1);
                }
                const auto res_405 = send_method(mode_a.cli, bad_method, path, "{}", pub_auth);
                SEPPIA_TEST_CHECK(res_405 != nullptr && res_405->status == 405);
                SEPPIA_TEST_EQ(res_405->get_header_value("Allow"),
                               std::string(serve::allow_header_for(r, false, true)));
                if ((r.methods & serve::k_method_get) != 0) {
                    const auto res_head = mode_a.cli.Head(path, pub_auth);
                    SEPPIA_TEST_CHECK(res_head != nullptr && res_head->status == 200 &&
                                      res_head->body.empty());
                }
            }
        }

        {
            const auto res_bp = send_method(mode_b_pub, method, path, body, pub_auth);
            SEPPIA_TEST_CHECK(res_bp != nullptr);
            if (!on_b_pub) {
                SEPPIA_TEST_EQ(res_bp->status, 404);
                ledger.record_negative("M7", r.pattern, "mode_b_public_isolated", "http_status", 1);
            } else {
                SEPPIA_TEST_EQ(res_bp->status, 200);
            }
        }

        {
            const auto res_ba = send_method(admin_cli, method, path, body, adm_auth);
            SEPPIA_TEST_CHECK(res_ba != nullptr);
            if (!on_b_adm) {
                SEPPIA_TEST_EQ(res_ba->status, 404);
                ledger.record_negative("M7", r.pattern, "mode_b_admin_isolated", "http_status", 1);
            } else {
                if (r.id == serve::RouteId::admin_request_cancel ||
                    r.id == serve::RouteId::admin_lora_load ||
                    r.id == serve::RouteId::admin_lora_unload) {
                    SEPPIA_TEST_EQ(res_ba->status, 404);
                } else if (r.id == serve::RouteId::admin_resume) {
                    SEPPIA_TEST_EQ(res_ba->status, 409);
                } else if (r.id == serve::RouteId::admin_models_sleep) {
                    SEPPIA_TEST_EQ(res_ba->status, 400);
                } else if (r.id == serve::RouteId::admin_models_unload) {
                    SEPPIA_TEST_EQ(res_ba->status, 200);
                    const auto reload =
                        admin_cli.Post("/admin/models/load", adm_auth, "{}", "application/json");
                    SEPPIA_TEST_CHECK(reload != nullptr && reload->status == 200);
                } else {
                    SEPPIA_TEST_EQ(res_ba->status, 200);
                }

                if (r.id == serve::RouteId::admin_drain) {
                    const auto resumed =
                        admin_cli.Post("/admin/resume", adm_auth, "{}", "application/json");
                    SEPPIA_TEST_CHECK(resumed != nullptr && resumed->status == 200);
                }

                if (serve::route_needs_key(r)) {
                    const auto unauth = send_method(admin_cli, method, path, body, {});
                    SEPPIA_TEST_CHECK(unauth != nullptr && unauth->status == 401);
                    const auto wrong_key = send_method(admin_cli, method, path, body, pub_auth);
                    SEPPIA_TEST_CHECK(wrong_key != nullptr && wrong_key->status == 401);
                    ledger.record_negative("M7", r.pattern, "admin_auth_reject", "http_status", 2);
                } else {
                    const auto open = send_method(admin_cli, method, path, body, {});
                    SEPPIA_TEST_CHECK(open != nullptr && open->status == 200);
                    ledger.record_positive("M7", r.pattern, "admin_no_auth", "golden_wire", 1);
                }

                const auto res_405 = send_method(admin_cli, bad_method, path, "{}", adm_auth);
                SEPPIA_TEST_CHECK(res_405 != nullptr && res_405->status == 405);
                SEPPIA_TEST_EQ(res_405->get_header_value("Allow"),
                               std::string(serve::allow_header_for(r, true, false)));
                if (r.id == serve::RouteId::admin_limits) {
                    const auto patch_res =
                        admin_cli.Patch("/admin/limits", adm_auth, body, "application/json");
                    SEPPIA_TEST_CHECK(patch_res != nullptr && patch_res->status == 200);
                    SEPPIA_TEST_EQ(Json::parse(patch_res->body).at("max_queue").get<int>(), 32);
                }
            }
        }

        ledger.record_positive("M3", r.pattern, "mode_a_b_contract", "golden_wire", 3);
        if (serve::route_needs_key(r)) {
            ledger.record_negative("M7", r.pattern, "auth_and_listener", "http_status", 2);
        } else {
            ledger.record_positive("M7", r.pattern, "auth_and_listener", "golden_wire", 1);
        }
    }

    const auto xorigin = admin_cli.Get("/admin/requests",
                                       httplib::Headers{{"X-Admin-Key", std::string(k_adm_key)},
                                                        {"Origin", "https://evil.example"}});
    SEPPIA_TEST_CHECK(xorigin != nullptr && xorigin->status == 403);
    const auto bad_host = admin_cli.Get("/admin/requests",
                                        httplib::Headers{{"X-Admin-Key", std::string(k_adm_key)},
                                                         {"Host", "evil.example:8004"}});
    SEPPIA_TEST_CHECK(bad_host != nullptr && bad_host->status == 403);
    const auto adm_opt = admin_cli.Options("/admin/requests", adm_auth);
    SEPPIA_TEST_CHECK(adm_opt != nullptr && adm_opt->status == 403);
    ledger.record_negative("M7", "admin_listener", "origin_host_options_guard", "http_status", 3);

    const std::string big_admin(serve::k_admin_route_max_body_bytes + 64, ' ');
    const auto res_413 =
        admin_cli.Post("/admin/drain", adm_auth, big_admin, "application/json");
    SEPPIA_TEST_CHECK(res_413 != nullptr && res_413->status == 413);
    ledger.record_negative("M3", "/admin/drain", "body_limit_413", "http_status", 1);

    const auto bad_json =
        mode_a.cli.Post("/v1/chat/completions", pub_auth, "{not-json", "application/json");
    SEPPIA_TEST_CHECK(bad_json != nullptr && bad_json->status == 400);
    const auto deep_json = mode_a.cli.Post("/v1/chat/completions", pub_auth, deep_json_payload(128),
                                           "application/json");
    SEPPIA_TEST_CHECK(deep_json != nullptr && deep_json->status == 400);
    ledger.record_negative("M3", "/v1/chat/completions", "malformed_and_depth128_json",
                           "http_status", 2);
}

void test_issue_594_anthropic_forward_compat(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    TestServer ts(make_reply_cfg(std::string(k_model_id), fmt, "forward-ok"), fmt);
    const Json req{
        {"model", k_model_id},
        {"max_tokens", 8},
        {"messages", Json::array({{{"role", "user"}, {"content", "ping"}}})},
        {"container", Json{{"id", "ctr_01"}}},
        {"mcp_servers", Json::array({{{"name", "fs"}, {"url", "https://example.invalid"}}})},
        {"context_management", Json{{"edits", Json::array()}}},
        {"future_sdk_field_2027", true},
    };
    const Json resp = post_json(ts.cli, "/v1/messages", req, 200);
    SEPPIA_TEST_EQ(resp.at("type").get<std::string>(), std::string("message"));
    ledger.record_positive("M3", "/v1/messages", "issue_594_forward_compat", "golden_wire", 2);
}

void test_drain_and_zdr_and_lora_jail(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    TempDir lora_dir("route_contract_jail");
    TempDir outside_dir("route_contract_outside");
    const std::filesystem::path outside_file = outside_dir.child("escaped.safetensors");
    write_text_file(outside_file, "outside");

    serve::ServerOptions opts;
    opts.separate_admin_listener = true;
    opts.zdr = true;
    opts.lora_dir = lora_dir.path();
    TestServer ts(make_reply_cfg(std::string(k_model_id), fmt, "ok"), fmt, opts);

    httplib::Client admin_cli("127.0.0.1", ts.server.admin_port());
    admin_cli.set_connection_timeout(10, 0);
    admin_cli.set_read_timeout(30, 0);

    log::info("zdr-secret-sentinel-should-not-appear");
    const Json logs_json = get_json(admin_cli, "/v1/logs", 200);
    SEPPIA_TEST_CHECK(logs_json.at("logs").is_array() && logs_json.at("logs").empty());
    ledger.record_positive("M3", "/v1/logs", "zdr_redaction", "golden_wire", 1);

    const auto bad_zdr = ts.cli.Post("/v1/chat/completions", "{\"prompt\":\"SECRET_USER_PII",
                                     "application/json");
    SEPPIA_TEST_CHECK(bad_zdr != nullptr && bad_zdr->status == 400);
    SEPPIA_TEST_CHECK(bad_zdr->body.find("SECRET_USER_PII") == std::string::npos);
    ledger.record_positive("M3", "/v1/chat/completions", "zdr_error_redaction", "golden_wire", 2);

    for (const std::string& bad_path :
         {std::string("../escape.safetensors"), std::string("/etc/passwd"),
          os::path_utf8(outside_file)}) {
        const Json payload{{"adapter_id", "jail"}, {"path", bad_path}};
        const auto res = admin_cli.Post("/admin/lora/load", payload.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 403);
    }
    ledger.record_negative("M7", "/admin/lora/load", "lora_dir_path_jail", "http_status", 3);

    const auto drain_res = admin_cli.Post("/admin/drain", "{\"wait\":false}", "application/json");
    SEPPIA_TEST_CHECK(drain_res != nullptr && drain_res->status == 200);
    SEPPIA_TEST_EQ(ts.server.phase(), serve::ServerPhase::draining);

    const auto ready_res = ts.cli.Get("/readyz");
    SEPPIA_TEST_CHECK(ready_res != nullptr && ready_res->status == 503);
    SEPPIA_TEST_EQ(Json::parse(ready_res->body).at("status").get<std::string>(),
                   std::string("draining"));

    for (const serve::RouteSpec& r : serve::k_http_routes) {
        if (!r.allow_during_drain) {
            const auto res = ts.cli.Post(sample_path_for(r), valid_post_body_for(r.id),
                                         "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 503);
            SEPPIA_TEST_EQ(res->get_header_value("Retry-After"), std::string("2"));
            ledger.record_negative("M3", r.pattern, "drain_reject_503", "http_status", 2);
        }
    }

    const auto live_during_drain = ts.cli.Get("/livez");
    SEPPIA_TEST_CHECK(live_during_drain != nullptr && live_during_drain->status == 200);
    const auto resume_res = admin_cli.Post("/admin/resume", "{}", "application/json");
    SEPPIA_TEST_CHECK(resume_res != nullptr && resume_res->status == 200);
    SEPPIA_TEST_EQ(ts.server.phase(), serve::ServerPhase::ready);

    ts.server.start_drain(0.1);
    SEPPIA_TEST_EQ(ts.server.phase(), serve::ServerPhase::stopped);
    ledger.record_positive("M3", "server_lifecycle", "drain_resume_stop", "state_conservation", 4);
}

void test_concurrent_burst(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    serve::ServerOptions opts;
    opts.max_queue = 64;
    TestServer ts(make_reply_cfg(std::string(k_model_id), fmt, "burst"), fmt, std::move(opts));
    constexpr int k_threads = 8;
    std::barrier sync_start(k_threads);
    std::atomic<int> ok_count{0};
    std::vector<std::exception_ptr> errs(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                httplib::Client cli("127.0.0.1", ts.server.port());
                cli.set_connection_timeout(10, 0);
                cli.set_read_timeout(30, 0);
                sync_start.arrive_and_wait();
                const auto r1 = cli.Get("/health");
                SEPPIA_TEST_CHECK(r1 != nullptr);
                SEPPIA_TEST_EQ(r1->status, 200);
                const auto r2 = cli.Post("/v1/chat/completions",
                                         valid_post_body_for(serve::RouteId::chat_completions),
                                         "application/json");
                SEPPIA_TEST_CHECK(r2 != nullptr);
                SEPPIA_TEST_EQ(r2->status, 200);
                ok_count.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                errs[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }
    for (std::thread& w : workers) w.join();
    for (const std::exception_ptr& ep : errs) {
        if (ep) std::rethrow_exception(ep);
    }
    SEPPIA_TEST_EQ(ok_count.load(std::memory_order_relaxed), k_threads);
    ts.server.stop();
    ledger.record_positive("M3", "http_server", "concurrent_burst_8t", "state_conservation",
                           k_threads);
}

void test_write_buf_sliding_backpressure(MatrixLedger& ledger) {
    serve::WriteBuf buf;
    SEPPIA_TEST_CHECK(buf.empty());
    SEPPIA_TEST_EQ(buf.pending(), std::size_t{0});

    std::string expected;
    std::string drained;
    constexpr std::array<std::size_t, 5> k_steps{13, 37, 257, 511, 1021};
    std::size_t max_cap = 0;
    for (int i = 0; i < 64; ++i) {
        std::string payload(4096, static_cast<char>('a' + (i % 26)));
        if ((i & 1) == 0) {
            buf.append(payload);
            expected += payload;
        } else {
            buf.append_chunked(payload);
            char hdr[32];
            const int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
            expected.append(hdr, static_cast<std::size_t>(n));
            expected += payload;
            expected += "\r\n";
        }
        for (int drain_iter = 0; drain_iter < 6 && !buf.empty(); ++drain_iter) {
            const auto span = buf.readable();
            const std::size_t take =
                std::min(span.size(), k_steps[static_cast<std::size_t>(i + drain_iter) % k_steps.size()]);
            drained.append(reinterpret_cast<const char*>(span.data()), take);
            buf.advance(take);
            buf.compact();
        }
        max_cap = std::max(max_cap, buf.capacity());
    }
    while (!buf.empty()) {
        const auto span = buf.readable();
        const std::size_t take = std::min<std::size_t>(span.size(), 97);
        drained.append(reinterpret_cast<const char*>(span.data()), take);
        buf.advance(take);
        buf.compact();
    }
    SEPPIA_TEST_EQ(drained, expected);
    SEPPIA_TEST_CHECK(buf.empty());
    SEPPIA_TEST_CHECK(max_cap < expected.size());
    buf.clear_and_trim(4096);
    SEPPIA_TEST_CHECK(buf.empty());
    ledger.record_positive("M3", "write_buf", "sliding_partial_backpressure", "golden_wire", 5);
}

void test_task_pool_exception_safety_and_bounds(MatrixLedger& ledger) {
    auto exercise_pool = [](auto& pool) {
        std::mutex mu;
        std::condition_variable cv;
        bool worker_entered = false;
        bool release = false;
        std::atomic<int> ok_ran{0};

        SEPPIA_TEST_CHECK(pool.submit(pool.alloc_id(), [&] {
            {
                std::lock_guard lk(mu);
                worker_entered = true;
            }
            cv.notify_all();
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return release; });
            ok_ran.fetch_add(1, std::memory_order_acq_rel);
        }));
        {
            std::unique_lock lk(mu);
            SEPPIA_TEST_CHECK(
                cv.wait_for(lk, std::chrono::seconds(5), [&] { return worker_entered; }));
        }

        const uint64_t id_cancel = pool.alloc_id();
        std::atomic<bool> cancelled_ran{false};
        SEPPIA_TEST_CHECK(pool.submit(id_cancel, [&] {
            cancelled_ran.store(true, std::memory_order_release);
        }));
        SEPPIA_TEST_CHECK(pool.submit(pool.alloc_id(), [] {
            throw std::runtime_error("simulated worker std exception");
        }));
        SEPPIA_TEST_CHECK(!pool.submit(pool.alloc_id(), [] {}));
        SEPPIA_TEST_CHECK(pool.cancel_queued(id_cancel));
        SEPPIA_TEST_CHECK(pool.submit(pool.alloc_id(), [] { throw 42; }));

        {
            std::lock_guard lk(mu);
            release = true;
        }
        cv.notify_all();

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (pool.caught_exceptions() < 2 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        SEPPIA_TEST_EQ(pool.caught_exceptions(), uint64_t{2});
        SEPPIA_TEST_CHECK(!cancelled_ran.load(std::memory_order_acquire));

        std::mutex done_mu;
        std::condition_variable done_cv;
        bool after_done = false;
        SEPPIA_TEST_CHECK(pool.submit([&] {
            {
                std::lock_guard lk(done_mu);
                after_done = true;
            }
            done_cv.notify_all();
        }));
        {
            std::unique_lock lk(done_mu);
            SEPPIA_TEST_CHECK(
                done_cv.wait_for(lk, std::chrono::seconds(5), [&] { return after_done; }));
        }
        SEPPIA_TEST_EQ(ok_ran.load(std::memory_order_acquire), 1);

        std::thread s1([&] { pool.stop(); });
        std::thread s2([&] { pool.stop(); });
        s1.join();
        s2.join();
        SEPPIA_TEST_CHECK(!pool.submit([] {}));
    };

    serve::TaskPool media_pool(1, "test_media", 2);
    exercise_pool(media_pool);
    serve::TaskPool swap_pool(1, "test_swap", 2);
    exercise_pool(swap_pool);
    ledger.record_positive("M3", "task_pools", "exception_safety_and_bounds", "state_conservation",
                           8);
}

void test_zdr_csprng_salt_and_caches(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    std::array<std::byte, 32> r1{};
    std::array<std::byte, 32> r2{};
    os::random_bytes(r1);
    os::random_bytes(r2);
    SEPPIA_TEST_CHECK(std::memcmp(r1.data(), r2.data(), r1.size()) != 0);

    std::unordered_set<uint64_t> seen_salts;
    for (int i = 0; i < 8; ++i) {
        const auto s = serve::Zdr::csprng_salt();
        SEPPIA_TEST_CHECK(s[0] != 0 || s[1] != 0);
        SEPPIA_TEST_CHECK(seen_salts.insert(s[0] ^ (s[1] * 0x9E3779B97F4A7C15ULL)).second);
    }

    const serve::Zdr zdr_on = serve::Zdr::make(true);
    SEPPIA_TEST_CHECK(zdr_on.active());
    SEPPIA_TEST_CHECK(!zdr_on.allows_cache());
    SEPPIA_TEST_CHECK(!zdr_on.allows_remote_fetch());
    SEPPIA_TEST_CHECK(!zdr_on.allows_telemetry_payload());
    const tier::TenantKey zt1 =
        zdr_on.derive_tenant("tenant-a", "key-a", tier::CacheIsolation::tenant);
    const tier::TenantKey zt2 =
        zdr_on.derive_tenant("tenant-a", "key-a", tier::CacheIsolation::tenant);
    SEPPIA_TEST_CHECK(!zt1.parkable && !zt2.parkable);
    SEPPIA_TEST_CHECK(zt1.ns != 0 && zt2.ns != 0 && zt1.ns != zt2.ns);

    const serve::Zdr zdr_off = serve::Zdr::make(false);
    SEPPIA_TEST_CHECK(!zdr_off.active());
    const tier::TenantKey ta1 =
        zdr_off.derive_tenant("tenant-a", "key-1", tier::CacheIsolation::tenant);
    const tier::TenantKey ta2 =
        zdr_off.derive_tenant("tenant-a", "key-1", tier::CacheIsolation::tenant);
    const tier::TenantKey tb =
        zdr_off.derive_tenant("tenant-b", "key-1", tier::CacheIsolation::tenant);
    const tier::TenantKey tk2 =
        zdr_off.derive_tenant("tenant-a", "key-2", tier::CacheIsolation::tenant);
    SEPPIA_TEST_CHECK(ta1.parkable && ta1.ns == ta2.ns);
    SEPPIA_TEST_CHECK(ta1.ns != tb.ns && ta1.ns != tk2.ns);

    serve::ServerOptions zopts;
    zopts.zdr = true;
    zopts.cache_isolation = tier::CacheIsolation::tenant;
    zopts.stats_history_capacity = 32;
    TestServer zts(make_reply_cfg(std::string(k_model_id), fmt, "zdr-reply"), fmt, zopts);
    SEPPIA_TEST_CHECK(zts.server.zdr().active());
    SEPPIA_TEST_CHECK(zts.server.zdr().salt[0] != 0 || zts.server.zdr().salt[1] != 0);

    const httplib::Headers thdr{{"X-Seppia-Cache-Namespace", "tenant-secret"}};
    const Json r_a = post_json(zts.cli, "/v1/chat/completions",
                               chat_req(k_model_id, "first secret prompt"), 200, thdr);
    const Json r_b = post_json(zts.cli, "/v1/chat/completions",
                               chat_req(k_model_id, "second secret prompt"), 200, thdr);
    SEPPIA_TEST_CHECK(r_a.contains("choices") && r_b.contains("choices"));

    const auto calls = zts.engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(!calls[0].cache_prompt && !calls[1].cache_prompt);
    SEPPIA_TEST_CHECK(!calls[0].cache_parkable && !calls[1].cache_parkable);
    SEPPIA_TEST_CHECK(calls[0].tenant_ns != calls[1].tenant_ns);

    const serve::CacheCounts counts = zts.server.caches().counts();
    SEPPIA_TEST_EQ(counts.image_entries, std::size_t{0});
    SEPPIA_TEST_EQ(counts.history_requests, std::size_t{0});
    SEPPIA_TEST_EQ(counts.log_entries, std::size_t{0});

    const Json hist = get_json(zts.cli, "/v1/stats/history", 200);
    SEPPIA_TEST_CHECK(hist.at("recent_requests").is_array() &&
                      hist.at("recent_requests").empty());
    zts.server.stop();

    constexpr std::string_view k_1x1_png_uri =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    serve::Caches non_zdr_caches(serve::Zdr::make(false), serve::ImageCacheConfig{.enabled = true});
    const vision::Limits lim{};
    (void)non_zdr_caches.image_cache().decode_data_uri(k_1x1_png_uri, lim, ta1.ns);
    (void)non_zdr_caches.image_cache().decode_data_uri(k_1x1_png_uri, lim, ta1.ns);
    (void)non_zdr_caches.image_cache().decode_data_uri(k_1x1_png_uri, lim, tb.ns);
    const serve::ImageCacheStats ist = non_zdr_caches.image_cache().stats();
    SEPPIA_TEST_EQ(ist.entries, std::size_t{2});
    SEPPIA_TEST_EQ(ist.hits, uint64_t{1});
    SEPPIA_TEST_EQ(ist.misses, uint64_t{2});
    non_zdr_caches.clear_transient();
    SEPPIA_TEST_EQ(non_zdr_caches.counts().image_entries, std::size_t{0});

    serve::Caches zdr_caches(serve::Zdr::make(true), serve::ImageCacheConfig{.enabled = true});
    SEPPIA_TEST_CHECK(zdr_caches.image_cache_for_request() == nullptr);
    (void)zdr_caches.image_cache().decode_data_uri(k_1x1_png_uri, lim, ta1.ns);
    SEPPIA_TEST_EQ(zdr_caches.counts().image_entries, std::size_t{0});

    ledger.record_positive("M7", "serve_zdr", "csprng_salt_and_zero_retention",
                           "state_conservation", 10);
    ledger.record_positive("M7", "serve_caches", "tenant_isolation", "state_conservation", 6);
}

void test_slot_pin_and_destroy_before_publish(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    struct LiveTracker {
        std::atomic<int> live{0};
        std::atomic<int> max_live{0};
        std::atomic<int> constructions{0};
        std::atomic<int> destructions{0};

        void on_construct() noexcept {
            const int cur = live.fetch_add(1, std::memory_order_acq_rel) + 1;
            constructions.fetch_add(1, std::memory_order_acq_rel);
            int prev = max_live.load(std::memory_order_relaxed);
            while (cur > prev && !max_live.compare_exchange_weak(
                                     prev, cur, std::memory_order_acq_rel,
                                     std::memory_order_relaxed)) {
            }
        }
        void on_destroy() noexcept {
            live.fetch_sub(1, std::memory_order_acq_rel);
            destructions.fetch_add(1, std::memory_order_acq_rel);
        }
    };

    auto tracker = std::make_shared<LiveTracker>();
    auto make_tracked_engine = [&](const std::string& id) {
        struct LifeToken {
            std::shared_ptr<LiveTracker> t;
            explicit LifeToken(std::shared_ptr<LiveTracker> tr) : t(std::move(tr)) {
                t->on_construct();
            }
            ~LifeToken() noexcept { t->on_destroy(); }
        };
        auto tok = std::make_shared<LifeToken>(tracker);
        ContractConfig cfg = make_reply_cfg(id, fmt, "swap-ok");
        cfg.on_start = [tok] {};
        return std::make_unique<ContractEngine>(std::move(cfg));
    };

    serve::ModelSpec spec;
    spec.id = "swap-model";
    spec.max_model_len = 8192;
    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& sp) -> serve::LoadedModel {
        return serve::LoadedModel{make_tracked_engine(sp.id), fmt};
    });
    SEPPIA_TEST_CHECK(router.load(spec.id).ok());
    SEPPIA_TEST_EQ(tracker->live.load(std::memory_order_acquire), 1);

    std::atomic<bool> reload_done{false};
    serve::RouterStatus reload_res{};
    {
        serve::SlotPin pin = router.pin_slot(spec.id);
        SEPPIA_TEST_CHECK(static_cast<bool>(pin));
        SEPPIA_TEST_CHECK(pin.handle() != nullptr);

        std::thread reloader([&] {
            reload_res = router.reload_with_loras(spec.id, {});
            reload_done.store(true, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        SEPPIA_TEST_CHECK(!reload_done.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(tracker->destructions.load(std::memory_order_acquire), 0);

        pin = {};
        reloader.join();
    }
    SEPPIA_TEST_CHECK(reload_res.ok());
    SEPPIA_TEST_EQ(tracker->max_live.load(std::memory_order_acquire), 1);
    SEPPIA_TEST_EQ(tracker->constructions.load(std::memory_order_acquire), 2);
    SEPPIA_TEST_EQ(tracker->destructions.load(std::memory_order_acquire), 1);

    std::atomic<bool> stop_readers{false};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&] {
            while (!stop_readers.load(std::memory_order_acquire)) {
                if (auto pin = router.pin_slot(spec.id)) {
                    SEPPIA_TEST_EQ(pin.handle()->model_id, spec.id);
                }
                auto acq = router.try_acquire_ready(spec.id);
                if (acq.status.ok()) {
                    SEPPIA_TEST_EQ(acq.pin->model_id, spec.id);
                }
                std::this_thread::yield();
            }
        });
    }
    for (int iter = 0; iter < 5; ++iter) {
        const auto r = router.reload_with_loras(spec.id, {});
        SEPPIA_TEST_CHECK(r.ok());
    }
    stop_readers.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();

    SEPPIA_TEST_EQ(tracker->max_live.load(std::memory_order_acquire), 1);
    SEPPIA_TEST_EQ(tracker->live.load(std::memory_order_acquire), 1);
    router.close();
    SEPPIA_TEST_EQ(tracker->live.load(std::memory_order_acquire), 0);

    ledger.record_positive("M3", "model_router", "slot_pin_destroy_before_publish",
                           "state_conservation", 8);
    ledger.record_positive("M7", "model_router", "zero_overlap_engine_swap", "state_conservation",
                           4);
}

void test_seven_step_sigterm_unwind_under_load(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    std::mutex stream_mu;
    std::condition_variable stream_cv;
    bool stream_started = false;

    std::mutex swap_mu;
    std::condition_variable swap_cv;
    bool release_swap = false;

    serve::ModelSpec m1;
    m1.id = "unwind-m1";
    m1.max_model_len = 8192;
    serve::ModelSpec m2;
    m2.id = "unwind-m2";
    m2.max_model_len = 8192;

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.queue_timeout_s = 10.0;
    serve::ModelRouter router(
        {m1, m2}, ropts, [&](const serve::ModelSpec& sp) -> serve::LoadedModel {
            if (sp.id == m2.id) {
                std::unique_lock lk(swap_mu);
                swap_cv.wait_for(lk, std::chrono::seconds(2), [&] { return release_swap; });
            }
            ContractConfig cfg = make_reply_cfg(sp.id, fmt, "stream token sequence");
            if (sp.id == m1.id) {
                cfg.default_tokens.assign(40, 101);
                cfg.token_delay_s = 0.03;
                cfg.on_start = [&] {
                    {
                        std::lock_guard lk(stream_mu);
                        stream_started = true;
                    }
                    stream_cv.notify_all();
                };
            }
            return serve::LoadedModel{std::make_unique<ContractEngine>(std::move(cfg)), fmt};
        });
    SEPPIA_TEST_CHECK(router.load(m1.id).ok());

    serve::ServerOptions sopts;
    sopts.separate_admin_listener = true;
    sopts.stats_history_capacity = 32;
    sopts.stats_history_interval_ms = 20;
    serve::Server server(router, sopts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    struct StopScope {
        serve::Server& srv;
        ~StopScope() noexcept { srv.stop(); }
    } stop_scope{server};

    httplib::Client pub_ka("127.0.0.1", server.port());
    pub_ka.set_keep_alive(true);
    pub_ka.set_connection_timeout(5, 0);
    pub_ka.set_read_timeout(10, 0);
    SEPPIA_TEST_EQ(get_raw(pub_ka, "/health", 200).status, 200);

    std::atomic<int> sse_status{0};
    std::atomic<int> swap_status{0};
    std::atomic<int> admin_sse_status{0};

    std::thread sse_thread([&] {
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(10, 0);
        const Json req = chat_req(m1.id, "slow stream", {{"stream", true}, {"max_tokens", 32}});
        const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        sse_status.store(res ? res->status : -1, std::memory_order_release);
    });
    {
        std::unique_lock lk(stream_mu);
        SEPPIA_TEST_CHECK(
            stream_cv.wait_for(lk, std::chrono::seconds(5), [&] { return stream_started; }));
    }

    std::thread swap_thread([&] {
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(10, 0);
        const Json req = chat_req(m2.id, "trigger swap", {{"max_tokens", 4}});
        const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        swap_status.store(res ? res->status : -1, std::memory_order_release);
    });

    std::thread admin_sse_thread([&] {
        httplib::Client cli("127.0.0.1", server.admin_port());
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(10, 0);
        const auto res = cli.Get("/admin/events");
        admin_sse_status.store(res ? res->status : -1, std::memory_order_release);
    });
    const auto sub_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (server.stats_history().sse_subscriber_count() == 0 &&
           std::chrono::steady_clock::now() < sub_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    std::thread drain_thread([&] { server.start_drain(0.25); });
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (server.phase() != serve::ServerPhase::draining &&
           server.phase() != serve::ServerPhase::stopped &&
           std::chrono::steady_clock::now() < drain_deadline) {
        std::this_thread::yield();
    }

    if (server.phase() == serve::ServerPhase::draining) {
        const auto drain_503 = pub_ka.Post(
            "/v1/chat/completions", chat_req(m1.id, "rejected during drain").dump(),
            "application/json");
        if (drain_503 != nullptr) {
            SEPPIA_TEST_EQ(drain_503->status, 503);
            SEPPIA_TEST_EQ(drain_503->get_header_value("Retry-After"), std::string("2"));
        }
        httplib::Client fresh_cli("127.0.0.1", server.port());
        fresh_cli.set_connection_timeout(1, 0);
        fresh_cli.set_read_timeout(1, 0);
        const auto fresh_res = fresh_cli.Get("/health");
        SEPPIA_TEST_CHECK(fresh_res == nullptr || fresh_res->status == 503);
    }

    {
        std::lock_guard lk(swap_mu);
        release_swap = true;
    }
    swap_cv.notify_all();

    drain_thread.join();
    sse_thread.join();
    swap_thread.join();
    admin_sse_thread.join();

    SEPPIA_TEST_EQ(server.phase(), serve::ServerPhase::stopped);
    SEPPIA_TEST_CHECK(sse_status.load(std::memory_order_acquire) != 500);
    SEPPIA_TEST_CHECK(swap_status.load(std::memory_order_acquire) != 500);
    SEPPIA_TEST_CHECK(admin_sse_status.load(std::memory_order_acquire) != 500);
    SEPPIA_TEST_EQ(server.stats_history().sse_subscriber_count(), std::size_t{0});
    SEPPIA_TEST_EQ(router.ready_count(), 0);
    server.stop();

    ledger.record_positive("M3", "server_shutdown", "seven_step_unwind_under_load",
                           "state_conservation", 7);
}

void test_butcher_stop_accept_vs_stop_reactors_race(MatrixLedger& ledger) {
    for (int iter = 0; iter < 8; ++iter) {
        std::atomic<bool> in_fast{false};
        serve::AsyncServerOptions opts;
        opts.reactor_shards = 1;
        opts.parse_threads = 1;
        struct PinRoutes final : serve::HttpRoutes {
            std::atomic<bool>& in_fast;
            explicit PinRoutes(std::atomic<bool>& flag) : in_fast(flag) {}
            bool is_fast(const serve::HttpRequest&) const noexcept override { return true; }
            serve::HttpResponse on_fast(const serve::HttpRequest&) override {
                in_fast.store(true, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                return serve::HttpResponse{};
            }
            void on_async(serve::HttpRequest, serve::AsyncResponseHandle h) override {
                h.send(serve::HttpResponse{});
            }
        } routes{in_fast};
        serve::AsyncServer srv(opts, routes);
        SEPPIA_TEST_CHECK(srv.bind("127.0.0.1", 0));
        srv.start();

        std::thread client([&] {
            httplib::Client cli("127.0.0.1", srv.port());
            cli.set_connection_timeout(2, 0);
            cli.set_read_timeout(2, 0);
            (void)cli.Get("/pin");
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!in_fast.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        std::thread t1([&] { srv.stop_reactors(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        std::thread t2([&] { srv.stop_accept(); });
        t1.join();
        t2.join();
        client.join();
    }
    ledger.record_positive("M3", "async_server", "stop_accept_vs_stop_reactors_race",
                           "state_conservation", 8);
}

void test_butcher_admin_cancel_queued_swap_returns_503(const text::ChatFormat& fmt,
                                                       MatrixLedger& ledger) {
    std::mutex load_mu;
    std::condition_variable load_cv;
    bool m2_started = false;
    bool release_m2 = false;

    serve::ModelSpec m1{.id = "qcancel-m1", .max_model_len = 4096};
    serve::ModelSpec m2{.id = "qcancel-m2", .max_model_len = 4096};
    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.queue_timeout_s = 10.0;
    serve::ModelRouter router({m1, m2}, ropts, [&](const serve::ModelSpec& sp) -> serve::LoadedModel {
        if (sp.id == m2.id) {
            {
                std::lock_guard lk(load_mu);
                m2_started = true;
            }
            load_cv.notify_all();
            std::unique_lock lk(load_mu);
            load_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_m2; });
        }
        return serve::LoadedModel{std::make_unique<ContractEngine>(make_reply_cfg(sp.id, fmt, "ok")),
                                  fmt};
    });
    SEPPIA_TEST_CHECK(router.load(m1.id).ok());

    serve::ServerOptions sopts;
    sopts.separate_admin_listener = true;
    serve::Server server(router, sopts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    struct StopScope {
        serve::Server& srv;
        ~StopScope() noexcept { srv.stop(); }
    } stop_scope{server};

    std::vector<std::thread> blockers;
    for (int i = 0; i < 4; ++i) {
        blockers.emplace_back([&, i] {
            httplib::Client cli("127.0.0.1", server.port());
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(10, 0);
            httplib::Headers h{{"X-Request-Id", "req-blk-" + std::to_string(i)}};
            (void)cli.Post("/v1/chat/completions", h, chat_req(m2.id, "blk").dump(),
                           "application/json");
        });
    }
    {
        std::unique_lock lk(load_mu);
        SEPPIA_TEST_CHECK(
            load_cv.wait_for(lk, std::chrono::seconds(5), [&] { return m2_started; }));
    }
    httplib::Client admin("127.0.0.1", server.admin_port());
    admin.set_connection_timeout(5, 0);
    admin.set_read_timeout(5, 0);
    for (int i = 0; i < 200; ++i) {
        const auto r = admin.Get("/admin/requests");
        if (r && r->status == 200 && Json::parse(r->body).at("requests").size() >= 4) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    std::atomic<int> req5_status{-1};
    std::string req5_body;
    std::thread t5([&] {
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(3, 0);
        httplib::Headers h{{"X-Request-Id", "req-queued-5"}};
        const auto res = cli.Post("/v1/chat/completions", h, chat_req(m2.id, "victim").dump(),
                                  "application/json");
        if (res) {
            req5_status.store(res->status, std::memory_order_release);
            req5_body = res->body;
        }
    });
    for (int i = 0; i < 200; ++i) {
        const auto r = admin.Get("/admin/requests");
        if (r && r->status == 200 && r->body.find("req-queued-5") != std::string::npos) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto cres = admin.Post("/admin/requests/req-queued-5/cancel", "{}", "application/json");
    SEPPIA_TEST_CHECK(cres != nullptr && cres->status == 200);
    t5.join();
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    SEPPIA_TEST_EQ(req5_status.load(std::memory_order_acquire), 503);
    SEPPIA_TEST_CHECK(req5_body.find("request_cancelled") != std::string::npos);
    SEPPIA_TEST_CHECK(elapsed_s < 1.5);

    {
        std::lock_guard lk(load_mu);
        release_m2 = true;
    }
    load_cv.notify_all();
    for (auto& b : blockers) b.join();
    server.stop();
    ledger.record_positive("M3", "admin_cancel", "queued_swap_returns_503_immediately",
                           "golden_wire", 4);
}

void test_butcher_adopt_loaded_vs_close(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    auto live_engines = std::make_shared<std::atomic<int>>(0);
    auto make_tracked = [&](const std::string& id) {
        struct LifeTok {
            std::shared_ptr<std::atomic<int>> c;
            explicit LifeTok(std::shared_ptr<std::atomic<int>> p) : c(std::move(p)) {
                c->fetch_add(1, std::memory_order_acq_rel);
            }
            ~LifeTok() noexcept { c->fetch_sub(1, std::memory_order_acq_rel); }
        };
        auto tok = std::make_shared<LifeTok>(live_engines);
        ContractConfig cfg = make_reply_cfg(id, fmt, "v");
        cfg.on_start = [tok] {};
        return std::make_unique<ContractEngine>(std::move(cfg));
    };

    serve::ModelSpec m1{.id = "adopt-close-m1", .max_model_len = 4096};
    serve::RouterOptions ropts;
    serve::ModelRouter router({m1}, ropts);
    router.adopt_loaded(m1.id, make_tracked(m1.id), fmt);
    SEPPIA_TEST_EQ(live_engines->load(std::memory_order_acquire), 1);

    auto acq = router.try_acquire_ready(m1.id);
    SEPPIA_TEST_CHECK(acq.status.ok());

    std::thread adopter([&] { router.adopt_loaded(m1.id, make_tracked(m1.id), fmt); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    acq.pin.release();
    router.close();
    adopter.join();

    SEPPIA_TEST_EQ(router.ready_count(), 0);
    SEPPIA_TEST_EQ(live_engines->load(std::memory_order_acquire), 0);

    router.adopt_loaded(m1.id, make_tracked(m1.id), fmt);
    SEPPIA_TEST_EQ(router.ready_count(), 0);
    SEPPIA_TEST_EQ(live_engines->load(std::memory_order_acquire), 0);
    ledger.record_positive("M3", "model_router", "adopt_loaded_vs_close_zero_leak",
                           "state_conservation", 5);
}

void test_butcher_sigterm_admin_drain_and_resume_locked(const text::ChatFormat& fmt,
                                                        MatrixLedger& ledger) {
    std::mutex start_mu;
    std::condition_variable start_cv;
    bool req_started = false;

    ContractConfig cfg = make_reply_cfg("sig-m1", fmt, "slow");
    cfg.default_tokens.assign(40, 101);
    cfg.token_delay_s = 0.025;
    cfg.on_start = [&] {
        {
            std::lock_guard lk(start_mu);
            req_started = true;
        }
        start_cv.notify_all();
    };

    serve::ModelSpec m1{.id = "sig-m1", .max_model_len = 4096};
    serve::RouterOptions ropts;
    serve::ModelRouter router({m1}, ropts);
    router.adopt_loaded(m1.id, std::make_unique<ContractEngine>(std::move(cfg)), fmt);

    serve::ServerOptions sopts;
    sopts.separate_admin_listener = true;
    serve::Server server(router, sopts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    struct StopScope {
        serve::Server& srv;
        ~StopScope() noexcept { srv.stop(); }
    } stop_scope{server};

    httplib::Client pub_ka("127.0.0.1", server.port());
    pub_ka.set_keep_alive(true);
    pub_ka.set_connection_timeout(5, 0);
    pub_ka.set_read_timeout(5, 0);
    SEPPIA_TEST_EQ(get_raw(pub_ka, "/health", 200).status, 200);

    httplib::Client adm_ka("127.0.0.1", server.admin_port());
    adm_ka.set_keep_alive(true);
    adm_ka.set_connection_timeout(5, 0);
    adm_ka.set_read_timeout(5, 0);
    SEPPIA_TEST_EQ(get_raw(adm_ka, "/admin/requests", 200).status, 200);

    std::thread slow_req([&] {
        httplib::Client c("127.0.0.1", server.port());
        c.set_connection_timeout(5, 0);
        c.set_read_timeout(10, 0);
        (void)c.Post("/v1/chat/completions", chat_req(m1.id, "hi", {{"max_tokens", 40}}).dump(),
                     "application/json");
    });
    {
        std::unique_lock lk(start_mu);
        SEPPIA_TEST_CHECK(
            start_cv.wait_for(lk, std::chrono::seconds(5), [&] { return req_started; }));
    }

    std::thread drain_t([&] { server.start_drain(2.0); });
    const auto dline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (server.phase() != serve::ServerPhase::draining &&
           server.phase() != serve::ServerPhase::stopped &&
           std::chrono::steady_clock::now() < dline) {
        std::this_thread::yield();
    }
    SEPPIA_TEST_EQ(server.phase(), serve::ServerPhase::draining);

    const auto res_resume = adm_ka.Post("/admin/resume", "{}", "application/json");
    SEPPIA_TEST_CHECK(res_resume != nullptr && res_resume->status == 409);
    const auto res_readyz = pub_ka.Get("/readyz");
    SEPPIA_TEST_CHECK(res_readyz != nullptr && res_readyz->status == 503);
    SEPPIA_TEST_EQ(server.phase(), serve::ServerPhase::draining);

    std::atomic<int> adm_drain_status{0};
    std::thread adm_drain_t([&] {
        const auto r = adm_ka.Post("/admin/drain", "{\"wait\":true,\"timeout_s\":5.0}",
                                   "application/json");
        adm_drain_status.store(r ? r->status : -1, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    const auto stop_t0 = std::chrono::steady_clock::now();
    server.stop();
    drain_t.join();
    adm_drain_t.join();
    slow_req.join();
    const double stop_elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - stop_t0).count();

    SEPPIA_TEST_EQ(server.phase(), serve::ServerPhase::stopped);
    SEPPIA_TEST_CHECK(stop_elapsed_s < 1.5);
    SEPPIA_TEST_CHECK(adm_drain_status.load(std::memory_order_acquire) != 500);
    ledger.record_positive("M3", "server_shutdown", "sigterm_blocks_resume_and_unblocks_admin_drain",
                           "state_conservation", 6);
}

void test_http_400_403_413_boundaries(const text::ChatFormat& fmt, MatrixLedger& ledger) {
    auto raw_status = [](int port, std::string_view wire, std::string* body_out = nullptr) -> int {
        OwnedSocket sock(connect_raw(port));
        send_all(sock.fd, wire);
        std::string resp;
        char buf[2048];
        for (;;) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<std::size_t>(n));
        }
        if (body_out) {
            const std::size_t sep = resp.find("\r\n\r\n");
            *body_out = sep == std::string::npos ? std::string{} : resp.substr(sep + 4);
        }
        const std::size_t sp = resp.find(' ');
        if (sp == std::string::npos || sp + 4 > resp.size()) return 0;
        return std::atoi(resp.substr(sp + 1, 3).c_str());
    };

    serve::ModelSpec m1{.id = "bounds-m1", .max_model_len = 4096};
    serve::RouterOptions ropts;
    serve::ModelRouter router({m1}, ropts);
    router.adopt_loaded(
        m1.id, std::make_unique<ContractEngine>(make_reply_cfg(m1.id, fmt, "ok")), fmt);

    // Server A: tight 4 KiB max_body_bytes for wire 400 / 403 / 413 checks.
    {
        serve::ServerOptions sopts;
        sopts.model_id = m1.id;
        sopts.separate_admin_listener = true;
        sopts.admin_host = "127.0.0.1";
        sopts.admin_api_key = "adm-b-key";
        sopts.http.max_body_bytes = 4096;
        serve::Server server(router, sopts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        struct StopScope {
            serve::Server& srv;
            ~StopScope() noexcept { srv.stop(); }
        } stop_scope{server};

        const int pub_port = server.port();
        const int adm_port = server.admin_port();

        // 400 wire boundaries.
        SEPPIA_TEST_EQ(raw_status(pub_port, "BADLINE\r\n\r\n"), 400);
        SEPPIA_TEST_EQ(
            raw_status(pub_port, "GET /livez HTTP/2.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
            400);
        SEPPIA_TEST_EQ(
            raw_status(pub_port,
                       "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\n"
                       "Connection: close\r\n\r\n"),
            400);
        SEPPIA_TEST_EQ(
            raw_status(pub_port,
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       "Content-Length: 2\r\nContent-Length: 4\r\nConnection: close\r\n\r\n{}"),
            400);
        SEPPIA_TEST_EQ(
            raw_status(pub_port,
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       "Transfer-Encoding: chunked\r\nContent-Length: 2\r\n"
                       "Connection: close\r\n\r\n0\r\n\r\n"),
            400);

        httplib::Client pub("127.0.0.1", pub_port);
        pub.set_read_timeout(5, 0);
        for (const char* path :
             {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"}) {
            const auto r = pub.Post(path, "{not-valid-json", "application/json");
            SEPPIA_TEST_CHECK(r != nullptr && r->status == 400);
        }

        // 403 admin listener boundaries: OPTIONS, bad Host, cross-origin Origin, disabled LoRA.
        SEPPIA_TEST_EQ(
            raw_status(adm_port,
                       "OPTIONS /admin/requests HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       "X-Admin-Key: adm-b-key\r\nConnection: close\r\n\r\n"),
            403);
        SEPPIA_TEST_EQ(
            raw_status(adm_port,
                       "GET /admin/requests HTTP/1.1\r\nHost: evil.example\r\n"
                       "X-Admin-Key: adm-b-key\r\nConnection: close\r\n\r\n"),
            403);
        SEPPIA_TEST_EQ(
            raw_status(adm_port,
                       "GET /admin/requests HTTP/1.1\r\nHost: 127.0.0.1:" +
                           std::to_string(adm_port) +
                           "\r\nOrigin: https://evil.example\r\n"
                           "X-Admin-Key: adm-b-key\r\nConnection: close\r\n\r\n"),
            403);
        httplib::Client adm("127.0.0.1", adm_port);
        adm.set_read_timeout(5, 0);
        const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-b-key"}};
        const auto lora_403 = adm.Post("/admin/lora/load", adm_hdr,
                                       R"({"adapter_id":"a1","path":"a1.safetensors"})",
                                       "application/json");
        SEPPIA_TEST_CHECK(lora_403 != nullptr && lora_403->status == 403);

        // 413 boundaries on public listener: exact 4096 bytes OK, 4097 bytes -> 413.
        std::string exact_chat = chat_req(m1.id, "hi", {{"max_tokens", 2}}).dump();
        SEPPIA_TEST_CHECK(exact_chat.size() < 4096u);
        exact_chat.insert(exact_chat.size() - 1, 4096u - exact_chat.size(), ' ');
        SEPPIA_TEST_EQ(exact_chat.size(), std::size_t{4096});
        const auto exact_ok = pub.Post("/v1/chat/completions", exact_chat, "application/json");
        SEPPIA_TEST_CHECK(exact_ok != nullptr && exact_ok->status == 200);

        std::string oai_413_body;
        SEPPIA_TEST_EQ(
            raw_status(pub_port,
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       "Content-Type: application/json\r\nContent-Length: 4097\r\n"
                       "Connection: close\r\n\r\n",
                       &oai_413_body),
            413);
        SEPPIA_TEST_CHECK(Json::parse(oai_413_body).contains("error"));

        std::string anth_413_body;
        SEPPIA_TEST_EQ(
            raw_status(pub_port,
                       "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       "Content-Type: application/json\r\nContent-Length: 4097\r\n"
                       "Connection: close\r\n\r\n",
                       &anth_413_body),
            413);
        SEPPIA_TEST_EQ(Json::parse(anth_413_body).at("error").at("type").get<std::string>(),
                       std::string("request_too_large"));

        const std::string chunk_over =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            "1001\r\n" +
            std::string(4097, 'a') + "\r\n0\r\n\r\n";
        SEPPIA_TEST_EQ(raw_status(pub_port, chunk_over), 413);
    }

    // Server B: default 32 MiB reactor cap; verify admin route 64 KiB boundary (exact vs +1).
    {
        serve::ModelRouter router_b({m1}, ropts);
        router_b.adopt_loaded(
            m1.id, std::make_unique<ContractEngine>(make_reply_cfg(m1.id, fmt, "ok")), fmt);
        serve::ServerOptions sopts;
        sopts.model_id = m1.id;
        sopts.separate_admin_listener = true;
        sopts.admin_host = "127.0.0.1";
        sopts.admin_api_key = "adm-b-key";
        serve::Server server(router_b, sopts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        struct StopScope {
            serve::Server& srv;
            ~StopScope() noexcept { srv.stop(); }
        } stop_scope{server};

        httplib::Client adm("127.0.0.1", server.admin_port());
        adm.set_read_timeout(5, 0);
        const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-b-key"}};

        std::string exact_admin = "{";
        exact_admin.append(serve::k_admin_route_max_body_bytes - 2, ' ');
        exact_admin.push_back('}');
        const auto ok_64k = adm.Post("/admin/cache/flush", adm_hdr, exact_admin, "application/json");
        SEPPIA_TEST_CHECK(ok_64k != nullptr && ok_64k->status == 200);

        const std::string over_64k(serve::k_admin_route_max_body_bytes + 1, ' ');
        const auto rej_64k = adm.Post("/admin/cache/flush", adm_hdr, over_64k, "application/json");
        SEPPIA_TEST_CHECK(rej_64k != nullptr && rej_64k->status == 413);
    }

    ledger.record_positive("M3", "http_boundaries", "status_400_403_413_exact_limits",
                           "golden_wire", 16);
}

}  // namespace

int main() {
    return seppia::test::run("serve_route_contract", [] {
        MatrixLedger ledger("serve_route_contract");
        const text::ChatFormat fmt = make_inkling2_test_format();
        test_route_table_invariants(ledger);
        test_openapi_parity(ledger);
        test_mode_a_and_mode_b_matrix(fmt, ledger);
        test_issue_594_anthropic_forward_compat(fmt, ledger);
        test_drain_and_zdr_and_lora_jail(fmt, ledger);
        test_concurrent_burst(fmt, ledger);
        test_write_buf_sliding_backpressure(ledger);
        test_task_pool_exception_safety_and_bounds(ledger);
        test_zdr_csprng_salt_and_caches(fmt, ledger);
        test_slot_pin_and_destroy_before_publish(fmt, ledger);
        test_seven_step_sigterm_unwind_under_load(fmt, ledger);
        test_butcher_stop_accept_vs_stop_reactors_race(ledger);
        test_butcher_admin_cancel_queued_swap_returns_503(fmt, ledger);
        test_butcher_adopt_loaded_vs_close(fmt, ledger);
        test_butcher_sigterm_admin_drain_and_resume_locked(fmt, ledger);
        test_http_400_403_413_boundaries(fmt, ledger);
        ledger.flush();
    });
}
