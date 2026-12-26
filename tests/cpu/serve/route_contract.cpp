#include "core/log.h"
#include "core/os.h"
#include "inkling2_chat_fixture.h"
#include "matrix_ledger.h"
#include "serve/admin.h"
#include "serve/auth.h"
#include "serve/http.h"
#include "serve/openapi.h"
#include "serve/routes.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <exception>
#include <filesystem>
#include <memory>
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
    struct StopGuard {
        serve::Server& srv;
        ~StopGuard() noexcept { srv.stop(); }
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

    ts.server.begin_drain(0.1);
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
        ledger.flush();
    });
}
