#include "kernels/moe/moe.h"
#include "weights/tile_layout.h"
#include "mem/admission.h"
#include "core/log.h"
#include "core/os.h"
#include "weights/io/pack_v3.h"
#include "core/perf.h"
#include "pack_v3_writer.h"
#include "contract_runtime.h"
#include "engine/kv_pool.h"
#include "engine/options.h"
#include "engine/scheduler.h"
#include "inkling2_chat_fixture.h"
#include "kernels/common/attr_cache.h"
#include "seppia/weights.h"
#include "kernels/dense/dense.h"
#include "moe/cache_plan.h"
#include "nn/dispatch.h"
#include "models/common/model.h"
#include "weights/nvfp4_reorder.h"
#include "spec/plan/mtp.h"
#include "models/qwen4/ple.h"
#include "plan_fixtures.h"
#include "qwen4_chat_fixture.h"
#include "seppia/gpu.h"
#include "mem/plan.h"
#include "serve/history.h"
#include "serve/http.h"
#include "serve/metrics.h"
#include "serve/router.h"
#include "serve/telemetry.h"
#include "serve_fixture.h"
#include "test_support.h"
#include "text/grammar.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "tier/disk.h"
#include "tier/chunked_slab.h"
#include "tier/slab.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::engine;
using Json = nlohmann::json;

constexpr auto k_sync_timeout = std::chrono::seconds(10);

class StartGate {
  public:
    explicit StartGate(int target_count) : target_(target_count) {}

    void arrive_and_wait() {
        std::unique_lock lock(mu_);
        if (++arrived_ >= target_) {
            cv_.notify_all();
            return;
        }
        cv_.wait(lock, [&] { return arrived_ >= target_; });
    }

  private:
    const int target_;
    int arrived_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
};

void join_all(std::vector<std::thread>& threads) {
    for (std::thread& t : threads) {
        if (t.joinable()) t.join();
    }
}

template <class Fn>
void run_concurrent_pair(Fn&& fn) {
    StartGate gate(2);
    auto run = [&] {
        gate.arrive_and_wait();
        fn();
    };
    std::thread a(run);
    std::thread b(run);
    a.join();
    b.join();
}

httplib::Client make_client(int port, int read_timeout_s = 30) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(10, 0);
    cli.set_read_timeout(read_timeout_s, 0);
    return cli;
}

text::ChatFormat make_inkling2_test_format() { return test::make_inkling2_test_format(); }

void test_kernel_attr_cache_stress() {
    using kernels::KernelAttrKind;
    using kernels::detail::KernelAttrCache;
    using kernels::detail::k_carveout_default;
    using kernels::detail::k_carveout_unset;

    constexpr int k_threads = 16;
    constexpr std::array<int, 4> k_smem_sizes = {32768, 65536, 98304, 131072};
    constexpr std::array<int, 4> k_carveouts = {k_carveout_default, 0, 50, 100};
    std::array<int, 8> dummy_kernels{};

    {
        KernelAttrCache<64, 4> cache;
        std::mutex rec_mu;
        std::map<std::pair<int, const void*>, std::vector<int>> smem_history;
        std::map<std::pair<int, const void*>, int> last_carveout;
        std::map<std::pair<int, const void*>, int> cluster_calls;
        std::atomic<int> total_calls{0};

        auto recorder = [&](int dev, const void* fn, KernelAttrKind kind, int value) {
            total_calls.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock(rec_mu);
            const auto key = std::make_pair(dev, fn);
            if (kind == KernelAttrKind::max_dynamic_smem) {
                auto& hist = smem_history[key];
                if (!hist.empty()) SEPPIA_TEST_CHECK(value > hist.back());
                hist.push_back(value);
            } else if (kind == KernelAttrKind::preferred_carveout) {
                last_carveout[key] = value;
            } else {
                SEPPIA_TEST_EQ(value, 1);
                ++cluster_calls[key];
            }
        };

        StartGate gate(k_threads);
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                for (int iter = 0; iter < 256; ++iter) {
                    const int dev = (iter / 16) & 3;
                    const void* fn = &dummy_kernels[static_cast<std::size_t>((iter / 4) & 3)];
                    const int smem =
                        k_smem_sizes[static_cast<std::size_t>((t + iter) % k_smem_sizes.size())];
                    const int carve =
                        k_carveouts[static_cast<std::size_t>((t * 3 + iter) % k_carveouts.size())];
                    cache.configure(dev, fn, smem, carve, ((t + iter) & 1) == 0, recorder);
                }
            });
        }
        join_all(workers);

        for (int dev = 0; dev < 4; ++dev) {
            for (std::size_t k = 0; k < 4; ++k) {
                const auto key = std::make_pair(dev, static_cast<const void*>(&dummy_kernels[k]));
                const auto hist_it = smem_history.find(key);
                SEPPIA_TEST_CHECK(hist_it != smem_history.end() && !hist_it->second.empty());
                SEPPIA_TEST_EQ(hist_it->second.back(), 131072);
                SEPPIA_TEST_EQ(cluster_calls[key], 1);
            }
        }

        const int calls_before_probe = total_calls.load(std::memory_order_acquire);
        for (int dev = 0; dev < 4; ++dev) {
            for (std::size_t k = 0; k < 4; ++k) {
                const void* fn = &dummy_kernels[k];
                const auto key = std::make_pair(dev, fn);
                for (const int smem : k_smem_sizes) {
                    cache.configure(dev, fn, smem, last_carveout.at(key), true, recorder);
                }
            }
        }
        SEPPIA_TEST_EQ(total_calls.load(std::memory_order_acquire), calls_before_probe);
    }

    {
        KernelAttrCache<16, 4> small_cache;
        std::array<int, 32> overflow_kernels{};
        std::mutex rec_mu;
        std::unordered_set<const void*> seen;
        std::atomic<int> calls{0};

        auto recorder = [&](int dev, const void* fn, KernelAttrKind kind, int value) {
            SEPPIA_TEST_EQ(dev, 0);
            SEPPIA_TEST_CHECK(kind == KernelAttrKind::max_dynamic_smem);
            SEPPIA_TEST_EQ(value, 65536);
            calls.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock(rec_mu);
            seen.insert(fn);
        };

        StartGate gate(k_threads);
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                for (int pass = 0; pass < 4; ++pass) {
                    for (std::size_t i = 0; i < overflow_kernels.size(); ++i) {
                        const std::size_t idx =
                            (i + static_cast<std::size_t>(t)) % overflow_kernels.size();
                        small_cache.configure(0, &overflow_kernels[idx], 65536, k_carveout_unset,
                                              false, recorder);
                    }
                }
            });
        }
        join_all(workers);

        SEPPIA_TEST_EQ(seen.size(), overflow_kernels.size());
        SEPPIA_TEST_CHECK(calls.load(std::memory_order_acquire) >=
                          static_cast<int>(overflow_kernels.size()));
    }

    {
        KernelAttrCache<16, 4> edge_cache;
        int edge_calls = 0;
        int last_val = -999;
        auto recorder = [&](int, const void*, KernelAttrKind, int val) {
            ++edge_calls;
            last_val = val;
        };

        edge_cache.configure(0, nullptr, 65536, 100, true, recorder);
        edge_cache.configure(0, &dummy_kernels[0], -1, k_carveout_unset, false, recorder);
        SEPPIA_TEST_EQ(edge_calls, 0);

        for (int bad_dev : {-1, 4, kernels::k_max_cuda_devices}) {
            edge_cache.configure(bad_dev, &dummy_kernels[0], 65536, k_carveout_unset, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 3);

        for (int pass = 0; pass < 2; ++pass) {
            edge_cache.configure(0, &dummy_kernels[1], 65536, k_carveout_unset, false, recorder);
            edge_cache.configure(1, &dummy_kernels[1], 65536, k_carveout_unset, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 5);

        const int int_max = (std::numeric_limits<int>::max)();
        for (int smem : {0, 0, int_max, int_max}) {
            edge_cache.configure(0, &dummy_kernels[3], smem, k_carveout_unset, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 7);
        SEPPIA_TEST_EQ(last_val, int_max);

        for (int carve : {k_carveout_default, k_carveout_default, k_carveout_unset - 1, int_max,
                          k_carveout_default}) {
            edge_cache.configure(0, &dummy_kernels[4], -1, carve, false, recorder);
        }
        SEPPIA_TEST_EQ(edge_calls, 10);

        bool threw = false;
        try {
            edge_cache.configure(2, &dummy_kernels[2], 65536, k_carveout_unset, false,
                                 [](int, const void*, KernelAttrKind, int) {
                                     throw std::runtime_error("injected failure");
                                 });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
        edge_cache.configure(2, &dummy_kernels[2], 65536, k_carveout_unset, false, recorder);
        edge_cache.configure(2, &dummy_kernels[2], 65536, k_carveout_unset, false, recorder);
        SEPPIA_TEST_EQ(edge_calls, 11);
    }
}

void run_grammar_stress_for_format(const text::ChatFormat& fmt, bool is_qwen) {
    text::GrammarCache engine(fmt);
    const std::vector<int32_t> prefill = fmt.no_thinking_prefill();
    const int vocab_size = static_cast<int>(fmt.tokenizer().vocab_size());
    const int bitmask_words = (vocab_size + 31) / 32;
    const int32_t lbrace = fmt.tokenizer().encode("{", false)[0];

    const nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"([
        {"type":"function","function":{"name":"get_weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        {"type":"function","function":{"name":"calc","parameters":{
            "type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}}}
    ])");

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            std::vector<uint32_t> mask(static_cast<std::size_t>(bitmask_words), 0u);
            gate.arrive_and_wait();
            try {
                for (int iter = 0; iter < 4; ++iter) {
                    const int mode = (t + iter) % 4;
                    std::shared_ptr<TokenConstraint> c;
                    if (mode == 0) {
                        c = engine.create_constraint({text::ResponseFormatKind::json_object, "", false},
                                                     prefill);
                    } else if (mode == 1) {
                        const std::string k = "k" + std::to_string(t);
                        c = engine.create_constraint(
                            {text::ResponseFormatKind::json_schema,
                             R"({"type":"object","properties":{")" + k +
                                 R"(":{"type":"integer"}},"required":[")" + k +
                                 R"("],"additionalProperties":false})",
                             true},
                            prefill);
                    } else if (mode == 2) {
                        text::ToolChoice tc{};
                        tc.kind = (t & 1) ? text::ToolChoiceKind::required : text::ToolChoiceKind::named;
                        tc.function_name = "get_weather";
                        c = engine.create_tool_constraint(tc, tools, (iter & 1) == 0, is_qwen, prefill);
                    } else {
                        auto inner = engine.create_constraint(
                            {text::ResponseFormatKind::json_object, "", false}, {});
                        c = engine.wrap_thinking_budget(
                            text::ThinkingBudget{4 + (t % 3), 8}, {}, std::move(inner));
                    }

                    if (!c) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    const int mark = c->checkpoint();
                    (void)c->fill_bitmask(mask.data(), bitmask_words);
                    (void)c->try_accept(lbrace);
                    c->rollback_to(mark);
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_grammar_engine_concurrent_stress() {
    run_grammar_stress_for_format(test::make_qwen4_chat_format(), true);
    run_grammar_stress_for_format(make_inkling2_test_format(), false);
}

std::string collect_sse_text(const std::string& body) {
    std::string out;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") continue;
        const Json ev = Json::parse(payload);
        if (ev.contains("choices") && !ev["choices"].empty()) {
            const Json& delta = ev["choices"][0].at("delta");
            if (delta.contains("content") && delta["content"].is_string()) {
                out += delta["content"].get<std::string>();
            }
        } else if (ev.contains("delta") && ev["delta"].is_object() &&
                   ev["delta"].contains("text") && ev["delta"]["text"].is_string()) {
            out += ev["delta"]["text"].get<std::string>();
        } else if (ev.contains("type") && ev["type"] == "response.output_text.delta" &&
                   ev.contains("delta") && ev["delta"].is_string()) {
            out += ev["delta"].get<std::string>();
        }
    }
    return out;
}

void test_serve_http_sse_concurrent_stress() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    test::ContractConfig cfg;
    cfg.model_id = "qwen4-concurrency";
    cfg.max_ctx_tokens = 65536;
    cfg.token_delay_s = 0.0;
    cfg.chunk_tokens = 2;
    cfg.responder = [&](const Prompt& p) {
        const std::string rendered = fmt.tokenizer().decode(p.ids);
        if (rendered.find("TOOL_REQ") != std::string::npos) {
            return fmt.tokenizer().encode(
                "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n"
                "Rome\n</parameter>\n</function>\n</tool_call><|im_end|>",
                true);
        }
        if (rendered.find("JSON_REQ") != std::string::npos) {
            return fmt.tokenizer().encode("</think>\n\n{\"ok\":true}<|im_end|>", true);
        }
        const std::size_t tag_pos = rendered.find("TAG_");
        std::string tag = "NONE";
        if (tag_pos != std::string::npos) {
            std::size_t end_pos = tag_pos;
            while (end_pos < rendered.size() &&
                   (std::isalnum(static_cast<unsigned char>(rendered[end_pos])) ||
                    rendered[end_pos] == '_')) {
                ++end_pos;
            }
            tag = rendered.substr(tag_pos, end_pos - tag_pos);
        }
        return fmt.tokenizer().encode("thought</think>\n\nreply:" + tag + "<|im_end|>", true);
    };

    test::ContractEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 32;
    opts.model_id = "qwen4-concurrency";
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, std::move(opts));
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    const Json tools = Json::parse(R"([
        {"type":"function","function":{"name":"get_weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}
    ])");
    const Json schema_rf = Json::parse(R"({
        "type":"json_schema","json_schema":{"name":"status","strict":true,"schema":{
            "type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],
            "additionalProperties":false}}})");

    constexpr int k_clients = 10;
    StartGate gate(k_clients);
    std::atomic<int> failures{0};
    std::mutex ids_mu;
    std::vector<std::string> completion_ids;

    (void)make_client(port).Get("/health");

    std::vector<std::thread> clients;
    clients.reserve(k_clients);
    for (int t = 0; t < k_clients; ++t) {
        clients.emplace_back([&, t] {
            httplib::Client cli = make_client(port);
            gate.arrive_and_wait();
            auto fail = [&] { failures.fetch_add(1, std::memory_order_relaxed); };
            auto post_ok = [&](const char* path, const Json& body) -> std::optional<std::string> {
                const auto res = cli.Post(path, body.dump(), "application/json");
                if (!res || res->status != 200) {
                    fail();
                    return std::nullopt;
                }
                return res->body;
            };

            if (t >= 8) {
                constexpr std::array<const char*, 4> k_paths = {
                    "/v1/stats", "/v1/logs", "/health", "/v1/models"};
                for (int i = 0; i < 12; ++i) {
                    for (const char* path : k_paths) {
                        const auto r = cli.Get(path);
                        if (!r || r->status != 200) { fail(); return; }
                        if (std::string_view(path) == "/v1/stats") {
                            const Json s = Json::parse(r->body);
                            if (!s.contains("model") || !s.contains("queue")) { fail(); return; }
                        }
                    }
                    const auto r_opt = cli.Options("/v1/chat/completions");
                    if (!r_opt || r_opt->status != 204) { fail(); return; }
                }
                return;
            }

            for (int iter = 0; iter < 3; ++iter) {
                const std::string tag = "TAG_" + std::to_string(t) + "_" + std::to_string(iter);
                const int kind = (t + iter) % 6;
                const Json user_msg = Json::array({{{"role", "user"}, {"content", tag}}});

                if (kind == 0) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", false},
                        {"presence_penalty", 0.5}, {"frequency_penalty", 0.25},
                        {"repetition_penalty", 1.05}, {"logit_bias", {{"0", -10.0}, {"1", 1.5}}},
                        {"messages", user_msg},
                    });
                    if (!body) return;
                    const Json j = Json::parse(*body);
                    const auto content =
                        j.at("choices").at(0).at("message").at("content").get<std::string>();
                    if (content.find("reply:" + tag) == std::string::npos) { fail(); return; }
                    std::lock_guard lock(ids_mu);
                    completion_ids.push_back(j.at("id").get<std::string>());
                } else if (kind == 1) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", true},
                        {"stream_options", {{"include_usage", true}}}, {"messages", user_msg},
                    });
                    if (!body || body->find("data: [DONE]") == std::string::npos ||
                        collect_sse_text(*body).find("reply:" + tag) == std::string::npos) {
                        fail();
                        return;
                    }
                } else if (kind == 2) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", false},
                        {"response_format", schema_rf},
                        {"messages", Json::array({{{"role", "user"}, {"content", "JSON_REQ"}}})},
                    });
                    if (!body) return;
                    const auto content = Json::parse(*body)
                                             .at("choices").at(0).at("message").at("content")
                                             .get<std::string>();
                    if (content.find("\"ok\"") == std::string::npos) { fail(); return; }
                } else if (kind == 3) {
                    const auto body = post_ok("/v1/chat/completions", {
                        {"model", "qwen4-concurrency"}, {"stream", false},
                        {"tools", tools}, {"tool_choice", "required"},
                        {"parallel_tool_calls", false},
                        {"messages", Json::array({{{"role", "user"}, {"content", "TOOL_REQ"}}})},
                    });
                    if (!body) return;
                    const Json j = Json::parse(*body);
                    const Json& msg = j.at("choices").at(0).at("message");
                    if (!msg.contains("tool_calls") || msg.at("tool_calls").empty()) {
                        fail();
                        return;
                    }
                } else if (kind == 4) {
                    const bool is_stream = (iter & 1) != 0;
                    const auto body = post_ok("/v1/messages", {
                        {"model", "qwen4-concurrency"}, {"stream", is_stream},
                        {"max_tokens", 32},
                        {"thinking", {{"type", "enabled"}, {"budget_tokens", 8}}},
                        {"messages", user_msg},
                    });
                    if (!body) return;
                    const std::string text = is_stream ? collect_sse_text(*body) : *body;
                    if (text.find("reply:" + tag) == std::string::npos) { fail(); return; }
                    if (!post_ok("/v1/messages/count_tokens",
                                 {{"model", "qwen4-concurrency"}, {"messages", user_msg}})) {
                        return;
                    }
                } else {
                    const bool is_stream = (iter & 1) == 0;
                    const auto body = post_ok("/v1/responses", {
                        {"model", "qwen4-concurrency"}, {"stream", is_stream}, {"input", tag},
                    });
                    if (!body) return;
                    const std::string text = is_stream ? collect_sse_text(*body) : *body;
                    if (text.find("reply:" + tag) == std::string::npos) { fail(); return; }
                }
            }
        });
    }
    join_all(clients);
    server.stop();

    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    std::unordered_set<std::string> unique_ids(completion_ids.begin(), completion_ids.end());
    SEPPIA_TEST_EQ(unique_ids.size(), completion_ids.size());
    SEPPIA_TEST_CHECK(!completion_ids.empty());

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{24});
    int with_bias = 0;
    int without_bias = 0;
    for (const auto& c : calls) {
        if (!c.sampling.logit_bias.empty()) {
            SEPPIA_TEST_EQ(c.sampling.logit_bias.size(), std::size_t{2});
            ++with_bias;
        } else {
            ++without_bias;
        }
    }
    SEPPIA_TEST_CHECK(with_bias > 0 && without_bias > 0);
}

void test_serve_backpressure() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started_first = false;
    bool release_first = false;

    test::ContractConfig cfg;
    cfg.model_id = "qwen4-queue";
    cfg.token_delay_s = 0.0;
    cfg.responder = [&](const Prompt&) {
        std::unique_lock lock(gate_mu);
        if (!started_first) {
            started_first = true;
            gate_cv.notify_all();
            gate_cv.wait_for(lock, k_sync_timeout, [&] { return release_first; });
        }
        return fmt.tokenizer().encode("</think>\n\nok<|im_end|>", true);
    };

    test::ContractEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "qwen4-queue";
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, std::move(opts));
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    constexpr int k_clients = 8;
    std::atomic<int> ok_count{0};
    std::atomic<int> busy_count{0};
    std::atomic<int> bad_count{0};
    std::mutex busy_mu;
    std::condition_variable busy_cv;

    const Json req_body = {
        {"model", "qwen4-queue"}, {"stream", false},
        {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
    };

    std::thread first_client([&] {
        httplib::Client cli = make_client(port);
        const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        ((res && res->status == 200) ? ok_count : bad_count)
            .fetch_add(1, std::memory_order_relaxed);
    });

    bool first_started = false;
    {
        std::unique_lock lock(gate_mu);
        first_started = gate_cv.wait_for(lock, k_sync_timeout, [&] { return started_first; });
    }

    StartGate gate(k_clients - 1);
    std::vector<std::thread> rest;
    rest.reserve(k_clients - 1);
    for (int i = 1; i < k_clients; ++i) {
        rest.emplace_back([&] {
            httplib::Client cli = make_client(port);
            gate.arrive_and_wait();
            const auto res =
                cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
            if (res && res->status == 200) {
                ok_count.fetch_add(1, std::memory_order_relaxed);
            } else {
                {
                    std::lock_guard lock(busy_mu);
                    ((res && res->status == 503) ? busy_count : bad_count)
                        .fetch_add(1, std::memory_order_relaxed);
                }
                busy_cv.notify_all();
            }
        });
    }

    {
        std::unique_lock lock(busy_mu);
        busy_cv.wait_for(lock, k_sync_timeout, [&] {
            return busy_count.load(std::memory_order_acquire) > 0 ||
                   bad_count.load(std::memory_order_acquire) > 0;
        });
    }
    {
        std::lock_guard lock(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();

    first_client.join();
    join_all(rest);
    server.stop();

    SEPPIA_TEST_CHECK(first_started);
    SEPPIA_TEST_EQ(bad_count.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_CHECK(busy_count.load(std::memory_order_acquire) >= 1);
    SEPPIA_TEST_CHECK(ok_count.load(std::memory_order_acquire) >= 1);
    SEPPIA_TEST_EQ(ok_count.load(std::memory_order_acquire) +
                       busy_count.load(std::memory_order_acquire),
                   k_clients);
}

void test_serve_disconnect_and_stop() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::mutex start_mu;
    std::condition_variable start_cv;
    int started_jobs = 0;

    test::ContractConfig cfg;
    cfg.model_id = "qwen4-stop";
    cfg.token_delay_s = 0.005;
    cfg.chunk_tokens = 1;
    cfg.on_start = [&] {
        std::lock_guard lock(start_mu);
        ++started_jobs;
        start_cv.notify_all();
    };
    cfg.responder = [&](const Prompt&) {
        std::string long_text = "</think>\n\n";
        for (int i = 0; i < 60; ++i) long_text += "word ";
        long_text += "<|im_end|>";
        return fmt.tokenizer().encode(long_text, true);
    };

    test::ContractEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 8;
    opts.model_id = "qwen4-stop";
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, std::move(opts));
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    const Json stream_req = {
        {"model", "qwen4-stop"}, {"stream", true},
        {"messages", Json::array({{{"role", "user"}, {"content", "stream"}}})},
    };

    std::atomic<bool> saw_disconnect_chunk{false};
    std::thread disconnect_client([&] {
        httplib::Client cli = make_client(port, 15);
        int chunks = 0;
        (void)cli.Post(
            "/v1/chat/completions", httplib::Headers{}, stream_req.dump(), "application/json",
            [&](const char*, std::size_t) -> bool {
                if (++chunks >= 2) {
                    saw_disconnect_chunk.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            });
    });

    bool job1_started = false;
    {
        std::unique_lock lock(start_mu);
        job1_started =
            start_cv.wait_for(lock, k_sync_timeout, [&] { return started_jobs >= 1; });
    }
    disconnect_client.join();
    SEPPIA_TEST_CHECK(job1_started);
    SEPPIA_TEST_CHECK(saw_disconnect_chunk.load(std::memory_order_acquire));

    std::vector<std::thread> active_clients;
    active_clients.reserve(4);
    for (int i = 0; i < 4; ++i) {
        active_clients.emplace_back([&, i] {
            httplib::Client cli = make_client(port, 15);
            Json body = stream_req;
            body["stream"] = (i % 2) == 0;
            (void)cli.Post("/v1/chat/completions", body.dump(), "application/json");
        });
    }

    bool job2_started = false;
    {
        std::unique_lock lock(start_mu);
        job2_started =
            start_cv.wait_for(lock, k_sync_timeout, [&] { return started_jobs >= 2; });
    }

    run_concurrent_pair([&] { server.stop(); });
    join_all(active_clients);
    SEPPIA_TEST_CHECK(job2_started);
}

void test_scheduler_submit_withdraw_close() {
    test::ContractConfig cfg;
    cfg.token_delay_s = 0.0;
    cfg.default_tokens.assign(20, 77);
    test::ContractEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 8);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 8; ++i) {
                auto job = std::make_shared<Job>(std::vector<int32_t>{t + 1, i + 1}, 16,
                                                 Sampling{});
                if (sched.submit(job)) {
                    if ((t + i) % 3 == 0) sched.withdraw(job);
                    for (;;) {
                        if (job->take(std::chrono::milliseconds(50)).end) break;
                    }
                }
                (void)sched.stats();
            }
        });
    }
    join_all(workers);
    run_concurrent_pair([&] { sched.close(); });
}

void test_log_and_telemetry_stress() {
    log::init(log::Level::off);
    log::clear_recent();

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 40; ++i) {
                const int op = (t + i) % 5;
                if (op == 0) {
                    log::info("concurrency info " + std::to_string(t));
                } else if (op == 1) {
                    log::warn("concurrency warn " + std::to_string(t));
                } else if (op == 2) {
                    log::set_level((i & 1) ? log::Level::off : log::Level::error);
                    if (i % 10 == 0) log::emit("conc", "t=" + std::to_string(t));
                } else if (op == 3) {
                    const std::vector<log::Entry> snap = log::recent(64);
                    for (std::size_t k = 1; k < snap.size(); ++k) {
                        if (snap[k].seq <= snap[k - 1].seq) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                } else {
                    const serve::telemetry::Snapshot s = serve::telemetry::sample();
                    if (s.system.ram_total_bytes == 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    join_all(workers);

    log::set_level(log::Level::info);
    log::clear_recent();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_resolve_seed_stress() {
    SEPPIA_TEST_EQ(resolve_seed(uint64_t{42}), uint64_t{42});
    SEPPIA_TEST_EQ(resolve_seed(uint64_t{0}), uint64_t{0});

    constexpr int k_threads = 8;
    constexpr int k_draws = 1000;
    std::array<std::vector<uint64_t>, k_threads> per_thread;

    StartGate gate(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            auto& out = per_thread[static_cast<std::size_t>(t)];
            out.reserve(k_draws);
            gate.arrive_and_wait();
            for (int i = 0; i < k_draws; ++i) out.push_back(resolve_seed(std::nullopt));
        });
    }
    join_all(workers);

    std::unordered_set<uint64_t> all;
    all.reserve(k_threads * k_draws);
    for (const auto& vec : per_thread) {
        for (const uint64_t s : vec) all.insert(s);
    }
    SEPPIA_TEST_EQ(all.size(), static_cast<std::size_t>(k_threads * k_draws));
}

void test_disk_tier_concurrent_stress() {
    test::TempDir tmp("seppia_conc_disk");

    tier::Fingerprint fp{};
    fp.model_hash = 0x123456789ABCDEF0ULL;
    fp.kv_format = kv::Format::int8;
    auto store = tier::disk::open(tmp.path(), 16384, fp);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            std::vector<std::byte> payload(1024, static_cast<std::byte>(t + 1));
            std::vector<std::byte> out(1024);
            for (int i = 0; i < 12; ++i) {
                tier::Entry entry{};
                entry.tokens = {100 + t, 200 + i, 300 + t * 16 + i};
                const auto id = store->park_bytes(entry, payload);
                if (id.has_value()) {
                    if (store->restore_bytes(*id, out)) {
                        for (std::byte b : out) {
                            if (b != static_cast<std::byte>(t + 1)) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                    if ((i & 3) == 0) store->remove(*id);
                }
                const std::array<int32_t, 3> query = {100 + t, 200 + i, 300 + t * 16 + i};
                (void)store->find_prefix(query, 2);
                const tier::Stats st = store->stats();
                if (!st.disk.has_value() || st.disk->used_bytes > st.disk->budget_bytes) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_thinking_guard_concurrent_stress() {
    const text::ChatFormat qfmt = test::make_qwen4_chat_format();
    const text::ChatFormat ifmt = make_inkling2_test_format();
    text::GrammarCache qengine(qfmt);
    text::GrammarCache iengine(ifmt);
    const int32_t q_open = *qfmt.tokenizer().token_id("<think>");
    const int32_t q_close = *qfmt.tokenizer().token_id("</think>");
    const int32_t i_open = *ifmt.tokenizer().token_id(models::inkling2::k_content_thinking);
    const int32_t i_close = *ifmt.tokenizer().token_id(models::inkling2::k_end_message);

    auto collect_plain = [](const text::ChatFormat& fmt) {
        std::vector<int32_t> ids;
        const auto& tok = fmt.tokenizer();
        for (int32_t id = 0; id < static_cast<int32_t>(tok.vocab_size()) && ids.size() < 16; ++id) {
            if (!tok.is_special(id) && !tok.is_added(id)) ids.push_back(id);
        }
        return ids;
    };
    const std::vector<int32_t> q_pool = collect_plain(qfmt);
    const std::vector<int32_t> i_pool = collect_plain(ifmt);
    auto build_close_seq = [](const text::ChatFormat& fmt, int32_t close_id) {
        std::vector<int32_t> seq =
            fmt.tokenizer().encode("\n\n" + std::string(text::k_default_thinking_loop_note), false);
        seq.push_back(close_id);
        return seq;
    };
    const std::vector<int32_t> q_close_seq = build_close_seq(qfmt, q_close);
    const std::vector<int32_t> i_close_seq = build_close_seq(ifmt, i_close);

    perf::state().reset();
    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                const bool use_qwen = (t & 1) == 0;
                text::GrammarCache& eng = use_qwen ? qengine : iengine;
                const std::vector<int32_t>& pool = use_qwen ? q_pool : i_pool;
                const std::vector<int32_t>& close_seq = use_qwen ? q_close_seq : i_close_seq;
                const int32_t open_tok = use_qwen ? q_open : i_open;
                const int32_t close_tok = use_qwen ? q_close : i_close;
                const int ngram = 8 + (t % 5);

                for (int iter = 0; iter < 16; ++iter) {
                    const std::vector<int32_t> prefill =
                        (iter & 1) == 0 ? std::vector<int32_t>{open_tok} : std::vector<int32_t>{};
                    auto c = eng.wrap_thinking_budget(
                        text::ThinkingBudget{64, ngram}, prefill, nullptr);
                    if (!c) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    const int start_mark = c->checkpoint();
                    if (prefill.empty()) {
                        if (!c->try_accept(open_tok)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    for (int i = 0; i < ngram; ++i) {
                        if (!c->try_accept(pool[static_cast<std::size_t>(i)])) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    for (int i = 0; i < ngram - 1; ++i) {
                        if (!c->try_accept(pool[static_cast<std::size_t>(i)])) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    const int pre_cut = c->checkpoint();
                    if (!c->try_accept(pool[static_cast<std::size_t>(ngram - 1)]) ||
                        !c->is_active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    c->rollback_to(pre_cut);
                    if (c->is_active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    if ((iter & 3) == 0) {
                        if (!c->try_accept(pool[static_cast<std::size_t>(ngram - 1)]) ||
                            !c->is_active() || !c->try_accept(close_seq[0])) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        const int mid_note = c->checkpoint();
                        for (std::size_t k = 1; k < close_seq.size(); ++k) {
                            if (!c->try_accept(close_seq[k])) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                return;
                            }
                        }
                        if (!c->is_active() || !c->pending_forced_tokens().empty() ||
                            c->try_accept(open_tok)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        c->rollback_to(mid_note);
                        if (!c->is_active() || c->pending_forced_tokens().empty()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        for (std::size_t k = 1; k < close_seq.size(); ++k) {
                            if (!c->try_accept(close_seq[k])) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                return;
                            }
                        }
                        if (!c->is_active() || !c->pending_forced_tokens().empty() ||
                            c->try_accept(open_tok) ||
                            !c->try_accept(pool[static_cast<std::size_t>(15)])) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        c->commit();
                    } else {
                        if (!c->try_accept(pool[static_cast<std::size_t>(15)]) ||
                            c->is_active() || !c->try_accept(close_tok)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        c->commit();
                    }
                    c->rollback_to(start_mark);
                    if (c->is_active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    {
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        const auto it = perf::state().notes.find("thinking_loop_cut");
        SEPPIA_TEST_CHECK(it != perf::state().notes.end());
        SEPPIA_TEST_EQ(it->second.count, static_cast<std::size_t>(k_threads * 4));
    }
    perf::state().reset();
}

void test_ple_prefetch_worker_concurrent_stress() {
    namespace q4 = seppia::models::qwen4;
    constexpr int k_workers = 8;
    StartGate gate(k_workers);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    auto stage_slot = [](const weights::HostTablePrefetchJob& job, bool after_gather) {
        auto* slot_val = reinterpret_cast<int*>(job.dev_dst);
        if (!after_gather) {
            *slot_val = -1;
        } else {
            *slot_val = static_cast<int>(job.copy_bytes);
        }
    };
    threads.reserve(k_workers);
    for (int t = 0; t < k_workers; ++t) {
        threads.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                weights::HostTablePrefetchWorker worker(stage_slot);
                std::array<int, 2> slot_val{0, 0};
                bool prev_canceled = false;
                for (int step = 0; step < 64; ++step) {
                    const int s = step & 1;
                    const int expect = t * 1000 + step + 1;
                    weights::HostTablePrefetchJob job{};
                    job.slot = s;
                    job.dev_dst = &slot_val[static_cast<std::size_t>(s)];
                    job.copy_bytes = static_cast<std::size_t>(expect);
                    worker.submit(std::move(job));
                    if (step > 0) {
                        const int prev_s = (step - 1) & 1;
                        worker.wait_slot(prev_s);
                        if (!prev_canceled &&
                            slot_val[static_cast<std::size_t>(prev_s)] != t * 1000 + step) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                    prev_canceled = false;
                    if ((step & 15) == 15) {
                        worker.cancel_pending();
                        prev_canceled = true;
                    }
                }
                worker.drain();
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(threads);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_r5_perf_engine_notes_and_pack_stress() {
    test::TempDir tmp("seppia_r5_mt_pack");
    std::vector<std::byte> sec0(65536, std::byte{0x11});
    std::vector<std::byte> sec1(65536, std::byte{0x22});
    std::vector<std::byte> sec2(65536, std::byte{0x33});
    const auto p1 = tmp.child("mt-01.seppia");
    test::write_pack_v3_fixture(p1, {{"s0", sec0, 0}, {"s1", sec1, 1}, {"s2", sec2, 2}});
    const weights::pack::File pf(p1);

    perf::state().reset();
    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                for (int i = 0; i < 8; ++i) {
                    perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
                    perf::state().note("req_note", "transient");
                    if ((t + i) % 4 == 0) perf::state().reset_request();
                    const std::string w = perf::state().format_warnings();
                    (void)w;
                    (void)os::fd_limit_info();
                    const std::string sec_name = "s" + std::to_string((t + i) % 3);
                    if (!pf.verify_section(sec_name)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    pf.part_file(static_cast<uint8_t>((t + i) % 3)).advise_dontneed();
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);

    perf::state().reset();
    perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
    perf::state().note("ephemeral_tag", "gone_after_req");
    perf::state().reset_request();
    const std::string after_req = perf::state().format_warnings();
    SEPPIA_TEST_CHECK(after_req.find("loader_buffered_io") != std::string::npos);
    SEPPIA_TEST_CHECK(after_req.find("ephemeral_tag") == std::string::npos);
    perf::state().reset();
    SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
}

void test_request_scope_16_thread_and_overflow() {
    perf::Metrics ep;
    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                perf::RequestScope outer(&ep);
                perf::state().note("outer_key", "v");
                try {
                    perf::RequestScope inner(&ep);
                    static constexpr std::array<const char*, 20> k_keys = {
                        "k0",  "k1",  "k2",  "k3",  "k4",  "k5",  "k6",  "k7",  "k8",  "k9",
                        "k10", "k11", "k12", "k13", "k14", "k15", "k16", "k17", "k18", "k19",
                    };
                    for (const char* k : k_keys) {
                        perf::state().note(k, "d");
                    }
                    if (inner.dropped_notes != 4) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (t % 2 == 0) throw std::runtime_error("unwind");
                } catch (const std::runtime_error&) {
                }
                if (outer.note_count != 1 || outer.dropped_notes != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                (void)perf::format_warnings(outer);
                (void)serve::telemetry::sample(t % 4);
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(threads);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_os_direct_io_and_stream_parser_concurrent_stress() {
    test::TempDir tmp("seppia_conc_os_stream");
    const std::filesystem::path file_path = tmp.child("direct_stress.bin");
    constexpr std::size_t k_file_bytes = 256 * 1024;
    std::vector<std::byte> payload(k_file_bytes);
    for (std::size_t i = 0; i < k_file_bytes; ++i) {
        payload[i] = static_cast<std::byte>((i * 131u + 17u) & 0xFFu);
    }
    {
        os::DirectWriter writer(file_path, k_file_bytes);
        writer.write_at(0, payload.data(), payload.size());
        writer.flush_range(0, payload.size());
        writer.close();
    }

    const os::MappedFile mf(file_path);
    SEPPIA_TEST_EQ(mf.size(), k_file_bytes);

    const text::ChatFormat qfmt = test::make_qwen4_chat_format();
    const text::ChatFormat ifmt = make_inkling2_test_format();
    const std::vector<int32_t> q_tokens = qfmt.tokenizer().encode(
        "<think>plan</think>\n\nhello<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>",
        true);
    const std::vector<int32_t> i_tokens = ifmt.tokenizer().encode(
        "<|message_model|><|content_thinking|>plan<|end_message|>"
        "<|message_model|><|content_text|>hello<|end_message|>"
        "<|message_model|><|content_invoke_tool_json|>{\"name\":\"get_weather\","
        "\"args\":{\"city\":\"Rome\"}}<|end_message|><|end_sampling|>",
        true);

    constexpr int k_threads = 8;
    std::barrier sync_point(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            struct BarrierGuard {
                std::barrier<>& b;
                bool active = true;
                ~BarrierGuard() noexcept {
                    if (active) b.arrive_and_drop();
                }
            } barrier_guard{sync_point};

            constexpr std::size_t k_buf_bytes = 16 * 1024;
            void* raw_buf = os::alloc_host(k_buf_bytes);
            struct BufGuard {
                void* ptr;
                std::size_t bytes;
                ~BufGuard() noexcept { os::free_host(ptr, bytes); }
            } buf_guard{raw_buf, k_buf_bytes};
            auto* dst = static_cast<std::byte*>(raw_buf);
            std::vector<std::byte> cached_buf(4096);

            sync_point.arrive_and_wait();
            try {
                for (int iter = 0; iter < 16; ++iter) {
                    const std::size_t page_slot =
                        static_cast<std::size_t>((t * 5 + iter * 3) % 12);
                    const std::size_t off = page_slot * k_buf_bytes;
                    std::memset(dst, 0, k_buf_bytes);
                    mf.read_direct(off, dst, k_buf_bytes);
                    if (std::memcmp(dst, payload.data() + off, k_buf_bytes) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }

                    std::array<os::DirectReadOp, 4> batch{};
                    for (std::size_t k = 0; k < batch.size(); ++k) {
                        const std::size_t op_off =
                            ((page_slot * 4 + k * 7) % 60) * std::size_t{4096};
                        batch[k] = os::DirectReadOp{op_off, dst + k * 4096, 4096};
                    }
                    std::memset(dst, 0, k_buf_bytes);
                    mf.read_direct_batch(batch);
                    for (std::size_t k = 0; k < batch.size(); ++k) {
                        if (std::memcmp(dst + k * 4096,
                                        payload.data() + batch[k].aligned_offset_bytes,
                                        4096) != 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }

                    const std::size_t cached_off = off + 137;
                    mf.read_cached(cached_off, cached_buf.data(), cached_buf.size());
                    if (std::memcmp(cached_buf.data(), payload.data() + cached_off,
                                    cached_buf.size()) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    (void)mf.is_cached(off, k_buf_bytes);
                }

                sync_point.arrive_and_wait();
                for (int iter = 0; iter < 4; ++iter) {
                    os::AsyncPrefaulter pf;
                    pf.start({os::PrefaultRange{mf.data(), mf.size()}});
                    (void)pf.active();
                    (void)pf.prefaulted_bytes();
                    pf.stop();
                    if (pf.active()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }

                sync_point.arrive_and_wait();
                barrier_guard.active = false;
                for (int iter = 0; iter < 12; ++iter) {
                    const bool use_qwen = ((t + iter) & 1) == 0;
                    const text::ChatFormat& fmt = use_qwen ? qfmt : ifmt;
                    const nlohmann::ordered_json msgs = nlohmann::ordered_json::array(
                        {{{"role", "user"},
                          {"content", "msg_" + std::to_string(t) + "_" + std::to_string(iter)}}});
                    const text::RenderedPrompt rp = fmt.render(msgs, nullptr, text::ChatOptions{});
                    if (rp.ids.empty()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    text::StreamParser sp = fmt.parser({});
                    std::vector<text::Delta> deltas;
                    const auto& toks = use_qwen ? q_tokens : i_tokens;
                    for (const int32_t tok : toks) {
                        if (sp.finished()) break;
                        sp.feed(tok, deltas);
                    }
                    sp.finish(deltas);
                    const text::Completion comp = sp.result();
                    if (comp.reasoning_content != "plan" || comp.content != "hello" ||
                        comp.tool_calls.size() != 1 || comp.tool_calls[0].name != "get_weather" ||
                        comp.tool_calls[0].arguments.find("Rome") == std::string::npos) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_perf_engine_notes_and_nvml_load_stress() {
    constexpr int k_threads = 16;
    perf::Metrics ps{};
    perf::set_console_echo(false);
    log::set_console_echo(false);

    {
        StartGate gate(k_threads);
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                try {
                    constexpr std::array<const char*, 4> k_eng_tags{
                        "engine_tag_0", "engine_tag_1", "engine_tag_2", "engine_tag_3"};
                    constexpr std::array<const char*, 4> k_req_tags{
                        "req_tag_0", "req_tag_1", "req_tag_2", "req_tag_3"};
                    for (int i = 0; i < 128; ++i) {
                        if ((t & 3) == 0) {
                            ps.note_engine(k_eng_tags[static_cast<std::size_t>(i & 3)],
                                           "engine_reason");
                        } else if ((t & 3) == 1) {
                            ps.note(k_req_tags[static_cast<std::size_t>(i & 3)], "req_reason");
                        } else if ((t & 3) == 2) {
                            if ((i & 7) == 0) ps.reset_request();
                            (void)ps.format_warnings();
                        } else {
                            perf::Summary sum{};
                            sum.kv_format = "fp8";
                            sum.reuse_mode = "none";
                            ps.emit(sum);
                        }
                        (void)os::load_nvml_library();
                    }
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        join_all(workers);
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(ps.format_warnings().find("engine_tag_0") != std::string::npos);
    }

    {
        StartGate gate(k_threads);
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                gate.arrive_and_wait();
                try {
                    for (int i = 0; i < 64; ++i) {
                        if (t == 0 && (i & 7) == 0) {
                            ps.reset();
                        } else {
                            ps.note_engine("phase2_tag", "phase2_reason");
                            (void)ps.format_warnings();
                        }
                    }
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        join_all(workers);
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    }

    ps.reset();
    SEPPIA_TEST_CHECK(ps.format_warnings().empty());
    perf::set_console_echo(true);
    log::set_console_echo(true);
}

void test_kv_l123_tier_concurrent_stress() {
    test::TempDir tmp("seppia_conc_kv_l123");
    tier::Fingerprint fp{};
    fp.model_hash = 0x5E991A1234567890ULL;
    fp.kv_format = kv::Format::fp8;
    auto disk = tier::disk::open(tmp.path(), 8192, fp);

    KvPoolConfig pool_cfg{};
    pool_cfg.page_tokens = 16;
    pool_cfg.min_prefix_align_tokens = 16;
    pool_cfg.max_slots = 8;
    pool_cfg.reserved_max_pages = 128;
    pool_cfg.mapped_pages = 128;
    pool_cfg.grow_step_pages = 32;
    pool_cfg.checkpoint_slots = 4;
    pool_cfg.branch_mode = nn::BranchMode::checkpointed;
    pool_cfg.isolation = tier::CacheIsolation::tenant;
    KvPool pool(pool_cfg);

    std::mutex slab_mu;
    tier::Slab slab(2048, 256);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                const uint64_t tenant = static_cast<uint64_t>(1 + (t % 3));
                const std::byte tag = static_cast<std::byte>(t + 1);
                std::vector<std::byte> blob(512, tag);
                std::vector<std::byte> out(512);
                for (int i = 0; i < 16; ++i) {
                    std::vector<int32_t> toks(32);
                    for (int k = 0; k < 32; ++k) {
                        toks[static_cast<std::size_t>(k)] = 500 + t * 64 + (i % 4) * 8 + k;
                    }
                    const PrefixMatch m = pool.match_prefix(toks, {}, tenant);
                    const int need = std::max(0, 2 - static_cast<int>(m.page_ids.size()));
                    const int32_t sid =
                        pool.admit_slot(static_cast<uint64_t>(t * 100 + i + 1), m, need, tenant);
                    if (sid >= 0) {
                        (void)pool.seal_pages(sid, toks);
                        (void)pool.attach_checkpoint(sid, toks);
                        pool.release_slot(sid);
                    }

                    tier::Entry entry{};
                    entry.tokens = toks;
                    entry.tenant_ns = tenant;
                    std::vector<tier::SlabEvicted> evicted;
                    uint64_t slab_id = 0;
                    {
                        std::lock_guard lock(slab_mu);
                        if (auto alloc = slab.alloc(entry, blob.size(), &evicted)) {
                            slab_id = alloc->id;
                        }
                        if (slab.usage().used_bytes > slab.budget_bytes()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (slab_id != 0) (void)pool.attach_tier_entry(toks, {}, tenant, slab_id);

                    for (const tier::SlabEvicted& ev : evicted) {
                        pool.detach_tier_entry(ev.id);
                        if (!ev.superseded && ev.meta) {
                            if (auto did = disk->park_bytes(ev.meta->entry, blob)) {
                                const uint64_t wrapped = *did | (uint64_t{1} << 63);
                                (void)pool.attach_tier_entry(ev.meta->entry.tokens,
                                                             ev.meta->entry.image_digests,
                                                             ev.meta->entry.tenant_ns, wrapped);
                                if (disk->restore_bytes(*did, out) && out.size() != blob.size()) {
                                    failures.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                        }
                    }

                    (void)disk->find_prefix(toks, 16, tenant);
                    (void)disk->list_entries();
                    const tier::Stats ds = disk->stats();
                    if (!ds.disk.has_value() || ds.disk->used_bytes > ds.disk->budget_bytes) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (t == 0 && (i % 7) == 0) {
                        disk->clear(tier::TierMask::l3_disk);
                        pool.clear_tier_entries();
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    pool.verify_invariants();
}

void test_wave2a_host_predicates_and_perf_notes_stress() {
    constexpr int k_threads = 16;
    constexpr int k_iters = 256;
    constexpr std::array<const char*, 6> k_notes = {
        "gqa_i8tc_fallback",
        "mtp_batch_graph_fallback",
        "mtp_batch_slot_chunk_fallback",
        "mtp_batch_observe_fallback",
        "mtp_batch_embed_host",
        "unpinned_host",
    };

    alignas(16) uint8_t dummy_data[64]{};
    alignas(16) float dummy_scales[4]{1.0f, 1.0f, 1.0f, 1.0f};
    gpu::Facts sm86{};
    sm86.cc_major = 8;
    sm86.cc_minor = 6;

    weights::Dense w_q8{};
    w_q8.data = dummy_data;
    w_q8.scales = dummy_scales;
    w_q8.rows = 2048;
    w_q8.cols = 2048;
    w_q8.format = weights::QuantFormat::q8_0;
    w_q8.layout = weights::DenseLayout::row_major;

    perf::RequestScope scope;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < k_iters; ++i) {
                if (!weights::supports_q8_tc_gemm_shape(w_q8, sm86)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                if (!weights::wgemm_q8_supported_shape(
                        weights::QuantFormat::q6_k, weights::GateUpLayout::interleaved, true,
                        (i % 64) + 1, 512, 2048)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                const int m = (i % 64) + 1;
                const bool s8 = weights::supports_s8tc_decode_shape(
                    weights::QuantFormat::iq4_xs, weights::QuantFormat::iq4_xs,
                    weights::GateUpLayout::interleaved, m, 2048, 512, 256, 8);
                if (s8 != (m > 1)) failures.fetch_add(1, std::memory_order_relaxed);
                const int b = spec::bucket_mtp_batch_slots((i % 16) + 1);
                if (b < 1 || b > 16) failures.fetch_add(1, std::memory_order_relaxed);
                perf::state().note(k_notes[static_cast<std::size_t>((t + i) % k_notes.size())],
                                   "wave2a_stress");
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_tokenizer_parallel_tsan_stress() {
    auto build_tok = [](bool ignore_merges, bool flip_merge_order) -> text::Tokenizer {
        std::array<std::string, 256> syms;
        std::int32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool visible =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            syms[static_cast<std::size_t>(b)] =
                text::unicode::codepoint_to_utf8(visible ? b : next++);
        }
        auto to_bl = [&](std::string_view raw) {
            std::string s;
            for (char c : raw) s += syms[static_cast<unsigned char>(c)];
            return s;
        };
        Json vocab = Json::object();
        std::vector<std::string> merges;
        std::int32_t next_id = 0;
        for (int b = 0; b < 256; ++b) vocab[syms[static_cast<std::size_t>(b)]] = next_id++;
        auto add_merge = [&](std::string_view l, std::string_view r) {
            const std::string ls = to_bl(l);
            const std::string rs = to_bl(r);
            const std::string ms = ls + rs;
            if (!vocab.contains(ms)) vocab[ms] = next_id++;
            merges.push_back(ls + " " + rs);
        };
        if (!flip_merge_order) {
            add_merge("H", "e");
            add_merge("He", "l");
            add_merge("Hel", "l");
            add_merge("Hell", "o");
            add_merge(" ", "w");
            add_merge(" w", "o");
            add_merge(" wo", "r");
            add_merge(" wor", "l");
            add_merge(" worl", "d");
        } else {
            add_merge(" ", "w");
            add_merge(" w", "o");
            add_merge("l", "l");
            add_merge("H", "e");
            add_merge("He", "ll");
            add_merge("Hell", "o");
        }
        vocab[to_bl("nonfoldable")] = next_id++;
        Json added = Json::array({
            {{"id", next_id++},
             {"content", "<|turn|>"},
             {"single_word", false},
             {"lstrip", false},
             {"rstrip", false},
             {"normalized", false},
             {"special", true}},
        });
        const std::string pat =
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
            "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        Json root = {
            {"normalizer", {{"type", "NFC"}}},
            {"pre_tokenizer",
             {{"type", "Sequence"},
              {"pretokenizers",
               Json::array({
                   {{"type", "Split"},
                    {"pattern", {{"Regex", pat}}},
                    {"behavior", "Isolated"},
                    {"invert", false}},
                   {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
               })}}},
            {"decoder", {{"type", "ByteLevel"}}},
            {"added_tokens", added},
            {"model",
             {{"type", "BPE"},
              {"ignore_merges", ignore_merges},
              {"byte_fallback", false},
              {"dropout", nullptr},
              {"vocab", vocab},
              {"merges", merges}}},
        };
        return text::Tokenizer::from_json(root.dump());
    };

    const text::Tokenizer tok_a = build_tok(false, false);
    const text::Tokenizer tok_b = build_tok(false, true);
    const std::string unit = "<|turn|>Hello world nonfoldable cafe\xCC\x81 12345!\n";
    std::string big_valid;
    big_valid.reserve(132u * 1024u);
    while (big_valid.size() < 128u * 1024u) big_valid += unit;

    std::string big_invalid = big_valid;
    big_invalid[80u * 1024u] = static_cast<char>(0xFF);
    big_invalid[80u * 1024u + 1u] = static_cast<char>(0xFE);

    std::vector<int32_t> expected_a;
    std::vector<int32_t> expected_b;
    for (std::size_t off = 0; off < big_valid.size(); off += unit.size()) {
        const auto pa = tok_a.encode(std::string_view(big_valid).substr(off, unit.size()), true);
        const auto pb = tok_b.encode(std::string_view(big_valid).substr(off, unit.size()), true);
        expected_a.insert(expected_a.end(), pa.begin(), pa.end());
        expected_b.insert(expected_b.end(), pb.begin(), pb.end());
    }
    SEPPIA_TEST_CHECK(expected_a != expected_b);

    const text::Tokenizer cold_tok = build_tok(false, false);
    constexpr int k_threads = 16;
    std::barrier sync_point(k_threads);
    std::atomic<int> failures{0};
    std::atomic<int> invalid_caught{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
            try {
                sync_point.arrive_and_wait();
                if (t < 2) {
                    bool threw = false;
                    try {
                        (void)cold_tok.encode(big_invalid, true);
                    } catch (const std::invalid_argument&) {
                        threw = true;
                    }
                    if (threw) {
                        invalid_caught.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    std::vector<int32_t> ids;
                    std::vector<text::TokenBoundary> bounds;
                    cold_tok.encode_special(big_valid, ids, &bounds, 0u);
                    if (ids != expected_a || bounds.empty()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const std::string dec = cold_tok.decode(ids);
                    if (dec.empty()) failures.fetch_add(1, std::memory_order_relaxed);
                }

                sync_point.arrive_and_wait();
                for (int iter = 0; iter < 3; ++iter) {
                    const bool use_a = ((t + iter) & 1) == 0;
                    const text::Tokenizer& cur = use_a ? tok_a : tok_b;
                    const auto ids = cur.encode(big_valid, true);
                    if (ids != (use_a ? expected_a : expected_b)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(threads);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(invalid_caught.load(std::memory_order_acquire), 2);
}

void test_expert_tier_policy_concurrent_stress() {
    const std::array<int, 4> experts_per_layer = {64, 64, 64, 64};
    moe::ExpertTierSchedule policy(experts_per_layer, 0x5E991A0011223344ULL);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                std::vector<uint8_t> resident(64, 0);
                for (std::size_t i = 0; i < 32; ++i) resident[i] = 1;
                gate.arrive_and_wait();

                for (int iter = 0; iter < 64; ++iter) {
                    const int layer = (t + iter) & 3;
                    const std::array<int32_t, 4> hits = {
                        (t * 7 + iter) % 64,
                        (t * 11 + iter + 3) % 64,
                        (t * 13 + iter + 17) % 64,
                        (t * 17 + iter + 33) % 64,
                    };
                    policy.record_hits(layer, hits, 2);

                    const float sc = policy.combined_score(layer, hits[0]);
                    if (!(sc >= 0.0f) || sc > 1e6f) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }

                    const auto swaps = policy.pick_swaps(layer, resident, 4, 1 + (iter & 3));
                    if (swaps.size() > 4u) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }

                    if ((t & 3) == 0 && policy.try_start_swap()) {
                        (void)policy.advance_swap(moe::SwapState::usage_in_flight,
                                                  moe::SwapState::demote_copy);
                        (void)policy.advance_swap(moe::SwapState::demote_copy,
                                                  moe::SwapState::promote_copy);
                        policy.unwind_swap();
                    } else if ((t & 3) == 1 && policy.start_vmm_reclaim()) {
                        (void)policy.is_vmm_reclaim_active();
                        policy.end_vmm_reclaim();
                    } else if ((t & 3) == 2 && (iter & 7) == 0) {
                        const auto prof = policy.snapshot_profile();
                        if (prof.scores.size() != experts_per_layer.size()) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        policy.apply_profile(prof);
                    }
                    (void)policy.total_tokens();
                    (void)policy.swap_state();
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_CHECK(policy.total_tokens() > 0);
    SEPPIA_TEST_CHECK(policy.swap_state() == moe::SwapState::idle);
    SEPPIA_TEST_CHECK(!policy.is_vmm_reclaim_active());
}

void test_wave_u_contracts_tsan() {
    constexpr int k_threads = 16;
    std::barrier sync_point(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                sync_point.arrive_and_wait();
                for (int iter = 0; iter < 512; ++iter) {
                    const int k = ((t + iter) & 1) ? 10 : 16;
                    weights::Expert ex{};
                    ex.w13_format = weights::QuantFormat::mxfp4;
                    ex.w2_format = weights::QuantFormat::mxfp4;
                    ex.w13_layout = weights::ExpertLayout::row_major;
                    ex.w2_layout = weights::ExpertLayout::row_major;
                    ex.gate_up = weights::GateUpLayout::split;
                    weights::MoeShape sh{};
                    sh.hidden = 2048;
                    sh.inter = 1024;
                    sh.experts = 512;
                    sh.top_k = k;
                    sh.act = Activation::swiglu;
                    const int lim = kernels::moe::decode_chunk_limit(ex, sh);
                    if (lim != (k == 10 ? 32 : 20)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (kernels::moe::down_tiles(2048 + ((t + iter) & 7) * 512) <= 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }

                    spec::MtpSlotPoolSpec spec{};
                    spec.slot0_ctx_tokens = 8192;
                    spec.extra_slot_ctx_tokens = 4096;
                    spec.slot0_planes = {8192u * 1024u, 8192u * 1024u, 8192u * 64u, 8192u * 128u};
                    spec.extra_planes = {4096u * 1024u, 4096u * 1024u, 4096u * 64u, 4096u * 128u};
                    spec.pending_h_bytes = 5120u * sizeof(uint16_t);
                    spec.extra_vram_budget_bytes = std::size_t{128} << 20;
                    spec.paged_kv = true;
                    int out_slots = 0;
                    const auto caps = spec::plan_mtp_slot_caps(
                        spec, 32, static_cast<std::size_t>(16 + (iter & 255)) << 20, out_slots);
                    if (out_slots < 2 || out_slots > 32 || caps.max_neural_slots != out_slots) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }

                    spec::MtpWindow w{};
                    w.max_ctx = 4096;
                    w.reset();
                    (void)w.reanchor_for_prompt(iter * 4, 256);
                    const auto meta = w.encode_meta(w.pos_base + 7);
                    int dp = -1;
                    int db = -1;
                    if (!w.decode_meta(meta, dp, db) || dp != w.pos_base + 7) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }

                    const int out_dim = 131072 + (iter & 7) * 4096;
                    const std::size_t sc =
                        kernels::dense::q4_0_s8tc_chunk_scratch_bytes(out_dim, 4096, 4096);
                    if (sc == 0 || sc > (std::size_t{16} << 20)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_stats_history_metrics_and_router_concurrent_stress() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ModelSpec spec;
    spec.id = "conc-router-m1";
    spec.device_indices = {0};
    spec.max_model_len = 4096;

    auto factory = [&](const serve::ModelSpec& s) -> serve::LoadedModel {
        test::ContractConfig cfg = test::make_reply_cfg(s.id, fmt, "</think>\n\nok<|im_end|>");
        cfg.supports_ram_park = true;
        return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(cfg)), fmt};
    };

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.max_queue_per_model = 16;
    ropts.ram_park_budget_bytes = std::size_t{2} << 30;
    ropts.ram_floor_bytes = 0;
    ropts.mem_avail_override = std::make_shared<std::atomic<std::size_t>>(std::size_t{16} << 30);
    if (!os::supports_vmm_ram_parking()) {
        SEPPIA_TEST_THROWS((void)serve::ModelRouter({spec}, ropts, factory),
                           std::invalid_argument);
        return;
    }
    serve::ModelRouter router({spec}, ropts, factory);
    SEPPIA_TEST_CHECK(router.load("conc-router-m1").ok());

    serve::Metrics metrics;
    metrics.register_model("conc-router-m1");
    serve::StatsHistory history(64, 50);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 32; ++i) {
                    const int role = t % 4;
                    if (role == 0) {
                        auto acq = router.acquire("conc-router-m1");
                        if (acq.status.ok() && acq.pin) {
                            (void)acq.pin->engine->live_stats();
                            acq.pin.release();
                        }
                    } else if (role == 1) {
                        if ((i & 3) == 0) {
                            (void)router.sleep("conc-router-m1");
                            (void)router.wake("conc-router-m1");
                        } else if ((i & 3) == 1) {
                            (void)router.clear_caches("conc-router-m1", tier::TierMask::l1_vram);
                        } else {
                            std::size_t parked = 0;
                            (void)router.force_park_caches("conc-router-m1", &parked);
                        }
                        router.set_max_queue(8 + (i % 8));
                    } else if (role == 2) {
                        metrics.observe_ttft(0.015 + 0.001 * static_cast<double>(i % 5));
                        metrics.observe_tpot(0.004);
                        metrics.observe_itl(0.004);
                        metrics.observe_queue_wait(0.001);
                        metrics.observe_e2e(0.080);
                        metrics.set_running("conc-router-m1", i % 4);
                        metrics.set_waiting("conc-router-m1", i % 3);
                        metrics.record_request("conc-router-m1", serve::ApiProtocol::chat_completions,
                                               FinishReason::stop);
                        metrics.record_tokens("conc-router-m1", 128, 64, 16, ReuseMode::extend,
                                              tier::Location::host_ram);
                        metrics.record_spec("conc-router-m1", 8, 5, 4.2);

                        serve::HistorySample hs{};
                        hs.ts_ms = static_cast<int64_t>(t * 1000 + i);
                        hs.decode_tok_s = 150.0 + static_cast<double>(i);
                        hs.prefill_tok_s = 12000.0;
                        hs.running = i % 4;
                        history.record_sample(std::move(hs));

                        serve::RequestRecord rr{};
                        rr.job_id = "job_" + std::to_string(t) + "_" + std::to_string(i);
                        rr.model = "conc-router-m1";
                        rr.protocol = "openai";
                        rr.prompt_tokens = 128;
                        rr.reused_tokens = (i & 1) ? 64 : 0;
                        rr.generated_tokens = 16;
                        rr.ttft_s = 0.02;
                        rr.decode_tok_s = 160.0;
                        rr.prefill_tok_s = 10000.0;
                        rr.reuse = (i & 1) ? "extend" : "none";
                        rr.finish = "stop";
                        history.record_request(std::move(rr));
                    } else {
                        const auto snaps = router.list();
                        if (snaps.size() != 1u) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        (void)router.find("conc-router-m1");
                        (void)router.in_flight_requests();
                        const std::string prom = metrics.format_prometheus(&router);
                        if (prom.find("seppia_") == std::string::npos) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        const Json hist = history.history_json(&metrics);
                        if (!hist.contains("samples")) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    router.close();

    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_scheduler_and_tier_abort_contention_stress() {
    test::ContractConfig cfg;
    cfg.token_delay_s = 0.0;
    cfg.chunk_tokens = 2;
    cfg.default_tokens.assign(24, 42);
    test::ContractEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 16);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::atomic<int> completed_or_cancelled{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 16; ++i) {
                    auto job = std::make_shared<Job>(
                        std::vector<int32_t>{10 + t, 100 + i, 200 + t + i}, 16, Sampling{});
                    if (sched.submit(job)) {
                        if ((t + i) % 4 == 0) {
                            job->cancel(CancelReason::client_disconnect);
                        } else if ((t + i) % 4 == 1) {
                            sched.withdraw(job);
                        }
                        for (;;) {
                            if (job->take(std::chrono::milliseconds(50)).end) break;
                        }
                        completed_or_cancelled.fetch_add(1, std::memory_order_relaxed);
                    }
                    const auto st = sched.stats();
                    if (st.running < 0 || st.waiting < 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    (void)sched.in_flight();
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    sched.close();

    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_CHECK(completed_or_cancelled.load(std::memory_order_acquire) > 0);
}

void test_v26_8thread_planner_and_profile_tsan_hammer() {
    using namespace seppia::test_fixtures;
    const ModelFixture q4 = make_qwen4_iq4xs();
    const ModelFixture nc = make_nemochonk_q4kxl();
    constexpr int k_threads = 8;
    std::barrier gate(k_threads);
    std::atomic<int> errs{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                gate.arrive_and_wait();
                for (int i = 0; i < 16; ++i) {
                    const std::size_t vram = (i % 3 == 0) ? 24 : ((i % 3 == 1) ? 32 : 96);
                    const mem::DeviceSnapshot dev = make_gpu_by_vram(vram, (t & 1) != 0);
                    const mem::HostSnapshot host = make_host(64, 48, (t & 1) != 0);
                    const ModelFixture& fx = (t % 2 == 0) ? q4 : nc;
                    const mem::Profile pr =
                        mem::pick(dev.facts, mem::Preset::auto_pick, {}, fx.cfg);
                    if (!pr.ctx.is_uncapped_auto() && pr.ctx.tokens <= 0) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                    }
                    Options opts{};
                    const ResolvedOptions res = resolve_options(opts, dev.facts, fx.cfg);
                    mem::PlanRequest req = make_plan_request(res, true);
                    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 262144};
                    const mem::MemoryPlan mp =
                        mem::plan(std::span(&dev, 1), host, fx.fp, req);
                    if (!mp.is_feasible && mp.reject_reason.empty()) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
}

void test_nvfp4_separate_gate_up_concurrent_tsan() {
    constexpr int k_experts = 20;
    constexpr int k_inter = 16;
    constexpr int k_hidden = 64;
    constexpr std::size_t k_blocks_per_row = static_cast<std::size_t>(k_hidden / 64);
    constexpr std::size_t k_row_bytes = k_blocks_per_row * 36u;
    const std::size_t src_bytes = static_cast<std::size_t>(k_experts) * k_inter * k_row_bytes;

    std::vector<uint8_t> raw_gate(src_bytes);
    std::vector<uint8_t> raw_up(src_bytes);
    for (std::size_t i = 0; i < src_bytes; ++i) {
        raw_gate[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x7Fu);
        raw_up[i] = static_cast<uint8_t>((i * 53u + 7u) & 0x7Fu);
    }
    std::vector<float> f_gate(k_experts);
    std::vector<float> f_up(k_experts);
    for (int e = 0; e < k_experts; ++e) {
        f_gate[static_cast<std::size_t>(e)] = 0.5f + 0.05f * static_cast<float>(e);
        f_up[static_cast<std::size_t>(e)] = 0.75f + 0.025f * static_cast<float>(e % 5);
    }

    const std::size_t w13_bytes =
        static_cast<std::size_t>(k_experts) * 2u * k_inter * (k_hidden / 2u);
    const std::size_t sc_bytes =
        static_cast<std::size_t>(k_experts) * 2u * k_inter * (k_hidden / 16u);
    std::vector<uint8_t> ref_w13(w13_bytes);
    std::vector<uint8_t> ref_sc(sc_bytes);
    std::vector<float> ref_f(k_experts);
    weights::reorder_nvfp4_separate_gate_up_experts(raw_gate.data(), f_gate, raw_up.data(), f_up,
                                                  k_experts, k_inter, k_hidden, ref_w13.data(),
                                                  ref_sc.data(), ref_f);

    constexpr int k_threads = 8;
    StartGate gate(k_threads);
    std::atomic<int> errs{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&] {
            std::vector<uint8_t> got_w13(w13_bytes);
            std::vector<uint8_t> got_sc(sc_bytes);
            std::vector<float> got_f(k_experts);
            gate.arrive_and_wait();
            for (int iter = 0; iter < 4; ++iter) {
                weights::reorder_nvfp4_separate_gate_up_experts(
                    raw_gate.data(), f_gate, raw_up.data(), f_up, k_experts, k_inter, k_hidden,
                    got_w13.data(), got_sc.data(), got_f);
                if (got_w13 != ref_w13 || got_sc != ref_sc || got_f != ref_f) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
}

void test_ledger_last_page_epoch() {
    using namespace mem;
    constexpr int k_workers = 8;
    constexpr int k_rounds = 12;
    constexpr std::size_t k_page = 4096;
    constexpr Resource k_pin{ResourceKind::pin};
    constexpr Resource k_ram{ResourceKind::ram};
    constexpr Resource k_first{ResourceKind::device, 2};
    constexpr Resource k_second{ResourceKind::device, 7};
    Ledger ledger({{k_first, Account{.free_bytes = k_workers * k_page}, true, true},
                   {k_second, Account{.free_bytes = k_workers * k_page}, true, true},
                   {k_ram, Account{.free_bytes = k_workers * k_page}},
                   {k_pin, Account{.free_bytes = k_page, .cap_bytes = k_page}}});
    std::barrier gate(k_workers);
    std::atomic<int> errors{0}, winners{0}, blocked{0}, stale{0}, returns{0};
    std::atomic<bool> physical{false};
    const auto observe = [&](const Limit& limit) {
        const auto capacity = limit.resource == k_pin ? k_page : k_workers * k_page;
        return Reading{.free_bytes = capacity - limit.account.owned_bytes};
    };
    const auto check = [&](std::size_t pending, std::size_t owned, uint64_t epoch) {
        const auto state = ledger.snapshot();
        if (!state.healthy || state.epoch != epoch) ++errors;
        const auto& d0 = state.limits[0].account;
        const auto& d1 = state.limits[1].account;
        const auto& ram = state.limits[2].account;
        const auto& pin = state.limits[3].account;
        if (d0.owned_bytes + d1.owned_bytes != owned || ram.owned_bytes != owned ||
            pin.owned_bytes != owned || d0.pending_owned_bytes + d1.pending_owned_bytes != pending ||
            ram.pending_owned_bytes != pending || pin.pending_owned_bytes != pending ||
            pin.pending_bytes != pending || ram.pending_bytes != pending) ++errors;
    };

    std::vector<std::thread> workers;
    for (int id = 0; id < k_workers; ++id) {
        workers.emplace_back([&, id] {
            for (int round = 0; round < k_rounds; ++round) {
                const bool cancel = (round % 3) == 0;
                const uint64_t epoch = 1u + static_cast<unsigned>((round + 2) / 3);
                const auto device = ((id + round) % 2 == 0) ? k_first : k_second;
                std::optional<mem::Reservation> grant;
                gate.arrive_and_wait();
                try {
                    grant.emplace(ledger.reserve(std::array{Amount{device, k_page},
                                                            Amount{k_pin, k_page}}));
                    ++winners;
                } catch (const Exhausted& e) {
                    if (e.resource != k_pin || e.shortfall_bytes != k_page) ++errors;
                    ++blocked;
                }
                gate.arrive_and_wait();
                check(k_page, 0, epoch);
                gate.arrive_and_wait();
                if (id == 0) ledger.refresh(observe, cancel);
                gate.arrive_and_wait();
                if (grant) {
                    try {
                        grant->commit([&] {
                            if (cancel || physical.exchange(true)) ++errors;
                            check(k_page, 0, epoch);
                        });
                    } catch (const std::logic_error&) {
                        if (!cancel) ++errors;
                        ++stale;
                    }
                }
                gate.arrive_and_wait();
                if (id == 0) ledger.refresh(observe);
                gate.arrive_and_wait();
                const auto fence = [&] {
                    gate.arrive_and_wait();
                    check(0, cancel ? 0 : k_page, epoch + unsigned(cancel));
                    if (physical.load() == cancel) ++errors;
                    gate.arrive_and_wait();
                };
                if (grant && !cancel) {
                    grant->release([&] {
                        fence();
                        physical.store(false);
                        ++returns;
                    });
                } else {
                    fence();
                }
                gate.arrive_and_wait();
                check(0, 0, epoch + unsigned(cancel));
            }
        });
    }
    join_all(workers);
    SEPPIA_TEST_EQ(errors.load(), 0);
    SEPPIA_TEST_EQ(winners.load(), k_rounds);
    SEPPIA_TEST_EQ(blocked.load(), k_rounds * (k_workers - 1));
    SEPPIA_TEST_EQ(stale.load(), k_rounds / 3);
    SEPPIA_TEST_EQ(returns.load(), k_rounds - k_rounds / 3);
    SEPPIA_TEST_CHECK(!physical.load());
}

void test_issue_684_async_checkpoint_park_restore_evict_tsan() {
    test::TempDir tmp("conc_issue684_async_park");
    tier::Fingerprint fp{};
    fp.model_hash = 0x684A519CULL;
    auto disk = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
    auto cpu_chunk_alloc = [](std::size_t bytes, std::string*) -> std::optional<tier::ChunkBuffer> {
        auto* raw = static_cast<std::byte*>(os::alloc_aligned(bytes, 64));
        return tier::ChunkBuffer{
            .data = raw,
            .bytes = bytes,
            .owner = std::shared_ptr<void>(raw, [](void* p) noexcept { os::free_aligned(p); }),
            .is_pinned = true,
        };
    };
    tier::HostRam store(std::size_t{512} << 10, std::size_t{128} << 10, cpu_chunk_alloc,
                        std::move(disk));

    test::ContractConfig rcfg{};
    rcfg.max_ctx_tokens = 1024;
    rcfg.max_batch_slots = 8;
    rcfg.max_batch = 8;
    test::ContractRuntime rt(rcfg);

    struct AsyncParkDevice final : engine::LoopDevice {
        tier::Store* store = nullptr;
        std::atomic<int> snap_calls{0};
        std::atomic<int> restore_calls{0};
        bool transfer_pages(engine::PageTransfer& req) override {
            if (req.probe_only) {
                return req.kind == engine::PageTransfer::Kind::park ||
                       req.kind == engine::PageTransfer::Kind::snapshot ||
                       req.kind == engine::PageTransfer::Kind::restore;
            }
            const std::size_t bytes = req.page_ids.size() * 64u;
            if (req.kind == engine::PageTransfer::Kind::snapshot) {
                snap_calls.fetch_add(1, std::memory_order_relaxed);
                req.out_blob->assign(bytes, std::byte{0x68});
                return true;
            }
            if (req.kind == engine::PageTransfer::Kind::park) {
                std::vector<std::byte> blob(bytes, std::byte{0x68});
                auto id = store->park_bytes(*req.entry, blob, req.id);
                if (!id) return false;
                req.id = *id;
                return true;
            }
            if (req.kind == engine::PageTransfer::Kind::restore) {
                restore_calls.fetch_add(1, std::memory_order_relaxed);
                std::vector<std::byte> out(bytes);
                return store->restore_bytes(req.id, out);
            }
            return false;
        }
    };
    auto dev = std::make_unique<AsyncParkDevice>();
    auto* dev_ptr = dev.get();
    dev_ptr->store = &store;

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 128;
    lcfg.min_park_tokens = 32;
    lcfg.sync_bg_park = false;
    engine::Loop loop(rt, nullptr, &store, lcfg, std::move(dev));

    constexpr int k_sessions = 8;
    StartGate gate(k_sessions);
    std::atomic<int> errs{0};
    std::vector<std::thread> threads;
    threads.reserve(k_sessions);
    for (int s = 0; s < k_sessions; ++s) {
        threads.emplace_back([&, s] {
            gate.arrive_and_wait();
            try {
                NullTokenStream sink{};
                std::vector<int32_t> base(64);
                for (int i = 0; i < 64; ++i) base[static_cast<std::size_t>(i)] = s * 1000 + i + 1;
                for (int turn = 0; turn < 6; ++turn) {
                    std::vector<int32_t> prompt = base;
                    for (int k = 0; k < 8; ++k) prompt.push_back(9000 + turn * 16 + k);
                    Prompt p{};
                    p.ids = prompt;
                    p.tenant_ns = static_cast<uint64_t>(s);
                    const GenerateStats gs = loop.generate(p, 2, Sampling{}, {}, sink);
                    if (gs.generated_tokens != 2) errs.fetch_add(1, std::memory_order_relaxed);
                    if (turn == 2 && s == 0) {
                        loop.clear_caches(tier::TierMask::l1_vram);
                    }
                }
            } catch (...) {
                errs.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(threads);
    loop.stop();
    SEPPIA_TEST_EQ(errs.load(std::memory_order_acquire), 0);
}

void test_ram_bg_park_oversize_falls_back_to_sync_park_without_note() {
    auto cpu_chunk_alloc = [](std::size_t bytes, std::string*) -> std::optional<tier::ChunkBuffer> {
        auto* raw = static_cast<std::byte*>(os::alloc_aligned(bytes, 64));
        return tier::ChunkBuffer{
            .data = raw,
            .bytes = bytes,
            .owner = std::shared_ptr<void>(raw, [](void* p) noexcept { os::free_aligned(p); }),
            .is_pinned = true,
        };
    };
    tier::HostRam store(std::size_t{256} << 10, std::size_t{64} << 10, cpu_chunk_alloc);

    struct BigPageContract final : test::ContractRuntime {
        explicit BigPageContract(test::ContractConfig cfg) : test::ContractRuntime(cfg) {
            info_.batch_spec.kv_page_bytes = std::size_t{256} << 20;
        }
    };
    test::ContractConfig rcfg{};
    rcfg.max_ctx_tokens = 128;
    rcfg.max_batch_slots = 2;
    rcfg.max_batch = 2;
    BigPageContract rt(rcfg);

    struct RamFallbackDevice final : engine::LoopDevice {
        tier::Store* store = nullptr;
        std::atomic<int> snap_calls{0};
        std::atomic<int> park_calls{0};
        bool transfer_pages(engine::PageTransfer& req) override {
            if (req.probe_only) {
                return req.kind == engine::PageTransfer::Kind::park ||
                       req.kind == engine::PageTransfer::Kind::snapshot ||
                       req.kind == engine::PageTransfer::Kind::restore;
            }
            if (req.kind == engine::PageTransfer::Kind::snapshot) {
                snap_calls.fetch_add(1, std::memory_order_relaxed);
                req.out_blob->assign(64u, std::byte{0x42});
                return true;
            }
            if (req.kind == engine::PageTransfer::Kind::park) {
                park_calls.fetch_add(1, std::memory_order_relaxed);
                std::vector<std::byte> blob(64u, std::byte{0x42});
                auto id = store->park_bytes(*req.entry, blob, req.id);
                if (!id) return false;
                req.id = *id;
                return true;
            }
            if (req.kind == engine::PageTransfer::Kind::restore) {
                std::vector<std::byte> out(64u);
                return store->restore_bytes(req.id, out);
            }
            return false;
        }
    };
    auto dev = std::make_unique<RamFallbackDevice>();
    auto* dev_ptr = dev.get();
    dev_ptr->store = &store;

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 128;
    lcfg.min_park_tokens = 32;
    lcfg.sync_bg_park = false;
    engine::Loop loop(rt, nullptr, &store, lcfg, std::move(dev));

    perf::RequestScope perf_scope;
    NullTokenStream sink{};
    for (int turn = 0; turn < 2; ++turn) {
        std::vector<int32_t> prompt(96);
        for (int i = 0; i < 96; ++i) prompt[static_cast<std::size_t>(i)] = turn * 1000 + 100 + i;
        Prompt p{};
        p.ids = prompt;
        const GenerateStats gs = loop.generate(p, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(gs.generated_tokens, 2);
    }
    loop.stop();
    SEPPIA_TEST_EQ(dev_ptr->snap_calls.load(std::memory_order_relaxed), 0);
    SEPPIA_TEST_CHECK(dev_ptr->park_calls.load(std::memory_order_relaxed) >= 1);
    SEPPIA_TEST_EQ(test::perf_note_count("tier_bg_park_oversize"), std::size_t{0});
}

void test_solo_before_round_yield_concurrent_submitters_tsan() {
    class ConcurrentDrafter final : public spec::Drafter {
      public:
        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.fingerprint_hash = 11;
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
    };

    class SoloYieldRuntime final : public test::ContractRuntime {
      public:
        explicit SoloYieldRuntime(const test::ContractConfig& config)
            : test::ContractRuntime(config) {
            info_.caps.batch.max_spec_verify_rows = 128;
            info_.batch_spec.max_spec_verify_rows = 16;
            info_.batch_spec.page_tokens = 16;
            info_.batch_spec.min_prefix_align_tokens = 16;
            info_.supports_paged_solo_spec = true;
        }

        spec::Stats run_spec_decode(const models::SpecRequest& req,
                                    FunctionRef<bool(std::span<const int32_t>)> emit) override {
            spec::Stats st{};
            int pos = req.start_pos;
            const int32_t anchor = 31;
            if (emit && !emit(std::span<const int32_t>(&anchor, 1))) {
                st.finish = FinishReason::cancelled;
                return st;
            }
            st.generated_tokens = 1;
            ++pos;
            while (st.generated_tokens < req.max_new_tokens) {
                if (req.cancel.is_requested()) {
                    st.drafter_synced = false;
                    st.finish = FinishReason::cancelled;
                    return st;
                }
                if (req.sink != nullptr && !req.sink->before_round(pos, 8)) {
                    st.drafter_synced = false;
                    st.finish = FinishReason::cancelled;
                    return st;
                }
                const int32_t tok = 32;
                if (emit && !emit(std::span<const int32_t>(&tok, 1))) {
                    st.drafter_synced = false;
                    st.finish = FinishReason::cancelled;
                    return st;
                }
                ++st.generated_tokens;
                ++st.rounds;
                ++pos;
                if (req.sink != nullptr &&
                    !req.sink->after_round(pos, std::span<const int32_t>(&tok, 1))) {
                    st.drafter_synced = false;
                    st.finish = FinishReason::cancelled;
                    return st;
                }
            }
            st.drafter_synced = true;
            st.finish = FinishReason::length;
            return st;
        }
    };

    test::ContractConfig rcfg{};
    rcfg.max_ctx_tokens = 512;
    rcfg.max_batch_slots = 4;
    rcfg.max_batch = 4;
    rcfg.default_tokens = {33};
    SoloYieldRuntime rt(rcfg);
    ConcurrentDrafter drafter;

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 64;
    lcfg.idle_vmm_reclaim_ms = 0;
    lcfg.allow_solo_spec = true;
    engine::Loop loop(rt, &drafter, nullptr, lcfg);

    constexpr int k_threads = 8;
    constexpr int k_rounds_per_thread = 6;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                for (int r = 0; r < k_rounds_per_thread; ++r) {
                    std::vector<int32_t> ids(16);
                    for (int i = 0; i < 16; ++i) {
                        ids[static_cast<std::size_t>(i)] = 100 + t * 64 + r * 4 + i;
                    }
                    Prompt p{};
                    p.ids = ids;
                    Sampling sampling{};
                    sampling.temperature = 0.0f;

                    const bool abort_after_first = ((t + r) % 4 == 0);
                    auto cancel_flag = std::make_shared<std::atomic<uint8_t>>(0);
                    CancelToken cancel{cancel_flag.get()};
                    struct StreamCounter final : TokenStream {
                        bool abort_on_first = false;
                        std::atomic<uint8_t>* flag = nullptr;
                        int count = 0;
                        bool on_tokens(std::span<const int32_t> toks) override {
                            count += static_cast<int>(toks.size());
                            if (abort_on_first && count >= 1 && flag != nullptr) {
                                CancelToken::request(*flag, CancelReason::client_disconnect);
                                return false;
                            }
                            return true;
                        }
                    } stream;
                    stream.abort_on_first = abort_after_first;
                    stream.flag = cancel_flag.get();

                    const GenerateStats gs = loop.generate(p, 8, sampling, {}, stream, cancel);
                    if (abort_after_first) {
                        if (gs.finish != FinishReason::cancelled && gs.generated_tokens < 1) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (gs.generated_tokens != 8 || stream.count != 8) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    join_all(workers);
    loop.stop();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(loop.max_zero_progress_streak(), uint64_t{0});
}

void test_graph_seal_notes_and_moe_tier_atomic_16t_tsan() {
    constexpr int k_threads = 16;
    constexpr int k_iters = 256;
    perf::state().reset();

    std::atomic<bool> remapped_flag{false};
    std::barrier sync(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            sync.arrive_and_wait();
            for (int iter = 0; iter < k_iters; ++iter) {
                nn::StepKey key{};
                key.bucket_rows = static_cast<std::uint16_t>(1 + ((t + iter) % 32));
                key.bucket_slots = static_cast<std::uint16_t>(1 + (t % 8));
                key.head_kind = static_cast<std::uint8_t>((t + iter) % 4);
                key.step_kind = static_cast<std::uint8_t>((iter >> 2) % 5);
                key.kv_format = static_cast<std::uint8_t>(kv::Format::seal4);
                key.flags = static_cast<std::uint8_t>(iter & 0x3Fu);
                key.kv_generation = static_cast<std::uint32_t>(iter & 7);
                key.direct_experts = ((t + iter) & 1) != 0;
                key.family_bits = static_cast<std::uint64_t>(t) << 32 | static_cast<std::uint64_t>(iter);

                const std::uint8_t part = nn::graph_key_partition(key);
                if (part != (key.direct_experts ? std::uint8_t{1} : std::uint8_t{0})) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }

                char buf[256]{};
                const std::size_t n = nn::format_graph_key(key, buf, sizeof(buf));
                if (n == 0 || n >= sizeof(buf)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                perf::state().note("graph_live_capture_blocked", buf);

                if ((t & 3) == 0) {
                    remapped_flag.store(((iter & 1) == 0), std::memory_order_release);
                } else {
                    const bool v = remapped_flag.load(std::memory_order_acquire);
                    (void)v;
                }
                if ((iter & 31) == 0) {
                    const auto snap = perf::state().snapshot_notes();
                    if (snap.empty()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const std::string line = perf::state().format_warnings();
                    if (line.empty()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    join_all(workers);

    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    const auto notes = perf::state().snapshot_notes();
    bool saw_blocked = false;
    for (const auto& [tag, count] : notes) {
        if (tag == "graph_live_capture_blocked" && count >= static_cast<std::uint64_t>(k_threads)) {
            saw_blocked = true;
            break;
        }
    }
    SEPPIA_TEST_CHECK(saw_blocked);
    const std::string warnings = perf::state().format_warnings();
    SEPPIA_TEST_CHECK(warnings.find("rows=") != std::string::npos);
    SEPPIA_TEST_CHECK(warnings.find("direct=") != std::string::npos);
}

void test_batch_c4_mixed_temperature_mid_decode_slot_abort() {
    auto expected_token = [](int32_t tag, int step, bool stochastic, uint64_t seed) noexcept {
        const int32_t mix =
            stochastic ? static_cast<int32_t>((seed * 31ULL + static_cast<uint64_t>(step) * 7ULL) %
                                              97ULL)
                       : 0;
        return 1000 + tag * 100 + step * 3 + mix;
    };

    class MixedBatchDrafter final : public spec::Drafter, public spec::BatchDrafter {
      public:
        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.fingerprint_hash = 42u;
            c.max_tokens = 2;
            c.max_verify_nodes = 4;
            return c;
        }
        spec::BatchDrafter* batch() noexcept override { return this; }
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

        spec::SlotCaps slot_caps() const noexcept override { return {4, 4, 0}; }
        void init_slots(int, Stream) override {}
        void reset_slot(int32_t slot_id, Stream) override {
            std::lock_guard lk(mu_);
            slot_tags_.erase(slot_id);
        }
        void retain_slot_prefix(int32_t, int, Stream) override {}
        void observe_slot(int32_t slot_id, int, std::span<const int32_t> tokens, const uint16_t*,
                          Stream) override {
            if (!tokens.empty()) {
                std::lock_guard lk(mu_);
                if (!slot_tags_.contains(slot_id)) {
                    slot_tags_[slot_id] = tokens.front() / 100;
                }
            }
        }
        spec::BatchProposeHandle propose_slots_begin(std::span<const spec::ProposeSlot> slots, int,
                                                     Stream) override {
            spec::BatchProposeHandle h{};
            h.slot_count = static_cast<int32_t>(slots.size());
            h.max_draft_tokens = 2;
            h.pending = !slots.empty();
            last_slots_.assign(slots.begin(), slots.end());
            return h;
        }
        void propose_slots_end(const spec::BatchProposeHandle&, std::span<int32_t> out_tokens,
                               std::span<float> out_confs, std::span<int32_t> out_counts,
                               int slot_stride_tokens, Stream) override {
            std::lock_guard lk(mu_);
            for (std::size_t i = 0; i < last_slots_.size() && i < out_counts.size(); ++i) {
                const spec::ProposeSlot& ps = last_slots_[i];
                const int n = std::min({2, ps.max_draft_tokens, slot_stride_tokens});
                out_counts[i] = n;
                const int32_t tag = slot_tags_.contains(ps.slot_id) ? slot_tags_[ps.slot_id] : 0;
                const bool stoch = ps.temperature > 0.0f;
                const int step0 = std::max(0, ps.token_pos - 16);
                for (int k = 0; k < n; ++k) {
                    const std::size_t idx = i * static_cast<std::size_t>(slot_stride_tokens) +
                                            static_cast<std::size_t>(k);
                    const int32_t mix =
                        stoch ? static_cast<int32_t>(
                                    (ps.rng_seed * 31ULL + static_cast<uint64_t>(step0 + 1 + k) * 7ULL) %
                                    97ULL)
                              : 0;
                    out_tokens[idx] = 1000 + tag * 100 + (step0 + 1 + k) * 3 + mix;
                    if (idx < out_confs.size()) out_confs[idx] = 0.9f;
                }
            }
        }

      private:
        std::mutex mu_;
        std::unordered_map<int32_t, int32_t> slot_tags_;
        std::vector<spec::ProposeSlot> last_slots_;
    };

    class MixedBatchAbortRuntime final : public test::ContractRuntime {
      public:
        explicit MixedBatchAbortRuntime(const test::ContractConfig& config)
            : test::ContractRuntime(config) {
            info_.caps.batch.max_spec_verify_rows = 32;
            info_.batch_spec.max_spec_verify_rows = 32;
            info_.batch_spec.page_tokens = 16;
            info_.batch_spec.min_prefix_align_tokens = 16;
            info_.supports_paged_solo_spec = false;
        }

        void reset_slot(int32_t slot_id) override {
            std::lock_guard lk(slot_mu_);
            slot_tag_.erase(slot_id);
        }

        void prefill(std::span<const models::PrefillRequest> reqs,
                     std::span<models::PrefillOut> out, spec::Drafter* drafter) override {
            {
                std::lock_guard lk(slot_mu_);
                for (const auto& r : reqs) {
                    if (r.start_pos == 0 && !r.tokens.empty()) {
                        slot_tag_[r.slot_id] = r.tokens.front() / 100;
                    }
                }
            }
            test::ContractRuntime::prefill(reqs, out, drafter);
        }

        nn::SlotSample sample_logits(const models::SampleRequest& req) override {
            int32_t tag = 0;
            {
                std::lock_guard lk(slot_mu_);
                if (auto it = slot_tag_.find(req.slot_id); it != slot_tag_.end()) tag = it->second;
            }
            const bool stoch = req.sampling.params.temperature > 0.0f;
            const int32_t mix =
                stoch ? static_cast<int32_t>((req.sampling.rng_seed * 31ULL) % 97ULL) : 0;
            return nn::SlotSample{1000 + tag * 100 + mix, nn::SlotError::none, std::nullopt};
        }

        nn::BatchOut step_batch(const nn::BatchRequest& req) override {
            toks_.clear();
            accepted_.clear();
            errs_.clear();
            std::lock_guard lk(slot_mu_);
            if (req.slots.size() >= 3) saw_mixed_batch_.store(true, std::memory_order_release);
            for (std::size_t i = 0; i < req.slots.size(); ++i) {
                const auto& sl = req.slots[i];
                const auto sp = i < req.sampling.size() ? req.sampling[i] : nn::SlotSampling{};
                const int32_t tag = slot_tag_.contains(sl.slot_id) ? slot_tag_[sl.slot_id] : 0;
                const bool stoch = sp.params.temperature > 0.0f;
                const int base_step = std::max(1, sl.seq_tokens - 15);
                auto tok_at = [&](int step) {
                    const int32_t mix =
                        stoch ? static_cast<int32_t>(
                                    (sp.rng_seed * 31ULL + static_cast<uint64_t>(step) * 7ULL) %
                                    97ULL)
                              : 0;
                    return 1000 + tag * 100 + step * 3 + mix;
                };
                int acc = 0;
                const int draft_n = req.is_spec_verify() ? std::max(0, sl.draft_tokens) : 0;
                const int draft_base = std::max(0, sl.offset_rows - static_cast<int>(i));
                for (int k = 0; k < draft_n; ++k) {
                    const std::size_t d_idx = static_cast<std::size_t>(draft_base + k);
                    if (d_idx < req.draft_token_ids.size() &&
                        req.draft_token_ids[d_idx] == tok_at(base_step + k)) {
                        ++acc;
                    } else {
                        break;
                    }
                }
                if (req.is_spec_verify()) {
                    accepted_.push_back(acc);
                }
                toks_.push_back(tok_at(base_step + acc));
                errs_.push_back(nn::SlotError::none);
            }
            nn::BatchOut out{};
            out.sampled_tokens = toks_;
            if (req.is_spec_verify()) out.slot_accepted_tokens = accepted_;
            out.slot_errors = errs_;
            return out;
        }

        bool saw_mixed_batch() const noexcept {
            return saw_mixed_batch_.load(std::memory_order_acquire);
        }

      private:
        std::mutex slot_mu_;
        std::unordered_map<int32_t, int32_t> slot_tag_;
        std::vector<int32_t> toks_;
        std::vector<int32_t> accepted_;
        std::vector<nn::SlotError> errs_;
        std::atomic<bool> saw_mixed_batch_{false};
    };

    test::ContractConfig rcfg{};
    rcfg.max_ctx_tokens = 512;
    rcfg.max_batch_slots = 4;
    rcfg.max_batch = 4;
    rcfg.token_delay_s = 0.002;
    MixedBatchAbortRuntime rt(rcfg);
    MixedBatchDrafter drafter;

    engine::LoopConfig lcfg{};
    lcfg.prefill_chunk_tokens = 64;
    lcfg.idle_vmm_reclaim_ms = 0;
    lcfg.allow_solo_spec = false;
    engine::Loop loop(rt, &drafter, nullptr, lcfg);

    constexpr int k_slots = 4;
    constexpr int k_gen = 12;
    auto run_wave = [&](bool abort_slot1) {
        StartGate gate(k_slots);
        std::array<GenerateStats, k_slots> stats{};
        std::array<std::vector<int32_t>, k_slots> emitted{};
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_slots);

        for (int s = 0; s < k_slots; ++s) {
            workers.emplace_back([&, s] {
                gate.arrive_and_wait();
                try {
                    const int32_t tag = (abort_slot1 ? 1 : 5) + s;
                    std::vector<int32_t> ids(16);
                    for (int i = 0; i < 16; ++i) ids[static_cast<std::size_t>(i)] = tag * 100 + i;
                    Prompt p{};
                    p.ids = ids;
                    Sampling sp{};
                    const bool stoch = (s % 2 == 1);
                    sp.temperature = stoch ? 0.6f : 0.0f;
                    sp.seed = stoch ? static_cast<uint64_t>(42 + s * 19) : 0ULL;

                    auto cancel_flag = std::make_shared<std::atomic<uint8_t>>(0);
                    CancelToken cancel{cancel_flag.get()};
                    struct Collector final : TokenStream {
                        std::vector<int32_t>* out = nullptr;
                        bool abort_mid = false;
                        std::atomic<uint8_t>* flag = nullptr;
                        bool on_tokens(std::span<const int32_t> toks) override {
                            out->insert(out->end(), toks.begin(), toks.end());
                            if (abort_mid && out->size() >= 2 && flag != nullptr) {
                                CancelToken::request(*flag, CancelReason::client_disconnect);
                                return false;
                            }
                            return true;
                        }
                    } stream;
                    stream.out = &emitted[static_cast<std::size_t>(s)];
                    stream.abort_mid = abort_slot1 && (s == 1);
                    stream.flag = cancel_flag.get();

                    stats[static_cast<std::size_t>(s)] =
                        loop.generate(p, k_gen, sp, {}, stream, cancel);

                    if (stream.abort_mid) {
                        if (stats[static_cast<std::size_t>(s)].finish != FinishReason::cancelled ||
                            emitted[static_cast<std::size_t>(s)].empty() ||
                            emitted[static_cast<std::size_t>(s)].size() >=
                                static_cast<std::size_t>(k_gen)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        const auto& got = emitted[static_cast<std::size_t>(s)];
                        if (stats[static_cast<std::size_t>(s)].finish != FinishReason::length ||
                            stats[static_cast<std::size_t>(s)].generated_tokens != k_gen ||
                            static_cast<int>(got.size()) != k_gen) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        for (int step = 0; step < k_gen; ++step) {
                            if (got[static_cast<std::size_t>(step)] !=
                                expected_token(tag, step, stoch, sp.seed.value_or(0ULL))) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        join_all(workers);
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    };

    run_wave(true);
    run_wave(false);
    loop.stop();
    SEPPIA_TEST_CHECK(rt.saw_mixed_batch());
    SEPPIA_TEST_EQ(loop.max_zero_progress_streak(), uint64_t{0});
}

}  // namespace

int main() {
    return seppia::test::run("concurrency", [] {
        test_ledger_last_page_epoch();
        test_kernel_attr_cache_stress();
        test_grammar_engine_concurrent_stress();
        test_thinking_guard_concurrent_stress();
        test_serve_http_sse_concurrent_stress();
        test_serve_backpressure();
        test_serve_disconnect_and_stop();
        test_scheduler_submit_withdraw_close();
        test_log_and_telemetry_stress();
        test_resolve_seed_stress();
        test_disk_tier_concurrent_stress();
        test_kv_l123_tier_concurrent_stress();
        test_ple_prefetch_worker_concurrent_stress();
        test_r5_perf_engine_notes_and_pack_stress();
        test_request_scope_16_thread_and_overflow();
        test_os_direct_io_and_stream_parser_concurrent_stress();
        test_perf_engine_notes_and_nvml_load_stress();
        test_wave2a_host_predicates_and_perf_notes_stress();
        test_tokenizer_parallel_tsan_stress();
        test_expert_tier_policy_concurrent_stress();
        test_stats_history_metrics_and_router_concurrent_stress();
        test_scheduler_and_tier_abort_contention_stress();
        test_v26_8thread_planner_and_profile_tsan_hammer();
        test_wave_u_contracts_tsan();
        test_nvfp4_separate_gate_up_concurrent_tsan();
        test_issue_684_async_checkpoint_park_restore_evict_tsan();
        test_ram_bg_park_oversize_falls_back_to_sync_park_without_note();
        test_solo_before_round_yield_concurrent_submitters_tsan();
        test_graph_seal_notes_and_moe_tier_atomic_16t_tsan();
        test_batch_c4_mixed_temperature_mid_decode_slot_abort();
    });
}
