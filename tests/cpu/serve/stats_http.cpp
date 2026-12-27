#include "core/log.h"
#include "engine/fake.h"
#include "engine/loop.h"
#include "engine/memory_map.h"
#include "inkling2_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "serve/auth.h"
#include "serve/http.h"
#include "serve/protocol.h"
#include "serve_fixture.h"
#include "test_support.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;
using namespace test;

struct SseResult {
    std::string reasoning;
    std::string content;
    std::string finish;
    Json tool_calls = Json::array();
    bool done = false;
};

SseResult collect_sse(const std::string& body) {
    SseResult r;
    for (const Json& chunk : parse_openai_sse_chunks(body, r.done)) {
        if (chunk.at("choices").empty()) continue;
        const Json& c0 = chunk.at("choices")[0];
        if (!c0.at("finish_reason").is_null()) r.finish = c0.at("finish_reason").get<std::string>();
        const Json& d = c0.at("delta");
        if (d.contains("reasoning_content")) r.reasoning += d["reasoning_content"].get<std::string>();
        if (d.contains("content") && d["content"].is_string()) r.content += d["content"].get<std::string>();
        if (!d.contains("tool_calls")) continue;
        for (const Json& tc : d["tool_calls"]) {
            const std::size_t index = tc.at("index").get<std::size_t>();
            if (tc.contains("id")) {
                SEPPIA_TEST_EQ(index, r.tool_calls.size());
                SEPPIA_TEST_EQ(tc.at("type").get<std::string>(), std::string("function"));
                r.tool_calls.push_back(Json{{"id", tc["id"]},
                                            {"name", tc.at("function").at("name")},
                                            {"arguments", tc.at("function").at("arguments")}});
            } else {
                SEPPIA_TEST_CHECK(index < r.tool_calls.size() && !tc.at("function").contains("name"));
                r.tool_calls[index]["arguments"] =
                    r.tool_calls[index]["arguments"].get<std::string>() +
                    tc.at("function").at("arguments").get<std::string>();
            }
        }
    }
    return r;
}

std::string inkling_reply(std::string_view thinking, std::string_view text) {
    std::string s;
    if (!thinking.empty()) {
        s.append(models::inkling2::k_message_model).append(models::inkling2::k_content_thinking)
            .append(thinking).append(models::inkling2::k_end_message);
    }
    if (!text.empty()) {
        s.append(models::inkling2::k_message_model).append(models::inkling2::k_content_text)
            .append(text).append(models::inkling2::k_end_message);
    }
    return s.append(models::inkling2::k_end_sampling);
}

void test_http_endpoints_and_completions() {
    const text::ChatFormat fmt = make_inkling2_test_format();
    FakeConfig cfg = make_reply_cfg("inkling-2-mini-test", fmt, inkling_reply("step 1", "Hello from seppia!"), 32768);
    cfg.initial_stats.model_id = "inkling-2-mini";
    cfg.has_vision = false;
    cfg.initial_stats.gpu_name = "NVIDIA GeForce RTX 4090";
    cfg.initial_stats.gpu_cc = 89;
    cfg.initial_stats.gpu_sms = 128;
    cfg.initial_stats.precision_name = "int8+nvfp4+k8v4";
    cfg.initial_stats.dense_summary = "int8";
    cfg.initial_stats.kv_format = kv::Format::k8v4;
    cfg.initial_stats.drafter = draft::Kind::dspark;
    cfg.initial_stats.drafter_min_confidence = 0.8f;
    cfg.initial_stats.moe_cache_live_slots = 192;
    cfg.initial_stats.moe_cache_max_slots = 256;
    cfg.initial_stats.moe_cache_direct_experts = 10240;
    cfg.initial_stats.perf_gates.live_graph_inst_count = 3;
    cfg.initial_stats.spill.is_active = true;
    cfg.initial_stats.spill.mode = SpillMode::hybrid;
    cfg.initial_stats.spill.hit_pct = 94.5;
    cfg.initial_stats.spill.cpu_misses = 12;
    cfg.initial_stats.spill.promotions = 5;
    cfg.initial_stats.spill.crossover_tokens = 48;
    cfg.initial_stats.spill.elastic_layers = 40;
    cfg.initial_stats.spill.spilled_layers = 16;
    cfg.initial_stats.spill.min_layer_live_slots = 192;
    cfg.initial_stats.spill.max_layer_slots = 256;
    cfg.initial_stats.spill.direct_experts = 10240;
    cfg.initial_stats.spill.measured_pcie_gbps = 24.5;
    cfg.initial_stats.spill.off_gpu_expert_bytes = std::size_t{4} << 30;
    cfg.initial_stats.memory_map.tiers.push_back(MemoryTierBudget{
        .tier = MemoryTier::vram,
        .label = "GPU 0 · RTX 4090",
        .total_bytes = uint64_t{24} << 30,
        .used_bytes = uint64_t{20} << 30,
        .budget_cap_bytes = uint64_t{23} << 30,
        .floor_bytes = uint64_t{1} << 30,
    });
    cfg.initial_stats.memory_map.segments.push_back(MemorySegment{
        .tier = MemoryTier::vram,
        .kind = "moe_cache",
        .owner = "moe.cache",
        .label = "MoE Hot Expert Cache",
        .used_bytes = uint64_t{10} << 30,
        .reserved_bytes = uint64_t{10} << 30,
        .slots_used = 192,
        .slots_max = 256,
    });
    cfg.initial_stats.memory_map.layers.push_back(LayerResidency{
        .layer_idx = 0,
        .gpu_slots = 192,
        .total_slots = 256,
    });

    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "Swift-Inkling-2-Mini";
    TestServer ts(std::move(cfg), fmt, opts);

    {
        const auto res = get_raw(ts.cli, "/");
        SEPPIA_TEST_CHECK(res.get_header_value("Content-Type").find("text/html") != std::string::npos);
        for (const char* needle : {"<title>seppia</title>", "local inference", "/v1/stats",
                                   "x_completion_tokens", "DECODE SPEED", "hud-spark"}) {
            SEPPIA_TEST_CHECK(res.body.find(needle) != std::string::npos);
        }
        SEPPIA_TEST_CHECK(res.body.find("system-prompt") == std::string::npos);
    }
    {
        const Json j = get_json(ts.cli, "/health");
        SEPPIA_TEST_EQ(j.at("status").get<std::string>(), "ok");
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), "Swift-Inkling-2-Mini");
        SEPPIA_TEST_EQ(j.at("max_queue").get<int>(), 2);
    }
    {
        const Json j = get_json(ts.cli, "/v1/models");
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), "list");
        SEPPIA_TEST_EQ(j.at("data").size(), std::size_t{1});
        SEPPIA_TEST_EQ(j.at("data")[0].at("id").get<std::string>(), "Swift-Inkling-2-Mini");
    }
    {
        const Json j = get_json(ts.cli, "/v1/stats");
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), "Swift-Inkling-2-Mini");
        SEPPIA_TEST_EQ(j.at("gpu").at("name").get<std::string>(), "NVIDIA GeForce RTX 4090");
        SEPPIA_TEST_EQ(j.at("precision").get<std::string>(), "int8+nvfp4+k8v4");
        SEPPIA_TEST_EQ(j.at("kv").at("format").get<std::string>(), "k8v4");
        SEPPIA_TEST_EQ(j.at("kv").at("max_tokens").get<int>(), 32768);
        SEPPIA_TEST_EQ(j.at("drafter").at("kind").get<std::string>(), "dspark");
        SEPPIA_TEST_EQ(j.at("queue").at("max_queue").get<int>(), 2);
        SEPPIA_TEST_CHECK(!j.at("has_vision").get<bool>());
        const Json& moe_cache = j.at("moe_cache");
        SEPPIA_TEST_EQ(moe_cache.at("live_slots").get<int>(), 192);
        SEPPIA_TEST_EQ(moe_cache.at("max_slots").get<int>(), 256);
        SEPPIA_TEST_EQ(moe_cache.at("direct_experts").get<int>(), 10240);
        SEPPIA_TEST_EQ(j.at("perf_gates").at("live_graph_inst_count").get<uint64_t>(), uint64_t{3});
        const Json& spill = j.at("spill");
        SEPPIA_TEST_CHECK(spill.at("active").get<bool>());
        SEPPIA_TEST_EQ(spill.at("mode").get<std::string>(), "hybrid");
        SEPPIA_TEST_CHECK(std::abs(spill.at("hit_pct").get<double>() - 94.5) < 1e-6);
        SEPPIA_TEST_EQ(spill.at("cpu_misses").get<uint64_t>(), uint64_t{12});
        SEPPIA_TEST_EQ(spill.at("promotions").get<uint64_t>(), uint64_t{5});
        SEPPIA_TEST_EQ(spill.at("crossover_tokens").get<int>(), 48);
        SEPPIA_TEST_EQ(spill.at("elastic_layers").get<int>(), 40);
        SEPPIA_TEST_EQ(spill.at("spilled_layers").get<int>(), 16);
        SEPPIA_TEST_EQ(spill.at("min_layer_live_slots").get<int>(), 192);
        SEPPIA_TEST_EQ(spill.at("max_layer_slots").get<int>(), 256);
        SEPPIA_TEST_EQ(spill.at("direct_experts").get<int>(), 10240);
        SEPPIA_TEST_CHECK(std::abs(spill.at("measured_pcie_gbps").get<double>() - 24.5) < 1e-6);
        SEPPIA_TEST_EQ(spill.at("off_gpu_expert_bytes").get<uint64_t>(), uint64_t{4} << 30);
        const Json& mmap = j.at("memory_map");
        SEPPIA_TEST_EQ(mmap.at("tiers").size(), std::size_t{1});
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("tier").get<std::string>(), "vram");
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("label").get<std::string>(), "GPU 0 · RTX 4090");
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("total_bytes").get<uint64_t>(), uint64_t{24} << 30);
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("used_bytes").get<uint64_t>(), uint64_t{20} << 30);
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("budget_cap_bytes").get<uint64_t>(),
                       uint64_t{23} << 30);
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("floor_bytes").get<uint64_t>(), uint64_t{1} << 30);
        SEPPIA_TEST_EQ(mmap.at("tiers")[0].at("pinned_bytes").get<uint64_t>(), uint64_t{0});
        SEPPIA_TEST_EQ(mmap.at("segments").size(), std::size_t{1});
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("tier").get<std::string>(), "vram");
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("kind").get<std::string>(), "moe_cache");
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("owner").get<std::string>(), "moe.cache");
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("label").get<std::string>(),
                       "MoE Hot Expert Cache");
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("used_bytes").get<uint64_t>(),
                       uint64_t{10} << 30);
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("reserved_bytes").get<uint64_t>(),
                       uint64_t{10} << 30);
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("slots_used").get<uint64_t>(), uint64_t{192});
        SEPPIA_TEST_EQ(mmap.at("segments")[0].at("slots_max").get<uint64_t>(), uint64_t{256});
        SEPPIA_TEST_EQ(mmap.at("layers").size(), std::size_t{1});
        SEPPIA_TEST_EQ(mmap.at("layers")[0].at("l").get<int>(), 0);
        SEPPIA_TEST_EQ(mmap.at("layers")[0].at("gpu").get<int>(), 192);
        SEPPIA_TEST_EQ(mmap.at("layers")[0].at("total").get<int>(), 256);
        SEPPIA_TEST_EQ(name_of(static_cast<MemoryTier>(99)), std::string_view("unknown"));
        const Json& gpu = j.at("gpu");
        for (const char* k : {"util_pct", "power_w", "power_limit_w", "temp_c"}) {
            SEPPIA_TEST_CHECK(gpu.contains(k) && (gpu[k].is_null() || gpu[k].is_number()));
        }
        const Json& sys = j.at("system");
        SEPPIA_TEST_CHECK(sys.at("cpu_name").is_string() &&
                          sys.contains("cpu_pct") && (sys["cpu_pct"].is_null() || sys["cpu_pct"].is_number()));
        SEPPIA_TEST_CHECK(sys.at("ram_total_bytes").get<uint64_t>() > 0 &&
                          sys.at("ram_used_bytes").get<uint64_t>() <= sys.at("ram_total_bytes").get<uint64_t>() &&
                          sys.at("swap_used_bytes").get<uint64_t>() <= sys.at("swap_total_bytes").get<uint64_t>());
    }
    {
        const Json j = post_json(ts.cli, "/v1/chat/completions",
                                 chat_req("Swift-Inkling-2-Mini", "hi", {{"stream", false}}));
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), "chat.completion");
        const Json& msg = j.at("choices")[0].at("message");
        SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), "step 1");
        SEPPIA_TEST_EQ(msg.at("content").get<std::string>(), "Hello from seppia!");
        SEPPIA_TEST_EQ(j.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
        SEPPIA_TEST_CHECK(j.at("usage").at("completion_tokens").get<int>() > 0);
        const Json sj = get_json(ts.cli, "/v1/stats");
        SEPPIA_TEST_CHECK(sj.at("last_request").at("generated_tokens").get<int>() > 0 &&
                          sj.at("kv").at("used_tokens").get<int>() > 0);
    }
    {
        const auto res = post_raw(ts.cli, "/v1/chat/completions",
                                  chat_req("Swift-Inkling-2-Mini", "stream please",
                                           {{"stream", true}, {"stream_options", {{"include_usage", true}}}})
                                      .dump(),
                                  200);
        SEPPIA_TEST_CHECK(res.get_header_value("Content-Type").find("text/event-stream") != std::string::npos);
        bool saw_done = false;
        bool saw_usage = false;
        int usage_ct = 0;
        int delta_chunks = 0;
        std::string reasoning;
        std::string content;
        std::string finish;
        for (const Json& chunk : parse_openai_sse_chunks(res.body, saw_done)) {
            SEPPIA_TEST_CHECK(!chunk.contains("x_completion_tokens"));
            if (chunk.contains("usage") && !chunk["usage"].is_null()) {
                saw_usage = true;
                usage_ct = chunk["usage"].at("completion_tokens").get<int>();
            }
            if (chunk.at("choices").empty()) continue;
            const Json& c0 = chunk.at("choices")[0];
            if (!c0.at("finish_reason").is_null()) finish = c0.at("finish_reason").get<std::string>();
            const Json& d = c0.at("delta");
            const bool has_r = d.contains("reasoning_content") && d["reasoning_content"].is_string() &&
                               !d["reasoning_content"].get_ref<const std::string&>().empty();
            const bool has_c = d.contains("content") && d["content"].is_string() &&
                               !d["content"].get_ref<const std::string&>().empty();
            if (has_r) reasoning += d["reasoning_content"].get<std::string>();
            if (has_c) content += d["content"].get<std::string>();
            if (has_r || has_c) {
                SEPPIA_TEST_CHECK(chunk.contains("usage") && chunk["usage"].is_null());
                ++delta_chunks;
            }
        }
        SEPPIA_TEST_CHECK(saw_done && saw_usage && delta_chunks > 0 && usage_ct > 0);
        SEPPIA_TEST_EQ(reasoning, "step 1");
        SEPPIA_TEST_EQ(content, "Hello from seppia!");
        SEPPIA_TEST_EQ(finish, "stop");
    }
    {
        const Json j = Json::parse(post_raw(ts.cli, "/v1/chat/completions", "{bad json", 400).body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(), "invalid_request_error");
    }
}

void test_queue_full_503() {
    const text::ChatFormat fmt = make_inkling2_test_format();
    std::mutex mu;
    std::condition_variable cv;
    bool started = false;
    bool release = false;

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-busy";
    cfg.responder = [&](const Prompt&) {
        {
            std::unique_lock lk(mu);
            started = true;
            cv.notify_all();
            cv.wait(lk, [&] { return release; });
        }
        return fmt.tokenizer().encode(inkling_reply("", "ok"), true);
    };
    serve::ServerOptions opts;
    opts.max_queue = 0;
    TestServer ts(std::move(cfg), fmt, opts);
    const std::string payload = chat_req("inkling-2-mini-busy", "hold", {{"stream", false}}).dump();

    std::exception_ptr first_err;
    std::thread first([&] {
        try {
            httplib::Client c1("127.0.0.1", ts.server.port());
            c1.set_read_timeout(5, 0);
            (void)post_raw(c1, "/v1/chat/completions", payload, 200);
        } catch (...) {
            {
                std::lock_guard lk(mu);
                first_err = std::current_exception();
                started = true;
            }
            cv.notify_all();
        }
    });
    std::exception_ptr early_err;
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return started; });
        early_err = first_err;
    }
    if (early_err) {
        first.join();
        std::rethrow_exception(early_err);
    }
    const auto r2 = post_raw(ts.cli, "/v1/chat/completions", payload, 503);
    SEPPIA_TEST_EQ(r2.get_header_value("Retry-After"), std::string("1"));
    {
        std::lock_guard lk(mu);
        release = true;
    }
    cv.notify_all();
    first.join();
    if (first_err) std::rethrow_exception(first_err);
}

void test_lazy_start_is_ready() {
    for (const bool lazy : {false, true}) {
        serve::ModelSpec spec;
        spec.id = "unloaded-model";
        serve::ModelRouter router(std::vector<serve::ModelSpec>{spec}, serve::RouterOptions{});
        serve::ServerOptions opts;
        opts.lazy_models = lazy;
        serve::Server server(router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);
        const Json ready = get_json(cli, "/ready", lazy ? 200 : 503);
        SEPPIA_TEST_EQ(ready.at("ready").get<bool>(), lazy);
        SEPPIA_TEST_EQ(ready.at("models_ready").get<int>(), 0);
        const Json health = get_json(cli, "/health");
        SEPPIA_TEST_EQ(health.at("status").get<std::string>(), lazy ? "ok" : "loading");
        server.stop();
    }
}

void test_per_model_sampling_defaults() {
    const text::ChatFormat fmt = make_inkling2_test_format();
    FakeEngine cold(make_reply_cfg("cold", fmt, inkling_reply("", "a")));
    FakeEngine hot(make_reply_cfg("hot", fmt, inkling_reply("", "b")));
    serve::ModelSpec cold_spec;
    cold_spec.id = "cold";
    cold_spec.sampling_defaults.temperature = 0.2f;
    cold_spec.sampling_defaults.top_p = 0.5f;
    serve::ModelSpec hot_spec;
    hot_spec.id = "hot";
    hot_spec.sampling_defaults.temperature = 1.1f;
    hot_spec.sampling_defaults.top_k = 40;
    serve::RouterOptions ropts;
    ropts.max_loaded_models = 2;
    serve::ModelRouter router(std::vector<serve::ModelSpec>{cold_spec, hot_spec}, ropts);
    router.adopt_loaded("cold", std::make_unique<BorrowedEngine>(cold), fmt);
    router.adopt_loaded("hot", std::make_unique<BorrowedEngine>(hot), fmt);
    serve::ServerOptions opts;
    opts.sampling.temperature = 0.7f;
    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json cold_card = get_json(cli, "/v1/models/cold").at("sampling_defaults");
    SEPPIA_TEST_CHECK(std::abs(cold_card.at("temperature").get<float>() - 0.2f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::abs(cold_card.at("top_p").get<float>() - 0.5f) < 1e-6f);
    const Json hot_card = get_json(cli, "/v1/models/hot").at("sampling_defaults");
    SEPPIA_TEST_CHECK(std::abs(hot_card.at("temperature").get<float>() - 1.1f) < 1e-6f);
    SEPPIA_TEST_EQ(hot_card.at("top_k").get<int>(), 40);

    (void)post_json(cli, "/v1/chat/completions", chat_req("cold", "hi", {{"stream", false}}));
    (void)post_json(cli, "/v1/chat/completions", chat_req("hot", "hi", {{"stream", false}}));
    const Sampling cold_used = cold.calls().back().sampling;
    const Sampling hot_used = hot.calls().back().sampling;
    SEPPIA_TEST_CHECK(std::abs(cold_used.temperature - 0.2f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::abs(cold_used.top_p - 0.5f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::abs(hot_used.temperature - 1.1f) < 1e-6f);
    SEPPIA_TEST_EQ(hot_used.top_k.value_or(0), 40);

    (void)post_json(cli, "/v1/chat/completions",
                    chat_req("cold", "hi", {{"stream", false}, {"temperature", 0.9}}));
    SEPPIA_TEST_CHECK(std::abs(cold.calls().back().sampling.temperature - 0.9f) < 1e-6f);
    server.stop();
}

void test_max_images_truncation() {
    const text::ChatFormat fmt = make_inkling2_test_format();
    constexpr const char* k_png_1x1 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    const Json img_part = {{"type", "image_url"}, {"image_url", {{"url", k_png_1x1}}}};
    const Json body = {
        {"model", "test"},
        {"messages", Json::array({{{"role", "user"},
            {"content", Json::array({{{"type", "text"}, {"text", "describe"}}, img_part, img_part, img_part})}}})},
    };
    serve::ImageOptions img_opts;
    img_opts.enabled = true;
    img_opts.max_images = 2;
    const serve::ChatRequest req = serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    SEPPIA_TEST_EQ(req.images.size(), std::size_t{2});
    const std::string decoded = fmt.tokenizer().decode(req.prompt_ids);
    SEPPIA_TEST_CHECK(decoded.find("[Note: the user attached 3 images, but only up to 2 are supported; "
                                   "the first 2 images were provided and 1 extra were omitted.]") != std::string::npos);
    SEPPIA_TEST_CHECK(decoded.find(models::inkling2::k_image_placeholder) == std::string::npos);

    img_opts.max_images = 0;
    SEPPIA_TEST_THROWS((void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts), serve::BadRequest);
    img_opts.enabled = false;
    img_opts.max_images = 2;
    SEPPIA_TEST_THROWS((void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts), serve::BadRequest);
}

void test_adversarial_http_and_sse_boundaries() {
    const text::ChatFormat fmt = make_inkling2_test_format();
    bool throw_on_generate = false;
    bool emit_deep_tool = false;
    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-adv";
    cfg.max_ctx_tokens = 64;
    cfg.responder = [&](const Prompt&) -> std::vector<int32_t> {
        if (throw_on_generate) throw std::runtime_error("synthetic engine failure");
        if (emit_deep_tool) {
            std::string r;
            r.append(models::inkling2::k_message_model).append("fn")
                .append(models::inkling2::k_content_invoke_tool_json)
                .append(std::string(905, '[') + std::string(905, ']'))
                .append(models::inkling2::k_end_message).append(models::inkling2::k_end_sampling);
            return fmt.tokenizer().encode(r, true);
        }
        return fmt.tokenizer().encode(inkling_reply("", "ok"), true);
    };
    serve::ServerOptions opts;
    opts.max_model_len = 4096;
    TestServer ts(std::move(cfg), fmt, opts);
    SEPPIA_TEST_EQ(ts.server.max_model_len(), 64);

    {
        const Json j = post_json(ts.cli, "/v1/chat/completions",
                                 chat_req("inkling-2-mini-adv", "hi",
                                          {{"stream", nullptr}, {"enable_thinking", nullptr},
                                           {"chat_template_kwargs", {{"enable_thinking", nullptr}}}}));
        SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(), "ok");
    }
    const std::string deep = std::string(905, '[') + std::string(905, ']');
    {
        const Json deep_history = {
            {"model", "inkling-2-mini-adv"},
            {"messages", Json::array({
                {{"role", "assistant"}, {"content", ""},
                 {"tool_calls", Json::array({{{"id", "c1"}, {"type", "function"},
                                               {"function", {{"name", "fn"}, {"arguments", deep}}}}})}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        };
        const Json ok = post_json(ts.cli, "/v1/chat/completions", deep_history, 200);
        SEPPIA_TEST_EQ(ok.at("choices")[0].at("message").at("content").get<std::string>(), "ok");
    }
    for (const Json& bad : {
             Json{{"model", "inkling-2-mini-adv"},
                  {"messages", Json::array({
                      {{"role", "assistant"}, {"content", ""},
                       {"tool_calls", Json::array({{{"id", "c1"}, {"type", "function"}}})}},
                      {{"role", "user"}, {"content", "hi"}},
                  })}},
             Json{{"model", "inkling-2-mini-adv"},
                  {"messages", Json::array({
                      {{"role", "assistant"}, {"content", ""},
                       {"tool_calls", Json::array({{{"id", "c1"}, {"type", "function"},
                                                     {"function", {{"name", 42}, {"arguments", "{}"}}}}})}},
                      {{"role", "user"}, {"content", "hi"}},
                  })}},
             chat_req("inkling-2-mini-adv", std::string(200, 'a')),
         }) {
        SEPPIA_TEST_EQ(post_json(ts.cli, "/v1/chat/completions", bad, 400).at("error").at("type").get<std::string>(),
                       "invalid_request_error");
    }

    throw_on_generate = true;
    const auto err_sse = post_raw(ts.cli, "/v1/chat/completions",
                                  chat_req("inkling-2-mini-adv", "hi", {{"stream", true}}).dump(), 200);
    SEPPIA_TEST_CHECK(err_sse.body.find("synthetic engine failure") != std::string::npos &&
                      err_sse.body.find("data: [DONE]") != std::string::npos);
    throw_on_generate = false;

    emit_deep_tool = true;
    const Json deep_tools = Json::array({{{"type", "function"}, {"function", {{"name", "fn"}}}}});
    const auto deep_sse = post_raw(
        ts.cli, "/v1/chat/completions",
        chat_req("inkling-2-mini-adv", "hi", {{"stream", true}, {"tools", deep_tools}}).dump(),
        200);
    const SseResult deep_res = collect_sse(deep_sse.body);
    SEPPIA_TEST_CHECK(deep_res.done && deep_sse.body.find("x_completion_tokens") == std::string::npos);
    SEPPIA_TEST_EQ(deep_res.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(deep_res.tool_calls[0].at("name").get<std::string>(), "fn");
    SEPPIA_TEST_CHECK(!deep_res.tool_calls[0].at("arguments").get<std::string>().empty() &&
                      deep_res.tool_calls[0].at("arguments").get<std::string>().front() == '[');
    SEPPIA_TEST_EQ(deep_res.finish, "length");
    emit_deep_tool = false;

    (void)get_raw(ts.cli, "/health");

    log::clear_recent();
    log::info("serve_logs_probe_info");
    log::warn("serve_logs_probe_warn");
    const Json logs = get_json(ts.cli, "/v1/logs");
    SEPPIA_TEST_CHECK(logs.contains("logs") && logs["logs"].is_array());
    bool saw_info = false;
    bool saw_warn = false;
    for (const auto& entry : logs["logs"]) {
        if (entry["msg"] == "serve_logs_probe_info" && entry["level"] == "info") saw_info = true;
        if (entry["msg"] == "serve_logs_probe_warn" && entry["level"] == "warn") saw_warn = true;
    }
    SEPPIA_TEST_CHECK(saw_info && saw_warn);
}

void check_tool_reply(httplib::Client& cli, const Json& request, const std::string& reasoning,
                      const std::string& content, const std::vector<std::pair<std::string, Json>>& calls) {
    Json body = request;
    body["stream"] = false;
    const Json j = post_json(cli, "/v1/chat/completions", body);
    const Json& choice = j.at("choices")[0];
    const Json& msg = choice.at("message");
    SEPPIA_TEST_EQ(choice.at("finish_reason").get<std::string>(), "tool_calls");
    if (content.empty()) SEPPIA_TEST_CHECK(msg.at("content").is_null());
    else SEPPIA_TEST_EQ(msg.at("content").get<std::string>(), content);
    if (!reasoning.empty()) SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), reasoning);
    const Json& tcs = msg.at("tool_calls");
    SEPPIA_TEST_EQ(tcs.size(), calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        SEPPIA_TEST_EQ(tcs[i].at("type").get<std::string>(), "function");
        SEPPIA_TEST_CHECK(tcs[i].at("id").get<std::string>().starts_with("call_"));
        SEPPIA_TEST_EQ(tcs[i].at("function").at("name").get<std::string>(), calls[i].first);
        SEPPIA_TEST_EQ(Json::parse(tcs[i].at("function").at("arguments").get<std::string>()), calls[i].second);
    }

    body["stream"] = true;
    const SseResult sse = collect_sse(post_raw(cli, "/v1/chat/completions", body.dump(), 200).body);
    SEPPIA_TEST_CHECK(sse.done);
    SEPPIA_TEST_EQ(sse.finish, "tool_calls");
    SEPPIA_TEST_EQ(sse.content, content);
    if (!reasoning.empty()) SEPPIA_TEST_EQ(sse.reasoning, reasoning);
    SEPPIA_TEST_EQ(sse.tool_calls.size(), calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        SEPPIA_TEST_CHECK(sse.tool_calls[i].at("id").get<std::string>().starts_with("call_"));
        SEPPIA_TEST_EQ(sse.tool_calls[i].at("name").get<std::string>(), calls[i].first);
        SEPPIA_TEST_EQ(Json::parse(sse.tool_calls[i].at("arguments").get<std::string>()), calls[i].second);
    }
}

void test_qwen_tool_calls_http() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    std::string rendered;
    FakeConfig cfg;
    cfg.model_id = "qwen4-tools";
    cfg.max_ctx_tokens = 65536;
    cfg.responder = [&](const Prompt& prompt) {
        rendered = fmt.tokenizer().decode(prompt.ids);
        return fmt.tokenizer().encode(
            "\nI will read and list.\n</think>\n\n<tool_call>\n<function=read>\n<parameter=filePath>\n007\n"
            "</parameter>\n<parameter=offset>\n2\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n"
            "<function=bash>\n<parameter=command>\nprintf 'a\\n\\n'\n</parameter>\n</function>\n</tool_call><|im_end|>",
            true);
    };
    TestServer ts(std::move(cfg), fmt);
    const Json tools = Json::parse(R"([
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
          "filePath": {"type": "string"}, "offset": {"type": "integer"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
          "command": {"type": "string"}}}}}])");
    const Json request = {
        {"model", "qwen4-tools"}, {"tools", tools}, {"tool_choice", "auto"}, {"parallel_tool_calls", true},
        {"messages", Json::array({
            {{"role", "user"}, {"content", "inspect"}},
            {{"role", "assistant"}, {"content", nullptr},
             {"tool_calls", Json::array({{{"id", "call_x"}, {"type", "function"},
                                           {"function", {{"name", "bash"}, {"arguments", R"({"command":"pwd"})"}}}}})}},
            {{"role", "tool"}, {"tool_call_id", "call_x"}, {"content", "/home"}},
        })},
    };
    check_tool_reply(ts.cli, request, "I will read and list.", "",
                     {{"read", Json{{"filePath", "007"}, {"offset", 2}}}, {"bash", Json{{"command", "printf 'a\\n\\n'"}}}});
    SEPPIA_TEST_CHECK(rendered.find("<tools>\n{\"function\": {\"name\": \"read\", \"parameters\":") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.find("<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n"
                                    "</tool_call><|im_end|>\n<|im_start|>tool\n/home\n<|im_end|>\n") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.ends_with("<|im_start|>assistant\n<think>"));
    Json no_tools = request;
    no_tools["tool_choice"] = "none";
    no_tools["stream"] = false;
    const Json no_tools_resp = post_json(ts.cli, "/v1/chat/completions", no_tools);
    SEPPIA_TEST_CHECK(rendered.find("<tools>") != std::string::npos);
    SEPPIA_TEST_CHECK(!no_tools_resp.at("choices")[0].at("message").contains("tool_calls"));
}

void test_inkling_tool_calls_http() {
    const text::ChatFormat fmt = make_inkling2_test_format();
    std::string reply;
    reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_text)
        .append("Checking.").append(models::inkling2::k_end_message)
        .append(models::inkling2::k_message_model).append("get_weather")
        .append(models::inkling2::k_content_invoke_tool_json)
        .append(R"({"name":"get_weather","args":{"city":"Paris","days":3}})").append(models::inkling2::k_end_message)
        .append(models::inkling2::k_message_model).append("get_time")
        .append(models::inkling2::k_content_invoke_tool_json)
        .append(R"({"name":"get_time","args":{}})").append(models::inkling2::k_end_message)
        .append(models::inkling2::k_end_sampling);
    TestServer ts(make_reply_cfg("inkling-tools", fmt, reply), fmt);
    const Json request = chat_req(
        "inkling-tools", "weather?",
        {{"tools", Json::parse(R"([{"type": "function", "function": {"name": "get_weather", "parameters": {}}}])")}});
    check_tool_reply(ts.cli, request, "", "Checking.",
                     {{"get_weather", Json{{"city", "Paris"}, {"days", 3}}}, {"get_time", Json::object()}});
}

void test_response_format_parsing_and_toggle() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    const Json base = chat_req("qwen4", "hi");
    SEPPIA_TEST_CHECK(!serve::parse_request(base, fmt, 4096).response_format.is_constrained());
    SEPPIA_TEST_CHECK(!serve::parse_request(chat_req("qwen4", "hi", {{"response_format", nullptr}}), fmt, 4096)
                           .response_format.is_constrained());
    SEPPIA_TEST_CHECK(!serve::parse_request(chat_req("qwen4", "hi", {{"response_format", {{"type", "text"}}}}), fmt,
                                            4096, {}, {}, serve::ParseOptions{.structured_outputs = false})
                           .response_format.is_constrained());
    SEPPIA_TEST_CHECK(serve::parse_request(chat_req("qwen4", "hi", {{"response_format", {{"type", "json_object"}}}}),
                                           fmt, 4096)
                          .response_format.kind == text::ResponseFormatKind::json_object);
    {
        const auto r = serve::parse_request(
            chat_req("qwen4", "hi", {{"response_format", {{"type", "json_schema"},
                {"json_schema", {{"name", "occ"}, {"schema", {{"type", "object"}, {"properties", {{"k", {{"type", "string"}}}}}}},
                                 {"strict", true}}}}}}),
            fmt, 4096);
        SEPPIA_TEST_CHECK(r.response_format.kind == text::ResponseFormatKind::json_schema &&
                          r.response_format.is_strict && !r.response_format.schema_json.empty());
    }
    SEPPIA_TEST_CHECK(!serve::parse_request(
                          chat_req("qwen4", "hi", {{"response_format", {{"type", "json_schema"},
                              {"json_schema", {{"name", "occ"}, {"schema", {{"type", "object"}}}}}}}}),
                          fmt, 4096)
                           .response_format.is_strict);

    struct BadRf { Json val; bool enabled; const char* substr; };
    for (const BadRf& tc : {
             BadRf{"json_object", true, ""},
             {Json{{"type", "xml"}}, true, "xml"},
             {Json{{"type", "json_schema"}}, true, ""},
             {Json{{"type", "json_schema"}, {"json_schema", {{"name", ""}, {"schema", Json::object()}}}}, true, ""},
             {Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", "not_obj"}}}}, true, ""},
             {Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", Json::object()}, {"strict", "yes"}}}}, true, ""},
             {Json{{"type", "json_object"}}, false, ""},
             {Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", Json::object()}}}}, false, ""},
         }) {
        bool threw = false;
        try {
            (void)serve::parse_request(chat_req("qwen4", "hi", {{"response_format", tc.val}}), fmt, 4096, {}, {},
                                       serve::ParseOptions{.structured_outputs = tc.enabled});
        } catch (const serve::BadRequest& e) {
            const bool msg_ok = tc.substr[0] == '\0' || std::string_view(e.what()).find(tc.substr) != std::string_view::npos;
            threw = (e.status == 400 && e.param == "response_format" && msg_ok);
        }
        SEPPIA_TEST_CHECK(threw);
    }

    serve::ServerOptions off_opts;
    off_opts.structured_outputs = false;
    TestServer ts(make_reply_cfg("so-off", fmt, "ok<|im_end|>"), fmt, off_opts);
    const Json err = post_json(ts.cli, "/v1/chat/completions",
                               chat_req("qwen4", "hi", {{"response_format", {{"type", "json_object"}}}}), 400);
    SEPPIA_TEST_EQ(err["error"]["param"].get<std::string>(), "response_format");
}

void test_anthropic_messages_and_openai_responses() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-test";
    cfg.max_ctx_tokens = 65536;
    cfg.responder = [&](const Prompt& p) {
        const std::string rendered = fmt.tokenizer().decode(p.ids);
        if (rendered.find("show thinking") != std::string::npos) {
            return fmt.tokenizer().encode("step one</think>\n\nfinal answer<|im_end|>", true);
        }
        if (rendered.find("get_weather") != std::string::npos) {
            return fmt.tokenizer().encode(
                "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nHangzhou\n</parameter>\n</function>\n</tool_call><|im_end|>",
                true);
        }
        return fmt.tokenizer().encode("</think>\n\nhello from seppia<|im_end|>", true);
    };
    TestServer ts(std::move(cfg), fmt);

    SEPPIA_TEST_CHECK(post_json(ts.cli, "/v1/messages/count_tokens",
                                chat_req("qwen4-test", "hi", {{"system", "You are helpful."}}))
                          .at("input_tokens").get<int>() > 0);

    const Json anth_req = chat_req("qwen4-test", "hi", {{"max_tokens", 128}});
    const Json m_body = post_json(ts.cli, "/v1/messages", anth_req);
    SEPPIA_TEST_EQ(m_body.at("type").get<std::string>(), "message");
    SEPPIA_TEST_EQ(m_body.at("stop_reason").get<std::string>(), "end_turn");
    SEPPIA_TEST_EQ(m_body.at("content").at(0).at("text").get<std::string>(), "hello from seppia");

    {
        const Json req = chat_req("qwen4-test", "Check weather in Hangzhou please", {
            {"max_tokens", 128}, {"stream", true},
            {"system", Json::array({{{"type", "text"}, {"text", "Use tools when asked. "}}})},
            {"tools", Json::array({{{"name", "get_weather"}, {"description", "Get weather"},
                {"input_schema", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}}}})},
        });
        const auto evs = parse_named_sse(post_raw(ts.cli, "/v1/messages", req.dump(), 200).body);
        SEPPIA_TEST_CHECK(!evs.empty() && evs.front().event == "message_start" && evs.back().event == "message_stop");
        SEPPIA_TEST_CHECK(std::any_of(evs.begin(), evs.end(), [](const NamedSseEvent& ev) {
            return ev.event == "content_block_start" && ev.data.at("content_block").at("type") == "tool_use";
        }));
    }

    const Json resp_req = {{"model", "qwen4-test"}, {"instructions", "Be concise."}, {"input", "hi"}, {"max_output_tokens", 128}};
    const Json r_body = post_json(ts.cli, "/v1/responses", resp_req);
    SEPPIA_TEST_EQ(r_body.at("object").get<std::string>(), "response");
    SEPPIA_TEST_EQ(r_body.at("status").get<std::string>(), "completed");
    SEPPIA_TEST_EQ(r_body.at("output").at(0).at("content").at(0).at("text").get<std::string>(), "hello from seppia");

    Json resp_sreq = resp_req;
    resp_sreq["stream"] = true;
    const auto rs = post_raw(ts.cli, "/v1/responses", resp_sreq.dump(), 200);
    for (const char* ev : {"event: response.created", "event: response.output_text.delta", "event: response.completed"}) {
        SEPPIA_TEST_CHECK(rs.body.find(ev) != std::string::npos);
    }

    const Json resp_tool_req = {
        {"model", "qwen4-test"}, {"instructions", "Use tools."}, {"stream", true}, {"max_output_tokens", 128},
        {"tools", Json::array({{{"type", "function"}, {"name", "get_weather"}, {"description", "Get weather"},
            {"parameters", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}}}})},
        {"input", Json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "Weather?"}},
            {{"type", "message"}, {"role", "assistant"}, {"content", "Checking."}},
            {{"type", "function_call"}, {"call_id", "call_0"}, {"name", "get_weather"}, {"arguments", "{\"city\":\"Beijing\"}"}},
            {{"type", "function_call_output"}, {"call_id", "call_0"}, {"output", "20C"}},
            {{"type", "message"}, {"role", "user"}, {"content", "And Hangzhou?"}},
        })},
    };
    const auto rts = post_raw(ts.cli, "/v1/responses", resp_tool_req.dump(), 200);
    for (const char* needle : {"event: response.function_call_arguments.delta", "\"sequence_number\":0",
                               "event: response.completed"}) {
        SEPPIA_TEST_CHECK(rts.body.find(needle) != std::string::npos);
    }

    const Json anth_multi = serve::anthropic_to_chat_body(Json{
        {"max_tokens", 64},
        {"messages", Json::array({
            {{"role", "user"}, {"content", "run ls"}},
            {{"role", "assistant"}, {"content", Json::array({
                {{"type", "thinking"}, {"thinking", "check dir"}},
                {{"type", "tool_use"}, {"id", "tu_1"}, {"name", "bash"}, {"input", {{"command", "ls"}}}},
            })}},
            {{"role", "user"}, {"content", Json::array({{{"type", "tool_result"}, {"tool_use_id", "tu_1"},
                                                         {"is_error", true}, {"content", "permission denied"}}})}},
        })},
    });
    SEPPIA_TEST_EQ(anth_multi.at("messages").at(1).at("reasoning_content").get<std::string>(), "check dir");
    SEPPIA_TEST_EQ(anth_multi.at("messages").at(2).at("role").get<std::string>(), "tool");
    SEPPIA_TEST_CHECK(anth_multi.at("messages").at(2).at("content").get<std::string>().find("[Tool Error]") != std::string::npos);

    const Json resp_merged = serve::responses_to_chat_body(resp_tool_req);
    SEPPIA_TEST_EQ(resp_merged.at("messages").at(2).at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(resp_merged.at("messages").at(2).at("content").get<std::string>(), "Checking.");
    SEPPIA_TEST_EQ(resp_merged.at("messages").at(2).at("tool_calls").size(), std::size_t{1});

    const Json codex_tools_ok = serve::responses_to_chat_body(Json{
        {"input", "hi"},
        {"tools", Json::array({
            {{"type", "function"}, {"name", "exec_command"}, {"parameters", {{"type", "object"}}}},
            {{"type", "namespace"}, {"name", "multi_agent_v1"}, {"tools", Json::array()}},
            {{"type", "web_search"}, {"external_web_access", true}},
        })},
    });
    SEPPIA_TEST_EQ(codex_tools_ok.at("tools").size(), std::size_t{1});
    SEPPIA_TEST_EQ(codex_tools_ok.at("tools").at(0).at("function").at("name").get<std::string>(), "exec_command");

    const Json codex_goal_req = {
        {"model", "qwen4-test"}, {"max_output_tokens", 128},
        {"input", Json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "Earlier conversation"}},
            {{"type", "function_call_output"}, {"name", "goal_objective"},
             {"namespace", "agent"}, {"output", "Finish the report"}},
            {{"type", "message"}, {"role", "user"}, {"content", "Continue the current goal."}},
        })},
    };
    const Json codex_goal_messages = serve::responses_to_chat_body(codex_goal_req).at("messages");
    SEPPIA_TEST_EQ(codex_goal_messages.size(), std::size_t{3});
    const Json goal_context = {{"role", "tool"}, {"name", "goal_objective"},
                               {"content", "goal_objective:\nFinish the report"}};
    SEPPIA_TEST_CHECK(codex_goal_messages.at(1) == goal_context);
    SEPPIA_TEST_EQ(codex_goal_messages.at(2).at("content").get<std::string>(), "Continue the current goal.");
    const Json goal_response = post_json(ts.cli, "/v1/responses", codex_goal_req);
    SEPPIA_TEST_EQ(goal_response.at("status").get<std::string>(), "completed");
    const std::string goal_prompt = fmt.tokenizer().decode(ts.engine.calls().back().prompt_ids);
    SEPPIA_TEST_CHECK(goal_prompt.find("<|im_start|>tool\ngoal_objective:\nFinish the report") !=
                      std::string::npos);

    const Json resp_img_tool = serve::responses_to_chat_body(Json{
        {"input", Json::array({
            {{"type", "function_call"}, {"call_id", "c1"}, {"name", "snap"}, {"arguments", "{}"}},
            {{"type", "function_call_output"}, {"call_id", "c1"},
             {"output", Json::array({{{"type", "input_image"}, {"image_url", "https://example.com/a.png"}}})}},
        })},
    });
    SEPPIA_TEST_EQ(resp_img_tool.at("messages").size(), std::size_t{2});
    SEPPIA_TEST_EQ(resp_img_tool.at("messages").at(1).at("role").get<std::string>(), "tool");
    SEPPIA_TEST_EQ(resp_img_tool.at("messages").at(1).at("tool_call_id").get<std::string>(), "c1");
    SEPPIA_TEST_EQ(resp_img_tool.at("messages").at(1).at("content").at(0).at("type").get<std::string>(), "image");

    const Json anth_ordered = serve::anthropic_to_chat_body(Json{
        {"max_tokens", 32},
        {"messages", Json::array({{{"role", "user"}, {"content", Json::array({
            {{"type", "text"}, {"text", "before"}},
            {{"type", "tool_result"}, {"tool_use_id", "tu_1"}, {"content", Json::array({
                {{"type", "text"}, {"text", "ok"}}, {{"type", "image"}, {"source", {{"type", "base64"}}}},
            })}},
            {{"type", "text"}, {"text", "after"}},
        })}}})},
    });
    SEPPIA_TEST_EQ(anth_ordered.at("messages").size(), std::size_t{3});
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(0).at("role").get<std::string>(), "user");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(0).at("content").at(0).at("text").get<std::string>(), "before");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(1).at("role").get<std::string>(), "tool");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(1).at("tool_call_id").get<std::string>(), "tu_1");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(1).at("content").at(0).at("text").get<std::string>(), "ok");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(1).at("content").at(1).at("type").get<std::string>(), "image");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(2).at("role").get<std::string>(), "user");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(2).at("content").at(0).at("text").get<std::string>(), "after");

    const Json bad_m = Json::parse(post_raw(ts.cli, "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})", 400).body);
    SEPPIA_TEST_EQ(bad_m.at("type").get<std::string>(), "error");
    SEPPIA_TEST_EQ(bad_m.at("error").at("type").get<std::string>(), "invalid_request_error");
    SEPPIA_TEST_EQ(Json::parse(post_raw(ts.cli, "/v1/messages", "{not-json", 400).body).at("type").get<std::string>(), "error");
    for (const auto& bad : {
             std::pair{"/v1/responses", R"({"instructions":"hi"})"},
             {"/v1/responses", R"({"input":"hi","tools":[{"type":"unknown_tool"}]})"},
             {"/v1/responses", R"({"input":"hi","previous_response_id":"resp_1"})"},
             {"/v1/messages", R"({"model":"qwen4-test","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","source":{}}]}]})"},
             {"/v1/responses", R"({"model":"qwen4-test","input":[{"role":"user","content":[{"type":"input_file","file_id":"f1"}]}]})"},
             {"/v1/responses", R"({"model":"qwen4-test","input":"hi","text":{"format":{"type":"json_schema","name":"x"}}})"},
             {"/v1/responses", R"({"model":"qwen4-test","input":[{"type":"unknown_item","foo":"bar"}]})"},
             {"/v1/messages", R"({"model":"qwen4-test","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"unknown_block"}]}]})"},
             {"/v1/responses", R"({"model":"qwen4-test","input":[{"type":"function_call_output","call_id":"c1","output":123}]})"},
             {"/v1/responses", R"({"input":[{"type":"function_call_output","name":"other","namespace":"agent","output":"text"}]})"},
             {"/v1/responses", R"({"input":[{"type":"function_call_output","name":"goal_objective","output":"text"}]})"},
             {"/v1/responses", R"({"input":[{"type":"function_call_output","name":"goal_objective","namespace":"agent","call_id":null,"output":"text"}]})"},
             {"/v1/responses", R"({"input":[{"type":"function_call_output","name":"goal_objective","namespace":"agent","output":123}]})"},
         }) {
        (void)post_raw(ts.cli, bad.first, bad.second, 400);
    }

    Json trunc_req = resp_req;
    trunc_req["max_output_tokens"] = 1;
    const Json trunc_body = post_json(ts.cli, "/v1/responses", trunc_req);
    SEPPIA_TEST_EQ(trunc_body.at("status").get<std::string>(), "incomplete");
    SEPPIA_TEST_EQ(trunc_body.at("incomplete_details").at("reason").get<std::string>(), "max_output_tokens");
    trunc_req["stream"] = true;
    const auto trunc_evs = parse_named_sse(post_raw(ts.cli, "/v1/responses", trunc_req.dump(), 200).body);
    SEPPIA_TEST_CHECK(!trunc_evs.empty() && trunc_evs.back().event == "response.incomplete");
    SEPPIA_TEST_EQ(trunc_evs.back().data.at("response").at("status").get<std::string>(), "incomplete");
    SEPPIA_TEST_EQ(trunc_evs.back().data.at("response").at("incomplete_details").at("reason").get<std::string>(), "max_output_tokens");
    for (std::size_t i = 0; i < trunc_evs.size(); ++i) {
        SEPPIA_TEST_EQ(trunc_evs[i].data.at("sequence_number").get<std::size_t>(), i);
    }

    const Json anth_think = chat_req("qwen4-test", "show thinking", {{"max_tokens", 128}});
    const Json mt = post_json(ts.cli, "/v1/messages", anth_think);
    SEPPIA_TEST_EQ(mt.at("content").at(0).at("type").get<std::string>(), "thinking");
    SEPPIA_TEST_EQ(mt.at("content").at(0).at("thinking").get<std::string>(), "step one");
    SEPPIA_TEST_EQ(mt.at("content").at(0).at("signature").get<std::string>(), "");
    SEPPIA_TEST_EQ(mt.at("content").at(1).at("type").get<std::string>(), "text");
    SEPPIA_TEST_EQ(mt.at("content").at(1).at("text").get<std::string>(), "final answer");

    Json anth_think_s = anth_think;
    anth_think_s["stream"] = true;
    bool saw_td = false;
    bool saw_tx = false;
    for (const auto& ev : parse_named_sse(post_raw(ts.cli, "/v1/messages", anth_think_s.dump(), 200).body)) {
        if (ev.event == "content_block_delta") {
            const auto dt = ev.data.at("delta").at("type").get<std::string>();
            if (dt == "thinking_delta") saw_td = true;
            if (dt == "text_delta") saw_tx = true;
        }
    }
    SEPPIA_TEST_CHECK(saw_td && saw_tx);

    const Json rt = post_json(ts.cli, "/v1/responses",
                              {{"model", "qwen4-test"}, {"input", "show thinking"}, {"max_output_tokens", 128}});
    SEPPIA_TEST_EQ(rt.at("output").at(0).at("type").get<std::string>(), "reasoning");
    SEPPIA_TEST_CHECK(rt.at("output").at(0).at("id").get<std::string>().ends_with("_0"));
    SEPPIA_TEST_EQ(rt.at("output").at(1).at("type").get<std::string>(), "message");
    SEPPIA_TEST_CHECK(rt.at("output").at(1).at("id").get<std::string>().ends_with("_1"));

    Json anth_stop = anth_req;
    anth_stop["stop_sequences"] = Json::array({"from"});
    const Json ms = post_json(ts.cli, "/v1/messages", anth_stop);
    SEPPIA_TEST_EQ(ms.at("stop_reason").get<std::string>(), "stop_sequence");
    SEPPIA_TEST_EQ(ms.at("stop_sequence").get<std::string>(), "from");
    SEPPIA_TEST_EQ(ms.at("content").at(0).at("text").get<std::string>(), "hello");
    anth_stop["stream"] = true;
    bool saw_stop_delta = false;
    for (const auto& ev : parse_named_sse(post_raw(ts.cli, "/v1/messages", anth_stop.dump(), 200).body)) {
        if (ev.event == "message_delta") {
            SEPPIA_TEST_EQ(ev.data.at("delta").at("stop_reason").get<std::string>(), "stop_sequence");
            SEPPIA_TEST_EQ(ev.data.at("delta").at("stop_sequence").get<std::string>(), "from");
            saw_stop_delta = true;
        }
    }
    SEPPIA_TEST_CHECK(saw_stop_delta);

    struct BufferSink final : serve::SseSink {
        std::string buf;
        void write(std::string_view payload) override { buf.append(payload); }
    };
    {
        BufferSink sink;
        serve::make_anthropic_sse_writer(sink, "j1", "qwen4-test", 5)->finish("stop", std::nullopt, 0);
        const auto evs = parse_named_sse(sink.buf);
        SEPPIA_TEST_EQ(evs.size(), std::size_t{5});
        SEPPIA_TEST_EQ(evs.at(1).event, "content_block_start");
        SEPPIA_TEST_EQ(evs.at(1).data.at("content_block").at("type").get<std::string>(), "text");
        SEPPIA_TEST_EQ(evs.at(2).event, "content_block_stop");
    }
    {
        BufferSink sink;
        auto w = serve::make_anthropic_sse_writer(sink, "j2", "qwen4-test", 5);
        w->write_delta(text::Delta{.content = "partial"}, 1);
        w->fail("boom", 1);
        const auto evs = parse_named_sse(sink.buf);
        SEPPIA_TEST_CHECK(evs.size() >= std::size_t{4});
        SEPPIA_TEST_EQ(evs.at(evs.size() - 2).event, "content_block_stop");
        SEPPIA_TEST_EQ(evs.back().event, "error");
    }
    {
        BufferSink sink;
        auto w = serve::make_responses_sse_writer(sink, "j3", 1000, "qwen4-test", 7);
        w->write_delta(text::Delta{.content = "partial"}, 1);
        w->fail("boom", 3);
        const auto evs = parse_named_sse(sink.buf);
        SEPPIA_TEST_EQ(evs.back().event, "response.failed");
        SEPPIA_TEST_EQ(evs.back().data.at("response").at("usage").at("output_tokens").get<int>(), 3);
    }
}

void test_cached_tokens_usage() {
    text::Completion done{};
    done.content = "ok";
    done.finish_reason = "stop";
    const auto chk_pt = [](const Json& j, int exp_cached) {
        SEPPIA_TEST_EQ(j["usage"]["prompt_tokens"].get<int>(), 20);
        SEPPIA_TEST_EQ(j["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>(), exp_cached);
    };
    chk_pt(serve::completion_json("id-1", 1, "m", done, 20, 3, -5), 0);
    chk_pt(serve::completion_json("id-2", 1, "m", done, 20, 3, 12), 12);
    chk_pt(serve::usage_chunk_json("id-3", 1, "m", 20, 3, 999), 20);
    chk_pt(serve::protocol_completion_json(serve::ApiProtocol::chat_completions, "id-4", 1, "m", done, 20, 3, 12), 12);
    const Json resp = serve::responses_object_json("id-r", 1, "m", done, 20, 3, "completed", 12);
    SEPPIA_TEST_EQ(resp["usage"]["input_tokens"].get<int>(), 20);
    SEPPIA_TEST_EQ(resp["usage"]["input_tokens_details"]["cached_tokens"].get<int>(), 12);

    struct Sink final : serve::SseSink {
        std::string buf;
        void write(std::string_view s) override { buf.append(s); }
    } sink;
    serve::make_sse_writer(serve::ApiProtocol::chat_completions, sink, "id-5", 1, "m", 20, true)
        ->finish(std::string("stop"), std::nullopt, 3, 12);
    SEPPIA_TEST_CHECK(sink.buf.find("\"prompt_tokens\":20") != std::string::npos &&
                      sink.buf.find("\"cached_tokens\":12") != std::string::npos);

    const auto check_usage = [](const Json& u, int exp_in, int exp_rd, int exp_out = -1) {
        SEPPIA_TEST_EQ(u.at("input_tokens").get<int>(), exp_in);
        SEPPIA_TEST_EQ(u.at("cache_read_input_tokens").get<int>(), exp_rd);
        if (exp_out >= 0) SEPPIA_TEST_EQ(u.at("output_tokens").get<int>(), exp_out);
    };
    const auto find_event = [](const std::vector<NamedSseEvent>& evs, std::string_view name) {
        const auto it = std::find_if(evs.begin(), evs.end(), [name](const NamedSseEvent& ev) { return ev.event == name; });
        SEPPIA_TEST_CHECK(it != evs.end());
        return it;
    };

    struct AnthCase { int prompt, cached, exp_in, exp_rd; };
    for (const AnthCase& tc : {AnthCase{2440, 0, 2440, 0}, {2440, 1000, 1440, 1000}, {2440, 2440, 0, 2440},
                               {2440, -5, 2440, 0}, {2440, 9999, 0, 2440}}) {
        check_usage(serve::anthropic_message_json("a-ns", "m", done, tc.prompt, 7, tc.cached).at("usage"),
                    tc.exp_in, tc.exp_rd, 7);
        SEPPIA_TEST_EQ(tc.exp_in + tc.exp_rd, tc.prompt);
        check_usage(serve::protocol_completion_json(serve::ApiProtocol::anthropic_messages, "a-proto", 1, "m", done,
                                                    tc.prompt, 7, tc.cached)
                        .at("usage"),
                    tc.exp_in, tc.exp_rd, 7);
        for (bool with_delta : {true, false}) {
            Sink asink;
            auto aw = serve::make_anthropic_sse_writer(asink, "a-sse", "m", tc.prompt);
            aw->set_cached_tokens(tc.cached);
            if (with_delta) aw->write_delta(text::Delta{.content = "ok"}, 1);
            aw->finish(std::string("stop"), std::nullopt, 7, tc.cached);
            const auto evs = parse_named_sse(asink.buf);
            SEPPIA_TEST_CHECK(evs.size() >= std::size_t{4} && evs.front().event == "message_start");
            check_usage(evs.front().data.at("message").at("usage"), tc.exp_in, tc.exp_rd);
            check_usage(find_event(evs, "message_delta")->data.at("usage"), tc.exp_in, tc.exp_rd, 7);
        }
    }

    const text::ChatFormat fmt = make_inkling2_test_format();
    FakeConfig cfg;
    cfg.model_id = "inkling-cache";
    cfg.default_tokens = fmt.tokenizer().encode("ack<|end_message|>", true);
    serve::ServerOptions opts;
    opts.model_id = "inkling-cache";
    TestServer ts(std::move(cfg), fmt, std::move(opts));
    const auto post_msg = [&](const Json& msgs, bool stream) {
        Json req{{"model", "inkling-cache"}, {"max_tokens", 32}, {"thinking", {{"type", "disabled"}}}, {"messages", msgs}};
        if (stream) req["stream"] = true;
        return post_raw(ts.cli, "/v1/messages", req.dump(), 200).body;
    };
    Json convo = Json::array({{{"role", "user"}, {"content", "turn one"}}});
    const Json b1 = Json::parse(post_msg(convo, false));
    check_usage(b1.at("usage"), static_cast<int>(ts.engine.calls().back().prompt_ids.size()), 0);
    convo.push_back({{"role", "assistant"}, {"content", "ack"}});
    convo.push_back({{"role", "user"}, {"content", "turn two"}});
    const Json b2 = Json::parse(post_msg(convo, false));
    const int in2 = b2.at("usage").at("input_tokens").get<int>();
    const int rd2 = b2.at("usage").at("cache_read_input_tokens").get<int>();
    SEPPIA_TEST_CHECK(rd2 > 0 && in2 > 0);
    SEPPIA_TEST_EQ(in2 + rd2, static_cast<int>(ts.engine.calls().back().prompt_ids.size()));

    convo.push_back({{"role", "assistant"}, {"content", "ack"}});
    convo.push_back({{"role", "user"}, {"content", "turn three"}});
    const auto ev3 = parse_named_sse(post_msg(convo, true));
    SEPPIA_TEST_CHECK(!ev3.empty() && ev3.front().event == "message_start");
    const Json& s3u = ev3.front().data.at("message").at("usage");
    const int s3_in = s3u.at("input_tokens").get<int>();
    const int s3_rd = s3u.at("cache_read_input_tokens").get<int>();
    SEPPIA_TEST_CHECK(s3_rd > 0 && s3_in > 0);
    SEPPIA_TEST_EQ(s3_in + s3_rd, static_cast<int>(ts.engine.calls().back().prompt_ids.size()));
    check_usage(find_event(ev3, "message_delta")->data.at("usage"), s3_in, s3_rd);
}

void test_api_key_auth() {
    struct KeyMatch { const char* a; const char* b; bool eq; };
    for (const KeyMatch& tc : {
             KeyMatch{"s3cret", "s3cret", true}, {"s3cret", "s3creT", false}, {"s3cre", "s3cret", false},
             {"s3crett", "s3cret", false}, {"", "s3cret", false}, {"s3cret", "", false}, {"", "", true},
             {"aaaaaaab", "aaaaaaaa", false}, {"baaaaaaa", "aaaaaaaa", false},
         }) {
        SEPPIA_TEST_EQ(serve::keys_match(tc.a, tc.b), tc.eq);
    }
    struct Presented { const char* xk; const char* auth; const char* expect; };
    for (const Presented& tc : {
             Presented{"from-x", "Bearer from-auth", "from-x"}, {"", "Bearer tok", "tok"},
             {"", "bearer tok", "tok"}, {"", "BEARER tok", "tok"}, {"", "BeArEr tok", "tok"},
             {"  spaced  ", "", "spaced"}, {"", "Bearer   tok  ", "tok"}, {"", "", ""},
             {"   ", "", ""}, {"", "Bearer", ""}, {"", "Bearer ", ""},
             {"", "Basic dXNlcjpwYXNz", ""}, {"", "tok", ""}, {"", "Bearer a.b-c_d", "a.b-c_d"},
         }) {
        SEPPIA_TEST_EQ(serve::presented_key(tc.xk, tc.auth), std::string(tc.expect));
    }
    auto pub_needs_key = [](std::string_view p) {
        const serve::RouteMatch m = serve::match_route(p, false, false);
        return m.route != nullptr && serve::route_needs_key(*m.route);
    };
    for (const char* p : {"/v1/models", "/v1/chat/completions", "/v1/stats", "/v1/logs", "/v1/models/qwen4-35b-a3b"}) {
        SEPPIA_TEST_CHECK(pub_needs_key(p));
    }
    for (const char* p : {"/", "/index.html", "/hud", "/health", "/ready", "/v1", "/v10/models", "/api/v1/models", ""}) {
        SEPPIA_TEST_CHECK(!pub_needs_key(p));
    }
    for (const char* p : {"/admin", "/admin/events", "/admin/drain", "/admin/limits", "/metrics"}) {
        SEPPIA_TEST_CHECK(serve::match_route(p, true, true).route != nullptr);
    }
    for (const char* p : {"/v1/chat/completions", "/sleep", "/wake", "/admin/stats"}) {
        SEPPIA_TEST_CHECK(serve::match_route(p, true, true).route == nullptr);
    }

    const text::ChatFormat fmt = make_inkling2_test_format();
    const std::string key = "s3cret-key";
    {
        TestServer open_ts(make_reply_cfg("auth-test", fmt, "", 4096), fmt);
        (void)get_raw(open_ts.cli, "/v1/models");
    }
    serve::ServerOptions opts;
    opts.api_key = key;
    TestServer ts(make_reply_cfg("auth-test", fmt, "", 4096), fmt, std::move(opts));

    const auto u401 = get_raw(ts.cli, "/v1/models", 401);
    SEPPIA_TEST_EQ(u401.get_header_value("WWW-Authenticate"), std::string("Bearer"));
    check_openai_error(Json::parse(u401.body), "authentication_error", 401);

    for (const char* bad : {"wrong", "", "s3cret-ke", "s3cret-keyy"}) {
        (void)get_raw(ts.cli, "/v1/models", 401, {{"x-api-key", bad}});
    }
    for (const std::string scheme : {"Bearer ", "bearer ", "BEARER ", "BeArEr "}) {
        (void)get_raw(ts.cli, "/v1/models", 200, {{"Authorization", scheme + key}});
    }
    (void)get_raw(ts.cli, "/v1/models", 200, {{"x-api-key", key}});
    (void)get_raw(ts.cli, "/v1/stats", 200, {{"Authorization", "Bearer " + key}});
    for (const char* path : {"/", "/health"}) (void)get_raw(ts.cli, path);

    for (const char* path : {"/v1/messages", "/v1/messages/count_tokens"}) {
        const Json j = Json::parse(post_raw(ts.cli, path, "{}", 401).body);
        SEPPIA_TEST_EQ(j.at("type").get<std::string>(), "error");
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(), "authentication_error");
        const auto allowed = ts.cli.Post(path, httplib::Headers{{"x-api-key", key}}, "{}", "application/json");
        SEPPIA_TEST_CHECK(allowed != nullptr && allowed->status != 401);
    }
    check_openai_error(Json::parse(post_raw(ts.cli, "/v1/chat/completions", "{}", 401).body),
                       "authentication_error", 401);
}

void test_admin_sse_sample_and_ui_copy() {
    const text::ChatFormat fmt = make_inkling2_test_format();
    FakeConfig cfg = make_reply_cfg("sse-test-model", fmt, inkling_reply("", "ok"), 8192);
    cfg.initial_stats.perf_gates.decode_graph = "ON(replays=16)";
    cfg.initial_stats.perf_gates.l2_hints = "ON";
    cfg.initial_stats.perf_gates.moe_mma = "OFF(bf16 dequant MMA)";

    serve::ServerOptions opts;
    opts.model_id = "sse-test-model";
    opts.stats_history_capacity = 16;
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;
    TestServer ts(std::move(cfg), fmt, std::move(opts));

    httplib::Client adm("127.0.0.1", ts.server.admin_port());
    adm.set_read_timeout(5, 0);

    const auto ev = get_raw(adm, "/admin/events?n=1", 200);
    const auto parsed = parse_named_sse(ev.body);
    SEPPIA_TEST_CHECK(!parsed.empty());
    SEPPIA_TEST_EQ(parsed[0].event, std::string("sample"));
    SEPPIA_TEST_CHECK(parsed[0].data.contains("decode_tok_s") &&
                      parsed[0].data.contains("kv_used_tokens") &&
                      parsed[0].data.contains("running") &&
                      parsed[0].data.contains("waiting") &&
                      !parsed[0].data.contains("model"));

    const auto admin_page = get_raw(adm, "/admin", 200);
    SEPPIA_TEST_CHECK(admin_page.body.find("function applySample(") != std::string::npos &&
                      admin_page.body.find("ev === 'sample'") != std::string::npos);

    const auto index_page = get_raw(ts.cli, "/", 200);
    SEPPIA_TEST_CHECK(index_page.body.find("Native Anthropic /v1/messages") != std::string::npos &&
                      index_page.body.find("Native OpenAI /v1/responses") != std::string::npos &&
                      index_page.body.find("use a /v1/messages proxy") == std::string::npos &&
                      index_page.body.find("Responses-to-Chat proxy") == std::string::npos);

    const auto prom = get_raw(adm, "/metrics", 200);
    SEPPIA_TEST_CHECK(
        prom.body.find("seppia_perf_gate_active{model=\"sse-test-model\",gate=\"decode_graph\"} 1") !=
            std::string::npos &&
        prom.body.find("seppia_perf_gate_active{model=\"sse-test-model\",gate=\"moe_mma\"} 0") !=
            std::string::npos);
}

void test_responses_reasoning_round_trip_and_prompt_render() {
    const Json raw_over_summary = serve::responses_to_chat_body(Json{
        {"input", Json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "check files"}},
            {{"type", "reasoning"},
             {"content", Json::array({
                 {{"type", "reasoning_text"}, {"text", "  step 1\n\t"}},
                 {{"type", "text"}, {"text", "step 2  "}},
             })},
             {"summary", Json::array({
                 {{"type", "summary_text"}, {"text", "summarized"}}
             })}},
            {{"type", "function_call"}, {"call_id", "c1"}, {"name", "ls"}, {"arguments", "{}"}},
            {{"type", "function_call"}, {"call_id", "c2"}, {"name", "pwd"}, {"arguments", "{}"}},
            {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "a.txt"}},
            {{"type", "function_call_output"}, {"call_id", "c2"}, {"output", "/work"}},
        })},
    });
    SEPPIA_TEST_EQ(raw_over_summary.at("messages").size(), std::size_t{4});
    const Json& asst0 = raw_over_summary.at("messages").at(1);
    SEPPIA_TEST_EQ(asst0.at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(asst0.at("content").get<std::string>(), "");
    SEPPIA_TEST_EQ(asst0.at("reasoning_content").get<std::string>(), "  step 1\n\tstep 2  ");
    SEPPIA_TEST_EQ(asst0.at("tool_calls").size(), std::size_t{2});
    SEPPIA_TEST_EQ(raw_over_summary.at("messages").at(2).at("role").get<std::string>(), "tool");
    SEPPIA_TEST_EQ(raw_over_summary.at("messages").at(3).at("role").get<std::string>(), "tool");

    const Json multi_and_text = serve::responses_to_chat_body(Json{
        {"input", Json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "plan"}},
            {{"type", "reasoning"},
             {"summary", Json::array({{{"type", "summary_text"}, {"text", "first\n"}}})}},
            {{"type", "reasoning"},
             {"summary", Json::array({{{"type", "summary_text"}, {"text", "second"}}})}},
            {{"type", "message"}, {"role", "assistant"}, {"content", "Running tools."}},
            {{"type", "function_call"}, {"call_id", "c3"}, {"name", "read"}, {"arguments", "{\"p\":\"x\"}"}},
            {{"type", "function_call"}, {"call_id", "c4"}, {"name", "stat"}, {"arguments", "{\"p\":\"y\"}"}},
            {{"type", "function_call_output"}, {"call_id", "c3"}, {"output", "ok1"}},
            {{"type", "function_call_output"}, {"call_id", "c4"}, {"output", "ok2"}},
        })},
    });
    SEPPIA_TEST_EQ(multi_and_text.at("messages").size(), std::size_t{4});
    const Json& asst1 = multi_and_text.at("messages").at(1);
    SEPPIA_TEST_EQ(asst1.at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(asst1.at("content").get<std::string>(), "Running tools.");
    SEPPIA_TEST_EQ(asst1.at("reasoning_content").get<std::string>(), "first\nsecond");
    SEPPIA_TEST_EQ(asst1.at("tool_calls").size(), std::size_t{2});

    const Json reasoning_only_and_empty = serve::responses_to_chat_body(Json{
        {"input", Json::array({
            {{"type", "message"}, {"role", "user"}, {"content", "think"}},
            {{"type", "reasoning"}, {"summary", Json::array()}},
            {{"type", "reasoning"},
             {"summary", Json::array({{{"type", "summary_text"}, {"text", "partial thought"}}})}},
            {{"type", "message"}, {"role", "user"}, {"content", "continue"}},
        })},
    });
    SEPPIA_TEST_EQ(reasoning_only_and_empty.at("messages").size(), std::size_t{3});
    SEPPIA_TEST_EQ(reasoning_only_and_empty.at("messages").at(1).at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(reasoning_only_and_empty.at("messages").at(1).at("reasoning_content").get<std::string>(),
                   "partial thought");

    text::Completion turn1{};
    turn1.reasoning_content = "need weather before answering";
    turn1.content = "Checking now.";
    turn1.tool_calls.push_back(text::ToolCall{"call_w1", "get_weather", "{\"city\":\"Rome\"}"});
    turn1.finish_reason = "tool_calls";
    const Json non_stream = serve::responses_object_json("rt1", 100, "qwen4-test", turn1, 12, 9, "completed", 0);

    Json replay_input = Json::array({
        {{"type", "message"}, {"role", "user"}, {"content", "Weather in Rome?"}},
    });
    for (const Json& out_item : non_stream.at("output")) replay_input.push_back(out_item);
    replay_input.push_back(Json{{"type", "function_call_output"}, {"call_id", "call_w1"}, {"output", "22C"}});

    const Json replayed_non_stream = serve::responses_to_chat_body(Json{{"input", replay_input}});
    SEPPIA_TEST_EQ(replayed_non_stream.at("messages").size(), std::size_t{3});
    SEPPIA_TEST_EQ(replayed_non_stream.at("messages").at(1).at("reasoning_content").get<std::string>(),
                   "need weather before answering");
    SEPPIA_TEST_EQ(replayed_non_stream.at("messages").at(1).at("content").get<std::string>(),
                   "Checking now.");
    SEPPIA_TEST_EQ(replayed_non_stream.at("messages").at(1).at("tool_calls").size(), std::size_t{1});

    struct BufferSink final : serve::SseSink {
        std::string buf;
        void write(std::string_view s) override { buf.append(s); }
    } sink;
    auto writer = serve::make_responses_sse_writer(sink, "rt2", 100, "qwen4-test", 12);
    writer->write_delta(text::Delta{.reasoning_content = "need weather "}, 1);
    writer->write_delta(text::Delta{.reasoning_content = "before answering"}, 2);
    writer->write_delta(
        text::Delta{.tool_call = text::ToolCallDelta{.index = 0,
                                                     .id = std::string("call_w2"),
                                                     .name = std::string("get_weather"),
                                                     .arguments = "{\"city\":\"Rome\"}"}},
        3);
    writer->finish(std::string("tool_calls"), std::nullopt, 9, 0, 5);
    const auto sse_events = parse_named_sse(sink.buf);
    SEPPIA_TEST_EQ(sse_events.back().event, "response.completed");
    Json sse_replay_input = Json::array({
        {{"type", "message"}, {"role", "user"}, {"content", "Weather in Rome?"}},
    });
    for (const Json& out_item : sse_events.back().data.at("response").at("output")) {
        sse_replay_input.push_back(out_item);
    }
    sse_replay_input.push_back(
        Json{{"type", "function_call_output"}, {"call_id", "call_w2"}, {"output", "22C"}});

    const serve::Json replayed_sse = serve::responses_to_chat_body(serve::Json{
        {"input", sse_replay_input},
        {"tools", serve::Json::array({{{"type", "function"},
                                       {"name", "get_weather"},
                                       {"parameters", {{"type", "object"}}}}})},
    });
    SEPPIA_TEST_EQ(replayed_sse.at("messages").at(1).at("reasoning_content").get<std::string>(),
                   "need weather before answering");
    SEPPIA_TEST_EQ(replayed_sse.at("messages").at(1).at("tool_calls").size(), std::size_t{1});

    const text::ChatFormat fmt = make_qwen4_chat_format();
    const text::RenderedPrompt rendered =
        fmt.render(replayed_sse.at("messages"), replayed_sse.at("tools"), text::ChatOptions{});
    SEPPIA_TEST_CHECK(rendered.text.find("<think>need weather before answering</think>") !=
                      std::string::npos);
}

void test_server_default_effort_and_thinking_cap_http() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    FakeEngine eng_a(make_reply_cfg("model-a", fmt, "brief</think>hello<|im_end|>", 16384));
    FakeEngine eng_b(make_reply_cfg("model-b", fmt, "brief</think>world<|im_end|>", 16384));

    serve::ModelSpec spec_a;
    spec_a.id = "model-a";
    spec_a.max_model_len = 16384;
    spec_a.sampling_defaults.temperature = 0.25f;
    serve::ModelSpec spec_b;
    spec_b.id = "model-b";
    spec_b.max_model_len = 16384;
    spec_b.sampling_defaults.temperature = 0.85f;

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 2;
    serve::ModelRouter router(std::vector<serve::ModelSpec>{spec_a, spec_b}, ropts);
    router.adopt_loaded("model-a", std::make_unique<BorrowedEngine>(eng_a), fmt);
    router.adopt_loaded("model-b", std::make_unique<BorrowedEngine>(eng_b), fmt);

    serve::ServerOptions opts;
    opts.default_effort = "low";
    opts.thinking_max_tokens = 200;
    opts.thinking_answer_reserve_tokens = 512;
    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json r_a = post_json(cli, "/v1/chat/completions",
                               chat_req("model-a", "hi", {{"max_tokens", 2048}}));
    SEPPIA_TEST_EQ(r_a.at("choices")[0].at("message").at("content").get<std::string>(), "hello");
    SEPPIA_TEST_CHECK(eng_a.calls().back().sampling.constraint != nullptr);
    SEPPIA_TEST_EQ(eng_a.calls().back().sampling.constraint->remaining_before_forced_close(), 200);

    const Json r_small = post_json(cli, "/v1/chat/completions",
                                   chat_req("model-b", "hi", {{"max_tokens", 256}}));
    SEPPIA_TEST_EQ(r_small.at("choices")[0].at("message").at("content").get<std::string>(), "world");
    SEPPIA_TEST_CHECK(eng_b.calls().back().sampling.constraint != nullptr);
    SEPPIA_TEST_EQ(eng_b.calls().back().sampling.constraint->remaining_before_forced_close(), 171);

    (void)post_json(cli, "/v1/chat/completions",
                    chat_req("model-b", "hi", {{"max_tokens", 2048}, {"enable_thinking", false}}));
    SEPPIA_TEST_CHECK(eng_b.calls().back().sampling.constraint == nullptr);

    server.stop();
}

void test_build_memory_map_host_unit() {
    SEPPIA_TEST_CHECK(engine::build_memory_map(engine::MemoryMapInput{}).tiers.empty());

    LiveStats st{};
    st.gpu_name = "RTX 4090";
    st.vram_total_bytes = std::size_t{24} << 30;
    st.vram_used_bytes = std::size_t{21} << 30;
    st.resident_layers = 38;
    st.total_layers = 40;
    st.moe_cache_live_slots = 242;
    st.moe_cache_max_slots = 256;
    st.batch_size_current = 2;
    st.batch_size_max = 8;
    st.kv_format = kv::Format::fp8;
    st.kv_bytes = std::size_t{64} << 20;
    st.kv_vmm_committed_bytes = std::size_t{128} << 20;
    st.kv_vmm_reserved_bytes = std::size_t{512} << 20;
    st.kv_mapped_pages = 512;
    st.kv_reserved_pages = 4096;
    st.drafter = draft::Kind::dflash2;
    st.drafter_label = "Tree-DFlash2";
    st.drafter_workspace_bytes = std::size_t{320} << 20;
    st.spill.is_active = true;
    st.spill.mode = SpillMode::hybrid;
    st.spill.spilled_layers = 28;
    st.spill.off_gpu_expert_bytes = std::size_t{16} << 30;
    st.parking.host.emplace();
    st.parking.host->used_bytes = std::size_t{512} << 20;
    st.parking.host->budget_bytes = std::size_t{2} << 30;
    st.parking.host->slots_used = 4;
    st.parking.disk.emplace();
    st.parking.disk->used_bytes = std::size_t{1} << 30;
    st.parking.disk->budget_bytes = std::size_t{8} << 30;
    st.parking.disk->slots_used = 9;

    gpu::MemoryPlan plan{};
    plan.vram_budget_bytes = std::size_t{22} << 30;
    plan.ple_host_ram_bytes = std::size_t{10} << 30;
    plan.cards.push_back(gpu::CardAllocation{
        .device_id = 0,
        .vram_floor_bytes = std::size_t{512} << 20,
        .static_weights_bytes = std::size_t{3} << 30,
        .expert_vram_bytes = std::size_t{15} << 30,
        .scratch_and_graph_bytes = std::size_t{2} << 30,
    });

    const std::array<LayerResidency, 2> layers{{
        {.layer_idx = 0, .gpu_slots = 242, .total_slots = 256},
        {.layer_idx = 1, .gpu_slots = 241, .total_slots = 256},
    }};

    const MemoryMap mm = engine::build_memory_map(engine::MemoryMapInput{
        .stats = &st,
        .plan = &plan,
        .device_index = 0,
        .host_total_bytes = uint64_t{64} << 30,
        .host_used_bytes = uint64_t{30} << 30,
        .host_pin_cap_bytes = uint64_t{48} << 30,
        .host_pinned_bytes = uint64_t{26} << 30,
        .layer_residency = layers,
    });

    SEPPIA_TEST_EQ(mm.tiers.size(), std::size_t{3});
    SEPPIA_TEST_EQ(mm.tiers[0].tier, MemoryTier::vram);
    SEPPIA_TEST_EQ(mm.tiers[0].budget_cap_bytes, uint64_t{22} << 30);
    SEPPIA_TEST_EQ(mm.tiers[0].floor_bytes, uint64_t{512} << 20);
    SEPPIA_TEST_EQ(mm.tiers[1].tier, MemoryTier::pinned_ram);
    SEPPIA_TEST_EQ(mm.tiers[1].pinned_bytes, uint64_t{26} << 30);
    SEPPIA_TEST_EQ(mm.tiers[2].tier, MemoryTier::disk);
    SEPPIA_TEST_EQ(mm.tiers[2].used_bytes, uint64_t{1} << 30);
    SEPPIA_TEST_EQ(mm.segments.size(), std::size_t{9});
    SEPPIA_TEST_EQ(mm.layers.size(), std::size_t{2});
    SEPPIA_TEST_EQ(mm.layers[0].gpu_slots, uint16_t{242});
    SEPPIA_TEST_EQ(mm.layers[0].total_slots, uint16_t{256});
    SEPPIA_TEST_EQ(mm.layers[1].gpu_slots, uint16_t{241});
    SEPPIA_TEST_EQ(mm.layers[1].total_slots, uint16_t{256});

    LiveStats bare{};
    bare.vram_total_bytes = std::size_t{8} << 30;
    const MemoryMap bare_mm = engine::build_memory_map(engine::MemoryMapInput{
        .stats = &bare,
        .plan = nullptr,
        .device_index = 1,
    });
    SEPPIA_TEST_EQ(bare_mm.tiers.size(), std::size_t{2});
    SEPPIA_TEST_EQ(bare_mm.tiers[0].label, std::string("GPU 1"));
    SEPPIA_TEST_CHECK(bare_mm.segments.empty());
    SEPPIA_TEST_CHECK(bare_mm.layers.empty());

    gpu::MemoryPlan window_plan{};
    window_plan.expert_window_bytes = std::size_t{1} << 30;
    LiveStats window_stats = bare;
    const MemoryMap window_mm = engine::build_memory_map(engine::MemoryMapInput{
        .stats = &window_stats,
        .plan = &window_plan,
        .device_index = 0,
    });
    const auto spill = std::ranges::find(window_mm.segments, std::string("moe_spill"),
                                         &MemorySegment::kind);
    SEPPIA_TEST_CHECK(spill != window_mm.segments.end());
    SEPPIA_TEST_EQ(spill->used_bytes, window_plan.expert_window_bytes);
}

void test_serve_stats_live_elastic_vmm_tsan() {
    class ElasticLoopRuntime final : public models::ModelRuntime {
      public:
        ElasticLoopRuntime() {
            spec_.branch_mode = models::BranchMode::checkpointed;
            spec_.page_tokens = 16;
            spec_.min_prefix_align_tokens = 16;
            spec_.kv_page_bytes = 4096;
            spec_.max_slots = 4;
            spec_.recommended_max_slots = 4;
            spec_.max_kv_pages = 128;
            spec_.mapped_kv_pages = 16;
            spec_.checkpoint_slots = 1;
        }
        std::string_view family_name() const noexcept override { return "elastic"; }
        std::string_view default_model_id() const noexcept override { return "elastic-tsan"; }
        const ModelConfig& config() const noexcept override { return cfg_; }
        const gpu::Facts& facts() const noexcept override { return facts_; }
        const gpu::Paths& paths() const noexcept override { return paths_; }
        const edit::Plan& edit_plan() const noexcept override { return edit_; }
        const weights::Policy& resolved_policy() const noexcept override { return policy_; }
        uint64_t model_hash() const noexcept override { return 0x1234ULL; }
        int vocab_size() const noexcept override { return 256; }
        int max_ctx_tokens() const noexcept override { return 2048; }
        void clamp_max_ctx_tokens(int) override {}
        std::size_t kv_bytes_for(int) const noexcept override { return 65536; }
        kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
        bool has_vision() const noexcept override { return false; }
        bool has_drafter() const noexcept override { return false; }
        bool has_width(int) const noexcept override { return false; }
        std::span<const int> verify_widths() const noexcept override { return {}; }
        draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
        void bind_drafter(draft::Drafter*) override {}
        Stream stream() const noexcept override { return nullptr; }
        models::BatchSpec batch_spec() const noexcept override { return spec_; }
        void init_batch_pool(const models::PoolConfig& cfg) override {
            spec_.max_slots = cfg.max_slots;
            spec_.max_kv_pages = cfg.reserved_kv_pages;
            spec_.mapped_kv_pages = cfg.initial_kv_pages;
            spec_.checkpoint_slots = cfg.checkpoint_slots;
        }
        void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t) override {}
        void reset_state() override {}
        void set_slot_modifiers(int32_t, const Sampling&, std::span<const int32_t>) override {}
        int grow_kv_pages(int target, int = 0) override {
            spec_.mapped_kv_pages = std::min(spec_.max_kv_pages, std::max(spec_.mapped_kv_pages, target));
            const uint32_t step = phase_.fetch_add(1, std::memory_order_acq_rel);
            const uint16_t live = static_cast<uint16_t>(128 + (step % 115));
            cur_state_.live_slots = live;
            cur_state_.max_slots = 256;
            cur_state_.partial = live < 256;
            cur_state_.spill_lent_bytes = (step % 2 == 0) ? 0 : (std::size_t{4} << 20);
            cur_state_.layer_residency = {{0, live, 256}, {1, live, 256}};
            return spec_.mapped_kv_pages;
        }
        int shrink_kv_pages(int target, bool = false) override {
            spec_.mapped_kv_pages = std::max(16, std::min(spec_.mapped_kv_pages, target));
            cur_state_.live_slots = 256;
            cur_state_.max_slots = 256;
            cur_state_.partial = false;
            cur_state_.spill_lent_bytes = 0;
            cur_state_.layer_residency = {{0, 256, 256}, {1, 256, 256}};
            return spec_.mapped_kv_pages;
        }
        models::ElasticCacheState elastic_cache_state() const noexcept override { return cur_state_; }
        models::KvMemoryStats kv_memory_stats() const noexcept override {
            return {static_cast<std::size_t>(spec_.mapped_kv_pages) * 4096u,
                    static_cast<std::size_t>(spec_.max_kv_pages) * 4096u};
        }
        void reset_slot(int32_t) override {}
        void set_slot_pages(int32_t, std::span<const int32_t>) override {}
        void copy_slot(models::SlotRef, models::SlotRef) override {}
        void copy_kv_pages(std::span<const int32_t>, std::span<const int32_t>) override {}
        models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
            return {req.wants_logits ? &logit_ : nullptr, static_cast<int>(req.tokens.size()), false};
        }
        models::SlotSampleResult sample_slot_logits(int32_t, const models::SlotSampling&,
                                                    const uint32_t*, int) override {
            return {42, models::SlotError::none, std::nullopt};
        }
        models::BatchResult step_batch(const models::BatchRequest& req) override {
            sampled_.assign(static_cast<std::size_t>(req.total_rows), 42);
            accepted_.assign(static_cast<std::size_t>(req.active_slots), 1);
            errors_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
            return models::BatchResult{
                .sampled_tokens = sampled_,
                .slot_accepted_tokens = accepted_,
                .slot_errors = errors_,
                .logprobs = {},
                .verified_taps_bf16_dev = nullptr,
                .tap_row_stride_elems = 0,
                .was_graph_capture = false,
            };
        }
        void set_inputs(std::span<const int32_t>, int) override {}
        const float* run_step(int) override { return &logit_; }
        const float* run_step_eager(int) override { return &logit_; }
        void run_greedy_step1() override {}
        const float* decode_logits(int32_t, int) override { return &logit_; }
        models::SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                                          std::span<const int32_t>, draft::Drafter&,
                                          const std::function<bool(std::span<const int32_t>)>&,
                                          CancelToken, std::span<const int32_t>,
                                          const models::SpecRoundHook*) override {
            return {};
        }
        void copy_logits_to_host(const float*, std::span<float> out) const override {
            std::fill(out.begin(), out.end(), 0.0f);
            if (!out.empty()) out[0] = 1.0f;
        }
        void clear_caches() override {
            cur_state_.live_slots = 242;
            cur_state_.max_slots = 256;
            cur_state_.layer_residency = {{0, 242, 256}, {1, 242, 256}};
        }

      private:
        ModelConfig cfg_{};
        gpu::Facts facts_{};
        gpu::Paths paths_{};
        edit::Plan edit_{};
        weights::Policy policy_{};
        models::BatchSpec spec_{};
        models::ElasticCacheState cur_state_{242, 256, 0, true, {{0, 242, 256}, {1, 242, 256}}};
        std::atomic<uint32_t> phase_{0};
        float logit_ = 1.0f;
        std::vector<int32_t> sampled_;
        std::vector<int32_t> accepted_;
        std::vector<models::SlotError> errors_;
    };

    class LoopBackedEngine final : public Engine {
      public:
        LoopBackedEngine() {
            rt_.init_batch_pool({4, 128, 16, 1, 0});
            engine::LoopConfig cfg{.prefill_chunk_tokens = 128,
                                   .min_park_tokens = 64,
                                   .idle_vmm_reclaim_ms = 0};
            loop_ = std::make_unique<engine::Loop>(rt_, nullptr, nullptr, cfg);
            plan_.cards.push_back(gpu::CardAllocation{
                .device_id = 0,
                .vram_floor_bytes = std::size_t{512} << 20,
                .static_weights_bytes = std::size_t{2} << 30,
                .expert_vram_bytes = std::size_t{12} << 30,
                .scratch_and_graph_bytes = std::size_t{1} << 30,
            });
        }
        ~LoopBackedEngine() noexcept override {
            if (loop_) loop_->stop();
        }
        std::string_view model_id() const noexcept override { return "elastic-tsan"; }
        int max_ctx_tokens() const noexcept override { return 2048; }
        bool has_vision() const noexcept override { return false; }
        int max_batch_slots() const noexcept override { return 4; }
        void clear_caches(tier::TierMask mask) override { loop_->clear_caches(mask); }
        LiveStats live_stats() const override {
            const engine::LoopStats ls = loop_->stats();
            LiveStats out{};
            out.model_id = "elastic-tsan";
            out.gpu_name = "RTX 4090";
            out.vram_total_bytes = std::size_t{24} << 30;
            out.vram_used_bytes = std::size_t{16} << 30;
            out.max_ctx_tokens = 2048;
            out.kv_format = kv::Format::fp8;
            out.kv_mapped_pages = ls.kv.mapped_pages;
            out.kv_reserved_pages = ls.kv.reserved_max_pages;
            out.kv_bytes = static_cast<std::size_t>(std::max(0, ls.kv.mapped_pages)) * 4096u;
            out.moe_cache_live_slots = ls.moe_cache_live_slots;
            out.moe_cache_max_slots = ls.moe_cache_max_slots;
            out.moe_cache_direct_experts = ls.moe_cache_direct_experts;
            out.spill.direct_experts = ls.moe_cache_direct_experts;
            out.active_slots = ls.active_slots;
            out.max_slots = ls.max_slots;
            return out;
        }
        MemoryMap memory_map() const override {
            const LiveStats st = live_stats();
            const std::vector<LayerResidency> layers = loop_->layer_residency();
            return engine::build_memory_map(engine::MemoryMapInput{
                .stats = &st,
                .plan = &plan_,
                .device_index = 0,
                .host_total_bytes = uint64_t{64} << 30,
                .host_used_bytes = uint64_t{24} << 30,
                .layer_residency = layers,
            });
        }
        GenerateStats generate(
            const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
            std::span<const int32_t> stop_ids,
            const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
            const std::function<void(int, int)>& on_prefill,
            const std::function<void(std::span<const TokenLogprob>)>& on_logprobs,
            const std::function<void(int, int)>& on_progress) override {
            return loop_->generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel,
                                   on_prefill, on_logprobs, on_progress);
        }

      private:
        ElasticLoopRuntime rt_;
        std::unique_ptr<engine::Loop> loop_;
        gpu::MemoryPlan plan_{};
    };

    const text::ChatFormat fmt = make_inkling2_test_format();
    serve::ModelSpec spec{};
    spec.id = "elastic-tsan";
    spec.max_model_len = 2048;
    serve::RouterOptions ropts{};
    ropts.max_loaded_models = 1;
    serve::ModelRouter router(std::vector<serve::ModelSpec>{spec}, ropts);
    auto eng = std::make_unique<LoopBackedEngine>();
    auto* eng_ptr = eng.get();
    router.adopt_loaded("elastic-tsan", std::move(eng), fmt);

    serve::ServerOptions sopts{};
    sopts.model_id = "elastic-tsan";
    serve::Server server(router, sopts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    std::atomic<bool> stop_readers{false};
    std::atomic<int> bad_reads{0};
    std::atomic<int> good_reads{0};
    std::barrier gate(5);

    std::vector<std::exception_ptr> reader_errors(4);
    std::vector<std::thread> readers;
    readers.reserve(4);
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t] {
            try {
                httplib::Client cli("127.0.0.1", server.port());
                cli.set_read_timeout(5, 0);
                gate.arrive_and_wait();
                do {
                    if (t % 2 == 0) {
                        const auto res = cli.Get("/v1/stats");
                        if (!res || res->status != 200) {
                            bad_reads.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        const Json j = Json::parse(res->body);
                        const auto& layers = j.at("memory_map").at("layers");
                        if (!layers.is_array() || layers.size() != 2u ||
                            layers[0].at("total").get<int>() != 256) {
                            bad_reads.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            good_reads.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        const MemoryMap mm = eng_ptr->memory_map();
                        if (mm.layers.size() != 2u || mm.layers[0].total_slots != 256) {
                            bad_reads.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            good_reads.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    std::this_thread::yield();
                } while (!stop_readers.load(std::memory_order_acquire));
            } catch (...) {
                reader_errors[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }

    gate.arrive_and_wait();
    for (int i = 0; i < 8; ++i) {
        std::vector<int32_t> prompt(static_cast<std::size_t>(260 + i * 16), 10 + i);
        (void)eng_ptr->generate(Prompt{.ids = prompt}, 4, Sampling{}, {}, {}, {}, {}, {}, {});
        if (i % 3 == 0) eng_ptr->clear_caches(tier::TierMask::l1_vram);
    }
    stop_readers.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();
    for (const auto& err : reader_errors) {
        if (err) std::rethrow_exception(err);
    }
    SEPPIA_TEST_EQ(bad_reads.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_CHECK(good_reads.load(std::memory_order_acquire) >= 4);
    server.stop();
}

}  // namespace

int main() {
    return seppia::test::run("serve_stats_http", [] {
        test_http_endpoints_and_completions();
        test_build_memory_map_host_unit();
        test_serve_stats_live_elastic_vmm_tsan();
        test_queue_full_503();
        test_lazy_start_is_ready();
        test_per_model_sampling_defaults();
        test_max_images_truncation();
        test_adversarial_http_and_sse_boundaries();
        test_qwen_tool_calls_http();
        test_inkling_tool_calls_http();
        test_response_format_parsing_and_toggle();
        test_anthropic_messages_and_openai_responses();
        test_cached_tokens_usage();
        test_api_key_auth();
        test_admin_sse_sample_and_ui_copy();
        test_responses_reasoning_round_trip_and_prompt_render();
        test_server_default_effort_and_thinking_cap_http();
    });
}
