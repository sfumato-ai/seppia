#include "engine/host/fake.h"
#include "inkling2_chat_fixture.h"
#include "models/common/model.h"
#include "qwen4_chat_fixture.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "serve/protocol.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

text::ChatFormat make_inkling_fmt() {
    constexpr std::string_view k_tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' -%}"
        "<|message_system|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'user' -%}"
        "<|message_user|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'assistant' -%}"
        "<|message_model|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{%- if not enable_thinking -%}<|message_model|><|content_text|>{%- endif -%}"
        "{%- endif -%}";
    return test::make_inkling2_chat_format(k_tmpl);
}

std::vector<Json> parse_openai_sse_chunks(const std::string& body, bool& saw_done) {
    std::vector<Json> chunks;
    saw_done = false;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            saw_done = true;
            break;
        }
        chunks.push_back(Json::parse(payload));
    }
    return chunks;
}

struct NamedSseEvent {
    std::string event;
    Json data;
};

std::vector<NamedSseEvent> parse_named_sse(const std::string& body) {
    std::vector<NamedSseEvent> out;
    std::string cur_event;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        std::string line = body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.starts_with("event: ")) {
            cur_event = line.substr(7);
        } else if (line.starts_with("data: ")) {
            out.push_back(NamedSseEvent{cur_event, Json::parse(line.substr(6))});
        }
    }
    return out;
}

bool bitmask_allows(const std::vector<uint32_t>& words, int32_t token_id) {
    return token_id >= 0 && ((words[static_cast<std::size_t>(token_id >> 5)] >> (token_id & 31)) & 1u) != 0u;
}

void test_resolve_seed() {
    SEPPIA_TEST_EQ(models::resolve_seed(42ULL), uint64_t{42});
    SEPPIA_TEST_EQ(models::resolve_seed(0ULL), uint64_t{0});
    const uint64_t a = models::resolve_seed(std::nullopt);
    const uint64_t b = models::resolve_seed(std::nullopt);
    const uint64_t c = models::resolve_seed(std::nullopt);
    SEPPIA_TEST_CHECK(a != b || b != c);
}

void test_sampling_params_and_validation() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const int vocab = static_cast<int>(fmt.tokenizer().vocab_size());
    SEPPIA_TEST_CHECK(vocab > 10);

    FakeConfig cfg;
    cfg.model_id = "qwen4-spec";
    cfg.max_ctx_tokens = 8192;
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("thought here</think>hello world<|im_end|>", true);
    };
    FakeEngine engine(std::move(cfg));
    serve::Server server(engine, fmt, serve::ServerOptions{});
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json req = {
        {"model", "qwen4-spec"},
        {"messages",
         Json::array({{{"role", "developer"}, {"content", "be concise"}},
                      {{"role", "system"}, {"content", "follow spec"}},
                      {{"role", "user"}, {"content", "hi"}}})},
        {"temperature", 0.75},
        {"top_p", 0.9},
        {"top_k", 32},
        {"min_p", 0.05},
        {"presence_penalty", 1.25},
        {"frequency_penalty", -0.5},
        {"repeat_penalty", 1.15},
        {"repeat_last_n", 64},
        {"logit_bias", {{"0", -100}, {"1", 12.5}}},
        {"seed", 12345},
        {"max_tokens", 10},
        {"max_completion_tokens", 77},
        {"logprobs", false},
        {"store", false},
        {"modalities", Json::array({"text"})},
        {"user", "u-1"},
        {"metadata", {{"trace", "ok"}}},
        {"service_tier", "default"},
        {"prompt_cache_key", "k1"},
        {"safety_identifier", "s1"},
    };
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
    const Json body = Json::parse(res->body);

    SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "chat.completion");
    SEPPIA_TEST_CHECK(body.at("id").is_string());
    SEPPIA_TEST_CHECK(body.at("created").is_number_integer());
    SEPPIA_TEST_EQ(body.at("model").get<std::string>(), "qwen4-spec");
    SEPPIA_TEST_EQ(body.at("choices").size(), std::size_t{1});
    SEPPIA_TEST_EQ(body.at("choices")[0].at("index").get<int>(), 0);
    SEPPIA_TEST_CHECK(body.at("choices")[0].at("logprobs").is_null());
    SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
    SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("content").get<std::string>(), "hello world");
    SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("reasoning_content").get<std::string>(), "thought here");
    SEPPIA_TEST_CHECK(body.at("usage").at("prompt_tokens").get<int>() > 0);
    SEPPIA_TEST_CHECK(body.at("usage").at("completion_tokens").get<int>() > 0);
    SEPPIA_TEST_EQ(body.at("usage").at("total_tokens").get<int>(),
                   body.at("usage").at("prompt_tokens").get<int>() +
                       body.at("usage").at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(body.at("usage").at("prompt_tokens_details").contains("cached_tokens"));
    SEPPIA_TEST_CHECK(body.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    const Sampling& sp = calls[0].sampling;
    SEPPIA_TEST_CHECK(std::fabs(sp.temperature - 0.75f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.top_p - 0.9f) < 1e-5f);
    SEPPIA_TEST_CHECK(sp.top_k.has_value() && *sp.top_k == 32);
    SEPPIA_TEST_CHECK(std::fabs(sp.min_p - 0.05f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.presence_penalty - 1.25f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.frequency_penalty - (-0.5f)) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.repeat_penalty - 1.15f) < 1e-5f);
    SEPPIA_TEST_EQ(sp.repeat_last_n, 64);
    SEPPIA_TEST_EQ(sp.logit_bias.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(sp.seed.has_value() && *sp.seed == uint64_t{12345});
    SEPPIA_TEST_EQ(calls[0].max_new_tokens, 77);

    Json stream_req = req;
    stream_req["stream"] = true;
    stream_req["stream_options"] = {{"include_usage", true}};
    const auto sres = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
    bool saw_done = false;
    const std::vector<Json> chunks = parse_openai_sse_chunks(sres->body, saw_done);
    SEPPIA_TEST_CHECK(saw_done);
    SEPPIA_TEST_CHECK(chunks.size() >= 3);
    SEPPIA_TEST_EQ(chunks.front().at("object").get<std::string>(), "chat.completion.chunk");
    SEPPIA_TEST_EQ(chunks.front().at("choices")[0].at("delta").at("role").get<std::string>(), "assistant");
    const Json& usage_chunk = chunks.back();
    SEPPIA_TEST_CHECK(usage_chunk.at("choices").empty());
    SEPPIA_TEST_CHECK(usage_chunk.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);
    SEPPIA_TEST_CHECK(usage_chunk.at("usage").at("prompt_tokens_details").contains("cached_tokens"));
    const serve::Json uchunk_direct = serve::usage_chunk_json("id-u", 1, "m", 50, 10, 20, 4);
    SEPPIA_TEST_EQ(uchunk_direct.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 20);
    SEPPIA_TEST_EQ(uchunk_direct.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>(), 4);

    const auto expect_400 = [&](const Json& patch, std::string_view expected_param) {
        Json bad = {
            {"model", "qwen4-spec"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        for (const auto& [k, v] : patch.items()) bad[k] = v;
        const auto r = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(r != nullptr && r->status == 400);
        const Json err = Json::parse(r->body);
        SEPPIA_TEST_EQ(err.at("error").at("type").get<std::string>(), "invalid_request_error");
        if (!expected_param.empty()) {
            SEPPIA_TEST_EQ(err.at("error").at("param").get<std::string>(),
                           std::string(expected_param));
        }
    };

    expect_400({{"model", 123}}, "model");
    expect_400({{"n", 2}}, "n");
    expect_400({{"temperature", -0.1}}, "temperature");
    expect_400({{"temperature", 2.1}}, "temperature");
    expect_400({{"top_p", 0.0}}, "top_p");
    expect_400({{"top_p", 1.1}}, "top_p");
    expect_400({{"top_k", -2}}, "top_k");
    expect_400({{"min_p", -0.01}}, "min_p");
    expect_400({{"min_p", 1.01}}, "min_p");
    expect_400({{"presence_penalty", -2.1}}, "presence_penalty");
    expect_400({{"presence_penalty", 2.1}}, "presence_penalty");
    expect_400({{"frequency_penalty", -2.1}}, "frequency_penalty");
    expect_400({{"frequency_penalty", 2.1}}, "frequency_penalty");
    expect_400({{"repeat_penalty", 0.0}}, "repeat_penalty");
    expect_400({{"repetition_penalty", -1.0}}, "repetition_penalty");
    expect_400({{"repeat_penalty", 1.1}, {"repetition_penalty", 1.2}}, "repeat_penalty");
    expect_400({{"repeat_last_n", -2}}, "repeat_last_n");
    expect_400({{"logit_bias", Json::array()}}, "logit_bias");
    expect_400({{"logit_bias", {{"abc", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"-1", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{std::to_string(vocab), 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"0", true}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"0", 101.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"0", -101.0}}}}, "logit_bias");
    expect_400({{"logprobs", true}}, "logprobs");
    expect_400({{"top_logprobs", 5}}, "top_logprobs");
    expect_400({{"audio", {{"voice", "alloy"}}}}, "audio");
    expect_400({{"modalities", Json::array({"text", "audio"})}}, "modalities");
    expect_400({{"prediction", {{"type", "content"}, {"content", "x"}}}}, "prediction");
    expect_400({{"web_search_options", Json::object()}}, "web_search_options");
    expect_400({{"functions", Json::array()}}, "functions");
    expect_400({{"function_call", "auto"}}, "function_call");
    expect_400({{"store", true}}, "store");
    expect_400({{"stream", false}, {"stream_options", {{"include_usage", true}}}}, "stream_options");
    expect_400({{"parallel_tool_calls", "no"}}, "parallel_tool_calls");

    server.stop();
}

void test_tool_choice_and_parallel_tool_calls() {
    const text::ChatFormat qfmt = test::make_qwen4_chat_format();
    const Json tools = Json::parse(R"([
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}
    ])");

    FakeConfig qcfg;
    qcfg.model_id = "qwen4-tc";
    qcfg.max_ctx_tokens = 8192;
    qcfg.responder = [&](const Prompt&) {
        return qfmt.tokenizer().encode(
            "</think><tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>",
            true);
    };
    FakeEngine qengine(std::move(qcfg));
    serve::Server qserver(qengine, qfmt, serve::ServerOptions{});
    SEPPIA_TEST_CHECK(qserver.bind("127.0.0.1", 0));
    qserver.start();
    httplib::Client cli("127.0.0.1", qserver.port());
    cli.set_read_timeout(5, 0);

    const Json base = {
        {"model", "qwen4-tc"},
        {"messages", Json::array({{{"role", "user"}, {"content", "run"}}})},
        {"tools", tools},
    };

    {
        Json r = base;
        r["tool_choice"] = "required";
        const auto res = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const auto calls = qengine.calls();
        SEPPIA_TEST_CHECK(!calls.empty());
        const auto& c = calls.back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const int32_t think_close = *qfmt.tokenizer().token_id("</think>");
        const int32_t tool_open = *qfmt.tokenizer().token_id("<tool_call>");
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(c->is_active());
        const int words = static_cast<int>((qfmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bitmask_allows(mask, tool_open));
        SEPPIA_TEST_CHECK(c->try_accept(tool_open));
        const auto valid_seq =
            qfmt.tokenizer().encode("\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>", true);
        const int mark = c->checkpoint();
        for (int32_t id : valid_seq) SEPPIA_TEST_CHECK(c->try_accept(id));
        c->rollback_to(mark);
        const auto bad_seq = qfmt.tokenizer().encode("\n<function=unknown>\n</function>\n</tool_call>", true);
        bool all_ok = true;
        for (int32_t id : bad_seq) {
            if (!c->try_accept(id)) {
                all_ok = false;
                break;
            }
        }
        SEPPIA_TEST_CHECK(!all_ok);
    }

    {
        Json r = base;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "bash"}}}};
        const auto res = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const std::shared_ptr<TokenConstraint> c = qengine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const int32_t think_close = *qfmt.tokenizer().token_id("</think>");
        const int32_t tool_open = *qfmt.tokenizer().token_id("<tool_call>");
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(c->try_accept(tool_open));
        const int mark = c->checkpoint();
        const auto bash_seq = qfmt.tokenizer().encode("\n<function=bash>\n</function>\n</tool_call>", true);
        for (int32_t id : bash_seq) SEPPIA_TEST_CHECK(c->try_accept(id));
        c->rollback_to(mark);
        const auto read_seq = qfmt.tokenizer().encode("\n<function=read>\n</function>\n</tool_call>", true);
        bool all_ok = true;
        for (int32_t id : read_seq) {
            if (!c->try_accept(id)) {
                all_ok = false;
                break;
            }
        }
        SEPPIA_TEST_CHECK(!all_ok);
    }

    {
        Json r = base;
        r["parallel_tool_calls"] = false;
        const auto res = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").get<std::string>(),
                       "read");
    }

    {
        Json bad = base;
        bad["tool_choice"] = {{"type", "function"}, {"function", {{"name", "missing_fn"}}}};
        const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }
    {
        Json bad = {{"model", "qwen4-tc"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                    {"tool_choice", "required"}};
        const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }
    {
        Json bad = base;
        bad["tool_choice"] = "bogus";
        const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }
    qserver.stop();

    {
        FakeConfig off_cfg;
        off_cfg.model_id = "qwen4-off";
        FakeEngine off_engine(std::move(off_cfg));
        serve::ServerOptions opts;
        opts.structured_outputs = false;
        serve::Server off_server(off_engine, qfmt, opts);
        SEPPIA_TEST_CHECK(off_server.bind("127.0.0.1", 0));
        off_server.start();
        httplib::Client ocli("127.0.0.1", off_server.port());
        Json r = base;
        r["tool_choice"] = "required";
        const auto res = ocli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
        off_server.stop();
    }

    {
        const text::ChatFormat ifmt = make_inkling_fmt();
        FakeConfig icfg;
        icfg.model_id = "inkling-tc";
        icfg.responder = [&](const Prompt&) {
            std::string s;
            s.append(models::inkling2::k_message_model)
                .append(models::inkling2::k_content_invoke_tool_json)
                .append(R"({"name":"read","args":{"path":"a"}})")
                .append(models::inkling2::k_end_message)
                .append(models::inkling2::k_message_model)
                .append(models::inkling2::k_content_invoke_tool_json)
                .append(R"({"name":"bash","args":{"cmd":"ls"}})")
                .append(models::inkling2::k_end_message)
                .append(models::inkling2::k_end_sampling);
            return ifmt.tokenizer().encode(s, true);
        };
        FakeEngine iengine(std::move(icfg));
        serve::Server iserver(iengine, ifmt, serve::ServerOptions{});
        SEPPIA_TEST_CHECK(iserver.bind("127.0.0.1", 0));
        iserver.start();
        httplib::Client icli("127.0.0.1", iserver.port());
        Json r = base;
        r["model"] = "inkling-tc";
        r["enable_thinking"] = false;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "read"}}}};
        r["parallel_tool_calls"] = false;
        const auto res = icli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        const std::shared_ptr<TokenConstraint> c = iengine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const auto seq = ifmt.tokenizer().encode(
            std::string(models::inkling2::k_message_model) +
                std::string(models::inkling2::k_content_invoke_tool_json) +
                R"({"name":"read","args":{"path":"a"}})" +
                std::string(models::inkling2::k_end_message) +
                std::string(models::inkling2::k_end_sampling),
            true);
        for (int32_t id : seq) SEPPIA_TEST_CHECK(c->try_accept(id));
        iserver.stop();
    }
}

void test_responses_and_anthropic_extensions() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-multi";
    cfg.max_ctx_tokens = 8192;
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("think tokens here</think>{\"ok\":true}<|im_end|>", true);
    };
    FakeEngine engine(std::move(cfg));
    serve::Server server(engine, fmt, serve::ServerOptions{});
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        const Json req = {
            {"model", "qwen4-multi"},
            {"input", "hello"},
            {"temperature", 0.6},
            {"top_p", 0.85},
            {"top_k", 16},
            {"min_p", 0.1},
            {"presence_penalty", 0.7},
            {"frequency_penalty", 0.3},
            {"repeat_penalty", 1.2},
            {"repeat_last_n", 32},
            {"seed", 99},
            {"stop", Json::array({"STOP"})},
            {"parallel_tool_calls", false},
        };
        const auto res = cli.Post("/v1/responses", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_CHECK(body.at("usage").at("input_tokens_details").contains("cached_tokens"));
        SEPPIA_TEST_CHECK(body.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
        const Sampling sp = engine.calls().back().sampling;
        SEPPIA_TEST_CHECK(std::fabs(sp.min_p - 0.1f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(sp.presence_penalty - 0.7f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(sp.frequency_penalty - 0.3f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(sp.repeat_penalty - 1.2f) < 1e-5f);
        SEPPIA_TEST_EQ(sp.repeat_last_n, 32);
        SEPPIA_TEST_CHECK(sp.seed.has_value() && *sp.seed == uint64_t{99});

        Json sreq = req;
        sreq["stream"] = true;
        const auto sres = cli.Post("/v1/responses", sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
        const auto events = parse_named_sse(sres->body);
        SEPPIA_TEST_CHECK(!events.empty() && events.back().event == "response.completed");
        const Json& u = events.back().data.at("response").at("usage");
        SEPPIA_TEST_CHECK(u.at("input_tokens_details").contains("cached_tokens"));
        const serve::Json robj_direct =
            serve::responses_object_json("id-r", 1, "m", text::Completion{"t", "ok", {}, "stop", std::nullopt, 5}, 40, 12, "completed", 15);
        SEPPIA_TEST_EQ(robj_direct.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(), 15);
        SEPPIA_TEST_EQ(robj_direct.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>(), 5);
        SEPPIA_TEST_CHECK(u.at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
    }

    {
        const Json req = {
            {"model", "qwen4-multi"},
            {"max_tokens", 128},
            {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 3}}},
            {"output_config",
             {{"format",
               {{"type", "json_schema"},
                {"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}}}}}}}},
            {"min_p", 0.08},
            {"presence_penalty", 0.5},
            {"seed", 77},
        };
        const auto res = cli.Post("/v1/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_CHECK(body.at("usage").contains("cache_read_input_tokens"));
        const std::shared_ptr<TokenConstraint> c = engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);

        const int32_t tok_a = fmt.tokenizer().encode("a", false)[0];
        const int32_t think_close = *fmt.tokenizer().token_id("</think>");
        const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);

        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bitmask_allows(mask, think_close));
        SEPPIA_TEST_CHECK(!bitmask_allows(mask, tok_a));
        SEPPIA_TEST_CHECK(!c->try_accept(tok_a));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(c->is_active());
        const auto json_toks = fmt.tokenizer().encode("{\"ok\":true}<|im_end|>", true);
        for (int32_t id : json_toks) SEPPIA_TEST_CHECK(c->try_accept(id));

        Json sreq = req;
        sreq["stream"] = true;
        const auto sres = cli.Post("/v1/messages", sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
        const auto events = parse_named_sse(sres->body);
        bool saw_cache = false;
        for (const auto& ev : events) {
            if (ev.event == "message_delta" && ev.data.at("usage").contains("cache_read_input_tokens")) {
                saw_cache = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_cache);

        Json bad_bt = req;
        bad_bt["thinking"] = {{"type", "enabled"}, {"budget_tokens", 0}};
        const auto bres = cli.Post("/v1/messages", bad_bt.dump(), "application/json");
        SEPPIA_TEST_CHECK(bres != nullptr && bres->status == 400);
    }

    {
        FakeConfig tcfg;
        tcfg.model_id = "qwen4-anth-tc";
        tcfg.responder = [&](const Prompt&) {
            return fmt.tokenizer().encode(
                "</think><tool_call>\n<function=f1>\n</function>\n</tool_call>"
                "<tool_call>\n<function=f2>\n</function>\n</tool_call><|im_end|>",
                true);
        };
        FakeEngine tengine(std::move(tcfg));
        serve::Server tserver(tengine, fmt, serve::ServerOptions{});
        SEPPIA_TEST_CHECK(tserver.bind("127.0.0.1", 0));
        tserver.start();
        httplib::Client tcli("127.0.0.1", tserver.port());
        const Json req = {
            {"model", "qwen4-anth-tc"},
            {"max_tokens", 64},
            {"messages", Json::array({{{"role", "user"}, {"content", "call"}}})},
            {"tools", Json::array({{{"name", "f1"}, {"input_schema", {{"type", "object"}}}},
                                   {{"name", "f2"}, {"input_schema", {{"type", "object"}}}}})},
            {"tool_choice", {{"type", "auto"}, {"disable_parallel_tool_use", true}}},
        };
        const auto res = tcli.Post("/v1/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        int tool_use_count = 0;
        for (const Json& blk : body.at("content")) {
            if (blk.at("type") == "tool_use") ++tool_use_count;
        }
        SEPPIA_TEST_EQ(tool_use_count, 1);
        SEPPIA_TEST_EQ(body.at("stop_reason").get<std::string>(), "tool_use");
        tserver.stop();
    }

    server.stop();
}

void test_cors_preflight_with_api_key() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "cors-test";
    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.api_key = "secret-key";
    opts.cors_origin = "*";
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const auto pre = cli.Options("/v1/chat/completions");
    SEPPIA_TEST_CHECK(pre != nullptr);
    SEPPIA_TEST_EQ(pre->status, 204);
    SEPPIA_TEST_EQ(pre->get_header_value("Access-Control-Allow-Origin"), std::string("*"));
    SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Methods").find("OPTIONS") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Headers").find("Authorization") !=
                      std::string::npos);

    const auto get = cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer secret-key"}});
    SEPPIA_TEST_CHECK(get != nullptr && get->status == 200);
    SEPPIA_TEST_EQ(get->get_header_value("Access-Control-Allow-Origin"), std::string("*"));
    server.stop();

    serve::ServerOptions off_opts;
    off_opts.cors_origin = "";
    serve::Server off_server(engine, fmt, off_opts);
    SEPPIA_TEST_CHECK(off_server.bind("127.0.0.1", 0));
    off_server.start();
    httplib::Client ocli("127.0.0.1", off_server.port());
    const auto off_pre = ocli.Options("/v1/chat/completions");
    SEPPIA_TEST_CHECK(off_pre != nullptr && off_pre->status == 405);
    off_server.stop();
}

}  // namespace

int main() {
    return seppia::test::run("serve_openai_spec", [] {
        test_resolve_seed();
        test_sampling_params_and_validation();
        test_tool_choice_and_parallel_tool_calls();
        test_responses_and_anthropic_extensions();
        test_cors_preflight_with_api_key();
    });
}
