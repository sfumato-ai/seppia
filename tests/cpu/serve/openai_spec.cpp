#include "core/perf.h"
#include "contract_runtime.h"
#include "inkling2_chat_fixture.h"
#include "models/common/registry.h"
#include "models/common/spec/round.h"
#include "qwen4_chat_fixture.h"
#include "serve/auth.h"
#include "serve/chat.h"
#include "serve/history.h"
#include "serve/http.h"
#include "serve/i18n.h"
#include "serve/media.h"
#include "serve/openai.h"
#include "serve/protocol.h"
#include "serve/telemetry.h"
#include "seppia/types.h"
#include "serve_fixture.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/unicode.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;
using namespace test;

bool bitmask_allows(const std::vector<uint32_t>& words, int32_t token_id) {
    if (token_id < 0) return false;
    const std::size_t idx = static_cast<std::size_t>(token_id >> 5);
    return idx < words.size() && ((words[idx] >> (token_id & 31)) & 1u) != 0u;
}

bool accepts_all(TokenConstraint& c, std::span<const int32_t> ids) {
    for (int32_t id : ids) {
        if (!c.try_accept(id)) return false;
    }
    return true;
}

enum class CheckProto : uint8_t {
    openai_chat,
    legacy_completions,
    openai_responses,
    anthropic_messages,
    generic,
};

CheckProto infer_proto(std::string_view path) {
    if (path == "/v1/messages") return CheckProto::anthropic_messages;
    if (path == "/v1/responses") return CheckProto::openai_responses;
    if (path == "/v1/completions") return CheckProto::legacy_completions;
    if (path == "/v1/chat/completions") return CheckProto::openai_chat;
    return CheckProto::generic;
}

Json post_ok_checked(httplib::Client& cli, const std::string& path, const Json& req,
                     const httplib::Headers& hdrs = {}) {
    const Json body = post_json(cli, path, req, 200, hdrs);
    switch (infer_proto(path)) {
        case CheckProto::openai_chat:
            SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "chat.completion");
            SEPPIA_TEST_CHECK(body.at("id").is_string() && !body.at("id").get<std::string>().empty());
            SEPPIA_TEST_CHECK(body.at("choices").is_array() && !body.at("choices").empty());
            break;
        case CheckProto::legacy_completions:
            SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "text_completion");
            SEPPIA_TEST_CHECK(body.at("id").is_string() && body.at("choices").is_array() &&
                              !body.at("choices").empty());
            break;
        case CheckProto::openai_responses:
            SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "response");
            SEPPIA_TEST_CHECK(body.at("id").is_string() && body.at("output").is_array());
            break;
        case CheckProto::anthropic_messages:
            SEPPIA_TEST_EQ(body.at("type").get<std::string>(), "message");
            SEPPIA_TEST_CHECK(body.at("id").is_string() && body.at("content").is_array());
            break;
        case CheckProto::generic:
            SEPPIA_TEST_CHECK(body.is_object());
            break;
    }
    return body;
}

Json post_error_checked(httplib::Client& cli, const std::string& path,
                        const std::string& raw_body, int expected_status,
                        const httplib::Headers& hdrs = {}, std::string_view forbid_canary = {}) {
    const CheckProto proto = infer_proto(path);
    const auto res = post_raw(cli, path, raw_body, expected_status, hdrs);
    if (!forbid_canary.empty()) {
        SEPPIA_TEST_CHECK(res.body.find(forbid_canary) == std::string::npos);
    }
    const Json err = Json::parse(res.body);
    SEPPIA_TEST_CHECK(err.contains("error") && err.at("error").is_object());
    const Json& e = err.at("error");
    SEPPIA_TEST_CHECK(e.contains("message") && e.at("message").is_string() &&
                      !e.at("message").get_ref<const std::string&>().empty());
    SEPPIA_TEST_CHECK(e.contains("type") && e.at("type").is_string() &&
                      !e.at("type").get_ref<const std::string&>().empty());
    if (proto == CheckProto::anthropic_messages) {
        SEPPIA_TEST_EQ(err.at("type").get<std::string>(), "error");
    } else if (proto != CheckProto::generic) {
        SEPPIA_TEST_CHECK(e.contains("param"));
    }
    return err;
}

void test_sampling_params_and_validation() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    const int vocab = static_cast<int>(fmt.tokenizer().vocab_size());
    SEPPIA_TEST_CHECK(vocab > 10);

    TestServer ts(make_reply_cfg("qwen4-spec", fmt, "thought here</think>hello world<|im_end|>"), fmt);

    const Json req = {
        {"model", "qwen4-spec"},
        {"messages", Json::array({{{"role", "developer"}, {"content", "be concise"}},
                                  {{"role", "system"}, {"content", "follow spec"}},
                                  {{"role", "user"}, {"content", "hi"}}})},
        {"temperature", 0.75}, {"top_p", 0.9}, {"top_k", 32}, {"min_p", 0.05},
        {"presence_penalty", 1.25}, {"frequency_penalty", -0.5},
        {"repeat_penalty", 1.15}, {"repeat_last_n", 64},
        {"logit_bias", {{"0", -100}, {"1", 12.5}}}, {"seed", 12345},
        {"max_tokens", 10}, {"max_completion_tokens", 77},
        {"logprobs", false}, {"store", false}, {"modalities", Json::array({"text"})},
        {"user", "u-1"}, {"metadata", {{"trace", "ok"}}}, {"service_tier", "default"},
        {"prompt_cache_key", "k1"}, {"safety_identifier", "s1"},
    };
    const Json body = post_json(ts.cli, "/v1/chat/completions", req);
    SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "chat.completion");
    SEPPIA_TEST_CHECK(body.at("id").is_string() && body.at("created").is_number_integer());
    SEPPIA_TEST_EQ(body.at("model").get<std::string>(), "qwen4-spec");
    SEPPIA_TEST_EQ(body.at("choices").size(), std::size_t{1});
    const Json& c0 = body.at("choices")[0];
    SEPPIA_TEST_EQ(c0.at("index").get<int>(), 0);
    SEPPIA_TEST_CHECK(c0.at("logprobs").is_null());
    SEPPIA_TEST_EQ(c0.at("finish_reason").get<std::string>(), "stop");
    SEPPIA_TEST_EQ(c0.at("message").at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(c0.at("message").at("content").get<std::string>(), "hello world");
    SEPPIA_TEST_EQ(c0.at("message").at("reasoning_content").get<std::string>(), "thought here");
    const Json& u = body.at("usage");
    SEPPIA_TEST_CHECK(u.at("prompt_tokens").get<int>() > 0 && u.at("completion_tokens").get<int>() > 0);
    SEPPIA_TEST_EQ(u.at("total_tokens").get<int>(),
                   u.at("prompt_tokens").get<int>() + u.at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(u.at("prompt_tokens_details").contains("cached_tokens"));
    SEPPIA_TEST_CHECK(u.at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);

    const auto calls = ts.engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    const Sampling& sp = calls[0].sampling;
    SEPPIA_TEST_NEAR(sp.temperature, 0.75f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.top_p, 0.9f, 1e-5f);
    SEPPIA_TEST_CHECK(sp.top_k == 32);
    SEPPIA_TEST_NEAR(sp.min_p, 0.05f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.presence_penalty, 1.25f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.frequency_penalty, -0.5f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.repeat_penalty, 1.15f, 1e-5f);
    SEPPIA_TEST_EQ(sp.repeat_last_n, 64);
    SEPPIA_TEST_EQ(sp.logit_bias.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(sp.seed == uint64_t{12345});
    SEPPIA_TEST_EQ(calls[0].max_new_tokens, 77);

    Json sreq = req;
    sreq["stream"] = true;
    sreq["stream_options"] = {{"include_usage", true}};
    bool saw_done = false;
    const auto chunks =
        parse_openai_sse_chunks(post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200).body, saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks.size() >= 3);
    SEPPIA_TEST_EQ(chunks.front().at("object").get<std::string>(), "chat.completion.chunk");
    SEPPIA_TEST_EQ(chunks.front().at("choices")[0].at("delta").at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_CHECK(chunks.back().at("choices").empty());
    SEPPIA_TEST_CHECK(chunks.back().at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);
    SEPPIA_TEST_CHECK(chunks.back().at("usage").at("prompt_tokens_details").contains("cached_tokens"));
    const serve::Json ud = serve::usage_chunk_json("id-u", 1, "m", 50, 10, 20, 4);
    SEPPIA_TEST_EQ(ud.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 20);
    SEPPIA_TEST_EQ(ud.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>(), 4);

    const std::vector<std::pair<Json, const char*>> bad_cases = {
        {{{"model", 123}}, "model"}, {{{"n", 2}}, "n"},
        {{{"temperature", -0.1}}, "temperature"}, {{{"temperature", 2.1}}, "temperature"},
        {{{"top_p", 0.0}}, "top_p"}, {{{"top_p", 1.1}}, "top_p"}, {{{"top_k", -2}}, "top_k"},
        {{{"min_p", -0.01}}, "min_p"}, {{{"min_p", 1.01}}, "min_p"},
        {{{"presence_penalty", -2.1}}, "presence_penalty"}, {{{"presence_penalty", 2.1}}, "presence_penalty"},
        {{{"frequency_penalty", -2.1}}, "frequency_penalty"}, {{{"frequency_penalty", 2.1}}, "frequency_penalty"},
        {{{"repeat_penalty", 0.0}}, "repeat_penalty"}, {{{"repetition_penalty", -1.0}}, "repetition_penalty"},
        {{{"repeat_penalty", 1.1}, {"repetition_penalty", 1.2}}, "repeat_penalty"},
        {{{"repeat_last_n", -2}}, "repeat_last_n"},
        {{{"logit_bias", Json::array()}}, "logit_bias"}, {{{"logit_bias", {{"", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"abc", 1.0}}}}, "logit_bias"}, {{{"logit_bias", {{"-1", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"07", 1.0}}}}, "logit_bias"}, {{{"logit_bias", {{" 5", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"5 ", 1.0}}}}, "logit_bias"}, {{{"logit_bias", {{"5x", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"99999999999999999999999999999", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{std::to_string(vocab), 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"0", true}}}}, "logit_bias"},
        {{{"logit_bias", {{"0", 101.0}}}}, "logit_bias"}, {{{"logit_bias", {{"0", -101.0}}}}, "logit_bias"},
        {{{"logprobs", "yes"}}, "logprobs"},
        {{{"top_logprobs", 21}}, "top_logprobs"}, {{{"top_logprobs", -1}}, "top_logprobs"},
        {{{"top_logprobs", 1.5}}, "top_logprobs"},
        {{{"audio", {{"voice", "alloy"}}}}, "audio"},
        {{{"modalities", Json::array({"text", "audio"})}}, "modalities"},
        {{{"prediction", {{"type", "content"}, {"content", "x"}}}}, "prediction"},
        {{{"web_search_options", Json::object()}}, "web_search_options"},
        {{{"functions", Json::array()}}, "functions"}, {{{"function_call", "auto"}}, "function_call"},
        {{{"store", true}}, "store"},
        {{{"stream", false}, {"stream_options", {{"include_usage", true}}}}, "stream_options"},
        {{{"parallel_tool_calls", "no"}}, "parallel_tool_calls"},
        {{{"seed", 1.5}}, "seed"}, {{{"seed", true}}, "seed"}, {{{"seed", "42"}}, "seed"},
        {{{"max_tokens", 0}}, "max_tokens"}, {{{"max_tokens", -1}}, "max_tokens"},
        {{{"max_tokens", 1.5}}, "max_tokens"}, {{{"max_tokens", true}}, "max_tokens"},
        {{{"max_completion_tokens", 0}}, "max_completion_tokens"},
        {{{"max_completion_tokens", -1}}, "max_completion_tokens"},
        {{{"max_completion_tokens", 1.5}}, "max_completion_tokens"},
        {{{"max_completion_tokens", true}}, "max_completion_tokens"},
        {{{"stop", 123}}, "stop"}, {{{"stop", Json::array({123})}}, "stop"},
    };
    for (const auto& [patch, param] : bad_cases) {
        const Json err = post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-spec", "hi", patch), 400);
        check_openai_error(err, "invalid_request_error", 0, param);
    }

    (void)post_json(ts.cli, "/v1/chat/completions",
                    chat_req("qwen4-spec", "hi", {{"enable_thinking", false}, {"thinking_budget_tokens", 4}}));
    SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

    (void)post_json(ts.cli, "/v1/chat/completions",
                    chat_req("qwen4-spec", "hi", {{"max_completion_tokens", 8}, {"thinking_budget_tokens", 8}}));
    SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
    SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 7);
}

void test_tool_choice_and_parallel_tool_calls() {
    const text::ChatFormat qfmt = make_qwen4_chat_format();
    const Json tools = Json::parse(R"([
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}
    ])");
    TestServer qts(make_reply_cfg(
                       "qwen4-tc", qfmt,
                       "</think><tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
                       "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>"),
                   qfmt);
    const Json base = chat_req("qwen4-tc", "run", {{"tools", tools}});
    const int32_t think_close = *qfmt.tokenizer().token_id("</think>");
    const int32_t tool_open = *qfmt.tokenizer().token_id("<tool_call>");

    {
        Json r = base;
        r["tool_choice"] = "required";
        post_ok_checked(qts.cli, "/v1/chat/completions", r);
        const auto c = qts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close) && c->is_active());
        const int words = static_cast<int>((qfmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words) && bitmask_allows(mask, tool_open));
        SEPPIA_TEST_CHECK(c->try_accept(tool_open));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(
            *c, qfmt.tokenizer().encode("\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>", true)));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accepts_all(*c, qfmt.tokenizer().encode("\n<function=unknown>\n</function>\n</tool_call>", true)));
    }
    {
        Json r = base;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "bash"}}}};
        post_ok_checked(qts.cli, "/v1/chat/completions", r);
        const auto c = qts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close) && c->try_accept(tool_open));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(*c, qfmt.tokenizer().encode("\n<function=bash>\n</function>\n</tool_call>", true)));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accepts_all(*c, qfmt.tokenizer().encode("\n<function=read>\n</function>\n</tool_call>", true)));
    }
    {
        Json r = base;
        r["parallel_tool_calls"] = false;
        const Json body = post_json(qts.cli, "/v1/chat/completions", r);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_CHECK(body.at("choices")[0].at("message").at("content").is_null());
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").get<std::string>(), "read");

        r["stream"] = true;
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(qts.cli, "/v1/chat/completions", r.dump(), 200).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(chunks.back().at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        int max_tool_idx = -1;
        for (const Json& ch : chunks) {
            const Json& delta = ch.at("choices")[0].at("delta");
            if (delta.contains("tool_calls")) {
                for (const Json& tc : delta.at("tool_calls")) {
                    max_tool_idx = std::max(max_tool_idx, tc.at("index").get<int>());
                }
            }
        }
        SEPPIA_TEST_EQ(max_tool_idx, 0);
    }
    {
        (void)post_json(qts.cli, "/v1/chat/completions", base);
        const auto call_with_tools = qts.engine.calls().back();
        Json r_none = base;
        r_none["tool_choice"] = "none";
        const Json body_none = post_json(qts.cli, "/v1/chat/completions", r_none);
        const auto call_none = qts.engine.calls().back();
        SEPPIA_TEST_CHECK(call_none.sampling.constraint == nullptr);
        SEPPIA_TEST_CHECK(call_none.prompt_ids == call_with_tools.prompt_ids);
        SEPPIA_TEST_CHECK(!body_none.at("choices")[0].at("message").contains("tool_calls"));
        SEPPIA_TEST_EQ(body_none.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
    }
    for (const Json& bad : {
             Json{{"model", "qwen4-tc"}, {"messages", base.at("messages")}, {"tools", tools},
                  {"tool_choice", "required"}, {"response_format", {{"type", "json_object"}}}},
             Json{{"model", "qwen4-tc"}, {"messages", base.at("messages")}, {"tools", tools},
                  {"tool_choice", {{"type", "function"}, {"function", {{"name", "missing_fn"}}}}}},
             chat_req("qwen4-tc", "hi", {{"tool_choice", "required"}}),
             Json{{"model", "qwen4-tc"}, {"messages", base.at("messages")}, {"tools", tools}, {"tool_choice", "bogus"}},
         }) {
        post_error_checked(qts.cli, "/v1/chat/completions", bad.dump(), 400);
    }
    {
        serve::ServerOptions opts;
        opts.structured_outputs = false;
        TestServer ots(make_reply_cfg("qwen4-off", qfmt, ""), qfmt, opts);
        Json r = base;
        r["tool_choice"] = "required";
        post_error_checked(ots.cli, "/v1/chat/completions", r.dump(), 400);
    }
    {
        const text::ChatFormat ifmt = make_inkling2_test_format();
        std::string reply;
        reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_invoke_tool_json)
            .append(R"({"name":"read","args":{"path":"a"}})").append(models::inkling2::k_end_message)
            .append(models::inkling2::k_message_model).append(models::inkling2::k_content_invoke_tool_json)
            .append(R"({"name":"bash","args":{"cmd":"ls"}})").append(models::inkling2::k_end_message)
            .append(models::inkling2::k_end_sampling);
        TestServer its(make_reply_cfg("inkling-tc", ifmt, reply), ifmt);
        Json r = base;
        r["model"] = "inkling-tc";
        r["enable_thinking"] = false;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "read"}}}};
        r["parallel_tool_calls"] = false;
        const Json body = post_json(its.cli, "/v1/chat/completions", r);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        const auto c = its.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        SEPPIA_TEST_CHECK(accepts_all(
            *c, ifmt.tokenizer().encode(
                    std::string(models::inkling2::k_message_model) +
                        std::string(models::inkling2::k_content_invoke_tool_json) +
                        R"({"name":"read","args":{"path":"a"}})" +
                        std::string(models::inkling2::k_end_message) +
                        std::string(models::inkling2::k_end_sampling),
                    true)));
    }
}

void test_responses_and_anthropic_extensions() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("qwen4-multi", fmt, "think tokens here</think>{\"ok\":true}<|im_end|>"), fmt);

    {
        const Json req = {
            {"model", "qwen4-multi"}, {"input", "hello"}, {"temperature", 0.6}, {"top_p", 0.85},
            {"top_k", 16}, {"min_p", 0.1}, {"presence_penalty", 0.7}, {"frequency_penalty", 0.3},
            {"repeat_penalty", 1.2}, {"repeat_last_n", 32}, {"seed", 99},
            {"stop", Json::array({"STOP"})}, {"parallel_tool_calls", false},
        };
        const Json body = post_json(ts.cli, "/v1/responses", req);
        SEPPIA_TEST_CHECK(body.at("usage").at("input_tokens_details").contains("cached_tokens"));
        SEPPIA_TEST_CHECK(body.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
        const Sampling sp = ts.engine.calls().back().sampling;
        SEPPIA_TEST_NEAR(sp.min_p, 0.1f, 1e-5f);
        SEPPIA_TEST_NEAR(sp.presence_penalty, 0.7f, 1e-5f);
        SEPPIA_TEST_NEAR(sp.frequency_penalty, 0.3f, 1e-5f);
        SEPPIA_TEST_NEAR(sp.repeat_penalty, 1.2f, 1e-5f);
        SEPPIA_TEST_EQ(sp.repeat_last_n, 32);
        SEPPIA_TEST_CHECK(sp.seed == uint64_t{99});

        Json sreq = req;
        sreq["stream"] = true;
        const auto events = parse_named_sse(post_raw(ts.cli, "/v1/responses", sreq.dump(), 200).body);
        SEPPIA_TEST_CHECK(!events.empty() && events.back().event == "response.completed");
        const Json& u = events.back().data.at("response").at("usage");
        SEPPIA_TEST_CHECK(u.at("input_tokens_details").contains("cached_tokens"));
        SEPPIA_TEST_CHECK(u.at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
        const serve::Json robj = serve::responses_object_json(
            "id-r", 1, "m", text::Completion{"t", "ok", {}, "stop", std::nullopt, 5}, 40, 12, "completed", 15);
        SEPPIA_TEST_EQ(robj.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(), 15);
        SEPPIA_TEST_EQ(robj.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>(), 5);
    }
    {
        const Json req = chat_req("qwen4-multi", "hello", {
            {"max_tokens", 128},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 3}}},
            {"output_config", {{"format", {{"type", "json_schema"},
                {"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}}}}}}}},
            {"min_p", 0.08}, {"presence_penalty", 0.5}, {"seed", 77},
        });
        const Json body = post_json(ts.cli, "/v1/messages", req);
        SEPPIA_TEST_CHECK(body.at("usage").contains("cache_read_input_tokens"));
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);

        const int32_t tok_a = fmt.tokenizer().encode("a", false)[0];
        const int32_t think_close = *fmt.tokenizer().token_id("</think>");
        std::vector<int32_t> close_seq;
        if (!text::k_default_thinking_close_note.empty()) {
            close_seq = fmt.tokenizer().encode(
                "\n\n" + std::string(text::k_default_thinking_close_note), false);
        }
        close_seq.push_back(think_close);
        const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);

        SEPPIA_TEST_CHECK(!c->is_active() && c->try_accept(tok_a) && c->try_accept(tok_a));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(c->try_accept(tok_a) && c->is_active() && c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bitmask_allows(mask, close_seq[0]) && !bitmask_allows(mask, tok_a) &&
                          !c->try_accept(tok_a));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!c->is_active() && c->try_accept(tok_a) && c->is_active());
        SEPPIA_TEST_CHECK(accepts_all(*c, close_seq) && c->is_active());
        SEPPIA_TEST_CHECK(accepts_all(*c, fmt.tokenizer().encode("{\"ok\":true}<|im_end|>", true)));

        Json sreq = req;
        sreq["stream"] = true;
        bool saw_cache = false;
        for (const auto& ev : parse_named_sse(post_raw(ts.cli, "/v1/messages", sreq.dump(), 200).body)) {
            if (ev.event == "message_delta" && ev.data.at("usage").contains("cache_read_input_tokens")) {
                saw_cache = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_cache);

        for (const Json& bad_val : {Json(0), Json(-5), Json(1.5), Json("10")}) {
            Json bad_bt = req;
            bad_bt["thinking"] = {{"type", "enabled"}, {"budget_tokens", bad_val}};
            post_error_checked(ts.cli, "/v1/messages", bad_bt.dump(), 400);
        }
        Json huge_bt = req;
        huge_bt["thinking"] = {{"type", "enabled"}, {"budget_tokens", 1e30}};
        post_ok_checked(ts.cli, "/v1/messages", huge_bt);
    }
    {
        TestServer tts(make_reply_cfg(
                           "qwen4-anth-tc", fmt,
                           "</think><tool_call>\n<function=f1>\n</function>\n</tool_call>"
                           "<tool_call>\n<function=f2>\n</function>\n</tool_call><|im_end|>"),
                       fmt);
        const Json req = chat_req("qwen4-anth-tc", "call", {
            {"max_tokens", 64},
            {"tools", Json::array({{{"name", "f1"}, {"input_schema", {{"type", "object"}}}},
                                   {{"name", "f2"}, {"input_schema", {{"type", "object"}}}}})},
            {"tool_choice", {{"type", "auto"}, {"disable_parallel_tool_use", true}}},
        });
        const Json body = post_json(tts.cli, "/v1/messages", req);
        int tool_use_count = 0;
        for (const Json& blk : body.at("content")) {
            if (blk.at("type") == "tool_use") ++tool_use_count;
        }
        SEPPIA_TEST_EQ(tool_use_count, 1);
        SEPPIA_TEST_EQ(body.at("stop_reason").get<std::string>(), "tool_use");
    }
}

void test_cors_preflight_with_api_key() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        serve::ServerOptions opts;
        opts.api_key = "secret-key";
        opts.cors_origin = "*";
        TestServer ts(make_reply_cfg("cors-test", fmt, ""), fmt, opts);
        const auto pre = ts.cli.Options("/v1/chat/completions");
        SEPPIA_TEST_CHECK(pre != nullptr && pre->status == 204);
        SEPPIA_TEST_EQ(pre->get_header_value("Access-Control-Allow-Origin"), std::string("*"));
        SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Methods").find("OPTIONS") != std::string::npos);
        SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Headers").find("Authorization") != std::string::npos);
        const auto get = get_raw(ts.cli, "/v1/models", 200, {{"Authorization", "Bearer secret-key"}});
        SEPPIA_TEST_EQ(get.get_header_value("Access-Control-Allow-Origin"), std::string("*"));
    }
    {
        serve::ServerOptions off_opts;
        off_opts.cors_origin = "";
        TestServer ots(make_reply_cfg("cors-off", fmt, ""), fmt, off_opts);
        const auto off_pre = ots.cli.Options("/v1/chat/completions");
        SEPPIA_TEST_CHECK(off_pre != nullptr && off_pre->status == 405);
    }
    {
        ContractEngine eng(ContractConfig{});
        auto router = make_single_model_router(eng, fmt);
        for (const std::string& bad : {std::string("*\r\nX-Injected: 1"), std::string("https://a\nb"),
                                       std::string("https://a") + '\0' + "b"}) {
            serve::ServerOptions bad_opts;
            bad_opts.cors_origin = bad;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad_opts), std::invalid_argument);
        }
    }
}

void test_stop_length_errors_and_response_format() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    serve::ServerOptions opts;
    opts.api_key = "k-secret";
    TestServer ts(make_reply_cfg("qwen4-contract", fmt, "</think>alpha beta END gamma delta epsilon<|im_end|>"),
                  fmt, opts);
    const httplib::Headers auth{{"Authorization", "Bearer k-secret"}};

    for (const Json& stop_val : {Json("END"), Json::array({"ZZZ", "END"})}) {
        const Json req = chat_req("qwen4-contract", "go", {{"stop", stop_val}});
        const Json body = post_json(ts.cli, "/v1/chat/completions", req, 200, auth);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("content").get<std::string>(), "alpha beta");

        Json sreq = req;
        sreq["stream"] = true;
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200, auth).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        std::string streamed;
        for (const Json& ch : chunks) {
            const Json& delta = ch.at("choices")[0].at("delta");
            if (delta.contains("content") && delta.at("content").is_string()) {
                streamed += delta.at("content").get<std::string>();
            }
        }
        SEPPIA_TEST_EQ(streamed, "alpha beta");
        SEPPIA_TEST_EQ(chunks.back().at("choices")[0].at("finish_reason").get<std::string>(), "stop");
    }

    for (const char* cap_key : {"max_completion_tokens", "max_tokens"}) {
        const Json req = chat_req("qwen4-contract", "go", {{cap_key, 2}});
        SEPPIA_TEST_EQ(post_json(ts.cli, "/v1/chat/completions", req, 200, auth)
                           .at("choices")[0].at("finish_reason").get<std::string>(),
                       "length");
        Json sreq = req;
        sreq["stream"] = true;
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200, auth).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(chunks.back().at("choices")[0].at("finish_reason").get<std::string>(), "length");
    }

    for (const std::string& raw : {
             Json{{"model", "qwen4-contract"}, {"messages", Json::array()}}.dump(),
             Json{{"model", "qwen4-contract"}}.dump(),
             Json{{"model", "qwen4-contract"}, {"messages", "not-an-array"}}.dump(),
             std::string("{not json"),
         }) {
        check_openai_error(Json::parse(post_raw(ts.cli, "/v1/chat/completions", raw, 400, auth).body),
                           "invalid_request_error", 400);
    }
    check_openai_error(get_json(ts.cli, "/v1/does-not-exist", 404, auth), "not_found_error", 404);
    check_openai_error(Json::parse(post_raw(ts.cli, "/v1/does-not-exist", "{}", 404, auth).body), "not_found_error", 404);
    check_openai_error(get_json(ts.cli, "/v1/models", 401), "authentication_error", 401);
    check_openai_error(
        Json::parse(post_raw(ts.cli, "/v1/chat/completions", "{}", 401, {{"Authorization", "Bearer wrong"}}).body),
        "authentication_error", 401);

    const int32_t think_close = *fmt.tokenizer().token_id("</think>");
    {
        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-contract", "json", {{"response_format", {{"type", "text"}}}}), auth);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);
    }
    {
        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-contract", "json", {{"response_format", {{"type", "json_object"}}}}), auth);
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(*c, fmt.tokenizer().encode(R"({"k":1}<|im_end|>)", true)));
        c->rollback_to(mark);
        const auto bad_toks = fmt.tokenizer().encode("plain text", false);
        SEPPIA_TEST_CHECK(!bad_toks.empty() && !c->try_accept(bad_toks[0]));
    }
    {
        const Json rf = {
            {"type", "json_schema"},
            {"json_schema", {{"name", "ans"}, {"strict", true},
                {"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}},
                            {"required", Json::array({"ok"})}, {"additionalProperties", false}}}}},
        };
        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-contract", "json", {{"response_format", rf}}), auth);
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(*c, fmt.tokenizer().encode(R"({"ok":true}<|im_end|>)", true)));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accepts_all(*c, fmt.tokenizer().encode(R"({"ok":123}<|im_end|>)", true)));
    }
    for (const Json& bad_rf : {
             Json("json_object"), Json{{"type", "xml"}},
             Json{{"type", "json_schema"}, {"json_schema", {{"name", "missing_schema"}}}},
         }) {
        check_openai_error(post_json(ts.cli, "/v1/chat/completions",
                                     chat_req("qwen4-contract", "json", {{"response_format", bad_rf}}), 400, auth),
                           "invalid_request_error", 400, "response_format");
    }
    {
        serve::ServerOptions off_opts;
        off_opts.structured_outputs = false;
        TestServer ots(make_reply_cfg("qwen4-so-off", fmt, ""), fmt, off_opts);
        for (const Json& rf : {
                 Json{{"type", "json_object"}},
                 Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", {{"type", "object"}}}}}},
             }) {
            check_openai_error(post_json(ots.cli, "/v1/chat/completions",
                                         chat_req("qwen4-so-off", "json", {{"response_format", rf}}), 400),
                               "invalid_request_error", 400, "response_format");
        }
    }
}

void test_chat_completions_timings() {
    {
        GenerateStats st{};
        st.prompt_tokens = 250; st.reused_tokens = 200; st.generated_tokens = 21;
        st.prefill_s = 0.05; st.decode_s = 0.2;
        const serve::Json t = serve::timings_json(st);
        SEPPIA_TEST_EQ(t.at("cache_n").get<int>(), 200);
        SEPPIA_TEST_EQ(t.at("prompt_n").get<int>(), 50);
        SEPPIA_TEST_NEAR(t.at("prompt_ms").get<double>(), 50.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("prompt_per_token_ms").get<double>(), 1.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("prompt_per_second").get<double>(), 1000.0, 1e-6);
        SEPPIA_TEST_EQ(t.at("predicted_n").get<int>(), 21);
        SEPPIA_TEST_NEAR(t.at("predicted_ms").get<double>(), 200.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("predicted_per_token_ms").get<double>(), 10.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("predicted_per_second").get<double>(), 100.0, 1e-6);
        SEPPIA_TEST_CHECK(!t.contains("spec_rounds") && !t.contains("draft_n_accepted"));
    }
    {
        GenerateStats st{};
        st.prompt_tokens = 10; st.reused_tokens = 99; st.generated_tokens = 1;
        st.prefill_s = 0.0; st.decode_s = 0.02; st.spec_rounds = 4; st.spec_accepted_tokens = 11;
        const serve::Json t = serve::timings_json(st);
        SEPPIA_TEST_EQ(t.at("cache_n").get<int>(), 10);
        SEPPIA_TEST_EQ(t.at("prompt_n").get<int>(), 0);
        SEPPIA_TEST_NEAR(t.at("prompt_ms").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_NEAR(t.at("prompt_per_token_ms").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_NEAR(t.at("prompt_per_second").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_EQ(t.at("predicted_n").get<int>(), 1);
        SEPPIA_TEST_NEAR(t.at("predicted_per_second").get<double>(), 50.0, 1e-6);
        SEPPIA_TEST_EQ(t.at("spec_rounds").get<int>(), 4);
        SEPPIA_TEST_EQ(t.at("draft_n_accepted").get<int>(), 11);
    }
    {
        const serve::Json t = serve::timings_json(GenerateStats{});
        SEPPIA_TEST_NEAR(t.at("prompt_per_second").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_NEAR(t.at("predicted_per_second").get<double>(), 0.0, 1e-9);
    }

    const text::ChatFormat fmt = make_qwen4_chat_format();
    ContractConfig cfg = make_reply_cfg("qwen4-timings", fmt, "</think>one two three four<|im_end|>");
    cfg.token_delay_s = 0.002;
    TestServer ts(std::move(cfg), fmt);

    const Json b1 = post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-timings", "hello"));
    SEPPIA_TEST_CHECK(!b1.contains("timings"));
    SEPPIA_TEST_CHECK(!b1.at("choices")[0].at("message").contains("reasoning_content"));

    const Json req_su = {
        {"model", "qwen4-timings"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hello"}},
                                  {{"role", "assistant"}, {"content", "one two three four"}},
                                  {{"role", "user"}, {"content", "again"}}})},
        {"stream", true}, {"stream_options", {{"include_usage", true}}},
    };
    bool saw_done = false;
    const auto chunks1 = parse_openai_sse_chunks(
        post_raw(ts.cli, "/v1/chat/completions", req_su.dump(), 200).body, saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks1.size() >= 3);
    for (const Json& ch : chunks1) {
        SEPPIA_TEST_CHECK(!ch.contains("timings"));
        SEPPIA_TEST_CHECK(!ch.contains("x_completion_tokens"));
    }
    const Json& last1 = chunks1.back();
    SEPPIA_TEST_CHECK(last1.at("choices").empty() && last1.contains("usage"));

    const auto chunks2 = parse_openai_sse_chunks(
        post_raw(ts.cli, "/v1/chat/completions",
                 chat_req("qwen4-timings", "plain stream", {{"stream", true}}).dump(), 200).body,
        saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks2.size() >= 2);
    for (const Json& ch : chunks2) {
        SEPPIA_TEST_CHECK(!ch.contains("timings"));
        SEPPIA_TEST_CHECK(!ch.contains("x_completion_tokens"));
    }
    const Json& last2 = chunks2.back();
    SEPPIA_TEST_EQ(last2.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
}

void test_anthropic_branch_checkpoint_split() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("qwen4-branch", fmt, "</think>ok<|im_end|>"), fmt);

    const Json tools = Json::array({{{"name", "read_file"}, {"description", "Read file"},
        {"input_schema", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}},
                          {"required", Json::array({"path"})}}}}});
    const Json tool_res = {{"type", "tool_result"}, {"tool_use_id", "toolu_01"}, {"content", "body"}};
    const Json base = {
        {"model", "qwen4-branch"}, {"max_tokens", 8}, {"system", "You are a coding agent."}, {"tools", tools},
        {"messages", Json::array({
            {{"role", "user"}, {"content", "Summarize notes.txt"}},
            {{"role", "assistant"}, {"content", Json::array({{{"type", "tool_use"}, {"id", "toolu_01"},
                                                              {"name", "read_file"}, {"input", {{"path", "notes.txt"}}}}})}},
        })},
    };
    Json req_a = base;
    req_a["messages"].push_back({{"role", "user"}, {"content", Json::array({tool_res})}});
    Json req_s = base;
    req_s["messages"].push_back({{"role", "user"},
                                 {"content", Json::array({tool_res, {{"type", "text"}, {"text", "Describe your action."}}})}});
    post_ok_checked(ts.cli, "/v1/messages", req_a);
    post_ok_checked(ts.cli, "/v1/messages", req_s);

    const auto calls = ts.engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
    const auto& ca = calls[0];
    const auto& cs = calls[1];
    SEPPIA_TEST_EQ(ca.checkpoint_split_count, 2);
    SEPPIA_TEST_CHECK(ca.checkpoint_splits[0] > 0 &&
                      ca.checkpoint_splits[0] < ca.checkpoint_splits[1] &&
                      static_cast<std::size_t>(ca.checkpoint_splits[1]) < ca.prompt_ids.size() &&
                      static_cast<std::size_t>(ca.checkpoint_splits[1]) < cs.prompt_ids.size());
    SEPPIA_TEST_CHECK(std::equal(ca.prompt_ids.begin(),
                                 ca.prompt_ids.begin() + static_cast<std::ptrdiff_t>(ca.checkpoint_splits[1]),
                                 cs.prompt_ids.begin()));
}

void test_multi_turn_prior_turn_checkpoint_split() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("qwen4-multiturn", fmt, "</think>ok<|im_end|>"), fmt);

    const Json shared_history = Json::array({
        {{"role", "system"}, {"content", "You are a precise assistant for multi-turn caching."}},
        {{"role", "user"}, {"content", "First turn context with enough tokens to form a stable prefix."}},
        {{"role", "assistant"}, {"content", "Understood, ready for the follow-up turn."}},
    });
    Json req_a = {{"model", "qwen4-multiturn"}, {"max_tokens", 8}, {"messages", shared_history}};
    req_a["messages"].push_back({{"role", "user"}, {"content", "Please reply OK."}});
    Json req_b = {{"model", "qwen4-multiturn"}, {"max_tokens", 8}, {"messages", shared_history}};
    req_b["messages"].push_back({{"role", "user"}, {"content", "Please reply DONE."}});

    post_ok_checked(ts.cli, "/v1/chat/completions", req_a);
    post_ok_checked(ts.cli, "/v1/chat/completions", req_b);

    const auto calls = ts.engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
    const auto& ca = calls[0];
    const auto& cb = calls[1];
    SEPPIA_TEST_EQ(ca.checkpoint_split_count, 2);
    SEPPIA_TEST_EQ(cb.checkpoint_split_count, 2);
    SEPPIA_TEST_EQ(ca.checkpoint_splits[0], cb.checkpoint_splits[0]);
    SEPPIA_TEST_CHECK(ca.checkpoint_splits[0] > 0 &&
                      ca.checkpoint_splits[0] < ca.checkpoint_splits[1] &&
                      static_cast<std::size_t>(ca.checkpoint_splits[1]) < ca.prompt_ids.size());
    SEPPIA_TEST_CHECK(std::equal(ca.prompt_ids.begin(),
                                 ca.prompt_ids.begin() + static_cast<std::ptrdiff_t>(ca.checkpoint_splits[0]),
                                 cb.prompt_ids.begin()));
}

void test_single_turn_prefix_extension_checkpoint_split_all_mod16() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("qwen4-prefix-ext", fmt, "</think>ok<|im_end|>"), fmt);

    std::string base = "Analyze this repeating telemetry block for prefix caching:";
    for (int i = 0; i < 40; ++i) base += " metric" + std::to_string(i) + "=42";

    for (int pad = 0; pad < 16; ++pad) {
        const std::string p1 = base + std::string(static_cast<std::size_t>(pad), 'x') + " end";
        const std::string p2 = p1 + "\nConfirm again concisely.";
        const std::size_t before = ts.engine.calls().size();
        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-prefix-ext", p1));
        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-prefix-ext", p2));
        const auto calls = ts.engine.calls();
        SEPPIA_TEST_EQ(calls.size(), before + 2);
        const auto& c1 = calls[before];
        const auto& c2 = calls[before + 1];
        SEPPIA_TEST_CHECK(c1.checkpoint_split_count >= 1);
        const int aligned = (c1.checkpoint_splits[0] / 16) * 16;
        SEPPIA_TEST_CHECK(aligned >= 16);
        SEPPIA_TEST_CHECK(static_cast<std::size_t>(aligned) < c1.prompt_ids.size());
        SEPPIA_TEST_CHECK(static_cast<std::size_t>(aligned) < c2.prompt_ids.size());
        SEPPIA_TEST_CHECK(std::equal(c1.prompt_ids.begin(),
                                     c1.prompt_ids.begin() + static_cast<std::ptrdiff_t>(aligned),
                                     c2.prompt_ids.begin()));
    }
}

void test_context_length_exceeded_message() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("ctx-err", fmt, "", 256), fmt);
    const Json err = post_json(ts.cli, "/v1/chat/completions", chat_req("ctx-err", std::string(1200, 'a')), 400);
    const std::string msg = err.at("error").at("message").get<std::string>();
    SEPPIA_TEST_CHECK(msg.find("maximum context length") != std::string::npos);
    SEPPIA_TEST_CHECK(msg.find("context_length_exceeded") != std::string::npos);
}

void test_logprobs_suite() {
    const text::ChatFormat fmt = make_qwen4_chat_format();

    {
        TestServer ts(make_reply_cfg("qwen4-lp", fmt, "hello world"), fmt);
        const Json b1 = post_json(ts.cli, "/v1/chat/completions",
                                  chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", true}}));
        const Json& lp = b1.at("choices")[0].at("logprobs");
        SEPPIA_TEST_CHECK(!lp.is_null() && lp.at("content").is_array() && !lp.at("content").empty());
        const Json& first = lp.at("content")[0];
        SEPPIA_TEST_CHECK(first.at("logprob").is_number() && first.at("token").is_string() &&
                          first.at("bytes").is_array() && first.at("top_logprobs").is_array());

        const Json b2 = post_json(ts.cli, "/v1/chat/completions",
                                  chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", true}, {"top_logprobs", 3}}));
        const Json& tops = b2.at("choices")[0].at("logprobs").at("content")[0].at("top_logprobs");
        SEPPIA_TEST_CHECK(tops.is_array() && tops.size() <= 3);
        for (const Json& t : tops) {
            SEPPIA_TEST_CHECK(t.at("token").is_string() && t.at("logprob").is_number() && t.at("bytes").is_array());
        }

        const Json b3 = post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-lp", "hi", {{"max_tokens", 4}}));
        SEPPIA_TEST_CHECK(b3.at("choices")[0].at("logprobs").is_null());

        const Json stream_lp = collect_stream_logprobs(
            post_raw(ts.cli, "/v1/chat/completions",
                     chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"stream", true}, {"logprobs", true}}).dump(), 200)
                .body);
        SEPPIA_TEST_CHECK(!stream_lp.empty());

        for (bool stream_out : {false, true}) {
            for (const Json& extra : {
                     Json{{"max_tokens", 4}, {"logprobs", true}, {"top_logprobs", 0}},
                     Json{{"max_tokens", 4}, {"logprobs", true}},
                 }) {
                Json r = chat_req("qwen4-lp", "hi", extra);
                if (stream_out) r["stream"] = true;
                const std::string raw = post_raw(ts.cli, "/v1/chat/completions", r.dump(), 200).body;
                const Json content = stream_out ? collect_stream_logprobs(raw)
                                                : Json::parse(raw).at("choices")[0].at("logprobs").at("content");
                SEPPIA_TEST_CHECK(!content.empty());
                for (const Json& entry : content) {
                    SEPPIA_TEST_CHECK(entry.at("top_logprobs").empty() && entry.at("logprob").is_number());
                }
            }
        }

        const std::vector<std::pair<Json, const char*>> bad_lp = {
            {{{"top_logprobs", 5}}, "top_logprobs"},
            {{{"top_logprobs", 0}}, "top_logprobs"},
            {{{"logprobs", false}, {"top_logprobs", 5}}, "top_logprobs"},
            {{{"logprobs", false}, {"top_logprobs", 0}}, "top_logprobs"},
            {{{"top_logprobs", 1.5}}, "top_logprobs"},
            {{{"top_logprobs", true}}, "top_logprobs"},
            {{{"top_logprobs", -1}}, "top_logprobs"},
            {{{"top_logprobs", 21}}, "top_logprobs"},
            {{{"logprobs", "true"}}, "logprobs"},
        };
        for (const auto& [patch, param] : bad_lp) {
            check_openai_error(post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-lp", "hi", patch), 400),
                               "invalid_request_error", 0, param);
        }
        const Json null_ok = post_json(
            ts.cli, "/v1/chat/completions",
            chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", nullptr}, {"top_logprobs", nullptr}}));
        SEPPIA_TEST_CHECK(null_ok.at("choices")[0].at("logprobs").is_null());

        ts.engine.set_supports_logprobs(false);
        const Json no_err = post_json(ts.cli, "/v1/chat/completions",
                                      chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", true}}), 400);
        SEPPIA_TEST_EQ(no_err.at("error").at("param").get<std::string>(), "logprobs");
        SEPPIA_TEST_CHECK(no_err.at("error").at("message").get<std::string>().find("not supported") != std::string::npos);
    }

    {
        int32_t bad_token = -1;
        for (std::size_t id = 0; id < fmt.tokenizer().vocab_size(); ++id) {
            const std::string_view raw = fmt.tokenizer().token_bytes_view(static_cast<int32_t>(id));
            if (!raw.empty() && text::unicode::utf8_lossy(raw) != std::string(raw)) {
                bad_token = static_cast<int32_t>(id);
                break;
            }
        }
        SEPPIA_TEST_CHECK(bad_token >= 0);
        const std::string raw_bytes(fmt.tokenizer().token_bytes_view(bad_token));
        ContractConfig cfg = make_reply_cfg("qwen4-lpbytes", fmt, "");
        cfg.responder = [&](const Prompt&) {
            auto ids = fmt.tokenizer().encode("hello", true);
            ids.push_back(bad_token);
            return ids;
        };
        TestServer ts(std::move(cfg), fmt);
        const Json content =
            post_json(ts.cli, "/v1/chat/completions",
                      chat_req("qwen4-lpbytes", "hi", {{"max_tokens", 8}, {"logprobs", true}, {"top_logprobs", 2}}))
                .at("choices")[0].at("logprobs").at("content");
        SEPPIA_TEST_CHECK(!content.empty());
        const Json& last = content.back();
        SEPPIA_TEST_CHECK(last.at("token") == text::unicode::utf8_lossy(raw_bytes));
        SEPPIA_TEST_CHECK(last.at("token").get<std::string>().find("\uFFFD") != std::string::npos);
        Json expect_bytes = Json::array();
        for (char c : raw_bytes) expect_bytes.push_back(static_cast<int>(static_cast<unsigned char>(c)));
        SEPPIA_TEST_EQ(last.at("bytes").dump(), expect_bytes.dump());
    }

    {
        ContractConfig cfg = make_reply_cfg("qwen4-lperr", fmt, "");
        cfg.responder = [](const Prompt&) -> std::vector<int32_t> {
            throw std::runtime_error("capture init failed");
        };
        TestServer ts(std::move(cfg), fmt);
        const Json err = post_json(ts.cli, "/v1/chat/completions",
                                   chat_req("qwen4-lperr", "hi", {{"max_tokens", 4}, {"logprobs", true}}), 500);
        SEPPIA_TEST_CHECK(err.at("error").at("message").get<std::string>().find("capture init failed") != std::string::npos);
    }

    {
        const auto stop_ids = fmt.stop_ids();
        SEPPIA_TEST_CHECK(!stop_ids.empty());
        ContractConfig cfg = make_reply_cfg("qwen4-lpstop", fmt, "");
        cfg.responder = [&](const Prompt&) {
            auto ids = fmt.tokenizer().encode("hello world", true);
            ids.push_back(stop_ids.front());
            ids.push_back(fmt.tokenizer().encode("extra", true).front());
            return ids;
        };
        TestServer ts(std::move(cfg), fmt);
        const Json base = chat_req("qwen4-lpstop", "hi", {{"max_tokens", 8}, {"logprobs", true}, {"top_logprobs", 2}});
        const Json content_ns = post_json(ts.cli, "/v1/chat/completions", base).at("choices")[0].at("logprobs").at("content");
        Json sreq = base;
        sreq["stream"] = true;
        const Json content_st =
            collect_stream_logprobs(post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200).body);
        SEPPIA_TEST_EQ(content_st.size(), content_ns.size());
        for (std::size_t i = 0; i < content_ns.size(); ++i) SEPPIA_TEST_EQ(content_st[i].dump(), content_ns[i].dump());
        for (const Json& entry : content_ns) SEPPIA_TEST_CHECK(entry.at("token").get<std::string>() != "</think>");
    }

    {
        const auto alpha = fmt.tokenizer().encode("alpha", true);
        SEPPIA_TEST_CHECK(!alpha.empty());
        std::vector<int32_t> sampled;
        ContractConfig cfg = make_reply_cfg("qwen4-lp-sampled", fmt, "");
        cfg.responder = [&](const Prompt&) {
            sampled = fmt.tokenizer().encode("hello world", true);
            return sampled;
        };
        cfg.logprob_fn = [alpha](int32_t tok, int top_k) {
            TokenLogprob row;
            row.token_id = tok;
            row.logprob = -1.50f;
            if (top_k > 0) row.top.push_back(TokenLogprob::Alt{alpha.front(), -0.10f});
            return row;
        };
        TestServer ts(std::move(cfg), fmt);
        const Json base = chat_req("qwen4-lp-sampled", "hi", {{"max_tokens", 4}, {"logprobs", true}, {"top_logprobs", 1}});
        for (bool stream_out : {false, true}) {
            sampled.clear();
            Json req = base;
            if (stream_out) req["stream"] = true;
            const std::string raw = post_raw(ts.cli, "/v1/chat/completions", req.dump(), 200).body;
            Json content;
            if (!stream_out) {
                const Json body = Json::parse(raw);
                SEPPIA_TEST_CHECK(body.at("choices")[0].at("message").contains("content"));
                content = body.at("choices")[0].at("logprobs").at("content");
            } else {
                content = collect_stream_logprobs(raw);
            }
            SEPPIA_TEST_CHECK(sampled.size() >= 4);
            SEPPIA_TEST_EQ(content.size(), std::size_t{4});
            const std::string alpha_tok = text::unicode::utf8_lossy(fmt.tokenizer().token_bytes_view(alpha.front()));
            for (std::size_t i = 0; i < content.size(); ++i) {
                SEPPIA_TEST_EQ(content[i].at("token"),
                               text::unicode::utf8_lossy(fmt.tokenizer().token_bytes_view(sampled[i])));
                SEPPIA_TEST_NEAR(content[i].at("logprob").get<float>(), -1.50f, 1e-4f);
                SEPPIA_TEST_EQ(content[i].at("top_logprobs").size(), std::size_t{1});
                const Json& top = content[i].at("top_logprobs")[0];
                SEPPIA_TEST_EQ(top.at("token"), alpha_tok);
                SEPPIA_TEST_CHECK(top.at("token") != content[i].at("token"));
                SEPPIA_TEST_NEAR(top.at("logprob").get<float>(), -0.10f, 1e-4f);
                SEPPIA_TEST_CHECK(top.at("logprob") > content[i].at("logprob"));
            }
        }
    }
}

class ConstraintDrivingEngine final : public Engine {
  public:
    ConstraintDrivingEngine(const text::ChatFormat& fmt, bool rollback_before_commit, bool commit_loop)
        : fmt_(fmt), rollback_before_commit_(rollback_before_commit), commit_loop_(commit_loop) {}

    std::string_view model_id() const noexcept override { return "qwen4-loop-drive"; }
    int max_ctx_tokens() const noexcept override { return 8192; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override { return {}; }

    std::string last_warnings() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_warnings_;
    }

    GenerateStats generate(const Prompt& prompt, int, const Sampling& sampling, std::span<const int32_t>,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
                           const std::function<void(int, int)>&,
                           const std::function<void(std::span<const TokenLogprob>)>&,
                           const std::function<void(int, int)>&) override {
        perf::state().reset_request();
        const text::Tokenizer& tok = fmt_.tokenizer();
        const int32_t think_close = *tok.token_id("</think>");
        const int32_t im_end = *tok.token_id("<|im_end|>");
        std::vector<int32_t> pool;
        for (int32_t id = 0; id < static_cast<int32_t>(tok.vocab_size()) && pool.size() < 16; ++id) {
            if (!tok.is_special(id) && !tok.is_added(id)) pool.push_back(id);
        }
        std::vector<int32_t> out;
        if (sampling.constraint != nullptr) {
            TokenConstraint& c = *sampling.constraint;
            auto push = [&](int32_t id) { SEPPIA_TEST_CHECK(c.try_accept(id)); out.push_back(id); };
            std::vector<int32_t> close_seq =
                tok.encode("\n\n" + std::string(text::k_default_thinking_loop_note), false);
            close_seq.push_back(think_close);
            for (int i = 0; i < 8; ++i) push(pool[static_cast<std::size_t>(i)]);
            for (int i = 0; i < 7; ++i) push(pool[static_cast<std::size_t>(i)]);
            if (rollback_before_commit_) {
                const int mark = c.checkpoint();
                SEPPIA_TEST_CHECK(c.try_accept(pool[7]));
                for (int32_t id : close_seq) SEPPIA_TEST_CHECK(c.try_accept(id));
                c.rollback_to(mark);
            }
            push(commit_loop_ ? pool[7] : pool[12]);
            if (commit_loop_) {
                for (int32_t id : close_seq) push(id);
            } else {
                push(think_close);
            }
            for (int32_t id : tok.encode("done", false)) push(id);
            out.push_back(im_end);
        } else {
            out = tok.encode("</think>done<|im_end|>", true);
        }
        if (on_tokens) (void)on_tokens(out);
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_warnings_ = perf::state().format_warnings();
        }
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        st.generated_tokens = static_cast<int>(out.size());
        return st;
    }

  private:
    const text::ChatFormat& fmt_;
    bool rollback_before_commit_ = false;
    bool commit_loop_ = false;
    mutable std::mutex mu_;
    std::string last_warnings_;
};

void test_thinking_answer_reserve_and_loop_guard() {
    struct BudgetCase {
        int max_tok;
        std::optional<int> req;
        int reserve;
        bool has_tools;
        int expect;
    };
    for (const BudgetCase& tc : {
             BudgetCase{0, std::nullopt, 512, false, 0},
             {1, std::nullopt, 512, false, 0},
             {2, std::nullopt, 512, false, 0},
             {7, std::nullopt, 512, false, 0},
             {8, std::nullopt, 512, false, 4},
             {16, std::nullopt, 512, false, 8},
             {32, std::nullopt, 512, false, 16},
             {64, std::nullopt, 512, false, 32},
             {128, std::nullopt, 512, false, 64},
             {256, std::nullopt, 512, false, 171},
             {512, std::nullopt, 512, false, 342},
             {600, std::nullopt, 512, false, 400},
             {1024, std::nullopt, 256, false, 768},
             {1024, std::nullopt, 512, false, 683},
             {2048, std::nullopt, 512, false, 1536},
             {2048, std::nullopt, 0, false, 0},
             {3072, std::nullopt, 512, false, 2560},
             {4096, std::nullopt, 512, false, 3584},
             {4096, std::nullopt, 2000, false, 2731},
             {4096, std::nullopt, 0, false, 0},
             {256, 100, 512, false, 100},
             {256, 256, 512, false, 171},
             {256, 500, 512, false, 171},
             {256, 0, 512, false, 0},
             {256, -4, 512, false, 0},
             {0, std::nullopt, 512, true, 0},
             {7, std::nullopt, 512, true, 0},
             {8, std::nullopt, 512, true, 4},
             {16, std::nullopt, 512, true, 8},
             {64, std::nullopt, 512, true, 32},
             {256, std::nullopt, 512, true, 171},
             {512, std::nullopt, 512, true, 342},
             {1024, std::nullopt, 512, true, 683},
             {1536, std::nullopt, 512, true, 1024},
             {2048, std::nullopt, 512, true, 1366},
             {3072, std::nullopt, 512, true, 2048},
             {4096, std::nullopt, 512, true, 3072},
             {8192, std::nullopt, 512, true, 7168},
             {4096, std::nullopt, 2000, true, 2731},
             {6000, std::nullopt, 2000, true, 4000},
             {3072, std::nullopt, 0, true, 0},
             {3072, 2800, 512, true, 2800},
             {3072, 3072, 512, true, 2048},
             {3072, 0, 512, true, 0},
         }) {
        SEPPIA_TEST_EQ(
            serve::effective_thinking_budget(tc.max_tok, tc.req, tc.reserve, tc.has_tools),
            tc.expect);
        if (!tc.has_tools) {
            SEPPIA_TEST_EQ(serve::effective_thinking_budget(tc.max_tok, tc.req, tc.reserve),
                           tc.expect);
        }
    }

    {
        struct CapCase {
            int max_tok;
            std::optional<int> req;
            int reserve;
            bool has_tools;
            int max_think;
            int expect;
        };
        for (const CapCase& tc : {
                 CapCase{4096, std::nullopt, 512, false, 1536, 1536},
                 {32768, std::nullopt, 512, false, 1536, 1536},
                 {32768, std::nullopt, 0, false, 1536, 1536},
                 {256, std::nullopt, 512, false, 1536, 171},
                 {256, std::nullopt, 512, false, 100, 100},
                 {256, std::nullopt, 0, false, 256, 0},
                 {256, std::nullopt, 0, false, 500, 0},
                 {256, std::nullopt, 0, false, 100, 100},
                 {4, std::nullopt, 512, false, 2, 2},
                 {4096, 3000, 512, false, 1536, 3000},
                 {4096, 5000, 512, false, 1536, 3584},
                 {3072, std::nullopt, 512, true, 2500, 2048},
                 {3072, std::nullopt, 512, true, 1024, 1024},
                 {256, std::nullopt, 512, true, 1536, 171},
                 {8, std::nullopt, 512, false, 100, 4},
                 {8, std::nullopt, 512, false, 2, 2},
                 {0, std::nullopt, 512, false, 100, 0},
                 {-5, std::nullopt, 512, false, 100, 0},
             }) {
            SEPPIA_TEST_EQ(serve::effective_thinking_budget(
                               tc.max_tok, tc.req, tc.reserve, tc.has_tools, tc.max_think),
                           tc.expect);
        }

        SEPPIA_TEST_EQ(serve::normalize_default_effort(""), std::string());
        SEPPIA_TEST_EQ(serve::normalize_default_effort("OFF"), std::string("none"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort(" none "), std::string("none"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("Low"), std::string("low"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("medium"), std::string("medium"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("HIGH"), std::string("high"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("xhigh"), std::string("xhigh"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("max"), std::string("max"));
        SEPPIA_TEST_THROWS((void)serve::normalize_default_effort("turbo"), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)serve::normalize_default_effort("0.5"), std::invalid_argument);
    }

    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        ContractEngine eng(ContractConfig{});
        auto router = make_single_model_router(eng, fmt);
        for (int bad_res : {-1, -100}) {
            serve::ServerOptions bad;
            bad.thinking_answer_reserve_tokens = bad_res;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
        for (int bad_max : {-1, -50}) {
            serve::ServerOptions bad;
            bad.thinking_max_tokens = bad_max;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
        {
            serve::ServerOptions bad;
            bad.default_effort = "bogus";
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
        for (int bad_ngram : {-1, 7, 129}) {
            serve::ServerOptions bad;
            bad.thinking_loop_ngram_tokens = bad_ngram;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
    }

    std::vector<int32_t> pool;
    const text::Tokenizer& tok = fmt.tokenizer();
    for (int32_t id = 0; id < static_cast<int32_t>(tok.vocab_size()) && pool.size() < 20; ++id) {
        if (!tok.is_special(id) && !tok.is_added(id)) pool.push_back(id);
    }
    auto note_count = []() -> std::size_t {
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        const auto it = perf::state().notes.find("thinking_loop_cut");
        return it == perf::state().notes.end() ? std::size_t{0} : it->second.count;
    };
    auto measure_budget = [&](TokenConstraint& c, int expected_budget) {
        perf::state().reset_request();
        for (int i = 0; i < expected_budget - 1; ++i) {
            const int blk = i / 4;
            const int lane = i % 4;
            const int32_t id = lane == 0 ? pool[16]
                             : lane == 1 ? pool[static_cast<std::size_t>(blk & 15)]
                             : lane == 2 ? pool[static_cast<std::size_t>((blk >> 4) & 15)]
                                         : pool[static_cast<std::size_t>((blk >> 8) & 15)];
            SEPPIA_TEST_CHECK(c.try_accept(id) && !c.is_active());
        }
        SEPPIA_TEST_CHECK(c.try_accept(pool[17]) && c.is_active());
        c.commit();
        SEPPIA_TEST_EQ(note_count(), std::size_t{0});
    };

    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.thinking_answer_reserve_tokens = 512;
        opts.thinking_loop_ngram_tokens = 8;
        TestServer ts(make_reply_cfg("qwen4-guard", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opts);

        const Json oai_tools = Json::parse(
            R"([{"type":"function","function":{"name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");
        const Json anth_tools = Json::parse(
            R"([{"name":"write_file","description":"Write","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}])");
        const Json resp_tools = Json::parse(
            R"([{"type":"function","name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}])");

        struct ReqCase { const char* path; Json body; int expected_budget; };
        for (const ReqCase& tc : {
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 2048}}), 1536},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}}), 2560},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}}), 2048},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}, {"tool_choice", "none"}}), 2560},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", Json::array()}}), 2560},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}, {"thinking_budget_tokens", 2800}}), 2800},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 1024}}), 683},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 512}}), 342},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 64}}), 32},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 16}}), 8},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_completion_tokens", 256}, {"thinking_budget_tokens", 5}}), 5},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 256}, {"enable_thinking", false}}), 0},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 256}, {"reasoning_effort", "none"}}), 0},
                 ReqCase{"/v1/messages", chat_req("qwen4-guard", "hi", {{"max_tokens", 1024}}), 683},
                 ReqCase{"/v1/messages",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", anth_tools}}), 2048},
                 ReqCase{"/v1/messages",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 128}, {"thinking", {{"type", "enabled"}, {"budget_tokens", 6}}}}), 6},
                 ReqCase{"/v1/messages",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 128}, {"thinking", {{"type", "disabled"}}}}), 0},
                 ReqCase{"/v1/responses", {{"model", "qwen4-guard"}, {"input", "hi"}, {"max_output_tokens", 1024}}, 683},
                 ReqCase{"/v1/responses",
                         {{"model", "qwen4-guard"}, {"input", "hi"}, {"max_output_tokens", 3072}, {"tools", resp_tools}}, 2048},
                 ReqCase{"/v1/responses",
                         {{"model", "qwen4-guard"}, {"input", "hi"}, {"max_output_tokens", 64}, {"reasoning", {{"effort", "none"}}}}, 0},
             }) {
            post_ok_checked(ts.cli, tc.path, tc.body);
            const auto c = ts.engine.calls().back().sampling.constraint;
            if (tc.expected_budget == 0) {
                SEPPIA_TEST_CHECK(c == nullptr);
            } else {
                SEPPIA_TEST_CHECK(c != nullptr);
                measure_budget(*c, tc.expected_budget);
            }
        }

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-guard", "hi", {{"max_tokens", 256}}));
        const auto c_short = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c_short != nullptr && !c_short->is_active());
        SEPPIA_TEST_EQ(c_short->remaining_before_forced_close(), 171);
        const auto g_short = models::eval_solo_constraint_gate(c_short.get(), 256, 8, 15, 16);
        SEPPIA_TEST_CHECK(g_short.allow_mega && g_short.allow_wide && g_short.allow_cascade);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-guard", "hi", {{"max_tokens", 4}}));
        const auto c_tiny = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c_tiny != nullptr && !c_tiny->is_active());
        SEPPIA_TEST_EQ(c_tiny->remaining_before_forced_close(), -1);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-guard", "hi", {{"max_completion_tokens", 32}, {"thinking_budget_tokens", 32}}));
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        perf::state().reset_request();
        c->commit();
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_EQ(note_count(), std::size_t{1});
    }

    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.thinking_answer_reserve_tokens = 512;
        opts.thinking_close_note.clear();
        TestServer ts(make_reply_cfg("qwen4-raw", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opts);
        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-raw", "hi", {{"max_completion_tokens", 128}, {"thinking_budget_tokens", 4}}));
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        for (int i = 0; i < 4; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
        SEPPIA_TEST_CHECK(c->is_active() && c->try_accept(*tok.token_id("</think>")) &&
                          c->is_active() && c->pending_forced_tokens().empty() &&
                          !c->try_accept(*tok.token_id("<think>")) && c->try_accept(pool[0]));
    }

    {
        serve::ServerOptions opt_out;
        opt_out.max_model_len = 32768;
        opt_out.thinking_answer_reserve_tokens = 0;
        opt_out.thinking_loop_ngram_tokens = 0;
        TestServer ts(make_reply_cfg("qwen4-optout", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opt_out);
        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-optout", "hi", {{"max_tokens", 2048}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        const Json oai_tools = Json::parse(
            R"([{"type":"function","function":{"name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");
        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-optout", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);
    }

    for (bool stream : {false, true}) {
        for (bool commit_loop : {false, true}) {
            perf::state().reset();
            ConstraintDrivingEngine eng(fmt, true, commit_loop);
            serve::ServerOptions opts;
            opts.thinking_loop_ngram_tokens = 8;
            auto router = make_single_model_router(eng, fmt, opts);
            serve::Server server(*router, opts);
            SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
            server.start();
            httplib::Client cli("127.0.0.1", server.port());
            cli.set_connection_timeout(10, 0);
            cli.set_read_timeout(30, 0);
            const auto res = post_raw(cli, "/v1/chat/completions",
                                      chat_req("qwen4-loop-drive", "hi", {{"stream", stream}}).dump(), 200);
            if (stream) {
                bool saw_done = false;
                const auto chunks = parse_openai_sse_chunks(res.body, saw_done);
                SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
            } else {
                const Json body = Json::parse(res.body);
                SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "chat.completion");
            }
            server.stop();
            SEPPIA_TEST_EQ(note_count(), std::size_t{commit_loop ? 1u : 0u});
            SEPPIA_TEST_EQ(eng.last_warnings().find("thinking_loop_cut") != std::string::npos, commit_loop);
        }
    }
    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.default_effort = "low";
        opts.thinking_max_tokens = 120;
        opts.thinking_answer_reserve_tokens = 512;
        TestServer ts(make_reply_cfg("qwen4-def", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opts);

        auto render_prompt = [&](const Json& extra) {
            return fmt.render(Json::array({{{"role", "user"}, {"content", "hi"}}}), Json(),
                              text::ChatOptions{.reasoning_effort = extra.value("reasoning_effort", Json()),
                                                .enable_thinking = extra.value("enable_thinking", true)})
                .ids;
        };
        const auto low_ids = render_prompt({{"reasoning_effort", "low"}});
        const auto high_ids = render_prompt({{"reasoning_effort", "high"}});
        const auto off_ids = render_prompt({{"enable_thinking", false}});

        post_ok_checked(ts.cli, "/v1/chat/completions", chat_req("qwen4-def", "hi", {{"max_tokens", 4096}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        post_ok_checked(ts.cli, "/v1/chat/completions", chat_req("qwen4-def", "hi"));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        post_ok_checked(ts.cli, "/v1/chat/completions", chat_req("qwen4-def", "hi", {{"max_tokens", 128}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 64);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"thinking_budget_tokens", 600}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 600);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"reasoning_effort", "high"}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, high_ids);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi",
                                 {{"max_tokens", 4096}, {"chat_template_kwargs", {{"reasoning_effort", "high"}}}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, high_ids);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"enable_thinking", false}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, off_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi",
                                 {{"max_tokens", 4096}, {"chat_template_kwargs", {{"enable_thinking", false}}}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, off_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"enable_thinking", true}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        post_ok_checked(ts.cli, "/v1/messages", chat_req("qwen4-def", "hi", {{"max_tokens", 4096}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        post_ok_checked(ts.cli, "/v1/messages",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"thinking", {{"type", "disabled"}}}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, off_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        post_ok_checked(ts.cli, "/v1/responses",
                        {{"model", "qwen4-def"}, {"input", "hi"}, {"max_output_tokens", 4096}});
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        post_ok_checked(ts.cli, "/v1/responses",
                        {{"model", "qwen4-def"}, {"input", "hi"}, {"max_output_tokens", 4096},
                         {"reasoning", {{"effort", "high"}}}});
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, high_ids);

        const Json cnt = post_json(ts.cli, "/v1/messages/count_tokens", chat_req("qwen4-def", "hi"));
        SEPPIA_TEST_EQ(cnt.at("input_tokens").get<int>(), static_cast<int>(low_ids.size()));
    }

    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.default_effort = "off";
        opts.thinking_answer_reserve_tokens = 512;
        TestServer ts(make_reply_cfg("qwen4-off", fmt, "answer<|im_end|>", 32768), fmt, opts);

        post_ok_checked(ts.cli, "/v1/chat/completions", chat_req("qwen4-off", "hi", {{"max_tokens", 1024}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-off", "hi", {{"max_tokens", 1024}, {"enable_thinking", true}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 683);

        post_ok_checked(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-off", "hi", {{"max_tokens", 1024}, {"reasoning_effort", "low"}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 683);

        post_ok_checked(ts.cli, "/v1/messages",
                        chat_req("qwen4-off", "hi", {{"max_tokens", 1024}, {"thinking", {{"type", "enabled"}}}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 683);
    }

    perf::state().reset();
}

void test_legacy_completions_and_openrouter_compliance() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        ContractConfig cfg = make_reply_cfg("comp-model", fmt, "world!<|im_end|>");
        cfg.logprob_fn = [](int32_t tok, int top_k) {
            TokenLogprob row;
            row.token_id = tok;
            row.logprob = -0.2f;
            if (top_k > 0) row.top.push_back(TokenLogprob::Alt{tok, -0.2f});
            return row;
        };
        TestServer ts(std::move(cfg), fmt);

        const Json r1 = post_json(ts.cli, "/v1/completions",
                                  {{"model", "comp-model"}, {"prompt", "hello "}, {"suffix", " END"}, {"echo", true}});
        SEPPIA_TEST_EQ(r1.at("object").get<std::string>(), "text_completion");
        const std::string t1 = r1.at("choices")[0].at("text").get<std::string>();
        SEPPIA_TEST_CHECK(t1.starts_with("hello "));
        SEPPIA_TEST_CHECK(t1.ends_with(" END"));

        const Json r2 = post_json(ts.cli, "/v1/completions",
                                  {{"model", "comp-model"}, {"prompt", Json::array({"hello"})}, {"logprobs", 2}});
        SEPPIA_TEST_CHECK(r2.at("choices")[0].at("logprobs").is_object());
        SEPPIA_TEST_CHECK(r2.at("choices")[0].at("logprobs").contains("tokens"));

        const auto tok_ids = fmt.tokenizer().encode("hi", true);
        const Json r3 = post_json(ts.cli, "/v1/completions",
                                  {{"model", "comp-model"}, {"prompt", tok_ids}});
        SEPPIA_TEST_EQ(r3.at("object").get<std::string>(), "text_completion");

        for (const Json& bad_comp : {
                 Json{{"model", "comp-model"}, {"prompt", Json::array({99999999})}},
                 Json{{"model", "comp-model"}, {"prompt", "hi"}, {"echo", true}, {"logprobs", 1}},
                 Json{{"model", "comp-model"}, {"prompt", "hi"}, {"best_of", 2}},
                 Json{{"model", "comp-model"}, {"prompt", "hi"}, {"n", 2}},
                 Json{{"model", "comp-model"}, {"prompt", "hi"}, {"logprobs", 6}},
             }) {
            post_error_checked(ts.cli, "/v1/completions", bad_comp.dump(), 400);
        }

        const auto sres = post_raw(
            ts.cli, "/v1/completions",
            Json{{"model", "comp-model"}, {"prompt", "hello"}, {"stream", true},
                 {"stream_options", {{"include_usage", true}}}}.dump(),
            200);
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(sres.body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(chunks.front().at("object").get<std::string>(), "text_completion");
        SEPPIA_TEST_CHECK(chunks.back().contains("usage") && chunks.back().at("usage").is_object());
    }

    {
        TestServer ts(make_reply_cfg("cc-model", fmt, "</think>ok<|im_end|>"), fmt);
        const Json anth_cc = {
            {"model", "cc-model"},
            {"max_tokens", 16},
            {"system", Json::array({
                {{"type", "text"}, {"text", "sys block 1"}, {"cache_control", {{"type", "ephemeral"}}}},
            })},
            {"messages", Json::array({
                {{"role", "user"}, {"content", Json::array({
                    {{"type", "text"}, {"text", "turn 1"}, {"cache_control", {{"type", "ephemeral"}}}},
                })}},
                {{"role", "assistant"}, {"content", "reply 1"}},
                {{"role", "user"}, {"content", "turn 2"}},
            })},
        };
        const auto h1 = post_raw(ts.cli, "/v1/messages", anth_cc.dump(), 200,
                                 {{"X-Seppia-Cache-Namespace", "tenant-alpha"},
                                  {"X-Request-Id", "req-custom-42"}});
        SEPPIA_TEST_EQ(h1.get_header_value("X-Request-Id"), "req-custom-42");
        SEPPIA_TEST_EQ(h1.get_header_value("X-Seppia-Prefix-Hash").size(), std::size_t{16});
        const Json j1 = Json::parse(h1.body);
        const auto& u1 = j1.at("usage");
        const int total1 = u1.at("input_tokens").get<int>() +
                           u1.at("cache_read_input_tokens").get<int>() +
                           u1.at("cache_creation_input_tokens").get<int>();
        SEPPIA_TEST_EQ(total1, static_cast<int>(ts.engine.calls().back().prompt_ids.size()));
        SEPPIA_TEST_CHECK(u1.at("cache_creation_input_tokens").get<int>() > 0);
        SEPPIA_TEST_EQ(ts.engine.calls().back().checkpoint_split_count, 2);

        const auto h2 = post_raw(ts.cli, "/v1/messages", anth_cc.dump(), 200,
                                 {{"X-Seppia-Cache-Namespace", "tenant-alpha"}});
        const Json j2 = Json::parse(h2.body);
        SEPPIA_TEST_CHECK(j2.at("usage").at("cache_read_input_tokens").get<int>() > 0);
        SEPPIA_TEST_EQ(h1.get_header_value("X-Seppia-Prefix-Hash"),
                       h2.get_header_value("X-Seppia-Prefix-Hash"));

        const auto h3 = post_raw(ts.cli, "/v1/messages", anth_cc.dump(), 200,
                                 {{"X-Seppia-Cache-Namespace", "tenant-beta"}});
        const Json j3 = Json::parse(h3.body);
        SEPPIA_TEST_EQ(j3.at("usage").at("cache_read_input_tokens").get<int>(), 0);
        SEPPIA_TEST_CHECK(h1.get_header_value("X-Seppia-Prefix-Hash") !=
                          h3.get_header_value("X-Seppia-Prefix-Hash"));

        Json too_many = anth_cc;
        too_many["messages"] = Json::array({
            {{"role", "user"}, {"content", Json::array({
                {{"type", "text"}, {"text", "a"}, {"cache_control", {{"type", "ephemeral"}}}},
                {{"type", "text"}, {"text", "b"}, {"cache_control", {{"type", "ephemeral"}}}},
                {{"type", "text"}, {"text", "c"}, {"cache_control", {{"type", "ephemeral"}}}},
                {{"type", "text"}, {"text", "d"}, {"cache_control", {{"type", "ephemeral"}}}},
            })}},
        });
        post_error_checked(ts.cli, "/v1/messages", too_many.dump(), 400);

        Json bad_type = anth_cc;
        bad_type["system"][0]["cache_control"]["type"] = "persistent";
        post_error_checked(ts.cli, "/v1/messages", bad_type.dump(), 400);
    }

    {
        const auto devs = serve::telemetry::parse_visible_devices("2, 0, 5");
        SEPPIA_TEST_EQ(devs.size(), std::size_t{3});
        SEPPIA_TEST_EQ(devs[0].index, 2u);
        SEPPIA_TEST_EQ(devs[1].index, 0u);
        SEPPIA_TEST_EQ(devs[2].index, 5u);

        serve::ServerOptions zdr_opts;
        zdr_opts.zdr = true;
        zdr_opts.model_id = "zdr-model";
        TestServer ts(make_reply_cfg("zdr-model", fmt, "</think>ok<|im_end|>"), fmt, zdr_opts);
        constexpr std::string_view k_canary = "SECRET_ZDR_CANARY";
        post_ok_checked(ts.cli, "/v1/chat/completions", chat_req("zdr-model", k_canary));
        post_error_checked(
            ts.cli, "/v1/chat/completions",
            chat_req("zdr-model", k_canary, {{"temperature", 9.9}}).dump(), 400, {}, k_canary);
        for (const char* ep : {"/v1/logs", "/v1/stats/history", "/metrics"}) {
            const auto res = get_raw(ts.cli, ep, 200);
            SEPPIA_TEST_CHECK(res.body.find(k_canary) == std::string::npos);
        }
    }
}

void test_api_key_cache_isolation_modes() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    constexpr const char* k_key = "sk-test-warm-key";
    const httplib::Headers auth_only{{"Authorization", std::string("Bearer ") + k_key}};
    const httplib::Headers auth_ns_a{{"Authorization", std::string("Bearer ") + k_key},
                                     {"X-Seppia-Cache-Namespace", "ns-alpha"}};
    const httplib::Headers auth_ns_b{{"Authorization", std::string("Bearer ") + k_key},
                                     {"X-Seppia-Cache-Namespace", "ns-beta"}};

    {
        serve::ServerOptions opts;
        opts.model_id = "iso-global";
        opts.api_key = k_key;
        opts.cache_isolation = tier::CacheIsolation::global;
        TestServer ts(make_reply_cfg("iso-global", fmt, "</think>ok<|im_end|>"), fmt, opts);
        const Json req = chat_req("iso-global", "hello");

        post_ok_checked(ts.cli, "/v1/chat/completions", req, auth_only);
        SEPPIA_TEST_EQ(ts.engine.calls().back().tenant_ns, uint64_t{0});

        post_ok_checked(ts.cli, "/v1/chat/completions", req, auth_ns_a);
        const uint64_t ns_a = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_a != uint64_t{0});

        post_ok_checked(ts.cli, "/v1/chat/completions", req, auth_ns_b);
        const uint64_t ns_b = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_b != uint64_t{0});
        SEPPIA_TEST_CHECK(ns_a != ns_b);
    }
    {
        serve::ServerOptions opts;
        opts.model_id = "iso-tenant";
        opts.api_key = k_key;
        opts.cache_isolation = tier::CacheIsolation::tenant;
        TestServer ts(make_reply_cfg("iso-tenant", fmt, "</think>ok<|im_end|>"), fmt, opts);
        const Json req = chat_req("iso-tenant", "hello");

        post_ok_checked(ts.cli, "/v1/chat/completions", req, auth_only);
        const uint64_t ns_key = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_key != uint64_t{0});

        post_ok_checked(ts.cli, "/v1/chat/completions", req, auth_ns_a);
        const uint64_t ns_a = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_a != uint64_t{0});
        SEPPIA_TEST_CHECK(ns_a != ns_key);

        post_ok_checked(ts.cli, "/v1/chat/completions", req, auth_ns_b);
        const uint64_t ns_b = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_b != uint64_t{0});
        SEPPIA_TEST_CHECK(ns_b != ns_key);
        SEPPIA_TEST_CHECK(ns_a != ns_b);
    }
    {
        serve::ServerOptions opts;
        opts.model_id = "iso-off";
        opts.api_key = k_key;
        opts.cache_isolation = tier::CacheIsolation::off;
        TestServer ts(make_reply_cfg("iso-off", fmt, "</think>ok<|im_end|>"), fmt, opts);
        const Json req = chat_req("iso-off", "hello");

        post_ok_checked(ts.cli, "/v1/chat/completions", req, auth_ns_a);
        SEPPIA_TEST_EQ(ts.engine.calls().back().tenant_ns, uint64_t{0});
    }
}

std::string encode_base64(std::span<const uint8_t> bytes) {
    static constexpr char k_b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);
    std::size_t i = 0;
    for (; i + 2u < bytes.size(); i += 3u) {
        const unsigned v =
            (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1]) << 8) | unsigned(bytes[i + 2]);
        out += {k_b64[v >> 18], k_b64[(v >> 12) & 63], k_b64[(v >> 6) & 63], k_b64[v & 63]};
    }
    if (i + 1u == bytes.size()) {
        const unsigned v = unsigned(bytes[i]) << 16;
        out += {k_b64[v >> 18], k_b64[(v >> 12) & 63], '=', '='};
    } else if (i + 2u == bytes.size()) {
        const unsigned v = (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1]) << 8);
        out += {k_b64[v >> 18], k_b64[(v >> 12) & 63], k_b64[(v >> 6) & 63], '='};
    }
    return out;
}

std::string make_solid_bmp_data_uri(int width_px, int height_px) {
    const int row_stride_bytes = ((width_px * 3 + 3) / 4) * 4;
    const uint32_t pixel_bytes = static_cast<uint32_t>(row_stride_bytes * height_px);
    const uint32_t file_bytes = 54u + pixel_bytes;
    std::vector<uint8_t> bmp(file_bytes, 0u);
    auto put_u16 = [&](std::size_t off, uint16_t v) {
        bmp[off] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    auto put_u32 = [&](std::size_t off, uint32_t v) {
        bmp[off] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        bmp[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        bmp[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    bmp[0] = 'B';
    bmp[1] = 'M';
    put_u32(2, file_bytes);
    put_u32(10, 54u);
    put_u32(14, 40u);
    put_u32(18, static_cast<uint32_t>(width_px));
    put_u32(22, static_cast<uint32_t>(height_px));
    put_u16(26, 1u);
    put_u16(28, 24u);
    put_u32(34, pixel_bytes);
    return "data:image/bmp;base64," + encode_base64(bmp);
}

uint32_t crc32_update(uint32_t crc, std::span<const uint8_t> bytes) noexcept {
    static constexpr auto k_table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) != 0u ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (const uint8_t b : bytes) c = k_table[(c ^ b) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

void append_be32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
}

void append_png_chunk(std::vector<uint8_t>& out, const char (&tag)[5],
                      std::span<const uint8_t> payload) {
    append_be32(out, static_cast<uint32_t>(payload.size()));
    const std::array<uint8_t, 4> hdr = {
        static_cast<uint8_t>(tag[0]), static_cast<uint8_t>(tag[1]),
        static_cast<uint8_t>(tag[2]), static_cast<uint8_t>(tag[3]),
    };
    out.insert(out.end(), hdr.begin(), hdr.end());
    out.insert(out.end(), payload.begin(), payload.end());
    uint32_t crc = crc32_update(0u, hdr);
    crc = crc32_update(crc, payload);
    append_be32(out, crc);
}

std::vector<uint8_t> make_gradient_png_bytes(int width_px, int height_px, uint8_t red,
                                             uint8_t green, uint8_t blue, uint8_t step_red = 1,
                                             uint8_t step_green = 2, uint8_t step_blue = 3) {
    std::vector<uint8_t> idat;
    idat.reserve(static_cast<std::size_t>(height_px) * 16u + 64u);
    idat.push_back(0x78u);
    idat.push_back(0x01u);

    uint32_t bit_buf = 0u;
    int bit_count = 0;
    auto push_lsb = [&](uint32_t bits, int count) {
        bit_buf |= bits << bit_count;
        bit_count += count;
        while (bit_count >= 8) {
            idat.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf >>= 8;
            bit_count -= 8;
        }
    };
    auto push_msb = [&](uint32_t code, int count) {
        for (int shift = count - 1; shift >= 0; --shift) {
            push_lsb((code >> shift) & 1u, 1);
        }
    };
    auto emit_lit = [&](uint8_t byte_val) {
        if (byte_val <= 143u) {
            push_msb(0x30u + byte_val, 8);
        } else {
            push_msb(0x190u + static_cast<uint32_t>(byte_val - 144u), 9);
        }
    };
    auto emit_repeat_dist3 = [&](int byte_count) {
        while (byte_count >= 258) {
            push_msb(197u, 8);
            push_msb(2u, 5);
            byte_count -= 258;
        }
        while (byte_count >= 9) {
            push_msb(7u, 7);
            push_msb(2u, 5);
            byte_count -= 9;
        }
        if (byte_count >= 3) {
            push_msb(static_cast<uint32_t>(byte_count - 2), 7);
            push_msb(2u, 5);
        }
    };

    constexpr uint64_t k_adler_mod = 65521ull;
    uint64_t adler_s1 = 1ull;
    uint64_t adler_s2 = 0ull;
    auto adler_byte = [&](uint8_t b) {
        adler_s1 = (adler_s1 + b) % k_adler_mod;
        adler_s2 = (adler_s2 + adler_s1) % k_adler_mod;
    };
    auto adler_repeat_rgb = [&](uint8_t r, uint8_t g, uint8_t b, int pixel_count) {
        if (pixel_count <= 0) return;
        const uint64_t n = static_cast<uint64_t>(pixel_count);
        const uint64_t sum = uint64_t(r) + uint64_t(g) + uint64_t(b);
        const uint64_t tri = (n * (n - 1ull)) / 2ull;
        const uint64_t delta_s2 =
            3ull * n * adler_s1 + 3ull * sum * tri + n * (3ull * r + 2ull * g + b);
        adler_s2 = (adler_s2 + delta_s2) % k_adler_mod;
        adler_s1 = (adler_s1 + n * sum) % k_adler_mod;
    };

    push_lsb(1u, 1);
    push_lsb(1u, 2);

    emit_lit(1u);
    adler_byte(1u);
    emit_lit(red);
    emit_lit(green);
    emit_lit(blue);
    adler_repeat_rgb(red, green, blue, 1);
    if (width_px > 1) {
        emit_lit(step_red);
        emit_lit(step_green);
        emit_lit(step_blue);
        emit_repeat_dist3((width_px - 2) * 3);
        adler_repeat_rgb(step_red, step_green, step_blue, width_px - 1);
    }

    const uint8_t vert_red = step_green;
    const uint8_t vert_green = step_blue;
    const uint8_t vert_blue = step_red;
    for (int row = 1; row < height_px; ++row) {
        emit_lit(2u);
        adler_byte(2u);
        emit_lit(vert_red);
        emit_lit(vert_green);
        emit_lit(vert_blue);
        emit_repeat_dist3((width_px - 1) * 3);
        adler_repeat_rgb(vert_red, vert_green, vert_blue, width_px);
    }

    push_msb(0u, 7);
    if (bit_count > 0) idat.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
    append_be32(idat, static_cast<uint32_t>((adler_s2 << 16) | adler_s1));

    std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
    png.reserve(png.size() + idat.size() + 64u);
    std::vector<uint8_t> ihdr;
    ihdr.reserve(13u);
    append_be32(ihdr, static_cast<uint32_t>(width_px));
    append_be32(ihdr, static_cast<uint32_t>(height_px));
    ihdr.insert(ihdr.end(), {8u, 2u, 0u, 0u, 0u});
    append_png_chunk(png, "IHDR", ihdr);
    append_png_chunk(png, "IDAT", idat);
    append_png_chunk(png, "IEND", {});
    return png;
}

std::string make_gradient_png_data_uri(int width_px, int height_px, uint8_t red, uint8_t green,
                                       uint8_t blue, uint8_t step_red = 1, uint8_t step_green = 2,
                                       uint8_t step_blue = 3) {
    return "data:image/png;base64," +
           encode_base64(make_gradient_png_bytes(width_px, height_px, red, green, blue, step_red,
                                                 step_green, step_blue));
}

Json make_vision_chat_req(std::string_view model, std::string_view text_prompt,
                          std::span<const std::string> image_uris, int max_tokens = 16) {
    Json parts = Json::array();
    for (const std::string& uri : image_uris) {
        parts.push_back({{"type", "image_url"}, {"image_url", {{"url", uri}}}});
    }
    parts.push_back({{"type", "text"}, {"text", std::string(text_prompt)}});
    return Json{
        {"model", std::string(model)},
        {"max_tokens", max_tokens},
        {"messages", Json::array({{{"role", "user"}, {"content", std::move(parts)}}})},
    };
}

void test_vision_multi_size_http_matrix() {
    struct DecodedImageInfo {
        int width_px = 0;
        int height_px = 0;
        int token_pos = 0;
        int tokens = 0;
        std::size_t rgb_bytes = 0;
        bool all_neg_ids = false;
    };
    struct CapturedVisionCall {
        int prompt_tokens = 0;
        std::vector<DecodedImageInfo> images;
    };

    const text::ChatFormat fmt = make_qwen4_chat_format();
    constexpr image::GridSpec k_grid{.tile_px = 32};
    constexpr int k_chunk_cap_tokens = 2048;

    std::mutex capture_mu;
    std::vector<CapturedVisionCall> captures;

    ContractConfig cfg = make_reply_cfg("vision-matrix", fmt, "</think>ok<|im_end|>", 16384);
    cfg.has_vision = true;
    cfg.vision_grid = k_grid;
    cfg.max_batch = 4;
    cfg.max_batch_slots = 4;
    cfg.initial_stats.prefill_chunk_tokens = k_chunk_cap_tokens;
    cfg.responder = [&fmt, &capture_mu, &captures, k_grid](const Prompt& prompt) {
        CapturedVisionCall rec;
        rec.prompt_tokens = static_cast<int>(prompt.ids.size());
        rec.images.reserve(prompt.images.size());
        for (const PromptImage& img : prompt.images) {
            const int tok_count = image::tokens(img.height_px, img.width_px, k_grid);
            bool all_neg = tok_count > 0 && img.token_pos >= 0 &&
                           img.token_pos + tok_count <= static_cast<int>(prompt.ids.size());
            for (int k = 0; all_neg && k < tok_count; ++k) {
                if (prompt.ids[static_cast<std::size_t>(img.token_pos + k)] >= 0) all_neg = false;
            }
            rec.images.push_back(DecodedImageInfo{
                .width_px = img.width_px,
                .height_px = img.height_px,
                .token_pos = img.token_pos,
                .tokens = tok_count,
                .rgb_bytes = img.rgb ? img.rgb->size() : std::size_t{0},
                .all_neg_ids = all_neg,
            });
        }
        {
            std::lock_guard<std::mutex> lock(capture_mu);
            captures.push_back(std::move(rec));
        }
        return fmt.tokenizer().encode("</think>ok<|im_end|>", true);
    };

    serve::ServerOptions opts;
    opts.max_model_len = 16384;
    opts.images.enabled = true;
    opts.images.limits.max_tokens = 4096;
    TestServer ts(std::move(cfg), fmt, opts);
    ts.cli.set_read_timeout(15, 0);

    struct SizeCase {
        const char* label;
        int width_px;
        int height_px;
        bool expect_downscale;
    };
    const std::array<SizeCase, 10> size_cases = {{
        {"1x1", 1, 1, false},
        {"33x19", 33, 19, false},
        {"256x256", 256, 256, false},
        {"1280x720", 1280, 720, false},
        {"720x1280", 720, 1280, false},
        {"1920x1080", 1920, 1080, false},
        {"1080x1920", 1080, 1920, false},
        {"3840x2160", 3840, 2160, true},
        {"3000x40", 3000, 40, false},
        {"40x3000", 40, 3000, false},
    }};

    for (std::size_t idx = 0; idx < size_cases.size(); ++idx) {
        const SizeCase& sc = size_cases[idx];
        const std::string uri = make_gradient_png_data_uri(
            sc.width_px, sc.height_px, static_cast<uint8_t>(20u + idx * 19u),
            static_cast<uint8_t>(40u + idx * 17u), static_cast<uint8_t>(60u + idx * 13u));
        const std::array<std::string, 1> uris = {uri};
        const Json resp = post_json(
            ts.cli, "/v1/chat/completions",
            make_vision_chat_req("vision-matrix", std::string("describe ") + sc.label, uris), 200);
        SEPPIA_TEST_EQ(resp.at("choices").at(0).at("message").at("content").get<std::string>(),
                       "ok");

        const auto calls = ts.engine.calls();
        SEPPIA_TEST_CHECK(!calls.empty());
        SEPPIA_TEST_EQ(calls.back().image_count, 1);

        CapturedVisionCall last;
        {
            std::lock_guard<std::mutex> lock(capture_mu);
            SEPPIA_TEST_CHECK(!captures.empty());
            last = captures.back();
        }
        SEPPIA_TEST_EQ(last.images.size(), std::size_t{1});
        const DecodedImageInfo& got = last.images[0];
        SEPPIA_TEST_CHECK(got.all_neg_ids);
        SEPPIA_TEST_CHECK(got.tokens > 0 && got.tokens <= k_chunk_cap_tokens);
        SEPPIA_TEST_EQ(calls.back().image_tokens, got.tokens);
        SEPPIA_TEST_EQ(got.rgb_bytes,
                       static_cast<std::size_t>(got.width_px) * static_cast<std::size_t>(got.height_px) * 3u);

        if (sc.expect_downscale) {
            SEPPIA_TEST_CHECK(got.width_px > 0 && got.width_px < sc.width_px);
            SEPPIA_TEST_CHECK(got.height_px > 0 && got.height_px < sc.height_px);
            SEPPIA_TEST_CHECK(static_cast<int64_t>(got.width_px) * got.height_px <
                              static_cast<int64_t>(sc.width_px) * sc.height_px);
            SEPPIA_TEST_CHECK(got.tokens >= 1800 && got.tokens <= k_chunk_cap_tokens);
            const double src_aspect = static_cast<double>(sc.width_px) / static_cast<double>(sc.height_px);
            const double dst_aspect = static_cast<double>(got.width_px) / static_cast<double>(got.height_px);
            SEPPIA_TEST_CHECK(std::abs(dst_aspect - src_aspect) < 0.05);
        } else {
            SEPPIA_TEST_EQ(got.width_px, sc.width_px);
            SEPPIA_TEST_EQ(got.height_px, sc.height_px);
            SEPPIA_TEST_EQ(got.tokens, image::tokens(sc.height_px, sc.width_px, k_grid));
        }
    }

    {
        const std::array<std::string, 3> multi_uris = {
            make_gradient_png_data_uri(33, 19, 210, 30, 30),
            make_gradient_png_data_uri(256, 256, 30, 210, 40),
            make_gradient_png_data_uri(720, 1280, 30, 60, 220),
        };
        const Json resp = post_json(
            ts.cli, "/v1/chat/completions",
            make_vision_chat_req("vision-matrix", "compare three images", multi_uris), 200);
        SEPPIA_TEST_EQ(resp.at("choices").at(0).at("message").at("content").get<std::string>(),
                       "ok");

        const auto calls = ts.engine.calls();
        SEPPIA_TEST_EQ(calls.back().image_count, 3);
        const int expect_t0 = image::tokens(19, 33, k_grid);
        const int expect_t1 = image::tokens(256, 256, k_grid);
        const int expect_t2 = image::tokens(1280, 720, k_grid);
        SEPPIA_TEST_EQ(calls.back().image_tokens, expect_t0 + expect_t1 + expect_t2);

        CapturedVisionCall last;
        {
            std::lock_guard<std::mutex> lock(capture_mu);
            last = captures.back();
        }
        SEPPIA_TEST_EQ(last.images.size(), std::size_t{3});
        const std::array<std::pair<int, int>, 3> expect_dims = {
            {{33, 19}, {256, 256}, {720, 1280}},
        };
        for (std::size_t i = 0; i < 3u; ++i) {
            const DecodedImageInfo& got = last.images[i];
            SEPPIA_TEST_EQ(got.width_px, expect_dims[i].first);
            SEPPIA_TEST_EQ(got.height_px, expect_dims[i].second);
            SEPPIA_TEST_EQ(got.rgb_bytes,
                           static_cast<std::size_t>(got.width_px) *
                               static_cast<std::size_t>(got.height_px) * 3u);
            SEPPIA_TEST_CHECK(got.all_neg_ids);
            if (i > 0u) {
                SEPPIA_TEST_CHECK(last.images[i - 1u].token_pos + last.images[i - 1u].tokens <=
                                  got.token_pos);
            }
        }
    }

    {
        constexpr int k_clients = 4;
        const std::array<std::pair<int, int>, k_clients> conc_dims = {
            {{33, 19}, {256, 256}, {720, 1280}, {3000, 40}},
        };
        std::array<std::string, k_clients> conc_bodies;
        for (int i = 0; i < k_clients; ++i) {
            const auto [w, h] = conc_dims[static_cast<std::size_t>(i)];
            const std::array<std::string, 1> uris = {
                make_gradient_png_data_uri(w, h, static_cast<uint8_t>(30 + i * 50),
                                           static_cast<uint8_t>(200 - i * 40),
                                           static_cast<uint8_t>(80 + i * 35)),
            };
            conc_bodies[static_cast<std::size_t>(i)] =
                make_vision_chat_req("vision-matrix", "concurrent slot " + std::to_string(i), uris)
                    .dump();
        }

        std::size_t before_captures = 0;
        {
            std::lock_guard<std::mutex> lock(capture_mu);
            before_captures = captures.size();
        }

        std::barrier sync_point(k_clients);
        std::array<std::exception_ptr, k_clients> worker_errors{};
        std::array<int, k_clients> worker_statuses{};
        std::array<std::string, k_clients> worker_replies{};
        std::vector<std::thread> workers;
        workers.reserve(k_clients);
        const int server_port = ts.server.port();

        for (int i = 0; i < k_clients; ++i) {
            workers.emplace_back([&, i] {
                struct BarrierGuard {
                    std::barrier<>& barrier;
                    bool armed = true;
                    ~BarrierGuard() noexcept {
                        if (armed) barrier.arrive_and_drop();
                    }
                } guard{sync_point};

                try {
                    httplib::Client cli("127.0.0.1", server_port);
                    cli.set_read_timeout(15, 0);
                    guard.armed = false;
                    sync_point.arrive_and_wait();

                    const auto res = cli.Post("/v1/chat/completions",
                                              conc_bodies[static_cast<std::size_t>(i)],
                                              "application/json");
                    if (!res) throw std::runtime_error("HTTP client failed during concurrent vision");
                    worker_statuses[static_cast<std::size_t>(i)] = res->status;
                    if (res->status == 200) {
                        const Json parsed = Json::parse(res->body);
                        worker_replies[static_cast<std::size_t>(i)] =
                            parsed.at("choices").at(0).at("message").at("content").get<std::string>();
                    }
                } catch (...) {
                    worker_errors[static_cast<std::size_t>(i)] = std::current_exception();
                }
            });
        }
        for (std::thread& t : workers) t.join();
        for (int i = 0; i < k_clients; ++i) {
            if (worker_errors[static_cast<std::size_t>(i)]) {
                std::rethrow_exception(worker_errors[static_cast<std::size_t>(i)]);
            }
            SEPPIA_TEST_EQ(worker_statuses[static_cast<std::size_t>(i)], 200);
            SEPPIA_TEST_EQ(worker_replies[static_cast<std::size_t>(i)], "ok");
        }

        std::vector<std::pair<int, int>> got_dims;
        {
            std::lock_guard<std::mutex> lock(capture_mu);
            SEPPIA_TEST_EQ(captures.size(), before_captures + static_cast<std::size_t>(k_clients));
            for (std::size_t idx = before_captures; idx < captures.size(); ++idx) {
                SEPPIA_TEST_EQ(captures[idx].images.size(), std::size_t{1});
                const DecodedImageInfo& info = captures[idx].images[0];
                SEPPIA_TEST_CHECK(info.all_neg_ids);
                SEPPIA_TEST_EQ(info.tokens, image::tokens(info.height_px, info.width_px, k_grid));
                SEPPIA_TEST_EQ(info.rgb_bytes,
                               static_cast<std::size_t>(info.width_px) *
                                   static_cast<std::size_t>(info.height_px) * 3u);
                got_dims.emplace_back(info.width_px, info.height_px);
            }
        }
        std::vector<std::pair<int, int>> expected_dims(conc_dims.begin(), conc_dims.end());
        std::sort(got_dims.begin(), got_dims.end());
        std::sort(expected_dims.begin(), expected_dims.end());
        SEPPIA_TEST_CHECK(got_dims == expected_dims);
    }

    {
        const std::vector<uint8_t> valid_png = make_gradient_png_bytes(64, 64, 10, 20, 30);
        const std::vector<uint8_t> truncated_png(valid_png.begin(), valid_png.begin() + 24);
        const std::vector<std::string> bad_uris = {
            "data:image/png;base64,not!!valid==base64",
            "data:image/png;base64," + encode_base64(truncated_png),
            "data:image/png;base64,",
            "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
            "data:text/plain;base64,aGVsbG8=",
            "data:image/png,rawbytes",
            "ftp://example.com/image.png",
        };
        const std::size_t calls_before = ts.engine.calls().size();
        for (const std::string& bad_uri : bad_uris) {
            const std::array<std::string, 1> uris = {bad_uri};
            const Json err = post_json(
                ts.cli, "/v1/chat/completions",
                make_vision_chat_req("vision-matrix", "bad image", uris), 400);
            check_openai_error(err, "invalid_request_error", 400, "messages");
        }
        SEPPIA_TEST_EQ(ts.engine.calls().size(), calls_before);
    }

    {
        ContractConfig cap_cfg = make_reply_cfg("vision-px-cap", fmt, "</think>ok<|im_end|>", 8192);
        cap_cfg.has_vision = true;
        cap_cfg.vision_grid = k_grid;
        serve::ServerOptions cap_opts;
        cap_opts.images.enabled = true;
        cap_opts.images.limits.max_pixels = 2'000'000;
        TestServer cap_ts(std::move(cap_cfg), fmt, cap_opts);
        const std::array<std::string, 1> uhd_uri = {
            make_gradient_png_data_uri(3840, 2160, 15, 25, 35),
        };
        const Json err = post_json(
            cap_ts.cli, "/v1/chat/completions",
            make_vision_chat_req("vision-px-cap", "4k over max_pixels", uhd_uri), 400);
        check_openai_error(err, "invalid_request_error", 400, "messages");
        SEPPIA_TEST_CHECK(err.at("error").at("message").get<std::string>().find("too large") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(cap_ts.engine.calls().empty());
    }
}

void test_vision_chunk_clamp_and_invalid_arg_http400() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        ContractConfig cfg = make_reply_cfg("vision-clamp", fmt, "</think>ok<|im_end|>", 4096);
        cfg.has_vision = true;
        cfg.vision_grid = image::GridSpec{.tile_px = 32};
        cfg.initial_stats.prefill_chunk_tokens = 16;
        serve::ServerOptions opts;
        opts.images.enabled = true;
        opts.images.limits.max_tokens = 4096;
        TestServer ts(std::move(cfg), fmt, opts);

        const auto snap = ts.router->find("vision-clamp");
        SEPPIA_TEST_CHECK(snap.has_value());
        SEPPIA_TEST_EQ(snap->vision_grid.tile_px, 32);

        const Json body = {
            {"model", "vision-clamp"},
            {"max_tokens", 16},
            {"messages", Json::array({{{"role", "user"},
                {"content", Json::array({
                    {{"type", "text"}, {"text", "describe"}},
                    {{"type", "image_url"}, {"image_url", {{"url", make_solid_bmp_data_uri(256, 256)}}}},
                })}}})},
        };
        const Json resp = post_json(ts.cli, "/v1/chat/completions", body, 200);
        SEPPIA_TEST_EQ(resp.at("choices").at(0).at("message").at("content").get<std::string>(), "ok");
        SEPPIA_TEST_CHECK(!ts.engine.calls().empty());
        SEPPIA_TEST_EQ(ts.engine.calls().back().image_count, 1);
        const int img_toks = ts.engine.calls().back().image_tokens;
        SEPPIA_TEST_CHECK(img_toks > 0 && img_toks <= 16);
    }
    {
        ContractConfig cfg = make_reply_cfg("plan-invalid-arg", fmt, "");
        cfg.responder = [](const Prompt&) -> std::vector<int32_t> {
            throw std::invalid_argument("plan::validate: single prompt image exceeds prefill_chunk_tokens");
        };
        TestServer ts(std::move(cfg), fmt);
        const Json err = post_json(ts.cli, "/v1/chat/completions",
                                   chat_req("plan-invalid-arg", "hi", {{"max_tokens", 8}}), 400);
        SEPPIA_TEST_EQ(err.at("error").at("type").get<std::string>(), "invalid_request_error");
        SEPPIA_TEST_CHECK(err.at("error").at("message").get<std::string>().find("prefill_chunk_tokens") !=
                          std::string::npos);
    }
}

void test_vision_deferred_f32_and_sliced_small_chunk() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    constexpr image::GridSpec k_deferred_grid{
        .tile_px = 28,
        .row_extra_tokens = 1,
        .image_extra_tokens = 0,
        .min_pixels = 0,
        .max_tokens = 3080,
        .max_side_px = 1540,
        .resize_policy = image::ResizePolicy::max_side_deferred_f32,
        .alpha_bg = image::AlphaBg::white,
    };

    struct SizeSpec {
        int w;
        int h;
        std::string uri;
    };
    const std::vector<SizeSpec> all_sizes = {
        {16, 16, make_gradient_png_data_uri(16, 16, 20, 40, 60)},
        {28, 28, make_gradient_png_data_uri(28, 28, 30, 50, 70)},
        {29, 29, make_gradient_png_data_uri(29, 29, 40, 60, 80)},
        {256, 192, make_gradient_png_data_uri(256, 192, 50, 80, 120)},
        {256, 256, make_gradient_png_data_uri(256, 256, 60, 90, 140)},
        {448, 336, make_gradient_png_data_uri(448, 336, 70, 100, 160)},
        {1568, 112, make_gradient_png_data_uri(1568, 112, 80, 110, 180)},
        {1024, 32, make_gradient_png_data_uri(1024, 32, 100, 130, 210)},
        {32, 1024, make_gradient_png_data_uri(32, 1024, 110, 140, 220)},
    };
    const SizeSpec full_2d_over_max_side = {
        1600, 1200, make_gradient_png_data_uri(1600, 1200, 85, 115, 185)};
    const std::string long_text_prompt(400, 'a');

    struct PolicyCase {
        int chunk_cap_tokens;
        int image_max_tokens;
        bool sweep_all_sizes;
    };
    const std::array<PolicyCase, 2> policy_cases = {{
        {.chunk_cap_tokens = 32, .image_max_tokens = 4096, .sweep_all_sizes = true},
        {.chunk_cap_tokens = 4096, .image_max_tokens = 128, .sweep_all_sizes = false},
    }};

    for (const PolicyCase& pc : policy_cases) {
        struct ModelCell {
            std::string id;
            bool sliced;
            image::ResizePolicy policy;
            image::GridSpec grid;
            int eff_cap;
            std::unique_ptr<ContractEngine> engine;
        };
        std::vector<ModelCell> cells;
        std::vector<serve::ModelSpec> specs;
        for (const bool sliced : {true, false}) {
            for (const image::ResizePolicy policy :
                 {image::ResizePolicy::max_side_deferred_f32, image::ResizePolicy::area_u8}) {
                image::GridSpec grid = k_deferred_grid;
                grid.resize_policy = policy;
                const int eff_cap =
                    sliced ? std::min(grid.max_tokens, pc.image_max_tokens)
                           : std::min({grid.max_tokens, pc.image_max_tokens, pc.chunk_cap_tokens});
                const std::string id = std::string("vision-") + (sliced ? "s1-" : "s0-") +
                                       (policy == image::ResizePolicy::max_side_deferred_f32 ? "df32" : "u8");
                ContractConfig cfg = make_reply_cfg(id, fmt, "</think>ok<|im_end|>", 16384);
                cfg.has_vision = true;
                cfg.vision_grid = grid;
                cfg.supports_sliced_vision = sliced;
                cfg.initial_stats.prefill_chunk_tokens = pc.chunk_cap_tokens;
                auto eng = std::make_unique<ContractEngine>(std::move(cfg));
                serve::ModelSpec sp;
                sp.id = id;
                sp.max_model_len = 16384;
                specs.push_back(std::move(sp));
                cells.push_back(ModelCell{id, sliced, policy, grid, eff_cap, std::move(eng)});
            }
        }
        serve::RouterOptions ropts;
        ropts.max_loaded_models = static_cast<int>(cells.size());
        serve::ModelRouter router(specs, ropts);
        for (auto& cell : cells) {
            router.adopt_loaded(cell.id, std::make_unique<BorrowedEngine>(*cell.engine), fmt);
        }
        serve::ServerOptions opts;
        opts.max_model_len = 16384;
        opts.images.enabled = true;
        opts.images.limits.max_tokens = pc.image_max_tokens;
        opts.images.max_total_tokens = 16384;
        serve::Server server(router, std::move(opts));
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        struct ServerStopGuard {
            serve::Server& s;
            ~ServerStopGuard() { s.stop(); }
        } stop_guard{server};
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(30, 0);

        for (auto& cell : cells) {
            auto check_size_spec = [&](const SizeSpec& sz, const char* prompt) {
                const std::array<std::string, 1> uris = {sz.uri};
                const Json resp = post_json(
                    cli, "/v1/chat/completions",
                    make_vision_chat_req(cell.id, prompt, uris), 200);
                SEPPIA_TEST_EQ(
                    resp.at("choices").at(0).at("message").at("content").get<std::string>(),
                    "ok");
                const ContractEngine::Call call = cell.engine->calls().back();
                SEPPIA_TEST_EQ(call.image_count, 1);
                SEPPIA_TEST_CHECK(call.image_tokens > 0 && call.image_tokens <= cell.eff_cap);
                if (cell.grid.tokens(sz.h, sz.w) <= cell.eff_cap) {
                    SEPPIA_TEST_EQ(call.image_tokens, cell.grid.tokens(sz.h, sz.w));
                }
            };
            auto check_single_image = [&](std::size_t idx, const char* prompt) {
                check_size_spec(all_sizes[idx], prompt);
            };

            const Json hi_resp = post_json(
                cli, "/v1/chat/completions",
                chat_req(cell.id, "Say hi.", {{"max_tokens", 8}}), 200);
            SEPPIA_TEST_EQ(
                hi_resp.at("choices").at(0).at("message").at("content").get<std::string>(),
                "ok");

            check_single_image(6u, "large image");
            if (cell.sliced && cell.policy == image::ResizePolicy::max_side_deferred_f32 &&
                pc.sweep_all_sizes) {
                check_size_spec(full_2d_over_max_side, "2d over max_side image");
            }
            if (!pc.sweep_all_sizes) continue;

            const Json long_resp = post_json(
                cli, "/v1/chat/completions",
                chat_req(cell.id, long_text_prompt, {{"max_tokens", 8}}), 200);
            SEPPIA_TEST_EQ(
                long_resp.at("choices").at(0).at("message").at("content").get<std::string>(),
                "ok");

            for (const std::size_t idx : {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u}) {
                check_single_image(idx, "geometry sweep");
            }

            const std::array<std::string, 2> multi_uris = {
                all_sizes[3].uri,
                all_sizes[5].uri,
            };
            const Json multi_resp = post_json(
                cli, "/v1/chat/completions",
                make_vision_chat_req(cell.id, "compare both images", multi_uris), 200);
            SEPPIA_TEST_EQ(
                multi_resp.at("choices").at(0).at("message").at("content").get<std::string>(),
                "ok");
            const ContractEngine::Call multi_call = cell.engine->calls().back();
            SEPPIA_TEST_EQ(multi_call.image_count, 2);
            SEPPIA_TEST_CHECK(multi_call.image_tokens > 0 &&
                              multi_call.image_tokens <= 2 * cell.eff_cap);
        }
    }
}

void verify_openapi_refs(const Json& node, const Json& schemas) {
    if (node.is_object()) {
        for (const auto& [k, v] : node.items()) {
            if (k == "$ref") {
                SEPPIA_TEST_CHECK(v.is_string());
                const std::string& ref = v.get_ref<const std::string&>();
                static constexpr std::string_view k_prefix = "#/components/schemas/";
                SEPPIA_TEST_CHECK(ref.starts_with(k_prefix));
                const std::string target = ref.substr(k_prefix.size());
                SEPPIA_TEST_CHECK(schemas.contains(target));
            } else {
                verify_openapi_refs(v, schemas);
            }
        }
    } else if (node.is_array()) {
        for (const Json& elem : node) verify_openapi_refs(elem, schemas);
    }
}

void test_openapi_spec_endpoint() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        TestServer ts(make_reply_cfg("openapi-test", fmt, ""), fmt);
        const auto res = get_raw(ts.cli, "/openapi.json", 200);
        SEPPIA_TEST_EQ(res.get_header_value("Content-Type"),
                       std::string("application/json; charset=utf-8"));
        SEPPIA_TEST_EQ(res.get_header_value("Access-Control-Allow-Origin"), std::string("*"));
        SEPPIA_TEST_CHECK(!res.get_header_value("X-Request-Id").empty());
        SEPPIA_TEST_CHECK(!res.get_header_value("traceparent").empty());

        const Json doc = Json::parse(res.body);
        SEPPIA_TEST_EQ(doc.at("openapi").get<std::string>(), std::string("3.1.0"));
        SEPPIA_TEST_EQ(doc.at("info").at("title").get<std::string>(), std::string("seppia"));
        SEPPIA_TEST_EQ(doc.at("info").at("version").get<std::string>(),
                       std::string(seppia::k_version));
        SEPPIA_TEST_CHECK(!doc.at("info").at("version").get_ref<const std::string&>().empty());

        const Json& components = doc.at("components");
        const Json& schemas = components.at("schemas");
        const Json& sec = components.at("securitySchemes");
        SEPPIA_TEST_CHECK(schemas.is_object() && !schemas.empty());
        for (const char* schema_name : {"ChatCompletionRequest", "CompletionRequest",
                                        "ResponsesRequest", "AnthropicMessageRequest"}) {
            const Json& cp = schemas.at(schema_name).at("properties").at("cache_prompt");
            SEPPIA_TEST_EQ(cp.at("type").get<std::string>(), std::string("boolean"));
            SEPPIA_TEST_EQ(cp.at("default").get<bool>(), true);
        }
        SEPPIA_TEST_CHECK(sec.contains("bearerAuth"));
        SEPPIA_TEST_EQ(sec.at("bearerAuth").at("type").get<std::string>(), std::string("http"));
        SEPPIA_TEST_EQ(sec.at("bearerAuth").at("scheme").get<std::string>(), std::string("bearer"));
        SEPPIA_TEST_CHECK(sec.contains("apiKeyHeader"));
        SEPPIA_TEST_CHECK(sec.contains("adminApiKey"));

        const Json& paths = doc.at("paths");
        SEPPIA_TEST_CHECK(paths.is_object());

        struct ExpectedRoute {
            const char* path;
            std::vector<const char*> methods;
        };
        const std::vector<ExpectedRoute> expected_routes = {
            {"/livez", {"get"}},
            {"/ready", {"get"}},
            {"/readyz", {"get"}},
            {"/health", {"get"}},
            {"/openapi.json", {"get"}},
            {"/", {"get"}},
            {"/index.html", {"get"}},
            {"/hud", {"get"}},
            {"/v1/models", {"get"}},
            {"/v1/models/{model_id}", {"get"}},
            {"/v1/chat/completions", {"post"}},
            {"/v1/completions", {"post"}},
            {"/v1/responses", {"post"}},
            {"/v1/messages", {"post"}},
            {"/v1/messages/count_tokens", {"post"}},
            {"/v1/stats", {"get"}},
            {"/v1/stats/history", {"get"}},
            {"/v1/logs", {"get"}},
            {"/metrics", {"get"}},
            {"/admin", {"get"}},
            {"/admin/events", {"get"}},
            {"/admin/requests", {"get"}},
            {"/admin/requests/{request_id}/cancel", {"post"}},
            {"/admin/drain", {"post"}},
            {"/admin/resume", {"post"}},
            {"/admin/cache/flush", {"post"}},
            {"/admin/cache/park", {"post"}},
            {"/admin/models/load", {"post"}},
            {"/admin/models/unload", {"post"}},
            {"/admin/models/sleep", {"post"}},
            {"/admin/models/wake", {"post"}},
            {"/admin/lora/load", {"post"}},
            {"/admin/lora/unload", {"post"}},
            {"/admin/limits", {"get", "patch"}},
        };
        SEPPIA_TEST_EQ(paths.size(), expected_routes.size());
        std::unordered_set<std::string> seen_op_ids;
        for (const ExpectedRoute& route : expected_routes) {
            SEPPIA_TEST_CHECK(paths.contains(route.path));
            const Json& item = paths.at(route.path);
            SEPPIA_TEST_EQ(item.size(), route.methods.size());
            for (const char* method : route.methods) {
                SEPPIA_TEST_CHECK(item.contains(method));
                const Json& op = item.at(method);
                SEPPIA_TEST_CHECK(op.contains("responses") && op.at("responses").is_object());
                SEPPIA_TEST_CHECK(op.at("responses").contains("200"));
                SEPPIA_TEST_CHECK(op.contains("operationId") && op.at("operationId").is_string());
                SEPPIA_TEST_CHECK(seen_op_ids.insert(op.at("operationId").get<std::string>()).second);
                if (op.contains("security")) {
                    SEPPIA_TEST_CHECK(op.at("security").is_array() && !op.at("security").empty());
                    for (const Json& req_sec : op.at("security")) {
                        SEPPIA_TEST_CHECK(req_sec.is_object() && !req_sec.empty());
                        for (const auto& [scheme, _] : req_sec.items()) {
                            SEPPIA_TEST_CHECK(sec.contains(scheme));
                        }
                    }
                }
            }
        }
        const Json& lang_enum = paths.at("/").at("get").at("parameters")[0].at("schema").at("enum");
        const auto locales = serve::supported_locales();
        SEPPIA_TEST_EQ(lang_enum.size(), locales.size());
        for (std::size_t i = 0; i < locales.size(); ++i) {
            SEPPIA_TEST_EQ(lang_enum[i].get<std::string>(), std::string(locales[i].code));
        }
        for (const char* phantom : {"/v1/tokenize", "/v1/detokenize", "/healthz"}) {
            SEPPIA_TEST_CHECK(!paths.contains(phantom));
        }
        verify_openapi_refs(doc, schemas);

        const auto post_res = post_raw(ts.cli, "/openapi.json", "{}", 405);
        SEPPIA_TEST_EQ(post_res.get_header_value("Allow"), std::string("GET, HEAD, OPTIONS"));
        const auto opt_res = ts.cli.Options("/openapi.json");
        SEPPIA_TEST_CHECK(opt_res != nullptr && opt_res->status == 204);
        SEPPIA_TEST_EQ(opt_res->get_header_value("Access-Control-Allow-Origin"), std::string("*"));

        constexpr int k_threads = 8;
        constexpr int k_iters = 8;
        std::barrier sync_start(k_threads);
        std::mutex err_mu;
        std::exception_ptr first_err;
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(k_threads));
        const std::string expected_body = res.body;
        const int server_port = ts.server.port();
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, server_port]() {
                try {
                    httplib::Client wcli("127.0.0.1", server_port);
                    wcli.set_connection_timeout(10, 0);
                    wcli.set_read_timeout(30, 0);
                    sync_start.arrive_and_wait();
                    for (int k = 0; k < k_iters; ++k) {
                        const auto wres = wcli.Get("/openapi.json");
                        SEPPIA_TEST_CHECK(wres != nullptr && wres->status == 200);
                        SEPPIA_TEST_EQ(wres->body, expected_body);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (std::thread& th : workers) th.join();
        if (first_err) std::rethrow_exception(first_err);
    }
    {
        serve::ServerOptions cors_off_opts;
        cors_off_opts.cors_origin = "";
        TestServer ts(make_reply_cfg("openapi-nocors", fmt, ""), fmt, cors_off_opts);
        const auto post_res = post_raw(ts.cli, "/openapi.json", "{}", 405);
        SEPPIA_TEST_EQ(post_res.get_header_value("Allow"), std::string("GET, HEAD"));
        const auto opt_res = ts.cli.Options("/openapi.json");
        SEPPIA_TEST_CHECK(opt_res != nullptr && opt_res->status == 405);
        SEPPIA_TEST_EQ(opt_res->get_header_value("Allow"), std::string("GET, HEAD"));
    }
    {
        const serve::RouteMatch spec_route = serve::match_route("/openapi.json", false, false);
        SEPPIA_TEST_CHECK(spec_route.route != nullptr && !serve::route_needs_key(*spec_route.route));
        serve::ServerOptions auth_opts;
        auth_opts.api_key = "api-secret";
        auth_opts.admin_api_key = "admin-secret";
        auth_opts.separate_admin_listener = true;
        TestServer ts(make_reply_cfg("openapi-auth", fmt, ""), fmt, auth_opts);

        const auto pub_spec = get_raw(ts.cli, "/openapi.json", 200);
        SEPPIA_TEST_EQ(Json::parse(pub_spec.body).at("openapi").get<std::string>(),
                       std::string("3.1.0"));
        check_openai_error(get_json(ts.cli, "/v1/models", 401), "authentication_error", 401);
        const Json models_ok = get_json(ts.cli, "/v1/models", 200, {{"Authorization", "Bearer api-secret"}});
        SEPPIA_TEST_EQ(models_ok.at("object").get<std::string>(), "list");
        post_error_checked(ts.cli, "/openapi.json", "{}", 405);

        httplib::Client admin_cli("127.0.0.1", ts.server.admin_port());
        admin_cli.set_connection_timeout(10, 0);
        admin_cli.set_read_timeout(30, 0);
        check_openai_error(get_json(admin_cli, "/openapi.json", 404), "not_found_error", 404);
        check_openai_error(get_json(admin_cli, "/admin/requests", 401), "authentication_error", 401);
        const Json adm_ok = get_json(admin_cli, "/admin/requests", 200, {{"X-Admin-Key", "admin-secret"}});
        SEPPIA_TEST_CHECK(adm_ok.is_object());
    }
}

void test_wave_r5_cross_protocol_parity() {
    const text::ChatFormat fmt = make_qwen4_chat_format();

    {
        std::size_t tested_families = 0;
        const std::string_view k_generic_tmpl =
            "{%- for m in messages -%}"
            "{{ m.role }}:"
            "{%- if m.reasoning_content is defined and m.reasoning_content -%}[R:{{ m.reasoning_content }}]{%- endif -%}"
            "{%- if m.thinking is defined and m.thinking -%}[T:{{ m.thinking }}]{%- endif -%}"
            "{{ m.content | default('') }}|"
            "{%- endfor -%}"
            "{%- if tools -%}TOOLS:{{ tools | tojson }}|{%- endif -%}"
            "EFF:{{ reasoning_effort | default('unset') }}|ET:{{ enable_thinking | default(true) }}";
        for (const models::Family& fam : models::families()) {
            if (fam.chat_dialect == nullptr) continue;
            const text::ChatDialect& d = fam.chat_dialect();
            std::vector<std::string_view> specials;
            auto add_sp = [&](std::string_view tok) {
                if (tok.empty()) return;
                if (std::find(specials.begin(), specials.end(), tok) == specials.end()) {
                    specials.push_back(tok);
                }
            };
            add_sp(d.probe_token);
            add_sp(d.probe_token_alt);
            add_sp(d.turn_open);
            add_sp(d.turn_close);
            add_sp(d.text_channel);
            add_sp(d.thinking_channel);
            add_sp(d.tool_json_channel);
            add_sp(d.tool_text_channel);
            add_sp(d.tool_error_channel);
            add_sp(d.think_open);
            add_sp(d.think_close);
            add_sp(d.tool_open);
            add_sp(d.tool_close);
            add_sp(d.tool_args_sep);
            add_sp(d.tool_call_id_sep);
            add_sp(d.message_sep);
            add_sp(d.image_placeholder);
            for (const std::string_view s : d.required_stops) add_sp(s);
            for (const std::string_view s : d.optional_stops) add_sp(s);
            for (const std::string_view s : d.grammar_hard_stops) add_sp(s);
            const std::string_view tmpl =
                d.fallback_template.empty() ? k_generic_tmpl : d.fallback_template;
            const text::ChatFormat dfmt = test::make_chat_format(specials, tmpl, d);

            const nlohmann::ordered_json msgs = nlohmann::ordered_json::parse(R"([
              {"role": "user", "content": "hi"},
              {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "plan_step"},
                {"type": "output_text", "text": "hello "},
                {"type": "refusal", "refusal": "cannot_do"}
              ]},
              {"role": "user", "content": "ok"}
            ])");
            const nlohmann::ordered_json flat_tools = nlohmann::ordered_json::parse(
                R"([{"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}])");
            const nlohmann::ordered_json wrapped_tools = nlohmann::ordered_json::parse(
                R"([{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}])");

            const text::RenderedPrompt r_flat = dfmt.render(msgs, flat_tools, text::ChatOptions{});
            const text::RenderedPrompt r_wrap = dfmt.render(msgs, wrapped_tools, text::ChatOptions{});
            SEPPIA_TEST_EQ(r_flat.text, r_wrap.text);
            SEPPIA_TEST_CHECK(r_flat.text.find("hello ") != std::string::npos);
            SEPPIA_TEST_CHECK(r_flat.text.find("cannot_do") != std::string::npos);

            text::ChatOptions opt_off;
            opt_off.reasoning_effort = "off";
            text::ChatOptions opt_none;
            opt_none.reasoning_effort = "NONE";
            text::ChatOptions opt_canon;
            opt_canon.reasoning_effort = "none";
            const text::RenderedPrompt r_off = dfmt.render(msgs, flat_tools, opt_off);
            const text::RenderedPrompt r_none = dfmt.render(msgs, flat_tools, opt_none);
            const text::RenderedPrompt r_canon = dfmt.render(msgs, flat_tools, opt_canon);
            SEPPIA_TEST_EQ(r_off.text, r_canon.text);
            SEPPIA_TEST_EQ(r_none.text, r_canon.text);
            ++tested_families;
        }
        SEPPIA_TEST_CHECK(tested_families >= std::size_t{6});
    }

    {
        TestServer ts(make_reply_cfg("r5-allowed", fmt, "</think>ok<|im_end|>"), fmt);
        const Json tools = Json::parse(R"([
          {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
          {"type":"function","function":{"name":"del","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}
        ])");
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("r5-allowed", "go", {{"tools", tools}, {"tool_choice", "auto"}, {"enable_thinking", false}}));
        const auto auto_ids = ts.engine.calls().back().prompt_ids;

        const Json allowed_req_tc = {
            {"type", "allowed_tools"},
            {"mode", "required"},
            {"tools", Json::array({{{"type", "function"}, {"function", {{"name", "read"}}}}})},
        };
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("r5-allowed", "go",
                                 {{"tools", tools}, {"tool_choice", allowed_req_tc}, {"enable_thinking", false}}));
        const auto c_req = ts.engine.calls().back();
        SEPPIA_TEST_EQ(c_req.prompt_ids, auto_ids);
        SEPPIA_TEST_CHECK(c_req.sampling.constraint != nullptr);
        const int m_req = c_req.sampling.constraint->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(
            *c_req.sampling.constraint,
            fmt.tokenizer().encode("<tool_call><function=read>\n<parameter=path>\n/a\n</parameter>\n</function></tool_call><|im_end|>", true)));
        c_req.sampling.constraint->rollback_to(m_req);
        SEPPIA_TEST_CHECK(!accepts_all(
            *c_req.sampling.constraint,
            fmt.tokenizer().encode("<tool_call><function=del>\n<parameter=path>\n/a\n</parameter>\n</function></tool_call><|im_end|>", true)));
        c_req.sampling.constraint->rollback_to(m_req);
        SEPPIA_TEST_CHECK(!accepts_all(
            *c_req.sampling.constraint,
            fmt.tokenizer().encode("plain prose<|im_end|>", true)));

        const Json allowed_auto_tc = {
            {"type", "allowed_tools"},
            {"mode", "auto"},
            {"tools", Json::array({{{"type", "function"}, {"function", {{"name", "read"}}}}})},
        };
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("r5-allowed", "go",
                                 {{"tools", tools}, {"tool_choice", allowed_auto_tc}, {"enable_thinking", false}}));
        const auto c_auto = ts.engine.calls().back();
        SEPPIA_TEST_EQ(c_auto.prompt_ids, auto_ids);
        SEPPIA_TEST_CHECK(c_auto.sampling.constraint != nullptr);
        const int m_auto = c_auto.sampling.constraint->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(
            *c_auto.sampling.constraint,
            fmt.tokenizer().encode("plain prose<|im_end|>", true)));
        c_auto.sampling.constraint->rollback_to(m_auto);
        SEPPIA_TEST_CHECK(accepts_all(
            *c_auto.sampling.constraint,
            fmt.tokenizer().encode("<tool_call><function=read>\n<parameter=path>\n/a\n</parameter>\n</function></tool_call><|im_end|>", true)));
        c_auto.sampling.constraint->rollback_to(m_auto);
        SEPPIA_TEST_CHECK(!accepts_all(
            *c_auto.sampling.constraint,
            fmt.tokenizer().encode("<tool_call><function=del>\n<parameter=path>\n/a\n</parameter>\n</function></tool_call><|im_end|>", true)));

        const Json resp_tools = Json::parse(R"([
          {"type":"function","name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}},
          {"type":"function","name":"del","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}
        ])");
        (void)post_json(ts.cli, "/v1/responses",
                        {{"model", "r5-allowed"}, {"input", "go"}, {"tools", resp_tools},
                         {"reasoning", {{"effort", "OFF"}}},
                         {"tool_choice", {{"type", "allowed_tools"}, {"mode", "required"},
                                          {"tools", Json::array({{{"type", "function"}, {"name", "read"}}})}}}});
        const auto c_resp = ts.engine.calls().back();
        SEPPIA_TEST_CHECK(c_resp.sampling.constraint != nullptr);
        const int m_resp = c_resp.sampling.constraint->checkpoint();
        SEPPIA_TEST_CHECK(!accepts_all(
            *c_resp.sampling.constraint,
            fmt.tokenizer().encode("<tool_call><function=del>\n<parameter=path>\n/a\n</parameter>\n</function></tool_call><|im_end|>", true)));
        c_resp.sampling.constraint->rollback_to(m_resp);
        SEPPIA_TEST_CHECK(accepts_all(
            *c_resp.sampling.constraint,
            fmt.tokenizer().encode("<tool_call><function=read>\n<parameter=path>\n/a\n</parameter>\n</function></tool_call><|im_end|>", true)));
    }

    {
        const std::string literal_tc =
            "<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call>";
        TestServer ts(make_reply_cfg("r5-504", fmt, literal_tc + "<|im_end|>"), fmt);
        const Json tools = Json::parse(
            R"([{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])");

        for (const bool stream : {false, true}) {
            if (!stream) {
                const Json r_notools = post_json(
                    ts.cli, "/v1/chat/completions",
                    chat_req("r5-504", "hi", {{"enable_thinking", false}}));
                SEPPIA_TEST_EQ(r_notools.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
                SEPPIA_TEST_EQ(r_notools.at("choices")[0].at("message").at("content").get<std::string>(),
                               literal_tc);
                SEPPIA_TEST_CHECK(!r_notools.at("choices")[0].at("message").contains("tool_calls"));

                const Json r_none = post_json(
                    ts.cli, "/v1/chat/completions",
                    chat_req("r5-504", "hi",
                             {{"enable_thinking", false}, {"tools", tools}, {"tool_choice", "none"}}));
                SEPPIA_TEST_EQ(r_none.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
                SEPPIA_TEST_EQ(r_none.at("choices")[0].at("message").at("content").get<std::string>(),
                               literal_tc);

                const Json r_anth = post_json(
                    ts.cli, "/v1/messages",
                    {{"model", "r5-504"}, {"max_tokens", 128}, {"thinking", {{"type", "disabled"}}},
                     {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}});
                SEPPIA_TEST_EQ(r_anth.at("stop_reason").get<std::string>(), "end_turn");
                SEPPIA_TEST_EQ(r_anth.at("content")[0].at("text").get<std::string>(), literal_tc);

                const Json r_resp = post_json(
                    ts.cli, "/v1/responses",
                    {{"model", "r5-504"}, {"input", "hi"}, {"reasoning", {{"effort", "none"}}}});
                SEPPIA_TEST_EQ(r_resp.at("output")[0].at("type").get<std::string>(), "message");
                SEPPIA_TEST_EQ(
                    r_resp.at("output")[0].at("content")[0].at("text").get<std::string>(), literal_tc);
            } else {
                const auto s_oai = post_raw(
                    ts.cli, "/v1/chat/completions",
                    chat_req("r5-504", "hi", {{"enable_thinking", false}, {"stream", true}}).dump(), 200);
                bool saw_done = false;
                std::string acc;
                for (const Json& ch : parse_openai_sse_chunks(s_oai.body, saw_done)) {
                    if (!ch.contains("choices") || ch.at("choices").empty()) continue;
                    const auto& d = ch.at("choices")[0].at("delta");
                    if (d.contains("content") && d.at("content").is_string()) {
                        acc += d.at("content").get<std::string>();
                    }
                    SEPPIA_TEST_CHECK(!d.contains("tool_calls"));
                }
                SEPPIA_TEST_CHECK(saw_done);
                SEPPIA_TEST_EQ(acc, literal_tc);
            }
        }
    }

    {
        TestServer ts(make_reply_cfg("r5-md", fmt, "Use `<tool_call>` tags.<|im_end|>"), fmt);
        const Json tools = Json::parse(
            R"([{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])");
        const Json r = post_json(
            ts.cli, "/v1/chat/completions",
            chat_req("r5-md", "hi", {{"enable_thinking", false}, {"tools", tools}}));
        SEPPIA_TEST_EQ(r.at("choices")[0].at("message").at("content").get<std::string>(),
                       "Use `<tool_call>` tags.");
        SEPPIA_TEST_CHECK(!r.at("choices")[0].at("message").contains("tool_calls"));
    }

    {
        TestServer ts(make_reply_cfg("r5-raw", fmt, "  <think>raw</think><tool_call>x</tool_call>  <|im_end|>"), fmt);
        const Json r_sync = post_json(
            ts.cli, "/v1/completions", {{"model", "r5-raw"}, {"prompt", "P"}});
        SEPPIA_TEST_EQ(r_sync.at("choices")[0].at("text").get<std::string>(),
                       "  <think>raw</think><tool_call>x</tool_call>  ");

        const auto r_sse = post_raw(
            ts.cli, "/v1/completions",
            Json{{"model", "r5-raw"}, {"prompt", "P"}, {"stream", true}}.dump(), 200);
        bool saw_done = false;
        std::string acc;
        for (const Json& ch : parse_openai_sse_chunks(r_sse.body, saw_done)) {
            if (!ch.contains("choices") || ch.at("choices").empty()) continue;
            acc += ch.at("choices")[0].value("text", "");
        }
        SEPPIA_TEST_CHECK(saw_done);
        SEPPIA_TEST_EQ(acc, "  <think>raw</think><tool_call>x</tool_call>  ");
    }

    {
        ContractConfig cfg = make_reply_cfg("r5-vision-split", fmt, "</think>ok<|im_end|>", 16384);
        cfg.has_vision = true;
        cfg.vision_grid = image::GridSpec{.tile_px = 28, .max_tokens = 256, .max_side_px = 448};
        serve::ServerOptions sopts;
        sopts.max_model_len = 16384;
        sopts.images.enabled = true;
        TestServer ts(std::move(cfg), fmt, sopts);

        const std::string bmp_uri = make_solid_bmp_data_uri(256, 256);
        const std::string b64 = bmp_uri.substr(bmp_uri.find(',') + 1);
        const Json anth_img_cc = {
            {"model", "r5-vision-split"},
            {"max_tokens", 16},
            {"messages", Json::array({
                {{"role", "user"}, {"content", Json::array({
                    {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "image/bmp"}, {"data", b64}}}},
                    {{"type", "text"}, {"text", "turn1"}, {"cache_control", {{"type", "ephemeral"}}}},
                })}},
                {{"role", "assistant"}, {"content", "reply1"}},
                {{"role", "user"}, {"content", "turn2"}},
            })},
        };
        (void)post_json(ts.cli, "/v1/messages", anth_img_cc, 200);
        const auto call = ts.engine.calls().back();
        SEPPIA_TEST_EQ(call.image_count, 1);
        SEPPIA_TEST_CHECK(call.image_tokens > 1);
        SEPPIA_TEST_CHECK(call.checkpoint_split_count >= 1);
        const int split0 = call.checkpoint_splits[0];
        SEPPIA_TEST_CHECK(split0 > call.image_tokens);
        SEPPIA_TEST_CHECK(split0 < static_cast<int>(call.prompt_ids.size()));
        int img_toks_before_split = 0;
        for (int i = 0; i < split0; ++i) {
            if (call.prompt_ids[static_cast<std::size_t>(i)] < 0) ++img_toks_before_split;
        }
        SEPPIA_TEST_EQ(img_toks_before_split, call.image_tokens);
    }

    {
        TestServer ts(
            make_reply_cfg("r5-anth-resp", fmt,
                           "<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</function>\n</tool_call><|im_end|>"),
            fmt);
        const Json anth_ext = {
            {"model", "r5-anth-resp"},
            {"max_tokens", 64},
            {"output_config", {{"effort", "low"}}},
            {"messages", Json::array({
                {{"role", "user"}, {"content", "hi"}},
                {{"role", "assistant"}, {"content", Json::array({
                    {{"type", "redacted_thinking"}, {"data", "opaque_sig"}},
                    {{"type", "text"}, {"text", "prev answer"}},
                })}},
                {{"role", "user"}, {"content", "again"}},
            })},
        };
        (void)post_json(ts.cli, "/v1/messages", anth_ext, 200);
        const auto low_ids = ts.engine.calls().back().prompt_ids;
        const std::string decoded_anth = fmt.decode(low_ids);
        SEPPIA_TEST_CHECK(decoded_anth.find("Reasoning effort is set to low.") != std::string::npos);
        SEPPIA_TEST_CHECK(decoded_anth.find("prev answer") != std::string::npos);
        SEPPIA_TEST_CHECK(decoded_anth.find("opaque_sig") == std::string::npos);

        const Json resp_tools = Json::parse(
            R"([{"type":"function","name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}])");
        const auto sse_resp = post_raw(
            ts.cli, "/v1/responses",
            Json{{"model", "r5-anth-resp"}, {"input", "go"}, {"tools", resp_tools},
                 {"reasoning", {{"effort", "none"}}}, {"stream", true}}.dump(),
            200);
        const auto events = parse_named_sse(sse_resp.body);
        bool saw_args_done_with_name = false;
        for (const auto& ev : events) {
            if (ev.event == "response.function_call_arguments.done") {
                SEPPIA_TEST_CHECK(ev.data.contains("name"));
                SEPPIA_TEST_EQ(ev.data.at("name").get<std::string>(), "read");
                saw_args_done_with_name = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_args_done_with_name);

        const Json resp_grouped = {
            {"model", "r5-anth-resp"},
            {"tools", resp_tools},
            {"input", Json::array({
                {{"role", "user"}, {"content", "check file"}},
                {{"type", "function_call"}, {"call_id", "c1"}, {"name", "read"}, {"arguments", R"({"path":"/a"})"}},
                {{"role", "assistant"}, {"content", "calling read"}},
                {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "file_body"}},
            })},
        };
        (void)post_json(ts.cli, "/v1/responses", resp_grouped, 200);
        const std::string decoded_grp = fmt.decode(ts.engine.calls().back().prompt_ids);
        const std::size_t pos_call = decoded_grp.find("<function=read>");
        const std::size_t pos_out = decoded_grp.find("file_body");
        SEPPIA_TEST_CHECK(pos_call != std::string::npos && pos_out != std::string::npos &&
                          pos_call < pos_out);
    }

    {
        serve::ServerOptions opts;
        opts.http.max_body_bytes = 256;
        opts.cors_origin = "";
        opts.admin_api_key = "r5-adm";
        opts.separate_admin_listener = true;
        TestServer ts(make_reply_cfg("r5-env", fmt, "</think>ok<|im_end|>"), fmt, opts);
        httplib::Client adm("127.0.0.1", ts.server.admin_port());
        adm.set_connection_timeout(10, 0);
        adm.set_read_timeout(30, 0);
        const httplib::Headers adm_hdr = {{"X-Admin-Key", "r5-adm"}};

        const Json m405_anth = Json::parse(get_raw(ts.cli, "/v1/messages", 405).body);
        SEPPIA_TEST_EQ(m405_anth.at("type").get<std::string>(), "error");
        SEPPIA_TEST_EQ(m405_anth.at("error").at("type").get<std::string>(), "invalid_request_error");

        const auto opt_anth = ts.cli.Options("/v1/messages");
        SEPPIA_TEST_CHECK(opt_anth != nullptr && opt_anth->status == 405);
        SEPPIA_TEST_EQ(Json::parse(opt_anth->body).at("type").get<std::string>(), "error");

        const Json m405_oai = Json::parse(get_raw(ts.cli, "/v1/chat/completions", 405).body);
        SEPPIA_TEST_CHECK(!m405_oai.contains("type"));
        SEPPIA_TEST_EQ(m405_oai.at("error").at("type").get<std::string>(), "invalid_request_error");

        const std::string big_body =
            Json{{"model", "r5-env"}, {"max_tokens", 16},
                 {"messages", Json::array({{{"role", "user"}, {"content", std::string(400, 'a')}}})}}
                .dump();
        const Json m413_anth = Json::parse(post_raw(ts.cli, "/v1/messages", big_body, 413).body);
        SEPPIA_TEST_EQ(m413_anth.at("type").get<std::string>(), "error");
        SEPPIA_TEST_EQ(m413_anth.at("error").at("type").get<std::string>(), "request_too_large");

        const Json m413_oai = Json::parse(post_raw(ts.cli, "/v1/chat/completions", big_body, 413).body);
        SEPPIA_TEST_CHECK(!m413_oai.contains("type"));
        SEPPIA_TEST_EQ(m413_oai.at("error").at("type").get<std::string>(), "invalid_request_error");

        (void)post_json(adm, "/admin/drain", Json::object(), 200, adm_hdr);
        const Json m503_anth = post_json(
            ts.cli, "/v1/messages",
            {{"model", "r5-env"}, {"max_tokens", 8},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            503);
        SEPPIA_TEST_EQ(m503_anth.at("type").get<std::string>(), "error");
        SEPPIA_TEST_EQ(m503_anth.at("error").at("type").get<std::string>(), "overloaded_error");
        (void)post_json(adm, "/admin/resume", Json::object(), 200, adm_hdr);
    }

    {
        std::mutex mu;
        std::condition_variable cv;
        bool entered = false;
        ContractConfig cfg = make_reply_cfg("r5-cancel", fmt, "ok<|im_end|>");
        cfg.responder = [&](const Prompt&) -> std::vector<int32_t> {
            {
                std::lock_guard<std::mutex> lk(mu);
                entered = true;
            }
            cv.notify_all();
            return fmt.tokenizer().encode("a b c d e f g h<|im_end|>", true);
        };
        cfg.token_delay_s = 0.05;
        serve::ServerOptions opts;
        opts.admin_api_key = "r5-adm";
        opts.separate_admin_listener = true;
        TestServer ts(std::move(cfg), fmt, opts);
        httplib::Client adm("127.0.0.1", ts.server.admin_port());
        adm.set_connection_timeout(10, 0);
        adm.set_read_timeout(30, 0);
        const httplib::Headers adm_hdr = {{"X-Admin-Key", "r5-adm"}};

        std::string cancel_body;
        int cancel_status = 0;
        std::thread req_th([&]() {
            try {
                httplib::Client wcli("127.0.0.1", ts.server.port());
                wcli.set_connection_timeout(10, 0);
                wcli.set_read_timeout(30, 0);
                const auto res = wcli.Post(
                    "/v1/messages",
                    Json{{"model", "r5-cancel"}, {"max_tokens", 16},
                         {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}}
                        .dump(),
                    "application/json");
                if (res != nullptr) {
                    cancel_status = res->status;
                    cancel_body = res->body;
                }
            } catch (...) {
            }
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::seconds(3), [&] { return entered; });
        }
        std::string active_id;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (active_id.empty() && std::chrono::steady_clock::now() < deadline) {
            const Json reqs = get_json(adm, "/admin/requests", 200, adm_hdr);
            if (!reqs.at("requests").empty()) {
                active_id = reqs.at("requests")[0].at("job_id").get<std::string>();
            } else {
                std::this_thread::yield();
            }
        }
        SEPPIA_TEST_CHECK(!active_id.empty());
        (void)post_json(adm, "/admin/requests/" + active_id + "/cancel", Json::object(), 200,
                        adm_hdr);
        req_th.join();
        SEPPIA_TEST_EQ(cancel_status, 503);
        const Json err_j = Json::parse(cancel_body);
        SEPPIA_TEST_EQ(err_j.at("type").get<std::string>(), "error");
        SEPPIA_TEST_EQ(err_j.at("error").at("type").get<std::string>(), "overloaded_error");
    }

    {
        ContractConfig cfg = make_reply_cfg("r5-sse-err", fmt, "");
        cfg.responder = [](const Prompt&) -> std::vector<int32_t> {
            throw std::runtime_error("boom_engine");
        };
        TestServer ts(std::move(cfg), fmt);
        const auto anth_sse = post_raw(
            ts.cli, "/v1/messages",
            Json{{"model", "r5-sse-err"}, {"max_tokens", 8}, {"stream", true},
                 {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}}
                .dump(),
            200);
        const auto anth_evs = parse_named_sse(anth_sse.body);
        SEPPIA_TEST_CHECK(!anth_evs.empty() && anth_evs.back().event == "error");
        SEPPIA_TEST_EQ(anth_evs.back().data.at("type").get<std::string>(), "error");

        const auto resp_sse = post_raw(
            ts.cli, "/v1/responses",
            Json{{"model", "r5-sse-err"}, {"input", "hi"}, {"stream", true}}.dump(), 200);
        const auto resp_evs = parse_named_sse(resp_sse.body);
        SEPPIA_TEST_CHECK(!resp_evs.empty() && resp_evs.back().event == "response.failed");
    }

    {
        TestServer ts(make_reply_cfg("r5-val", fmt, "</think>ok<|im_end|>"), fmt);
        const std::vector<Json> bad_anth = {
            {{"model", "r5-val"}, {"max_tokens", 16}, {"tools", "not_array"},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16}, {"stop_sequences", "bad"},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16},
             {"thinking", {{"type", "disabled"}, {"budget_tokens", 100}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16}, {"metadata", "bad"},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16}, {"service_tier", 123},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16},
             {"system", Json::array({{{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://x"}}}}})},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
        };
        for (const Json& bad : bad_anth) {
            const Json err = post_json(ts.cli, "/v1/messages", bad, 400);
            SEPPIA_TEST_EQ(err.at("type").get<std::string>(), "error");
        }

        const std::vector<Json> forward_compat_anth = {
            {{"model", "r5-val"}, {"max_tokens", 16}, {"container", "c1"},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16},
             {"mcp_servers", Json::array({{{"name", "m"}, {"url", "https://mcp.example"}}})},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16},
             {"context_management", {{"edits", Json::array({{{"type", "clear_tool_uses_20250919"}}})}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
            {{"model", "r5-val"}, {"max_tokens", 16},
             {"container", {{"id", "cnt_123"}}},
             {"mcp_servers", Json::array({{{"name", "docs"}}})},
             {"context_management", {{"edits", Json::array()}}},
             {"future_sdk_option", {{"enabled", true}}},
             {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}},
        };
        for (const Json& ok_req : forward_compat_anth) {
            const Json ok = post_json(ts.cli, "/v1/messages", ok_req, 200);
            SEPPIA_TEST_EQ(ok.at("type").get<std::string>(), "message");
            Json sse_req = ok_req;
            sse_req["stream"] = true;
            const auto sse = post_raw(ts.cli, "/v1/messages", sse_req.dump(), 200);
            const auto evs = parse_named_sse(sse.body);
            SEPPIA_TEST_CHECK(!evs.empty() && evs.back().event == "message_stop");
        }

        const std::vector<Json> bad_resp = {
            {{"model", "r5-val"}, {"input", "hi"}, {"background", true}},
            {{"model", "r5-val"}, {"input", "hi"}, {"conversation", "conv_1"}},
            {{"model", "r5-val"}, {"input", "hi"}, {"reasoning", "high"}},
            {{"model", "r5-val"}, {"input", "hi"}, {"text", "json"}},
            {{"model", "r5-val"}, {"input", "hi"}, {"tools", "bad"}},
            {{"model", "r5-val"}, {"input", "hi"}, {"metadata", Json::array()}},
            {{"model", "r5-val"}, {"input", "hi"}, {"service_tier", 42}},
            {{"model", "r5-val"}, {"input", "hi"}, {"user", 42}},
            {{"model", "r5-val"}, {"input", "hi"}, {"include", "foo"}},
            {{"model", "r5-val"}, {"input", "hi"}, {"truncation", "auto"}},
        };
        for (const Json& bad : bad_resp) {
            (void)post_json(ts.cli, "/v1/responses", bad, 400);
        }

        const std::string bmp_uri = make_solid_bmp_data_uri(16, 16);
        for (const char* bad_role : {"system", "developer", "assistant"}) {
            const Json bad_img = {
                {"model", "r5-val"},
                {"messages", Json::array({
                    {{"role", bad_role}, {"content", Json::array({
                        {{"type", "image_url"}, {"image_url", {{"url", bmp_uri}}}},
                    })}},
                    {{"role", "user"}, {"content", "hi"}},
                })},
            };
            (void)post_json(ts.cli, "/v1/chat/completions", bad_img, 400);
        }
    }

    {
        TestServer ts(make_reply_cfg("r5-openapi", fmt, ""), fmt);
        const Json doc = Json::parse(get_raw(ts.cli, "/openapi.json", 200).body);
        const Json& schemas = doc.at("components").at("schemas");
        const auto has_props = [&](const char* schema_name, std::initializer_list<const char*> props) {
            const Json& p = schemas.at(schema_name).at("properties");
            for (const char* k : props) SEPPIA_TEST_CHECK(p.contains(k));
        };
        has_props("ChatCompletionRequest",
                  {"thinking_budget_tokens", "chat_template_kwargs", "parallel_tool_calls",
                   "prompt_cache_key", "safety_identifier", "modalities", "store",
                   "user", "metadata", "service_tier"});
        has_props("CompletionRequest",
                  {"suffix", "echo", "logprobs", "best_of", "logit_bias", "stream_options"});
        has_props("ResponsesRequest",
                  {"max_output_tokens", "reasoning", "text", "tool_choice", "parallel_tool_calls",
                   "truncation", "include", "metadata", "service_tier", "user"});
        has_props("AnthropicMessageRequest",
                  {"thinking", "output_config", "stop_sequences", "top_k", "tool_choice",
                   "metadata", "service_tier"});
        has_props("AnthropicCountTokensRequest",
                  {"model", "messages", "system", "tools", "tool_choice", "thinking", "output_config"});
        for (const char* p : {"/v1/chat/completions", "/v1/completions", "/v1/responses",
                              "/v1/messages", "/v1/messages/count_tokens"}) {
            const Json& r = doc.at("paths").at(p).at("post").at("responses");
            SEPPIA_TEST_CHECK(r.contains("405") && r.contains("413") && r.contains("503"));
        }
    }
}

void test_cache_prompt_all_four_endpoints() {
    {
        const serve::Json empty = serve::Json::object();
        SEPPIA_TEST_CHECK(!serve::parse_bool_field(empty, "cache_prompt").has_value());
        SEPPIA_TEST_CHECK(
            !serve::parse_bool_field(serve::Json{{"cache_prompt", nullptr}}, "cache_prompt")
                 .has_value());
        SEPPIA_TEST_CHECK(
            serve::parse_bool_field(serve::Json{{"cache_prompt", true}}, "cache_prompt") == true);
        SEPPIA_TEST_CHECK(
            serve::parse_bool_field(serve::Json{{"cache_prompt", false}}, "cache_prompt") == false);
        for (const serve::Json& bad : {serve::Json("false"), serve::Json(0), serve::Json(1),
                                       serve::Json::array(), serve::Json::object()}) {
            bool threw = false;
            try {
                (void)serve::parse_bool_field(serve::Json{{"cache_prompt", bad}}, "cache_prompt");
            } catch (const serve::BadRequest& e) {
                threw = (e.status == 400 && e.param == std::optional<std::string>("cache_prompt"));
            }
            SEPPIA_TEST_CHECK(threw);
        }
    }

    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("qwen4-cp", fmt, "</think>ok<|im_end|>"), fmt);

    const auto check_invalid_types = [&](const char* path, const Json& base, bool is_anthropic) {
        for (const Json& bad :
             {Json("false"), Json(0), Json(1), Json::array(), Json::object()}) {
            Json req = base;
            req["cache_prompt"] = bad;
            const Json err = post_json(ts.cli, path, req, 400);
            if (is_anthropic) {
                SEPPIA_TEST_EQ(err.at("type").get<std::string>(), std::string("error"));
                SEPPIA_TEST_EQ(err.at("error").at("type").get<std::string>(),
                               std::string("invalid_request_error"));
            } else {
                check_openai_error(err, "invalid_request_error", 0, "cache_prompt");
            }
        }
    };

    const Json chat_base = {
        {"model", "qwen4-cp"},
        {"max_tokens", 8},
        {"messages", Json::array({{{"role", "user"}, {"content", "hello world"}}})},
    };
    check_invalid_types("/v1/chat/completions", chat_base, false);

    {
        (void)post_json(ts.cli, "/v1/chat/completions", chat_base);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, true);

        Json null_req = chat_base;
        null_req["cache_prompt"] = nullptr;
        (void)post_json(ts.cli, "/v1/chat/completions", null_req);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, true);

        Json true_req = chat_base;
        true_req["cache_prompt"] = true;
        (void)post_json(ts.cli, "/v1/chat/completions", true_req);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, true);

        Json false_req = chat_base;
        false_req["messages"].push_back({{"role", "assistant"}, {"content", "ok"}});
        false_req["messages"].push_back({{"role", "user"}, {"content", "bypass me"}});
        false_req["cache_prompt"] = false;
        const Json res = post_json(ts.cli, "/v1/chat/completions", false_req);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
        SEPPIA_TEST_EQ(ts.engine.calls().back().checkpoint_split_count, 0);
        SEPPIA_TEST_EQ(
            res.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 0);

        Json stream_false = false_req;
        stream_false["stream"] = true;
        stream_false["stream_options"] = {{"include_usage", true}};
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(ts.cli, "/v1/chat/completions", stream_false.dump(), 200).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
        SEPPIA_TEST_EQ(
            chunks.back().at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(),
            0);
    }

    const Json comp_base = {{"model", "qwen4-cp"}, {"prompt", "once upon a time"}, {"max_tokens", 8}};
    check_invalid_types("/v1/completions", comp_base, false);
    {
        (void)post_json(ts.cli, "/v1/completions", comp_base);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, true);

        Json comp_false = comp_base;
        comp_false["prompt"] = "once upon a time in space";
        comp_false["cache_prompt"] = false;
        const Json res = post_json(ts.cli, "/v1/completions", comp_false);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
        SEPPIA_TEST_EQ(
            res.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 0);

        Json comp_stream = comp_false;
        comp_stream["stream"] = true;
        comp_stream["stream_options"] = {{"include_usage", true}};
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(ts.cli, "/v1/completions", comp_stream.dump(), 200).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
    }

    const Json resp_base = {
        {"model", "qwen4-cp"},
        {"input", "tell me a joke"},
        {"max_output_tokens", 8},
    };
    check_invalid_types("/v1/responses", resp_base, false);
    {
        (void)post_json(ts.cli, "/v1/responses", resp_base);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, true);

        Json resp_false = resp_base;
        resp_false["cache_prompt"] = false;
        const Json res = post_json(ts.cli, "/v1/responses", resp_false);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
        SEPPIA_TEST_EQ(
            res.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(), 0);

        Json resp_stream = resp_false;
        resp_stream["stream"] = true;
        const auto sres = post_raw(ts.cli, "/v1/responses", resp_stream.dump(), 200);
        SEPPIA_TEST_CHECK(sres.body.find("response.completed") != std::string::npos);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
    }

    const Json anth_base = {
        {"model", "qwen4-cp"},
        {"max_tokens", 8},
        {"system",
         Json::array({{{"type", "text"},
                       {"text", "System instructions with explicit cache breakpoint."},
                       {"cache_control", {{"type", "ephemeral"}}}}})},
        {"messages",
         Json::array({{{"role", "user"},
                       {"content",
                        Json::array({{{"type", "text"},
                                      {"text", "First question with cache_control."},
                                      {"cache_control", {{"type", "ephemeral"}}}}})}}})},
    };
    check_invalid_types("/v1/messages", anth_base, true);
    check_invalid_types("/v1/messages/count_tokens", anth_base, true);
    {
        Json anth_false = anth_base;
        anth_false["cache_prompt"] = false;
        const Json res = post_json(ts.cli, "/v1/messages", anth_false);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
        SEPPIA_TEST_EQ(ts.engine.calls().back().checkpoint_split_count, 0);
        SEPPIA_TEST_EQ(res.at("usage").at("cache_creation_input_tokens").get<int>(), 0);
        SEPPIA_TEST_EQ(res.at("usage").at("cache_read_input_tokens").get<int>(), 0);

        Json anth_stream_false = anth_false;
        anth_stream_false["stream"] = true;
        const auto sres = post_raw(ts.cli, "/v1/messages", anth_stream_false.dump(), 200);
        SEPPIA_TEST_CHECK(sres.body.find("\"cache_creation_input_tokens\":0") != std::string::npos);
        SEPPIA_TEST_CHECK(sres.body.find("\"cache_read_input_tokens\":0") != std::string::npos);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, false);
        SEPPIA_TEST_EQ(ts.engine.calls().back().checkpoint_split_count, 0);

        const Json res_cached = post_json(ts.cli, "/v1/messages", anth_base);
        SEPPIA_TEST_EQ(ts.engine.calls().back().cache_prompt, true);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().checkpoint_split_count >= 1);
        SEPPIA_TEST_CHECK(res_cached.at("usage").at("cache_creation_input_tokens").get<int>() > 0);
    }
}

void test_models_root_alias_and_strict_alternation_http() {
    constexpr std::string_view k_strict_tmpl =
        "{%- if messages[0]['role'] == 'system' -%}"
        "<s>[SYSTEM_PROMPT]{{ messages[0]['content'] }}[/SYSTEM_PROMPT]"
        "{%- set loop_messages = messages[1:] -%}"
        "{%- else -%}<s>{%- set loop_messages = messages -%}{%- endif -%}"
        "{%- set ns = namespace(index=0) -%}"
        "{%- for m in loop_messages -%}"
        "{%- if not (m.role == 'tool' or (m.role == 'assistant' and m.tool_calls is defined and m.tool_calls)) -%}"
        "{%- if (m['role'] == 'user') != (ns.index % 2 == 0) -%}"
        "{{- raise_exception('After the optional system message, conversation roles must alternate user and assistant roles except for tool calls and results.') -}}"
        "{%- endif -%}"
        "{%- set ns.index = ns.index + 1 -%}"
        "{%- endif -%}"
        "{%- if m.role == 'user' -%}[INST]{{ m.content }}[/INST]"
        "{%- elif m.role == 'assistant' -%}{{ m.content }}</s>"
        "{%- elif m.role == 'tool' -%}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]"
        "{%- endif -%}{%- endfor -%}";

    constexpr std::array<std::string_view, 8> k_specs = {
        "<s>", "</s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[INST]", "[/INST]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
    };
    text::ChatDialect dial{};
    dial.normalize_content_parts = true;
    dial.optional_stops = {"</s>"};
    const text::ChatFormat fmt = test::make_chat_format(k_specs, k_strict_tmpl, dial);
    TestServer ts(make_reply_cfg("pi-model", fmt, "ok</s>"), fmt);

    const auto r_v1 = ts.cli.Get("/v1/models");
    const auto r_root = ts.cli.Get("/models");
    SEPPIA_TEST_CHECK(r_v1 && r_v1->status == 200);
    SEPPIA_TEST_CHECK(r_root && r_root->status == 200);
    SEPPIA_TEST_EQ(Json::parse(r_root->body), Json::parse(r_v1->body));

    const auto r_head = ts.cli.Head("/models");
    SEPPIA_TEST_CHECK(r_head && r_head->status == 200 && r_head->body.empty());

    const auto r_card_v1 = ts.cli.Get("/v1/models/pi-model");
    const auto r_card_root = ts.cli.Get("/models/pi-model");
    SEPPIA_TEST_CHECK(r_card_v1 && r_card_v1->status == 200);
    SEPPIA_TEST_CHECK(r_card_root && r_card_root->status == 200);
    SEPPIA_TEST_EQ(Json::parse(r_card_root->body), Json::parse(r_card_v1->body));

    const auto r_missing = ts.cli.Get("/models/no-such-model");
    SEPPIA_TEST_CHECK(r_missing && r_missing->status == 404);

    const auto r_reserved = ts.cli.Get("/models/load");
    SEPPIA_TEST_CHECK(r_reserved && r_reserved->status == 404);

    const Json pi_req = {
        {"model", "pi-model"},
        {"messages",
         Json::array({
             {{"role", "developer"}, {"content", "System 1"}},
             {{"role", "system"}, {"content", "System 2"}},
             {{"role", "user"}, {"content", "Hello"}},
             {{"role", "user"}, {"content", "More context"}},
         })},
        {"max_tokens", 8},
    };
    const Json pi_res = post_ok_checked(ts.cli, "/v1/chat/completions", pi_req);
    SEPPIA_TEST_EQ(pi_res.at("model").get<std::string>(), "pi-model");
}

void test_p0_serve_tsan_shutdown_and_concurrent_close() {
    const text::ChatFormat fmt = make_qwen4_chat_format();

    {
        for (int round = 0; round < 6; ++round) {
            serve::RouterOptions ropts;
            ropts.max_loaded_models = 1;
#ifndef _WIN32
            ropts.ram_park_budget_bytes = std::size_t{1} << 28;
            ropts.park_monitor_interval_ms = 5;
#endif
            serve::ModelSpec spec;
            spec.id = "close-race-model";
            spec.device_indices = {0};
            spec.max_model_len = 2048;

            serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) {
                ContractConfig cfg;
                cfg.model_id = s.id;
                cfg.max_ctx_tokens = 2048;
#ifndef _WIN32
                cfg.supports_ram_park = true;
#endif
                return serve::LoadedModel{std::make_unique<ContractEngine>(std::move(cfg)), fmt};
            });
            SEPPIA_TEST_CHECK(router.load("close-race-model").ok());

            constexpr int k_closers = 4;
            std::barrier gate(k_closers);
            std::vector<std::thread> threads;
            threads.reserve(k_closers);
            for (int i = 0; i < k_closers; ++i) {
                threads.emplace_back([&] {
                    gate.arrive_and_wait();
                    router.close();
                });
            }
            for (std::thread& t : threads) t.join();
        }
    }

    {
        for (int round = 0; round < 6; ++round) {
            serve::StatsHistory hist(16, 10);
            hist.start_sampler(
                [] {
                    serve::HistorySample s{};
                    s.decode_tok_s = 123.0;
                    return s;
                },
                10);

            constexpr int k_threads = 5;
            std::barrier gate(k_threads);
            std::vector<std::thread> threads;
            threads.reserve(k_threads);
            threads.emplace_back([&] {
                gate.arrive_and_wait();
                for (int i = 0; i < 8; ++i) {
                    hist.start_sampler(
                        [] {
                            serve::HistorySample s{};
                            s.decode_tok_s = 45.0;
                            return s;
                        },
                        10 + (i % 3) * 5);
                }
            });
            threads.emplace_back([&] {
                gate.arrive_and_wait();
                for (int i = 0; i < 32; ++i) {
                    SEPPIA_TEST_CHECK(hist.interval_s() > 0.0);
                    (void)hist.history_json();
                }
            });
            for (int c = 0; c < 3; ++c) {
                threads.emplace_back([&] {
                    gate.arrive_and_wait();
                    for (int i = 0; i < 8; ++i) hist.stop_sampler();
                });
            }
            for (std::thread& t : threads) t.join();
            hist.stop_sampler();
        }
    }

    {
        std::mutex factory_mu;
        std::condition_variable factory_cv;
        bool in_factory = false;
        bool release_factory = false;

        serve::ModelSpec spec;
        spec.id = "swap-shutdown-model";
        spec.device_indices = {0};
        spec.max_model_len = 2048;

        serve::RouterOptions ropts;
        ropts.max_loaded_models = 1;
        ropts.queue_timeout_s = 5.0;
        serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) {
            {
                std::unique_lock lk(factory_mu);
                in_factory = true;
                factory_cv.notify_all();
                factory_cv.wait(lk, [&] { return release_factory; });
            }
            ContractConfig cfg = make_reply_cfg(s.id, fmt, "</think>ok<|im_end|>");
            return serve::LoadedModel{std::make_unique<ContractEngine>(std::move(cfg)), fmt};
        });

        serve::ServerOptions sopts;
        sopts.model_id = "swap-shutdown-model";
        serve::Server server(router, sopts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        const int port = server.port();
        std::thread srv_thread([&] { (void)server.listen(); });

        std::thread client_thread([&] {
            httplib::Client cli("127.0.0.1", port);
            cli.set_read_timeout(5, 0);
            const Json req = {
                {"model", "swap-shutdown-model"},
                {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                {"max_tokens", 8},
            };
            (void)cli.Post("/v1/chat/completions", req.dump(), "application/json");
        });

        {
            std::unique_lock lk(factory_mu);
            factory_cv.wait(lk, [&] { return in_factory; });
            release_factory = true;
            factory_cv.notify_all();
        }
        server.begin_drain(0.0);
        client_thread.join();
        srv_thread.join();
    }
}

void test_f4e_agentic_protocols_prefix_splits_tenant_and_image_cache() {
    const text::ChatFormat qfmt = make_qwen4_chat_format();
    constexpr std::string_view k_tiny_png_b64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    {
        SEPPIA_TEST_EQ(serve::anthropic_stop_reason(std::string("tool_calls"), true),
                       std::string("tool_use"));
        SEPPIA_TEST_EQ(serve::anthropic_stop_reason(std::string("stop"), true),
                       std::string("stop_sequence"));

        text::Completion comp;
        comp.finish_reason = "tool_calls";
        comp.stop_sequence = "</tool_call>";
        comp.tool_calls.push_back(text::ToolCall{
            .id = "call_1234567890abcdef",
            .name = "search",
            .arguments = R"({"q":"hello"})",
        });
        comp.tool_calls.push_back(text::ToolCall{
            .id = "toolu_already_ok",
            .name = "ping",
            .arguments = "",
        });
        const Json anth_msg = serve::anthropic_message_json("msg_1", "qwen4", comp, 10, 5);
        SEPPIA_TEST_EQ(anth_msg.at("stop_reason").get<std::string>(), std::string("tool_use"));
        SEPPIA_TEST_CHECK(anth_msg.at("content").at(0).at("id").get<std::string>().starts_with("toolu_"));
        SEPPIA_TEST_EQ(anth_msg.at("content").at(1).at("id").get<std::string>(),
                       std::string("toolu_already_ok"));

        text::Completion deep_comp;
        deep_comp.finish_reason = "tool_calls";
        deep_comp.tool_calls.push_back(text::ToolCall{
            .id = "call_deep",
            .name = "deep",
            .arguments = std::string(100, '[') + "1" + std::string(100, ']'),
        });
        const Json deep_msg = serve::anthropic_message_json("msg_2", "qwen4", deep_comp, 10, 5);
        SEPPIA_TEST_CHECK(deep_msg.at("content").at(0).at("input").is_object());

        const Json oai_msg = serve::completion_json("cmpl_1", 1, "qwen4", comp, 10, 5);
        SEPPIA_TEST_EQ(oai_msg.at("choices").at(0).at("message").at("tool_calls").at(1)
                           .at("function").at("arguments").get<std::string>(),
                       std::string("{}"));
        SEPPIA_TEST_CHECK(!oai_msg.at("choices").at(0).at("message").contains("reasoning_content"));
        SEPPIA_TEST_CHECK(!oai_msg.contains("timings"));

        const Json resp_msg = serve::responses_object_json("resp_1", 1, "qwen4", comp, 10, 5);
        SEPPIA_TEST_EQ(resp_msg.at("output").at(1).at("arguments").get<std::string>(),
                       std::string("{}"));
    }

    {
        const Json anth_req = {
            {"model", "qwen4"},
            {"max_tokens", 32},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "check screenshot"}},
                 {{"role", "assistant"},
                  {"content",
                   Json::array({{{"type", "tool_use"},
                                 {"id", "toolu_img1"},
                                 {"name", "screenshot"},
                                 {"input", Json::object()}}})}},
                 {{"role", "user"},
                  {"content",
                   Json::array({{{"type", "tool_result"},
                                 {"tool_use_id", "toolu_img1"},
                                 {"content",
                                  Json::array({
                                      {{"type", "text"}, {"text", "captured"}},
                                      {{"type", "image"},
                                       {"source",
                                        {{"type", "base64"},
                                         {"media_type", "image/png"},
                                         {"data", std::string(k_tiny_png_b64)}}}},
                                  })}}})}},
             })},
        };
        const Json chat = serve::anthropic_to_chat_body(anth_req);
        SEPPIA_TEST_EQ(chat.at("messages").size(), std::size_t{3});
        const Json& tool_msg = chat.at("messages").at(2);
        SEPPIA_TEST_EQ(tool_msg.at("role").get<std::string>(), std::string("tool"));
        SEPPIA_TEST_EQ(tool_msg.at("tool_call_id").get<std::string>(), std::string("toolu_img1"));
        SEPPIA_TEST_CHECK(tool_msg.at("content").is_array());
        SEPPIA_TEST_EQ(tool_msg.at("content").size(), std::size_t{2});

        const Json resp_req = {
            {"model", "qwen4"},
            {"max_output_tokens", 32},
            {"input",
             Json::array({
                 {{"role", "user"}, {"content", "check"}},
                 {{"type", "function_call"},
                  {"call_id", "fc_1"},
                  {"name", "screenshot"},
                  {"arguments", "{}"}},
                 {{"type", "function_call_output"},
                  {"call_id", "fc_1"},
                  {"output",
                   Json::array({
                       {{"type", "input_text"}, {"text", "done"}},
                       {{"type", "input_image"},
                        {"image_url", "data:image/png;base64," + std::string(k_tiny_png_b64)}},
                   })}},
             })},
        };
        const Json rchat = serve::responses_to_chat_body(resp_req);
        SEPPIA_TEST_EQ(rchat.at("messages").size(), std::size_t{3});
        SEPPIA_TEST_EQ(rchat.at("messages").at(2).at("role").get<std::string>(), std::string("tool"));
        SEPPIA_TEST_EQ(rchat.at("messages").at(2).at("tool_call_id").get<std::string>(),
                       std::string("fc_1"));
    }

    {
        const Json multi_turn = {
            {"model", "qwen4"},
            {"max_tokens", 32},
            {"messages",
             Json::array({
                 {{"role", "system"}, {"content", "You are a helpful coding assistant with many rules."}},
                 {{"role", "user"}, {"content", "First question about prefix caching behavior."}},
                 {{"role", "assistant"},
                  {"reasoning_content", "Let me think carefully about the first question."},
                  {"content", "Here is the first answer."}},
                 {{"role", "user"}, {"content", "Follow-up second question."}},
             })},
        };
        const serve::ChatRequest parsed = serve::parse_request(multi_turn, qfmt, 4096);
        SEPPIA_TEST_CHECK(parsed.checkpoint_split_count > 0);

        serve::CacheBreakpointPlan plan{};
        const Json tool_cache_anth = {
            {"model", "qwen4"},
            {"max_tokens", 32},
            {"tools",
             Json::array({{{"name", "read_file"},
                           {"description", "Read a file from disk by absolute path"},
                           {"input_schema",
                            {{"type", "object"},
                             {"properties", {{"path", {{"type", "string"}}}}},
                             {"required", Json::array({"path"})}}},
                           {"cache_control", {{"type", "ephemeral"}}}}})},
            {"messages", Json::array({{{"role", "user"}, {"content", "Read /tmp/a.txt"}}})},
        };
        const Json tool_chat = serve::anthropic_to_chat_body(tool_cache_anth, true, &plan);
        SEPPIA_TEST_CHECK(plan.has_tools_breakpoint);
        serve::ParseOptions popts{};
        popts.cache_plan = &plan;
        const serve::ChatRequest tp = serve::parse_request(tool_chat, qfmt, 4096, {}, {}, popts);
        SEPPIA_TEST_CHECK(tp.has_explicit_cache_control);
        SEPPIA_TEST_CHECK(tp.checkpoint_split_count > 0);
        SEPPIA_TEST_CHECK(tp.checkpoint_splits[0] > 0);
    }

    {
        const Json chunk = serve::chunk_json(
            "cmpl_c", 1, "qwen4", Json{{"content", "hi"}}, std::nullopt, true);
        SEPPIA_TEST_CHECK(!chunk.contains("x_completion_tokens"));
        SEPPIA_TEST_CHECK(!chunk.contains("timings"));

        struct StringSink final : serve::SseSink {
            std::string buf;
            void write(std::string_view payload) override { buf.append(payload); }
        } sink;
        auto writer = serve::make_responses_sse_writer(sink, "resp_sse", 1, "qwen4", 10);
        text::Delta d1;
        d1.tool_call = text::ToolCallDelta{
            .index = 0,
            .id = std::string("call_1"),
            .name = std::string("search"),
            .arguments = R"({"q":"a"})",
        };
        writer->write_delta(d1, 3);
        text::Delta d2;
        d2.content = "after tool";
        writer->write_delta(d2, 5);
        writer->finish(std::string("tool_calls"), std::nullopt, 5);

        std::size_t added_fn_count = 0;
        std::size_t pos = 0;
        while ((pos = sink.buf.find("\"type\":\"function_call\"", pos)) != std::string::npos) {
            ++added_fn_count;
            pos += 22;
        }
        SEPPIA_TEST_CHECK(added_fn_count <= 3);
        SEPPIA_TEST_CHECK(sink.buf.find("\"name\":\"\"") == std::string::npos);
    }

    {
        const Json pck_req = {
            {"model", "qwen4"},
            {"max_tokens", 16},
            {"prompt_cache_key", "tenant-session-42"},
            {"service_tier", "priority"},
            {"parallel_tool_calls", false},
            {"tools",
             Json::array({{{"type", "function"},
                           {"function",
                            {{"name", "ping"},
                             {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}}})},
            {"messages", Json::array({{{"role", "user"}, {"content", "ping"}}})},
        };
        const serve::ChatRequest r = serve::parse_request(pck_req, qfmt, 4096);
        SEPPIA_TEST_CHECK(r.tool_choice.enforce_single_call);

        Json bad_tier = pck_req;
        bad_tier["service_tier"] = "bogus_tier";
        SEPPIA_TEST_THROWS((void)serve::parse_request(bad_tier, qfmt, 4096), serve::BadRequest);

        Json long_pck = pck_req;
        long_pck["prompt_cache_key"] = std::string(300, 'a');
        SEPPIA_TEST_THROWS((void)serve::parse_request(long_pck, qfmt, 4096), serve::BadRequest);

        const Json bad_anth_tier = {
            {"model", "qwen4"},
            {"max_tokens", 16},
            {"service_tier", "bogus_tier"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        SEPPIA_TEST_THROWS((void)serve::anthropic_to_chat_body(bad_anth_tier), serve::BadRequest);

        const Json bad_resp_tier = {{"model", "qwen4"}, {"input", "hi"}, {"service_tier", "bogus"}};
        SEPPIA_TEST_THROWS((void)serve::responses_to_chat_body(bad_resp_tier), serve::BadRequest);
        const Json bad_resp_pck = {
            {"model", "qwen4"}, {"input", "hi"}, {"prompt_cache_key", std::string(257, 'k')}};
        SEPPIA_TEST_THROWS((void)serve::responses_to_chat_body(bad_resp_pck), serve::BadRequest);

        text::Completion tool_with_stop{};
        tool_with_stop.finish_reason = "tool_calls";
        tool_with_stop.stop_sequence = "STOP";
        tool_with_stop.tool_calls.push_back(
            text::ToolCall{.id = "call_1", .name = "ping", .arguments = "{}"});
        const Json amsg = serve::anthropic_message_json("a_sr", "qwen4", tool_with_stop, 10, 4);
        SEPPIA_TEST_EQ(amsg.at("stop_reason").get<std::string>(), std::string("tool_use"));
        SEPPIA_TEST_CHECK(amsg.at("stop_sequence").is_null());
    }

    {
        const std::string prefix(128, 'x');
        const auto k1 = serve::derive_tenant_key(prefix + "-tenant-a", "", tier::CacheIsolation::tenant);
        const auto k2 = serve::derive_tenant_key(prefix + "-tenant-b", "", tier::CacheIsolation::tenant);
        SEPPIA_TEST_CHECK(k1.parkable && k2.parkable && k1.ns != 0 && k2.ns != 0);
        SEPPIA_TEST_CHECK(k1.ns != k2.ns);

        serve::ImageCache cache(serve::ImageCacheConfig{.enabled = true, .max_entries = 16});
        const std::string uri = "data:image/png;base64," + std::string(k_tiny_png_b64);
        const image::Limits lim{};
        (void)cache.decode_data_uri(uri, lim, 1);
        (void)cache.decode_data_uri(uri, lim, 1);
        SEPPIA_TEST_EQ(cache.stats().hits, uint64_t{1});
        SEPPIA_TEST_EQ(cache.stats().misses, uint64_t{1});
        (void)cache.decode_data_uri(uri, lim, 2);
        SEPPIA_TEST_EQ(cache.stats().misses, uint64_t{2});

        const Json img_smuggle_comp = {
            {"model", "qwen4"},
            {"max_tokens", 8},
            {"prompt", std::string(qfmt.dialect().image_placeholder)},
        };
        if (!qfmt.dialect().image_placeholder.empty()) {
            SEPPIA_TEST_THROWS((void)serve::parse_completions_request(img_smuggle_comp, qfmt, 4096),
                               serve::BadRequest);
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("serve_openai_spec", [] {
        test_sampling_params_and_validation();
        test_tool_choice_and_parallel_tool_calls();
        test_responses_and_anthropic_extensions();
        test_cors_preflight_with_api_key();
        test_stop_length_errors_and_response_format();
        test_chat_completions_timings();
        test_anthropic_branch_checkpoint_split();
        test_multi_turn_prior_turn_checkpoint_split();
        test_single_turn_prefix_extension_checkpoint_split_all_mod16();
        test_context_length_exceeded_message();
        test_logprobs_suite();
        test_thinking_answer_reserve_and_loop_guard();
        test_legacy_completions_and_openrouter_compliance();
        test_api_key_cache_isolation_modes();
        test_vision_chunk_clamp_and_invalid_arg_http400();
        test_vision_deferred_f32_and_sliced_small_chunk();
        test_vision_multi_size_http_matrix();
        test_openapi_spec_endpoint();
        test_wave_r5_cross_protocol_parity();
        test_cache_prompt_all_four_endpoints();
        test_models_root_alias_and_strict_alternation_http();
        test_p0_serve_tsan_shutdown_and_concurrent_close();
        test_f4e_agentic_protocols_prefix_splits_tenant_and_image_cache();
    });
}
