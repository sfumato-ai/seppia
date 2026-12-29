#include "family_laws_cpu.h"

#include "gguf_writer.h"
#include "serve_fixture.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test::laws {
namespace {

using Json = nlohmann::json;

void write_minimal_arch_gguf(const std::filesystem::path& path, std::string_view arch) {
    GgufWriter w;
    w.header(0, 7);
    const std::string pfx = std::string(arch) + ".";
    w.kv_str("general.architecture", arch);
    w.kv_u32(pfx + "block_count", 4u);
    w.kv_u32(pfx + "embedding_length", 256u);
    w.kv_u32(pfx + "attention.head_count", 4u);
    w.kv_u32(pfx + "attention.head_count_kv", 2u);
    w.kv_u32(pfx + "feed_forward_length", 512u);
    w.kv_f32(pfx + "rope.freq_base", 10000.0f);
    w.pad_to(32);
    w.write_to(path);
}

text::Completion parse_with_chunk_size(const text::ChatFormat& fmt,
                                       std::span<const int32_t> tokens,
                                       std::span<const int32_t> prefill_ids,
                                       const text::StreamOptions& opts, int chunk_size) {
    text::StreamParser sp = fmt.parser(prefill_ids, opts);
    std::vector<text::Delta> deltas;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (sp.finished()) break;
        sp.feed(tokens[i], deltas);
        if (chunk_size > 1 && ((i + 1) % static_cast<std::size_t>(chunk_size)) == 0) {
            (void)text::merge_deltas(deltas);
        }
    }
    sp.finish(deltas);
    return sp.result();
}

void verify_stream_split_parity(const text::ChatFormat& fmt, std::span<const int32_t> tokens,
                                std::span<const int32_t> prefill_ids,
                                const text::StreamOptions& opts) {
    const text::Completion sync = parse_with_chunk_size(fmt, tokens, prefill_ids, opts, 1);
    for (int split : std::array<int, 4>{1, 2, 3, 7}) {
        const text::Completion streamed =
            parse_with_chunk_size(fmt, tokens, prefill_ids, opts, split);
        SEPPIA_TEST_EQ(streamed.content, sync.content);
        SEPPIA_TEST_EQ(streamed.reasoning_content, sync.reasoning_content);
        SEPPIA_TEST_EQ(streamed.tool_calls.size(), sync.tool_calls.size());
        for (std::size_t i = 0; i < sync.tool_calls.size(); ++i) {
            SEPPIA_TEST_EQ(streamed.tool_calls[i].name, sync.tool_calls[i].name);
            SEPPIA_TEST_EQ(streamed.tool_calls[i].arguments, sync.tool_calls[i].arguments);
        }
    }
}

bool has_sse_event(const std::vector<NamedSseEvent>& events, std::string_view name) {
    return std::any_of(events.begin(), events.end(),
                       [&](const NamedSseEvent& e) { return e.event == name; });
}

void verify_sdk_wire_for_family(const models::Family& fam, const synthetic::SyntheticFamily& sf,
                                MatrixLedger& ledger) {
    const text::ChatFormat fmt = synthetic::build_chat_format(sf);
    const std::string model_id = std::string(fam.name) + "-wire-golden";
    const text::ChatDialect& d = fmt.dialect();
    std::string reply = "Hello from wire golden.";
    if (d.framing == text::ChatFraming::structured_header) {
        reply = std::string(d.turn_open) + std::string(d.text_channel) + reply;
    } else if (d.framing == text::ChatFraming::recipient_header) {
        reply = std::string(d.turn_open) + std::string(d.recipient_prefix) +
                std::string(d.text_channel) + std::string(d.message_sep) + reply;
    }
    if (!d.required_stops[0].empty()) reply += std::string(d.required_stops[0]);
    ContractConfig cfg = make_reply_cfg(model_id, fmt, std::move(reply));

    serve::ServerOptions sopts{};
    sopts.model_id = model_id;
    sopts.max_model_len = 4096;
    TestServer ts(std::move(cfg), fmt, sopts);
    ts.engine.set_supports_logprobs(fam.caps.supports_logprobs);

    {
        const Json count_req = {
            {"model", model_id},
            {"messages", Json::array({{{"role", "user"}, {"content", "Inspect build status"}}})},
        };
        const Json count_res = post_json(
            ts.cli, "/v1/messages/count_tokens", count_req, 200,
            {{"anthropic-version", "2023-06-01"}, {"x-api-key", "test-key"}});
        SEPPIA_TEST_CHECK(count_res.at("input_tokens").get<int>() > 0);

        const Json msg_req = {
            {"model", model_id},
            {"max_tokens", 64},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "Run check"}}})},
        };
        const httplib::Response sse_res = post_raw(
            ts.cli, "/v1/messages", msg_req.dump(), 200,
            {{"anthropic-version", "2023-06-01"}});
        const auto events = parse_named_sse(sse_res.body);
        SEPPIA_TEST_CHECK(has_sse_event(events, "message_start"));
        SEPPIA_TEST_CHECK(has_sse_event(events, "message_stop"));
        ledger.record_positive("M1", fam.name, "sdk_wire_claude_code", OracleKind::golden_wire, 3);
    }

    {
        const Json resp_req = {
            {"model", model_id},
            {"input", "Summarize diff"},
            {"max_output_tokens", 64},
        };
        const Json resp_sync = post_json(ts.cli, "/v1/responses", resp_req, 200);
        SEPPIA_TEST_EQ(resp_sync.at("object").get<std::string>(), std::string("response"));
        SEPPIA_TEST_CHECK(resp_sync.at("output").is_array());
        SEPPIA_TEST_CHECK(resp_sync.at("usage").at("input_tokens_details").contains("cached_tokens"));

        Json resp_stream = resp_req;
        resp_stream["stream"] = true;
        const auto events =
            parse_named_sse(post_raw(ts.cli, "/v1/responses", resp_stream.dump(), 200).body);
        SEPPIA_TEST_CHECK(has_sse_event(events, "response.created"));
        SEPPIA_TEST_CHECK(has_sse_event(events, "response.completed"));
        ledger.record_positive("M1", fam.name, "sdk_wire_openai_agents", OracleKind::golden_wire, 5);
    }

    {
        const Json msg_req = {
            {"model", model_id},
            {"max_tokens", 64},
            {"messages", Json::array({{{"role", "user"}, {"content", "Return ok"}}})},
        };
        const Json body = post_json(ts.cli, "/v1/messages", msg_req, 200,
                                    {{"anthropic-version", "2023-06-01"}});
        SEPPIA_TEST_EQ(body.at("type").get<std::string>(), std::string("message"));
        SEPPIA_TEST_CHECK(body.at("content").is_array());
        SEPPIA_TEST_CHECK(body.at("usage").contains("cache_read_input_tokens"));
        ledger.record_positive("M1", fam.name, "sdk_wire_anthropic", OracleKind::golden_wire, 3);
    }

    {
        const Json req = chat_req(
            model_id, "Edit main.cpp",
            {{"max_tokens", 64},
             {"stream", true},
             {"stream_options", {{"include_usage", true}}}});
        const std::string raw = post_raw(ts.cli, "/v1/chat/completions", req.dump(), 200).body;
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(raw, saw_done);
        SEPPIA_TEST_CHECK(saw_done);
        SEPPIA_TEST_CHECK(!chunks.empty());
        ledger.record_positive("M1", fam.name, "sdk_wire_cursor_cline", OracleKind::golden_wire, 2);
    }

    {
        const Json req = {
            {"model", model_id},
            {"input", "Patch failing test"},
            {"max_output_tokens", 64},
            {"reasoning", {{"effort", "low"}}},
            {"stream", true},
        };
        const auto events =
            parse_named_sse(post_raw(ts.cli, "/v1/responses", req.dump(), 200).body);
        SEPPIA_TEST_CHECK(!events.empty() && events.back().event == "response.completed");
        ledger.record_positive("M1", fam.name, "sdk_wire_codex_cli", OracleKind::golden_wire, 1);
    }

    {
        const Json models_res = get_json(ts.cli, "/v1/models", 200);
        SEPPIA_TEST_EQ(models_res.at("object").get<std::string>(), std::string("list"));
        SEPPIA_TEST_CHECK(!models_res.at("data").empty());

        const Json chat_res =
            post_json(ts.cli, "/v1/chat/completions", chat_req(model_id, "Status?"), 200);
        SEPPIA_TEST_EQ(chat_res.at("object").get<std::string>(), std::string("chat.completion"));

        (void)post_raw(ts.cli, "/v1/chat/completions", "{bad json", 400);
        ledger.record_positive("M1", fam.name, "sdk_wire_opencode", OracleKind::golden_wire, 3);
        ledger.record_negative("M1", fam.name, "sdk_wire_malformed_json",
                               RejectionKind::http_status, 1);
    }
}

}  // namespace

void run_family_caps_contract(MatrixLedger& ledger) {
    const auto all_families = models::families();
    const auto synths = synthetic::registered_families();
    std::size_t runtime_count = 0;

    TempDir tmp("seppia_family_caps");

    for (const models::Family& fam : all_families) {
        if (!fam.caps.has_runtime) continue;
        ++runtime_count;

        int checks = 0;
        SEPPIA_TEST_CHECK(!fam.name.empty());
        ++checks;
        SEPPIA_TEST_CHECK(fam.default_config != nullptr);
        ++checks;
        SEPPIA_TEST_CHECK(fam.probe_footprint != nullptr);
        ++checks;
        SEPPIA_TEST_CHECK(fam.chat_dialect != nullptr);
        ++checks;
        SEPPIA_TEST_CHECK(fam.caps.supported_kv_mask != 0);
        ++checks;
        SEPPIA_TEST_CHECK(fam.caps.supported_drafter_mask != 0);
        ++checks;
        SEPPIA_TEST_CHECK(fam.caps.supports_drafter(draft::Kind::none));
        ++checks;
        if (fam.caps.default_drafter != draft::Kind::none) {
            SEPPIA_TEST_CHECK(fam.caps.supports_drafter(fam.caps.default_drafter));
            ++checks;
        }
        SEPPIA_TEST_EQ(fam.caps.supports_sealkv(),
                       (fam.caps.supported_kv_mask & models::k_sealkv_mask) != 0);
        ++checks;
        SEPPIA_TEST_CHECK(fam.caps.batch.max_slots >= 1);
        ++checks;

        const synthetic::SyntheticFamily* sf = synthetic::find_family(fam.id);
        SEPPIA_TEST_CHECK(sf != nullptr);
        ++checks;
        SEPPIA_TEST_EQ(sf->name, fam.name);
        ++checks;
        SEPPIA_TEST_CHECK(sf->geometry != nullptr);
        ++checks;
        SEPPIA_TEST_CHECK(sf->geometry().meets_floor());
        ++checks;
        ledger.record_positive("M1", fam.name, "family_caps_invariants",
                               OracleKind::state_conservation, checks);

        int neg_kv = 0;
        for (kv::Format bad_kv : synthetic::unsupported_kv_formats(fam.caps)) {
            mem::MemoryPlan plan{};
            plan.resolved_kv_format = bad_kv;
            SEPPIA_TEST_THROWS(models::validate_family_plan(fam.id, plan), std::invalid_argument);
            ++neg_kv;
        }
        if (neg_kv > 0) {
            ledger.record_negative("M1", fam.name, "caps_reject_unsupported_kv",
                                   RejectionKind::exception, neg_kv);
        }

        int neg_draft = 0;
        for (draft::Kind bad_draft : synthetic::unsupported_drafters(fam.caps)) {
            mem::MemoryPlan plan{};
            plan.resolved_kv_format = synthetic::supported_kv_formats(fam.caps).front();
            plan.spec_plan = mem::SpecPlanSummary{.kind = bad_draft};
            SEPPIA_TEST_THROWS(models::validate_family_plan(fam.id, plan), std::invalid_argument);
            ++neg_draft;
        }
        if (neg_draft > 0) {
            ledger.record_negative("M1", fam.name, "caps_reject_unsupported_drafter",
                                   RejectionKind::exception, neg_draft);
        }

        if (!fam.caps.supports_peer_vram_experts) {
            mem::MemoryPlan peer_plan{};
            peer_plan.resolved_kv_format = synthetic::supported_kv_formats(fam.caps).front();
            peer_plan.expert_layers.push_back({.layer = 0, .peer_vram_slots = 1});
            SEPPIA_TEST_THROWS(models::validate_family_plan(fam.id, peer_plan),
                               std::invalid_argument);
            ledger.record_negative("M1", fam.name, "caps_reject_peer_vram",
                                   RejectionKind::exception, 1);
        }

        const auto fam_dir = tmp.child(fam.name);
        write_text_file(fam_dir / "config.json",
                        std::string("{\"model_type\":\"") + std::string(fam.name) +
                            "\",\"hidden_size\":256,\"num_hidden_layers\":2}");
        if (models::detect_model(fam_dir).family == fam.id) {
            if (const auto bad_kvs = synthetic::unsupported_kv_formats(fam.caps);
                !bad_kvs.empty()) {
                models::RuntimeConfig rc{};
                rc.model_path = fam_dir;
                rc.vision_mode = gpu::VisionMode::off;
                rc.profile.precision.kv = bad_kvs.front();
                SEPPIA_TEST_THROWS((void)models::open_model(rc, weights::edit::Plan{}),
                                   std::invalid_argument);
                ledger.record_negative("M1", fam.name, "open_model_reject_kv",
                                       RejectionKind::exception, 1);
            }
            if (const auto bad_drafts = synthetic::unsupported_drafters(fam.caps);
                !bad_drafts.empty()) {
                models::RuntimeConfig rc{};
                rc.model_path = fam_dir;
                rc.vision_mode = gpu::VisionMode::off;
                rc.profile.precision.kv = synthetic::supported_kv_formats(fam.caps).front();
                rc.profile.drafter = bad_drafts.front();
                SEPPIA_TEST_THROWS((void)models::open_model(rc, weights::edit::Plan{}),
                                   std::invalid_argument);
                ledger.record_negative("M1", fam.name, "open_model_reject_drafter",
                                       RejectionKind::exception, 1);
            }
        }
    }

    SEPPIA_TEST_EQ(synths.size(), runtime_count);
}

void run_non_runtime_reject_contract(MatrixLedger& ledger) {
    TempDir tmp("seppia_non_runtime_reject");
    constexpr std::array<std::pair<models::ArchFamily, std::string_view>, 3> k_non_runtime{{
        {models::ArchFamily::qwen3, "qwen3"},
        {models::ArchFamily::llama, "llama"},
        {models::ArchFamily::gemma, "gemma"},
    }};

    for (const auto& [expected_id, name] : k_non_runtime) {
        SEPPIA_TEST_CHECK(!models::has_runtime(expected_id));
        const models::Family* fam = models::probe_family(name);
        SEPPIA_TEST_CHECK(fam != nullptr && fam->id == expected_id);

        const auto gguf_path = tmp.child(std::string(name) + ".gguf");
        write_minimal_arch_gguf(gguf_path, name);
        const models::DetectedModel det = models::detect_model(gguf_path);
        SEPPIA_TEST_EQ(det.family, expected_id);
        SEPPIA_TEST_EQ(det.config.hidden, 256);

        models::RuntimeConfig rc{};
        rc.model_path = gguf_path;
        SEPPIA_TEST_THROWS((void)models::open_model(rc, weights::edit::Plan{}), std::runtime_error);
        ledger.record_negative("M1", name, "non_runtime_open_reject", RejectionKind::exception, 4);
    }
}

void run_u4_host_contract(const models::Family& fam, const synthetic::SyntheticFamily* sf,
                          MatrixLedger& ledger) {
    SEPPIA_TEST_CHECK(fam.chat_dialect != nullptr);
    SEPPIA_TEST_CHECK(sf != nullptr);

    const text::ChatFormat fmt = synthetic::build_chat_format(*sf);
    const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({
        {{"role", "user"}, {"content", "Check weather in Rome"}},
    });
    const nlohmann::ordered_json tools = nlohmann::ordered_json::array({
        {{"type", "function"},
         {"function",
          {{"name", "get_weather"},
           {"description", "Get current weather"},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"city", {{"type", "string"}}}}},
             {"required", nlohmann::ordered_json::array({"city"})}}}}}},
    });

    text::ChatOptions opts_think{};
    opts_think.enable_thinking = true;
    const text::RenderedPrompt rendered = fmt.render(msgs, tools, opts_think);
    SEPPIA_TEST_CHECK(!rendered.ids.empty());

    text::ChatOptions opts_no_think{};
    opts_no_think.enable_thinking = false;
    const text::RenderedPrompt rendered_no_think = fmt.render(msgs, tools, opts_no_think);
    SEPPIA_TEST_CHECK(!rendered_no_think.ids.empty());

    const text::ChatDialect& dialect = fmt.dialect();
    std::string utf8_raw = "Result caf\xc3\xa9 ```cpp\nint x = 1;\n``` STOP_HERE trailing";
    std::span<const int32_t> stop_prefill = rendered_no_think.prefill_ids;
    if (dialect.framing == text::ChatFraming::structured_header) {
        utf8_raw = std::string(dialect.turn_open) + std::string(dialect.text_channel) + utf8_raw;
        stop_prefill = {};
    } else if (dialect.framing == text::ChatFraming::recipient_header) {
        utf8_raw = std::string(dialect.turn_open) + std::string(dialect.recipient_prefix) +
                   std::string(dialect.text_channel) + std::string(dialect.message_sep) + utf8_raw;
        stop_prefill = {};
    }
    const std::vector<int32_t> utf8_ids = fmt.tokenizer().encode(utf8_raw, true);
    text::StreamOptions stop_opts{};
    stop_opts.stop = {"STOP", "STOP_HERE"};
    verify_stream_split_parity(fmt, utf8_ids, stop_prefill, stop_opts);
    const text::Completion stop_res =
        parse_with_chunk_size(fmt, utf8_ids, stop_prefill, stop_opts, 1);
    SEPPIA_TEST_CHECK(stop_res.content.find("caf\xc3\xa9") != std::string::npos);
    SEPPIA_TEST_CHECK(stop_res.content.find("trailing") == std::string::npos);

    text::GrammarCache grammar(fmt);
    text::ResponseFormat json_rf{};
    json_rf.kind = text::ResponseFormatKind::json_schema;
    json_rf.schema_json = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
    auto json_constraint = grammar.create_constraint(json_rf, rendered_no_think.prefill_ids);
    SEPPIA_TEST_CHECK(json_constraint != nullptr);

    text::ThinkingBudget guard_opts{};
    guard_opts.budget_tokens = 0;
    guard_opts.loop_ngram_tokens = text::limits::k_min_thinking_loop_ngram_tokens;
    guard_opts.max_new_tokens = 64;
    auto wrapped =
        grammar.wrap_thinking_budget(guard_opts, rendered.prefill_ids, json_constraint);
    SEPPIA_TEST_CHECK(wrapped != nullptr);

    int assertions = 8;

    if (sf->chat_samples != nullptr) {
        const synthetic::ChatSamples samples = sf->chat_samples();
        text::StreamOptions tool_opts{};
        tool_opts.tools = tools;
        tool_opts.parse_think_tags = true;
        tool_opts.parse_tool_calls = true;

        if (!samples.think_commentary_tool_raw.empty()) {
            const std::vector<int32_t> ids =
                fmt.tokenizer().encode(samples.think_commentary_tool_raw, true);
            verify_stream_split_parity(fmt, ids, rendered.prefill_ids, tool_opts);
            const text::Completion c =
                parse_with_chunk_size(fmt, ids, rendered.prefill_ids, tool_opts, 1);
            if (!samples.expected_think_substr.empty()) {
                SEPPIA_TEST_CHECK(c.reasoning_content.find(samples.expected_think_substr) !=
                                  std::string::npos);
                ++assertions;
            }
            if (!samples.expected_commentary_substr.empty()) {
                SEPPIA_TEST_CHECK(c.content.find(samples.expected_commentary_substr) !=
                                  std::string::npos);
                ++assertions;
            }
            if (!samples.expected_tool_name.empty()) {
                SEPPIA_TEST_CHECK(!c.tool_calls.empty());
                SEPPIA_TEST_EQ(c.tool_calls[0].name, samples.expected_tool_name);
                if (!samples.expected_tool_arg_val.empty()) {
                    SEPPIA_TEST_CHECK(c.tool_calls[0].arguments.find(samples.expected_tool_arg_val) !=
                                      std::string::npos);
                }
                assertions += 3;
            }
        }

        if (!samples.no_think_tool_raw.empty()) {
            const std::vector<int32_t> ids =
                fmt.tokenizer().encode(samples.no_think_tool_raw, true);
            verify_stream_split_parity(fmt, ids, rendered_no_think.prefill_ids, tool_opts);
            const text::Completion c =
                parse_with_chunk_size(fmt, ids, rendered_no_think.prefill_ids, tool_opts, 1);
            if (!samples.expected_tool_name.empty()) {
                SEPPIA_TEST_CHECK(!c.tool_calls.empty());
                SEPPIA_TEST_EQ(c.tool_calls[0].name, samples.expected_tool_name);
                assertions += 2;
            }
        }

        if (samples.has_recipient_xml_binding && !samples.mismatched_recipient_xml_raw.empty()) {
            const std::vector<int32_t> bad_ids =
                fmt.tokenizer().encode(samples.mismatched_recipient_xml_raw, true);
            const text::Completion bad =
                parse_with_chunk_size(fmt, bad_ids, rendered.prefill_ids, tool_opts, 1);
            SEPPIA_TEST_CHECK(bad.tool_calls.empty() ||
                              bad.tool_calls[0].name != samples.expected_tool_name);
            ledger.record_negative("M1", fam.name, "U4_recipient_xml_mismatch_reject",
                                   RejectionKind::exception, 1);
        }
    }

    ledger.record_positive("M1", fam.name, "U4_host_chat_grammar", OracleKind::roundtrip,
                           assertions);
}

void run_sdk_wire_replay_golden(MatrixLedger& ledger) {
    for (const models::Family& fam : models::families()) {
        if (!fam.caps.has_runtime) continue;
        const synthetic::SyntheticFamily* sf = synthetic::find_family(fam.id);
        SEPPIA_TEST_CHECK(sf != nullptr);
        verify_sdk_wire_for_family(fam, *sf, ledger);
    }
}

}  // namespace seppia::test::laws
