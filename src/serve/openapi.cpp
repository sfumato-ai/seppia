#include "serve/openapi.h"

#include "serve/i18n.h"
#include "serve/openai.h"
#include "serve/routes.h"
#include "seppia/types.h"

#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

namespace seppia::serve {
namespace {

Json prim(std::string_view type) { return Json{{"type", type}}; }

Json nullable(std::string_view type) { return Json{{"type", Json::array({type, "null"})}}; }

Json str_const(std::string_view value) { return Json{{"type", "string"}, {"const", value}}; }

Json str_enum(std::initializer_list<const char*> values) {
    Json arr = Json::array();
    for (const char* v : values) arr.push_back(v);
    return Json{{"type", "string"}, {"enum", std::move(arr)}};
}

Json array_of(Json items) { return Json{{"type", "array"}, {"items", std::move(items)}}; }

Json int_range(int lo, int hi) {
    return Json{{"type", "integer"}, {"minimum", lo}, {"maximum", hi}};
}

Json int_min(int lo) { return Json{{"type", "integer"}, {"minimum", lo}}; }

Json num_range(double lo, double hi) {
    return Json{{"type", "number"}, {"minimum", lo}, {"maximum", hi}};
}

Json obj_schema(Json props, std::initializer_list<const char*> required = {}) {
    Json out{{"type", "object"}};
    if (required.size() > 0) {
        Json req = Json::array();
        for (const char* r : required) req.push_back(r);
        out["required"] = std::move(req);
    }
    out["properties"] = std::move(props);
    return out;
}

Json schema_ref(std::string_view name) {
    return Json{{"$ref", "#/components/schemas/" + std::string(name)}};
}

Json json_content(std::string_view schema_name) {
    return Json{{"application/json", {{"schema", schema_ref(schema_name)}}}};
}

Json json_or_sse_content(std::string_view schema_name) {
    return Json{
        {"application/json", {{"schema", schema_ref(schema_name)}}},
        {"text/event-stream", {{"schema", prim("string")}}},
    };
}

Json text_content(std::string_view media_type) {
    return Json{{std::string(media_type), {{"schema", prim("string")}}}};
}

Json public_auth_security() {
    return Json::array({
        Json{{"bearerAuth", Json::array()}},
        Json{{"apiKeyHeader", Json::array()}},
    });
}

Json admin_auth_security() {
    return Json::array({
        Json{{"adminApiKey", Json::array()}},
        Json{{"bearerAuth", Json::array()}},
        Json{{"apiKeyHeader", Json::array()}},
    });
}

Json error_response(std::string_view description, bool anthropic = false) {
    return Json{
        {"description", std::string(description)},
        {"content", json_content(anthropic ? "AnthropicErrorResponse" : "ErrorResponse")},
    };
}

Json lang_query_param() {
    Json locales = Json::array();
    for (const LocaleInfo& loc : supported_locales()) locales.push_back(loc.code);
    return Json{
        {"name", "lang"},
        {"in", "query"},
        {"required", false},
        {"schema", {{"type", "string"}, {"enum", std::move(locales)}}},
    };
}

Json json_request_body(std::string_view schema_name, bool required = true) {
    return Json{
        {"required", required},
        {"content", json_content(schema_name)},
    };
}

Json make_get_op(std::string_view op_id, std::string_view summary, std::string_view tag,
                 std::string_view ok_desc, Json ok_content) {
    return Json{
        {"operationId", std::string(op_id)},
        {"summary", std::string(summary)},
        {"tags", Json::array({std::string(tag)})},
        {"responses",
         {{"200", {{"description", std::string(ok_desc)}, {"content", std::move(ok_content)}}}}},
    };
}

Json make_authed_get_op(std::string_view op_id, std::string_view summary, std::string_view tag,
                        std::string_view ok_desc, Json ok_content, const Json& auth,
                        std::string_view unauth_desc = "Missing or invalid API key") {
    Json op = make_get_op(op_id, summary, tag, ok_desc, std::move(ok_content));
    op["security"] = auth;
    op["responses"]["401"] = error_response(unauth_desc);
    return op;
}

Json make_inference_post_op(std::string_view op_id, std::string_view summary, std::string_view tag,
                            std::string_view req_schema, std::string_view resp_schema,
                            std::string_view ok_desc, const Json& auth, bool sse, bool anthropic) {
    Json responses{
        {"200",
         {{"description", std::string(ok_desc)},
          {"content", sse ? json_or_sse_content(resp_schema) : json_content(resp_schema)}}},
        {"400", error_response("Invalid request", anthropic)},
        {"401", error_response("Missing or invalid API key", anthropic)},
        {"404", error_response("Model not found", anthropic)},
        {"405", error_response("Method not allowed", anthropic)},
        {"413", error_response("Payload too large", anthropic)},
        {"429", error_response("Rate limit exceeded", anthropic)},
        {"503", error_response("Server busy or draining", anthropic)},
    };
    return Json{
        {"operationId", std::string(op_id)},
        {"summary", std::string(summary)},
        {"tags", Json::array({std::string(tag)})},
        {"security", auth},
        {"requestBody", json_request_body(req_schema)},
        {"responses", std::move(responses)},
    };
}

Json make_admin_post_op(std::string_view op_id, std::string_view summary,
                        std::string_view req_schema, bool req_required,
                        std::string_view resp_schema, const Json& auth) {
    Json op{
        {"operationId", std::string(op_id)},
        {"summary", std::string(summary)},
        {"tags", Json::array({"Admin"})},
        {"security", auth},
        {"responses",
         {{"200", {{"description", "Operation succeeded"}, {"content", json_content(resp_schema)}}},
          {"400", error_response("Invalid request")},
          {"401", error_response("Missing or invalid admin API key")},
          {"403", error_response("Forbidden")}}},
    };
    if (!req_schema.empty()) op["requestBody"] = json_request_body(req_schema, req_required);
    return op;
}

void add_core_schemas(Json& schemas) {
    const Json health_status = str_enum({"ok", "loading", "draining"});
    schemas["ErrorDetail"] = obj_schema(
        {{"message", prim("string")},
         {"type", prim("string")},
         {"param", nullable("string")},
         {"code", {{"type", Json::array({"integer", "string", "null"})}}}},
        {"message", "type", "param", "code"});
    schemas["ErrorResponse"] = obj_schema({{"error", schema_ref("ErrorDetail")}}, {"error"});
    schemas["AnthropicErrorResponse"] = obj_schema(
        {{"type", str_const("error")},
         {"error", obj_schema({{"type", prim("string")}, {"message", prim("string")}},
                              {"type", "message"})}},
        {"type", "error"});
    schemas["LivezResponse"] =
        obj_schema({{"status", prim("string")}, {"alive", prim("boolean")}}, {"status", "alive"});
    schemas["ReadyResponse"] =
        obj_schema({{"status", health_status},
                    {"ready", prim("boolean")},
                    {"models_ready", prim("integer")}},
                   {"status", "ready", "models_ready"});
    schemas["HealthResponse"] =
        obj_schema({{"status", health_status},
                    {"ok", prim("boolean")},
                    {"ready", prim("boolean")},
                    {"model", prim("string")},
                    {"waiting", prim("integer")},
                    {"running", prim("integer")},
                    {"max_queue", prim("integer")}},
                   {"status", "ok", "ready", "model", "waiting", "running", "max_queue"});
    schemas["SamplingDefaults"] = obj_schema({{"temperature", prim("number")},
                                              {"top_p", prim("number")},
                                              {"min_p", prim("number")},
                                              {"presence_penalty", prim("number")},
                                              {"frequency_penalty", prim("number")},
                                              {"repeat_penalty", prim("number")},
                                              {"top_k", nullable("integer")}});
    schemas["ModelCard"] =
        obj_schema({{"id", prim("string")},
                    {"object", str_const("model")},
                    {"created", prim("integer")},
                    {"owned_by", prim("string")},
                    {"state", prim("string")},
                    {"max_model_len", prim("integer")},
                    {"input_modalities", array_of(prim("string"))},
                    {"sampling_defaults", schema_ref("SamplingDefaults")}},
                   {"id", "object", "created", "owned_by", "state", "max_model_len"});
    schemas["ModelListResponse"] = obj_schema(
        {{"object", str_const("list")}, {"data", array_of(schema_ref("ModelCard"))}},
        {"object", "data"});
}

void add_openai_schemas(Json& schemas) {
    const Json top_p_schema{{"type", "number"}, {"exclusiveMinimum", 0.0}, {"maximum", 1.0}};
    const Json stop_schema{{"type", Json::array({"string", "array", "null"})}};
    const Json stream_options_schema = obj_schema({{"include_usage", prim("boolean")}});
    const Json tool_choice_schema{{"type", Json::array({"string", "object"})}};

    schemas["Usage"] = obj_schema(
        {{"prompt_tokens", prim("integer")},
         {"completion_tokens", prim("integer")},
         {"total_tokens", prim("integer")},
         {"prompt_tokens_details", obj_schema({{"cached_tokens", prim("integer")}})},
         {"completion_tokens_details", obj_schema({{"reasoning_tokens", prim("integer")}})}},
        {"prompt_tokens", "completion_tokens", "total_tokens"});
    schemas["ChatMessage"] = obj_schema(
        {{"role", str_enum({"developer", "system", "user", "assistant", "tool"})},
         {"content", {{"type", Json::array({"string", "array", "null"})}}},
         {"name", prim("string")},
         {"reasoning_content", nullable("string")},
         {"reasoning", nullable("string")},
         {"thinking", nullable("string")},
         {"tool_calls", array_of(prim("object"))},
         {"tool_call_id", prim("string")}},
        {"role"});
    const Json positive_num{{"type", "number"}, {"exclusiveMinimum", 0.0}};
    const Json reasoning_effort_schema{{"type", Json::array({"string", "number"})}};
    schemas["ChatCompletionRequest"] = obj_schema(
        {{"model", prim("string")},
         {"messages", array_of(schema_ref("ChatMessage"))},
         {"n", int_range(1, 1)},
         {"best_of", int_range(1, 1)},
         {"max_tokens", int_min(1)},
         {"max_completion_tokens", int_min(1)},
         {"temperature", num_range(0.0, 2.0)},
         {"top_p", top_p_schema},
         {"top_k", int_min(-1)},
         {"min_p", num_range(0.0, 1.0)},
         {"presence_penalty", num_range(-2.0, 2.0)},
         {"frequency_penalty", num_range(-2.0, 2.0)},
         {"repeat_penalty", positive_num},
         {"repetition_penalty", positive_num},
         {"repeat_last_n", int_min(-1)},
         {"logit_bias", prim("object")},
         {"seed", prim("integer")},
         {"stop", stop_schema},
         {"stream", prim("boolean")},
         {"stream_options", stream_options_schema},
         {"tools", array_of(prim("object"))},
         {"tool_choice", tool_choice_schema},
         {"parallel_tool_calls", prim("boolean")},
         {"response_format", prim("object")},
         {"modalities", array_of(str_enum({"text"}))},
         {"store", prim("boolean")},
         {"logprobs", prim("boolean")},
         {"top_logprobs", int_range(0, 20)},
         {"enable_thinking", prim("boolean")},
         {"thinking_budget_tokens", int_min(1)},
         {"reasoning_effort", reasoning_effort_schema},
         {"chat_template_kwargs", prim("object")},
         {"user", prim("string")},
         {"metadata", prim("object")},
         {"service_tier", prim("string")},
         {"prompt_cache_key", prim("string")},
         {"safety_identifier", prim("string")},
         {"cache_prompt", Json{{"type", "boolean"}, {"default", true}}}},
        {"messages"});
    schemas["ChatCompletionResponse"] = obj_schema(
        {{"id", prim("string")},
         {"object", str_const("chat.completion")},
         {"created", prim("integer")},
         {"model", prim("string")},
         {"choices", array_of(prim("object"))},
         {"usage", schema_ref("Usage")}},
        {"id", "object", "created", "model", "choices", "usage"});
    schemas["CompletionRequest"] = obj_schema(
        {{"model", prim("string")},
         {"prompt", {{"type", Json::array({"string", "array"})}}},
         {"n", int_range(1, 1)},
         {"best_of", int_range(1, 1)},
         {"max_tokens", int_min(1)},
         {"temperature", num_range(0.0, 2.0)},
         {"top_p", top_p_schema},
         {"top_k", int_min(-1)},
         {"min_p", num_range(0.0, 1.0)},
         {"presence_penalty", num_range(-2.0, 2.0)},
         {"frequency_penalty", num_range(-2.0, 2.0)},
         {"repeat_penalty", positive_num},
         {"repetition_penalty", positive_num},
         {"repeat_last_n", int_min(-1)},
         {"logit_bias", prim("object")},
         {"stop", stop_schema},
         {"stream", prim("boolean")},
         {"stream_options", stream_options_schema},
         {"echo", prim("boolean")},
         {"suffix", nullable("string")},
         {"logprobs", {{"type", Json::array({"integer", "null"})}, {"minimum", 0}, {"maximum", 5}}},
         {"seed", prim("integer")},
         {"cache_prompt", Json{{"type", "boolean"}, {"default", true}}}},
        {"prompt"});
    schemas["CompletionResponse"] = obj_schema(
        {{"id", prim("string")},
         {"object", str_const("text_completion")},
         {"created", prim("integer")},
         {"model", prim("string")},
         {"choices", array_of(prim("object"))},
         {"usage", schema_ref("Usage")}},
        {"id", "object", "created", "model", "choices", "usage"});
    schemas["ResponsesRequest"] = obj_schema(
        {{"model", prim("string")},
         {"input", {{"type", Json::array({"string", "array"})}}},
         {"instructions", prim("string")},
         {"max_output_tokens", int_min(1)},
         {"temperature", num_range(0.0, 2.0)},
         {"top_p", top_p_schema},
         {"top_k", int_min(-1)},
         {"min_p", num_range(0.0, 1.0)},
         {"presence_penalty", num_range(-2.0, 2.0)},
         {"frequency_penalty", num_range(-2.0, 2.0)},
         {"repeat_penalty", positive_num},
         {"repetition_penalty", positive_num},
         {"repeat_last_n", int_min(-1)},
         {"logit_bias", prim("object")},
         {"seed", prim("integer")},
         {"stop", stop_schema},
         {"parallel_tool_calls", prim("boolean")},
         {"stream", prim("boolean")},
         {"store", prim("boolean")},
         {"tools", array_of(prim("object"))},
         {"tool_choice", tool_choice_schema},
         {"reasoning", prim("object")},
         {"text", prim("object")},
         {"include", array_of(prim("string"))},
         {"metadata", prim("object")},
         {"service_tier", prim("string")},
         {"truncation", str_enum({"disabled"})},
         {"user", prim("string")},
         {"cache_prompt", Json{{"type", "boolean"}, {"default", true}}}},
        {"input"});
    schemas["ResponsesObject"] = obj_schema(
        {{"id", prim("string")},
         {"object", str_const("response")},
         {"created_at", prim("integer")},
         {"status", prim("string")},
         {"model", prim("string")},
         {"output", array_of(prim("object"))},
         {"usage", prim("object")}},
        {"id", "object", "created_at", "status", "model", "output"});
}

void add_anthropic_and_telemetry_schemas(Json& schemas) {
    const Json str_or_arr{{"type", Json::array({"string", "array"})}};
    const Json positive_num{{"type", "number"}, {"exclusiveMinimum", 0.0}};
    const Json tool_choice_schema{{"type", Json::array({"string", "object"})}};
    const Json output_config_schema =
        obj_schema({{"format", prim("object")}, {"effort", prim("string")}});
    schemas["AnthropicMessageRequest"] = obj_schema(
        {{"model", prim("string")},
         {"messages", array_of(prim("object"))},
         {"system", str_or_arr},
         {"max_tokens", int_min(1)},
         {"temperature", num_range(0.0, 2.0)},
         {"top_p", {{"type", "number"}, {"exclusiveMinimum", 0.0}, {"maximum", 1.0}}},
         {"top_k", int_min(-1)},
         {"min_p", num_range(0.0, 1.0)},
         {"presence_penalty", num_range(-2.0, 2.0)},
         {"frequency_penalty", num_range(-2.0, 2.0)},
         {"repeat_penalty", positive_num},
         {"repetition_penalty", positive_num},
         {"repeat_last_n", int_min(-1)},
         {"seed", prim("integer")},
         {"stop_sequences", array_of(prim("string"))},
         {"stream", prim("boolean")},
         {"tools", array_of(prim("object"))},
         {"tool_choice", tool_choice_schema},
         {"thinking", prim("object")},
         {"output_config", output_config_schema},
         {"metadata", prim("object")},
         {"service_tier", prim("string")},
         {"cache_prompt", Json{{"type", "boolean"}, {"default", true}}}},
        {"messages", "max_tokens"});
    schemas["AnthropicMessageResponse"] = obj_schema(
        {{"id", prim("string")},
         {"type", str_const("message")},
         {"role", str_const("assistant")},
         {"model", prim("string")},
         {"content", array_of(prim("object"))},
         {"stop_reason", nullable("string")},
         {"stop_sequence", nullable("string")},
         {"usage", prim("object")}},
        {"id", "type", "role", "model", "content", "usage"});
    schemas["AnthropicCountTokensRequest"] = obj_schema(
        {{"model", prim("string")},
         {"messages", array_of(prim("object"))},
         {"system", str_or_arr},
         {"tools", array_of(prim("object"))},
         {"tool_choice", tool_choice_schema},
         {"thinking", prim("object")},
         {"output_config", output_config_schema}},
        {"messages"});
    schemas["AnthropicCountTokensResponse"] =
        obj_schema({{"input_tokens", prim("integer")}}, {"input_tokens"});
    schemas["LiveStatsResponse"] =
        obj_schema({{"model", prim("string")},
                    {"gpu", prim("object")},
                    {"system", prim("object")},
                    {"kv", prim("object")},
                    {"queue", prim("object")},
                    {"last_request", prim("object")},
                    {"sampling_defaults", schema_ref("SamplingDefaults")}});
    schemas["StatsHistoryResponse"] = obj_schema(
        {{"capacity", prim("integer")},
         {"interval_s", prim("number")},
         {"count", prim("integer")},
         {"samples", array_of(prim("object"))},
         {"recent_requests", array_of(prim("object"))},
         {"percentiles", prim("object")},
         {"minmax", prim("object")},
         {"error", nullable("string")}},
        {"capacity", "interval_s", "count", "samples"});
    schemas["LogEntry"] = obj_schema({{"seq", prim("integer")},
                                      {"time", prim("string")},
                                      {"ts_utc", prim("string")},
                                      {"level", prim("string")},
                                      {"msg", prim("string")},
                                      {"request_id", prim("string")},
                                      {"trace_id", prim("string")},
                                      {"span_id", prim("string")},
                                      {"model", prim("string")}});
    schemas["LogsResponse"] = obj_schema({{"logs", array_of(schema_ref("LogEntry"))}}, {"logs"});
}

void add_admin_schemas(Json& schemas) {
    const Json limits_props{
        {"max_queue", int_range(0, 4096)},
        {"max_batch", int_min(1)},
        {"max_connections", int_range(1, 65536)},
        {"rpm_limit", int_range(0, 10000000)},
        {"tpm_limit", int_range(0, 1000000000)},
    };
    schemas["RuntimeLimits"] = obj_schema(
        limits_props, {"max_queue", "max_batch", "max_connections", "rpm_limit", "tpm_limit"});
    schemas["RuntimeLimitsPatch"] = obj_schema(limits_props);
    schemas["InFlightRequest"] = obj_schema({{"job_id", prim("string")},
                                             {"request_id", prim("string")},
                                             {"trace_id", prim("string")},
                                             {"model", prim("string")},
                                             {"protocol", prim("string")},
                                             {"phase", prim("string")},
                                             {"prompt_tokens", prim("integer")},
                                             {"reused_tokens", prim("integer")},
                                             {"prefill_done", prim("integer")},
                                             {"prefill_total", prim("integer")},
                                             {"generated_tokens", prim("integer")},
                                             {"elapsed_s", prim("number")},
                                             {"queue_wait_s", prim("number")},
                                             {"tok_s", prim("number")},
                                             {"cancel_requested", prim("boolean")}});
    schemas["InFlightRequestsResponse"] =
        obj_schema({{"requests", array_of(schema_ref("InFlightRequest"))}}, {"requests"});
    schemas["AdminCancelResponse"] =
        obj_schema({{"status", prim("string")}, {"id", prim("string")}}, {"status", "id"});
    schemas["AdminDrainRequest"] =
        obj_schema({{"wait", prim("boolean")}, {"timeout_s", num_range(0.0, 300.0)}});
    schemas["AdminDrainResponse"] =
        obj_schema({{"status", prim("string")},
                    {"phase", prim("string")},
                    {"in_flight", prim("integer")},
                    {"timed_out", prim("boolean")}},
                   {"status", "phase", "in_flight", "timed_out"});
    schemas["AdminResumeResponse"] =
        obj_schema({{"status", prim("string")}, {"phase", prim("string")}}, {"status", "phase"});
    schemas["AdminCacheFlushRequest"] =
        obj_schema({{"model", prim("string")}, {"tier", str_enum({"all", "l1", "l2", "l3"})}});
    schemas["AdminCacheFlushResponse"] =
        obj_schema({{"status", prim("string")}, {"model", prim("string")}, {"tier", prim("string")}},
                   {"status", "model", "tier"});
    schemas["AdminCacheParkRequest"] = obj_schema({{"model", prim("string")}});
    schemas["AdminCacheParkResponse"] = obj_schema(
        {{"status", prim("string")}, {"model", prim("string")}, {"parked", prim("integer")}},
        {"status", "model", "parked"});
    schemas["AdminModelOpRequest"] = obj_schema({{"model", prim("string")}});
    schemas["AdminModelOpResponse"] = obj_schema(
        {{"status", prim("string")}, {"model", prim("string")}, {"state", prim("string")}},
        {"status", "model", "state"});
    schemas["AdminLoraLoadRequest"] = obj_schema(
        {{"model", prim("string")},
         {"adapter_id", prim("string")},
         {"path", prim("string")},
         {"strength", num_range(-10.0, 10.0)}},
        {"adapter_id", "path"});
    schemas["AdminLoraUnloadRequest"] =
        obj_schema({{"model", prim("string")}, {"adapter_id", prim("string")}}, {"adapter_id"});
    schemas["AdminLoraOpResponse"] = obj_schema(
        {{"status", prim("string")}, {"model", prim("string")}, {"adapter_id", prim("string")}},
        {"status", "model", "adapter_id"});
}

Json build_openapi_path_item(const RouteSpec& route, const Json& pub_auth, const Json& admin_auth,
                             const Json& lang_params) {
    static constexpr std::string_view k_admin_unauth = "Missing or invalid admin API key";
    auto make_ready = [&](std::string_view op_id) {
        Json op = make_get_op(op_id, "Readiness probe", "Health", "Server is ready",
                              json_content("ReadyResponse"));
        op["responses"]["503"] = {
            {"description", "Server is loading or draining"},
            {"content", json_content("ReadyResponse")},
        };
        return Json{{"get", std::move(op)}};
    };
    auto make_html = [&](std::string_view op_id, std::string_view summary, std::string_view tag,
                         std::string_view desc) {
        Json op = make_get_op(op_id, summary, tag, desc, text_content("text/html; charset=utf-8"));
        op["parameters"] = lang_params;
        return Json{{"get", std::move(op)}};
    };
    auto make_admin_post = [&](std::string_view op_id, std::string_view summary,
                               std::string_view req_schema, bool req_required,
                               std::string_view resp_schema) {
        return Json{{"post", make_admin_post_op(op_id, summary, req_schema, req_required,
                                                resp_schema, admin_auth)}};
    };

    switch (route.id) {
        case RouteId::livez:
            return {{"get", make_get_op("getLivez", "Liveness probe", "Health", "Server is alive",
                                        json_content("LivezResponse"))}};
        case RouteId::ready:
            return make_ready("getReady");
        case RouteId::readyz:
            return make_ready("getReadyz");
        case RouteId::health:
            return {{"get", make_get_op("getHealth", "Server health and queue status", "Health",
                                        "Health snapshot", json_content("HealthResponse"))}};
        case RouteId::openapi:
            return {{"get", make_get_op("getOpenApiSpec", "OpenAPI 3.1.0 specification document",
                                        "UI & Discovery", "OpenAPI 3.1.0 JSON schema",
                                        Json{{"application/json", {{"schema", prim("object")}}}})}};
        case RouteId::web_ui_root:
            return make_html("getWebUi", "Built-in offline chat web UI", "UI & Discovery",
                             "Localized HTML page");
        case RouteId::web_ui_index:
            return make_html("getWebUiIndex", "Built-in offline chat web UI", "UI & Discovery",
                             "Localized HTML page");
        case RouteId::hud:
            return make_html("getHud", "Live telemetry HUD web UI", "UI & Discovery",
                             "Localized HUD HTML page");
        case RouteId::admin_ui:
            return make_html("getAdminUi",
                             "Admin control console web UI (isolated --admin-port listener)",
                             "Admin", "Localized admin HTML page");
        case RouteId::models_list_v1:
            return {{"get", make_authed_get_op("listModels", "List configured models", "OpenAI",
                                               "Model list", json_content("ModelListResponse"),
                                               pub_auth)}};
        case RouteId::model_card_v1: {
            Json op = make_authed_get_op("getModel", "Retrieve a single model card", "OpenAI",
                                         "Model card", json_content("ModelCard"), pub_auth);
            op["parameters"] = Json::array({Json{{"name", "model_id"},
                                                 {"in", "path"},
                                                 {"required", true},
                                                 {"schema", prim("string")}}});
            op["responses"]["404"] = error_response("Model not found");
            return {{"get", std::move(op)}};
        }
        case RouteId::chat_completions:
            return {{"post", make_inference_post_op(
                                 "createChatCompletion",
                                 "Create an OpenAI chat completion (JSON or SSE)", "OpenAI",
                                 "ChatCompletionRequest", "ChatCompletionResponse",
                                 "Chat completion response or SSE stream", pub_auth, true, false)}};
        case RouteId::completions:
            return {{"post", make_inference_post_op(
                                 "createCompletion",
                                 "Create a legacy text completion (JSON or SSE)", "OpenAI",
                                 "CompletionRequest", "CompletionResponse",
                                 "Text completion response or SSE stream", pub_auth, true, false)}};
        case RouteId::responses:
            return {{"post", make_inference_post_op(
                                 "createResponse",
                                 "Create an OpenAI Responses API output (JSON or SSE)", "OpenAI",
                                 "ResponsesRequest", "ResponsesObject",
                                 "Response object or SSE stream", pub_auth, true, false)}};
        case RouteId::messages:
            return {{"post", make_inference_post_op(
                                 "createAnthropicMessage",
                                 "Create an Anthropic Messages API completion (JSON or SSE)",
                                 "Anthropic", "AnthropicMessageRequest",
                                 "AnthropicMessageResponse",
                                 "Anthropic message response or SSE stream", pub_auth, true,
                                 true)}};
        case RouteId::messages_count_tokens:
            return {{"post", make_inference_post_op(
                                 "countAnthropicTokens",
                                 "Count prompt tokens for an Anthropic Messages payload",
                                 "Anthropic", "AnthropicCountTokensRequest",
                                 "AnthropicCountTokensResponse", "Prompt token count", pub_auth,
                                 false, true)}};
        case RouteId::stats:
            return {{"get", make_authed_get_op("getLiveStats",
                                               "Live engine, GPU, KV cache, and queue telemetry",
                                               "Telemetry", "Live telemetry snapshot",
                                               json_content("LiveStatsResponse"), pub_auth)}};
        case RouteId::stats_history:
            return {{"get", make_authed_get_op("getStatsHistory",
                                               "Rolling telemetry history and latency percentiles",
                                               "Telemetry", "Historical telemetry series",
                                               json_content("StatsHistoryResponse"), pub_auth)}};
        case RouteId::logs:
            return {{"get", make_authed_get_op(
                                "getRecentLogs",
                                "Recent structured server log entries (empty under --zdr)",
                                "Telemetry", "Recent log ring buffer", json_content("LogsResponse"),
                                pub_auth)}};
        case RouteId::metrics:
            return {{"get", make_authed_get_op(
                                "getPrometheusMetrics", "Prometheus text exposition metrics",
                                "Telemetry", "Prometheus metrics text",
                                text_content("text/plain; version=0.0.4; charset=utf-8"),
                                pub_auth)}};
        case RouteId::admin_events: {
            Json op = make_authed_get_op(
                "streamAdminEvents", "Server-Sent Events stream of telemetry samples and logs",
                "Admin", "Admin SSE stream", text_content("text/event-stream"), admin_auth,
                k_admin_unauth);
            op["parameters"] = Json::array({Json{{"name", "n"},
                                                 {"in", "query"},
                                                 {"required", false},
                                                 {"schema", int_range(1, 10000)}}});
            op["responses"]["503"] = error_response("Max admin SSE subscribers reached");
            return {{"get", std::move(op)}};
        }
        case RouteId::admin_requests:
            return {{"get", make_authed_get_op("listInFlightRequests",
                                               "List active in-flight inference requests", "Admin",
                                               "In-flight requests",
                                               json_content("InFlightRequestsResponse"), admin_auth,
                                               k_admin_unauth)}};
        case RouteId::admin_request_cancel: {
            Json op = make_admin_post_op("cancelRequest", "Cancel an in-flight inference request",
                                         {}, false, "AdminCancelResponse", admin_auth);
            op["parameters"] = Json::array({Json{{"name", "request_id"},
                                                 {"in", "path"},
                                                 {"required", true},
                                                 {"schema", prim("string")}}});
            op["responses"]["200"]["description"] = "Request cancelled";
            op["responses"]["404"] = error_response("Request not found");
            return {{"post", std::move(op)}};
        }
        case RouteId::admin_drain:
            return make_admin_post("adminDrain", "Enter graceful draining mode",
                                   "AdminDrainRequest", false, "AdminDrainResponse");
        case RouteId::admin_resume: {
            Json item = make_admin_post("adminResume", "Resume serving from draining mode", "",
                                        false, "AdminResumeResponse");
            item["post"]["responses"]["409"] =
                error_response("Server is not in draining phase");
            return item;
        }
        case RouteId::admin_cache_flush:
            return make_admin_post("adminCacheFlush", "Flush KV caches by model and tier",
                                   "AdminCacheFlushRequest", false, "AdminCacheFlushResponse");
        case RouteId::admin_cache_park:
            return make_admin_post("adminCachePark", "Force-park live KV caches to host/disk",
                                   "AdminCacheParkRequest", false, "AdminCacheParkResponse");
        case RouteId::admin_models_load:
            return make_admin_post("adminModelLoad", "Load a configured model",
                                   "AdminModelOpRequest", false, "AdminModelOpResponse");
        case RouteId::admin_models_unload:
            return make_admin_post("adminModelUnload", "Unload a model", "AdminModelOpRequest",
                                   false, "AdminModelOpResponse");
        case RouteId::admin_models_sleep:
            return make_admin_post("adminModelSleep", "Park model weights from VRAM to RAM",
                                   "AdminModelOpRequest", false, "AdminModelOpResponse");
        case RouteId::admin_models_wake:
            return make_admin_post("adminModelWake", "Restore parked model weights to VRAM",
                                   "AdminModelOpRequest", false, "AdminModelOpResponse");
        case RouteId::admin_lora_load:
            return make_admin_post("adminLoraLoad",
                                   "Load and fold a LoRA adapter from --lora-dir",
                                   "AdminLoraLoadRequest", true, "AdminLoraOpResponse");
        case RouteId::admin_lora_unload:
            return make_admin_post("adminLoraUnload", "Unload a folded LoRA adapter",
                                   "AdminLoraUnloadRequest", true, "AdminLoraOpResponse");
        case RouteId::admin_limits:
            return {{"get", make_authed_get_op("getAdminLimits",
                                               "Get live runtime concurrency and rate limits",
                                               "Admin", "Current runtime limits",
                                               json_content("RuntimeLimits"), admin_auth,
                                               k_admin_unauth)},
                    {"patch", make_admin_post_op("patchAdminLimits", "Update live runtime limits",
                                                 "RuntimeLimitsPatch", true, "RuntimeLimits",
                                                 admin_auth)}};
        case RouteId::models_list_legacy:
        case RouteId::model_card_legacy:
            return Json::object();
    }
    return Json::object();
}

Json build_openapi_spec() {
    Json schemas = Json::object();
    add_core_schemas(schemas);
    add_openai_schemas(schemas);
    add_anthropic_and_telemetry_schemas(schemas);
    add_admin_schemas(schemas);

    const Json pub_auth = public_auth_security();
    const Json admin_auth = admin_auth_security();
    const Json lang_params = Json::array({lang_query_param()});
    Json paths = Json::object();
    for (const RouteSpec& route : k_http_routes) {
        if (!route.in_openapi) continue;
        paths[std::string(route.pattern)] =
            build_openapi_path_item(route, pub_auth, admin_auth, lang_params);
    }

    return Json{
        {"openapi", "3.1.0"},
        {"info",
         {{"title", "seppia"},
          {"version", std::string(seppia::k_version)},
          {"description",
           "OpenAI-compatible, Anthropic-compatible, telemetry, and admin HTTP/SSE inference API "
           "served by seppia."}}},
        {"tags",
         Json::array({
             Json{{"name", "OpenAI"}, {"description", "OpenAI-compatible inference and model APIs"}},
             Json{{"name", "Anthropic"}, {"description", "Anthropic Messages and token counting APIs"}},
             Json{{"name", "Health"}, {"description", "Liveness, readiness, and health probes"}},
             Json{{"name", "Telemetry"}, {"description", "Live metrics, history, and log endpoints"}},
             Json{{"name", "UI & Discovery"}, {"description", "Web UI and OpenAPI schema discovery"}},
             Json{{"name", "Admin"}, {"description", "Operational control plane on --admin-port"}},
         })},
        {"paths", std::move(paths)},
        {"components",
         {{"securitySchemes",
           {{"bearerAuth",
             {{"type", "http"},
              {"scheme", "bearer"},
              {"description", "API key passed as Authorization: Bearer <key> when --api-key is set."}}},
            {"apiKeyHeader",
             {{"type", "apiKey"},
              {"in", "header"},
              {"name", "x-api-key"},
              {"description", "API key passed in the x-api-key header when --api-key is set."}}},
            {"adminApiKey",
             {{"type", "apiKey"},
              {"in", "header"},
              {"name", "X-Admin-Key"},
              {"description",
               "Admin key passed in X-Admin-Key when --admin-api-key is configured."}}}}},
          {"schemas", std::move(schemas)}}},
    };
}

}  // namespace

const std::string& openapi_spec_json() {
    static const std::string k_cached = dump(build_openapi_spec());
    return k_cached;
}

}  // namespace seppia::serve
