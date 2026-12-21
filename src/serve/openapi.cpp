#include "serve/openapi.h"

#include "seppia/types.h"

#include <string>
#include <string_view>

namespace seppia::serve {
namespace {

Json schema_ref(std::string_view name) {
    return Json{{"$ref", "#/components/schemas/" + std::string(name)}};
}

Json json_content(std::string_view schema_name) {
    return Json{{"application/json", {{"schema", schema_ref(schema_name)}}}};
}

Json json_or_sse_content(std::string_view schema_name) {
    return Json{
        {"application/json", {{"schema", schema_ref(schema_name)}}},
        {"text/event-stream", {{"schema", {{"type", "string"}}}}},
    };
}

Json text_content(std::string_view media_type) {
    return Json{{std::string(media_type), {{"schema", {{"type", "string"}}}}}};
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
    return Json{
        {"name", "lang"},
        {"in", "query"},
        {"required", false},
        {"schema",
         {{"type", "string"},
          {"enum", Json::array({"en", "zh-CN", "zh-TW", "ja", "ko", "fr", "de", "es"})}}},
    };
}

Json json_request_body(std::string_view schema_name, bool required = true) {
    return Json{
        {"required", required},
        {"content", json_content(schema_name)},
    };
}

void add_core_schemas(Json& schemas) {
    schemas["ErrorDetail"] = {
        {"type", "object"},
        {"required", Json::array({"message", "type", "param", "code"})},
        {"properties",
         {{"message", {{"type", "string"}}},
          {"type", {{"type", "string"}}},
          {"param", {{"type", Json::array({"string", "null"})}}},
          {"code", {{"type", Json::array({"integer", "string", "null"})}}}}},
    };
    schemas["ErrorResponse"] = {
        {"type", "object"},
        {"required", Json::array({"error"})},
        {"properties", {{"error", schema_ref("ErrorDetail")}}},
    };
    schemas["AnthropicErrorResponse"] = {
        {"type", "object"},
        {"required", Json::array({"type", "error"})},
        {"properties",
         {{"type", {{"type", "string"}, {"const", "error"}}},
          {"error",
           {{"type", "object"},
            {"required", Json::array({"type", "message"})},
            {"properties",
             {{"type", {{"type", "string"}}}, {"message", {{"type", "string"}}}}}}}}},
    };
    schemas["LivezResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "alive"})},
        {"properties",
         {{"status", {{"type", "string"}}}, {"alive", {{"type", "boolean"}}}}},
    };
    schemas["ReadyResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "ready", "models_ready"})},
        {"properties",
         {{"status", {{"type", "string"}, {"enum", Json::array({"ok", "loading", "draining"})}}},
          {"ready", {{"type", "boolean"}}},
          {"models_ready", {{"type", "integer"}}}}},
    };
    schemas["HealthResponse"] = {
        {"type", "object"},
        {"required",
         Json::array({"status", "ok", "ready", "model", "waiting", "running", "max_queue"})},
        {"properties",
         {{"status", {{"type", "string"}, {"enum", Json::array({"ok", "loading", "draining"})}}},
          {"ok", {{"type", "boolean"}}},
          {"ready", {{"type", "boolean"}}},
          {"model", {{"type", "string"}}},
          {"waiting", {{"type", "integer"}}},
          {"running", {{"type", "integer"}}},
          {"max_queue", {{"type", "integer"}}}}},
    };
    schemas["SamplingDefaults"] = {
        {"type", "object"},
        {"properties",
         {{"temperature", {{"type", "number"}}},
          {"top_p", {{"type", "number"}}},
          {"min_p", {{"type", "number"}}},
          {"presence_penalty", {{"type", "number"}}},
          {"frequency_penalty", {{"type", "number"}}},
          {"repeat_penalty", {{"type", "number"}}},
          {"top_k", {{"type", Json::array({"integer", "null"})}}}}},
    };
    schemas["ModelCard"] = {
        {"type", "object"},
        {"required", Json::array({"id", "object", "created", "owned_by", "state", "max_model_len"})},
        {"properties",
         {{"id", {{"type", "string"}}},
          {"object", {{"type", "string"}, {"const", "model"}}},
          {"created", {{"type", "integer"}}},
          {"owned_by", {{"type", "string"}}},
          {"state", {{"type", "string"}}},
          {"max_model_len", {{"type", "integer"}}},
          {"input_modalities", {{"type", "array"}, {"items", {{"type", "string"}}}}},
          {"sampling_defaults", schema_ref("SamplingDefaults")}}},
    };
    schemas["ModelListResponse"] = {
        {"type", "object"},
        {"required", Json::array({"object", "data"})},
        {"properties",
         {{"object", {{"type", "string"}, {"const", "list"}}},
          {"data", {{"type", "array"}, {"items", schema_ref("ModelCard")}}}}},
    };
}

void add_openai_schemas(Json& schemas) {
    schemas["Usage"] = {
        {"type", "object"},
        {"required", Json::array({"prompt_tokens", "completion_tokens", "total_tokens"})},
        {"properties",
         {{"prompt_tokens", {{"type", "integer"}}},
          {"completion_tokens", {{"type", "integer"}}},
          {"total_tokens", {{"type", "integer"}}},
          {"prompt_tokens_details",
           {{"type", "object"}, {"properties", {{"cached_tokens", {{"type", "integer"}}}}}}},
          {"completion_tokens_details",
           {{"type", "object"}, {"properties", {{"reasoning_tokens", {{"type", "integer"}}}}}}}}},
    };
    schemas["ChatMessage"] = {
        {"type", "object"},
        {"required", Json::array({"role"})},
        {"properties",
         {{"role",
           {{"type", "string"},
            {"enum", Json::array({"developer", "system", "user", "assistant", "tool"})}}},
          {"content", {{"type", Json::array({"string", "array", "null"})}}},
          {"reasoning_content", {{"type", Json::array({"string", "null"})}}},
          {"tool_calls", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"tool_call_id", {{"type", "string"}}}}},
    };
    schemas["ChatCompletionRequest"] = {
        {"type", "object"},
        {"required", Json::array({"messages"})},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"messages", {{"type", "array"}, {"items", schema_ref("ChatMessage")}}},
          {"max_tokens", {{"type", "integer"}, {"minimum", 1}}},
          {"max_completion_tokens", {{"type", "integer"}, {"minimum", 1}}},
          {"temperature", {{"type", "number"}, {"minimum", 0.0}, {"maximum", 2.0}}},
          {"top_p", {{"type", "number"}, {"exclusiveMinimum", 0.0}, {"maximum", 1.0}}},
          {"top_k", {{"type", "integer"}, {"minimum", 0}}},
          {"min_p", {{"type", "number"}, {"minimum", 0.0}, {"maximum", 1.0}}},
          {"presence_penalty", {{"type", "number"}, {"minimum", -2.0}, {"maximum", 2.0}}},
          {"frequency_penalty", {{"type", "number"}, {"minimum", -2.0}, {"maximum", 2.0}}},
          {"repeat_penalty", {{"type", "number"}, {"exclusiveMinimum", 0.0}}},
          {"repeat_last_n", {{"type", "integer"}, {"minimum", -1}}},
          {"logit_bias", {{"type", "object"}}},
          {"seed", {{"type", "integer"}}},
          {"stop", {{"type", Json::array({"string", "array", "null"})}}},
          {"stream", {{"type", "boolean"}}},
          {"stream_options",
           {{"type", "object"}, {"properties", {{"include_usage", {{"type", "boolean"}}}}}}},
          {"tools", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"tool_choice", {{"type", Json::array({"string", "object"})}}},
          {"parallel_tool_calls", {{"type", "boolean"}}},
          {"response_format", {{"type", "object"}}},
          {"logprobs", {{"type", "boolean"}}},
          {"top_logprobs", {{"type", "integer"}, {"minimum", 0}, {"maximum", 20}}},
          {"enable_thinking", {{"type", "boolean"}}},
          {"thinking_budget_tokens", {{"type", "integer"}, {"minimum", 1}}},
          {"reasoning_effort", {{"type", "string"}}}}},
    };
    schemas["ChatCompletionResponse"] = {
        {"type", "object"},
        {"required", Json::array({"id", "object", "created", "model", "choices", "usage"})},
        {"properties",
         {{"id", {{"type", "string"}}},
          {"object", {{"type", "string"}, {"const", "chat.completion"}}},
          {"created", {{"type", "integer"}}},
          {"model", {{"type", "string"}}},
          {"choices", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"usage", schema_ref("Usage")}}},
    };
    schemas["CompletionRequest"] = {
        {"type", "object"},
        {"required", Json::array({"prompt"})},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"prompt", {{"type", Json::array({"string", "array"})}}},
          {"max_tokens", {{"type", "integer"}, {"minimum", 1}}},
          {"temperature", {{"type", "number"}, {"minimum", 0.0}, {"maximum", 2.0}}},
          {"top_p", {{"type", "number"}, {"exclusiveMinimum", 0.0}, {"maximum", 1.0}}},
          {"top_k", {{"type", "integer"}, {"minimum", 0}}},
          {"min_p", {{"type", "number"}, {"minimum", 0.0}, {"maximum", 1.0}}},
          {"stop", {{"type", Json::array({"string", "array", "null"})}}},
          {"stream", {{"type", "boolean"}}},
          {"stream_options",
           {{"type", "object"}, {"properties", {{"include_usage", {{"type", "boolean"}}}}}}},
          {"echo", {{"type", "boolean"}}},
          {"suffix", {{"type", Json::array({"string", "null"})}}},
          {"logprobs", {{"type", Json::array({"integer", "null"})}}},
          {"seed", {{"type", "integer"}}}}},
    };
    schemas["CompletionResponse"] = {
        {"type", "object"},
        {"required", Json::array({"id", "object", "created", "model", "choices", "usage"})},
        {"properties",
         {{"id", {{"type", "string"}}},
          {"object", {{"type", "string"}, {"const", "text_completion"}}},
          {"created", {{"type", "integer"}}},
          {"model", {{"type", "string"}}},
          {"choices", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"usage", schema_ref("Usage")}}},
    };
    schemas["ResponsesRequest"] = {
        {"type", "object"},
        {"required", Json::array({"input"})},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"input", {{"type", Json::array({"string", "array"})}}},
          {"instructions", {{"type", "string"}}},
          {"max_output_tokens", {{"type", "integer"}, {"minimum", 1}}},
          {"temperature", {{"type", "number"}, {"minimum", 0.0}, {"maximum", 2.0}}},
          {"top_p", {{"type", "number"}, {"exclusiveMinimum", 0.0}, {"maximum", 1.0}}},
          {"stream", {{"type", "boolean"}}},
          {"tools", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"tool_choice", {{"type", Json::array({"string", "object"})}}},
          {"reasoning", {{"type", "object"}}},
          {"text", {{"type", "object"}}}}},
    };
    schemas["ResponsesObject"] = {
        {"type", "object"},
        {"required", Json::array({"id", "object", "created_at", "status", "model", "output"})},
        {"properties",
         {{"id", {{"type", "string"}}},
          {"object", {{"type", "string"}, {"const", "response"}}},
          {"created_at", {{"type", "integer"}}},
          {"status", {{"type", "string"}}},
          {"model", {{"type", "string"}}},
          {"output", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"usage", {{"type", "object"}}}}},
    };
}

void add_anthropic_and_telemetry_schemas(Json& schemas) {
    schemas["AnthropicMessageRequest"] = {
        {"type", "object"},
        {"required", Json::array({"messages", "max_tokens"})},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"messages", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"system", {{"type", Json::array({"string", "array"})}}},
          {"max_tokens", {{"type", "integer"}, {"minimum", 1}}},
          {"temperature", {{"type", "number"}}},
          {"top_p", {{"type", "number"}}},
          {"top_k", {{"type", "integer"}}},
          {"stop_sequences", {{"type", "array"}, {"items", {{"type", "string"}}}}},
          {"stream", {{"type", "boolean"}}},
          {"tools", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"tool_choice", {{"type", "object"}}},
          {"thinking", {{"type", "object"}}}}},
    };
    schemas["AnthropicMessageResponse"] = {
        {"type", "object"},
        {"required", Json::array({"id", "type", "role", "model", "content", "usage"})},
        {"properties",
         {{"id", {{"type", "string"}}},
          {"type", {{"type", "string"}, {"const", "message"}}},
          {"role", {{"type", "string"}, {"const", "assistant"}}},
          {"model", {{"type", "string"}}},
          {"content", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"stop_reason", {{"type", Json::array({"string", "null"})}}},
          {"stop_sequence", {{"type", Json::array({"string", "null"})}}},
          {"usage", {{"type", "object"}}}}},
    };
    schemas["AnthropicCountTokensRequest"] = {
        {"type", "object"},
        {"required", Json::array({"messages"})},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"messages", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"system", {{"type", Json::array({"string", "array"})}}},
          {"tools", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"thinking", {{"type", "object"}}}}},
    };
    schemas["AnthropicCountTokensResponse"] = {
        {"type", "object"},
        {"required", Json::array({"input_tokens"})},
        {"properties", {{"input_tokens", {{"type", "integer"}}}}},
    };
    schemas["LiveStatsResponse"] = {
        {"type", "object"},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"gpu", {{"type", "object"}}},
          {"system", {{"type", "object"}}},
          {"kv", {{"type", "object"}}},
          {"queue", {{"type", "object"}}},
          {"last_request", {{"type", "object"}}},
          {"sampling_defaults", schema_ref("SamplingDefaults")}}},
    };
    schemas["StatsHistoryResponse"] = {
        {"type", "object"},
        {"required", Json::array({"capacity", "interval_s", "count", "samples"})},
        {"properties",
         {{"capacity", {{"type", "integer"}}},
          {"interval_s", {{"type", "number"}}},
          {"count", {{"type", "integer"}}},
          {"samples", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"recent_requests", {{"type", "array"}, {"items", {{"type", "object"}}}}},
          {"percentiles", {{"type", "object"}}},
          {"minmax", {{"type", "object"}}},
          {"error", {{"type", Json::array({"string", "null"})}}}}},
    };
    schemas["LogEntry"] = {
        {"type", "object"},
        {"properties",
         {{"seq", {{"type", "integer"}}},
          {"time", {{"type", "string"}}},
          {"ts_utc", {{"type", "string"}}},
          {"level", {{"type", "string"}}},
          {"msg", {{"type", "string"}}},
          {"request_id", {{"type", "string"}}},
          {"trace_id", {{"type", "string"}}},
          {"span_id", {{"type", "string"}}},
          {"model", {{"type", "string"}}}}},
    };
    schemas["LogsResponse"] = {
        {"type", "object"},
        {"required", Json::array({"logs"})},
        {"properties", {{"logs", {{"type", "array"}, {"items", schema_ref("LogEntry")}}}}},
    };
}

void add_admin_schemas(Json& schemas) {
    const Json limits_props{
        {"max_queue", {{"type", "integer"}, {"minimum", 0}, {"maximum", 4096}}},
        {"max_batch", {{"type", "integer"}, {"minimum", 1}}},
        {"max_connections", {{"type", "integer"}, {"minimum", 1}, {"maximum", 65536}}},
        {"rpm_limit", {{"type", "integer"}, {"minimum", 0}, {"maximum", 10000000}}},
        {"tpm_limit", {{"type", "integer"}, {"minimum", 0}, {"maximum", 1000000000}}},
    };
    schemas["RuntimeLimits"] = {
        {"type", "object"},
        {"required",
         Json::array({"max_queue", "max_batch", "max_connections", "rpm_limit", "tpm_limit"})},
        {"properties", limits_props},
    };
    schemas["RuntimeLimitsPatch"] = {
        {"type", "object"},
        {"properties", limits_props},
    };
    schemas["InFlightRequest"] = {
        {"type", "object"},
        {"properties",
         {{"job_id", {{"type", "string"}}},
          {"request_id", {{"type", "string"}}},
          {"trace_id", {{"type", "string"}}},
          {"model", {{"type", "string"}}},
          {"protocol", {{"type", "string"}}},
          {"phase", {{"type", "string"}}},
          {"prompt_tokens", {{"type", "integer"}}},
          {"reused_tokens", {{"type", "integer"}}},
          {"prefill_done", {{"type", "integer"}}},
          {"prefill_total", {{"type", "integer"}}},
          {"generated_tokens", {{"type", "integer"}}},
          {"elapsed_s", {{"type", "number"}}},
          {"queue_wait_s", {{"type", "number"}}},
          {"tok_s", {{"type", "number"}}},
          {"cancel_requested", {{"type", "boolean"}}}}},
    };
    schemas["InFlightRequestsResponse"] = {
        {"type", "object"},
        {"required", Json::array({"requests"})},
        {"properties",
         {{"requests", {{"type", "array"}, {"items", schema_ref("InFlightRequest")}}}}},
    };
    schemas["AdminCancelResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "id"})},
        {"properties", {{"status", {{"type", "string"}}}, {"id", {{"type", "string"}}}}},
    };
    schemas["AdminDrainRequest"] = {
        {"type", "object"},
        {"properties",
         {{"wait", {{"type", "boolean"}}},
          {"timeout_s", {{"type", "number"}, {"minimum", 0.0}, {"maximum", 300.0}}}}},
    };
    schemas["AdminDrainResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "phase", "in_flight", "timed_out"})},
        {"properties",
         {{"status", {{"type", "string"}}},
          {"phase", {{"type", "string"}}},
          {"in_flight", {{"type", "integer"}}},
          {"timed_out", {{"type", "boolean"}}}}},
    };
    schemas["AdminResumeResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "phase"})},
        {"properties", {{"status", {{"type", "string"}}}, {"phase", {{"type", "string"}}}}},
    };
    schemas["AdminCacheFlushRequest"] = {
        {"type", "object"},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"tier", {{"type", "string"}, {"enum", Json::array({"all", "l1", "l2", "l3"})}}}}},
    };
    schemas["AdminCacheFlushResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "model", "tier"})},
        {"properties",
         {{"status", {{"type", "string"}}},
          {"model", {{"type", "string"}}},
          {"tier", {{"type", "string"}}}}},
    };
    schemas["AdminCacheParkRequest"] = {
        {"type", "object"},
        {"properties", {{"model", {{"type", "string"}}}}},
    };
    schemas["AdminCacheParkResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "model", "parked"})},
        {"properties",
         {{"status", {{"type", "string"}}},
          {"model", {{"type", "string"}}},
          {"parked", {{"type", "integer"}}}}},
    };
    schemas["AdminModelOpRequest"] = {
        {"type", "object"},
        {"properties", {{"model", {{"type", "string"}}}}},
    };
    schemas["AdminModelOpResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "model", "state"})},
        {"properties",
         {{"status", {{"type", "string"}}},
          {"model", {{"type", "string"}}},
          {"state", {{"type", "string"}}}}},
    };
    schemas["AdminLoraLoadRequest"] = {
        {"type", "object"},
        {"required", Json::array({"adapter_id", "path"})},
        {"properties",
         {{"model", {{"type", "string"}}},
          {"adapter_id", {{"type", "string"}}},
          {"path", {{"type", "string"}}},
          {"strength", {{"type", "number"}, {"minimum", -10.0}, {"maximum", 10.0}}}}},
    };
    schemas["AdminLoraUnloadRequest"] = {
        {"type", "object"},
        {"required", Json::array({"adapter_id"})},
        {"properties",
         {{"model", {{"type", "string"}}}, {"adapter_id", {{"type", "string"}}}}},
    };
    schemas["AdminLoraOpResponse"] = {
        {"type", "object"},
        {"required", Json::array({"status", "model", "adapter_id"})},
        {"properties",
         {{"status", {{"type", "string"}}},
          {"model", {{"type", "string"}}},
          {"adapter_id", {{"type", "string"}}}}},
    };
}

void add_health_and_ui_paths(Json& paths) {
    paths["/livez"] = {
        {"get",
         {{"operationId", "getLivez"},
          {"summary", "Liveness probe"},
          {"tags", Json::array({"Health"})},
          {"responses",
           {{"200", {{"description", "Server is alive"}, {"content", json_content("LivezResponse")}}}}}}},
    };
    const Json ready_op{
        {"summary", "Readiness probe"},
        {"tags", Json::array({"Health"})},
        {"responses",
         {{"200", {{"description", "Server is ready"}, {"content", json_content("ReadyResponse")}}},
          {"503",
           {{"description", "Server is loading or draining"},
            {"content", json_content("ReadyResponse")}}}}},
    };
    paths["/ready"] = {{"get", ready_op}};
    paths["/ready"]["get"]["operationId"] = "getReady";
    paths["/readyz"] = {{"get", ready_op}};
    paths["/readyz"]["get"]["operationId"] = "getReadyz";

    paths["/health"] = {
        {"get",
         {{"operationId", "getHealth"},
          {"summary", "Server health and queue status"},
          {"tags", Json::array({"Health"})},
          {"responses",
           {{"200",
             {{"description", "Health snapshot"}, {"content", json_content("HealthResponse")}}}}}}},
    };
    paths["/openapi.json"] = {
        {"get",
         {{"operationId", "getOpenApiSpec"},
          {"summary", "OpenAPI 3.1.0 specification document"},
          {"tags", Json::array({"UI & Discovery"})},
          {"responses",
           {{"200",
             {{"description", "OpenAPI 3.1.0 JSON schema"},
              {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}}}}}}},
    };
    const Json web_ui_op{
        {"summary", "Built-in offline chat web UI"},
        {"tags", Json::array({"UI & Discovery"})},
        {"parameters", Json::array({lang_query_param()})},
        {"responses",
         {{"200",
           {{"description", "Localized HTML page"},
            {"content", text_content("text/html; charset=utf-8")}}}}},
    };
    paths["/"] = {{"get", web_ui_op}};
    paths["/"]["get"]["operationId"] = "getWebUi";
    paths["/index.html"] = {{"get", web_ui_op}};
    paths["/index.html"]["get"]["operationId"] = "getWebUiIndex";
    paths["/hud"] = {
        {"get",
         {{"operationId", "getHud"},
          {"summary", "Live telemetry HUD web UI"},
          {"tags", Json::array({"UI & Discovery"})},
          {"parameters", Json::array({lang_query_param()})},
          {"responses",
           {{"200",
             {{"description", "Localized HUD HTML page"},
              {"content", text_content("text/html; charset=utf-8")}}}}}}},
    };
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
        {"429", error_response("Rate limit exceeded", anthropic)},
    };
    if (sse) responses["503"] = error_response("Server busy or draining", anthropic);
    return Json{
        {"operationId", std::string(op_id)},
        {"summary", std::string(summary)},
        {"tags", Json::array({std::string(tag)})},
        {"security", auth},
        {"requestBody", json_request_body(req_schema)},
        {"responses", std::move(responses)},
    };
}

Json make_authed_get_op(std::string_view op_id, std::string_view summary, std::string_view tag,
                        std::string_view ok_desc, Json ok_content, const Json& auth) {
    return Json{
        {"operationId", std::string(op_id)},
        {"summary", std::string(summary)},
        {"tags", Json::array({std::string(tag)})},
        {"security", auth},
        {"responses",
         {{"200", {{"description", std::string(ok_desc)}, {"content", std::move(ok_content)}}},
          {"401", error_response("Missing or invalid API key")}}},
    };
}

void add_openai_and_anthropic_paths(Json& paths) {
    const Json auth = public_auth_security();
    paths["/v1/models"] = {
        {"get", make_authed_get_op("listModels", "List configured models", "OpenAI", "Model list",
                                   json_content("ModelListResponse"), auth)},
    };
    Json get_model = make_authed_get_op("getModel", "Retrieve a single model card", "OpenAI",
                                        "Model card", json_content("ModelCard"), auth);
    get_model["parameters"] = Json::array({Json{{"name", "model_id"},
                                                {"in", "path"},
                                                {"required", true},
                                                {"schema", {{"type", "string"}}}}});
    get_model["responses"]["404"] = error_response("Model not found");
    paths["/v1/models/{model_id}"] = {{"get", std::move(get_model)}};

    paths["/v1/chat/completions"] = {
        {"post", make_inference_post_op(
                     "createChatCompletion", "Create an OpenAI chat completion (JSON or SSE)",
                     "OpenAI", "ChatCompletionRequest", "ChatCompletionResponse",
                     "Chat completion response or SSE stream", auth, true, false)},
    };
    paths["/v1/completions"] = {
        {"post", make_inference_post_op(
                     "createCompletion", "Create a legacy text completion (JSON or SSE)", "OpenAI",
                     "CompletionRequest", "CompletionResponse",
                     "Text completion response or SSE stream", auth, true, false)},
    };
    paths["/v1/responses"] = {
        {"post", make_inference_post_op(
                     "createResponse", "Create an OpenAI Responses API output (JSON or SSE)",
                     "OpenAI", "ResponsesRequest", "ResponsesObject",
                     "Response object or SSE stream", auth, true, false)},
    };
    paths["/v1/messages"] = {
        {"post", make_inference_post_op(
                     "createAnthropicMessage",
                     "Create an Anthropic Messages API completion (JSON or SSE)", "Anthropic",
                     "AnthropicMessageRequest", "AnthropicMessageResponse",
                     "Anthropic message response or SSE stream", auth, true, true)},
    };
    paths["/v1/messages/count_tokens"] = {
        {"post", make_inference_post_op(
                     "countAnthropicTokens",
                     "Count prompt tokens for an Anthropic Messages payload", "Anthropic",
                     "AnthropicCountTokensRequest", "AnthropicCountTokensResponse",
                     "Prompt token count", auth, false, true)},
    };
}

void add_telemetry_paths(Json& paths) {
    const Json auth = public_auth_security();
    paths["/v1/stats"] = {
        {"get", make_authed_get_op("getLiveStats", "Live engine, GPU, KV cache, and queue telemetry",
                                   "Telemetry", "Live telemetry snapshot",
                                   json_content("LiveStatsResponse"), auth)},
    };
    paths["/v1/stats/history"] = {
        {"get", make_authed_get_op("getStatsHistory",
                                   "Rolling telemetry history and latency percentiles", "Telemetry",
                                   "Historical telemetry series",
                                   json_content("StatsHistoryResponse"), auth)},
    };
    paths["/v1/logs"] = {
        {"get", make_authed_get_op("getRecentLogs",
                                   "Recent structured server log entries (empty under --zdr)",
                                   "Telemetry", "Recent log ring buffer",
                                   json_content("LogsResponse"), auth)},
    };
    paths["/metrics"] = {
        {"get", make_authed_get_op("getPrometheusMetrics", "Prometheus text exposition metrics",
                                   "Telemetry", "Prometheus metrics text",
                                   text_content("text/plain; version=0.0.4; charset=utf-8"), auth)},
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

void add_admin_paths(Json& paths) {
    const Json auth = admin_auth_security();
    paths["/admin"] = {
        {"get",
         {{"operationId", "getAdminUi"},
          {"summary", "Admin control console web UI (isolated --admin-port listener)"},
          {"tags", Json::array({"Admin"})},
          {"parameters", Json::array({lang_query_param()})},
          {"responses",
           {{"200",
             {{"description", "Localized admin HTML page"},
              {"content", text_content("text/html; charset=utf-8")}}}}}}},
    };
    paths["/admin/events"] = {
        {"get",
         {{"operationId", "streamAdminEvents"},
          {"summary", "Server-Sent Events stream of telemetry samples and logs"},
          {"tags", Json::array({"Admin"})},
          {"security", auth},
          {"parameters",
           Json::array({Json{{"name", "n"},
                             {"in", "query"},
                             {"required", false},
                             {"schema", {{"type", "integer"}, {"minimum", 1}, {"maximum", 10000}}}}})},
          {"responses",
           {{"200",
             {{"description", "Admin SSE stream"},
              {"content", text_content("text/event-stream")}}},
            {"401", error_response("Missing or invalid admin API key")},
            {"503", error_response("Max admin SSE subscribers reached")}}}}},
    };
    paths["/admin/requests"] = {
        {"get",
         {{"operationId", "listInFlightRequests"},
          {"summary", "List active in-flight inference requests"},
          {"tags", Json::array({"Admin"})},
          {"security", auth},
          {"responses",
           {{"200",
             {{"description", "In-flight requests"},
              {"content", json_content("InFlightRequestsResponse")}}},
            {"401", error_response("Missing or invalid admin API key")}}}}},
    };
    paths["/admin/requests/{request_id}/cancel"] = {
        {"post",
         {{"operationId", "cancelRequest"},
          {"summary", "Cancel an in-flight inference request"},
          {"tags", Json::array({"Admin"})},
          {"security", auth},
          {"parameters",
           Json::array({Json{{"name", "request_id"},
                             {"in", "path"},
                             {"required", true},
                             {"schema", {{"type", "string"}}}}})},
          {"responses",
           {{"200",
             {{"description", "Request cancelled"},
              {"content", json_content("AdminCancelResponse")}}},
            {"401", error_response("Missing or invalid admin API key")},
            {"404", error_response("Request not found")}}}}},
    };
    paths["/admin/drain"] = {
        {"post", make_admin_post_op("adminDrain", "Enter graceful draining mode",
                                    "AdminDrainRequest", false, "AdminDrainResponse", auth)},
    };
    paths["/admin/resume"] = {
        {"post", make_admin_post_op("adminResume", "Resume serving from draining mode", {}, false,
                                    "AdminResumeResponse", auth)},
    };
    paths["/admin/resume"]["post"]["responses"]["409"] =
        error_response("Server is not in draining phase");
    paths["/admin/cache/flush"] = {
        {"post", make_admin_post_op("adminCacheFlush", "Flush KV caches by model and tier",
                                    "AdminCacheFlushRequest", false, "AdminCacheFlushResponse",
                                    auth)},
    };
    paths["/admin/cache/park"] = {
        {"post", make_admin_post_op("adminCachePark", "Force-park live KV caches to host/disk",
                                    "AdminCacheParkRequest", false, "AdminCacheParkResponse",
                                    auth)},
    };
    paths["/admin/models/load"] = {
        {"post", make_admin_post_op("adminModelLoad", "Load a configured model",
                                    "AdminModelOpRequest", false, "AdminModelOpResponse", auth)},
    };
    paths["/admin/models/unload"] = {
        {"post", make_admin_post_op("adminModelUnload", "Unload a model", "AdminModelOpRequest",
                                    false, "AdminModelOpResponse", auth)},
    };
    paths["/admin/models/sleep"] = {
        {"post", make_admin_post_op("adminModelSleep", "Park model weights from VRAM to RAM",
                                    "AdminModelOpRequest", false, "AdminModelOpResponse", auth)},
    };
    paths["/admin/models/wake"] = {
        {"post", make_admin_post_op("adminModelWake", "Restore parked model weights to VRAM",
                                    "AdminModelOpRequest", false, "AdminModelOpResponse", auth)},
    };
    paths["/admin/lora/load"] = {
        {"post", make_admin_post_op("adminLoraLoad", "Load and fold a LoRA adapter from --lora-dir",
                                    "AdminLoraLoadRequest", true, "AdminLoraOpResponse", auth)},
    };
    paths["/admin/lora/unload"] = {
        {"post", make_admin_post_op("adminLoraUnload", "Unload a folded LoRA adapter",
                                    "AdminLoraUnloadRequest", true, "AdminLoraOpResponse", auth)},
    };
    paths["/admin/limits"] = {
        {"get",
         {{"operationId", "getAdminLimits"},
          {"summary", "Get live runtime concurrency and rate limits"},
          {"tags", Json::array({"Admin"})},
          {"security", auth},
          {"responses",
           {{"200",
             {{"description", "Current runtime limits"},
              {"content", json_content("RuntimeLimits")}}},
            {"401", error_response("Missing or invalid admin API key")}}}}},
        {"patch", make_admin_post_op("patchAdminLimits", "Update live runtime limits",
                                     "RuntimeLimitsPatch", true, "RuntimeLimits", auth)},
    };
}

}  // namespace

Json build_openapi_spec() {
    Json schemas = Json::object();
    add_core_schemas(schemas);
    add_openai_schemas(schemas);
    add_anthropic_and_telemetry_schemas(schemas);
    add_admin_schemas(schemas);

    Json paths = Json::object();
    add_health_and_ui_paths(paths);
    add_openai_and_anthropic_paths(paths);
    add_telemetry_paths(paths);
    add_admin_paths(paths);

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

const std::string& openapi_spec_json() {
    static const std::string k_cached = dump(build_openapi_spec());
    return k_cached;
}

}  // namespace seppia::serve
