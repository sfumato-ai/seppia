#pragma once

#include "engine/scheduler.h"
#include "image/image.h"
#include "seppia/engine.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::serve {

using Json = nlohmann::ordered_json;

struct BadRequest : std::runtime_error {
    BadRequest(const std::string& message, std::optional<std::string> param_in = std::nullopt,
               int status_in = 400)
        : std::runtime_error(message), param(std::move(param_in)), status(status_in) {}

    std::optional<std::string> param;
    int status;
};

struct ImageOptions {
    bool enabled = true;
    image::Limits limits{};
    int max_images = 16;
    int max_total_tokens = 32768;
};

struct ChatRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prefill_ids;
    std::vector<PromptImage> images;
    int checkpoint_split = 0;
    int max_new_tokens = 0;
    Sampling sampling{};
    std::vector<std::string> stop;
    Json tools;
    text::ToolChoice tool_choice{};
    bool parallel_tool_calls = true;
    bool enable_thinking = true;
    std::optional<int> thinking_budget_tokens;
    text::ResponseFormat response_format{};
    bool stream = false;
    bool include_usage = false;
    bool want_logprobs = false;
    int logprobs_top_k = 0;
};

struct ParseOptions {
    bool structured_outputs = true;
    bool check_room = true;
};

ChatRequest parse_request(const Json& body, const text::ChatFormat& fmt, int max_model_len,
                          const Sampling& defaults = {}, const ImageOptions& image_options = {},
                          ParseOptions options = {});

Json error_body(int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt);
Json delta_json(const text::Delta& delta);
Json timings_json(const GenerateStats& stats);
Json chunk_json(std::string_view id, int64_t created, std::string_view model_id, Json delta,
                const std::optional<std::string>& finish_reason, bool include_usage,
                std::optional<int> completion_tokens = std::nullopt,
                const std::optional<GenerateStats>& timings = std::nullopt,
                const std::vector<TokenLogprob>* logprobs = nullptr,
                const text::Tokenizer* tok = nullptr);
Json usage_chunk_json(std::string_view id, int64_t created, std::string_view model_id,
                      int prompt_tokens, int completion_tokens, int cached_tokens = 0,
                      int reasoning_tokens = 0,
                      const std::optional<GenerateStats>& timings = std::nullopt);
Json completion_json(std::string_view id, int64_t created, std::string_view model_id,
                     const text::Completion& result, int prompt_tokens, int completion_tokens,
                     int cached_tokens = 0,
                     const std::optional<GenerateStats>& timings = std::nullopt,
                     const std::vector<TokenLogprob>* logprobs = nullptr,
                     const text::Tokenizer* tok = nullptr);
Json stats_json(const LiveStats& stats, const SchedulerStats& queue);

std::string dump(const Json& value);

}  // namespace seppia::serve
