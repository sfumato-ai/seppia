#pragma once

#include "seppia/engine.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace seppia::text {

enum class ResponseFormatKind : uint8_t {
    text,
    json_object,
    json_schema,
};

struct ResponseFormat {
    ResponseFormatKind kind = ResponseFormatKind::text;
    std::string schema_json;
    bool is_strict = false;

    bool is_constrained() const noexcept { return kind != ResponseFormatKind::text; }
};

enum class ToolChoiceKind : uint8_t {
    auto_mode,
    none,
    required,
    named,
};

struct ToolChoice {
    ToolChoiceKind kind = ToolChoiceKind::auto_mode;
    std::string function_name;

    bool is_constrained() const noexcept {
        return kind == ToolChoiceKind::required || kind == ToolChoiceKind::named;
    }
};

struct GrammarError : std::runtime_error {
    explicit GrammarError(const std::string& message) : std::runtime_error(message) {}
};

class GrammarEngine {
  public:
    explicit GrammarEngine(const ChatFormat& fmt);
    ~GrammarEngine();

    GrammarEngine(const GrammarEngine&) = delete;
    GrammarEngine& operator=(const GrammarEngine&) = delete;

    std::shared_ptr<TokenConstraint> create_constraint(const ResponseFormat& format,
                                                       std::span<const int32_t> prefill_ids);

    std::shared_ptr<TokenConstraint> create_tool_constraint(const ToolChoice& choice,
                                                            const nlohmann::ordered_json& tools,
                                                            bool parallel_tool_calls,
                                                            bool enable_thinking,
                                                            std::span<const int32_t> prefill_ids);

    std::shared_ptr<TokenConstraint> wrap_thinking_budget(int budget_tokens,
                                                          bool ban_stop_in_thinking,
                                                          bool tool_call_ends_thinking,
                                                          std::span<const int32_t> prefill_ids,
                                                          std::shared_ptr<TokenConstraint> inner);

  private:
    struct Impl;
    void ensure_initialized();

    const ChatFormat& fmt_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::text
