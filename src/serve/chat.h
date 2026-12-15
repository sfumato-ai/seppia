#pragma once

#include "engine/scheduler.h"
#include "seppia/engine.h"
#include "serve/openai.h"
#include "serve/protocol.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <cstdint>
#include <optional>
#include <string>

namespace httplib {
struct Request;
struct Response;
}  // namespace httplib

namespace seppia::serve {

struct ServerOptions {
    int max_queue = 4;
    int max_model_len = 0;
    std::string model_id;
    Sampling sampling{};
    ImageOptions images{};
    bool structured_outputs = true;
    int thinking_answer_reserve_tokens = 0;
    int thinking_loop_ngram_tokens = 0;
    std::string thinking_close_note{text::k_default_thinking_close_note};
    std::string thinking_loop_note{text::k_default_thinking_loop_note};
    std::string api_key;
    std::string cors_origin = "*";
};

int effective_thinking_budget(int max_new_tokens, std::optional<int> explicit_budget,
                              int reserve_tokens) noexcept;

class ChatService {
  public:
    ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options = {});
    ~ChatService();

    ChatService(const ChatService&) = delete;
    ChatService& operator=(const ChatService&) = delete;

    const std::string& model_id() const noexcept { return model_id_; }
    int max_model_len() const noexcept { return max_model_len_; }

    Json model_card() const;
    Json health_json() const;
    Json live_stats_json() const;

    void handle_completions(const httplib::Request& req, httplib::Response& res);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void close();

  private:
    void handle_protocol(const httplib::Request& req, httplib::Response& res,
                         ApiProtocol protocol);
    void complete(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                  ApiProtocol protocol);

    Engine& engine_;
    const text::ChatFormat& fmt_;
    const std::string model_id_;
    const int max_model_len_;
    const Sampling sampling_defaults_;
    const ImageOptions image_options_;
    const bool structured_outputs_;
    const int thinking_answer_reserve_tokens_;
    const int thinking_loop_ngram_tokens_;
    const std::string thinking_close_note_;
    const std::string thinking_loop_note_;
    const int64_t created_;
    text::GrammarEngine grammar_;
    Scheduler scheduler_;
};

void send_json(httplib::Response& res, int status, const Json& body);

}  // namespace seppia::serve
