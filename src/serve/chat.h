#pragma once

#include "engine/host/scheduler.h"
#include "seppia/engine.h"
#include "serve/openai.h"
#include "text/chat.h"

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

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
};

class ChatService {
  public:
    ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options = {});
    ~ChatService();

    ChatService(const ChatService&) = delete;
    ChatService& operator=(const ChatService&) = delete;

    const std::string& model_id() const noexcept { return model_id_; }
    int max_model_len() const noexcept { return max_model_len_; }
    Scheduler& scheduler() noexcept { return scheduler_; }

    Json model_card() const;
    Json health_json() const;
    Json live_stats_json() const;

    void handle_completions(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    Json load_stored_response(const std::string& id);
    void close();

  private:
    void complete(const httplib::Request& req, httplib::Response& res, ChatRequest request);
    void run_responses(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                       Json chat_messages, bool store, Json metadata, bool parallel);
    void start_background(const std::string& id, ChatRequest request, Json chat_messages,
                          bool store, Json metadata, bool parallel);
    void run_messages(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                      bool thinking);
    Json load_stored_messages(const std::string& id);
    void store_response(const std::string& id, Json messages, Json response);

    Engine& engine_;
    const text::ChatFormat& fmt_;
    const std::string model_id_;
    const int max_model_len_;
    const Sampling sampling_defaults_;
    const ImageOptions image_options_;
    const int64_t created_;
    Scheduler scheduler_;
    struct StoredResponse {
        Json messages;
        Json response;
        std::size_t bytes = 0;
    };
    std::mutex store_mu_;
    std::unordered_map<std::string, StoredResponse> store_;
    std::deque<std::string> store_order_;
    std::size_t store_bytes_ = 0;
};

}  // namespace seppia::serve
