#include "core/os.h"
#include "contract_runtime.h"
#include "qwen4_chat_fixture.h"
#include "serve/admin.h"
#include "serve/chat.h"
#include "serve/http.h"
#include "serve/router.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

class PrefixTrackingEngine final : public Engine {
  public:
    using ReplyFn = std::function<std::vector<int32_t>(const Prompt&, int turn_index)>;

    PrefixTrackingEngine(std::string model_id, int max_ctx, ReplyFn reply_fn)
        : model_id_(std::move(model_id)),
          max_ctx_tokens_(max_ctx),
          reply_fn_(std::move(reply_fn)) {}

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return max_ctx_tokens_; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override {
        LiveStats st{};
        st.model_id = model_id_;
        st.max_ctx_tokens = max_ctx_tokens_;
        return st;
    }

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        const std::function<void(int, int)>& on_prefill,
        const std::function<void(std::span<const TokenLogprob>)>&,
        const std::function<void(int, int)>&) override {
        int reused = 0;
        int turn_index = 0;
        {
            std::lock_guard lk(mu_);
            turn_index = turn_count_++;
            const std::size_t common_limit = std::min(last_prompt_.size(), prompt.ids.size());
            std::size_t matched = 0;
            while (matched < common_limit && last_prompt_[matched] == prompt.ids[matched]) {
                ++matched;
            }
            reused = static_cast<int>(matched);
            last_prompt_.assign(prompt.ids.begin(), prompt.ids.end());
        }
        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        const int created = std::max(0, prompt_tokens - reused);
        if (on_prefill) on_prefill(reused, created);

        const std::vector<int32_t> reply = reply_fn_(prompt, turn_index);
        const int cap = max_new_tokens > 0 ? std::min<int>(static_cast<int>(reply.size()), max_new_tokens)
                                           : static_cast<int>(reply.size());

        GenerateStats st{};
        st.prompt_tokens = prompt_tokens;
        st.reused_tokens = reused;
        st.reuse = reused > 0 ? ReuseMode::extend : ReuseMode::none;

        int emitted = 0;
        while (emitted < cap) {
            if (cancel.is_requested()) {
                st.finish = FinishReason::cancelled;
                break;
            }
            const int chunk = std::min(3, cap - emitted);
            if (!on_tokens(std::span<const int32_t>(
                    reply.data() + static_cast<std::size_t>(emitted),
                    static_cast<std::size_t>(chunk)))) {
                st.finish = FinishReason::stop;
                emitted += chunk;
                break;
            }
            emitted += chunk;
        }
        st.generated_tokens = emitted;
        if (st.finish == FinishReason::stop && emitted >= max_new_tokens &&
            max_new_tokens > 0 && static_cast<int>(reply.size()) > max_new_tokens) {
            st.finish = FinishReason::length;
        }
        return st;
    }

  private:
    std::string model_id_;
    int max_ctx_tokens_ = 4096;
    ReplyFn reply_fn_;
    mutable std::mutex mu_;
    std::vector<int32_t> last_prompt_;
    int turn_count_ = 0;
};

class SleepableControlledEngine final : public Engine {
  public:
    using GenerateFn = std::function<GenerateStats(
        const Prompt&, int, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>&, CancelToken)>;

    SleepableControlledEngine(std::string model_id, GenerateFn fn)
        : model_id_(std::move(model_id)), fn_(std::move(fn)) {}

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return 8192; }
    bool has_vision() const noexcept override { return false; }
    std::size_t resident_vram_bytes() const noexcept override { return std::size_t{256} << 20; }

    bool can_sleep_to_ram() const noexcept override { return true; }
    bool sleep_to_ram(std::size_t) override {
        sleep_calls_.fetch_add(1, std::memory_order_acq_rel);
        parked_.store(true, std::memory_order_release);
        return true;
    }

    bool wake_from_ram() override {
        wake_calls_.fetch_add(1, std::memory_order_acq_rel);
        if (fail_next_wake_.exchange(false, std::memory_order_acq_rel)) {
            return false;
        }
        parked_.store(false, std::memory_order_release);
        return true;
    }

    bool is_parked() const noexcept override { return parked_.load(std::memory_order_acquire); }

    LiveStats live_stats() const override {
        LiveStats st{};
        st.model_id = model_id_;
        st.max_ctx_tokens = 8192;
        return st;
    }

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        const std::function<void(int, int)>& on_prefill,
        const std::function<void(std::span<const TokenLogprob>)>&,
        const std::function<void(int, int)>&) override {
        if (on_prefill) on_prefill(0, static_cast<int>(prompt.ids.size()));
        return fn_(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel);
    }

    void fail_next_wake() noexcept { fail_next_wake_.store(true, std::memory_order_release); }
    int sleep_calls() const noexcept { return sleep_calls_.load(std::memory_order_acquire); }
    int wake_calls() const noexcept { return wake_calls_.load(std::memory_order_acquire); }

  private:
    std::string model_id_;
    GenerateFn fn_;
    std::atomic<bool> parked_{false};
    std::atomic<bool> fail_next_wake_{false};
    std::atomic<int> sleep_calls_{0};
    std::atomic<int> wake_calls_{0};
};

std::string raw_send_and_read_all(int port, std::string_view wire, std::size_t chunk_bytes = 0) {
    const os::SocketHandle fd = os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port), 2000);
    SEPPIA_TEST_CHECK(fd != os::k_invalid_socket);
    const std::size_t step = chunk_bytes == 0 ? wire.size() : chunk_bytes;
    std::string resp;
    std::array<std::byte, 1024> buf{};
    auto drain_recv = [&] {
        for (;;) {
            bool rwb = false;
            const int64_t rn = os::recv_nonblock(fd, buf, rwb);
            if (rn > 0) {
                resp.append(reinterpret_cast<const char*>(buf.data()), static_cast<std::size_t>(rn));
            } else {
                break;
            }
        }
    };
    for (std::size_t off = 0; off < wire.size();) {
        drain_recv();
        if (resp.find("\r\n\r\n") != std::string::npos && !resp.starts_with("HTTP/1.1 100")) break;
        const std::size_t n = std::min(step, wire.size() - off);
        bool wb = false;
        const int64_t sent = os::send_nonblock(
            fd,
            std::span<const std::byte>(reinterpret_cast<const std::byte*>(wire.data() + off), n),
            wb);
        if (sent > 0) {
            off += static_cast<std::size_t>(sent);
        } else if (wb && os::wait_socket(fd, false, true, 2000)) {
            continue;
        } else {
            break;
        }
    }
    for (;;) {
        bool wb = false;
        const int64_t n = os::recv_nonblock(fd, buf, wb);
        if (n > 0) {
            resp.append(reinterpret_cast<const char*>(buf.data()), static_cast<std::size_t>(n));
        } else if (wb && os::wait_socket(fd, true, false, 2000)) {
            continue;
        } else {
            break;
        }
    }
    os::close_socket(fd);
    return resp;
}

std::string format_chunked_post(std::string_view path, std::span<const std::string_view> chunks,
                                std::string_view ext = {}, std::string_view trailer = {}) {
    std::string out;
    out += "POST ";
    out += path;
    out += " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
           "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    for (std::string_view ch : chunks) {
        char hex[32];
        const int n = std::snprintf(hex, sizeof(hex), "%zx", ch.size());
        SEPPIA_TEST_CHECK(n > 0);
        out.append(hex, static_cast<std::size_t>(n));
        if (!ext.empty()) out += ext;
        out += "\r\n";
        out.append(ch.data(), ch.size());
        out += "\r\n";
    }
    out += "0\r\n";
    if (!trailer.empty()) {
        out += trailer;
        out += "\r\n";
    }
    out += "\r\n";
    return out;
}

int parse_http_status_code(std::string_view resp) {
    const std::size_t sp = resp.find(' ');
    if (sp == std::string_view::npos || sp + 4 > resp.size()) return 0;
    return std::atoi(std::string(resp.substr(sp + 1, 3)).c_str());
}

void close_with_rst(socket_t fd) noexcept {
    linger lg{};
    lg.l_onoff = 1;
    lg.l_linger = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg),
                       static_cast<socklen_t>(sizeof(lg)));
    httplib::detail::close_socket(fd);
}

socket_t open_sse_and_read_first_event(int port, std::string_view json_body) {
    const socket_t fd = test::connect_raw(port);
    std::string req;
    req.reserve(256 + json_body.size());
    req += "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
           "Content-Type: application/json\r\nContent-Length: ";
    req += std::to_string(json_body.size());
    req += "\r\nConnection: close\r\n\r\n";
    req += json_body;
    test::send_all(fd, req);

    std::string buf;
    char tmp[512];
    while (buf.find("data: ") == std::string::npos) {
        const auto n = ::recv(fd, tmp, static_cast<int>(sizeof(tmp)), 0);
        if (n <= 0) {
            httplib::detail::close_socket(fd);
            seppia::test::fail_at(__FILE__, __LINE__, "SSE closed before first frame: " + buf);
        }
        buf.append(tmp, static_cast<std::size_t>(n));
    }
    SEPPIA_TEST_CHECK(buf.find("200 OK") != std::string::npos);
    SEPPIA_TEST_CHECK(buf.find("text/event-stream") != std::string::npos);
    return fd;
}

struct ParsedSseSummary {
    std::string reasoning;
    std::string content;
    Json tool_calls = Json::array();
    Json final_usage;
    bool saw_empty_choices_usage = false;
    bool saw_done = false;
    std::string finish_reason;
};

ParsedSseSummary parse_opencode_sse(const std::string& body) {
    ParsedSseSummary out;
    bool saw_done = false;
    const auto chunks = test::parse_openai_sse_chunks(body, saw_done);
    out.saw_done = saw_done;

    std::map<int, Json> tool_by_idx;
    for (const Json& ch : chunks) {
        if (ch.contains("usage") && ch.at("usage").is_object()) {
            out.final_usage = ch.at("usage");
            if (ch.contains("choices") && ch.at("choices").is_array() && ch.at("choices").empty()) {
                out.saw_empty_choices_usage = true;
            }
        }
        if (!ch.contains("choices") || !ch.at("choices").is_array() || ch.at("choices").empty()) {
            continue;
        }
        const Json& c0 = ch.at("choices").at(0);
        if (c0.contains("finish_reason") && c0.at("finish_reason").is_string()) {
            out.finish_reason = c0.at("finish_reason").get<std::string>();
        }
        if (!c0.contains("delta") || !c0.at("delta").is_object()) continue;
        const Json& delta = c0.at("delta");
        if (delta.contains("reasoning_content") && delta.at("reasoning_content").is_string()) {
            out.reasoning += delta.at("reasoning_content").get<std::string>();
        }
        if (delta.contains("content") && delta.at("content").is_string()) {
            out.content += delta.at("content").get<std::string>();
        }
        if (delta.contains("tool_calls") && delta.at("tool_calls").is_array()) {
            for (const Json& tc : delta.at("tool_calls")) {
                const int idx = tc.value("index", 0);
                Json& slot = tool_by_idx[idx];
                if (slot.is_null()) {
                    slot = Json{{"id", ""}, {"type", "function"}, {"function", {{"name", ""}, {"arguments", ""}}}};
                }
                if (tc.contains("id") && tc.at("id").is_string() && !tc.at("id").get<std::string>().empty()) {
                    slot["id"] = tc.at("id");
                }
                if (tc.contains("function") && tc.at("function").is_object()) {
                    const Json& fn = tc.at("function");
                    if (fn.contains("name") && fn.at("name").is_string()) {
                        slot["function"]["name"] =
                            slot["function"]["name"].get<std::string>() + fn.at("name").get<std::string>();
                    }
                    if (fn.contains("arguments") && fn.at("arguments").is_string()) {
                        slot["function"]["arguments"] =
                            slot["function"]["arguments"].get<std::string>() +
                            fn.at("arguments").get<std::string>();
                    }
                }
            }
        }
    }
    for (auto& [_, tc] : tool_by_idx) out.tool_calls.push_back(std::move(tc));
    return out;
}

void test_opencode_30_turn_tool_session() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    constexpr int k_max_ctx = 4096;

    PrefixTrackingEngine engine(
        "qwen4-opencode", k_max_ctx, [&](const Prompt&, int turn_idx) {
            if (turn_idx == 27) {
                return fmt.tokenizer().encode(
                    "check</think>\n\nalpha STOP_MARKER trailing_secret<|im_end|>", true);
            }
            if (turn_idx == 24) {
                return fmt.tokenizer().encode(
                    "run shell</think>\n\n<tool_call>\n<function=run_cmd>\n"
                    "<parameter=cmd>\nstatus\n</parameter>\n</function>\n</tool_call><|im_end|>",
                    true);
            }
            if (turn_idx % 4 == 0) {
                return fmt.tokenizer().encode(
                    "plan step</think>\n\n<tool_call>\n<function=read_file>\n"
                    "<parameter=path>\nsrc/a.cpp\n</parameter>\n</function>\n</tool_call>\n"
                    "<tool_call>\n<function=grep>\n<parameter=pattern>\nmain\n</parameter>\n"
                    "</function>\n</tool_call><|im_end|>",
                    true);
            }
            if (turn_idx % 4 == 1) {
                return fmt.tokenizer().encode(
                    "edit step</think>\n\n<tool_call>\n<function=edit_file>\n"
                    "<parameter=path>\nsrc/a.cpp\n</parameter>\n"
                    "<parameter=content>\nline_ok\n</parameter>\n</function>\n</tool_call><|im_end|>",
                    true);
            }
            return fmt.tokenizer().encode(
                "verify</think>\n\nanswer_turn_" + std::to_string(turn_idx) + "<|im_end|>", true);
        });

    serve::ServerOptions opts;
    opts.model_id = "qwen4-opencode";
    opts.max_queue = 8;
    opts.structured_outputs = true;
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(10, 0);

    Json base_tools = Json::parse(R"([
        {"type":"function","function":{"name":"read_file","description":"Read file",
         "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
        {"type":"function","function":{"name":"edit_file","description":"Edit file",
         "parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
        {"type":"function","function":{"name":"grep","description":"Search code",
         "parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}}
    ])");

    Json mutated_tools = base_tools;
    mutated_tools.push_back(Json::parse(R"({
        "type":"function","function":{"name":"run_cmd","description":"Run command",
        "parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}
    })"));

    Json messages = Json::array({
        {{"role", "system"}, {"content", "You are OpenCode coding assistant."}},
    });

    int prev_cached = -1;
    int prev_prompt_tokens = 0;

    for (int turn = 0; turn < 29; ++turn) {
        if (turn == 19) {
            messages = Json::array({
                {{"role", "system"}, {"content", "You are OpenCode coding assistant."}},
                {{"role", "user"}, {"content", "Compacted summary of turns 0..18: all edits green."}},
            });
        } else {
            messages.push_back({{"role", "user"}, {"content", "turn " + std::to_string(turn) + " task"}});
        }

        const Json& active_tools = (turn >= 24) ? mutated_tools : base_tools;
        Json req = {
            {"model", "qwen4-opencode"},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
            {"tools", active_tools},
            {"messages", messages},
        };
        if (turn == 27) {
            req["stop"] = Json::array({"STOP_MARKER"});
        } else if (turn == 24) {
            req["tool_choice"] = Json{{"type", "function"}, {"function", {{"name", "run_cmd"}}}};
        } else if (turn == 22) {
            req["tool_choice"] = "none";
        } else if (turn % 4 == 0) {
            req["tool_choice"] = "required";
        } else {
            req["tool_choice"] = "auto";
        }

        const httplib::Headers no_expect{{"Expect", ""}};
        const auto res = test::post_raw(cli, "/v1/chat/completions", req.dump(), 200, no_expect);
        const ParsedSseSummary sse = parse_opencode_sse(res.body);

        SEPPIA_TEST_CHECK(sse.saw_done);
        SEPPIA_TEST_CHECK(sse.saw_empty_choices_usage);
        SEPPIA_TEST_CHECK(sse.final_usage.is_object());

        const int prompt_tok = sse.final_usage.at("prompt_tokens").get<int>();
        const int comp_tok = sse.final_usage.at("completion_tokens").get<int>();
        const int total_tok = sse.final_usage.at("total_tokens").get<int>();
        const int cached_tok = sse.final_usage.at("prompt_tokens_details").at("cached_tokens").get<int>();

        SEPPIA_TEST_CHECK(prompt_tok > 0);
        SEPPIA_TEST_CHECK(comp_tok > 0);
        SEPPIA_TEST_EQ(total_tok, prompt_tok + comp_tok);
        SEPPIA_TEST_CHECK(cached_tok >= 0 && cached_tok <= prompt_tok);

        if (turn >= 1 && turn < 19) {
            SEPPIA_TEST_CHECK(cached_tok > 0);
            SEPPIA_TEST_CHECK(cached_tok >= prev_cached);
        }
        if (turn == 24) {
            SEPPIA_TEST_CHECK(cached_tok < prev_prompt_tokens);
            SEPPIA_TEST_EQ(sse.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(sse.tool_calls.at(0).at("function").at("name").get<std::string>(),
                           std::string("run_cmd"));
        }
        if (turn == 27) {
            SEPPIA_TEST_CHECK(sse.content.find("alpha") != std::string::npos);
            SEPPIA_TEST_CHECK(sse.content.find("STOP_MARKER") == std::string::npos);
            SEPPIA_TEST_CHECK(sse.content.find("trailing_secret") == std::string::npos);
            SEPPIA_TEST_EQ(sse.finish_reason, std::string("stop"));
        }

        if (!sse.tool_calls.empty()) {
            SEPPIA_TEST_EQ(sse.finish_reason, std::string("tool_calls"));
            if (turn % 4 == 0 && turn != 24) {
                SEPPIA_TEST_EQ(sse.tool_calls.size(), std::size_t{2});
            }
            messages.push_back({
                {"role", "assistant"},
                {"content", nullptr},
                {"tool_calls", sse.tool_calls},
            });
            for (std::size_t idx = 0; idx < sse.tool_calls.size(); ++idx) {
                const std::string call_id = sse.tool_calls.at(idx).at("id").get<std::string>();
                SEPPIA_TEST_CHECK(!call_id.empty());
                messages.push_back({
                    {"role", "tool"},
                    {"tool_call_id", call_id},
                    {"content", (idx == 1) ? "error: file locked" : "ok"},
                });
            }
        } else {
            messages.push_back({{"role", "assistant"}, {"content", sse.content}});
        }

        prev_cached = cached_tok;
        prev_prompt_tokens = prompt_tok;
    }

    std::string giant_user;
    giant_user.reserve(24000);
    for (int i = 0; i < 6000; ++i) giant_user += "tok ";
    const Json overflow_req = {
        {"model", "qwen4-opencode"},
        {"stream", true},
        {"stream_options", {{"include_usage", true}}},
        {"messages", Json::array({{{"role", "user"}, {"content", giant_user}}})},
    };
    const httplib::Headers no_expect{{"Expect", ""}};
    const auto overflow_res = test::post_raw(cli, "/v1/chat/completions", overflow_req.dump(), 400, no_expect);
    test::check_openai_error(Json::parse(overflow_res.body), "invalid_request_error", 400);

    const auto health = test::get_json(cli, "/health", 200);
    SEPPIA_TEST_EQ(health.at("running").get<int>(), 0);
    SEPPIA_TEST_EQ(health.at("waiting").get<int>(), 0);

    server.stop();
}

void test_admin_sleep_wake_under_traffic() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> reply_toks = fmt.tokenizer().encode("</think>\n\nwake_ok<|im_end|>", true);

    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool hold_first = true;
    bool first_entered = false;
    bool release_first = false;
    std::atomic<int> factory_calls{0};
    std::atomic<bool> fail_next_factory{false};
    SleepableControlledEngine* engine_ptr = nullptr;

    serve::ModelSpec spec;
    spec.id = "sleep-m1";
    spec.device_indices = {0};
    spec.max_model_len = 8192;

    auto factory = [&](const serve::ModelSpec& s) -> serve::LoadedModel {
        factory_calls.fetch_add(1, std::memory_order_acq_rel);
        if (fail_next_factory.exchange(false, std::memory_order_acq_rel)) {
            throw std::runtime_error("simulated OOM on reload");
        }
        auto eng = std::make_unique<SleepableControlledEngine>(
            s.id,
            [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken cancel) -> GenerateStats {
                {
                    std::unique_lock lk(gate_mu);
                    if (hold_first) {
                        hold_first = false;
                        first_entered = true;
                        gate_cv.notify_all();
                        gate_cv.wait_for(lk, std::chrono::seconds(5),
                                         [&] { return release_first || cancel.is_requested(); });
                    }
                }
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                if (cancel.is_requested()) {
                    st.finish = FinishReason::cancelled;
                    return st;
                }
                (void)on_tokens(reply_toks);
                st.generated_tokens = static_cast<int>(reply_toks.size());
                st.finish = FinishReason::stop;
                return st;
            });
        engine_ptr = eng.get();
        return serve::LoadedModel{std::move(eng), fmt};
    };

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.max_queue_per_model = 8;
    ropts.ram_park_budget_bytes = std::size_t{2} << 30;
    ropts.ram_floor_bytes = 0;
    ropts.mem_avail_fn = [] { return std::size_t{16} << 30; };
    if (!os::supports_vmm_ram_parking()) {
        SEPPIA_TEST_THROWS((void)serve::ModelRouter({spec}, ropts, factory),
                           std::invalid_argument);
        return;
    }
    serve::ModelRouter router({spec}, ropts, factory);
    SEPPIA_TEST_CHECK(router.load("sleep-m1").ok());
    SEPPIA_TEST_CHECK(engine_ptr != nullptr);

    serve::ServerOptions opts;
    opts.model_id = "sleep-m1";
    opts.admin_api_key = "adm-sleep-key";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;
    serve::Server server(router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client pub("127.0.0.1", server.port());
    httplib::Client adm("127.0.0.1", server.admin_port());
    pub.set_read_timeout(10, 0);
    adm.set_read_timeout(10, 0);
    const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-sleep-key"}};

    std::atomic<int> inflight_status{0};
    std::thread inflight_req([&] {
        try {
            httplib::Client c("127.0.0.1", server.port());
            c.set_read_timeout(10, 0);
            const auto r = c.Post("/v1/chat/completions",
                                  test::chat_req("sleep-m1", "active before sleep").dump(),
                                  "application/json");
            inflight_status.store(r ? r->status : 0, std::memory_order_release);
        } catch (...) {
            inflight_status.store(-1, std::memory_order_release);
        }
    });

    {
        std::unique_lock lk(gate_mu);
        SEPPIA_TEST_CHECK(gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return first_entered; }));
    }

    std::atomic<int> sleep_status{0};
    std::string sleep_state;
    std::thread sleep_caller([&] {
        try {
            httplib::Client a("127.0.0.1", server.admin_port());
            a.set_read_timeout(10, 0);
            const auto r = a.Post("/admin/models/sleep", adm_hdr, R"({"model":"sleep-m1"})",
                                  "application/json");
            if (r) {
                sleep_status.store(r->status, std::memory_order_release);
                if (r->status == 200) {
                    sleep_state = Json::parse(r->body).at("state").get<std::string>();
                }
            }
        } catch (...) {
            sleep_status.store(-1, std::memory_order_release);
        }
    });

    {
        const auto wait_end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < wait_end) {
            const auto snap = router.find("sleep-m1");
            if (snap.has_value() && snap->state == serve::ModelState::draining) break;
            std::this_thread::yield();
        }
    }

    {
        std::lock_guard lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();

    inflight_req.join();
    sleep_caller.join();

    SEPPIA_TEST_EQ(inflight_status.load(std::memory_order_acquire), 200);
    SEPPIA_TEST_EQ(sleep_status.load(std::memory_order_acquire), 200);
    SEPPIA_TEST_EQ(sleep_state, std::string("parked"));
    SEPPIA_TEST_CHECK(engine_ptr->is_parked());
    SEPPIA_TEST_CHECK(router.parked_bytes() > 0);

    const auto snap_parked = router.find("sleep-m1");
    SEPPIA_TEST_CHECK(snap_parked.has_value());
    SEPPIA_TEST_EQ(snap_parked->active_leases, 0);

    engine_ptr->fail_next_wake();
    fail_next_factory.store(true, std::memory_order_release);
    const auto failed_wake =
        test::post_raw(adm, "/admin/models/wake", R"({"model":"sleep-m1"})", 500, adm_hdr);
    SEPPIA_TEST_CHECK(Json::parse(failed_wake.body).contains("error"));
    SEPPIA_TEST_EQ(router.parked_bytes(), std::size_t{0});

    const auto reload_ok =
        test::post_json(adm, "/admin/models/load", Json{{"model", "sleep-m1"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(reload_ok.at("state").get<std::string>(), std::string("ready"));
    SEPPIA_TEST_CHECK(!engine_ptr->is_parked());
    SEPPIA_TEST_CHECK(factory_calls.load(std::memory_order_acquire) >= 3);

    const auto post_wake =
        test::post_json(pub, "/v1/chat/completions", test::chat_req("sleep-m1", "after wake 1"), 200);
    SEPPIA_TEST_EQ(post_wake.at("choices").at(0).at("message").at("content").get<std::string>(),
                   std::string("wake_ok"));

    const auto sleep2 =
        test::post_json(adm, "/admin/models/sleep", Json{{"model", "sleep-m1"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(sleep2.at("state").get<std::string>(), std::string("parked"));

    const auto ok_wake =
        test::post_json(adm, "/admin/models/wake", Json{{"model", "sleep-m1"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(ok_wake.at("state").get<std::string>(), std::string("ready"));

    const auto sleep3 =
        test::post_json(adm, "/admin/models/sleep", Json{{"model", "sleep-m1"}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(sleep3.at("state").get<std::string>(), std::string("parked"));

    const auto auto_wake_chat =
        test::post_json(pub, "/v1/chat/completions", test::chat_req("sleep-m1", "auto wake"), 200);
    SEPPIA_TEST_EQ(auto_wake_chat.at("choices").at(0).at("message").at("content").get<std::string>(),
                   std::string("wake_ok"));

    auto final_snap = router.find("sleep-m1");
    {
        const auto wait_end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < wait_end) {
            final_snap = router.find("sleep-m1");
            if (final_snap.has_value() && final_snap->active_leases == 0 &&
                final_snap->queue.running == 0 && final_snap->queue.waiting == 0) {
                break;
            }
            std::this_thread::yield();
        }
    }
    SEPPIA_TEST_CHECK(final_snap.has_value());
    SEPPIA_TEST_CHECK(final_snap->state == serve::ModelState::ready);
    SEPPIA_TEST_EQ(final_snap->active_leases, 0);
    SEPPIA_TEST_EQ(final_snap->queue.running, 0);
    SEPPIA_TEST_EQ(final_snap->queue.waiting, 0);
    SEPPIA_TEST_CHECK(engine_ptr->sleep_calls() >= 2);
    SEPPIA_TEST_CHECK(engine_ptr->wake_calls() >= 2);

    server.stop();
}

void test_http11_chunked_smuggling_pipelining_and_disconnects() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> slow_toks = [&] {
        std::string s = "</think>\n\n";
        for (int i = 0; i < 40; ++i) s += "tok ";
        s += "<|im_end|>";
        return fmt.tokenizer().encode(s, true);
    }();
    const std::vector<int32_t> fast_toks = fmt.tokenizer().encode("</think>\n\nok_wire<|im_end|>", true);

    test::ContractConfig cfg;
    cfg.model_id = "wire-m1";
    cfg.max_ctx_tokens = 8192;
    cfg.chunk_tokens = 2;
    cfg.responder = [&](const Prompt& p) {
        const std::string text = fmt.tokenizer().decode(p.ids);
        return text.find("SLOW_SSE") != std::string::npos ? slow_toks : fast_toks;
    };

    serve::ServerOptions opts;
    opts.model_id = "wire-m1";
    opts.max_queue = 16;
    opts.http.max_body_bytes = 4096;
    test::TestServer ts(std::move(cfg), fmt, opts);
    const int port = ts.server.port();

    const std::string body = test::chat_req("wire-m1", "chunked_ok").dump();
    {
        const std::size_t mid = body.size() / 2;
        const std::array<std::string_view, 2> chunks = {
            std::string_view(body).substr(0, mid),
            std::string_view(body).substr(mid),
        };
        const std::string wire = format_chunked_post("/v1/chat/completions", chunks, ";ext=1", "X-Trailer: ok");
        const std::string resp_1b = raw_send_and_read_all(port, wire, 1);
        SEPPIA_TEST_EQ(parse_http_status_code(resp_1b), 200);
        SEPPIA_TEST_CHECK(resp_1b.find("ok_wire") != std::string::npos);

        const std::string resp_3b = raw_send_and_read_all(port, wire, 3);
        SEPPIA_TEST_EQ(parse_http_status_code(resp_3b), 200);
        SEPPIA_TEST_CHECK(resp_3b.find("ok_wire") != std::string::npos);
    }

    {
        const std::vector<std::pair<std::string, int>> smuggling_cases = {
            {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Content-Length: 2\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n",
                400,
            },
            {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Content-Length: 2\r\nContent-Length: 4\r\nConnection: close\r\n\r\n{}",
                400,
            },
            {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\nGHI\r\n{}\r\n0\r\n\r\n",
                400,
            },
            {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Content-Length: -5\r\nConnection: close\r\n\r\n",
                400,
            },
            {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Content-Length: 999999999999999999999999\r\nConnection: close\r\n\r\n",
                413,
            },
            {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Content-Type: application/json\r\nConnection: close\r\n\r\n",
                411,
            },
            {
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "X-Request-Id: ok\r\nInjected: bad\r\nConnection: close\r\n\r\n",
                200,
            },
        };
        for (const auto& [raw, expected_code] : smuggling_cases) {
            const std::string resp = raw_send_and_read_all(port, raw);
            SEPPIA_TEST_EQ(parse_http_status_code(resp), expected_code);
        }

        const std::string crlf_req_id =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "X-Request-Id: bad\x01id\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        const std::string bad_id_resp = raw_send_and_read_all(port, crlf_req_id);
        SEPPIA_TEST_EQ(parse_http_status_code(bad_id_resp), 400);

        const std::string oversized_chunk(opts.http.max_body_bytes + 128, 'a');
        const std::array<std::string_view, 1> big_chunks = {oversized_chunk};
        const std::string big_resp =
            raw_send_and_read_all(port, format_chunked_post("/v1/chat/completions", big_chunks));
        SEPPIA_TEST_EQ(parse_http_status_code(big_resp), 413);

        const std::string bad_utf8_json =
            "{\"model\":\"wire-m1\",\"messages\":[{\"role\":\"user\",\"content\":\"\xFF\xFE\"}]}";
        const auto utf8_res = ts.cli.Post("/v1/chat/completions", bad_utf8_json, "application/json");
        SEPPIA_TEST_CHECK(utf8_res != nullptr);
        SEPPIA_TEST_EQ(utf8_res->status, 400);
    }

    {
        test::SocketGuard sock(test::connect_raw(port));
        std::string pipelined;
        for (int i = 0; i < 6; ++i) {
            const bool is_last = (i == 5);
            const char* conn = is_last ? "close" : "keep-alive";
            if ((i & 1) == 0) {
                pipelined += "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: ";
                pipelined += conn;
                pipelined += "\r\n\r\n";
            } else {
                pipelined += "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                             "Content-Type: application/json\r\nContent-Length: ";
                pipelined += std::to_string(body.size());
                pipelined += "\r\nConnection: ";
                pipelined += conn;
                pipelined += "\r\n\r\n";
                pipelined += body;
            }
        }
        test::send_all(sock.fd, pipelined);
        std::string resp;
        char buf[2048];
        for (;;) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<std::size_t>(n));
        }
        std::size_t count_200 = 0;
        std::size_t pos = 0;
        while ((pos = resp.find("HTTP/1.1 200 OK", pos)) != std::string::npos) {
            ++count_200;
            pos += 15;
        }
        SEPPIA_TEST_EQ(count_200, std::size_t{6});
    }

    {
        constexpr int k_clients = 8;
        std::barrier gate(k_clients);
        std::atomic<int> survived_ok{0};
        std::atomic<int> failures{0};
        const std::string slow_sse_body =
            test::chat_req("wire-m1", "SLOW_SSE", {{"stream", true}}).dump();

        std::vector<std::thread> clients;
        clients.reserve(k_clients);
        for (int i = 0; i < k_clients; ++i) {
            clients.emplace_back([&, i] {
                try {
                    const socket_t fd = open_sse_and_read_first_event(port, slow_sse_body);
                    gate.arrive_and_wait();
                    if ((i & 1) == 0) {
                        close_with_rst(fd);
                    } else {
                        std::string tail;
                        char buf[1024];
                        for (;;) {
                            const auto n = ::recv(fd, buf, static_cast<int>(sizeof(buf)), 0);
                            if (n <= 0) break;
                            tail.append(buf, static_cast<std::size_t>(n));
                        }
                        httplib::detail::close_socket(fd);
                        if (tail.find("[DONE]") != std::string::npos) {
                            survived_ok.fetch_add(1, std::memory_order_acq_rel);
                        } else {
                            failures.fetch_add(1, std::memory_order_acq_rel);
                        }
                    }
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_acq_rel);
                    gate.arrive_and_wait();
                }
            });
        }
        for (auto& th : clients) th.join();
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_EQ(survived_ok.load(std::memory_order_acquire), k_clients / 2);

        const auto health = test::get_json(ts.cli, "/health", 200);
        SEPPIA_TEST_EQ(health.at("waiting").get<int>(), 0);
    }
}

void test_graceful_drain_under_active_sse() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> chunk_toks = fmt.tokenizer().encode("</think>\n\ngo ", true);
    const std::vector<int32_t> end_toks = fmt.tokenizer().encode("done<|im_end|>", true);

    std::mutex mu;
    std::condition_variable cv;
    int active_started = 0;
    bool allow_healthy_finish = false;

    SleepableControlledEngine engine(
        "drain-m1",
        [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
            const std::function<bool(std::span<const int32_t>)>& on_tokens,
            CancelToken cancel) -> GenerateStats {
            const std::string decoded = fmt.tokenizer().decode(prompt.ids);
            const bool is_stalled = decoded.find("STALLED_REQ") != std::string::npos;
            {
                std::lock_guard lk(mu);
                ++active_started;
            }
            cv.notify_all();

            GenerateStats st{};
            st.prompt_tokens = static_cast<int>(prompt.ids.size());
            if (!on_tokens(chunk_toks)) {
                st.finish = FinishReason::cancelled;
                return st;
            }
            if (is_stalled) {
                while (!cancel.is_requested()) {
                    std::unique_lock lk(mu);
                    cv.wait_for(lk, std::chrono::milliseconds(5),
                                [&] { return cancel.is_requested(); });
                }
                st.finish = FinishReason::cancelled;
                st.generated_tokens = static_cast<int>(chunk_toks.size());
                return st;
            }
            {
                std::unique_lock lk(mu);
                cv.wait_for(lk, std::chrono::seconds(5),
                            [&] { return allow_healthy_finish || cancel.is_requested(); });
            }
            if (cancel.is_requested()) {
                st.finish = FinishReason::cancelled;
                st.generated_tokens = static_cast<int>(chunk_toks.size());
                return st;
            }
            (void)on_tokens(end_toks);
            st.generated_tokens = static_cast<int>(chunk_toks.size() + end_toks.size());
            st.finish = FinishReason::stop;
            return st;
        });

    serve::ServerOptions opts;
    opts.model_id = "drain-m1";
    opts.max_queue = 8;
    opts.admin_api_key = "adm-drain";
    opts.separate_admin_listener = true;
    opts.admin_host = "127.0.0.1";
    opts.admin_port = 0;
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client pub("127.0.0.1", server.port());
    httplib::Client adm("127.0.0.1", server.admin_port());
    pub.set_read_timeout(5, 0);
    adm.set_read_timeout(5, 0);
    const httplib::Headers adm_hdr{{"X-Admin-Key", "adm-drain"}};

    (void)test::get_raw(pub, "/readyz", 200);

    const std::string healthy_body =
        test::chat_req("drain-m1", "HEALTHY_REQ", {{"stream", true}}).dump();
    const std::string stalled_body =
        test::chat_req("drain-m1", "STALLED_REQ", {{"stream", true}}).dump();

    const socket_t healthy_fd = open_sse_and_read_first_event(server.port(), healthy_body);
    std::promise<std::string> healthy_tail_p;
    auto healthy_tail_f = healthy_tail_p.get_future();
    std::thread healthy_reader([&] {
        std::string tail;
        char buf[512];
        for (;;) {
            const auto n = ::recv(healthy_fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            tail.append(buf, static_cast<std::size_t>(n));
        }
        httplib::detail::close_socket(healthy_fd);
        healthy_tail_p.set_value(std::move(tail));
    });

    const auto drain_ack =
        test::post_json(adm, "/admin/drain", Json{{"wait", false}}, 200, adm_hdr);
    SEPPIA_TEST_EQ(drain_ack.at("phase").get<std::string>(), std::string("draining"));

    const auto ready_draining = test::get_raw(pub, "/readyz", 503);
    SEPPIA_TEST_CHECK(!ready_draining.get_header_value("Retry-After").empty());

    const auto newcomer = test::post_raw(pub, "/v1/chat/completions", stalled_body, 503);
    SEPPIA_TEST_CHECK(!newcomer.get_header_value("Retry-After").empty());

    {
        std::lock_guard lk(mu);
        allow_healthy_finish = true;
    }
    cv.notify_all();

    SEPPIA_TEST_CHECK(healthy_tail_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    const std::string healthy_tail = healthy_tail_f.get();
    healthy_reader.join();
    SEPPIA_TEST_CHECK(healthy_tail.find("[DONE]") != std::string::npos);

    const auto resume_ack = test::post_json(adm, "/admin/resume", Json::object(), 200, adm_hdr);
    SEPPIA_TEST_EQ(resume_ack.at("phase").get<std::string>(), std::string("ready"));
    (void)test::get_raw(pub, "/readyz", 200);

    const socket_t stalled_fd = open_sse_and_read_first_event(server.port(), stalled_body);
    std::promise<bool> stalled_closed_p;
    auto stalled_closed_f = stalled_closed_p.get_future();
    std::thread stalled_reader([&] {
        char buf[256];
        while (::recv(stalled_fd, buf, static_cast<int>(sizeof(buf)), 0) > 0) {}
        httplib::detail::close_socket(stalled_fd);
        stalled_closed_p.set_value(true);
    });

    const auto t0 = std::chrono::steady_clock::now();
    server.begin_drain(0.2);
    server.stop();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();

    SEPPIA_TEST_CHECK(stalled_closed_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    stalled_reader.join();
    SEPPIA_TEST_CHECK(elapsed_ms < 5000);
}

void test_protocols_metrics_zdr_and_slow_sse_backpressure(int& contract_failures) {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    test::ContractConfig cfg;
    cfg.model_id = "proto-m1";
    cfg.max_ctx_tokens = 8192;
    cfg.chunk_tokens = 2;
    cfg.responder = [&](const Prompt& p) {
        const std::string decoded = fmt.tokenizer().decode(p.ids);
        if (decoded.find("ANTHROPIC_TOOLS") != std::string::npos) {
            return fmt.tokenizer().encode(
                "think step</think>\n\nanswer text\n<tool_call>\n<function=lookup>\n"
                "<parameter=k>\nv1\n</parameter>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=lookup>\n<parameter=k>\nv2\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>",
                true);
        }
        if (decoded.find("LONG_STREAM") != std::string::npos) {
            std::string rep = "</think>\n\n";
            for (int i = 0; i < 64; ++i) rep += "chunk ";
            rep += "<|im_end|>";
            return fmt.tokenizer().encode(rep, true);
        }
        return fmt.tokenizer().encode("thought</think>\n\nparity_reply<|im_end|>", true);
    };

    serve::ServerOptions opts;
    opts.model_id = "proto-m1";
    opts.max_queue = 16;
    opts.api_key = "secret-zdr-token-999";
    opts.zdr = true;
    test::TestServer ts(std::move(cfg), fmt, opts);
    const int port = ts.server.port();
    const httplib::Headers auth{{"Authorization", "Bearer secret-zdr-token-999"}, {"Expect", ""}};

    (void)test::post_raw(ts.cli, "/v1/chat/completions",
                         test::chat_req("proto-m1", "no auth").dump(), 401);

    {
        const std::string resp_405 = raw_send_and_read_all(
            port, "DELETE /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  "Authorization: Bearer secret-zdr-token-999\r\nConnection: close\r\n\r\n");
        const int st_405 = parse_http_status_code(resp_405);
        if (st_405 != 405 || resp_405.find("Allow:") == std::string::npos) {
            std::fprintf(stderr, "[SERVE RED] http_405_method_not_allowed: got=%d want=405+Allow\n",
                         st_405);
            ++contract_failures;
        }
        const std::string resp_405_get = raw_send_and_read_all(
            port, "POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                  "Connection: close\r\n\r\n");
        SEPPIA_TEST_EQ(parse_http_status_code(resp_405_get), 405);
        SEPPIA_TEST_CHECK(resp_405_get.find("Allow: GET") != std::string::npos);

        std::string huge_hdr = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ";
        huge_hdr.append(70000, 'a');
        huge_hdr += "\r\nConnection: close\r\n\r\n";
        const std::string resp_431 = raw_send_and_read_all(port, huge_hdr);
        const int st_431 = parse_http_status_code(resp_431);
        if (st_431 != 431) {
            std::fprintf(stderr, "[SERVE RED] http_431_header_too_large: got=%d want=431\n",
                         st_431);
            ++contract_failures;
        }
    }

    {
        const auto openai_r = test::post_json(
            ts.cli, "/v1/chat/completions", test::chat_req("proto-m1", "same prompt"), 200, auth);
        const auto anthropic_r = test::post_json(
            ts.cli, "/v1/messages",
            Json{{"model", "proto-m1"},
                 {"max_tokens", 64},
                 {"messages", Json::array({{{"role", "user"}, {"content", "same prompt"}}})}},
            200, auth);
        const auto responses_r = test::post_json(
            ts.cli, "/v1/responses",
            Json{{"model", "proto-m1"}, {"input", "same prompt"}, {"stream", false}}, 200, auth);

        const std::string o_txt =
            openai_r.at("choices").at(0).at("message").at("content").get<std::string>();
        SEPPIA_TEST_EQ(o_txt, std::string("parity_reply"));
        SEPPIA_TEST_CHECK(anthropic_r.dump().find("parity_reply") != std::string::npos);
        SEPPIA_TEST_CHECK(responses_r.dump().find("parity_reply") != std::string::npos);
    }

    {
        const Json tools = Json::parse(R"([
            {"name":"lookup","description":"Lookup key","input_schema":{
             "type":"object","properties":{"k":{"type":"string"}},"required":["k"]}}
        ])");
        Json blocks_4 = Json::array();
        for (int i = 0; i < 4; ++i) {
            blocks_4.push_back({{"type", "text"},
                                {"text", "ANTHROPIC_TOOLS part " + std::to_string(i)},
                                {"cache_control", {{"type", "ephemeral"}}}});
        }
        const auto ant_sse = test::post_raw(
            ts.cli, "/v1/messages",
            Json{{"model", "proto-m1"},
                 {"max_tokens", 128},
                 {"stream", true},
                 {"tools", tools},
                 {"messages", Json::array({{{"role", "user"}, {"content", blocks_4}}})}}
                .dump(),
            200, auth);
        const auto events = test::parse_named_sse(ant_sse.body);
        bool saw_thinking = false;
        bool saw_text = false;
        int tool_use_starts = 0;
        for (const auto& ev : events) {
            if (ev.event == "content_block_start" && ev.data.contains("content_block")) {
                const std::string t = ev.data.at("content_block").value("type", "");
                if (t == "thinking") saw_thinking = true;
                if (t == "text") saw_text = true;
                if (t == "tool_use") ++tool_use_starts;
            }
        }
        SEPPIA_TEST_CHECK(saw_thinking);
        SEPPIA_TEST_CHECK(saw_text);
        SEPPIA_TEST_EQ(tool_use_starts, 2);

        Json blocks_5 = blocks_4;
        blocks_5.push_back({{"type", "text"},
                            {"text", "5th breakpoint"},
                            {"cache_control", {{"type", "ephemeral"}}}});
        (void)test::post_raw(
            ts.cli, "/v1/messages",
            Json{{"model", "proto-m1"},
                 {"max_tokens", 32},
                 {"messages", Json::array({{{"role", "user"}, {"content", blocks_5}}})}}
                .dump(),
            400, auth);
    }

    {
        const auto resp_sse = test::post_raw(
            ts.cli, "/v1/responses",
            Json{{"model", "proto-m1"}, {"input", "seq test"}, {"stream", true}}.dump(), 200, auth);
        const auto events = test::parse_named_sse(resp_sse.body);
        SEPPIA_TEST_CHECK(!events.empty());
        int prev_seq = -1;
        for (const auto& ev : events) {
            if (ev.data.contains("sequence_number")) {
                const int seq = ev.data.at("sequence_number").get<int>();
                SEPPIA_TEST_CHECK(seq > prev_seq);
                prev_seq = seq;
            }
        }
        SEPPIA_TEST_CHECK(prev_seq >= 0);
    }

    {
        const std::string body = test::chat_req("proto-m1", "LONG_STREAM", {{"stream", true}}).dump();
        const socket_t slow_fd = test::connect_raw(port);
        std::string req;
        req += "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               "Authorization: Bearer secret-zdr-token-999\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        test::send_all(slow_fd, req);
        char first_buf[64];
        SEPPIA_TEST_CHECK(::recv(slow_fd, first_buf, static_cast<int>(sizeof(first_buf)), 0) > 0);

        constexpr int k_siblings = 3;
        std::atomic<int> sibling_ok{0};
        std::vector<std::thread> siblings;
        siblings.reserve(k_siblings);
        for (int i = 0; i < k_siblings; ++i) {
            siblings.emplace_back([&] {
                try {
                    httplib::Client c("127.0.0.1", port);
                    c.set_read_timeout(5, 0);
                    const auto r = c.Post("/v1/chat/completions", auth, body, "application/json");
                    if (r && r->status == 200 && r->body.find("[DONE]") != std::string::npos) {
                        sibling_ok.fetch_add(1, std::memory_order_acq_rel);
                    }
                } catch (...) {
                }
            });
        }
        for (auto& th : siblings) th.join();
        close_with_rst(slow_fd);
        SEPPIA_TEST_EQ(sibling_ok.load(std::memory_order_acquire), k_siblings);
    }

    {
        const auto prom = test::get_raw(ts.cli, "/metrics", 200, auth);
        SEPPIA_TEST_CHECK(prom.body.find("seppia_requests_total") != std::string::npos);
        SEPPIA_TEST_CHECK(prom.body.find("secret-zdr-token-999") == std::string::npos);

        const auto health = test::get_json(ts.cli, "/health", 200, auth);
        SEPPIA_TEST_EQ(health.at("running").get<int>(), 0);
        SEPPIA_TEST_EQ(health.at("waiting").get<int>(), 0);
    }

    {
        serve::StatsHistory hist(64, 50);
        for (int i = 0; i < 10000; ++i) {
            serve::HistorySample hs{};
            hs.ts_ms = i;
            hs.decode_tok_s = 120.0;
            hist.record_sample(std::move(hs));
        }
        const Json hj = hist.history_json();
        SEPPIA_TEST_EQ(hj.at("samples").size(), std::size_t{64});
    }
}

void test_http11_sse_keepalive_and_expect_100_contract(int& contract_failures) {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    test::ContractConfig cfg = test::make_reply_cfg("wire-ka", fmt, "</think>\n\nok<|im_end|>");
    serve::ServerOptions opts;
    opts.model_id = "wire-ka";
    opts.max_queue = 8;
    test::TestServer ts(std::move(cfg), fmt, opts);
    const int port = ts.server.port();

    {
        test::SocketGuard sock(test::connect_raw(port));
        const std::string sse_body = test::chat_req("wire-ka", "ka_sse", {{"stream", true}}).dump();
        std::string req1 =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(sse_body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + sse_body;
        test::send_all(sock.fd, req1);
        std::string r1;
        char buf[1024];
        while (r1.find("\r\n0\r\n\r\n") == std::string::npos) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            r1.append(buf, static_cast<std::size_t>(n));
        }
        SEPPIA_TEST_EQ(parse_http_status_code(r1), 200);
        SEPPIA_TEST_CHECK(r1.find("\r\n0\r\n\r\n") != std::string::npos);

        const bool advertised_keep_alive =
            r1.find("Connection: keep-alive") != std::string::npos;
        SEPPIA_TEST_CHECK(advertised_keep_alive);
        const std::string req2 =
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        test::send_all(sock.fd, req2);
        std::string r2;
        for (;;) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            r2.append(buf, static_cast<std::size_t>(n));
        }
        const int st_r2 = parse_http_status_code(r2);
        if (st_r2 != 200) {
            std::fprintf(stderr,
                         "[SERVE RED] http11_sse_keepalive_reuse: got=%d want=200\n", st_r2);
            ++contract_failures;
        }
    }

    {
        test::SocketGuard sock(test::connect_raw(port));
        const std::string sse_body = test::chat_req("wire-ka", "pipe_sse", {{"stream", true}}).dump();
        const std::string pipelined =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(sse_body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + sse_body +
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        test::send_all(sock.fd, pipelined);
        std::string all;
        char buf[1024];
        for (;;) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            all.append(buf, static_cast<std::size_t>(n));
        }
        const std::size_t end_sse = all.find("\r\n0\r\n\r\n");
        SEPPIA_TEST_CHECK(end_sse != std::string::npos);
        SEPPIA_TEST_EQ(parse_http_status_code(all.substr(end_sse + 7)), 200);
    }

    {
        test::SocketGuard sock(test::connect_raw(port));
        const std::string body = test::chat_req("wire-ka", "expect_100").dump();
        const std::string hdr =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nExpect: 100-continue\r\n"
            "Content-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
        const auto t0 = std::chrono::steady_clock::now();
        test::send_all(sock.fd, hdr);
        std::string interim;
        char buf[256];
        while (interim.find("\r\n\r\n") == std::string::npos) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            interim.append(buf, static_cast<std::size_t>(n));
        }
        const auto cont_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
        SEPPIA_TEST_CHECK(interim.find("HTTP/1.1 100 Continue\r\n\r\n") != std::string::npos);
        SEPPIA_TEST_CHECK(cont_ms < 250);
        test::send_all(sock.fd, body);
        std::string final_resp;
        for (;;) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            final_resp.append(buf, static_cast<std::size_t>(n));
        }
        SEPPIA_TEST_EQ(parse_http_status_code(final_resp), 200);
    }

    {
        const std::string big_prompt(1500, 'x');
        const Json big_req = test::chat_req("wire-ka", big_prompt);
        const auto t0 = std::chrono::steady_clock::now();
        const auto res = ts.cli.Post("/v1/chat/completions", big_req.dump(), "application/json");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        if (ms >= 500) {
            std::fprintf(stderr,
                         "[SERVE RED] http11_expect_100_continue_stall: elapsed_ms=%lld want<500\n",
                         static_cast<long long>(ms));
            ++contract_failures;
        }
    }
}

void test_v26_openai_anthropic_zdr_admin_fsm_and_wire_bomb(int& contract_failures) {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::string canary = "ZDR_CANARY_SECRET_999";

    {
        test::ContractConfig cfg = test::make_reply_cfg("zdr-m1", fmt, "</think>\n\nok_reply<|im_end|>");
        cfg.max_ctx_tokens = 8192;
        serve::ServerOptions opts;
        opts.model_id = "zdr-m1";
        opts.api_key = "pub-secret-key";
        opts.admin_api_key = "adm-secret-key";
        opts.separate_admin_listener = true;
        opts.admin_host = "127.0.0.1";
        opts.admin_port = 0;
        opts.zdr = true;
        opts.http.max_body_bytes = 4096;
        opts.max_queue = 16;
        opts.rpm_limit = 1000;
        test::TestServer ts(std::move(cfg), fmt, opts);
        const int port = ts.server.port();
        const int admin_port = ts.server.admin_port();
        SEPPIA_TEST_CHECK(admin_port > 0 && admin_port != port);
        httplib::Client adm_cli("127.0.0.1", admin_port);
        adm_cli.set_read_timeout(5, 0);
        const httplib::Headers pub_hdr = {{"Authorization", "Bearer pub-secret-key"}, {"Expect", ""}};
        const httplib::Headers adm_hdr = {{"X-Admin-Key", "adm-secret-key"}, {"Expect", ""}};

        {
            const auto q_auth = ts.cli.Get("/v1/models?api_key=pub-secret-key");
            if (!q_auth || q_auth->status != 401) {
                std::fprintf(stderr, "[SERVE RED] query_api_key_public_v1: status=%d want=401\n",
                             q_auth ? q_auth->status : -1);
                ++contract_failures;
            }
        }

        {
            const Json m_ok = test::get_json(ts.cli, "/v1/models/zdr-m1", 200, pub_hdr);
            SEPPIA_TEST_EQ(m_ok.at("id").get<std::string>(), std::string("zdr-m1"));
            const auto m_404 = ts.cli.Get("/v1/models/does-not-exist", pub_hdr);
            SEPPIA_TEST_CHECK(m_404 && m_404->status == 404);
        }

        {
            const Json comp_ok = test::post_json(
                ts.cli, "/v1/completions",
                Json{{"model", "zdr-m1"},
                     {"prompt", "Hello " + canary},
                     {"echo", true},
                     {"suffix", " END"},
                     {"max_tokens", 8}},
                200, pub_hdr);
            const std::string ctext = comp_ok.at("choices")[0].at("text").get<std::string>();
            SEPPIA_TEST_CHECK(ctext.find("Hello ") != std::string::npos);

            const auto echo_lp = ts.cli.Post(
                "/v1/completions", pub_hdr,
                Json{{"model", "zdr-m1"}, {"prompt", "hi"}, {"echo", true}, {"logprobs", 2}}.dump(),
                "application/json");
            SEPPIA_TEST_CHECK(echo_lp && echo_lp->status == 400);

            const auto best2 = ts.cli.Post(
                "/v1/completions", pub_hdr,
                Json{{"model", "zdr-m1"}, {"prompt", "hi"}, {"best_of", 2}}.dump(),
                "application/json");
            SEPPIA_TEST_CHECK(best2 && best2->status == 400);

            const auto oob_tok = ts.cli.Post(
                "/v1/completions", pub_hdr,
                Json{{"model", "zdr-m1"}, {"prompt", Json::array({-5, 9999999})}}.dump(),
                "application/json");
            SEPPIA_TEST_CHECK(oob_tok && oob_tok->status == 400);
        }

        {
            const Json ct_ok = test::post_json(
                ts.cli, "/v1/messages/count_tokens",
                Json{{"model", "zdr-m1"},
                     {"system", "Be brief " + canary},
                     {"messages", Json::array({{{"role", "user"}, {"content", "count me"}}})}},
                200, {{"x-api-key", "pub-secret-key"}, {"Expect", ""}});
            SEPPIA_TEST_CHECK(ct_ok.at("input_tokens").get<int>() > 0);

            const auto ct_bad = ts.cli.Post(
                "/v1/messages/count_tokens",
                {{"x-api-key", "pub-secret-key"}, {"Expect", ""}},
                "{bad json", "application/json");
            SEPPIA_TEST_CHECK(ct_bad && ct_bad->status == 400);
        }

        {
            (void)test::post_json(ts.cli, "/v1/chat/completions",
                                  test::chat_req("zdr-m1", "secret " + canary), 200, pub_hdr);
            (void)test::post_json(ts.cli, "/v1/responses",
                                  Json{{"model", "zdr-m1"}, {"input", "resp " + canary}}, 200,
                                  pub_hdr);
            const auto bad_json = ts.cli.Post(
                "/v1/chat/completions", pub_hdr,
                "{\"model\":\"zdr-m1\",\"bad\":" + canary, "application/json");
            SEPPIA_TEST_CHECK(bad_json && bad_json->status == 400);
            if (bad_json->body.find(canary) != std::string::npos) {
                std::fprintf(stderr, "[SERVE RED] zdr_canary_leaked_in_error_json\n");
                ++contract_failures;
            }
            const auto logs = adm_cli.Get("/v1/logs", adm_hdr);
            if (logs && logs->body.find(canary) != std::string::npos) {
                std::fprintf(stderr, "[SERVE RED] zdr_canary_leaked_in_v1_logs\n");
                ++contract_failures;
            }
            const auto hist = adm_cli.Get("/v1/stats/history", adm_hdr);
            if (hist && hist->status == 200) {
                const Json hj = Json::parse(hist->body);
                if (hj.contains("recent_requests") && !hj.at("recent_requests").empty()) {
                    std::fprintf(stderr, "[SERVE RED] zdr_recent_requests_nonempty\n");
                    ++contract_failures;
                }
            }
            const auto met = adm_cli.Get("/metrics", adm_hdr);
            SEPPIA_TEST_CHECK(met && met->body.find(canary) == std::string::npos);
        }

        {
            std::string bomb =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Authorization: Bearer pub-secret-key\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            const std::string ext(900, 'e');
            for (int i = 0; i < 60; ++i) {
                bomb += "1;" + ext + "\r\na\r\n";
            }
            bomb += "0\r\n\r\n";
            const std::string wire_resp = raw_send_and_read_all(port, bomb, 512);
            const int st = parse_http_status_code(wire_resp);
            if (st != 413 && st != 400) {
                std::fprintf(stderr,
                             "[SERVE RED] chunked_wire_ext_bomb_not_rejected: status=%d\n", st);
                ++contract_failures;
            }
        }

        {
            const auto lim_ok_res = adm_cli.Patch(
                "/admin/limits", adm_hdr,
                Json{{"max_queue", 32}, {"max_connections", 512}}.dump(), "application/json");
            SEPPIA_TEST_CHECK(lim_ok_res && lim_ok_res->status == 200);
            const Json lim_ok = Json::parse(lim_ok_res->body);
            SEPPIA_TEST_CHECK(lim_ok.contains("status") || lim_ok.contains("max_queue"));

            const auto lim_bad_res = adm_cli.Patch(
                "/admin/limits", adm_hdr, Json{{"max_batch", 9999}}.dump(), "application/json");
            SEPPIA_TEST_CHECK(lim_bad_res && lim_bad_res->status == 400);

            const auto resume_409 = adm_cli.Post("/admin/resume", adm_hdr, "{}", "application/json");
            if (!resume_409 || resume_409->status != 409) {
                std::fprintf(stderr, "[SERVE RED] admin_resume_not_draining: got=%d want=409\n",
                             resume_409 ? resume_409->status : -1);
                ++contract_failures;
            }

            const auto dr = adm_cli.Post("/admin/drain", adm_hdr, R"({"wait":false})",
                                        "application/json");
            SEPPIA_TEST_CHECK(dr && dr->status == 200);
            const auto rdy_503 = ts.cli.Get("/ready");
            SEPPIA_TEST_CHECK(rdy_503 && rdy_503->status == 503);
            const auto res_ok = adm_cli.Post("/admin/resume", adm_hdr, "{}", "application/json");
            SEPPIA_TEST_CHECK(res_ok && res_ok->status == 200);
            const auto rdy_200 = ts.cli.Get("/ready");
            SEPPIA_TEST_CHECK(rdy_200 && rdy_200->status == 200);

            const auto fl = adm_cli.Post("/admin/cache/flush", adm_hdr, "{}", "application/json");
            SEPPIA_TEST_CHECK(fl && fl->status == 200);

            const std::string adm_405_del = raw_send_and_read_all(
                admin_port, "DELETE /admin/limits HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "X-Admin-Key: adm-secret-key\r\nConnection: close\r\n\r\n",
                0);
            SEPPIA_TEST_EQ(parse_http_status_code(adm_405_del), 405);
            SEPPIA_TEST_CHECK(adm_405_del.find("Allow: GET, PATCH") != std::string::npos);

            const std::string adm_405_get = raw_send_and_read_all(
                admin_port, "GET /admin/drain HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "X-Admin-Key: adm-secret-key\r\nConnection: close\r\n\r\n",
                0);
            SEPPIA_TEST_EQ(parse_http_status_code(adm_405_get), 405);
            SEPPIA_TEST_CHECK(adm_405_get.find("Allow: POST") != std::string::npos);
        }

        for (const std::string& good_host :
             {std::string("127.0.0.1:") + std::to_string(admin_port),
              std::string("localhost:") + std::to_string(admin_port),
              std::string("[::1]:") + std::to_string(admin_port)}) {
            const std::string req = "GET /admin/requests HTTP/1.1\r\nHost: " + good_host +
                                    "\r\nX-Admin-Key: adm-secret-key\r\nConnection: close\r\n\r\n";
            SEPPIA_TEST_EQ(parse_http_status_code(raw_send_and_read_all(admin_port, req, 0)), 200);
        }

        for (const char* bad_host :
             {"localhost.evil.com", "127.0.0.1.nip.io", "evil.com/x", "[::1]:",
              "localhost:999999"}) {
            const std::string req = std::string("GET /admin/requests HTTP/1.1\r\nHost: ") +
                                    bad_host +
                                    "\r\nX-Admin-Key: adm-secret-key\r\nConnection: close\r\n\r\n";
            const std::string resp = raw_send_and_read_all(admin_port, req, 0);
            const int st = parse_http_status_code(resp);
            if (st != 400 && st != 403) {
                std::fprintf(stderr, "[SERVE RED] dns_rebinding_host_accepted: host=%s status=%d\n",
                             bad_host, st);
                ++contract_failures;
            }
        }
        {
            const std::string req =
                "POST /admin/cache/flush HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Origin: null\r\nX-Admin-Key: adm-secret-key\r\n"
                "Content-Length: 2\r\nConnection: close\r\n\r\n{}";
            const std::string resp = raw_send_and_read_all(admin_port, req, 0);
            const int st = parse_http_status_code(resp);
            if (st != 403) {
                std::fprintf(stderr, "[SERVE RED] csrf_origin_null_accepted: status=%d want=403\n",
                             st);
                ++contract_failures;
            }
        }
    }

    {
        serve::RouterOptions ropts;
        ropts.max_loaded_models = 2;
        serve::ModelSpec s0;
        s0.id = "text-only-0";
        s0.device_indices = {0};
        s0.max_model_len = 4096;
        serve::ModelSpec s1;
        s1.id = "vision-1";
        s1.device_indices = {1};
        s1.max_model_len = 4096;

        serve::ModelRouter router(
            {s0, s1}, ropts, [&](const serve::ModelSpec& spec) -> serve::LoadedModel {
                test::ContractConfig fc = test::make_reply_cfg(spec.id, fmt, "</think>\n\nvis_ok<|im_end|>");
                if (spec.id == "vision-1") {
                    fc.has_vision = true;
                    fc.vision_grid.tile_px = 28;
                    fc.vision_grid.max_tokens = 256;
                }
                return serve::LoadedModel{std::make_unique<test::ContractEngine>(std::move(fc)), fmt};
            });
        SEPPIA_TEST_CHECK(router.load("text-only-0").ok());
        SEPPIA_TEST_CHECK(router.load("vision-1").ok());

        serve::ServerOptions sopts;
        sopts.model_id = "text-only-0";
        sopts.max_queue = 8;
        const std::array<serve::ModelSpec, 2> specs_arr = {s0, s1};
        sopts.images.enabled =
            serve::resolve_multi_model_images_enabled(specs_arr, false, false, false);
        SEPPIA_TEST_CHECK(sopts.images.enabled);
        serve::Server srv(router, sopts);
        SEPPIA_TEST_CHECK(srv.bind("127.0.0.1", 0));
        srv.start();
        httplib::Client cli("127.0.0.1", srv.port());
        cli.set_read_timeout(5, 0);
        static constexpr const char* k_png_1x1 =
            "data:image/png;base64,"
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        const Json img_req = {
            {"model", "vision-1"},
            {"messages",
             Json::array({{{"role", "user"},
                           {"content",
                            Json::array({{{"type", "text"}, {"text", "see"}},
                                         {{"type", "image_url"},
                                          {"image_url", {{"url", k_png_1x1}}}}})}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", {{"Expect", ""}}, img_req.dump(),
                                  "application/json");
        if (!res || res->status != 200) {
            std::fprintf(stderr,
                         "[SERVE RED] butcher9_multimodel_vision_model1_rejected: status=%d\n",
                         res ? res->status : -1);
            ++contract_failures;
        }
        srv.stop();
    }

    {
        test::ContractConfig cfg = test::make_reply_cfg("rl-m1", fmt, "</think>\n\nok<|im_end|>");
        serve::ServerOptions opts;
        opts.model_id = "rl-m1";
        opts.rpm_limit = 1;
        test::TestServer ts(std::move(cfg), fmt, opts);
        const Json body = {
            {"model", "rl-m1"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto r1 = ts.cli.Post("/v1/messages/count_tokens", {{"Expect", ""}}, body.dump(),
                                    "application/json");
        const auto r2 = ts.cli.Post("/v1/messages/count_tokens", {{"Expect", ""}}, body.dump(),
                                    "application/json");
        const auto r3 = ts.cli.Post("/v1/messages/count_tokens", {{"Expect", ""}}, body.dump(),
                                    "application/json");
        const bool got_429 = (r2 && r2->status == 429) || (r3 && r3->status == 429);
        if (!r1 || r1->status != 200 || !got_429) {
            std::fprintf(stderr,
                         "[SERVE RED] count_tokens_rate_limit_429: r1=%d r2=%d r3=%d\n",
                         r1 ? r1->status : -1, r2 ? r2->status : -1, r3 ? r3->status : -1);
            ++contract_failures;
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("serve_opencode_and_admin_torture", [] {
        test_opencode_30_turn_tool_session();
        test_admin_sleep_wake_under_traffic();
        test_http11_chunked_smuggling_pipelining_and_disconnects();
        test_graceful_drain_under_active_sse();
        int contract_failures = 0;
        test_protocols_metrics_zdr_and_slow_sse_backpressure(contract_failures);
        test_http11_sse_keepalive_and_expect_100_contract(contract_failures);
        test_v26_openai_anthropic_zdr_admin_fsm_and_wire_bomb(contract_failures);
        std::fprintf(stderr, "[SERVE SUMMARY] contract_failures=%d\n", contract_failures);
        SEPPIA_TEST_EQ(contract_failures, 0);
    });
}
