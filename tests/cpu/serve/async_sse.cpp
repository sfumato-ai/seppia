#include "core/os.h"
#include "engine/fake.h"
#include "qwen4_chat_fixture.h"
#include "serve/reactor.h"
#include "serve/http.h"
#include "serve/router.h"
#include "serve_fixture.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

std::string recv_response_head(socket_t fd, int timeout_ms = 5000) {
    std::string out;
    char buf[4096];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        const auto n = ::recv(fd, buf, static_cast<int>(sizeof(buf)), 0);
        if (n > 0) {
            out.append(buf, static_cast<std::size_t>(n));
            if (out.find("\r\n\r\n") != std::string::npos) break;
        } else if (n == 0) {
            break;
        } else {
            break;
        }
    }
    return out;
}

std::string send_raw_and_read_all(int port, std::string_view req) {
    test::SocketGuard sock(test::connect_raw(port));
    test::send_all(sock.fd, req);
    std::string out;
    char buf[4096];
    for (;;) {
        const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    return out;
}

class ControlledEngine final : public Engine {
  public:
    ControlledEngine(std::string model_id, std::vector<int32_t> reply_ids)
        : model_id_(std::move(model_id)), reply_ids_(std::move(reply_ids)) {}

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return 4096; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override { return LiveStats{}; }

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel = {},
        const std::function<void(int, int)>& on_prefill = {},
        const std::function<void(std::span<const TokenLogprob>)>& = {},
        const std::function<void(int, int)>& = {}) override {
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        if (on_prefill) on_prefill(0, st.prompt_tokens);

        {
            std::lock_guard lk(mu_);
            ++active_started_;
        }
        cv_.notify_all();

        const int emit_limit =
            std::min(max_new_tokens, static_cast<int>(reply_ids_.size()));
        int emitted = 0;
        if (emit_limit > 0 && !cancel.is_requested()) {
            const int32_t tok = reply_ids_[0];
            if (!on_tokens(std::span<const int32_t>(&tok, 1))) {
                st.generated_tokens = 1;
                st.finish = FinishReason::cancelled;
                record_outcome(true);
                return st;
            }
            emitted = 1;
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!cancel.is_requested() && std::chrono::steady_clock::now() < deadline) {
            std::unique_lock lk(mu_);
            if (release_all_) break;
            cv_.wait_for(lk, std::chrono::milliseconds(2), [&] { return release_all_; });
        }

        if (cancel.is_requested()) {
            st.generated_tokens = emitted;
            st.finish = FinishReason::cancelled;
            record_outcome(true);
            return st;
        }

        for (int i = emitted; i < emit_limit; ++i) {
            if (cancel.is_requested()) {
                st.generated_tokens = i;
                st.finish = FinishReason::cancelled;
                record_outcome(true);
                return st;
            }
            const int32_t tok = reply_ids_[static_cast<std::size_t>(i)];
            if (!on_tokens(std::span<const int32_t>(&tok, 1))) {
                st.generated_tokens = i + 1;
                st.finish = FinishReason::cancelled;
                record_outcome(true);
                return st;
            }
            emitted = i + 1;
        }
        st.generated_tokens = emitted;
        st.finish = FinishReason::stop;
        record_outcome(false);
        return st;
    }

    bool wait_started(int min_started, std::chrono::milliseconds timeout) {
        std::unique_lock lk(mu_);
        return cv_.wait_for(lk, timeout, [&] { return active_started_ >= min_started; });
    }

    bool wait_all_done(std::chrono::milliseconds timeout) {
        std::unique_lock lk(mu_);
        return cv_.wait_for(lk, timeout, [&] {
            return (cancelled_count_ + finished_count_) == active_started_;
        });
    }

    void release_all() {
        {
            std::lock_guard lk(mu_);
            release_all_ = true;
        }
        cv_.notify_all();
    }

    int active_started() const {
        std::lock_guard lk(mu_);
        return active_started_;
    }
    int cancelled_count() const {
        std::lock_guard lk(mu_);
        return cancelled_count_;
    }
    int finished_count() const {
        std::lock_guard lk(mu_);
        return finished_count_;
    }

  private:
    void record_outcome(bool cancelled) {
        {
            std::lock_guard lk(mu_);
            if (cancelled) ++cancelled_count_;
            else ++finished_count_;
        }
        cv_.notify_all();
    }

    std::string model_id_;
    std::vector<int32_t> reply_ids_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool release_all_ = false;
    int active_started_ = 0;
    int cancelled_count_ = 0;
    int finished_count_ = 0;
};

void test_128_concurrent_sse_streams_and_fast_cancel() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    std::string txt = "</think>\n\n";
    for (int i = 0; i < 40; ++i) txt += "tok ";
    txt += "<|im_end|>";
    ControlledEngine eng("async-sse", fmt.tokenizer().encode(txt, true));

    serve::ServerOptions opts;
    opts.max_queue = 256;
    opts.model_id = "async-sse";
    opts.http.max_connections = 512;
    opts.http.reactor_shards = 2;
    opts.http.parse_threads = 2;
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    const std::string body = Json{
        {"model", "async-sse"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        {"max_tokens", 32},
        {"stream", true},
    }.dump();
    const std::string http_req =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: keep-alive\r\n\r\n" + body;

    constexpr int k_streams = 128;
    std::vector<test::SocketGuard> socks;
    socks.reserve(k_streams);
    for (int i = 0; i < k_streams; ++i) {
        test::SocketGuard s(test::connect_raw(port));
        test::send_all(s.fd, http_req);
        socks.push_back(std::move(s));
    }

    SEPPIA_TEST_CHECK(eng.wait_started(1, std::chrono::seconds(5)));
    const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    serve::ServerStats st{};
    while (std::chrono::steady_clock::now() < wait_deadline) {
        st = server.stats();
        if (st.active_connections >= k_streams) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    SEPPIA_TEST_CHECK(st.active_connections >= k_streams);
    SEPPIA_TEST_CHECK(st.worker_thread_count <= 12);
    SEPPIA_TEST_CHECK(st.conn_bytes_allocated <= static_cast<std::size_t>(k_streams) * 32768u);

    httplib::Client probe("127.0.0.1", port);
    probe.set_read_timeout(2, 0);
    const auto health = probe.Get("/livez");
    SEPPIA_TEST_CHECK(health != nullptr && health->status == 200);

    for (auto& s : socks) s.close();
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < drain_deadline) {
        if (server.stats().active_connections == 0 && router->in_flight_requests().empty()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    SEPPIA_TEST_CHECK(eng.wait_all_done(std::chrono::seconds(5)));
    SEPPIA_TEST_EQ(server.stats().active_connections, 0);
    SEPPIA_TEST_CHECK(router->in_flight_requests().empty());
    {
        const auto acq = router->acquire("async-sse");
        SEPPIA_TEST_CHECK(acq.status.ok() && acq.lease && acq.lease->scheduler != nullptr);
        SEPPIA_TEST_CHECK(acq.lease->scheduler->in_flight().empty());
    }

    const int started = eng.active_started();
    const int cancelled = eng.cancelled_count();
    const int finished = eng.finished_count();
    SEPPIA_TEST_CHECK(started >= 1 && cancelled >= 1);
    SEPPIA_TEST_EQ(cancelled + finished, started);
    eng.release_all();
    server.stop();
}

void test_rfc9112_smuggling_pipelining_and_limits() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ServerOptions opts;
    opts.model_id = "smuggle-test";
    opts.http.max_body_bytes = 256;
    opts.http.max_header_bytes = 512;
    opts.http.max_connections = 4;
    test::TestServer ts(test::make_reply_cfg("smuggle-test", fmt, "</think>ok<|im_end|>"), fmt, opts);
    const int port = ts.server.port();

    {
        const std::string resp = send_raw_and_read_all(
            port,
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 2\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n{}");
        SEPPIA_TEST_CHECK(resp.find("HTTP/1.1 400") == 0);
    }
    {
        const std::string resp = send_raw_and_read_all(
            port,
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 2\r\n"
            "Content-Length: 2\r\n"
            "Connection: close\r\n\r\n{}");
        SEPPIA_TEST_CHECK(resp.find("HTTP/1.1 400") == 0);
    }
    {
        const std::string resp = send_raw_and_read_all(
            port,
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Connection: close\r\n\r\n");
        SEPPIA_TEST_CHECK(resp.find("HTTP/1.1 411") == 0);
    }
    {
        const std::string big(400, 'x');
        const std::string resp = send_raw_and_read_all(
            port,
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: " + std::to_string(big.size()) + "\r\n"
            "Connection: close\r\n\r\n" + big);
        SEPPIA_TEST_CHECK(resp.find("HTTP/1.1 413") == 0);
    }
    {
        const std::string big_hdr(600, 'a');
        const std::string resp = send_raw_and_read_all(
            port,
            "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + big_hdr + "\r\n\r\n");
        SEPPIA_TEST_CHECK(resp.find("HTTP/1.1 431") == 0);
    }
    {
        test::SocketGuard sock(test::connect_raw(port));
        const std::string p1 = "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n";
        const std::string p2 = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        test::send_all(sock.fd, p1.substr(0, 12));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        test::send_all(sock.fd, p1.substr(12) + p2);
        std::string all;
        char buf[4096];
        for (;;) {
            const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
            if (n <= 0) break;
            all.append(buf, static_cast<std::size_t>(n));
        }
        const std::size_t first = all.find("HTTP/1.1 200");
        SEPPIA_TEST_CHECK(first != std::string::npos);
        const std::size_t second = all.find("HTTP/1.1 200", first + 12);
        SEPPIA_TEST_CHECK(second != std::string::npos);
    }

    {
        const auto res = serve::parse_http_request_head(
            "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Request-Id: ok-123\r\n\r\n", 8192, 8192);
        SEPPIA_TEST_EQ(res.status, serve::HttpHeadParseResult::Status::ok);
        SEPPIA_TEST_EQ(res.request.header("x-request-id"), std::string_view("ok-123"));
    }
    {
        const auto res = serve::parse_http_request_head(
            "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a\rb\r\n\r\n", 8192, 8192);
        SEPPIA_TEST_EQ(res.status, serve::HttpHeadParseResult::Status::error);
    }
}

void test_read_timeout_and_non_starving_parse_pool() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    {
        serve::ServerOptions opts;
        opts.model_id = "timeout-test";
        opts.http.read_timeout_ms = 60;
        test::TestServer ts(test::make_reply_cfg("timeout-test", fmt, "</think>ok<|im_end|>"), fmt, opts);
        test::SocketGuard sock(test::connect_raw(ts.server.port()));
        test::send_all(sock.fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100\r\n\r\n{");
        const std::string head = recv_response_head(sock.fd, 3000);
        SEPPIA_TEST_CHECK(head.find("HTTP/1.1 408") == 0);
    }

    {
        std::mutex swap_mu;
        std::condition_variable swap_cv;
        bool swap_entered = false;
        bool release_swap = false;

        serve::ModelSpec spec_a;
        spec_a.id = "fast-a";
        spec_a.device_indices = {0};
        spec_a.max_model_len = 4096;
        serve::ModelSpec spec_b;
        spec_b.id = "slow-b";
        spec_b.device_indices = {0};
        spec_b.max_model_len = 4096;

        serve::RouterOptions ropts;
        ropts.max_loaded_models = 1;
        ropts.queue_timeout_s = 5.0;

        serve::ModelRouter router({spec_a, spec_b}, ropts, [&](const serve::ModelSpec& spec) {
            if (spec.id == "slow-b") {
                std::unique_lock lk(swap_mu);
                swap_entered = true;
                swap_cv.notify_all();
                swap_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_swap; });
            }
            return serve::LoadedModel{
                std::make_unique<FakeEngine>(test::make_reply_cfg(spec.id, fmt, "</think>ok<|im_end|>")),
                fmt};
        });
        SEPPIA_TEST_CHECK(router.load("fast-a").ok());

        serve::ServerOptions opts;
        opts.http.parse_threads = 2;
        serve::Server server(router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        const int port = server.port();

        std::thread slow_client([&] {
            httplib::Client cli("127.0.0.1", port);
            cli.set_read_timeout(5, 0);
            const auto r = cli.Post("/v1/chat/completions",
                                    test::chat_req("slow-b", "hi").dump(), "application/json");
            SEPPIA_TEST_CHECK(r != nullptr && r->status == 200);
        });

        {
            std::unique_lock lk(swap_mu);
            SEPPIA_TEST_CHECK(
                swap_cv.wait_for(lk, std::chrono::seconds(5), [&] { return swap_entered; }));
        }

        httplib::Client fast_cli("127.0.0.1", port);
        fast_cli.set_read_timeout(2, 0);
        const auto r_live = fast_cli.Get("/livez");
        const auto r_health = fast_cli.Get("/health");
        const auto r_metrics = fast_cli.Get("/metrics");
        SEPPIA_TEST_CHECK(r_live != nullptr && r_live->status == 200);
        SEPPIA_TEST_CHECK(r_health != nullptr && r_health->status == 200);
        SEPPIA_TEST_CHECK(r_metrics != nullptr && r_metrics->status == 200);

        {
            std::lock_guard lk(swap_mu);
            release_swap = true;
        }
        swap_cv.notify_all();
        slow_client.join();

        std::thread drainer([&] { server.begin_drain(2.0); });
        std::thread stopper([&] { server.stop(); });
        drainer.join();
        stopper.join();
    }
}

int run_bench_server(int port, double token_delay_ms, int max_queue, int max_conns) {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "seppia-bench";
    cfg.max_ctx_tokens = 8192;
    cfg.token_delay_s = token_delay_ms / 1000.0;
    cfg.chunk_tokens = 1;
    cfg.responder = [&](const Prompt& p) {
        std::string txt = "</think>\n\n";
        const int n = p.ids.size() > 32 ? 24 : 16;
        for (int i = 0; i < n; ++i) txt += "token ";
        txt += "<|im_end|>";
        return fmt.tokenizer().encode(txt, true);
    };

    serve::ServerOptions opts;
    opts.model_id = "seppia-bench";
    opts.max_queue = max_queue;
    opts.http.max_connections = max_conns;
    opts.http.reactor_shards = 2;
    opts.http.parse_threads = 4;

    FakeEngine eng(std::move(cfg));
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    if (!server.bind("127.0.0.1", port)) {
        std::fprintf(stderr, "bind failed\n");
        return 1;
    }
    server.start();
    std::printf("READY port=%d pid=%llu\n", server.port(),
                static_cast<unsigned long long>(os::process_id()));
    std::fflush(stdout);

    os::SignalWaiter signals;
    while (!signals.is_signaled()) {
        (void)signals.wait(500);
    }
    server.begin_drain(5.0);
    server.stop();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string_view(argv[1]) == "--bench-serve") {
        int port = 0;
        double token_delay_ms = 2.0;
        int max_queue = 1024;
        int max_conns = 2048;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
            else if (arg == "--token-delay-ms" && i + 1 < argc) token_delay_ms = std::atof(argv[++i]);
            else if (arg == "--max-queue" && i + 1 < argc) max_queue = std::atoi(argv[++i]);
            else if (arg == "--max-connections" && i + 1 < argc) max_conns = std::atoi(argv[++i]);
        }
        return run_bench_server(port, token_delay_ms, max_queue, max_conns);
    }
    return seppia::test::run("serve_async_sse", [] {
        test_128_concurrent_sse_streams_and_fast_cancel();
        test_rfc9112_smuggling_pipelining_and_limits();
        test_read_timeout_and_non_starving_parse_pool();
    });
}
