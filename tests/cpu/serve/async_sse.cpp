#include "core/log.h"
#include "core/os.h"
#include "core/url.h"
#include "contract_runtime.h"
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
#include <deque>
#include <filesystem>
#include <future>
#include <mutex>
#include <set>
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
    test::OwnedSocket sock(test::connect_raw(port));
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

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling&,
                           std::span<const int32_t>, TokenStream& stream,
                           CancelToken cancel = {}) override {
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        stream.on_prefill(0, st.prompt_tokens);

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
            if (!stream.on_tokens(std::span<const int32_t>(&tok, 1))) {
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
            if (!stream.on_tokens(std::span<const int32_t>(&tok, 1))) {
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
    std::vector<test::OwnedSocket> socks;
    socks.reserve(k_streams);
    for (int i = 0; i < k_streams; ++i) {
        test::OwnedSocket s(test::connect_raw(port));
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
        SEPPIA_TEST_CHECK(acq.status.ok() && acq.pin && acq.pin->scheduler != nullptr);
        SEPPIA_TEST_CHECK(acq.pin->scheduler->in_flight().empty());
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
        test::OwnedSocket sock(test::connect_raw(port));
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
        SEPPIA_TEST_EQ(res.status, serve::HttpHeadParse::Status::ok);
        SEPPIA_TEST_EQ(res.request.header("x-request-id"), std::string_view("ok-123"));
    }
    {
        const auto res = serve::parse_http_request_head(
            "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a\rb\r\n\r\n", 8192, 8192);
        SEPPIA_TEST_EQ(res.status, serve::HttpHeadParse::Status::error);
    }
}

void test_read_timeout_and_non_starving_parse_pool() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    {
        serve::ServerOptions opts;
        opts.model_id = "timeout-test";
        opts.http.read_timeout_ms = 60;
        test::TestServer ts(test::make_reply_cfg("timeout-test", fmt, "</think>ok<|im_end|>"), fmt, opts);
        test::OwnedSocket sock(test::connect_raw(ts.server.port()));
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
                std::make_unique<test::ContractEngine>(test::make_reply_cfg(spec.id, fmt, "</think>ok<|im_end|>")),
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

        std::thread drainer([&] { server.start_drain(2.0); });
        std::thread stopper([&] { server.stop(); });
        drainer.join();
        stopper.join();
    }
}

class LatchEngine final : public Engine {
  public:
    using GenerateFn = std::function<GenerateStats(
        const Prompt&, int, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>&, CancelToken)>;

    LatchEngine(std::string id, int slots, GenerateFn fn, bool vision = false)
        : id_(std::move(id)), max_slots_(slots), fn_(std::move(fn)), has_vision_(vision) {}

    std::string_view model_id() const noexcept override { return id_; }
    int max_ctx_tokens() const noexcept override { return 4096; }
    int max_batch() const noexcept override { return max_slots_; }
    int max_batch_slots() const noexcept override { return max_slots_; }
    bool has_vision() const noexcept override { return has_vision_; }
    LiveStats live_stats() const override {
        LiveStats st{};
        st.model_id = id_;
        st.max_ctx_tokens = 4096;
        return st;
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids, TokenStream& stream,
                           CancelToken cancel) override {
        stream.on_prefill(0, 0);
        return fn_(prompt, max_new_tokens, sampling, stop_ids,
                   [&](std::span<const int32_t> t) { return stream.on_tokens(t); }, cancel);
    }

  private:
    std::string id_;
    int max_slots_ = 1;
    GenerateFn fn_;
    bool has_vision_ = false;
};

void test_single_shard_stop_sequence_teardown_latch() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> toks =
        fmt.tokenizer().encode("</think>hello STOP_NOW trailing<|im_end|>", true);

    std::promise<void> in_teardown_p;
    auto in_teardown_f = in_teardown_p.get_future();
    std::promise<void> release_teardown_p;
    auto release_teardown_f = release_teardown_p.get_future().share();
    std::atomic<bool> promised{false};

    LatchEngine eng(
        "stop-latch", 1,
        [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
            const std::function<bool(std::span<const int32_t>)>& on_tokens,
            CancelToken) -> GenerateStats {
            (void)on_tokens(toks);
            if (!promised.exchange(true, std::memory_order_acq_rel)) {
                in_teardown_p.set_value();
            }
            (void)release_teardown_f.wait_for(std::chrono::seconds(5));
            GenerateStats st{};
            st.prompt_tokens = static_cast<int>(prompt.ids.size());
            st.generated_tokens = static_cast<int>(toks.size());
            st.finish = FinishReason::stop;
            return st;
        });

    serve::ServerOptions opts;
    opts.model_id = "stop-latch";
    opts.http.reactor_shards = 1;
    opts.http.parse_threads = 2;
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    std::atomic<int> sse_status{0};
    std::thread sse_client([&] {
        httplib::Client cli("127.0.0.1", port);
        cli.set_read_timeout(5, 0);
        const Json req = test::chat_req("stop-latch", "hi",
                                        {{"stream", true}, {"stop", Json::array({"STOP_NOW"})}});
        const auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        if (r) sse_status.store(r->status, std::memory_order_release);
    });

    SEPPIA_TEST_CHECK(in_teardown_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready);

    httplib::Client probe("127.0.0.1", port);
    probe.set_read_timeout(2, 0);
    const auto livez = probe.Get("/livez");
    SEPPIA_TEST_CHECK(livez != nullptr && livez->status == 200);

    release_teardown_p.set_value();
    sse_client.join();
    SEPPIA_TEST_EQ(sse_status.load(std::memory_order_acquire), 200);
    server.stop();
}

void test_job_session_parse_pool_saturation_and_thread_affinity() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> ok_toks = fmt.tokenizer().encode("</think>done<|im_end|>", true);

    std::mutex mu;
    std::condition_variable cv;
    int held_sync_in_engine = 0;
    bool release_sync = false;
    std::set<std::thread::id> worker_tids;

    LatchEngine eng(
        "sat-model", 6,
        [&](const Prompt& prompt, int max_new_tokens, const Sampling&, std::span<const int32_t>,
            const std::function<bool(std::span<const int32_t>)>& on_tokens,
            CancelToken) -> GenerateStats {
            {
                std::lock_guard lk(mu);
                worker_tids.insert(std::this_thread::get_id());
            }
            if (max_new_tokens == 77) {
                std::unique_lock lk(mu);
                ++held_sync_in_engine;
                cv.notify_all();
                cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_sync; });
            }
            (void)on_tokens(ok_toks);
            GenerateStats st{};
            st.prompt_tokens = static_cast<int>(prompt.ids.size());
            st.generated_tokens = static_cast<int>(ok_toks.size());
            st.finish = FinishReason::stop;
            return st;
        });

    std::mutex log_mu;
    std::vector<std::thread::id> chat_finish_tids;
    log::set_sink([&](std::string_view word, std::string_view) {
        if (word == "chat") {
            std::lock_guard lk(log_mu);
            chat_finish_tids.push_back(std::this_thread::get_id());
        }
    });

    serve::ServerOptions opts;
    opts.model_id = "sat-model";
    opts.max_queue = 16;
    opts.http.reactor_shards = 1;
    opts.http.parse_threads = 2;
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    constexpr int k_sync_latched = 4;
    std::vector<std::thread> sync_clients;
    std::atomic<int> sync_ok{0};
    sync_clients.reserve(k_sync_latched);
    for (int i = 0; i < k_sync_latched; ++i) {
        sync_clients.emplace_back([&] {
            httplib::Client cli("127.0.0.1", port);
            cli.set_read_timeout(5, 0);
            const auto r = cli.Post(
                "/v1/chat/completions",
                test::chat_req("sat-model", "hold", {{"max_tokens", 77}, {"stream", false}}).dump(),
                "application/json");
            if (r && r->status == 200) sync_ok.fetch_add(1, std::memory_order_acq_rel);
        });
    }

    {
        std::unique_lock lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5),
                                      [&] { return held_sync_in_engine == k_sync_latched; }));
    }

    httplib::Client probe("127.0.0.1", port);
    probe.set_read_timeout(5, 0);
    const auto sse_res = probe.Post(
        "/v1/chat/completions",
        test::chat_req("sat-model", "fast", {{"max_tokens", 16}, {"stream", true}}).dump(),
        "application/json");
    SEPPIA_TEST_CHECK(sse_res != nullptr && sse_res->status == 200);

    const auto ct_res = probe.Post(
        "/v1/messages/count_tokens",
        Json{{"model", "sat-model"},
             {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})}}
            .dump(),
        "application/json");
    SEPPIA_TEST_CHECK(ct_res != nullptr && ct_res->status == 200);

    {
        std::lock_guard lk(mu);
        release_sync = true;
    }
    cv.notify_all();
    for (auto& th : sync_clients) th.join();
    server.stop();
    log::set_sink({});

    SEPPIA_TEST_EQ(sync_ok.load(std::memory_order_acquire), k_sync_latched);
    SEPPIA_TEST_CHECK(!chat_finish_tids.empty());
    for (const auto& tid : chat_finish_tids) {
        SEPPIA_TEST_CHECK(worker_tids.find(tid) == worker_tids.end());
    }
}

void test_multi_shard_accept_flood_shutdown_zero_fd_leak() {
#ifdef __linux__
    auto count_open_fds = []() -> int {
        int n = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd", ec)) {
            (void)entry;
            ++n;
        }
        return n;
    };
    const int baseline_fds = count_open_fds();
#endif

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    serve::ServerOptions opts;
    opts.model_id = "shard-leak";
    opts.http.reactor_shards = 2;
    opts.http.parse_threads = 2;
    opts.http.max_connections = 256;
    test::ContractEngine eng(test::make_reply_cfg("shard-leak", fmt, "</think>ok<|im_end|>"));
    auto router = test::make_single_model_router(eng, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    std::vector<test::OwnedSocket> conns;
    conns.reserve(64);
    for (int i = 0; i < 64; ++i) {
        const socket_t fd = test::connect_raw(port);
        if (fd != INVALID_SOCKET) conns.emplace_back(fd);
    }
    server.stop();
    conns.clear();
    router->close();

#ifdef __linux__
    const int after_fds = count_open_fds();
    SEPPIA_TEST_CHECK(after_fds <= baseline_fds + 2);
#endif
}

void test_sse_rst_holds_lease_until_worker_exits_and_swap_pool_drain() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> first_toks = fmt.tokenizer().encode("</think>hi ", true);

    {
        std::promise<void> worker_started_p;
        auto worker_started_f = worker_started_p.get_future();
        std::promise<void> saw_cancel_p;
        auto saw_cancel_f = saw_cancel_p.get_future();
        std::promise<void> release_worker_p;
        auto release_worker_f = release_worker_p.get_future().share();
        std::atomic<bool> worker_exited{false};
        std::atomic<bool> started_promised{false};
        std::atomic<bool> promised{false};

        LatchEngine eng(
            "rst-lease", 1,
            [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken cancel) -> GenerateStats {
                if (!started_promised.exchange(true, std::memory_order_acq_rel)) {
                    worker_started_p.set_value();
                }
                (void)on_tokens(first_toks);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!cancel.is_requested() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
                if (!promised.exchange(true, std::memory_order_acq_rel)) {
                    saw_cancel_p.set_value();
                }
                (void)release_worker_f.wait_for(std::chrono::seconds(5));
                worker_exited.store(true, std::memory_order_release);
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                st.finish = FinishReason::cancelled;
                return st;
            });

        serve::ServerOptions opts;
        opts.model_id = "rst-lease";
        opts.http.reactor_shards = 1;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        const int port = server.port();

        const std::string body =
            test::chat_req("rst-lease", "hi", {{"stream", true}, {"max_tokens", 128}}).dump();
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        {
            test::OwnedSocket sock(test::connect_raw(port));
            test::send_all(sock.fd, req);
            std::string buf;
            char tmp[512];
            while (buf.find("data: ") == std::string::npos) {
                const auto n = ::recv(sock.fd, tmp, static_cast<int>(sizeof(tmp)), 0);
                if (n <= 0) break;
                buf.append(tmp, static_cast<std::size_t>(n));
            }
            SEPPIA_TEST_CHECK(worker_started_f.wait_for(std::chrono::seconds(5)) ==
                              std::future_status::ready);
        }

        SEPPIA_TEST_CHECK(saw_cancel_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        std::atomic<bool> drain_done{false};
        std::atomic<bool> drained_before_exit{false};
        std::thread drainer([&] {
            (void)server.start_drain(5.0);
            if (!worker_exited.load(std::memory_order_acquire)) {
                drained_before_exit.store(true, std::memory_order_release);
            }
            drain_done.store(true, std::memory_order_release);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        SEPPIA_TEST_CHECK(!drain_done.load(std::memory_order_acquire));

        release_worker_p.set_value();
        drainer.join();
        SEPPIA_TEST_CHECK(drain_done.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(!drained_before_exit.load(std::memory_order_acquire));
        server.stop();
    }

    {
        std::promise<void> in_factory_p;
        auto in_factory_f = in_factory_p.get_future();
        std::promise<void> release_factory_p;
        auto release_factory_f = release_factory_p.get_future().share();
        std::atomic<bool> promised{false};

        serve::ModelSpec spec;
        spec.id = "lazy-drain";
        spec.device_indices = {0};
        spec.max_model_len = 4096;
        serve::RouterOptions ropts;
        ropts.max_loaded_models = 1;
        ropts.queue_timeout_s = 5.0;

        serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) {
            if (!promised.exchange(true, std::memory_order_acq_rel)) {
                in_factory_p.set_value();
            }
            (void)release_factory_f.wait_for(std::chrono::seconds(5));
            return serve::LoadedModel{
                std::make_unique<test::ContractEngine>(
                    test::make_reply_cfg(s.id, fmt, "</think>ok<|im_end|>")),
                fmt};
        });

        serve::ServerOptions opts;
        opts.http.parse_threads = 2;
        serve::Server server(router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        const int port = server.port();

        std::thread lazy_client([&] {
            httplib::Client cli("127.0.0.1", port);
            cli.set_read_timeout(5, 0);
            (void)cli.Post("/v1/chat/completions", test::chat_req("lazy-drain", "hi").dump(),
                           "application/json");
        });

        SEPPIA_TEST_CHECK(in_factory_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        std::thread drainer([&] { (void)server.start_drain(5.0); });
        release_factory_p.set_value();
        drainer.join();
        lazy_client.join();
        server.stop();
    }
}

void rst_close_socket(test::OwnedSocket& sock) noexcept {
    if (sock.fd == INVALID_SOCKET) return;
    struct linger lg{};
    lg.l_onoff = 1;
    lg.l_linger = 0;
    (void)::setsockopt(sock.fd, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg),
                       static_cast<int>(sizeof(lg)));
    sock.close();
}

void test_f4d_reactor_half_close_compaction_exceptions_and_stop_order() {
    // C02-10: Half-closed TCP (shutdown(SHUT_WR) == 1) works for fast, async sync, and SSE routes.
    {
        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        serve::ServerOptions opts;
        opts.model_id = "half-close";
        opts.http.reactor_shards = 1;
        test::TestServer ts(test::make_reply_cfg("half-close", fmt, "</think>hello world<|im_end|>"),
                            fmt, opts);
        const int port = ts.server.port();

        auto run_half_closed = [&](const std::string& raw_req) {
            test::OwnedSocket sock(test::connect_raw(port));
            test::send_all(sock.fd, raw_req);
            (void)::shutdown(sock.fd, 1);
            std::string resp;
            char buf[4096];
            for (;;) {
                const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<std::size_t>(n));
            }
            return resp;
        };

        const std::string fast_r = run_half_closed(
            "GET /livez HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        SEPPIA_TEST_CHECK(fast_r.find("HTTP/1.1 200 OK") == 0);
        SEPPIA_TEST_CHECK(fast_r.find("\"alive\":true") != std::string::npos);

        const std::string sync_body =
            test::chat_req("half-close", "hi", {{"stream", false}, {"max_tokens", 16}}).dump();
        const std::string sync_r = run_half_closed(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(sync_body.size()) + "\r\nConnection: close\r\n\r\n" + sync_body);
        SEPPIA_TEST_CHECK(sync_r.find("HTTP/1.1 200 OK") == 0);
        SEPPIA_TEST_CHECK(sync_r.find("hello world") != std::string::npos);

        const std::string sse_body =
            test::chat_req("half-close", "hi", {{"stream", true}, {"max_tokens", 16}}).dump();
        const std::string sse_r = run_half_closed(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(sse_body.size()) + "\r\nConnection: close\r\n\r\n" + sse_body);
        SEPPIA_TEST_CHECK(sse_r.find("HTTP/1.1 200 OK") == 0);
        SEPPIA_TEST_CHECK(sse_r.find("[DONE]") != std::string::npos);
    }

    {
        std::atomic<int> pump_disconnects{0};
        std::atomic<int> chunk_counter{0};
        serve::AsyncServerOptions aopts;
        aopts.reactor_shards = 1;
        aopts.parse_threads = 2;
        aopts.write_ring_bytes = 4096;
        struct TestRoutes final : serve::HttpRoutes {
            std::atomic<int>& pump_disconnects;
            std::atomic<int>& chunk_counter;
            TestRoutes(std::atomic<int>& disconnects_in, std::atomic<int>& counter_in)
                : pump_disconnects(disconnects_in), chunk_counter(counter_in) {}
            bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
            serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
            void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
                if (req.path == "/throw_async") {
                    throw std::runtime_error("async boom");
                }
                if (req.path == "/throw_pump") {
                    struct ThrowingStream final : serve::SseStream {
                        std::atomic<int>& disconnects;
                        explicit ThrowingStream(std::atomic<int>& d) : disconnects(d) {}
                        serve::PumpStatus pump(std::string& out) override {
                            out = "data: partial\n\n";
                            throw std::runtime_error("pump boom");
                        }
                        void on_disconnect() override {
                            disconnects.fetch_add(1, std::memory_order_acq_rel);
                        }
                    };
                    handle.start_sse(std::make_shared<ThrowingStream>(pump_disconnects));
                    return;
                }
                if (req.path == "/big_sse") {
                    struct ChunkedStream final : serve::SseStream {
                        std::atomic<int>& counter;
                        int emitted = 0;
                        explicit ChunkedStream(std::atomic<int>& c) : counter(c) {}
                        serve::PumpStatus pump(std::string& out) override {
                            if (emitted >= 120) return serve::PumpStatus::eof_clean;
                            ++emitted;
                            counter.fetch_add(1, std::memory_order_relaxed);
                            out = "data: " + std::string(1024, 'x') + "\n\n";
                            return serve::PumpStatus::more;
                        }
                    };
                    handle.start_sse(std::make_shared<ChunkedStream>(chunk_counter));
                    return;
                }
                serve::HttpResponse r;
                r.status = 200;
                r.body = "{}";
                handle.send(std::move(r));
            }
        } routes{pump_disconnects, chunk_counter};
        serve::AsyncServer srv(aopts, routes);
        SEPPIA_TEST_CHECK(srv.bind("127.0.0.1", 0));
        srv.start();
        const int port = srv.port();

        const std::string r500 = send_raw_and_read_all(
            port, "GET /throw_async HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        SEPPIA_TEST_CHECK(r500.find("HTTP/1.1 500") == 0);

        const std::string rpump = send_raw_and_read_all(
            port, "GET /throw_pump HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        SEPPIA_TEST_CHECK(rpump.find("0\r\n\r\n") == std::string::npos);
        SEPPIA_TEST_EQ(pump_disconnects.load(std::memory_order_acquire), 1);

        const std::string rbig = send_raw_and_read_all(
            port, "GET /big_sse HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        SEPPIA_TEST_CHECK(rbig.find("0\r\n\r\n") != std::string::npos);
        SEPPIA_TEST_EQ(chunk_counter.load(std::memory_order_acquire), 120);
        SEPPIA_TEST_CHECK(srv.stats().conn_bytes_allocated < 65536u);
        srv.stop();
    }
}

void test_f4d_abort_backpressure_keepalive_sync_drain_and_metrics() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const std::vector<int32_t> tok_a = fmt.tokenizer().encode("a ", false);
    SEPPIA_TEST_CHECK(!tok_a.empty());

    {
        std::promise<void> worker_done_p;
        auto worker_done_f = worker_done_p.get_future();
        std::atomic<bool> done_set{false};

        LatchEngine eng(
            "slow-sse", 1,
            [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken cancel) -> GenerateStats {
                int emitted = 0;
                for (int i = 0; i < 900 && !cancel.is_requested(); ++i) {
                    const int32_t t = tok_a[0];
                    if (!on_tokens(std::span<const int32_t>(&t, 1))) break;
                    ++emitted;
                }
                if (!done_set.exchange(true, std::memory_order_acq_rel)) {
                    worker_done_p.set_value();
                }
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                st.generated_tokens = emitted;
                st.finish = cancel.is_requested() ? FinishReason::cancelled : FinishReason::length;
                return st;
            });

        serve::ServerOptions opts;
        opts.model_id = "slow-sse";
        opts.separate_admin_listener = true;
        opts.admin_host = "127.0.0.1";
        opts.admin_api_key = "k-adm";
        opts.http.reactor_shards = 1;
        opts.http.write_ring_bytes = 2048;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        test::OwnedSocket sock(test::connect_raw(server.port()));
        const int small_buf = 4096;
        (void)::setsockopt(sock.fd, SOL_SOCKET, SO_RCVBUF,
                           reinterpret_cast<const char*>(&small_buf), sizeof(small_buf));
        (void)::setsockopt(sock.fd, SOL_SOCKET, SO_SNDBUF,
                           reinterpret_cast<const char*>(&small_buf), sizeof(small_buf));
        const std::string body =
            test::chat_req("slow-sse", "hi", {{"stream", true}, {"max_tokens", 900}}).dump();
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + body;
        test::send_all(sock.fd, req);

        // Read headers only, then stall reading completely while keeping socket open.
        const std::string head = recv_response_head(sock.fd, 5000);
        SEPPIA_TEST_CHECK(head.find("200 OK") != std::string::npos);

        // Wait for GPU worker to exit after slow_loris_cancel (or completion).
        SEPPIA_TEST_CHECK(worker_done_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        // While stalled socket is STILL OPEN, /admin/cache/flush with short timeout MUST succeed
        // (proving ModelPin was released immediately without waiting 30s write_stall_timeout!).
        httplib::Client adm("127.0.0.1", server.admin_port());
        adm.set_read_timeout(5, 0);
        const auto flush_res = test::post_json(
            adm, "/admin/cache/flush", {{"model", "slow-sse"}, {"timeout_s", 1.0}}, 200,
            {{"X-Admin-Key", "k-adm"}});
        SEPPIA_TEST_EQ(flush_res.at("status").get<std::string>(), std::string("ok"));

        // Drain whatever arrived on stalled socket; must NOT end with clean 0\r\n\r\n if aborted.
        std::string rest;
        char tmp[4096];
        for (;;) {
            const auto n = ::recv(sock.fd, tmp, static_cast<int>(sizeof(tmp)), 0);
            if (n <= 0) break;
            rest.append(tmp, static_cast<std::size_t>(n));
        }
        if (rest.find("[DONE]") == std::string::npos) {
            SEPPIA_TEST_CHECK(rest.find("0\r\n\r\n") == std::string::npos);
        }
        server.stop();
    }

    // C07-02: Healthy stream:false (600 tokens) drains via dedicated SyncDrainPool even if
    // parse TaskPool is busy, and url::fetch polls CancelToken in short slices on a tarpit socket.
    {
        LatchEngine eng(
            "sync-drain-600", 2,
            [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken cancel) -> GenerateStats {
                int emitted = 0;
                for (int i = 0; i < 600 && !cancel.is_requested(); ++i) {
                    if (i > 0 && (i % 128) == 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    const int32_t t = tok_a[0];
                    if (!on_tokens(std::span<const int32_t>(&t, 1))) break;
                    ++emitted;
                }
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                st.generated_tokens = emitted;
                st.finish = cancel.is_requested() ? FinishReason::cancelled : FinishReason::length;
                return st;
            });

        serve::ServerOptions opts;
        opts.model_id = "sync-drain-600";
        opts.http.parse_threads = 1;
        opts.http.reactor_shards = 1;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);
        const auto res = test::post_json(
            cli, "/v1/chat/completions",
            test::chat_req("sync-drain-600", "go", {{"stream", false}, {"max_tokens", 600}}), 200);
        SEPPIA_TEST_EQ(res.at("usage").at("completion_tokens").get<int>(), 600);
        server.stop();
    }
    {
        // Local loopback tarpit accepting TCP and never sending bytes; url::fetch must abort fast!
        int tarpit_port = 0;
        const os::SocketHandle lfd = os::listen_tcp("127.0.0.1", 0, 8, tarpit_port);
        SEPPIA_TEST_CHECK(lfd != os::k_invalid_socket && tarpit_port > 0);
        std::atomic<bool> stop_tarpit{false};
        std::promise<void> accepted_p;
        auto accepted_f = accepted_p.get_future();
        std::thread tarpit([&] {
            os::SocketHandle cfd = os::k_invalid_socket;
            while (!stop_tarpit.load(std::memory_order_acquire)) {
                if (cfd == os::k_invalid_socket) {
                    if (os::wait_socket(lfd, true, false, 10)) {
                        cfd = os::accept_nonblock(lfd);
                        if (cfd != os::k_invalid_socket) accepted_p.set_value();
                    }
                } else {
                    (void)os::wait_socket(lfd, true, false, 10);
                }
            }
            os::close_socket(cfd);
            os::close_socket(lfd);
        });

        std::atomic<uint8_t> cancel_flag{0};
        url::FetchOptions fopts{};
        fopts.allow_http = true;
        fopts.timeout_ms = 10000;
        fopts.cancel = CancelToken{&cancel_flag};

        std::thread canceller([&] {
            if (accepted_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
                cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                  std::memory_order_release);
            }
        });

        const auto t0 = std::chrono::steady_clock::now();
        bool caught_cancel = false;
        try {
            (void)url::detail::fetch_with(
                "http://tarpit.example:" + std::to_string(tarpit_port) + "/img.png", fopts,
                [](std::string_view, uint16_t) { return std::vector<std::string>{"127.0.0.1"}; });
        } catch (const std::exception& e) {
            caught_cancel = std::string_view(e.what()).find("cancelled") != std::string_view::npos;
        }
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        stop_tarpit.store(true, std::memory_order_release);
        canceller.join();
        tarpit.join();
        SEPPIA_TEST_CHECK(caught_cancel);
        SEPPIA_TEST_CHECK(dt_ms < 2000);
    }

    {
        std::atomic<int> mode{0};
        LatchEngine eng(
            "term-err", 1,
            [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken cancel) -> GenerateStats {
                const int m = mode.load(std::memory_order_acquire);
                int emitted = 0;
                for (int i = 0; i < 50; ++i) {
                    const int32_t t = tok_a[0];
                    if (!on_tokens(std::span<const int32_t>(&t, 1))) break;
                    ++emitted;
                }
                if (m == 1) {
                    throw std::runtime_error("cuda oom mid-gen");
                }
                const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!cancel.is_requested() && std::chrono::steady_clock::now() < dl) {
                    std::this_thread::yield();
                }
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                st.generated_tokens = emitted;
                st.finish = FinishReason::cancelled;
                return st;
            });

        serve::ServerOptions opts;
        opts.model_id = "term-err";
        opts.tpm_limit = 100;
        opts.stats_history_capacity = 16;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        // 1) Mid-generation failure charges TPM and records in StatsHistory!
        mode.store(1, std::memory_order_release);
        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);
        (void)test::post_raw(
            cli, "/v1/chat/completions",
            test::chat_req("term-err", "hi", {{"stream", false}, {"max_tokens", 100}}).dump(), 500);
        const Json hist = server.stats_history().history_json(&server.metrics());
        SEPPIA_TEST_CHECK(!hist.at("recent_requests").empty());
        SEPPIA_TEST_EQ(hist.at("recent_requests")[0].at("finish").get<std::string>(),
                       std::string("error"));
        SEPPIA_TEST_CHECK(hist.at("recent_requests")[0].at("generated_tokens").get<int>() >= 50);
        // 50 completion tokens + prompt tokens charged against tpm_limit=100 -> 60 prompt tokens must be 429!
        SEPPIA_TEST_CHECK(!server.rate_limit().try_admit_tpm(60).allowed);

        // 2) CancelReason::timeout -> HTTP 504 (NEVER HTTP 200!).
        server.rate_limit().set_limits(0, 0);
        mode.store(0, std::memory_order_release);
        std::atomic<int> timeout_status{0};
        std::thread timeout_cli([&] {
            httplib::Client cli2("127.0.0.1", server.port());
            cli2.set_read_timeout(5, 0);
            const auto r = cli2.Post(
                "/v1/chat/completions", {{"X-Request-Id", "req-timeout-1"}},
                test::chat_req("term-err", "hi", {{"stream", false}, {"max_tokens", 100}}).dump(),
                "application/json");
            if (r) timeout_status.store(r->status, std::memory_order_release);
        });
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < dl) {
            if (router->cancel_request("req-timeout-1", CancelReason::timeout)) break;
            std::this_thread::yield();
        }
        timeout_cli.join();
        SEPPIA_TEST_EQ(timeout_status.load(std::memory_order_acquire), 504);

        // 3) CancelReason::shutdown -> HTTP 503 (NEVER HTTP 200!).
        std::atomic<int> shutdown_status{0};
        std::thread shutdown_cli([&] {
            httplib::Client cli3("127.0.0.1", server.port());
            cli3.set_read_timeout(5, 0);
            const auto r = cli3.Post(
                "/v1/chat/completions", {{"X-Request-Id", "req-shutdown-1"}},
                test::chat_req("term-err", "hi", {{"stream", false}, {"max_tokens", 100}}).dump(),
                "application/json");
            if (r) shutdown_status.store(r->status, std::memory_order_release);
        });
        const auto dl2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < dl2) {
            if (router->cancel_request("req-shutdown-1", CancelReason::shutdown)) break;
            std::this_thread::yield();
        }
        shutdown_cli.join();
        SEPPIA_TEST_EQ(shutdown_status.load(std::memory_order_acquire), 503);
        server.stop();
    }

    // C07-08: Queued swap TaskPool requests are visible to GET /admin/requests and RST drops them cleanly.
    {
        std::promise<void> in_factory_p;
        auto in_factory_f = in_factory_p.get_future();
        std::promise<void> release_factory_p;
        auto release_factory_f = release_factory_p.get_future().share();
        std::atomic<bool> promised{false};

        serve::ModelSpec spec;
        spec.id = "swap-vis";
        spec.device_indices = {0};
        spec.max_model_len = 4096;
        serve::RouterOptions ropts;
        ropts.max_loaded_models = 1;
        ropts.queue_timeout_s = 5.0;
        serve::ModelRouter router({spec}, ropts, [&](const serve::ModelSpec& s) {
            if (!promised.exchange(true, std::memory_order_acq_rel)) in_factory_p.set_value();
            (void)release_factory_f.wait_for(std::chrono::seconds(5));
            return serve::LoadedModel{
                std::make_unique<test::ContractEngine>(test::make_reply_cfg(s.id, fmt, "</think>ok<|im_end|>")),
                fmt};
        });

        serve::ServerOptions opts;
        opts.separate_admin_listener = true;
        opts.admin_host = "127.0.0.1";
        opts.admin_api_key = "k-adm";
        opts.http.parse_threads = 2;
        serve::Server server(router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        const std::string body =
            test::chat_req("swap-vis", "hi", {{"stream", false}, {"max_tokens", 8}}).dump();
        std::vector<test::OwnedSocket> clients;
        for (int i = 0; i < 6; ++i) {
            test::OwnedSocket s(test::connect_raw(server.port()));
            const std::string req =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "X-Request-Id: swap-req-" + std::to_string(i) + "\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            test::send_all(s.fd, req);
            clients.push_back(std::move(s));
        }

        SEPPIA_TEST_CHECK(in_factory_f.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready);

        httplib::Client adm("127.0.0.1", server.admin_port());
        adm.set_read_timeout(5, 0);
        const auto reqs_json =
            test::get_json(adm, "/admin/requests", 200, {{"X-Admin-Key", "k-adm"}});
        SEPPIA_TEST_CHECK(reqs_json.at("requests").is_array() &&
                          !reqs_json.at("requests").empty());

        for (auto& s : clients) rst_close_socket(s);
        release_factory_p.set_value();
        server.stop();
    }

    {
        const std::vector<int32_t> holdback_burst = fmt.tokenizer().encode(
            "</think><tool_call>\n<function=search>\n<parameter=query>"
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi "
            "rho sigma tau upsilon phi chi psi omega</parameter>\n</function>\n</tool_call>",
            true);
        const std::vector<int32_t> eos_toks = fmt.tokenizer().encode("<|im_end|>", true);
        SEPPIA_TEST_CHECK(holdback_burst.size() > 24);
        SEPPIA_TEST_CHECK(!eos_toks.empty());

        std::promise<void> tool_chunk_seen_p;
        auto tool_chunk_seen_f = tool_chunk_seen_p.get_future();
        LatchEngine eng(
            "sse-holdback", 1,
            [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken cancel) -> GenerateStats {
                (void)on_tokens(holdback_burst);
                (void)tool_chunk_seen_f.wait_for(std::chrono::seconds(5));
                if (!cancel.is_requested()) (void)on_tokens(eos_toks);
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                st.generated_tokens =
                    static_cast<int>(holdback_burst.size() + eos_toks.size());
                st.finish = FinishReason::stop;
                return st;
            });

        serve::ServerOptions opts;
        opts.model_id = "sse-holdback";
        opts.http.reactor_shards = 1;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        const Json req_json = {
            {"model", "sse-holdback"},
            {"messages", Json::array({{{"role", "user"}, {"content", "search"}}})},
            {"tools",
             Json::array({{{"type", "function"},
                           {"function",
                            {{"name", "search"},
                             {"parameters",
                              {{"type", "object"},
                               {"properties", {{"query", {{"type", "string"}}}}}}}}}}})},
            {"stream", true},
            {"max_tokens", 128},
        };
        const std::string body = req_json.dump();
        const std::string http_req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;

        test::OwnedSocket sock(test::connect_raw(server.port()));
        test::send_all(sock.fd, http_req);

        std::string stream_buf;
        char rbuf[4096];
        bool saw_tool_call = false;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < dl) {
            const auto n = ::recv(sock.fd, rbuf, static_cast<int>(sizeof(rbuf)), 0);
            if (n <= 0) break;
            stream_buf.append(rbuf, static_cast<std::size_t>(n));
            if (!saw_tool_call && stream_buf.find("\"tool_calls\"") != std::string::npos) {
                saw_tool_call = true;
                tool_chunk_seen_p.set_value();
            }
        }
        if (!saw_tool_call) tool_chunk_seen_p.set_value();
        SEPPIA_TEST_CHECK(saw_tool_call);
        SEPPIA_TEST_CHECK(stream_buf.find("[DONE]") != std::string::npos);
        server.stop();
    }

    {
        std::string captured_prompt;
        const std::vector<int32_t> ok_toks = fmt.tokenizer().encode("</think>ok<|im_end|>", true);
        LatchEngine eng(
            "tool-url-no-ssrf", 1,
            [&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken) -> GenerateStats {
                captured_prompt = fmt.tokenizer().decode(prompt.ids);
                (void)on_tokens(ok_toks);
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                st.generated_tokens = static_cast<int>(ok_toks.size());
                st.finish = FinishReason::stop;
                return st;
            },
            true);

        serve::ServerOptions opts;
        opts.model_id = "tool-url-no-ssrf";
        opts.images.enabled = true;
        opts.images.allow_remote_urls = true;
        opts.images.fetch_total_timeout_ms = 500;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        httplib::Client cli("127.0.0.1", server.port());
        cli.set_read_timeout(5, 0);
        const Json anth_req = {
            {"model", "tool-url-no-ssrf"},
            {"max_tokens", 16},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "check url"}},
                 {{"role", "assistant"},
                  {"content",
                   Json::array({{{"type", "tool_use"},
                                 {"id", "toolu_01"},
                                 {"name", "web_fetch"},
                                 {"input",
                                  {{"url", "https://example.com"},
                                   {"private_url", "https://127.0.0.1:1/must-not-fetch"}}}}})}},
                 {{"role", "user"},
                  {"content",
                   Json::array({{{"type", "tool_result"},
                                 {"tool_use_id", "toolu_01"},
                                 {"content", "done"}}})}},
             })},
        };
        const auto res = test::post_json(cli, "/v1/messages", anth_req, 200);
        SEPPIA_TEST_CHECK(res.contains("content"));
        SEPPIA_TEST_CHECK(captured_prompt.find("https://example.com") != std::string::npos);
        SEPPIA_TEST_CHECK(captured_prompt.find("https://127.0.0.1:1/must-not-fetch") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(captured_prompt.find("data:application/octet-stream;base64,") ==
                          std::string::npos);
        server.stop();
    }
}

void test_sse_no_lost_terminal_wake_between_record_stats_and_finish() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    test::ContractConfig cfg;
    cfg.model_id = "wake-race-model";
    cfg.default_tokens = fmt.tokenizer().encode("ack", true);

    serve::ServerOptions opts;
    opts.model_id = "wake-race-model";
    opts.max_queue = 16;
    opts.http.heartbeat_interval_ms = 0;
    opts.http.parse_threads = 2;
    opts.http.reactor_shards = 1;
    test::TestServer ts(std::move(cfg), fmt, std::move(opts));
    ts.cli.set_read_timeout(2, 0);

    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool client_saw_sse = false;

    const log::EntrySinkId sink_id = log::add_entry_sink([&](const log::Entry& e) {
        if (e.message.starts_with("request id=")) {
            std::unique_lock lk(gate_mu);
            gate_cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return client_saw_sse; });
        }
    });
    struct SinkScope {
        log::EntrySinkId id;
        ~SinkScope() noexcept { log::remove_entry_sink(id); }
    } sink_scope{sink_id};

    std::atomic<bool> stop_noise{false};
    std::vector<std::thread> noise;
    for (int t = 0; t < 2; ++t) {
        noise.emplace_back([&] {
            while (!stop_noise.load(std::memory_order_relaxed)) {
                (void)ts.router->in_flight_requests();
            }
        });
    }
    struct NoiseScope {
        std::atomic<bool>& stop;
        std::vector<std::thread>& threads;
        ~NoiseScope() noexcept {
            stop.store(true, std::memory_order_release);
            for (auto& w : threads) {
                if (w.joinable()) w.join();
            }
        }
    } noise_scope{stop_noise, noise};

    const Json req{
        {"model", "wake-race-model"},
        {"max_tokens", 16},
        {"thinking", {{"type", "disabled"}}},
        {"stream", true},
        {"messages", Json::array({{{"role", "user"}, {"content", "ping"}}})},
    };
    const std::string req_dump = req.dump();

    for (int iter = 0; iter < 64; ++iter) {
        {
            std::lock_guard lk(gate_mu);
            client_saw_sse = false;
        }
        std::string body;
        auto res = ts.cli.Post(
            "/v1/messages", httplib::Headers{}, req_dump, "application/json",
            [&](const char* data, std::size_t len) {
                body.append(data, len);
                if (body.find("text_delta") != std::string::npos) {
                    std::lock_guard lk(gate_mu);
                    client_saw_sse = true;
                    gate_cv.notify_all();
                }
                return true;
            });
        {
            std::lock_guard lk(gate_mu);
            client_saw_sse = true;
            gate_cv.notify_all();
        }
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const auto evs = test::parse_named_sse(body);
        SEPPIA_TEST_CHECK(!evs.empty());
        SEPPIA_TEST_EQ(evs.front().event, std::string("message_start"));
        SEPPIA_TEST_EQ(evs.back().event, std::string("message_stop"));
    }
}

void test_rfc7230_lingering_close_mid_upload_rejection() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();

    struct WireResult {
        std::string response;
        bool saw_clean_eof = false;
    };

    auto blast_then_read = [](int port, std::string_view wire, std::size_t chunk_bytes,
                              bool keep_open, os::SocketHandle* out_fd = nullptr) -> WireResult {
        const os::SocketHandle fd =
            os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port), 2000);
        SEPPIA_TEST_CHECK(fd != os::k_invalid_socket);
        for (std::size_t off = 0; off < wire.size();) {
            const std::size_t n = std::min(chunk_bytes, wire.size() - off);
            bool wb = false;
            const int64_t sent = os::send_nonblock(
                fd,
                std::span<const std::byte>(reinterpret_cast<const std::byte*>(wire.data() + off),
                                           n),
                wb);
            if (sent > 0) {
                off += static_cast<std::size_t>(sent);
            } else if (wb && os::wait_socket(fd, false, true, 2000)) {
                continue;
            } else {
                break;
            }
        }
        WireResult res{};
        std::array<std::byte, 4096> buf{};
        for (;;) {
            bool wb = false;
            const int64_t n = os::recv_nonblock(fd, buf, wb);
            if (n > 0) {
                res.response.append(reinterpret_cast<const char*>(buf.data()),
                                    static_cast<std::size_t>(n));
            } else if (n == 0) {
                res.saw_clean_eof = true;
                break;
            } else if (wb && os::wait_socket(fd, true, false, 2000)) {
                continue;
            } else {
                break;
            }
        }
        if (keep_open && out_fd != nullptr) {
            *out_fd = fd;
        } else {
            os::close_socket(fd);
        }
        return res;
    };

    auto wait_zero_conns = [](const serve::Server& srv, int timeout_ms) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (srv.stats().active_connections == 0) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return srv.stats().active_connections == 0;
    };

    {
        serve::ServerOptions opts;
        opts.model_id = "linger-413";
        opts.http.max_body_bytes = 4096;
        opts.http.keep_alive_timeout_ms = 2000;
        opts.http.reactor_shards = 1;
        test::TestServer ts(test::make_reply_cfg("linger-413", fmt, "</think>ok<|im_end|>"), fmt,
                            opts);
        const int port = ts.server.port();

        const std::string body(160u * 1024u, 'x');
        const std::string cl_req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " +
            std::to_string(body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + body;
        for (int iter = 0; iter < 8; ++iter) {
            const WireResult r = blast_then_read(port, cl_req, 4096, false);
            SEPPIA_TEST_CHECK(r.response.starts_with("HTTP/1.1 413 "));
            SEPPIA_TEST_CHECK(r.response.find("exceeds maximum body size") != std::string::npos);
            SEPPIA_TEST_CHECK(r.saw_clean_eof);
        }
        SEPPIA_TEST_CHECK(wait_zero_conns(ts.server, 1000));

        std::string bomb =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n";
        const std::string ext(900, 'e');
        for (int i = 0; i < 160; ++i) {
            bomb += "1;" + ext + "\r\na\r\n";
        }
        bomb += "0\r\n\r\n";
        for (int iter = 0; iter < 8; ++iter) {
            const WireResult r = blast_then_read(port, bomb, 512, false);
            SEPPIA_TEST_CHECK(r.response.starts_with("HTTP/1.1 413 "));
            SEPPIA_TEST_CHECK(r.response.find("exceeds maximum body size") != std::string::npos);
            SEPPIA_TEST_CHECK(r.saw_clean_eof);
        }
        SEPPIA_TEST_CHECK(wait_zero_conns(ts.server, 1000));

        os::SocketHandle flood_fd = os::k_invalid_socket;
        const WireResult flood_res = blast_then_read(port, bomb, 4096, true, &flood_fd);
        SEPPIA_TEST_CHECK(flood_res.response.starts_with("HTTP/1.1 413 "));
        SEPPIA_TEST_CHECK(flood_res.saw_clean_eof);
        const std::string junk(512u * 1024u, 'z');
        for (std::size_t off = 0; off < junk.size();) {
            const std::size_t n = std::min<std::size_t>(4096, junk.size() - off);
            bool wb = false;
            const int64_t sent = os::send_nonblock(
                flood_fd,
                std::span<const std::byte>(reinterpret_cast<const std::byte*>(junk.data() + off),
                                           n),
                wb);
            if (sent > 0) {
                off += static_cast<std::size_t>(sent);
            } else if (wb && os::wait_socket(flood_fd, false, true, 500)) {
                continue;
            } else {
                break;
            }
        }
        SEPPIA_TEST_CHECK(wait_zero_conns(ts.server, 1000));
        os::close_socket(flood_fd);
    }

    {
        serve::ServerOptions opts;
        opts.model_id = "linger-timeout";
        opts.http.max_body_bytes = 4096;
        opts.http.keep_alive_timeout_ms = 100;
        opts.http.reactor_shards = 1;
        test::TestServer ts(test::make_reply_cfg("linger-timeout", fmt, "</think>ok<|im_end|>"),
                            fmt, opts);
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 65536\r\n"
            "Connection: close\r\n\r\n" +
            std::string(8192, 'a');
        os::SocketHandle held_fd = os::k_invalid_socket;
        const WireResult r = blast_then_read(ts.server.port(), req, 4096, true, &held_fd);
        SEPPIA_TEST_CHECK(r.response.starts_with("HTTP/1.1 413 "));
        SEPPIA_TEST_CHECK(r.saw_clean_eof);
        SEPPIA_TEST_CHECK(wait_zero_conns(ts.server, 1000));
        os::close_socket(held_fd);
    }

    {
        serve::ServerOptions opts;
        opts.model_id = "linger-fast-stop";
        opts.http.max_body_bytes = 4096;
        opts.http.keep_alive_timeout_ms = 2000;
        opts.http.reactor_shards = 1;
        test::ContractEngine eng(test::make_reply_cfg("linger-fast-stop", fmt, "</think>ok<|im_end|>"));
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 65536\r\n"
            "Connection: close\r\n\r\n" +
            std::string(8192, 'a');
        os::SocketHandle held_fd = os::k_invalid_socket;
        const WireResult r = blast_then_read(server.port(), req, 4096, true, &held_fd);
        SEPPIA_TEST_CHECK(r.response.starts_with("HTTP/1.1 413 "));
        SEPPIA_TEST_CHECK(r.saw_clean_eof);
        SEPPIA_TEST_EQ(server.stats().active_connections, 1);

        const auto t0 = std::chrono::steady_clock::now();
        server.stop();
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        os::close_socket(held_fd);
        SEPPIA_TEST_CHECK(dt_ms < 500);
        SEPPIA_TEST_EQ(server.stats().active_connections, 0);
    }
}

void test_sse_stream_16_thread_concurrent_cancel_disconnect() {
    struct StressStream final : serve::SseStream {
        enum class Mode : uint8_t { clean, cancel_mid, abort_mid, stall_abort };

        const Mode mode;
        const serve::AsyncResponseHandle handle;
        std::mutex mu;
        std::deque<std::string> frames;
        bool finished = false;
        bool abort_close = false;
        std::atomic<bool> disconnected{false};
        std::atomic<int> disconnect_calls{0};
        std::atomic<bool> stall_armed{false};

        StressStream(Mode m, serve::AsyncResponseHandle h) : mode(m), handle(std::move(h)) {}

        void push_frame(std::string frame, bool end_clean, bool end_abort) {
            bool wake = false;
            {
                std::lock_guard lk(mu);
                if (!disconnected.load(std::memory_order_acquire) && !finished) {
                    if (!frame.empty()) frames.push_back(std::move(frame));
                    if (end_clean) finished = true;
                    if (end_abort) abort_close = true;
                    wake = true;
                }
            }
            if (wake) handle.wake_sse();
        }

        serve::PumpStatus pump(std::string& out) override {
            std::lock_guard lk(mu);
            if (disconnected.load(std::memory_order_acquire)) return serve::PumpStatus::abort_close;
            if (!frames.empty()) {
                out += frames.front();
                frames.pop_front();
                if (abort_close && frames.empty()) return serve::PumpStatus::abort_close;
                if (finished && frames.empty()) return serve::PumpStatus::eof_clean;
                return serve::PumpStatus::more;
            }
            if (abort_close) return serve::PumpStatus::abort_close;
            if (finished) return serve::PumpStatus::eof_clean;
            return serve::PumpStatus::more;
        }

        bool check_stall() override {
            return mode == Mode::stall_abort && stall_armed.load(std::memory_order_acquire);
        }

        void on_disconnect() override {
            disconnected.store(true, std::memory_order_release);
            disconnect_calls.fetch_add(1, std::memory_order_acq_rel);
            std::lock_guard lk(mu);
            frames.clear();
            finished = true;
        }
    };

    std::mutex reg_mu;
    std::vector<std::shared_ptr<StressStream>> all_streams;
    std::atomic<bool> stop_producers{false};

    serve::AsyncServerOptions aopts;
    aopts.reactor_shards = 4;
    aopts.parse_threads = 4;
    aopts.max_connections = 256;
    aopts.write_ring_bytes = 2048;

    struct StressRoutes final : serve::HttpRoutes {
        std::mutex& reg_mu;
        std::vector<std::shared_ptr<StressStream>>& all_streams;
        StressRoutes(std::mutex& mu_in, std::vector<std::shared_ptr<StressStream>>& streams_in)
            : reg_mu(mu_in), all_streams(streams_in) {}
        bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
        serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }
        void on_async(serve::HttpRequest req, serve::AsyncResponseHandle handle) override {
            StressStream::Mode mode = StressStream::Mode::clean;
            if (req.path == "/cancel") mode = StressStream::Mode::cancel_mid;
            else if (req.path == "/abort") mode = StressStream::Mode::abort_mid;
            else if (req.path == "/stall") mode = StressStream::Mode::stall_abort;

            auto stream = std::make_shared<StressStream>(mode, handle);
            {
                std::lock_guard lk(reg_mu);
                all_streams.push_back(stream);
            }
            handle.start_sse(stream, {{"X-Stress-Mode", req.path}});
            stream->push_frame("data: hello\n\n", false, false);
        }
    } routes{reg_mu, all_streams};
    serve::AsyncServer srv(aopts, routes);

    SEPPIA_TEST_CHECK(srv.bind("127.0.0.1", 0));
    srv.start();
    const int port = srv.port();

    constexpr int k_producers = 4;
    std::vector<std::thread> producers;
    producers.reserve(k_producers);
    for (int p = 0; p < k_producers; ++p) {
        producers.emplace_back([&, p] {
            int tick = 0;
            while (!stop_producers.load(std::memory_order_acquire)) {
                std::vector<std::shared_ptr<StressStream>> snap;
                {
                    std::lock_guard lk(reg_mu);
                    snap = all_streams;
                }
                for (std::size_t i = static_cast<std::size_t>(p); i < snap.size();
                     i += k_producers) {
                    const auto& s = snap[i];
                    if (s->disconnected.load(std::memory_order_acquire)) continue;
                    if (s->mode == StressStream::Mode::clean) {
                        s->push_frame("data: chunk\n\n", true, false);
                    } else if (s->mode == StressStream::Mode::abort_mid) {
                        s->push_frame("data: partial\n\n", false, true);
                    } else if (s->mode == StressStream::Mode::stall_abort) {
                        s->stall_armed.store(true, std::memory_order_release);
                        s->push_frame("data: " + std::string(1536, 's') + "\n\n", false, false);
                    } else {
                        s->push_frame("data: tok-" + std::to_string(tick) + "\n\n", false, false);
                    }
                }
                ++tick;
                std::this_thread::yield();
            }
        });
    }

    constexpr int k_clients = 16;
    constexpr int k_rounds = 6;
    std::barrier gate(k_clients);
    std::atomic<int> clean_ok{0};
    std::atomic<int> abort_ok{0};
    std::atomic<int> cancel_ok{0};
    std::vector<std::thread> clients;
    clients.reserve(k_clients);

    for (int t = 0; t < k_clients; ++t) {
        clients.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int r = 0; r < k_rounds; ++r) {
                const int kind = (t + r) % 4;
                if (kind == 0) {
                    const std::string resp = send_raw_and_read_all(
                        port,
                        "GET /clean HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                    if (resp.find("HTTP/1.1 200 OK") == 0 &&
                        resp.find("0\r\n\r\n") != std::string::npos) {
                        clean_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (kind == 1) {
                    test::OwnedSocket sock(test::connect_raw(port));
                    test::send_all(
                        sock.fd,
                        "GET /cancel HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                    const std::string head = recv_response_head(sock.fd, 3000);
                    if (head.find("HTTP/1.1 200 OK") == 0) {
                        cancel_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                    sock.close();
                } else if (kind == 2) {
                    const std::string resp = send_raw_and_read_all(
                        port,
                        "GET /abort HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                    if (resp.find("HTTP/1.1 200 OK") == 0 &&
                        resp.find("0\r\n\r\n") == std::string::npos) {
                        abort_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    test::OwnedSocket sock(test::connect_raw(port));
                    const int small_buf = 4096;
                    (void)::setsockopt(sock.fd, SOL_SOCKET, SO_RCVBUF,
                                       reinterpret_cast<const char*>(&small_buf),
                                       sizeof(small_buf));
                    test::send_all(
                        sock.fd,
                        "GET /stall HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                    const std::string head = recv_response_head(sock.fd, 3000);
                    if (head.find("HTTP/1.1 200 OK") == 0) {
                        cancel_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                    sock.close();
                }
            }
        });
    }

    for (auto& c : clients) c.join();
    stop_producers.store(true, std::memory_order_release);
    for (auto& p : producers) p.join();
    srv.stop();

    SEPPIA_TEST_EQ(srv.stats().active_connections, 0);
    SEPPIA_TEST_EQ(clean_ok.load(std::memory_order_acquire), k_clients * k_rounds / 4);
    SEPPIA_TEST_EQ(abort_ok.load(std::memory_order_acquire), k_clients * k_rounds / 4);
    SEPPIA_TEST_EQ(cancel_ok.load(std::memory_order_acquire), k_clients * k_rounds / 2);

    std::lock_guard lk(reg_mu);
    SEPPIA_TEST_CHECK(!all_streams.empty());
    for (const auto& s : all_streams) {
        SEPPIA_TEST_CHECK(s->disconnect_calls.load(std::memory_order_acquire) <= 1);
    }
}

std::string recv_http_keepalive_response(socket_t fd) {
    std::string buf;
    char tmp[4096];
    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const auto n = ::recv(fd, tmp, static_cast<int>(sizeof(tmp)), 0);
        SEPPIA_TEST_CHECK(n > 0);
        buf.append(tmp, static_cast<std::size_t>(n));
        header_end = buf.find("\r\n\r\n");
    }
    const std::string headers = buf.substr(0, header_end);
    std::size_t content_length = 0;
    const std::size_t cl_pos = headers.find("Content-Length:");
    SEPPIA_TEST_CHECK(cl_pos != std::string::npos);
    content_length = static_cast<std::size_t>(std::stoull(headers.substr(cl_pos + 15)));
    const std::size_t total_len = header_end + 4 + content_length;
    while (buf.size() < total_len) {
        const auto n = ::recv(fd, tmp, static_cast<int>(sizeof(tmp)), 0);
        SEPPIA_TEST_CHECK(n > 0);
        buf.append(tmp, static_cast<std::size_t>(n));
    }
    return buf.substr(0, total_len);
}

void test_keepalive_stale_set_disconnect_and_sync_ordering() {
    {
        struct DisconnectFlag {
            std::atomic<bool> fired{false};
            std::promise<void> done;
        };

        struct StaleRaceRoutes final : serve::HttpRoutes {
            std::mutex mu;
            serve::AsyncResponseHandle req1_handle;
            std::shared_ptr<std::atomic<uint8_t>> req1_stale_cancel =
                std::make_shared<std::atomic<uint8_t>>(0);
            std::shared_ptr<std::atomic<uint8_t>> req2_cancel =
                std::make_shared<std::atomic<uint8_t>>(0);
            std::shared_ptr<DisconnectFlag> req2_flag = std::make_shared<DisconnectFlag>();
            std::promise<void> req2_armed;

            bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
            serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }

            void on_async(serve::HttpRequest request, serve::AsyncResponseHandle handle) override {
                if (request.path == "/r1") {
                    {
                        std::lock_guard lk(mu);
                        req1_handle = handle;
                    }
                    serve::HttpResponse resp;
                    resp.status = 200;
                    resp.body = "r1";
                    handle.send(std::move(resp));
                    return;
                }
                if (request.path == "/r2_disconnect") {
                    serve::AsyncResponseHandle stale;
                    {
                        std::lock_guard lk(mu);
                        stale = req1_handle;
                    }
                    handle.set_disconnect(serve::OnDisconnect{
                        .cancel_reason = req2_cancel,
                        .notify = [](const std::shared_ptr<void>& ctx) noexcept {
                            auto flag = std::static_pointer_cast<DisconnectFlag>(ctx);
                            if (!flag->fired.exchange(true, std::memory_order_acq_rel)) {
                                flag->done.set_value();
                            }
                        },
                        .notify_ctx = req2_flag,
                    });
                    stale.set_disconnect(serve::OnDisconnect{.cancel_reason = req1_stale_cancel});
                    serve::HttpResponse stale_resp;
                    stale_resp.status = 200;
                    stale_resp.body = "stale-r1";
                    stale.send(std::move(stale_resp));
                    req2_armed.set_value();
                    return;
                }
                if (request.path == "/r2_reply") {
                    serve::AsyncResponseHandle stale;
                    {
                        std::lock_guard lk(mu);
                        stale = req1_handle;
                    }
                    serve::HttpResponse stale_resp;
                    stale_resp.status = 200;
                    stale_resp.body = "stale-r1";
                    stale.send(std::move(stale_resp));
                    serve::HttpResponse real_resp;
                    real_resp.status = 200;
                    real_resp.body = "real-r2";
                    handle.send(std::move(real_resp));
                    return;
                }
                serve::HttpResponse resp;
                resp.status = 404;
                handle.send(std::move(resp));
            }
        };

        StaleRaceRoutes routes;
        serve::AsyncServerOptions opts;
        opts.reactor_shards = 1;
        opts.parse_threads = 2;
        serve::AsyncServer srv(opts, routes);
        SEPPIA_TEST_CHECK(srv.bind("127.0.0.1", 0));
        srv.start();

        {
            auto req2_armed_f = routes.req2_armed.get_future();
            auto req2_disc_f = routes.req2_flag->done.get_future();
            test::OwnedSocket sock(test::connect_raw(srv.port()));

            const std::string r1 =
                "POST /r1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(sock.fd, r1);
            const std::string resp1 = recv_http_keepalive_response(sock.fd);
            SEPPIA_TEST_CHECK(resp1.find("200 OK") != std::string::npos);
            SEPPIA_TEST_CHECK(resp1.ends_with("\r\n\r\nr1"));

            auto req1_idle_cancel = std::make_shared<std::atomic<uint8_t>>(0);
            {
                std::lock_guard lk(routes.mu);
                routes.req1_handle.set_disconnect(
                    serve::OnDisconnect{.cancel_reason = req1_idle_cancel});
            }

            const std::string r2 =
                "POST /r2_disconnect HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(sock.fd, r2);
            SEPPIA_TEST_CHECK(req2_armed_f.wait_for(std::chrono::seconds(5)) ==
                              std::future_status::ready);
            rst_close_socket(sock);

            SEPPIA_TEST_CHECK(req2_disc_f.wait_for(std::chrono::seconds(5)) ==
                              std::future_status::ready);
            SEPPIA_TEST_EQ(routes.req2_cancel->load(std::memory_order_acquire),
                           static_cast<uint8_t>(CancelReason::client_disconnect));
            SEPPIA_TEST_EQ(routes.req1_stale_cancel->load(std::memory_order_acquire), uint8_t{0});
            SEPPIA_TEST_EQ(req1_idle_cancel->load(std::memory_order_acquire), uint8_t{0});
        }

        {
            test::OwnedSocket sock(test::connect_raw(srv.port()));
            const std::string r1 =
                "POST /r1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(sock.fd, r1);
            const std::string resp1 = recv_http_keepalive_response(sock.fd);
            SEPPIA_TEST_CHECK(resp1.ends_with("\r\n\r\nr1"));

            const std::string r2 =
                "POST /r2_reply HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(sock.fd, r2);
            const std::string resp2 = recv_http_keepalive_response(sock.fd);
            SEPPIA_TEST_CHECK(resp2.find("200 OK") != std::string::npos);
            SEPPIA_TEST_CHECK(resp2.ends_with("\r\n\r\nreal-r2"));
        }

        srv.stop();
    }

    {
        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        const auto fast_ids = fmt.tokenizer().encode("</think>\n\nok<|im_end|>", true);
        const auto slow_tok = fmt.tokenizer().encode("a", false);
        SEPPIA_TEST_CHECK(!slow_tok.empty());

        std::atomic<int> slow_started{0};
        std::atomic<int> slow_cancelled{0};
        std::mutex mu;
        std::condition_variable cv;

        class KeepAliveSyncEngine final : public Engine {
          public:
            KeepAliveSyncEngine(std::vector<int32_t> fast_reply, int32_t slow_token,
                                std::atomic<int>& started, std::atomic<int>& cancelled,
                                std::mutex& mu_in, std::condition_variable& cv_in)
                : fast_reply_(std::move(fast_reply)),
                  slow_token_(slow_token),
                  started_(started),
                  cancelled_(cancelled),
                  mu_(mu_in),
                  cv_(cv_in) {}

            std::string_view model_id() const noexcept override { return "ka-sync"; }
            int max_ctx_tokens() const noexcept override { return 4096; }
            bool has_vision() const noexcept override { return false; }
            LiveStats live_stats() const override { return LiveStats{}; }

            GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling&,
                                   std::span<const int32_t>, TokenStream& stream,
                                   CancelToken cancel = {}) override {
                GenerateStats st{};
                st.prompt_tokens = static_cast<int>(prompt.ids.size());
                stream.on_prefill(0, st.prompt_tokens);
                if (max_new_tokens <= 4) {
                    const int n = std::min(max_new_tokens, static_cast<int>(fast_reply_.size()));
                    if (n > 0) {
                        (void)stream.on_tokens(
                            std::span<const int32_t>(fast_reply_.data(), static_cast<std::size_t>(n)));
                    }
                    st.generated_tokens = n;
                    st.finish = FinishReason::stop;
                    return st;
                }
                {
                    std::lock_guard lk(mu_);
                    started_.fetch_add(1, std::memory_order_acq_rel);
                }
                cv_.notify_all();
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!cancel.is_requested() && std::chrono::steady_clock::now() < deadline) {
                    std::unique_lock lk(mu_);
                    cv_.wait_for(lk, std::chrono::milliseconds(2),
                                 [&] { return cancel.is_requested(); });
                }
                if (cancel.is_requested()) {
                    {
                        std::lock_guard lk(mu_);
                        cancelled_.fetch_add(1, std::memory_order_acq_rel);
                    }
                    cv_.notify_all();
                    st.finish = FinishReason::cancelled;
                    return st;
                }
                (void)stream.on_tokens(std::span<const int32_t>(&slow_token_, 1));
                st.generated_tokens = 1;
                st.finish = FinishReason::stop;
                return st;
            }

          private:
            std::vector<int32_t> fast_reply_;
            int32_t slow_token_ = 0;
            std::atomic<int>& started_;
            std::atomic<int>& cancelled_;
            std::mutex& mu_;
            std::condition_variable& cv_;
        };

        KeepAliveSyncEngine eng(fast_ids, slow_tok[0], slow_started, slow_cancelled, mu, cv);
        serve::ServerOptions opts;
        opts.model_id = "ka-sync";
        opts.max_queue = 64;
        opts.http.reactor_shards = 1;
        opts.http.parse_threads = 4;
        auto router = test::make_single_model_router(eng, fmt, opts);
        serve::Server server(*router, opts);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        const std::string fast_body =
            test::chat_req("ka-sync", "hi", {{"stream", false}, {"max_tokens", 2}}).dump();
        const std::string slow_body =
            test::chat_req("ka-sync", "hold", {{"stream", false}, {"max_tokens", 32}}).dump();
        const std::string fast_req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(fast_body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + fast_body;
        const std::string slow_req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(slow_body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + slow_body;

        constexpr int k_rounds = 6;
        for (int round = 0; round < k_rounds; ++round) {
            test::OwnedSocket sock(test::connect_raw(server.port()));
            for (int i = 0; i < 8; ++i) {
                test::send_all(sock.fd, fast_req);
                const std::string resp = recv_http_keepalive_response(sock.fd);
                SEPPIA_TEST_CHECK(resp.find("200 OK") != std::string::npos);
            }
            const int target_started = round + 1;
            test::send_all(sock.fd, slow_req);
            {
                std::unique_lock lk(mu);
                SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return slow_started.load(std::memory_order_acquire) >= target_started;
                }));
            }
            rst_close_socket(sock);
            {
                std::unique_lock lk(mu);
                SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] {
                    return slow_cancelled.load(std::memory_order_acquire) >= target_started;
                }));
            }
        }
        SEPPIA_TEST_EQ(slow_cancelled.load(std::memory_order_acquire), k_rounds);
        server.stop();
    }
}

void test_stale_start_sse_cleanup_and_pre_submit_sync_rst() {
    {
        struct CountingStream final : serve::SseStream {
            std::atomic<int> pump_calls{0};
            std::atomic<int> disconnect_calls{0};
            std::promise<void> disconnected;

            serve::PumpStatus pump(std::string&) override {
                pump_calls.fetch_add(1, std::memory_order_acq_rel);
                return serve::PumpStatus::eof_clean;
            }

            void on_disconnect() override {
                if (disconnect_calls.fetch_add(1, std::memory_order_acq_rel) == 0) {
                    disconnected.set_value();
                }
            }
        };

        struct StaleSseRoutes final : serve::HttpRoutes {
            std::mutex mu;
            serve::AsyncResponseHandle first_handle;
            std::shared_ptr<CountingStream> stale_stream = std::make_shared<CountingStream>();
            std::shared_ptr<std::atomic<uint8_t>> stale_stop_cancel =
                std::make_shared<std::atomic<uint8_t>>(0);
            std::shared_ptr<std::atomic<uint8_t>> active_stop_cancel =
                std::make_shared<std::atomic<uint8_t>>(0);
            std::promise<void> stop_hold_armed;

            bool is_fast(const serve::HttpRequest&) const noexcept override { return false; }
            serve::HttpResponse on_fast(const serve::HttpRequest&) override { return {}; }

            void on_async(serve::HttpRequest request, serve::AsyncResponseHandle handle) override {
                if (request.path == "/r1") {
                    {
                        std::lock_guard lock(mu);
                        first_handle = handle;
                    }
                    serve::HttpResponse response;
                    response.status = 200;
                    response.body = "r1";
                    handle.send(std::move(response));
                    return;
                }
                if (request.path == "/r2_stale_sse") {
                    serve::AsyncResponseHandle stale;
                    {
                        std::lock_guard lock(mu);
                        stale = first_handle;
                    }
                    stale.start_sse(stale_stream, {});
                    serve::HttpResponse response;
                    response.status = 200;
                    response.body = "real-r2";
                    handle.send(std::move(response));
                    return;
                }
                if (request.path == "/r2_hold_for_stop") {
                    serve::AsyncResponseHandle stale;
                    {
                        std::lock_guard lock(mu);
                        stale = first_handle;
                    }
                    handle.set_disconnect(serve::OnDisconnect{.cancel_reason = active_stop_cancel});
                    stale.set_disconnect(serve::OnDisconnect{.cancel_reason = stale_stop_cancel});
                    stop_hold_armed.set_value();
                    return;
                }
                serve::HttpResponse response;
                response.status = 404;
                handle.send(std::move(response));
            }
        };

        StaleSseRoutes routes;
        serve::AsyncServerOptions options;
        options.reactor_shards = 1;
        options.parse_threads = 2;
        serve::AsyncServer server(options, routes);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();

        {
            auto disconnected_future = routes.stale_stream->disconnected.get_future();
            test::OwnedSocket socket(test::connect_raw(server.port()));
            const std::string request1 =
                "POST /r1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(socket.fd, request1);
            const std::string response1 = recv_http_keepalive_response(socket.fd);
            SEPPIA_TEST_CHECK(response1.ends_with("\r\n\r\nr1"));

            const std::string request2 =
                "POST /r2_stale_sse HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(socket.fd, request2);
            const std::string response2 = recv_http_keepalive_response(socket.fd);
            SEPPIA_TEST_CHECK(response2.find("200 OK") != std::string::npos);
            SEPPIA_TEST_CHECK(response2.ends_with("\r\n\r\nreal-r2"));
            SEPPIA_TEST_CHECK(disconnected_future.wait_for(std::chrono::seconds(5)) ==
                              std::future_status::ready);
            SEPPIA_TEST_EQ(routes.stale_stream->disconnect_calls.load(std::memory_order_acquire),
                           1);
            SEPPIA_TEST_EQ(routes.stale_stream->pump_calls.load(std::memory_order_acquire), 0);
        }

        {
            auto hold_armed_future = routes.stop_hold_armed.get_future();
            test::OwnedSocket socket(test::connect_raw(server.port()));
            const std::string request1 =
                "POST /r1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(socket.fd, request1);
            const std::string response1 = recv_http_keepalive_response(socket.fd);
            SEPPIA_TEST_CHECK(response1.ends_with("\r\n\r\nr1"));

            const std::string request2 =
                "POST /r2_hold_for_stop HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            test::send_all(socket.fd, request2);
            SEPPIA_TEST_CHECK(hold_armed_future.wait_for(std::chrono::seconds(5)) ==
                              std::future_status::ready);
            server.stop();
            SEPPIA_TEST_EQ(routes.active_stop_cancel->load(std::memory_order_acquire),
                           static_cast<uint8_t>(CancelReason::client_disconnect));
            SEPPIA_TEST_EQ(routes.stale_stop_cancel->load(std::memory_order_acquire), uint8_t{0});
        }
    }

    {
        const text::ChatFormat fmt = test::make_qwen4_chat_format();
        const std::vector<int32_t> reply_tokens =
            fmt.tokenizer().encode("</think>\n\nok<|im_end|>", true);

        std::mutex blocker_mu;
        std::condition_variable blocker_cv;
        bool blocker_entered = false;
        bool release_blocker = false;
        std::atomic<int> queued_started{0};

        LatchEngine engine(
            "pre-submit-rst", 1,
            [&](const Prompt& prompt, int max_new_tokens, const Sampling&,
                std::span<const int32_t>,
                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                CancelToken) -> GenerateStats {
                if (max_new_tokens == 77) {
                    std::unique_lock lock(blocker_mu);
                    blocker_entered = true;
                    blocker_cv.notify_all();
                    blocker_cv.wait_for(lock, std::chrono::seconds(10),
                                        [&] { return release_blocker; });
                } else {
                    queued_started.fetch_add(1, std::memory_order_acq_rel);
                }
                (void)on_tokens(reply_tokens);
                GenerateStats stats{};
                stats.prompt_tokens = static_cast<int>(prompt.ids.size());
                stats.generated_tokens = static_cast<int>(reply_tokens.size());
                stats.finish = FinishReason::stop;
                return stats;
            });

        serve::ServerOptions options;
        options.model_id = "pre-submit-rst";
        options.max_queue = 64;
        options.http.reactor_shards = 1;
        options.http.parse_threads = 4;
        auto router = test::make_single_model_router(engine, fmt, options);
        serve::Server server(*router, options);
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        server.start();
        const int port = server.port();

        const auto acquired = router->acquire("pre-submit-rst");
        SEPPIA_TEST_CHECK(acquired.status.ok() && acquired.pin &&
                          acquired.pin->scheduler != nullptr);
        std::shared_ptr<engine::Scheduler> scheduler = acquired.pin->scheduler;

        std::atomic<int> blocker_status{0};
        std::thread blocker_client([&] {
            httplib::Client client("127.0.0.1", port);
            client.set_read_timeout(10, 0);
            const auto response = client.Post(
                "/v1/chat/completions",
                test::chat_req("pre-submit-rst", "hold", {{"stream", false}, {"max_tokens", 77}})
                    .dump(),
                "application/json");
            if (response) blocker_status.store(response->status, std::memory_order_release);
        });

        {
            std::unique_lock lock(blocker_mu);
            SEPPIA_TEST_CHECK(blocker_cv.wait_for(lock, std::chrono::seconds(5),
                                                  [&] { return blocker_entered; }));
        }

        const std::string body =
            test::chat_req("pre-submit-rst", "hi", {{"stream", false}, {"max_tokens", 16}}).dump();
        const std::string raw_request =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;

        constexpr int k_rst_threads = 4;
        constexpr int k_rst_rounds = 12;
        std::vector<std::thread> rst_clients;
        rst_clients.reserve(k_rst_threads);
        for (int thread_idx = 0; thread_idx < k_rst_threads; ++thread_idx) {
            rst_clients.emplace_back([&, thread_idx] {
                for (int round = 0; round < k_rst_rounds; ++round) {
                    test::OwnedSocket socket(test::connect_raw(port));
                    test::send_all(socket.fd, raw_request);
                    const int delay_us = ((thread_idx + round) % 4) * 50;
                    if (delay_us > 0) {
                        std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                    }
                    rst_close_socket(socket);
                }
            });
        }
        for (auto& client_thread : rst_clients) client_thread.join();

        const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < drain_deadline) {
            if (server.stats().active_connections == 1 && scheduler->stats().waiting == 0 &&
                scheduler->in_flight().size() == 1 && router->in_flight_requests().size() == 1) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        SEPPIA_TEST_EQ(server.stats().active_connections, 1);
        SEPPIA_TEST_EQ(scheduler->stats().waiting, 0);
        SEPPIA_TEST_EQ(scheduler->in_flight().size(), std::size_t{1});
        SEPPIA_TEST_EQ(router->in_flight_requests().size(), std::size_t{1});
        SEPPIA_TEST_EQ(queued_started.load(std::memory_order_acquire), 0);

        {
            std::lock_guard lock(blocker_mu);
            release_blocker = true;
        }
        blocker_cv.notify_all();
        blocker_client.join();
        SEPPIA_TEST_EQ(blocker_status.load(std::memory_order_acquire), 200);
        SEPPIA_TEST_CHECK(scheduler->in_flight().empty());
        SEPPIA_TEST_CHECK(router->in_flight_requests().empty());
        server.stop();
    }
}

int run_bench_server(int port, double token_delay_ms, int max_queue, int max_conns) {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    test::ContractConfig cfg;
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

    test::ContractEngine eng(std::move(cfg));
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
    server.start_drain(5.0);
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
        test_single_shard_stop_sequence_teardown_latch();
        test_job_session_parse_pool_saturation_and_thread_affinity();
        test_multi_shard_accept_flood_shutdown_zero_fd_leak();
        test_sse_rst_holds_lease_until_worker_exits_and_swap_pool_drain();
        test_f4d_reactor_half_close_compaction_exceptions_and_stop_order();
        test_f4d_abort_backpressure_keepalive_sync_drain_and_metrics();
        test_sse_no_lost_terminal_wake_between_record_stats_and_finish();
        test_rfc7230_lingering_close_mid_upload_rejection();
        test_sse_stream_16_thread_concurrent_cancel_disconnect();
        test_keepalive_stale_set_disconnect_and_sync_ordering();
        test_stale_start_sse_cleanup_and_pre_submit_sync_rst();
    });
}
