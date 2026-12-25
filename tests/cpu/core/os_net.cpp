#include "core/os.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

void test_invalid_socket_safety() {
    os::shutdown_socket_write(os::k_invalid_socket);
    os::close_socket(os::k_invalid_socket);
    os::set_tcp_options(os::k_invalid_socket);
    std::byte buf[8]{};
    bool would_block = false;
    SEPPIA_TEST_EQ(os::recv_nonblock(os::k_invalid_socket, buf, would_block), int64_t{-1});
    SEPPIA_TEST_EQ(os::send_nonblock(os::k_invalid_socket, buf, would_block), int64_t{-1});

    os::NetReactor reactor;
    SEPPIA_TEST_CHECK(!reactor.add(os::k_invalid_socket, 1, os::NetEventMask::readable));
    SEPPIA_TEST_CHECK(!reactor.modify(os::k_invalid_socket, 1, os::NetEventMask::readable));
    reactor.remove(os::k_invalid_socket);
}

void test_listen_and_tcp_options() {
    int port = 0;
    const os::SocketHandle lfd = os::listen_tcp("127.0.0.1", 0, 128, port);
    SEPPIA_TEST_CHECK(lfd != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(port > 0);
    os::set_tcp_options(lfd);

    int dup_port = 0;
    const os::SocketHandle dup = os::listen_tcp("127.0.0.1", port, 128, dup_port);
    SEPPIA_TEST_EQ(dup, os::k_invalid_socket);

    os::NetReactor reactor;
    SEPPIA_TEST_CHECK(reactor.add(lfd, 42, os::NetEventMask::readable));
    os::NetEvent evs[4]{};
    const int n = reactor.wait(evs, 10);
    SEPPIA_TEST_EQ(n, 0);
    reactor.remove(lfd);
    os::close_socket(lfd);
}

void test_reactor_wake_coalescing_16_threads() {
    os::NetReactor reactor;
    constexpr int k_wakers = 16;
    std::barrier gate(k_wakers + 1);
    std::atomic<bool> waiter_exited{false};

    std::thread waiter([&] {
        os::NetEvent evs[8]{};
        gate.arrive_and_wait();
        const int n = reactor.wait(evs, 5000);
        SEPPIA_TEST_CHECK(n >= 0);
        waiter_exited.store(true, std::memory_order_release);
    });

    std::vector<std::thread> wakers;
    wakers.reserve(k_wakers);
    for (int i = 0; i < k_wakers; ++i) {
        wakers.emplace_back([&] {
            gate.arrive_and_wait();
            for (int r = 0; r < 8; ++r) reactor.wake();
        });
    }
    for (auto& th : wakers) th.join();
    waiter.join();
    SEPPIA_TEST_CHECK(waiter_exited.load(std::memory_order_acquire));

    os::NetEvent evs[4]{};
    const int drained = reactor.wait(evs, 10);
    SEPPIA_TEST_EQ(drained, 0);

    reactor.wake();
    const auto t0 = std::chrono::steady_clock::now();
    const int after_prewake = reactor.wait(evs, 5000);
    const auto dt_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    SEPPIA_TEST_EQ(after_prewake, 0);
    SEPPIA_TEST_CHECK(dt_ms < 1000);
}

void test_signal_waiter_trigger_and_sigterm() {
    {
        os::SignalWaiter sw;
        SEPPIA_TEST_CHECK(!sw.is_signaled());
        SEPPIA_TEST_CHECK(!sw.wait(10));
        std::thread trig([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            sw.trigger();
        });
        SEPPIA_TEST_CHECK(sw.wait(5000));
        SEPPIA_TEST_CHECK(sw.is_signaled());
        trig.join();
    }
    {
        os::SignalWaiter sw;
        SEPPIA_TEST_CHECK(!sw.is_signaled());
        std::thread raiser([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            std::raise(SIGTERM);
        });
        SEPPIA_TEST_CHECK(sw.wait(5000));
        SEPPIA_TEST_CHECK(sw.is_signaled());
        raiser.join();
    }
    SEPPIA_TEST_CHECK(os::recommended_reactor_shards() >= 1);
    SEPPIA_TEST_CHECK(os::recommended_reactor_shards() <= 4);
}

void test_ipv6_format_and_bracketed_listen() {
    SEPPIA_TEST_EQ(os::format_http_host_port("127.0.0.1", 8080), std::string("127.0.0.1:8080"));
    SEPPIA_TEST_EQ(os::format_http_host_port("::1", 8080), std::string("[::1]:8080"));
    SEPPIA_TEST_EQ(os::format_http_host_port("[::1]", 8080), std::string("[::1]:8080"));
    SEPPIA_TEST_EQ(os::format_http_host_port("[::]", 8080), std::string("[::]:8080"));

    int port = 0;
    const os::SocketHandle lfd = os::listen_tcp("[::1]", 0, 16, port);
    if (lfd != os::k_invalid_socket) {
        SEPPIA_TEST_CHECK(port > 0);
        os::close_socket(lfd);
    }
}

void test_tls_renegotiate_cap_and_loopback_peer_verification() {
    os::detail::TlsRenegotiateBudget budget{};
    for (int i = 0; i < os::detail::k_max_tls_renegotiations_per_read; ++i) {
        SEPPIA_TEST_CHECK(budget.try_consume());
    }
    SEPPIA_TEST_CHECK(!budget.try_consume());

    int port = 0;
    const os::SocketHandle lfd = os::listen_tcp("127.0.0.1", 0, 8, port);
    SEPPIA_TEST_CHECK(lfd != os::k_invalid_socket && port > 0);

    const os::SocketHandle leg_writer =
        os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port), 2000);
    SEPPIA_TEST_CHECK(leg_writer != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(os::wait_socket(lfd, true, false, 2000));
    const os::SocketHandle leg_reader = os::accept_nonblock(lfd);
    SEPPIA_TEST_CHECK(leg_reader != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(os::detail::verify_loopback_peer_match(leg_reader, leg_writer));

    const os::SocketHandle foreign_writer =
        os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port), 2000);
    SEPPIA_TEST_CHECK(foreign_writer != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(os::wait_socket(lfd, true, false, 2000));
    const os::SocketHandle foreign_reader = os::accept_nonblock(lfd);
    SEPPIA_TEST_CHECK(foreign_reader != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(!os::detail::verify_loopback_peer_match(foreign_reader, leg_writer));
    SEPPIA_TEST_CHECK(!os::detail::verify_loopback_peer_match(leg_reader, foreign_writer));
    SEPPIA_TEST_CHECK(os::detail::verify_loopback_peer_match(foreign_reader, foreign_writer));

    os::close_socket(foreign_reader);
    os::close_socket(foreign_writer);
    os::close_socket(leg_reader);
    os::close_socket(leg_writer);
    os::close_socket(lfd);
}

void test_reactor_concurrent_wake_vs_poll_no_lost_wakeup() {
    os::NetReactor reactor;
    constexpr int k_rounds = 150;
    std::atomic<int> round_ready{0};
    std::atomic<int> round_done{0};
    std::atomic<bool> lost_wakeup{false};

    std::thread poller([&] {
        os::NetEvent evs[4]{};
        for (int r = 1; r <= k_rounds; ++r) {
            round_ready.store(r, std::memory_order_release);
            const auto t0 = std::chrono::steady_clock::now();
            const int n = reactor.wait(evs, 3000);
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
            if (n < 0 || dt_ms >= 2500) {
                lost_wakeup.store(true, std::memory_order_release);
                round_done.store(r, std::memory_order_release);
                break;
            }
            round_done.store(r, std::memory_order_release);
        }
    });

    std::thread waker([&] {
        for (int r = 1; r <= k_rounds; ++r) {
            while (round_ready.load(std::memory_order_acquire) < r) std::this_thread::yield();
            reactor.wake();
            if ((r & 1) == 0) reactor.wake();
            while (round_done.load(std::memory_order_acquire) < r) {
                if (lost_wakeup.load(std::memory_order_acquire)) return;
                std::this_thread::yield();
            }
        }
    });

    poller.join();
    waker.join();
    SEPPIA_TEST_CHECK(!lost_wakeup.load(std::memory_order_acquire));
}

void test_reactor_peer_close_signals_readable() {
    int port = 0;
    const os::SocketHandle lfd = os::listen_tcp("127.0.0.1", 0, 4, port);
    SEPPIA_TEST_CHECK(lfd != os::k_invalid_socket && port > 0);

    const os::SocketHandle client =
        os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port), 2000);
    SEPPIA_TEST_CHECK(client != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(os::wait_socket(lfd, true, false, 2000));
    const os::SocketHandle server = os::accept_nonblock(lfd);
    SEPPIA_TEST_CHECK(server != os::k_invalid_socket);

    os::NetReactor reactor;
    SEPPIA_TEST_CHECK(reactor.add(server, 77, os::NetEventMask::readable));
    os::close_socket(client);

    os::NetEvent evs[4]{};
    const int n = reactor.wait(evs, 2000);
    SEPPIA_TEST_EQ(n, 1);
    SEPPIA_TEST_EQ(evs[0].tag, uint64_t{77});
    SEPPIA_TEST_CHECK(os::has_mask(evs[0].mask, os::NetEventMask::readable));

    std::byte buf[16]{};
    bool would_block = false;
    const int64_t got = os::recv_nonblock(server, buf, would_block);
    SEPPIA_TEST_EQ(got, int64_t{0});
    SEPPIA_TEST_CHECK(!would_block);

    reactor.remove(server);
    os::close_socket(server);
    os::close_socket(lfd);
}

void test_shutdown_socket_write_delivers_clean_eof() {
    int port = 0;
    const os::SocketHandle lfd = os::listen_tcp("127.0.0.1", 0, 4, port);
    SEPPIA_TEST_CHECK(lfd != os::k_invalid_socket && port > 0);

    const os::SocketHandle client =
        os::connect_tcp_ip("127.0.0.1", static_cast<uint16_t>(port), 2000);
    SEPPIA_TEST_CHECK(client != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(os::wait_socket(lfd, true, false, 2000));
    const os::SocketHandle server = os::accept_nonblock(lfd);
    SEPPIA_TEST_CHECK(server != os::k_invalid_socket);

    const std::string reply = "HTTP/1.1 413 Payload Too Large\r\n\r\n";
    bool wb = false;
    SEPPIA_TEST_EQ(
        os::send_nonblock(
            server,
            std::span<const std::byte>(reinterpret_cast<const std::byte*>(reply.data()),
                                       reply.size()),
            wb),
        static_cast<int64_t>(reply.size()));
    os::shutdown_socket_write(server);

    std::string received;
    bool saw_eof = false;
    std::byte buf[64]{};
    for (;;) {
        bool rwb = false;
        const int64_t n = os::recv_nonblock(client, buf, rwb);
        if (n > 0) {
            received.append(reinterpret_cast<const char*>(buf), static_cast<std::size_t>(n));
        } else if (n == 0) {
            saw_eof = true;
            break;
        } else if (rwb && os::wait_socket(client, true, false, 2000)) {
            continue;
        } else {
            break;
        }
    }
    SEPPIA_TEST_EQ(received, reply);
    SEPPIA_TEST_CHECK(saw_eof);

    const std::string tail = "trailing";
    bool swb = false;
    SEPPIA_TEST_EQ(
        os::send_nonblock(
            client,
            std::span<const std::byte>(reinterpret_cast<const std::byte*>(tail.data()), tail.size()),
            swb),
        static_cast<int64_t>(tail.size()));
    SEPPIA_TEST_CHECK(os::wait_socket(server, true, false, 2000));
    bool drwb = false;
    SEPPIA_TEST_EQ(os::recv_nonblock(server, buf, drwb), static_cast<int64_t>(tail.size()));

    os::close_socket(client);
    os::close_socket(server);
    os::close_socket(lfd);
}

void test_signal_waiter_refcount_sighup_and_errno() {
    {
        auto sw1 = std::make_unique<os::SignalWaiter>();
        auto sw2 = std::make_unique<os::SignalWaiter>();
        SEPPIA_TEST_CHECK(!sw1->is_signaled());
        SEPPIA_TEST_CHECK(!sw2->is_signaled());
        sw1.reset();
        sw2->trigger();
        SEPPIA_TEST_CHECK(sw2->wait(1000));
        SEPPIA_TEST_CHECK(sw2->is_signaled());
        sw2.reset();

        os::SignalWaiter sw3;
        SEPPIA_TEST_CHECK(!sw3.is_signaled());
    }

#ifndef _WIN32
    {
        struct sigaction orig_int{};
        SEPPIA_TEST_EQ(::sigaction(SIGINT, nullptr, &orig_int), 0);
        {
            os::SignalWaiter sw;
            struct sigaction cur_int{};
            struct sigaction cur_term{};
            SEPPIA_TEST_EQ(::sigaction(SIGINT, nullptr, &cur_int), 0);
            SEPPIA_TEST_EQ(::sigaction(SIGTERM, nullptr, &cur_term), 0);
            SEPPIA_TEST_CHECK((cur_int.sa_flags & SA_RESTART) != 0);
            SEPPIA_TEST_CHECK((cur_term.sa_flags & SA_RESTART) != 0);

            struct sigaction cur_hup{};
            SEPPIA_TEST_EQ(::sigaction(SIGHUP, nullptr, &cur_hup), 0);
            if (cur_hup.sa_handler != SIG_IGN) {
                errno = ENOENT;
                SEPPIA_TEST_EQ(std::raise(SIGHUP), 0);
                SEPPIA_TEST_EQ(errno, ENOENT);
                SEPPIA_TEST_CHECK(sw.wait(1000));
                SEPPIA_TEST_CHECK(sw.is_signaled());
            }
        }
        struct sigaction after_int{};
        SEPPIA_TEST_EQ(::sigaction(SIGINT, nullptr, &after_int), 0);
        SEPPIA_TEST_EQ(after_int.sa_handler, orig_int.sa_handler);
    }

    {
        struct sigaction ign{};
        struct sigaction prev_hup{};
        ign.sa_handler = SIG_IGN;
        sigemptyset(&ign.sa_mask);
        SEPPIA_TEST_EQ(::sigaction(SIGHUP, &ign, &prev_hup), 0);
        {
            os::SignalWaiter sw;
            struct sigaction cur_hup{};
            SEPPIA_TEST_EQ(::sigaction(SIGHUP, nullptr, &cur_hup), 0);
            SEPPIA_TEST_EQ(cur_hup.sa_handler, SIG_IGN);
        }
        (void)::sigaction(SIGHUP, &prev_hup, nullptr);
    }
#endif
}

void test_env_concurrent_read_write_tsan() {
    constexpr const char* k_key = "SEPPIA_TEST_ENV_RACE_F4C";
    constexpr int k_threads = 4;
    std::barrier gate(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            for (int i = 0; i < 64; ++i) {
                if ((t & 1) == 0) {
                    const std::string val = "v" + std::to_string(t * 100 + i);
                    os::set_env(k_key, val.c_str());
                    if ((i & 7) == 0) os::unset_env(k_key);
                } else {
                    (void)os::has_env(k_key);
                    (void)os::env_var(k_key);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    os::unset_env(k_key);
}

void test_fs_atomic_replace_dir_lock_direct_writer_and_mapped_bounds() {
    seppia::test::TempDir tmp("core_os_f4c_fs");
    const auto final_path = tmp.child("state.bin");
    const auto tmp_path = os::unique_temp_path(final_path);

    {
        std::FILE* fp = os::open_file_write(tmp_path, true);
        SEPPIA_TEST_CHECK(fp != nullptr);
        const char msg[] = "atomic-payload-v1";
        SEPPIA_TEST_EQ(std::fwrite(msg, 1, sizeof(msg) - 1, fp), sizeof(msg) - 1);
        SEPPIA_TEST_EQ(std::fflush(fp), 0);
        os::sync_file(fp, tmp_path);
        SEPPIA_TEST_EQ(std::fclose(fp), 0);
        os::atomic_replace(tmp_path, final_path, false);
        SEPPIA_TEST_EQ(os::read_text(final_path), std::string("atomic-payload-v1"));
    }

    {
        os::DirLock lock1 = os::DirLock::lock_exclusive(tmp.path());
        SEPPIA_TEST_CHECK(lock1.is_locked());
        auto lock2 = os::DirLock::try_lock_exclusive(tmp.path());
        SEPPIA_TEST_CHECK(!lock2.has_value());
        lock1.unlock();
        auto lock3 = os::DirLock::try_lock_exclusive(tmp.path());
        SEPPIA_TEST_CHECK(lock3.has_value() && lock3->is_locked());
    }

    {
        const auto direct_path = tmp.child("direct.bin");
        constexpr std::size_t k_exact = 5000;
        std::vector<std::byte> payload(k_exact);
        for (std::size_t i = 0; i < k_exact; ++i) {
            payload[i] = static_cast<std::byte>((i * 31u + 7u) & 0xFFu);
        }
        {
            os::DirectWriter writer(direct_path, 8192);
            writer.write_at(0, payload.data(), payload.size());
            writer.truncate_and_close(k_exact);
        }
        os::MappedFile mf(direct_path);
        SEPPIA_TEST_EQ(mf.size(), k_exact);
        std::vector<std::byte> readback(k_exact);
        mf.read_cached(0, readback.data(), readback.size());
        SEPPIA_TEST_EQ(readback, payload);
        (void)mf.is_cached(0, k_exact);
        (void)mf.is_cached(4096, k_exact - 4096);
        std::byte tiny[8]{};
        SEPPIA_TEST_THROWS(mf.read_cached(k_exact, tiny, 1), std::out_of_range);
        SEPPIA_TEST_THROWS(mf.read_direct(k_exact, tiny, 4096), std::out_of_range);
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_os_net", [] {
        test_invalid_socket_safety();
        test_listen_and_tcp_options();
        test_reactor_wake_coalescing_16_threads();
        test_signal_waiter_trigger_and_sigterm();
        test_ipv6_format_and_bracketed_listen();
        test_tls_renegotiate_cap_and_loopback_peer_verification();
        test_reactor_concurrent_wake_vs_poll_no_lost_wakeup();
        test_reactor_peer_close_signals_readable();
        test_shutdown_socket_write_delivers_clean_eof();
        test_signal_waiter_refcount_sighup_and_errno();
        test_env_concurrent_read_write_tsan();
        test_fs_atomic_replace_dir_lock_direct_writer_and_mapped_bounds();
    });
}
