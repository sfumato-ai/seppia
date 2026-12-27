#pragma once

#include "core/admission.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/stream.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace seppia::cuda {

template <class Bell>
class Doorbell;

template <class Bell>
class [[nodiscard]] DoorbellScope {
  public:
    DoorbellScope() noexcept = default;
    ~DoorbellScope() noexcept { abort(); }

    DoorbellScope(const DoorbellScope&) = delete;
    DoorbellScope& operator=(const DoorbellScope&) = delete;

    DoorbellScope(DoorbellScope&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)) {}

    DoorbellScope& operator=(DoorbellScope&& other) noexcept {
        if (this != &other) {
            abort();
            owner_ = std::exchange(other.owner_, nullptr);
        }
        return *this;
    }

    void commit(const Event& completion_ev) {
        Doorbell<Bell>* const owner = std::exchange(owner_, nullptr);
        if (owner == nullptr) return;
        try {
            DeviceGuard guard(owner->device());
            sync_download(completion_ev);
        } catch (...) {
            owner->abort_and_wait_idle();
            throw;
        }
        owner->close_clean_and_check();
    }

    void commit_stream(Stream stream) {
        Doorbell<Bell>* const owner = std::exchange(owner_, nullptr);
        if (owner == nullptr) return;
        try {
            DeviceGuard guard(owner->device());
            sync_setup(stream);
        } catch (...) {
            owner->abort_and_wait_idle();
            throw;
        }
        owner->close_clean_and_check();
    }

    void abort() noexcept {
        if (Doorbell<Bell>* const owner = std::exchange(owner_, nullptr)) {
            owner->abort_and_wait_idle();
        }
    }

    explicit operator bool() const noexcept { return owner_ != nullptr; }

  private:
    friend class Doorbell<Bell>;
    explicit DoorbellScope(Doorbell<Bell>* owner) noexcept : owner_(owner) {}

    Doorbell<Bell>* owner_ = nullptr;
};

template <class Bell>
class Doorbell {
  public:
    static_assert(std::is_trivially_copyable_v<Bell>);

    Doorbell(int device_id, std::function<void(const Bell&)> on_ring)
        : device_id_(device_id), on_ring_(std::move(on_ring)) {
        SEPPIA_CHECK(static_cast<bool>(on_ring_), "cuda::Doorbell: on_ring callback required");
        DeviceGuard guard(device_id_);
        auto mapped = try_map(sizeof(Bell), os::host_pin_headroom_bytes());
        if (!mapped.has_value()) {
            throw admission::Exhausted(admission::Resource{admission::ResourceKind::pin},
                                       "cuda::Doorbell");
        }
        bell_mapped_ = std::move(*mapped);
        std::memset(bell_mapped_.data(), 0, sizeof(Bell));
        try {
            server_thread_ = std::thread([this]() noexcept { server_loop(); });
        } catch (...) {
            bell_mapped_.reset();
            throw;
        }
    }

    ~Doorbell() noexcept { stop(); }

    Doorbell(const Doorbell&) = delete;
    Doorbell& operator=(const Doorbell&) = delete;

    [[nodiscard]] DoorbellScope<Bell> open_window() {
        check_healthy();
        SEPPIA_CHECK(
            std::atomic_ref<uint32_t>(host_ptr()->abort).load(std::memory_order_acquire) == 0u,
            "cuda::Doorbell::open_window: doorbell aborted; call recover() first");
        {
            std::lock_guard lk(server_mu_);
            window_active_.store(true, std::memory_order_release);
        }
        server_cv_.notify_one();
        return DoorbellScope<Bell>(this);
    }

    void abort() noexcept {
        if (bell_mapped_) {
            std::atomic_ref<uint32_t>(host_ptr()->abort).store(1u, std::memory_order_release);
            // System-wide seq_cst fence ensures PCIe doorbell visibility before sleeping server.
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        window_active_.store(false, std::memory_order_release);
    }

    void wait_idle() noexcept {
        std::unique_lock lk(server_mu_);
        server_idle_cv_.wait(lk, [this]() noexcept { return !server_in_window_; });
    }

    void abort_and_wait_idle() noexcept {
        abort();
        wait_idle();
    }

    void recover(Stream compute_stream) {
        abort();
        NothrowDeviceGuard dev_guard(device_id_);
        if (device_id_ < 0 || dev_guard.ok()) {
            drain_teardown(compute_stream);
        }
        wait_idle();

        {
            std::lock_guard lk(err_mu_);
            server_err_ = nullptr;
        }

        Bell* const bell = host_ptr();
        std::atomic_ref<uint32_t>(bell->ring_ticket).store(0u, std::memory_order_relaxed);
        bell->meta = 0u;
        std::atomic_ref<uint32_t>(bell->done_ticket).store(0u, std::memory_order_relaxed);
        std::atomic_ref<uint32_t>(bell->abort).store(0u, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        last_served_ticket_.store(0u, std::memory_order_release);

        const cudaError_t sticky = cudaPeekAtLastError();
        if (is_fatal_error(sticky)) {
            CUDA_CHECK(sticky);
        }
        clear_nonfatal_error();
        const cudaError_t probe = cudaStreamQuery(compute_stream);
        if (probe != cudaSuccess && probe != cudaErrorNotReady) {
            if (is_fatal_error(probe)) {
                CUDA_CHECK(probe);
            }
            clear_nonfatal_error();
        }
    }

    void check_healthy() const {
        std::lock_guard lk(err_mu_);
        if (server_err_) std::rethrow_exception(server_err_);
    }

    void record_error(std::exception_ptr err) noexcept {
        std::lock_guard lk(err_mu_);
        if (!server_err_) server_err_ = std::move(err);
    }

    void stop() noexcept {
        abort();
        stop_server_.store(true, std::memory_order_release);
        {
            std::lock_guard lk(server_mu_);
        }
        server_cv_.notify_all();
        if (server_thread_.joinable()) server_thread_.join();
        NothrowDeviceGuard guard(device_id_);
        bell_mapped_.reset();
    }

    Bell* host_ptr() noexcept { return reinterpret_cast<Bell*>(bell_mapped_.data()); }
    const Bell* host_ptr() const noexcept {
        return reinterpret_cast<const Bell*>(bell_mapped_.data());
    }
    Bell* device_ptr() const noexcept {
        return reinterpret_cast<Bell*>(bell_mapped_.device_ptr());
    }
    int device() const noexcept { return device_id_; }
    bool is_window_active() const noexcept {  // dead-wiring-ok: test-hook
        return window_active_.load(std::memory_order_acquire);
    }

  private:
    friend class DoorbellScope<Bell>;

    void close_clean_and_check() {
        window_active_.store(false, std::memory_order_release);
        wait_idle();
        check_healthy();
    }

    void server_loop() noexcept {
        Bell* const bell = host_ptr();
        std::atomic_ref<uint32_t> ring_ticket(bell->ring_ticket);
        std::atomic_ref<uint32_t> done_ticket(bell->done_ticket);
        std::atomic_ref<uint32_t> abort_flag(bell->abort);

        while (true) {
            {
                std::unique_lock lk(server_mu_);
                server_in_window_ = false;
                server_idle_cv_.notify_all();
                server_cv_.wait(lk, [this]() noexcept {
                    return stop_server_.load(std::memory_order_acquire) ||
                           window_active_.load(std::memory_order_acquire);
                });
                if (stop_server_.load(std::memory_order_acquire)) break;
                server_in_window_ = true;
            }

            while (window_active_.load(std::memory_order_acquire) &&
                   !stop_server_.load(std::memory_order_acquire)) {
                if (abort_flag.load(std::memory_order_acquire) != 0u) {
                    os::cpu_relax();
                    continue;
                }
                const uint32_t ticket = ring_ticket.load(std::memory_order_acquire);
                const uint32_t prev = last_served_ticket_.load(std::memory_order_relaxed);
                if (ticket == 0u || ticket == prev) {
                    os::cpu_relax();
                    continue;
                }
                try {
                    on_ring_(*bell);
                    last_served_ticket_.store(ticket, std::memory_order_relaxed);
                    done_ticket.store(ticket, std::memory_order_release);
                } catch (...) {
                    record_error(std::current_exception());
                    abort_flag.store(1u, std::memory_order_release);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    window_active_.store(false, std::memory_order_release);
                    break;
                }
            }
        }
    }

    int device_id_ = -1;
    std::function<void(const Bell&)> on_ring_;
    MappedHost bell_mapped_;
    std::mutex server_mu_;
    std::condition_variable server_cv_;
    std::condition_variable server_idle_cv_;
    bool server_in_window_ = false;
    std::atomic<bool> window_active_{false};
    std::atomic<bool> stop_server_{false};
    std::atomic<uint32_t> last_served_ticket_{0};
    mutable std::mutex err_mu_;
    std::exception_ptr server_err_;
    std::thread server_thread_;
};

}  // namespace seppia::cuda
