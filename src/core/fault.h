#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

#ifndef SEPPIA_ENABLE_FAULT_INJECTION
#error "Target including core/fault.h must define SEPPIA_ENABLE_FAULT_INJECTION (0 or 1)"
#endif

namespace seppia::fault {

inline constexpr bool k_enabled = (SEPPIA_ENABLE_FAULT_INJECTION != 0);

enum class Kind : uint8_t {
    recoverable = 0,
    fatal = 1,
};

enum class Point : uint8_t {
    vram_oom = 0,
    host_pin_oom = 1,
    disk_enospc = 2,
    disk_eio = 3,
    disk_torn_write = 4,
    disk_eacces_unlink = 5,
    dma_stream_throw = 6,
    http_midstream_rst = 7,
    lora_load_oom = 8,
    clock_jump = 9,
    cuda_device_lost = 10,
    cuda_watchdog_timeout = 11,
};

inline constexpr std::size_t k_point_count = 12;
static_assert(k_point_count <= 64);

inline constexpr std::array<std::pair<std::string_view, Point>, k_point_count> k_point_names = {{
    {"vram_oom", Point::vram_oom},
    {"host_pin_oom", Point::host_pin_oom},
    {"disk_enospc", Point::disk_enospc},
    {"disk_eio", Point::disk_eio},
    {"disk_torn_write", Point::disk_torn_write},
    {"disk_eacces_unlink", Point::disk_eacces_unlink},
    {"dma_stream_throw", Point::dma_stream_throw},
    {"http_midstream_rst", Point::http_midstream_rst},
    {"lora_load_oom", Point::lora_load_oom},
    {"clock_jump", Point::clock_jump},
    {"cuda_device_lost", Point::cuda_device_lost},
    {"cuda_watchdog_timeout", Point::cuda_watchdog_timeout},
}};

constexpr Kind kind_of(Point point) noexcept {
    switch (point) {
        case Point::vram_oom:
        case Point::host_pin_oom:
        case Point::disk_enospc:
        case Point::disk_eio:
        case Point::disk_torn_write:
        case Point::disk_eacces_unlink:
        case Point::dma_stream_throw:
        case Point::http_midstream_rst:
        case Point::lora_load_oom:
        case Point::clock_jump:
            return Kind::recoverable;
        case Point::cuda_device_lost:
        case Point::cuda_watchdog_timeout:
            return Kind::fatal;
    }
    return Kind::fatal;
}

constexpr std::string_view name_of(Point point) noexcept {
    const auto idx = static_cast<std::size_t>(point);
    return idx < k_point_names.size() ? k_point_names[idx].first : std::string_view{};
}

constexpr uint64_t point_bit(Point point) noexcept {
    return uint64_t{1} << static_cast<uint8_t>(point);
}

struct Rule {
    Point point = Point::vram_oom;
    uint64_t trigger_after_hits = 0;
    uint64_t max_triggers = 0;
    std::size_t byte_limit = 0;
    int64_t param = 0;
    bool thread_local_only = false;
};

struct Stats {
    uint64_t hits = 0;
    uint64_t triggers = 0;
};

#ifndef __CUDA_ARCH__

namespace detail {

extern std::atomic<uint64_t> g_active_mask;

bool eval_slow(Point point, std::size_t bytes, int64_t* out_param) noexcept;
uint64_t install_rule(const Rule& rule) noexcept;
void uninstall_rule(Point point, uint64_t token) noexcept;
Stats point_stats(Point point) noexcept;

}  // namespace detail

inline bool should_fail(Point point, std::size_t bytes = 0,
                        int64_t* out_param = nullptr) noexcept {
    if constexpr (!k_enabled) {
        (void)point;
        (void)bytes;
        (void)out_param;
        return false;
    } else {
        if ((detail::g_active_mask.load(std::memory_order_acquire) & point_bit(point)) == 0) {
            return false;
        }
        return detail::eval_slow(point, bytes, out_param);
    }
}

inline Stats stats(Point point) noexcept {
    if constexpr (!k_enabled) {
        (void)point;
        return {};
    } else {
        return detail::point_stats(point);
    }
}

class Scope {
  public:
    Scope() noexcept = default;
    explicit Scope(const Rule& rule) noexcept : point_(rule.point) {
        if constexpr (k_enabled) {
            token_ = detail::install_rule(rule);
        }
    }
    explicit Scope(Point point, bool thread_local_only = false) noexcept
        : Scope(Rule{.point = point, .thread_local_only = thread_local_only}) {}

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    Scope(Scope&& other) noexcept
        : point_(other.point_), token_(std::exchange(other.token_, 0)) {}

    Scope& operator=(Scope&& other) noexcept {
        if (this != &other) {
            reset();
            point_ = other.point_;
            token_ = std::exchange(other.token_, 0);
        }
        return *this;
    }

    ~Scope() noexcept { reset(); }

    void reset() noexcept {
        if constexpr (k_enabled) {
            if (token_ != 0) {
                detail::uninstall_rule(point_, token_);
                token_ = 0;
            }
        }
    }

    bool is_active() const noexcept { return token_ != 0; }

  private:
    Point point_ = Point::vram_oom;
    uint64_t token_ = 0;
};

#endif

}  // namespace seppia::fault
