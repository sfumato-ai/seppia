#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#ifndef SEPPIA_NO_VERSION_INCLUDE
#include "seppia/version.h"
#endif

struct CUstream_st;
struct CUevent_st;

namespace seppia {

inline constexpr int32_t k_no_lora = -1;

using Stream = CUstream_st*;
using Event = CUevent_st*;

struct alignas(2) Bf16 {
    uint16_t bits = 0;
};
static_assert(sizeof(Bf16) == 2 && alignof(Bf16) == 2 && std::is_trivially_copyable_v<Bf16>);

struct alignas(2) F16 {
    uint16_t bits = 0;
};
static_assert(sizeof(F16) == 2 && alignof(F16) == 2 && std::is_trivially_copyable_v<F16>);

struct alignas(8) Float2 {
    float x = 0.0f;
    float y = 0.0f;
};
static_assert(sizeof(Float2) == 8 && alignof(Float2) == 8 && std::is_trivially_copyable_v<Float2>);

enum class Activation : uint8_t {
    none = 0,
    swiglu,
    gelu_tanh,
    gelu_exact,
    silu,
    squared_relu_tanh,
    swiglu7,
};

inline constexpr auto k_activation_names =
    std::to_array<std::pair<std::string_view, Activation>>({
        {"none", Activation::none},
        {"swiglu", Activation::swiglu},
        {"gelu_tanh", Activation::gelu_tanh},
        {"gelu_exact", Activation::gelu_exact},
        {"silu", Activation::silu},
        {"squared_relu_tanh", Activation::squared_relu_tanh},
        {"swiglu7", Activation::swiglu7},
    });
inline constexpr std::size_t k_activation_count = k_activation_names.size();
static_assert(k_activation_count == 7);
static_assert(static_cast<std::size_t>(Activation::swiglu7) + 1 == k_activation_count);

struct HostMemInfo {
    std::size_t total_bytes = 0;
    std::size_t available_bytes = 0;
    std::size_t commit_available_bytes = 0;
    std::size_t reclaimable_ws_bytes = 0;

    constexpr std::size_t effective_available_bytes() const noexcept {
        return total_bytes > 0 ? (std::min)(available_bytes, commit_available_bytes) : std::size_t{0};
    }
};

static_assert(std::is_trivially_copyable_v<HostMemInfo>);

constexpr std::size_t default_host_pin_limit_bytes(std::size_t total_bytes,
                                                   bool is_wddm_host) noexcept {
    if (total_bytes == 0) return 0;
    constexpr std::size_t k_os_reserve_bytes = std::size_t{4} << 30;
    if (is_wddm_host) {
        constexpr std::size_t k_wddm_pool_min_total_bytes = std::size_t{8} << 30;
        if (total_bytes >= k_wddm_pool_min_total_bytes) {
            const std::size_t pool_reserve =
                std::clamp(total_bytes / 16, std::size_t{1} << 30, std::size_t{2} << 30);
            const std::size_t half = total_bytes / 2;
            return half > pool_reserve ? half - pool_reserve : std::size_t{0};
        }
        const std::size_t frac_bytes = total_bytes / 2;
        return total_bytes > k_os_reserve_bytes
                   ? (std::min)(frac_bytes, total_bytes - k_os_reserve_bytes)
                   : frac_bytes;
    }
    const std::size_t frac_bytes =
        total_bytes > k_os_reserve_bytes
            ? ((total_bytes / 4) * 3 + ((total_bytes % 4) * 3) / 4)
            : (total_bytes / 2);
    return total_bytes > k_os_reserve_bytes ? (std::min)(frac_bytes, total_bytes - k_os_reserve_bytes)
                                            : frac_bytes;
}

template <class Ptr>
struct BasicDeviceSpan {
    Ptr ptr = nullptr;
    std::size_t row_bytes = 0;
    std::size_t stride_bytes = 0;
    std::size_t rows = 0;

    constexpr std::size_t effective_stride_bytes() const noexcept {
        return stride_bytes == 0 ? row_bytes : stride_bytes;
    }

    constexpr std::size_t packed_bytes() const noexcept { return row_bytes * rows; }

    template <class OtherPtr>
        requires(std::is_same_v<Ptr, const void*> && std::is_same_v<OtherPtr, void*>)
    constexpr BasicDeviceSpan(BasicDeviceSpan<OtherPtr> other) noexcept
        : ptr(other.ptr),
          row_bytes(other.row_bytes),
          stride_bytes(other.stride_bytes),
          rows(other.rows) {}

    constexpr BasicDeviceSpan() noexcept = default;
    constexpr BasicDeviceSpan(Ptr p, std::size_t rb, std::size_t sb = 0, std::size_t r = 1) noexcept
        : ptr(p), row_bytes(rb), stride_bytes(sb), rows(r) {}
};

using DeviceSpan = BasicDeviceSpan<void*>;
using ConstDeviceSpan = BasicDeviceSpan<const void*>;

static_assert(std::is_trivially_copyable_v<DeviceSpan>);
static_assert(std::is_trivially_copyable_v<ConstDeviceSpan>);

template <class Enum, std::size_t N>
constexpr std::string_view lookup_name(
    const std::array<std::pair<std::string_view, Enum>, N>& table, Enum val) noexcept {
    for (const auto& [name, entry] : table) {
        if (entry == val) return name;
    }
    return "unknown";
}

template <class Enum, std::size_t N>
constexpr std::optional<Enum> lookup_value(
    const std::array<std::pair<std::string_view, Enum>, N>& table, std::string_view key) noexcept {
    for (const auto& [name, entry] : table) {
        if (name == key) return entry;
    }
    return std::nullopt;
}

constexpr std::string_view name_of(Activation act) noexcept {
    return lookup_name(k_activation_names, act);
}

constexpr std::optional<Activation> parse_activation(std::string_view s) noexcept {
    return lookup_value(k_activation_names, s);
}

enum class PleIoPreference : uint8_t {
    auto_pick,
    direct,
    mmap,
    ram,
};

inline constexpr auto k_ple_io_names =
    std::to_array<std::pair<std::string_view, PleIoPreference>>({
        {"auto", PleIoPreference::auto_pick},
        {"direct", PleIoPreference::direct},
        {"mmap", PleIoPreference::mmap},
        {"ram", PleIoPreference::ram},
    });

constexpr std::string_view name_of(PleIoPreference p) noexcept {
    return lookup_name(k_ple_io_names, p);
}

enum class SpillMode : uint8_t {
    auto_pick = 0,
    hybrid = 1,
    gpu = 2,
};

inline constexpr auto k_spill_mode_names =
    std::to_array<std::pair<std::string_view, SpillMode>>({
        {"auto", SpillMode::auto_pick},
        {"hybrid", SpillMode::hybrid},
        {"gpu", SpillMode::gpu},
    });

constexpr std::string_view name_of(SpillMode m) noexcept {
    return lookup_name(k_spill_mode_names, m);
}

constexpr std::optional<SpillMode> parse_spill_mode(std::string_view s) noexcept {
    return lookup_value(k_spill_mode_names, s);
}

enum class CancelReason : uint8_t {
    none = 0,
    stop_sequence,
    client_disconnect,
    admin_cancel,
    timeout,
    shutdown,
};

inline constexpr auto k_cancel_reason_names =
    std::to_array<std::pair<std::string_view, CancelReason>>({
        {"none", CancelReason::none},
        {"stop_sequence", CancelReason::stop_sequence},
        {"client_disconnect", CancelReason::client_disconnect},
        {"admin", CancelReason::admin_cancel},
        {"timeout", CancelReason::timeout},
        {"shutdown", CancelReason::shutdown},
    });

constexpr std::string_view name_of(CancelReason r) noexcept {
    return lookup_name(k_cancel_reason_names, r);
}

struct CancelToken {
    const std::atomic<uint8_t>* reason = nullptr;
    const std::atomic<uint8_t>* secondary = nullptr;

    static void request(std::atomic<uint8_t>& state, CancelReason next) noexcept {
        if (next == CancelReason::none) return;
        const uint8_t desired = static_cast<uint8_t>(next);
        uint8_t expected = state.load(std::memory_order_acquire);
        for (;;) {
            const auto cur = static_cast<CancelReason>(expected);
            if (cur == CancelReason::shutdown) return;
            if (cur != CancelReason::none && next != CancelReason::shutdown) return;
            if (state.compare_exchange_weak(expected, desired, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
                return;
            }
        }
    }

    bool has_source() const noexcept { return reason != nullptr || secondary != nullptr; }

    CancelReason cancel_reason() const noexcept {
        const auto primary =
            reason != nullptr
                ? static_cast<CancelReason>(reason->load(std::memory_order_acquire))
                : CancelReason::none;
        const auto alt =
            secondary != nullptr
                ? static_cast<CancelReason>(secondary->load(std::memory_order_acquire))
                : CancelReason::none;
        if (primary == CancelReason::shutdown || alt == CancelReason::shutdown) {
            return CancelReason::shutdown;
        }
        return primary != CancelReason::none ? primary : alt;
    }

    bool is_requested() const noexcept { return cancel_reason() != CancelReason::none; }

    bool is_stop_sequence() const noexcept {
        return cancel_reason() == CancelReason::stop_sequence;
    }
};
static_assert(std::is_trivially_copyable_v<CancelToken>);


class DeviceError : public std::runtime_error {
  public:
    DeviceError(int code, bool fatal, const std::string& message)
        : std::runtime_error(message), code_(code), fatal_(fatal) {}

    int code() const noexcept { return code_; }
    bool is_fatal() const noexcept { return fatal_; }

  private:
    int code_ = 0;
    bool fatal_ = false;
};

}  // namespace seppia
