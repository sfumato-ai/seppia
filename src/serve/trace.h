#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace seppia::serve {

struct Trace {
    std::array<uint8_t, 16> trace_id{};
    std::array<uint8_t, 8> span_id{};
    std::array<uint8_t, 8> parent_span_id{};
    uint8_t trace_flags = 0x01;
    bool from_header = false;
};

static_assert(std::is_trivially_copyable_v<Trace>);

Trace parse_traceparent(std::string_view header);
std::string format_traceparent(const Trace& trace);
std::string trace_id_hex(const Trace& trace);
std::string span_id_hex(const Trace& trace);

}  // namespace seppia::serve
