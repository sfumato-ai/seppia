#include "serve/trace.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <span>

namespace seppia::serve {
namespace {

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
}

bool parse_hex_bytes(std::string_view sv, std::span<uint8_t> out) noexcept {
    if (sv.size() != out.size() * 2) return false;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const int hi = hex_nibble(sv[i * 2]);
        const int lo = hex_nibble(sv[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool all_zero(std::span<const uint8_t> bytes) noexcept {
    return std::all_of(bytes.begin(), bytes.end(), [](uint8_t b) { return b == 0; });
}

void fill_nonzero_random(std::span<uint8_t> out) {
    const std::span<std::byte> raw(reinterpret_cast<std::byte*>(out.data()), out.size());
    do {
        os::random_bytes(raw);
    } while (all_zero(out));
}

std::string to_hex(std::span<const uint8_t> bytes) {
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const uint8_t b : bytes) {
        out.push_back(k_hex[(b >> 4) & 0x0Fu]);
        out.push_back(k_hex[b & 0x0Fu]);
    }
    return out;
}

}  // namespace

Trace parse_traceparent(std::string_view header) {
    Trace trace{};
    const std::string_view trimmed = parse::trim_ascii(header);
    bool ok = false;
    if (trimmed.size() >= 55 && trimmed[2] == '-' && trimmed[35] == '-' && trimmed[52] == '-') {
        uint8_t version = 0;
        uint8_t flags = 0;
        const bool len_ok = (trimmed.size() == 55) || (trimmed.size() > 55 && trimmed[55] == '-');
        if (len_ok && parse_hex_bytes(trimmed.substr(0, 2), std::span<uint8_t>(&version, 1)) &&
            version != 0xFFu && (version != 0x00u || trimmed.size() == 55) &&
            parse_hex_bytes(trimmed.substr(3, 32), trace.trace_id) &&
            parse_hex_bytes(trimmed.substr(36, 16), trace.parent_span_id) &&
            parse_hex_bytes(trimmed.substr(53, 2), std::span<uint8_t>(&flags, 1)) &&
            !all_zero(trace.trace_id) && !all_zero(trace.parent_span_id)) {
            trace.trace_flags = flags;
            trace.from_header = true;
            ok = true;
        }
    }
    if (!ok) {
        trace = Trace{};
        fill_nonzero_random(trace.trace_id);
        trace.trace_flags = 0x01;
        trace.from_header = false;
    }
    fill_nonzero_random(trace.span_id);
    return trace;
}

std::string trace_id_hex(const Trace& trace) { return to_hex(trace.trace_id); }

std::string span_id_hex(const Trace& trace) { return to_hex(trace.span_id); }

std::string format_traceparent(const Trace& trace) {
    const uint8_t flags_arr[1] = {trace.trace_flags};
    std::string out;
    out.reserve(55);
    out += "00-";
    out += to_hex(trace.trace_id);
    out += '-';
    out += to_hex(trace.span_id);
    out += '-';
    out += to_hex(flags_arr);
    return out;
}

}  // namespace seppia::serve
