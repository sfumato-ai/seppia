#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace seppia::models::qwen4 {

struct MtpWindow {
    int max_ctx = 0;
    int pos_base = 0;

    int cell_of(int abs_pos) const noexcept { return abs_pos - pos_base; }

    bool contains(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return c >= 0 && c < max_ctx;
    }

    int remaining_from(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return (c >= 0 && c < max_ctx) ? (max_ctx - c) : 0;
    }

    void reset() noexcept { pos_base = 0; }

    int reanchor_for_prompt(int start_token_pos, int count) noexcept {
        if (max_ctx <= 0 || count <= 0) return 0;
        const int end_pos = start_token_pos + count - 1;
        if (start_token_pos >= pos_base && end_pos < pos_base + max_ctx) return 0;
        if (count <= max_ctx) {
            pos_base = std::max(0, start_token_pos);
            return 0;
        }
        const int keep = std::max(1, max_ctx / 2);
        const int skip = count - keep;
        pos_base = std::max(0, start_token_pos + skip);
        return skip;
    }

    void reanchor_at(int abs_pos) noexcept { pos_base = std::max(0, abs_pos); }

    std::array<int32_t, 2> encode_meta(int pending_hc_pos) const noexcept {
        return {pending_hc_pos, pos_base};
    }

    bool can_adopt_meta(std::span<const int32_t> meta) const noexcept {
        if (max_ctx <= 0) return false;
        if (meta.size() == 1) {
            return meta[0] >= -1 && meta[0] < max_ctx;
        }
        if (meta.size() == 2) {
            const int pos = meta[0];
            const int base = meta[1];
            if (base < 0) return false;
            if (pos == -1) return base == 0;
            return pos >= base && (pos - base) < max_ctx;
        }
        return false;
    }

    bool decode_meta(std::span<const int32_t> meta, int& out_pos, int& out_base) const noexcept {
        if (!can_adopt_meta(meta)) return false;
        out_pos = meta[0];
        out_base = (meta.size() == 2) ? meta[1] : 0;
        return true;
    }
};

constexpr std::array<int, 6> mtp_kv_scratch_probe_tokens(int chunk_cap) noexcept {
    return {
        chunk_cap,
        chunk_cap > 63 ? 63 : 0,
        chunk_cap > 17 ? 17 : 0,
        chunk_cap > 16 ? 16 : 0,
        chunk_cap > 15 ? 15 : 0,
        chunk_cap > 8 ? 8 : 0,
    };
}

}
