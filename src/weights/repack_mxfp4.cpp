#include "weights/repack_mxfp4.h"

#include "core/check.h"
#include "core/checked.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace seppia::weights {
namespace {

inline constexpr int k_mxfp4_qk = 32;
inline constexpr std::size_t k_mxfp4_block_bytes = 17;
inline constexpr int k_max_repack_threads = 32;

}  // namespace

void repack_mxfp4_even_odd_to_split_half(const uint8_t* raw_u8, const uint8_t* scale_e8m0,
                                         void* dst_blocks, int rows, int cols) {
    if (raw_u8 == nullptr || scale_e8m0 == nullptr || dst_blocks == nullptr || rows <= 0 ||
        cols <= 0 || (cols % k_mxfp4_qk) != 0) {
        throw std::invalid_argument("weights::repack_mxfp4_even_odd_to_split_half: invalid args");
    }
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_mxfp4_qk);
    const std::size_t total_blocks =
        checked::mul(static_cast<std::size_t>(rows), blocks_per_row);
    (void)checked::mul(total_blocks, k_mxfp4_block_bytes);

    auto* out = static_cast<uint8_t*>(dst_blocks);
    for (std::size_t blk = 0; blk < total_blocks; ++blk) {
        const uint8_t* const in = raw_u8 + blk * 16u;
        uint8_t* const dst = out + blk * k_mxfp4_block_bytes;
        dst[0] = scale_e8m0[blk];
        uint8_t* const qs = dst + 1;
        for (int m = 0; m < 8; ++m) {
            const uint8_t lo_pair = in[m];
            const uint8_t hi_pair = in[8 + m];
            qs[2 * m] = static_cast<uint8_t>((lo_pair & 0x0Fu) | ((hi_pair & 0x0Fu) << 4));
            qs[2 * m + 1] = static_cast<uint8_t>((lo_pair >> 4) | (hi_pair & 0xF0u));
        }
    }
}

void repack_mxfp4_hf_to_ggml(std::span<const uint8_t> hf_codes, std::span<const uint8_t> hf_scales,
                             std::span<uint8_t> ggml_blocks, int rows, int cols) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_mxfp4_qk) == 0,
                 "weights::repack_mxfp4_hf_to_ggml: cols must be positive multiple of 32");
    const std::size_t total_blocks =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / k_mxfp4_qk);
    SEPPIA_CHECK(hf_codes.size() >= total_blocks * 16u,
                 "weights::repack_mxfp4_hf_to_ggml: hf_codes too small");
    SEPPIA_CHECK(hf_scales.size() >= total_blocks,
                 "weights::repack_mxfp4_hf_to_ggml: hf_scales too small");
    SEPPIA_CHECK(ggml_blocks.size() >= total_blocks * k_mxfp4_block_bytes,
                 "weights::repack_mxfp4_hf_to_ggml: ggml_blocks too small");
    repack_mxfp4_even_odd_to_split_half(hf_codes.data(), hf_scales.data(), ggml_blocks.data(), rows,
                                        cols);
}

void repack_mxfp4_row_to_col_g32(const uint8_t* src_row_major, uint8_t* dst_col_g32, int hidden,
                                 int inter) {
    SEPPIA_CHECK(src_row_major != nullptr && dst_col_g32 != nullptr && hidden > 0 && inter > 0 &&
                     (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "weights::repack_mxfp4_row_to_col_g32: invalid dimensions or null pointer");
    const int n_groups = inter / k_mxfp4_qk;
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* const dst_sc = dst_col_g32 + static_cast<std::size_t>(g) * group_bytes;
        uint8_t* const dst_cols = dst_sc + hidden;
        for (int j = 0; j < half_d; ++j) {
            const int d0 = 2 * j;
            const int d1 = d0 + 1;
            const uint8_t* const blk0 =
                src_row_major +
                (static_cast<std::size_t>(d0) * static_cast<std::size_t>(n_groups) +
                 static_cast<std::size_t>(g)) *
                    k_mxfp4_block_bytes;
            const uint8_t* const blk1 =
                src_row_major +
                (static_cast<std::size_t>(d1) * static_cast<std::size_t>(n_groups) +
                 static_cast<std::size_t>(g)) *
                    k_mxfp4_block_bytes;
            dst_sc[d0] = blk0[0];
            dst_sc[d1] = blk1[0];
            const uint8_t* const qs0 = blk0 + 1;
            const uint8_t* const qs1 = blk1 + 1;
            for (int m = 0; m < 16; ++m) {
                dst_cols[static_cast<std::size_t>(m) * half_d + j] =
                    static_cast<uint8_t>((qs0[m] & 0x0Fu) | ((qs1[m] & 0x0Fu) << 4));
                dst_cols[static_cast<std::size_t>(16 + m) * half_d + j] =
                    static_cast<uint8_t>((qs0[m] >> 4) | (qs1[m] & 0xF0u));
            }
        }
    }
}

void repack_mxfp4_even_odd_to_col_g32(const uint8_t* raw_u8, const uint8_t* raw_sc,
                                      uint8_t* dst_col_g32, int hidden, int inter) {
    SEPPIA_CHECK(raw_u8 != nullptr && raw_sc != nullptr && dst_col_g32 != nullptr && hidden > 0 &&
                     inter > 0 && (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "weights::repack_mxfp4_even_odd_to_col_g32: invalid dimensions or null pointer");
    const int n_groups = inter / k_mxfp4_qk;
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* const dst_sc = dst_col_g32 + static_cast<std::size_t>(g) * group_bytes;
        uint8_t* const dst_cols = dst_sc + hidden;
        for (int j = 0; j < half_d; ++j) {
            const int d0 = 2 * j;
            const int d1 = d0 + 1;
            const std::size_t idx0 =
                static_cast<std::size_t>(d0) * static_cast<std::size_t>(n_groups) +
                static_cast<std::size_t>(g);
            const std::size_t idx1 =
                static_cast<std::size_t>(d1) * static_cast<std::size_t>(n_groups) +
                static_cast<std::size_t>(g);
            dst_sc[d0] = raw_sc[idx0];
            dst_sc[d1] = raw_sc[idx1];
            const uint8_t* const in0 = raw_u8 + idx0 * 16u;
            const uint8_t* const in1 = raw_u8 + idx1 * 16u;
            for (int b = 0; b < 16; ++b) {
                dst_cols[static_cast<std::size_t>(2 * b) * half_d + j] =
                    static_cast<uint8_t>((in0[b] & 0x0Fu) | ((in1[b] & 0x0Fu) << 4));
                dst_cols[static_cast<std::size_t>(2 * b + 1) * half_d + j] =
                    static_cast<uint8_t>((in0[b] >> 4) | (in1[b] & 0xF0u));
            }
        }
    }
}

void repack_mxfp4_experts_col_g32_inplace(uint8_t* base, int experts, int hidden, int inter,
                                          int threads) {
    SEPPIA_CHECK(base != nullptr && experts > 0 && hidden > 0 && inter > 0 &&
                     (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "weights::repack_mxfp4_experts_col_g32_inplace: invalid dimensions or null");
    const std::size_t expert_bytes =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(inter / k_mxfp4_qk) *
        k_mxfp4_block_bytes;
    const int worker_count = std::clamp(threads, 1, std::min(experts, k_max_repack_threads));
    if (worker_count <= 1) {
        std::vector<uint8_t> scratch(expert_bytes);
        for (int e = 0; e < experts; ++e) {
            uint8_t* const expert_ptr = base + static_cast<std::size_t>(e) * expert_bytes;
            repack_mxfp4_row_to_col_g32(expert_ptr, scratch.data(), hidden, inter);
            std::memcpy(expert_ptr, scratch.data(), expert_bytes);
        }
        return;
    }
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(worker_count));
    for (int t = 0; t < worker_count; ++t) {
        const int beg = (experts * t) / worker_count;
        const int end = (experts * (t + 1)) / worker_count;
        if (beg >= end) continue;
        pool.emplace_back([&, beg, end]() {
            try {
                std::vector<uint8_t> scratch(expert_bytes);
                for (int e = beg; e < end; ++e) {
                    uint8_t* const expert_ptr = base + static_cast<std::size_t>(e) * expert_bytes;
                    repack_mxfp4_row_to_col_g32(expert_ptr, scratch.data(), hidden, inter);
                    std::memcpy(expert_ptr, scratch.data(), expert_bytes);
                }
            } catch (...) {
                std::lock_guard lock(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (std::thread& th : pool) th.join();
    if (err) std::rethrow_exception(err);
}

}  // namespace seppia::weights
