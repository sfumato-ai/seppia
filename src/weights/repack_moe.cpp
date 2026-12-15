#include "weights/repack_moe.h"

#include "core/check.h"
#include "kernels/common/s8tc_moe_layout.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace seppia::weights {
namespace {

template <kernels::ExpertFormat k_fmt>
void repack_strips_host(uint8_t* base, int experts, int rows, int cols) {
    using TileT = kernels::MoeS8tcTile<k_fmt>;
    constexpr std::size_t k_blk_bytes = kernels::moe_s8tc_block_bytes(k_fmt);
    const int n_strips_per_exp = rows / kernels::k_moe_s8tc_tile_rows;
    const int n_sb = cols / kernels::k_moe_s8tc_tile_cols;
    const std::size_t total_strips =
        static_cast<std::size_t>(experts) * static_cast<std::size_t>(n_strips_per_exp);
    const std::size_t row_bytes = static_cast<std::size_t>(n_sb) * k_blk_bytes;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(kernels::k_moe_s8tc_tile_rows) * row_bytes;
    std::vector<uint8_t> strip_buf(strip_bytes);

    for (std::size_t strip = 0; strip < total_strips; ++strip) {
        uint8_t* strip_ptr = base + strip * strip_bytes;
        std::memcpy(strip_buf.data(), strip_ptr, strip_bytes);
        for (int sb = 0; sb < n_sb; ++sb) {
            TileT tile{};
            const std::size_t sb_off = static_cast<std::size_t>(sb) * k_blk_bytes;
            for (int lane = 0; lane < 32; ++lane) {
                const int gid = lane >> 2;
                const int gth = lane & 3;
                const uint8_t* b0 = strip_buf.data() + static_cast<std::size_t>(gid) * row_bytes + sb_off;
                const uint8_t* b1 =
                    strip_buf.data() + static_cast<std::size_t>(gid + 8) * row_bytes + sb_off;
                for (int g = 0; g < 4; ++g) {
                    const kernels::S8tcU32x2 q0 = kernels::s8tc_pack_ql<k_fmt>(b0, b1, 2 * g, gth);
                    const kernels::S8tcU32x2 q1 =
                        kernels::s8tc_pack_ql<k_fmt>(b0, b1, 2 * g + 1, gth);
                    tile.ql[g][lane] = kernels::S8tcU32x4{q0.x, q0.y, q1.x, q1.y};
                }
            }
            for (int r = 0; r < kernels::k_moe_s8tc_tile_rows; ++r) {
                const uint8_t* br = strip_buf.data() + static_cast<std::size_t>(r) * row_bytes + sb_off;
                tile.hdr[r] = kernels::s8tc_pack_hdr<k_fmt>(br);
            }
            std::memcpy(strip_ptr + static_cast<std::size_t>(sb) * sizeof(TileT), &tile,
                        sizeof(TileT));
        }
    }
}

}  // namespace

void repack_moe_s8tc_host_inplace(void* data, int experts, int rows, int cols,
                                  kernels::ExpertFormat format) {
    SEPPIA_CHECK(data != nullptr, "weights::repack_moe_s8tc_host_inplace: null data");
    SEPPIA_CHECK(experts > 0, "weights::repack_moe_s8tc_host_inplace: experts must be > 0");
    SEPPIA_CHECK(kernels::supports_moe_s8tc(format, rows, cols),
                 "weights::repack_moe_s8tc_host_inplace: unsupported format or shape");
    auto* base = static_cast<uint8_t*>(data);
    kernels::dispatch_moe_s8tc_fmt(format, [&](auto fmt_tag) {
        repack_strips_host<std::decay_t<decltype(fmt_tag)>::value>(base, experts, rows, cols);
    });
}

void repack_moe_s8tc_host_batch(std::span<const MoeS8tcHostJob> jobs) {
    if (jobs.empty()) return;
    const std::size_t hw =
        std::max<std::size_t>(1u, std::min<std::size_t>(8u, std::thread::hardware_concurrency()));
    const std::size_t n_threads = std::min(jobs.size(), hw);
    if (n_threads <= 1u) {
        for (const MoeS8tcHostJob& j : jobs) {
            repack_moe_s8tc_host_inplace(j.data, j.experts, j.rows, j.cols, j.format);
        }
        return;
    }
    std::atomic<std::size_t> next{0};
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (std::size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&] {
            try {
                for (;;) {
                    const std::size_t i = next.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= jobs.size()) break;
                    const MoeS8tcHostJob& j = jobs[i];
                    repack_moe_s8tc_host_inplace(j.data, j.experts, j.rows, j.cols, j.format);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (std::thread& th : workers) th.join();
    if (err) std::rethrow_exception(err);
}

}  // namespace seppia::weights
