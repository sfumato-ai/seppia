#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <algorithm>
#include <cstddef>

namespace {

using namespace seppia;

void test_specs_and_fit_ctx() {
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const kv::Spec s = kv::spec(fmt);
        SEPPIA_TEST_CHECK(kv::is_sealed(fmt));
        SEPPIA_TEST_CHECK(kv::is_low_bit(fmt));
        SEPPIA_TEST_EQ(s.block_tokens, 16);
        SEPPIA_TEST_EQ(s.aux_block_bytes, std::size_t{144});
        SEPPIA_TEST_EQ(kv::fixed_bytes(fmt), std::size_t{12} << 20);
    }
    SEPPIA_TEST_CHECK(!kv::is_sealed(kv::Format::tq4));
    SEPPIA_TEST_EQ(kv::fixed_bytes(kv::Format::tq4), std::size_t{0});

    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal4).k_block_bytes, std::size_t{1056});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal4).v_block_bytes, std::size_t{1056});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal42).k_block_bytes, std::size_t{1056});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal42).v_block_bytes, std::size_t{544});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal3).k_block_bytes, std::size_t{800});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal3).v_block_bytes, std::size_t{800});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal2).k_block_bytes, std::size_t{544});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal2).v_block_bytes, std::size_t{544});

    const std::size_t free_bytes = std::size_t{6500} << 20;
    const std::size_t margin_bytes = std::size_t{320} << 20;
    const int fitted = gpu::fit_ctx(free_bytes, margin_bytes, kv::Format::seal2, 1500000);
    SEPPIA_TEST_CHECK(fitted >= 1200000);
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::seal2, fitted) + kv::fixed_bytes(kv::Format::seal2) <=
                      free_bytes - margin_bytes);
}

void test_frame_and_rollback_geometry() {
    constexpr int k_sink = kv::k_seal_sink_tokens;
    constexpr int k_ring = kv::k_seal_ring_tokens;
    constexpr int k_dist = kv::k_seal_distance_tokens;
    constexpr int k_blk = kv::k_seal_block_tokens;

    for (int p0 = 0; p0 < 4096; ++p0) {
        const int m_cut = kv::seal_boundary(p0);
        if (m_cut > k_sink) {
            SEPPIA_TEST_EQ((m_cut - k_sink) % k_blk, 0);
            SEPPIA_TEST_CHECK(m_cut <= p0 - k_dist);
        }
        for (int m = 1; m <= 8; ++m) {
            for (int k = 0; k < m; ++k) {
                const int t = p0 - k_dist + k;
                if (t < k_sink) continue;
                const int blk_start = (t / k_blk) * k_blk;
                const int blk_end = blk_start + k_blk;
                SEPPIA_TEST_CHECK(blk_end <= p0);
                SEPPIA_TEST_CHECK(blk_start >= p0 - k_ring);
            }
            for (int commit = 1; commit <= m; ++commit) {
                const int p_next = p0 + commit;
                const int m_next = kv::seal_boundary(p_next);
                const int oldest_untouched = p0 + m - k_ring;
                if (m_next < p_next) {
                    SEPPIA_TEST_CHECK(std::max(k_sink, m_next) >= oldest_untouched);
                }
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("kv_sealkv", [] {
        test_specs_and_fit_ctx();
        test_frame_and_rollback_geometry();
    });
}
