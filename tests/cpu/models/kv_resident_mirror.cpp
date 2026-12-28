#include "models/common/kv_slabs.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia::models;

void test_plan_kv_slabs_layout_and_offsets() {
    const std::array<KvResidentPlaneSpec, 3> planes{{
        {.k_page_stride_bytes = 4096, .v_page_stride_bytes = 4096, .aux_page_stride_bytes = 256, .sparse_block_tokens = 1},
        {.k_page_stride_bytes = 2048, .v_page_stride_bytes = 2048, .aux_page_stride_bytes = 0, .sparse_block_tokens = 1},
        {.k_page_stride_bytes = 2304, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0, .sparse_block_tokens = 2},
    }};
    const KvSlabLayout layout = plan_kv_slabs(300, planes, 64, 256);
    SEPPIA_TEST_EQ(layout.slab_pages, 64);
    SEPPIA_TEST_EQ(layout.max_pages, 300);
    SEPPIA_TEST_EQ(layout.max_slabs, 5);
    SEPPIA_TEST_EQ(layout.layers.size(), std::size_t{3});
    SEPPIA_TEST_CHECK(layout.slab_bytes > 0u);
    SEPPIA_TEST_EQ(layout.slab_bytes % 256u, std::size_t{0});

    for (int l = 0; l < 3; ++l) {
        const auto& ly = layout.layers[static_cast<std::size_t>(l)];
        SEPPIA_TEST_EQ(ly.k_slab_offset_bytes % 256u, std::size_t{0});
        if (ly.v_page_stride_bytes > 0) {
            SEPPIA_TEST_EQ(ly.v_slab_offset_bytes % 256u, std::size_t{0});
            SEPPIA_TEST_CHECK(ly.v_slab_offset_bytes > ly.k_slab_offset_bytes);
        }
        if (ly.aux_page_stride_bytes > 0) {
            SEPPIA_TEST_EQ(ly.aux_slab_offset_bytes % 256u, std::size_t{0});
            SEPPIA_TEST_CHECK(ly.aux_slab_offset_bytes > ly.v_slab_offset_bytes);
        }
    }

    const KvPageOffset p0 = kv_page_offset(layout, 0, 0, KvPlaneKind::k);
    SEPPIA_TEST_EQ(p0.slab_index, 0);
    SEPPIA_TEST_EQ(p0.byte_offset, layout.layers[0].k_slab_offset_bytes);

    const KvPageOffset p63 = kv_page_offset(layout, 0, 63, KvPlaneKind::k);
    SEPPIA_TEST_EQ(p63.slab_index, 0);
    SEPPIA_TEST_EQ(p63.byte_offset, layout.layers[0].k_slab_offset_bytes + 63u * 4096u);

    const KvPageOffset p64 = kv_page_offset(layout, 0, 64, KvPlaneKind::k);
    SEPPIA_TEST_EQ(p64.slab_index, 1);
    SEPPIA_TEST_EQ(p64.byte_offset, layout.layers[0].k_slab_offset_bytes);

    const KvPageOffset v65 = kv_page_offset(layout, 1, 65, KvPlaneKind::v);
    SEPPIA_TEST_EQ(v65.slab_index, 1);
    SEPPIA_TEST_EQ(v65.byte_offset, layout.layers[1].v_slab_offset_bytes + 2048u);

    const KvPageOffset aux129 = kv_page_offset(layout, 0, 129, KvPlaneKind::aux);
    SEPPIA_TEST_EQ(aux129.slab_index, 2);
    SEPPIA_TEST_EQ(aux129.byte_offset, layout.layers[0].aux_slab_offset_bytes + 256u);

    SEPPIA_TEST_THROWS((void)kv_page_offset(layout, 2, 0, KvPlaneKind::v), std::exception);
    SEPPIA_TEST_THROWS((void)kv_page_offset(layout, 1, 0, KvPlaneKind::aux), std::exception);
    SEPPIA_TEST_THROWS((void)kv_page_offset(layout, -1, 0, KvPlaneKind::k), std::exception);
    SEPPIA_TEST_THROWS((void)kv_page_offset(layout, 3, 0, KvPlaneKind::k), std::exception);
    SEPPIA_TEST_THROWS((void)kv_page_offset(layout, 0, -1, KvPlaneKind::k), std::exception);
    SEPPIA_TEST_THROWS((void)kv_page_offset(layout, 0, 300, KvPlaneKind::k), std::exception);
}

void test_needed_kv_slabs_monotonic_and_clamped() {
    const std::array<KvResidentPlaneSpec, 1> planes{{
        {.k_page_stride_bytes = 4096, .v_page_stride_bytes = 4096, .aux_page_stride_bytes = 0},
    }};
    const KvSlabLayout layout = plan_kv_slabs(200, planes, 64, 256);
    SEPPIA_TEST_EQ(layout.max_slabs, 4);

    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 0, 0), 0);
    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 0, 1), 1);
    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 0, 64), 1);
    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 0, 65), 2);
    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 1, 64), 0);
    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 1, 130), 2);
    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 2, 500), 2);
    SEPPIA_TEST_EQ(needed_kv_slabs(layout, 4, 200), 0);
}

void test_plan_kv_slabs_rejects_invalid_geometry() {
    const std::array<KvResidentPlaneSpec, 1> ok_plane{{
        {.k_page_stride_bytes = 256, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0},
    }};
    const std::array<KvResidentPlaneSpec, 1> zero_plane{{
        {.k_page_stride_bytes = 0, .v_page_stride_bytes = 0, .aux_page_stride_bytes = 0},
    }};
    SEPPIA_TEST_THROWS((void)plan_kv_slabs(0, ok_plane, 64, 256), std::exception);
    SEPPIA_TEST_THROWS((void)plan_kv_slabs(64, {}, 64, 256), std::exception);
    SEPPIA_TEST_THROWS((void)plan_kv_slabs(64, ok_plane, 0, 256), std::exception);
    SEPPIA_TEST_THROWS((void)plan_kv_slabs(64, ok_plane, 64, 300), std::exception);
    SEPPIA_TEST_THROWS((void)plan_kv_slabs(64, zero_plane, 64, 256), std::exception);

    const std::array<KvResidentPlaneSpec, 1> huge_plane{{
        {.k_page_stride_bytes = std::numeric_limits<std::size_t>::max() / 2u,
         .v_page_stride_bytes = 0,
         .aux_page_stride_bytes = 0},
    }};
    SEPPIA_TEST_THROWS((void)plan_kv_slabs(64, huge_plane, 64, 256), std::exception);
}

}  // namespace

int main() {
    return seppia::test::run("models_kv_resident_mirror", [] {
        test_plan_kv_slabs_layout_and_offsets();
        test_needed_kv_slabs_monotonic_and_clamped();
        test_plan_kv_slabs_rejects_invalid_geometry();
    });
}
