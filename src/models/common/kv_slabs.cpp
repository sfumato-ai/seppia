#include "models/common/kv_slabs.h"

#include "core/check.h"
#include "core/checked.h"

namespace seppia::models {

KvSlabLayout plan_kv_slabs(int max_pages, std::span<const KvResidentPlaneSpec> planes,
                           int slab_pages, std::size_t plane_align_bytes) {
    SEPPIA_CHECK(slab_pages > 0, "kv_slabs: slab_pages must be positive");
    SEPPIA_CHECK(max_pages > 0, "kv_slabs: max_pages must be positive");
    SEPPIA_CHECK(plane_align_bytes > 0 && (plane_align_bytes & (plane_align_bytes - 1)) == 0,
                 "kv_slabs: plane_align_bytes must be a power of two");
    SEPPIA_CHECK(!planes.empty(), "kv_slabs: at least one attention layer is required");

    KvSlabLayout out{};
    out.slab_pages = slab_pages;
    out.max_pages = max_pages;
    out.max_slabs = static_cast<int>(vram::kv_resident_slab_count(
        static_cast<std::size_t>(max_pages), static_cast<std::size_t>(slab_pages)));
    out.layers.reserve(planes.size());

    const auto pages_u = static_cast<std::size_t>(slab_pages);
    std::size_t cursor = 0;
    for (const KvResidentPlaneSpec& spec : planes) {
        SEPPIA_CHECK(spec.k_page_stride_bytes > 0, "kv_slabs: k page stride must be positive");
        SEPPIA_CHECK(spec.sparse_block_tokens >= 0,
                     "kv_slabs: sparse_block_tokens must be non-negative");

        KvResidentLayerLayout lay{};
        lay.k_page_stride_bytes = spec.k_page_stride_bytes;
        lay.v_page_stride_bytes = spec.v_page_stride_bytes;
        lay.aux_page_stride_bytes = spec.aux_page_stride_bytes;
        lay.sparse_block_tokens = spec.sparse_block_tokens;

        cursor = checked::round_up(cursor, plane_align_bytes);
        lay.k_slab_offset_bytes = cursor;
        cursor = checked::add(cursor, checked::mul(pages_u, spec.k_page_stride_bytes));

        if (spec.v_page_stride_bytes > 0) {
            cursor = checked::round_up(cursor, plane_align_bytes);
            lay.v_slab_offset_bytes = cursor;
            cursor = checked::add(cursor, checked::mul(pages_u, spec.v_page_stride_bytes));
        }
        if (spec.aux_page_stride_bytes > 0) {
            cursor = checked::round_up(cursor, plane_align_bytes);
            lay.aux_slab_offset_bytes = cursor;
            cursor = checked::add(cursor, checked::mul(pages_u, spec.aux_page_stride_bytes));
        }
        out.layers.push_back(lay);
    }

    out.slab_bytes = checked::round_up(cursor, plane_align_bytes);
    SEPPIA_CHECK(out.slab_bytes > 0, "kv_slabs: slab_bytes must be positive");
    return out;
}

KvPageOffset kv_page_offset(const KvSlabLayout& layout, int layer, int hpid, KvPlaneKind kind) {
    SEPPIA_CHECK(layer >= 0 && layer < static_cast<int>(layout.layers.size()),
                 "kv_slabs: layer index out of bounds");
    SEPPIA_CHECK(hpid >= 0 && hpid < layout.max_pages, "kv_slabs: hpid out of bounds");
    const KvResidentLayerLayout& lay = layout.layers[static_cast<std::size_t>(layer)];
    const int slab_idx = hpid / layout.slab_pages;
    const auto sub = static_cast<std::size_t>(hpid % layout.slab_pages);
    std::size_t base = 0;
    std::size_t stride = 0;
    switch (kind) {
        case KvPlaneKind::k:
            base = lay.k_slab_offset_bytes;
            stride = lay.k_page_stride_bytes;
            break;
        case KvPlaneKind::v:
            base = lay.v_slab_offset_bytes;
            stride = lay.v_page_stride_bytes;
            break;
        case KvPlaneKind::aux:
            base = lay.aux_slab_offset_bytes;
            stride = lay.aux_page_stride_bytes;
            break;
    }
    SEPPIA_CHECK(stride > 0, "kv_slabs: requested plane not present");
    return {slab_idx, base + sub * stride};
}

int needed_kv_slabs(const KvSlabLayout& layout, int current_slabs, int target_pages) {
    if (target_pages <= 0 || layout.max_pages <= 0) return 0;
    const int clamped = std::min(target_pages, layout.max_pages);
    const int need = static_cast<int>(vram::kv_resident_slab_count(
        static_cast<std::size_t>(clamped), static_cast<std::size_t>(layout.slab_pages)));
    const int capped = std::min(need, layout.max_slabs);
    return capped > current_slabs ? (capped - current_slabs) : 0;
}

}  // namespace seppia::models
