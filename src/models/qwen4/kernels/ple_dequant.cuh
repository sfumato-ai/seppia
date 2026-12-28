#pragma once

#include "kernels/common/fp8x.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "models/qwen4/kernels.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace seppia::models::qwen4::kernels {

template <weights::Storage k_fmt>
inline constexpr bool k_is_ple_uva_storage = supports_ple_uva_storage(k_fmt);

template <weights::Storage k_fmt>
__device__ __forceinline__ constexpr int ple_block_bytes() {
    static_assert(k_is_ple_uva_storage<k_fmt>);
    if constexpr (k_fmt == weights::Storage::f32) return 128;
    if constexpr (k_fmt == weights::Storage::f16) return 64;
    if constexpr (k_fmt == weights::Storage::bf16) return 64;
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) return 32;
    if constexpr (k_fmt == weights::Storage::q8_0) return 34;
    if constexpr (k_fmt == weights::Storage::q5_1) return 24;
    if constexpr (k_fmt == weights::Storage::q5_0) return 22;
    if constexpr (k_fmt == weights::Storage::q4_1) return 20;
    return 18;
}

template <weights::Storage k_fmt>
__device__ __forceinline__ __nv_bfloat16 ple_dequant_elem(const uint8_t* bp, int off,
                                                          float fp8_scale = 1.0f) {
    static_assert(k_is_ple_uva_storage<k_fmt>);
    if constexpr (k_fmt == weights::Storage::f32) {
        (void)fp8_scale;
        return __float2bfloat16_rn(__uint_as_float(seppia::kernels::load_u32_unaligned(bp + off * 4)));
    } else if constexpr (k_fmt == weights::Storage::f16) {
        (void)fp8_scale;
        return __float2bfloat16_rn(
            seppia::kernels::quant_f16_to_f32(seppia::kernels::load_u16_unaligned(bp + off * 2)));
    } else if constexpr (k_fmt == weights::Storage::bf16) {
        (void)fp8_scale;
        return __ushort_as_bfloat16(seppia::kernels::load_u16_unaligned(bp + off * 2));
    } else if constexpr (k_fmt == weights::Storage::fp8_e4m3) {
        const float2 v = seppia::kernels::fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(bp[off]));
        return __float2bfloat16_rn(v.x * fp8_scale);
    } else {
        (void)fp8_scale;
        const float d = seppia::kernels::quant_f16_to_f32(seppia::kernels::load_u16_unaligned(bp));
        if constexpr (k_fmt == weights::Storage::q8_0) {
            return __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>(bp[2 + off])) * d);
        } else if constexpr (k_fmt == weights::Storage::q4_0) {
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(static_cast<int>(nib) - 8) * d);
        } else if constexpr (k_fmt == weights::Storage::q4_1) {
            const float m = seppia::kernels::quant_f16_to_f32(seppia::kernels::load_u16_unaligned(bp + 2));
            const uint8_t qb = bp[4 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(fmaf(static_cast<float>(nib), d, m));
        } else if constexpr (k_fmt == weights::Storage::q5_0) {
            const uint32_t qh = seppia::kernels::load_u32_unaligned(bp + 2);
            const uint8_t qb = bp[6 + (off & 15)];
            const uint32_t nib =
                (off >= 16) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
            const uint32_t xh = ((qh >> off) & 1u) << 4;
            return __float2bfloat16_rn(static_cast<float>(static_cast<int>(nib | xh) - 16) * d);
        } else if constexpr (k_fmt == weights::Storage::q5_1) {
            const float m = seppia::kernels::quant_f16_to_f32(seppia::kernels::load_u16_unaligned(bp + 2));
            const uint32_t qh = seppia::kernels::load_u32_unaligned(bp + 4);
            const uint8_t qb = bp[8 + (off & 15)];
            const uint32_t nib =
                (off >= 16) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
            const uint32_t xh = ((qh >> off) & 1u) << 4;
            return __float2bfloat16_rn(fmaf(static_cast<float>(nib | xh), d, m));
        } else {
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(seppia::kernels::iq4nl_value(nib)) * d);
        }
    }
}

// Explicit switch prevents nvcc from spilling PleUvaView::slice_ptrs to local memory.
__device__ __forceinline__ const uint8_t* select_uva_slice_ptr(const PleUvaView& view,
                                                               uint32_t slice) {
    switch (slice) {
        case 0: return static_cast<const uint8_t*>(view.slice_ptrs[0]);
        case 1: return static_cast<const uint8_t*>(view.slice_ptrs[1]);
        case 2: return static_cast<const uint8_t*>(view.slice_ptrs[2]);
        case 3: return static_cast<const uint8_t*>(view.slice_ptrs[3]);
        case 4: return static_cast<const uint8_t*>(view.slice_ptrs[4]);
        case 5: return static_cast<const uint8_t*>(view.slice_ptrs[5]);
        case 6: return static_cast<const uint8_t*>(view.slice_ptrs[6]);
        case 7: return static_cast<const uint8_t*>(view.slice_ptrs[7]);
        case 8: return static_cast<const uint8_t*>(view.slice_ptrs[8]);
        case 9: return static_cast<const uint8_t*>(view.slice_ptrs[9]);
        case 10: return static_cast<const uint8_t*>(view.slice_ptrs[10]);
        case 11: return static_cast<const uint8_t*>(view.slice_ptrs[11]);
        case 12: return static_cast<const uint8_t*>(view.slice_ptrs[12]);
        case 13: return static_cast<const uint8_t*>(view.slice_ptrs[13]);
        case 14: return static_cast<const uint8_t*>(view.slice_ptrs[14]);
        case 15: return static_cast<const uint8_t*>(view.slice_ptrs[15]);
        default: return nullptr;
    }
}

__device__ __forceinline__ std::uintptr_t resolve_uva_row_addr(const PleUvaView& view,
                                                               uint64_t row_id,
                                                               std::size_t row_bytes) {
    if (row_id >= view.total_rows) return 0;
    if (view.slice_count == 1u) {
        const auto* const base = static_cast<const uint8_t*>(view.slice_ptrs[0]);
        return base != nullptr ? reinterpret_cast<std::uintptr_t>(base + row_id * row_bytes) : 0;
    }
    const uint32_t slice = static_cast<uint32_t>(row_id >> view.row_shift);
    if (slice >= view.slice_count) return 0;
    const uint8_t* const base = select_uva_slice_ptr(view, slice);
    if (base == nullptr) return 0;
    const uint64_t local_row = row_id & view.row_mask;
    return reinterpret_cast<std::uintptr_t>(base + local_row * row_bytes);
}

inline bool all_uva_slices_aligned4(const PleUvaView& view) noexcept {
    if (!view.active()) return false;
    for (uint32_t s = 0; s < view.slice_count; ++s) {
        if (view.slice_ptrs[s] == nullptr ||
            (reinterpret_cast<std::uintptr_t>(view.slice_ptrs[s]) & 3u) != 0u) {
            return false;
        }
    }
    return true;
}

template <class Dispatcher>
inline bool dispatch_ple_uva_storage(weights::Storage storage, Dispatcher&& fn) {
    switch (storage) {
        case weights::Storage::f32:
            fn.template operator()<weights::Storage::f32>();
            return true;
        case weights::Storage::f16:
            fn.template operator()<weights::Storage::f16>();
            return true;
        case weights::Storage::bf16:
            fn.template operator()<weights::Storage::bf16>();
            return true;
        case weights::Storage::fp8_e4m3:
            fn.template operator()<weights::Storage::fp8_e4m3>();
            return true;
        case weights::Storage::q4_0:
            fn.template operator()<weights::Storage::q4_0>();
            return true;
        case weights::Storage::q4_1:
            fn.template operator()<weights::Storage::q4_1>();
            return true;
        case weights::Storage::q5_0:
            fn.template operator()<weights::Storage::q5_0>();
            return true;
        case weights::Storage::q5_1:
            fn.template operator()<weights::Storage::q5_1>();
            return true;
        case weights::Storage::q8_0:
            fn.template operator()<weights::Storage::q8_0>();
            return true;
        case weights::Storage::iq4_nl:
            fn.template operator()<weights::Storage::iq4_nl>();
            return true;
        default:
            return false;
    }
}

}  // namespace seppia::models::qwen4::kernels
