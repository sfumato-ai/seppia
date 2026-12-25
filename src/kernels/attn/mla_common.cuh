#pragma once

#include "core/convert.h"
#include "kernels/attn/mla.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::mla::detail {

inline constexpr float k_fp8_amax_floor = 1e-4f;
inline constexpr float k_fp4_amax_floor = 6.0f * (1.0f / 512.0f);
inline constexpr float k_mxfp4_amax_floor = 6.0f * 1.1754943508222875e-38f;

struct YarnCoeff {
    double neg_2_log2_theta_over_d = 0.0;
    double inv_scale = 1.0;
    double yarn_low = 0.0;
    double yarn_inv_span = 0.0;
    float attn_scale = 1.0f;
    float inv_attn_scale = 1.0f;
};

inline YarnCoeff make_yarn_coeff(const RopeSpec& p) noexcept {
    const int rotary_dim = p.rotary_dim > 0 ? p.rotary_dim : 64;
    const int half_dim = rotary_dim / 2;
    const double log_theta = std::log(static_cast<double>(p.theta));
    const double log2_theta = std::log2(static_cast<double>(p.theta));
    YarnCoeff out{};
    out.neg_2_log2_theta_over_d = -2.0 * log2_theta / static_cast<double>(rotary_dim);
    out.inv_scale = p.scale > 0.0f ? (1.0 / static_cast<double>(p.scale)) : 1.0;
    out.attn_scale = p.yarn_attn_scale;
    out.inv_attn_scale = (p.yarn_attn_scale > 0.0f) ? (1.0f / p.yarn_attn_scale) : 1.0f;
    if (p.orig_max_pos > 0 && p.scale > 1.0f) {
        constexpr double k_two_pi = 6.283185307179586476925286766559;
        auto corr_dim = [&](double n_rot) {
            return (static_cast<double>(rotary_dim) *
                    std::log(static_cast<double>(p.orig_max_pos) / (n_rot * k_two_pi))) /
                   (2.0 * log_theta);
        };
        const double lo = std::max(0.0, std::floor(corr_dim(static_cast<double>(p.yarn_beta_fast))));
        const double hi = std::min(static_cast<double>(half_dim - 1),
                                   std::ceil(corr_dim(static_cast<double>(p.yarn_beta_slow))));
        const double span = (hi > lo) ? (hi - lo) : 1e-3;
        out.yarn_low = lo;
        out.yarn_inv_span = 1.0 / span;
    }
    return out;
}

__device__ __forceinline__ double pair_inv_freq(int pair, const YarnCoeff& yc) {
    const double base = rope_base_inv_freq_f64(pair, yc.neg_2_log2_theta_over_d);
    if (yc.yarn_inv_span > 0.0) {
        const double ramp =
            1.0 - fmin(fmax((static_cast<double>(pair) - yc.yarn_low) * yc.yarn_inv_span, 0.0), 1.0);
        return base * fma(ramp, 1.0 - yc.inv_scale, yc.inv_scale);
    }
    return base * yc.inv_scale;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_finite(float v) {
    if (!isfinite(v)) {
        if (v > 0.0f) return 0x7Eu;
        if (v < 0.0f) return 0xFEu;
        return 0u;
    }
    return fp8x::f32_to_e4m3(v);
}
__device__ __forceinline__ uint8_t quant_e2m1_nibble(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return sign | mag;
}

__device__ __forceinline__ uint8_t ceil_ue8m0_exp(float raw_scale) {
    if (!isfinite(raw_scale)) {
        return (raw_scale > 0.0f) ? 253u : 1u;
    }
    const int e = static_cast<int>(ceilf(log2f(fmaxf(raw_scale, 1.17549435e-38f)))) + 127;
    return static_cast<uint8_t>(max(1, min(253, e)));
}

__device__ __forceinline__ int32_t load_res_table_coherent(const int32_t* res_table, int hpid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_gpu_relaxed_i32(res_table + hpid);
#else
    int32_t v;
    asm("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(res_table + hpid));
    return v;
#endif
}

template <bool HasResTable = false>
__device__ __forceinline__ int64_t paged_row_offset(int row, std::size_t row_bytes,
                                                    const int32_t* block_table,
                                                    int page_tokens,
                                                    const int32_t* res_table = nullptr,
                                                    int res_table_pages = 0) {
    if (row < 0) return -1;
    if (block_table == nullptr) {
        return static_cast<int64_t>(static_cast<std::size_t>(row) * row_bytes);
    }
    const int page = row / page_tokens;
    const int off = row - page * page_tokens;
    const int hpid = __ldg(block_table + page);
    if (hpid < 0) return -1;
    int phys = hpid;
    if constexpr (HasResTable) {
        if (hpid >= res_table_pages) return -1;
        phys = load_res_table_coherent(res_table, hpid);
        if (phys < 0) return -1;
    }
    return static_cast<int64_t>(
        (static_cast<std::size_t>(phys) * static_cast<std::size_t>(page_tokens) +
         static_cast<std::size_t>(off)) *
        row_bytes);
}

struct ResidentRowPtrs {
    uint8_t* primary = nullptr;
    uint8_t* secondary = nullptr;
};

template <bool HasResTable>
__device__ __forceinline__ ResidentRowPtrs resolve_pack_row_ptrs(
    int row_idx, std::size_t row_bytes, uint8_t* cache_out, const int32_t* block_table,
    int page_tokens, KvResidentWrite resident) {
    if (row_idx < 0) return {};
    if constexpr (!HasResTable) {
        (void)resident;
        const int64_t off = paged_row_offset<false>(row_idx, row_bytes, block_table, page_tokens);
        if (off < 0 || cache_out == nullptr) return {};
        return {cache_out + off, nullptr};
    } else {
        if (block_table == nullptr || page_tokens <= 0) return {};
        const int page = row_idx / page_tokens;
        const int row_in_page = row_idx - page * page_tokens;
        const int hpid = __ldg(block_table + page);
        if (hpid < 0 || hpid >= resident.res_table_pages) return {};
        const int slab_idx = hpid / resident.host_slab_pages;
        const int page_in_slab = hpid - slab_idx * resident.host_slab_pages;
        auto* const slab_base = reinterpret_cast<uint8_t*>(resident.host_chunks[slab_idx]);
        uint8_t* const host_dst =
            (slab_base != nullptr)
                ? (slab_base + resident.host_slab_offset_bytes +
                   static_cast<std::size_t>(page_in_slab) *
                       static_cast<std::size_t>(resident.host_page_stride_bytes) +
                   static_cast<std::size_t>(row_in_page) * row_bytes)
                : nullptr;
        const int vslot = load_res_table_coherent(resident.res_table, hpid);
        uint8_t* const vram_dst =
            (vslot >= 0 && cache_out != nullptr)
                ? (cache_out + (static_cast<std::size_t>(vslot) *
                                    static_cast<std::size_t>(page_tokens) +
                                static_cast<std::size_t>(row_in_page)) *
                                   row_bytes)
                : nullptr;
        return {host_dst, vram_dst};
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(float (&d)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dequant_window_fp8_elem2(const uint8_t* row_ptr, int d2,
                                                         float& v0, float& v1) {
    const int blk = d2 >> 4;
    const float sc = seppia::ue8m0_to_f32(__ldg(row_ptr + k_latent_dim + blk));
    const uint16_t raw2 = *reinterpret_cast<const uint16_t*>(row_ptr + d2 * 2);
    const float2 f2 = fp8x::e4m3x2_to_f32x2(raw2);
    v0 = f2.x * sc;
    v1 = f2.y * sc;
}

__device__ __forceinline__ void dequant_compressed_fp4_elem2(const uint8_t* row_ptr, int d2,
                                                             float& v0, float& v1) {
    const int blk = d2 >> 3;
    const float sc = seppia::fp8_e4m3_to_f32(__ldg(row_ptr + (k_latent_dim / 2) + blk));
    const uint8_t packed = __ldg(row_ptr + d2);
    v0 = seppia::e2m1_nibble_to_f32(packed & 0xFu) * sc;
    v1 = seppia::e2m1_nibble_to_f32(packed >> 4) * sc;
}

__device__ __forceinline__ void dequant_latent_fp16_elem2(const uint8_t* row_ptr, int d2,
                                                          float& v0, float& v1) {
    const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(row_ptr) + d2);
    const float2 f2 = __half22float2(h2);
    v0 = f2.x;
    v1 = f2.y;
}

}  // namespace seppia::kernels::attn::mla::detail
