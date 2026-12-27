#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/numerics.cuh"
#include "models/inkling2/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2::dyn {
namespace detail {

using seppia::kernels::bf16_bits_to_f32;
using seppia::kernels::f32_to_bf16_bits;
using seppia::kernels::f32_to_f16_sat;
using seppia::kernels::round_bf16;
using seppia::kernels::warp_reduce_max;
using seppia::kernels::warp_reduce_sum;
namespace fp8x = seppia::kernels::fp8x;

__device__ __forceinline__ uint8_t f32_to_e4m3_byte(float v) {
    return __nv_fp8_e4m3(v).__x;
}

inline constexpr int k_nt = 256;
inline constexpr int k_nw = k_nt / 32;
inline constexpr float k_eps = 1e-6f;
inline constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
inline constexpr float k_inv_3 = 1.0f / 3.0f;
inline constexpr float k_clip_qk = 22.627416997969522f;
inline constexpr float k_clip_rel = 8.0f;

__device__ __forceinline__ float block_sum_256(float val, float* sm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) sm[warp] = val;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < k_nw) ? sm[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sm[0] = tot;
    }
    __syncthreads();
    const float out = sm[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float clip_factor_dyn(float ss, float threshold) {
    const float norm = ss > 0.0f ? ss * rsqrtf(ss) : 0.0f;
    return fminf(1.0f, __fdividef(threshold, norm + k_eps));
}

__device__ __forceinline__ float log_scale_tau_dyn(int pos, bool log_scaling) {
    return log_scaling
               ? (1.0f + 0.1f * logf(fmaxf(static_cast<float>(pos + 1) * (1.0f / 8192.0f), 1.0f)))
               : 1.0f;
}

__device__ __forceinline__ float read_proj_elem(const void* proj, bool is_f32, std::size_t idx) {
    return is_f32 ? static_cast<const float*>(proj)[idx]
                  : bf16_bits_to_f32(static_cast<const uint16_t*>(proj)[idx]);
}

__device__ __forceinline__ bool dev_is_sealed(kv::Format fmt) {
    return fmt == kv::Format::seal4 || fmt == kv::Format::seal42 ||
           fmt == kv::Format::seal3 || fmt == kv::Format::seal2;
}

__device__ __forceinline__ std::size_t dev_kv_block_bytes(kv::Format fmt, bool is_v, int head_dim) {
    const std::size_t d = static_cast<std::size_t>(head_dim);
    const std::size_t h = head_dim >= 128 ? static_cast<std::size_t>(head_dim / 128) : std::size_t{1};
    switch (fmt) {
        case kv::Format::bf16: return 2u * d;
        case kv::Format::fp8: return d;
        case kv::Format::int8: return 16u * d + 32u;
        case kv::Format::k8v4: return is_v ? (8u * d) : (16u * d + 32u);
        case kv::Format::fp4: return 9u * d;
        case kv::Format::int4:
        case kv::Format::tq4: return is_v ? (8u * d) : (8u * d + 32u);
        case kv::Format::tq3: return 6u * d + 32u;
        case kv::Format::seal4: return 8u * d + 32u * h;
        case kv::Format::seal42: return (is_v ? 4u * d : 8u * d) + 32u * h;
        case kv::Format::seal3: return 6u * d + 32u * h;
        case kv::Format::seal2: return 4u * d + 32u * h;
    }
    return 0u;
}

__device__ __forceinline__ int kv_quant_bits(kv::Format fmt, bool is_v, int head_dim) {
    const std::size_t blk_b = dev_kv_block_bytes(fmt, is_v, head_dim);
    const std::size_t need4 = std::size_t{16} * (static_cast<std::size_t>(head_dim) / 2u + 2u);
    return blk_b >= need4 ? 4 : 2;
}

__device__ __forceinline__ std::size_t kv_block_bytes_for(kv::Format fmt, bool is_v, int head_dim) {
    return dev_kv_block_bytes(fmt, is_v, head_dim);
}

__device__ __forceinline__ int dev_kv_dim(const ArchParams& arch) {
    return arch.kv_heads * arch.head_dim;
}

__device__ __forceinline__ int dev_seg_begin(const ArchParams& arch, Seg seg) {
    const int q_dim = arch.q_heads * arch.head_dim;
    const int kv_dim = arch.kv_heads * arch.head_dim;
    const int r_dim = arch.q_heads * arch.d_rel;
    const int dyn_dim = arch.kv_heads * arch.conv_k;
    switch (seg) {
        case Seg::q: return 0;
        case Seg::gate: return q_dim;
        case Seg::rel: return 2 * q_dim;
        case Seg::sink: return 2 * q_dim + r_dim;
        case Seg::k: return 2 * q_dim + r_dim + arch.q_heads;
        case Seg::v: return 2 * q_dim + r_dim + arch.q_heads + kv_dim;
        case Seg::k_dyn: return 2 * q_dim + r_dim + arch.q_heads + 2 * kv_dim;
        case Seg::v_dyn: return 2 * q_dim + r_dim + arch.q_heads + 2 * kv_dim + dyn_dim;
    }
    return 0;
}

__device__ __forceinline__ int dev_proj_rows(const ArchParams& arch, bool full) {
    const int base = dev_seg_begin(arch, Seg::k_dyn);
    return full ? (base + 2 * arch.kv_heads * arch.conv_k) : base;
}

__device__ __forceinline__ uint8_t* kv_block_ptr(void* cache, int64_t pos, int g, int kv_heads,
                                                 int head_dim, kv::Format fmt, bool is_v,
                                                 const int32_t* block_table,
                                                 int64_t page_stride_bytes) {
    const int64_t page = pos >> 4;
    const int64_t phys = block_table != nullptr ? static_cast<int64_t>(block_table[page]) : page;
    const std::size_t blk_b = kv_block_bytes_for(fmt, is_v, head_dim);
    const int64_t stride = page_stride_bytes > 0
                               ? page_stride_bytes
                               : static_cast<int64_t>(static_cast<std::size_t>(kv_heads) * blk_b);
    return static_cast<uint8_t*>(cache) + phys * stride +
           static_cast<std::size_t>(g) * blk_b;
}

__device__ __forceinline__ const uint8_t* kv_block_ptr_c(const void* cache, int64_t pos, int g,
                                                         int kv_heads, int head_dim, kv::Format fmt,
                                                         bool is_v, const int32_t* block_table,
                                                         int64_t page_stride_bytes) {
    return kv_block_ptr(const_cast<void*>(cache), pos, g, kv_heads, head_dim, fmt, is_v,
                        block_table, page_stride_bytes);
}

__device__ __forceinline__ void kv_store_one_head_token(
    kv::Format fmt, bool is_v, const uint16_t* src_bf16, int64_t pos, int g, int kv_heads,
    int head_dim, void* cache, const int32_t* block_table, int64_t page_stride_bytes, void* sink,
    void* win) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (dev_is_sealed(fmt)) {
        if (sink != nullptr && pos < kv::k_seal_sink_tokens) {
            auto* dst = static_cast<uint16_t*>(sink) +
                        ((static_cast<std::size_t>(g) * kv::k_seal_sink_tokens +
                          static_cast<std::size_t>(pos)) *
                         static_cast<std::size_t>(head_dim));
            for (int d = lane; d < head_dim; d += 32) dst[d] = src_bf16[d];
        }
        if (win != nullptr) {
            const int wslot = static_cast<int>(pos & (kv::k_seal_ring_tokens - 1));
            auto* dst = static_cast<uint16_t*>(win) +
                        ((static_cast<std::size_t>(g) * kv::k_seal_ring_tokens +
                          static_cast<std::size_t>(wslot)) *
                         static_cast<std::size_t>(head_dim));
            for (int d = lane; d < head_dim; d += 32) dst[d] = src_bf16[d];
        }
    }

    if (fmt == kv::Format::bf16) {
        const int64_t page = pos >> 4;
        const int64_t in_p = pos & 15;
        const int64_t phys = block_table != nullptr ? static_cast<int64_t>(block_table[page]) : page;
        const int64_t stride = page_stride_bytes > 0
                                   ? page_stride_bytes
                                   : static_cast<int64_t>(16 * kv_heads * head_dim * 2);
        auto* dst = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(cache) + phys * stride) +
                    (static_cast<std::size_t>(in_p) * kv_heads + g) * head_dim;
        for (int d = lane; d < head_dim; d += 32) dst[d] = src_bf16[d];
        return;
    }

    if (fmt == kv::Format::fp8) {
        const int64_t page = pos >> 4;
        const int64_t in_p = pos & 15;
        const int64_t phys = block_table != nullptr ? static_cast<int64_t>(block_table[page]) : page;
        const int64_t stride = page_stride_bytes > 0
                                   ? page_stride_bytes
                                   : static_cast<int64_t>(16 * kv_heads * head_dim);
        uint8_t* dst = static_cast<uint8_t*>(cache) + phys * stride +
                       (static_cast<std::size_t>(in_p) * kv_heads + g) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            const float v = bf16_bits_to_f32(src_bf16[d]);
            dst[d] = f32_to_e4m3_byte(v);
        }
        return;
    }

    const int bits = kv_quant_bits(fmt, is_v, head_dim);
    const int in_p = static_cast<int>(pos & 15);
    uint8_t* blk =
        kv_block_ptr(cache, pos, g, kv_heads, head_dim, fmt, is_v, block_table, page_stride_bytes);
    float amax = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        amax = fmaxf(amax, fabsf(bf16_bits_to_f32(src_bf16[d])));
    }
    amax = warp_reduce_max(amax);
    const float qmax = bits == 4 ? 7.0f : 1.0f;
    const float scale = amax > 0.0f ? (amax / qmax) : 0.0f;
    const float inv_s = scale > 0.0f ? (1.0f / scale) : 0.0f;
    const int tok_bytes = bits == 4 ? (head_dim / 2 + 2) : (head_dim / 4 + 2);
    uint8_t* dst = blk + static_cast<std::size_t>(in_p) * tok_bytes;
    if (lane == 0) {
        const __half h = f32_to_f16_sat(scale);
        *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(h);
    }
    uint8_t* pay = dst + 2;
    if (bits == 4) {
        for (int p = lane; p < head_dim / 2; p += 32) {
            const int q0 = max(-7, min(7, __float2int_rn(bf16_bits_to_f32(src_bf16[2 * p]) * inv_s)));
            const int q1 =
                max(-7, min(7, __float2int_rn(bf16_bits_to_f32(src_bf16[2 * p + 1]) * inv_s)));
            pay[p] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    } else {
        for (int p = lane; p < head_dim / 4; p += 32) {
            uint8_t b = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q =
                    max(-1, min(1, __float2int_rn(bf16_bits_to_f32(src_bf16[4 * p + k]) * inv_s)));
                b |= static_cast<uint8_t>((q + 1) << (2 * k));
            }
            pay[p] = b;
        }
    }
}

__device__ __forceinline__ void kv_load_head_row(kv::Format fmt, bool is_v, int64_t pos, int kv_len,
                                                 int g, int kv_heads, int head_dim,
                                                 const void* cache, const int32_t* block_table,
                                                 int64_t page_stride_bytes, const void* sink,
                                                 const void* win, float* dst_smem) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (dev_is_sealed(fmt)) {
        if (sink != nullptr && pos < kv::k_seal_sink_tokens) {
            const auto* src = static_cast<const uint16_t*>(sink) +
                              ((static_cast<std::size_t>(g) * kv::k_seal_sink_tokens +
                                static_cast<std::size_t>(pos)) *
                               static_cast<std::size_t>(head_dim));
            #pragma unroll 1
            for (int d = lane; d < head_dim; d += 32) dst_smem[d] = bf16_bits_to_f32(src[d]);
            return;
        }
        if (win != nullptr && pos >= static_cast<int64_t>(kv_len - kv::k_seal_ring_tokens)) {
            const int wslot = static_cast<int>(pos & (kv::k_seal_ring_tokens - 1));
            const auto* src = static_cast<const uint16_t*>(win) +
                              ((static_cast<std::size_t>(g) * kv::k_seal_ring_tokens +
                                static_cast<std::size_t>(wslot)) *
                               static_cast<std::size_t>(head_dim));
            #pragma unroll 1
            for (int d = lane; d < head_dim; d += 32) dst_smem[d] = bf16_bits_to_f32(src[d]);
            return;
        }
    }

    if (fmt == kv::Format::bf16) {
        const int64_t page = pos >> 4;
        const int64_t in_p = pos & 15;
        const int64_t phys = block_table != nullptr ? static_cast<int64_t>(block_table[page]) : page;
        const int64_t stride = page_stride_bytes > 0
                                   ? page_stride_bytes
                                   : static_cast<int64_t>(16 * kv_heads * head_dim * 2);
        const auto* src =
            reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(cache) + phys * stride) +
            (static_cast<std::size_t>(in_p) * kv_heads + g) * head_dim;
        #pragma unroll 1
        for (int d = lane; d < head_dim; d += 32) dst_smem[d] = bf16_bits_to_f32(src[d]);
        return;
    }

    if (fmt == kv::Format::fp8) {
        const int64_t page = pos >> 4;
        const int64_t in_p = pos & 15;
        const int64_t phys = block_table != nullptr ? static_cast<int64_t>(block_table[page]) : page;
        const int64_t stride = page_stride_bytes > 0
                                   ? page_stride_bytes
                                   : static_cast<int64_t>(16 * kv_heads * head_dim);
        const uint8_t* src = static_cast<const uint8_t*>(cache) + phys * stride +
                             (static_cast<std::size_t>(in_p) * kv_heads + g) * head_dim;
        #pragma unroll 1
        for (int d = lane; d < head_dim; d += 32) {
            dst_smem[d] = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(src[d])).x;
        }
        return;
    }

    const int bits = kv_quant_bits(fmt, is_v, head_dim);
    const int in_p = static_cast<int>(pos & 15);
    const uint8_t* blk = kv_block_ptr_c(cache, pos, g, kv_heads, head_dim, fmt, is_v, block_table,
                                        page_stride_bytes);
    const int tok_bytes = bits == 4 ? (head_dim / 2 + 2) : (head_dim / 4 + 2);
    const uint8_t* src = blk + static_cast<std::size_t>(in_p) * tok_bytes;
    const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(src)));
    const uint8_t* pay = src + 2;
    if (bits == 4) {
        #pragma unroll 1
        for (int d = lane; d < head_dim; d += 32) {
            const uint8_t packed = pay[d >> 1];
            int nib = (d & 1) ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
            if (nib >= 8) nib -= 16;
            dst_smem[d] = static_cast<float>(nib) * scale;
        }
        return;
    }
    #pragma unroll 1
    for (int d = lane; d < head_dim; d += 32) {
        const uint8_t packed = pay[d >> 2];
        const int q = static_cast<int>((packed >> (2 * (d & 3))) & 0x03) - 1;
        dst_smem[d] = static_cast<float>(q) * scale;
    }
}

__device__ __forceinline__ float kv_load_elem(kv::Format fmt, bool is_v, int64_t pos, int kv_len,
                                              int g, int d, int kv_heads, int head_dim,
                                              const void* cache, const int32_t* block_table,
                                              int64_t page_stride_bytes, const void* sink,
                                              const void* win) {
    if (dev_is_sealed(fmt)) {
        if (sink != nullptr && pos < kv::k_seal_sink_tokens) {
            const auto* src = static_cast<const uint16_t*>(sink) +
                              ((static_cast<std::size_t>(g) * kv::k_seal_sink_tokens +
                                static_cast<std::size_t>(pos)) *
                               static_cast<std::size_t>(head_dim));
            return bf16_bits_to_f32(src[d]);
        }
        if (win != nullptr && pos >= static_cast<int64_t>(kv_len - kv::k_seal_ring_tokens)) {
            const int wslot = static_cast<int>(pos & (kv::k_seal_ring_tokens - 1));
            const auto* src = static_cast<const uint16_t*>(win) +
                              ((static_cast<std::size_t>(g) * kv::k_seal_ring_tokens +
                                static_cast<std::size_t>(wslot)) *
                               static_cast<std::size_t>(head_dim));
            return bf16_bits_to_f32(src[d]);
        }
    }

    if (fmt == kv::Format::bf16) {
        const int64_t page = pos >> 4;
        const int64_t in_p = pos & 15;
        const int64_t phys = block_table != nullptr ? static_cast<int64_t>(block_table[page]) : page;
        const int64_t stride = page_stride_bytes > 0
                                   ? page_stride_bytes
                                   : static_cast<int64_t>(16 * kv_heads * head_dim * 2);
        const auto* src =
            reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(cache) + phys * stride) +
            (static_cast<std::size_t>(in_p) * kv_heads + g) * head_dim;
        return bf16_bits_to_f32(src[d]);
    }

    if (fmt == kv::Format::fp8) {
        const int64_t page = pos >> 4;
        const int64_t in_p = pos & 15;
        const int64_t phys = block_table != nullptr ? static_cast<int64_t>(block_table[page]) : page;
        const int64_t stride = page_stride_bytes > 0
                                   ? page_stride_bytes
                                   : static_cast<int64_t>(16 * kv_heads * head_dim);
        const uint8_t b = (static_cast<const uint8_t*>(cache) + phys * stride)[
            (static_cast<std::size_t>(in_p) * kv_heads + g) * head_dim + d];
        return fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(b)).x;
    }

    const int bits = kv_quant_bits(fmt, is_v, head_dim);
    const int in_p = static_cast<int>(pos & 15);
    const uint8_t* blk = kv_block_ptr_c(cache, pos, g, kv_heads, head_dim, fmt, is_v, block_table,
                                        page_stride_bytes);
    const int tok_bytes = bits == 4 ? (head_dim / 2 + 2) : (head_dim / 4 + 2);
    const uint8_t* src = blk + static_cast<std::size_t>(in_p) * tok_bytes;
    const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(src)));
    const uint8_t* pay = src + 2;
    if (bits == 4) {
        const uint8_t packed = pay[d >> 1];
        int nib = (d & 1) ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
        if (nib >= 8) nib -= 16;
        return static_cast<float>(nib) * scale;
    }
    const uint8_t packed = pay[d >> 2];
    const int q = static_cast<int>((packed >> (2 * (d & 3))) & 0x03) - 1;
    return static_cast<float>(q) * scale;
}

__global__ void __launch_bounds__(k_nt, 1)
mix_kernel(kernels::dense::Mix a, int hidden) {
    __shared__ float sm[k_nw];
    __shared__ float scores[8];
    __shared__ float rinv[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= a.m) return;

    const std::size_t row_off = static_cast<std::size_t>(row) * hidden;
    const int ns = a.nblocks + 1;

    float edit_dot = 0.0f;
    float det_dot = 0.0f;
    if (a.write != nullptr && a.visit.has_ablation()) {
        for (int c = tid; c < hidden; c += k_nt) {
            const float wv = a.write[row_off + c];
            if (a.visit.ablation_dir != nullptr) edit_dot += wv * a.visit.ablation_dir[c];
            if (a.visit.ablation == edit::AblationKind::detected &&
                a.visit.ablation_detector != nullptr) {
                det_dot += wv * a.visit.ablation_detector[c];
            }
        }
        edit_dot = block_sum_256(edit_dot, sm);
        if (a.visit.ablation == edit::AblationKind::detected) {
            det_dot = block_sum_256(det_dot, sm);
        }
    }

    float abl_scale = 0.0f;
    if (a.write != nullptr && a.visit.has_ablation()) {
        if (a.visit.ablation == edit::AblationKind::plain) {
            abl_scale = edit_dot;
        } else if (a.visit.ablation == edit::AblationKind::gated &&
                   a.visit.ablation_params != nullptr) {
            const float thr = a.visit.ablation_params[0];
            const float steep = a.visit.ablation_params[1];
            const float gate = 1.0f / (1.0f + expf(-steep * (edit_dot - thr)));
            abl_scale = edit_dot * gate;
        } else if (a.visit.ablation == edit::AblationKind::detected &&
                   a.visit.ablation_params != nullptr) {
            const float thr = a.visit.ablation_params[0];
            const float steep = a.visit.ablation_params[1];
            const float gate = 1.0f / (1.0f + expf(-steep * (det_dot - thr)));
            abl_scale = edit_dot * gate;
        }
    }

    auto load_cur = [&](int c) -> float {
        float nw = a.base != nullptr ? a.base[row_off + c] : 0.0f;
        if (a.write != nullptr) {
            float y = a.write[row_off + c];
            if (a.visit.has_ablation() && a.visit.ablation_dir != nullptr) {
                y -= abl_scale * a.visit.ablation_dir[c];
            }
            if (a.visit.has_steer()) {
                y += a.visit.steer_alpha * a.visit.steer_vec[c];
            }
            nw = a.base != nullptr ? (nw + y) : y;
        }
        return nw;
    };

    for (int c = tid; c < hidden; c += k_nt) {
        const float nw = load_cur(c);
        if (a.partial_out != nullptr) a.partial_out[row_off + c] = nw;
        if (a.new_bf16 != nullptr) {
            static_cast<uint16_t*>(a.new_bf16)[static_cast<std::size_t>(row) * a.new_bf16_stride + c] =
                f32_to_bf16_bits(nw);
        }
    }

    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        const kernels::dense::MixRowCopy cp = (ci == 0) ? a.copies[0] : a.copies[1];
        if (cp.dst != nullptr && cp.src != nullptr) {
            const float* src = cp.src + static_cast<std::size_t>(row) * cp.src_stride;
            float* dst = cp.dst + static_cast<std::size_t>(row) * cp.dst_stride;
            for (int c = tid; c < cp.cols; c += k_nt) dst[c] = src[c];
        }
    }
    __syncthreads();

    if (ns == 1 && a.queries_count == 1) {
        if (a.out_f32 != nullptr) {
            for (int c = tid; c < hidden; c += k_nt) a.out_f32[row_off + c] = load_cur(c);
        }
        if (a.out_bf16 != nullptr) {
            float ss = 0.0f;
            for (int c = tid; c < hidden; c += k_nt) {
                const float v = load_cur(c);
                ss += v * v;
            }
            const float r = rsqrtf(block_sum_256(ss, sm) / static_cast<float>(hidden) + k_eps);
            auto* ob = static_cast<uint16_t*>(a.out_bf16) + row_off;
            for (int c = tid; c < hidden; c += k_nt) {
                const uint16_t b = f32_to_bf16_bits(load_cur(c) * r * a.norm_w[c]);
                ob[c] = b;
                if (a.out_copy != nullptr) {
                    static_cast<uint16_t*>(a.out_copy)[
                        static_cast<std::size_t>(row) * a.out_copy_stride + c] = b;
                }
            }
        }
        return;
    }

    for (int s = 0; s < ns; ++s) {
        float ss = 0.0f;
        for (int c = tid; c < hidden; c += k_nt) {
            const float v = (s < ns - 1) ? a.blocks[s][row_off + c] : load_cur(c);
            ss += v * v;
        }
        const float tot = block_sum_256(ss, sm);
        if (tid == 0) rinv[s] = rsqrtf(tot / static_cast<float>(hidden) + k_eps);
    }
    __syncthreads();

    for (int q = 0; q < a.queries_count; ++q) {
        const float* qvec = a.queries + static_cast<std::size_t>(q) * hidden;
        for (int s = 0; s < ns; ++s) {
            float dp = 0.0f;
            for (int c = tid; c < hidden; c += k_nt) {
                const float v = (s < ns - 1) ? a.blocks[s][row_off + c] : load_cur(c);
                dp += v * qvec[c];
            }
            const float tot = block_sum_256(dp, sm);
            if (tid == 0) scores[s] = tot * rinv[s];
        }
        __syncthreads();
        if (tid == 0) {
            float mx = scores[0];
            for (int s = 1; s < ns; ++s) mx = fmaxf(mx, scores[s]);
            float denom = 0.0f;
            for (int s = 0; s < ns; ++s) {
                scores[s] = expf(scores[s] - mx);
                denom += scores[s];
            }
            const float inv_d = 1.0f / denom;
            for (int s = 0; s < ns; ++s) scores[s] *= inv_d;
        }
        __syncthreads();

        float ss_out = 0.0f;
        for (int c = tid; c < hidden; c += k_nt) {
            float o = 0.0f;
            for (int s = 0; s < ns; ++s) {
                const float v = (s < ns - 1) ? a.blocks[s][row_off + c] : load_cur(c);
                o += scores[s] * (v * rinv[s]);
            }
            if (a.out_f32 != nullptr) {
                a.out_f32[static_cast<std::size_t>(q) * a.m * hidden + row_off + c] = o;
            }
            if (a.out_bf16 != nullptr) ss_out += o * o;
        }
        if (a.out_bf16 != nullptr) {
            const float r = rsqrtf(block_sum_256(ss_out, sm) / static_cast<float>(hidden) + k_eps);
            const float* nw = a.norm_w + static_cast<std::size_t>(q) * hidden;
            auto* ob = static_cast<uint16_t*>(a.out_bf16) +
                       static_cast<std::size_t>(q) * a.m * hidden + row_off;
            for (int c = tid; c < hidden; c += k_nt) {
                float o = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    const float v = (s < ns - 1) ? a.blocks[s][row_off + c] : load_cur(c);
                    o += scores[s] * (v * rinv[s]);
                }
                const uint16_t b = f32_to_bf16_bits(o * r * nw[c]);
                ob[c] = b;
                if (a.out_copy != nullptr && q == 0) {
                    static_cast<uint16_t*>(a.out_copy)[
                        static_cast<std::size_t>(row) * a.out_copy_stride + c] = b;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(k_nt)
gate_inputs_kernel(kernels::dense::GateRows rows, int tokens, int hidden, uint16_t* __restrict__ gin) {
    __shared__ float sm[k_nw];
    const int idx = static_cast<int>(blockIdx.x);
    const int g = idx / tokens;
    const int t = idx - g * tokens;
    const int tid = static_cast<int>(threadIdx.x);
    const float* hg = g == 0 ? rows.h[0] : (g == 1 ? rows.h[1] : rows.h[2]);
    const float* mg = g == 0 ? rows.msg[0] : (g == 1 ? rows.msg[1] : rows.msg[2]);
    const std::size_t off = static_cast<std::size_t>(t) * hidden;

    float sh = 0.0f;
    float s_msg = 0.0f;
    for (int c = tid; c < hidden; c += k_nt) {
        const float hv = hg[off + c];
        const float mv = mg[off + c];
        sh += hv * hv;
        s_msg += mv * mv;
    }
    const float rh = rsqrtf(block_sum_256(sh, sm) / static_cast<float>(hidden) + k_eps);
    const float rm = rsqrtf(block_sum_256(s_msg, sm) / static_cast<float>(hidden) + k_eps);
    uint16_t* dst = gin + static_cast<std::size_t>(idx) * 2 * hidden;
    for (int c = tid; c < hidden; c += k_nt) {
        dst[c] = f32_to_bf16_bits(hg[off + c] * rh);
        dst[hidden + c] = f32_to_bf16_bits(mg[off + c] * rm);
    }
}

__global__ void __launch_bounds__(k_nt)
gate_apply_kernel(const float* __restrict__ h, const float* __restrict__ msg,
                  const float* __restrict__ f, const float* __restrict__ gn,
                  const float* __restrict__ norm_w, int hidden, uint16_t* __restrict__ out) {
    __shared__ float sm[k_nw];
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t off = static_cast<std::size_t>(t) * hidden;
    float ss = 0.0f;
    for (int c = tid; c < hidden; c += k_nt) {
        const float y =
            (1.0f - tanhf(f[off + c])) * h[off + c] + tanhf(gn[off + c]) * msg[off + c];
        ss += y * y;
    }
    const float r = rsqrtf(block_sum_256(ss, sm) / static_cast<float>(hidden) + k_eps);
    for (int c = tid; c < hidden; c += k_nt) {
        const float y =
            (1.0f - tanhf(f[off + c])) * h[off + c] + tanhf(gn[off + c]) * msg[off + c];
        out[off + c] = f32_to_bf16_bits(y * r * norm_w[c]);
    }
}

__global__ void __launch_bounds__(k_nt)
softcap_kernel(float* __restrict__ logits, std::size_t elems, float cap, float inv_cap) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_nt + static_cast<std::size_t>(threadIdx.x);
    if (idx < elems) logits[idx] = cap * tanhf(logits[idx] * inv_cap);
}

__global__ void __launch_bounds__(k_nt)
put_rows_kernel(const uint16_t* __restrict__ src, int count, int hidden, float* __restrict__ dst) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_nt + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(count) * hidden;
    if (idx < total) dst[idx] = bf16_bits_to_f32(src[idx]);
}

__global__ void __launch_bounds__(k_nt)
store_tap_kernel(const float* __restrict__ src, int tokens, int hidden, uint16_t* __restrict__ out,
                 int64_t stride) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= tokens) return;
    for (int c = static_cast<int>(threadIdx.x); c < hidden; c += k_nt) {
        out[static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) + c] =
            f32_to_bf16_bits(src[static_cast<std::size_t>(row) * hidden + c]);
    }
}

__global__ void __launch_bounds__(k_nt)
static_conv_decode_kernel(const uint16_t* __restrict__ x, int m, int cols,
                          const float* __restrict__ w, float* __restrict__ st,
                          float* __restrict__ out, float* __restrict__ hist,
                          const uint64_t* __restrict__ tree_mask) {
    const int c = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    if (c >= cols) return;
    const float w0 = w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = w[static_cast<std::size_t>(c) * 4 + 3];
    const float s0 = st[static_cast<std::size_t>(0) * cols + c];
    const float s1 = st[static_cast<std::size_t>(1) * cols + c];
    const float s2 = st[static_cast<std::size_t>(2) * cols + c];

    auto read_x = [&](int idx) -> float {
        return bf16_bits_to_f32(x[static_cast<std::size_t>(idx) * cols + c]);
    };
    auto read_pre = [&](int pre) -> float { return pre == 2 ? s2 : (pre == 1 ? s1 : s0); };
    auto read_lin = [&](int idx) -> float {
        return idx >= 0 ? read_x(idx) : read_pre(3 + idx);
    };

    if (hist != nullptr) {
        for (int r = 0; r < m; ++r) {
            hist[static_cast<std::size_t>(r) * cols + c] = read_x(r);
        }
    }

    for (int r = 0; r < m; ++r) {
        const float v0 = read_x(r);
        float v1 = 0.0f;
        float v2 = 0.0f;
        float v3 = 0.0f;
        if (tree_mask != nullptr) {
            const uint64_t mask = tree_mask[r];
            int a0 = -1;
            int a1 = -1;
            int a2 = -1;
            int found = 0;
            for (int p = r - 1; p >= 0 && found < 3; --p) {
                if ((mask >> p) & 1ULL) {
                    if (found == 0) a0 = p;
                    else if (found == 1) a1 = p;
                    else a2 = p;
                    ++found;
                }
            }
            v1 = found > 0 ? read_x(a0) : read_pre(2);
            v2 = found > 1 ? read_x(a1) : read_pre(2 - (1 - found));
            v3 = found > 2 ? read_x(a2) : read_pre(2 - (2 - found));
        } else {
            v1 = read_lin(r - 1);
            v2 = read_lin(r - 2);
            v3 = read_lin(r - 3);
        }
        float acc = __fmul_rn(w0, v3);
        acc = __fadd_rn(acc, __fmul_rn(w1, v2));
        acc = __fadd_rn(acc, __fmul_rn(w2, v1));
        acc = __fadd_rn(acc, __fmul_rn(w3, v0));
        out[static_cast<std::size_t>(r) * cols + c] = __fmul_rn(__fadd_rn(acc, v0), k_inv_sqrt5);
    }

    st[static_cast<std::size_t>(0) * cols + c] = read_lin(m - 3);
    st[static_cast<std::size_t>(1) * cols + c] = read_lin(m - 2);
    st[static_cast<std::size_t>(2) * cols + c] = read_lin(m - 1);
}

__global__ void __launch_bounds__(128)
attn_prep_qrel_kernel(AttnPrepArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= a.tokens || h >= a.arch.q_heads) return;

    const int base_pos = a.pos_dev != nullptr ? static_cast<int>(*a.pos_dev) : a.pos0;
    const int delta = a.pos_delta != nullptr ? static_cast<int>(a.pos_delta[t]) : t;
    const float tau = log_scale_tau_dyn(base_pos + delta, a.log_scaling);
    const std::size_t p_off = static_cast<std::size_t>(t) * a.proj_ld;

    const int hd = a.arch.head_dim;
    const int q_off = dev_seg_begin(a.arch, Seg::q) + h * hd;
    float q_ss = 0.0f;
    for (int d = lane; d < hd; d += 32) {
        const float qv = read_proj_elem(a.proj, a.proj_is_f32, p_off + q_off + d) *
                         a.q_scale[h * hd + d];
        q_ss += qv * qv;
    }
    const float qf = clip_factor_dyn(warp_reduce_sum(q_ss), k_clip_qk);
    uint16_t* q_dst = a.q_out + (static_cast<std::size_t>(t) * a.arch.q_heads + h) * hd;
    for (int d = lane; d < hd; d += 32) {
        float qv = read_proj_elem(a.proj, a.proj_is_f32, p_off + q_off + d) *
                   a.q_scale[h * hd + d];
        qv = round_bf16(qv * qf);
        if (a.log_scaling) qv = round_bf16(qv * tau);
        q_dst[d] = f32_to_bf16_bits(qv);
    }

    const int d_rel = a.arch.d_rel;
    const int r_off = dev_seg_begin(a.arch, Seg::rel) + h * d_rel;
    float r_ss = 0.0f;
    for (int d = lane; d < d_rel; d += 32) {
        const float rv = read_proj_elem(a.proj, a.proj_is_f32, p_off + r_off + d) *
                         a.r_scale[h * d_rel + d];
        r_ss += rv * rv;
    }
    const float rf = clip_factor_dyn(warp_reduce_sum(r_ss), k_clip_rel);
    uint16_t* r_dst = a.rel_out + (static_cast<std::size_t>(t) * a.arch.q_heads + h) * d_rel;
    for (int d = lane; d < d_rel; d += 32) {
        float rv = read_proj_elem(a.proj, a.proj_is_f32, p_off + r_off + d) *
                   a.r_scale[h * d_rel + d];
        rv = round_bf16(rv * rf);
        if (a.log_scaling) rv = round_bf16(rv * tau);
        r_dst[d] = f32_to_bf16_bits(rv);
    }
}

__global__ void __launch_bounds__(32)
attn_prep_kv_kernel(AttnPrepArgs a) {
    const int g = static_cast<int>(blockIdx.x);
    const int is_v = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int hd = a.arch.head_dim;
    const int kv_dim = dev_kv_dim(a.arch);
    if (g >= a.arch.kv_heads) return;

    const int seg_off = dev_seg_begin(a.arch, is_v ? Seg::v : Seg::k) + g * hd;
    const int dyn_off = dev_seg_begin(a.arch, is_v ? Seg::v_dyn : Seg::k_dyn) + g * 4;
    const float* conv_w = is_v ? a.v_conv : a.k_conv;
    float* conv_st = is_v ? a.conv_v_state : a.conv_k_state;
    uint16_t* out = is_v ? a.v_out : a.k_out;

    auto read_raw = [&](int t, int d) -> float {
        return read_proj_elem(a.proj, a.proj_is_f32,
                              static_cast<std::size_t>(t) * a.proj_ld + seg_off + d);
    };
    auto read_hist = [&](int t_idx, int d) -> float {
        if (t_idx >= 0) return read_raw(t_idx, d);
        const int pre = 3 + t_idx;
        return conv_st[static_cast<std::size_t>(pre) * kv_dim + g * hd + d];
    };

    for (int t = 0; t < a.tokens; ++t) {
        int a0 = -1;
        int a1 = -1;
        int a2 = -1;
        int found = 0;
        if (a.tree_mask != nullptr) {
            const uint64_t mask = a.tree_mask[t];
            for (int p = t - 1; p >= 0 && found < 3; --p) {
                if ((mask >> p) & 1ULL) {
                    if (found == 0) a0 = p;
                    else if (found == 1) a1 = p;
                    else a2 = p;
                    ++found;
                }
            }
        }
        float ss = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            const float v0 = read_raw(t, d);
            float v1 = 0.0f;
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (a.tree_mask != nullptr) {
                v1 = found > 0
                         ? read_raw(a0, d)
                         : conv_st[static_cast<std::size_t>(2) * kv_dim + g * hd + d];
                v2 = found > 1
                         ? read_raw(a1, d)
                         : conv_st[static_cast<std::size_t>(2 - (1 - found)) * kv_dim + g * hd + d];
                v3 = found > 2
                         ? read_raw(a2, d)
                         : conv_st[static_cast<std::size_t>(2 - (2 - found)) * kv_dim + g * hd + d];
            } else {
                v1 = read_hist(t - 1, d);
                v2 = read_hist(t - 2, d);
                v3 = read_hist(t - 3, d);
            }
            float y = 0.0f;
            if (a.full) {
                const std::size_t p_off = static_cast<std::size_t>(t) * a.proj_ld;
                const float w0 = conv_w[static_cast<std::size_t>(0) * kv_dim + g * hd + d];
                const float w1 = conv_w[static_cast<std::size_t>(1) * kv_dim + g * hd + d];
                const float w2 = conv_w[static_cast<std::size_t>(2) * kv_dim + g * hd + d];
                const float w3 = conv_w[static_cast<std::size_t>(3) * kv_dim + g * hd + d];
                const float d0 = read_proj_elem(a.proj, a.proj_is_f32, p_off + dyn_off + 0);
                const float d1 = read_proj_elem(a.proj, a.proj_is_f32, p_off + dyn_off + 1);
                const float d2 = read_proj_elem(a.proj, a.proj_is_f32, p_off + dyn_off + 2);
                const float d3 = read_proj_elem(a.proj, a.proj_is_f32, p_off + dyn_off + 3);
                float o = __fmul_rn(__fadd_rn(w0, d0), v0);
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(w1, d1), v1));
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(w2, d2), v2));
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(w3, d3), v3));
                y = round_bf16(__fmul_rn(__fadd_rn(o, v0), k_inv_3));
            } else {
                const float* ws = conv_w + static_cast<std::size_t>(g * hd + d) * 4;
                float o = __fmul_rn(ws[0], v3);
                o = __fadd_rn(o, __fmul_rn(ws[1], v2));
                o = __fadd_rn(o, __fmul_rn(ws[2], v1));
                o = __fadd_rn(o, __fmul_rn(ws[3], v0));
                y = round_bf16(__fmul_rn(__fadd_rn(o, v0), k_inv_sqrt5));
            }
            out[(static_cast<std::size_t>(t) * a.arch.kv_heads + g) * hd + d] = f32_to_bf16_bits(y);
            ss += y * y;
        }
        const float nf = is_v ? rsqrtf(warp_reduce_sum(ss) / static_cast<float>(hd) + k_eps)
                              : clip_factor_dyn(warp_reduce_sum(ss), k_clip_qk);
        for (int d = lane; d < hd; d += 32) {
            uint16_t& dst = out[(static_cast<std::size_t>(t) * a.arch.kv_heads + g) * hd + d];
            dst = f32_to_bf16_bits(round_bf16(bf16_bits_to_f32(dst) * nf));
        }
    }

    if (a.update_conv_state && a.tokens > 0) {
        for (int d = lane; d < hd; d += 32) {
            const float n0 = read_hist(a.tokens - 3, d);
            const float n1 = read_hist(a.tokens - 2, d);
            const float n2 = read_hist(a.tokens - 1, d);
            conv_st[static_cast<std::size_t>(0) * kv_dim + g * hd + d] = n0;
            conv_st[static_cast<std::size_t>(1) * kv_dim + g * hd + d] = n1;
            conv_st[static_cast<std::size_t>(2) * kv_dim + g * hd + d] = n2;
        }
    }
}

__global__ void __launch_bounds__(k_nt)
ring_update_kernel(const uint16_t* __restrict__ k_in, const uint16_t* __restrict__ v_in, int pos0,
                   const int64_t* __restrict__ pos_dev, int tokens, uint16_t* __restrict__ k_ring,
                   uint16_t* __restrict__ v_ring, int64_t* __restrict__ ring_pos, int window,
                   int kv_dim) {
    const int base_pos = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos0;
    const int first = tokens > window ? (tokens - window) : 0;
    const int t = first + static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const int64_t p = static_cast<int64_t>(base_pos + t);
    const int slot = static_cast<int>(p % window);
    for (int c = static_cast<int>(threadIdx.x); c < kv_dim; c += k_nt) {
        k_ring[static_cast<std::size_t>(slot) * kv_dim + c] =
            k_in[static_cast<std::size_t>(t) * kv_dim + c];
        v_ring[static_cast<std::size_t>(slot) * kv_dim + c] =
            v_in[static_cast<std::size_t>(t) * kv_dim + c];
    }
    if (threadIdx.x == 0) ring_pos[slot] = p;
}

__global__ void __launch_bounds__(32)
pack_kv_kernel(kv::Format fmt, const uint16_t* __restrict__ k_in,
               const uint16_t* __restrict__ v_in, int tokens, int64_t pos0,
               const int64_t* __restrict__ pos_dev, const int32_t* __restrict__ block_table,
               int64_t k_stride, int64_t v_stride, void* k_cache, void* v_cache, void* k_sink,
               void* v_sink, void* k_win, void* v_win, int kv_heads, int head_dim) {
    const int t = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    if (t >= tokens || g >= kv_heads) return;
    const int64_t p = (pos_dev != nullptr ? *pos_dev : pos0) + t;
    const uint16_t* ks = k_in + (static_cast<std::size_t>(t) * kv_heads + g) * head_dim;
    const uint16_t* vs = v_in + (static_cast<std::size_t>(t) * kv_heads + g) * head_dim;
    kv_store_one_head_token(fmt, false, ks, p, g, kv_heads, head_dim, k_cache, block_table,
                            k_stride, k_sink, k_win);
    kv_store_one_head_token(fmt, true, vs, p, g, kv_heads, head_dim, v_cache, block_table, v_stride,
                            v_sink, v_win);
}

__global__ void __launch_bounds__(32)
attn_eval_kernel(AttnEvalArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= a.tokens || h >= a.arch.q_heads) return;

    const int hd = a.arch.head_dim;
    const int gqa = a.arch.q_heads / a.arch.kv_heads;
    const int g = h / gqa;
    const int base_pos = a.pos_dev != nullptr ? static_cast<int>(*a.pos_dev) : a.pos0;
    const int delta = a.pos_delta != nullptr ? static_cast<int>(a.pos_delta[t]) : t;
    const int q_pos = base_pos + delta;
    const float q_scale = rsqrtf(static_cast<float>(hd));

    const uint16_t* q_row = a.q_bf16 + (static_cast<std::size_t>(t) * a.arch.q_heads + h) * hd;
    const uint16_t* rel_row =
        a.rel_bf16 + (static_cast<std::size_t>(t) * a.arch.q_heads + h) * a.arch.d_rel;
    const std::size_t p_off = static_cast<std::size_t>(t) * a.proj_ld;
    const float sink_logit =
        read_proj_elem(a.proj, a.proj_is_f32, p_off + dev_seg_begin(a.arch, Seg::sink) + h);

    auto rel_bias = [&](int dist) -> float {
        if (dist < 0 || dist >= a.arch.rel_extent) return 0.0f;
        float b = 0.0f;
        for (int c = 0; c < a.arch.d_rel; ++c) {
            b += bf16_bits_to_f32(rel_row[c]) *
                 a.rel_proj[static_cast<std::size_t>(c) * a.arch.rel_extent + dist];
        }
        return b;
    };

    float m_max = sink_logit;
    float l_sum = 1.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    auto attend_kv = [&](float score, float v0, float v1, float v2, float v3) {
        const float new_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_m);
        const float w = expf(score - new_m);
        l_sum = l_sum * alpha + w;
        acc0 = acc0 * alpha + w * v0;
        acc1 = acc1 * alpha + w * v1;
        acc2 = acc2 * alpha + w * v2;
        acc3 = acc3 * alpha + w * v3;
        m_max = new_m;
    };

    const int kv_len = base_pos + a.tokens;
    const bool use_tree = (a.tree_mask != nullptr);
    const uint64_t tmask = use_tree ? a.tree_mask[t] : 0ULL;

    if (a.full) {
        const int past_end = use_tree ? base_pos : (q_pos + 1);
        for (int kp = 0; kp < past_end; ++kp) {
            float dot = 0.0f;
            float v_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int rep = 0; rep < 4; ++rep) {
                const int d = lane + 32 * rep;
                if (d < hd) {
                    const float kv =
                        (a.cur_k_bf16 != nullptr && kp >= base_pos)
                            ? bf16_bits_to_f32(
                                  a.cur_k_bf16[(static_cast<std::size_t>(kp - base_pos) *
                                                    a.arch.kv_heads +
                                                g) *
                                                   hd +
                                               d])
                            : kv_load_elem(a.format, false, kp, kv_len, g, d, a.arch.kv_heads, hd,
                                           a.k_cache, a.block_table, a.k_page_stride_bytes,
                                           a.k_sink, a.k_win);
                    const float vv =
                        (a.cur_v_bf16 != nullptr && kp >= base_pos)
                            ? bf16_bits_to_f32(
                                  a.cur_v_bf16[(static_cast<std::size_t>(kp - base_pos) *
                                                    a.arch.kv_heads +
                                                g) *
                                                   hd +
                                               d])
                            : kv_load_elem(a.format, true, kp, kv_len, g, d, a.arch.kv_heads, hd,
                                           a.v_cache, a.block_table, a.v_page_stride_bytes,
                                           a.v_sink, a.v_win);
                    dot += bf16_bits_to_f32(q_row[d]) * kv;
                    v_val[rep] = vv;
                }
            }
            const float score = warp_reduce_sum(dot) * q_scale + rel_bias(q_pos - kp);
            attend_kv(score, v_val[0], v_val[1], v_val[2], v_val[3]);
        }
        if (use_tree) {
            for (int r = 0; r < a.tokens; ++r) {
                if (((tmask >> r) & 1ULL) == 0ULL) continue;
                const int kp = base_pos + static_cast<int>(a.pos_delta[r]);
                float dot = 0.0f;
                float v_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int rep = 0; rep < 4; ++rep) {
                    const int d = lane + 32 * rep;
                    if (d < hd) {
                        const float kv =
                            a.cur_k_bf16 != nullptr
                                ? bf16_bits_to_f32(
                                      a.cur_k_bf16[(static_cast<std::size_t>(r) * a.arch.kv_heads +
                                                    g) *
                                                       hd +
                                                   d])
                                : kv_load_elem(a.format, false, base_pos + r, kv_len, g, d,
                                               a.arch.kv_heads, hd, a.k_cache, a.block_table,
                                               a.k_page_stride_bytes, a.k_sink, a.k_win);
                        const float vv =
                            a.cur_v_bf16 != nullptr
                                ? bf16_bits_to_f32(
                                      a.cur_v_bf16[(static_cast<std::size_t>(r) * a.arch.kv_heads +
                                                    g) *
                                                       hd +
                                                   d])
                                : kv_load_elem(a.format, true, base_pos + r, kv_len, g, d,
                                               a.arch.kv_heads, hd, a.v_cache, a.block_table,
                                               a.v_page_stride_bytes, a.v_sink, a.v_win);
                        dot += bf16_bits_to_f32(q_row[d]) * kv;
                        v_val[rep] = vv;
                    }
                }
                const float score = warp_reduce_sum(dot) * q_scale + rel_bias(q_pos - kp);
                attend_kv(score, v_val[0], v_val[1], v_val[2], v_val[3]);
            }
        }
    } else {
        const int win = a.arch.window;
        const int kv_dim = dev_kv_dim(a.arch);
        const int start_p = max(0, q_pos - win + 1);
        const auto* kr = static_cast<const uint16_t*>(a.k_cache);
        const auto* vr = static_cast<const uint16_t*>(a.v_cache);
        const int past_end = use_tree ? base_pos : (q_pos + 1);
        for (int kp = start_p; kp < past_end; ++kp) {
            const bool from_cur = (a.cur_k_bf16 != nullptr && kp >= base_pos);
            if (!from_cur && a.ring_pos != nullptr) {
                if (a.ring_pos[kp % win] != kp) continue;
            }
            float dot = 0.0f;
            float v_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int rep = 0; rep < 4; ++rep) {
                const int d = lane + 32 * rep;
                if (d < hd) {
                    const uint16_t kb =
                        from_cur
                            ? a.cur_k_bf16[(static_cast<std::size_t>(kp - base_pos) *
                                                a.arch.kv_heads +
                                            g) *
                                               hd +
                                           d]
                            : kr[static_cast<std::size_t>(kp % win) * kv_dim + g * hd + d];
                    const uint16_t vb =
                        from_cur
                            ? a.cur_v_bf16[(static_cast<std::size_t>(kp - base_pos) *
                                                a.arch.kv_heads +
                                            g) *
                                               hd +
                                           d]
                            : vr[static_cast<std::size_t>(kp % win) * kv_dim + g * hd + d];
                    dot += bf16_bits_to_f32(q_row[d]) * bf16_bits_to_f32(kb);
                    v_val[rep] = bf16_bits_to_f32(vb);
                }
            }
            const float score = warp_reduce_sum(dot) * q_scale + rel_bias(q_pos - kp);
            attend_kv(score, v_val[0], v_val[1], v_val[2], v_val[3]);
        }
        if (use_tree) {
            for (int r = 0; r < a.tokens; ++r) {
                if (((tmask >> r) & 1ULL) == 0ULL) continue;
                const int kp = base_pos + static_cast<int>(a.pos_delta[r]);
                if (q_pos - kp >= win) continue;
                float dot = 0.0f;
                float v_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int rep = 0; rep < 4; ++rep) {
                    const int d = lane + 32 * rep;
                    if (d < hd) {
                        const uint16_t kb =
                            a.cur_k_bf16[(static_cast<std::size_t>(r) * a.arch.kv_heads + g) * hd +
                                         d];
                        const uint16_t vb =
                            a.cur_v_bf16[(static_cast<std::size_t>(r) * a.arch.kv_heads + g) * hd +
                                         d];
                        dot += bf16_bits_to_f32(q_row[d]) * bf16_bits_to_f32(kb);
                        v_val[rep] = bf16_bits_to_f32(vb);
                    }
                }
                const float score = warp_reduce_sum(dot) * q_scale + rel_bias(q_pos - kp);
                attend_kv(score, v_val[0], v_val[1], v_val[2], v_val[3]);
            }
        }
    }

    const float inv_l = 1.0f / l_sum;
    const int gate_off = dev_seg_begin(a.arch, Seg::gate) + h * hd;
    uint16_t* o_dst = a.out_bf16 + (static_cast<std::size_t>(t) * a.arch.q_heads + h) * hd;
    const float accs[4] = {acc0, acc1, acc2, acc3};
    for (int rep = 0; rep < 4; ++rep) {
        const int d = lane + 32 * rep;
        if (d < hd) {
            const float gv = read_proj_elem(a.proj, a.proj_is_f32, p_off + gate_off + d);
            const float sig = 1.0f / (1.0f + expf(-gv));
            o_dst[d] = f32_to_bf16_bits(accs[rep] * inv_l * sig);
        }
    }
}

__global__ void __launch_bounds__(32)
attn_decode_paged_kv_kernel(AttnPagedStepArgs a, uint16_t* __restrict__ tmp_k,
                            uint16_t* __restrict__ tmp_v) {
    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const bool is_v = (blockIdx.z != 0u);
    const int lane = static_cast<int>(threadIdx.x);
    if (b >= a.bucket_slots || g >= a.arch.kv_heads) return;
    const kernels::SlotInput si = a.slots_dev[b];
    if (si.slot_id < 0) return;

    const int hd = a.arch.head_dim;
    const int kv_dim = dev_kv_dim(a.arch);
    const int proj_ld = dev_proj_rows(a.arch, a.full);
    const int cnt = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int pos0 = si.seq_tokens;

    const int seg_off = dev_seg_begin(a.arch, is_v ? Seg::v : Seg::k) + g * hd;
    const int dyn_off = dev_seg_begin(a.arch, is_v ? Seg::v_dyn : Seg::k_dyn) + g * 4;
    const float* cw = is_v ? a.v_conv : a.k_conv;
    float* cst = (is_v ? a.conv_v_state_base : a.conv_k_state_base) +
                 static_cast<int64_t>(si.slot_id) * a.conv_slot_stride_elems;
    float* cstash = is_v ? a.conv_v_stash : a.conv_k_stash;
    uint16_t* tout = is_v ? tmp_v : tmp_k;

    auto read_raw = [&](int j, int d) -> float {
        const int row = si.offset_rows + j;
        return a.proj[static_cast<std::size_t>(row) * proj_ld + seg_off + d];
    };
    auto read_hist = [&](int j, int d) -> float {
        if (j >= 0) return read_raw(j, d);
        return cst[static_cast<std::size_t>(3 + j) * kv_dim + g * hd + d];
    };

    for (int j = 0; j < cnt; ++j) {
        const int row = si.offset_rows + j;
        float ss = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            const float v0 = read_raw(j, d);
            if (cstash != nullptr) {
                cstash[static_cast<std::size_t>(row) * kv_dim + g * hd + d] = v0;
            }
            const float v1 = read_hist(j - 1, d);
            const float v2 = read_hist(j - 2, d);
            const float v3 = read_hist(j - 3, d);
            float y = 0.0f;
            if (a.full) {
                const std::size_t p_off = static_cast<std::size_t>(row) * proj_ld + dyn_off;
                const float w0 = cw[static_cast<std::size_t>(0) * kv_dim + g * hd + d];
                const float w1 = cw[static_cast<std::size_t>(1) * kv_dim + g * hd + d];
                const float w2 = cw[static_cast<std::size_t>(2) * kv_dim + g * hd + d];
                const float w3 = cw[static_cast<std::size_t>(3) * kv_dim + g * hd + d];
                float o = __fmul_rn(__fadd_rn(w0, a.proj[p_off + 0]), v0);
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(w1, a.proj[p_off + 1]), v1));
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(w2, a.proj[p_off + 2]), v2));
                o = __fadd_rn(o, __fmul_rn(__fadd_rn(w3, a.proj[p_off + 3]), v3));
                y = round_bf16(__fmul_rn(__fadd_rn(o, v0), k_inv_3));
            } else {
                const float* ws = cw + static_cast<std::size_t>(g * hd + d) * 4;
                float o = __fmul_rn(ws[0], v3);
                o = __fadd_rn(o, __fmul_rn(ws[1], v2));
                o = __fadd_rn(o, __fmul_rn(ws[2], v1));
                o = __fadd_rn(o, __fmul_rn(ws[3], v0));
                y = round_bf16(__fmul_rn(__fadd_rn(o, v0), k_inv_sqrt5));
            }
            tout[(static_cast<std::size_t>(row) * a.arch.kv_heads + g) * hd + d] =
                f32_to_bf16_bits(y);
            ss += y * y;
        }
        const float nf = is_v ? rsqrtf(warp_reduce_sum(ss) / static_cast<float>(hd) + k_eps)
                              : clip_factor_dyn(warp_reduce_sum(ss), k_clip_qk);
        uint16_t* row_ptr = tout + (static_cast<std::size_t>(row) * a.arch.kv_heads + g) * hd;
        for (int d = lane; d < hd; d += 32) {
            row_ptr[d] = f32_to_bf16_bits(round_bf16(bf16_bits_to_f32(row_ptr[d]) * nf));
        }
        if (a.kv_stash != nullptr) {
            auto* st_dst = static_cast<uint16_t*>(a.kv_stash) +
                           ((static_cast<std::size_t>(row) * 2 + (is_v ? 1u : 0u)) *
                                a.arch.kv_heads +
                            g) *
                               hd;
            for (int d = lane; d < hd; d += 32) st_dst[d] = row_ptr[d];
        }
        if (!a.read_only_verify) {
            const int64_t p = static_cast<int64_t>(pos0 + j);
            void* cache_ptr = is_v ? a.v_cache : a.k_cache;
            if (a.full) {
                const int32_t* bt =
                    a.block_tables != nullptr
                        ? (a.block_tables + static_cast<int64_t>(si.slot_id) * a.max_pages_per_slot)
                        : nullptr;
                void* sink_base = is_v ? a.v_sink_base : a.k_sink_base;
                void* win_base = is_v ? a.v_win_base : a.k_win_base;
                void* sink_slot =
                    sink_base != nullptr
                        ? static_cast<uint16_t*>(sink_base) +
                              static_cast<int64_t>(si.slot_id) * a.sink_slot_stride_elems
                        : nullptr;
                void* win_slot =
                    win_base != nullptr
                        ? static_cast<uint16_t*>(win_base) +
                              static_cast<int64_t>(si.slot_id) * a.win_slot_stride_elems
                        : nullptr;
                const int64_t page_stride = is_v ? a.v_page_stride_bytes : a.k_page_stride_bytes;
                kv_store_one_head_token(a.format, is_v, row_ptr, p, g, a.arch.kv_heads, hd,
                                        cache_ptr, bt, page_stride, sink_slot, win_slot);
            } else {
                const int rslot = static_cast<int>(p % a.arch.window);
                auto* ring_slot = static_cast<uint16_t*>(cache_ptr) +
                                  static_cast<int64_t>(si.slot_id) * a.ring_slot_stride_elems;
                uint16_t* rdst = ring_slot + static_cast<std::size_t>(rslot) * kv_dim + g * hd;
                for (int d = lane; d < hd; d += 32) rdst[d] = row_ptr[d];
                if (!is_v && g == 0 && lane == 0) {
                    int64_t* rp_slot =
                        a.kpos_base +
                        static_cast<int64_t>(si.slot_id) * a.ring_pos_slot_stride_elems;
                    rp_slot[rslot] = p;
                }
            }
        }
    }
    if (!a.read_only_verify) {
        for (int d = lane; d < hd; d += 32) {
            const float n0 = read_hist(cnt - 3, d);
            const float n1 = read_hist(cnt - 2, d);
            const float n2 = read_hist(cnt - 1, d);
            cst[static_cast<std::size_t>(0) * kv_dim + g * hd + d] = n0;
            cst[static_cast<std::size_t>(1) * kv_dim + g * hd + d] = n1;
            cst[static_cast<std::size_t>(2) * kv_dim + g * hd + d] = n2;
        }
    }
}

__global__ void __launch_bounds__(32)
attn_decode_paged_eval_kernel(AttnPagedStepArgs a, const uint16_t* __restrict__ tmp_k,
                              const uint16_t* __restrict__ tmp_v) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (b >= a.bucket_slots || h >= a.arch.q_heads) return;
    const kernels::SlotInput si = a.slots_dev[b];
    if (si.slot_id < 0) return;

    const int hd = a.arch.head_dim;
    const int gqa = a.arch.q_heads / a.arch.kv_heads;
    const int g = h / gqa;
    const int kv_dim = dev_kv_dim(a.arch);
    const int proj_ld = dev_proj_rows(a.arch, a.full);
    const int cnt = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int pos0 = si.seq_tokens;
    const float q_scale = rsqrtf(static_cast<float>(hd));

    __shared__ float s_q[128];
    __shared__ float s_rel[32];
    __shared__ float s_acc[128];
    __shared__ float s_kv[128];

    for (int j = 0; j < cnt; ++j) {
        const int row = si.offset_rows + j;
        const int q_pos = pos0 + j;
        const float tau = log_scale_tau_dyn(q_pos, a.log_scaling);
        const std::size_t p_off = static_cast<std::size_t>(row) * proj_ld;

        const int q_off = dev_seg_begin(a.arch, Seg::q) + h * hd;
        float q_ss = 0.0f;
        #pragma unroll 1
        for (int d = lane; d < hd; d += 32) {
            const float qv = a.proj[p_off + q_off + d] * a.q_scale[h * hd + d];
            s_q[d] = qv;
            s_acc[d] = 0.0f;
            q_ss += qv * qv;
        }
        const float qf = clip_factor_dyn(warp_reduce_sum(q_ss), k_clip_qk);
        #pragma unroll 1
        for (int d = lane; d < hd; d += 32) {
            float qv = round_bf16(s_q[d] * qf);
            if (a.log_scaling) qv = round_bf16(qv * tau);
            s_q[d] = qv;
        }

        const int d_rel = a.arch.d_rel;
        const int r_off = dev_seg_begin(a.arch, Seg::rel) + h * d_rel;
        float r_ss = 0.0f;
        #pragma unroll 1
        for (int d = lane; d < d_rel; d += 32) {
            const float rv = a.proj[p_off + r_off + d] * a.r_scale[h * d_rel + d];
            s_rel[d] = rv;
            r_ss += rv * rv;
        }
        const float rf = clip_factor_dyn(warp_reduce_sum(r_ss), k_clip_rel);
        #pragma unroll 1
        for (int d = lane; d < d_rel; d += 32) {
            float rv = round_bf16(s_rel[d] * rf);
            if (a.log_scaling) rv = round_bf16(rv * tau);
            s_rel[d] = rv;
        }
        __syncwarp();

        auto rel_bias = [&](int dist) -> float {
            if (dist < 0 || dist >= a.arch.rel_extent) return 0.0f;
            float rb = 0.0f;
            #pragma unroll 1
            for (int c = 0; c < d_rel; ++c) {
                rb += s_rel[c] * a.rel_proj[static_cast<std::size_t>(c) * a.arch.rel_extent + dist];
            }
            return rb;
        };

        float m_max = a.proj[p_off + dev_seg_begin(a.arch, Seg::sink) + h];
        float l_sum = 1.0f;
        const int kv_len = a.read_only_verify ? pos0 : (pos0 + cnt);
        const int start_p = a.full ? 0 : max(0, q_pos - a.arch.window + 1);
        #pragma unroll 1
        for (int kp = start_p; kp <= q_pos; ++kp) {
            const bool from_tmp = a.read_only_verify && (kp >= pos0);
            if (!from_tmp && !a.full) {
                const int64_t* rp_slot =
                    a.kpos_base +
                    static_cast<int64_t>(si.slot_id) * a.ring_pos_slot_stride_elems;
                if (rp_slot[kp % a.arch.window] != kp) continue;
            }
            float alpha = 1.0f;
            float w = 0.0f;
            #pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const bool is_v = (pass != 0);
                if (from_tmp) {
                    const int src_row = si.offset_rows + (kp - pos0);
                    const uint16_t* src_row_ptr =
                        (is_v ? tmp_v : tmp_k) +
                        (static_cast<std::size_t>(src_row) * a.arch.kv_heads + g) * hd;
                    #pragma unroll 1
                    for (int d = lane; d < hd; d += 32) s_kv[d] = bf16_bits_to_f32(src_row_ptr[d]);
                } else if (a.full) {
                    const int32_t* bt =
                        a.block_tables != nullptr
                            ? (a.block_tables +
                               static_cast<int64_t>(si.slot_id) * a.max_pages_per_slot)
                            : nullptr;
                    const void* sink_base = is_v ? a.v_sink_base : a.k_sink_base;
                    const void* win_base = is_v ? a.v_win_base : a.k_win_base;
                    const void* sink_slot =
                        sink_base != nullptr
                            ? static_cast<const uint16_t*>(sink_base) +
                                  static_cast<int64_t>(si.slot_id) * a.sink_slot_stride_elems
                            : nullptr;
                    const void* win_slot =
                        win_base != nullptr
                            ? static_cast<const uint16_t*>(win_base) +
                                  static_cast<int64_t>(si.slot_id) * a.win_slot_stride_elems
                            : nullptr;
                    kv_load_head_row(a.format, is_v, kp, kv_len, g, a.arch.kv_heads, hd,
                                     is_v ? a.v_cache : a.k_cache, bt,
                                     is_v ? a.v_page_stride_bytes : a.k_page_stride_bytes,
                                     sink_slot, win_slot, s_kv);
                } else {
                    const int rslot = kp % a.arch.window;
                    const auto* ring_row =
                        static_cast<const uint16_t*>(is_v ? a.v_cache : a.k_cache) +
                        static_cast<int64_t>(si.slot_id) * a.ring_slot_stride_elems +
                        static_cast<std::size_t>(rslot) * kv_dim + g * hd;
                    #pragma unroll 1
                    for (int d = lane; d < hd; d += 32) s_kv[d] = bf16_bits_to_f32(ring_row[d]);
                }
                if (!is_v) {
                    float dot = 0.0f;
                    #pragma unroll 1
                    for (int d = lane; d < hd; d += 32) dot += s_q[d] * s_kv[d];
                    const float score = warp_reduce_sum(dot) * q_scale + rel_bias(q_pos - kp);
                    const float new_m = fmaxf(m_max, score);
                    alpha = expf(m_max - new_m);
                    w = expf(score - new_m);
                    l_sum = l_sum * alpha + w;
                    m_max = new_m;
                } else {
                    #pragma unroll 1
                    for (int d = lane; d < hd; d += 32) s_acc[d] = s_acc[d] * alpha + w * s_kv[d];
                }
            }
        }
        const float inv_l = 1.0f / l_sum;
        const int gate_off = dev_seg_begin(a.arch, Seg::gate) + h * hd;
        uint16_t* o_dst = a.out_bf16 + (static_cast<std::size_t>(row) * a.arch.q_heads + h) * hd;
        #pragma unroll 1
        for (int d = lane; d < hd; d += 32) {
            const float gv = a.proj[p_off + gate_off + d];
            const float sig = 1.0f / (1.0f + expf(-gv));
            o_dst[d] = f32_to_bf16_bits(s_acc[d] * inv_l * sig);
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(k_nt)
commit_conv_kv_slots_kernel(int num_visits, int max_rows, const kernels::SlotInput* slots_dev,
                            const int32_t* slot_accepted_dev, int bucket_slots,
                            const float* conv_k_stash_base, const float* conv_v_stash_base,
                            float* conv_k_state_base, float* conv_v_state_base,
                            int64_t conv_slot_stride_elems, int kv_dim) {
    const int c = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    const int v = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (c >= kv_dim || v >= num_visits || b >= bucket_slots) return;
    const kernels::SlotInput si = slots_dev[b];
    if (si.slot_id < 0) return;
    const int acc = slot_accepted_dev[b];
    if (acc <= 0) return;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;

    auto commit_one = [&](const float* stash_base, float* state_base) {
        float* st = state_base + static_cast<int64_t>(si.slot_id) * conv_slot_stride_elems +
                    static_cast<int64_t>(v) * 3 * kv_dim;
        const float* stash =
            stash_base + static_cast<std::size_t>(v) * static_cast<std::size_t>(max_rows) * kv_dim;
        float s0 = st[0 * kv_dim + c];
        float s1 = st[1 * kv_dim + c];
        float s2 = st[2 * kv_dim + c];
        for (int j = 0; j < n; ++j) {
            s0 = s1;
            s1 = s2;
            s2 = stash[static_cast<std::size_t>(si.offset_rows + j) * kv_dim + c];
        }
        st[0 * kv_dim + c] = s0;
        st[1 * kv_dim + c] = s1;
        st[2 * kv_dim + c] = s2;
    };
    commit_one(conv_k_stash_base, conv_k_state_base);
    commit_one(conv_v_stash_base, conv_v_state_base);
}

__global__ void __launch_bounds__(k_nt)
commit_sliding_slots_kernel(int num_rings, int max_rows, const kernels::SlotInput* slots_dev,
                            const int32_t* slot_accepted_dev, int bucket_slots,
                            const uint16_t* kv_stash_base, uint16_t* k_ring_base,
                            uint16_t* v_ring_base, int64_t* kpos_base,
                            int64_t ring_slot_stride_elems, int64_t ring_pos_slot_stride_elems,
                            int window, int kv_dim) {
    const int c = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    const int ri = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (c >= kv_dim || ri >= num_rings || b >= bucket_slots) return;
    const kernels::SlotInput si = slots_dev[b];
    if (si.slot_id < 0) return;
    const int acc = slot_accepted_dev[b];
    if (acc <= 0) return;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;

    uint16_t* kr = k_ring_base + static_cast<int64_t>(si.slot_id) * ring_slot_stride_elems +
                   static_cast<int64_t>(ri) * window * kv_dim;
    uint16_t* vr = v_ring_base + static_cast<int64_t>(si.slot_id) * ring_slot_stride_elems +
                   static_cast<int64_t>(ri) * window * kv_dim;
    int64_t* rp = kpos_base + static_cast<int64_t>(si.slot_id) * ring_pos_slot_stride_elems +
                  static_cast<int64_t>(ri) * window;
    const uint16_t* st =
        kv_stash_base + static_cast<std::size_t>(ri) * static_cast<std::size_t>(max_rows) * 2u * kv_dim;

    for (int j = 0; j < n; ++j) {
        const int64_t p = static_cast<int64_t>(si.seq_tokens + j);
        const int rslot = static_cast<int>(p % window);
        const int row = si.offset_rows + j;
        kr[static_cast<std::size_t>(rslot) * kv_dim + c] =
            st[(static_cast<std::size_t>(row) * 2u + 0u) * kv_dim + c];
        vr[static_cast<std::size_t>(rslot) * kv_dim + c] =
            st[(static_cast<std::size_t>(row) * 2u + 1u) * kv_dim + c];
        if (c == 0) rp[rslot] = p;
    }
}

__global__ void __launch_bounds__(32)
commit_full_kv_slot_kernel(kv::Format fmt, int fi, int max_rows, const kernels::SlotInput* slots_dev,
                           const int32_t* slot_accepted_dev, int bucket_slots,
                           const int32_t* block_tables, int max_pages_per_slot,
                           const uint16_t* kv_stash_base, void* k_cache, void* v_cache,
                           int64_t k_stride, int64_t v_stride, void* k_sink_base, void* v_sink_base,
                           int64_t sink_stride_elems, void* k_win_base, void* v_win_base,
                           int64_t win_stride_elems, int kv_heads, int head_dim) {
    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    if (b >= bucket_slots || g >= kv_heads) return;
    const kernels::SlotInput si = slots_dev[b];
    if (si.slot_id < 0) return;
    const int acc = slot_accepted_dev[b];
    if (acc <= 0) return;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;

    const int32_t* bt = block_tables + static_cast<int64_t>(si.slot_id) * max_pages_per_slot;
    void* ks = k_sink_base != nullptr
                   ? static_cast<uint16_t*>(k_sink_base) +
                         static_cast<int64_t>(si.slot_id) * sink_stride_elems
                   : nullptr;
    void* vs = v_sink_base != nullptr
                   ? static_cast<uint16_t*>(v_sink_base) +
                         static_cast<int64_t>(si.slot_id) * sink_stride_elems
                   : nullptr;
    void* kw = k_win_base != nullptr
                   ? static_cast<uint16_t*>(k_win_base) +
                         static_cast<int64_t>(si.slot_id) * win_stride_elems
                   : nullptr;
    void* vw = v_win_base != nullptr
                   ? static_cast<uint16_t*>(v_win_base) +
                         static_cast<int64_t>(si.slot_id) * win_stride_elems
                   : nullptr;
    const int kv_dim = kv_heads * head_dim;
    const uint16_t* st =
        kv_stash_base + static_cast<std::size_t>(fi) * static_cast<std::size_t>(max_rows) * 2u * kv_dim;
    for (int j = 0; j < n; ++j) {
        const int64_t p = static_cast<int64_t>(si.seq_tokens + j);
        const int row = si.offset_rows + j;
        const uint16_t* ksrc = st + (static_cast<std::size_t>(row) * 2u + 0u) * kv_dim + g * head_dim;
        const uint16_t* vsrc = st + (static_cast<std::size_t>(row) * 2u + 1u) * kv_dim + g * head_dim;
        kv_store_one_head_token(fmt, false, ksrc, p, g, kv_heads, head_dim, k_cache, bt, k_stride,
                                ks, kw);
        kv_store_one_head_token(fmt, true, vsrc, p, g, kv_heads, head_dim, v_cache, bt, v_stride,
                                vs, vw);
    }
}

__global__ void __launch_bounds__(k_nt)
verify_save_conv_kernel(kernels::control::StatePtrs st, kernels::control::VerifyBackup bk,
                        int visits, int kv_dim, int hidden) {
    const int idx = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    const int row_elems = 2 * kv_dim + 2 * hidden;
    const int total = 3 * visits * row_elems;
    if (idx >= total) return;
    const int j = idx / (visits * row_elems);
    const int rem = idx - j * visits * row_elems;
    const int v = rem / row_elems;
    int c = rem - v * row_elems;
    float* bk_ptr = nullptr;
    const float* st_ptr = nullptr;
    int cols = kv_dim;
    if (c < kv_dim) {
        bk_ptr = bk.conv[0];
        st_ptr = st.conv[0];
        cols = kv_dim;
    } else if (c < 2 * kv_dim) {
        c -= kv_dim;
        bk_ptr = bk.conv[1];
        st_ptr = st.conv[1];
        cols = kv_dim;
    } else if (c < 2 * kv_dim + hidden) {
        c -= 2 * kv_dim;
        bk_ptr = bk.conv[2];
        st_ptr = st.conv[2];
        cols = hidden;
    } else {
        c -= 2 * kv_dim + hidden;
        bk_ptr = bk.conv[3];
        st_ptr = st.conv[3];
        cols = hidden;
    }
    const std::size_t off = (static_cast<std::size_t>(v) * 3 + j) * cols + c;
    bk_ptr[off] = st_ptr[off];
}

__global__ void __launch_bounds__(k_nt)
verify_save_ring_kernel(kernels::control::StatePtrs st, kernels::control::VerifyBackup bk,
                        const int64_t* pos_dev, int pos_host, int m, int sliding_visits, int window,
                        int kv_dim) {
    const int idx = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    const int p = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos_host;
    const int per_ring = m * kv_dim;
    const int total = sliding_visits * per_ring;
    if (idx < total) {
        const int r = idx / per_ring;
        const int rem = idx - r * per_ring;
        const int row = rem / kv_dim;
        const int c = rem - row * kv_dim;
        const int slot = (p + row) % window;
        const std::size_t roff = (static_cast<std::size_t>(r) * window + slot) * kv_dim + c;
        const std::size_t boff =
            (static_cast<std::size_t>(r) * kernels::control::k_max_decode_rows + row) * kv_dim + c;
        bk.k[boff] = st.k_ring[roff];
        bk.v[boff] = st.v_ring[roff];
        if (c == 0) {
            bk.pos[static_cast<std::size_t>(r) * kernels::control::k_max_decode_rows + row] =
                st.ring_pos[static_cast<std::size_t>(r) * window + slot];
        }
    }
}

struct Hist4 {
    const float* p[4];
};

__global__ void __launch_bounds__(k_nt)
verify_rollback_conv_kernel(kernels::control::StatePtrs st, kernels::control::VerifyBackup bk,
                            Hist4 hist, const int32_t* accepted_dev, int commit_host, int m,
                            int visits, int kv_dim, int hidden) {
    const int idx = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    const int row_elems = 2 * kv_dim + 2 * hidden;
    const int total = 3 * visits * row_elems;
    if (idx >= total) return;
    const int commit = accepted_dev != nullptr ? (*accepted_dev + 1) : commit_host;
    const int j = idx / (visits * row_elems);
    const int rem = idx - j * visits * row_elems;
    const int v = rem / row_elems;
    int c = rem - v * row_elems;
    float* st_ptr = nullptr;
    const float* bk_ptr = nullptr;
    const float* hist_ptr = nullptr;
    int cols = kv_dim;
    if (c < kv_dim) {
        st_ptr = st.conv[0];
        bk_ptr = bk.conv[0];
        hist_ptr = hist.p[0];
        cols = kv_dim;
    } else if (c < 2 * kv_dim) {
        c -= kv_dim;
        st_ptr = st.conv[1];
        bk_ptr = bk.conv[1];
        hist_ptr = hist.p[1];
        cols = kv_dim;
    } else if (c < 2 * kv_dim + hidden) {
        c -= 2 * kv_dim;
        st_ptr = st.conv[2];
        bk_ptr = bk.conv[2];
        hist_ptr = hist.p[2];
        cols = hidden;
    } else {
        c -= 2 * kv_dim + hidden;
        st_ptr = st.conv[3];
        bk_ptr = bk.conv[3];
        hist_ptr = hist.p[3];
        cols = hidden;
    }
    const int src = commit + j;
    const float val =
        (src < 3) ? bk_ptr[(static_cast<std::size_t>(v) * 3 + src) * cols + c]
                  : hist_ptr[(static_cast<std::size_t>(v) * m + (src - 3)) * cols + c];
    st_ptr[(static_cast<std::size_t>(v) * 3 + j) * cols + c] = val;
}

__global__ void __launch_bounds__(k_nt)
verify_rollback_ring_kernel(kernels::control::StatePtrs st, kernels::control::VerifyBackup bk,
                            const int64_t* pos_dev, int pos_host, const int32_t* accepted_dev,
                            int commit_host, int m, int sliding_visits, int window, int kv_dim) {
    const int idx = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    const int p = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos_host;
    const int commit = accepted_dev != nullptr ? (*accepted_dev + 1) : commit_host;
    const int per_ring = m * kv_dim;
    const int total = sliding_visits * per_ring;
    if (idx < total) {
        const int r = idx / per_ring;
        const int rem = idx - r * per_ring;
        const int row = rem / kv_dim;
        if (row < commit) return;
        const int c = rem - row * kv_dim;
        const int slot = (p + row) % window;
        const std::size_t roff = (static_cast<std::size_t>(r) * window + slot) * kv_dim + c;
        const std::size_t boff =
            (static_cast<std::size_t>(r) * kernels::control::k_max_decode_rows + row) * kv_dim + c;
        st.k_ring[roff] = bk.k[boff];
        st.v_ring[roff] = bk.v[boff];
        if (c == 0) {
            st.ring_pos[static_cast<std::size_t>(r) * window + slot] =
                bk.pos[static_cast<std::size_t>(r) * kernels::control::k_max_decode_rows + row];
        }
    }
}

__global__ void __launch_bounds__(k_nt)
compact_conv_kernel(Hist4 dst, Hist4 bk, Hist4 hist, int m, int path_len, uint64_t path_pack,
                    int visits, int kv_dim, int hidden) {
    const int idx = static_cast<int>(blockIdx.x) * k_nt + static_cast<int>(threadIdx.x);
    const int row_elems = 2 * kv_dim + 2 * hidden;
    const int total = 3 * visits * row_elems;
    if (idx >= total) return;
    const int j = idx / (visits * row_elems);
    const int rem = idx - j * visits * row_elems;
    const int v = rem / row_elems;
    int c = rem - v * row_elems;
    float* dst_ptr = nullptr;
    const float* bk_ptr = nullptr;
    const float* hist_ptr = nullptr;
    int cols = kv_dim;
    if (c < kv_dim) {
        dst_ptr = const_cast<float*>(dst.p[0]);
        bk_ptr = bk.p[0];
        hist_ptr = hist.p[0];
        cols = kv_dim;
    } else if (c < 2 * kv_dim) {
        c -= kv_dim;
        dst_ptr = const_cast<float*>(dst.p[1]);
        bk_ptr = bk.p[1];
        hist_ptr = hist.p[1];
        cols = kv_dim;
    } else if (c < 2 * kv_dim + hidden) {
        c -= 2 * kv_dim;
        dst_ptr = const_cast<float*>(dst.p[2]);
        bk_ptr = bk.p[2];
        hist_ptr = hist.p[2];
        cols = hidden;
    } else {
        c -= 2 * kv_dim + hidden;
        dst_ptr = const_cast<float*>(dst.p[3]);
        bk_ptr = bk.p[3];
        hist_ptr = hist.p[3];
        cols = hidden;
    }
    const int src = path_len + j;
    float val = 0.0f;
    if (src < 3) {
        val = bk_ptr[(static_cast<std::size_t>(v) * 3 + src) * cols + c];
    } else {
        const int slot = static_cast<int>((path_pack >> ((src - 3) * 8)) & 0xFFu);
        val = hist_ptr[(static_cast<std::size_t>(v) * m + slot) * cols + c];
    }
    dst_ptr[(static_cast<std::size_t>(v) * 3 + j) * cols + c] = val;
}

__global__ void __launch_bounds__(32)
compact_kv_full_kernel(kv::Format fmt, int64_t pos0, int m, int path_len, uint64_t path_pack,
                       void* k_cache, void* v_cache, void* k_sink, void* v_sink, void* k_win,
                       void* v_win, int kv_heads, int head_dim) {
    const int g = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (g >= kv_heads) return;
    __shared__ uint16_t k_buf[8][256];
    __shared__ uint16_t v_buf[8][256];
    const int kv_len = static_cast<int>(pos0 + m);
    for (int k = 0; k < path_len; ++k) {
        const int src = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
        for (int d = lane; d < head_dim; d += 32) {
            k_buf[k][d] = f32_to_bf16_bits(kv_load_elem(fmt, false, pos0 + src, kv_len, g, d,
                                                        kv_heads, head_dim, k_cache, nullptr, 0,
                                                        k_sink, k_win));
            v_buf[k][d] = f32_to_bf16_bits(kv_load_elem(fmt, true, pos0 + src, kv_len, g, d,
                                                        kv_heads, head_dim, v_cache, nullptr, 0,
                                                        v_sink, v_win));
        }
    }
    __syncwarp();
    for (int k = 0; k < path_len; ++k) {
        kv_store_one_head_token(fmt, false, k_buf[k], pos0 + k, g, kv_heads, head_dim, k_cache,
                                nullptr, 0, k_sink, k_win);
        kv_store_one_head_token(fmt, true, v_buf[k], pos0 + k, g, kv_heads, head_dim, v_cache,
                                nullptr, 0, v_sink, v_win);
    }
}

__global__ void __launch_bounds__(k_nt)
compact_kv_rings_kernel(int64_t pos0, int m, int path_len, uint64_t path_pack, uint16_t* k_ring,
                        uint16_t* v_ring, int64_t* ring_pos, const uint16_t* bk_k,
                        const uint16_t* bk_v, const int64_t* bk_pos, int sliding_visits, int window,
                        int kv_dim) {
    __shared__ uint16_t s_k[8][k_nt];
    __shared__ uint16_t s_v[8][k_nt];
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= sliding_visits) return;
    for (int c = tid; c < kv_dim; c += k_nt) {
        for (int k = 0; k < path_len; ++k) {
            const int src = static_cast<int>((path_pack >> (k * 8)) & 0xFFu);
            const int slot = static_cast<int>((pos0 + src) % window);
            s_k[k][tid] = k_ring[(static_cast<std::size_t>(r) * window + slot) * kv_dim + c];
            s_v[k][tid] = v_ring[(static_cast<std::size_t>(r) * window + slot) * kv_dim + c];
        }
        for (int k = 0; k < path_len; ++k) {
            const int slot = static_cast<int>((pos0 + k) % window);
            k_ring[(static_cast<std::size_t>(r) * window + slot) * kv_dim + c] = s_k[k][tid];
            v_ring[(static_cast<std::size_t>(r) * window + slot) * kv_dim + c] = s_v[k][tid];
            if (c == 0) ring_pos[static_cast<std::size_t>(r) * window + slot] = pos0 + k;
        }
        for (int k = path_len; k < m; ++k) {
            const int slot = static_cast<int>((pos0 + k) % window);
            const std::size_t boff =
                (static_cast<std::size_t>(r) * kernels::control::k_max_decode_rows + k) * kv_dim + c;
            k_ring[(static_cast<std::size_t>(r) * window + slot) * kv_dim + c] = bk_k[boff];
            v_ring[(static_cast<std::size_t>(r) * window + slot) * kv_dim + c] = bk_v[boff];
            if (c == 0) {
                ring_pos[static_cast<std::size_t>(r) * window + slot] =
                    bk_pos[static_cast<std::size_t>(r) * kernels::control::k_max_decode_rows + k];
            }
        }
    }
}

}  // namespace detail

void mix(const kernels::dense::Mix& args, int hidden, Stream stream) {
    if (args.m <= 0) return;
    detail::mix_kernel<<<static_cast<unsigned>(args.m), detail::k_nt, 0, stream>>>(args, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void mix_pair(const kernels::dense::Mix& primary, const kernels::dense::Mix& msg, int hidden,
              Stream stream) {
    mix(primary, hidden, stream);
    mix(msg, hidden, stream);
}

void gate_inputs(const kernels::dense::GateRows& rows, int num_gates, int tokens, int hidden,
                 void* gin_bf16, Stream stream) {
    if (tokens <= 0 || num_gates <= 0) return;
    detail::gate_inputs_kernel<<<static_cast<unsigned>(num_gates * tokens), detail::k_nt, 0,
                                 stream>>>(rows, tokens, hidden, static_cast<uint16_t*>(gin_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void gate_apply(const float* h, const float* msg, const float* f, const float* g,
                const float* norm_w, int tokens, int hidden, void* out_bf16, Stream stream) {
    if (tokens <= 0) return;
    detail::gate_apply_kernel<<<static_cast<unsigned>(tokens), detail::k_nt, 0, stream>>>(
        h, msg, f, g, norm_w, hidden, static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void softcap_inplace(float* logits, std::size_t elems, float cap, Stream stream) {
    if (elems == 0 || cap <= 0.0f) return;
    const unsigned grid =
        static_cast<unsigned>((elems + detail::k_nt - 1u) / static_cast<std::size_t>(detail::k_nt));
    detail::softcap_kernel<<<grid, detail::k_nt, 0, stream>>>(logits, elems, cap, 1.0f / cap);
    CUDA_CHECK(cudaGetLastError());
}

void put_rows(const void* src_bf16, int count, int hidden, float* dst_f32, Stream stream) {
    if (count <= 0) return;
    const std::size_t total = static_cast<std::size_t>(count) * static_cast<std::size_t>(hidden);
    const unsigned grid =
        static_cast<unsigned>((total + detail::k_nt - 1u) / static_cast<std::size_t>(detail::k_nt));
    detail::put_rows_kernel<<<grid, detail::k_nt, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), count, hidden, dst_f32);
    CUDA_CHECK(cudaGetLastError());
}

void store_tap(const float* src_f32, int tokens, int hidden, void* out_bf16, int64_t out_stride,
               Stream stream) {
    if (tokens <= 0) return;
    detail::store_tap_kernel<<<static_cast<unsigned>(tokens), detail::k_nt, 0, stream>>>(
        src_f32, tokens, hidden, static_cast<uint16_t*>(out_bf16), out_stride);
    CUDA_CHECK(cudaGetLastError());
}

void static_conv_decode(const uint16_t* x_bf16, int m, int cols, const float* conv_w,
                        float* conv_state, float* out_f32, float* conv_hist_f32,
                        const uint64_t* tree_mask, Stream stream) {
    if (m <= 0 || cols <= 0) return;
    const unsigned grid = static_cast<unsigned>((cols + detail::k_nt - 1) / detail::k_nt);
    detail::static_conv_decode_kernel<<<grid, detail::k_nt, 0, stream>>>(
        x_bf16, m, cols, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask);
    CUDA_CHECK(cudaGetLastError());
}

void attn_prep(const AttnPrepArgs& args, Stream stream) {
    if (args.tokens <= 0) return;
    const dim3 qgrid(static_cast<unsigned>(args.tokens), static_cast<unsigned>(args.arch.q_heads));
    detail::attn_prep_qrel_kernel<<<qgrid, 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    const dim3 kvgrid(static_cast<unsigned>(args.arch.kv_heads), 2u);
    detail::attn_prep_kv_kernel<<<kvgrid, 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void attn_ring_update(const uint16_t* k_bf16, const uint16_t* v_bf16, int pos0,
                      const int64_t* pos_dev, int tokens, uint16_t* k_ring, uint16_t* v_ring,
                      int64_t* ring_pos, const ArchParams& arch, Stream stream) {
    if (tokens <= 0) return;
    const int n = tokens > arch.window ? arch.window : tokens;
    detail::ring_update_kernel<<<static_cast<unsigned>(n), detail::k_nt, 0, stream>>>(
        k_bf16, v_bf16, pos0, pos_dev, tokens, k_ring, v_ring, ring_pos, arch.window,
        arch.kv_dim());
    CUDA_CHECK(cudaGetLastError());
}

void attn_pack_kv(kv::Format format, const uint16_t* k_bf16, const uint16_t* v_bf16, int tokens,
                  int64_t pos0, const int64_t* pos_dev, void* k_cache, void* v_cache,
                  void* k_sink, void* v_sink, void* k_win, void* v_win, const ArchParams& arch,
                  Stream stream) {
    if (tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(arch.kv_heads));
    detail::pack_kv_kernel<<<grid, 32, 0, stream>>>(
        format, k_bf16, v_bf16, tokens, pos0, pos_dev, nullptr, 0, 0, k_cache, v_cache, k_sink,
        v_sink, k_win, v_win, arch.kv_heads, arch.head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void attn_pack_kv_paged(kv::Format format, const uint16_t* k_bf16, const uint16_t* v_bf16,
                        int tokens, int64_t pos0, const int32_t* block_table, int max_pages,
                        void* k_cache, void* v_cache, int64_t k_page_stride_bytes,
                        int64_t v_page_stride_bytes, void* k_sink, void* v_sink, void* k_win,
                        void* v_win, const ArchParams& arch, Stream stream) {
    (void)max_pages;
    if (tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(arch.kv_heads));
    detail::pack_kv_kernel<<<grid, 32, 0, stream>>>(
        format, k_bf16, v_bf16, tokens, pos0, nullptr, block_table, k_page_stride_bytes,
        v_page_stride_bytes, k_cache, v_cache, k_sink, v_sink, k_win, v_win, arch.kv_heads,
        arch.head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void attn_eval(const AttnEvalArgs& args, Stream stream) {
    if (args.tokens <= 0) return;
    SEPPIA_CHECK(args.arch.head_dim > 0 && args.arch.head_dim <= 128 &&
                     args.arch.d_rel > 0 && args.arch.d_rel <= 32,
                 "dyn::attn_eval: head_dim/d_rel exceeds kernel bounds");
    const dim3 grid(static_cast<unsigned>(args.tokens), static_cast<unsigned>(args.arch.q_heads));
    detail::attn_eval_kernel<<<grid, 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void attn_decode_paged(const AttnPagedStepArgs& args, Stream stream) {
    if (args.bucket_slots <= 0 || args.max_rows <= 0) return;
    SEPPIA_CHECK(args.arch.head_dim > 0 && args.arch.head_dim <= 128 &&
                     args.arch.d_rel > 0 && args.arch.d_rel <= 32,
                 "dyn::attn_decode_paged: head_dim/d_rel exceeds kernel bounds");
    SEPPIA_CHECK(args.tmp_k != nullptr && args.tmp_v != nullptr,
                 "dyn::attn_decode_paged: tmp_k and tmp_v required");
    const dim3 kv_grid(static_cast<unsigned>(args.bucket_slots),
                       static_cast<unsigned>(args.arch.kv_heads), 2u);
    detail::attn_decode_paged_kv_kernel<<<kv_grid, 32, 0, stream>>>(args, args.tmp_k, args.tmp_v);
    CUDA_CHECK(cudaGetLastError());
    const dim3 q_grid(static_cast<unsigned>(args.bucket_slots),
                      static_cast<unsigned>(args.arch.q_heads));
    detail::attn_decode_paged_eval_kernel<<<q_grid, 32, 0, stream>>>(args, args.tmp_k, args.tmp_v);
    CUDA_CHECK(cudaGetLastError());
}

void commit_conv_kv_slots(int num_visits, int max_rows, const kernels::SlotInput* slots_dev,
                          const int32_t* slot_accepted_dev, int bucket_slots,
                          const float* conv_k_stash_base, const float* conv_v_stash_base,
                          float* conv_k_state_base, float* conv_v_state_base,
                          int64_t conv_slot_stride_elems, int kv_dim, Stream stream) {
    if (bucket_slots <= 0 || num_visits <= 0) return;
    const dim3 grid(static_cast<unsigned>((kv_dim + detail::k_nt - 1) / detail::k_nt),
                    static_cast<unsigned>(num_visits), static_cast<unsigned>(bucket_slots));
    detail::commit_conv_kv_slots_kernel<<<grid, detail::k_nt, 0, stream>>>(
        num_visits, max_rows, slots_dev, slot_accepted_dev, bucket_slots, conv_k_stash_base,
        conv_v_stash_base, conv_k_state_base, conv_v_state_base, conv_slot_stride_elems, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void commit_sliding_slots(int num_rings, int max_rows, const kernels::SlotInput* slots_dev,
                          const int32_t* slot_accepted_dev, int bucket_slots,
                          const void* kv_stash_base, void* k_ring_base, void* v_ring_base,
                          int64_t* kpos_base, int64_t ring_slot_stride_elems,
                          int64_t ring_pos_slot_stride_elems, const ArchParams& arch,
                          Stream stream) {
    if (bucket_slots <= 0 || num_rings <= 0) return;
    const int kv_dim = arch.kv_dim();
    const dim3 grid(static_cast<unsigned>((kv_dim + detail::k_nt - 1) / detail::k_nt),
                    static_cast<unsigned>(num_rings), static_cast<unsigned>(bucket_slots));
    detail::commit_sliding_slots_kernel<<<grid, detail::k_nt, 0, stream>>>(
        num_rings, max_rows, slots_dev, slot_accepted_dev, bucket_slots,
        static_cast<const uint16_t*>(kv_stash_base), static_cast<uint16_t*>(k_ring_base),
        static_cast<uint16_t*>(v_ring_base), kpos_base, ring_slot_stride_elems,
        ring_pos_slot_stride_elems, arch.window, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void commit_full_kv_slots(kv::Format format, int full_visits, int max_rows,
                          const kernels::SlotInput* slots_dev, const int32_t* slot_accepted_dev,
                          int bucket_slots, const int32_t* block_tables, int max_pages_per_slot,
                          const void* kv_stash_base, void* const* k_cache, void* const* v_cache,
                          int64_t k_page_stride_bytes, int64_t v_page_stride_bytes,
                          void* const* k_sink_base, void* const* v_sink_base,
                          int64_t sink_slot_stride_elems, void* const* k_win_base,
                          void* const* v_win_base, int64_t win_slot_stride_elems,
                          const ArchParams& arch, Stream stream) {
    if (bucket_slots <= 0 || full_visits <= 0) return;
    const dim3 grid(static_cast<unsigned>(bucket_slots), static_cast<unsigned>(arch.kv_heads));
    for (int fi = 0; fi < full_visits; ++fi) {
        detail::commit_full_kv_slot_kernel<<<grid, 32, 0, stream>>>(
            format, fi, max_rows, slots_dev, slot_accepted_dev, bucket_slots, block_tables,
            max_pages_per_slot, static_cast<const uint16_t*>(kv_stash_base), k_cache[fi],
            v_cache[fi], k_page_stride_bytes, v_page_stride_bytes, k_sink_base[fi], v_sink_base[fi],
            sink_slot_stride_elems, k_win_base[fi], v_win_base[fi], win_slot_stride_elems,
            arch.kv_heads, arch.head_dim);
        CUDA_CHECK(cudaGetLastError());
    }
}

void verify_save(const kernels::control::StatePtrs& state,
                 const kernels::control::VerifyBackup& backup, const int64_t* pos_dev,
                 int pos_host, int m, const ArchParams& arch, Stream stream) {
    const int kv_dim = arch.kv_dim();
    const int conv_total = 3 * arch.visits * (2 * kv_dim + 2 * arch.hidden);
    detail::verify_save_conv_kernel<<<static_cast<unsigned>((conv_total + detail::k_nt - 1) /
                                                            detail::k_nt),
                                      detail::k_nt, 0, stream>>>(state, backup, arch.visits, kv_dim,
                                                                 arch.hidden);
    CUDA_CHECK(cudaGetLastError());
    const int ring_total = arch.sliding_visits * m * kv_dim;
    if (ring_total > 0) {
        detail::verify_save_ring_kernel<<<static_cast<unsigned>((ring_total + detail::k_nt - 1) /
                                                                detail::k_nt),
                                          detail::k_nt, 0, stream>>>(
            state, backup, pos_dev, pos_host, m, arch.sliding_visits, arch.window, kv_dim);
        CUDA_CHECK(cudaGetLastError());
    }
}

void verify_rollback(const kernels::control::StatePtrs& state,
                     const kernels::control::VerifyBackup& backup, const float* const hist[4],
                     const int64_t* pos_dev, int pos_host, const int32_t* accepted_dev,
                     int commit_host, int m, const ArchParams& arch, Stream stream) {
    const int kv_dim = arch.kv_dim();
    detail::Hist4 h4{{hist[0], hist[1], hist[2], hist[3]}};
    const int conv_total = 3 * arch.visits * (2 * kv_dim + 2 * arch.hidden);
    detail::verify_rollback_conv_kernel<<<static_cast<unsigned>((conv_total + detail::k_nt - 1) /
                                                                detail::k_nt),
                                          detail::k_nt, 0, stream>>>(
        state, backup, h4, accepted_dev, commit_host, m, arch.visits, kv_dim, arch.hidden);
    CUDA_CHECK(cudaGetLastError());
    const int ring_total = arch.sliding_visits * m * kv_dim;
    if (ring_total > 0) {
        detail::verify_rollback_ring_kernel<<<
            static_cast<unsigned>((ring_total + detail::k_nt - 1) / detail::k_nt), detail::k_nt, 0,
            stream>>>(state, backup, pos_dev, pos_host, accepted_dev, commit_host, m,
                      arch.sliding_visits, arch.window, kv_dim);
        CUDA_CHECK(cudaGetLastError());
    }
}

void compact_kv_full(kv::Format format, int64_t pos0, int m, const uint8_t* path, int path_len,
                     void* k_cache, void* v_cache, void* k_sink, void* v_sink, void* k_win,
                     void* v_win, const ArchParams& arch, Stream stream) {
    if (path_len <= 0 || path_len > m) return;
    SEPPIA_CHECK(arch.head_dim > 0 && arch.head_dim <= 128 && path_len <= 8,
                 "dyn::compact_kv_full: head_dim/path_len exceeds kernel bounds");
    uint64_t pack = 0ULL;
    for (int k = 0; k < path_len; ++k) pack |= static_cast<uint64_t>(path[k]) << (8 * k);
    detail::compact_kv_full_kernel<<<static_cast<unsigned>(arch.kv_heads), 32, 0, stream>>>(
        format, pos0, m, path_len, pack, k_cache, v_cache, k_sink, v_sink, k_win, v_win,
        arch.kv_heads, arch.head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void compact_kv_rings(int64_t pos0, int m, const uint8_t* path, int path_len, uint16_t* k_ring,
                      uint16_t* v_ring, int64_t* ring_pos, const uint16_t* backup_k,
                      const uint16_t* backup_v, const int64_t* backup_pos, const ArchParams& arch,
                      Stream stream) {
    if (path_len <= 0 || path_len > m || arch.sliding_visits <= 0) return;
    SEPPIA_CHECK(path_len <= 8, "dyn::compact_kv_rings: path_len exceeds kernel bounds");
    uint64_t pack = 0ULL;
    for (int k = 0; k < path_len; ++k) pack |= static_cast<uint64_t>(path[k]) << (8 * k);
    detail::compact_kv_rings_kernel<<<static_cast<unsigned>(arch.sliding_visits), detail::k_nt, 0,
                                      stream>>>(
        pos0, m, path_len, pack, k_ring, v_ring, ring_pos, backup_k, backup_v, backup_pos,
        arch.sliding_visits, arch.window, arch.kv_dim());
    CUDA_CHECK(cudaGetLastError());
}

void compact_conv(float* const conv[4], const float* const backup[4], const float* const hist[4],
                  int m, const uint8_t* path, int path_len, const ArchParams& arch, Stream stream) {
    if (path_len <= 0 || path_len > m) return;
    uint64_t pack = 0ULL;
    for (int k = 0; k < path_len; ++k) pack |= static_cast<uint64_t>(path[k]) << (8 * k);
    detail::Hist4 d4{{conv[0], conv[1], conv[2], conv[3]}};
    detail::Hist4 b4{{backup[0], backup[1], backup[2], backup[3]}};
    detail::Hist4 h4{{hist[0], hist[1], hist[2], hist[3]}};
    const int kv_dim = arch.kv_dim();
    const int conv_total = 3 * arch.visits * (2 * kv_dim + 2 * arch.hidden);
    detail::compact_conv_kernel<<<static_cast<unsigned>((conv_total + detail::k_nt - 1) /
                                                        detail::k_nt),
                                  detail::k_nt, 0, stream>>>(
        d4, b4, h4, m, path_len, pack, arch.visits, kv_dim, arch.hidden);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::inkling2::dyn
