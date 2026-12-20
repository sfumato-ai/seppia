#pragma once

#include "models/common/dflash2.h"
#include "models/common/dflash2/kernels/device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace seppia::dflash2::kernels::detail {

using seppia::kernels::i8_sm_word_to_i8x4;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::warp_reduce_sum;

enum class CodebookFmt : uint8_t { bf16, int8, int4 };

template <CodebookFmt Fmt>
__device__ __forceinline__ float read_codebook(const void* data, const void* scales, int32_t row,
                                               int col, int rank) {
    if constexpr (Fmt == CodebookFmt::int4) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const uint16_t*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 3) +
            static_cast<std::size_t>(col >> 3);
        const int q = static_cast<int>((qw[word_idx] >> ((col & 7) * 4)) & 0x0Fu) - 8;
        const std::size_t g_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 7) +
            static_cast<std::size_t>(col >> 7);
        return static_cast<float>(q) * __half2float(__ushort_as_half(sc[g_idx]));
    } else if constexpr (Fmt == CodebookFmt::int8) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const float*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 2) +
            static_cast<std::size_t>(col >> 2);
        const uint32_t unpacked = i8_sm_word_to_i8x4(qw[word_idx]);
        const int8_t v = static_cast<int8_t>((unpacked >> ((col & 3) * 8)) & 0xFFu);
        return static_cast<float>(v) * sc[row];
    } else {
        const std::size_t idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank) +
            static_cast<std::size_t>(col);
        const auto* b = static_cast<const __nv_bfloat16*>(data);
        return __bfloat162float(b[idx]);
    }
}

template <CodebookFmt Fmt>
__device__ __forceinline__ void load_pred_h_to_smem(const void* __restrict__ pred_data,
                                                    const void* __restrict__ pred_scales,
                                                    const __nv_bfloat16* __restrict__ h_sel,
                                                    int32_t pred_tok, int32_t pred_vocab,
                                                    std::size_t h_off, int rank, int tid,
                                                    float* __restrict__ sm_ph) {
    if (pred_tok < 0 || pred_tok >= pred_vocab) {
        for (int r = tid; r < rank; r += 512) sm_ph[r] = 0.0f;
        return;
    }
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ps =
                seppia::kernels::ld_ro_weight_f32(static_cast<const float*>(pred_scales) + pred_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                const uint2 qw = seppia::kernels::ld_ro_weight_u32x2(
                    reinterpret_cast<const uint2*>(prow + (r >> 2)));
                float hf[8];
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l0) * ps * hf[0],
                    seppia::kernels::bf16_hi_to_f32(l0) * ps * hf[1],
                    seppia::kernels::bf16_lo_to_f32(h0) * ps * hf[2],
                    seppia::kernels::bf16_hi_to_f32(h0) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l1) * ps * hf[4],
                    seppia::kernels::bf16_hi_to_f32(l1) * ps * hf[5],
                    seppia::kernels::bf16_lo_to_f32(h1) * ps * hf[6],
                    seppia::kernels::bf16_hi_to_f32(h1) * ps * hf[7]);
            }
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* prow = static_cast<const __nv_bfloat16*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) * static_cast<std::size_t>(rank);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                float pf[8], hf[8];
                seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(prow + r), pf);
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                *reinterpret_cast<float4*>(sm_ph + r) =
                    make_float4(pf[0] * hf[0], pf[1] * hf[1], pf[2] * hf[2], pf[3] * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) =
                    make_float4(pf[4] * hf[4], pf[5] * hf[5], pf[6] * hf[6], pf[7] * hf[7]);
            }
        } else {
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* psc = static_cast<const uint16_t*>(pred_scales) +
                              static_cast<std::size_t>(pred_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                const uint32_t w = seppia::kernels::ld_ro_weight_u32(prow + (r >> 3));
                const float ps = __half2float(
                    __ushort_as_half(seppia::kernels::ld_ro_weight_u16(psc + (r >> 7))));
                float hf[8];
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    static_cast<float>(static_cast<int>(w & 0xFu) - 8) * ps * hf[0],
                    static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8) * ps * hf[1],
                    static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8) * ps * hf[2],
                    static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8) * ps * hf[4],
                    static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8) * ps * hf[5],
                    static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8) * ps * hf[6],
                    static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8) * ps * hf[7]);
            }
        }
    } else {
        for (int r = tid; r < rank; r += 512) {
            const float pv = read_codebook<Fmt>(pred_data, pred_scales, pred_tok, r, rank);
            const float hv =
                __bfloat162float(pdl_ldg_dep_bf16(h_sel + h_off + static_cast<std::size_t>(r)));
            sm_ph[r] = pv * hv;
        }
    }
}

template <CodebookFmt Fmt>
__device__ __forceinline__ float dot_succ_warp(const void* __restrict__ succ_data,
                                               const void* __restrict__ succ_scales,
                                               const float* __restrict__ sm_ph, int32_t cand_tok,
                                               int32_t succ_vocab, int rank, int lane) {
    if (cand_tok < 0 || cand_tok >= succ_vocab) return 0.0f;
    float acc = 0.0f;
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ss =
                seppia::kernels::ld_ro_weight_f32(static_cast<const float*>(succ_scales) + cand_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint2 qw = seppia::kernels::ld_ro_weight_u32x2(
                    reinterpret_cast<const uint2*>(srow + (r >> 2)));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                acc = fmaf(ph0.x, seppia::kernels::bf16_lo_to_f32(l0), acc);
                acc = fmaf(ph0.y, seppia::kernels::bf16_hi_to_f32(l0), acc);
                acc = fmaf(ph0.z, seppia::kernels::bf16_lo_to_f32(h0), acc);
                acc = fmaf(ph0.w, seppia::kernels::bf16_hi_to_f32(h0), acc);
                acc = fmaf(ph1.x, seppia::kernels::bf16_lo_to_f32(l1), acc);
                acc = fmaf(ph1.y, seppia::kernels::bf16_hi_to_f32(l1), acc);
                acc = fmaf(ph1.z, seppia::kernels::bf16_lo_to_f32(h1), acc);
                acc = fmaf(ph1.w, seppia::kernels::bf16_hi_to_f32(h1), acc);
            }
            acc *= ss;
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* srow = static_cast<const __nv_bfloat16*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) * static_cast<std::size_t>(rank);
            for (int r = lane * 8; r < rank; r += 256) {
                float sf[8];
                seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(srow + r), sf);
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                acc = fmaf(ph0.x, sf[0], acc);
                acc = fmaf(ph0.y, sf[1], acc);
                acc = fmaf(ph0.z, sf[2], acc);
                acc = fmaf(ph0.w, sf[3], acc);
                acc = fmaf(ph1.x, sf[4], acc);
                acc = fmaf(ph1.y, sf[5], acc);
                acc = fmaf(ph1.z, sf[6], acc);
                acc = fmaf(ph1.w, sf[7], acc);
            }
        } else {
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* ssc = static_cast<const uint16_t*>(succ_scales) +
                              static_cast<std::size_t>(cand_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint32_t w = seppia::kernels::ld_ro_weight_u32(srow + (r >> 3));
                const float ss = __half2float(
                    __ushort_as_half(seppia::kernels::ld_ro_weight_u16(ssc + (r >> 7))));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                float gacc = ph0.x * static_cast<float>(static_cast<int>(w & 0xFu) - 8);
                gacc = fmaf(ph0.y, static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.z, static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.w, static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.x, static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.y, static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.z, static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.w, static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8), gacc);
                acc = fmaf(gacc, ss, acc);
            }
        }
    } else {
        for (int r = lane; r < rank; r += 32) {
            acc = fmaf(sm_ph[r], read_codebook<Fmt>(succ_data, succ_scales, cand_tok, r, rank), acc);
        }
    }
    return warp_reduce_sum(acc);
}

template <class Fn>
inline void dispatch_codebook_fmt(const weights::Dense& pred_codebook,
                                  const weights::Dense& succ_codebook, int rank, Fn&& launch) {
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector: codebook formats must match");
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector: int4 codebooks require group-128 scales");
        launch(std::integral_constant<CodebookFmt, CodebookFmt::int4>{}, pred_codebook.scales,
               succ_codebook.scales);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector: int8 codebooks require scales");
        launch(std::integral_constant<CodebookFmt, CodebookFmt::int8>{}, pred_codebook.scales,
               succ_codebook.scales);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        launch(std::integral_constant<CodebookFmt, CodebookFmt::bf16>{}, nullptr, nullptr);
    } else {
        throw std::invalid_argument("dflash2::selector: unsupported codebook format");
    }
}

}  // namespace seppia::dflash2::kernels::detail
