#pragma once

#include "kernels/common/quant_decode.cuh"
#include "kernels/moe/wgemm_common.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::detail {

template <int k_tm, QuantFormat k_fmt>
struct WgemmQ8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 2;
    static constexpr int k_ws = 2;
    static constexpr bool k_has_min =
        (k_fmt == QuantFormat::q4_k || k_fmt == QuantFormat::q5_k);
    static constexpr bool k_sub16 =
        (k_fmt == QuantFormat::q6_k || k_fmt == QuantFormat::q3_k);
    static constexpr bool k_sub16_min = (k_fmt == QuantFormat::q2_k);
    static constexpr bool k_blk32 =
        (k_fmt == QuantFormat::q4_0 || k_fmt == QuantFormat::q8_0 ||
         k_fmt == QuantFormat::iq4_nl || k_fmt == QuantFormat::mxfp4);
    static constexpr int k_wstride_bytes =
        (k_fmt == QuantFormat::q8_0)
            ? 144
            : ((k_fmt == QuantFormat::q5_k || k_fmt == QuantFormat::q6_k)
                   ? 112
                   : ((k_fmt == QuantFormat::q2_k) ? 48 : 80));
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_ads_bytes = k_tm * 4 * static_cast<int>(sizeof(float2));
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_ads = k_as * k_a_bytes;
    static constexpr int k_off_w = k_off_ads + k_as * k_ads_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_tm == 32 || k_tm == 64);
    static_assert(k_fmt != QuantFormat::q8_0 || k_tm == 32);
    static_assert(k_smem_bytes <= 49152);
    static_assert(k_smem_bytes >= k_tm * 136 * static_cast<int>(sizeof(uint16_t)));
};

__device__ __forceinline__ uint32_t dec_q3k_word(uint32_t qw, uint32_t hw, int sub, int shift) {
    const uint32_t lo = (qw >> shift) & 0x03030303u;
    const uint32_t hi = ((sub <= 2) ? (hw << (2 - sub)) : (hw >> (sub - 2))) & 0x04040404u;
    return ((lo | hi) + 0x7C7C7C7Cu) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t mxfp4_sel_to_s8x4(uint32_t sel) {
    constexpr uint32_t k_pos_lo = 0x03020100u;
    constexpr uint32_t k_pos_hi = 0x0C080604u;
    constexpr uint32_t k_neg_lo = 0xFDFEFF00u;
    constexpr uint32_t k_neg_hi = 0xF4F8FAFCu;
    const uint32_t sel7 = sel & 0x7777u;
    const uint32_t pos = __byte_perm(k_pos_lo, k_pos_hi, sel7);
    const uint32_t neg = __byte_perm(k_neg_lo, k_neg_hi, sel7);
    const uint32_t smask = __byte_perm(0x0000FF00u, 0u, (sel >> 3) & 0x1111u);
    return (pos & ~smask) | (neg & smask);
}

__device__ __forceinline__ void mxfp4_u32_to_s8x4_pair(uint32_t q32, uint32_t& lo_out,
                                                       uint32_t& hi_out) {
    const uint32_t q4 = q32 >> 4;
    const uint32_t p_lo = (q32 & 0x000F000Fu) | (q4 & 0x00F000F0u);
    const uint32_t p_hi = (q4 & 0x000F000Fu) | ((q32 >> 8) & 0x00F000F0u);
    lo_out = mxfp4_sel_to_s8x4(__byte_perm(p_lo, 0u, 0x4420u));
    hi_out = mxfp4_sel_to_s8x4(__byte_perm(p_hi, 0u, 0x4420u));
}

__device__ __forceinline__ void load_w_mxfp4_half(unsigned char* ws, int tid, const uint8_t* wbase0,
                                                  const uint8_t* wbase1, int row_bytes, int ks) {
    constexpr int k_wstride = 80;
    const int ks_off = ks * 68;
    const int grp = tid >> 4;
    const int col_off = (tid & 15) * 4;
    const std::size_t base_off = static_cast<std::size_t>(grp) * row_bytes + ks_off + col_off;
    const std::size_t step16 = static_cast<std::size_t>(16) * row_bytes;
    const uint8_t* p0 = wbase0 + base_off;
    const uint8_t* p1 = wbase1 + base_off;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = grp + i * 16;
        cp_async4(ws + r * k_wstride + col_off, p0);
        cp_async4(ws + (64 + r) * k_wstride + col_off, p1);
        p0 += step16;
        p1 += step16;
    }
    if (tid < 128) {
        const uint8_t* tb = (tid < 64) ? wbase0 : wbase1;
        cp_async4(ws + tid * k_wstride + 64,
                  tb + static_cast<std::size_t>(tid & 63) * row_bytes + ks_off + 64);
    }
}

__device__ __forceinline__ uint32_t mxfp4_pack4_nibs(uint32_t w, bool hi) {
    const uint32_t v = hi ? (w >> 4) : w;
    return (v & 0x0Fu) | ((v >> 4) & 0xF0u) | ((v >> 8) & 0x0F00u) | ((v >> 12) & 0xF000u);
}

__device__ __forceinline__ void load_w_mxfp4_col_g32_half(unsigned char* ws, int tid,
                                                          const uint8_t* expert_base, int n0,
                                                          int hidden, int ks) {
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * sizeof(BlockMXFP4);
    const std::size_t half_d = static_cast<std::size_t>(hidden >> 1);
    const std::size_t n0_half = static_cast<std::size_t>(n0 >> 1);
    if (tid < 32) {
        const int kk = tid >> 3;
        const int off16 = (tid & 7) * 16;
        const uint8_t* src_sc =
            expert_base + static_cast<std::size_t>(ks * 4 + kk) * group_bytes + n0 + off16;
        cp_async16(ws + 8192 + kk * 128 + off16, src_sc);
    }
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int idx16 = tid + iter * 256;
        const int kk = idx16 >> 7;
        const int k = (idx16 >> 2) & 31;
        const int off16 = (idx16 & 3) * 16;
        const uint8_t* src_c = expert_base + static_cast<std::size_t>(ks * 4 + kk) * group_bytes +
                               hidden + static_cast<std::size_t>(k) * half_d + n0_half + off16;
        cp_async16(ws + idx16 * 16, src_c);
    }
}

template <QuantFormat k_fmt, bool k_s8tc = false, bool k_col_g32 = false>
__device__ __forceinline__ void load_w_half_q8(unsigned char* w_smem, uint32_t slot, int tid,
                                               const uint8_t* wbase0, int w_half_bytes,
                                               int row_bytes, int ks) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    unsigned char* ws = w_smem + slot;
    if constexpr (k_col_g32) {
        static_assert(k_fmt == QuantFormat::mxfp4);
        load_w_mxfp4_col_g32_half(ws, tid, wbase0, w_half_bytes, row_bytes, ks);
        return;
    }
    const int sb = ks >> 1;
    const int half = ks & 1;

    if constexpr (k_s8tc) {
        static_assert(k_fmt == QuantFormat::iq4_xs || k_fmt == QuantFormat::q4_k ||
                      k_fmt == QuantFormat::q2_k || k_fmt == QuantFormat::q3_k);
        constexpr int k_tile_bytes = static_cast<int>(moe_s8tc_tile_bytes(k_fmt));
        const int strip_bytes = 16 * row_bytes;
        if constexpr (k_fmt == QuantFormat::q2_k) {
            static_assert(sizeof(MoeS8tcTileQ2_K) == 1344);
            static_assert(8 * (512 + 128 + 64) <= k_tn * k_wstride);
            const int st = tid >> 5;
            const int lane = tid & 31;
            const uint8_t* src_strip = wbase0 + (st >= 4 ? w_half_bytes : 0) +
                                       (st & 3) * strip_bytes + sb * k_tile_bytes;
            cp_async16_256b(smem_addr(ws + st * 512 + lane * 16), src_strip + half * 512 + lane * 16);
            if (lane < 16) {
                cp_async8(ws + 4096 + st * 128 + lane * 8,
                          src_strip + 1024 + lane * 16 + half * 8);
                cp_async4(ws + 5120 + st * 64 + lane * 4, src_strip + 1280 + lane * 4);
            }
            return;
        } else if constexpr (k_fmt == QuantFormat::q3_k) {
            static_assert(sizeof(MoeS8tcTileQ3_K) == 1760);
            static_assert(8 * (512 + 512 + 224) <= k_tn * k_wstride);
            const int st = tid >> 5;
            const int lane = tid & 31;
            const int off16 = lane * 16;
            const uint8_t* src_strip = wbase0 + (st >= 4 ? w_half_bytes : 0) +
                                       (st & 3) * strip_bytes + sb * k_tile_bytes;
            cp_async16_256b(smem_addr(ws + st * 512 + off16), src_strip + half * 512 + off16);
            cp_async16_256b(smem_addr(ws + 4096 + st * 512 + off16), src_strip + 1024 + off16);
            if (lane < 14) {
                cp_async16(ws + 8192 + st * 224 + off16, src_strip + 1536 + off16);
            }
            return;
        } else {
            const uint8_t* wbase1 = wbase0 + w_half_bytes;
            const int st = tid >> 6;
            const int off16 = (tid & 63) * 16;
            const int ql_src_off = st * strip_bytes + sb * k_tile_bytes + half * 1024 + off16;
            cp_async16_256b(smem_addr(ws + st * 1024 + off16), wbase0 + ql_src_off);
            cp_async16_256b(smem_addr(ws + (4 + st) * 1024 + off16), wbase1 + ql_src_off);
            constexpr int k_hdr_threads = (k_fmt == QuantFormat::iq4_xs) ? 32 : 64;
            constexpr int k_hdr_shift = (k_fmt == QuantFormat::iq4_xs) ? 3 : 4;
            constexpr int k_hdr_mask = (k_fmt == QuantFormat::iq4_xs) ? 7 : 15;
            constexpr int k_hdr_strip_bytes = (k_fmt == QuantFormat::iq4_xs) ? 128 : 256;
            if (tid < k_hdr_threads) {
                const int hst = tid >> k_hdr_shift;
                const int hoff = (tid & k_hdr_mask) * 16;
                const int src_off = hst * strip_bytes + sb * k_tile_bytes + 2048 + hoff;
                cp_async16(ws + 8192 + hst * k_hdr_strip_bytes + hoff, wbase0 + src_off);
                cp_async16(ws + 8192 + (4 + hst) * k_hdr_strip_bytes + hoff, wbase1 + src_off);
            }
            return;
        }
    }

    const uint8_t* wbase1 = wbase0 + w_half_bytes;

    if constexpr (k_fmt == QuantFormat::iq4_xs) {
        const int sb_off = sb * 136;
        const int qs_off = sb_off + 8 + half * 64;
        const int r0 = tid >> 3;
        const int c8 = (tid & 7) * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 32;
            cp_async8(ws + r * k_wstride + 16 + c8, wbase0 + r * row_bytes + qs_off + c8);
            cp_async8(ws + (64 + r) * k_wstride + 16 + c8, wbase1 + r * row_bytes + qs_off + c8);
        }
        if (tid < 64) {
            cp_async8(ws + tid * k_wstride, wbase0 + tid * row_bytes + sb_off);
        } else if (tid < 128) {
            cp_async8(ws + tid * k_wstride, wbase1 + (tid - 64) * row_bytes + sb_off);
        }
    } else if constexpr (k_fmt == QuantFormat::q4_k) {
        const int sb_off = sb * 144;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 16 + c16), p0 + 16 + half * 64 + c16);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 16 + c16), p1 + 16 + half * 64 + c16);
        if (c16 == 0) {
            cp_async16(ws + r * k_wstride, p0);
            cp_async16(ws + (64 + r) * k_wstride, p1);
        }
    } else if constexpr (k_fmt == QuantFormat::q5_k) {
        const int sb_off = sb * 176;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off + c16;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off + c16;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 48 + c16), p0 + 48 + half * 64);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 48 + c16), p1 + 48 + half * 64);
        if (c16 < 48) {
            cp_async16(ws + r * k_wstride + c16, p0);
            cp_async16(ws + (64 + r) * k_wstride + c16, p1);
        }
    } else if constexpr (k_fmt == QuantFormat::mxfp4) {
        load_w_mxfp4_half(ws, tid, wbase0, wbase1, row_bytes, ks);
    } else if constexpr (k_fmt == QuantFormat::iq4_nl || k_fmt == QuantFormat::q4_0) {
        const int r = tid >> 2;
        const int b = tid & 3;
        const int blk_off = (ks * 4 + b) * static_cast<int>(sizeof(BlockQ4_0));
#pragma unroll 1
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + blk_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            auto* qd = reinterpret_cast<uint32_t*>(dst + 16 + b * 16);
            if ((reinterpret_cast<std::uintptr_t>(bp) & 2u) != 0u) {
                *reinterpret_cast<uint16_t*>(dst + b * 2) =
                    ld16_b2(reinterpret_cast<const uint16_t*>(bp));
                const auto* p32 = reinterpret_cast<const uint32_t*>(bp + 2);
                qd[0] = __ldg(p32 + 0);
                qd[1] = __ldg(p32 + 1);
                qd[2] = __ldg(p32 + 2);
                qd[3] = __ldg(p32 + 3);
            } else {
                const auto* p32 = reinterpret_cast<const uint32_t*>(bp);
                const uint32_t w0 = __ldg(p32 + 0);
                const uint32_t w1 = __ldg(p32 + 1);
                const uint32_t w2 = __ldg(p32 + 2);
                const uint32_t w3 = __ldg(p32 + 3);
                const uint32_t w4 =
                    static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(bp + 16)));
                *reinterpret_cast<uint16_t*>(dst + b * 2) = static_cast<uint16_t>(w0);
                qd[0] = __byte_perm(w0, w1, 0x5432u);
                qd[1] = __byte_perm(w1, w2, 0x5432u);
                qd[2] = __byte_perm(w2, w3, 0x5432u);
                qd[3] = __byte_perm(w3, w4, 0x5432u);
            }
        }
    } else if constexpr (k_fmt == QuantFormat::q2_k) {
        const int sb_off = sb * static_cast<int>(sizeof(BlockQ2_K));
        const int grp = tid >> 3;
        const int col_off = (tid & 7) * 4;
        const std::size_t qs_base =
            static_cast<std::size_t>(grp) * row_bytes + sb_off + 16 + half * 32 + col_off;
        const std::size_t step32 = static_cast<std::size_t>(32) * row_bytes;
        const uint8_t* p0 = wbase0 + qs_base;
        const uint8_t* p1 = wbase1 + qs_base;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = grp + i * 32;
            cp_async4(ws + r * k_wstride + 16 + col_off, p0);
            cp_async4(ws + (64 + r) * k_wstride + 16 + col_off, p1);
            p0 += step32;
            p1 += step32;
        }
        const int sr = tid >> 1;
        const int sc_off = (tid & 1) * 4;
        const uint8_t* sc_base = (sr < 64) ? wbase0 : wbase1;
        cp_async4(ws + sr * k_wstride + 8 + sc_off,
                  sc_base + static_cast<std::size_t>(sr & 63) * row_bytes + sb_off + half * 8 +
                      sc_off);
        if (tid < 128) {
            const uint8_t* dm_base = (tid < 64) ? wbase0 : wbase1;
            cp_async4(ws + tid * k_wstride,
                      dm_base + static_cast<std::size_t>(tid & 63) * row_bytes + sb_off + 80);
        }
    } else if constexpr (k_fmt == QuantFormat::iq3_s) {
        const int r = tid >> 2;
        const int c = tid & 3;
        const int sb_off = sb * static_cast<int>(sizeof(BlockIQ3_S));
#pragma unroll 1
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + sb_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            auto* qs_dst = reinterpret_cast<uint32_t*>(dst + 16);
            auto* sg_dst = reinterpret_cast<uint32_t*>(dst + 48);
            qs_dst[c * 2 + 0] = load_u32_b2_perm(bp + 2 + half * 32 + c * 8);
            qs_dst[c * 2 + 1] = load_u32_b2_perm(bp + 2 + half * 32 + c * 8 + 4);
            sg_dst[c] = load_u32_b2_perm(bp + 74 + half * 16 + c * 4);
            if (c == 0) {
                *reinterpret_cast<uint16_t*>(dst) = ld16_b2(reinterpret_cast<const uint16_t*>(bp));
                *reinterpret_cast<uint16_t*>(dst + 2) =
                    ld16_b2(reinterpret_cast<const uint16_t*>(bp + 106 + half * 2));
                *reinterpret_cast<uint32_t*>(dst + 4) = load_u32_b2_perm(bp + 66 + half * 4);
            }
        }
    } else if constexpr (k_fmt == QuantFormat::q8_0) {
        const int r = tid >> 2;
        const int b = tid & 3;
        const int blk_off = (ks * 4 + b) * static_cast<int>(sizeof(BlockQ8_0));
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + blk_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            *reinterpret_cast<uint16_t*>(dst + b * 2) =
                ld16_b2(reinterpret_cast<const uint16_t*>(bp));
            auto* qd = reinterpret_cast<uint32_t*>(dst + 16 + b * 32);
#pragma unroll
            for (int j = 0; j < 8; ++j) qd[j] = load_u32_b2_perm(bp + 2 + j * 4);
        }
    } else if constexpr (k_fmt == QuantFormat::q3_k) {
        const int r = tid >> 2;
        const int c = tid & 3;
        const int sb_off = sb * static_cast<int>(sizeof(BlockQ3_K));
#pragma unroll 1
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + sb_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            auto* hm_dst = reinterpret_cast<uint32_t*>(dst + 16);
            auto* qs_dst = reinterpret_cast<uint32_t*>(dst + 48);
            hm_dst[c * 2 + 0] = load_u32_b2_perm(bp + c * 8);
            hm_dst[c * 2 + 1] = load_u32_b2_perm(bp + c * 8 + 4);
            qs_dst[c * 2 + 0] = load_u32_b2_perm(bp + 32 + half * 32 + c * 8);
            qs_dst[c * 2 + 1] = load_u32_b2_perm(bp + 32 + half * 32 + c * 8 + 4);
            if (c < 3) {
                reinterpret_cast<uint32_t*>(dst)[c] = load_u32_b2_perm(bp + 96 + c * 4);
            } else {
                *reinterpret_cast<uint16_t*>(dst + 12) =
                    ld16_b2(reinterpret_cast<const uint16_t*>(bp + 108));
            }
        }
    } else {
        static_assert(k_fmt == QuantFormat::q6_k);
        const int r = tid >> 2;
        const int c = tid & 3;
        const int sb_off = sb * static_cast<int>(sizeof(BlockQ6_K));
#pragma unroll 1
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + sb_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            auto* ql_dst = reinterpret_cast<uint32_t*>(dst + 48);
            auto* qh_dst = reinterpret_cast<uint32_t*>(dst + 16);
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                ql_dst[c * 4 + j] = load_u32_b2_perm(bp + half * 64 + (c * 4 + j) * 4);
            }
            qh_dst[c * 2 + 0] = load_u32_b2_perm(bp + 128 + half * 32 + c * 8);
            qh_dst[c * 2 + 1] = load_u32_b2_perm(bp + 128 + half * 32 + c * 8 + 4);
            if (c < 2) {
                reinterpret_cast<uint32_t*>(dst)[c] =
                    load_u32_b2_perm(bp + 192 + half * 8 + c * 4);
            } else if (c == 2) {
                *reinterpret_cast<uint16_t*>(dst + 8) =
                    ld16_b2(reinterpret_cast<const uint16_t*>(bp + 208));
            }
        }
    }
}

template <QuantFormat k_fmt, bool k_s8tc = false, bool k_col_g32 = false>
__device__ __forceinline__ void decode_q8_scale(const unsigned char* ws, int col, int ib,
                                                int kk_g, float& s_a, float& s_b) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    if constexpr (k_col_g32) {
        static_assert(k_fmt == QuantFormat::mxfp4);
        s_a = quant_e8m0_to_f32_half(ws[8192 + kk_g * 128 + col]);
        s_b = 0.0f;
        return;
    }
    if constexpr (k_s8tc && k_fmt == QuantFormat::q3_k) {
        const int strip = col >> 4;
        const int r = col & 15;
        const unsigned char* hstrip = ws + 8192 + strip * 224;
        const auto* sc = reinterpret_cast<const uint32_t*>(hstrip + r * 12);
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(hstrip + 192 + r * 2));
        decode_q3k_subblock_scales(sc[0], sc[1], sc[2], d, ib, s_a, s_b);
        return;
    }
    const unsigned char* row_blk = nullptr;
    if constexpr (k_s8tc) {
        constexpr int k_hdr_row_bytes = (k_fmt == QuantFormat::iq4_xs) ? 8 : 16;
        row_blk = ws + 8192 + col * k_hdr_row_bytes;
    } else {
        row_blk = ws + col * k_wstride;
    }

    if constexpr (k_fmt == QuantFormat::iq4_xs) {
        const uint2 hdr = *reinterpret_cast<const uint2*>(row_blk);
        const int ls = static_cast<int>(((hdr.y >> (4 * ib)) & 0x0Fu) |
                                        (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        s_a = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
              static_cast<float>(ls - 32);
        s_b = 0.0f;
    } else if constexpr (k_fmt == QuantFormat::q4_k || k_fmt == QuantFormat::q5_k) {
        const uint4 hdr = *reinterpret_cast<const uint4*>(row_blk);
        const int kk = ib & 3;
        const uint32_t sc =
            ib < 4 ? ((hdr.y >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk)) & 0x0Fu) | ((hdr.y >> (8 * kk + 2)) & 0x30u));
        const uint32_t mv =
            ib < 4 ? ((hdr.z >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk + 4)) & 0x0Fu) | ((hdr.z >> (8 * kk + 2)) & 0x30u));
        s_a = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
              static_cast<float>(sc);
        s_b = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16))) *
              static_cast<float>(mv);
    } else if constexpr (k_fmt == QuantFormat::mxfp4) {
        s_a = quant_e8m0_to_f32_half(row_blk[kk_g * 17]);
        s_b = 0.0f;
    } else if constexpr (k_fmt == QuantFormat::iq4_nl || k_fmt == QuantFormat::q4_0 ||
                         k_fmt == QuantFormat::q8_0) {
        s_a = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(row_blk + kk_g * 2));
        s_b = 0.0f;
    } else if constexpr (k_fmt == QuantFormat::iq3_s) {
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(row_blk));
        const uint8_t sc_b = row_blk[2 + (kk_g >> 1)];
        const uint32_t ls = (kk_g & 1) ? static_cast<uint32_t>(sc_b >> 4)
                                       : static_cast<uint32_t>(sc_b & 0x0Fu);
        s_a = d * static_cast<float>(1u + 2u * ls);
        s_b = 0.0f;
    } else if constexpr (k_fmt == QuantFormat::q2_k) {
        s_a = 0.0f;
        s_b = 0.0f;
    } else if constexpr (k_fmt == QuantFormat::q3_k) {
        const auto* sc = reinterpret_cast<const uint32_t*>(row_blk);
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(row_blk + 12));
        decode_q3k_subblock_scales(sc[0], sc[1], sc[2], d, ib, s_a, s_b);
    } else {
        static_assert(k_fmt == QuantFormat::q6_k);
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(row_blk + 8));
        const int sc0 = static_cast<int>(static_cast<int8_t>(row_blk[kk_g * 2]));
        const int sc1 = static_cast<int>(static_cast<int8_t>(row_blk[kk_g * 2 + 1]));
        s_a = d * static_cast<float>(sc0);
        s_b = d * static_cast<float>(sc1);
    }
}

template <QuantFormat k_fmt, WgemmMode k_mode, bool k_split, bool k_s8tc = false,
          bool k_col_g32 = false>
__device__ __forceinline__ void decode_w_half_q8(const unsigned char* ws, int warp, int lane,
                                                 int g, int c, int kk, int ib, uint32_t (&b0)[2],
                                                 uint32_t (&b1)[2]) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    if constexpr (k_col_g32) {
        static_assert(k_fmt == QuantFormat::mxfp4 && k_mode == WgemmMode::down && !k_split);
        const bool is_odd = (g & 1) != 0;
        const int k_base = (is_odd ? 16 : 0) + c * 4;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int j = (warp * 16 + nt * 8 + g) >> 1;
            const unsigned char* col_base = ws + (kk * 32 + k_base) * 64 + j;
            const uint32_t my4 = static_cast<uint32_t>(col_base[0]) |
                                 (static_cast<uint32_t>(col_base[64]) << 8) |
                                 (static_cast<uint32_t>(col_base[128]) << 16) |
                                 (static_cast<uint32_t>(col_base[192]) << 24);
            const uint32_t peer4 = __shfl_xor_sync(0xFFFFFFFFu, my4, 4);
            const uint32_t w_lo = is_odd ? peer4 : my4;
            const uint32_t w_hi = is_odd ? my4 : peer4;
            b0[nt] = mxfp4_sel_to_s8x4(mxfp4_pack4_nibs(w_lo, is_odd));
            b1[nt] = mxfp4_sel_to_s8x4(mxfp4_pack4_nibs(w_hi, is_odd));
        }
        return;
    }
    if constexpr (k_s8tc) {
        if constexpr (k_fmt == QuantFormat::q2_k) {
            const auto* qs_u32 = reinterpret_cast<const uint32_t*>(ws);
            const int shift = 2 * kk;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int strip0 = warp >> 1;
                const int h = warp & 1;
                const int r_loc = h * 8 + g;
                const unsigned char* sc0 = ws + 4096 + strip0 * 128 + r_loc * 8 + 2 * kk;
                const unsigned char* sc1 = ws + 4096 + (4 + strip0) * 128 + r_loc * 8 + 2 * kk;
                const int idx0 = (strip0 * 32 + lane) * 4 + h;
                b0[0] = ((qs_u32[idx0] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc0[0] & 0x0Fu);
                b1[0] = ((qs_u32[idx0 + 2] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc0[1] & 0x0Fu);
                const int idx1 = ((4 + strip0) * 32 + lane) * 4 + h;
                b0[1] = ((qs_u32[idx1] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc1[0] & 0x0Fu);
                b1[1] = ((qs_u32[idx1 + 2] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc1[1] & 0x0Fu);
            } else {
                const unsigned char* sc0 = ws + 4096 + warp * 128 + g * 8 + 2 * kk;
                const unsigned char* sc1 = ws + 4096 + warp * 128 + (8 + g) * 8 + 2 * kk;
                const int idx = (warp * 32 + lane) * 4;
                b0[0] = ((qs_u32[idx] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc0[0] & 0x0Fu);
                b1[0] = ((qs_u32[idx + 2] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc0[1] & 0x0Fu);
                asm volatile("" : "+r"(b0[0]), "+r"(b1[0]));
                b0[1] = ((qs_u32[idx + 1] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc1[0] & 0x0Fu);
                b1[1] = ((qs_u32[idx + 3] >> shift) & 0x03030303u) *
                        static_cast<uint32_t>(sc1[1] & 0x0Fu);
            }
            return;
        } else if constexpr (k_fmt == QuantFormat::q3_k) {
            const auto* qs_u32 = reinterpret_cast<const uint32_t*>(ws);
            const auto* hm_u32 = reinterpret_cast<const uint32_t*>(ws + 4096);
            const int shift = 2 * kk;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int strip0 = warp >> 1;
                const int h = warp & 1;
                const int idx0 = (strip0 * 32 + lane) * 4 + h;
                b0[0] = dec_q3k_word(qs_u32[idx0], hm_u32[idx0], ib, shift);
                b1[0] = dec_q3k_word(qs_u32[idx0 + 2], hm_u32[idx0 + 2], ib, shift);
                const int idx1 = ((4 + strip0) * 32 + lane) * 4 + h;
                b0[1] = dec_q3k_word(qs_u32[idx1], hm_u32[idx1], ib, shift);
                b1[1] = dec_q3k_word(qs_u32[idx1 + 2], hm_u32[idx1 + 2], ib, shift);
            } else {
                const int idx = (warp * 32 + lane) * 4;
                b0[0] = dec_q3k_word(qs_u32[idx], hm_u32[idx], ib, shift);
                b1[0] = dec_q3k_word(qs_u32[idx + 2], hm_u32[idx + 2], ib, shift);
                asm volatile("" : "+r"(b0[0]), "+r"(b1[0]));
                b0[1] = dec_q3k_word(qs_u32[idx + 1], hm_u32[idx + 1], ib, shift);
                b1[1] = dec_q3k_word(qs_u32[idx + 3], hm_u32[idx + 3], ib, shift);
            }
            return;
        } else {
            const auto* ql_base = reinterpret_cast<const uint4*>(ws);
            const int qg = kk >> 1;
            const bool q_odd = (kk & 1) != 0;
            uint32_t w0 = 0u;
            uint32_t w1 = 0u;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int strip0 = warp >> 1;
                const bool hi_half = (warp & 1) != 0;
                const uint4 p0 = ql_base[(strip0 * 2 + qg) * 32 + lane];
                const uint4 p1 = ql_base[((4 + strip0) * 2 + qg) * 32 + lane];
                w0 = q_odd ? (hi_half ? p0.w : p0.z) : (hi_half ? p0.y : p0.x);
                w1 = q_odd ? (hi_half ? p1.w : p1.z) : (hi_half ? p1.y : p1.x);
            } else {
                const uint4 p = ql_base[(warp * 2 + qg) * 32 + lane];
                w0 = q_odd ? p.z : p.x;
                w1 = q_odd ? p.w : p.y;
            }
            if constexpr (k_fmt == QuantFormat::iq4_xs) {
                b0[0] = iq4_lo_to_s8x4(w0);
                b1[0] = iq4_hi_to_s8x4(w0);
                b0[1] = iq4_lo_to_s8x4(w1);
                b1[1] = iq4_hi_to_s8x4(w1);
            } else {
                b0[0] = w0 & 0x0F0F0F0Fu;
                b1[0] = (w0 >> 4) & 0x0F0F0F0Fu;
                b0[1] = w1 & 0x0F0F0F0Fu;
                b1[1] = (w1 >> 4) & 0x0F0F0F0Fu;
            }
            return;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int base_n = (k_mode == WgemmMode::up && k_split) ? (nt * 64 + warp * 8)
                                                                    : (warp * 16 + nt * 8);
            const unsigned char* rb = ws + (base_n + g) * k_wstride;
            if constexpr (k_fmt == QuantFormat::mxfp4) {
                const int off = kk * 17 + 1 + c * 4;
                const int w_idx = off >> 2;
                const unsigned rem = static_cast<unsigned>((kk + 1) & 3);
                const auto* rw = reinterpret_cast<const uint32_t*>(rb);
                const uint32_t w0 = rw[w_idx];
                const uint32_t q32 =
                    (rem == 0u) ? w0 : __funnelshift_r(w0, rw[w_idx + 1], rem * 8u);
                mxfp4_u32_to_s8x4_pair(q32, b0[nt], b1[nt]);
                asm volatile("" : "+r"(b0[nt]), "+r"(b1[nt]));
            } else if constexpr (k_fmt == QuantFormat::q4_0) {
                const uint32_t q32 = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 16 + c * 4);
                b0[nt] = ((q32 & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                b1[nt] = (((q32 >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
            } else if constexpr (k_fmt == QuantFormat::iq4_xs || k_fmt == QuantFormat::iq4_nl) {
                const uint32_t q32 = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 16 + c * 4);
                b0[nt] = iq4_lo_to_s8x4(q32);
                b1[nt] = iq4_hi_to_s8x4(q32);
            } else if constexpr (k_fmt == QuantFormat::q2_k) {
                const int shift = 2 * kk;
                // 4-bit scale (<=15) * 2-bit weight (<=3) <= 45 fits per byte without carry into signed int8.
                const uint32_t sc_lo = static_cast<uint32_t>(rb[8 + 2 * kk] & 0x0Fu);
                const uint32_t sc_hi = static_cast<uint32_t>(rb[8 + 2 * kk + 1] & 0x0Fu);
                b0[nt] = ((*reinterpret_cast<const uint32_t*>(rb + 16 + c * 4) >> shift) &
                          0x03030303u) *
                         sc_lo;
                b1[nt] = ((*reinterpret_cast<const uint32_t*>(rb + 32 + c * 4) >> shift) &
                          0x03030303u) *
                         sc_hi;
            } else if constexpr (k_fmt == QuantFormat::iq3_s) {
                const uint32_t qh_b = static_cast<uint32_t>(rb[4 + kk]);
                const uint32_t idx_lo =
                    static_cast<uint32_t>(rb[16 + kk * 8 + c]) | (((qh_b >> c) & 1u) << 8);
                const uint32_t idx_hi = static_cast<uint32_t>(rb[16 + kk * 8 + 4 + c]) |
                                        (((qh_b >> (4 + c)) & 1u) << 8);
                const uint32_t sg_lo = static_cast<uint32_t>(rb[48 + kk * 4 + (c >> 1)]);
                const uint32_t sg_hi = static_cast<uint32_t>(rb[48 + kk * 4 + 2 + (c >> 1)]);
                const uint32_t s_lo = (c & 1) ? (sg_lo >> 4) : (sg_lo & 0x0Fu);
                const uint32_t s_hi = (c & 1) ? (sg_hi >> 4) : (sg_hi & 0x0Fu);
                b0[nt] = apply_sign_nib4(__ldg(iq_dev::k_iq3s_grid + idx_lo), s_lo);
                b1[nt] = apply_sign_nib4(__ldg(iq_dev::k_iq3s_grid + idx_hi), s_hi);
            } else if constexpr (k_fmt == QuantFormat::q8_0) {
                b0[nt] = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 32 + c * 4);
                b1[nt] = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 32 + 16 + c * 4);
            } else if constexpr (k_fmt == QuantFormat::q4_k) {
                const unsigned char* ql = rb + 16 + (kk >> 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                if (kk & 1) {
                    b0[nt] = (u0 >> 4) & 0x0F0F0F0Fu;
                    b1[nt] = (u1 >> 4) & 0x0F0F0F0Fu;
                } else {
                    b0[nt] = u0 & 0x0F0F0F0Fu;
                    b1[nt] = u1 & 0x0F0F0F0Fu;
                }
            } else if constexpr (k_fmt == QuantFormat::q5_k) {
                const unsigned char* ql = rb + 48 + (kk >> 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                const uint32_t lo0 = (kk & 1) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (kk & 1) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu);
                b0[nt] = lo0 | q5k_hi_bit(h0, ib);
                b1[nt] = lo1 | q5k_hi_bit(h1, ib);
            } else if constexpr (k_fmt == QuantFormat::q3_k) {
                const int shift = 2 * kk;
                const uint32_t q0 = *reinterpret_cast<const uint32_t*>(rb + 48 + c * 4);
                const uint32_t q1 = *reinterpret_cast<const uint32_t*>(rb + 64 + c * 4);
                const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                b0[nt] = dec_q3k_word(q0, h0, ib, shift);
                b1[nt] = dec_q3k_word(q1, h1, ib, shift);
            } else {
                static_assert(k_fmt == QuantFormat::q6_k);
                const unsigned char* ql = rb + 48 + (kk & 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                const uint32_t lo0 = (kk >= 2) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (kk >= 2) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu);
                b0[nt] = q6_sub32_u32(lo0 | q6k_hi2_bits(h0, kk));
                b1[nt] = q6_sub32_u32(lo1 | q6k_hi2_bits(h1, kk));
                asm volatile("" : "+r"(b0[nt]), "+r"(b1[nt]));
            }
        }
    }
}

}  // namespace seppia::kernels::moe::detail
