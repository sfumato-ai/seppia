#include "core/perf.h"
#include "kernels/attn/gqa_common.cuh"
#include "kernels/attn/gqa_decode_device.cuh"
#include "kernels/common/q8_emit.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

template <class Tag, int HeadDim>
__device__ __forceinline__ void stage_paged_q_row(uint16_t* s_q, int r, int q_local, int gqa, int g,
                                                  int row_idx, int q_heads,
                                                  const uint16_t* __restrict__ q, int lane) {
    constexpr int k_dch = HeadDim / 8;
    if (q_local >= gqa) {
        gqa_tc_store_zero_row<HeadDim>(s_q, r, lane);
        return;
    }
    const int hq = g * gqa + q_local;
    const int64_t q_off = (static_cast<int64_t>(row_idx) * q_heads + hq) * HeadDim;
    if constexpr (Tag::k_is_seal) {
        gqa_tc_stage_seal_q_row<HeadDim>(s_q, r, q + q_off, lane);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8 || Tag::k_kind == GqaKvKind::int8) {
        gqa_tc_stage_bf16_q_row_as_f16<HeadDim>(s_q, r, q + q_off, lane);
    } else if constexpr (HeadDim == 256) {
        *reinterpret_cast<uint4*>(s_q + swizzle_chunk<k_dch>(r, lane)) =
            pdl_load_gpu_relaxed_u4(q + q_off + 8 * lane);
    } else {
        const int c0 = lane >> 1;
        const int h0 = (lane & 1) << 2;
        *reinterpret_cast<uint2*>(s_q + swizzle_chunk<k_dch>(r, c0) + h0) =
            pdl_load_gpu_relaxed_u2(q + q_off + 4 * lane);
    }
}

template <class Tag, int HeadDim, bool HasResTable = false>
__device__ __forceinline__ void stage_tc_coop_kv_paged_cta(
    uint16_t* s_k, uint16_t* s_v, const int* __restrict__ s_tok, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ aux_cache, int64_t k_page_stride,
    int64_t v_page_stride, int64_t aux_page_stride, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win, const void* __restrict__ v_win,
    const uint16_t* __restrict__ seal_stash, const int32_t* __restrict__ bt, int max_pages,
    int kv_heads, int g, int pos0, int row0, int boundary, int window,
    int64_t ring_slot_stride_bytes, int slot_id, const uint16_t* s_lut, int tid, int warp,
    int lane, const int32_t* __restrict__ res_table = nullptr, int res_table_pages = 0) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_d16 = HeadDim / 16;
    constexpr int k_halves = HeadDim / 128;
    constexpr int k_i8_grps = HeadDim / k_gqa_i8_group;
    if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)window;
        (void)ring_slot_stride_bytes;
        (void)slot_id;
        (void)s_lut;
        (void)warp;
        (void)lane;
#pragma unroll
        for (int idx = tid; idx < k_tc_tile * k_d16; idx += k_tc_nt) {
            const int row = idx / k_d16;
            const int c = idx % k_d16;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            float2 sc = make_float2(0.0f, 0.0f);
            if (tok >= 0) {
                const int lp = tok >> 4;
                const int phys_page =
                    gqa_map_page_res<HasResTable>(bt, max_pages, res_table, res_table_pages, lp);
                if (!HasResTable || phys_page >= 0) {
                    const int sub = tok & 15;
                    const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
                    const int64_t sub_off = sub_tok_h * HeadDim + c * 16;
                    const auto* const kc =
                        reinterpret_cast<const uint8_t*>(
                            static_cast<const char*>(k_cache) +
                            static_cast<int64_t>(phys_page) * k_page_stride) +
                        sub_off;
                    const auto* const vc =
                        reinterpret_cast<const uint8_t*>(
                            static_cast<const char*>(v_cache) +
                            static_cast<int64_t>(phys_page) * v_page_stride) +
                        sub_off;
                    const auto* const ac =
                        reinterpret_cast<const float2*>(
                            static_cast<const char*>(aux_cache) +
                            static_cast<int64_t>(phys_page) * aux_page_stride) +
                        sub_tok_h;
                    rk = pdl_load_gpu_relaxed_u4(kc);
                    rv = pdl_load_gpu_relaxed_u4(vc);
                    sc = pdl_load_gpu_relaxed_f32x2(ac);
                }
            }
            gqa_tc_store_fp8x16_f16<HeadDim>(s_k, row, c, rk, sc.x);
            gqa_tc_store_fp8x16_f16<HeadDim>(s_v, row, c, rv, sc.y);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)window;
        (void)ring_slot_stride_bytes;
        (void)slot_id;
        (void)s_lut;
        (void)warp;
        (void)lane;
#pragma unroll
        for (int idx = tid; idx < k_tc_tile * k_d16; idx += k_tc_nt) {
            const int row = idx / k_d16;
            const int c = idx % k_d16;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sk = 0u;
            uint16_t sv = 0u;
            if (tok >= 0) {
                const int lp = tok >> 4;
                const int phys_page =
                    gqa_map_page_res<HasResTable>(bt, max_pages, res_table, res_table_pages, lp);
                if (!HasResTable || phys_page >= 0) {
                    const int sub = tok & 15;
                    const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
                    const int64_t sub_off = sub_tok_h * HeadDim + c * 16;
                    const auto* const kc =
                        reinterpret_cast<const uint8_t*>(
                            static_cast<const char*>(k_cache) +
                            static_cast<int64_t>(phys_page) * k_page_stride) +
                        sub_off;
                    const auto* const vc =
                        reinterpret_cast<const uint8_t*>(
                            static_cast<const char*>(v_cache) +
                            static_cast<int64_t>(phys_page) * v_page_stride) +
                        sub_off;
                    const auto* const ac =
                        reinterpret_cast<const uint16_t*>(
                            static_cast<const char*>(aux_cache) +
                            static_cast<int64_t>(phys_page) * aux_page_stride) +
                        sub_tok_h * (2 * k_i8_grps) + (c >> 1);
                    rk = pdl_load_gpu_relaxed_u4(kc);
                    rv = pdl_load_gpu_relaxed_u4(vc);
                    sk = pdl_load_gpu_relaxed_u16(ac);
                    sv = pdl_load_gpu_relaxed_u16(ac + k_i8_grps);
                }
            }
            gqa_tc_store_i8x16_f16<HeadDim>(s_k, row, c, rk, sk);
            gqa_tc_store_i8x16_f16<HeadDim>(s_v, row, c, rv, sv);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)aux_page_stride;
        (void)k_sink;
        (void)v_sink;
        (void)seal_stash;
        (void)boundary;
        (void)s_lut;
        (void)tid;
        const bool direct_ring = (window > 0 && ring_slot_stride_bytes > 0);
        const auto* const k_ring =
            direct_ring ? reinterpret_cast<const uint16_t*>(static_cast<const char*>(k_cache) +
                                                            static_cast<int64_t>(slot_id) *
                                                                ring_slot_stride_bytes)
                        : nullptr;
        const auto* const v_ring =
            direct_ring ? reinterpret_cast<const uint16_t*>(static_cast<const char*>(v_cache) +
                                                            static_cast<int64_t>(slot_id) *
                                                                ring_slot_stride_bytes)
                        : nullptr;
        const auto* const k_overlay =
            (direct_ring && k_win != nullptr && v_win != nullptr)
                ? static_cast<const uint16_t*>(k_win)
                : nullptr;
        const auto* const v_overlay =
            (direct_ring && k_win != nullptr && v_win != nullptr)
                ? static_cast<const uint16_t*>(v_win)
                : nullptr;
        const int row_base = warp * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            if constexpr (HeadDim == 256) {
                uint4 rk = make_uint4(0u, 0u, 0u, 0u);
                uint4 rv = make_uint4(0u, 0u, 0u, 0u);
                if (tok >= 0) {
                    if (direct_ring) {
                        if (k_overlay != nullptr && tok >= pos0) {
                            const int64_t off =
                                (static_cast<int64_t>(row0 + (tok - pos0)) * kv_heads + g) *
                                    HeadDim +
                                lane * 8;
                            rk = pdl_load_gpu_relaxed_u4(k_overlay + off);
                            rv = pdl_load_gpu_relaxed_u4(v_overlay + off);
                        } else {
                            const int rslot = tok % window;
                            const int64_t off =
                                (static_cast<int64_t>(rslot) * kv_heads + g) * HeadDim + lane * 8;
                            rk = pdl_load_gpu_relaxed_u4(k_ring + off);
                            rv = pdl_load_gpu_relaxed_u4(v_ring + off);
                        }
                    } else {
                        const int lp = tok >> 4;
                        const int phys_page = gqa_map_page_res<HasResTable>(
                            bt, max_pages, res_table, res_table_pages, lp);
                        if (!HasResTable || phys_page >= 0) {
                            const int sub = tok & 15;
                            const int64_t sub_off =
                                (static_cast<int64_t>(sub) * kv_heads + g) * HeadDim + lane * 8;
                            const auto* const kc =
                                reinterpret_cast<const uint16_t*>(
                                    static_cast<const char*>(k_cache) +
                                    static_cast<int64_t>(phys_page) * k_page_stride) +
                                sub_off;
                            const auto* const vc =
                                reinterpret_cast<const uint16_t*>(
                                    static_cast<const char*>(v_cache) +
                                    static_cast<int64_t>(phys_page) * v_page_stride) +
                                sub_off;
                            rk = pdl_load_gpu_relaxed_u4(kc);
                            rv = pdl_load_gpu_relaxed_u4(vc);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_dch>(row, lane)) = rk;
                gqa_tc_store_bf16x8_as_f16<256>(s_v, row, lane, rv);
            } else {
                uint2 rk = make_uint2(0u, 0u);
                uint2 rv = make_uint2(0u, 0u);
                if (tok >= 0) {
                    if (direct_ring) {
                        if (k_overlay != nullptr && tok >= pos0) {
                            const int64_t off =
                                (static_cast<int64_t>(row0 + (tok - pos0)) * kv_heads + g) *
                                    HeadDim +
                                lane * 4;
                            rk = pdl_load_gpu_relaxed_u2(k_overlay + off);
                            rv = pdl_load_gpu_relaxed_u2(v_overlay + off);
                        } else {
                            const int rslot = tok % window;
                            const int64_t off =
                                (static_cast<int64_t>(rslot) * kv_heads + g) * HeadDim + lane * 4;
                            rk = pdl_load_gpu_relaxed_u2(k_ring + off);
                            rv = pdl_load_gpu_relaxed_u2(v_ring + off);
                        }
                    } else {
                        const int lp = tok >> 4;
                        const int phys_page = gqa_map_page_res<HasResTable>(
                            bt, max_pages, res_table, res_table_pages, lp);
                        if (!HasResTable || phys_page >= 0) {
                            const int sub = tok & 15;
                            const int64_t sub_off =
                                (static_cast<int64_t>(sub) * kv_heads + g) * HeadDim + lane * 4;
                            const auto* const kc =
                                reinterpret_cast<const uint16_t*>(
                                    static_cast<const char*>(k_cache) +
                                    static_cast<int64_t>(phys_page) * k_page_stride) +
                                sub_off;
                            const auto* const vc =
                                reinterpret_cast<const uint16_t*>(
                                    static_cast<const char*>(v_cache) +
                                    static_cast<int64_t>(phys_page) * v_page_stride) +
                                sub_off;
                            rk = pdl_load_gpu_relaxed_u2(kc);
                            rv = pdl_load_gpu_relaxed_u2(vc);
                        }
                    }
                }
                const int c0 = lane >> 1;
                const int h0 = (lane & 1) << 2;
                *reinterpret_cast<uint2*>(s_k + swizzle_chunk<k_dch>(row, c0) + h0) = rk;
                *reinterpret_cast<uint2*>(s_v + swizzle_chunk<k_dch>(row, c0) + h0) =
                    make_uint2(bf16x2_to_f16x2_clamped(rv.x), bf16x2_to_f16x2_clamped(rv.y));
            }
        }
    } else {
        (void)tid;
        (void)window;
        (void)ring_slot_stride_bytes;
        (void)slot_id;
        const int row_base = warp * 4;
        if constexpr (Tag::k_bk == 2 && Tag::k_bv == 2) {
            const int t0 = s_tok[row_base + 0];
            const int t1 = s_tok[row_base + 1];
            const int t2 = s_tok[row_base + 2];
            const int t3 = s_tok[row_base + 3];
            if (t0 >= k_seal_sink && t0 < boundary && t1 == t0 + 1 && t2 == t0 + 2 &&
                t3 == t0 + 3 && (t0 & 15) <= 12) {
                constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(2 * 256 + 32);
                const int lp = t0 >> 4;
                const int phys_bi =
                    (lp >= 0 && lp < max_pages) ? pdl_load_gpu_relaxed_i32(bt + lp) : 0;
                const int slot0 = t0 & 15;
                const int64_t hb0 = static_cast<int64_t>(g) * k_halves;
                const char* const k_page =
                    static_cast<const char*>(k_cache) + static_cast<int64_t>(phys_bi) * k_page_stride;
                const char* const v_page =
                    static_cast<const char*>(v_cache) + static_cast<int64_t>(phys_bi) * v_page_stride;
                const char* const a_page = static_cast<const char*>(aux_cache) +
                                           static_cast<int64_t>(phys_bi) * aux_page_stride;
                const char* const k0 = k_page + hb0 * k_blk_bytes;
                const char* const k1 = (HeadDim == 256) ? (k0 + k_blk_bytes) : nullptr;
                const char* const v0 = v_page + hb0 * k_blk_bytes;
                const char* const v1 = (HeadDim == 256) ? (v0 + k_blk_bytes) : nullptr;
                const char* const a0 = a_page + hb0 * k_seal_aux_bytes;
                const char* const a1 = (HeadDim == 256) ? (a0 + k_seal_aux_bytes) : nullptr;
                const uint32_t wk0 =
                    pdl_load_gpu_relaxed_u32(reinterpret_cast<const uint32_t*>(k0 + slot0 * 32) + lane);
                const uint32_t wk1 =
                    (HeadDim == 256)
                        ? pdl_load_gpu_relaxed_u32(
                              reinterpret_cast<const uint32_t*>(k1 + slot0 * 32) + lane)
                        : 0u;
                stage_tc_coop_seal2_quad_kv<HeadDim>(s_k, k0, k1, a0, a1, 0, slot0, row_base, wk0,
                                                     wk1, s_lut, lane);
                const uint32_t wv0 =
                    pdl_load_gpu_relaxed_u32(reinterpret_cast<const uint32_t*>(v0 + slot0 * 32) + lane);
                const uint32_t wv1 =
                    (HeadDim == 256)
                        ? pdl_load_gpu_relaxed_u32(
                              reinterpret_cast<const uint32_t*>(v1 + slot0 * 32) + lane)
                        : 0u;
                stage_tc_coop_seal2_quad_kv<HeadDim>(s_v, v0, v1, a0, a1, 1, slot0, row_base, wv0,
                                                     wv1, s_lut, lane);
                return;
            }
        }
        constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
        constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            if (tok < 0) {
                gqa_tc_store_zero_row<HeadDim>(s_k, row, lane);
                gqa_tc_store_zero_row<HeadDim>(s_v, row, lane);
            } else if (seal_stash != nullptr && tok >= pos0) {
                const int64_t srow = static_cast<int64_t>(row0 + (tok - pos0));
                const auto* const ks = seal_stash + ((srow * 2 + 0) * kv_heads + g) * HeadDim;
                const auto* const vs = seal_stash + ((srow * 2 + 1) * kv_heads + g) * HeadDim;
                if constexpr (HeadDim == 256) {
                    gqa_tc_store_bf16x8_as_f16<256>(s_k, row, lane,
                                                    pdl_load_gpu_relaxed_u4(ks + 8 * lane));
                    gqa_tc_store_bf16x8_as_f16<256>(s_v, row, lane,
                                                    pdl_load_gpu_relaxed_u4(vs + 8 * lane));
                } else {
                    const uint2 rk = pdl_load_gpu_relaxed_u2(ks + 4 * lane);
                    const uint2 rv = pdl_load_gpu_relaxed_u2(vs + 4 * lane);
                    const int c0 = lane >> 1;
                    const int h0 = (lane & 1) << 2;
                    *reinterpret_cast<uint2*>(s_k + swizzle_chunk<k_dch>(row, c0) + h0) =
                        make_uint2(bf16x2_to_f16x2_clamped(rk.x), bf16x2_to_f16x2_clamped(rk.y));
                    *reinterpret_cast<uint2*>(s_v + swizzle_chunk<k_dch>(row, c0) + h0) =
                        make_uint2(bf16x2_to_f16x2_clamped(rv.x), bf16x2_to_f16x2_clamped(rv.y));
                }
            } else if (tok < k_seal_sink || tok >= boundary) {
                const bool is_sink = tok < k_seal_sink;
                const int64_t base =
                    is_sink ? (static_cast<int64_t>(g) * k_seal_sink + tok) * HeadDim
                            : (static_cast<int64_t>(g) * k_seal_ring +
                               ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                                  HeadDim;
                const auto* const ks = static_cast<const uint16_t*>(is_sink ? k_sink : k_win) + base;
                const auto* const vs = static_cast<const uint16_t*>(is_sink ? v_sink : v_win) + base;
                if constexpr (HeadDim == 256) {
                    gqa_tc_store_bf16x8_as_f16<256>(s_k, row, lane,
                                                    pdl_load_gpu_relaxed_u4(ks + 8 * lane));
                    gqa_tc_store_bf16x8_as_f16<256>(s_v, row, lane,
                                                    pdl_load_gpu_relaxed_u4(vs + 8 * lane));
                } else {
                    const uint2 rk = pdl_load_gpu_relaxed_u2(ks + 4 * lane);
                    const uint2 rv = pdl_load_gpu_relaxed_u2(vs + 4 * lane);
                    const int c0 = lane >> 1;
                    const int h0 = (lane & 1) << 2;
                    *reinterpret_cast<uint2*>(s_k + swizzle_chunk<k_dch>(row, c0) + h0) =
                        make_uint2(bf16x2_to_f16x2_clamped(rk.x), bf16x2_to_f16x2_clamped(rk.y));
                    *reinterpret_cast<uint2*>(s_v + swizzle_chunk<k_dch>(row, c0) + h0) =
                        make_uint2(bf16x2_to_f16x2_clamped(rv.x), bf16x2_to_f16x2_clamped(rv.y));
                }
            } else {
                const int lp = tok >> 4;
                const int phys_bi =
                    (lp >= 0 && lp < max_pages) ? pdl_load_gpu_relaxed_i32(bt + lp) : 0;
                const int slot = tok & 15;
                const int64_t hb0 = static_cast<int64_t>(g) * k_halves;
                const char* const k_page =
                    static_cast<const char*>(k_cache) + static_cast<int64_t>(phys_bi) * k_page_stride;
                const char* const v_page =
                    static_cast<const char*>(v_cache) + static_cast<int64_t>(phys_bi) * v_page_stride;
                const char* const a_page = static_cast<const char*>(aux_cache) +
                                           static_cast<int64_t>(phys_bi) * aux_page_stride;
                float x0[4];
                float x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                decode_seal_half_token<Tag::k_bk>(k_page + hb0 * k_kb, a_page + hb0 * k_seal_aux_bytes,
                                                  0, slot, s_lut, lane, x0);
                if constexpr (HeadDim == 256) {
                    decode_seal_half_token<Tag::k_bk>(k_page + (hb0 + 1) * k_kb,
                                                      a_page + (hb0 + 1) * k_seal_aux_bytes, 0, slot,
                                                      s_lut, lane, x1);
                }
                gqa_tc_store_f32x8_f16<HeadDim>(s_k, row, x0, x1, lane);
                decode_seal_half_token<Tag::k_bv>(v_page + hb0 * k_vb, a_page + hb0 * k_seal_aux_bytes,
                                                  1, slot, s_lut, lane, x0);
                if constexpr (HeadDim == 256) {
                    decode_seal_half_token<Tag::k_bv>(v_page + (hb0 + 1) * k_vb,
                                                      a_page + (hb0 + 1) * k_seal_aux_bytes, 1, slot,
                                                      s_lut, lane, x1);
                }
                gqa_tc_store_f32x8_f16<HeadDim>(s_v, row, x0, x1, lane);
            }
        }
    }
}

__device__ __forceinline__ int find_slot_for_row(const SlotInput* __restrict__ slots,
                                                 int bucket_slots, int row_idx) {
    for (int b = 0; b < bucket_slots; ++b) {
        const SlotInput s = slots[b];
        if (s.slot_id >= 0 && row_idx >= s.offset_rows &&
            row_idx <= s.offset_rows + s.draft_tokens) {
            return b;
        }
    }
    return -1;
}

template <class Tag, int HeadDim, bool HasResTable = false>
__global__ void __launch_bounds__(k_tc_nt, Tag::k_is_seal ? 3 : 4)
gqa_decode_paged_tc_kernel(GqaDecodePaged args, int splits, float scale_log2e, float* partials,
                           uint32_t zero_opaque) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_halves = HeadDim / 128;
    constexpr int k_ksub = HeadDim / 64;
    constexpr int k_w_dims = HeadDim / 4;
    __shared__ __align__(128) GqaTcCoopSmem<Tag::k_is_seal, HeadDim> sm;
    __shared__ int s_meta[5];
    __shared__ int s_has_tree;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    if constexpr (Tag::k_is_seal) fill_seal_lut(sm.s_lut, tid, k_tc_nt);

    pdl_wait_fenced(zero_opaque);

    const int q_heads = args.shape.q_heads;
    const int kv_heads = args.shape.kv_heads;
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + 7) / 8;
    const int item = static_cast<int>(blockIdx.x);
    const int row_idx = item / q_groups;
    const int q_group = item % q_groups;
    const int g = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);

    if (tid == 0) {
        const int b = find_slot_for_row(args.slots_dev, args.bucket_slots, row_idx);
        if (b >= 0) {
            const SlotInput s = args.slots_dev[b];
            const int dt_i = row_idx - s.offset_rows;
            const int slot_m = 1 + s.draft_tokens;
            s_meta[0] = s.slot_id;
            s_meta[1] = s.seq_tokens;
            s_meta[2] = s.offset_rows;
            s_meta[3] = dt_i;
            s_meta[4] = slot_m;
            if (args.slot_trees != nullptr && dt_i >= 0 && dt_i < k_max_tree_nodes) {
                uint64_t mask = args.slot_trees[b].attn_mask[dt_i] & prefix_bitmask_u64(slot_m);
                int len = 0;
                while (mask != 0ULL) {
                    const int bit = __ffsll(static_cast<long long>(mask)) - 1;
                    sm.s_anc[len++] = static_cast<int8_t>(bit);
                    mask &= (mask - 1ULL);
                }
                sm.s_anc_len = len;
                s_has_tree = 1;
            } else {
                sm.s_anc_len = 0;
                s_has_tree = 0;
            }
        } else {
            s_meta[0] = -1;
            s_meta[1] = 0;
            s_meta[2] = 0;
            s_meta[3] = 0;
            s_meta[4] = 0;
            sm.s_anc_len = 0;
            s_has_tree = 0;
        }
    }
    __syncthreads();

    auto emit_empty_split = [&]() {
        if (splits > 1) {
            if (tid < 8) {
                const int q_local = q_group * 8 + tid;
                if (q_local < gqa) {
                    const int hq = g * gqa + q_local;
                    const std::size_t slot =
                        static_cast<std::size_t>(row_idx * q_heads + hq) * splits + sp;
                    gqa_partial_ml_ptr<HeadDim>(partials, args.max_rows, q_heads, splits)[slot] =
                        make_float2(k_neg_init, 0.0f);
                }
            }
        } else {
            auto* const out_u16 = static_cast<uint16_t*>(args.out);
            for (int sub = 0; sub < 2; ++sub) {
                const int r = warp * 2 + sub;
                const int q_local = q_group * 8 + r;
                if (q_local >= gqa) continue;
                const int hq = g * gqa + q_local;
                uint16_t* const out_ptr =
                    out_u16 + (static_cast<int64_t>(row_idx) * q_heads + hq) * HeadDim;
                for (int d = lane; d < HeadDim; d += 32) out_ptr[d] = 0u;
            }
        }
        pdl_launch_dependents();
    };

    const int slot_id = s_meta[0];
    if (slot_id < 0) {
        emit_empty_split();
        return;
    }

    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int dt = s_meta[3];
    const bool is_tree = (s_has_tree != 0);
    const int ctx_len = is_tree ? (pos0 + sm.s_anc_len) : (pos0 + dt + 1);
    const int boundary = Tag::k_is_seal ? kv::seal_decode_boundary(pos0, ctx_len - 1) : 0;

    const int n_pool_blocks = (args.read_only_verify ? pos0 : ctx_len) / args.compress_ratio;
    const bool is_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0 &&
                            n_pool_blocks > args.top_blocks);
    const int tail_start = n_pool_blocks * args.compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = args.top_blocks * args.compress_ratio;
    const int k_lo = (!is_sparse && args.window > 0 && ctx_len > args.window)
                         ? (ctx_len - args.window)
                         : 0;
    const int dense_slots = ctx_len - k_lo;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : dense_slots;

    const int n_tiles = (total_slots + k_tc_tile - 1) / k_tc_tile;
    const GqaSplitPlan split_plan = plan_gqa_tile_splits(splits, n_tiles);
    const int chunk_tiles = split_plan.chunk;
    const int eff_splits = split_plan.eff_splits;
    if (splits > 1 && sp >= eff_splits) {
        emit_empty_split();
        return;
    }

    const auto* const q_ptr = static_cast<const uint16_t*>(args.q);
    for (int step = 0; step < 2; ++step) {
        const int r = step * k_tc_nw + warp;
        stage_paged_q_row<Tag, HeadDim>(sm.s_q, r, q_group * 8 + r, gqa, g, row_idx, q_heads,
                                        q_ptr, lane);
    }
    __syncthreads();

    const int32_t* const bt =
        args.block_tables
            ? (args.block_tables + static_cast<int64_t>(slot_id) * args.max_pages_per_slot)
            : nullptr;
    const void* const k_sink =
        args.k_sink_base
            ? (static_cast<const char*>(args.k_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const v_sink =
        args.v_sink_base
            ? (static_cast<const char*>(args.v_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const k_win =
        args.k_win_base
            ? (static_cast<const char*>(args.k_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const void* const v_win =
        args.v_win_base
            ? (static_cast<const char*>(args.v_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const auto* const seal_stash = static_cast<const uint16_t*>(args.seal_kv_stash);

    const int tile_lo = sp * chunk_tiles;
    const int tile_hi =
        (sp + 1 == eff_splits) ? n_tiles : min(tile_lo + chunk_tiles, n_tiles);
    const int32_t* const sel_row =
        is_sparse ? (args.selected_blocks + static_cast<int64_t>(row_idx) * args.top_blocks)
                  : nullptr;

    const int qh = tid >> 4;
    const int k_sm = tid & 15;
    float my_m = -INFINITY;
    float my_l = 0.0f;
    float o[k_ksub][4];
#pragma unroll
    for (int im = 0; im < k_ksub; ++im) o[im][0] = o[im][1] = o[im][2] = o[im][3] = 0.0f;

#pragma unroll 1
    for (int tile_idx = tile_lo; tile_idx < tile_hi; ++tile_idx) {
        const int slot_base = tile_idx * k_tc_tile;
        if (tid < k_tc_tile) {
            const int u = slot_base + tid;
            int tok = -1;
            if (u < total_slots) {
                if (is_sparse) {
                    if (u < sel_tokens) {
                        const int b_ord = u / args.compress_ratio;
                        const int b_rem = u - b_ord * args.compress_ratio;
                        const int blk = pdl_load_gpu_relaxed_i32(sel_row + b_ord);
                        if (blk >= 0 && blk < n_pool_blocks) {
                            tok = blk * args.compress_ratio + b_rem;
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= ctx_len) tok = -1;
                } else {
                    tok = k_lo + u;
                }
            }
            if (is_tree && tok >= pos0) {
                const int d = tok - pos0;
                tok = (d < sm.s_anc_len) ? (pos0 + static_cast<int>(sm.s_anc[d])) : -1;
            }
            if constexpr (HasResTable) {
                if (tok >= 0 && gqa_map_page_res<true>(bt, args.max_pages_per_slot, args.res_table,
                                                       args.res_table_pages, tok >> 4) < 0) {
                    tok = -1;
                }
            }
            sm.s_tok[tid] = tok;
        }
        __syncthreads();

        if constexpr (Tag::k_is_seal) {
            const int tok0 = sm.s_tok[0];
            const bool is_full_seal_blk =
                (tok0 >= k_seal_sink && tok0 < boundary && (tok0 & 15) == 0) &&
                (__ballot_sync(0xFFFFFFFFu, lane >= k_tc_tile || sm.s_tok[lane] == tok0 + lane) ==
                 0xFFFFFFFFu);
            if (is_full_seal_blk) {
                constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
                constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
                const int lp = tok0 >> 4;
                const int phys_bi = (lp >= 0 && lp < args.max_pages_per_slot)
                                        ? pdl_load_gpu_relaxed_i32(bt + lp)
                                        : 0;
                const int half = (HeadDim == 256) ? (warp >> 1) : 0;
                const int sub_w = (HeadDim == 256) ? (warp & 1) : warp;
                const char* const k_page = static_cast<const char*>(args.k_cache) +
                                           static_cast<int64_t>(phys_bi) * args.k_page_stride_bytes;
                const char* const v_page = static_cast<const char*>(args.v_cache) +
                                           static_cast<int64_t>(phys_bi) * args.v_page_stride_bytes;
                const char* const a_page = static_cast<const char*>(args.aux_cache) +
                                           static_cast<int64_t>(phys_bi) *
                                               args.aux_page_stride_bytes;
                const std::size_t hb0_g = static_cast<std::size_t>(g) * k_halves;
                const std::size_t hb = hb0_g + half;
                const char* const k_blk = k_page + hb * k_kb;
                const char* const v_blk = v_page + hb * k_vb;
                const char* const a_blk = a_page + hb * k_seal_aux_bytes;

                if (sub_w == 0) {
                    float muk[4];
                    decode_seal_half_aux(a_blk, 0, lane, muk);
                    const int c0 = half * 16 + (lane >> 1);
                    const int h0 = (lane & 1) << 2;
#pragma unroll 1
                    for (int r = 0; r < 8; ++r) {
                        const uint2 qv = *reinterpret_cast<const uint2*>(
                            sm.s_q + swizzle_chunk<k_dch>(r, c0) + h0);
                        const float2 q01 = unpack_f16x2(qv.x);
                        const float2 q23 = unpack_f16x2(qv.y);
                        float d = fmaf(q01.x, muk[0],
                                       fmaf(q01.y, muk[1], fmaf(q23.x, muk[2], q23.y * muk[3])));
                        d = warp_reduce_sum(d);
                        if (lane == 0) sm.s_dot_k[half][r] = d;
                    }
                }
                uint32_t k0[Tag::k_bk], k1[Tag::k_bk];
                load_cptc_words<Tag::k_bk, l2::Evict::none>(k_blk, k0, k1, lane, 0ULL);
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k_sub = 0; k_sub < k_ksub; ++k_sub) {
                    const int ks_local = sub_w * k_ksub + k_sub;
                    const int kk = warp * k_ksub + k_sub;
                    uint32_t ka[4];
                    decode_cptc_slice<Tag::k_bk>(k0, k1, ks_local, sm.s_lut, lane, ka);
                    uint32_t qb[2];
                    ldmatrix_x2(
                        qb, sm.s_q + swizzle_chunk<k_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
                }
                const uint32_t ks_pair = load_cptc_scales<Tag::k_bk>(k_blk, lane);
                const float ak0 = bf16_bits_to_f32(static_cast<uint16_t>(ks_pair & 0xFFFFu));
                const float ak1 = bf16_bits_to_f32(static_cast<uint16_t>(ks_pair >> 16));
                sm.s_s_part[warp][gid][2 * t4 + 0] = s[0] * ak0;
                sm.s_s_part[warp][gid][2 * t4 + 1] = s[1] * ak0;
                sm.s_s_part[warp][gid + 8][2 * t4 + 0] = s[2] * ak1;
                sm.s_s_part[warp][gid + 8][2 * t4 + 1] = s[3] * ak1;
                __syncthreads();

                {
                    const float dot_k =
                        (HeadDim == 256) ? (sm.s_dot_k[0][qh] + sm.s_dot_k[1][qh]) : sm.s_dot_k[0][qh];
                    const float sc = (((sm.s_s_part[0][k_sm][qh] + sm.s_s_part[1][k_sm][qh]) +
                                       (sm.s_s_part[2][k_sm][qh] + sm.s_s_part[3][k_sm][qh])) +
                                      dot_k) *
                                     scale_log2e;
                    float mx = sc;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                    }
                    const float m_old = my_m;
                    const float m_new = fmaxf(m_old, mx);
                    const float m_ref = (m_new == -INFINITY) ? 0.0f : m_new;
                    const float alpha = (m_old == -INFINITY) ? 0.0f : ex2_approx_ftz(m_old - m_ref);
                    const float p = ex2_approx_ftz(sc - m_ref);
                    float l_add = p;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
                    }
                    my_m = m_new;
                    my_l = fmaf(my_l, alpha, l_add);
                    const float av0 = bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(
                        reinterpret_cast<const uint16_t*>(v_page + hb0_g * k_vb + Tag::k_bv * 256) +
                        k_sm));
                    sm.s_p[0][qh][k_sm] = __half_as_ushort(f32_to_f16_sat(p * av0));
                    if constexpr (HeadDim == 256) {
                        const float av1 = bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(
                            reinterpret_cast<const uint16_t*>(
                                v_page + (hb0_g + 1) * k_vb + Tag::k_bv * 256) +
                            k_sm));
                        sm.s_p[1][qh][k_sm] = __half_as_ushort(f32_to_f16_sat(p * av1));
                    }
                    if (k_sm == 0) {
                        sm.s_alpha[qh] = alpha;
                        sm.s_l_tile[qh] = l_add;
                    }
                }
                __syncthreads();

                {
                    const float a0 = sm.s_alpha[2 * t4 + 0];
                    const float a1 = sm.s_alpha[2 * t4 + 1];
#pragma unroll
                    for (int im = 0; im < k_ksub; ++im) {
                        o[im][0] *= a0;
                        o[im][2] *= a0;
                        o[im][1] *= a1;
                        o[im][3] *= a1;
                    }
                }
                uint32_t v0[Tag::k_bv], v1[Tag::k_bv];
                load_cptc_words<Tag::k_bv, l2::Evict::none>(v_blk, v0, v1, lane, 0ULL);
                const uint32_t uv_lane = pdl_load_gpu_relaxed_u16(
                    reinterpret_cast<const uint16_t*>(a_blk + 64 + 2 * lane));
                const float mv = bf16_bits_to_f32(
                    pdl_load_gpu_relaxed_u16(reinterpret_cast<const uint16_t*>(a_blk + 130)));
                const int uv_nib_sh = 4 * (gid & 3);
                const float pj0 = sm.s_l_tile[2 * t4 + 0];
                const float pj1 = sm.s_l_tile[2 * t4 + 1];
                const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm.s_p[half][gid][t4 * 2]);
                const uint32_t pb1 =
                    *reinterpret_cast<const uint32_t*>(&sm.s_p[half][gid][t4 * 2 + 8]);
#pragma unroll
                for (int im = 0; im < k_ksub; ++im) {
                    const int d_t = sub_w * k_ksub + im;
                    uint32_t raw[4];
                    decode_cptc_slice<Tag::k_bv>(v0, v1, d_t, sm.s_lut, lane, raw);
                    uint32_t av[4];
                    av[0] = movmatrix_x1(raw[0]);
                    av[1] = movmatrix_x1(raw[2]);
                    av[2] = movmatrix_x1(raw[1]);
                    av[3] = movmatrix_x1(raw[3]);
                    mma_m16n8k16_f16(o[im], av, pb0, pb1);
                    const uint32_t uv0_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * d_t + (gid >> 2));
                    const uint32_t uv1_w =
                        __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * d_t + 2 + (gid >> 2));
                    const float muv0 =
                        mv * static_cast<float>(static_cast<int>((uv0_w >> uv_nib_sh) & 0xFu) - 8);
                    const float muv1 =
                        mv * static_cast<float>(static_cast<int>((uv1_w >> uv_nib_sh) & 0xFu) - 8);
                    o[im][0] = fmaf(pj0, muv0, o[im][0]);
                    o[im][1] = fmaf(pj1, muv0, o[im][1]);
                    o[im][2] = fmaf(pj0, muv1, o[im][2]);
                    o[im][3] = fmaf(pj1, muv1, o[im][3]);
                }
                if (tile_idx + 1 < tile_hi) __syncthreads();
                continue;
            }
        }

        stage_tc_coop_kv_paged_cta<Tag, HeadDim, HasResTable>(
            sm.s_k, sm.s_v, sm.s_tok, args.k_cache, args.v_cache, args.aux_cache,
            args.k_page_stride_bytes, args.v_page_stride_bytes, args.aux_page_stride_bytes, k_sink,
            v_sink, k_win, v_win, seal_stash, bt, args.max_pages_per_slot, kv_heads, g, pos0, row0,
            boundary, args.window, args.ring_slot_stride_bytes, slot_id, sm.s_lut, tid, warp, lane,
            args.res_table, args.res_table_pages);
        __syncthreads();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k_sub = 0; k_sub < k_ksub; ++k_sub) {
            const int kk = warp * k_ksub + k_sub;
            uint32_t ka[4];
            ldmatrix_x4(ka, sm.s_k + swizzle_chunk<k_dch>(lane & 15, kk * 2 + (lane >> 4)));
            uint32_t qb[2];
            ldmatrix_x2(qb, sm.s_q + swizzle_chunk<k_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
            if constexpr (Tag::k_kind == GqaKvKind::bf16) {
                mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
            } else {
                mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
            }
        }
        sm.s_s_part[warp][gid][2 * t4 + 0] = s[0];
        sm.s_s_part[warp][gid][2 * t4 + 1] = s[1];
        sm.s_s_part[warp][gid + 8][2 * t4 + 0] = s[2];
        sm.s_s_part[warp][gid + 8][2 * t4 + 1] = s[3];
        __syncthreads();

        {
            const bool valid = (sm.s_tok[k_sm] >= 0);
            const float sc = valid ? (((sm.s_s_part[0][k_sm][qh] + sm.s_s_part[1][k_sm][qh]) +
                                       (sm.s_s_part[2][k_sm][qh] + sm.s_s_part[3][k_sm][qh])) *
                                      scale_log2e)
                                   : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            }
            const float m_old = my_m;
            const float m_new = fmaxf(m_old, mx);
            const float m_ref = (m_new == -INFINITY) ? 0.0f : m_new;
            const float alpha = (m_old == -INFINITY) ? 0.0f : ex2_approx_ftz(m_old - m_ref);
            const float p = valid ? ex2_approx_ftz(sc - m_ref) : 0.0f;
            float l_add = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            }
            my_m = m_new;
            my_l = fmaf(my_l, alpha, l_add);
            sm.s_p[0][qh][k_sm] = __half_as_ushort(f32_to_f16_sat(p));
            if (k_sm == 0) sm.s_alpha[qh] = alpha;
        }
        __syncthreads();

        const float a0 = sm.s_alpha[2 * t4 + 0];
        const float a1 = sm.s_alpha[2 * t4 + 1];
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm.s_p[0][gid][t4 * 2]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm.s_p[0][gid][t4 * 2 + 8]);
#pragma unroll
        for (int im = 0; im < k_ksub; ++im) {
            o[im][0] *= a0;
            o[im][2] *= a0;
            o[im][1] *= a1;
            o[im][3] *= a1;
            const int d_t = warp * k_ksub + im;
            uint32_t va[4];
            ldmatrix_x4_trans(
                va, sm.s_v + swizzle_chunk<k_dch>((lane & 7) + ((lane >> 4) << 3),
                                                  d_t * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_f16(o[im], va, pb0, pb1);
        }
        if (tile_idx + 1 < tile_hi) __syncthreads();
    }

    if (k_sm == 0) {
        sm.s_m[qh] = my_m;
        sm.s_l[qh] = my_l;
    }
    __syncthreads();
    auto* const s_out = reinterpret_cast<float*>(sm.s_k);
    float* const s_out_w = s_out + warp * 8 * k_w_dims;
#pragma unroll
    for (int im = 0; im < k_ksub; ++im) {
        s_out_w[(2 * t4 + 0) * k_w_dims + im * 16 + gid] = o[im][0];
        s_out_w[(2 * t4 + 1) * k_w_dims + im * 16 + gid] = o[im][1];
        s_out_w[(2 * t4 + 0) * k_w_dims + im * 16 + gid + 8] = o[im][2];
        s_out_w[(2 * t4 + 1) * k_w_dims + im * 16 + gid + 8] = o[im][3];
    }

    if (splits == 1) {
        __syncthreads();
        const int w0 = (HeadDim == 256) ? (lane >> 4) : (lane >> 3);
        const int off0 = (HeadDim == 256) ? ((lane & 15) * 4) : ((lane & 7) * 4);
        const auto* const gate = static_cast<const uint16_t*>(args.gate);
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp * 2 + sub;
            const int q_local = q_group * 8 + r;
            if (q_local >= gqa) continue;
            const int hq = g * gqa + q_local;
            const float4 f0 =
                *reinterpret_cast<const float4*>(s_out + (w0 * 8 + r) * k_w_dims + off0);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (HeadDim == 256) {
                const float4 f1 =
                    *reinterpret_cast<const float4*>(s_out + ((w0 + 2) * 8 + r) * k_w_dims + off0);
                o1[0] = f1.x;
                o1[1] = f1.y;
                o1[2] = f1.z;
                o1[3] = f1.w;
            }
            const float lv = sm.s_l[r];
            const float inv_l = safe_inv_l(lv);
            const uint16_t* const gate_ptr =
                gate != nullptr ? (gate + static_cast<int64_t>(row_idx) * args.gate_row_stride +
                                   static_cast<int64_t>(hq) * args.gate_head_stride)
                                : nullptr;
            auto* const out_ptr =
                static_cast<uint16_t*>(args.out) +
                (static_cast<int64_t>(row_idx) * q_heads + hq) * HeadDim;
            gqa_store_out<Tag::k_is_seal, HeadDim>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        }
        pdl_launch_dependents();
        return;
    }

    __syncwarp();
    for (int r = 0; r < 8; ++r) {
        const int q_local = q_group * 8 + r;
        if (q_local >= gqa) continue;
        const int hq = g * gqa + q_local;
        const std::size_t slot = static_cast<std::size_t>(row_idx * q_heads + hq) * splits + sp;
        float* const p_row = partials + slot * HeadDim;
        if (lane < k_w_dims / 4) {
            *reinterpret_cast<float4*>(p_row + warp * k_w_dims + lane * 4) =
                *reinterpret_cast<const float4*>(s_out_w + r * k_w_dims + lane * 4);
        }
        if (warp == 0 && lane == 0) {
            const float lv = sm.s_l[r];
            gqa_partial_ml_ptr<HeadDim>(partials, args.max_rows, q_heads, splits)[slot] =
                make_float2((lv > 0.0f) ? sm.s_m[r] : k_neg_init, lv);
        }
    }
    pdl_launch_dependents();
}

template <class Tag, bool IsV, int HeadDim, bool HasResTable = false>
__device__ __forceinline__ void issue_tc_dense_kv_paged_async(
    uint16_t* dst, const void* __restrict__ cache, int64_t page_stride,
    const void* __restrict__ win, const int32_t* __restrict__ bt, int max_pages, int kv_heads,
    int g, int t0, int s_hi, int pos0, int row0, int window, int64_t ring_slot_stride_bytes,
    int slot_id, int tid, const int32_t* __restrict__ res_table = nullptr,
    int res_table_pages = 0) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_d16 = HeadDim / 16;
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const bool direct_ring = (window > 0 && ring_slot_stride_bytes > 0);
        const auto* const ring_ptr =
            direct_ring ? reinterpret_cast<const uint16_t*>(static_cast<const char*>(cache) +
                                                            static_cast<int64_t>(slot_id) *
                                                                ring_slot_stride_bytes)
                        : nullptr;
        const auto* const overlay_ptr =
            (direct_ring && win != nullptr) ? static_cast<const uint16_t*>(win) : nullptr;
#pragma unroll
        for (int u = 0; u < (k_dm_tile * k_dch) / k_dm_nt; ++u) {
            const int id = tid + u * k_dm_nt;
            const int row = id / k_dch;
            const int c = id % k_dch;
            const int tok = t0 + row;
            bool valid = (tok >= 0 && tok < s_hi);
            const uint16_t* src =
                direct_ring ? ring_ptr : static_cast<const uint16_t*>(cache);
            if (valid) {
                if (direct_ring) {
                    if (overlay_ptr != nullptr && tok >= pos0) {
                        const int64_t off =
                            (static_cast<int64_t>(row0 + (tok - pos0)) * kv_heads + g) * HeadDim +
                            c * 8;
                        src = overlay_ptr + off;
                    } else {
                        const int rslot = tok % window;
                        const int64_t off =
                            (static_cast<int64_t>(rslot) * kv_heads + g) * HeadDim + c * 8;
                        src = ring_ptr + off;
                    }
                } else {
                    const int lp = tok >> 4;
                    const int phys_page =
                        gqa_map_page_res<HasResTable>(bt, max_pages, res_table, res_table_pages, lp);
                    if (!HasResTable || phys_page >= 0) {
                        const int sub = tok & 15;
                        const int64_t sub_off =
                            (static_cast<int64_t>(sub) * kv_heads + g) * HeadDim + c * 8;
                        src = reinterpret_cast<const uint16_t*>(
                                  static_cast<const char*>(cache) +
                                  static_cast<int64_t>(phys_page) * page_stride) +
                              sub_off;
                    } else {
                        valid = false;
                    }
                }
            }
            cp_async16(dst + swizzle_chunk<k_dch>(row, c), src, valid ? 16 : 0);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8 || Tag::k_kind == GqaKvKind::int8) {
        (void)win;
        (void)pos0;
        (void)row0;
        (void)window;
        (void)ring_slot_stride_bytes;
        (void)slot_id;
        if (tid < k_dm_tile * k_d16) {
            const int row = tid / k_d16;
            const int c = tid % k_d16;
            const int tok = t0 + row;
            bool valid = (tok >= 0 && tok < s_hi);
            const uint8_t* src = static_cast<const uint8_t*>(cache);
            if (valid) {
                const int lp = tok >> 4;
                const int phys_page =
                    gqa_map_page_res<HasResTable>(bt, max_pages, res_table, res_table_pages, lp);
                if (!HasResTable || phys_page >= 0) {
                    const int sub = tok & 15;
                    const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
                    src = reinterpret_cast<const uint8_t*>(
                              static_cast<const char*>(cache) +
                              static_cast<int64_t>(phys_page) * page_stride) +
                          sub_tok_h * HeadDim + c * 16;
                } else {
                    valid = false;
                }
            }
            cp_async16(reinterpret_cast<uint8_t*>(dst) + tid * 16, src, valid ? 16 : 0);
        }
    }
}

template <class Tag, bool IsV, int HeadDim, bool HasResTable = false>
__device__ __forceinline__ void unpack_tc_dense_kv_paged_smem(
    uint16_t* dst, const void* __restrict__ aux_cache, int64_t aux_page_stride,
    const int32_t* __restrict__ bt, int max_pages, int kv_heads, int g, int t0, int s_hi, int tid,
    const int32_t* __restrict__ res_table = nullptr, int res_table_pages = 0) {
    constexpr int k_d16 = HeadDim / 16;
    constexpr int k_i8_grps = HeadDim / k_gqa_i8_group;
    if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        float sc = 0.0f;
        const bool active = (tid < k_dm_tile * k_d16);
        const int row = tid / k_d16;
        const int c = tid % k_d16;
        if (active) {
            raw = *(reinterpret_cast<const uint4*>(dst) + tid);
            const int tok = t0 + row;
            if (tok >= 0 && tok < s_hi) {
                const int lp = tok >> 4;
                const int phys_page =
                    gqa_map_page_res<HasResTable>(bt, max_pages, res_table, res_table_pages, lp);
                if (!HasResTable || phys_page >= 0) {
                    const int sub = tok & 15;
                    const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
                    const auto* const ac =
                        reinterpret_cast<const float2*>(static_cast<const char*>(aux_cache) +
                                                        static_cast<int64_t>(phys_page) *
                                                            aux_page_stride) +
                        sub_tok_h;
                    const float2 s2 = pdl_load_gpu_relaxed_f32x2(ac);
                    sc = IsV ? s2.y : s2.x;
                }
            }
        }
        __syncthreads();
        if (active) gqa_tc_store_fp8x16_f16<HeadDim>(dst, row, c, raw, sc);
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        uint16_t sc = 0u;
        const bool active = (tid < k_dm_tile * k_d16);
        const int row = tid / k_d16;
        const int c = tid % k_d16;
        if (active) {
            raw = *(reinterpret_cast<const uint4*>(dst) + tid);
            const int tok = t0 + row;
            if (tok >= 0 && tok < s_hi) {
                const int lp = tok >> 4;
                const int phys_page =
                    gqa_map_page_res<HasResTable>(bt, max_pages, res_table, res_table_pages, lp);
                if (!HasResTable || phys_page >= 0) {
                    const int sub = tok & 15;
                    const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
                    const auto* const ac =
                        reinterpret_cast<const uint16_t*>(static_cast<const char*>(aux_cache) +
                                                          static_cast<int64_t>(phys_page) *
                                                              aux_page_stride) +
                        sub_tok_h * (2 * k_i8_grps) + (IsV ? k_i8_grps : 0) + (c >> 1);
                    sc = pdl_load_gpu_relaxed_u16(ac);
                }
            }
        }
        __syncthreads();
        if (active) gqa_tc_store_i8x16_f16<HeadDim>(dst, row, c, raw, sc);
    } else {
        if constexpr (Tag::k_kind == GqaKvKind::bf16 && IsV) {
            convert_tc_dense_v_bf16_to_f16_smem<HeadDim>(dst, tid);
        } else {
            (void)dst;
            (void)tid;
        }
        (void)aux_cache;
        (void)aux_page_stride;
        (void)bt;
        (void)max_pages;
        (void)kv_heads;
        (void)g;
        (void)t0;
        (void)s_hi;
        (void)res_table;
        (void)res_table_pages;
    }
}

template <class Tag, bool IsV, int HeadDim>
__device__ __forceinline__ void stage_tc_dense_seal_kv_paged_cta(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    int64_t page_stride, int64_t aux_page_stride, const void* __restrict__ sink,
    const void* __restrict__ win, const uint16_t* __restrict__ seal_stash,
    const int32_t* __restrict__ bt, int max_pages, int kv_heads, int g, int t0, int s_hi, int pos0,
    int row0, int boundary, const uint16_t* s_lut, int warp, int lane) {
    constexpr int k_dch = HeadDim / 8;
    constexpr int k_halves = HeadDim / 128;
    constexpr int k_bits = IsV ? Tag::k_bv : Tag::k_bk;
    constexpr int k_kv_slot = IsV ? 1 : 0;
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(k_bits * 256 + 32);
#pragma unroll
    for (int step = 0; step < k_dm_tile / k_dm_nw; ++step) {
        const int row = step * k_dm_nw + warp;
        const int tok = (t0 + row < s_hi) ? (t0 + row) : -1;
        if (tok < 0) {
            gqa_tc_store_zero_row<HeadDim>(dst, row, lane);
        } else if (seal_stash != nullptr && tok >= pos0) {
            const int64_t srow = static_cast<int64_t>(row0 + (tok - pos0));
            const auto* const ptr =
                seal_stash + ((srow * 2 + k_kv_slot) * kv_heads + g) * HeadDim;
            if constexpr (HeadDim == 256) {
                gqa_tc_store_bf16x8_as_f16<256>(dst, row, lane,
                                                pdl_load_gpu_relaxed_u4(ptr + 8 * lane));
            } else {
                const uint2 r2 = pdl_load_gpu_relaxed_u2(ptr + 4 * lane);
                const int c0 = lane >> 1;
                const int h0 = (lane & 1) << 2;
                *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, c0) + h0) =
                    make_uint2(bf16x2_to_f16x2_clamped(r2.x), bf16x2_to_f16x2_clamped(r2.y));
            }
        } else if (tok < k_seal_sink || tok >= boundary) {
            const bool is_sink = tok < k_seal_sink;
            const int64_t base =
                is_sink ? (static_cast<int64_t>(g) * k_seal_sink + tok) * HeadDim
                        : (static_cast<int64_t>(g) * k_seal_ring +
                           ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                              HeadDim;
            const auto* const ptr = static_cast<const uint16_t*>(is_sink ? sink : win) + base;
            if constexpr (HeadDim == 256) {
                gqa_tc_store_bf16x8_as_f16<256>(dst, row, lane,
                                                pdl_load_gpu_relaxed_u4(ptr + 8 * lane));
            } else {
                const uint2 r2 = pdl_load_gpu_relaxed_u2(ptr + 4 * lane);
                const int c0 = lane >> 1;
                const int h0 = (lane & 1) << 2;
                *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_dch>(row, c0) + h0) =
                    make_uint2(bf16x2_to_f16x2_clamped(r2.x), bf16x2_to_f16x2_clamped(r2.y));
            }
        } else {
            const int lp = tok >> 4;
            const int phys_bi =
                (lp >= 0 && lp < max_pages) ? pdl_load_gpu_relaxed_i32(bt + lp) : 0;
            const int slot = tok & 15;
            const int64_t hb0 = static_cast<int64_t>(g) * k_halves;
            const char* const c_page =
                static_cast<const char*>(cache) + static_cast<int64_t>(phys_bi) * page_stride;
            const char* const a_page = static_cast<const char*>(aux_cache) +
                                       static_cast<int64_t>(phys_bi) * aux_page_stride;
            float x0[4];
            float x1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            decode_seal_half_token<k_bits>(c_page + hb0 * k_blk_bytes,
                                           a_page + hb0 * k_seal_aux_bytes, k_kv_slot, slot, s_lut,
                                           lane, x0);
            if constexpr (HeadDim == 256) {
                decode_seal_half_token<k_bits>(c_page + (hb0 + 1) * k_blk_bytes,
                                               a_page + (hb0 + 1) * k_seal_aux_bytes, k_kv_slot,
                                               slot, s_lut, lane, x1);
            }
            gqa_tc_store_f32x8_f16<HeadDim>(dst, row, x0, x1, lane);
        }
    }
}

struct DenseMSharedArgs {
    const int32_t* bt;
    const void* k_sink;
    const void* v_sink;
    const void* k_win;
    const void* v_win;
    int slot_id;
    int pos0;
    int row0;
    int slot_m;
    int m_base;
    int s_lo;
    int s_hi;
    int q_group;
    int gqa;
    int boundary;
    int eff_splits;
};
static_assert(sizeof(DenseMSharedArgs) <= 128);

template <class Tag, int HeadDim, bool HasResTable = false>
__global__ void __launch_bounds__(k_dm_nt, 2)
gqa_decode_paged_dense_m_kernel(GqaDecodePaged args, int splits, int m_groups, float scale_log2e,
                                float* partials, uint32_t zero_opaque) {
    using S = GqaTcDenseMSmem<Tag::k_is_seal, HeadDim>;
    extern __shared__ __align__(128) char smc[];
    __shared__ DenseMSharedArgs s_desc;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int gid = lane >> 2;
    auto* const s_lut = Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_dm_nt);

    pdl_wait_fenced(zero_opaque);

    if (tid == 0) {
        const int sp = static_cast<int>(blockIdx.x);
        const int gqa = args.shape.q_heads / args.shape.kv_heads;
        const int q_groups = (gqa + 7) / 8;
        const int z = static_cast<int>(blockIdx.z);
        const int sm_idx = z / q_groups;
        const int m_group = sm_idx % m_groups;
        const int slot_b = sm_idx / m_groups;
        const SlotInput s = args.slots_dev[slot_b];
        const int slot_id = s.slot_id;
        const int pos0 = s.seq_tokens;
        const int slot_m = 1 + s.draft_tokens;
        const int m_base0 = m_group * k_dm_nw;
        s_desc.slot_id = slot_id;
        s_desc.pos0 = pos0;
        s_desc.row0 = s.offset_rows;
        s_desc.slot_m = slot_m;
        s_desc.m_base = m_base0;
        s_desc.q_group = z % q_groups;
        s_desc.gqa = gqa;
        if (slot_id >= 0 && m_base0 < slot_m) {
            const int max_ctx = pos0 + slot_m;
            const int k_base = (!Tag::k_is_seal && args.window > 0 && pos0 + 1 > args.window)
                                   ? ((pos0 + 1 - args.window) & ~15)
                                   : 0;
            const int base_span = (pos0 + 1) - k_base;
            const int full_span = max_ctx - k_base;
            const GqaSplitPlan split_plan = plan_gqa_token_splits(splits, base_span, full_span);
            const int chunk = split_plan.chunk;
            const int eff_splits = split_plan.eff_splits;
            const int init_lo = k_base + sp * chunk;
            s_desc.eff_splits = eff_splits;
            s_desc.boundary = Tag::k_is_seal ? kv::seal_boundary(pos0) : 0;
            s_desc.s_lo = init_lo;
            s_desc.s_hi = (sp + 1 == eff_splits) ? max_ctx : min(init_lo + chunk, max_ctx);
            s_desc.bt =
                args.block_tables
                    ? (args.block_tables + static_cast<int64_t>(slot_id) * args.max_pages_per_slot)
                    : nullptr;
            s_desc.k_sink = args.k_sink_base
                                ? (static_cast<const char*>(args.k_sink_base) +
                                   static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
                                : nullptr;
            s_desc.v_sink = args.v_sink_base
                                ? (static_cast<const char*>(args.v_sink_base) +
                                   static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
                                : nullptr;
            s_desc.k_win = args.k_win_base
                               ? (static_cast<const char*>(args.k_win_base) +
                                  static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
                               : nullptr;
            s_desc.v_win = args.v_win_base
                               ? (static_cast<const char*>(args.v_win_base) +
                                  static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
                               : nullptr;
        }
    }
    __syncthreads();

    if (s_desc.slot_id < 0 || s_desc.m_base >= s_desc.slot_m) {
        pdl_launch_dependents();
        return;
    }

    if (splits > 1 && static_cast<int>(blockIdx.x) >= s_desc.eff_splits) {
        const int sp = static_cast<int>(blockIdx.x);
        const int g = static_cast<int>(blockIdx.y);
        const int warp = tid >> 5;
        const int q_heads = args.shape.q_heads;
        const int gqa = s_desc.gqa;
        const int q_group = s_desc.q_group;
        const int row0 = s_desc.row0;
        const int slot_m = s_desc.slot_m;
        const int m_stride = m_groups * k_dm_nw;
        for (int m_base = s_desc.m_base; m_base < slot_m; m_base += m_stride) {
            const int local_m = slot_m - m_base;
            if (warp < local_m && lane < 8) {
                const int q_local = q_group * 8 + lane;
                if (q_local < gqa) {
                    const int hq = g * gqa + q_local;
                    const std::size_t slot =
                        static_cast<std::size_t>((row0 + m_base + warp) * q_heads + hq) * splits +
                        sp;
                    gqa_partial_ml_ptr<HeadDim>(partials, args.max_rows, q_heads, splits)[slot] =
                        make_float2(k_neg_init, 0.0f);
                }
            }
        }
        pdl_launch_dependents();
        return;
    }

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);

    for (;;) {
        {
            const int warp = tid >> 5;
            const int cur_m_base = s_desc.m_base;
            const int cur_local_m = s_desc.slot_m - cur_m_base;
            if (warp < cur_local_m) {
                uint16_t* const s_q_w = s_q + warp * 8 * HeadDim;
                const auto* const q_ptr = static_cast<const uint16_t*>(args.q);
                const int q_row = s_desc.row0 + cur_m_base + warp;
                const int g = static_cast<int>(blockIdx.y);
                const int q_heads = args.shape.q_heads;
                const int gqa = s_desc.gqa;
                const int q_group = s_desc.q_group;
                for (int r = 0; r < 8; ++r) {
                    stage_paged_q_row<Tag, HeadDim>(s_q_w, r, q_group * 8 + r, gqa, g, q_row,
                                                    q_heads, q_ptr, lane);
                }
            }
        }
        __syncthreads();

        const int my_ctx = s_desc.pos0 + s_desc.m_base + (tid >> 5) + 1;
        const int my_lim = ((tid >> 5) < (s_desc.slot_m - s_desc.m_base))
                               ? (s_desc.s_hi < my_ctx ? s_desc.s_hi : my_ctx)
                               : -1;
        const int my_k_lo = (!Tag::k_is_seal && args.window > 0 && my_ctx > args.window)
                                ? (my_ctx - args.window)
                                : 0;

        float o[HeadDim / 16][4];
#pragma unroll
        for (int d_t = 0; d_t < HeadDim / 16; ++d_t) {
            o[d_t][0] = o[d_t][1] = o[d_t][2] = o[d_t][3] = 0.0f;
        }
        float m0 = -INFINITY;
        float m1 = -INFINITY;
        float l0 = 0.0f;
        float l1 = 0.0f;

        if constexpr (!Tag::k_is_seal) {
            const int g = static_cast<int>(blockIdx.y);
            const int kv_heads = args.shape.kv_heads;
            if (s_desc.s_lo < s_desc.s_hi) {
                issue_tc_dense_kv_paged_async<Tag, false, HeadDim, HasResTable>(
                    s_k, args.k_cache, args.k_page_stride_bytes, s_desc.k_win, s_desc.bt,
                    args.max_pages_per_slot, kv_heads, g, s_desc.s_lo, s_desc.s_hi, s_desc.pos0,
                    s_desc.row0, args.window, args.ring_slot_stride_bytes, s_desc.slot_id, tid,
                    args.res_table, args.res_table_pages);
                cp_async_commit();
            }
#pragma unroll 1
            for (int t0 = s_desc.s_lo; t0 < s_desc.s_hi; t0 += k_dm_tile) {
                issue_tc_dense_kv_paged_async<Tag, true, HeadDim, HasResTable>(
                    s_v, args.v_cache, args.v_page_stride_bytes, s_desc.v_win, s_desc.bt,
                    args.max_pages_per_slot, kv_heads, g, t0, s_desc.s_hi, s_desc.pos0, s_desc.row0,
                    args.window, args.ring_slot_stride_bytes, s_desc.slot_id, tid, args.res_table,
                    args.res_table_pages);
                cp_async_commit();
                cp_async_wait<1>();
                unpack_tc_dense_kv_paged_smem<Tag, false, HeadDim, HasResTable>(
                    s_k, args.aux_cache, args.aux_page_stride_bytes, s_desc.bt,
                    args.max_pages_per_slot, kv_heads, g, t0, s_desc.s_hi, tid, args.res_table,
                    args.res_table_pages);
                __syncthreads();

                const bool page_res =
                    !HasResTable ||
                    gqa_map_page_res<true>(s_desc.bt, args.max_pages_per_slot, args.res_table,
                                           args.res_table_pages, t0 >> 4) >= 0;
                const bool active_tile = page_res && (t0 < my_lim && (t0 + k_dm_tile) > my_k_lo);
                uint32_t pb0 = 0u;
                uint32_t pb1 = 0u;
                if (active_tile) {
                    float s[4];
                    gqa_tc_qk_score<Tag, HeadDim, true>(s_k, s_q + (tid >> 5) * 8 * HeadDim, lane,
                                                        s);
                    const int k0 = t0 + gid;
                    const int k1 = t0 + gid + 8;
                    const bool v0 = (k0 >= my_k_lo) && (k0 < my_lim);
                    const bool v1 = (k1 >= my_k_lo) && (k1 < my_lim);
                    gqa_tc_softmax_step<HeadDim, true>(s, v0, v1, scale_log2e, m0, m1, l0, l1, o,
                                                       pb0, pb1);
                }
                __syncthreads();

                if (t0 + k_dm_tile < s_desc.s_hi) {
                    issue_tc_dense_kv_paged_async<Tag, false, HeadDim, HasResTable>(
                        s_k, args.k_cache, args.k_page_stride_bytes, s_desc.k_win, s_desc.bt,
                        args.max_pages_per_slot, kv_heads, g, t0 + k_dm_tile, s_desc.s_hi,
                        s_desc.pos0, s_desc.row0, args.window, args.ring_slot_stride_bytes,
                        s_desc.slot_id, tid, args.res_table, args.res_table_pages);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                unpack_tc_dense_kv_paged_smem<Tag, true, HeadDim, HasResTable>(
                    s_v, args.aux_cache, args.aux_page_stride_bytes, s_desc.bt,
                    args.max_pages_per_slot, kv_heads, g, t0, s_desc.s_hi, tid, args.res_table,
                    args.res_table_pages);
                __syncthreads();

                if (active_tile) {
                    gqa_tc_accum_v<HeadDim>(s_v, pb0, pb1, lane, o);
                }
                if (t0 + k_dm_tile < s_desc.s_hi) __syncthreads();
            }
        } else {
            const int g = static_cast<int>(blockIdx.y);
            const int kv_heads = args.shape.kv_heads;
            const auto* const seal_stash = static_cast<const uint16_t*>(args.seal_kv_stash);
#pragma unroll 1
            for (int t0 = s_desc.s_lo; t0 < s_desc.s_hi; t0 += k_dm_tile) {
                stage_tc_dense_seal_kv_paged_cta<Tag, false, HeadDim>(
                    s_k, args.k_cache, args.aux_cache, args.k_page_stride_bytes,
                    args.aux_page_stride_bytes, s_desc.k_sink, s_desc.k_win, seal_stash, s_desc.bt,
                    args.max_pages_per_slot, kv_heads, g, t0, s_desc.s_hi, s_desc.pos0, s_desc.row0,
                    s_desc.boundary, s_lut, tid >> 5, lane);
                __syncthreads();

                const bool active_tile = (t0 < my_lim);
                uint32_t pb0 = 0u;
                uint32_t pb1 = 0u;
                if (active_tile) {
                    float s[4];
                    gqa_tc_qk_score<Tag, HeadDim>(s_k, s_q + (tid >> 5) * 8 * HeadDim, lane, s);
                    const int k0 = t0 + gid;
                    const int k1 = t0 + gid + 8;
                    gqa_tc_softmax_step<HeadDim, false>(s, k0 < my_lim, k1 < my_lim, scale_log2e,
                                                        m0, m1, l0, l1, o, pb0, pb1);
                }
                __syncthreads();

                stage_tc_dense_seal_kv_paged_cta<Tag, true, HeadDim>(
                    s_v, args.v_cache, args.aux_cache, args.v_page_stride_bytes,
                    args.aux_page_stride_bytes, s_desc.v_sink, s_desc.v_win, seal_stash, s_desc.bt,
                    args.max_pages_per_slot, kv_heads, g, t0, s_desc.s_hi, s_desc.pos0, s_desc.row0,
                    s_desc.boundary, s_lut, tid >> 5, lane);
                __syncthreads();

                if (active_tile) gqa_tc_accum_v<HeadDim>(s_v, pb0, pb1, lane, o);
                if (t0 + k_dm_tile < s_desc.s_hi) __syncthreads();
            }
        }

        const int warp = tid >> 5;
        const int ep_m_base = s_desc.m_base;
        const int ep_local_m = s_desc.slot_m - ep_m_base;
        if constexpr (Tag::k_is_seal) {
            if (warp < ep_local_m) {
                l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
                l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
                l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
                l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
                l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
                l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);
            }
        }
        __syncthreads();

        if (warp < ep_local_m) {
            const int sp = static_cast<int>(blockIdx.x);
            const int g = static_cast<int>(blockIdx.y);
            const int t4 = lane & 3;
            const int q_heads = args.shape.q_heads;
            const int gqa = s_desc.gqa;
            const int q_group = s_desc.q_group;
            const int my_row = s_desc.row0 + ep_m_base + warp;
            float* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 2 * HeadDim;
#pragma unroll 1
            for (int pair = 0; pair < 4; ++pair) {
                if (t4 == pair) {
#pragma unroll
                    for (int d_t = 0; d_t < HeadDim / 16; ++d_t) {
                        s_out_w[d_t * 16 + gid] = o[d_t][0];
                        s_out_w[d_t * 16 + gid + 8] = o[d_t][2];
                        s_out_w[HeadDim + d_t * 16 + gid] = o[d_t][1];
                        s_out_w[HeadDim + d_t * 16 + gid + 8] = o[d_t][3];
                    }
                }
                __syncwarp();

                const float m_pair[2] = {__shfl_sync(0xFFFFFFFFu, m0, pair),
                                         __shfl_sync(0xFFFFFFFFu, m1, pair)};
                const float l_pair[2] = {__shfl_sync(0xFFFFFFFFu, l0, pair),
                                         __shfl_sync(0xFFFFFFFFu, l1, pair)};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int r = pair * 2 + sub;
                    const int q_local = q_group * 8 + r;
                    if (q_local >= gqa) continue;
                    const float* const row_o = s_out_w + sub * HeadDim;
                    const float4 f0 = *reinterpret_cast<const float4*>(row_o + 4 * lane);
                    float o0[4] = {f0.x, f0.y, f0.z, f0.w};
                    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (HeadDim == 256) {
                        const float4 f1 = *reinterpret_cast<const float4*>(row_o + 128 + 4 * lane);
                        o1[0] = f1.x;
                        o1[1] = f1.y;
                        o1[2] = f1.z;
                        o1[3] = f1.w;
                    }
                    gqa_emit_out_or_partial<Tag::k_is_seal, HeadDim>(
                        splits, sp, my_row, g * gqa + q_local, q_heads, args.max_rows,
                        static_cast<const uint16_t*>(args.gate), args.gate_head_stride,
                        args.gate_row_stride, partials, static_cast<uint16_t*>(args.out), o0, o1,
                        m_pair[sub], l_pair[sub], lane);
                }
                __syncwarp();
            }
        }
        const int next_m_base = ep_m_base + m_groups * k_dm_nw;
        if (next_m_base >= s_desc.slot_m) break;
        __syncthreads();
        if (tid == 0) s_desc.m_base = next_m_base;
        __syncthreads();
    }
    pdl_launch_dependents();
}

template <bool IsSeal, int HeadDim>
__global__ void __launch_bounds__(256, 4)
gqa_reduce_paged_splits_kernel(const float* __restrict__ partials,
                               const SlotInput* __restrict__ slots_dev, int bucket_slots,
                               const uint16_t* __restrict__ gate, int gate_head_stride,
                               int gate_row_stride, int q_heads, int splits, int max_rows,
                               int window, uint16_t* __restrict__ out, int32_t* __restrict__ q8_qs,
                               float2* __restrict__ q8_ds, uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);
    const int item = static_cast<int>(blockIdx.x);
    const int row_idx = item / q_heads;
    const int hq = item % q_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* const base = partials + static_cast<std::size_t>(item) * splits * HeadDim;
    const float2* const ml_row =
        gqa_partial_ml_ptr<HeadDim>(partials, max_rows, q_heads, splits) +
        static_cast<std::size_t>(item) * splits;

    __shared__ int s_eff_splits;
    __shared__ float s_inv_l;
    __shared__ float s_m[k_gqa_max_splits];
    __shared__ float s_l[k_gqa_max_splits];
    __shared__ float s_w[k_gqa_max_splits];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];

    auto calc_dense_es = [&](const SlotInput& s) -> int {
        const int max_ctx = s.seq_tokens + 1 + s.draft_tokens;
        const int k_base = (!IsSeal && window > 0 && s.seq_tokens + 1 > window)
                               ? ((s.seq_tokens + 1 - window) & ~15)
                               : 0;
        const int base_span = (s.seq_tokens + 1) - k_base;
        const int full_span = max_ctx - k_base;
        return plan_gqa_token_splits(splits, base_span, full_span).eff_splits;
    };

    auto zero_empty_out = [&]() {
        if (tid < HeadDim) {
            out[static_cast<int64_t>(item) * HeadDim + tid] = 0u;
            if constexpr (!IsSeal) {
                if (q8_qs != nullptr) {
                    const std::size_t blk =
                        static_cast<std::size_t>(item) * static_cast<std::size_t>(HeadDim >> 5) +
                        static_cast<std::size_t>(warp);
                    emit_q8_warp32(0u, q8_qs, q8_ds, blk, lane);
                }
            }
        }
        pdl_launch_dependents();
    };

    int eff_splits = 0;
    float inv_l = 0.0f;
    if (splits <= 32) {
        if (warp == 0) {
            int es = splits;
            if (lane == 0 && slots_dev != nullptr) {
                const int b = find_slot_for_row(slots_dev, bucket_slots, row_idx);
                es = (b >= 0) ? calc_dense_es(slots_dev[b]) : 0;
            }
            es = __shfl_sync(0xFFFFFFFFu, es, 0);
            float my_m = k_neg_init;
            float ls = 0.0f;
            if (lane < es) {
                const float2 ml = pdl_load_gpu_relaxed_f32x2(ml_row + lane);
                ls = ml.y;
                my_m = (ls > 0.0f) ? ml.x : k_neg_init;
            }
            float m_max = my_m;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, off));
            }
            const float w = (lane < es && ls > 0.0f) ? ex2_approx_ftz(my_m - m_max) : 0.0f;
            s_w[lane] = w;
            float l_tot = ls * w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                l_tot += __shfl_xor_sync(0xFFFFFFFFu, l_tot, off);
            }
            if (lane == 0) {
                s_eff_splits = es;
                s_inv_l = safe_inv_l(l_tot);
            }
        }
        __syncthreads();
        eff_splits = s_eff_splits;
        inv_l = s_inv_l;
        if (eff_splits <= 0 || inv_l <= 0.0f) {
            zero_empty_out();
            return;
        }
    } else {
        if (tid == 0) {
            if (slots_dev == nullptr) {
                s_eff_splits = splits;
            } else {
                const int b = find_slot_for_row(slots_dev, bucket_slots, row_idx);
                s_eff_splits = (b >= 0) ? calc_dense_es(slots_dev[b]) : 0;
            }
        }
        __syncthreads();
        eff_splits = s_eff_splits;
        if (eff_splits <= 0) {
            zero_empty_out();
            return;
        }

        float my_m = k_neg_init;
        if (tid < eff_splits) {
            const float2 ml = pdl_load_gpu_relaxed_f32x2(ml_row + tid);
            const float ms = (ml.y > 0.0f) ? ml.x : k_neg_init;
            s_m[tid] = ms;
            s_l[tid] = ml.y;
            my_m = ms;
        }
        if (warp < 4) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                my_m = fmaxf(my_m, __shfl_xor_sync(0xFFFFFFFFu, my_m, off));
            }
            if (lane == 0) s_wm[warp] = my_m;
        }
        __syncthreads();

        const float m_max = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));

        float my_l = 0.0f;
        if (tid < k_gqa_max_splits) {
            const bool active = tid < eff_splits;
            const float ls = active ? s_l[tid] : 0.0f;
            const float w = (active && ls > 0.0f) ? ex2_approx_ftz(s_m[tid] - m_max) : 0.0f;
            s_w[tid] = w;
            my_l = ls * w;
        }
        if (warp < 4) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                my_l += __shfl_xor_sync(0xFFFFFFFFu, my_l, off);
            }
            if (lane == 0) s_wl[warp] = my_l;
        }
        __syncthreads();

        const float l_tot = (s_wl[0] + s_wl[1]) + (s_wl[2] + s_wl[3]);
        inv_l = safe_inv_l(l_tot);
        if (inv_l <= 0.0f) {
            zero_empty_out();
            return;
        }
    }

    if constexpr (!IsSeal) {
        if (tid < HeadDim) {
            float acc = 0.0f;
            for (int sp = 0; sp < eff_splits; ++sp) {
                const float w = s_w[sp];
                if (w > 0.0f) {
                    acc = fmaf(w,
                               pdl_load_gpu_relaxed_f32(
                                   base + static_cast<std::size_t>(sp) * HeadDim + tid),
                               acc);
                }
            }
            float o = acc * inv_l;
            if (gate != nullptr) {
                const uint16_t* const gate_ptr =
                    gate + static_cast<int64_t>(row_idx) * gate_row_stride +
                    static_cast<int64_t>(hq) * gate_head_stride;
                o *= sigmoid_fast(bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(gate_ptr + tid)));
            }
            const uint16_t bf_bits = f32_to_bf16_bits(o);
            out[static_cast<int64_t>(item) * HeadDim + tid] = bf_bits;
            if (q8_qs != nullptr) {
                const std::size_t blk =
                    static_cast<std::size_t>(item) * static_cast<std::size_t>(HeadDim >> 5) +
                    static_cast<std::size_t>(warp);
                emit_q8_warp32(bf_bits, q8_qs, q8_ds, blk, lane);
            }
        }
    } else {
        __shared__ __align__(16) float s_o[8 * HeadDim];
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sp = warp; sp < eff_splits; sp += 8) {
            const float w = s_w[sp];
            if (w <= 0.0f) continue;
            const float4 a0 = pdl_load_gpu_relaxed_f32x4(reinterpret_cast<const float4*>(
                base + static_cast<std::size_t>(sp) * HeadDim + 4 * lane));
            o0[0] = fmaf(w, a0.x, o0[0]);
            o0[1] = fmaf(w, a0.y, o0[1]);
            o0[2] = fmaf(w, a0.z, o0[2]);
            o0[3] = fmaf(w, a0.w, o0[3]);
            if constexpr (HeadDim == 256) {
                const float4 a1 = pdl_load_gpu_relaxed_f32x4(reinterpret_cast<const float4*>(
                    base + static_cast<std::size_t>(sp) * HeadDim + 128 + 4 * lane));
                o1[0] = fmaf(w, a1.x, o1[0]);
                o1[1] = fmaf(w, a1.y, o1[1]);
                o1[2] = fmaf(w, a1.z, o1[2]);
                o1[3] = fmaf(w, a1.w, o1[3]);
            }
        }
        *reinterpret_cast<float4*>(s_o + warp * HeadDim + 4 * lane) =
            make_float4(o0[0], o0[1], o0[2], o0[3]);
        if constexpr (HeadDim == 256) {
            *reinterpret_cast<float4*>(s_o + warp * HeadDim + 128 + 4 * lane) =
                make_float4(o1[0], o1[1], o1[2], o1[3]);
        }
        __syncthreads();

        if (warp == 0) {
            float f0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float f1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float4 v0 = *reinterpret_cast<const float4*>(s_o + w * HeadDim + 4 * lane);
                f0[0] += v0.x; f0[1] += v0.y; f0[2] += v0.z; f0[3] += v0.w;
                if constexpr (HeadDim == 256) {
                    const float4 v1 =
                        *reinterpret_cast<const float4*>(s_o + w * HeadDim + 128 + 4 * lane);
                    f1[0] += v1.x; f1[1] += v1.y; f1[2] += v1.z; f1[3] += v1.w;
                }
            }
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<int64_t>(row_idx) * gate_row_stride +
                       static_cast<int64_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr = out + static_cast<int64_t>(item) * HeadDim;
            gqa_store_out<true, HeadDim>(f0, f1, inv_l, gate_ptr, out_ptr, lane);
        }
    }
    pdl_launch_dependents();
}

template <int HeadDim>
void run_gqa_decode_paged_hd(const GqaDecodePaged& a, bool use_dense_slot, int m_groups, int splits,
                             float scale_log2e, float* partials, cudaStream_t cu_stream,
                             bool use_pdl) {
    const int q_groups = math::ceil_div(a.shape.gqa(), 8);
    dispatch_gqa_format(a.format, [&](auto tag) {
        using Tag = decltype(tag);
        if (use_dense_slot) {
            constexpr std::size_t k_smem =
                static_cast<std::size_t>(GqaTcDenseMSmem<Tag::k_is_seal, HeadDim>::k_bytes);
            const dim3 grid(static_cast<unsigned>(splits),
                            static_cast<unsigned>(a.shape.kv_heads),
                            static_cast<unsigned>(a.bucket_slots * m_groups * q_groups));
            if constexpr (!Tag::k_is_seal) {
                if (a.res_table != nullptr) {
                    auto fn = gqa_decode_paged_dense_m_kernel<Tag, HeadDim, true>;
                    set_dynamic_smem_once(fn, k_smem);
                    CUDA_CHECK(pdl_launch(fn, grid, dim3(k_dm_nt), k_smem, cu_stream, use_pdl, a,
                                          splits, m_groups, scale_log2e, partials, 0u));
                } else {
                    auto fn = gqa_decode_paged_dense_m_kernel<Tag, HeadDim, false>;
                    set_dynamic_smem_once(fn, k_smem);
                    CUDA_CHECK(pdl_launch(fn, grid, dim3(k_dm_nt), k_smem, cu_stream, use_pdl, a,
                                          splits, m_groups, scale_log2e, partials, 0u));
                }
            } else {
                auto fn = gqa_decode_paged_dense_m_kernel<Tag, HeadDim, false>;
                set_dynamic_smem_once(fn, k_smem);
                CUDA_CHECK(pdl_launch(fn, grid, dim3(k_dm_nt), k_smem, cu_stream, use_pdl, a,
                                      splits, m_groups, scale_log2e, partials, 0u));
            }
        } else {
            const dim3 grid(static_cast<unsigned>(a.max_rows * q_groups),
                            static_cast<unsigned>(a.shape.kv_heads),
                            static_cast<unsigned>(splits));
            if constexpr (!Tag::k_is_seal) {
                if (a.res_table != nullptr) {
                    auto fn = gqa_decode_paged_tc_kernel<Tag, HeadDim, true>;
                    set_smem_carveout_once(fn);
                    CUDA_CHECK(pdl_launch(fn, grid, dim3(k_tc_nt), 0, cu_stream, use_pdl, a, splits,
                                          scale_log2e, partials, 0u));
                } else {
                    auto fn = gqa_decode_paged_tc_kernel<Tag, HeadDim, false>;
                    set_smem_carveout_once(fn);
                    CUDA_CHECK(pdl_launch(fn, grid, dim3(k_tc_nt), 0, cu_stream, use_pdl, a, splits,
                                          scale_log2e, partials, 0u));
                }
            } else {
                auto fn = gqa_decode_paged_tc_kernel<Tag, HeadDim, false>;
                set_smem_carveout_once(fn);
                CUDA_CHECK(pdl_launch(fn, grid, dim3(k_tc_nt), 0, cu_stream, use_pdl, a, splits,
                                      scale_log2e, partials, 0u));
            }
        }
        if (splits > 1) {
            const bool emit_q8 = !Tag::k_is_seal && a.q8_qs != nullptr && a.q8_ds != nullptr;
            const dim3 rgrid(static_cast<unsigned>(a.max_rows * a.shape.q_heads));
            CUDA_CHECK(pdl_launch(
                gqa_reduce_paged_splits_kernel<Tag::k_is_seal, HeadDim>, rgrid, dim3(256), 0,
                cu_stream, use_pdl, partials, use_dense_slot ? a.slots_dev : nullptr,
                a.bucket_slots, static_cast<const uint16_t*>(a.gate), a.gate_head_stride,
                a.gate_row_stride, a.shape.q_heads, splits, a.max_rows, a.window,
                static_cast<uint16_t*>(a.out), emit_q8 ? a.q8_qs : nullptr,
                emit_q8 ? reinterpret_cast<float2*>(a.q8_ds) : nullptr, 0u));
        }
    });
}

}  // namespace


std::size_t gqa_decode_paged_scratch_bytes(int max_rows, const GqaShape& shape, int sms) noexcept {
    return gqa_decode_scratch_bytes(max_rows, shape, sms);
}

bool gqa_decode_paged(const GqaDecodePaged& args, Stream stream) {
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots &&
                     args.max_rows >= 0 && args.max_rows <= k_max_spec_verify_rows,
                 "attn::gqa_decode_paged: invalid dimensions");
    if (args.bucket_slots == 0 || args.max_rows == 0) return false;
    const bool direct_ring = (args.window > 0 && args.ring_slot_stride_bytes > 0);
    SEPPIA_CHECK(args.window >= 0, "attn::gqa_decode_paged: negative window");
    SEPPIA_CHECK(args.q && args.out && args.slots_dev && args.k_cache && args.v_cache,
                 "attn::gqa_decode_paged: null pointer");
    if (direct_ring) {
        SEPPIA_CHECK(args.format == kv::Format::bf16,
                     "attn::gqa_decode_paged: direct ring mode requires bf16 format");
    } else {
        SEPPIA_CHECK(!kv::is_sealed(args.format) || args.window == 0,
                     "attn::gqa_decode_paged: sealed format does not support sliding window");
        SEPPIA_CHECK(args.block_tables && args.max_pages_per_slot > 0,
                     "attn::gqa_decode_paged: null block_tables");
    }
    SEPPIA_CHECK(gqa_valid_head_dim(args.shape.head_dim) && args.shape.q_heads > 0 &&
                     args.shape.kv_heads > 0 && (args.shape.q_heads % args.shape.kv_heads) == 0,
                 "attn::gqa_decode_paged: invalid shape");
    if (args.format == kv::Format::fp8 || args.format == kv::Format::int8) {
        SEPPIA_CHECK(args.aux_cache != nullptr, "attn::gqa_decode_paged: null aux cache");
    }
    if (args.res_table != nullptr) {
        SEPPIA_CHECK(!kv::is_sealed(args.format) && !direct_ring && args.res_table_pages > 0,
                     "attn::gqa_decode_paged: res_table requires paged unsealed format");
    }

    GqaDecodePaged a = args;
    a.gate_head_stride = a.gate_head_stride > 0 ? a.gate_head_stride : a.shape.head_dim;
    a.gate_row_stride =
        a.gate_row_stride > 0 ? a.gate_row_stride : a.shape.q_heads * a.gate_head_stride;
    a.k_page_stride_bytes =
        resolve_k_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.k_page_stride_bytes);
    a.v_page_stride_bytes =
        resolve_v_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.v_page_stride_bytes);
    a.aux_page_stride_bytes =
        resolve_aux_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.aux_page_stride_bytes);

    const float scale =
        a.scale > 0.0f ? a.scale : (1.0f / std::sqrt(static_cast<float>(a.shape.head_dim)));
    const float scale_log2e = scale * k_log2e;
    const GqaDecodePagedPlan plan = plan_gqa_decode_paged(
        a.bucket_slots, a.max_rows, a.max_slot_m, a.slot_trees != nullptr,
        a.selected_blocks != nullptr && a.top_blocks > 0);
    const int m_groups = plan.m_groups;
    const bool use_dense_slot = !kv::is_sealed(a.format) && plan.use_dense_slot;
    const int planned_splits = plan_gqa_decode_splits(a.shape.kv_heads, a.max_rows, a.sms);
    const std::size_t need_scratch = gqa_decode_partials_bytes(a.max_rows, a.shape, planned_splits);
    const bool has_scratch = (a.scratch != nullptr && a.scratch_bytes >= need_scratch);
    if (planned_splits > 1 && !has_scratch) {
        perf::state().note(
            "gqa_decode_paged_split_fallback",
            a.scratch == nullptr
                ? "gqa_decode_paged degraded to splits=1 (null scratch workspace)"
                : "gqa_decode_paged degraded to splits=1 (undersized scratch workspace)");
    }
    const int splits = has_scratch ? planned_splits : 1;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    auto* const partials = splits > 1 ? static_cast<float*>(a.scratch) : nullptr;

    dispatch_gqa_head_dim(a.shape.head_dim, [&](auto hd) {
        run_gqa_decode_paged_hd<decltype(hd)::value>(a, use_dense_slot, m_groups, splits,
                                                     scale_log2e, partials, cu_stream, use_pdl);
    });
    return splits > 1 && !kv::is_sealed(a.format) && a.q8_qs != nullptr && a.q8_ds != nullptr;
}

}  // namespace seppia::kernels::attn
