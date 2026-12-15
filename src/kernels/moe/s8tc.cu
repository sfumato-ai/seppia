#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/moe_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * sizeof(BlockIQ4_XS));
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * sizeof(BlockQ4_K));

inline constexpr int k_s8tc_max_slots = 64;

__device__ __forceinline__ void quantize_block32_q8_vals(const uint16_t* __restrict__ src_blk,
                                                         int t, uint32_t gmask, uint32_t& q0,
                                                         uint32_t& q1, float2& ds) {
    const uint4 v = load_ro_u4(src_blk + t * 8);
    __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
    vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                             __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
    const float2 fm = __bfloat1622float2(vm);
    float amax = fmaxf(fm.x, fm.y);
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    q0 = f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d);
    q1 = f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d);
    int sq = __dp4a(static_cast<int32_t>(q0), 0x01010101,
                    __dp4a(static_cast<int32_t>(q1), 0x01010101, 0));
    sq += __shfl_xor_sync(gmask, sq, 2);
    sq += __shfl_xor_sync(gmask, sq, 1);
    ds = make_float2(d, -d * static_cast<float>(sq));
}

__device__ __forceinline__ void quantize_block32_q8(const uint16_t* __restrict__ src_blk, int t,
                                                    uint32_t gmask, uint32_t* dst_qs8,
                                                    float2* dst_ds) {
    uint32_t q0 = 0u;
    uint32_t q1 = 0u;
    float2 ds{};
    quantize_block32_q8_vals(src_blk, t, gmask, q0, q1, ds);
    dst_qs8[t * 2] = q0;
    dst_qs8[t * 2 + 1] = q1;
    if (t == 0) *dst_ds = ds;
}

__global__ void __launch_bounds__(128)
quantize_q8_mma_u4_rt_kernel(const uint16_t* __restrict__ act, int nslots, int inter,
                             uint32_t* __restrict__ qs, float2* __restrict__ ds) {
    const int blks_per_slot = inter >> 5;
    const int tid = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int blk = tid >> 2;
    const int t = tid & 3;
    if (blk >= nslots * blks_per_slot) return;
    pdl_wait();
    const uint32_t gmask = 0xFu << ((static_cast<int>(threadIdx.x) & 31) & ~3);
    quantize_block32_q8(act + static_cast<std::size_t>(blk) * 32u, t, gmask,
                        qs + static_cast<std::size_t>(blk) * 8u, ds + blk);
    pdl_trigger();
}

template <ExpertFormat k_fmt, bool k_m1, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_tile_sb(const uint8_t* __restrict__ tile_ptr, int sb,
                                                 int lane, int gid, uint64_t pol, LoadBFn&& load_b,
                                                 LoadDsFn&& load_ds, float (&acc)[4]) {
    const auto* tile = reinterpret_cast<const MoeS8tcTile<k_fmt>*>(tile_ptr);
    using HdrU = std::conditional_t<k_fmt == ExpertFormat::iq4_xs, uint2, uint4>;
    const HdrU h0 = __ldg(reinterpret_cast<const HdrU*>(&tile->hdr[gid]));
    const HdrU h1 = __ldg(reinterpret_cast<const HdrU*>(&tile->hdr[gid + 8]));
    float2 dm0{};
    float2 dm1{};
    uint32_t sh0 = 0u;
    uint32_t sh1 = 0u;
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        dm0.x = quant_f16_to_f32(static_cast<uint16_t>(h0.x & 0xFFFFu));
        dm1.x = quant_f16_to_f32(static_cast<uint16_t>(h1.x & 0xFFFFu));
        sh0 = h0.x >> 16;
        sh1 = h1.x >> 16;
    } else {
        dm0 = __half22float2(*reinterpret_cast<const __half2*>(&h0.x));
        dm1 = __half22float2(*reinterpret_cast<const __half2*>(&h1.x));
    }
    uint4 ql = l2::ld_stream<E>(&tile->ql[0][lane], pol);
    auto run_sub = [&](int sub, uint32_t qx, uint32_t qy) {
        uint32_t a_op[4];
        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            a_op[0] = iq4_lo_to_s8x4(qx);
            a_op[1] = iq4_lo_to_s8x4(qy);
            a_op[2] = iq4_hi_to_s8x4(qx);
            a_op[3] = iq4_hi_to_s8x4(qy);
        } else {
            a_op[0] = qx & 0x0F0F0F0Fu;
            a_op[1] = qy & 0x0F0F0F0Fu;
            a_op[2] = (qx >> 4) & 0x0F0F0F0Fu;
            a_op[3] = (qy >> 4) & 0x0F0F0F0Fu;
        }
        const int blk = sb * 8 + sub;
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        load_b(blk, b0, b1);
        int32_t d_int[4];
        mma_m16n8k32_s8_z(d_int, a_op, b0, b1);
        float2 xd0{};
        float2 xd1{};
        load_ds(blk, xd0, xd1);
        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            const float d0 = decode_iq4xs_subblock(h0.y, sh0, dm0.x, sub);
            const float d1 = decode_iq4xs_subblock(h1.y, sh1, dm1.x, sub);
            acc[0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), acc[0]);
            acc[2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), acc[2]);
            if constexpr (!k_m1) {
                acc[1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), acc[1]);
                acc[3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), acc[3]);
            }
        } else {
            float d0 = 0.0f;
            float mn0 = 0.0f;
            float d1 = 0.0f;
            float mn1 = 0.0f;
            decode_q4k_subblock(h0, sub, dm0, d0, mn0);
            decode_q4k_subblock(h1, sub, dm1, d1, mn1);
            acc[0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), fmaf(mn0, xd0.y, acc[0]));
            acc[2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), fmaf(mn1, xd0.y, acc[2]));
            if constexpr (!k_m1) {
                acc[1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), fmaf(mn0, xd1.y, acc[1]));
                acc[3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), fmaf(mn1, xd1.y, acc[3]));
            }
        }
    };
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 cur = ql;
        if (g + 1 < 4) ql = l2::ld_stream<E>(&tile->ql[g + 1][lane], pol);
        run_sub(2 * g, cur.x, cur.y);
        run_sub(2 * g + 1, cur.z, cur.w);
    }
}

template <ExpertFormat k_fmt, bool k_m1, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_strip(const uint8_t* __restrict__ w_strip, int sb_start,
                                               int sb_step, int n_sb, int lane, int gid,
                                               uint64_t pol, LoadBFn&& load_b, LoadDsFn&& load_ds,
                                               float (&acc)[4]) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    for (int sb = sb_start; sb < n_sb; sb += sb_step) {
        s8tc_mma_tile_sb<k_fmt, k_m1, E>(w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb,
                                         lane, gid, pol, load_b, load_ds, acc);
    }
}

template <bool k_softcap>
__device__ __forceinline__ void store_up_slot_val(uint64_t mask, int mi, int top_k, int inter,
                                                  int out_col, float g_val, float u_val,
                                                  uint16_t* __restrict__ out,
                                                  const float2* __restrict__ delta_gu) {
    const int sl_lo = mi * top_k;
    const uint64_t tok_mask = (top_k >= 64) ? mask : ((mask >> sl_lo) & ((1ull << top_k) - 1ull));
    if (tok_mask == 0ull) return;
    if (delta_gu == nullptr) {
        const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(g_val, u_val));
        uint64_t rem = tok_mask;
        while (rem != 0ull) {
            const int k = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= rem - 1ull;
            out[static_cast<std::size_t>(sl_lo + k) * inter + out_col] = bits;
        }
    } else {
        uint64_t rem = tok_mask;
        while (rem != 0ull) {
            const int k = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= rem - 1ull;
            const std::size_t oi = static_cast<std::size_t>(sl_lo + k) * inter + out_col;
            const float2 dg = delta_gu[oi];
            out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(g_val + dg.x, u_val + dg.y));
        }
    }
}

template <bool k_softcap>
__device__ __forceinline__ void store_up_quad(uint64_t mask, int col0, int col1, int m, int top_k,
                                              int inter, int ch0, int ch1, float g0, float g1,
                                              float g2, float g3, float u0, float u1, float u2,
                                              float u3, uint16_t* __restrict__ out,
                                              const float2* __restrict__ delta_gu) {
    if (col0 < m) {
        store_up_slot_val<k_softcap>(mask, col0, top_k, inter, ch0, g0, u0, out, delta_gu);
        store_up_slot_val<k_softcap>(mask, col0, top_k, inter, ch1, g2, u2, out, delta_gu);
    }
    if (col1 < m) {
        store_up_slot_val<k_softcap>(mask, col1, top_k, inter, ch0, g1, u1, out, delta_gu);
        store_up_slot_val<k_softcap>(mask, col1, top_k, inter, ch1, g3, u3, out, delta_gu);
    }
}

template <ExpertFormat k_fmt, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_up_s8tc_m1_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, int hidden, int inter, int top_k,
                      uint16_t* __restrict__ out, const float2* __restrict__ delta_gu) {
    constexpr int k_warps = 8;
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __shared__ int uexp[k_s8tc_max_slots];
    __shared__ uint64_t umask[k_s8tc_max_slots];
    __shared__ int nuniq;
    __shared__ float s_red_g[k_split ? 4 : 8][16];
    __shared__ float s_red_u[k_split ? 4 : 1][k_split ? 16 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = hidden >> 8;
    const int n_blks = hidden >> 5;
    const uint64_t pol = l2::policy<E>();

    auto* q_qs = reinterpret_cast<uint32_t*>(dyn_smem);
    auto* q_ds = reinterpret_cast<float2*>(dyn_smem + static_cast<std::size_t>(n_blks) * 32u);

    pdl_wait();
    if (warp == 0) {
        compact_unique_any_experts_warp0(idx, nullptr, top_k, uexp, umask, nullptr, &nuniq);
    }
    {
        const int grp = tid >> 2;
        const uint32_t gmask = 0xFu << (lane & ~3);
        for (int b = grp; b < n_blks; b += k_warps * 8) {
            quantize_block32_q8(x + b * 32, gth, gmask, q_qs + static_cast<std::size_t>(b) * 8u,
                                q_ds + b);
        }
    }
    __syncthreads();

    const int u_count = nuniq;
    const int n_row_tiles = k_split ? (inter >> 4) : (inter >> 3);
    const int total_tasks = u_count * n_row_tiles;
    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(2 * inter) >> 4;

    auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
        if (gid == 0) {
            const std::size_t off = static_cast<std::size_t>(blk) * 8u;
            b0 = q_qs[off + gth];
            b1 = q_qs[off + 4 + gth];
        }
    };
    auto load_ds = [&](int blk, float2& xd0, float2&) { xd0 = q_ds[blk]; };

#pragma unroll 1
    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int u = task / n_row_tiles;
        const int t_row = task - u * n_row_tiles;
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t base_strip = static_cast<std::size_t>(e) * exp_strips + t_row;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (k_split) {
            const bool is_up = (warp >= 4);
            const int kw = warp & 3;
            const std::size_t strip_idx =
                base_strip + (is_up ? static_cast<std::size_t>(n_row_tiles) : 0u);
            const uint8_t* w_p = w + strip_idx * strip_bytes;
            s8tc_mma_strip<k_fmt, true, E>(w_p, kw, 4, n_sb, lane, gid, pol, load_b, load_ds, acc);
            if (gth == 0) {
                if (!is_up) {
                    s_red_g[kw][gid] = acc[0];
                    s_red_g[kw][gid + 8] = acc[2];
                } else {
                    s_red_u[kw][gid] = acc[0];
                    s_red_u[kw][gid + 8] = acc[2];
                }
            }
        } else {
            const uint8_t* w_g = w + base_strip * strip_bytes;
            s8tc_mma_strip<k_fmt, true, E>(w_g, warp, k_warps, n_sb, lane, gid, pol, load_b,
                                           load_ds, acc);
            if (gth == 0) {
                s_red_g[warp][gid] = acc[0];
                s_red_g[warp][gid + 8] = acc[2];
            }
        }
        __syncthreads();

        constexpr int k_out_ch = k_split ? 16 : 8;
        if (tid < k_out_ch) {
            float g_val = 0.0f;
            float u_val = 0.0f;
            if constexpr (k_split) {
#pragma unroll
                for (int wp = 0; wp < 4; ++wp) {
                    g_val += s_red_g[wp][tid];
                    u_val += s_red_u[wp][tid];
                }
            } else {
#pragma unroll
                for (int wp = 0; wp < k_warps; ++wp) {
                    g_val += s_red_g[wp][2 * tid];
                    u_val += s_red_g[wp][2 * tid + 1];
                }
            }
            store_up_slot_val<k_softcap>(mask, 0, top_k, inter, t_row * k_out_ch + tid, g_val,
                                         u_val, out, delta_gu);
        }
        if (task + static_cast<int>(gridDim.x) < total_tasks) __syncthreads();
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, bool k_split, bool k_m4, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(512, 2)
moe_up_s8tc_multi_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, int m, int hidden, int inter, int top_k,
                         uint16_t* __restrict__ out, const float2* __restrict__ delta_gu) {
    constexpr int k_warps = 16;
    constexpr int k_groups = k_warps / 4;
    constexpr int k_m_pad = k_m4 ? 4 : 8;
    constexpr int k_lane_stride = k_m_pad * 4;
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __shared__ int uexp[k_s8tc_max_slots];
    __shared__ uint64_t umask[k_s8tc_max_slots];
    __shared__ int nuniq;
    __shared__ float s_red[k_split ? k_groups : 1][k_split ? 3 : 1][k_split ? 4 : 1][k_split ? 32 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = hidden >> 8;
    const int n_blks = hidden >> 5;
    const int nslots = m * top_k;
    const uint64_t pol = l2::policy<E>();

    auto* q_qs = reinterpret_cast<uint32_t*>(dyn_smem);
    auto* q_ds = reinterpret_cast<float2*>(
        dyn_smem + static_cast<std::size_t>(n_blks) * static_cast<std::size_t>(2 * k_lane_stride) *
                       sizeof(uint32_t));

    pdl_wait();
    if (warp == 0) {
        compact_unique_any_experts_warp0(idx, nullptr, nslots, uexp, umask, nullptr, &nuniq);
    }
    {
        const int grp = tid >> 2;
        const uint32_t gmask = 0xFu << (lane & ~3);
        const int total_blks = k_m_pad * n_blks;
        const int half = gth >> 1;
        const int slot0 = (gth & 1) * 2;
        for (int bi = grp; bi < total_blks; bi += k_warps * 8) {
            const int mi = bi / n_blks;
            const int b = bi - mi * n_blks;
            uint32_t q0 = 0u;
            uint32_t q1 = 0u;
            float2 ds = make_float2(0.0f, 0.0f);
            if (mi < m) {
                quantize_block32_q8_vals(x + static_cast<std::size_t>(mi) * hidden + b * 32, gth,
                                         gmask, q0, q1, ds);
            }
            const std::size_t q_off =
                static_cast<std::size_t>(b * 2 + half) * k_lane_stride + mi * 4 + slot0;
            q_qs[q_off] = q0;
            q_qs[q_off + 1] = q1;
            if (gth == 0) q_ds[b * k_m_pad + mi] = ds;
        }
    }
    __syncthreads();

    const int u_count = nuniq;
    const int n_row_tiles = k_split ? (inter >> 4) : (inter >> 3);
    const int total_tasks = u_count * n_row_tiles;
    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(2 * inter) >> 4;
    const int col0 = 2 * gth;
    const int col1 = col0 + 1;

    auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
        if constexpr (k_m4) {
            if (gid < 4) {
                const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
                b0 = q_qs[off];
                b1 = q_qs[off + 16u];
            }
        } else {
            const std::size_t off = static_cast<std::size_t>(blk) * 64u + lane;
            b0 = q_qs[off];
            b1 = q_qs[off + 32u];
        }
    };
    auto load_ds = [&](int blk, float2& xd0, float2& xd1) {
        if constexpr (k_m4) {
            if (gth < 2) {
                xd0 = q_ds[blk * 4 + col0];
                xd1 = q_ds[blk * 4 + col1];
            } else {
                xd0 = make_float2(0.0f, 0.0f);
                xd1 = make_float2(0.0f, 0.0f);
            }
        } else {
            xd0 = q_ds[blk * 8 + col0];
            xd1 = q_ds[blk * 8 + col1];
        }
    };

    const int ncta = static_cast<int>(gridDim.x);
    const int cid = static_cast<int>(blockIdx.x);
    auto task_for_round = [&](int base, int lane_unit, int units_per_cta) -> int {
        const int rem = total_tasks - base;
        if (rem >= ncta * units_per_cta) return base + cid * units_per_cta + lane_unit;
        const int per_cta = rem / ncta;
        const int extra = rem - per_cta * ncta;
        const int cta_cnt = per_cta + (cid < extra ? 1 : 0);
        if (lane_unit >= cta_cnt) return total_tasks;
        return base + cid * per_cta + (cid < extra ? cid : extra) + lane_unit;
    };
    if constexpr (k_split) {
        const int grp = warp >> 2;
        const int subw = warp & 3;
        const int is_up = subw >> 1;
        const int kh = subw & 1;
        const int bar_id = grp + 1;
        const int task_stride = ncta * k_groups;
#pragma unroll 1
        for (int base = 0; base < total_tasks; base += task_stride) {
            const int task = task_for_round(base, grp, k_groups);
            if (task >= total_tasks) break;
            const int u = task / n_row_tiles;
            const int t_row = task - u * n_row_tiles;
            const int e = uexp[u];
            const uint64_t mask = umask[u];
            const std::size_t strip_idx = static_cast<std::size_t>(e) * exp_strips + t_row +
                                          (is_up ? static_cast<std::size_t>(n_row_tiles) : 0u);
            const uint8_t* w_p = w + strip_idx * strip_bytes;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            s8tc_mma_strip<k_fmt, false, E>(w_p, kh, 2, n_sb, lane, gid, pol, load_b, load_ds, acc);

            if (subw < 3) {
                s_red[grp][subw][0][lane] = acc[0];
                s_red[grp][subw][1][lane] = acc[1];
                s_red[grp][subw][2][lane] = acc[2];
                s_red[grp][subw][3][lane] = acc[3];
            }
            // 4-warp group barrier reduces 2-way split-K gate and up warps without stalling other groups.
            asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
            if (subw == 3) {
                const float g0 = s_red[grp][0][0][lane] + s_red[grp][1][0][lane];
                const float g1 = s_red[grp][0][1][lane] + s_red[grp][1][1][lane];
                const float g2 = s_red[grp][0][2][lane] + s_red[grp][1][2][lane];
                const float g3 = s_red[grp][0][3][lane] + s_red[grp][1][3][lane];
                const float u0 = s_red[grp][2][0][lane] + acc[0];
                const float u1 = s_red[grp][2][1][lane] + acc[1];
                const float u2 = s_red[grp][2][2][lane] + acc[2];
                const float u3 = s_red[grp][2][3][lane] + acc[3];
                const int ch0 = t_row * 16 + gid;
                store_up_quad<k_softcap>(mask, col0, col1, m, top_k, inter, ch0, ch0 + 8, g0, g1,
                                         g2, g3, u0, u1, u2, u3, out, delta_gu);
            }
            const int next_base = base + task_stride;
            if (next_base < total_tasks && task_for_round(next_base, grp, k_groups) < total_tasks) {
                asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
            }
        }
    } else {
        const int task_stride = ncta * k_warps;
#pragma unroll 1
        for (int base = 0; base < total_tasks; base += task_stride) {
            const int task = task_for_round(base, warp, k_warps);
            if (task >= total_tasks) break;
            const int u = task / n_row_tiles;
            const int t_row = task - u * n_row_tiles;
            const int e = uexp[u];
            const uint64_t mask = umask[u];
            const std::size_t base_strip = static_cast<std::size_t>(e) * exp_strips + t_row;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t* w_g = w + base_strip * strip_bytes;
            s8tc_mma_strip<k_fmt, false, E>(w_g, 0, 1, n_sb, lane, gid, pol, load_b, load_ds, acc);
            const float u0 = __shfl_xor_sync(0xFFFFFFFFu, acc[0], 4);
            const float u1 = __shfl_xor_sync(0xFFFFFFFFu, acc[1], 4);
            const float u2 = __shfl_xor_sync(0xFFFFFFFFu, acc[2], 4);
            const float u3 = __shfl_xor_sync(0xFFFFFFFFu, acc[3], 4);
            if ((gid & 1) == 0) {
                const int ch0 = t_row * 8 + (gid >> 1);
                store_up_quad<k_softcap>(mask, col0, col1, m, top_k, inter, ch0, ch0 + 4, acc[0],
                                         acc[1], acc[2], acc[3], u0, u1, u2, u3, out, delta_gu);
            }
        }
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, bool k_m1, bool Tree, bool SplitU, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_down_s8tc_kernel(const uint16_t* __restrict__ act_bf16, const uint32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, const int32_t* __restrict__ idx,
                     const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                     int hidden, int inter, int top_k, const float* __restrict__ conv_w,
                     float* __restrict__ conv_state, float* __restrict__ out,
                     float* __restrict__ conv_hist, const uint8_t* __restrict__ tree_mask,
                     float* __restrict__ split_partial, uint32_t* __restrict__ split_counters) {
    constexpr int k_warps = 8;
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __shared__ int uexp[k_s8tc_max_slots];
    __shared__ uint64_t umask[k_s8tc_max_slots];
    __shared__ int8_t uslot[k_m1 ? 1 : k_s8tc_max_slots][k_m1 ? 1 : k_max_m];
    __shared__ float swts[k_s8tc_max_slots];
    __shared__ int nuniq;
    __shared__ float wred[k_warps][k_max_m][16];
    __shared__ float sbuf[k_max_m][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int sp = SplitU ? static_cast<int>(blockIdx.y) : 0;
    const int nslots = m * top_k;
    const int n_sb = inter >> 8;
    const int n_blks = inter >> 5;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    if (warp == 0) {
        if constexpr (k_m1) {
            if (lane < top_k) {
                uexp[lane] = pdl_load_dep_i32(idx + lane);
                swts[lane] = pdl_load_dep_f32(wts + lane);
            }
            if (lane + 32 < top_k) {
                uexp[lane + 32] = pdl_load_dep_i32(idx + lane + 32);
                swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
            }
            if (lane == 0) nuniq = top_k;
        } else {
            compact_unique_any_experts_warp0(idx, wts, nslots, uexp, umask, swts, &nuniq);
            __syncwarp();
            const int uc = nuniq;
            for (int u = lane; u < uc; u += 32) {
#pragma unroll
                for (int mi = 0; mi < k_max_m; ++mi) uslot[u][mi] = -1;
                uint64_t rem = umask[u];
                while (rem != 0ull) {
                    const int sl = __ffsll(static_cast<long long>(rem)) - 1;
                    rem &= rem - 1ull;
                    const int tok = sl / top_k;
                    if (tok < m) uslot[u][tok] = static_cast<int8_t>(sl);
                }
            }
        }
    }
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(hidden) >> 4;
    const int u_start = warp + sp * k_warps;
    const int u_step = SplitU ? (2 * k_warps) : k_warps;

    if constexpr (k_m1) {
        const std::size_t warp_q_bytes = static_cast<std::size_t>(n_blks) * 40u;
        uint8_t* w_smem = dyn_smem + static_cast<std::size_t>(warp) * warp_q_bytes;
        auto* w_qs = reinterpret_cast<uint32_t*>(w_smem);
        auto* w_ds = reinterpret_cast<float2*>(w_smem + static_cast<std::size_t>(n_blks) * 32u);
        const uint32_t gmask = 0xFu << (lane & ~3);

        float out_r0 = 0.0f;
        float out_r1 = 0.0f;
#pragma unroll 1
        for (int u = u_start; u < u_count; u += u_step) {
            const uint16_t* a_row = act_bf16 + static_cast<std::size_t>(u) * inter;
            for (int b = gid; b < n_blks; b += 8) {
                quantize_block32_q8(a_row + b * 32, gth, gmask,
                                    w_qs + static_cast<std::size_t>(b) * 8u, w_ds + b);
            }
            __syncwarp();

            auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
                if (gid == 0) {
                    const std::size_t off = static_cast<std::size_t>(blk) * 8u;
                    b0 = w_qs[off + gth];
                    b1 = w_qs[off + 4 + gth];
                }
            };
            auto load_ds = [&](int blk, float2& xd0, float2&) { xd0 = w_ds[blk]; };

            const uint8_t* w_e =
                w + (static_cast<std::size_t>(uexp[u]) * exp_strips + tile) * strip_bytes;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            s8tc_mma_strip<k_fmt, true, E>(w_e, 0, 1, n_sb, lane, gid, pol, load_b, load_ds, acc);
            if (gth == 0) {
                const float wt = swts[u];
                out_r0 = __fadd_rn(out_r0, __fmul_rn(wt, round_bf16(acc[0])));
                out_r1 = __fadd_rn(out_r1, __fmul_rn(wt, round_bf16(acc[2])));
            }
            __syncwarp();
        }
        if (gth == 0) {
            wred[warp][0][gid] = out_r0;
            wred[warp][0][gid + 8] = out_r1;
        }
    } else {
        const int col0 = 2 * gth;
        const int col1 = col0 + 1;
        float out_r0[2] = {0.0f, 0.0f};
        float out_r1[2] = {0.0f, 0.0f};

#pragma unroll 1
        for (int u = u_start; u < u_count; u += u_step) {
            const int sl_g = static_cast<int>(uslot[u][gid]);
            const int sl_c0 = static_cast<int>(uslot[u][col0]);
            const int sl_c1 = static_cast<int>(uslot[u][col1]);

            auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
                if (sl_g >= 0) {
                    const std::size_t off =
                        (static_cast<std::size_t>(sl_g) * n_blks + blk) * 8u;
                    b0 = static_cast<uint32_t>(
                        pdl_ldg_dep_i32(reinterpret_cast<const int32_t*>(q8_qs + off + gth)));
                    b1 = static_cast<uint32_t>(
                        pdl_ldg_dep_i32(reinterpret_cast<const int32_t*>(q8_qs + off + 4 + gth)));
                }
            };
            auto load_ds = [&](int blk, float2& xd0, float2& xd1) {
                xd0 = (sl_c0 >= 0)
                          ? pdl_ldg_dep_f32x2(q8_ds + static_cast<std::size_t>(sl_c0) * n_blks + blk)
                          : make_float2(0.0f, 0.0f);
                xd1 = (sl_c1 >= 0)
                          ? pdl_ldg_dep_f32x2(q8_ds + static_cast<std::size_t>(sl_c1) * n_blks + blk)
                          : make_float2(0.0f, 0.0f);
            };

            const uint8_t* w_e =
                w + (static_cast<std::size_t>(uexp[u]) * exp_strips + tile) * strip_bytes;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            s8tc_mma_strip<k_fmt, false, E>(w_e, 0, 1, n_sb, lane, gid, pol, load_b, load_ds, acc);
            if (sl_c0 >= 0) {
                const float w0 = swts[sl_c0];
                out_r0[0] = __fadd_rn(out_r0[0], __fmul_rn(w0, round_bf16(acc[0])));
                out_r1[0] = __fadd_rn(out_r1[0], __fmul_rn(w0, round_bf16(acc[2])));
            }
            if (sl_c1 >= 0) {
                const float w1 = swts[sl_c1];
                out_r0[1] = __fadd_rn(out_r0[1], __fmul_rn(w1, round_bf16(acc[1])));
                out_r1[1] = __fadd_rn(out_r1[1], __fmul_rn(w1, round_bf16(acc[3])));
            }
        }
        wred[warp][col0][gid] = out_r0[0];
        wred[warp][col1][gid] = out_r0[1];
        wred[warp][col0][gid + 8] = out_r1[0];
        wred[warp][col1][gid + 8] = out_r1[1];
    }

    __syncthreads();
    finish_down_16r_tile<0, k_warps, Tree, SplitU>(tile, sp, tid, m, wred, sbuf, split_partial,
                                                   split_counters, conv_w, conv_state, out,
                                                   conv_hist, tree_mask, hidden);
}

template <ExpertFormat k_fmt>
void launch_up_s8tc_fmt(const uint16_t* x_bf16, int m, const int32_t* idx, const uint8_t* w,
                        bool split, bool softcap, bool evict_first, bool enable_pdl, int sms,
                        int hidden, int inter, int top_k, uint16_t* out_bf16,
                        const float2* delta_gu, cudaStream_t stream) {
    const int n_row_tiles = split ? (inter >> 4) : (inter >> 3);
    const int max_tasks = m * top_k * n_row_tiles;
    const int eff_sms = sms > 0 ? sms : 128;

    if (m == 1) {
        const std::size_t dyn_smem = static_cast<std::size_t>(hidden >> 5) * 40u;
        const int grid_x = std::min(max_tasks, eff_sms * 4);
        for_bools(
            [&](auto split_c, auto soft_c, auto evict_c) {
                constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
                constexpr l2::Evict k_ev =
                    std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
                constexpr auto k_fn = moe_up_s8tc_m1_kernel<k_fmt, k_sp, k_sc, k_ev>;
                set_dynamic_smem_once(k_fn, dyn_smem, true);
                CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(grid_x)), dim3(256),
                                      dyn_smem, stream, enable_pdl, x_bf16, idx, w, hidden, inter,
                                      top_k, out_bf16, delta_gu));
            },
            split, softcap, evict_first);
        return;
    }

    for_bools(
        [&](auto split_c, auto m4_c, auto soft_c, auto evict_c) {
            constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
            constexpr bool k_m4 = std::decay_t<decltype(m4_c)>::value;
            constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
            constexpr l2::Evict k_ev =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            constexpr std::size_t k_m_pad = k_m4 ? 4u : 8u;
            const std::size_t dyn_smem = static_cast<std::size_t>(hidden >> 5) * k_m_pad * 40u;
            constexpr auto k_fn = moe_up_s8tc_multi_kernel<k_fmt, k_sp, k_m4, k_sc, k_ev>;
            const int grid_x = std::min(max_tasks, eff_sms * 2);
            set_dynamic_smem_once(k_fn, dyn_smem, true);
            CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(grid_x)), dim3(512), dyn_smem,
                                  stream, enable_pdl, x_bf16, idx, w, m, hidden, inter, top_k,
                                  out_bf16, delta_gu));
        },
        split, m <= 4, softcap, evict_first);
}

template <ExpertFormat k_fmt>
void launch_down_s8tc_fmt(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                          const uint8_t* w, const float* conv_w, float* conv_state, float* out_f32,
                          float* conv_hist_f32, const uint8_t* active_tree_mask,
                          const Workspace& ws, const LaunchPolicy& policy, bool use_tree,
                          const Shape& shape, cudaStream_t stream) {
    const int n_tiles = down_tiles(shape.hidden);
    const int nslots = m * shape.top_k;
    const std::size_t split_u_bytes = decode_split_u_bytes(shape.hidden);
    const std::size_t cnt_need = static_cast<std::size_t>(n_tiles) * sizeof(uint32_t);
    const bool has_cnt = (ws.counters != nullptr) && (ws.counter_bytes >= cnt_need);
    const int eff_sms = policy.sms > 0 ? policy.sms : 128;

    uint32_t* q8_qs = nullptr;
    float2* q8_ds = nullptr;
    float* split_p = nullptr;
    bool split_u = false;
    std::size_t dyn_smem = 0;

    if (m == 1) {
        dyn_smem = 8u * static_cast<std::size_t>(shape.inter >> 5) * 40u;
        const bool want_split_u = (shape.top_k > 8) && (n_tiles < eff_sms * 2);
        split_u = want_split_u && has_cnt && (ws.scratch != nullptr) &&
                  (ws.scratch_bytes >= split_u_bytes);
        split_p = split_u ? static_cast<float*>(ws.scratch) : nullptr;
    } else {
        const std::size_t total_blks = static_cast<std::size_t>(nslots) * (shape.inter >> 5);
        const std::size_t qs_bytes = math::align_up(total_blks * 8u * sizeof(uint32_t), 256u);
        const std::size_t ds_bytes = total_blks * sizeof(float2);
        const std::size_t q8_total = math::align_up(qs_bytes + ds_bytes, 256u);
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= qs_bytes + ds_bytes,
                     "moe::down(s8tc): insufficient workspace scratch for Q8 activation quant");
        q8_qs = static_cast<uint32_t*>(ws.scratch);
        q8_ds = reinterpret_cast<float2*>(static_cast<uint8_t*>(ws.scratch) + qs_bytes);
        detail::launch_quantize_q8_mma_u4(act_bf16, nslots, shape.inter, q8_qs, q8_ds, policy.pdl,
                                          stream);
        const bool want_split_u = (n_tiles < eff_sms * 2);
        split_u = want_split_u && has_cnt && (ws.scratch_bytes >= q8_total + split_u_bytes);
        split_p = split_u ? reinterpret_cast<float*>(static_cast<uint8_t*>(ws.scratch) + q8_total)
                          : nullptr;
    }

    for_bools(
        [&](auto m1_c, auto tree_c, auto split_c, auto evict_c) {
            constexpr bool k_m1_v = std::decay_t<decltype(m1_c)>::value;
            constexpr bool k_tree_v = std::decay_t<decltype(tree_c)>::value;
            constexpr bool k_sp_v = std::decay_t<decltype(split_c)>::value;
            constexpr l2::Evict k_evict =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            if constexpr (k_m1_v && k_tree_v) {
                SEPPIA_UNREACHABLE();
            } else {
                constexpr auto k_fn =
                    moe_down_s8tc_kernel<k_fmt, k_m1_v, k_tree_v, k_sp_v, k_evict>;
                if (dyn_smem > 0) set_dynamic_smem_once(k_fn, dyn_smem, true);
                CUDA_CHECK(pdl_launch(
                    k_fn, dim3(static_cast<unsigned>(n_tiles), k_sp_v ? 2u : 1u), dim3(256),
                    dyn_smem, stream, policy.pdl, act_bf16, q8_qs, q8_ds, idx, wts, w, m,
                    shape.hidden, shape.inter, shape.top_k, conv_w, conv_state, out_f32,
                    conv_hist_f32, active_tree_mask, split_p, ws.counters));
            }
        },
        m == 1, use_tree, split_u, policy.l2_evict_first);
}

}  // namespace

namespace detail {

void launch_quantize_q8_mma_u4(const uint16_t* act, int nslots, int inter, uint32_t* q8_qs,
                               float2* q8_ds, bool enable_pdl, cudaStream_t stream) {
    const std::size_t total_blks = static_cast<std::size_t>(nslots) * (inter >> 5);
    const unsigned qgrid = static_cast<unsigned>((total_blks + 31u) / 32u);
    CUDA_CHECK(pdl_launch(quantize_q8_mma_u4_rt_kernel, dim3(qgrid), dim3(128), 0, stream,
                          enable_pdl, act, nslots, inter, q8_qs, q8_ds));
}

void up_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
             const Shape& shape, const float2* delta_gu) {
    SEPPIA_CHECK(
        supports_moe_s8tc_gate_up(expert.w13_format, expert.gate_up, shape.inter, shape.hidden),
        "moe::up(s8tc): unsupported format or shape");
    SEPPIA_CHECK(shape.top_k <= k_s8tc_max_slots, "moe::up(s8tc): top_k exceeds 64");
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const bool split = expert.gate_up == GateUpLayout::split;
    const int max_m_chunk = std::max(1, k_s8tc_max_slots / shape.top_k);
    for (int m0 = 0; m0 < m; m0 += max_m_chunk) {
        const int mc = std::min(max_m_chunk, m - m0);
        const std::size_t x_off = static_cast<std::size_t>(m0) * shape.hidden;
        const std::size_t slot_off = static_cast<std::size_t>(m0) * shape.top_k;
        const uint16_t* x_c = x_bf16 + x_off;
        const int32_t* idx_c = idx + slot_off;
        uint16_t* out_c = out_bf16 + slot_off * shape.inter;
        const float2* dg_c = delta_gu != nullptr ? (delta_gu + slot_off * shape.inter) : nullptr;
        dispatch_moe_s8tc_fmt(expert.w13_format, [&](auto fmt_tag) {
            launch_up_s8tc_fmt<std::decay_t<decltype(fmt_tag)>::value>(
                x_c, mc, idx_c, w, split, shape.softcap_act, policy.l2_evict_first, policy.pdl,
                policy.sms, shape.hidden, shape.inter, shape.top_k, out_c, dg_c, stream);
        });
    }
}

void down_s8tc(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    SEPPIA_CHECK(supports_moe_s8tc(expert.w2_format, shape.hidden, shape.inter),
                 "moe::down(s8tc): unsupported format or shape");
    SEPPIA_CHECK(m * shape.top_k <= k_s8tc_max_slots, "moe::down(s8tc): m * top_k exceeds 64");
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree = use_tree ? tree_mask : nullptr;
    dispatch_moe_s8tc_fmt(expert.w2_format, [&](auto fmt_tag) {
        launch_down_s8tc_fmt<std::decay_t<decltype(fmt_tag)>::value>(
            act_bf16, m, idx, wts, w, conv_w, conv_state, out_f32, conv_hist_f32, active_tree, ws,
            policy, use_tree, shape, stream);
    });
}

}  // namespace detail
}  // namespace seppia::kernels::moe
