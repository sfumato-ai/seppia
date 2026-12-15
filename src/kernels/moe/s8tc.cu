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
inline constexpr std::size_t k_s8tc_wl_bytes = 1536u;

struct alignas(16) S8tcWorklist {
    int32_t n_active;
    int32_t pad[3];
    int32_t uexp[k_s8tc_max_slots];
    int32_t exp_start[k_s8tc_max_slots];
    int32_t exp_cnt[k_s8tc_max_slots];
    int32_t sorted_tok[k_s8tc_max_slots];
    int32_t sorted_slot[k_s8tc_max_slots];
};
static_assert(sizeof(S8tcWorklist) <= k_s8tc_wl_bytes);

struct S8tcScratch {
    S8tcWorklist* wl = nullptr;
    uint32_t* inter_qs = nullptr;
    float2* inter_ds = nullptr;
    uint32_t* x_qs = nullptr;
    float2* x_ds = nullptr;
    float* part_f32 = nullptr;
};

S8tcScratch bind_s8tc_scratch(const Workspace& ws, int m, const Shape& shape) {
    const std::size_t need = s8tc_decode_scratch_bytes(m, shape);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need,
                 "moe::s8tc: insufficient workspace scratch");
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t inter_blks = nslots * static_cast<std::size_t>(shape.inter >> 5);
    const std::size_t inter_qs_bytes = math::align_up(inter_blks * 32u, k_workspace_align_bytes);
    const std::size_t inter_ds_bytes = math::align_up(inter_blks * 8u, k_workspace_align_bytes);
    const std::size_t x_blks =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.hidden >> 5);
    const std::size_t x_qs_bytes = math::align_up(x_blks * 32u, k_workspace_align_bytes);

    auto* base = static_cast<uint8_t*>(ws.scratch);
    S8tcScratch s{};
    s.wl = reinterpret_cast<S8tcWorklist*>(base);
    std::size_t off = math::align_up(k_s8tc_wl_bytes, k_workspace_align_bytes);
    s.inter_qs = reinterpret_cast<uint32_t*>(base + off);
    off += inter_qs_bytes;
    s.inter_ds = reinterpret_cast<float2*>(base + off);
    off += inter_ds_bytes;
    s.x_qs = reinterpret_cast<uint32_t*>(base + off);
    s.x_ds = reinterpret_cast<float2*>(base + off + x_qs_bytes);
    s.part_f32 = reinterpret_cast<float*>(base + off);
    return s;
}

template <bool k_neg_s = false>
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
    const float s = d * static_cast<float>(sq);
    ds = make_float2(d, k_neg_s ? -s : s);
}

template <bool k_neg_s = false>
__device__ __forceinline__ void quantize_block32_q8(const uint16_t* __restrict__ src_blk, int t,
                                                    uint32_t gmask, uint32_t* dst_qs8,
                                                    float2* dst_ds) {
    uint32_t q0 = 0u;
    uint32_t q1 = 0u;
    float2 ds{};
    quantize_block32_q8_vals<k_neg_s>(src_blk, t, gmask, q0, q1, ds);
    dst_qs8[t * 2] = q0;
    dst_qs8[t * 2 + 1] = q1;
    if (t == 0) *dst_ds = ds;
}

__device__ __forceinline__ void build_s8tc_worklist_warp0(
    const int32_t* __restrict__ idx, int nslots, int top_k, int* s_uexp, uint64_t* s_umask,
    int* s_nuniq, S8tcWorklist* wl_global, int* s_sorted_slot) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    compact_unique_any_experts_warp0(idx, nullptr, nslots, s_uexp, s_umask, nullptr, s_nuniq);
    __syncwarp();
    const int uc = *s_nuniq;
    const int cnt_lo = (lane < uc) ? __popcll(s_umask[lane]) : 0;
    const int cnt_hi = (lane + 32 < uc) ? __popcll(s_umask[lane + 32]) : 0;

    int scan_lo = cnt_lo;
    int scan_hi = cnt_hi;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int a = __shfl_up_sync(0xFFFFFFFFu, scan_lo, off);
        if (lane >= off) scan_lo += a;
        if (uc > 32) {
            const int b = __shfl_up_sync(0xFFFFFFFFu, scan_hi, off);
            if (lane >= off) scan_hi += b;
        }
    }
    const int total_lo = __shfl_sync(0xFFFFFFFFu, scan_lo, 31);
    const int start_lo = scan_lo - cnt_lo;
    const int start_hi = total_lo + scan_hi - cnt_hi;

    auto scatter_u = [&](int u, int start, int cnt) {
        if (u >= uc) return;
        if (wl_global != nullptr) {
            wl_global->uexp[u] = s_uexp[u];
            wl_global->exp_start[u] = start;
            wl_global->exp_cnt[u] = cnt;
        }
        uint64_t rem = s_umask[u];
        int p = start;
        while (rem != 0ull) {
            const int sl = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= rem - 1ull;
            if (wl_global != nullptr) {
                wl_global->sorted_tok[p] = sl / top_k;
                wl_global->sorted_slot[p] = sl;
            }
            if (s_sorted_slot != nullptr) s_sorted_slot[p] = sl;
            ++p;
        }
    };
    scatter_u(lane, start_lo, cnt_lo);
    if (uc > 32) scatter_u(lane + 32, start_hi, cnt_hi);
    if (lane == 0 && wl_global != nullptr) wl_global->n_active = uc;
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
    quantize_block32_q8<true>(act + static_cast<std::size_t>(blk) * 32u, t, gmask,
                              qs + static_cast<std::size_t>(blk) * 8u, ds + blk);
    pdl_trigger();
}

__global__ void __launch_bounds__(32)
s8tc_build_worklist_kernel(const int32_t* __restrict__ idx, int m, int top_k,
                           S8tcWorklist* __restrict__ wl) {
    __shared__ int s_uexp[k_s8tc_max_slots];
    __shared__ uint64_t s_umask[k_s8tc_max_slots];
    __shared__ int s_nuniq;
    pdl_wait();
    build_s8tc_worklist_warp0(idx, m * top_k, top_k, s_uexp, s_umask, &s_nuniq, wl, nullptr);
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
s8tc_prep_up_kernel(const uint16_t* __restrict__ x_bf16, const int32_t* __restrict__ idx, int m,
                    int hidden, int top_k, uint32_t* __restrict__ x_qs, float2* __restrict__ x_ds,
                    S8tcWorklist* __restrict__ wl) {
    __shared__ int s_uexp[k_s8tc_max_slots];
    __shared__ uint64_t s_umask[k_s8tc_max_slots];
    __shared__ int s_nuniq;

    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int total_blks = m * (hidden >> 5);
    const int gtid = bid * 256 + tid;
    const int blk = gtid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);

    pdl_wait();
    if (bid == 0 && (tid >> 5) == 0) {
        build_s8tc_worklist_warp0(idx, m * top_k, top_k, s_uexp, s_umask, &s_nuniq, wl, nullptr);
    }
    if (blk < total_blks) {
        quantize_block32_q8(x_bf16 + static_cast<std::size_t>(blk) * 32u, t, gmask,
                            x_qs + static_cast<std::size_t>(blk) * 8u, x_ds + blk);
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
s8tc_prep_down_kernel(const uint16_t* __restrict__ act_bf16, const int32_t* __restrict__ idx, int m,
                      int inter, int top_k, uint32_t* __restrict__ inter_qs,
                      float2* __restrict__ inter_ds, S8tcWorklist* __restrict__ wl) {
    __shared__ int s_uexp[k_s8tc_max_slots];
    __shared__ uint64_t s_umask[k_s8tc_max_slots];
    __shared__ int s_sorted_slot[k_s8tc_max_slots];
    __shared__ int s_nuniq;

    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int nslots = m * top_k;
    const int n_blks = inter >> 5;
    const int total_blks = nslots * n_blks;
    const int blk = (bid * 256 + tid) >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);

    pdl_wait();
    if ((tid >> 5) == 0) {
        build_s8tc_worklist_warp0(idx, nslots, top_k, s_uexp, s_umask, &s_nuniq,
                                  bid == 0 ? wl : nullptr, s_sorted_slot);
    }
    __syncthreads();

    if (blk < total_blks) {
        const int pos = blk / n_blks;
        const int b = blk - pos * n_blks;
        const int sl = s_sorted_slot[pos];
        quantize_block32_q8(act_bf16 + static_cast<std::size_t>(sl) * inter + b * 32, t, gmask,
                            inter_qs + static_cast<std::size_t>(blk) * 8u, inter_ds + blk);
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, bool k_m1, l2::Evict E, bool k_unroll = true, class LoadBFn,
          class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_tile_sb(const uint8_t* __restrict__ tile_ptr, int sb,
                                                 int lane, int gid, LoadBFn&& load_b,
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
    const uint64_t pol = l2::policy<E>();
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
            acc[0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), fmaf(-mn0, xd0.y, acc[0]));
            acc[2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), fmaf(-mn1, xd0.y, acc[2]));
            if constexpr (!k_m1) {
                acc[1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), fmaf(-mn0, xd1.y, acc[1]));
                acc[3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), fmaf(-mn1, xd1.y, acc[3]));
            }
        }
    };
    uint4 ql = l2::ld_stream<E>(&tile->ql[0][lane], pol);
    if constexpr (k_unroll) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 cur = ql;
            if (g + 1 < 4) ql = l2::ld_stream<E>(&tile->ql[g + 1][lane], pol);
            run_sub(2 * g, cur.x, cur.y);
            run_sub(2 * g + 1, cur.z, cur.w);
        }
    } else {
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const uint4 cur = ql;
            if (g + 1 < 4) ql = l2::ld_stream<E>(&tile->ql[g + 1][lane], pol);
            run_sub(2 * g, cur.x, cur.y);
            run_sub(2 * g + 1, cur.z, cur.w);
        }
    }
}

template <ExpertFormat k_fmt, bool k_m1, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_strip(const uint8_t* __restrict__ w_strip, int sb_start,
                                               int sb_step, int n_sb, int lane, int gid,
                                               LoadBFn&& load_b, LoadDsFn&& load_ds,
                                               float (&acc)[4]) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    for (int sb = sb_start; sb < n_sb; sb += sb_step) {
        s8tc_mma_tile_sb<k_fmt, k_m1, E>(w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb,
                                         lane, gid, load_b, load_ds, acc);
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
            s8tc_mma_strip<k_fmt, true, E>(w_p, kw, 4, n_sb, lane, gid, load_b, load_ds, acc);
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
            s8tc_mma_strip<k_fmt, true, E>(w_g, warp, k_warps, n_sb, lane, gid, load_b,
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

template <ExpertFormat k_fmt, bool k_split, bool k_softcap, bool k_emit_q8, l2::Evict E>
__global__ void __launch_bounds__(256, 3)
moe_up_s8tc_persistent_kernel(const S8tcWorklist* __restrict__ wl,
                              const uint32_t* __restrict__ x_qs, const float2* __restrict__ x_ds,
                              const uint8_t* __restrict__ w, int hidden, int inter,
                              uint16_t* __restrict__ out_bf16, uint32_t* __restrict__ inter_qs,
                              float2* __restrict__ inter_ds, const float2* __restrict__ delta_gu) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    __shared__ int s_tok[8];
    __shared__ int s_slot[8];
    __shared__ float s_g[2][8][32];
    __shared__ float s_u[2][8][32];

    const int blk = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    pdl_wait();
    if (u >= pdl_ldg_dep_i32(&wl->n_active)) {
        pdl_trigger();
        return;
    }

    const int cnt = __ldg(&wl->exp_cnt[u]);
    if (cnt <= 0) {
        pdl_trigger();
        return;
    }
    const int e = __ldg(&wl->uexp[u]);
    const int start = __ldg(&wl->exp_start[u]);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = hidden >> 8;
    const int n_x_blks = hidden >> 5;
    const int n_inter_blks = inter >> 5;
    const int wid_k = wid >> 2;
    const int wid_r = k_split ? (wid & 1) : (wid & 3);
    const int wid_gu = k_split ? ((wid >> 1) & 1) : 0;

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t base_strip =
        static_cast<std::size_t>(e) * (static_cast<std::size_t>(2 * inter) >> 4) +
        (k_split ? (static_cast<std::size_t>(blk * 2 + wid_r) +
                    (wid_gu ? static_cast<std::size_t>(inter >> 4) : std::size_t{0}))
                 : static_cast<std::size_t>(blk * 4 + wid_r));
    const uint8_t* w_strip = w + base_strip * strip_bytes;

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += 8) {
        const int m_chunk = min(8, cnt - chunk);
        if (tid < m_chunk) {
            s_tok[tid] = __ldg(&wl->sorted_tok[start + chunk + tid]);
            if (!k_emit_q8 || delta_gu != nullptr) {
                s_slot[tid] = __ldg(&wl->sorted_slot[start + chunk + tid]);
            }
        }
        __syncthreads();

        const int t0 = 2 * gth;
        const int t1 = t0 + 1;
        const int off_g = (gid < m_chunk) ? (s_tok[gid] * n_x_blks * 8 + gth) : -1;
        const int off_0 = (t0 < m_chunk) ? (s_tok[t0] * n_x_blks) : -1;
        const int off_1 = (t1 < m_chunk) ? (s_tok[t1] * n_x_blks) : -1;

        auto load_b = [&](int xb, uint32_t& b0, uint32_t& b1) {
            if (off_g >= 0) {
                const int idx_q = off_g + xb * 8;
                b0 = __ldg(x_qs + idx_q);
                b1 = __ldg(x_qs + idx_q + 4);
            }
        };
        auto load_ds = [&](int xb, float2& xd0, float2& xd1) {
            xd0 = (off_0 >= 0) ? __ldg(x_ds + off_0 + xb) : make_float2(0.0f, 0.0f);
            xd1 = (off_1 >= 0) ? __ldg(x_ds + off_1 + xb) : make_float2(0.0f, 0.0f);
        };

        const int sb_mid = (n_sb + 1) >> 1;
        const int sb_begin = (wid_k == 0) ? 0 : sb_mid;
        const int sb_end = (wid_k == 0) ? sb_mid : n_sb;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int sb = sb_begin; sb < sb_end; ++sb) {
            s8tc_mma_tile_sb<k_fmt, false, E, true>(
                w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                load_ds, acc);
        }

        if constexpr (k_split) {
            float (*dst_sm)[32] = wid_gu ? s_u[wid_k] : s_g[wid_k];
            const int lr0 = wid_r * 16 + gid;
            const int lr1 = lr0 + 8;
            if (t0 < m_chunk) {
                dst_sm[t0][lr0] = acc[0];
                dst_sm[t0][lr1] = acc[2];
            }
            if (t1 < m_chunk) {
                dst_sm[t1][lr0] = acc[1];
                dst_sm[t1][lr1] = acc[3];
            }
        } else {
            float (*dst_sm)[32] = ((gid & 1) != 0) ? s_u[wid_k] : s_g[wid_k];
            const int lr0 = wid_r * 8 + (gid >> 1);
            const int lr1 = lr0 + 4;
            if (t0 < m_chunk) {
                dst_sm[t0][lr0] = acc[0];
                dst_sm[t0][lr1] = acc[2];
            }
            if (t1 < m_chunk) {
                dst_sm[t1][lr0] = acc[1];
                dst_sm[t1][lr1] = acc[3];
            }
        }
        __syncthreads();

        if (wid < m_chunk) {
            float g_val = s_g[0][wid][lane] + s_g[1][wid][lane];
            float u_val = s_u[0][wid][lane] + s_u[1][wid][lane];
            const int col = blk * 32 + lane;
            if (delta_gu != nullptr) {
                const std::size_t oi = static_cast<std::size_t>(s_slot[wid]) * inter + col;
                const float2 dg = delta_gu[oi];
                g_val += dg.x;
                u_val += dg.y;
            }
            const float v = round_bf16(swiglu_act<k_softcap>(g_val, u_val));
            if constexpr (k_emit_q8) {
                (void)out_bf16;
                const float amax = warp_reduce_max(fabsf(v));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
                const int q =
                    (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
                const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
                const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
                const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
                const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
                const std::size_t pos_blk =
                    static_cast<std::size_t>(start + chunk + wid) * n_inter_blks + blk;
                if ((lane & 3) == 0) {
                    inter_qs[pos_blk * 8u + (lane >> 2)] =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                int sum_q = q;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
                }
                if (lane == 0) {
                    inter_ds[pos_blk] = make_float2(d, d * static_cast<float>(sum_q));
                }
            } else {
                (void)inter_qs;
                (void)inter_ds;
                const std::size_t oi = static_cast<std::size_t>(s_slot[wid]) * inter + col;
                out_bf16[oi] = f32_to_bf16_bits(v);
            }
        }
        if (chunk + 8 < cnt) __syncthreads();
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
            s8tc_mma_strip<k_fmt, false, E>(w_p, kh, 2, n_sb, lane, gid, load_b, load_ds, acc);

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
            s8tc_mma_strip<k_fmt, false, E>(w_g, 0, 1, n_sb, lane, gid, load_b, load_ds, acc);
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

template <ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_s8tc_persistent_kernel(const S8tcWorklist* __restrict__ wl,
                                const uint32_t* __restrict__ inter_qs,
                                const float2* __restrict__ inter_ds, const float* __restrict__ wts,
                                const uint8_t* __restrict__ w, int hidden, int inter,
                                float* __restrict__ part_f32) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    __shared__ int s_slot[8];
    __shared__ float s_tw[8];

    const int tile64 = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    pdl_wait();
    if (u >= pdl_ldg_dep_i32(&wl->n_active)) {
        pdl_trigger();
        return;
    }

    const int cnt = __ldg(&wl->exp_cnt[u]);
    if (cnt <= 0) {
        pdl_trigger();
        return;
    }
    const int e = __ldg(&wl->uexp[u]);
    const int start = __ldg(&wl->exp_start[u]);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = inter >> 8;
    const int n_blks = inter >> 5;
    const int row_base = tile64 * 64 + wid * 16;

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const uint8_t* w_strip =
        w + (static_cast<std::size_t>(e) * (static_cast<std::size_t>(hidden) >> 4) + tile64 * 4 +
             wid) *
                strip_bytes;

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += 8) {
        const int m_chunk = min(8, cnt - chunk);
        if (tid < m_chunk) {
            const int sl = __ldg(&wl->sorted_slot[start + chunk + tid]);
            s_slot[tid] = sl;
            s_tw[tid] = __ldg(wts + sl);
        }
        __syncthreads();

        if (row_base < hidden) {
            const int t0 = 2 * gth;
            const int t1 = t0 + 1;
            const int off_g = (gid < m_chunk) ? ((start + chunk + gid) * n_blks * 8 + gth) : -1;
            const int off_0 = (t0 < m_chunk) ? ((start + chunk + t0) * n_blks) : -1;
            const int off_1 = (t1 < m_chunk) ? ((start + chunk + t1) * n_blks) : -1;

            auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
                if (off_g >= 0) {
                    const int idx_q = off_g + blk * 8;
                    b0 = __ldg(inter_qs + idx_q);
                    b1 = __ldg(inter_qs + idx_q + 4);
                }
            };
            auto load_ds = [&](int blk, float2& xd0, float2& xd1) {
                xd0 = (off_0 >= 0) ? __ldg(inter_ds + off_0 + blk) : make_float2(0.0f, 0.0f);
                xd1 = (off_1 >= 0) ? __ldg(inter_ds + off_1 + blk) : make_float2(0.0f, 0.0f);
            };

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
            for (int sb = 0; sb < n_sb; ++sb) {
                s8tc_mma_tile_sb<k_fmt, false, E, true>(
                    w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                    load_ds, acc);
            }

            const int r0 = row_base + gid;
            const int r1 = r0 + 8;
            if (t0 < m_chunk) {
                const std::size_t base = static_cast<std::size_t>(s_slot[t0]) * hidden;
                const float tw = s_tw[t0];
                part_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[0]));
                part_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[2]));
            }
            if (t1 < m_chunk) {
                const std::size_t base = static_cast<std::size_t>(s_slot[t1]) * hidden;
                const float tw = s_tw[t1];
                part_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[1]));
                part_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[3]));
            }
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

template <bool Tree>
__global__ void __launch_bounds__(128)
s8tc_down_reduce_kernel(const float* __restrict__ part_f32, int m, int hidden, int top_k,
                        const float* __restrict__ conv_w, float* __restrict__ conv_state,
                        float* __restrict__ out, float* __restrict__ conv_hist,
                        const uint8_t* __restrict__ tree_mask) {
    __shared__ float sbuf[k_max_m][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int tile = static_cast<int>(blockIdx.x);
    const int mi = tid >> 4;
    const int r = tid & 15;
    const int ch = tile * 16 + r;

    pdl_wait();
    if (mi < m && ch < hidden) {
        float acc = 0.0f;
        const int slot_base = mi * top_k;
#pragma unroll 1
        for (int k = 0; k < top_k; ++k) {
            acc = __fadd_rn(
                acc, pdl_ldg_dep_f32(part_f32 + static_cast<std::size_t>(slot_base + k) * hidden +
                                     ch));
        }
        const float rounded = round_bf16(acc);
        if (!Tree && conv_w == nullptr) {
            out[static_cast<std::size_t>(mi) * hidden + ch] = rounded;
        } else {
            sbuf[mi][r] = rounded;
        }
    }
    if (Tree || conv_w != nullptr) {
        __syncthreads();
        apply_down_epilogue<16, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                         tree_mask, hidden);
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, bool SplitU, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_down_s8tc_m1_kernel(const uint16_t* __restrict__ act_bf16, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w, int hidden,
                        int inter, int top_k, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist, float* __restrict__ split_partial,
                        uint32_t* __restrict__ split_counters) {
    constexpr int k_warps = 8;
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __shared__ int uexp[k_s8tc_max_slots];
    __shared__ float swts[k_s8tc_max_slots];
    __shared__ float wred[k_warps][k_max_m][16];
    __shared__ float sbuf[k_max_m][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int sp = SplitU ? static_cast<int>(blockIdx.y) : 0;
    const int n_sb = inter >> 8;
    const int n_blks = inter >> 5;

    pdl_wait();
    if (warp == 0) {
        if (lane < top_k) {
            uexp[lane] = pdl_load_dep_i32(idx + lane);
            swts[lane] = pdl_load_dep_f32(wts + lane);
        }
        if (lane + 32 < top_k) {
            uexp[lane + 32] = pdl_load_dep_i32(idx + lane + 32);
            swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
        }
    }
    __syncthreads();

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(hidden) >> 4;
    const int u_start = warp + sp * k_warps;
    const int u_step = SplitU ? (2 * k_warps) : k_warps;
    const std::size_t warp_q_bytes = static_cast<std::size_t>(n_blks) * 40u;
    uint8_t* w_smem = dyn_smem + static_cast<std::size_t>(warp) * warp_q_bytes;
    auto* w_qs = reinterpret_cast<uint32_t*>(w_smem);
    auto* w_ds = reinterpret_cast<float2*>(w_smem + static_cast<std::size_t>(n_blks) * 32u);
    const uint32_t gmask = 0xFu << (lane & ~3);

    float out_r0 = 0.0f;
    float out_r1 = 0.0f;
#pragma unroll 1
    for (int u = u_start; u < top_k; u += u_step) {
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
        s8tc_mma_strip<k_fmt, true, E>(w_e, 0, 1, n_sb, lane, gid, load_b, load_ds, acc);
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

    __syncthreads();
    finish_down_16r_tile<0, k_warps, false, SplitU>(tile, sp, tid, 1, wred, sbuf, split_partial,
                                                    split_counters, conv_w, conv_state, out,
                                                    conv_hist, nullptr, hidden);
}

void launch_prep_up(const uint16_t* x_bf16, const int32_t* idx, int m, int hidden, int top_k,
                    const S8tcScratch& s, bool has_x_q8, bool enable_pdl, cudaStream_t stream) {
    if (has_x_q8) {
        CUDA_CHECK(pdl_launch(s8tc_build_worklist_kernel, dim3(1), dim3(32), 0, stream, enable_pdl,
                              idx, m, top_k, s.wl));
        return;
    }
    const int total_blks = m * (hidden >> 5);
    const unsigned grid = static_cast<unsigned>(std::max(1, (total_blks + 63) / 64));
    CUDA_CHECK(pdl_launch(s8tc_prep_up_kernel, dim3(grid), dim3(256), 0, stream, enable_pdl,
                          x_bf16, idx, m, hidden, top_k, s.x_qs, s.x_ds, s.wl));
}

template <ExpertFormat k_fmt, bool k_emit_q8>
void launch_up_s8tc_persistent_fmt(const S8tcScratch& s, const uint32_t* x_qs, const float2* x_ds,
                                   int m, const uint8_t* w, bool split, bool softcap,
                                   bool evict_first, bool enable_pdl, int, const Shape& shape,
                                   uint16_t* out_bf16, const float2* delta_gu,
                                   cudaStream_t stream) {
    const int max_active = std::min(m * shape.top_k, shape.experts);
    const dim3 grid(static_cast<unsigned>(shape.inter >> 5), static_cast<unsigned>(max_active));
    for_bools(
        [&](auto split_c, auto soft_c, auto evict_c) {
            constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
            constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
            constexpr l2::Evict k_ev =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            constexpr auto k_fn = moe_up_s8tc_persistent_kernel<k_fmt, k_sp, k_sc, k_emit_q8, k_ev>;
            CUDA_CHECK(pdl_launch(k_fn, grid, dim3(256), 0, stream, enable_pdl, s.wl, x_qs, x_ds, w,
                                  shape.hidden, shape.inter, out_bf16, s.inter_qs, s.inter_ds,
                                  delta_gu));
        },
        split, softcap, evict_first);
}

template <ExpertFormat k_fmt>
void launch_down_s8tc_slots_fmt(const S8tcScratch& s, int m, const float* wts, const uint8_t* w,
                                const LaunchPolicy& policy, const Shape& shape,
                                cudaStream_t stream) {
    const int max_active = std::min(m * shape.top_k, shape.experts);
    const int n_tile64 = (shape.hidden + 63) >> 6;
    const dim3 grid(static_cast<unsigned>(n_tile64), static_cast<unsigned>(max_active));
    dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
        CUDA_CHECK(pdl_launch(moe_down_s8tc_persistent_kernel<k_fmt, k_ev>, grid, dim3(128), 0,
                              stream, policy.pdl, s.wl, s.inter_qs, s.inter_ds, wts, w,
                              shape.hidden, shape.inter, s.part_f32));
    });
}

template <ExpertFormat k_fmt>
void launch_down_s8tc_persistent_fmt(const S8tcScratch& s, int m, const float* wts,
                                     const uint8_t* w, const float* conv_w, float* conv_state,
                                     float* out_f32, float* conv_hist_f32,
                                     const uint8_t* active_tree_mask, const LaunchPolicy& policy,
                                     bool use_tree, const Shape& shape, cudaStream_t stream) {
    launch_down_s8tc_slots_fmt<k_fmt>(s, m, wts, w, policy, shape, stream);
    const int n_tiles = down_tiles(shape.hidden);
    dispatch_bool(use_tree, [&](auto tree_c) {
        constexpr bool k_tr = std::decay_t<decltype(tree_c)>::value;
        CUDA_CHECK(pdl_launch(s8tc_down_reduce_kernel<k_tr>, dim3(static_cast<unsigned>(n_tiles)),
                              dim3(128), 0, stream, policy.pdl, s.part_f32, m, shape.hidden,
                              shape.top_k, conv_w, conv_state, out_f32, conv_hist_f32,
                              active_tree_mask));
    });
}

template <ExpertFormat k_fmt>
void launch_up_s8tc_fmt(const uint16_t* x_bf16, int m, const int32_t* idx, const uint8_t* w,
                        bool split, bool softcap, bool evict_first, bool enable_pdl, int sms,
                        const Shape& shape, uint16_t* out_bf16, const float2* delta_gu,
                        const Workspace* ws, cudaStream_t stream) {
    const int n_row_tiles = split ? (shape.inter >> 4) : (shape.inter >> 3);
    const int max_tasks = m * shape.top_k * n_row_tiles;
    const int eff_sms = sms > 0 ? sms : 128;

    if (m == 1) {
        const std::size_t dyn_smem = static_cast<std::size_t>(shape.hidden >> 5) * 40u;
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
                                      dyn_smem, stream, enable_pdl, x_bf16, idx, w, shape.hidden,
                                      shape.inter, shape.top_k, out_bf16, delta_gu));
            },
            split, softcap, evict_first);
        return;
    }

    const bool can_persistent = (ws != nullptr) && (ws->scratch != nullptr) &&
                                (ws->scratch_bytes >= s8tc_decode_scratch_bytes(m, shape)) &&
                                ((shape.inter % 32) == 0) &&
                                (m * shape.top_k <= k_s8tc_max_slots);
    if (can_persistent) {
        const S8tcScratch s = bind_s8tc_scratch(*ws, m, shape);
        launch_prep_up(x_bf16, idx, m, shape.hidden, shape.top_k, s, false, enable_pdl, stream);
        launch_up_s8tc_persistent_fmt<k_fmt, false>(s, s.x_qs, s.x_ds, m, w, split, softcap,
                                                    evict_first, enable_pdl, sms, shape, out_bf16,
                                                    delta_gu, stream);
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
            const std::size_t dyn_smem = static_cast<std::size_t>(shape.hidden >> 5) * k_m_pad * 40u;
            constexpr auto k_fn = moe_up_s8tc_multi_kernel<k_fmt, k_sp, k_m4, k_sc, k_ev>;
            const int grid_x = std::min(max_tasks, eff_sms * 2);
            set_dynamic_smem_once(k_fn, dyn_smem, true);
            CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(grid_x)), dim3(512), dyn_smem,
                                  stream, enable_pdl, x_bf16, idx, w, m, shape.hidden, shape.inter,
                                  shape.top_k, out_bf16, delta_gu));
        },
        split, m <= 4, softcap, evict_first);
}

template <ExpertFormat k_fmt>
void launch_down_s8tc_fmt(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                          const uint8_t* w, const float* conv_w, float* conv_state, float* out_f32,
                          float* conv_hist_f32, const uint8_t* active_tree_mask,
                          const Workspace& ws, const LaunchPolicy& policy, bool use_tree,
                          const Shape& shape, cudaStream_t stream) {
    if (m == 1) {
        const int n_tiles = down_tiles(shape.hidden);
        const std::size_t split_u_bytes = decode_split_u_bytes(shape.hidden);
        const std::size_t cnt_need = static_cast<std::size_t>(n_tiles) * sizeof(uint32_t);
        const bool has_cnt = (ws.counters != nullptr) && (ws.counter_bytes >= cnt_need);
        const int eff_sms = policy.sms > 0 ? policy.sms : 128;
        const std::size_t dyn_smem = 8u * static_cast<std::size_t>(shape.inter >> 5) * 40u;
        const bool want_split_u = (shape.top_k > 8) && (n_tiles < eff_sms * 2);
        const bool split_u = want_split_u && has_cnt && (ws.scratch != nullptr) &&
                             (ws.scratch_bytes >= split_u_bytes);
        float* split_p = split_u ? static_cast<float*>(ws.scratch) : nullptr;
        for_bools(
            [&](auto split_c, auto evict_c) {
                constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                constexpr l2::Evict k_ev =
                    std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
                constexpr auto k_fn = moe_down_s8tc_m1_kernel<k_fmt, k_sp, k_ev>;
                if (dyn_smem > 0) set_dynamic_smem_once(k_fn, dyn_smem, true);
                CUDA_CHECK(pdl_launch(
                    k_fn, dim3(static_cast<unsigned>(n_tiles), k_sp ? 2u : 1u), dim3(256),
                    dyn_smem, stream, policy.pdl, act_bf16, idx, wts, w, shape.hidden, shape.inter,
                    shape.top_k, conv_w, conv_state, out_f32, conv_hist_f32, split_p, ws.counters));
            },
            split_u, policy.l2_evict_first);
        return;
    }

    const S8tcScratch s = bind_s8tc_scratch(ws, m, shape);
    const int total_blks = m * shape.top_k * (shape.inter >> 5);
    const unsigned qgrid = static_cast<unsigned>(std::max(1, (total_blks + 63) / 64));
    CUDA_CHECK(pdl_launch(s8tc_prep_down_kernel, dim3(qgrid), dim3(256), 0, stream, policy.pdl,
                          act_bf16, idx, m, shape.inter, shape.top_k, s.inter_qs, s.inter_ds,
                          s.wl));
    launch_down_s8tc_persistent_fmt<k_fmt>(s, m, wts, w, conv_w, conv_state, out_f32, conv_hist_f32,
                                           active_tree_mask, policy, use_tree, shape, stream);
}

}  // namespace

bool supports_fused_s8tc_decode(const Expert& expert, int m, const Shape& shape) noexcept {
    if (m <= 1 || m > k_max_decode_m) return false;
    if (shape.hidden <= 0 || shape.inter <= 0 || shape.experts <= 0 || shape.top_k <= 0) {
        return false;
    }
    if (m * shape.top_k > k_s8tc_max_slots || (shape.inter % 32) != 0) return false;
    if (expert.w13 == nullptr || expert.w2 == nullptr) return false;
    if (expert.w13_layout != ExpertLayout::s8tc_16x256 ||
        expert.w2_layout != ExpertLayout::s8tc_16x256) {
        return false;
    }
    return supports_moe_s8tc_gate_up(expert.w13_format, expert.gate_up, shape.inter, shape.hidden) &&
           supports_moe_s8tc(expert.w2_format, shape.hidden, shape.inter);
}

const float* up_down_s8tc_slots(const uint16_t* x_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, const Workspace& ws,
                                const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape,
                                const float2* delta_gu, const int32_t* x_q8_qs,
                                const float* x_q8_ds) {
    SEPPIA_CHECK(supports_fused_s8tc_decode(expert, m, shape),
                 "moe::up_down_s8tc_slots: unsupported format, layout, or shape");
    const bool has_x_q8 = (x_q8_qs != nullptr && x_q8_ds != nullptr);
    SEPPIA_CHECK((has_x_q8 || x_bf16 != nullptr) && idx != nullptr && wts != nullptr,
                 "moe::up_down_s8tc_slots: null argument");

    const S8tcScratch s = bind_s8tc_scratch(ws, m, shape);
    const auto* w13 = static_cast<const uint8_t*>(expert.w13);
    const auto* w2 = static_cast<const uint8_t*>(expert.w2);
    const bool split = expert.gate_up == GateUpLayout::split;
    const uint32_t* x_qs = has_x_q8 ? reinterpret_cast<const uint32_t*>(x_q8_qs) : s.x_qs;
    const float2* x_ds = has_x_q8 ? reinterpret_cast<const float2*>(x_q8_ds) : s.x_ds;

    launch_prep_up(x_bf16, idx, m, shape.hidden, shape.top_k, s, has_x_q8, policy.pdl, stream);
    dispatch_moe_s8tc_fmt(expert.w13_format, [&](auto fmt_tag) {
        launch_up_s8tc_persistent_fmt<std::decay_t<decltype(fmt_tag)>::value, true>(
            s, x_qs, x_ds, m, w13, split, shape.softcap_act, policy.l2_evict_first, policy.pdl,
            policy.sms, shape, nullptr, delta_gu, stream);
    });
    dispatch_moe_s8tc_fmt(expert.w2_format, [&](auto fmt_tag) {
        launch_down_s8tc_slots_fmt<std::decay_t<decltype(fmt_tag)>::value>(s, m, wts, w2, policy,
                                                                           shape, stream);
    });
    return s.part_f32;
}

void up_down_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                  float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
                  const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape,
                  const float2* delta_gu, const int32_t* x_q8_qs, const float* x_q8_ds) {
    SEPPIA_CHECK(out_f32 != nullptr, "moe::up_down_s8tc: null output");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::up_down_s8tc: conv_w and conv_state must both be null or both non-null");
    SEPPIA_CHECK(conv_w != nullptr || conv_hist_f32 == nullptr,
                 "moe::up_down_s8tc: conv_hist_f32 requires conv_w");
    const float* part_f32 = up_down_s8tc_slots(x_bf16, m, idx, wts, expert, ws, policy, stream,
                                               shape, delta_gu, x_q8_qs, x_q8_ds);
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree = use_tree ? tree_mask : nullptr;
    const int n_tiles = down_tiles(shape.hidden);
    dispatch_bool(use_tree, [&](auto tree_c) {
        constexpr bool k_tr = std::decay_t<decltype(tree_c)>::value;
        CUDA_CHECK(pdl_launch(s8tc_down_reduce_kernel<k_tr>, dim3(static_cast<unsigned>(n_tiles)),
                              dim3(128), 0, stream, policy.pdl, part_f32, m, shape.hidden,
                              shape.top_k, conv_w, conv_state, out_f32, conv_hist_f32,
                              active_tree));
    });
}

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
             const Shape& shape, const float2* delta_gu, const Workspace* ws) {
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
                policy.sms, shape, out_c, dg_c, ws, stream);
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
