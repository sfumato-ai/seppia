#include "core/perf.h"
#include "kernels/dense/gate_common.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace cg = cooperative_groups;

namespace seppia::kernels::dense {

namespace detail {
bool try_launch_gates_l2_fused(const Gates& args, int sms, bool use_pdl, bool use_l2, Stream stream);
}

namespace {

using namespace detail;

template <int Cl, weights::DenseFormat Fmt>
struct GateCfg {
    static constexpr int k_rpc = k_gate_rank / Cl;
    static constexpr int k_nw = 2 * k_rpc;
    static constexpr int k_nt = 32 * k_nw;
    static constexpr int k_cpc = k_h / Cl;
    static constexpr int k_row = k_gate_rank * gate::FmtTraits<Fmt>::k_elem_bytes;
    static constexpr int k_rs = k_row + 16;
    static constexpr int k_slice = k_cpc * k_rs;
    static constexpr int k_smem = 2 * k_slice;
    static constexpr int k_xmax = 4;
    static_assert(k_cpc <= k_nt && k_row % 16 == 0 && k_rpc == 4);
};

template <int Cl, int M, bool UseCluster, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(GateCfg<Cl, Fmt>::k_nt, (M <= 2) ? 2 : 1)
gates_fused_kernel(gate::Args a) {
    using C = GateCfg<Cl, Fmt>;
    using Traits = gate::FmtTraits<Fmt>;
    using Vec8 = typename Traits::Vec8;
    constexpr int k_dch = k_h / (8 * 32);
    constexpr int k_xpt = k_h / C::k_nt;
    constexpr int k_mq = (M + 3) / 4;
    constexpr int k_xg = M < C::k_xmax ? M : C::k_xmax;
    extern __shared__ __align__(16) uint8_t fg[];
    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ __align__(16) __nv_bfloat16 xs[M == 1 ? 2 : k_xg][2 * k_h];
    __shared__ __align__(16) float part[M][2][C::k_rpc];
    __shared__ __align__(16) float ssall[Cl][4 * k_mq];
    __shared__ float red[C::k_nw * 32], red2[C::k_nw * 32];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ __align__(8) uint64_t mbar[2];
#endif

    const int rank = static_cast<int>(blockIdx.x) % Cl;
    const int g = static_cast<int>(blockIdx.x) / Cl;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int rl = warp >> 1;
    const int half = warp & 1;
    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t mb_g = smem_addr(&mbar[0]);
    const uint32_t mb_s = smem_addr(&mbar[1]);
    if constexpr (UseCluster) {
        if (t == 0) {
            dsmem_mb_init(mb_g);
            dsmem_mb_init(mb_s);
            dsmem_fence_mb_init();
            dsmem_mb_expect(mb_g, 16u * Cl * M);
            dsmem_mb_expect(mb_s, 16u * Cl * k_mq);
        }
        cluster_arrive_relaxed();
    }
#endif

    const uint64_t wpol = l2::policy<Evict>();
    {
        const auto* fsrc = reinterpret_cast<const uint8_t*>(a.w_forget) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        const auto* gsrc = reinterpret_cast<const uint8_t*>(a.w_gain) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        constexpr int k_rch = C::k_row / 16;
        for (int k = t; k < C::k_cpc * k_rch; k += C::k_nt) {
            const int dst = (k / k_rch) * C::k_rs + (k % k_rch) * 16;
            l2::cp_async16<Evict>(fg + dst, fsrc + static_cast<std::size_t>(k) * 16, wpol);
            l2::cp_async16<Evict>(fg + C::k_slice + dst,
                                  gsrc + static_cast<std::size_t>(k) * 16, wpol);
        }
        cp_async_commit();
    }

    Vec8 wv[k_dch];
    {
        const std::size_t row_off =
            (static_cast<std::size_t>(g) * k_gate_rank + rank * C::k_rpc + rl) * 2 * k_h +
            half * k_h;
#pragma unroll
        for (int i = 0; i < k_dch; ++i) {
            wv[i] = Traits::template load8<Evict>(a.w_down, row_off + (i * 32 + lane) * 8, wpol);
        }
    }

    sync::pdl_wait_safe(a.zero_opaque);

#pragma unroll
    for (int m0 = 0; m0 < M; m0 += k_xg) {
        if (m0 > 0) __syncthreads();
        float xh[k_xg][k_xpt], xm[k_xg][k_xpt], ss[2 * k_xg];
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            float sh = 0.0f;
            float sm = 0.0f;
            if (m < M) {
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xh[j][k] = hg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    xm[j][k] = mg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    sh = fmaf(xh[j][k], xh[j][k], sh);
                    sm = fmaf(xm[j][k], xm[j][k], sm);
                }
            }
            ss[2 * j] = sh;
            ss[2 * j + 1] = sm;
        }
        block_sum_bcast<2 * k_xg, C::k_nw>(ss, red2);
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            if (m0 + j < M) {
                const float rh = rsqrtf(ss[2 * j] / k_h + k_eps);
                const float rm = rsqrtf(ss[2 * j + 1] / k_h + k_eps);
                __nv_bfloat16* xb = xs[j];
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xb[k * C::k_nt + t] = __float2bfloat16_rn(xh[j][k] * rh);
                    xb[k_h + k * C::k_nt + t] = __float2bfloat16_rn(xm[j][k] * rm);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            if (m < M) {
                const __nv_bfloat16* xb = xs[j];
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < k_dch; ++i) {
                    float wf[8], xf[8];
                    Traits::unpack8(wv[i], wf);
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(&xb[half * k_h + (i * 32 + lane) * 8]),
                                  xf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(wf[e], xf[e], acc);
                }
                acc = group_reduce_sum<32>(acc);
                if (lane == 0) part[m][half][rl] = acc;
            }
        }
    }
    __syncthreads();

    auto scale_down4 = [&](const float4& p0, const float4& p1) -> float4 {
        if constexpr (Fmt == weights::DenseFormat::bf16) {
            return make_float4(round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
                               round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
        } else {
            const float4 sc = ld_ro_weight_f32x4(reinterpret_cast<const float4*>(
                a.w_down_scales + static_cast<std::size_t>(g) * k_gate_rank + rank * C::k_rpc));
            constexpr float k_u = Traits::scale_unit();
            return make_float4(round_bf16((p0.x + p1.x) * (sc.x * k_u)),
                               round_bf16((p0.y + p1.y) * (sc.y * k_u)),
                               round_bf16((p0.z + p1.z) * (sc.z * k_u)),
                               round_bf16((p0.w + p1.w) * (sc.w * k_u)));
        }
    };

    if constexpr (UseCluster) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cluster_wait();
        if (t < M * Cl) {
            const int m = t % M;
            const int d = t / M;
            const float4 p0 = *reinterpret_cast<const float4*>(&part[m][0][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&part[m][1][0]);
            const float4 v = scale_down4(p0, p1);
            dsmem_st_async4(dsmem_remote(smem_addr(&gall[m][rank * C::k_rpc]), d), v,
                            dsmem_remote(mb_g, d));
        }
#endif
    } else {
        if (t < M) {
            const float4 p0 = *reinterpret_cast<const float4*>(&part[t][0][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&part[t][1][0]);
            float* dst = a.ws_down + (static_cast<std::size_t>(g) * M + t) * k_gate_rank + rank * C::k_rpc;
            *reinterpret_cast<float4*>(dst) = scale_down4(p0, p1);
        }
    }

    const int c = rank * C::k_cpc + t;
    const bool own = t < C::k_cpc;
    float hv[M], mv[M];
    float nw = 0.0f;
#pragma unroll
    for (int m = 0; m < M; ++m) hv[m] = mv[m] = 0.0f;
    if (own) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = hg[static_cast<std::size_t>(m) * k_h + c];
            mv[m] = mg[static_cast<std::size_t>(m) * k_h + c];
        }
        nw = a.norm_w[static_cast<std::size_t>(g) * k_h + c];
    }
    cp_async_wait_all();

    if constexpr (UseCluster) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        __syncthreads();
        dsmem_mb_wait(mb_g);
#endif
    } else {
        cg::this_grid().sync();
        const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
        for (int k = t; k < M * k_gate_rank; k += C::k_nt) {
            gall[k / k_gate_rank][k % k_gate_rank] = __ldcg(down_src + k);
        }
        __syncthreads();
    }

    float sq[M];
#pragma unroll
    for (int m = 0; m < M; ++m) sq[m] = 0.0f;
    if (own) {
        constexpr int k_epc = 8;
        const uint8_t* fr = fg + t * C::k_rs;
        const uint8_t* gr = fg + C::k_slice + t * C::k_rs;
        float df[M], dg[M];
#pragma unroll
        for (int m = 0; m < M; ++m) df[m] = dg[m] = 0.0f;
#pragma unroll 4
        for (int k = 0; k < k_gate_rank / k_epc; ++k) {
            const Vec8 uf = *reinterpret_cast<const Vec8*>(fr + k * static_cast<int>(sizeof(Vec8)));
            const Vec8 ug = *reinterpret_cast<const Vec8*>(gr + k * static_cast<int>(sizeof(Vec8)));
            float wf[k_epc], wg[k_epc];
            Traits::unpack8(uf, wf);
            Traits::unpack8(ug, wg);
#pragma unroll
            for (int m = 0; m < M; ++m) {
#pragma unroll
                for (int e = 0; e < k_epc; e += 4) {
                    const float4 gv = *reinterpret_cast<const float4*>(&gall[m][k * k_epc + e]);
                    df[m] = fmaf(wf[e], gv.x,
                                 fmaf(wf[e + 1], gv.y, fmaf(wf[e + 2], gv.z, fmaf(wf[e + 3], gv.w, df[m]))));
                    dg[m] = fmaf(wg[e], gv.x,
                                 fmaf(wg[e + 1], gv.y, fmaf(wg[e + 2], gv.z, fmaf(wg[e + 3], gv.w, dg[m]))));
                }
            }
        }
        const std::size_t srow = static_cast<std::size_t>(g) * k_h + c;
        const float sf = Traits::load_scale(a.w_forget_scales, srow);
        const float sg = Traits::load_scale(a.w_gain_scales, srow);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = (1.0f - tanhf(df[m] * sf)) * hv[m] + tanhf(dg[m] * sg) * mv[m];
            sq[m] = hv[m] * hv[m];
            if (a.out_f32) a.out_f32[(static_cast<std::size_t>(g) * M + m) * k_h + c] = hv[m];
        }
    }

    block_sum_bcast<M, C::k_nw>(sq, red);
    if constexpr (UseCluster) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (t < Cl) {
            float r[4 * k_mq] = {};
#pragma unroll
            for (int m = 0; m < M; ++m) r[m] = sq[m];
#pragma unroll
            for (int q = 0; q < k_mq; ++q) {
                dsmem_st_async4(dsmem_remote(smem_addr(&ssall[rank][4 * q]), t),
                                make_float4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]),
                                dsmem_remote(mb_s, t));
            }
        }
        dsmem_mb_wait(mb_s);
#endif
    } else {
        if (t == 0) {
            float* ss_dst = a.ws_ss + (static_cast<std::size_t>(g) * Cl + rank) * M;
#pragma unroll
            for (int m = 0; m < M; ++m) ss_dst[m] = sq[m];
        }
        cg::this_grid().sync();
        const float* ss_src = a.ws_ss + static_cast<std::size_t>(g) * Cl * M;
        if (t < Cl * M) ssall[t / M][t % M] = __ldcg(ss_src + t);
        __syncthreads();
    }

    sync::pdl_trigger_safe();
    if (own) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
#pragma unroll
            for (int d = 0; d < Cl; ++d) ss += ssall[d][m];
            a.out_bf16[(static_cast<std::size_t>(g) * M + m) * k_h + c] =
                __float2bfloat16_rn(hv[m] * rsqrtf(ss / k_h + k_eps) * nw);
        }
    }
}

template <int Cl, int M, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(GateCfg<Cl, Fmt>::k_nt, (M <= 2) ? 2 : 1)
gates_down_non_coop_kernel(gate::Args a) {
    using C = GateCfg<Cl, Fmt>;
    using Traits = gate::FmtTraits<Fmt>;
    using Vec8 = typename Traits::Vec8;
    constexpr int k_dch = k_h / (8 * 32);
    constexpr int k_xpt = k_h / C::k_nt;
    constexpr int k_xg = M < C::k_xmax ? M : C::k_xmax;
    __shared__ __align__(16) __nv_bfloat16 xs[M == 1 ? 2 : k_xg][2 * k_h];
    __shared__ __align__(16) float part[M][2][C::k_rpc];
    __shared__ float red2[C::k_nw * 32];

    const int rank = static_cast<int>(blockIdx.x) % Cl;
    const int g = static_cast<int>(blockIdx.x) / Cl;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int rl = warp >> 1;
    const int half = warp & 1;
    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

    const uint64_t wpol = l2::policy<Evict>();
    Vec8 wv[k_dch];
    {
        const std::size_t row_off =
            (static_cast<std::size_t>(g) * k_gate_rank + rank * C::k_rpc + rl) * 2 * k_h +
            half * k_h;
#pragma unroll
        for (int i = 0; i < k_dch; ++i) {
            wv[i] = Traits::template load8<Evict>(a.w_down, row_off + (i * 32 + lane) * 8, wpol);
        }
    }

    sync::pdl_wait_safe(a.zero_opaque);
    sync::pdl_trigger_safe();

#pragma unroll
    for (int m0 = 0; m0 < M; m0 += k_xg) {
        if (m0 > 0) __syncthreads();
        float xh[k_xg][k_xpt], xm[k_xg][k_xpt], ss[2 * k_xg];
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            float sh = 0.0f;
            float sm = 0.0f;
            if (m < M) {
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xh[j][k] = hg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    xm[j][k] = mg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    sh = fmaf(xh[j][k], xh[j][k], sh);
                    sm = fmaf(xm[j][k], xm[j][k], sm);
                }
            }
            ss[2 * j] = sh;
            ss[2 * j + 1] = sm;
        }
        block_sum_bcast<2 * k_xg, C::k_nw>(ss, red2);
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            if (m0 + j < M) {
                const float rh = rsqrtf(ss[2 * j] / k_h + k_eps);
                const float rm = rsqrtf(ss[2 * j + 1] / k_h + k_eps);
                __nv_bfloat16* xb = xs[j];
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xb[k * C::k_nt + t] = __float2bfloat16_rn(xh[j][k] * rh);
                    xb[k_h + k * C::k_nt + t] = __float2bfloat16_rn(xm[j][k] * rm);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            if (m < M) {
                const __nv_bfloat16* xb = xs[j];
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < k_dch; ++i) {
                    float wf[8], xf[8];
                    Traits::unpack8(wv[i], wf);
                    unpack_bf16x8(
                        *reinterpret_cast<const uint4*>(&xb[half * k_h + (i * 32 + lane) * 8]), xf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(wf[e], xf[e], acc);
                }
                acc = group_reduce_sum<32>(acc);
                if (lane == 0) part[m][half][rl] = acc;
            }
        }
    }
    __syncthreads();

    if (t < M) {
        const float4 p0 = *reinterpret_cast<const float4*>(&part[t][0][0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&part[t][1][0]);
        float4 v;
        if constexpr (Fmt == weights::DenseFormat::bf16) {
            v = make_float4(round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
                            round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
        } else {
            const float4 sc = ld_ro_weight_f32x4(reinterpret_cast<const float4*>(
                a.w_down_scales + static_cast<std::size_t>(g) * k_gate_rank + rank * C::k_rpc));
            constexpr float k_u = Traits::scale_unit();
            v = make_float4(round_bf16((p0.x + p1.x) * (sc.x * k_u)),
                            round_bf16((p0.y + p1.y) * (sc.y * k_u)),
                            round_bf16((p0.z + p1.z) * (sc.z * k_u)),
                            round_bf16((p0.w + p1.w) * (sc.w * k_u)));
        }
        float* dst =
            a.ws_down + (static_cast<std::size_t>(g) * M + t) * k_gate_rank + rank * C::k_rpc;
        *reinterpret_cast<float4*>(dst) = v;
    }
}

template <int M, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256, 1)
gates_apply_norm_non_coop_kernel(gate::Args a) {
    using Traits = gate::FmtTraits<Fmt>;
    using Vec8 = typename Traits::Vec8;
    constexpr int k_nt = 256;
    constexpr int k_nw = k_nt / 32;
    constexpr int k_cpt = k_h / k_nt;
    static_assert(k_h % k_nt == 0);

    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ float s_hv[k_h];
    __shared__ float red[k_nt];

    const int g = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;
    const uint64_t wpol = l2::policy<Evict>();

    sync::pdl_wait_safe(a.zero_opaque);
    sync::pdl_trigger_safe();

    const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
    for (int k = t; k < M * k_gate_rank; k += k_nt) {
        gall[k / k_gate_rank][k % k_gate_rank] = down_src[k];
    }
    __syncthreads();

#pragma unroll 1
    for (int m = 0; m < M; ++m) {
        float sq[1] = {0.0f};
#pragma unroll 1
        for (int j = 0; j < k_cpt; ++j) {
            const int c = j * k_nt + t;
            const std::size_t srow = static_cast<std::size_t>(g) * k_h + c;
            const std::size_t woff = srow * k_gate_rank;
            float df = 0.0f;
            float dg = 0.0f;
#pragma unroll 1
            for (int k = 0; k < k_gate_rank / 8; ++k) {
                const Vec8 uf = Traits::template load8<Evict>(a.w_forget, woff + k * 8, wpol);
                const Vec8 ug = Traits::template load8<Evict>(a.w_gain, woff + k * 8, wpol);
                float wf[8], wg[8];
                Traits::unpack8(uf, wf);
                Traits::unpack8(ug, wg);
#pragma unroll
                for (int e = 0; e < 8; e += 4) {
                    const float4 gv = *reinterpret_cast<const float4*>(&gall[m][k * 8 + e]);
                    df = fmaf(wf[e], gv.x,
                              fmaf(wf[e + 1], gv.y, fmaf(wf[e + 2], gv.z, fmaf(wf[e + 3], gv.w, df))));
                    dg = fmaf(wg[e], gv.x,
                              fmaf(wg[e + 1], gv.y, fmaf(wg[e + 2], gv.z, fmaf(wg[e + 3], gv.w, dg))));
                }
            }
            const float sf = Traits::load_scale(a.w_forget_scales, srow);
            const float sg = Traits::load_scale(a.w_gain_scales, srow);
            const std::size_t mc = static_cast<std::size_t>(m) * k_h + c;
            const float v = (1.0f - tanhf(df * sf)) * hg[mc] + tanhf(dg * sg) * mg[mc];
            s_hv[c] = v;
            sq[0] = fmaf(v, v, sq[0]);
            if (a.out_f32) a.out_f32[(static_cast<std::size_t>(g) * M + m) * k_h + c] = v;
        }
        block_sum_bcast<1, k_nw>(sq, red);
        const float rinv = rsqrtf(sq[0] / k_h + k_eps);
#pragma unroll 1
        for (int j = 0; j < k_cpt; ++j) {
            const int c = j * k_nt + t;
            const float nw = a.norm_w[static_cast<std::size_t>(g) * k_h + c];
            a.out_bf16[(static_cast<std::size_t>(g) * M + m) * k_h + c] =
                __float2bfloat16_rn(s_hv[c] * rinv * nw);
        }
        __syncthreads();
    }
}

template <int M, weights::DenseFormat Fmt>
void launch_gates_m_fmt(int num_gates, const gate::Args& a, gpu::GatesRouterPath mode,
                        bool has_coop_launch, int sms, bool use_pdl, bool use_l2, Stream stream) {
    using C = GateCfg<k_cl, Fmt>;
    const int grid_n = num_gates * k_cl;
    const dim3 grid(static_cast<unsigned>(grid_n));
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = decltype(ev_c)::value;
        if (mode == gpu::GatesRouterPath::cluster_reduce) {
            launch_dense(gates_fused_kernel<k_cl, M, true, k_ev, Fmt>, grid, C::k_nt, C::k_smem,
                         k_cl, false, use_pdl, stream, a);
            return;
        }
        auto coop_fn = gates_fused_kernel<k_cl, M, false, k_ev, Fmt>;
        if (has_coop_launch && fits_resident_grid(coop_fn, grid_n, C::k_nt, C::k_smem, sms)) {
            launch_dense(coop_fn, grid, C::k_nt, C::k_smem, 1, true, use_pdl, stream, a);
            return;
        }
        if (mode == gpu::GatesRouterPath::coop_grid) {
            perf::state().note("dense_gates_non_coop_fallback",
                               "dense::gates cooperative grid exceeds device occupancy");
        }
        launch_dense(gates_down_non_coop_kernel<k_cl, M, k_ev, Fmt>, grid, C::k_nt, 0, 1, false,
                     use_pdl, stream, a);
        launch_dense(gates_apply_norm_non_coop_kernel<M, k_ev, Fmt>,
                     dim3(static_cast<unsigned>(num_gates)), 256, 0, 1, false, use_pdl, stream, a);
    });
}

}  // namespace

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths, int max_m,
                               int experts) {
    (void)facts;
    (void)paths;
    SEPPIA_CHECK(max_m >= 1 && max_m <= k_max_batch_decode_m,
                 "dense::workspace_bytes: max_m must be in 1..32");
    SEPPIA_CHECK(experts > 0, "dense::workspace_bytes: experts must be positive");
    return WorkspaceBytes{dense_scratch_bytes(max_m, experts), dense_counter_bytes()};
}

void gates(const Gates& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.hidden == k_h, "dense::gates: requires hidden == 2304");
    SEPPIA_CHECK(args.num_gates >= 1 && args.num_gates <= k_max_gates &&
                     args.m >= 1 && args.m <= k_max_decode_m,
                 "dense::gates: num_gates in 1..3, m in 1..8");
    SEPPIA_CHECK(args.h && args.msg && args.w_down && args.w_forget && args.w_gain &&
                     args.norm_w && args.out_bf16,
                 "dense::gates: null argument");

    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const std::size_t need_scratch = gates_down_bytes(args.m) + gates_ss_bytes(args.m);
    if (mode != gpu::GatesRouterPath::cluster_reduce) {
        SEPPIA_CHECK(args.workspace.scratch != nullptr && args.workspace.scratch_bytes >= need_scratch,
                     "dense::gates: workspace.scratch too small");
    }

    const gate::Args a = gate::make_args(args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (mode == gpu::GatesRouterPath::non_coop && facts.has_coop_launch &&
        detail::try_launch_gates_l2_fused(args, facts.sms, use_pdl, use_l2, stream)) {
        return;
    }
    dispatch_m(args.m, "dense::gates: m must be in 1..8", [&](auto mc) {
        gate::dispatch_fmt(args.weight_format, [&](auto fmt_c) {
            launch_gates_m_fmt<decltype(mc)::value, decltype(fmt_c)::value>(
                args.num_gates, a, mode, facts.has_coop_launch, facts.sms, use_pdl, use_l2,
                stream);
        });
    });
}

}  // namespace seppia::kernels::dense
