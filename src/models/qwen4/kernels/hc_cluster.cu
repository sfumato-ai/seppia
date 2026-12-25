#include "models/qwen4/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/dense/fp8_a16.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

namespace fp8 = seppia::kernels::dense::fp8_a16;
namespace l2 = seppia::kernels::l2;

constexpr int k_fuse_hidden = k_hidden;
constexpr int k_fuse_streams = k_hc_count;
constexpr int k_fuse_width = k_fuse_hidden * k_fuse_streams;
constexpr int k_fuse_down_rows = k_hc_lowrank;
constexpr int k_fuse_values = 8;
constexpr int k_fuse_slice = 32 * k_fuse_values;
constexpr int k_fuse_warps = k_fuse_hidden / k_fuse_slice;
constexpr int k_fuse_threads = k_fuse_warps * 32;
static_assert(k_fuse_hidden == 2048 && k_fuse_streams == 4 && k_fuse_down_rows == 256);
static_assert(k_fuse_warps == 8 && k_fuse_threads == 256);

enum class InjectMode : uint8_t {
    none = 0,
    merged_fp8 = 1,
    separate_bf16 = 2,
    separate_fp8 = 3,
};

struct HcMix {
    using Epilogue = fp8::GatedMix;
    static Epilogue make(const __nv_bfloat16* xn, __nv_bfloat16* out, int group_dim,
                         uint16_t* taps, int num_taps, int tap_slot) {
        const bool want_tap = (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
        return Epilogue{
            .dst = reinterpret_cast<uint16_t*>(out),
            .xn = xn,
            .tap_out = want_tap ? taps : nullptr,
            .tap_row_elems = want_tap ? (static_cast<std::size_t>(num_taps) * group_dim) : 0u,
            .tap_col_offset = want_tap ? (static_cast<std::size_t>(tap_slot) * group_dim) : 0u,
            .group_dim = group_dim,
        };
    }
};

template <bool HasAdd, bool HasBias, bool DstIsF32>
struct HcWrite {
    using Epilogue = fp8::ScaledResidualAdd<HasAdd, HasBias, DstIsF32, k_hc_count>;
    static Epilogue make(const HcWriteSpec& spec, int rows) {
        return Epilogue{
            .dst = spec.hc_state,
            .stream_weights = spec.inject_w,
            .rows = rows,
            .stream_count = k_hc_count,
            .add_bf16 = spec.shared_out,
            .add_gate_logit = spec.shared_gate_logit,
            .add_gate_is_f32 = spec.shared_gate_is_f32,
            .bias_vec = spec.cvec_dir,
        };
    }
};

__device__ __forceinline__ void decode_e4m3x8(uint2 q, float (&w)[8]) {
    const float2 a = fp8::e4m3x2_word_to_f32x2(q.x, false);
    const float2 b = fp8::e4m3x2_word_to_f32x2(q.x, true);
    const float2 c = fp8::e4m3x2_word_to_f32x2(q.y, false);
    const float2 d = fp8::e4m3x2_word_to_f32x2(q.y, true);
    w[0] = a.x;
    w[1] = a.y;
    w[2] = b.x;
    w[3] = b.y;
    w[4] = c.x;
    w[5] = c.y;
    w[6] = d.x;
    w[7] = d.y;
}

__device__ __forceinline__ float dot8_bf16_u4(const float (&w)[8], const uint4& xb) {
    float a = 0.0f;
    a = fmaf(w[0], seppia::kernels::bf16_lo_to_f32(xb.x), a);
    a = fmaf(w[1], seppia::kernels::bf16_hi_to_f32(xb.x), a);
    a = fmaf(w[2], seppia::kernels::bf16_lo_to_f32(xb.y), a);
    a = fmaf(w[3], seppia::kernels::bf16_hi_to_f32(xb.y), a);
    a = fmaf(w[4], seppia::kernels::bf16_lo_to_f32(xb.z), a);
    a = fmaf(w[5], seppia::kernels::bf16_hi_to_f32(xb.z), a);
    a = fmaf(w[6], seppia::kernels::bf16_lo_to_f32(xb.w), a);
    a = fmaf(w[7], seppia::kernels::bf16_hi_to_f32(xb.w), a);
    return a;
}

__device__ __forceinline__ float lane_ss_bf16_u4(const uint4& xv) {
    const float f0 = seppia::kernels::bf16_lo_to_f32(xv.x);
    const float f1 = seppia::kernels::bf16_hi_to_f32(xv.x);
    const float f2 = seppia::kernels::bf16_lo_to_f32(xv.y);
    const float f3 = seppia::kernels::bf16_hi_to_f32(xv.y);
    const float f4 = seppia::kernels::bf16_lo_to_f32(xv.z);
    const float f5 = seppia::kernels::bf16_hi_to_f32(xv.z);
    const float f6 = seppia::kernels::bf16_lo_to_f32(xv.w);
    const float f7 = seppia::kernels::bf16_hi_to_f32(xv.w);
    return fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, f7 * f7)))))));
}

__device__ __forceinline__ uint4 norm_pack_bf16_u4(const uint4& xv, float rs, const float (&h)[8]) {
    using seppia::kernels::bf16_hi_to_f32;
    using seppia::kernels::bf16_lo_to_f32;
    using seppia::kernels::pack_bf16x2;
    return make_uint4(pack_bf16x2(bf16_lo_to_f32(xv.x) * rs * h[0], bf16_hi_to_f32(xv.x) * rs * h[1]),
                      pack_bf16x2(bf16_lo_to_f32(xv.y) * rs * h[2], bf16_hi_to_f32(xv.y) * rs * h[3]),
                      pack_bf16x2(bf16_lo_to_f32(xv.z) * rs * h[4], bf16_hi_to_f32(xv.z) * rs * h[5]),
                      pack_bf16x2(bf16_lo_to_f32(xv.w) * rs * h[6], bf16_hi_to_f32(xv.w) * rs * h[7]));
}

template <l2::Evict Evict>
__device__ __forceinline__ uint4 ld_hc_state_u4(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    if constexpr (l2::k_hinted<Evict>) {
        asm volatile("ld.global.ca.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    } else {
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr)
                     : "memory");
    }
    return r;
#else
    (void)pol;
    return *static_cast<const uint4*>(ptr);
#endif
}

template <InjectMode Mode, int Chunk, int FuseRows, l2::Evict Evict>
__global__ void __launch_bounds__(k_fuse_threads)
hc_norm_down_cluster_kernel(const __nv_bfloat16* __restrict__ hc_state, int tokens,
                            const float* __restrict__ hc_norm,
                            const void* __restrict__ inject_data,
                            const float* __restrict__ inject_scales,
                            const uint8_t* __restrict__ down_codes,
                            const float* __restrict__ down_scales, float eps,
                            __nv_bfloat16* __restrict__ xn_out, __nv_bfloat16* __restrict__ lo_out,
                            float* __restrict__ inject_out, uint32_t zero_opaque) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr bool k_has_inject = (Mode != InjectMode::none);
    constexpr int k_rows_all = FuseRows + (k_has_inject ? 1 : 0);
    constexpr int k_tok_pad = k_hc_norm_down_max_tokens + 1;
    constexpr int k_chunk_pad = (Chunk == 1) ? 1 : (Chunk + 1);
    static_assert(Chunk == 1 || Chunk == 2 || Chunk == 4);
    static_assert(FuseRows * k_hc_norm_down_max_tokens <= k_fuse_threads);

    uint32_t s_u32 = 0;
    asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(s_u32));
    const int s = static_cast<int>(s_u32);
    const int group = static_cast<int>(blockIdx.x) >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = warp * k_fuse_slice + lane * k_fuse_values;
    const int k0 = s * k_fuse_hidden + d0;
    const bool has_inject = k_has_inject && (group < k_fuse_streams);
    auto writes_xn_token = [&](int t) -> bool {
        return k_has_inject ? (group == 4 + (t & 3)) : (group == (t & 3));
    };

    __shared__ float s_ss[k_fuse_warps][k_tok_pad];
    __shared__ float s_part[k_fuse_warps][k_rows_all][k_chunk_pad];
    __shared__ float s_cta[k_fuse_streams][k_rows_all][k_tok_pad];

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    const uint64_t wpol = l2::policy<Evict>();
    const uint64_t xpol =
        (Evict != l2::Evict::none) ? l2::policy<l2::Evict::last>() : uint64_t{0};
    uint2 wq[FuseRows];
#pragma unroll
    for (int j = 0; j < FuseRows; ++j) {
        wq[j] = l2::ld_stream_u2_256b<Evict>(
            down_codes + static_cast<std::size_t>(group * FuseRows + j) * k_fuse_width + k0, wpol);
    }
    const float4 ha = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0));
    const float4 hb = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0 + 4));
    const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};

    uint4 iw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    uint2 iw_fp8 = make_uint2(0u, 0u);
    if constexpr (Mode == InjectMode::separate_bf16) {
        if (has_inject) {
            const auto* inj_bf = static_cast<const __nv_bfloat16*>(inject_data);
            iw_bf16 = l2::ld_ro_weight_u128(inj_bf + static_cast<std::size_t>(group) * k_fuse_width + k0);
        }
    } else if constexpr (Mode == InjectMode::merged_fp8) {
        if (has_inject) {
            iw_fp8 = l2::ld_stream_u2_256b<Evict>(
                down_codes + static_cast<std::size_t>(k_fuse_down_rows + group) * k_fuse_width + k0,
                wpol);
        }
    } else if constexpr (Mode == InjectMode::separate_fp8) {
        if (has_inject) {
            const auto* inj_fp8 = static_cast<const uint8_t*>(inject_data);
            iw_fp8 = l2::ld_stream_u2_256b<Evict>(
                inj_fp8 + static_cast<std::size_t>(group) * k_fuse_width + k0, wpol);
        }
    }

    const int epi_row = min(tid / tokens, FuseRows - 1);
    const float row_scale = (s == 0) ? l2::ld_ro_weight_f32(down_scales + group * FuseRows + epi_row) : 0.0f;
    float inj_scale = 1.0f;
    if constexpr (Mode == InjectMode::merged_fp8) {
        if (s == 0 && has_inject) inj_scale = l2::ld_ro_weight_f32(down_scales + k_fuse_down_rows + group);
    } else if constexpr (Mode == InjectMode::separate_fp8) {
        if (s == 0 && has_inject) inj_scale = l2::ld_ro_weight_f32(inject_scales + group);
    }

    seppia::kernels::pdl_wait_fenced(zero_opaque);

    const __nv_bfloat16* const xs = fp8::pdl_coherent(hc_state);
    auto load_x_u4 = [&](int t) -> uint4 {
        return ld_hc_state_u4<Evict>(
            xs + (static_cast<std::size_t>(t) * k_fuse_streams + s) * k_fuse_hidden + d0, xpol);
    };

    uint4 xv0[Chunk];
#pragma unroll
    for (int u = 0; u < Chunk; ++u) {
        xv0[u] = (u < tokens) ? load_x_u4(u) : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (Chunk == 1) {
        const float ss = seppia::kernels::warp_reduce_sum(lane_ss_bf16_u4(xv0[0]));
        if (lane == 0) s_ss[warp][0] = ss;
    } else if constexpr (Chunk == 2) {
        const float s2 = fp8::warp_sum2(lane_ss_bf16_u4(xv0[0]), lane_ss_bf16_u4(xv0[1]), lane);
        if ((lane & 15) == 0 && (lane >> 4) < tokens) s_ss[warp][lane >> 4] = s2;
    } else {
        const float s4 = fp8::warp_sum4(lane_ss_bf16_u4(xv0[0]), lane_ss_bf16_u4(xv0[1]),
                                        lane_ss_bf16_u4(xv0[2]), lane_ss_bf16_u4(xv0[3]), lane);
        if ((lane & 7) == 0 && (lane >> 3) < tokens) s_ss[warp][lane >> 3] = s4;
        for (int t = 4; t < tokens; ++t) {
            const float ss = seppia::kernels::warp_reduce_sum(lane_ss_bf16_u4(load_x_u4(t)));
            if (lane == 0) s_ss[warp][t] = ss;
        }
    }
    __syncthreads();

    for (int t0 = 0; t0 < tokens; t0 += Chunk) {
        const int nt = (Chunk == 1) ? 1 : min(Chunk, tokens - t0);
        uint4 xb[Chunk];
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            if (u >= nt) {
                xb[u] = make_uint4(0u, 0u, 0u, 0u);
                continue;
            }
            const int t = t0 + u;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < k_fuse_warps; ++w) sum += s_ss[w][t];
            const float rs = rsqrtf(sum / static_cast<float>(k_fuse_hidden) + eps);
            const uint4 raw_x = (t0 == 0) ? xv0[u] : load_x_u4(t);
            xb[u] = norm_pack_bf16_u4(raw_x, rs, h);
            if (writes_xn_token(t)) {
                *reinterpret_cast<uint4*>(xn_out + static_cast<std::size_t>(t) * k_fuse_width + k0) =
                    xb[u];
            }
        }

#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float wf[8];
            decode_e4m3x8(wq[j], wf);
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = (u < nt) ? dot8_bf16_u4(wf, xb[u]) : 0.0f;
            if constexpr (Chunk == 1) {
                const float r0 = seppia::kernels::warp_reduce_sum(a[0]);
                if (lane == 0) s_part[warp][j][0] = r0;
            } else if constexpr (Chunk == 2) {
                const float r2 = fp8::warp_sum2(a[0], a[1], lane);
                if ((lane & 15) == 0 && (lane >> 4) < nt) s_part[warp][j][lane >> 4] = r2;
            } else {
                const float r4 = fp8::warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][j][lane >> 3] = r4;
            }
        }

        if constexpr (k_has_inject) {
            if (has_inject) {
                float wf[8];
                if constexpr (Mode == InjectMode::separate_bf16) {
                    seppia::kernels::unpack_bf16x8(iw_bf16, wf);
                } else {
                    decode_e4m3x8(iw_fp8, wf);
                }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = (u < nt) ? dot8_bf16_u4(wf, xb[u]) : 0.0f;
                if constexpr (Chunk == 1) {
                    const float r0 = seppia::kernels::warp_reduce_sum(a[0]);
                    if (lane == 0) s_part[warp][FuseRows][0] = r0;
                } else if constexpr (Chunk == 2) {
                    const float r2 = fp8::warp_sum2(a[0], a[1], lane);
                    if ((lane & 15) == 0 && (lane >> 4) < nt) s_part[warp][FuseRows][lane >> 4] = r2;
                } else {
                    const float r4 = fp8::warp_sum4(a[0], a[1], a[2], a[3], lane);
                    if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][FuseRows][lane >> 3] = r4;
                }
            }
        }
        __syncthreads();

        if (t0 == 0) {
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        }
        const int rows_here = has_inject ? k_rows_all : FuseRows;
        if (tid < rows_here * nt) {
            const int j = (Chunk == 1) ? tid : (tid / nt);
            const int u = (Chunk == 1) ? 0 : (tid % nt);
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < k_fuse_warps; ++w) v += s_part[w][j][u];
            const uint32_t local_addr = seppia::kernels::smem_addr(&s_cta[s][j][t0 + u]);
            uint32_t remote_addr = 0;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote_addr) : "r"(local_addr));
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote_addr), "f"(v) : "memory");
        }
        if (t0 + Chunk < tokens) __syncthreads();
    }

    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (s != 0) return;

    if (tid < FuseRows * tokens) {
        const int j = tid / tokens;
        const int t = tid % tokens;
        const float v = ((s_cta[0][j][t] + s_cta[1][j][t]) + s_cta[2][j][t]) + s_cta[3][j][t];
        const int row = group * FuseRows + j;
        lo_out[static_cast<std::size_t>(t) * k_fuse_down_rows + row] =
            __float2bfloat16_rn(seppia::kernels::silu_f32((v * row_scale) * 0.25f));
    }
    if constexpr (k_has_inject) {
        if (has_inject && tid < tokens) {
            const float v = ((s_cta[0][FuseRows][tid] + s_cta[1][FuseRows][tid]) +
                             s_cta[2][FuseRows][tid]) +
                            s_cta[3][FuseRows][tid];
            inject_out[static_cast<std::size_t>(tid) * k_fuse_streams + group] =
                2.0f * seppia::kernels::sigmoid_f32((v * inj_scale) * 0.25f);
        }
    }
    __syncthreads();
    seppia::kernels::pdl_launch_dependents();
#else
    (void)hc_state;
    (void)tokens;
    (void)hc_norm;
    (void)inject_data;
    (void)inject_scales;
    (void)down_codes;
    (void)down_scales;
    (void)eps;
    (void)xn_out;
    (void)lo_out;
    (void)inject_out;
    (void)zero_opaque;
    __trap();
#endif
}

template <InjectMode Mode, int CtaRows, int CtaChunk, l2::Evict Evict>
__global__ void __launch_bounds__(k_fuse_threads)
hc_norm_down_cta_kernel(const __nv_bfloat16* __restrict__ hc_state, int tokens,
                        const float* __restrict__ hc_norm, const void* __restrict__ inject_data,
                        const float* __restrict__ inject_scales,
                        const uint8_t* __restrict__ down_codes,
                        const float* __restrict__ down_scales, float eps,
                        __nv_bfloat16* __restrict__ xn_out, __nv_bfloat16* __restrict__ lo_out,
                        float* __restrict__ inject_out, uint32_t zero_opaque) {
    constexpr bool k_has_inject = (Mode != InjectMode::none);
    static_assert(k_fuse_down_rows % CtaRows == 0);
    static_assert(CtaChunk == 1 || CtaChunk == 2 || CtaChunk == 4);

    const int group = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = warp * k_fuse_slice + lane * k_fuse_values;
    const bool owner = (group == 0);
    constexpr int k_rows_all = CtaRows + (k_has_inject ? k_fuse_streams : 0);

    __shared__ float s_ss[2][k_fuse_warps][CtaChunk];
    __shared__ float s_part[k_fuse_warps][k_rows_all][CtaChunk];

    const uint64_t wpol = l2::policy<Evict>();
    seppia::kernels::pdl_wait_fenced(zero_opaque);
    const __nv_bfloat16* const xs = fp8::pdl_coherent(hc_state);

    for (int t0 = 0; t0 < tokens; t0 += CtaChunk) {
        const int nt = (CtaChunk == 1) ? 1 : min(CtaChunk, tokens - t0);
        float acc[CtaRows][CtaChunk] = {};
        float iacc[k_fuse_streams][CtaChunk] = {};

#pragma unroll 1
        for (int s = 0; s < k_fuse_streams; ++s) {
            const int ss_buf = s & 1;
            const int k0 = s * k_fuse_hidden + d0;
            uint4 xv[CtaChunk];
            if constexpr (CtaChunk == 1) {
                xv[0] = *reinterpret_cast<const uint4*>(
                    xs + (static_cast<std::size_t>(t0) * k_fuse_streams + s) * k_fuse_hidden + d0);
                const float ws = seppia::kernels::warp_reduce_sum(lane_ss_bf16_u4(xv[0]));
                if (lane == 0) s_ss[ss_buf][warp][0] = ws;
            } else {
                float ss4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int u = 0; u < CtaChunk; ++u) {
                    if (u < nt) {
                        xv[u] = *reinterpret_cast<const uint4*>(
                            xs + (static_cast<std::size_t>(t0 + u) * k_fuse_streams + s) *
                                     k_fuse_hidden +
                            d0);
                        ss4[u] = lane_ss_bf16_u4(xv[u]);
                    } else {
                        xv[u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                const float s4 = fp8::warp_sum4(ss4[0], ss4[1], ss4[2], ss4[3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_ss[ss_buf][warp][lane >> 3] = s4;
            }
            __syncthreads();

            const float4 ha = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0));
            const float4 hb = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0 + 4));
            const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};

#pragma unroll
            for (int u = 0; u < CtaChunk; ++u) {
                if (CtaChunk == 1 || u < nt) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < k_fuse_warps; ++w) sum += s_ss[ss_buf][w][u];
                    const float rs = rsqrtf(sum / static_cast<float>(k_fuse_hidden) + eps);
                    xv[u] = norm_pack_bf16_u4(xv[u], rs, h);
                    if (owner) {
                        *reinterpret_cast<uint4*>(
                            xn_out + (static_cast<std::size_t>(t0 + u) * k_fuse_streams + s) *
                                         k_fuse_hidden +
                            d0) = xv[u];
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < CtaRows; ++j) {
                const uint2 wq = l2::ld_stream_u2_256b<Evict>(
                    down_codes + static_cast<std::size_t>(group * CtaRows + j) * k_fuse_width + k0,
                    wpol);
                float wf[8];
                decode_e4m3x8(wq, wf);
#pragma unroll
                for (int u = 0; u < CtaChunk; ++u) {
                    if (CtaChunk == 1 || u < nt) acc[j][u] += dot8_bf16_u4(wf, xv[u]);
                }
            }

            if constexpr (k_has_inject) {
                if (owner) {
#pragma unroll
                    for (int q = 0; q < k_fuse_streams; ++q) {
                        float wf[8];
                        if constexpr (Mode == InjectMode::separate_bf16) {
                            const auto* inj_bf = static_cast<const __nv_bfloat16*>(inject_data);
                            const uint4 iwq =
                                l2::ld_ro_weight_u128(inj_bf + static_cast<std::size_t>(q) * k_fuse_width + k0);
                            seppia::kernels::unpack_bf16x8(iwq, wf);
                        } else if constexpr (Mode == InjectMode::merged_fp8) {
                            const uint2 iwq = l2::ld_stream_u2_256b<Evict>(
                                down_codes +
                                    static_cast<std::size_t>(k_fuse_down_rows + q) * k_fuse_width +
                                    k0,
                                wpol);
                            decode_e4m3x8(iwq, wf);
                        } else {
                            const auto* inj_fp8 = static_cast<const uint8_t*>(inject_data);
                            const uint2 iwq = l2::ld_stream_u2_256b<Evict>(
                                inj_fp8 + static_cast<std::size_t>(q) * k_fuse_width + k0, wpol);
                            decode_e4m3x8(iwq, wf);
                        }
#pragma unroll
                        for (int u = 0; u < CtaChunk; ++u) {
                            if (CtaChunk == 1 || u < nt) iacc[q][u] += dot8_bf16_u4(wf, xv[u]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < CtaRows; ++j) {
            if constexpr (CtaChunk == 1) {
                const float r0 = seppia::kernels::warp_reduce_sum(acc[j][0]);
                if (lane == 0) s_part[warp][j][0] = r0;
            } else if constexpr (CtaChunk == 2) {
                const float r2 = fp8::warp_sum2(acc[j][0], acc[j][1], lane);
                if ((lane & 15) == 0 && (lane >> 4) < nt) s_part[warp][j][lane >> 4] = r2;
            } else {
                const float r4 = fp8::warp_sum4(acc[j][0], acc[j][1], acc[j][2], acc[j][3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][j][lane >> 3] = r4;
            }
        }
        if constexpr (k_has_inject) {
            if (owner) {
#pragma unroll
                for (int q = 0; q < k_fuse_streams; ++q) {
                    if constexpr (CtaChunk == 1) {
                        const float r0 = seppia::kernels::warp_reduce_sum(iacc[q][0]);
                        if (lane == 0) s_part[warp][CtaRows + q][0] = r0;
                    } else if constexpr (CtaChunk == 2) {
                        const float r2 = fp8::warp_sum2(iacc[q][0], iacc[q][1], lane);
                        if ((lane & 15) == 0 && (lane >> 4) < nt) {
                            s_part[warp][CtaRows + q][lane >> 4] = r2;
                        }
                    } else {
                        const float r4 = fp8::warp_sum4(iacc[q][0], iacc[q][1], iacc[q][2],
                                                        iacc[q][3], lane);
                        if ((lane & 7) == 0 && (lane >> 3) < nt) {
                            s_part[warp][CtaRows + q][lane >> 3] = r4;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tid < CtaRows * nt) {
            const int j = (CtaChunk == 1) ? tid : (tid / nt);
            const int u = (CtaChunk == 1) ? 0 : (tid % nt);
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < k_fuse_warps; ++w) v += s_part[w][j][u];
            const int row = group * CtaRows + j;
            const float rs_row = l2::ld_ro_weight_f32(down_scales + row);
            lo_out[static_cast<std::size_t>(t0 + u) * k_fuse_down_rows + row] =
                __float2bfloat16_rn(seppia::kernels::silu_f32((v * rs_row) * 0.25f));
        }
        if constexpr (k_has_inject) {
            if (owner && tid < k_fuse_streams * nt) {
                const int q = (CtaChunk == 1) ? tid : (tid / nt);
                const int u = (CtaChunk == 1) ? 0 : (tid % nt);
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < k_fuse_warps; ++w) v += s_part[w][CtaRows + q][u];
                float isc = 1.0f;
                if constexpr (Mode == InjectMode::merged_fp8) {
                    isc = l2::ld_ro_weight_f32(down_scales + k_fuse_down_rows + q);
                } else if constexpr (Mode == InjectMode::separate_fp8) {
                    isc = l2::ld_ro_weight_f32(inject_scales + q);
                }
                inject_out[static_cast<std::size_t>(t0 + u) * k_fuse_streams + q] =
                    2.0f * seppia::kernels::sigmoid_f32((v * isc) * 0.25f);
            }
        }
        if constexpr (CtaChunk > 1) {
            if (t0 + CtaChunk < tokens) __syncthreads();
        }
    }
    __syncthreads();
    seppia::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(128)
hc_apply_inject_inplace_kernel(float* __restrict__ inject_out, int total, float pre_scale) {
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    seppia::kernels::pdl_wait();
    if (idx < total) {
        float* const p = fp8::pdl_coherent(inject_out);
        p[idx] = 2.0f * seppia::kernels::sigmoid_f32(p[idx] * pre_scale);
    }
    seppia::kernels::pdl_launch_dependents();
}

template <InjectMode Mode, int Chunk, int FuseRows, l2::Evict Evict>
void launch_cluster(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                    const void* inject_data, const float* inject_scales, const uint8_t* down_codes,
                    const float* down_scales, float eps, __nv_bfloat16* xn_out,
                    __nv_bfloat16* lo_out, float* inject_out, bool use_pdl, cudaStream_t stream) {
    constexpr int k_clusters = k_fuse_down_rows / FuseRows;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(k_clusters * 4));
    cfg.blockDim = dim3(k_fuse_threads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {4, 1, 1};
    int nattrs = 1;
    if (use_pdl) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        nattrs = 2;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = nattrs;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, hc_norm_down_cluster_kernel<Mode, Chunk, FuseRows, Evict>,
                                  hc_state, tokens, hc_norm, inject_data, inject_scales, down_codes,
                                  down_scales, eps, xn_out, lo_out, inject_out, 0u));
}

template <InjectMode Mode, l2::Evict Evict>
void dispatch_cluster_mode(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                           const void* inject_data, const float* inject_scales,
                           const uint8_t* down_codes, const float* down_scales, float eps,
                           __nv_bfloat16* xn_out, __nv_bfloat16* lo_out, float* inject_out,
                           int sms, bool use_pdl, cudaStream_t stream) {
    const bool prefer_8 = (sms > 0 && k_fuse_down_rows > sms * 2);
    if (tokens == 1) {
        if (prefer_8) {
            launch_cluster<Mode, 1, 8, Evict>(hc_state, 1, hc_norm, inject_data, inject_scales,
                                              down_codes, down_scales, eps, xn_out, lo_out,
                                              inject_out, use_pdl, stream);
        } else {
            launch_cluster<Mode, 1, 4, Evict>(hc_state, 1, hc_norm, inject_data, inject_scales,
                                              down_codes, down_scales, eps, xn_out, lo_out,
                                              inject_out, use_pdl, stream);
        }
    } else if (tokens == 2) {
        if (prefer_8) {
            launch_cluster<Mode, 2, 8, Evict>(hc_state, 2, hc_norm, inject_data, inject_scales,
                                              down_codes, down_scales, eps, xn_out, lo_out,
                                              inject_out, use_pdl, stream);
        } else {
            launch_cluster<Mode, 2, 4, Evict>(hc_state, 2, hc_norm, inject_data, inject_scales,
                                              down_codes, down_scales, eps, xn_out, lo_out,
                                              inject_out, use_pdl, stream);
        }
    } else {
        launch_cluster<Mode, 4, 8, Evict>(hc_state, tokens, hc_norm, inject_data, inject_scales,
                                          down_codes, down_scales, eps, xn_out, lo_out, inject_out,
                                          use_pdl, stream);
    }
}

template <InjectMode Mode, l2::Evict Evict>
void dispatch_cta_mode(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                       const void* inject_data, const float* inject_scales,
                       const uint8_t* down_codes, const float* down_scales, float eps,
                       __nv_bfloat16* xn_out, __nv_bfloat16* lo_out, float* inject_out,
                       bool use_pdl, cudaStream_t stream) {
    if (tokens == 1) {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 2, 1, Evict>,
                                               dim3(k_fuse_down_rows / 2), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, 1, hc_norm, inject_data,
                                               inject_scales, down_codes, down_scales, eps, xn_out,
                                               lo_out, inject_out, 0u));
    } else if (tokens == 2) {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 2, 2, Evict>,
                                               dim3(k_fuse_down_rows / 2), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, 2, hc_norm, inject_data,
                                               inject_scales, down_codes, down_scales, eps, xn_out,
                                               lo_out, inject_out, 0u));
    } else if (tokens <= 8) {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 2, 4, Evict>,
                                               dim3(k_fuse_down_rows / 2), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, tokens, hc_norm,
                                               inject_data, inject_scales, down_codes, down_scales,
                                               eps, xn_out, lo_out, inject_out, 0u));
    } else {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 4, 4, Evict>,
                                               dim3(k_fuse_down_rows / 4), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, tokens, hc_norm,
                                               inject_data, inject_scales, down_codes, down_scales,
                                               eps, xn_out, lo_out, inject_out, 0u));
    }
}

template <InjectMode Mode>
void dispatch_fused_evict(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                          const void* inject_data, const float* inject_scales,
                          const uint8_t* down_codes, const float* down_scales, float eps,
                          __nv_bfloat16* xn_out, __nv_bfloat16* lo_out, float* inject_out,
                          int sms, bool use_clusters, bool use_pdl, bool use_l2,
                          cudaStream_t stream) {
    if (use_clusters) {
        if (use_l2) {
            dispatch_cluster_mode<Mode, l2::Evict::first>(hc_state, tokens, hc_norm, inject_data,
                                                          inject_scales, down_codes, down_scales,
                                                          eps, xn_out, lo_out, inject_out, sms,
                                                          use_pdl, stream);
        } else {
            dispatch_cluster_mode<Mode, l2::Evict::none>(hc_state, tokens, hc_norm, inject_data,
                                                         inject_scales, down_codes, down_scales,
                                                         eps, xn_out, lo_out, inject_out, sms,
                                                         use_pdl, stream);
        }
        return;
    }
    if (use_l2) {
        dispatch_cta_mode<Mode, l2::Evict::first>(hc_state, tokens, hc_norm, inject_data,
                                                  inject_scales, down_codes, down_scales, eps,
                                                  xn_out, lo_out, inject_out, use_pdl, stream);
    } else {
        dispatch_cta_mode<Mode, l2::Evict::none>(hc_state, tokens, hc_norm, inject_data,
                                                 inject_scales, down_codes, down_scales, eps,
                                                 xn_out, lo_out, inject_out, use_pdl, stream);
    }
}

template <bool HasAdd, bool HasBias, bool DstIsF32>
void launch_hc_write_impl(const __nv_bfloat16* x_bf16, int tokens, const weights::Dense& w_proj,
                          const HcWriteSpec& spec, const kernels::dense::Fp8A16Workspace& ws,
                          const gpu::Facts& facts, const gpu::Paths& paths, cudaStream_t stream) {
    const fp8::WeightView wv{
        .w0 = static_cast<const uint8_t*>(w_proj.data),
        .s0 = static_cast<const float*>(w_proj.scales),
        .w1 = nullptr,
        .s1 = nullptr,
        .row_map = w_proj.row_map,
        .rows = w_proj.rows,
        .cols = w_proj.cols,
    };
    if (tokens > kernels::dense::k_fp8_a16_max_m) {
        fp8::note_fallback_once("hc_write_m_gt_32_chunked");
    }
    for (int off = 0; off < tokens; off += kernels::dense::k_fp8_a16_max_m) {
        const int cur = std::min(kernels::dense::k_fp8_a16_max_m, tokens - off);
        HcWriteSpec slice = spec;
        const std::size_t state_stride =
            static_cast<std::size_t>(k_hc_count) * static_cast<std::size_t>(w_proj.rows);
        slice.hc_state =
            spec.hc_state_is_f32
                ? static_cast<void*>(static_cast<float*>(spec.hc_state) +
                                     static_cast<std::size_t>(off) * state_stride)
                : static_cast<void*>(static_cast<uint16_t*>(spec.hc_state) +
                                     static_cast<std::size_t>(off) * state_stride);
        slice.inject_w = spec.inject_w + static_cast<std::size_t>(off) * k_hc_count;
        if constexpr (HasAdd) {
            slice.shared_out = spec.shared_out + static_cast<std::size_t>(off) * w_proj.rows;
            slice.shared_gate_logit =
                spec.shared_gate_is_f32
                    ? static_cast<const void*>(static_cast<const float*>(spec.shared_gate_logit) +
                                               off)
                    : static_cast<const void*>(
                          static_cast<const uint16_t*>(spec.shared_gate_logit) + off);
        }
        auto epi = HcWrite<HasAdd, HasBias, DstIsF32>::make(slice, w_proj.rows);
        fp8::launch_epilogue(x_bf16 + static_cast<std::size_t>(off) * w_proj.cols, cur, wv,
                             w_proj.rows, epi, ws, facts, paths, stream);
    }
}

constexpr int k_um_bm = 128;
constexpr int k_um_bd = 32;
constexpr int k_um_bn = k_fuse_streams * k_um_bd;
constexpr int k_um_bk_u16 = 32;
constexpr int k_um_st = 3;
constexpr int k_um_smem_bytes = k_um_st * (k_um_bm + k_um_bn) * k_um_bk_u16 * 2;
constexpr int k_um_kt_q = (k_fuse_down_rows / 2) / k_um_bk_u16;
constexpr int k_um_kt_bf16 = k_fuse_down_rows / k_um_bk_u16;
static_assert(k_fuse_hidden % k_um_bd == 0);
static_assert((k_fuse_down_rows / 2) % k_um_bk_u16 == 0 && k_um_kt_q >= k_um_st - 1);
static_assert(k_fuse_down_rows % k_um_bk_u16 == 0 && k_um_kt_bf16 >= k_um_st - 1);

enum class HcUpMode : uint8_t {
    fp8 = 0,
    int8_sm = 1,
};

enum class HcReadWrite : uint8_t {
    read_only = 0,
    write_block = 1,
    write_moe_combine = 2,
};

enum class HcReadInj : uint8_t {
    none = 0,
    bf16 = 1,
    fp8 = 2,
    int8_sm = 3,
};

// Swizzles 4 16B chunks per 64B tile row by ((row >> 1) & 3) for conflict-free ldmatrix.x4.
__device__ __forceinline__ int um_at(int row, int chunk) {
    return row * k_um_bk_u16 + ((chunk ^ ((row >> 1) & 3)) << 3);
}

// Maps MMA column order so each lane's two 8-col tiles (db=0,1) hold 4 contiguous output columns d..d+3.
__device__ __forceinline__ int um_col(int g) {
    const int s = g & 15;
    const int db = s >> 3;
    const int c = s & 7;
    return (g & 16) + 4 * (c >> 1) + 2 * db + (c & 1);
}

[[maybe_unused]] __device__ __forceinline__ void hc_mma_m16n8k32_e4m3(float (&d)[4],
                                                                      const uint32_t (&a)[4],
                                                                      uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    __trap();
#endif
}

template <bool IsFp8, bool MergedInject>
__global__ void __launch_bounds__(256)
hc_silu_div_quant_kernel(const __nv_bfloat16* __restrict__ raw_lo, int src_stride,
                         uint8_t* __restrict__ lq_out, float* __restrict__ ls_out,
                         float* __restrict__ inject_out, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 8 + warp;
    if (t >= tokens) return;

    const std::size_t src_row = static_cast<std::size_t>(t) * static_cast<std::size_t>(src_stride);
    constexpr int k_per = k_fuse_down_rows / 32;
    float v[k_per];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < k_per; ++i) {
        const float x = __bfloat162float(raw_lo[src_row + i * 32 + lane]) * 0.25f;
        const float y = seppia::kernels::silu_f32(x);
        v[i] = y;
        amax = fmaxf(amax, fabsf(y));
    }
    amax = seppia::kernels::warp_reduce_max(amax);

    const std::size_t dst_row = static_cast<std::size_t>(t) * k_fuse_down_rows;
    const bool valid = (amax > 1e-30f) && isfinite(amax);
    if constexpr (IsFp8) {
        const float scale = valid ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = valid ? (448.0f / amax) : 0.0f;
#pragma unroll
        for (int i = 0; i < k_per; ++i) {
            lq_out[dst_row + i * 32 + lane] = seppia::kernels::fp8x::f32_to_e4m3(v[i] * inv);
        }
        if (lane == 0) ls_out[t] = scale;
    } else {
        const float scale = valid ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = valid ? (127.0f / amax) : 0.0f;
#pragma unroll
        for (int i = 0; i < k_per; ++i) {
            lq_out[dst_row + i * 32 + lane] =
                static_cast<uint8_t>(seppia::kernels::f32_to_i8_byte(v[i], inv));
        }
        if (lane == 0) ls_out[t] = scale;
    }

    if constexpr (MergedInject) {
        if (inject_out != nullptr && lane < k_fuse_streams) {
            const float r = __bfloat162float(raw_lo[src_row + k_fuse_down_rows + lane]) * 0.25f;
            inject_out[static_cast<std::size_t>(t) * k_fuse_streams + lane] =
                2.0f * seppia::kernels::sigmoid_f32(r);
        }
    }
}

template <HcUpMode Mode>
__global__ void __launch_bounds__(256, 2)
hc_up_pre_mix_q_kernel(const uint8_t* __restrict__ lq, const float* __restrict__ ls,
                       const uint8_t* __restrict__ wq, const float* __restrict__ ws,
                       const __nv_bfloat16* __restrict__ hc_state, const float* __restrict__ rs,
                       const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ mixed,
                       int tokens, uint16_t* __restrict__ taps, int num_taps, int tap_slot) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
    if constexpr (Mode == HcUpMode::fp8) {
        (void)lq;
        (void)ls;
        (void)wq;
        (void)ws;
        (void)hc_state;
        (void)rs;
        (void)norm_w;
        (void)mixed;
        (void)tokens;
        (void)taps;
        (void)num_taps;
        (void)tap_slot;
        __trap();
    } else
#endif
    {
    extern __shared__ uint4 um_smem_raw[];
    auto* um_smem = reinterpret_cast<uint16_t*>(um_smem_raw);
    constexpr int k_rw = k_fuse_down_rows / 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 3;
    const int wn = warp >> 2;
    const int t0 = static_cast<int>(blockIdx.y) * k_um_bm;
    const int d0 = static_cast<int>(blockIdx.x) * k_um_bd;
    const auto* a16 = reinterpret_cast<const uint16_t*>(lq);
    const auto* w16 = reinterpret_cast<const uint16_t*>(wq);
    uint16_t* as = um_smem;
    uint16_t* bs = um_smem + k_um_st * k_um_bm * k_um_bk_u16;

    auto load_stage = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const bool ok = (t0 + row) < tokens;
            const std::size_t row_off =
                ok ? (static_cast<std::size_t>(t0 + row) * k_rw) : std::size_t{0};
            seppia::kernels::cp_async16(
                as + st * k_um_bm * k_um_bk_u16 + um_at(row, ch),
                a16 + row_off + kt * k_um_bk_u16 + ch * 8, ok ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const std::size_t wr = static_cast<std::size_t>(row / k_um_bd) * k_fuse_hidden +
                                   static_cast<std::size_t>(d0 + um_col(row % k_um_bd));
            seppia::kernels::cp_async16(
                bs + st * k_um_bn * k_um_bk_u16 + um_at(row, ch),
                w16 + wr * k_rw + kt * k_um_bk_u16 + ch * 8, 16);
        }
        seppia::kernels::cp_async_commit();
    };

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int t = t0 + (id >> 2);
        if (t < tokens) {
            const auto* rp = hc_state + static_cast<std::size_t>(t) * k_fuse_width +
                             static_cast<std::size_t>(id & 3) * k_fuse_hidden + d0;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(rp));
        }
    }

    using Acc = std::conditional_t<Mode == HcUpMode::fp8, float, int32_t>;
    Acc acc[2][k_fuse_streams][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int c = 0; c < k_fuse_streams; ++c) {
#pragma unroll
            for (int db = 0; db < 2; ++db) {
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = Acc{0};
            }
        }
    }

#pragma unroll
    for (int s = 0; s < k_um_st - 1; ++s) load_stage(s, s);

#pragma unroll 1
    for (int kt = 0; kt < k_um_kt_q; ++kt) {
        seppia::kernels::cp_async_wait<k_um_st - 2>();
        __syncthreads();
        if (kt + k_um_st - 1 < k_um_kt_q) {
            load_stage((kt + k_um_st - 1) % k_um_st, kt + k_um_st - 1);
        } else {
            seppia::kernels::cp_async_commit();
        }
        const uint16_t* a_s = as + (kt % k_um_st) * k_um_bm * k_um_bk_u16;
        const uint16_t* b_s = bs + (kt % k_um_st) * k_um_bn * k_um_bk_u16;
#pragma unroll
        for (int kk = 0; kk < k_um_bk_u16 / 16; ++kk) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                seppia::kernels::ldmatrix_x4(
                    a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            }
#pragma unroll
            for (int c = 0; c < k_fuse_streams; ++c) {
                uint32_t b[4];
                seppia::kernels::ldmatrix_x4(
                    b, b_s + um_at(c * k_um_bd + wn * 16 + (lane & 7) + ((lane >> 4) << 3),
                                   kk * 2 + ((lane >> 3) & 1)));
                if constexpr (Mode == HcUpMode::int8_sm) {
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        b[bi] = seppia::kernels::i8_sm_word_to_i8x4(b[bi]);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int db = 0; db < 2; ++db) {
                        if constexpr (Mode == HcUpMode::fp8) {
                            hc_mma_m16n8k32_e4m3(acc[mt][c][db], a[mt], b[db * 2], b[db * 2 + 1]);
                        } else {
                            seppia::kernels::mma_m16n8k32_s8(acc[mt][c][db], a[mt], b[db * 2],
                                                             b[db * 2 + 1]);
                        }
                    }
                }
            }
        }
    }

    const int g = lane >> 2;
    const int q = lane & 3;
    const int d = d0 + wn * 16 + 4 * q;
    const auto* r_u16 = reinterpret_cast<const uint16_t*>(hc_state);
    auto* m_u16 = reinterpret_cast<uint16_t*>(mixed);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= tokens) continue;
            const float sa = ls[t];
            const float4 r4 = *reinterpret_cast<const float4*>(
                rs + static_cast<std::size_t>(t) * k_fuse_streams);
            const float rsc[k_fuse_streams] = {r4.x, r4.y, r4.z, r4.w};
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < k_fuse_streams; ++c) {
                const std::size_t col_off = static_cast<std::size_t>(c) * k_fuse_hidden + d;
                const uint2 ru = *reinterpret_cast<const uint2*>(
                    r_u16 + static_cast<std::size_t>(t) * k_fuse_width + col_off);
                const float4 wv = l2::ld_ro_weight_f32x4(
                    reinterpret_cast<const float4*>(norm_w + col_off));
                const float4 sw = l2::ld_ro_weight_f32x4(
                    reinterpret_cast<const float4*>(ws + col_off));
                const float rv4[4] = {
                    seppia::kernels::bf16_lo_to_f32(ru.x), seppia::kernels::bf16_hi_to_f32(ru.x),
                    seppia::kernels::bf16_lo_to_f32(ru.y), seppia::kernels::bf16_hi_to_f32(ru.y),
                };
                const float wv4[4] = {wv.x, wv.y, wv.z, wv.w};
                const float sw4[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gj = static_cast<float>(acc[mt][c][j >> 1][rh * 2 + (j & 1)]) *
                                     sa * sw4[j];
                    const float xj = rv4[j] * rsc[c] * wv4[j];
                    s4[j] = fmaf(xj, seppia::kernels::sigmoid_f32(gj), s4[j]);
                }
            }
            const uint2 packed = make_uint2(
                seppia::kernels::pack_bf16x2(s4[0] * 0.25f, s4[1] * 0.25f),
                seppia::kernels::pack_bf16x2(s4[2] * 0.25f, s4[3] * 0.25f));
            const std::size_t out_off = static_cast<std::size_t>(t) * k_fuse_hidden + d;
            *reinterpret_cast<uint2*>(m_u16 + out_off) = packed;
            if (taps != nullptr) {
                const std::size_t tap_off =
                    (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
                     static_cast<std::size_t>(tap_slot)) *
                        k_fuse_hidden +
                    static_cast<std::size_t>(d);
                *reinterpret_cast<uint2*>(taps + tap_off) = packed;
            }
        }
    }
    }
}

__global__ void __launch_bounds__(256, 2)
hc_up_pre_mix_bf16_kernel(const __nv_bfloat16* __restrict__ lo,
                          const __nv_bfloat16* __restrict__ w_up,
                          const __nv_bfloat16* __restrict__ hc_state, const float* __restrict__ rs,
                          const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ mixed,
                          int tokens, uint16_t* __restrict__ taps, int num_taps, int tap_slot) {
    extern __shared__ uint4 um_smem_raw[];
    auto* um_smem = reinterpret_cast<uint16_t*>(um_smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 3;
    const int wn = warp >> 2;
    const int t0 = static_cast<int>(blockIdx.y) * k_um_bm;
    const int d0 = static_cast<int>(blockIdx.x) * k_um_bd;
    const auto* a16 = reinterpret_cast<const uint16_t*>(lo);
    const auto* w16 = reinterpret_cast<const uint16_t*>(w_up);
    uint16_t* as = um_smem;
    uint16_t* bs = um_smem + k_um_st * k_um_bm * k_um_bk_u16;

    auto load_stage = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const bool ok = (t0 + row) < tokens;
            const std::size_t row_off =
                ok ? (static_cast<std::size_t>(t0 + row) * k_fuse_down_rows) : std::size_t{0};
            seppia::kernels::cp_async16(
                as + st * k_um_bm * k_um_bk_u16 + um_at(row, ch),
                a16 + row_off + kt * k_um_bk_u16 + ch * 8, ok ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const std::size_t wr = static_cast<std::size_t>(row / k_um_bd) * k_fuse_hidden +
                                   static_cast<std::size_t>(d0 + um_col(row % k_um_bd));
            seppia::kernels::cp_async16(
                bs + st * k_um_bn * k_um_bk_u16 + um_at(row, ch),
                w16 + wr * k_fuse_down_rows + kt * k_um_bk_u16 + ch * 8, 16);
        }
        seppia::kernels::cp_async_commit();
    };

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int t = t0 + (id >> 2);
        if (t < tokens) {
            const auto* rp = hc_state + static_cast<std::size_t>(t) * k_fuse_width +
                             static_cast<std::size_t>(id & 3) * k_fuse_hidden + d0;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(rp));
        }
    }

    float acc[2][k_fuse_streams][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int c = 0; c < k_fuse_streams; ++c) {
#pragma unroll
            for (int db = 0; db < 2; ++db) {
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0.0f;
            }
        }
    }

#pragma unroll
    for (int s = 0; s < k_um_st - 1; ++s) load_stage(s, s);

#pragma unroll 1
    for (int kt = 0; kt < k_um_kt_bf16; ++kt) {
        seppia::kernels::cp_async_wait<k_um_st - 2>();
        __syncthreads();
        if (kt + k_um_st - 1 < k_um_kt_bf16) {
            load_stage((kt + k_um_st - 1) % k_um_st, kt + k_um_st - 1);
        } else {
            seppia::kernels::cp_async_commit();
        }
        const uint16_t* a_s = as + (kt % k_um_st) * k_um_bm * k_um_bk_u16;
        const uint16_t* b_s = bs + (kt % k_um_st) * k_um_bn * k_um_bk_u16;
#pragma unroll
        for (int kk = 0; kk < k_um_bk_u16 / 16; ++kk) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                seppia::kernels::ldmatrix_x4(
                    a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            }
#pragma unroll
            for (int c = 0; c < k_fuse_streams; ++c) {
                uint32_t b[4];
                seppia::kernels::ldmatrix_x4(
                    b, b_s + um_at(c * k_um_bd + wn * 16 + (lane & 7) + ((lane >> 4) << 3),
                                   kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int db = 0; db < 2; ++db) {
                        seppia::kernels::mma_m16n8k16_bf16(acc[mt][c][db], a[mt], b[db * 2],
                                                           b[db * 2 + 1]);
                    }
                }
            }
        }
    }

    const int g = lane >> 2;
    const int q = lane & 3;
    const int d = d0 + wn * 16 + 4 * q;
    const auto* r_u16 = reinterpret_cast<const uint16_t*>(hc_state);
    auto* m_u16 = reinterpret_cast<uint16_t*>(mixed);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= tokens) continue;
            const float4 r4 = *reinterpret_cast<const float4*>(
                rs + static_cast<std::size_t>(t) * k_fuse_streams);
            const float rsc[k_fuse_streams] = {r4.x, r4.y, r4.z, r4.w};
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < k_fuse_streams; ++c) {
                const std::size_t col_off = static_cast<std::size_t>(c) * k_fuse_hidden + d;
                const uint2 ru = *reinterpret_cast<const uint2*>(
                    r_u16 + static_cast<std::size_t>(t) * k_fuse_width + col_off);
                const float4 wv = l2::ld_ro_weight_f32x4(
                    reinterpret_cast<const float4*>(norm_w + col_off));
                const float rv4[4] = {
                    seppia::kernels::bf16_lo_to_f32(ru.x), seppia::kernels::bf16_hi_to_f32(ru.x),
                    seppia::kernels::bf16_lo_to_f32(ru.y), seppia::kernels::bf16_hi_to_f32(ru.y),
                };
                const float wv4[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gj = acc[mt][c][j >> 1][rh * 2 + (j & 1)];
                    const float xj = rv4[j] * rsc[c] * wv4[j];
                    s4[j] = fmaf(xj, seppia::kernels::sigmoid_f32(gj), s4[j]);
                }
            }
            const uint2 packed = make_uint2(
                seppia::kernels::pack_bf16x2(s4[0] * 0.25f, s4[1] * 0.25f),
                seppia::kernels::pack_bf16x2(s4[2] * 0.25f, s4[3] * 0.25f));
            const std::size_t out_off = static_cast<std::size_t>(t) * k_fuse_hidden + d;
            *reinterpret_cast<uint2*>(m_u16 + out_off) = packed;
            if (taps != nullptr) {
                const std::size_t tap_off =
                    (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
                     static_cast<std::size_t>(tap_slot)) *
                        k_fuse_hidden +
                    static_cast<std::size_t>(d);
                *reinterpret_cast<uint2*>(taps + tap_off) = packed;
            }
        }
    }
}

__device__ __forceinline__ void decode_i8_sm_x8(uint2 q, float (&w)[8]) {
    const uint32_t lo0 = seppia::kernels::i8_sm_lo_to_bf16x2(q.x);
    const uint32_t hi0 = seppia::kernels::i8_sm_hi_to_bf16x2(q.x);
    const uint32_t lo1 = seppia::kernels::i8_sm_lo_to_bf16x2(q.y);
    const uint32_t hi1 = seppia::kernels::i8_sm_hi_to_bf16x2(q.y);
    w[0] = seppia::kernels::bf16_lo_to_f32(lo0);
    w[1] = seppia::kernels::bf16_hi_to_f32(lo0);
    w[2] = seppia::kernels::bf16_lo_to_f32(hi0);
    w[3] = seppia::kernels::bf16_hi_to_f32(hi0);
    w[4] = seppia::kernels::bf16_lo_to_f32(lo1);
    w[5] = seppia::kernels::bf16_hi_to_f32(lo1);
    w[6] = seppia::kernels::bf16_lo_to_f32(hi1);
    w[7] = seppia::kernels::bf16_hi_to_f32(hi1);
}

template <HcReadWrite WriteMode, HcPrefillQuant QuantMode, bool HasInj>
__global__ void __launch_bounds__(1024, 1)
hc_read_prefill_kernel(uint16_t* __restrict__ hc_state,
                       const uint16_t* __restrict__ hc_state_ro,
                       const uint16_t* __restrict__ block_bf16,
                       const uint16_t* __restrict__ moe_down, const float* __restrict__ moe_wts,
                       int moe_top_k, const uint16_t* __restrict__ shared_out,
                       const __nv_bfloat16* __restrict__ shared_gate_logit,
                       const float* __restrict__ inject_in, const float* __restrict__ cvec_dir,
                       const float* __restrict__ next_norm_w, const void* __restrict__ next_inj_w,
                       const float* __restrict__ next_inj_scales, HcReadInj inj_kind, float eps,
                       float* __restrict__ rs_out, uint16_t* __restrict__ xn_bf16_out,
                       uint8_t* __restrict__ xq_out, float* __restrict__ xs_out,
                       float* __restrict__ next_inject_out) {
    constexpr bool k_write = (WriteMode != HcReadWrite::read_only);
    constexpr bool k_comb = (WriteMode == HcReadWrite::write_moe_combine);

    __shared__ float sh_ss[32];
    __shared__ float sh_m[QuantMode != HcPrefillQuant::none ? 32 : 1];
    __shared__ float sh_d[HasInj ? k_fuse_streams : 1][HasInj ? 32 : 1];
    __shared__ __align__(16) float sh_bo[k_comb ? k_fuse_hidden : 1];

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 8;
    const int gt = tid & 255;
    const int lane = tid & 31;
    const int wg = tid >> 5;
    const std::size_t row = static_cast<std::size_t>(t) * k_fuse_streams + c;
    uint16_t* const r_dst = k_write ? (hc_state + row * k_fuse_hidden) : nullptr;
    const uint16_t* const r_src =
        (k_write ? static_cast<const uint16_t*>(hc_state) : hc_state_ro) + row * k_fuse_hidden;

    const uint4 ur = *reinterpret_cast<const uint4*>(r_src + gt * 8);

    if constexpr (k_comb) {
        const float gsh =
            (shared_out != nullptr && shared_gate_logit != nullptr)
                ? seppia::kernels::sigmoid_f32(__bfloat162float(__ldg(shared_gate_logit + t)))
                : 0.0f;
        const int d2 = tid;
        float s0 = 0.0f;
        float s1 = 0.0f;
        if (moe_top_k == 8) {
            const auto* w4 = reinterpret_cast<const float4*>(moe_wts + static_cast<std::size_t>(t) * 8);
            const float4 w0 = __ldg(w4);
            const float4 w1 = __ldg(w4 + 1);
            const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            uint32_t raw[8];
            const std::size_t base_k = static_cast<std::size_t>(t) * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                raw[k] = reinterpret_cast<const uint32_t*>(
                    moe_down + (base_k + static_cast<std::size_t>(k)) * k_fuse_hidden)[d2];
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float p0 = __fmul_rn(seppia::kernels::bf16_lo_to_f32(raw[k]), ws[k]);
                const float p1 = __fmul_rn(seppia::kernels::bf16_hi_to_f32(raw[k]), ws[k]);
                s0 = (k == 0) ? p0 : __fadd_rn(s0, p0);
                s1 = (k == 0) ? p1 : __fadd_rn(s1, p1);
            }
        } else {
            const float* tw = moe_wts + static_cast<std::size_t>(t) * moe_top_k;
            const std::size_t base_k = static_cast<std::size_t>(t) * moe_top_k;
            for (int k = 0; k < moe_top_k; ++k) {
                const uint32_t raw = reinterpret_cast<const uint32_t*>(
                    moe_down + (base_k + static_cast<std::size_t>(k)) * k_fuse_hidden)[d2];
                const float wk = __ldg(tw + k);
                const float p0 = __fmul_rn(seppia::kernels::bf16_lo_to_f32(raw), wk);
                const float p1 = __fmul_rn(seppia::kernels::bf16_hi_to_f32(raw), wk);
                s0 = (k == 0) ? p0 : __fadd_rn(s0, p0);
                s1 = (k == 0) ? p1 : __fadd_rn(s1, p1);
            }
        }
        s0 = seppia::kernels::round_bf16(s0);
        s1 = seppia::kernels::round_bf16(s1);
        if (shared_out != nullptr) {
            const uint32_t shw = reinterpret_cast<const uint32_t*>(
                shared_out + static_cast<std::size_t>(t) * k_fuse_hidden)[d2];
            s0 = seppia::kernels::round_bf16(fmaf(gsh, seppia::kernels::bf16_lo_to_f32(shw), s0));
            s1 = seppia::kernels::round_bf16(fmaf(gsh, seppia::kernels::bf16_hi_to_f32(shw), s1));
        }
        *reinterpret_cast<float2*>(sh_bo + d2 * 2) = make_float2(s0, s1);
        __syncthreads();
    }

    float v[8];
    seppia::kernels::unpack_bf16x8(ur, v);

    if constexpr (k_write) {
        const float inj = __ldg(inject_in + row);
        float bb[8];
        if constexpr (k_comb) {
            const float4 b0 = *reinterpret_cast<const float4*>(sh_bo + gt * 8);
            const float4 b1 = *reinterpret_cast<const float4*>(sh_bo + gt * 8 + 4);
            bb[0] = b0.x;
            bb[1] = b0.y;
            bb[2] = b0.z;
            bb[3] = b0.w;
            bb[4] = b1.x;
            bb[5] = b1.y;
            bb[6] = b1.z;
            bb[7] = b1.w;
        } else {
            const uint4 bu = *reinterpret_cast<const uint4*>(
                block_bf16 + static_cast<std::size_t>(t) * k_fuse_hidden + gt * 8);
            seppia::kernels::unpack_bf16x8(bu, bb);
        }
        float cv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (cvec_dir != nullptr) {
            const float4 c0 = l2::ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(cvec_dir + gt * 8));
            const float4 c1 = l2::ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(cvec_dir + gt * 8 + 4));
            cv[0] = c0.x;
            cv[1] = c0.y;
            cv[2] = c0.z;
            cv[3] = c0.w;
            cv[4] = c1.x;
            cv[5] = c1.y;
            cv[6] = c1.z;
            cv[7] = c1.w;
        }
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float val = fmaf(inj, bb[e], v[e]);
            if (cvec_dir != nullptr) val += cv[e];
            const uint16_t h = seppia::kernels::f32_to_bf16_bits(val);
            v[e] = seppia::kernels::bf16_bits_to_f32(h);
            if ((e & 1) == 0) {
                o[e >> 1] = static_cast<uint32_t>(h);
            } else {
                o[e >> 1] |= static_cast<uint32_t>(h) << 16;
            }
        }
        *reinterpret_cast<uint4*>(r_dst + gt * 8) = make_uint4(o[0], o[1], o[2], o[3]);
        if (next_norm_w == nullptr) return;
    }

    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(v[e], v[e], ss);
    ss = seppia::kernels::warp_reduce_sum(ss);
    if (lane == 0) sh_ss[wg] = ss;
    __syncthreads();

    const float stream_ss = seppia::kernels::warp_reduce_sum(lane < 8 ? sh_ss[c * 8 + lane] : 0.0f);
    const float rs = rsqrtf(stream_ss / static_cast<float>(k_fuse_hidden) + eps);
    if (gt == 0 && rs_out != nullptr) rs_out[row] = rs;

    const std::size_t col_off = static_cast<std::size_t>(c) * k_fuse_hidden + gt * 8;
    const float4 w0 = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(next_norm_w + col_off));
    const float4 w1 =
        l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(next_norm_w + col_off + 4));
    const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = v[e] * rs * ww[e];
        if constexpr (QuantMode != HcPrefillQuant::none) {
            amax = fmaxf(amax, fabsf(v[e]));
        }
    }

    if constexpr (QuantMode == HcPrefillQuant::none) {
        if (xn_bf16_out != nullptr) {
            const uint4 packed = make_uint4(
                seppia::kernels::pack_bf16x2(v[0], v[1]), seppia::kernels::pack_bf16x2(v[2], v[3]),
                seppia::kernels::pack_bf16x2(v[4], v[5]), seppia::kernels::pack_bf16x2(v[6], v[7]));
            *reinterpret_cast<uint4*>(xn_bf16_out + row * k_fuse_hidden + gt * 8) = packed;
        }
    }

    float dot[k_fuse_streams] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (HasInj) {
#pragma unroll
        for (int j = 0; j < k_fuse_streams; ++j) {
            const std::size_t wi_off = static_cast<std::size_t>(j) * k_fuse_width + col_off;
            float wf[8];
            if (inj_kind == HcReadInj::bf16) {
                const uint4 u = l2::ld_ro_weight_u128(
                    static_cast<const __nv_bfloat16*>(next_inj_w) + wi_off);
                seppia::kernels::unpack_bf16x8(u, wf);
            } else if (inj_kind == HcReadInj::fp8) {
                const uint2 q = *reinterpret_cast<const uint2*>(
                    static_cast<const uint8_t*>(next_inj_w) + wi_off);
                decode_e4m3x8(q, wf);
            } else {
                const uint2 q = *reinterpret_cast<const uint2*>(
                    static_cast<const uint8_t*>(next_inj_w) + wi_off);
                decode_i8_sm_x8(q, wf);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) dot[j] = fmaf(v[e], wf[e], dot[j]);
        }
    }

    if constexpr (HasInj || QuantMode != HcPrefillQuant::none) {
        if constexpr (QuantMode != HcPrefillQuant::none) {
            amax = seppia::kernels::warp_reduce_max(amax);
            if (lane == 0) sh_m[wg] = amax;
        }
        if constexpr (HasInj) {
#pragma unroll
            for (int j = 0; j < k_fuse_streams; ++j) {
                const float d = seppia::kernels::warp_reduce_sum(dot[j]);
                if (lane == 0) sh_d[j][wg] = d;
            }
        }
        __syncthreads();

        if constexpr (HasInj) {
            if (wg < k_fuse_streams) {
                const float total = seppia::kernels::warp_reduce_sum(sh_d[wg][lane]);
                if (lane == 0) {
                    float scale_mul = 0.25f;
                    if (inj_kind == HcReadInj::fp8) {
                        scale_mul = l2::ld_ro_weight_f32(next_inj_scales + wg) * 0.25f;
                    } else if (inj_kind == HcReadInj::int8_sm) {
                        scale_mul = l2::ld_ro_weight_f32(next_inj_scales + wg) *
                                    (seppia::kernels::k_int8_sm_unit * 0.25f);
                    }
                    next_inject_out[static_cast<std::size_t>(t) * k_fuse_streams + wg] =
                        2.0f * seppia::kernels::sigmoid_f32(total * scale_mul);
                }
            }
        }

        if constexpr (QuantMode != HcPrefillQuant::none) {
            const float tok_amax = seppia::kernels::warp_reduce_max(sh_m[lane]);
            const bool valid = (tok_amax > 1e-30f) && isfinite(tok_amax);
            uint8_t* const q_dst = xq_out + static_cast<std::size_t>(t) * k_fuse_width + col_off;
            if constexpr (QuantMode == HcPrefillQuant::fp8) {
                const float scale = valid ? (tok_amax * (1.0f / 448.0f)) : 0.0f;
                const float inv = valid ? (448.0f / tok_amax) : 0.0f;
                const uint32_t w_lo = seppia::kernels::fp8x::f32x4_to_e4m3x4(
                    v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
                const uint32_t w_hi = seppia::kernels::fp8x::f32x4_to_e4m3x4(
                    v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
                *reinterpret_cast<uint2*>(q_dst) = make_uint2(w_lo, w_hi);
                if (tid == 0) xs_out[t] = scale;
            } else {
                const float scale = valid ? (tok_amax * (1.0f / 127.0f)) : 0.0f;
                const float inv = valid ? (127.0f / tok_amax) : 0.0f;
                const uint32_t w_lo =
                    seppia::kernels::f32x4_to_i8x4(v[0], v[1], v[2], v[3], inv);
                const uint32_t w_hi =
                    seppia::kernels::f32x4_to_i8x4(v[4], v[5], v[6], v[7], inv);
                *reinterpret_cast<uint2*>(q_dst) = make_uint2(w_lo, w_hi);
                if (tid == 0) xs_out[t] = scale;
            }
        }
    }
}

template <HcReadWrite WriteMode, HcPrefillQuant QuantMode>
void launch_hc_read_prefill_impl(const HcReadPrefillArgs& a, HcReadInj inj_kind,
                                 cudaStream_t stream) {
    auto* hc_u16 = reinterpret_cast<uint16_t*>(a.hc_state);
    const auto* hc_ro_u16 = reinterpret_cast<const uint16_t*>(
        a.hc_state != nullptr ? a.hc_state : a.hc_state_ro);
    const auto* blk_u16 = reinterpret_cast<const uint16_t*>(a.block_bf16);
    const auto* down_u16 = reinterpret_cast<const uint16_t*>(a.moe_down_bf16);
    const auto* sh_u16 = reinterpret_cast<const uint16_t*>(a.shared_out);
    auto* xn_u16 = reinterpret_cast<uint16_t*>(a.xn_bf16_out);
    auto* xq_u8 = static_cast<uint8_t*>(a.xq_out);
    const void* wi_data = a.next_inject.data;
    const auto* wi_scales = static_cast<const float*>(a.next_inject.scales);

    if (inj_kind != HcReadInj::none) {
        hc_read_prefill_kernel<WriteMode, QuantMode, true>
            <<<static_cast<unsigned>(a.tokens), 1024, 0, stream>>>(
                hc_u16, hc_ro_u16, blk_u16, down_u16, a.moe_wts, a.moe_top_k, sh_u16,
                a.shared_gate_logit, a.inject_in, a.cvec_dir, a.next_norm_w, wi_data, wi_scales,
                inj_kind, a.eps, a.rs_out, xn_u16, xq_u8, a.xs_out, a.next_inject_out);
    } else {
        hc_read_prefill_kernel<WriteMode, QuantMode, false>
            <<<static_cast<unsigned>(a.tokens), 1024, 0, stream>>>(
                hc_u16, hc_ro_u16, blk_u16, down_u16, a.moe_wts, a.moe_top_k, sh_u16,
                a.shared_gate_logit, a.inject_in, a.cvec_dir, a.next_norm_w, nullptr, nullptr,
                HcReadInj::none, a.eps, a.rs_out, xn_u16, xq_u8, a.xs_out, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <HcReadWrite WriteMode>
void dispatch_hc_read_quant(const HcReadPrefillArgs& a, HcReadInj inj_kind, cudaStream_t stream) {
    switch (a.quant_mode) {
        case HcPrefillQuant::fp8:
            launch_hc_read_prefill_impl<WriteMode, HcPrefillQuant::fp8>(a, inj_kind, stream);
            return;
        case HcPrefillQuant::int8:
            launch_hc_read_prefill_impl<WriteMode, HcPrefillQuant::int8>(a, inj_kind, stream);
            return;
        case HcPrefillQuant::none:
            launch_hc_read_prefill_impl<WriteMode, HcPrefillQuant::none>(a, inj_kind, stream);
            return;
    }
}

}  // namespace

bool supports_hc_norm_down_fp8(int tokens, int hidden, int hc_lowrank, const weights::Dense& down,
                               const weights::Dense* inject) noexcept {
    if (tokens <= 0 || tokens > k_hc_norm_down_max_tokens) return false;
    if (hidden != k_fuse_hidden || hc_lowrank != k_fuse_down_rows) return false;
    if (down.format != weights::DenseFormat::fp8 || down.layout != weights::DenseLayout::row_major ||
        down.data == nullptr || down.scales == nullptr || down.row_map != nullptr ||
        down.cols != k_fuse_width) {
        return false;
    }
    if (!fp8::is_aligned_16(down.data)) return false;
    if (inject != nullptr && inject->data != nullptr) {
        if (down.rows != hc_lowrank || inject->rows != k_fuse_streams ||
            inject->cols != k_fuse_width || inject->layout != weights::DenseLayout::row_major ||
            inject->row_map != nullptr || !fp8::is_aligned_16(inject->data)) {
            return false;
        }
        if (inject->format == weights::DenseFormat::bf16) return true;
        return inject->format == weights::DenseFormat::fp8 && inject->scales != nullptr;
    }
    return down.rows == hc_lowrank || down.rows == (hc_lowrank + k_fuse_streams);
}

void hc_norm_down_fp8(const __nv_bfloat16* hc_state, int tokens, int hidden, int hc_lowrank,
                      const float* hc_norm, const weights::Dense& down,
                      const weights::Dense* inject, float eps, __nv_bfloat16* xn_out,
                      __nv_bfloat16* lo_out, float* inject_out,
                      const kernels::dense::Fp8A16Workspace& ws, const gpu::Facts& facts,
                      const gpu::Paths& paths, cudaStream_t stream) {
    SEPPIA_CHECK(hc_state != nullptr && hc_norm != nullptr && xn_out != nullptr && lo_out != nullptr &&
                     tokens > 0 && hidden > 0 && hc_lowrank > 0,
                 "qwen4::hc_norm_down_fp8: invalid arguments");
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool ptrs_aligned =
        fp8::is_aligned_16(hc_state) && fp8::is_aligned_16(hc_norm) && fp8::is_aligned_16(xn_out);
    if (ptrs_aligned && supports_hc_norm_down_fp8(tokens, hidden, hc_lowrank, down, inject)) {
        const auto* down_codes = static_cast<const uint8_t*>(down.data);
        const auto* down_scales = static_cast<const float*>(down.scales);
        if (inject_out == nullptr) {
            dispatch_fused_evict<InjectMode::none>(hc_state, tokens, hc_norm, nullptr, nullptr,
                                                   down_codes, down_scales, eps, xn_out, lo_out,
                                                   nullptr, facts.sms, facts.has_clusters, use_pdl,
                                                   use_l2, stream);
        } else if (inject != nullptr && inject->data != nullptr) {
            if (inject->format == weights::DenseFormat::bf16) {
                dispatch_fused_evict<InjectMode::separate_bf16>(
                    hc_state, tokens, hc_norm, inject->data, nullptr, down_codes, down_scales, eps,
                    xn_out, lo_out, inject_out, facts.sms, facts.has_clusters, use_pdl, use_l2,
                    stream);
            } else {
                dispatch_fused_evict<InjectMode::separate_fp8>(
                    hc_state, tokens, hc_norm, inject->data,
                    static_cast<const float*>(inject->scales), down_codes, down_scales, eps, xn_out,
                    lo_out, inject_out, facts.sms, facts.has_clusters, use_pdl, use_l2, stream);
            }
        } else {
            SEPPIA_CHECK(down.rows == hc_lowrank + k_fuse_streams,
                         "qwen4::hc_norm_down_fp8: inject_out requires merged down_inject or inject");
            dispatch_fused_evict<InjectMode::merged_fp8>(
                hc_state, tokens, hc_norm, nullptr, nullptr, down_codes, down_scales, eps, xn_out,
                lo_out, inject_out, facts.sms, facts.has_clusters, use_pdl, use_l2, stream);
        }
        return;
    }

    grouped_rms_norm_bf16(hc_state, hc_norm, xn_out, tokens, k_hc_count, hidden, eps, stream);
    const int hc_dim = k_hc_count * hidden;
    const bool merged = (inject == nullptr || inject->data == nullptr) &&
                        (down.rows == hc_lowrank + k_hc_count);
    kernels::dense::SiluQ8Spec sspec{};
    sspec.silu_rows = hc_lowrank;
    sspec.tail_rows = (merged && inject_out != nullptr) ? k_hc_count : 0;
    sspec.pre_scale = 1.0f / static_cast<float>(k_hc_count);
    sspec.tail_scale = 2.0f;
    kernels::dense::fp8_a16_silu_tail(xn_out, tokens, down, sspec, lo_out,
                                      (merged && inject_out != nullptr) ? inject_out : nullptr, ws,
                                      facts, paths, stream);
    if (!merged && inject_out != nullptr && inject != nullptr && inject->data != nullptr) {
        SEPPIA_CHECK(inject->rows == k_hc_count && inject->cols == hc_dim,
                     "qwen4::hc_norm_down_fp8: invalid separate inject shape");
        if (inject->format == weights::DenseFormat::fp8) {
            kernels::dense::fp8_a16_f32(xn_out, tokens, *inject, inject_out, k_hc_count, false,
                                        0.0f, ws, facts, paths, stream);
        } else {
            for (int off = 0; off < tokens; off += kernels::dense::k_max_decode_m) {
                const int cur = std::min(kernels::dense::k_max_decode_m, tokens - off);
                kernels::dense::gemv(xn_out + static_cast<std::size_t>(off) * hc_dim, cur, hc_dim,
                                     *inject, inject_out + static_cast<std::size_t>(off) * k_hc_count,
                                     facts, paths, stream);
            }
        }
        const int total = tokens * k_hc_count;
        CUDA_CHECK(seppia::kernels::pdl_launch(
            hc_apply_inject_inplace_kernel, dim3(static_cast<unsigned>((total + 127) / 128)),
            dim3(128), 0, stream, use_pdl, inject_out, total,
            1.0f / static_cast<float>(k_hc_count)));
    }
}

void hc_mix_fp8(const __nv_bfloat16* lo_bf16, const __nv_bfloat16* xn_bf16, int tokens,
                const weights::Dense& w_up, __nv_bfloat16* mixed_out,
                const kernels::dense::Fp8A16Workspace& ws, const gpu::Facts& facts,
                const gpu::Paths& paths, cudaStream_t stream, uint16_t* taps, int num_taps,
                int tap_slot) {
    SEPPIA_CHECK(lo_bf16 != nullptr && xn_bf16 != nullptr && mixed_out != nullptr && tokens > 0 &&
                     w_up.format == weights::DenseFormat::fp8 &&
                     w_up.layout == weights::DenseLayout::row_major && w_up.scales != nullptr &&
                     w_up.row_map == nullptr && (w_up.rows % k_hc_count) == 0,
                 "qwen4::hc_mix_fp8: invalid arguments");
    const int group_dim = w_up.rows / k_hc_count;
    const fp8::WeightView wv{
        .w0 = static_cast<const uint8_t*>(w_up.data),
        .s0 = static_cast<const float*>(w_up.scales),
        .w1 = nullptr,
        .s1 = nullptr,
        .row_map = nullptr,
        .rows = w_up.rows,
        .cols = w_up.cols,
    };
    if (tokens > kernels::dense::k_fp8_a16_max_m) {
        fp8::note_fallback_once("hc_mix_m_gt_32_chunked");
    }
    for (int off = 0; off < tokens; off += kernels::dense::k_fp8_a16_max_m) {
        const int cur = std::min(kernels::dense::k_fp8_a16_max_m, tokens - off);
        uint16_t* tap_slice =
            (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps)
                ? (taps + static_cast<std::size_t>(off) * static_cast<std::size_t>(num_taps) *
                              group_dim)
                : nullptr;
        auto epi = HcMix::make(xn_bf16 + static_cast<std::size_t>(off) * k_hc_count * group_dim,
                               mixed_out + static_cast<std::size_t>(off) * group_dim, group_dim,
                               tap_slice, num_taps, tap_slot);
        fp8::launch_epilogue(lo_bf16 + static_cast<std::size_t>(off) * w_up.cols, cur, wv,
                             group_dim, epi, ws, facts, paths, stream);
    }
}

void hc_write_fp8(const __nv_bfloat16* x_bf16, int tokens, const weights::Dense& w_proj,
                  const HcWriteSpec& spec, const kernels::dense::Fp8A16Workspace& ws,
                  const gpu::Facts& facts, const gpu::Paths& paths, cudaStream_t stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && spec.hc_state != nullptr && spec.inject_w != nullptr &&
                     tokens > 0 && w_proj.format == weights::DenseFormat::fp8 &&
                     w_proj.layout == weights::DenseLayout::row_major && w_proj.scales != nullptr &&
                     ((spec.shared_out == nullptr) == (spec.shared_gate_logit == nullptr)),
                 "qwen4::hc_write_fp8: invalid arguments");
    const bool has_add = (spec.shared_out != nullptr);
    const bool has_bias = (spec.cvec_dir != nullptr);
    if (spec.hc_state_is_f32) {
        if (has_add && has_bias) {
            launch_hc_write_impl<true, true, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                   stream);
        } else if (has_add) {
            launch_hc_write_impl<true, false, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                    stream);
        } else if (has_bias) {
            launch_hc_write_impl<false, true, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                    stream);
        } else {
            launch_hc_write_impl<false, false, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                     stream);
        }
    } else {
        if (has_add && has_bias) {
            launch_hc_write_impl<true, true, false>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                    stream);
        } else if (has_add) {
            launch_hc_write_impl<true, false, false>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                     stream);
        } else if (has_bias) {
            launch_hc_write_impl<false, true, false>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                     stream);
        } else {
            launch_hc_write_impl<false, false, false>(x_bf16, tokens, w_proj, spec, ws, facts,
                                                      paths, stream);
        }
    }
}

bool supports_hc_read_prefill(int hidden, int hc_count) noexcept {
    return hidden == k_fuse_hidden && hc_count == k_fuse_streams;
}

bool supports_hc_read_inject(const weights::Dense& w, int hc_count, int hidden) noexcept {
    if (hc_count != k_fuse_streams || hidden != k_fuse_hidden) return false;
    if (w.data == nullptr || w.rows != k_fuse_streams || w.cols != k_fuse_width ||
        w.layout != weights::DenseLayout::row_major || w.row_map != nullptr || w.zeros != nullptr ||
        w.group_elems != 0 || !fp8::is_aligned_16(w.data)) {
        return false;
    }
    if (w.format == weights::DenseFormat::bf16) return true;
    return (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8) &&
           w.scales != nullptr;
}

void hc_read_prefill(const HcReadPrefillArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) return;
    const bool has_comb = (args.moe_down_bf16 != nullptr);
    const bool has_block = (args.block_bf16 != nullptr);
    SEPPIA_CHECK(!(has_comb && has_block),
                 "qwen4::hc_read_prefill: block_bf16 and moe_down_bf16 are mutually exclusive");
    const bool is_write = has_comb || has_block;
    const void* const state_ptr = is_write ? static_cast<const void*>(args.hc_state)
                                           : static_cast<const void*>(args.hc_state != nullptr
                                                                          ? args.hc_state
                                                                          : args.hc_state_ro);
    SEPPIA_CHECK(state_ptr != nullptr && supports_hc_read_prefill(args.hidden, args.hc_count) &&
                     fp8::is_aligned_16(state_ptr),
                 "qwen4::hc_read_prefill: invalid hc_state or shape");
    if (is_write) {
        SEPPIA_CHECK(args.inject_in != nullptr, "qwen4::hc_read_prefill: write requires inject_in");
        if (has_comb) {
            SEPPIA_CHECK(args.moe_wts != nullptr && args.moe_top_k > 0 &&
                             fp8::is_aligned_16(args.moe_down_bf16) &&
                             (args.moe_top_k != 8 || fp8::is_aligned_16(args.moe_wts)),
                         "qwen4::hc_read_prefill: invalid MoE combine arguments");
        } else {
            SEPPIA_CHECK(fp8::is_aligned_16(args.block_bf16),
                         "qwen4::hc_read_prefill: block_bf16 must be 16-byte aligned");
        }
    } else {
        SEPPIA_CHECK(args.next_norm_w != nullptr,
                     "qwen4::hc_read_prefill: read_only requires next_norm_w");
    }

    HcReadInj inj_kind = HcReadInj::none;
    if (args.next_norm_w != nullptr) {
        SEPPIA_CHECK(fp8::is_aligned_16(args.next_norm_w),
                     "qwen4::hc_read_prefill: next_norm_w must be 16-byte aligned");
        if (args.quant_mode != HcPrefillQuant::none) {
            SEPPIA_CHECK(args.xq_out != nullptr && args.xs_out != nullptr &&
                             fp8::is_aligned_16(args.xq_out),
                         "qwen4::hc_read_prefill: quant mode requires aligned xq_out and xs_out");
        }
        if (args.next_inject_out != nullptr && args.next_inject.data != nullptr) {
            SEPPIA_CHECK(supports_hc_read_inject(args.next_inject, args.hc_count, args.hidden),
                         "qwen4::hc_read_prefill: unsupported next_inject weight");
            if (args.next_inject.format == weights::DenseFormat::bf16) {
                inj_kind = HcReadInj::bf16;
            } else if (args.next_inject.format == weights::DenseFormat::fp8) {
                inj_kind = HcReadInj::fp8;
            } else {
                inj_kind = HcReadInj::int8_sm;
            }
        }
    } else {
        SEPPIA_CHECK(args.quant_mode == HcPrefillQuant::none && args.next_inject_out == nullptr,
                     "qwen4::hc_read_prefill: quant/inject outputs require next_norm_w");
    }

    if (has_comb) {
        dispatch_hc_read_quant<HcReadWrite::write_moe_combine>(args, inj_kind, stream);
    } else if (has_block) {
        dispatch_hc_read_quant<HcReadWrite::write_block>(args, inj_kind, stream);
    } else {
        dispatch_hc_read_quant<HcReadWrite::read_only>(args, inj_kind, stream);
    }
}

void hc_silu_div_quant(const __nv_bfloat16* raw_lo, int src_stride, void* lq_out, float* ls_out,
                       float* inject_out, int tokens, int lo_dim, int hc_count, bool merged_inject,
                       bool is_fp8, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(raw_lo != nullptr && lq_out != nullptr && ls_out != nullptr &&
                     lo_dim == k_fuse_down_rows && hc_count == k_fuse_streams &&
                     src_stride >= lo_dim + (merged_inject ? hc_count : 0),
                 "qwen4::hc_silu_div_quant: invalid arguments");
    const unsigned grid = static_cast<unsigned>((tokens + 7) / 8);
    auto* lq_u8 = static_cast<uint8_t*>(lq_out);
    if (is_fp8) {
        if (merged_inject) {
            hc_silu_div_quant_kernel<true, true>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, inject_out, tokens);
        } else {
            hc_silu_div_quant_kernel<true, false>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, nullptr, tokens);
        }
    } else {
        if (merged_inject) {
            hc_silu_div_quant_kernel<false, true>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, inject_out, tokens);
        } else {
            hc_silu_div_quant_kernel<false, false>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, nullptr, tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool supports_hc_up_pre_mix_prefill(const weights::Dense& w_up, int hidden, int hc_count,
                                    int hc_lowrank, const gpu::Facts& facts) noexcept {
    if (hidden != k_fuse_hidden || hc_count != k_fuse_streams || hc_lowrank != k_fuse_down_rows) {
        return false;
    }
    if (facts.cc_major < 8 || w_up.data == nullptr || w_up.rows != k_fuse_width ||
        w_up.cols != k_fuse_down_rows || w_up.layout != weights::DenseLayout::row_major ||
        w_up.row_map != nullptr || w_up.zeros != nullptr || w_up.group_elems != 0 ||
        !fp8::is_aligned_16(w_up.data)) {
        return false;
    }
    if (w_up.format == weights::DenseFormat::fp8) {
        return facts.has_fp8 && w_up.scales != nullptr && fp8::is_aligned_16(w_up.scales);
    }
    if (w_up.format == weights::DenseFormat::int8) {
        return w_up.scales != nullptr && fp8::is_aligned_16(w_up.scales);
    }
    return w_up.format == weights::DenseFormat::bf16;
}

void hc_up_pre_mix_prefill(const void* lo_q, const float* lo_s, const weights::Dense& w_up,
                           const __nv_bfloat16* hc_state, const float* rs, const float* norm_w,
                           __nv_bfloat16* mixed_out, int tokens, int hidden, int hc_count,
                           int hc_lowrank, cudaStream_t stream, uint16_t* taps, int num_taps,
                           int tap_slot) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(lo_q != nullptr && hc_state != nullptr && rs != nullptr && norm_w != nullptr &&
                     mixed_out != nullptr && hidden == k_fuse_hidden &&
                     hc_count == k_fuse_streams && hc_lowrank == k_fuse_down_rows &&
                     w_up.data != nullptr && w_up.rows == k_fuse_width &&
                     w_up.cols == k_fuse_down_rows && fp8::is_aligned_16(lo_q) &&
                     fp8::is_aligned_16(w_up.data) && fp8::is_aligned_16(hc_state) &&
                     fp8::is_aligned_16(rs) && fp8::is_aligned_16(norm_w),
                 "qwen4::hc_up_pre_mix_prefill: invalid arguments");
    const bool want_tap = (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
    uint16_t* const tap_ptr = want_tap ? taps : nullptr;
    const dim3 grid(static_cast<unsigned>(k_fuse_hidden / k_um_bd),
                    static_cast<unsigned>((tokens + k_um_bm - 1) / k_um_bm));

    if (w_up.format == weights::DenseFormat::fp8) {
        SEPPIA_CHECK(lo_s != nullptr && w_up.scales != nullptr && fp8::is_aligned_16(w_up.scales),
                     "qwen4::hc_up_pre_mix_prefill: fp8 requires scales");
        seppia::kernels::set_dynamic_smem_once(hc_up_pre_mix_q_kernel<HcUpMode::fp8>,
                                               k_um_smem_bytes);
        hc_up_pre_mix_q_kernel<HcUpMode::fp8><<<grid, 256, k_um_smem_bytes, stream>>>(
            static_cast<const uint8_t*>(lo_q), lo_s, static_cast<const uint8_t*>(w_up.data),
            static_cast<const float*>(w_up.scales), hc_state, rs, norm_w, mixed_out, tokens,
            tap_ptr, num_taps, tap_slot);
    } else if (w_up.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(lo_s != nullptr && w_up.scales != nullptr && fp8::is_aligned_16(w_up.scales),
                     "qwen4::hc_up_pre_mix_prefill: int8 requires scales");
        seppia::kernels::set_dynamic_smem_once(hc_up_pre_mix_q_kernel<HcUpMode::int8_sm>,
                                               k_um_smem_bytes);
        hc_up_pre_mix_q_kernel<HcUpMode::int8_sm><<<grid, 256, k_um_smem_bytes, stream>>>(
            static_cast<const uint8_t*>(lo_q), lo_s, static_cast<const uint8_t*>(w_up.data),
            static_cast<const float*>(w_up.scales), hc_state, rs, norm_w, mixed_out, tokens,
            tap_ptr, num_taps, tap_slot);
    } else {
        SEPPIA_CHECK(w_up.format == weights::DenseFormat::bf16,
                     "qwen4::hc_up_pre_mix_prefill: unsupported weight format");
        seppia::kernels::set_dynamic_smem_once(hc_up_pre_mix_bf16_kernel, k_um_smem_bytes);
        hc_up_pre_mix_bf16_kernel<<<grid, 256, k_um_smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(lo_q),
            static_cast<const __nv_bfloat16*>(w_up.data), hc_state, rs, norm_w, mixed_out, tokens,
            tap_ptr, num_taps, tap_slot);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
