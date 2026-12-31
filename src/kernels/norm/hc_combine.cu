#include "kernels/norm/norm.h"

#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/norm_rope.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/pdl.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::norm {
namespace {

constexpr int k_threads = 256;

using seppia::kernels::block_reduce_sum;
using seppia::kernels::detail::Bf16x8;
using seppia::kernels::detail::bf16x8_to_u4;
using seppia::kernels::detail::emit_q8_1_lane4;
using seppia::kernels::detail::is_aligned_16;
using seppia::kernels::detail::u4_to_bf16x8;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_load_gpu_relaxed_f32;
using seppia::kernels::pdl_load_gpu_relaxed_f32x4;
using seppia::kernels::pdl_load_gpu_relaxed_i32;
using seppia::kernels::pdl_load_gpu_relaxed_u16;
using seppia::kernels::pdl_load_gpu_relaxed_u4;
using seppia::kernels::sigmoid_f32;

template <bool HasShared, bool AccumSs, bool HasCvec = false>
__device__ __forceinline__ __nv_bfloat162 combine_pair(__nv_bfloat162 h_pair, float b0, float b1,
                                                       __nv_bfloat162 s_pair, float sh_g,
                                                       float inj, float& ss, float c0 = 0.0f,
                                                       float c1 = 0.0f) {
    float a0 = b0;
    float a1 = b1;
    if constexpr (HasShared) {
        const __nv_bfloat162 sh_blk = __floats2bfloat162_rn(
            fmaf(sh_g, __low2float(s_pair), a0), fmaf(sh_g, __high2float(s_pair), a1));
        a0 = __low2float(sh_blk);
        a1 = __high2float(sh_blk);
    }
    float r0 = fmaf(inj, a0, __low2float(h_pair));
    float r1 = fmaf(inj, a1, __high2float(h_pair));
    if constexpr (HasCvec) {
        r0 += c0;
        r1 += c1;
    }
    const __nv_bfloat162 h_new = __floats2bfloat162_rn(r0, r1);
    if constexpr (AccumSs) {
        const float v0 = __low2float(h_new);
        const float v1 = __high2float(h_new);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
    }
    return h_new;
}

template <bool HasShared, bool AccumSs, bool HasCvec>
__device__ __forceinline__ Bf16x8 combine_vec8(Bf16x8 h_old, float4 b0, float4 b1, Bf16x8 s_val,
                                               float sh_g, float inj,
                                               const float4* __restrict__ cvec_dir, int tid,
                                               float& ss) {
    float4 cv0{}, cv1{};
    if constexpr (HasCvec) {
        const std::size_t cv4_off = static_cast<std::size_t>(tid) * 2;
        cv0 = seppia::kernels::ld_ro_weight_f32x4(cvec_dir + cv4_off);
        cv1 = seppia::kernels::ld_ro_weight_f32x4(cvec_dir + cv4_off + 1);
    }
    Bf16x8 h_new{};
    h_new.p0 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p0, b0.x, b0.y, s_val.p0, sh_g, inj,
                                                         ss, cv0.x, cv0.y);
    h_new.p1 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p1, b0.z, b0.w, s_val.p1, sh_g, inj,
                                                         ss, cv0.z, cv0.w);
    h_new.p2 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p2, b1.x, b1.y, s_val.p2, sh_g, inj,
                                                         ss, cv1.x, cv1.y);
    h_new.p3 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p3, b1.z, b1.w, s_val.p3, sh_g, inj,
                                                         ss, cv1.z, cv1.w);
    return h_new;
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_vec8_kernel(const Bf16x8* x, const float4* __restrict__ w, Bf16x8* out,
                                  int groups, int group_dim, float eps,
                                  int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = group_dim >> 3;
    const std::size_t row_off = static_cast<std::size_t>(tg) * n_vec + tid;

    float4 w0{}, w1{};
    if (tid < n_vec) {
        const std::size_t w4_off = (static_cast<std::size_t>(g) * n_vec + tid) * 2;
        w0 = seppia::kernels::ld_ro_weight_f32x4(w + w4_off);
        w1 = seppia::kernels::ld_ro_weight_f32x4(w + w4_off + 1);
    }

    seppia::kernels::pdl_wait();
    Bf16x8 xv{};
    float ss = 0.0f;
    if (tid < n_vec) {
        xv = x[row_off];
        const float v0 = __low2float(xv.p0);
        const float v1 = __high2float(xv.p0);
        const float v2 = __low2float(xv.p1);
        const float v3 = __high2float(xv.p1);
        const float v4 = __low2float(xv.p2);
        const float v5 = __high2float(xv.p2);
        const float v6 = __low2float(xv.p3);
        const float v7 = __high2float(xv.p3);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
        ss = fmaf(v2, v2, ss);
        ss = fmaf(v3, v3, ss);
        ss = fmaf(v4, v4, ss);
        ss = fmaf(v5, v5, ss);
        ss = fmaf(v6, v6, ss);
        ss = fmaf(v7, v7, ss);
    }

    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    if (tid < n_vec) {
        Bf16x8 yv{};
        yv.p0 = __floats2bfloat162_rn(__low2float(xv.p0) * inv_rms * w0.x,
                                      __high2float(xv.p0) * inv_rms * w0.y);
        yv.p1 = __floats2bfloat162_rn(__low2float(xv.p1) * inv_rms * w0.z,
                                      __high2float(xv.p1) * inv_rms * w0.w);
        yv.p2 = __floats2bfloat162_rn(__low2float(xv.p2) * inv_rms * w1.x,
                                      __high2float(xv.p2) * inv_rms * w1.y);
        yv.p3 = __floats2bfloat162_rn(__low2float(xv.p3) * inv_rms * w1.z,
                                      __high2float(xv.p3) * inv_rms * w1.w);
        out[row_off] = yv;
        if (q8_qs != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(tg) * static_cast<std::size_t>(n_vec >> 2) +
                static_cast<std::size_t>(tid >> 2);
            emit_q8_1_lane4(yv, q8_qs + blk * 8, q8_ds + blk, tid & 3);
        }
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_kernel(const __nv_bfloat16* x, const float* __restrict__ w,
                             __nv_bfloat16* out, int groups, int group_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const std::size_t row_off = static_cast<std::size_t>(tg) * group_dim;
    const std::size_t w_off = static_cast<std::size_t>(g) * group_dim;

    seppia::kernels::pdl_wait();
    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        out[row_off + d] = __float2bfloat16_rn(v * inv_rms * w[w_off + d]);
    }
    seppia::kernels::pdl_trigger();
}

__device__ __forceinline__ float block_reduce_sum_fast_256(float v, float* smem) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    const float4 s0 = *reinterpret_cast<const float4*>(smem);
    const float4 s1 = *reinterpret_cast<const float4*>(smem + 4);
    return ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots = false,
          bool HasCvec = false, bool EvictHcState = false, int StreamsPerCta = 1>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_threads, 2)
#else
__global__ void __launch_bounds__(k_threads)
#endif
hc_post_combine_vec8_kernel(Bf16x8* __restrict__ hc_state, const float4* __restrict__ block_f32,
                            const Bf16x8* __restrict__ block_bf16,
                            const Bf16x8* __restrict__ shared_out,
                            const __nv_bfloat16* __restrict__ shared_gate_logit,
                            const float* __restrict__ inject_w,
                            const float4* __restrict__ next_norm_w,
                            Bf16x8* __restrict__ hc_norm_out, int hidden, int hc_count, float eps,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
                            const float4* __restrict__ cvec_dir = nullptr,
                            const int32_t* __restrict__ slot_idx = nullptr, int top_k = 0,
                            int experts = 0, uint32_t zero_opaque = 0u) {
    static_assert(StreamsPerCta == 1 || StreamsPerCta == 2 || StreamsPerCta == 4);
    const int groups_per_tok = hc_count / StreamsPerCta;
    const int bid = static_cast<int>(blockIdx.x);
    int t = bid;
    int c0 = 0;
    if (groups_per_tok == 4) {
        t = bid >> 2;
        c0 = (bid & 3) * StreamsPerCta;
    } else if (groups_per_tok == 2) {
        t = bid >> 1;
        c0 = (bid & 1) * StreamsPerCta;
    } else if (groups_per_tok != 1) {
        t = bid / groups_per_tok;
        c0 = (bid - t * groups_per_tok) * StreamsPerCta;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = hidden >> 3;
    const std::size_t blk_vec_off = static_cast<std::size_t>(t) * n_vec + tid;

    float4 w0_single{}, w1_single{};
    if constexpr (WithNorm && StreamsPerCta == 1) {
        if (tid < n_vec) {
            const std::size_t w4_off = (static_cast<std::size_t>(c0) * n_vec + tid) * 2;
            w0_single = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off);
            w1_single = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off + 1);
        }
    }

    seppia::kernels::pdl_wait_fenced(zero_opaque);

    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(__ushort_as_bfloat16(
            pdl_load_gpu_relaxed_u16(reinterpret_cast<const uint16_t*>(shared_gate_logit + t)))));
    }

    uint32_t vmask = 0u;
    if constexpr (FromSlots) {
        if constexpr (StreamsPerCta == 1) {
            if (top_k <= 32) {
                const int lane = tid & 31;
                const bool ok =
                    (lane < top_k) &&
                    (static_cast<unsigned>(pdl_load_gpu_relaxed_i32(slot_idx + t * top_k + lane)) <
                     static_cast<unsigned>(experts));
                vmask = __ballot_sync(0xFFFFFFFFu, ok);
            }
        } else {
            __shared__ uint32_t s_vmask;
            if (top_k <= 32) {
                if (tid < 32) {
                    const bool ok =
                        (tid < top_k) &&
                        (static_cast<unsigned>(
                             pdl_load_gpu_relaxed_i32(slot_idx + t * top_k + tid)) <
                         static_cast<unsigned>(experts));
                    const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
                    if (tid == 0) s_vmask = m;
                }
                __syncthreads();
                vmask = s_vmask;
            }
        }
    }

    uint64_t pol_first = 0;
    if constexpr (EvictHcState) {
        pol_first = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();
    }

    float4 b0{0.0f, 0.0f, 0.0f, 0.0f};
    float4 b1{0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < n_vec) {
        if constexpr (FromSlots) {
            const int slot_base = t * top_k;
            const std::size_t row_f4 = static_cast<std::size_t>(n_vec) * 2;
            const std::size_t col_f4 = static_cast<std::size_t>(tid) * 2;
            if (top_k == 8 && vmask == 0xFFu) {
                const float4* const base =
                    block_f32 + static_cast<std::size_t>(slot_base) * row_f4 + col_f4;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const std::size_t o = static_cast<std::size_t>(k) * row_f4;
                    const float4 s0 = pdl_load_gpu_relaxed_f32x4(base + o);
                    const float4 s1 = pdl_load_gpu_relaxed_f32x4(base + o + 1);
                    b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
                    b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
                }
            } else {
                for (int k = 0; k < top_k; ++k) {
                    const bool valid =
                        (top_k <= 32)
                            ? (((vmask >> k) & 1u) != 0u)
                            : (static_cast<unsigned>(
                                   pdl_load_gpu_relaxed_i32(slot_idx + slot_base + k)) <
                               static_cast<unsigned>(experts));
                    if (valid) {
                        const std::size_t f4_off =
                            static_cast<std::size_t>(slot_base + k) * row_f4 + col_f4;
                        const float4 s0 = pdl_load_gpu_relaxed_f32x4(block_f32 + f4_off);
                        const float4 s1 = pdl_load_gpu_relaxed_f32x4(block_f32 + f4_off + 1);
                        b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
                        b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
                    }
                }
            }
            const __nv_bfloat162 r0 = __floats2bfloat162_rn(b0.x, b0.y);
            const __nv_bfloat162 r1 = __floats2bfloat162_rn(b0.z, b0.w);
            const __nv_bfloat162 r2 = __floats2bfloat162_rn(b1.x, b1.y);
            const __nv_bfloat162 r3 = __floats2bfloat162_rn(b1.z, b1.w);
            b0 = make_float4(__low2float(r0), __high2float(r0), __low2float(r1), __high2float(r1));
            b1 = make_float4(__low2float(r2), __high2float(r2), __low2float(r3), __high2float(r3));
        } else if constexpr (BlockIsF32) {
            const std::size_t f4_off = blk_vec_off * 2;
            b0 = pdl_load_gpu_relaxed_f32x4(block_f32 + f4_off);
            b1 = pdl_load_gpu_relaxed_f32x4(block_f32 + f4_off + 1);
        } else {
            const Bf16x8 b = u4_to_bf16x8(pdl_load_gpu_relaxed_u4(block_bf16 + blk_vec_off));
            b0 = make_float4(__low2float(b.p0), __high2float(b.p0),
                             __low2float(b.p1), __high2float(b.p1));
            b1 = make_float4(__low2float(b.p2), __high2float(b.p2),
                             __low2float(b.p3), __high2float(b.p3));
        }
        if constexpr (HasShared) {
            const Bf16x8 s_val = u4_to_bf16x8(pdl_load_gpu_relaxed_u4(shared_out + blk_vec_off));
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p0), b0.x),
                fmaf(sh_g, __high2float(s_val.p0), b0.y));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p1), b0.z),
                fmaf(sh_g, __high2float(s_val.p1), b0.w));
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p2), b1.x),
                fmaf(sh_g, __high2float(s_val.p2), b1.y));
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p3), b1.z),
                fmaf(sh_g, __high2float(s_val.p3), b1.w));
            b0 = make_float4(__low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1));
            b1 = make_float4(__low2float(p2), __high2float(p2), __low2float(p3), __high2float(p3));
        }
    }

    __shared__ __align__(16) float smem[k_threads >> 5];

#pragma unroll 1
    for (int s = 0; s < StreamsPerCta; ++s) {
        const int c = c0 + s;
        const int tc = t * hc_count + c;
        const std::size_t hc_vec_off = static_cast<std::size_t>(tc) * n_vec + tid;
        float4 w0{}, w1{};
        if constexpr (WithNorm) {
            if constexpr (StreamsPerCta == 1) {
                w0 = w0_single;
                w1 = w1_single;
            } else if (tid < n_vec) {
                const std::size_t w4_off = (static_cast<std::size_t>(c) * n_vec + tid) * 2;
                w0 = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off);
                w1 = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off + 1);
            }
        }
        const float inj = inject_w != nullptr ? pdl_load_gpu_relaxed_f32(inject_w + tc) : 1.0f;
        Bf16x8 h_new{};
        float ss = 0.0f;
        if (tid < n_vec) {
            Bf16x8 h_old{};
            if constexpr (EvictHcState) {
                h_old = u4_to_bf16x8(seppia::kernels::l2::ld_kv<seppia::kernels::l2::Evict::first>(
                    hc_state + hc_vec_off, pol_first));
            } else {
                h_old = u4_to_bf16x8(pdl_load_gpu_relaxed_u4(hc_state + hc_vec_off));
            }
            h_new = combine_vec8<false, WithNorm, HasCvec>(h_old, b0, b1, Bf16x8{}, 0.0f, inj,
                                                           cvec_dir, tid, ss);
            if constexpr (EvictHcState) {
                seppia::kernels::l2::st16<seppia::kernels::l2::Evict::first>(
                    hc_state + hc_vec_off, bf16x8_to_u4(h_new), pol_first);
            } else {
                seppia::kernels::l2::st16<seppia::kernels::l2::Evict::none>(
                    hc_state + hc_vec_off, bf16x8_to_u4(h_new), 0);
            }
        }
        if constexpr (WithNorm) {
            if constexpr (StreamsPerCta > 1) {
                if (s > 0) __syncthreads();
            }
            const float inv_rms =
                rsqrtf(block_reduce_sum_fast_256(ss, smem) / static_cast<float>(hidden) + eps);
            if (tid < n_vec) {
                Bf16x8 normed{};
                normed.p0 = __floats2bfloat162_rn(__low2float(h_new.p0) * inv_rms * w0.x,
                                                  __high2float(h_new.p0) * inv_rms * w0.y);
                normed.p1 = __floats2bfloat162_rn(__low2float(h_new.p1) * inv_rms * w0.z,
                                                  __high2float(h_new.p1) * inv_rms * w0.w);
                normed.p2 = __floats2bfloat162_rn(__low2float(h_new.p2) * inv_rms * w1.x,
                                                  __high2float(h_new.p2) * inv_rms * w1.y);
                normed.p3 = __floats2bfloat162_rn(__low2float(h_new.p3) * inv_rms * w1.z,
                                                  __high2float(h_new.p3) * inv_rms * w1.w);
                seppia::kernels::l2::st16<seppia::kernels::l2::Evict::none>(
                    hc_norm_out + hc_vec_off, bf16x8_to_u4(normed), 0);
                if (q8_qs != nullptr) {
                    const std::size_t blk =
                        static_cast<std::size_t>(tc) * static_cast<std::size_t>(n_vec >> 2) +
                        static_cast<std::size_t>(tid >> 2);
                    emit_q8_1_lane4(normed, q8_qs + blk * 8, q8_ds + blk, tid & 3);
                }
            }
        }
    }
    seppia::kernels::pdl_trigger();
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots = false,
          bool HasCvec = false>
__global__ void __launch_bounds__(k_threads)
hc_post_combine_scalar_kernel(__nv_bfloat16* __restrict__ hc_state,
                              const float* __restrict__ block_f32,
                              const __nv_bfloat16* __restrict__ block_bf16,
                              const __nv_bfloat16* __restrict__ shared_out,
                              const __nv_bfloat16* __restrict__ shared_gate_logit,
                              const float* __restrict__ inject_w,
                              const float* __restrict__ next_norm_w,
                              __nv_bfloat16* __restrict__ hc_norm_out, int hidden, int hc_count,
                              float eps, const float* __restrict__ cvec_dir = nullptr,
                              const int32_t* __restrict__ slot_idx = nullptr, int top_k = 0,
                              int experts = 0) {
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const int c = tc - t * hc_count;
    const std::size_t hc_row = static_cast<std::size_t>(tc) * hidden;
    const std::size_t blk_row = static_cast<std::size_t>(t) * hidden;
    seppia::kernels::pdl_wait();
    const float inj = inject_w != nullptr ? inject_w[tc] : 1.0f;
    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    }

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        float blk = 0.0f;
        if constexpr (FromSlots) {
            const int slot_base = t * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int e = slot_idx[slot_base + k];
                if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
                    blk += block_f32[static_cast<std::size_t>(slot_base + k) * hidden + d];
                }
            }
            blk = __bfloat162float(__float2bfloat16_rn(blk));
        } else {
            blk = BlockIsF32 ? block_f32[blk_row + d] : __bfloat162float(block_bf16[blk_row + d]);
        }
        if constexpr (HasShared) {
            blk = __bfloat162float(
                __float2bfloat16_rn(fmaf(sh_g, __bfloat162float(shared_out[blk_row + d]), blk)));
        }
        const float res = __bfloat162float(hc_state[hc_row + d]);
        float val = fmaf(inj, blk, res);
        if constexpr (HasCvec) {
            val += cvec_dir[d];
        }
        const __nv_bfloat16 h_new = __float2bfloat16_rn(val);
        hc_state[hc_row + d] = h_new;
        if constexpr (WithNorm) {
            const float v = __bfloat162float(h_new);
            ss = fmaf(v, v, ss);
        }
    }

    if constexpr (WithNorm) {
        __shared__ float smem[k_threads >> 5];
        const float inv_rms =
            rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(hidden) + eps);
        const std::size_t w_off = static_cast<std::size_t>(c) * hidden;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
            const float v = __bfloat162float(hc_state[hc_row + d]);
            hc_norm_out[hc_row + d] = __float2bfloat16_rn(v * inv_rms * next_norm_w[w_off + d]);
        }
    }
    seppia::kernels::pdl_trigger();
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots, bool HasCvec,
          bool EvictHcState, int StreamsPerCta>
void launch_hc_post_combine_vec8(__nv_bfloat16* hc_state, const float* block_f32,
                                 const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                                 const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                                 const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                                 int hidden, int hc_count, float eps, bool use_pdl, bool emit_q8,
                                 int32_t* q8_qs, float* q8_ds, const float* cvec_dir,
                                 const int32_t* slot_idx, int top_k, int experts,
                                 cudaStream_t stream) {
    const unsigned vec_grid = static_cast<unsigned>(tokens * (hc_count / StreamsPerCta));
    CUDA_CHECK(seppia::kernels::pdl_launch(
        hc_post_combine_vec8_kernel<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec,
                                    EvictHcState, StreamsPerCta>,
        dim3(vec_grid), dim3(k_threads), 0, stream, use_pdl,
        reinterpret_cast<Bf16x8*>(hc_state), reinterpret_cast<const float4*>(block_f32),
        reinterpret_cast<const Bf16x8*>(block_bf16), reinterpret_cast<const Bf16x8*>(shared_out),
        shared_gate_logit, inject_w, reinterpret_cast<const float4*>(next_norm_w),
        reinterpret_cast<Bf16x8*>(hc_norm_out), hidden, hc_count, eps,
        emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr,
        reinterpret_cast<const float4*>(cvec_dir), slot_idx, top_k, experts, 0u));
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots = false,
          bool HasCvec = false>
bool launch_hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                            const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                            const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                            const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                            int hidden, int hc_count, float eps, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds, const float* cvec_dir = nullptr,
                            const int32_t* slot_idx = nullptr, int top_k = 0, int experts = 0) {
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    const bool aligned =
        is_aligned_16(hc_state) &&
        (!(BlockIsF32 || FromSlots) || is_aligned_16(block_f32)) &&
        ((BlockIsF32 || FromSlots) || is_aligned_16(block_bf16)) &&
        (!HasShared || is_aligned_16(shared_out)) &&
        (!WithNorm || (is_aligned_16(next_norm_w) && is_aligned_16(hc_norm_out))) &&
        (!HasCvec || is_aligned_16(cvec_dir));
    if (hidden > 0 && hidden <= 8 * k_threads && (hidden & 7) == 0 && aligned) {
        const bool emit_q8 = WithNorm && (q8_qs != nullptr) && (q8_ds != nullptr) &&
                             ((hidden & 255) == 0);
        if constexpr (FromSlots) {
            if (hc_count == 4 && tokens >= 128) {
                launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, true, HasCvec, false,
                                            4>(
                    hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                    next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8,
                    q8_qs, q8_ds, cvec_dir, slot_idx, top_k, experts, stream);
                return emit_q8;
            }
            if (hc_count == 4 && tokens >= 64) {
                launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, true, HasCvec, false,
                                            2>(
                    hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                    next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8,
                    q8_qs, q8_ds, cvec_dir, slot_idx, top_k, experts, stream);
                return emit_q8;
            }
        } else if (tokens >= 64) {
            launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, false, HasCvec, true, 1>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8, q8_qs,
                q8_ds, cvec_dir, slot_idx, top_k, experts, stream);
            return emit_q8;
        }
        launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec, false, 1>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8, q8_qs, q8_ds, cvec_dir,
            slot_idx, top_k, experts, stream);
        return emit_q8;
    }
    CUDA_CHECK(seppia::kernels::pdl_launch(
        hc_post_combine_scalar_kernel<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec>,
        dim3(grid), dim3(k_threads), 0, stream, use_pdl, hc_state, block_f32, block_bf16,
        shared_out, shared_gate_logit, inject_w, next_norm_w, hc_norm_out, hidden, hc_count, eps,
        cvec_dir, slot_idx, top_k, experts));
    return false;
}

template <bool HasShared, bool BlockIsF32, bool FromSlots = false>
bool dispatch_hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                              const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                              const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                              const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                              int hidden, int hc_count, float eps, cudaStream_t stream,
                              int32_t* q8_qs, float* q8_ds, const float* cvec_dir,
                              bool with_norm, const int32_t* slot_idx = nullptr, int top_k = 0,
                              int experts = 0) {
    if (cvec_dir != nullptr) {
        if (with_norm) {
            return launch_hc_post_combine<HasShared, BlockIsF32, true, FromSlots, true>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds,
                cvec_dir, slot_idx, top_k, experts);
        }
        return launch_hc_post_combine<HasShared, BlockIsF32, false, FromSlots, true>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, slot_idx,
            top_k, experts);
    }
    if (with_norm) {
        return launch_hc_post_combine<HasShared, BlockIsF32, true, FromSlots, false>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, nullptr, slot_idx,
            top_k, experts);
    }
    return launch_hc_post_combine<HasShared, BlockIsF32, false, FromSlots, false>(
        hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
        hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, nullptr, slot_idx, top_k,
        experts);
}

__global__ void __launch_bounds__(k_threads)
q_extract_rmsnorm_kernel(const __nv_bfloat16* __restrict__ qg, const float* __restrict__ q_norm_w,
                         __nv_bfloat16* __restrict__ q_out, int head_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int th = static_cast<int>(blockIdx.x);
    const std::size_t src_off = static_cast<std::size_t>(th) * (2 * head_dim);
    const std::size_t dst_off = static_cast<std::size_t>(th) * head_dim;
    const int tid = static_cast<int>(threadIdx.x);

    if (head_dim <= k_threads) {
        const float v = (tid < head_dim) ? __bfloat162float(qg[src_off + tid]) : 0.0f;
        const float inv_rms =
            rsqrtf(block_reduce_sum(v * v, smem) / static_cast<float>(head_dim) + eps);
        if (tid < head_dim) {
            q_out[dst_off + tid] = __float2bfloat16_rn(v * inv_rms * q_norm_w[tid]);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(head_dim) + eps);
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        q_out[dst_off + d] = __float2bfloat16_rn(v * inv_rms * q_norm_w[d]);
    }
}

template <class VecT>
__global__ void __launch_bounds__(k_threads)
split_cols_kernel(const VecT* __restrict__ src, VecT* __restrict__ dst_a, VecT* __restrict__ dst_b,
                  int tokens, int width_a, int width_b) {
    const int stride = width_a + width_b;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < width_a) dst_a[static_cast<std::size_t>(t) * width_a + c] = src[idx];
    else dst_b[static_cast<std::size_t>(t) * width_b + (c - width_a)] = src[idx];
}

template <class VecT>
__global__ void __launch_bounds__(k_threads)
split_qkv_kernel(const VecT* __restrict__ src, VecT* __restrict__ dst_q, VecT* __restrict__ dst_k,
                 VecT* __restrict__ dst_v, int tokens, int width_q, int width_k, int width_v) {
    const int stride = width_q + width_k + width_v;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < width_q) dst_q[static_cast<std::size_t>(t) * width_q + c] = src[idx];
    else if (c < width_q + width_k) {
        dst_k[static_cast<std::size_t>(t) * width_k + (c - width_q)] = src[idx];
    } else {
        dst_v[static_cast<std::size_t>(t) * width_v + (c - width_q - width_k)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
select_row_bf16_kernel(const __nv_bfloat16* __restrict__ src, int row_idx, int cols,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= cols) return;
    dst[idx] = src[static_cast<std::size_t>(row_idx) * cols + idx];
}

__global__ void __launch_bounds__(k_threads)
select_last_row_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                            const int32_t* __restrict__ active_rows_dev, int max_rows, int cols,
                            __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= cols) return;
    const int active = active_rows_dev != nullptr ? *active_rows_dev : max_rows;
    const int row_idx = max(0, min(active - 1, max_rows - 1));
    dst[idx] = src[static_cast<std::size_t>(row_idx) * cols + idx];
}

__global__ void __launch_bounds__(k_threads)
copy_strided_bf16_kernel(const __nv_bfloat16* __restrict__ src, int src_row_stride,
                         __nv_bfloat16* __restrict__ dst, int dst_row_stride, int rows, int cols,
                         uint32_t zero_opaque) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    kernels::pdl_wait_fenced(zero_opaque);
    const int total = rows * cols;
    if (idx < total) {
        const int r = idx / cols;
        const int c = idx - r * cols;
        dst[static_cast<int64_t>(r) * dst_row_stride + c] =
            src[static_cast<int64_t>(r) * src_row_stride + c];
    }
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_threads)
zero_inactive_rows_bf16_kernel(__nv_bfloat16* __restrict__ rows_bf16,
                               const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                               int cols, uint32_t pdl_tag) {
    (void)pdl_tag;
    kernels::pdl_wait();
    const int row = static_cast<int>(blockIdx.x);
    bool active = false;
    for (int b = 0; b < bucket_slots; ++b) {
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id >= 0 && row >= s.offset_rows && row < s.offset_rows + 1 + s.draft_tokens) {
            active = true;
            break;
        }
    }
    if (!active) {
        __nv_bfloat16* dst = rows_bf16 + static_cast<std::size_t>(row) * cols;
        const int tid = static_cast<int>(threadIdx.x);
        if ((cols & 7) == 0) {
            auto* dst4 = reinterpret_cast<uint4*>(dst);
            const int n4 = cols >> 3;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int i = tid; i < n4; i += k_threads) dst4[i] = z;
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            for (int i = tid; i < cols; i += k_threads) dst[i] = z;
        }
    }
    kernels::pdl_trigger();
}

}  // namespace

bool grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream,
                           int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const unsigned grid = static_cast<unsigned>(tokens * groups);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if (group_dim > 0 && group_dim <= 8 * k_threads && (group_dim & 7) == 0 &&
        is_aligned_16(x) && is_aligned_16(w) && is_aligned_16(out)) {
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((group_dim & 31) == 0);
        CUDA_CHECK(seppia::kernels::pdl_launch(
            grouped_rms_norm_bf16_vec8_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            reinterpret_cast<const Bf16x8*>(x), reinterpret_cast<const float4*>(w),
            reinterpret_cast<Bf16x8*>(out), groups, group_dim, eps, emit_q8 ? q8_qs : nullptr,
            emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr));
        return emit_q8;
    }
    CUDA_CHECK(seppia::kernels::pdl_launch(grouped_rms_norm_bf16_kernel, dim3(grid),
                                           dim3(k_threads), 0, stream, use_pdl, x, w, out, groups,
                                           group_dim, eps));
    return false;
}

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs, float* q8_ds, const float* cvec_dir) {
    if (tokens <= 0) return false;
    const bool has_shared = (shared_out != nullptr);
    const bool block_is_f32 = (block_f32 != nullptr);
    const bool with_norm = (next_norm_w != nullptr && hc_norm_out != nullptr);
    SEPPIA_CHECK(block_is_f32 || block_bf16 != nullptr,
                 "kernels::norm::hc_post_combine: missing block output");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "kernels::norm::hc_post_combine: missing shared_gate_logit");

    if (has_shared) {
        if (block_is_f32) {
            return dispatch_hc_post_combine<true, true>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds,
                cvec_dir, with_norm);
        }
        return dispatch_hc_post_combine<true, false>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm);
    }
    if (block_is_f32) {
        return dispatch_hc_post_combine<false, true>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm);
    }
    return dispatch_hc_post_combine<false, false>(
        hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
        hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm);
}

bool hc_post_combine_moe_slots(__nv_bfloat16* hc_state, const float* moe_slots_f32,
                               const int32_t* slot_idx, int top_k, int experts,
                               const __nv_bfloat16* shared_out,
                               const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                               const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                               int hidden, int hc_count, float eps, cudaStream_t stream,
                               int32_t* q8_qs, float* q8_ds, const float* cvec_dir) {
    if (tokens <= 0) return false;
    const bool has_shared = (shared_out != nullptr);
    const bool with_norm = (next_norm_w != nullptr && hc_norm_out != nullptr);
    SEPPIA_CHECK(moe_slots_f32 != nullptr && slot_idx != nullptr && top_k > 0 && experts > 0,
                 "kernels::norm::hc_post_combine_moe_slots: missing moe slot inputs");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "kernels::norm::hc_post_combine_moe_slots: missing shared_gate_logit");
    if (has_shared) {
        return dispatch_hc_post_combine<true, true, true>(
            hc_state, moe_slots_f32, nullptr, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm,
            slot_idx, top_k, experts);
    }
    return dispatch_hc_post_combine<false, true, true>(
        hc_state, moe_slots_f32, nullptr, shared_out, shared_gate_logit, inject_w, next_norm_w,
        hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm,
        slot_idx, top_k, experts);
}

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    q_extract_rmsnorm_kernel<<<grid, k_threads, 0, stream>>>(qg, q_norm_w, q_out, head_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_a & 7) == 0 && (cols_b & 7) == 0 && is_aligned_16(src) && is_aligned_16(dst_a) &&
        is_aligned_16(dst_b)) {
        const int vec_a = cols_a >> 3;
        const int vec_b = cols_b >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_a + vec_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_kernel<Bf16x8><<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_a),
            reinterpret_cast<Bf16x8*>(dst_b), tokens, vec_a, vec_b);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_a + cols_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_kernel<__nv_bfloat16><<<grid, k_threads, 0, stream>>>(src, dst_a, dst_b, tokens,
                                                                         cols_a, cols_b);
    }
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_q & 7) == 0 && (cols_k & 7) == 0 && (cols_v & 7) == 0 && is_aligned_16(src) &&
        is_aligned_16(dst_q) && is_aligned_16(dst_k) && is_aligned_16(dst_v)) {
        const int vec_q = cols_q >> 3;
        const int vec_k = cols_k >> 3;
        const int vec_v = cols_v >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_q + vec_k + vec_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_kernel<Bf16x8><<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_q),
            reinterpret_cast<Bf16x8*>(dst_k), reinterpret_cast<Bf16x8*>(dst_v), tokens, vec_q,
            vec_k, vec_v);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_q + cols_k + cols_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_kernel<__nv_bfloat16><<<grid, k_threads, 0, stream>>>(
            src, dst_q, dst_k, dst_v, tokens, cols_q, cols_k, cols_v);
    }
    CUDA_CHECK(cudaGetLastError());
}

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream) {
    if (cols <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(cols, k_threads));
    select_row_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, row_idx, cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void select_last_row_bf16(const __nv_bfloat16* src, const int32_t* active_rows_dev, int max_rows,
                          int cols, __nv_bfloat16* dst, cudaStream_t stream) {
    if (cols <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr,
                 "kernels::norm::select_last_row_bf16: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(cols, k_threads));
    select_last_row_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, active_rows_dev, max_rows,
                                                                cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void copy_strided_bf16(const __nv_bfloat16* src, int src_row_stride, __nv_bfloat16* dst,
                       int dst_row_stride, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr && src_row_stride >= cols &&
                     dst_row_stride >= cols,
                 "kernels::norm::copy_strided_bf16: invalid arguments");
    const int total = rows * cols;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(total, k_threads)));
    CUDA_CHECK(kernels::pdl_launch(copy_strided_bf16_kernel, grid, dim3(k_threads), 0, stream,
                                   kernels::pdl_device_enabled(), src, src_row_stride, dst,
                                   dst_row_stride, rows, cols, 0u));
}

void zero_inactive_rows_bf16(__nv_bfloat16* rows_bf16, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int batch_rows, int cols, cudaStream_t stream) {
    if (batch_rows <= 0 || cols <= 0 || bucket_slots <= 0) return;
    SEPPIA_CHECK(rows_bf16 != nullptr && slots_dev != nullptr,
                 "kernels::norm::zero_inactive_rows_bf16: null pointer");
    CUDA_CHECK(kernels::pdl_launch(zero_inactive_rows_bf16_kernel,
                                   dim3(static_cast<unsigned>(batch_rows)), dim3(k_threads), 0,
                                   stream, kernels::pdl_device_enabled(), rows_bf16, slots_dev,
                                   bucket_slots, cols, 0u));
}

}  // namespace seppia::kernels::norm
