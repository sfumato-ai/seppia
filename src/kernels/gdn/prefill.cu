#include "kernels/common/mma.cuh"
#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_head_dim = 128;
constexpr int k_chunk = 32;
constexpr int k_v_tile = 32;
constexpr int k_threads = 128;
constexpr int k_kp = k_head_dim + 8;
constexpr int k_pp = k_chunk + 8;
constexpr int k_k_exp = 14;
constexpr int k_q_exp = 17;

struct alignas(16) PrefillSmem {
    uint16_t k_hi[k_chunk][k_kp];
    uint16_t k_lo[k_chunk][k_kp];
    float v[k_chunk][k_v_tile + 1];
    union {
        struct {
            float a_mat[k_chunk][k_chunk + 1];
            float p_mat[k_chunk][k_chunk + 1];
        } gram;
        struct {
            uint16_t hi[k_v_tile][k_pp];
            uint16_t lo[k_v_tile][k_pp];
        } dd;
    } g;
    float cg[k_chunk];
    float beta[k_chunk];
    float exp_cg[k_chunk];
    float exp_dec[k_chunk];
    float inv_st;
    float inv_sp;
    float inv_sdd[2];
    union {
        struct {
            uint16_t hi[k_chunk][k_kp];
            uint16_t lo[k_chunk][k_kp];
        } q;
        struct {
            float x_red[k_v_tile][k_chunk];
            float qs_red[k_v_tile][k_chunk];
            uint16_t t_hi[k_chunk][k_pp];
            uint16_t t_lo[k_chunk][k_pp];
            uint16_t p_hi[k_chunk][k_pp];
            uint16_t p_lo[k_chunk][k_pp];
        } p2;
    } u;
};

static_assert(sizeof(PrefillSmem) <= 48 * 1024);

__device__ __forceinline__ int fp16_scale_exp(float amax) {
    if (!(amax > 1e-30f)) return 0;
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    return max(-110, min(110, 14 - e));
}

__device__ __forceinline__ float pow2_f32(int e) {
    return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

__device__ __forceinline__ void split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    const float2 r = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ void split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    split_f16x2(v.x * scale, v.y * scale, h0, l0);
    split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

// 3-pass split FP16 (lo*hi + hi*lo + hi*hi) gives 22-bit mantissa precision on FP16 Tensor Cores.
__device__ __forceinline__ void mma3_f16(float (&c)[4], const uint32_t (&ah)[4],
                                         const uint32_t (&al)[4], uint32_t bh0, uint32_t bh1,
                                         uint32_t bl0, uint32_t bl1) {
    mma_m16n8k16_f16(c, al, bh0, bh1);
    mma_m16n8k16_f16(c, ah, bl0, bl1);
    mma_m16n8k16_f16(c, ah, bh0, bh1);
}

__device__ __forceinline__ void load_norm_split_chunk(uint16_t (&dst_hi)[k_chunk][k_kp],
                                                      uint16_t (&dst_lo)[k_chunk][k_kp],
                                                      const __nv_bfloat16* __restrict__ src,
                                                      int stride, int hk, int chunk_start,
                                                      int valid, float eps, float extra_scale,
                                                      int hw, int hl) {
    const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int r = hw + rep * 8;
        if (r < valid) {
            const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim;
            const float4 v0 = detail::load_bf16x4(row + hl * 4);
            const float4 v1 = detail::load_bf16x4(row + 64 + hl * 4);
            const float ss = half_warp_reduce_sum(detail::dot4(v0, v0) + detail::dot4(v1, v1));
            const float inv = rsqrtf(ss + eps) * extra_scale;
            split_store4(&dst_hi[r][hl * 4], &dst_lo[r][hl * 4], v0, inv);
            split_store4(&dst_hi[r][64 + hl * 4], &dst_lo[r][64 + hl * 4], v1, inv);
        } else {
            *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = zero2;
        }
    }
}

__device__ __forceinline__ void prod_reg16x32_tril(const float (&a)[4][4], float s_a,
                                                   const uint16_t (&bh_m)[k_chunk][k_pp],
                                                   const uint16_t (&bl_m)[k_chunk][k_pp], int lane,
                                                   float (&c)[4][4]) {
    const int b_row = 8 * (lane >> 4) + (lane & 7);
    const int b_col = 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4], al[4];
        split_f16x2(a[2 * kk][0] * s_a, a[2 * kk][1] * s_a, ah[0], al[0]);
        split_f16x2(a[2 * kk][2] * s_a, a[2 * kk][3] * s_a, ah[1], al[1]);
        split_f16x2(a[2 * kk + 1][0] * s_a, a[2 * kk + 1][1] * s_a, ah[2], al[2]);
        split_f16x2(a[2 * kk + 1][2] * s_a, a[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
        for (int np = kk; np < 2; ++np) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4(bh, &bh_m[16 * np + b_row][16 * kk + b_col]);
            ldmatrix_x4(bl, &bl_m[16 * np + b_row][16 * kk + b_col]);
            mma3_f16(c[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(c[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

template <class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_chunk32_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
                       const float* state_in, float* state_out, OutT* __restrict__ out,
                       int k_heads, int v_heads, int v_per_k, int tokens, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int w_v = wid >> 1;
    const int w_k = wid & 1;
    const int v0 = w_v * 16;
    const int k0 = w_k * 64;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const std::size_t state_head_off =
        static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    float s[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (state_in) {
            const int c_col = k0 + 8 * j + 2 * tig;
            const std::size_t r0 = state_head_off +
                                   static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
            const std::size_t r1 = state_head_off +
                                   static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
            const float2 f0 = *reinterpret_cast<const float2*>(state_in + r0);
            const float2 f1 = *reinterpret_cast<const float2*>(state_in + r1);
            s[j][0] = f0.x;
            s[j][1] = f0.y;
            s[j][2] = f1.x;
            s[j][3] = f1.y;
        } else {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        }
    }

    __shared__ PrefillSmem smem;

    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);

    for (int chunk_start = 0; chunk_start < tokens; chunk_start += k_chunk) {
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk ? rem : k_chunk;

        if (tid < k_chunk) {
            const std::size_t gh = static_cast<std::size_t>(chunk_start + tid) * v_heads + h;
            const float g_val = tid < valid ? g[gh] : 0.0f;
            const float b_val = tid < valid ? beta[gh] : 0.0f;
            float cg = g_val;
#pragma unroll
            for (int off = 1; off < k_chunk; off <<= 1) {
                const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
                if (lane >= off) cg += prev;
            }
            const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
            smem.cg[tid] = cg;
            smem.beta[tid] = b_val;
            smem.exp_cg[tid] = expf(cg);
            smem.exp_dec[tid] = tid < valid ? expf(g_end - cg) : 0.0f;
        }

        load_norm_split_chunk(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, eps,
                              pow2_f32(k_k_exp), hw, hl);
        load_norm_split_chunk(smem.u.q.hi, smem.u.q.lo, q, q_stride, hk, chunk_start, valid, eps,
                              inv_sqrt_d * pow2_f32(k_q_exp), hw, hl);

#pragma unroll
        for (int rep = 0; rep < 8; ++rep) {
            const int idx = tid + rep * k_threads;
            const int vr = idx >> 5;
            const int vc = idx & 31;
            smem.v[vr][vc] =
                vr < valid
                    ? __bfloat162float(v[static_cast<std::size_t>(chunk_start + vr) * v_stride +
                                         static_cast<std::size_t>(h) * k_head_dim + j0 + vc])
                    : 0.0f;
        }
        __syncthreads();

        {
            const int pr = wid >> 1;
            const int mt = wid & 1;
            const uint16_t (&ah_m)[k_chunk][k_kp] = pr ? smem.u.q.hi : smem.k_hi;
            const uint16_t (&al_m)[k_chunk][k_kp] = pr ? smem.u.q.lo : smem.k_lo;
            const float descale = pr ? pow2_f32(-(k_q_exp + k_k_exp)) : pow2_f32(-2 * k_k_exp);
            const int np_end = mt + 1;
            for (int np = 0; np < np_end; ++np) {
                float c0[4] = {};
                float c1[4] = {};
#pragma unroll
                for (int kk = 0; kk < k_head_dim / 16; ++kk) {
                    uint32_t ah[4], al[4], bh[4], bl[4];
                    ldmatrix_x4(ah, &ah_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                    ldmatrix_x4(al, &al_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                    ldmatrix_x4(bh, &smem.k_hi[16 * np + b_row_ld][16 * kk + b_col_ld]);
                    ldmatrix_x4(bl, &smem.k_lo[16 * np + b_row_ld][16 * kk + b_col_ld]);
                    mma3_f16(c0, ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma3_f16(c1, ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                const float* cs[2] = {c0, c1};
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int q_i = 0; q_i < 4; ++q_i) {
                        const int t = 16 * mt + gid + 8 * (q_i >> 1);
                        const int i = 16 * np + 8 * nt + 2 * tig + (q_i & 1);
                        if (pr == 0) {
                            if (i < t) {
                                smem.g.gram.a_mat[t][i] =
                                    smem.beta[t] * expf(smem.cg[t] - smem.cg[i]) *
                                    (cs[nt][q_i] * descale);
                            }
                        } else if (i <= t) {
                            smem.g.gram.p_mat[t][i] =
                                expf(smem.cg[t] - smem.cg[i]) * (cs[nt][q_i] * descale);
                        }
                    }
                }
            }
        }

        float ms[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                ms[q_i] = fmaxf(ms[q_i], fabsf(s[j][q_i]));
            }
        }
        const int es = fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3]))));
        const float s_a = pow2_f32(es);
        float xt[4][4] = {};
        float qs[4][4] = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t ah[4], al[4];
            split_f16x2(s[2 * kk][0] * s_a, s[2 * kk][1] * s_a, ah[0], al[0]);
            split_f16x2(s[2 * kk][2] * s_a, s[2 * kk][3] * s_a, ah[1], al[1]);
            split_f16x2(s[2 * kk + 1][0] * s_a, s[2 * kk + 1][1] * s_a, ah[2], al[2]);
            split_f16x2(s[2 * kk + 1][2] * s_a, s[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t bh[4], bl[4];
                ldmatrix_x4(bh, &smem.k_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                ldmatrix_x4(bl, &smem.k_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                mma3_f16(xt[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_f16(xt[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                ldmatrix_x4(bh, &smem.u.q.hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                ldmatrix_x4(bl, &smem.u.q.lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
                mma3_f16(qs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_f16(qs[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        const float descale_x = pow2_f32(-(k_k_exp + es));
        const float descale_q = pow2_f32(-(k_q_exp + es));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                xt[nt][q_i] *= descale_x;
                qs[nt][q_i] *= descale_q;
            }
        }
        __syncthreads();

        if (w_k == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                smem.u.p2.x_red[v0 + gid][t0] = xt[nt][0];
                smem.u.p2.x_red[v0 + gid][t0 + 1] = xt[nt][1];
                smem.u.p2.x_red[v0 + gid + 8][t0] = xt[nt][2];
                smem.u.p2.x_red[v0 + gid + 8][t0 + 1] = xt[nt][3];
                smem.u.p2.qs_red[v0 + gid][t0] = qs[nt][0];
                smem.u.p2.qs_red[v0 + gid][t0 + 1] = qs[nt][1];
                smem.u.p2.qs_red[v0 + gid + 8][t0] = qs[nt][2];
                smem.u.p2.qs_red[v0 + gid + 8][t0 + 1] = qs[nt][3];
            }
            if (wid == 1) {
                float tv[k_chunk];
                tv[0] = lane == 0 ? 1.0f : 0.0f;
#pragma unroll
                for (int t = 1; t < k_chunk; ++t) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        acc = fmaf(-smem.g.gram.a_mat[t][j], tv[j], acc);
                    }
                    tv[t] = lane < t ? acc : (lane == t ? 1.0f : 0.0f);
                }
                float mt4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
                }
                const int et = fp16_scale_exp(
                    warp_reduce_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
                const float sT = pow2_f32(et);
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    const float x = tv[t] * sT;
                    const __half hi = __float2half_rn(x);
                    smem.u.p2.t_hi[t][lane] = __half_as_ushort(hi);
                    smem.u.p2.t_lo[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
                }
                if (lane == 0) smem.inv_st = pow2_f32(-et);
            } else {
                float pv[k_chunk];
                float mp4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    const float val = lane <= t ? smem.g.gram.p_mat[t][lane] : 0.0f;
                    pv[t] = val;
                    mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
                }
                const int ep = fp16_scale_exp(
                    warp_reduce_max(fmaxf(fmaxf(mp4[0], mp4[1]), fmaxf(mp4[2], mp4[3]))));
                const float sP = pow2_f32(ep);
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    const float x = pv[t] * sP;
                    const __half hi = __float2half_rn(x);
                    smem.u.p2.p_hi[t][lane] = __half_as_ushort(hi);
                    smem.u.p2.p_lo[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
                }
                if (lane == 0) smem.inv_sp = pow2_f32(-ep);
            }
        }
        __syncthreads();

        if (w_k == 0) {
            float yt[4][4];
            float my[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                const int t1 = t0 + 1;
                const float b0 = smem.beta[t0];
                const float b1 = smem.beta[t1];
                const float e0 = smem.exp_cg[t0];
                const float e1 = smem.exp_cg[t1];

                const float x0 = xt[nt][0] + smem.u.p2.x_red[v0 + gid][t0];
                const float x1 = xt[nt][1] + smem.u.p2.x_red[v0 + gid][t1];
                const float x2 = xt[nt][2] + smem.u.p2.x_red[v0 + gid + 8][t0];
                const float x3 = xt[nt][3] + smem.u.p2.x_red[v0 + gid + 8][t1];

                qs[nt][0] += smem.u.p2.qs_red[v0 + gid][t0];
                qs[nt][1] += smem.u.p2.qs_red[v0 + gid][t1];
                qs[nt][2] += smem.u.p2.qs_red[v0 + gid + 8][t0];
                qs[nt][3] += smem.u.p2.qs_red[v0 + gid + 8][t1];

                yt[nt][0] = b0 * fmaf(-e0, x0, smem.v[t0][v0 + gid]);
                yt[nt][1] = b1 * fmaf(-e1, x1, smem.v[t1][v0 + gid]);
                yt[nt][2] = b0 * fmaf(-e0, x2, smem.v[t0][v0 + gid + 8]);
                yt[nt][3] = b1 * fmaf(-e1, x3, smem.v[t1][v0 + gid + 8]);
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) my[q_i] = fmaxf(my[q_i], fabsf(yt[nt][q_i]));
            }

            const int ey =
                fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(my[0], my[1]), fmaxf(my[2], my[3]))));
            float dt[4][4] = {};
            prod_reg16x32_tril(yt, pow2_f32(ey), smem.u.p2.t_hi, smem.u.p2.t_lo, lane, dt);
            const float s_yt = pow2_f32(-ey) * smem.inv_st;
            float md[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    dt[nt][q_i] *= s_yt;
                    md[q_i] = fmaxf(md[q_i], fabsf(dt[nt][q_i]));
                }
            }

            const int ed =
                fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(md[0], md[1]), fmaxf(md[2], md[3]))));
            float intra[4][4] = {};
            prod_reg16x32_tril(dt, pow2_f32(ed), smem.u.p2.p_hi, smem.u.p2.p_lo, lane, intra);
            const float s_dp = pow2_f32(-ed) * smem.inv_sp;

            float dd[4][4];
            float mdd[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                const int t1 = t0 + 1;
                const float e0 = smem.exp_cg[t0];
                const float e1 = smem.exp_cg[t1];
                if (t0 < valid) {
                    const std::size_t base0 =
                        (static_cast<std::size_t>(chunk_start + t0) * v_heads + h) * k_head_dim +
                        j0 + v0 + gid;
                    detail::store_out<OutT>(out + base0, fmaf(intra[nt][0], s_dp, e0 * qs[nt][0]));
                    detail::store_out<OutT>(out + base0 + 8, fmaf(intra[nt][2], s_dp, e0 * qs[nt][2]));
                }
                if (t1 < valid) {
                    const std::size_t base1 =
                        (static_cast<std::size_t>(chunk_start + t1) * v_heads + h) * k_head_dim +
                        j0 + v0 + gid;
                    detail::store_out<OutT>(out + base1, fmaf(intra[nt][1], s_dp, e1 * qs[nt][1]));
                    detail::store_out<OutT>(out + base1 + 8, fmaf(intra[nt][3], s_dp, e1 * qs[nt][3]));
                }
                const float d0 = smem.exp_dec[t0];
                const float d1 = smem.exp_dec[t1];
                dd[nt][0] = dt[nt][0] * d0;
                dd[nt][1] = dt[nt][1] * d1;
                dd[nt][2] = dt[nt][2] * d0;
                dd[nt][3] = dt[nt][3] * d1;
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) mdd[q_i] = fmaxf(mdd[q_i], fabsf(dd[nt][q_i]));
            }

            const int edd =
                fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(mdd[0], mdd[1]), fmaxf(mdd[2], mdd[3]))));
            const float s_dd = pow2_f32(edd);
            if (lane == 0) smem.inv_sdd[w_v] = pow2_f32(-edd);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                uint32_t h0, l0, h1, l1;
                split_f16x2(dd[nt][0] * s_dd, dd[nt][1] * s_dd, h0, l0);
                split_f16x2(dd[nt][2] * s_dd, dd[nt][3] * s_dd, h1, l1);
                *reinterpret_cast<uint32_t*>(&smem.g.dd.hi[v0 + gid][t0]) = h0;
                *reinterpret_cast<uint32_t*>(&smem.g.dd.lo[v0 + gid][t0]) = l0;
                *reinterpret_cast<uint32_t*>(&smem.g.dd.hi[v0 + gid + 8][t0]) = h1;
                *reinterpret_cast<uint32_t*>(&smem.g.dd.lo[v0 + gid + 8][t0]) = l1;
            }
        }
        __syncthreads();

        float upd[8][4] = {};
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t ah[4], al[4];
            ldmatrix_x4(ah, &smem.g.dd.hi[v0 + a_row_ld][16 * kk + a_col_ld]);
            ldmatrix_x4(al, &smem.g.dd.lo[v0 + a_row_ld][16 * kk + a_col_ld]);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t bh[4], bl[4];
                ldmatrix_x4_trans(bh, &smem.k_hi[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
                ldmatrix_x4_trans(bl, &smem.k_lo[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
                mma3_f16(upd[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_f16(upd[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        const float chunk_decay = expf(smem.cg[valid - 1]);
        const float s_upd = smem.inv_sdd[w_v] * pow2_f32(-k_k_exp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                s[j][q_i] = fmaf(upd[j][q_i], s_upd, s[j][q_i] * chunk_decay);
            }
        }

        if (chunk_start + k_chunk < tokens) __syncthreads();
    }

    if (state_out) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c_col = k0 + 8 * j + 2 * tig;
            const std::size_t r0 = state_head_off +
                                   static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
            const std::size_t r1 = state_head_off +
                                   static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
            *reinterpret_cast<float2*>(state_out + r0) = make_float2(s[j][0], s[j][1]);
            *reinterpret_cast<float2*>(state_out + r1) = make_float2(s[j][2], s[j][3]);
        }
    }
}

template <class OutT>
void launch_prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    OutT* out, int tokens, cudaStream_t stream) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (tokens == 0) return;
    if (!g || !beta) {
        throw std::invalid_argument("gdn::prefill: null g or beta pointer");
    }
    if (shape.head_dim != k_head_dim) {
        recurrent_step(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out,
                       out, tokens, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(k_head_dim / k_v_tile));
    if (shape.head_map == HeadMap::tiled) {
        prefill_chunk32_kernel<OutT, true><<<grid, k_threads, 0, stream>>>(
            q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    } else {
        prefill_chunk32_kernel<OutT, false><<<grid, k_threads, 0, stream>>>(
            q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream) {
    launch_prefill<float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                          state_out, out, tokens, stream);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream) {
    launch_prefill<__nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream);
}

}  // namespace seppia::kernels::gdn
