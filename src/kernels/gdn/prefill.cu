#include "kernels/common/mma.cuh"
#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda_check.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_head_dim = 128;
constexpr int k_chunk = 32;
constexpr int k_v_tile = 32;
constexpr int k_scan_v_tile = 16;
constexpr int k_threads = 128;
constexpr int k_kp = k_head_dim + 8;
constexpr int k_pp = k_chunk + 8;
constexpr int k_k_exp = 14;
constexpr int k_q_exp = 17;
constexpr int k_two_stage_min_tokens = 128;

struct alignas(16) ChunkWy {
    uint16_t t_hi[k_chunk][k_chunk];
    uint16_t t_lo[k_chunk][k_chunk];
    uint16_t p_hi[k_chunk][k_chunk];
    uint16_t p_lo[k_chunk][k_chunk];
    float beta[k_chunk];
    float exp_cg[k_chunk];
    float exp_dec[k_chunk];
    float k_inv[k_chunk];
    float q_inv[k_chunk];
    float inv_st;
    float inv_sp;
    float chunk_decay;
    float pad;
};

static_assert((sizeof(ChunkWy) & 15u) == 0u);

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

struct alignas(16) PrepWySmem {
    uint16_t k_hi[k_chunk][k_kp];
    uint16_t k_lo[k_chunk][k_kp];
    uint16_t q_hi[k_chunk][k_kp];
    uint16_t q_lo[k_chunk][k_kp];
    float raw_kk[k_chunk][k_chunk + 1];
    float raw_qk[k_chunk][k_chunk + 1];
    float k_inv[k_chunk];
    float q_inv[k_chunk];
};

static_assert(sizeof(PrepWySmem) <= 48 * 1024);

struct alignas(16) ScanWySmem {
    uint16_t k[2][k_chunk * k_head_dim];
    uint16_t t_hi[3 * 256];
    uint16_t t_lo[3 * 256];
    uint16_t p_hi[3 * 256];
    uint16_t p_lo[3 * 256];
    uint4 dd_b[2][2][32];
    __nv_bfloat16 v[k_chunk][k_scan_v_tile];
    float inv_st;
    float inv_sp;
    float chunk_decay;
    float inv_syt0[2];
    float inv_sdt0[2];
    float inv_sdd[2][2];
    float pad;
    alignas(16) union {
        uint16_t q[k_chunk * k_head_dim];
        struct {
            float x_red[2][k_chunk][8];
            float qs_red[2][k_chunk][8];
            uint4 yt_b[2][32];
            uint4 dt_b[2][32];
        } p2;
    } u;
};

// Keeps 3 CTAs/SM resident within the 100 KB SMEM budget on sm_86/sm_89/sm_120.
static_assert(sizeof(ScanWySmem) * 3 <= 100 * 1024);

__device__ __forceinline__ int swiz16(int row, int c2) {
    return row * 16 + ((c2 ^ ((row >> 2) & 1)) << 3);
}

__device__ __forceinline__ int float_exp_clamped(float x) {
    if (!(x > 0.0f)) return 0;
    const int e = static_cast<int>((__float_as_uint(x) >> 23) & 0xFFu) - 127;
    return max(-110, min(110, e));
}

__device__ __forceinline__ void mma2_f16_ab(float (&c)[4], const uint32_t (&a)[4], uint32_t bh0,
                                            uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    mma_m16n8k16_f16(c, a, bl0, bl1);
    mma_m16n8k16_f16(c, a, bh0, bh1);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_pow2(uint4 u, float pow2_scale) {
    const __half2 h0 =
        __floats2half2_rn(bf16_lo_to_f32(u.x) * pow2_scale, bf16_hi_to_f32(u.x) * pow2_scale);
    const __half2 h1 =
        __floats2half2_rn(bf16_lo_to_f32(u.y) * pow2_scale, bf16_hi_to_f32(u.y) * pow2_scale);
    const __half2 h2 =
        __floats2half2_rn(bf16_lo_to_f32(u.z) * pow2_scale, bf16_hi_to_f32(u.z) * pow2_scale);
    const __half2 h3 =
        __floats2half2_rn(bf16_lo_to_f32(u.w) * pow2_scale, bf16_hi_to_f32(u.w) * pow2_scale);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
}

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

// 3-pass split FP16 (lo*hi + hi*lo + hi*hi) gives 22-bit mantissa precision on FP16 Tensor Cores.
__device__ __forceinline__ void mma3_f16(float (&c)[4], const uint32_t (&ah)[4],
                                         const uint32_t (&al)[4], uint32_t bh0, uint32_t bh1,
                                         uint32_t bl0, uint32_t bl1) {
    mma_m16n8k16_f16(c, al, bh0, bh1);
    mma_m16n8k16_f16(c, ah, bl0, bl1);
    mma_m16n8k16_f16(c, ah, bh0, bh1);
}

template <class StateT>
__device__ __forceinline__ float2 load_state_pair(const StateT* p) {
    if constexpr (std::is_same_v<StateT, __half>) {
        return __half22float2(*reinterpret_cast<const __half2*>(p));
    } else {
        return *reinterpret_cast<const float2*>(p);
    }
}

template <class StateT>
__device__ __forceinline__ void store_state_pair(StateT* p, float x, float y) {
    if constexpr (std::is_same_v<StateT, __half>) {
        *reinterpret_cast<__half2*>(p) = __floats2half2_rn(x, y);
    } else {
        *reinterpret_cast<float2*>(p) = make_float2(x, y);
    }
}

__device__ __forceinline__ void split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    split_f16x2(v.x * scale, v.y * scale, h0, l0);
    split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ void load_norm_split_chunk(uint16_t (&dst_hi)[k_chunk][k_kp],
                                                      uint16_t (&dst_lo)[k_chunk][k_kp],
                                                      const __nv_bfloat16* __restrict__ src,
                                                      int stride, int hk, int chunk_start,
                                                      int valid, float eps, float extra_scale,
                                                      int hw, int hl, float* inv_out = nullptr) {
    const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int r = hw + rep * 8;
        if (r < valid) {
            const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim;
            const float4 v0 = load_bf16x4(row + hl * 4);
            const float4 v1 = load_bf16x4(row + 64 + hl * 4);
            const float ss = half_warp_reduce_sum(dot4(v0, v0) + dot4(v1, v1));
            const float inv = rsqrtf(ss + eps) * extra_scale;
            if (inv_out && hl == 0) inv_out[r] = inv;
            split_store4(&dst_hi[r][hl * 4], &dst_lo[r][hl * 4], v0, inv);
            split_store4(&dst_hi[r][64 + hl * 4], &dst_lo[r][64 + hl * 4], v1, inv);
        } else {
            if (inv_out && hl == 0) inv_out[r] = 0.0f;
            *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = zero2;
        }
    }
}

__device__ __forceinline__ uint4 load_bf16x8_safe(const __nv_bfloat16* ptr, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(ptr);
    const uint2 u0 = *reinterpret_cast<const uint2*>(ptr);
    const uint2 u1 = *reinterpret_cast<const uint2*>(ptr + 4);
    return make_uint4(u0.x, u0.y, u1.x, u1.y);
}

template <bool Swizzled>
__device__ __forceinline__ void prod_reg16x32_tril(const float (&a)[4][4], float s_a,
                                                   const uint16_t* bh_m, const uint16_t* bl_m,
                                                   int lane, float (&c)[4][4]) {
    const int b_row = 8 * (lane >> 4) + (lane & 7);
    const int b_c4 = (lane >> 3) & 1;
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
            const int off = (16 * np + b_row) * k_pp + 16 * kk + 8 * b_c4;
            ldmatrix_x4(bh, bh_m + off);
            ldmatrix_x4(bl, bl_m + off);
            mma3_f16(c[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(c[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

template <class StateT, int NCols = 8>
__device__ __forceinline__ void load_state_tile(const StateT* state_in,
                                                std::size_t state_head_off, int j0, int v0, int k0,
                                                int gid, int tig, float (&s)[NCols][4]) {
#pragma unroll
    for (int j = 0; j < NCols; ++j) {
        if (state_in) {
            const int c_col = k0 + 8 * j + 2 * tig;
            const std::size_t r0 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
            const std::size_t r1 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
            const float2 f0 = load_state_pair<StateT>(state_in + r0);
            const float2 f1 = load_state_pair<StateT>(state_in + r1);
            s[j][0] = f0.x;
            s[j][1] = f0.y;
            s[j][2] = f1.x;
            s[j][3] = f1.y;
        } else {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        }
    }
}

template <class StateT, int NCols = 8>
__device__ __forceinline__ void store_state_tile(StateT* state_out, std::size_t state_head_off,
                                                 int j0, int v0, int k0, int gid, int tig,
                                                 const float (&s)[NCols][4]) {
    if (!state_out) return;
#pragma unroll
    for (int j = 0; j < NCols; ++j) {
        const int c_col = k0 + 8 * j + 2 * tig;
        const std::size_t r0 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
        store_state_pair<StateT>(state_out + r0, s[j][0], s[j][1]);
        store_state_pair<StateT>(state_out + r1, s[j][2], s[j][3]);
    }
}

template <int Stride>
__device__ __forceinline__ float split_store_col32(const float (&v)[k_chunk],
                                                   const float (&m4)[4],
                                                   uint16_t (&hi_dst)[k_chunk][Stride],
                                                   uint16_t (&lo_dst)[k_chunk][Stride], int lane) {
    const int e =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]))));
    const float sc = pow2_f32(e);
#pragma unroll
    for (int t = 0; t < k_chunk; ++t) {
        const float x = v[t] * sc;
        const __half hi = __float2half_rn(x);
        hi_dst[t][lane] = __half_as_ushort(hi);
        lo_dst[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    return pow2_f32(-e);
}

__device__ __forceinline__ void mma_state_kq(
    const float (&s)[8][4], const uint16_t (&k_hi)[k_chunk][k_kp],
    const uint16_t (&k_lo)[k_chunk][k_kp], const uint16_t (&q_hi)[k_chunk][k_kp],
    const uint16_t (&q_lo)[k_chunk][k_kp], int k0, int b_row_ld, int b_col_ld,
    float (&xt)[4][4], float (&qs)[4][4]) {
    float ms[4] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) ms[q_i] = fmaxf(ms[q_i], fabsf(s[j][q_i]));
    }
    const int es =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3]))));
    const float s_a = pow2_f32(es);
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
            ldmatrix_x4(bh, &k_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            ldmatrix_x4(bl, &k_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            mma3_f16(xt[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(xt[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            ldmatrix_x4(bh, &q_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            ldmatrix_x4(bl, &q_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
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
}

template <bool Swizzled, class OutT>
__device__ __forceinline__ void emit_chunk_outputs(
    int valid, int chunk_start, int h, int v_heads, int j0, int v0, int gid, int tig, int lane,
    const float (&yt)[4][4], const float (&my)[4], const float (&qs)[4][4],
    const float (&exp_cg)[k_chunk], const float (&exp_dec)[k_chunk], const uint16_t* t_hi,
    const uint16_t* t_lo, const uint16_t* p_hi, const uint16_t* p_lo, float inv_st, float inv_sp,
    OutT* __restrict__ out, uint16_t* dd_hi, uint16_t* dd_lo, float& inv_sdd) {
    const int ey =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(my[0], my[1]), fmaxf(my[2], my[3]))));
    float dt[4][4] = {};
    prod_reg16x32_tril<Swizzled>(yt, pow2_f32(ey), t_hi, t_lo, lane, dt);
    const float s_yt = pow2_f32(-ey) * inv_st;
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
    prod_reg16x32_tril<Swizzled>(dt, pow2_f32(ed), p_hi, p_lo, lane, intra);
    const float s_dp = pow2_f32(-ed) * inv_sp;

    float dd[4][4];
    float mdd[4] = {};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = 8 * nt + 2 * tig;
        const int t1 = t0 + 1;
        const float e0 = exp_cg[t0];
        const float e1 = exp_cg[t1];
        if (t0 < valid) {
            const std::size_t base0 =
                (static_cast<std::size_t>(chunk_start + t0) * v_heads + h) * k_head_dim + j0 + v0 +
                gid;
            detail::store_out<OutT>(out + base0, fmaf(intra[nt][0], s_dp, e0 * qs[nt][0]));
            detail::store_out<OutT>(out + base0 + 8, fmaf(intra[nt][2], s_dp, e0 * qs[nt][2]));
        }
        if (t1 < valid) {
            const std::size_t base1 =
                (static_cast<std::size_t>(chunk_start + t1) * v_heads + h) * k_head_dim + j0 + v0 +
                gid;
            detail::store_out<OutT>(out + base1, fmaf(intra[nt][1], s_dp, e1 * qs[nt][1]));
            detail::store_out<OutT>(out + base1 + 8, fmaf(intra[nt][3], s_dp, e1 * qs[nt][3]));
        }
        const float d0 = exp_dec[t0];
        const float d1 = exp_dec[t1];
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
    if (lane == 0) inv_sdd = pow2_f32(-edd);
    __syncwarp();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        uint32_t ph0, pl0, ph1, pl1;
        split_f16x2(dd[nt][0] * s_dd, dd[nt][1] * s_dd, ph0, pl0);
        split_f16x2(dd[nt][2] * s_dd, dd[nt][3] * s_dd, ph1, pl1);
        const int d0 = (v0 + gid) * k_pp + 8 * nt + 2 * tig;
        const int d1 = (v0 + gid + 8) * k_pp + 8 * nt + 2 * tig;
        *reinterpret_cast<uint32_t*>(dd_hi + d0) = ph0;
        *reinterpret_cast<uint32_t*>(dd_lo + d0) = pl0;
        *reinterpret_cast<uint32_t*>(dd_hi + d1) = ph1;
        *reinterpret_cast<uint32_t*>(dd_lo + d1) = pl1;
    }
}

__device__ __forceinline__ void update_state_tile(
    const uint16_t (&dd_hi)[k_v_tile][k_pp], const uint16_t (&dd_lo)[k_v_tile][k_pp],
    const uint16_t (&k_hi)[k_chunk][k_kp], const uint16_t (&k_lo)[k_chunk][k_kp], int v0, int k0,
    int a_row_ld, int a_col_ld, float inv_sdd, float chunk_decay, float (&s)[8][4]) {
    float upd[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4], al[4];
        ldmatrix_x4(ah, &dd_hi[v0 + a_row_ld][16 * kk + a_col_ld]);
        ldmatrix_x4(al, &dd_lo[v0 + a_row_ld][16 * kk + a_col_ld]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4_trans(bh, &k_hi[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
            ldmatrix_x4_trans(bl, &k_lo[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
            mma3_f16(upd[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(upd[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
    const float s_upd = inv_sdd * pow2_f32(-k_k_exp);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            s[j][q_i] = fmaf(upd[j][q_i], s_upd, s[j][q_i] * chunk_decay);
        }
    }
}

template <bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_prep_wy_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       int q_stride, int k_stride, const float* __restrict__ g,
                       const float* __restrict__ beta, ChunkWy* __restrict__ wy_buf, int k_heads,
                       int v_heads, int v_per_k, int tokens, int num_chunks, float eps) {
    const int hk = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    const int chunk_start = c * k_chunk;
    const int rem = tokens - chunk_start;
    const int valid = rem < k_chunk ? rem : k_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ PrepWySmem smem;

    load_norm_split_chunk(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, eps,
                          pow2_f32(k_k_exp), hw, hl, smem.k_inv);
    load_norm_split_chunk(smem.q_hi, smem.q_lo, q, q_stride, hk, chunk_start, valid, eps,
                          inv_sqrt_d * pow2_f32(k_q_exp), hw, hl, smem.q_inv);
    __syncthreads();

    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);

    {
        const int pr = wid >> 1;
        const int mt = wid & 1;
        const uint16_t (&ah_m)[k_chunk][k_kp] = pr ? smem.q_hi : smem.k_hi;
        const uint16_t (&al_m)[k_chunk][k_kp] = pr ? smem.q_lo : smem.k_lo;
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
                        if (i < t) smem.raw_kk[t][i] = cs[nt][q_i] * descale;
                    } else if (i <= t) {
                        smem.raw_qk[t][i] = cs[nt][q_i] * descale;
                    }
                }
            }
        }
    }
    __syncthreads();

    const int hp = wid >> 1;
    const int is_p = wid & 1;
    for (int pk = 0; pk < v_per_k; pk += 2) {
        if (pk + hp >= v_per_k) break;
        const int h = k_tiled_heads ? ((pk + hp) * k_heads + hk) : (hk * v_per_k + pk + hp);
        const std::size_t gh = static_cast<std::size_t>(chunk_start + lane) * v_heads + h;
        const float g_val = lane < valid ? g[gh] : 0.0f;
        const float b_val = lane < valid ? beta[gh] : 0.0f;
        float cg = g_val;
#pragma unroll
        for (int off = 1; off < k_chunk; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
            if (lane >= off) cg += prev;
        }
        const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
        ChunkWy& dst = wy_buf[static_cast<std::size_t>(h) * num_chunks + c];

        if (is_p == 0) {
            dst.beta[lane] = b_val;
            dst.exp_cg[lane] = expf(cg);
            dst.exp_dec[lane] = lane < valid ? expf(g_end - cg) : 0.0f;
            dst.k_inv[lane] = smem.k_inv[lane];
            dst.q_inv[lane] = smem.q_inv[lane];

            float tv[k_chunk];
            tv[0] = lane == 0 ? 1.0f : 0.0f;
#pragma unroll
            for (int t = 1; t < k_chunk; ++t) {
                const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t);
                const float b_t = __shfl_sync(0xFFFFFFFFu, b_val, t);
                const float a_lane =
                    lane < t ? (b_t * expf(cg_t - cg) * smem.raw_kk[t][lane]) : 0.0f;
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < t; ++j) {
                    acc = fmaf(-__shfl_sync(0xFFFFFFFFu, a_lane, j), tv[j], acc);
                }
                tv[t] = lane < t ? acc : (lane == t ? 1.0f : 0.0f);
            }
            float mt4[4] = {};
#pragma unroll
            for (int t = 0; t < k_chunk; ++t) {
                mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
            }
            const float inv_st = split_store_col32(tv, mt4, dst.t_hi, dst.t_lo, lane);
            if (lane == 0) {
                dst.inv_st = inv_st;
                dst.chunk_decay = expf(g_end);
            }
        } else {
            float pv[k_chunk];
            float mp4[4] = {};
#pragma unroll
            for (int t = 0; t < k_chunk; ++t) {
                const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t);
                const float val = lane <= t ? (expf(cg_t - cg) * smem.raw_qk[t][lane]) : 0.0f;
                pv[t] = val;
                mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
            }
            const float inv_sp = split_store_col32(pv, mp4, dst.p_hi, dst.p_lo, lane);
            if (lane == 0) dst.inv_sp = inv_sp;
        }
    }
}

__device__ __forceinline__ uint4 split_pack_b16x8(const float (&v)[4], float scale) {
    uint32_t h0, l0, h1, l1;
    split_f16x2(v[0] * scale, v[1] * scale, h0, l0);
    split_f16x2(v[2] * scale, v[3] * scale, h1, l1);
    return make_uint4(movmatrix_x1(h0), movmatrix_x1(h1), movmatrix_x1(l0), movmatrix_x1(l1));
}

__device__ __forceinline__ void mma3_tile16(float (&c)[4], const uint16_t* th, const uint16_t* tl,
                                            int tile, int a_row_ld, int a_c2, uint4 b) {
    uint32_t ah[4], al[4];
    const int off = tile * 256 + swiz16(a_row_ld, a_c2);
    ldmatrix_x4(ah, th + off);
    ldmatrix_x4(al, tl + off);
    mma3_f16(c, ah, al, b.x, b.y, b.z, b.w);
}

template <class StateT, class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 4)
prefill_scan_wy_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const ChunkWy* __restrict__ wy_buf, const StateT* state_in,
                       StateT* state_out, OutT* __restrict__ out, int k_heads, int v_heads,
                       int v_per_k, int tokens, int num_chunks) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_scan_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wv = wid >> 1;
    const int wk = wid & 1;
    const int v0 = wv * 8;
    const int k0 = wk * 64;
    const int k0_c = wk * 8;

    const std::size_t state_head_off = static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    float s[4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (state_in) {
            const int kb = k0 + 16 * mt + gid;
            const std::size_t r0 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig) * k_head_dim + kb;
            const std::size_t r1 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig + 1) * k_head_dim + kb;
            if constexpr (std::is_same_v<StateT, __half>) {
                s[mt][0] = __half2float(state_in[r0]);
                s[mt][1] = __half2float(state_in[r1]);
                s[mt][2] = __half2float(state_in[r0 + 8]);
                s[mt][3] = __half2float(state_in[r1 + 8]);
            } else {
                s[mt][0] = state_in[r0];
                s[mt][1] = state_in[r1];
                s[mt][2] = state_in[r0 + 8];
                s[mt][3] = state_in[r1 + 8];
            }
        } else {
            s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.0f;
        }
    }

    __shared__ ScanWySmem smem;

    const int a_row_ld = lane & 15;
    const int a_c2 = lane >> 4;
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_c_ld = (lane >> 3) & 1;
    const bool q_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u) && ((q_stride & 7) == 0);
    const bool k_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(k) & 15u) == 0u) && ((k_stride & 7) == 0);
    const bool v_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(v) & 15u) == 0u) && ((v_stride & 7) == 0);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);

    auto prefetch_kq = [&](uint16_t* dst, const __nv_bfloat16* src, int stride, bool aligned,
                           int cs, int val_c, int r, int c8) {
        const int r_safe = r < val_c ? r : 0;
        const __nv_bfloat16* row = src + static_cast<std::size_t>(cs + r_safe) * stride +
                                   static_cast<std::size_t>(hk) * k_head_dim + c8 * 8;
        if (aligned && r < val_c) {
            cp_async_ca16(dst, row);
        } else {
            *reinterpret_cast<uint4*>(dst) = r < val_c ? load_bf16x8_safe(row, false) : zero4;
        }
    };

    auto prefetch_chunk = [&](int ci) {
        const int cs = ci * k_chunk;
        const int rem_c = tokens - cs;
        const int val_c = rem_c < k_chunk ? rem_c : k_chunk;
        const ChunkWy& wy = wy_buf[static_cast<std::size_t>(h) * num_chunks + ci];
        uint16_t* const k_dst = smem.k[ci & 1];

#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * k_threads;
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int dst = swizzle_chunk<16>(r, c8);
            prefetch_kq(&k_dst[dst], k, k_stride, k_aligned16, cs, val_c, r, c8);
            prefetch_kq(&smem.u.q[dst], q, q_stride, q_aligned16, cs, val_c, r, c8);
        }
        if (tid < 96) {
            const int tile = tid >> 5;
            const int loc = tid & 31;
            const int r = loc >> 1;
            const int c2 = loc & 1;
            const int src_r = (tile == 0 ? 0 : 16) + r;
            const int src_c = (tile == 2 ? 16 : 0) + c2 * 8;
            const int d = tile * 256 + swiz16(r, c2);
            cp_async_ca16(&smem.t_hi[d], &wy.t_hi[src_r][src_c]);
            cp_async_ca16(&smem.t_lo[d], &wy.t_lo[src_r][src_c]);
            cp_async_ca16(&smem.p_hi[d], &wy.p_hi[src_r][src_c]);
            cp_async_ca16(&smem.p_lo[d], &wy.p_lo[src_r][src_c]);
        }
        if (tid < 64) {
            const int vr = tid >> 1;
            const int vc8 = (tid & 1) * 8;
            if (v_aligned16) {
                const int vr_safe = vr < val_c ? vr : 0;
                cp_async16(&smem.v[vr][vc8],
                           v + static_cast<std::size_t>(cs + vr_safe) * v_stride +
                               static_cast<std::size_t>(h) * k_head_dim + j0 + vc8,
                           vr < val_c ? 16 : 0);
            } else {
                const __nv_bfloat16* vrow = v + static_cast<std::size_t>(cs + vr) * v_stride +
                                            static_cast<std::size_t>(h) * k_head_dim + j0 + vc8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    smem.v[vr][vc8 + i] = vr < val_c ? vrow[i] : zero_bf;
                }
            }
        }
        cp_async_commit();

        if (tid == 0) {
            smem.inv_st = __ldg(&wy.inv_st);
            smem.inv_sp = __ldg(&wy.inv_sp);
            smem.chunk_decay = __ldg(&wy.chunk_decay);
        }
    };

    prefetch_chunk(0);

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_start = c * k_chunk;
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk ? rem : k_chunk;
        const ChunkWy& wy = wy_buf[static_cast<std::size_t>(h) * num_chunks + c];
        uint16_t* const k_cur = smem.k[c & 1];

        cp_async_wait<0>();
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * k_threads;
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int dst = swizzle_chunk<16>(r, c8);
            const float ks = pow2_f32(float_exp_clamped(__ldg(&wy.k_inv[r])));
            const float qs_pow = pow2_f32(float_exp_clamped(__ldg(&wy.q_inv[r])));
            const uint4 ku = *reinterpret_cast<const uint4*>(&k_cur[dst]);
            const uint4 qu = *reinterpret_cast<const uint4*>(&smem.u.q[dst]);
            *reinterpret_cast<uint4*>(&k_cur[dst]) = bf16x8_to_f16x8_pow2(ku, ks);
            *reinterpret_cast<uint4*>(&smem.u.q[dst]) = bf16x8_to_f16x8_pow2(qu, qs_pow);
        }

        float ms = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            ms = fmaxf(ms, fmaxf(fmaxf(fabsf(s[mt][0]), fabsf(s[mt][1])),
                                 fmaxf(fabsf(s[mt][2]), fabsf(s[mt][3]))));
        }
        const int es = fp16_scale_exp(warp_reduce_max(ms));
        const float s_a = pow2_f32(es);
        const float inv_sa = pow2_f32(-es);
        __syncthreads();

        float xt[2][4] = {};
        float qs[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint4 sb = split_pack_b16x8(s[kk], s_a);
            uint32_t ak0[4], aq0[4], ak1[4], aq1[4];
            const int off0 = swizzle_chunk<16>(a_row_ld, k0_c + 2 * kk + a_c2);
            const int off1 = swizzle_chunk<16>(16 + a_row_ld, k0_c + 2 * kk + a_c2);
            ldmatrix_x4(ak0, &k_cur[off0]);
            ldmatrix_x4(aq0, &smem.u.q[off0]);
            ldmatrix_x4(ak1, &k_cur[off1]);
            ldmatrix_x4(aq1, &smem.u.q[off1]);
            mma2_f16_ab(xt[0], ak0, sb.x, sb.y, sb.z, sb.w);
            mma2_f16_ab(qs[0], aq0, sb.x, sb.y, sb.z, sb.w);
            mma2_f16_ab(xt[1], ak1, sb.x, sb.y, sb.z, sb.w);
            mma2_f16_ab(qs[1], aq1, sb.x, sb.y, sb.z, sb.w);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                xt[mt][q_i] *= inv_sa;
                qs[mt][q_i] *= inv_sa;
            }
        }
        __syncthreads();

        if (wk == 0) {
            smem.u.p2.x_red[wv][16 + gid][2 * tig] = xt[1][0];
            smem.u.p2.x_red[wv][16 + gid][2 * tig + 1] = xt[1][1];
            smem.u.p2.x_red[wv][24 + gid][2 * tig] = xt[1][2];
            smem.u.p2.x_red[wv][24 + gid][2 * tig + 1] = xt[1][3];
            smem.u.p2.qs_red[wv][16 + gid][2 * tig] = qs[1][0];
            smem.u.p2.qs_red[wv][16 + gid][2 * tig + 1] = qs[1][1];
            smem.u.p2.qs_red[wv][24 + gid][2 * tig] = qs[1][2];
            smem.u.p2.qs_red[wv][24 + gid][2 * tig + 1] = qs[1][3];
        } else {
            smem.u.p2.x_red[wv][gid][2 * tig] = xt[0][0];
            smem.u.p2.x_red[wv][gid][2 * tig + 1] = xt[0][1];
            smem.u.p2.x_red[wv][8 + gid][2 * tig] = xt[0][2];
            smem.u.p2.x_red[wv][8 + gid][2 * tig + 1] = xt[0][3];
            smem.u.p2.qs_red[wv][gid][2 * tig] = qs[0][0];
            smem.u.p2.qs_red[wv][gid][2 * tig + 1] = qs[0][1];
            smem.u.p2.qs_red[wv][8 + gid][2 * tig] = qs[0][2];
            smem.u.p2.qs_red[wv][8 + gid][2 * tig + 1] = qs[0][3];
        }
        __syncthreads();

        const float ch_dec = smem.chunk_decay;
        const int t0 = wk * 16 + gid;
        const int t1 = t0 + 8;
        const int vc = 2 * tig;
        const float ki0 = __ldg(&wy.k_inv[t0]);
        const float ki1 = __ldg(&wy.k_inv[t1]);
        const float qi0 = __ldg(&wy.q_inv[t0]);
        const float qi1 = __ldg(&wy.q_inv[t1]);
        const float kr0 = ki0 * pow2_f32(-(float_exp_clamped(ki0) + k_k_exp));
        const float kr1 = ki1 * pow2_f32(-(float_exp_clamped(ki1) + k_k_exp));
        const float qr0 = qi0 * pow2_f32(-(float_exp_clamped(qi0) + k_q_exp));
        const float qr1 = qi1 * pow2_f32(-(float_exp_clamped(qi1) + k_q_exp));
        const float xt_0 = (wk == 0) ? xt[0][0] : xt[1][0];
        const float xt_1 = (wk == 0) ? xt[0][1] : xt[1][1];
        const float xt_2 = (wk == 0) ? xt[0][2] : xt[1][2];
        const float xt_3 = (wk == 0) ? xt[0][3] : xt[1][3];
        const float qs_0 = (wk == 0) ? qs[0][0] : qs[1][0];
        const float qs_1 = (wk == 0) ? qs[0][1] : qs[1][1];
        const float qs_2 = (wk == 0) ? qs[0][2] : qs[1][2];
        const float qs_3 = (wk == 0) ? qs[0][3] : qs[1][3];

        const float x0 = (xt_0 + smem.u.p2.x_red[wv][t0][vc]) * kr0;
        const float x1 = (xt_1 + smem.u.p2.x_red[wv][t0][vc + 1]) * kr0;
        const float x2 = (xt_2 + smem.u.p2.x_red[wv][t1][vc]) * kr1;
        const float x3 = (xt_3 + smem.u.p2.x_red[wv][t1][vc + 1]) * kr1;
        const float qs_w[4] = {
            (qs_0 + smem.u.p2.qs_red[wv][t0][vc]) * qr0,
            (qs_1 + smem.u.p2.qs_red[wv][t0][vc + 1]) * qr0,
            (qs_2 + smem.u.p2.qs_red[wv][t1][vc]) * qr1,
            (qs_3 + smem.u.p2.qs_red[wv][t1][vc + 1]) * qr1,
        };

        const float b0 = __ldg(&wy.beta[t0]);
        const float b1 = __ldg(&wy.beta[t1]);
        const float e0 = __ldg(&wy.exp_cg[t0]);
        const float e1 = __ldg(&wy.exp_cg[t1]);
        const float yt[4] = {
            b0 * fmaf(-e0, x0, __bfloat162float(smem.v[t0][v0 + vc])),
            b0 * fmaf(-e0, x1, __bfloat162float(smem.v[t0][v0 + vc + 1])),
            b1 * fmaf(-e1, x2, __bfloat162float(smem.v[t1][v0 + vc])),
            b1 * fmaf(-e1, x3, __bfloat162float(smem.v[t1][v0 + vc + 1])),
        };
        const float my =
            fmaxf(fmaxf(fabsf(yt[0]), fabsf(yt[1])), fmaxf(fabsf(yt[2]), fabsf(yt[3])));
        const int ey = fp16_scale_exp(warp_reduce_max(my));
        const uint4 yb = split_pack_b16x8(yt, pow2_f32(ey));
        const float inv_syt = pow2_f32(-ey);

        float dt_w[4] = {};
        mma3_tile16(dt_w, smem.t_hi, smem.t_lo, wk == 0 ? 0 : 2, a_row_ld, a_c2, yb);
        const float s_dt = inv_syt * smem.inv_st;
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) dt_w[q_i] *= s_dt;

        uint4 dt0_b{};
        float inv_sdt0_w = 0.0f;
        if (wk == 0) {
            smem.u.p2.yt_b[wv][lane] = yb;
            const float md0 = fmaxf(fmaxf(fabsf(dt_w[0]), fabsf(dt_w[1])),
                                    fmaxf(fabsf(dt_w[2]), fabsf(dt_w[3])));
            const int ed0 = fp16_scale_exp(warp_reduce_max(md0));
            dt0_b = split_pack_b16x8(dt_w, pow2_f32(ed0));
            inv_sdt0_w = pow2_f32(-ed0);
            smem.u.p2.dt_b[wv][lane] = dt0_b;
            if (lane == 0) {
                smem.inv_syt0[wv] = inv_syt;
                smem.inv_sdt0[wv] = inv_sdt0_w;
            }
        }
        __syncthreads();

        float intra[4] = {};
        if (wk == 0) {
            mma3_tile16(intra, smem.p_hi, smem.p_lo, 0, a_row_ld, a_c2, dt0_b);
            const float s_dp = inv_sdt0_w * smem.inv_sp;
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) intra[q_i] *= s_dp;
        } else {
            const uint4 y0b = smem.u.p2.yt_b[wv][lane];
            float dt_off[4] = {};
            mma3_tile16(dt_off, smem.t_hi, smem.t_lo, 1, a_row_ld, a_c2, y0b);
            const float s_dt0 = smem.inv_syt0[wv] * smem.inv_st;
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) dt_w[q_i] = fmaf(dt_off[q_i], s_dt0, dt_w[q_i]);

            const float md1 = fmaxf(fmaxf(fabsf(dt_w[0]), fabsf(dt_w[1])),
                                    fmaxf(fabsf(dt_w[2]), fabsf(dt_w[3])));
            const int ed1 = fp16_scale_exp(warp_reduce_max(md1));
            const uint4 dt1_b = split_pack_b16x8(dt_w, pow2_f32(ed1));
            const float s_dp1 = pow2_f32(-ed1) * smem.inv_sp;

            const uint4 d0b = smem.u.p2.dt_b[wv][lane];
            float intra_off[4] = {};
            mma3_tile16(intra_off, smem.p_hi, smem.p_lo, 1, a_row_ld, a_c2, d0b);
            mma3_tile16(intra, smem.p_hi, smem.p_lo, 2, a_row_ld, a_c2, dt1_b);
            const float s_dp0 = smem.inv_sdt0[wv] * smem.inv_sp;
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                intra[q_i] = fmaf(intra[q_i], s_dp1, intra_off[q_i] * s_dp0);
            }
        }

        if (t0 < valid) {
            const std::size_t base0 =
                (static_cast<std::size_t>(chunk_start + t0) * v_heads + h) * k_head_dim + j0 + v0 +
                vc;
            detail::store_out_pair<OutT>(out + base0, fmaf(e0, qs_w[0], intra[0]),
                                         fmaf(e0, qs_w[1], intra[1]));
        }
        if (t1 < valid) {
            const std::size_t base1 =
                (static_cast<std::size_t>(chunk_start + t1) * v_heads + h) * k_head_dim + j0 + v0 +
                vc;
            detail::store_out_pair<OutT>(out + base1, fmaf(e1, qs_w[2], intra[2]),
                                         fmaf(e1, qs_w[3], intra[3]));
        }

        const float dk0 = __ldg(&wy.exp_dec[t0]) * kr0;
        const float dk1 = __ldg(&wy.exp_dec[t1]) * kr1;
        const float dd[4] = {dt_w[0] * dk0, dt_w[1] * dk0, dt_w[2] * dk1, dt_w[3] * dk1};
        const float mdd =
            fmaxf(fmaxf(fabsf(dd[0]), fabsf(dd[1])), fmaxf(fabsf(dd[2]), fabsf(dd[3])));
        const int edd = fp16_scale_exp(warp_reduce_max(mdd));
        smem.dd_b[wv][wk][lane] = split_pack_b16x8(dd, pow2_f32(edd));
        if (lane == 0) smem.inv_sdd[wv][wk] = pow2_f32(-edd);
        __syncthreads();

        const float s_upd0 = smem.inv_sdd[wv][0];
        const float s_upd1 = smem.inv_sdd[wv][1];
        if (c + 1 < num_chunks) prefetch_chunk(c + 1);

        const uint4 db0 = smem.dd_b[wv][0][lane];
        const uint4 db1 = smem.dd_b[wv][1][lane];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            float u0[4] = {};
            float u1[4] = {};
            uint32_t ak0[4], ak1[4];
            ldmatrix_x4_trans(
                ak0, &k_cur[swizzle_chunk<16>(b_row_ld, k0_c + 2 * mt + b_c_ld)]);
            ldmatrix_x4_trans(
                ak1, &k_cur[swizzle_chunk<16>(16 + b_row_ld, k0_c + 2 * mt + b_c_ld)]);
            mma2_f16_ab(u0, ak0, db0.x, db0.y, db0.z, db0.w);
            mma2_f16_ab(u1, ak1, db1.x, db1.y, db1.z, db1.w);
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                s[mt][q_i] = fmaf(u1[q_i], s_upd1, fmaf(u0[q_i], s_upd0, s[mt][q_i] * ch_dec));
            }
        }
    }

    if (!state_out) return;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int kb = k0 + 16 * mt + gid;
        const std::size_t r0 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig) * k_head_dim + kb;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig + 1) * k_head_dim + kb;
        if constexpr (std::is_same_v<StateT, __half>) {
            state_out[r0] = __float2half_rn(s[mt][0]);
            state_out[r1] = __float2half_rn(s[mt][1]);
            state_out[r0 + 8] = __float2half_rn(s[mt][2]);
            state_out[r1 + 8] = __float2half_rn(s[mt][3]);
        } else {
            state_out[r0] = s[mt][0];
            state_out[r1] = s[mt][1];
            state_out[r0 + 8] = s[mt][2];
            state_out[r1 + 8] = s[mt][3];
        }
    }
}

template <class StateT, class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_chunk32_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
                       const StateT* state_in, StateT* state_out, OutT* __restrict__ out,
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
    load_state_tile(state_in, state_head_off, j0, v0, k0, gid, tig, s);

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

        float xt[4][4] = {};
        float qs[4][4] = {};
        mma_state_kq(s, smem.k_hi, smem.k_lo, smem.u.q.hi, smem.u.q.lo, k0, b_row_ld, b_col_ld,
                     xt, qs);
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
                const float inv_st =
                    split_store_col32(tv, mt4, smem.u.p2.t_hi, smem.u.p2.t_lo, lane);
                if (lane == 0) smem.inv_st = inv_st;
            } else {
                float pv[k_chunk];
                float mp4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    const float val = lane <= t ? smem.g.gram.p_mat[t][lane] : 0.0f;
                    pv[t] = val;
                    mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
                }
                const float inv_sp =
                    split_store_col32(pv, mp4, smem.u.p2.p_hi, smem.u.p2.p_lo, lane);
                if (lane == 0) smem.inv_sp = inv_sp;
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
            emit_chunk_outputs<false>(valid, chunk_start, h, v_heads, j0, v0, gid, tig, lane, yt,
                                      my, qs, smem.exp_cg, smem.exp_dec, &smem.u.p2.t_hi[0][0],
                                      &smem.u.p2.t_lo[0][0], &smem.u.p2.p_hi[0][0],
                                      &smem.u.p2.p_lo[0][0], smem.inv_st, smem.inv_sp, out,
                                      &smem.g.dd.hi[0][0], &smem.g.dd.lo[0][0], smem.inv_sdd[w_v]);
        }
        __syncthreads();

        update_state_tile(smem.g.dd.hi, smem.g.dd.lo, smem.k_hi, smem.k_lo, v0, k0, a_row_ld,
                          a_col_ld, smem.inv_sdd[w_v], expf(smem.cg[valid - 1]), s);

        if (chunk_start + k_chunk < tokens) __syncthreads();
    }

    store_state_tile(state_out, state_head_off, j0, v0, k0, gid, tig, s);
}

template <class StateT, class OutT, bool k_tiled_heads>
void dispatch_prefill_kernel(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                             const float* g, const float* beta, const StateT* state_in,
                             StateT* state_out, OutT* out, int tokens, cudaStream_t stream,
                             void* workspace, std::size_t workspace_bytes) {
    const std::size_t need = prefill_workspace_bytes(shape, tokens);
    if (need > 0 && workspace != nullptr && workspace_bytes >= need &&
        ((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u)) {
        const int num_chunks = (tokens + k_chunk - 1) / k_chunk;
        auto* wy_buf = static_cast<ChunkWy*>(workspace);
        const dim3 prep_grid(static_cast<unsigned>(shape.k_heads),
                             static_cast<unsigned>(num_chunks));
        prefill_prep_wy_kernel<k_tiled_heads><<<prep_grid, k_threads, 0, stream>>>(
            q, k, q_stride, k_stride, g, beta, wy_buf, shape.k_heads, shape.v_heads,
            shape.v_per_k(), tokens, num_chunks, shape.rms_eps);
        CUDA_CHECK(cudaGetLastError());

        set_smem_carveout_once(prefill_scan_wy_kernel<StateT, OutT, k_tiled_heads>);
        const dim3 scan_grid(static_cast<unsigned>(shape.v_heads),
                             static_cast<unsigned>(k_head_dim / k_scan_v_tile));
        prefill_scan_wy_kernel<StateT, OutT, k_tiled_heads><<<scan_grid, k_threads, 0, stream>>>(
            q, k, v, q_stride, k_stride, v_stride, wy_buf, state_in, state_out, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), tokens, num_chunks);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(k_head_dim / k_v_tile));
    prefill_chunk32_kernel<StateT, OutT, k_tiled_heads><<<grid, k_threads, 0, stream>>>(
        q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
        shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

template <class StateT, class OutT>
void launch_prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const StateT* state_in, StateT* state_out,
                    OutT* out, int tokens, cudaStream_t stream, void* workspace,
                    std::size_t workspace_bytes) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (tokens == 0) return;
    SEPPIA_CHECK(g && beta, "gdn::prefill: null g or beta pointer");
    if (shape.head_dim != k_head_dim) {
        if constexpr (std::is_same_v<StateT, float>) {
            recurrent_step(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                           state_out, out, tokens, stream);
        } else {
            recurrent_step_snap16(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream, nullptr);
        }
        return;
    }

    dispatch_bool(shape.head_map == HeadMap::tiled, [&](auto tiled_c) {
        dispatch_prefill_kernel<StateT, OutT, decltype(tiled_c)::value>(
            shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out,
            tokens, stream, workspace, workspace_bytes);
    });
}

}  // namespace

std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept {
    if (shape.head_dim != k_head_dim || tokens < k_two_stage_min_tokens || shape.v_heads <= 0) {
        return 0;
    }
    const std::size_t num_chunks = static_cast<std::size_t>((tokens + k_chunk - 1) / k_chunk);
    return static_cast<std::size_t>(shape.v_heads) * num_chunks * sizeof(ChunkWy);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<float, float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                 state_out, out, tokens, stream, workspace, workspace_bytes);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<float, __nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                         state_in, state_out, out, tokens, stream, workspace,
                                         workspace_bytes);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<__half, float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream, workspace, workspace_bytes);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<__half, __nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                          state_in, state_out, out, tokens, stream, workspace,
                                          workspace_bytes);
}

}  // namespace seppia::kernels::gdn
