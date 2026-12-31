#pragma once

#include "kernels/attn/common.cuh"
#include "seppia/kv.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_lb_blk = 16;

namespace kvf {

__device__ __forceinline__ uint16_t f2h(float f) {
    return __half_as_ushort(f32_to_f16_sat(f));
}

__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

namespace i8 {
inline constexpr int k_bytes = k_lb_blk * k_d + k_lb_blk * 2;
inline constexpr uint16_t k_v_scale_cap = 0x4000u;

__device__ __forceinline__ uint16_t scale_of(float amax) {
    return f2h(__fdiv_rn(amax, 127.0f));
}

__device__ __forceinline__ int code_of(float x, float s) {
    return s > 0.0f ? clampi(__float2int_rn(__fdiv_rn(x, s)), -127, 127) : 0;
}

__device__ __forceinline__ constexpr int k_byte(int j, int d) {
    const int ks = d >> 4;
    const int sl = d & 15;
    const int lane = (j & 7) * 4 + ((sl & 7) >> 1);
    return (lane * 16 + ks * 2 + (j >> 3)) * 4 + (sl & 1) + ((sl >> 3) << 1);
}

__device__ __forceinline__ constexpr int k_scale_off(int j) {
    return k_lb_blk * k_d + 4 * (j & 7) + 2 * (j >> 3);
}

__device__ __forceinline__ constexpr int v_byte(int j, int d) {
    const int dt = d >> 4;
    const int r = d & 15;
    const int lane = (r & 7) * 4 + ((j & 7) >> 1);
    return (lane * 16 + dt * 2 + (r >> 3)) * 4 + (j & 1) + ((j >> 3) << 1);
}

__device__ __forceinline__ constexpr int v_scale_off(int j) {
    return k_lb_blk * k_d + 8 * ((j & 7) >> 1) + 2 * ((j & 1) + 2 * (j >> 3));
}
}  // namespace i8

}  // namespace kvf

__device__ __forceinline__ __half2 h2_of(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ uint32_t u_of(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    return u_of(__hmul2(h2_of(a), h2_of(b)));
}

__device__ __forceinline__ uint32_t vclamp_u(uint32_t s, uint32_t cap2) {
    return u_of(__hmin2(h2_of(s & 0x7FFF7FFFu), h2_of(cap2)));
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint4 ld_blk16(const char* p, uint64_t pol) {
    if constexpr (Global) {
        return l2::ld_kv<E>(p, pol);
    } else {
        (void)pol;
        return *reinterpret_cast<const uint4*>(p);
    }
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint2 ld_blk8(const char* p, uint64_t pol) {
    if constexpr (Global) {
        return l2::ld_kv_u2<E>(p, pol);
    } else {
        (void)pol;
        return *reinterpret_cast<const uint2*>(p);
    }
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint32_t ld_blk4(const char* p, uint64_t pol) {
    if constexpr (Global) {
        return l2::ld_kv_u32<E>(p, pol);
    } else {
        (void)pol;
        return *reinterpret_cast<const uint32_t*>(p);
    }
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ void load_u4_at(uint32_t* w, const char* p, uint64_t pol) {
    const uint4 v = ld_blk16<Global, E>(p, pol);
    w[0] = v.x;
    w[1] = v.y;
    w[2] = v.z;
    w[3] = v.w;
}

template <int N, bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ void load_u4_chunks(uint32_t* w, const char* p, int lane, uint64_t pol) {
#pragma unroll
    for (int i = 0; i < N; ++i) load_u4_at<Global, E>(w + 4 * i, p + (N * 16) * lane + 16 * i, pol);
}

__device__ __forceinline__ float amax4(const float (&y)[4]) {
    return fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
}

__device__ __forceinline__ uint32_t i8_lo_f16x2(uint32_t w) {
    return u_of(__hsub2(h2_of(__byte_perm(w, 0x64646464u, 0x4140u)), h2_of(0x64806480u)));
}

__device__ __forceinline__ uint32_t i8_hi_f16x2(uint32_t w) {
    return u_of(__hsub2(h2_of(__byte_perm(w, 0x64646464u, 0x4342u)), h2_of(0x64806480u)));
}

__device__ __forceinline__ void pack_k8_shfl(const float (&y)[4], int lane, int j, char* k_blk) {
    const uint16_t s = kvf::i8::scale_of(warp_reduce_max(amax4(y)));
    const float sf = kvf::h2f(s);
    uint32_t c[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) c[e] = static_cast<uint32_t>(kvf::i8::code_of(y[e], sf) + 128);
    const uint32_t pair0 = c[0] | (c[1] << 8);
    const uint32_t pair1 = c[2] | (c[3] << 8);
    const int ks = lane >> 2;
    const int t4 = lane & 3;
    const int src0 = 4 * ks + (t4 >> 1);
    const uint32_t p0_lo = __shfl_sync(0xFFFFFFFFu, pair0, src0);
    const uint32_t p1_lo = __shfl_sync(0xFFFFFFFFu, pair1, src0);
    const uint32_t p0_hi = __shfl_sync(0xFFFFFFFFu, pair0, src0 + 2);
    const uint32_t p1_hi = __shfl_sync(0xFFFFFFFFu, pair1, src0 + 2);
    const uint32_t lo_w = (t4 & 1) ? p1_lo : p0_lo;
    const uint32_t hi_w = (t4 & 1) ? p1_hi : p0_hi;
    const int d = 16 * ks + 2 * t4;
    *reinterpret_cast<uint32_t*>(k_blk + kvf::i8::k_byte(j, d)) = lo_w | (hi_w << 16);
    if (lane == 0) *reinterpret_cast<uint16_t*>(k_blk + kvf::i8::k_scale_off(j)) = s;
}

__device__ __forceinline__ void pack_v8_shfl(const float (&y)[4], int lane, int j, char* v_blk) {
    const uint16_t s = kvf::i8::scale_of(warp_reduce_max(amax4(y)));
    const float sf = kvf::h2f(s);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int d = 4 * lane + e;
        v_blk[kvf::i8::v_byte(j, d)] = static_cast<char>(kvf::i8::code_of(y[e], sf) + 128);
    }
    if (lane == 0) *reinterpret_cast<uint16_t*>(v_blk + kvf::i8::v_scale_off(j)) = s;
}

struct K8Regs {
    static constexpr int k_k_data_chunks = 128;
    static constexpr int k_k_lane_chunks = 4;
    uint32_t k[16];
    uint32_t ks;

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_k(const char* kb, int lane, uint64_t pol) {
        load_u4_chunks<4, Global, E>(k, kb, lane, pol);
        ks = ld_blk4<Global, E>(kb + kvf::i8::k_scale_off(lane >> 2), pol);
    }

    __device__ __forceinline__ static void unpack_k(uint32_t w0, uint32_t w1, uint32_t w2,
                                                    uint32_t w3, uint32_t (&a0)[4],
                                                    uint32_t (&a1)[4]) {
        a0[0] = i8_lo_f16x2(w0);
        a0[1] = i8_lo_f16x2(w1);
        a0[2] = i8_hi_f16x2(w0);
        a0[3] = i8_hi_f16x2(w1);
        a1[0] = i8_lo_f16x2(w2);
        a1[1] = i8_lo_f16x2(w3);
        a1[2] = i8_hi_f16x2(w2);
        a1[3] = i8_hi_f16x2(w3);
    }

    __device__ __forceinline__ void k_frags(int kk, uint32_t (&a0)[4], uint32_t (&a1)[4]) const {
        unpack_k(k[4 * kk + 0], k[4 * kk + 1], k[4 * kk + 2], k[4 * kk + 3], a0, a1);
    }

    __device__ __forceinline__ static void k_frags_smem(const char* kb, int lane, int kk,
                                                        uint32_t (&a0)[4], uint32_t (&a1)[4]) {
        const uint4 v = *reinterpret_cast<const uint4*>(kb + (kk * 32 + lane) * 16);
        unpack_k(v.x, v.y, v.z, v.w, a0, a1);
    }

    __device__ __forceinline__ static float2 k_scale_smem(const char* kb, int lane) {
        return __half22float2(
            h2_of(*reinterpret_cast<const uint32_t*>(kb + kvf::i8::k_scale_off(lane >> 2))));
    }

    __device__ __forceinline__ float2 k_scale() const { return __half22float2(h2_of(ks)); }
};

struct V8Regs {
    static constexpr int k_v_data_chunks = 128;
    static constexpr int k_v_lane_chunks = 4;
    uint32_t v[16];
    uint32_t vs[2];

    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load_v(const char* vb, int lane, uint64_t pol) {
        load_u4_chunks<4, Global, E>(v, vb, lane, pol);
        const uint2 s = *reinterpret_cast<const uint2*>(vb + kvf::i8::v_scale_off(2 * (lane & 3)));
        vs[0] = s.x;
        vs[1] = s.y;
    }

    __device__ __forceinline__ static uint4 unpack_v(uint32_t w0, uint32_t w1, uint32_t s0,
                                                     uint32_t s1) {
        return make_uint4(hmul2_u(i8_lo_f16x2(w0), s0), hmul2_u(i8_lo_f16x2(w1), s0),
                          hmul2_u(i8_hi_f16x2(w0), s1), hmul2_u(i8_hi_f16x2(w1), s1));
    }

    __device__ __forceinline__ void v_frag(int dt, uint32_t (&a)[4]) const {
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::i8::k_v_scale_cap) * 0x10001u;
        const uint4 r =
            unpack_v(v[2 * dt], v[2 * dt + 1], vclamp_u(vs[0], k_cap), vclamp_u(vs[1], k_cap));
        a[0] = r.x;
        a[1] = r.y;
        a[2] = r.z;
        a[3] = r.w;
    }

    __device__ __forceinline__ static void v_half_smem(const char* vb, int lane, int half,
                                                       uint4* dst_stride32) {
        constexpr uint32_t k_cap = static_cast<uint32_t>(kvf::i8::k_v_scale_cap) * 0x10001u;
        const uint2 s = *reinterpret_cast<const uint2*>(vb + kvf::i8::v_scale_off(2 * (lane & 3)));
        const uint32_t s0 = vclamp_u(s.x, k_cap);
        const uint32_t s1 = vclamp_u(s.y, k_cap);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 raw = *reinterpret_cast<const uint4*>(vb + ((2 * half + i) * 32 + lane) * 16);
            dst_stride32[(2 * i) * 32] = unpack_v(raw.x, raw.y, s0, s1);
            dst_stride32[(2 * i + 1) * 32] = unpack_v(raw.z, raw.w, s0, s1);
        }
    }
};

template <class KRegs, class VRegs>
struct BlockPair : KRegs, VRegs {
    template <bool Global, l2::Evict E = l2::Evict::first>
    __device__ __forceinline__ void load(const char* kb, const char* vb, int lane, uint64_t pol) {
        KRegs::template load_k<Global, E>(kb, lane, pol);
        VRegs::template load_v<Global, E>(vb, lane, pol);
    }
};

template <kv::Format Fmt>
struct KvCodec;

template <>
struct KvCodec<kv::Format::int8> {
    static constexpr std::size_t k_key_block_bytes = kv::spec(kv::Format::int8).k_block_bytes;
    static constexpr std::size_t k_val_block_bytes = kv::spec(kv::Format::int8).v_block_bytes;
    static constexpr float k_score_scale = k_q_scale / 128.0f;
    static constexpr float k_out_scale = 1.0f / 128.0f;
    using BlockRegs = BlockPair<K8Regs, V8Regs>;
    static_assert(sizeof(BlockRegs) == 140);
    static_assert(k_key_block_bytes == kvf::i8::k_bytes);
    static_assert(k_val_block_bytes == kvf::i8::k_bytes);

    __device__ __forceinline__ static void pack_k_warp(const float (&k_reg)[4], int lane,
                                                       int pos_in_blk, void* k_blk) {
        float y[4] = {k_reg[0], k_reg[1], k_reg[2], k_reg[3]};
        rotate_row(y, lane);
        pack_k8_shfl(y, lane, pos_in_blk, static_cast<char*>(k_blk));
    }

    __device__ __forceinline__ static void pack_v_warp(const float (&v_reg)[4], int lane,
                                                       int pos_in_blk, void* v_blk) {
        float y[4] = {v_reg[0], v_reg[1], v_reg[2], v_reg[3]};
        rotate_row(y, lane);
        pack_v8_shfl(y, lane, pos_in_blk, static_cast<char*>(v_blk));
    }

    __device__ __forceinline__ static void copy_k_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        const auto* sb = static_cast<const char*>(src_blk);
        auto* db = static_cast<char*>(dst_blk);
        const int d = 16 * (lane >> 2) + 2 * (lane & 3);
        *reinterpret_cast<uint32_t*>(db + kvf::i8::k_byte(jd, d)) =
            *reinterpret_cast<const uint32_t*>(sb + kvf::i8::k_byte(js, d));
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(db + kvf::i8::k_scale_off(jd)) =
                *reinterpret_cast<const uint16_t*>(sb + kvf::i8::k_scale_off(js));
        }
    }

    __device__ __forceinline__ static void copy_v_slot(const void* src_blk, int js, void* dst_blk,
                                                       int jd, int lane) {
        const auto* sb = static_cast<const char*>(src_blk);
        auto* db = static_cast<char*>(dst_blk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            db[kvf::i8::v_byte(jd, 4 * lane + e)] = sb[kvf::i8::v_byte(js, 4 * lane + e)];
        }
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(db + kvf::i8::v_scale_off(jd)) =
                *reinterpret_cast<const uint16_t*>(sb + kvf::i8::v_scale_off(js));
        }
    }
};

__device__ __forceinline__ void store_f16_row(const float (&x)[4], __half* row, int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        row[4 * lane + e] = f32_to_f16_sat(x[e]);
    }
}

template <int Ntn>
struct LbSoft {
    float m[Ntn][2];
    float l[Ntn][2];
    float acc[8][Ntn][4];

    __device__ __forceinline__ void init() {
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                m[nn][h] = k_neg_init;
                l[nn][h] = 0.0f;
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[dt][nn][v] = 0.0f;
        }
    }
};

template <class Codec, int Ntn, class QFragFn, class FixFn>
__device__ __forceinline__ void attend_lb_block(const typename Codec::BlockRegs& r,
                                                QFragFn&& qfrag, FixFn&& fix, LbSoft<Ntn>& st,
                                                int lane) {
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    float s[Ntn][4];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) s[nn][0] = s[nn][1] = s[nn][2] = s[nn][3] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t a0[4], a1[4];
        r.k_frags(kk, a0, a1);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(s[nn], a0, qfrag(nn, 2 * kk, 0), qfrag(nn, 2 * kk, 1));
            mma_m16n8k16_f16(s[nn], a1, qfrag(nn, 2 * kk + 1, 0), qfrag(nn, 2 * kk + 1, 1));
        }
    }
    const float2 ks_raw = r.k_scale();
    const float ks0 = ks_raw.x * Codec::k_score_scale;
    const float ks1 = ks_raw.y * Codec::k_score_scale;
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int key = gid + (v >> 1) * 8;
            const int row = 8 * nn + 2 * t4 + (v & 1);
            s[nn][v] = fix(key, row, s[nn][v] * ((v >> 1) ? ks1 : ks0));
        }
    }
    bool grow = false;
    float fac[Ntn][2];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mx = fmaxf(s[nn][h], s[nn][h + 2]);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            const float mn = fmaxf(st.m[nn][h], mx);
            fac[nn][h] = ex2_approx_ftz(st.m[nn][h] - mn);
            grow |= (mn > st.m[nn][h]);
            st.m[nn][h] = mn;
            st.l[nn][h] *= fac[nn][h];
        }
    }
    if (__any_sync(0xFFFFFFFFu, grow)) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
#pragma unroll
            for (int nn = 0; nn < Ntn; ++nn)
#pragma unroll
                for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] *= fac[nn][v & 1];
    }
    uint32_t pb[Ntn][2];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
        const uint32_t p01 = pack_f16x2(ex2_approx_ftz(s[nn][0] - st.m[nn][0]),
                                        ex2_approx_ftz(s[nn][1] - st.m[nn][1]));
        const uint32_t p23 = pack_f16x2(ex2_approx_ftz(s[nn][2] - st.m[nn][0]),
                                        ex2_approx_ftz(s[nn][3] - st.m[nn][1]));
        const float2 f01 = unpack_f16x2(p01);
        const float2 f23 = unpack_f16x2(p23);
        st.l[nn][0] += f01.x + f23.x;
        st.l[nn][1] += f01.y + f23.y;
        pb[nn][0] = movmatrix_x1(p01);
        pb[nn][1] = movmatrix_x1(p23);
    }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        uint32_t a[4];
        r.v_frag(dt, a);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) mma_m16n8k16_f16(st.acc[dt][nn], a, pb[nn][0], pb[nn][1]);
    }
}

template <class Codec, class GateFn>
__device__ __forceinline__ void write_lb_row(float (&x)[4], __nv_bfloat16* out,
                                             GateFn&& gate_logit, int lane) {
    unrotate_row(x, lane);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int dim = 4 * lane + e;
        y[e] = round_bf16(x[e] * Codec::k_out_scale) * sigmoid_fast(gate_logit(dim));
    }
    reinterpret_cast<uint2*>(out)[lane] = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
}

}  // namespace seppia::kernels::attn::detail
