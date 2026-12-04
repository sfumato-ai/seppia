#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define SEPPIA_INLINE_LAMBDA __attribute__((always_inline))
#else
#define SEPPIA_INLINE_LAMBDA
#endif

namespace seppia::kernels::moe {
namespace {

using namespace detail;

enum class WgemmMode { up, down };

constexpr int k_fmt_nvfp4 = 0;
constexpr int k_fmt_mxfp8 = 1;
constexpr int k_tn = 128;
constexpr int k_bk = 64;
constexpr int k_nt = 256;
constexpr int k_kch = k_bk / 8;

struct WgemmArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const uint16_t* a = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
};

template <class AType>
struct Wgemm8BitArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const AType* a = nullptr;
    const float* a_scales = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
};

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ uint32_t ring_step(uint32_t off, uint32_t size, uint32_t count) {
    return off + size == size * count ? 0u : off + size;
}

template <int k_mt>
__device__ __forceinline__ void zero_acc(float (&acc)[k_mt][2][4]) {
#pragma unroll
    for (int a = 0; a < k_mt; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
        }
    }
}

__device__ __forceinline__ void accum_scaled_mma(float (&acc)[2][4], const float (&t0)[4],
                                                 const float (&t1)[4], float s0x, float s0y,
                                                 float s1x, float s1y) {
    acc[0][0] = fmaf(t0[0], s0x, acc[0][0]);
    acc[0][1] = fmaf(t0[1], s0y, acc[0][1]);
    acc[0][2] = fmaf(t0[2], s0x, acc[0][2]);
    acc[0][3] = fmaf(t0[3], s0y, acc[0][3]);
    acc[1][0] = fmaf(t1[0], s1x, acc[1][0]);
    acc[1][1] = fmaf(t1[1], s1y, acc[1][1]);
    acc[1][2] = fmaf(t1[2], s1x, acc[1][2]);
    acc[1][3] = fmaf(t1[3], s1y, acc[1][3]);
}

// 4 packed E2M1 nibbles -> 4 scaled E4M3 bytes via 1 prmt.b32 magnitude LUT + sign scatter.
__device__ __forceinline__ uint32_t e2m1x4_lut_e4m3x4(uint32_t u16, uint32_t lut_lo,
                                                      uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t s = prmt(u16, 0u, 0x1100u);
    return mag | ((s << 4) & 0x00800080u) | (s & 0x80008000u);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 e4m3, b=2x4 e4m3.
__device__ __forceinline__ void mma_m16n8k32_e4m3_z(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    const float z = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_i8x4(float a, float b, float c, float d,
                                                  float inv_s) {
    auto cvt = [inv_s](float v) SEPPIA_INLINE_LAMBDA -> uint32_t {
        const int q = min(127, max(-127, __float2int_rn(v * inv_s)));
        return static_cast<uint32_t>(q) & 0xFFu;
    };
    return cvt(a) | (cvt(b) << 8) | (cvt(c) << 16) | (cvt(d) << 24);
}

template <bool k_is_fp8>
__device__ __forceinline__ uint2 pack_8bit_x8(const float (&f)[8], float inv_s) {
    if constexpr (k_is_fp8) {
        return make_uint2(
            fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
            fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
    } else {
        return make_uint2(f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                          f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
    }
}

// Positive E4M3 byte (0x00..0x7E) -> exact FP32 on INT32/FP32 pipes (zero HMUL2/HADD2/subnormals).
__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + 0x3C000000u);
    const float sub = __uint_as_float(0x3C800000u | (u << 20)) - __uint_as_float(0x3C800000u);
    return u >= 8u ? norm : sub;
}

// |t| <= 128*127*120 = 1,950,720 < 2^22: adding 0x4B400000 (1.5*2^23) is bit-exact via IADD3+FADD (no XU I2FP).
__device__ __forceinline__ float s32_to_f32_fast(int32_t t) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(t)) - 12582912.0f;
}

// m*r in [0, 120]: FFMA(m, r, 1.5*2^23) rounds-to-nearest-even into byte 0; prmt packs without XU F2I.
__device__ __forceinline__ uint32_t e2m1_lut_u8x4(float m0, float m1, float m2, float m3,
                                                  float r) {
    const uint32_t u0 = __float_as_uint(fmaf(m0, r, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(m1, r, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(m2, r, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(m3, r, 12582912.0f));
    return prmt(prmt(u0, u1, 0x0040u), prmt(u2, u3, 0x0040u), 0x5410u);
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t max_u8x4(uint32_t x) {
    const uint32_t a = max(x & 0xFFu, (x >> 8) & 0xFFu);
    const uint32_t b = max((x >> 16) & 0xFFu, x >> 24);
    return max(a, b);
}

// 4 packed E2M1 nibbles -> 4 s8 via magnitude prmt LUT + borrow-free two's-complement negate (mag in [0,120]).
__device__ __forceinline__ uint32_t e2m1x4_lut_s8x4(uint32_t u16, uint32_t lut_lo,
                                                    uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t neg = (0x80808080u - mag) ^ 0x80808080u;
    const uint32_t smask = prmt(0x0000FF00u, 0u, (u16 >> 3) & 0x1111u);
    return (mag & ~smask) | (neg & smask);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8_z(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

template <WgemmMode k_mode, int k_k, int k_tm, class AType>
__device__ __forceinline__ void init_a_ptrs_8bit(const AType* a, const RouteWork& w, int pb, int n,
                                                 int tid, const AType* (&asrc)[k_tm / 32],
                                                 int (&asz)[k_tm / 32]) {
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        const AType* arow = k_mode == WgemmMode::up
                                ? (a + static_cast<std::size_t>(w.pair_token[pb + rr]) * k_k)
                                : (a + static_cast<std::size_t>(pb + rr) * k_k);
        asrc[i] = arow + (tid & 7) * 16;
        asz[i] = r < n ? 16 : 0;
    }
}

template <int k_tm, int k_bk_bytes, class AType>
__device__ __forceinline__ void load_a_stage_8bit(uint32_t a_smem_addr, uint32_t stage,
                                                  uint32_t adst0, const AType* (&asrc)[k_tm / 32],
                                                  const int (&asz)[k_tm / 32]) {
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * 32 * k_bk_bytes),
                   asrc[i], asz[i]);
        asrc[i] += k_bk_bytes;
    }
}

template <bool k_load_nvfp4_scales, int k_code_row_bytes, int k_wcode_bytes, int k_wstride_bytes>
__device__ __forceinline__ void load_w_stage_8bit(unsigned char* w_smem, uint32_t slot,
                                                  uint32_t wdst0, int tid, const uint8_t*& wsrc,
                                                  const uint8_t*& ssrc) {
    unsigned char* ws = w_smem + slot;
    cp_async16(ws + wdst0, wsrc);
    cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * k_wstride_bytes),
               wsrc + static_cast<int64_t>(64) * k_code_row_bytes);
    wsrc += k_wcode_bytes;
    if constexpr (k_load_nvfp4_scales) {
        if (tid < k_tn) {
            cp_async8(ws + tid * k_wstride_bytes + k_wcode_bytes, ssrc);
            ssrc += 8;
        }
    }
}

template <int kH, int kI, weights::ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_k,
          int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt) wgemm_generic_kernel(const WgemmArgs g) {
    constexpr int k_ks = k_k / k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * kI : kH;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);

    __shared__ __align__(128) uint16_t a_smem[k_tm * k_bk];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int tile_idx = blockIdx.x / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n_tile = blockIdx.x % k_ntiles_n;
    const int n0 = n_tile * k_tn;
    const int mact = min((n + 15) / 16, k_tm / 16);

    std::size_t global_row[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int row = 0;
        if constexpr (k_mode == WgemmMode::up && k_split) {
            const int pair_row = n_tile * 64 + warp * 8 + (lane >> 2);
            row = nt == 0 ? pair_row : (kI + pair_row);
        } else {
            row = n0 + warp * 16 + nt * 8 + (lane >> 2);
        }
        global_row[nt] = static_cast<std::size_t>(e) * k_ne + row;
    }

    const uint16_t* arow[k_tm / 32];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (k_mode == WgemmMode::up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_k;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * k_k;
        }
    }

    uint32_t a_off[k_bk / 16];
#pragma unroll
    for (int kk = 0; kk < k_bk / 16; ++kk) {
        a_off[kk] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, kk * 2 + (lane >> 4)));
    }
    const uint32_t a_smem_addr = smem_addr(a_smem);

    float acc[k_tm / 16][2][4];
    zero_acc(acc);

    for (int ks = 0; ks < k_ks; ++ks) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int ch = tid & 7;
            auto* dst = reinterpret_cast<uint4*>(a_smem + swizzle_chunk<k_kch>(r, ch));
            if (r < n) {
                *dst = *reinterpret_cast<const uint4*>(arow[i] + ks * k_bk + ch * 8);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int chunk32 = ks * 2 + sub;
            uint32_t w16[2][16];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                decode_row_chunk32<k_fmt>(g.codes + global_row[nt] * k_rb, g.scales, g.factors, e,
                                          global_row[nt], k_k, chunk32, w16[nt]);
            }
            auto sel4 = [c](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
                return c == 0 ? v0 : (c == 1 ? v1 : (c == 2 ? v2 : v3));
            };
#pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                const int kk = sub * 2 + sk;
                const uint32_t b00 =
                    sel4(w16[0][sk * 8 + 0], w16[0][sk * 8 + 1], w16[0][sk * 8 + 2], w16[0][sk * 8 + 3]);
                const uint32_t b01 =
                    sel4(w16[0][sk * 8 + 4], w16[0][sk * 8 + 5], w16[0][sk * 8 + 6], w16[0][sk * 8 + 7]);
                const uint32_t b10 =
                    sel4(w16[1][sk * 8 + 0], w16[1][sk * 8 + 1], w16[1][sk * 8 + 2], w16[1][sk * 8 + 3]);
                const uint32_t b11 =
                    sel4(w16[1][sk * 8 + 4], w16[1][sk * 8 + 5], w16[1][sk * 8 + 6], w16[1][sk * 8 + 7]);
#pragma unroll
                for (int mt = 0; mt < k_tm / 16; ++mt) {
                    if (mt >= mact) break;
                    uint32_t a_frag[4];
                    ldmatrix_x4(a_frag, a_smem_addr + a_off[kk] +
                                            static_cast<uint32_t>(mt * 16 * k_bk * 2));
                    mma_m16n8k16_bf16(acc[mt][0], a_frag, b00, b01);
                    mma_m16n8k16_bf16(acc[mt][1], a_frag, b10, b11);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int pair_base = n_tile * 64 + warp * 8 + c * 2;
                const float g0 = acc[mt][0][2 * half];
                const float u0 = acc[mt][1][2 * half];
                const float g1 = acc[mt][0][2 * half + 1];
                const float u1 = acc[mt][1][2 * half + 1];
                uint16_t* dst = g.out + static_cast<std::size_t>(pb + row) * kI + pair_base;
                dst[0] = f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0));
                dst[1] = f32_to_bf16_bits(swiglu_act<k_softcap>(g1, u1));
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half];
                    const float c1 = acc[mt][nt][2 * half + 1];
                    if constexpr (k_mode == WgemmMode::up) {
                        g.out[static_cast<std::size_t>(pb + row) * kI + (n0 + cl) / 2] =
                            f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                    } else {
                        const int dst = g.w.pair_dst[pb + row];
                        *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * kH +
                                                     n0 + cl) = pack_bf16x2(c0, c1);
                    }
                }
            }
        }
    }
}

template <bool k_is_fp8, int k_cols, int k_lanes>
__global__ void __launch_bounds__(256)
quantize_8bit_row_kernel(const uint16_t* __restrict__ x, int rows, uint8_t* __restrict__ out,
                         float* __restrict__ scales) {
    static_assert(k_cols % (8 * k_lanes) == 0);
    constexpr int k_u4 = k_cols / (8 * k_lanes);
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (k_lanes - 1);
    const int row = static_cast<int>(blockIdx.x) * (256 / k_lanes) + (tid / k_lanes);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * k_cols);
    uint4 buf[k_u4];
    __nv_bfloat162 vmax = __float2bfloat162_rn(0.0f);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        const uint4 v = __ldg(xr + i * k_lanes + lane);
        buf[i] = v;
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w)));
    }
    const float2 fm = __bfloat1622float2(vmax);
    float amax = fmaxf(fm.x, fm.y);
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int off = k_lanes / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    }
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * k_cols);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        float f[8];
        unpack_bf16x8(buf[i], f);
        qr[i * k_lanes + lane] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <bool k_is_fp8>
__global__ void __launch_bounds__(256)
quantize_8bit_generic_kernel(const uint16_t* __restrict__ x, int rows, int cols,
                             uint8_t* __restrict__ out, float* __restrict__ scales) {
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * cols);
    const int cols8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * cols);
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
        qr[i] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <int k_tm, class Fn>
__device__ __forceinline__ void dispatch_mact(int mact, Fn&& fn) {
    switch (mact) {
        case 1: if constexpr (1 <= k_tm / 16) fn(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (2 <= k_tm / 16) fn(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (3 <= k_tm / 16) fn(std::integral_constant<int, 3>{}); break;
        case 4: if constexpr (4 <= k_tm / 16) fn(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (5 <= k_tm / 16) fn(std::integral_constant<int, 5>{}); break;
        case 6: if constexpr (6 <= k_tm / 16) fn(std::integral_constant<int, 6>{}); break;
        case 7: if constexpr (7 <= k_tm / 16) fn(std::integral_constant<int, 7>{}); break;
        default: fn(std::integral_constant<int, k_tm / 16>{}); break;
    }
}

template <int kH, int kI, WgemmMode k_mode, int k_tm, bool k_softcap>
__device__ __forceinline__ void store_wgemm_8bit_epilogue(
    const float (&acc)[k_tm / 16][2][4], int mact, int n, int pb, int n0, int warp, int lane, int c,
    float factor, const float* a_scales, const RouteWork& w, uint16_t* out) {
#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            const float xs = k_mode == WgemmMode::up ? __ldg(a_scales + w.pair_token[pb + row])
                                                     : __ldg(a_scales + (pb + row));
            const float row_scale = xs * factor;
            const int dst = k_mode == WgemmMode::down ? w.pair_dst[pb + row] : 0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * row_scale;
                const float c1 = acc[mt][nt][2 * half + 1] * row_scale;
                if constexpr (k_mode == WgemmMode::up) {
                    out[static_cast<std::size_t>(pb + row) * kI + (n0 + cl) / 2] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                } else {
                    *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(dst) * kH + n0 +
                                                 cl) = pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <int k_fmt, int k_k, int k_tm>
struct WgemmFp8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 3;
    static constexpr int k_ws = k_fmt == k_fmt_nvfp4 ? 3 : 4;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wcode_bytes = 64;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_nvfp4 ? 0 : k_tn * k_scale_row_bytes;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_smem_bytes = k_off_sc + k_sc_bytes;
    static_assert(k_k % k_bk == 0 && k_scale_row_bytes % 4 == 0 && k_smem_bytes <= 101376);
};

template <int kH, int kI, int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmFp8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_fp8_kernel(const Wgemm8BitArgs<uint8_t> g) {
    using C = WgemmFp8Cfg<k_fmt, k_k, k_tm>;
    constexpr int k_ks = k_k / C::k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * kI : kH;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr bool k_expert_loop = k_tm >= 128;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / k_ntiles_n;
    const int tiles_n = *g.w.tiles_n;
    if (tile_idx >= tiles_n) return;
    const TileDesc tile0 = g.w.tiles[tile_idx];
    const int e = tile0.expert;
    if constexpr (k_expert_loop) {
        if (tile_idx > 0 && g.w.tiles[tile_idx - 1].expert == e) return;
    }
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* const wsrc_base =
        code_tile + static_cast<int64_t>(tid / k_cpr) * C::k_code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 = static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* const ssrc_base = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;

    if constexpr (k_fmt == k_fmt_mxfp8) {
        for (int id = tid; id < C::k_sc_bytes / 4; id += k_nt) {
            const int row = (id * 4) / C::k_scale_row_bytes;
            const int col = (id * 4) % C::k_scale_row_bytes;
            cp_async4(sc_smem + id * 4,
                      scale_tile + static_cast<int64_t>(row) * C::k_scale_row_bytes + col);
        }
    }

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;
    const float factor = k_fmt == k_fmt_nvfp4 ? (__ldg(g.factors + e) * (1.0f / 64.0f)) : 1.0f;

    const int tile_end = [&]() {
        if constexpr (!k_expert_loop) {
            return tile_idx + 1;
        } else {
            int end = tile_idx + 1;
            while (end < tiles_n && g.w.tiles[end].expert == e) ++end;
            return end;
        }
    }();

    for (int ti = tile_idx; ti < tile_end; ++ti) {
        const TileDesc tile = ti == tile_idx ? tile0 : g.w.tiles[ti];
        const int pb = tile.pair_begin;
        const int n = tile.pairs;

        const uint8_t* asrc[k_tm / 32];
        int asz[k_tm / 32];
        init_a_ptrs_8bit<k_mode, k_k, k_tm>(g.a, g.w, pb, n, tid, asrc, asz);
        auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
            load_a_stage_8bit<k_tm, C::k_bk>(a_smem_addr, stage, adst0, asrc, asz);
        };

        const uint8_t* wsrc0 = wsrc_base;
        const uint8_t* ssrc = ssrc_base;
        auto load_w = [&](uint32_t slot) SEPPIA_INLINE_LAMBDA {
            load_w_stage_8bit<k_fmt == k_fmt_nvfp4, C::k_code_row_bytes, C::k_wcode_bytes,
                              C::k_wstride_bytes>(w_smem, slot, wdst0, tid, wsrc0, ssrc);
        };

        if constexpr (k_fmt == k_fmt_mxfp8) {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            cp_async_commit();
            load_w(static_cast<uint32_t>(2 * C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        } else {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        }

        const int mact = min((n + 15) / 16, k_tm / 16);
        float acc[k_tm / 16][2][4];
        zero_acc(acc);

        auto kloop = [&](auto mt_c) SEPPIA_INLINE_LAMBDA {
            constexpr int k_mt = std::decay_t<decltype(mt_c)>::value;
            uint32_t a_rd = 0u;
            uint32_t w_rd = 0u;
            uint32_t a_wr = static_cast<uint32_t>(2 * C::k_a_bytes);
            uint32_t w_wr =
                static_cast<uint32_t>(k_fmt == k_fmt_nvfp4 ? (2 * C::k_w_bytes) : (3 * C::k_w_bytes));

#pragma unroll 1
            for (int ks = 0; ks < k_ks; ++ks) {
                if constexpr (k_fmt == k_fmt_nvfp4) {
                    cp_async_wait<1>();
                    __syncthreads();
                    if (ks + 2 < k_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    const unsigned char* ws = w_smem + w_rd;
                    auto decode_nv = [&](int kk, uint32_t (&b0)[2], uint32_t (&b1)[2])
                                         SEPPIA_INLINE_LAMBDA {
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int row = warp * 16 + nt * 8 + (lane >> 2);
                            const uint16_t sb = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const float2 sf = fp8x::e4m3x2_to_f32x2(sb);
                            const float smax = fmaxf(sf.x, sf.y);
                            const float inv = smax > 0.0f ? (64.0f * __frcp_rn(smax)) : 0.0f;
                            const float r = ((c & 2) ? sf.y : sf.x) * inv;
                            const uint32_t lut =
                                fp8x::f32x4_to_e4m3x4(lut_m0 * r, lut_m1 * r, lut_m2 * r, lut_m3 * r);
                            const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                            const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                            const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                            const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                            const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                            const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                            b0[nt] = e2m1x4_lut_e4m3x4(u0, l0_lo, l0_hi);
                            b1[nt] = e2m1x4_lut_e4m3x4(u1, l1_lo, l1_hi);
                        }
                    };
                    uint32_t b0_a[2], b1_a[2], b0_b[2], b1_b[2];
                    decode_nv(0, b0_a, b1_a);
                    auto run_kk = [&](auto kk_c, const uint32_t (&bc0)[2], const uint32_t (&bc1)[2],
                                      uint32_t (&bn0)[2], uint32_t (&bn1)[2])
                                      SEPPIA_INLINE_LAMBDA {
                        constexpr int kk = std::decay_t<decltype(kk_c)>::value;
                        float2 sm[2];
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int col0 = warp * 16 + nt * 8 + c * 2;
                            const uint32_t s0 = *reinterpret_cast<const uint16_t*>(
                                ws + col0 * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const uint32_t s1 = *reinterpret_cast<const uint16_t*>(
                                ws + (col0 + 1) * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const uint32_t m0 = max(s0 & 0xFFu, s0 >> 8);
                            const uint32_t m1 = max(s1 & 0xFFu, s1 >> 8);
                            sm[nt] = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(m0 | (m1 << 8)));
                        }
                        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                        uint32_t a0[4], a1[4];
                        ldmatrix_x4(a0, a_kk);
                        constexpr int k_mid = k_mt / 2;
#pragma unroll
                        for (int mt = 0; mt < k_mt; ++mt) {
                            uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                            uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                            if (mt + 1 < k_mt) {
                                ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                            }
                            if constexpr (kk < 3) {
                                if (mt == k_mid) decode_nv(kk + 1, bn0, bn1);
                            }
                            float t0[4], t1[4];
                            mma_m16n8k32_e4m3_z(t0, ac, bc0[0], bc1[0]);
                            mma_m16n8k32_e4m3_z(t1, ac, bc0[1], bc1[1]);
                            accum_scaled_mma(acc[mt], t0, t1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                        }
                    };
                    run_kk(std::integral_constant<int, 0>{}, b0_a, b1_a, b0_b, b1_b);
                    run_kk(std::integral_constant<int, 1>{}, b0_b, b1_b, b0_a, b1_a);
                    run_kk(std::integral_constant<int, 2>{}, b0_a, b1_a, b0_b, b1_b);
                    run_kk(std::integral_constant<int, 3>{}, b0_b, b1_b, b0_a, b1_a);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                } else {
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    auto run_half = [&](int sub, const unsigned char* ws) SEPPIA_INLINE_LAMBDA {
#pragma unroll 1
                        for (int lkk = 0; lkk < 2; ++lkk) {
                            const int kk = sub * 2 + lkk;
                            uint32_t b0[2], b1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int row = warp * 16 + nt * 8 + (lane >> 2);
                                b0[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + c * 4);
                                b1[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + 16 + c * 4);
                            }
                            float s0[2], s1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int col0 = warp * 16 + nt * 8 + c * 2;
                                s0[nt] = e8m0_to_f32(sc_smem[col0 * C::k_scale_row_bytes + ks * 4 + kk]);
                                s1[nt] = e8m0_to_f32(sc_smem[(col0 + 1) * C::k_scale_row_bytes + ks * 4 + kk]);
                            }
                            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                            uint32_t a0[4], a1[4];
                            ldmatrix_x4(a0, a_kk);
#pragma unroll
                            for (int mt = 0; mt < k_mt; ++mt) {
                                uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                                if (mt + 1 < k_mt) {
                                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                                }
                                float t0[4], t1[4];
                                mma_m16n8k32_e4m3_z(t0, ac, b0[0], b1[0]);
                                mma_m16n8k32_e4m3_z(t1, ac, b0[1], b1[1]);
                                accum_scaled_mma(acc[mt], t0, t1, s0[0], s1[0], s0[1], s1[1]);
                            }
                        }
                    };
                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 1 < k_ks) {
                        load_w(w_wr);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(0, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 2 < k_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(1, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                }
            }
            cp_async_wait<0>();
        };

        dispatch_mact<k_tm>(mact, kloop);
        store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap>(
            acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out);
        if constexpr (k_expert_loop) {
            if (ti + 1 < tile_end) __syncthreads();
        }
    }
}

template <int k_k, int k_tm>
struct WgemmInt8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 3;
    static constexpr int k_ws = 3;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_k / 2;
    static constexpr int k_scale_row_bytes = k_k / 16;
    static constexpr int k_wcode_bytes = 64;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_k % k_bk == 0 && k_scale_row_bytes % 8 == 0 && k_smem_bytes <= 101376);
};

template <int kH, int kI, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmInt8Cfg<k_k, k_tm>::k_min_blocks)
wgemm_int8_nvfp4_kernel(const Wgemm8BitArgs<int8_t> g) {
    using C = WgemmInt8Cfg<k_k, k_tm>;
    constexpr int k_ks = k_k / C::k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * kI : kH;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr float k_e2m1_int_scale = 20.0f;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc0 =
        code_tile + static_cast<int64_t>(tid / k_cpr) * C::k_code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 = static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;
    const float factor = __ldg(g.factors + e) * (1.0f / k_e2m1_int_scale);

    const int8_t* asrc[k_tm / 32];
    int asz[k_tm / 32];
    init_a_ptrs_8bit<k_mode, k_k, k_tm>(g.a, g.w, pb, n, tid, asrc, asz);
    auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
        load_a_stage_8bit<k_tm, C::k_bk>(a_smem_addr, stage, adst0, asrc, asz);
    };
    auto load_w = [&](uint32_t slot) SEPPIA_INLINE_LAMBDA {
        load_w_stage_8bit<true, C::k_code_row_bytes, C::k_wcode_bytes, C::k_wstride_bytes>(
            w_smem, slot, wdst0, tid, wsrc0, ssrc);
    };

    load_w(0u);
    load_a(0u);
    cp_async_commit();
    load_w(static_cast<uint32_t>(C::k_w_bytes));
    load_a(static_cast<uint32_t>(C::k_a_bytes));
    cp_async_commit();

    const int mact = min((n + 15) / 16, k_tm / 16);
    float acc[k_tm / 16][2][4];
    zero_acc(acc);

    auto kloop = [&](auto mt_c) SEPPIA_INLINE_LAMBDA {
        constexpr int k_mt = std::decay_t<decltype(mt_c)>::value;
        uint32_t a_rd = 0u;
        uint32_t w_rd = 0u;
        uint32_t a_wr = static_cast<uint32_t>(2 * C::k_a_bytes);
        uint32_t w_wr = static_cast<uint32_t>(2 * C::k_w_bytes);

#pragma unroll 1
        for (int ks = 0; ks < k_ks; ++ks) {
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 2 < k_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            const uint32_t a_stage = a_smem_addr + a_rd;
            const unsigned char* ws = w_smem + w_rd;

            uint2 row_s8[2];
            float row_inv[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const uint2 s8 = *reinterpret_cast<const uint2*>(
                    ws + row * C::k_wstride_bytes + C::k_wcode_bytes);
                row_s8[nt] = s8;
                const uint32_t sm_byte = max(max_u8x4(s8.x), max_u8x4(s8.y));
                const float smax = e4m3_pos_to_f32(sm_byte);
                row_inv[nt] = smax > 0.0f ? (k_e2m1_int_scale * rcp_approx(smax)) : 0.0f;
            }

            auto decode_nv = [&](int kk, uint32_t (&b0)[2], uint32_t (&b1)[2])
                                 SEPPIA_INLINE_LAMBDA {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int row = warp * 16 + nt * 8 + (lane >> 2);
                    const uint32_t sw = (kk < 2) ? row_s8[nt].x : row_s8[nt].y;
                    const uint32_t shift = ((kk & 1) * 16) + ((c & 2) ? 8 : 0);
                    const uint32_t sb_cur = (sw >> shift) & 0xFFu;
                    const float r = e4m3_pos_to_f32(sb_cur) * row_inv[nt];
                    const uint32_t lut = e2m1_lut_u8x4(lut_m0, lut_m1, lut_m2, lut_m3, r);
                    const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                    const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                    const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                    const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                    const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                        ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                    const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                        ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                    b0[nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                    b1[nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
                }
            };

            int32_t tacc[k_mt][2][4];
            uint32_t b0_a[2], b1_a[2], b0_b[2], b1_b[2];
            decode_nv(0, b0_a, b1_a);
            auto run_kk = [&](auto kk_c, const uint32_t (&bc0)[2], const uint32_t (&bc1)[2],
                              uint32_t (&bn0)[2], uint32_t (&bn1)[2])
                              SEPPIA_INLINE_LAMBDA {
                constexpr int kk = std::decay_t<decltype(kk_c)>::value;
                const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                uint32_t a0[4], a1[4];
                ldmatrix_x4(a0, a_kk);
                constexpr int k_mid = k_mt / 2;
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                    uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                    if (mt + 1 < k_mt) {
                        ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                    }
                    if constexpr (kk < 3) {
                        if (mt == k_mid) decode_nv(kk + 1, bn0, bn1);
                    }
                    if constexpr (kk == 0) {
                        mma_m16n8k32_s8_z(tacc[mt][0], ac, bc0[0], bc1[0]);
                        mma_m16n8k32_s8_z(tacc[mt][1], ac, bc0[1], bc1[1]);
                    } else {
                        mma_m16n8k32_s8(tacc[mt][0], ac, bc0[0], bc1[0]);
                        mma_m16n8k32_s8(tacc[mt][1], ac, bc0[1], bc1[1]);
                    }
                }
            };
            run_kk(std::integral_constant<int, 0>{}, b0_a, b1_a, b0_b, b1_b);
            run_kk(std::integral_constant<int, 1>{}, b0_b, b1_b, b0_a, b1_a);
            run_kk(std::integral_constant<int, 2>{}, b0_a, b1_a, b0_b, b1_b);
            run_kk(std::integral_constant<int, 3>{}, b0_b, b1_b, b0_a, b1_a);

            float2 sm[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = warp * 16 + nt * 8 + c * 2;
                const uint2 s0 = *reinterpret_cast<const uint2*>(
                    ws + col0 * C::k_wstride_bytes + C::k_wcode_bytes);
                const uint2 s1 = *reinterpret_cast<const uint2*>(
                    ws + (col0 + 1) * C::k_wstride_bytes + C::k_wcode_bytes);
                sm[nt] = make_float2(e4m3_pos_to_f32(max(max_u8x4(s0.x), max_u8x4(s0.y))),
                                     e4m3_pos_to_f32(max(max_u8x4(s1.x), max_u8x4(s1.y))));
            }
#pragma unroll
            for (int mt = 0; mt < k_mt; ++mt) {
                const float t0[4] = {
                    s32_to_f32_fast(tacc[mt][0][0]), s32_to_f32_fast(tacc[mt][0][1]),
                    s32_to_f32_fast(tacc[mt][0][2]), s32_to_f32_fast(tacc[mt][0][3]),
                };
                const float t1[4] = {
                    s32_to_f32_fast(tacc[mt][1][0]), s32_to_f32_fast(tacc[mt][1][1]),
                    s32_to_f32_fast(tacc[mt][1][2]), s32_to_f32_fast(tacc[mt][1][3]),
                };
                accum_scaled_mma(acc[mt], t0, t1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
            }

            a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
        }
        cp_async_wait<0>();
    };

    dispatch_mact<k_tm>(mact, kloop);
    store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap>(
        acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out);
}

bool fast_smem_fits(const gpu::Facts& facts, int smem_bytes) noexcept {
    return facts.smem_block_optin_bytes == 0 || facts.smem_block_optin_bytes >= smem_bytes;
}

template <WgemmMode k_mode>
int plan_wgemm_grid(int tokens, const RouteWork& work, int& tr, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const Shape& s = work.shape;
    SEPPIA_CHECK(s.is_inkling_fast() || s.is_qwen4(), tag);
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int ne = k_is_up ? 2 * s.inter : s.hidden;
    return (ne / k_tn) * row_tiles;
}

template <auto k_kernel, int k_smem, class Args>
void launch_dyn_smem(int grid, Stream stream, const Args& g) {
    static const cudaError_t attr =
        cudaFuncSetAttribute(k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
    CUDA_CHECK(attr);
    k_kernel<<<static_cast<unsigned>(grid), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_bf16(const void* codes, const void* scales, const float* factors,
                    weights::ExpertFormat fmt, weights::GateUpLayout layout,
                    const uint16_t* a_bf16, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    Stream stream, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    constexpr int k_k = k_is_up ? kH : kI;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(codes != nullptr && a_bf16 != nullptr && out_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factors != nullptr, tag);
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(scales != nullptr, tag);
    }
    SEPPIA_CHECK(k_k % expert_block_qk(fmt) == 0, tag);

    int tr = 0;
    const int grid = plan_wgemm_grid<k_mode>(tokens, work, tr, tag);
    const bool split = k_is_up && layout == weights::GateUpLayout::split;
    const WgemmArgs g{static_cast<const uint8_t*>(codes), scales, factors, a_bf16, work, out_bf16};

    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (k_k % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            dispatch_bool(split, [&](auto split_c) {
                dispatch_bool(tr == 32, [&](auto tr32_c) {
                    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
                    wgemm_generic_kernel<kH, kI, std::decay_t<decltype(fmt_tag)>::value, k_mode,
                                         std::decay_t<decltype(split_c)>::value, k_k, k_tm, k_softcap>
                        <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
                    CUDA_CHECK(cudaGetLastError());
                });
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

template <WgemmMode k_mode>
int validate_wgemm_8bit_grid(const void* codes, const void* scales, const void* a_8bit,
                             const float* a_scales, const uint16_t* out_bf16, int tokens,
                             const RouteWork& work, int& tr, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(codes != nullptr && scales != nullptr && a_8bit != nullptr &&
                     a_scales != nullptr && out_bf16 != nullptr && work.tiles_n != nullptr &&
                     work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    return plan_wgemm_grid<k_mode>(tokens, work, tr, tag);
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_fp8(const void* codes, const void* scales, const float* factors,
                   weights::ExpertFormat fmt, weights::GateUpLayout layout, const uint8_t* a_fp8,
                   const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                   const gpu::Facts& facts, Stream stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_fp8_supported(fmt, layout, k_mode == WgemmMode::up, facts, work.shape), tag);
    if (fmt == weights::ExpertFormat::nvfp4) SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_fp8, a_scales, out_bf16,
                                                      tokens, work, tr, tag);
    const Wgemm8BitArgs<uint8_t> g{static_cast<const uint8_t*>(codes), scales, factors, a_fp8,
                                   a_scales, work, out_bf16};
    dispatch_bool(fmt == weights::ExpertFormat::nvfp4, [&](auto nvfp4_c) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_f = std::decay_t<decltype(nvfp4_c)>::value ? k_fmt_nvfp4 : k_fmt_mxfp8;
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            launch_dyn_smem<wgemm_fp8_kernel<kH, kI, k_f, k_mode, k_k, k_tm, k_softcap>,
                            WgemmFp8Cfg<k_f, k_k, k_tm>::k_smem_bytes>(grid, stream, g);
        });
    });
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_int8(const void* codes, const void* scales, const float* factors,
                    weights::ExpertFormat fmt, weights::GateUpLayout layout, const int8_t* a_i8,
                    const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    const gpu::Facts& facts, Stream stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_supported(fmt, layout, k_mode == WgemmMode::up, facts, work.shape),
                 tag);
    SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_i8, a_scales, out_bf16,
                                                      tokens, work, tr, tag);
    const Wgemm8BitArgs<int8_t> g{static_cast<const uint8_t*>(codes), scales, factors, a_i8,
                                  a_scales, work, out_bf16};
    dispatch_bool(tr == 32, [&](auto tr32_c) {
        constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
        launch_dyn_smem<wgemm_int8_nvfp4_kernel<kH, kI, k_mode, k_k, k_tm, k_softcap>,
                        WgemmInt8Cfg<k_k, k_tm>::k_smem_bytes>(grid, stream, g);
    });
}

template <bool k_is_fp8>
void launch_quantize_8bit(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_8bit,
                          float* out_scales, Stream stream, const char* shape_tag,
                          const char* null_tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0), shape_tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_8bit != nullptr && out_scales != nullptr, null_tag);
    if (cols == 2304) {
        quantize_8bit_row_kernel<k_is_fp8, 2304, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 2048) {
        quantize_8bit_row_kernel<k_is_fp8, 2048, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 1152) {
        quantize_8bit_row_kernel<k_is_fp8, 1152, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else if (cols == 512) {
        quantize_8bit_row_kernel<k_is_fp8, 512, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else {
        quantize_8bit_generic_kernel<k_is_fp8>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, cols,
                                                                        out_8bit, out_scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void wgemm_gate_up(const weights::Expert& expert, const uint16_t* x_bf16, int tokens,
                   const RouteWork& work, uint16_t* act_bf16, const gpu::Facts&, Stream stream) {
    if (work.shape.is_inkling_fast()) {
        if (work.shape.softcap_act) {
            run_wgemm_bf16<2304, 1152, WgemmMode::up, true>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args");
        } else {
            run_wgemm_bf16<2304, 1152, WgemmMode::up, false>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args");
        }
    } else if (work.shape.is_qwen4()) {
        if (work.shape.softcap_act) {
            run_wgemm_bf16<2048, 512, WgemmMode::up, true>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args");
        } else {
            run_wgemm_bf16<2048, 512, WgemmMode::up, false>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args");
        }
    } else {
        SEPPIA_CHECK(false, "moe::wgemm_gate_up: invalid args");
    }
}

void wgemm_down(const weights::Expert& expert, const uint16_t* act_bf16, int tokens,
                const RouteWork& work, uint16_t* down_bf16, const gpu::Facts&, Stream stream) {
    if (work.shape.is_inkling_fast()) {
        run_wgemm_bf16<2304, 1152, WgemmMode::down, true>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_bf16, tokens, work, down_bf16, stream,
            "moe::wgemm_down: invalid args");
    } else if (work.shape.is_qwen4()) {
        run_wgemm_bf16<2048, 512, WgemmMode::down, false>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_bf16, tokens, work, down_bf16, stream,
            "moe::wgemm_down: invalid args");
    } else {
        SEPPIA_CHECK(false, "moe::wgemm_down: invalid args");
    }
}

bool wgemm_fp8_supported(weights::ExpertFormat format, weights::GateUpLayout layout, bool is_up,
                         const gpu::Facts& facts, const Shape& shape) noexcept {
    if (!facts.has_fp8) return false;
    if (!shape.is_inkling_fast() && !shape.is_qwen4()) return false;
    if (is_up && layout != weights::GateUpLayout::interleaved) return false;
    if (format != weights::ExpertFormat::nvfp4 && format != weights::ExpertFormat::mxfp8) {
        return false;
    }
    const int smem =
        shape.is_qwen4()
            ? (format == weights::ExpertFormat::nvfp4
                   ? (is_up ? WgemmFp8Cfg<k_fmt_nvfp4, 2048, 128>::k_smem_bytes
                            : WgemmFp8Cfg<k_fmt_nvfp4, 512, 128>::k_smem_bytes)
                   : (is_up ? WgemmFp8Cfg<k_fmt_mxfp8, 2048, 128>::k_smem_bytes
                            : WgemmFp8Cfg<k_fmt_mxfp8, 512, 128>::k_smem_bytes))
            : (format == weights::ExpertFormat::nvfp4
                   ? (is_up ? WgemmFp8Cfg<k_fmt_nvfp4, 2304, 128>::k_smem_bytes
                            : WgemmFp8Cfg<k_fmt_nvfp4, 1152, 128>::k_smem_bytes)
                   : (is_up ? WgemmFp8Cfg<k_fmt_mxfp8, 2304, 128>::k_smem_bytes
                            : WgemmFp8Cfg<k_fmt_mxfp8, 1152, 128>::k_smem_bytes));
    return fast_smem_fits(facts, smem);
}

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                  float* out_scales, Stream stream) {
    launch_quantize_8bit<true>(x_bf16, rows, cols, out_fp8, out_scales, stream,
                               "moe::quantize_fp8: invalid shape",
                               "moe::quantize_fp8: null pointer");
}

void wgemm_gate_up_fp8(const weights::Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const gpu::Facts& facts, Stream stream) {
    if (work.shape.is_inkling_fast()) {
        if (work.shape.softcap_act) {
            run_wgemm_fp8<2304, 1152, WgemmMode::up, true>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_fp8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_fp8: invalid arguments");
        } else {
            run_wgemm_fp8<2304, 1152, WgemmMode::up, false>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_fp8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_fp8: invalid arguments");
        }
    } else if (work.shape.is_qwen4()) {
        if (work.shape.softcap_act) {
            run_wgemm_fp8<2048, 512, WgemmMode::up, true>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_fp8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_fp8: invalid arguments");
        } else {
            run_wgemm_fp8<2048, 512, WgemmMode::up, false>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_fp8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_fp8: invalid arguments");
        }
    } else {
        SEPPIA_CHECK(false, "moe::wgemm_gate_up_fp8: invalid arguments");
    }
}

void wgemm_down_fp8(const weights::Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const gpu::Facts& facts, Stream stream) {
    if (work.shape.is_inkling_fast()) {
        run_wgemm_fp8<2304, 1152, WgemmMode::down, true>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_fp8, act_scales, tokens, work, down_bf16, facts,
            stream, "moe::wgemm_down_fp8: invalid arguments");
    } else if (work.shape.is_qwen4()) {
        run_wgemm_fp8<2048, 512, WgemmMode::down, false>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_fp8, act_scales, tokens, work, down_bf16, facts,
            stream, "moe::wgemm_down_fp8: invalid arguments");
    } else {
        SEPPIA_CHECK(false, "moe::wgemm_down_fp8: invalid arguments");
    }
}

bool wgemm_int8_supported(weights::ExpertFormat format, weights::GateUpLayout layout, bool is_up,
                          const gpu::Facts& facts, const Shape& shape) noexcept {
    if (facts.cc() < 80) return false;
    if (!shape.is_inkling_fast() && !shape.is_qwen4()) return false;
    if (is_up && layout != weights::GateUpLayout::interleaved) return false;
    if (format != weights::ExpertFormat::nvfp4) return false;
    const int smem = shape.is_qwen4() ? (is_up ? WgemmInt8Cfg<2048, 128>::k_smem_bytes
                                               : WgemmInt8Cfg<512, 128>::k_smem_bytes)
                                      : (is_up ? WgemmInt8Cfg<2304, 128>::k_smem_bytes
                                               : WgemmInt8Cfg<1152, 128>::k_smem_bytes);
    return fast_smem_fits(facts, smem);
}

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                   float* out_scales, Stream stream) {
    launch_quantize_8bit<false>(x_bf16, rows, cols, reinterpret_cast<uint8_t*>(out_i8), out_scales,
                                stream, "moe::quantize_int8: invalid shape",
                                "moe::quantize_int8: null pointer");
}

void wgemm_gate_up_int8(const weights::Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const gpu::Facts& facts, Stream stream) {
    if (work.shape.is_inkling_fast()) {
        if (work.shape.softcap_act) {
            run_wgemm_int8<2304, 1152, WgemmMode::up, true>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_i8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_int8: invalid arguments");
        } else {
            run_wgemm_int8<2304, 1152, WgemmMode::up, false>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_i8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_int8: invalid arguments");
        }
    } else if (work.shape.is_qwen4()) {
        if (work.shape.softcap_act) {
            run_wgemm_int8<2048, 512, WgemmMode::up, true>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_i8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_int8: invalid arguments");
        } else {
            run_wgemm_int8<2048, 512, WgemmMode::up, false>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_i8, x_scales, tokens, work, act_bf16, facts, stream,
                "moe::wgemm_gate_up_int8: invalid arguments");
        }
    } else {
        SEPPIA_CHECK(false, "moe::wgemm_gate_up_int8: invalid arguments");
    }
}

void wgemm_down_int8(const weights::Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const gpu::Facts& facts, Stream stream) {
    if (work.shape.is_inkling_fast()) {
        run_wgemm_int8<2304, 1152, WgemmMode::down, true>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_i8, act_scales, tokens, work, down_bf16, facts,
            stream, "moe::wgemm_down_int8: invalid arguments");
    } else if (work.shape.is_qwen4()) {
        run_wgemm_int8<2048, 512, WgemmMode::down, false>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_i8, act_scales, tokens, work, down_bf16, facts,
            stream, "moe::wgemm_down_int8: invalid arguments");
    } else {
        SEPPIA_CHECK(false, "moe::wgemm_down_int8: invalid arguments");
    }
}

}  // namespace seppia::kernels::moe
