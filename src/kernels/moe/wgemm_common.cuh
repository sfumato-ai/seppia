#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/arch.cuh"
#include "kernels/moe/moe_device.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define SEPPIA_INLINE_LAMBDA __attribute__((always_inline))
#else
#define SEPPIA_INLINE_LAMBDA
#endif

namespace seppia::kernels::moe::detail {

enum class WgemmMode { up, down };

inline constexpr int k_tn = 128;
inline constexpr int k_nt = 256;

__device__ __forceinline__ uint32_t ring_step(uint32_t off, uint32_t size, uint32_t count) {
    return off + size == size * count ? 0u : off + size;
}

// XOR with ((row >> 1) & 3) spreads 8 consecutive 64B rows across all 32 SMEM banks for ldmatrix_x4.
__device__ __forceinline__ uint32_t swizzle_a64(int row, int chunk) {
    return static_cast<uint32_t>(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
}

__device__ __forceinline__ void cp_async16_256b(uint32_t smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                 :: "r"(smem_dst), "l"(gmem_src)
                 : "memory");
#else
    cp_async16(smem_dst, gmem_src);
#endif
}

__device__ __forceinline__ void cp_async8_z(uint32_t smem_dst, const void* gmem_src,
                                            int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

#if SEPPIA_HAS_SM120_FAMILY
// PTX 8.7 scale_vec::4X: bidA=0, tidA in {0,1} (lanes c=2*tidA+{0,1} hold rows g, g+8); bidB=0, tidB in {0..3} (lane c=tidB holds row g).
template <int kBidA, int kTidA, int kBidB, int kTidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1, uint32_t sfa,
                                                   uint32_t sfb) {
    static_assert(kBidA == 0 && (kTidA == 0 || kTidA == 1));
    static_assert(kBidB == 0 && kTidB >= 0 && kTidB <= 3);
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "n"(kBidA), "n"(kTidA), "r"(sfb), "n"(kBidB), "n"(kTidB));
}

// cvt.rn.satfinite.e2m1x2.f32 packs 2nd source into low nibble and 1st source into high nibble.
__device__ __forceinline__ uint32_t f32x8_to_e2m1x8(float f0, float f1, float f2, float f3,
                                                    float f4, float f5, float f6, float f7) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
    return out;
}
#endif

template <WgemmMode k_mode>
__device__ __forceinline__ void flush_wgemm_smem_epilogue(const uint16_t* epi, int epi_stride,
                                                          int n, int pb, int n0, int tid,
                                                          int hidden, int inter, const RouteWork& w,
                                                          uint16_t* out) {
    __syncthreads();
    if constexpr (k_mode == WgemmMode::up) {
        (void)hidden;
        (void)w;
        const int c8 = (tid & 7) * 8;
        for (int r = tid >> 3; r < n; r += 32) {
            const uint4 v = *reinterpret_cast<const uint4*>(epi + r * epi_stride + c8);
            *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(pb + r) * inter + (n0 >> 1) +
                                      c8) = v;
        }
    } else {
        (void)inter;
        const int c8 = (tid & 15) * 8;
        for (int r = tid >> 4; r < n; r += 16) {
            const int dst = w.pair_dst[pb + r];
            const uint4 v = *reinterpret_cast<const uint4*>(epi + r * epi_stride + c8);
            *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(dst) * hidden + n0 + c8) = v;
        }
    }
}

inline bool fast_smem_fits(const LaunchPolicy& policy, int smem_bytes) noexcept {
    const int limit_bytes =
        policy.smem_block_optin_bytes > 0 ? policy.smem_block_optin_bytes : 101376;
    return smem_bytes <= limit_bytes;
}

template <WgemmMode k_mode, bool k_allow_n_tail = false>
inline int plan_wgemm_grid(int tokens, const RouteWork& work, int& tr, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const Shape& s = work.shape;
    SEPPIA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, tag);
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int ne = k_is_up ? 2 * s.inter : s.hidden;
    if constexpr (!k_allow_n_tail) {
        SEPPIA_CHECK((ne % k_tn) == 0, tag);
        return (ne / k_tn) * row_tiles;
    } else {
        SEPPIA_CHECK((ne % 2) == 0, tag);
        return math::ceil_div(ne, k_tn) * row_tiles;
    }
}

template <class Kernel, class Args>
inline void launch_dyn_smem(Kernel* kernel, int grid, int smem_bytes, cudaStream_t stream,
                            const Args& g) {
    set_dynamic_smem_once(kernel, static_cast<std::size_t>(smem_bytes));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(grid));
    cfg.blockDim = dim3(k_nt);
    cfg.dynamicSmemBytes = static_cast<std::size_t>(smem_bytes);
    cfg.stream = stream;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, g));
}

template <WgemmMode k_mode, class Fn>
inline void dispatch_wgemm_shape(const Shape& shape, Fn&& fn) {
    auto invoke = [&](auto h_c, auto i_c) {
        if constexpr (k_mode == WgemmMode::up) {
            dispatch_bool(shape.softcap_act, [&](auto soft_c) { fn(h_c, i_c, soft_c); });
        } else {
            fn(h_c, i_c, std::false_type{});
        }
    };
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            invoke(std::integral_constant<int, 2304>{}, std::integral_constant<int, 1152>{});
            return;
        case TileSpec::h2048_i512_e256:
            invoke(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{});
            return;
        case TileSpec::generic:
            invoke(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            return;
    }
}

}  // namespace seppia::kernels::moe::detail
