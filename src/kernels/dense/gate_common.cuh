#pragma once

#include "kernels/common/fp8x.cuh"
#include "kernels/dense/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense::detail::gate {

struct Args {
    const float* h;
    bool h_shared;
    const float* msg;
    const void* w_down;
    const void* w_forget;
    const void* w_gain;
    const float* w_down_scales;
    const float* w_forget_scales;
    const float* w_gain_scales;
    const float* norm_w;
    __nv_bfloat16* out_bf16;
    float* out_f32;
    float* ws_down;
    float* ws_ss;
    uint32_t zero_opaque;
};

template <weights::DenseFormat Fmt>
struct FmtTraits {
    static constexpr bool k_is_bf16 = (Fmt == weights::DenseFormat::bf16);
    static constexpr int k_elem_bytes = k_is_bf16 ? 2 : 1;
    using Vec8 = std::conditional_t<k_is_bf16, uint4, uint2>;

    __device__ __forceinline__ static constexpr float scale_unit() noexcept {
        return (Fmt == weights::DenseFormat::int8) ? k_int8_sm_unit : 1.0f;
    }

    template <l2::Evict Evict>
    __device__ __forceinline__ static Vec8 load8(const void* base, std::size_t elem_off,
                                                 uint64_t wpol) {
        const auto* ptr =
            static_cast<const uint8_t*>(base) + elem_off * static_cast<std::size_t>(k_elem_bytes);
        if constexpr (k_is_bf16) return l2::ld_stream_256b<Evict>(ptr, wpol);
        else return l2::ld_stream_u2_256b<Evict>(ptr, wpol);
    }

    __device__ __forceinline__ static void unpack8(const Vec8& v, float (&out)[8]) {
        if constexpr (k_is_bf16) {
            unpack_bf16x8(v, out);
        } else if constexpr (Fmt == weights::DenseFormat::int8) {
            const uint32_t lo0 = i8_sm_lo_to_bf16x2(v.x);
            const uint32_t hi0 = i8_sm_hi_to_bf16x2(v.x);
            const uint32_t lo1 = i8_sm_lo_to_bf16x2(v.y);
            const uint32_t hi1 = i8_sm_hi_to_bf16x2(v.y);
            out[0] = bf16_lo_to_f32(lo0);
            out[1] = bf16_hi_to_f32(lo0);
            out[2] = bf16_lo_to_f32(hi0);
            out[3] = bf16_hi_to_f32(hi0);
            out[4] = bf16_lo_to_f32(lo1);
            out[5] = bf16_hi_to_f32(lo1);
            out[6] = bf16_lo_to_f32(hi1);
            out[7] = bf16_hi_to_f32(hi1);
        } else {
            fp8x::unpack_e4m3x4(v.x, out + 0);
            fp8x::unpack_e4m3x4(v.y, out + 4);
        }
    }

    __device__ __forceinline__ static float load_scale(const float* scales, std::size_t row) {
        if constexpr (k_is_bf16) {
            (void)scales;
            (void)row;
            return 1.0f;
        } else {
            return __ldg(scales + row) * scale_unit();
        }
    }
};

template <class Fn>
inline void dispatch_fmt(weights::DenseFormat fmt, Fn&& fn) {
    switch (fmt) {
        case weights::DenseFormat::bf16:
            fn(std::integral_constant<weights::DenseFormat, weights::DenseFormat::bf16>{});
            break;
        case weights::DenseFormat::int8:
            fn(std::integral_constant<weights::DenseFormat, weights::DenseFormat::int8>{});
            break;
        case weights::DenseFormat::fp8:
            fn(std::integral_constant<weights::DenseFormat, weights::DenseFormat::fp8>{});
            break;
        default:
            SEPPIA_CHECK(false, "dense::gates: unsupported weight format");
    }
}

inline Args make_args(const Gates& args) {
    SEPPIA_CHECK(args.w_down && args.w_forget && args.w_gain, "dense::gates: null weight pointer");
    const bool is_bf16 = (args.weight_format == weights::DenseFormat::bf16);
    const bool is_8bit = (args.weight_format == weights::DenseFormat::int8 ||
                          args.weight_format == weights::DenseFormat::fp8);
    SEPPIA_CHECK(is_bf16 || is_8bit, "dense::gates: unsupported weight format");
    if (is_8bit) {
        SEPPIA_CHECK(args.w_down_scales && args.w_forget_scales && args.w_gain_scales,
                     "dense::gates: quantized weights require scales");
    }
    auto* base = static_cast<uint8_t*>(args.workspace.scratch);
    Args a{};
    a.h = args.h;
    a.h_shared = args.h_shared;
    a.msg = args.msg;
    a.w_down = args.w_down;
    a.w_forget = args.w_forget;
    a.w_gain = args.w_gain;
    a.w_down_scales = args.w_down_scales;
    a.w_forget_scales = args.w_forget_scales;
    a.w_gain_scales = args.w_gain_scales;
    a.norm_w = args.norm_w;
    a.out_bf16 = static_cast<__nv_bfloat16*>(args.out_bf16);
    a.out_f32 = args.out_f32;
    a.ws_down = reinterpret_cast<float*>(base);
    a.ws_ss = base ? reinterpret_cast<float*>(base + gates_down_bytes(args.m)) : nullptr;
    a.zero_opaque = 0u;
    return a;
}

}  // namespace seppia::kernels::dense::detail::gate
