#include "l0_common.h"

#include "core/convert.h"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::test::l0;

namespace seppia::test::l0 {
#if defined(SEPPIA_HAS_SM120A)
void launch_fp8x_probe_120a(uint32_t* out_bf_lo, uint32_t* out_bf_hi, uint32_t* out_splat_lo,
                            uint32_t* out_splat_hi, uint32_t* out_e2m1_bf2, cudaStream_t stream);
#endif
}  // namespace seppia::test::l0

namespace {

__global__ void probe_fp8_unpack_kernel(uint32_t* out_f16_hw_lo, uint32_t* out_f16_sw_lo,
                                        uint32_t* out_f16_hw_hi, uint32_t* out_f16_sw_hi,
                                        uint32_t* out_bf_hw_lo, uint32_t* out_bf_sw_lo,
                                        uint32_t* out_bf_hw_hi, uint32_t* out_bf_sw_hi,
                                        uint32_t* out_splat_lo, uint32_t* out_splat_hi,
                                        float* out_pos_f32, float* out_ue8m0, float* out_ue8m0_half,
                                        float* out_e2m1) {
    const int i = static_cast<int>(threadIdx.x);
    const uint32_t pair_lo = static_cast<uint32_t>(i) | (0x38u << 8);
    const uint32_t pair_hi = 0x38u | (static_cast<uint32_t>(i) << 8);

    out_f16_hw_lo[i] = fp8x::e4m3x2_to_f16x2(pair_lo);
    out_f16_sw_lo[i] = fp8x::e4m3x2_to_f16x2_sw(pair_lo);
    out_f16_hw_hi[i] = fp8x::e4m3x2_to_f16x2(pair_hi);
    out_f16_sw_hi[i] = fp8x::e4m3x2_to_f16x2_sw(pair_hi);

    out_bf_hw_lo[i] = fp8x::e4m3x2_to_bf16x2(pair_lo);
    out_bf_sw_lo[i] = fp8x::e4m3x2_to_bf16x2_sw(pair_lo);
    out_bf_hw_hi[i] = fp8x::e4m3x2_to_bf16x2(pair_hi);
    out_bf_sw_hi[i] = fp8x::e4m3x2_to_bf16x2_sw(pair_hi);

    __nv_bfloat162 slo{}, shi{};
    nvfp4::e4m3x2_to_bf16x2_splat(static_cast<uint16_t>(pair_lo), slo, shi);
    out_splat_lo[i] = *reinterpret_cast<const uint32_t*>(&slo);
    out_splat_hi[i] = *reinterpret_cast<const uint32_t*>(&shi);

    if (i < 128) out_pos_f32[i] = fp8x::e4m3_pos_to_f32(static_cast<uint32_t>(i));
    out_ue8m0[i] = seppia::ue8m0_to_f32(static_cast<uint8_t>(i));
    out_ue8m0_half[i] = seppia::ue8m0_to_f32_half(static_cast<uint8_t>(i));
    if (i < 16) out_e2m1[i] = seppia::e2m1_nibble_to_f32(static_cast<uint8_t>(i));
}

__global__ void probe_fp8_pack_kernel(const float* in_lo, const float* in_hi, int n,
                                      uint8_t* out_s1, uint16_t* out_hw, uint16_t* out_sw) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    out_s1[i] = fp8x::f32_to_e4m3(in_lo[i]);
    out_hw[i] = fp8x::f32x2_to_e4m3x2(in_lo[i], in_hi[i]);
    out_sw[i] = fp8x::f32x2_to_e4m3x2_sw(in_lo[i], in_hi[i]);
}

bool is_f16_nan(uint16_t bits) {
    return (bits & 0x7FFFu) > 0x7C00u;
}

bool is_bf16_nan(uint16_t bits) {
    return (bits & 0x7FFFu) > 0x7F80u;
}

void test_fp8x_exhaustive_hw_and_sw(const GpuContext& ctx) {
    DeviceArray<uint32_t> f16_hw_lo(256), f16_sw_lo(256), f16_hw_hi(256), f16_sw_hi(256);
    DeviceArray<uint32_t> bf_hw_lo(256), bf_sw_lo(256), bf_hw_hi(256), bf_sw_hi(256);
    DeviceArray<uint32_t> splat_lo(256), splat_hi(256);
    DeviceArray<float> pos_f32(128), ue8m0(256), ue8m0_half(256), e2m1(16);

    probe_fp8_unpack_kernel<<<1, 256, 0, ctx.stream.get()>>>(
        f16_hw_lo.get(), f16_sw_lo.get(), f16_hw_hi.get(), f16_sw_hi.get(), bf_hw_lo.get(),
        bf_sw_lo.get(), bf_hw_hi.get(), bf_sw_hi.get(), splat_lo.get(), splat_hi.get(),
        pos_f32.get(), ue8m0.get(), ue8m0_half.get(), e2m1.get());
    CUDA_CHECK(cudaGetLastError());
    ctx.sync();

    const auto h_f16_hw_lo = f16_hw_lo.download();
    const auto h_f16_sw_lo = f16_sw_lo.download();
    const auto h_f16_hw_hi = f16_hw_hi.download();
    const auto h_f16_sw_hi = f16_sw_hi.download();
    const auto h_bf_hw_lo = bf_hw_lo.download();
    const auto h_bf_sw_lo = bf_sw_lo.download();
    const auto h_bf_hw_hi = bf_hw_hi.download();
    const auto h_bf_sw_hi = bf_sw_hi.download();
    const auto h_splat_lo = splat_lo.download();
    const auto h_splat_hi = splat_hi.download();
    const auto h_pos = pos_f32.download();
    const auto h_ue = ue8m0.download();
    const auto h_ueh = ue8m0_half.download();
    const auto h_e2m1 = e2m1.download();

    for (int i = 0; i < 256; ++i) {
        const auto b = static_cast<uint8_t>(i);
        const uint16_t ref_f16 = seppia::e4m3_to_f16_bits(b);
        const uint16_t ref_bf = seppia::e4m3_to_bf16_bits(b);
        const bool is_nan = (b == 0x7Fu || b == 0xFFu);

        if (is_nan) {
            SEPPIA_TEST_CHECK(is_f16_nan(static_cast<uint16_t>(h_f16_sw_lo[i] & 0xFFFFu)));
            SEPPIA_TEST_EQ(h_f16_sw_lo[i] >> 16, 0x3C00u);
            SEPPIA_TEST_EQ(h_f16_sw_hi[i] & 0xFFFFu, 0x3C00u);
            SEPPIA_TEST_CHECK(is_f16_nan(static_cast<uint16_t>(h_f16_sw_hi[i] >> 16)));

            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_bf_sw_lo[i] & 0xFFFFu)));
            SEPPIA_TEST_EQ(h_bf_sw_lo[i] >> 16, 0x3F80u);
            SEPPIA_TEST_EQ(h_bf_sw_hi[i] & 0xFFFFu, 0x3F80u);
            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_bf_sw_hi[i] >> 16)));

            SEPPIA_TEST_CHECK(is_f16_nan(static_cast<uint16_t>(h_f16_hw_lo[i] & 0xFFFFu)));
            SEPPIA_TEST_EQ(h_f16_hw_lo[i] >> 16, 0x3C00u);
            SEPPIA_TEST_EQ(h_f16_hw_hi[i] & 0xFFFFu, 0x3C00u);
            SEPPIA_TEST_CHECK(is_f16_nan(static_cast<uint16_t>(h_f16_hw_hi[i] >> 16)));

            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_bf_hw_lo[i] & 0xFFFFu)));
            SEPPIA_TEST_EQ(h_bf_hw_lo[i] >> 16, 0x3F80u);
            SEPPIA_TEST_EQ(h_bf_hw_hi[i] & 0xFFFFu, 0x3F80u);
            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_bf_hw_hi[i] >> 16)));

            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_splat_lo[i] & 0xFFFFu)));
            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_splat_lo[i] >> 16)));
            SEPPIA_TEST_EQ(h_splat_hi[i], 0x3F803F80u);
        } else {
            SEPPIA_TEST_EQ(h_f16_sw_lo[i], static_cast<uint32_t>(ref_f16) | (0x3C00u << 16));
            SEPPIA_TEST_EQ(h_f16_sw_hi[i], 0x3C00u | (static_cast<uint32_t>(ref_f16) << 16));
            SEPPIA_TEST_EQ(h_bf_sw_lo[i], static_cast<uint32_t>(ref_bf) | (0x3F80u << 16));
            SEPPIA_TEST_EQ(h_bf_sw_hi[i], 0x3F80u | (static_cast<uint32_t>(ref_bf) << 16));
            SEPPIA_TEST_EQ(h_f16_hw_lo[i], h_f16_sw_lo[i]);
            SEPPIA_TEST_EQ(h_f16_hw_hi[i], h_f16_sw_hi[i]);
            SEPPIA_TEST_EQ(h_bf_hw_lo[i], h_bf_sw_lo[i]);
            SEPPIA_TEST_EQ(h_bf_hw_hi[i], h_bf_sw_hi[i]);
            SEPPIA_TEST_EQ(h_splat_lo[i],
                           static_cast<uint32_t>(ref_bf) | (static_cast<uint32_t>(ref_bf) << 16));
            SEPPIA_TEST_EQ(h_splat_hi[i], 0x3F803F80u);
        }

        if (b == 0xFFu) {
            SEPPIA_TEST_CHECK(std::isnan(h_ue[i]) && std::isnan(h_ueh[i]));
        } else {
            SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(h_ue[i]),
                           std::bit_cast<uint32_t>(seppia::ue8m0_to_f32(b)));
            SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(h_ueh[i]),
                           std::bit_cast<uint32_t>(seppia::ue8m0_to_f32_half(b)));
        }
    }

    for (int i = 0; i < 128; ++i) {
        if (i == 0x7F) {
            SEPPIA_TEST_CHECK(std::isnan(h_pos[i]));
        } else {
            SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(h_pos[i]),
                           std::bit_cast<uint32_t>(seppia::e4m3_pos_to_f32(static_cast<uint32_t>(i))));
        }
    }
    for (int i = 0; i < 16; ++i) {
        SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(h_e2m1[i]),
                       std::bit_cast<uint32_t>(seppia::e2m1_nibble_to_f32(static_cast<uint8_t>(i))));
    }

    std::vector<float> in_lo;
    std::vector<float> in_hi;
    for (int i = 0; i < 256; ++i) {
        if (i == 0x7F || i == 0xFF) continue;
        in_lo.push_back(seppia::fp8_e4m3_to_f32(static_cast<uint8_t>(i)));
        in_hi.push_back(seppia::fp8_e4m3_to_f32(static_cast<uint8_t>(i ^ 0x80)));
    }
    const float specials[] = {
        0.0f,
        -0.0f,
        std::numeric_limits<float>::denorm_min(),
        -std::numeric_limits<float>::denorm_min(),
        std::ldexp(1.0f, -10),
        std::nextafter(std::ldexp(1.0f, -10), 1.0f),
        std::ldexp(7.5f, -9),
        -std::ldexp(7.5f, -9),
        432.0f,
        -432.0f,
        448.0f,
        -448.0f,
        1e6f,
        -1e6f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::bit_cast<float>(0x7FC00000u),
        std::bit_cast<float>(0xFFC00000u),
        std::bit_cast<float>(0x7F800001u),
        std::bit_cast<float>(0xFF800001u),
    };
    for (float s : specials) {
        in_lo.push_back(s);
        in_hi.push_back(1.0f);
        in_lo.push_back(1.0f);
        in_hi.push_back(s);
    }

    const int n = static_cast<int>(in_lo.size());
    DeviceArray<float> d_lo(in_lo), d_hi(in_hi);
    DeviceArray<uint8_t> d_s1(static_cast<std::size_t>(n));
    DeviceArray<uint16_t> d_hw(static_cast<std::size_t>(n)), d_sw(static_cast<std::size_t>(n));
    probe_fp8_pack_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ctx.stream.get()>>>(
        d_lo.get(), d_hi.get(), n, d_s1.get(), d_hw.get(), d_sw.get());
    CUDA_CHECK(cudaGetLastError());
    ctx.sync();

    const auto h_s1 = d_s1.download();
    const auto h_hw = d_hw.download();
    const auto h_sw = d_sw.download();
    for (int i = 0; i < n; ++i) {
        const uint8_t ref_lo = seppia::f32_to_fp8_e4m3(in_lo[static_cast<std::size_t>(i)]);
        const uint8_t ref_hi = seppia::f32_to_fp8_e4m3(in_hi[static_cast<std::size_t>(i)]);
        const uint16_t ref_pair =
            static_cast<uint16_t>(ref_lo) | (static_cast<uint16_t>(ref_hi) << 8);
        SEPPIA_TEST_EQ(h_sw[static_cast<std::size_t>(i)], ref_pair);

        const uint8_t hw_lo = static_cast<uint8_t>(h_hw[static_cast<std::size_t>(i)] & 0xFFu);
        const uint8_t hw_hi = static_cast<uint8_t>(h_hw[static_cast<std::size_t>(i)] >> 8);
        if (std::isnan(in_lo[static_cast<std::size_t>(i)])) {
            SEPPIA_TEST_CHECK((h_s1[static_cast<std::size_t>(i)] & 0x7Fu) == 0x7Fu);
            SEPPIA_TEST_CHECK((hw_lo & 0x7Fu) == 0x7Fu);
        } else {
            SEPPIA_TEST_EQ(h_s1[static_cast<std::size_t>(i)], ref_lo);
            SEPPIA_TEST_EQ(hw_lo, ref_lo);
        }
        if (std::isnan(in_hi[static_cast<std::size_t>(i)])) {
            SEPPIA_TEST_CHECK((hw_hi & 0x7Fu) == 0x7Fu);
        } else {
            SEPPIA_TEST_EQ(hw_hi, ref_hi);
        }
    }
    std::printf("PASS fp8x exhaustive hw+sw unpack/pack (256 bytes lo+hi, subnormals, NaN, UE8M0, E2M1)\n");
}

void test_dedup_kernel_subnormals_and_large_unpack(const GpuContext& ctx) {
    constexpr int k_rows = 16;
    constexpr int k_cols = 256;
    std::vector<uint8_t> h_w(static_cast<std::size_t>(k_rows) * k_cols);
    for (int r = 0; r < k_rows; ++r) {
        for (int c = 0; c < k_cols; ++c) {
            h_w[static_cast<std::size_t>(r) * k_cols + static_cast<std::size_t>(c)] =
                static_cast<uint8_t>(c);
        }
    }
    std::vector<float> h_sc(k_rows, 1.0f);
    DeviceArray<uint8_t> d_w(h_w);
    DeviceArray<float> d_sc(h_sc);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_rows) * k_cols);
    weights::Dense w_fp8{
        .data = d_w.get(), .scales = d_sc.get(), .rows = k_rows, .cols = k_cols,
        .format = weights::DenseFormat::fp8};
    dense::dequant_rows(w_fp8, d_out.get(), ctx.stream.get());
    ctx.sync();
    const auto out_h = d_out.download();
    for (int c = 0; c < k_cols; ++c) {
        const float got = seppia::bf16_to_f32(out_h[static_cast<std::size_t>(c)]);
        if (c == 0x7F || c == 0xFF) {
            SEPPIA_TEST_CHECK(std::isnan(got));
        } else {
            const float exp = seppia::fp8_e4m3_to_f32(static_cast<uint8_t>(c));
            SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(got), std::bit_cast<uint32_t>(exp));
        }
    }

    std::vector<uint16_t> h_x(k_cols, seppia::f32_to_bf16(1.0f));
    std::vector<uint8_t> h_w_sub(static_cast<std::size_t>(k_rows) * k_cols);
    for (int r = 0; r < k_rows; ++r) {
        for (int c = 0; c < k_cols; ++c) {
            const uint8_t sub = static_cast<uint8_t>(1 + ((r + c) % 7));
            h_w_sub[static_cast<std::size_t>(r) * k_cols + static_cast<std::size_t>(c)] =
                (r & 1) ? static_cast<uint8_t>(sub | 0x80u) : sub;
        }
    }
    DeviceArray<uint16_t> d_x(h_x);
    DeviceArray<float> d_y_sub(k_rows);
    DeviceArray<uint8_t> d_w_sub(h_w_sub);
    weights::Dense w_sub{
        .data = d_w_sub.get(), .scales = d_sc.get(), .rows = k_rows, .cols = k_cols,
        .format = weights::DenseFormat::fp8};
    dense::gemv(d_x.get(), 1, k_cols, w_sub, d_y_sub.get(), ctx.facts, ctx.paths,
                ctx.stream.get());
    ctx.sync();
    const auto y_sub = d_y_sub.download();
    for (int r = 0; r < k_rows; ++r) {
        double ref = 0.0;
        for (int c = 0; c < k_cols; ++c) {
            ref += seppia::fp8_e4m3_to_f32(
                h_w_sub[static_cast<std::size_t>(r) * k_cols + static_cast<std::size_t>(c)]);
        }
        const double got = static_cast<double>(y_sub[static_cast<std::size_t>(r)]);
        SEPPIA_TEST_CHECK(std::abs(ref) > 1.5);
        SEPPIA_TEST_CHECK(std::abs(got - ref) < 1e-2);
    }

    {
        constexpr int k_large_rows = 65540;
        constexpr int k_c = 16;
        std::vector<uint16_t> src_bf16(static_cast<std::size_t>(k_large_rows) * k_c);
        for (int r = 0; r < k_large_rows; ++r) {
            for (int c = 0; c < k_c; ++c) {
                src_bf16[static_cast<std::size_t>(r) * k_c + static_cast<std::size_t>(c)] =
                    seppia::f32_to_bf16(static_cast<float>((r % 11) - 5));
            }
        }
        std::vector<int32_t> row_map(k_large_rows);
        for (int r = 0; r < k_large_rows; ++r) row_map[static_cast<std::size_t>(r)] = k_large_rows - 1 - r;
        DeviceArray<uint16_t> d_src(src_bf16);
        DeviceArray<uint8_t> d_q(static_cast<std::size_t>(k_large_rows) * k_c);
        DeviceArray<float> d_qs(k_large_rows);
        DeviceArray<int32_t> d_rm(row_map);
        DeviceArray<int8_t> d_i8(static_cast<std::size_t>(k_large_rows) * k_c);
        dense::quantize_int8_rows(d_src.get(), k_large_rows, k_c, d_q.get(), d_qs.get(),
                                  ctx.stream.get());
        weights::Dense w_i8{.data = d_q.get(),
                            .scales = d_qs.get(),
                            .row_map = d_rm.get(),
                            .rows = k_large_rows,
                            .cols = k_c,
                            .format = weights::DenseFormat::int8};
        dense::unpack_int8_rows(w_i8, d_i8.get(), k_large_rows, ctx.stream.get());
        ctx.sync();
        const auto h_i8 = d_i8.download();
        const auto h_qs = d_qs.download();
        for (int r : {0, 1, 65535, 65536, 65539}) {
            const int phys = row_map[static_cast<std::size_t>(r)];
            const float exp = static_cast<float>((phys % 11) - 5);
            for (int c = 0; c < k_c; ++c) {
                const float got =
                    static_cast<float>(h_i8[static_cast<std::size_t>(r) * k_c +
                                            static_cast<std::size_t>(c)]) *
                    h_qs[phys];
                SEPPIA_TEST_CHECK(std::abs(got - exp) < 0.1f);
            }
        }
    }
    std::printf("PASS dedup WeightTile/fp8_a16 subnormals+NaN & unpack_int8_rows(rows=65540)\n");
}

#if defined(SEPPIA_HAS_SM120A)
void test_fp8x_120a_blackwell_cvt(const GpuContext& ctx) {
    if (!gpu::has_sm120a_image(ctx.facts.cc())) return;
    DeviceArray<uint32_t> bf_lo(256), bf_hi(256), splat_lo(256), splat_hi(256), e2m1_bf2(16);
    launch_fp8x_probe_120a(bf_lo.get(), bf_hi.get(), splat_lo.get(), splat_hi.get(), e2m1_bf2.get(),
                           ctx.stream.get());
    ctx.sync();
    const auto h_bf_lo = bf_lo.download();
    const auto h_bf_hi = bf_hi.download();
    const auto h_splat_lo = splat_lo.download();
    const auto h_splat_hi = splat_hi.download();
    const auto h_e2m1 = e2m1_bf2.download();
    for (int i = 0; i < 256; ++i) {
        const auto b = static_cast<uint8_t>(i);
        if (b == 0x7Fu || b == 0xFFu) {
            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_bf_lo[i] & 0xFFFFu)));
            SEPPIA_TEST_EQ(h_bf_lo[i] >> 16, 0x3F80u);
            SEPPIA_TEST_EQ(h_bf_hi[i] & 0xFFFFu, 0x3F80u);
            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_bf_hi[i] >> 16)));
            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_splat_lo[i] & 0xFFFFu)));
            SEPPIA_TEST_CHECK(is_bf16_nan(static_cast<uint16_t>(h_splat_lo[i] >> 16)));
            SEPPIA_TEST_EQ(h_splat_hi[i], 0x3F803F80u);
        } else {
            const uint16_t ref_bf = seppia::e4m3_to_bf16_bits(b);
            SEPPIA_TEST_EQ(h_bf_lo[i], static_cast<uint32_t>(ref_bf) | (0x3F80u << 16));
            SEPPIA_TEST_EQ(h_bf_hi[i], 0x3F80u | (static_cast<uint32_t>(ref_bf) << 16));
            SEPPIA_TEST_EQ(h_splat_lo[i],
                           static_cast<uint32_t>(ref_bf) | (static_cast<uint32_t>(ref_bf) << 16));
            SEPPIA_TEST_EQ(h_splat_hi[i], 0x3F803F80u);
        }
    }
    for (int i = 0; i < 16; ++i) {
        const uint16_t lo_exp =
            seppia::f32_to_bf16(seppia::e2m1_nibble_to_f32(static_cast<uint8_t>(i)));
        const uint16_t hi_exp =
            seppia::f32_to_bf16(seppia::e2m1_nibble_to_f32(static_cast<uint8_t>(i ^ 8)));
        SEPPIA_TEST_EQ(static_cast<uint16_t>(h_e2m1[i] & 0xFFFFu), lo_exp);
        SEPPIA_TEST_EQ(static_cast<uint16_t>(h_e2m1[i] >> 16), hi_exp);
    }
    std::printf("PASS fp8x sm_120a Blackwell cvt.rn.bf16x2.e4m3x2/e2m1x2 probe\n");
}
#endif

}  // namespace

int main() {
    if (seppia::test::skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_fp8x", [] {
        GpuContext ctx;
        test_fp8x_exhaustive_hw_and_sw(ctx);
        test_dedup_kernel_subnormals_and_large_unpack(ctx);
#if defined(SEPPIA_HAS_SM120A)
        test_fp8x_120a_blackwell_cvt(ctx);
#endif
    });
}
