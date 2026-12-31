#include "weights/tile_layout.h"
#include "kernels/dense/dense.h"
#include "models/common/footprint.h"
#include "weights/layout.h"
#include "seppia/weights_policy.h"
#include "test_support.h"
#include "weights/repack.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void test_slice_rows_exhaustive() {
    using namespace seppia::weights;

    const std::vector<uint8_t> data_buf(std::size_t{4096} * 512u, 0u);
    const std::vector<uint8_t> scale_buf(std::size_t{4096} * 64u, 0u);
    const std::vector<uint8_t> zero_buf(std::size_t{4096} * 16u, 0u);
    const std::vector<uint8_t> swz_buf(std::size_t{16} * 16u * 512u, 0u);
    const int32_t dummy_map[4]{0, 1, 2, 3};

    std::size_t covered_formats = 0;
    for (const auto& [name, fmt] : k_quant_format_names) {
        if (!has_cap(fmt, QuantCap::dense)) continue;
        (void)name;
        ++covered_formats;
        const FormatSpec spec = format_spec(fmt);

        Dense w{};
        w.data = data_buf.data();
        w.swizzled_scales = swz_buf.data();
        w.format = fmt;

        if (fmt == QuantFormat::exl3) {
            w.scales = scale_buf.data();
            w.zeros = zero_buf.data();
            w.rows = 256;
            w.cols = 256;
            w.group_elems = 128;
            SEPPIA_TEST_CHECK(!slice_rows(w, 0, 128).has_value());
            SEPPIA_TEST_CHECK(!slice_rows(w, 128, 128).has_value());
            continue;
        }

        if (fmt == QuantFormat::bf16) {
            w.rows = 16;
            w.cols = 64;
            const auto sl = slice_rows(w, 3, 5);
            SEPPIA_TEST_CHECK(sl.has_value());
            SEPPIA_TEST_EQ(sl->rows, 5);
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 64 * 2});
            SEPPIA_TEST_CHECK(sl->scales == nullptr);
            SEPPIA_TEST_CHECK(sl->swizzled_scales == nullptr);
            Dense bad_scales = w;
            bad_scales.scales = scale_buf.data();
            SEPPIA_TEST_CHECK(!slice_rows(bad_scales, 0, 4).has_value());
            continue;
        }

        if (fmt == QuantFormat::fp8 || fmt == QuantFormat::int8) {
            w.rows = 16;
            w.cols = 64;
            SEPPIA_TEST_CHECK(!slice_rows(w, 2, 4).has_value());
            w.scales = scale_buf.data();
            const auto sl = slice_rows(w, 3, 5);
            SEPPIA_TEST_CHECK(sl.has_value());
            SEPPIA_TEST_EQ(sl->rows, 5);
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 64});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->scales) - scale_buf.data(),
                           std::ptrdiff_t{3 * 4});
            SEPPIA_TEST_CHECK(sl->swizzled_scales == nullptr);
            continue;
        }

        if (fmt == QuantFormat::int4) {
            w.rows = 16;
            w.cols = 384;
            w.scales = scale_buf.data();
            w.group_elems = 128;
            const auto sym128 = slice_rows(w, 3, 5);
            SEPPIA_TEST_CHECK(sym128.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sym128->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 192});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sym128->scales) - scale_buf.data(),
                           std::ptrdiff_t{3 * 3 * 2});
            SEPPIA_TEST_CHECK(sym128->zeros == nullptr);
            SEPPIA_TEST_CHECK(sym128->swizzled_scales == nullptr);
            SEPPIA_TEST_EQ(sym128->group_elems, 128);

            Dense asym128 = w;
            asym128.zeros = zero_buf.data();
            const auto az = slice_rows(asym128, 3, 5);
            SEPPIA_TEST_CHECK(az.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(az->zeros) - zero_buf.data(),
                           std::ptrdiff_t{3 * 2});

            Dense sym32 = w;
            sym32.group_elems = 32;
            const auto s32 = slice_rows(sym32, 3, 5);
            SEPPIA_TEST_CHECK(s32.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(s32->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 192});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(s32->scales) - scale_buf.data(),
                           std::ptrdiff_t{3 * 12 * 2});
            SEPPIA_TEST_EQ(s32->group_elems, 32);

            Dense bad_g32_zeros = sym32;
            bad_g32_zeros.zeros = zero_buf.data();
            SEPPIA_TEST_CHECK(!slice_rows(bad_g32_zeros, 0, 4).has_value());

            Dense bad_grp = w;
            bad_grp.group_elems = 64;
            SEPPIA_TEST_CHECK(!slice_rows(bad_grp, 0, 4).has_value());
            bad_grp.group_elems = 0;
            SEPPIA_TEST_CHECK(!slice_rows(bad_grp, 0, 4).has_value());
            continue;
        }

        if (fmt == QuantFormat::q8_0) {
            w.rows = 16;
            w.cols = 96;
            const auto packed = slice_rows(w, 3, 5);
            SEPPIA_TEST_CHECK(packed.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(packed->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 3 * 34});
            SEPPIA_TEST_CHECK(packed->scales == nullptr);
            SEPPIA_TEST_CHECK(packed->swizzled_scales == nullptr);

            Dense split = w;
            split.scales = scale_buf.data();
            const auto sp = slice_rows(split, 3, 5);
            SEPPIA_TEST_CHECK(sp.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sp->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 96});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sp->scales) - scale_buf.data(),
                           std::ptrdiff_t{3 * 3 * 2});
            SEPPIA_TEST_CHECK(sp->swizzled_scales == nullptr);
            continue;
        }

        if (fmt == QuantFormat::nvfp4) {
            w.rows = 16;
            w.cols = 64;
            w.global_scale = 0.375f;
            SEPPIA_TEST_CHECK(!slice_rows(w, 2, 4).has_value());
            w.scales = scale_buf.data();
            const auto sl = slice_rows(w, 3, 5);
            SEPPIA_TEST_CHECK(sl.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 32});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->scales) - scale_buf.data(),
                           std::ptrdiff_t{3 * 4});
            SEPPIA_TEST_EQ(sl->global_scale, 0.375f);
            SEPPIA_TEST_CHECK(sl->swizzled_scales == nullptr);
            continue;
        }

        if (fmt == QuantFormat::mxfp8) {
            w.rows = 512;
            w.cols = 256;
            SEPPIA_TEST_CHECK(!slice_rows(w, 0, 128).has_value());
            w.scales = scale_buf.data();

            const auto unaligned = slice_rows(w, 3, 5);
            SEPPIA_TEST_CHECK(unaligned.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(unaligned->data) - data_buf.data(),
                           std::ptrdiff_t{3 * 256});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(unaligned->scales) - scale_buf.data(),
                           std::ptrdiff_t{3 * 8});
            SEPPIA_TEST_CHECK(unaligned->swizzled_scales == nullptr);

            const auto aligned = slice_rows(w, 128, 256);
            SEPPIA_TEST_CHECK(aligned.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(aligned->swizzled_scales) - swz_buf.data(),
                           std::ptrdiff_t{1 * 2 * 512});

            const auto bad_rows = slice_rows(w, 128, 64);
            SEPPIA_TEST_CHECK(bad_rows.has_value());
            SEPPIA_TEST_CHECK(bad_rows->swizzled_scales == nullptr);
            continue;
        }

        if (fmt == QuantFormat::mxfp8_block32) {
            w.rows = 96;
            w.cols = 48;
            w.scales = scale_buf.data();
            SEPPIA_TEST_CHECK(!slice_rows(w, 1, 16).has_value());
            const auto sl = slice_rows(w, 32, 17);
            SEPPIA_TEST_CHECK(sl.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - data_buf.data(),
                           std::ptrdiff_t{32 * 48});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->scales) - scale_buf.data(),
                           std::ptrdiff_t{1 * 2});
            SEPPIA_TEST_CHECK(sl->swizzled_scales == nullptr);
            continue;
        }

        if (fmt == QuantFormat::fp8_block) {
            w.rows = 256;
            w.cols = 144;
            w.scales = scale_buf.data();
            SEPPIA_TEST_CHECK(!slice_rows(w, 64, 64).has_value());
            const auto sl = slice_rows(w, 128, 33);
            SEPPIA_TEST_CHECK(sl.has_value());
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - data_buf.data(),
                           std::ptrdiff_t{128 * 144});
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->scales) - scale_buf.data(),
                           std::ptrdiff_t{1 * 2 * 4});
            SEPPIA_TEST_CHECK(sl->swizzled_scales == nullptr);
            continue;
        }

        w.rows = 16;
        w.cols = spec.qk * 2;
        const auto sl = slice_rows(w, 3, 5);
        SEPPIA_TEST_CHECK(sl.has_value());
        SEPPIA_TEST_EQ(sl->rows, 5);
        SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - data_buf.data(),
                       static_cast<std::ptrdiff_t>(std::size_t{3} * 2u * spec.block_bytes));
        SEPPIA_TEST_CHECK(sl->scales == nullptr);
        SEPPIA_TEST_CHECK(sl->swizzled_scales == nullptr);

        Dense bad_cols = w;
        bad_cols.cols = spec.qk + 1;
        SEPPIA_TEST_CHECK(!slice_rows(bad_cols, 0, 2).has_value());

        Dense bad_scales = w;
        bad_scales.scales = scale_buf.data();
        SEPPIA_TEST_CHECK(!slice_rows(bad_scales, 0, 2).has_value());
    }
    SEPPIA_TEST_EQ(covered_formats, k_dense_format_count);

    for (const auto& [name, fmt] : k_quant_format_names) {
        if (!has_cap(fmt, QuantCap::dense)) continue;
        (void)name;
        const FormatSpec spec = format_spec(fmt);
        Dense w{};
        w.data = data_buf.data();
        w.swizzled_scales = swz_buf.data();
        w.rows = 64;
        w.cols = 256;
        w.format = fmt;
        w.layout = DenseLayout::s8tc_16x32;
        if (spec.dense_s8tc_tile_bytes == 0) {
            SEPPIA_TEST_CHECK(!slice_rows(w, 0, 16).has_value());
        } else {
            const auto sl = slice_rows(w, 16, 32);
            SEPPIA_TEST_CHECK(sl.has_value());
            SEPPIA_TEST_EQ(sl->rows, 32);
            SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - data_buf.data(),
                           static_cast<std::ptrdiff_t>(std::size_t{8} * spec.dense_s8tc_tile_bytes));
            SEPPIA_TEST_CHECK(sl->swizzled_scales == nullptr);
            SEPPIA_TEST_CHECK(!slice_rows(w, 8, 16).has_value());
            SEPPIA_TEST_CHECK(!slice_rows(w, 16, 8).has_value());
        }
    }

    {
        Dense null_w{};
        null_w.rows = 64;
        null_w.cols = 256;
        null_w.format = QuantFormat::int4;
        null_w.group_elems = 32;
        SEPPIA_TEST_CHECK(!slice_rows(null_w, 16, 32).has_value());
        const auto sl = slice_rows(null_w, 16, 32, true);
        SEPPIA_TEST_CHECK(sl.has_value());
        SEPPIA_TEST_CHECK(sl->data == nullptr);
        SEPPIA_TEST_CHECK(sl->scales == nullptr);
        SEPPIA_TEST_EQ(sl->rows, 32);
        SEPPIA_TEST_EQ(sl->group_elems, 32);
    }

    {
        Dense base{};
        base.data = data_buf.data();
        base.rows = 32;
        base.cols = 256;
        base.format = QuantFormat::bf16;
        SEPPIA_TEST_CHECK(!slice_rows(base, -1, 4).has_value());
        SEPPIA_TEST_CHECK(!slice_rows(base, 0, 0).has_value());
        SEPPIA_TEST_CHECK(!slice_rows(base, 0, -4).has_value());
        SEPPIA_TEST_CHECK(!slice_rows(base, 30, 4).has_value());
        SEPPIA_TEST_CHECK(!slice_rows(base, std::numeric_limits<int>::max(), 1).has_value());
        SEPPIA_TEST_CHECK(!slice_rows(base, 0, std::numeric_limits<int>::max()).has_value());

        Dense mapped = base;
        mapped.row_map = dummy_map;
        SEPPIA_TEST_CHECK(!slice_rows(mapped, 0, 4).has_value());

        Dense stripped = base;
        stripped.strip_map = dummy_map;
        SEPPIA_TEST_CHECK(!slice_rows(stripped, 0, 4).has_value());

        Dense bad_zeros = base;
        bad_zeros.zeros = zero_buf.data();
        SEPPIA_TEST_CHECK(!slice_rows(bad_zeros, 0, 4).has_value());

        Dense bad_group = base;
        bad_group.group_elems = 128;
        SEPPIA_TEST_CHECK(!slice_rows(bad_group, 0, 4).has_value());

        Dense bad_fmt = base;
        bad_fmt.format = static_cast<QuantFormat>(255);
        SEPPIA_TEST_CHECK(!slice_rows(bad_fmt, 0, 4).has_value());

        Dense bad_layout = base;
        bad_layout.layout = static_cast<DenseLayout>(99);
        SEPPIA_TEST_CHECK(!slice_rows(bad_layout, 0, 4).has_value());
    }
}

}  // namespace

int main() {
    return seppia::test::run("weights_policy", [] {
    using namespace seppia;
    using namespace seppia::weights;

    {
        const LayerOverrides empty = parse_overrides("   ", ModelConfig::inkling2_mini());
        const Policy p = resolve(QuantFormat::int8, false, empty, ModelConfig::inkling2_mini());
        for (int i = 0; i < ModelConfig::inkling2_mini().num_layers; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == QuantFormat::int8);
            SEPPIA_TEST_CHECK(p.wo[i] == QuantFormat::int8);
            SEPPIA_TEST_CHECK(p.w13_expert[i] == QuantFormat::nvfp4);
            SEPPIA_TEST_CHECK(p.w2_expert[i] == QuantFormat::nvfp4);
        }
        SEPPIA_TEST_CHECK(p.head == QuantFormat::int8);
        SEPPIA_TEST_CHECK(p.embed == QuantFormat::bf16);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(summarize(p) == "int8");
    }

    {
        const LayerOverrides ov =
            parse_overrides("L0-5:bf16,L6-17:int8,head:bf16,embed:int8,wproj0-5:fp8,wo0-5:int4",
                            ModelConfig::inkling2_mini());
        const Policy p = resolve(QuantFormat::q4_k, true, ov, ModelConfig::inkling2_mini());
        for (int i = 0; i <= 5; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == QuantFormat::fp8);
            SEPPIA_TEST_CHECK(p.wo[i] == QuantFormat::int4);
        }
        for (int i = 6; i <= 17; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == QuantFormat::int8);
            SEPPIA_TEST_CHECK(p.wo[i] == QuantFormat::int8);
        }
        for (int i = 18; i < ModelConfig::inkling2_mini().num_layers; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == QuantFormat::q4_k);
            SEPPIA_TEST_CHECK(p.wo[i] == QuantFormat::q4_k);
        }
        SEPPIA_TEST_CHECK(p.head == QuantFormat::bf16);
        SEPPIA_TEST_CHECK(p.embed == QuantFormat::int8);
        SEPPIA_TEST_CHECK(p.is_embed_host);

        const std::string s = summarize(p);
        SEPPIA_TEST_CHECK(s.find("wproj0-5:fp8") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("wo0-5:int4") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("head:bf16") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("embed:int8") != std::string::npos);
    }

    {
        const LayerOverrides ov = parse_overrides("all:int4,L3:fp8", ModelConfig::inkling2_mini());
        const Policy p = resolve(QuantFormat::bf16, false, ov, ModelConfig::inkling2_mini());
        SEPPIA_TEST_CHECK(p.wproj[3] == QuantFormat::fp8);
        SEPPIA_TEST_CHECK(p.wo[3] == QuantFormat::fp8);
        SEPPIA_TEST_CHECK(p.wproj[0] == QuantFormat::int4);
        SEPPIA_TEST_CHECK(p.head == QuantFormat::int4);
        SEPPIA_TEST_CHECK(p.embed == QuantFormat::bf16);
    }

    {
        LayerOverrides ov = parse_overrides("L0-5:bf16,L6-17:int8", ModelConfig::inkling2_mini());
        const Policy host_off = resolve(QuantFormat::fp8, false, ov, ModelConfig::inkling2_mini());
        const Policy host_on = resolve(QuantFormat::fp8, true, ov, ModelConfig::inkling2_mini());
        SEPPIA_TEST_CHECK(hash(host_off) == hash(host_on));

        Policy diff_wo = host_off;
        diff_wo.wo[0] = QuantFormat::int4;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_wo));

        Policy diff_expert = host_off;
        diff_expert.w2_expert[12] = QuantFormat::q6_k;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_expert));

        Policy diff_dir = host_off;
        diff_dir.quant_override_dir = "/tmp/gptq_int4";
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_dir));

        Policy diff_repack = host_off;
        diff_repack.dense_fp8_repack = true;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_repack));
        SEPPIA_TEST_CHECK(summarize(diff_repack).find("dense_fp8_repack") != std::string::npos);
        SEPPIA_TEST_CHECK(summarize(host_off).find("dense_fp8_repack") == std::string::npos);
    }

    SEPPIA_TEST_THROWS((void)parse_overrides("L0-24:bf16", ModelConfig::inkling2_mini());, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L5-2:bf16", ModelConfig::inkling2_mini());, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:bogus", ModelConfig::inkling2_mini());, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("foo:bf16", ModelConfig::inkling2_mini());, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:", ModelConfig::inkling2_mini());, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:bf16,", ModelConfig::inkling2_mini());, std::invalid_argument);

    {
        ModelConfig llama32{};
        llama32.num_layers = 32;
        const LayerOverrides ov = parse_overrides("L0-3:bf16,L28-31:fp8", llama32);
        const Policy p = resolve(QuantFormat::int8, false, ov, llama32);
        SEPPIA_TEST_EQ(p.num_layers(), 32);
        SEPPIA_TEST_CHECK(p.wproj[0] == QuantFormat::bf16);
        SEPPIA_TEST_CHECK(p.wproj[15] == QuantFormat::int8);
        SEPPIA_TEST_CHECK(p.wproj[31] == QuantFormat::fp8);
        SEPPIA_TEST_THROWS((void)parse_overrides("L32:bf16", llama32);, std::invalid_argument);
    }

    {
        static_assert(storage_bytes(Storage::nvfp4_ggml, 64, 1) == 36);
        static_assert(storage_bytes(Storage::q4_k, 2304, 2304) == 9ULL * 144 * 2304);
        static_assert(!storage_bytes(Storage::q4_k, ModelConfig::inkling2_mini().inter_size, 128 * 2304).has_value());
        static_assert(storage_bytes(Storage::q4_k, 256, 0) == 0);
        static_assert(!storage_bytes(Storage::f32, std::numeric_limits<std::size_t>::max() / 2, 2).has_value());
        static_assert(!storage_bytes(static_cast<Storage>(255), 64, 1).has_value());
        static_assert(storage_bytes(Storage::q4_1, 32, 1) == 20);
        static_assert(!storage_bytes(Storage::q4_1, 48, 1).has_value());
        static_assert(storage_bytes(Storage::q5_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());
        static_assert(storage_bytes(Storage::q8_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());

        SEPPIA_TEST_EQ(storage_bytes(Storage::i16, 128, 4).value(), std::size_t{1024});
        SEPPIA_TEST_CHECK(parse_dense("exl3") == QuantFormat::exl3);
        SEPPIA_TEST_CHECK(parse_expert("exl3") == QuantFormat::exl3);
        SEPPIA_TEST_CHECK(parse_exl3_dense("native") == Exl3DenseMode::native);
        SEPPIA_TEST_CHECK(parse_exl3_dense("q8_0") == Exl3DenseMode::q8_0);
        SEPPIA_TEST_CHECK(!parse_exl3_dense("q8q6").has_value());
        SEPPIA_TEST_CHECK(!parse_exl3_dense("q8_hc6").has_value());
        SEPPIA_TEST_EQ(name_of(Exl3DenseMode::native), std::string_view("native"));
        SEPPIA_TEST_EQ(name_of(Exl3DenseMode::q8_0), std::string_view("q8_0"));

        static_assert(storage_bytes(Storage::fp8_e5m2, 16, 4) == 64);
        static_assert(storage_bytes(Storage::fp8_e8m0, 16, 4) == 64);
        static_assert(is_e8m0_scale_storage(Storage::fp8_e8m0));
        static_assert(is_e8m0_scale_storage(Storage::u8));
        static_assert(!is_e8m0_scale_storage(Storage::fp8_e4m3));

        static_assert(format_spec(QuantFormat::q5_0).needs_q8_sum == false);
        static_assert(format_spec(QuantFormat::q2_k).needs_q8_sum == false);
        static_assert(format_spec(QuantFormat::q4_k).needs_q8_sum == true);
        static_assert(format_spec(QuantFormat::mxfp8).qk == 32);
        static_assert(format_spec(QuantFormat::mxfp8).needs_scales == true);
        static_assert(format_spec(QuantFormat::mxfp8_block32).group_rows == 32);
        static_assert(has_cap(QuantFormat::mxfp8_block32, QuantCap::dense_tail_cols));
        static_assert(format_spec(QuantFormat::nvfp4).qk == 16);
        static_assert(format_spec(QuantFormat::fp8_block).group_rows == 128);
        static_assert(has_cap(QuantFormat::fp8_block, QuantCap::dense_tail_cols));
        static_assert(format_spec(QuantFormat::fp8_block).group_rows == 128);

        for (const auto& [name, fmt] : k_quant_format_names) {
            if (has_cap(fmt, QuantCap::dense)) SEPPIA_TEST_CHECK(parse_dense(name) == fmt);
            if (has_cap(fmt, QuantCap::expert)) SEPPIA_TEST_CHECK(parse_expert(name) == fmt);
            SEPPIA_TEST_EQ(name_of(fmt), name);
        }

        const uint8_t dummy_buf[64]{};
        const float dummy_sc = 1.0f;
        Dense ok_mxfp8{};
        ok_mxfp8.data = dummy_buf;
        ok_mxfp8.scales = dummy_buf;
        ok_mxfp8.rows = 32;
        ok_mxfp8.cols = 64;
        ok_mxfp8.format = QuantFormat::mxfp8;
        validate_dense(ok_mxfp8, 64);

        Dense bad_scale = ok_mxfp8;
        bad_scale.scales = nullptr;
        SEPPIA_TEST_THROWS(validate_dense(bad_scale), std::runtime_error);

        Dense bad_gs = ok_mxfp8;
        bad_gs.global_scale = 2.0f;
        SEPPIA_TEST_THROWS(validate_dense(bad_gs), std::runtime_error);

        Dense ok_nvfp4 = ok_mxfp8;
        ok_nvfp4.format = QuantFormat::nvfp4;
        ok_nvfp4.global_scale = 0.5f;
        validate_dense(ok_nvfp4);
        ok_nvfp4.global_scale = std::numeric_limits<float>::quiet_NaN();
        SEPPIA_TEST_THROWS(validate_dense(ok_nvfp4), std::runtime_error);
        ok_nvfp4.global_scale = -1.0f;
        SEPPIA_TEST_THROWS(validate_dense(ok_nvfp4), std::runtime_error);

        Dense ok_blk32 = ok_mxfp8;
        ok_blk32.format = QuantFormat::mxfp8_block32;
        ok_blk32.rows = 33;
        ok_blk32.cols = 48;
        validate_dense(ok_blk32);

        gpu::Facts sm120_facts{};
        sm120_facts.has_block_scaled_mma = true;
        sm120_facts.sms = 170;
        gpu::Facts pro6000_facts = sm120_facts;
        pro6000_facts.sms = 188;
        gpu::Facts non_sm120_facts{};
        non_sm120_facts.has_block_scaled_mma = false;
        Dense lt_mxfp8{};
        lt_mxfp8.data = dummy_buf;
        lt_mxfp8.scales = dummy_buf;
        lt_mxfp8.swizzled_scales = dummy_buf;
        lt_mxfp8.rows = 2048;
        lt_mxfp8.cols = 2048;
        lt_mxfp8.format = QuantFormat::mxfp8;
        static_assert(kernels::dense::k_mxfp8_lt_min_m == 33);
        static_assert(kernels::dense::k_mxfp8_lt_mid_min_m == 48);
        static_assert(kernels::dense::k_mxfp8_lt_wide_min_m == 96);
        for (const gpu::Facts& f : {sm120_facts, pro6000_facts}) {
            SEPPIA_TEST_EQ(kernels::dense::mxfp8_cublaslt_min_m(lt_mxfp8, f), 33);
            for (int m : {1, 8, 9, 12, 16, 24, 32}) {
                SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(lt_mxfp8, m, f));
            }
            for (int m : {33, 40, 48, 64}) {
                SEPPIA_TEST_CHECK(kernels::dense::supports_mxfp8_cublaslt_shape(lt_mxfp8, m, f));
                SEPPIA_TEST_CHECK(
                    !kernels::dense::supports_mxfp8_cublaslt_shape(lt_mxfp8, m, non_sm120_facts));
            }
            Dense mid_n = lt_mxfp8;
            mid_n.rows = 9216;
            SEPPIA_TEST_EQ(kernels::dense::mxfp8_cublaslt_min_m(mid_n, f), 48);
            for (int m : {16, 24, 32, 47}) {
                SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(mid_n, m, f));
            }
            for (int m : {48, 64, 128}) {
                SEPPIA_TEST_CHECK(kernels::dense::supports_mxfp8_cublaslt_shape(mid_n, m, f));
            }
            Dense wide_n = lt_mxfp8;
            wide_n.rows = 12288;
            SEPPIA_TEST_EQ(kernels::dense::mxfp8_cublaslt_min_m(wide_n, f), 96);
            for (int m : {16, 24, 32, 48, 64, 95}) {
                SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(wide_n, m, f));
            }
            for (int m : {96, 128, 512}) {
                SEPPIA_TEST_CHECK(kernels::dense::supports_mxfp8_cublaslt_shape(wide_n, m, f));
            }
        }
        Dense no_swz = lt_mxfp8;
        no_swz.swizzled_scales = nullptr;
        SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(no_swz, 16, sm120_facts));
        Dense narrow_k = lt_mxfp8;
        narrow_k.cols = 128;
        SEPPIA_TEST_CHECK(
            !kernels::dense::supports_mxfp8_cublaslt_shape(narrow_k, 16, sm120_facts));
        Dense short_n = lt_mxfp8;
        short_n.rows = 48;
        SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(short_n, 16, sm120_facts));

        Expert ok_ex{};
        ok_ex.w13 = dummy_buf;
        ok_ex.w13_scale = &dummy_sc;
        ok_ex.w2 = dummy_buf;
        ok_ex.w2_scale = &dummy_sc;
        ok_ex.w13_format = QuantFormat::fp8_block;
        ok_ex.w2_format = QuantFormat::fp8_block;
        ok_ex.gate_up = GateUpLayout::split;
        validate_expert(ok_ex, 256, 256, 8, 2);

        Expert bad_ex = ok_ex;
        bad_ex.gate_up = GateUpLayout::interleaved;
        SEPPIA_TEST_THROWS(validate_expert(bad_ex, 256, 256, 8, 2), std::runtime_error);
        bad_ex = ok_ex;
        bad_ex.w13_scale = nullptr;
        SEPPIA_TEST_THROWS(validate_expert(bad_ex, 256, 256, 8, 2), std::runtime_error);
    }

    {
        using weights::MoeS8tcTileIQ4_XS;
        using weights::MoeS8tcTileQ4_K;
        using weights::supports_moe_s8tc;
        using weights::supports_moe_s8tc_gate_up;

        static_assert(supports_moe_s8tc(QuantFormat::iq4_xs, 512, 2048));
        static_assert(supports_moe_s8tc(QuantFormat::q4_k, 2304, 2304));
        static_assert(supports_moe_s8tc(QuantFormat::q2_k, 512, 2048));
        static_assert(supports_moe_s8tc(QuantFormat::q3_k, 2048, 512));
        static_assert(supports_moe_s8tc_gate_up(QuantFormat::q2_k, GateUpLayout::split, 512, 2048));
        static_assert(supports_moe_s8tc_gate_up(QuantFormat::q3_k, GateUpLayout::split, 512, 2048));
        static_assert(supports_moe_s8tc(QuantFormat::iq4_xs, 16, 4096));
        static_assert(supports_moe_s8tc(QuantFormat::iq4_xs, 16, 5120));
        static_assert(supports_moe_s8tc(QuantFormat::iq4_xs, 16, 8192));
        static_assert(supports_moe_s8tc(QuantFormat::iq4_xs, 16, 8448));
        static_assert(supports_moe_s8tc_gate_up(QuantFormat::q2_k, GateUpLayout::nongated, 256, 256));
        static_assert(!supports_moe_s8tc(QuantFormat::q4_k, 2304, 1152));
        static_assert(!supports_moe_s8tc(QuantFormat::iq4_xs, 24, 256));
        static_assert(!supports_moe_s8tc(QuantFormat::q5_k, 512, 2048));
        static_assert(!supports_moe_s8tc(QuantFormat::q6_k, 512, 2048));
        static_assert(!supports_moe_s8tc(QuantFormat::iq4_xs, 0, 256));
        static_assert(!supports_moe_s8tc(QuantFormat::q4_k, 16, 0));

        static_assert(supports_moe_s8tc_gate_up(QuantFormat::iq4_xs, GateUpLayout::split, 512, 2048));
        static_assert(supports_moe_s8tc_gate_up(QuantFormat::q4_k, GateUpLayout::split, 1152, 2304));
        static_assert(!supports_moe_s8tc_gate_up(QuantFormat::iq4_xs, GateUpLayout::split, 24, 256));
        static_assert(supports_moe_s8tc_gate_up(QuantFormat::iq4_xs, GateUpLayout::interleaved, 8, 256));
        static_assert(!supports_moe_s8tc_gate_up(QuantFormat::q4_k, GateUpLayout::interleaved, 4, 256));

        auto verify_host_roundtrip = [](QuantFormat fmt, int experts, int rows, int cols) {
            const std::size_t blk_b = weights::moe_s8tc_block_bytes(fmt);
            const int n_sb = cols / 256;
            const std::size_t row_b = static_cast<std::size_t>(n_sb) * blk_b;
            const std::size_t total_b = static_cast<std::size_t>(experts) * rows * row_b;
            std::vector<uint8_t> orig(total_b);
            uint32_t state = 0x12345678u ^ static_cast<uint32_t>(cols * 17 + rows);
            for (uint8_t& b : orig) {
                state = state * 1664525u + 1013904223u;
                b = static_cast<uint8_t>(state >> 24);
            }
            std::vector<uint8_t> packed = orig;
            repack_moe_s8tc_inplace(packed.data(), experts, rows, cols, fmt);

            const int n_strips = rows / 16;
            const std::size_t tile_b = weights::moe_s8tc_tile_bytes(fmt);
            const std::size_t strip_b = static_cast<std::size_t>(n_sb) * tile_b;

            for (int e = 0; e < experts; ++e) {
                for (int st = 0; st < n_strips; ++st) {
                    const std::size_t strip_idx = static_cast<std::size_t>(e) * n_strips + st;
                    const uint8_t* p_strip = packed.data() + strip_idx * strip_b;
                    const uint8_t* o_strip = orig.data() + strip_idx * strip_b;
                    for (int sb = 0; sb < n_sb; ++sb) {
                        const uint8_t* tile_ptr = p_strip + static_cast<std::size_t>(sb) * tile_b;
                        if (fmt == QuantFormat::iq4_xs) {
                            MoeS8tcTileIQ4_XS tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t h0 = 0, h1 = 0;
                                std::memcpy(&h0, o_blk, 4);
                                std::memcpy(&h1, o_blk + 4, 4);
                                SEPPIA_TEST_EQ(tile.hdr[r].x, h0);
                                SEPPIA_TEST_EQ(tile.hdr[r].y, h1);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int sub = 0; sub < 8; ++sub) {
                                    for (int gth = 0; gth < 4; ++gth) {
                                        const weights::S8tcU32x2 lp =
                                            weights::moe_s8tc_ql_sub(tile.ql, sub, gid * 4 + gth);
                                        const uint32_t got = hi ? lp.y : lp.x;
                                        uint32_t exp = 0;
                                        std::memcpy(&exp, o_blk + 8 + sub * 16 + gth * 4, 4);
                                        SEPPIA_TEST_EQ(got, exp);
                                    }
                                }
                            }
                        } else if (fmt == QuantFormat::q4_k) {
                            MoeS8tcTileQ4_K tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t h[4]{};
                                std::memcpy(h, o_blk, 16);
                                SEPPIA_TEST_EQ(tile.hdr[r].x, h[0]);
                                SEPPIA_TEST_EQ(tile.hdr[r].y, h[1]);
                                SEPPIA_TEST_EQ(tile.hdr[r].z, h[2]);
                                SEPPIA_TEST_EQ(tile.hdr[r].w, h[3]);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int sub = 0; sub < 8; ++sub) {
                                    const int grp = sub >> 1;
                                    const int sh = (sub & 1) * 4;
                                    for (int gth = 0; gth < 4; ++gth) {
                                        const weights::S8tcU32x2 lp =
                                            weights::moe_s8tc_ql_sub(tile.ql, sub, gid * 4 + gth);
                                        const uint32_t got = hi ? lp.y : lp.x;
                                        uint32_t w_lo = 0, w_hi = 0;
                                        std::memcpy(&w_lo, o_blk + 16 + grp * 32 + gth * 4, 4);
                                        std::memcpy(&w_hi, o_blk + 16 + grp * 32 + 16 + gth * 4, 4);
                                        const uint32_t exp =
                                            ((w_lo >> sh) & 0x0F0F0F0Fu) |
                                            (((w_hi >> sh) & 0x0F0F0F0Fu) << 4);
                                        SEPPIA_TEST_EQ(got, exp);
                                    }
                                }
                            }
                        } else if (fmt == QuantFormat::q2_k) {
                            weights::MoeS8tcTileQ2_K tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t sc[4]{}, dm = 0;
                                std::memcpy(sc, o_blk, 16);
                                std::memcpy(&dm, o_blk + 80, 4);
                                SEPPIA_TEST_EQ(tile.sc[r].x, sc[0]);
                                SEPPIA_TEST_EQ(tile.sc[r].y, sc[1]);
                                SEPPIA_TEST_EQ(tile.sc[r].z, sc[2]);
                                SEPPIA_TEST_EQ(tile.sc[r].w, sc[3]);
                                SEPPIA_TEST_EQ(tile.dm[r], dm);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int n = 0; n < 2; ++n) {
                                    for (int gth = 0; gth < 4; ++gth) {
                                        const weights::S8tcU32x4 qp = tile.qs[n][gid * 4 + gth];
                                        uint32_t e_lo = 0, e_hi = 0;
                                        std::memcpy(&e_lo, o_blk + 16 + n * 32 + gth * 4, 4);
                                        std::memcpy(&e_hi, o_blk + 16 + n * 32 + 16 + gth * 4, 4);
                                        SEPPIA_TEST_EQ(hi ? qp.y : qp.x, e_lo);
                                        SEPPIA_TEST_EQ(hi ? qp.w : qp.z, e_hi);
                                    }
                                }
                            }
                        } else {
                            weights::MoeS8tcTileQ3_K tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t sc[3]{};
                                uint16_t d = 0;
                                std::memcpy(sc, o_blk + 96, 12);
                                std::memcpy(&d, o_blk + 108, 2);
                                SEPPIA_TEST_EQ(tile.sc[r][0], sc[0]);
                                SEPPIA_TEST_EQ(tile.sc[r][1], sc[1]);
                                SEPPIA_TEST_EQ(tile.sc[r][2], sc[2]);
                                SEPPIA_TEST_EQ(tile.d[r], d);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int gth = 0; gth < 4; ++gth) {
                                    const weights::S8tcU32x4 hp = tile.hm[gid * 4 + gth];
                                    uint32_t h_lo = 0, h_hi = 0;
                                    std::memcpy(&h_lo, o_blk + gth * 4, 4);
                                    std::memcpy(&h_hi, o_blk + 16 + gth * 4, 4);
                                    SEPPIA_TEST_EQ(hi ? hp.y : hp.x, h_lo);
                                    SEPPIA_TEST_EQ(hi ? hp.w : hp.z, h_hi);
                                    for (int n = 0; n < 2; ++n) {
                                        const weights::S8tcU32x4 qp = tile.qs[n][gid * 4 + gth];
                                        uint32_t e_lo = 0, e_hi = 0;
                                        std::memcpy(&e_lo, o_blk + 32 + n * 32 + gth * 4, 4);
                                        std::memcpy(&e_hi, o_blk + 32 + n * 32 + 16 + gth * 4, 4);
                                        SEPPIA_TEST_EQ(hi ? qp.y : qp.x, e_lo);
                                        SEPPIA_TEST_EQ(hi ? qp.w : qp.z, e_hi);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        verify_host_roundtrip(QuantFormat::iq4_xs, 2, 32, 256);
        verify_host_roundtrip(QuantFormat::q4_k, 2, 32, 512);
        verify_host_roundtrip(QuantFormat::iq4_xs, 1, 32, 2048);
        verify_host_roundtrip(QuantFormat::q4_k, 1, 32, 2304);
        verify_host_roundtrip(QuantFormat::iq4_xs, 1, 16, 4096);
        verify_host_roundtrip(QuantFormat::q2_k, 2, 32, 2048);
        verify_host_roundtrip(QuantFormat::q3_k, 2, 32, 512);
        verify_host_roundtrip(QuantFormat::q2_k, 1, 16, 512);
        verify_host_roundtrip(QuantFormat::q3_k, 1, 16, 2048);

        {
            std::vector<uint8_t> b0(2u * 32u * 136u, 0x5Au);
            std::vector<uint8_t> b1(2u * 32u * 144u, 0xA5u);
            std::vector<uint8_t> r0 = b0;
            std::vector<uint8_t> r1 = b1;
            repack_moe_s8tc_inplace(r0.data(), 2, 32, 256, QuantFormat::iq4_xs);
            repack_moe_s8tc_inplace(r1.data(), 2, 32, 256, QuantFormat::q4_k);
            const std::vector<MoeS8tcJob> jobs = {
                {b0.data(), 2, 32, 256, QuantFormat::iq4_xs},
                {b1.data(), 2, 32, 256, QuantFormat::q4_k},
            };
            repack_moe_s8tc_batch(jobs);
            SEPPIA_TEST_CHECK(b0 == r0);
            SEPPIA_TEST_CHECK(b1 == r1);
        }

        uint8_t dummy[16]{};
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_inplace(nullptr, 1, 16, 256, QuantFormat::iq4_xs);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_inplace(dummy, 0, 16, 256, QuantFormat::iq4_xs);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_inplace(dummy, 1, 16, 1152, QuantFormat::q4_k);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_inplace(dummy, 1, 16, 256, QuantFormat::q5_k);,
            std::runtime_error);
    }

    {
        static_assert(k_dense_format_count == 30);
        static_assert(k_expert_format_count == 29);
        static_assert(k_quant_format_count == 40);
        static_assert(static_cast<uint8_t>(QuantFormat::exl3) == 14);
        static_assert(static_cast<uint8_t>(Storage::nvfp4_ggml) == 21);

        static_assert(kernels::dense::q8_1_needs_sum(QuantFormat::q4_1));
        static_assert(kernels::dense::q8_1_needs_sum(QuantFormat::q5_1));
        static_assert(kernels::dense::q8_1_needs_sum(QuantFormat::iq1_s));
        static_assert(!kernels::dense::q8_1_needs_sum(QuantFormat::iq1_m));
        static_assert(!kernels::dense::q8_1_needs_sum(QuantFormat::q2_0));
        static_assert(!kernels::dense::q8_1_needs_sum(QuantFormat::iq3_s));

        static_assert(kernels::dense::s8tc_tile_bytes(QuantFormat::iq3_xxs) == 256);
        static_assert(kernels::dense::s8tc_tile_bytes(QuantFormat::iq3_s) == 288);
        static_assert(kernels::dense::s8tc_matrix_bytes(QuantFormat::iq3_xxs, 16, 256) == 8u * 256u);
        static_assert(kernels::dense::s8tc_matrix_bytes(QuantFormat::iq3_s, 16, 256) == 8u * 288u);
        static_assert(kernels::dense::s8tc_matrix_bytes(QuantFormat::iq3_xxs, 16, 288) == 0);
        static_assert(kernels::dense::s8tc_matrix_bytes(QuantFormat::iq3_s, 16, 288) == 0);
        static_assert(kernels::dense::s8tc_matrix_bytes(
                          QuantFormat::iq3_s, std::numeric_limits<int>::max(), 256) == 0 ||
                      kernels::dense::s8tc_matrix_bytes(QuantFormat::iq3_s, 16, 256) == 2304);

        SEPPIA_TEST_CHECK(!weights::storage_to_quant_format(Storage::nvfp4_ggml).has_value());
        SEPPIA_TEST_CHECK(!weights::storage_to_quant_format(Storage::mxfp8_ggml).has_value());
        SEPPIA_TEST_CHECK(!weights::storage_to_quant_format(Storage::nvfp4_ggml).has_value());
        SEPPIA_TEST_CHECK(!weights::storage_to_quant_format(Storage::mxfp8_ggml).has_value());
        SEPPIA_TEST_CHECK(weights::storage_to_quant_format(Storage::q2_0) == QuantFormat::q2_0);
        SEPPIA_TEST_CHECK(weights::storage_to_quant_format(Storage::q2_0) == QuantFormat::q2_0);
        SEPPIA_TEST_CHECK(weights::storage_to_quant_format(Storage::iq1_s) == QuantFormat::iq1_s);
        SEPPIA_TEST_CHECK(weights::storage_to_quant_format(Storage::iq3_s) == QuantFormat::iq3_s);

        std::set<uint64_t> hashes;
        for (QuantFormat df : {QuantFormat::q4_1, QuantFormat::q5_1, QuantFormat::q2_0,
                               QuantFormat::iq1_s, QuantFormat::iq1_m, QuantFormat::iq2_xxs,
                               QuantFormat::iq2_xs, QuantFormat::iq2_s, QuantFormat::iq3_xxs,
                               QuantFormat::iq3_s}) {
            const Policy p = resolve(df, false, {}, ModelConfig::inkling2_mini());
            SEPPIA_TEST_CHECK(hashes.insert(hash(p)).second);
        }

        const uint8_t buf[1024]{};
        Dense d{};
        d.data = buf;
        d.rows = 8;
        d.cols = 256;
        d.format = QuantFormat::iq1_s;
        validate_dense(d, 256);
        const auto sl = slice_rows(d, 2, 3);
        SEPPIA_TEST_CHECK(sl.has_value());
        SEPPIA_TEST_EQ(sl->rows, 3);
        SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - buf, std::ptrdiff_t{2 * 50});
        SEPPIA_TEST_CHECK(!slice_rows(d, 6, 4).has_value());
        Dense dm = d;
        dm.format = QuantFormat::mxfp8_block32;
        dm.scales = buf;
        SEPPIA_TEST_CHECK(!slice_rows(dm, 1, 2).has_value());

        Expert ex_m32{};
        ex_m32.w13 = buf;
        ex_m32.w13_scale = buf;
        ex_m32.w2 = buf;
        ex_m32.w2_scale = buf;
        ex_m32.w13_format = QuantFormat::mxfp8_block32;
        ex_m32.w2_format = QuantFormat::mxfp8_block32;
        ex_m32.gate_up = GateUpLayout::split;
        validate_expert(ex_m32, 64, 64, 4, 2);

        Expert bad_m32 = ex_m32;
        bad_m32.gate_up = GateUpLayout::interleaved;
        SEPPIA_TEST_THROWS(validate_expert(bad_m32, 64, 64, 4, 2), std::runtime_error);
        bad_m32 = ex_m32;
        bad_m32.w13_scale = nullptr;
        SEPPIA_TEST_THROWS(validate_expert(bad_m32, 64, 64, 4, 2), std::runtime_error);
        SEPPIA_TEST_THROWS(validate_expert(ex_m32, 48, 64, 4, 2), std::runtime_error);

        static_assert(can_repack_dense_to_fp8(Storage::bf16));
        static_assert(can_repack_dense_to_fp8(Storage::f16));
        static_assert(can_repack_dense_to_fp8(Storage::f32));
        static_assert(can_repack_dense_to_fp8(Storage::q8_0));
        static_assert(!can_repack_dense_to_fp8(Storage::q6_k));
        static_assert(!can_repack_dense_to_fp8(Storage::q5_k));
        static_assert(!can_repack_dense_to_fp8(Storage::q4_k));
        static_assert(!can_repack_dense_to_fp8(Storage::q4_0));
        static_assert(!can_repack_dense_to_fp8(Storage::iq4_xs));
        static_assert(!can_repack_dense_to_fp8(Storage::fp8_e4m3));

        static_assert(can_repack_dense_to_fp8(QuantFormat::bf16));
        static_assert(can_repack_dense_to_fp8(QuantFormat::q8_0));
        static_assert(!can_repack_dense_to_fp8(QuantFormat::q6_k));
        static_assert(!can_repack_dense_to_fp8(QuantFormat::q5_k));
        static_assert(!can_repack_dense_to_fp8(QuantFormat::q4_k));
        static_assert(!can_repack_dense_to_fp8(QuantFormat::fp8));
        static_assert(!can_repack_dense_to_fp8(QuantFormat::int4));

        int repackable_storages = 0;
        for (int s = 0; s < 34; ++s) {
            const auto st = static_cast<Storage>(s);
            const bool can = can_repack_dense_to_fp8(st);
            const bool expect = (st == Storage::bf16 || st == Storage::f16 ||
                                 st == Storage::f32 || st == Storage::q8_0);
            SEPPIA_TEST_EQ(can, expect);
            if (can) ++repackable_storages;
        }
        SEPPIA_TEST_EQ(repackable_storages, 4);

        for (std::string_view excl : {
                 "token_embd.weight",
                 "model.embed_tokens.weight",
                 "output.weight",
                 "lm_head.weight",
                 "blk.0.ffn_gate_inp.weight",
                 "model.layers.0.mlp.gate.weight",
                 "blk.0.shared_expert_gate.weight",
             }) {
            SEPPIA_TEST_CHECK(seppia::models::is_excluded_fp8_repack_tensor(excl));
        }
        for (std::string_view incl : {
                 "blk.0.attn_q.weight",
                 "blk.0.attn_output.weight",
                 "blk.0.ffn_gate.weight",
                 "model.layers.0.self_attn.q_proj.weight",
             }) {
            SEPPIA_TEST_CHECK(!seppia::models::is_excluded_fp8_repack_tensor(incl));
        }
    }

    test_slice_rows_exhaustive();

    {
        weights::Policy base{};
        base.is_embed_host = true;
        base.dense_fp8_repack = true;
        const auto resolved = weights::resolve_loaded_policy(
            base, 3, weights::QuantFormat::q6_k, weights::QuantFormat::iq3_xxs, false,
            [](std::size_t i) {
                weights::ResolvedLayerFormats f{};
                f.wproj = weights::QuantFormat::iq3_xxs;
                f.wo = (i == 0) ? weights::QuantFormat::iq3_xxs : weights::QuantFormat::q4_k;
                if (i >= 1) {
                    f.w13 = weights::QuantFormat::iq3_xxs;
                    f.w2 = weights::QuantFormat::q4_k;
                }
                return f;
            });
        SEPPIA_TEST_EQ(resolved.wproj.size(), std::size_t{3});
        SEPPIA_TEST_CHECK(resolved.wproj[0] == weights::QuantFormat::iq3_xxs);
        SEPPIA_TEST_CHECK(resolved.wo[0] == weights::QuantFormat::iq3_xxs);
        SEPPIA_TEST_CHECK(resolved.wo[1] == weights::QuantFormat::q4_k);
        SEPPIA_TEST_CHECK(resolved.w13_expert[0] == weights::QuantFormat::iq3_xxs);
        SEPPIA_TEST_CHECK(resolved.w2_expert[0] == weights::QuantFormat::q4_k);
        SEPPIA_TEST_CHECK(resolved.embed == weights::QuantFormat::q6_k);
        SEPPIA_TEST_CHECK(resolved.head == weights::QuantFormat::iq3_xxs);
        SEPPIA_TEST_CHECK(!resolved.is_embed_host);
        SEPPIA_TEST_CHECK(resolved.dense_fp8_repack);

        weights::Policy stale_base = base;
        stale_base.w13_expert.assign(2, weights::QuantFormat::nvfp4);
        stale_base.w2_expert.assign(2, weights::QuantFormat::nvfp4);
        const auto dense_only = weights::resolve_loaded_policy(
            stale_base, 2, weights::QuantFormat::bf16, weights::QuantFormat::bf16, true,
            [](std::size_t) { return weights::ResolvedLayerFormats{}; });
        SEPPIA_TEST_CHECK(dense_only.wproj[0] == weights::QuantFormat::bf16);
        SEPPIA_TEST_CHECK(dense_only.w13_expert.empty());
        SEPPIA_TEST_CHECK(dense_only.w2_expert.empty());
        SEPPIA_TEST_CHECK(dense_only.is_embed_host);

        const auto split_expert = weights::resolve_loaded_policy(
            base, 2, weights::QuantFormat::bf16, weights::QuantFormat::bf16, false,
            [](std::size_t i) {
                weights::ResolvedLayerFormats f{};
                if (i == 0) f.w13 = weights::QuantFormat::q4_k;
                if (i == 1) f.w2 = weights::QuantFormat::q6_k;
                return f;
            });
        SEPPIA_TEST_EQ(split_expert.w13_expert.size(), std::size_t{2});
        SEPPIA_TEST_EQ(split_expert.w2_expert.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(split_expert.w13_expert[0] == weights::QuantFormat::q4_k);
        SEPPIA_TEST_CHECK(split_expert.w13_expert[1] == weights::QuantFormat::q4_k);
        SEPPIA_TEST_CHECK(split_expert.w2_expert[0] == weights::QuantFormat::q6_k);
        SEPPIA_TEST_CHECK(split_expert.w2_expert[1] == weights::QuantFormat::q6_k);
    }

    {
        ModelConfig muse_glimmer{};
        muse_glimmer.num_layers = 52;
        muse_glimmer.experts = 0;

        ModelConfig dense_qwen35 = ModelConfig::qwen35_35b_a3b();
        dense_qwen35.experts = 0;
        dense_qwen35.top_k = 0;

        ModelConfig dense_qwen4 = ModelConfig::qwen4_35b_a3b();
        dense_qwen4.experts = 0;
        dense_qwen4.top_k = 0;

        ModelConfig dense_inkling2 = ModelConfig::inkling2_mini();
        dense_inkling2.experts = 0;
        dense_inkling2.top_k = 0;

        const std::array<ModelConfig, 4> dense_models = {
            muse_glimmer, dense_qwen35, dense_qwen4, dense_inkling2};
        const std::array<QuantFormat, 7> base_formats = {
            QuantFormat::bf16, QuantFormat::int8, QuantFormat::fp8, QuantFormat::q4_k,
            QuantFormat::q5_k, QuantFormat::nvfp4, QuantFormat::exl3};

        for (const ModelConfig& cfg : dense_models) {
            for (const QuantFormat fmt : base_formats) {
                const Policy p = resolve(fmt, false, {}, cfg);
                SEPPIA_TEST_EQ(p.wproj.size(), static_cast<std::size_t>(cfg.num_layers));
                SEPPIA_TEST_EQ(p.wo.size(), static_cast<std::size_t>(cfg.num_layers));
                SEPPIA_TEST_CHECK(p.w13_expert.empty());
                SEPPIA_TEST_CHECK(p.w2_expert.empty());
                SEPPIA_TEST_CHECK(summarize(p).find("expert") == std::string::npos);
            }
        }

        const LayerOverrides mixed_ov =
            parse_overrides("L0-51:q5_k,head:q6_k,embed:q5_k", muse_glimmer);
        const Policy mixed_dense = resolve(QuantFormat::bf16, false, mixed_ov, muse_glimmer);
        SEPPIA_TEST_EQ(mixed_dense.wproj.size(), std::size_t{52});
        SEPPIA_TEST_CHECK(mixed_dense.w13_expert.empty());
        SEPPIA_TEST_CHECK(mixed_dense.w2_expert.empty());
        SEPPIA_TEST_EQ(summarize(mixed_dense), std::string("L0-51:q5_k,head:q6_k,embed:q5_k"));

        ModelConfig nemochonk{};
        nemochonk.num_layers = 40;
        nemochonk.experts = 512;
        nemochonk.top_k = 22;

        ModelConfig deepseek{};
        deepseek.num_layers = 61;
        deepseek.experts = 256;
        deepseek.top_k = 8;

        const std::array<ModelConfig, 5> moe_models = {
            ModelConfig::qwen4_35b_a3b(), ModelConfig::qwen35_35b_a3b(),
            ModelConfig::inkling2_mini(), nemochonk, deepseek};
        for (const ModelConfig& cfg : moe_models) {
            const Policy p = resolve(QuantFormat::fp8, false, {}, cfg);
            SEPPIA_TEST_EQ(p.w13_expert.size(), static_cast<std::size_t>(cfg.num_layers));
            SEPPIA_TEST_EQ(p.w2_expert.size(), static_cast<std::size_t>(cfg.num_layers));
            for (std::size_t i = 0; i < p.w13_expert.size(); ++i) {
                SEPPIA_TEST_CHECK(p.w13_expert[i] == QuantFormat::nvfp4);
                SEPPIA_TEST_CHECK(p.w2_expert[i] == QuantFormat::nvfp4);
            }
        }
    }

    });
}
