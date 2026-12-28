#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "weights/io/gguf.h"
#include "weights/edit.h"
#include "gguf_writer.h"
#include "lora/lora.h"
#include "spec/dflash2/config.h"
#include "models/common/footprint.h"
#include "weights/nvfp4_reorder.h"
#include "weights/layout.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/names.h"
#include "models/inkling2/names.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

void store_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>(v >> 8);
}

void check_f32_bits_exact(std::span<const float> got, std::span<const float> want,
                          std::string_view label, int line) {
    if (got.size() != want.size()) {
        test::fail_at(__FILE__, line,
                      std::string(label) + ": size mismatch " + std::to_string(got.size()) +
                          " vs " + std::to_string(want.size()));
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        const uint32_t ga = std::bit_cast<uint32_t>(got[i]);
        const uint32_t wa = std::bit_cast<uint32_t>(want[i]);
        if (ga != wa) {
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "%.*s: bit mismatch at %zu (got 0x%08x=%.6g, want 0x%08x=%.6g)",
                          static_cast<int>(label.size()), label.data(), i, ga, got[i], wa,
                          want[i]);
            test::fail_at(__FILE__, line, msg);
        }
    }
}

void check_span_eq(std::span<const int64_t> got, std::initializer_list<int64_t> want, int line) {
    if (got.size() != want.size()) {
        test::fail_at(__FILE__, line,
                      "rank mismatch: got " + std::to_string(got.size()) + " want " +
                          std::to_string(want.size()));
    }
    std::size_t i = 0;
    for (int64_t w : want) {
        if (got[i] != w) {
            test::fail_at(__FILE__, line,
                          "dim mismatch at " + std::to_string(i) + ": got " +
                              std::to_string(got[i]) + " want " + std::to_string(w));
        }
        ++i;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, std::string_view substr, int line) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (substr.empty() || std::string_view(e.what()).find(substr) != std::string_view::npos) {
            return;
        }
        test::fail_at(__FILE__, line,
                      "unexpected exception '" + std::string(e.what()) + "' (want '" +
                          std::string(substr) + "')");
    }
    test::fail_at(__FILE__, line, "expected exception containing '" + std::string(substr) + "'");
}

std::vector<std::byte> make_q4_0_bytes(std::size_t elems, uint64_t& seed) {
    const std::size_t n_blk = elems / 32u;
    std::vector<std::byte> buf(n_blk * 18u);
    for (std::size_t b = 0; b < n_blk; ++b) {
        auto* p = reinterpret_cast<uint8_t*>(buf.data() + b * 18u);
        const float scale = 0.0625f * static_cast<float>((b % 7u) + 1u);
        store_u16_le(p, f32_to_f16(scale));
        for (int j = 0; j < 16; ++j) {
            seed = math::splitmix64(seed);
            const uint8_t lo = static_cast<uint8_t>(seed & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>((seed >> 4) & 0x0Fu);
            p[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    return buf;
}

std::vector<std::byte> make_q8_0_bytes(std::size_t elems, uint64_t& seed) {
    const std::size_t n_blk = elems / 32u;
    std::vector<std::byte> buf(n_blk * 34u);
    for (std::size_t b = 0; b < n_blk; ++b) {
        auto* p = reinterpret_cast<uint8_t*>(buf.data() + b * 34u);
        const float scale = 0.03125f * static_cast<float>((b % 5u) + 1u);
        store_u16_le(p, f32_to_f16(scale));
        auto* qs = reinterpret_cast<int8_t*>(p + 2);
        for (int j = 0; j < 32; ++j) {
            seed = math::splitmix64(seed);
            qs[j] = static_cast<int8_t>(static_cast<int>((seed >> 56) & 0x7Fu) - 64);
        }
    }
    return buf;
}

std::vector<std::byte> make_pattern_quant_bytes(weights::Storage storage, std::size_t cols,
                                                std::size_t rows, uint64_t& seed) {
    const auto row_b_opt = weights::storage_bytes(storage, cols, 1);
    SEPPIA_TEST_CHECK(row_b_opt.has_value());
    const std::size_t total_bytes = *row_b_opt * rows;
    std::vector<std::byte> raw(total_bytes);

    auto fill_rand = [&](uint8_t* dst, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            seed = math::splitmix64(seed);
            dst[i] = static_cast<uint8_t>((seed >> 48) & 0xFFu);
        }
    };

    const uint16_t k_d1 = f32_to_f16(0.25f);
    const uint16_t k_d2 = f32_to_f16(0.125f);
    const uint16_t k_m1 = f32_to_f16(-0.5f);

    if (storage == weights::Storage::f32) {
        auto* f = reinterpret_cast<float*>(raw.data());
        for (std::size_t i = 0; i < cols * rows; ++i) {
            f[i] = test::GgufWriter::det_unit_f32(seed) * 3.0f;
        }
        return raw;
    }
    if (storage == weights::Storage::f16) {
        auto* h = reinterpret_cast<uint16_t*>(raw.data());
        for (std::size_t i = 0; i < cols * rows; ++i) {
            h[i] = f32_to_f16(test::GgufWriter::det_unit_f32(seed) * 3.0f);
        }
        return raw;
    }
    if (storage == weights::Storage::bf16) {
        auto* h = reinterpret_cast<uint16_t*>(raw.data());
        for (std::size_t i = 0; i < cols * rows; ++i) {
            h[i] = f32_to_bf16(test::GgufWriter::det_unit_f32(seed) * 3.0f);
        }
        return raw;
    }
    if (storage == weights::Storage::fp8_e4m3) {
        auto* p = reinterpret_cast<uint8_t*>(raw.data());
        for (std::size_t i = 0; i < cols * rows; ++i) {
            p[i] = f32_to_fp8_e4m3(test::GgufWriter::det_unit_f32(seed) * 4.0f);
        }
        return raw;
    }

    auto* base = reinterpret_cast<uint8_t*>(raw.data());
    fill_rand(base, total_bytes);

    auto patch_blocks = [&](std::size_t block_elems, std::size_t block_bytes, auto&& patch_fn) {
        const std::size_t n_blocks = (cols / block_elems) * rows;
        for (std::size_t b = 0; b < n_blocks; ++b) {
            patch_fn(base + b * block_bytes, b);
        }
    };

    switch (storage) {
        case weights::Storage::q4_0:
            patch_blocks(32, 18, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::q4_1:
            patch_blocks(32, 20, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
                store_u16_le(p + 2, k_m1);
            });
            break;
        case weights::Storage::q5_0:
            patch_blocks(32, 22, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::q5_1:
            patch_blocks(32, 24, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
                store_u16_le(p + 2, k_m1);
            });
            break;
        case weights::Storage::q8_0:
            patch_blocks(32, 34, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::q2_0:
            patch_blocks(64, 18, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::q2_k:
            patch_blocks(256, 84, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p + 80, (b & 1u) ? k_d1 : k_d2);
                store_u16_le(p + 82, k_d2);
            });
            break;
        case weights::Storage::q3_k:
            patch_blocks(256, 110, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p + 108, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::q4_k:
            patch_blocks(256, 144, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
                store_u16_le(p + 2, k_d2);
            });
            break;
        case weights::Storage::q5_k:
            patch_blocks(256, 176, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
                store_u16_le(p + 2, k_d2);
            });
            break;
        case weights::Storage::q6_k:
            patch_blocks(256, 210, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p + 208, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq1_s:
            patch_blocks(256, 50, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq1_m:
            patch_blocks(256, 56, [&](uint8_t* p, std::size_t) {
                const uint16_t d = f32_to_f16(0.5f);
                p[48] = static_cast<uint8_t>((p[48] & 0x0Fu) | ((d & 0x000Fu) << 4));
                p[49] = static_cast<uint8_t>((p[49] & 0x0Fu) | ((d & 0x00F0u)));
                p[50] = static_cast<uint8_t>((p[50] & 0x0Fu) | (((d >> 8) & 0x0Fu) << 4));
                p[51] = static_cast<uint8_t>((p[51] & 0x0Fu) | (((d >> 12) & 0x0Fu) << 4));
                p[52] = static_cast<uint8_t>((p[52] & 0x0Fu) | 0x20u);
                p[53] = static_cast<uint8_t>((p[53] & 0x0Fu) | 0x30u);
                p[54] = static_cast<uint8_t>((p[54] & 0x0Fu) | 0x40u);
                p[55] = static_cast<uint8_t>((p[55] & 0x0Fu) | 0x50u);
            });
            break;
        case weights::Storage::iq2_xxs:
            patch_blocks(256, 66, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq2_xs:
            patch_blocks(256, 74, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq2_s:
            patch_blocks(256, 82, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq3_xxs:
            patch_blocks(256, 98, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq3_s:
            patch_blocks(256, 110, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq4_nl:
            patch_blocks(32, 18, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
            });
            break;
        case weights::Storage::iq4_xs:
            patch_blocks(256, 136, [&](uint8_t* p, std::size_t b) {
                store_u16_le(p, (b & 1u) ? k_d1 : k_d2);
                p[2] = 0x5Au;
                p[3] = 0x3Cu;
            });
            break;
        case weights::Storage::mxfp4:
            patch_blocks(32, 17, [&](uint8_t* p, std::size_t b) {
                p[0] = static_cast<uint8_t>(125u + (b % 4u));
            });
            break;
        case weights::Storage::nvfp4_ggml:
            patch_blocks(64, 36, [&](uint8_t* p, std::size_t b) {
                p[0] = 0x38u;
                p[1] = 0x40u;
                p[2] = static_cast<uint8_t>(0x30u + (b % 4u));
                p[3] = 0x44u;
            });
            break;
        case weights::Storage::mxfp8_ggml:
            patch_blocks(128, 132, [&](uint8_t* p, std::size_t b) {
                for (int sb = 0; sb < 4; ++sb) {
                    p[sb] = static_cast<uint8_t>(125u + ((b + static_cast<std::size_t>(sb)) % 4u));
                }
                for (int j = 0; j < 128; ++j) {
                    if ((p[4 + j] & 0x7Fu) == 0x7Fu) p[4 + j] = 0x38u;
                }
            });
            break;
        default:
            test::fail_at(__FILE__, __LINE__, "unexpected storage in make_pattern_quant_bytes");
    }
    return raw;
}

void test_squeeze_trailing_ones_all_ranks() {
    {
        const std::vector<int64_t> empty{};
        check_span_eq(weights::squeeze_trailing_ones(empty, 0), {}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(empty, 1), {}, __LINE__);
    }
    {
        const std::array<int64_t, 1> s1 = {1};
        check_span_eq(weights::squeeze_trailing_ones(s1, 0), {}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(s1, 1), {1}, __LINE__);
    }
    {
        const std::array<int64_t, 4> s1111 = {1, 1, 1, 1};
        check_span_eq(weights::squeeze_trailing_ones(s1111, 0), {}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(s1111, 1), {1}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(s1111, 2), {1, 1}, __LINE__);
    }
    {
        const std::array<int64_t, 4> norm4d = {2048, 1, 1, 1};
        check_span_eq(weights::squeeze_trailing_ones(norm4d, 1), {2048}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(norm4d, 2), {2048, 1}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(norm4d, 3), {2048, 1, 1}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(norm4d, 4), {2048, 1, 1, 1}, __LINE__);
    }
    {
        const std::array<int64_t, 4> mat4d = {256, 151936, 1, 1};
        check_span_eq(weights::squeeze_trailing_ones(mat4d, 1), {256, 151936}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(mat4d, 2), {256, 151936}, __LINE__);
    }
    {
        const std::array<int64_t, 4> t3d = {128, 2, 2, 1};
        check_span_eq(weights::squeeze_trailing_ones(t3d, 1), {128, 2, 2}, __LINE__);
        check_span_eq(weights::squeeze_trailing_ones(t3d, 3), {128, 2, 2}, __LINE__);
    }
    {
        const std::array<int64_t, 4> t4d = {8, 4, 2, 3};
        check_span_eq(weights::squeeze_trailing_ones(t4d, 1), {8, 4, 2, 3}, __LINE__);
    }
    {
        const std::array<int64_t, 4> bad1 = {64, 2, 1, 1};
        check_span_eq(weights::squeeze_trailing_ones(bad1, 1), {64, 2}, __LINE__);
        const std::array<int64_t, 4> bad2 = {64, 32, 2, 1};
        check_span_eq(weights::squeeze_trailing_ones(bad2, 2), {64, 32, 2}, __LINE__);
        const std::array<int64_t, 4> bad3 = {64, 32, 1, 2};
        check_span_eq(weights::squeeze_trailing_ones(bad3, 2), {64, 32, 1, 2}, __LINE__);
        const std::array<int64_t, 3> bad0 = {64, 0, 1};
        check_span_eq(weights::squeeze_trailing_ones(bad0, 1), {64, 0}, __LINE__);
        const std::array<int64_t, 3> badneg = {64, -1, 1};
        check_span_eq(weights::squeeze_trailing_ones(badneg, 1), {64, -1}, __LINE__);
    }

    auto mk_info = [](weights::Container container, std::vector<int64_t> shape) {
        weights::checkpoint::TensorInfo ti{};
        ti.name = "t";
        ti.source_container = container;
        ti.shape = std::move(shape);
        return ti;
    };

    SEPPIA_TEST_CHECK(weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64, 1, 1, 1}), {64}));
    SEPPIA_TEST_CHECK(weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64, 1, 1, 1}), {1, 64}));
    SEPPIA_TEST_CHECK(weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64, 32, 1, 1}), {32, 64}));
    SEPPIA_TEST_CHECK(weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64, 2, 3, 1}), {3, 2, 64}));
    SEPPIA_TEST_CHECK(weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {8, 4, 2, 3}), {3, 2, 4, 8}));

    SEPPIA_TEST_CHECK(!weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64, 2, 1, 1}), {64}));
    SEPPIA_TEST_CHECK(!weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64, 32, 2, 1}), {32, 64}));
    SEPPIA_TEST_CHECK(!weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64, 32, 1, 2}), {32, 64}));
    SEPPIA_TEST_CHECK(!weights::tensor_shape_matches(
        mk_info(weights::Container::gguf, {64}), {1, 64}));

    SEPPIA_TEST_CHECK(weights::tensor_shape_matches(
        mk_info(weights::Container::safetensors, {32, 64}), {32, 64}));
    SEPPIA_TEST_CHECK(!weights::tensor_shape_matches(
        mk_info(weights::Container::safetensors, {32, 64, 1, 1}), {32, 64}));

    weights::checkpoint::TensorInfo q4_2d{};
    q4_2d.source_container = weights::Container::gguf;
    q4_2d.storage = weights::Storage::q4_0;
    q4_2d.shape = {128, 32};
    q4_2d.bytes = *weights::storage_bytes(weights::Storage::q4_0, 128, 32);
    weights::checkpoint::TensorInfo q4_4d = q4_2d;
    q4_4d.shape = {128, 32, 1, 1};
    weights::checkpoint::TensorInfo q4_bad = q4_2d;
    q4_bad.shape = {128, 32, 2, 1};
    SEPPIA_TEST_CHECK(models::s8tc_repacked_bytes(q4_2d) > 0);
    SEPPIA_TEST_EQ(models::s8tc_repacked_bytes(q4_4d), models::s8tc_repacked_bytes(q4_2d));
    SEPPIA_TEST_EQ(models::s8tc_repacked_bytes(q4_bad), std::size_t{0});

    test::TempDir tmp("seppia_squeeze_callers");
    {
        const auto p = tmp.child("scalars.gguf");
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "test");
        const std::array<float, 1> s_ok = {2.5f};
        const std::array<float, 2> s_bad = {1.0f, 2.0f};
        w.add_f32_tensor("scalar_4d", {1, 1, 1, 1}, s_ok);
        w.add_f32_tensor("non_scalar_4d", {2, 1, 1, 1}, s_bad);
        w.emit_tensors();
        w.write_to(p);
        const weights::checkpoint::Bundle b(p);
        SEPPIA_TEST_NEAR(weights::read_scalar_f32(b, "scalar_4d"), 2.5f, 0.0f);
        expect_throws([&] { (void)weights::read_scalar_f32(b, "non_scalar_4d"); },
                      "expected 0D or [1] scalar", __LINE__);
    }

    {
        const auto lora_ok = tmp.child("lora_4d.gguf");
        test::GgufWriter w;
        w.header(0, 3);
        w.kv_str("general.type", "adapter");
        w.kv_str("adapter.type", "lora");
        w.kv_f32("adapter.lora.alpha", 8.0f);
        std::vector<float> a_vals(64u * 4u, 0.25f);
        std::vector<float> b_vals(4u * 32u, 0.5f);
        std::vector<float> ma_vals(64u * 4u * 2u, 0.125f);
        std::vector<float> mb_vals(4u * 32u * 2u, 0.25f);
        w.add_f32_tensor("blk.0.attn_q.weight.lora_a", {64, 4, 1, 1}, a_vals);
        w.add_f32_tensor("blk.0.attn_q.weight.lora_b", {4, 32, 1, 1}, b_vals);
        w.add_f32_tensor("blk.0.ffn_down_exps.weight.lora_a", {64, 4, 2, 1}, ma_vals);
        w.add_f32_tensor("blk.0.ffn_down_exps.weight.lora_b", {4, 32, 2, 1}, mb_vals);
        w.emit_tensors();
        w.write_to(lora_ok);

        const std::vector<lora::Linear> targets = {
            {.key = "blk.0.attn_q.weight", .rows = 32, .cols = 64},
            {.key = "blk.0.ffn_down_exps.weight", .rows = 32, .cols = 64, .experts = 2},
        };
        const std::vector<lora::File> files = {{lora_ok, 1.0f}};
        const lora::Stack stack = lora::open(files, targets);
        SEPPIA_TEST_CHECK(lora::active_linear(stack, "blk.0.attn_q.weight") != nullptr);
        SEPPIA_TEST_CHECK(
            lora::active_linear(stack, "blk.0.ffn_down_exps.weight") != nullptr);

        const auto lora_bad = tmp.child("lora_bad_4d.gguf");
        test::GgufWriter wb;
        wb.header(0, 3);
        wb.kv_str("general.type", "adapter");
        wb.kv_str("adapter.type", "lora");
        wb.kv_f32("adapter.lora.alpha", 8.0f);
        std::vector<float> a_bad(64u * 4u * 2u, 0.25f);
        wb.add_f32_tensor("blk.0.attn_q.weight.lora_a", {64, 4, 2, 1}, a_bad);
        wb.add_f32_tensor("blk.0.attn_q.weight.lora_b", {4, 32, 1, 1}, b_vals);
        wb.emit_tensors();
        wb.write_to(lora_bad);
        const std::vector<lora::File> bad_files = {{lora_bad, 1.0f}};
        expect_throws([&] { (void)lora::open(bad_files, targets); }, "lora_a has shape", __LINE__);
    }

    {
        ModelConfig cfg{};
        cfg.num_layers = 4;
        cfg.hidden = 16;

        const auto cvec_ok = tmp.child("cvec_4d.gguf");
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "controlvector");
        std::vector<float> dir(16, 0.5f);
        w.add_f32_tensor("direction.1", {16, 1, 1, 1}, dir);
        w.emit_tensors();
        w.write_to(cvec_ok);

        weights::edit::Settings ec{};
        ec.control_vectors.push_back(weights::edit::ControlVector{cvec_ok, 1.0f});
        const weights::edit::ParsedPlan plan = weights::edit::parse(ec, cfg);
        SEPPIA_TEST_CHECK(plan.kind != weights::edit::Kind::none);

        const auto cvec_bad = tmp.child("cvec_bad_4d.gguf");
        test::GgufWriter wb;
        wb.header(0, 1);
        wb.kv_str("general.architecture", "controlvector");
        std::vector<float> bad_dir(32, 0.5f);
        wb.add_f32_tensor("direction.1", {16, 2, 1, 1}, bad_dir);
        wb.emit_tensors();
        wb.write_to(cvec_bad);

        weights::edit::Settings ec_bad{};
        ec_bad.control_vectors.push_back(weights::edit::ControlVector{cvec_bad, 1.0f});
        expect_throws([&] { (void)weights::edit::parse(ec_bad, cfg); }, "must be 1D", __LINE__);
    }
}

void test_read_tensor_f32_all_ggml_formats() {
    struct FormatCase {
        const char* name;
        uint32_t ggml_type;
        weights::Storage storage;
        std::size_t cols;
        bool is_quant;
    };
    constexpr std::array<FormatCase, 27> k_formats = {{
        {"f32", 0u, weights::Storage::f32, 32u, false},
        {"f16", 1u, weights::Storage::f16, 32u, false},
        {"bf16", 30u, weights::Storage::bf16, 32u, false},
        {"fp8_e4m3", 43u, weights::Storage::fp8_e4m3, 32u, false},
        {"q4_0", 2u, weights::Storage::q4_0, 64u, true},
        {"q4_1", 3u, weights::Storage::q4_1, 64u, true},
        {"q5_0", 6u, weights::Storage::q5_0, 64u, true},
        {"q5_1", 7u, weights::Storage::q5_1, 64u, true},
        {"q8_0", 8u, weights::Storage::q8_0, 64u, true},
        {"q2_0", 42u, weights::Storage::q2_0, 128u, true},
        {"q2_k", 10u, weights::Storage::q2_k, 256u, true},
        {"q3_k", 11u, weights::Storage::q3_k, 256u, true},
        {"q4_k", 12u, weights::Storage::q4_k, 256u, true},
        {"q5_k", 13u, weights::Storage::q5_k, 256u, true},
        {"q6_k", 14u, weights::Storage::q6_k, 256u, true},
        {"iq1_s", 19u, weights::Storage::iq1_s, 256u, true},
        {"iq1_m", 29u, weights::Storage::iq1_m, 256u, true},
        {"iq2_xxs", 16u, weights::Storage::iq2_xxs, 256u, true},
        {"iq2_xs", 17u, weights::Storage::iq2_xs, 256u, true},
        {"iq2_s", 22u, weights::Storage::iq2_s, 256u, true},
        {"iq3_xxs", 18u, weights::Storage::iq3_xxs, 256u, true},
        {"iq3_s", 21u, weights::Storage::iq3_s, 256u, true},
        {"iq4_nl", 20u, weights::Storage::iq4_nl, 64u, true},
        {"iq4_xs", 23u, weights::Storage::iq4_xs, 256u, true},
        {"mxfp4", 39u, weights::Storage::mxfp4, 64u, true},
        {"nvfp4_ggml", 40u, weights::Storage::nvfp4_ggml, 128u, true},
        {"mxfp8_ggml", 46u, weights::Storage::mxfp8_ggml, 128u, true},
    }};

    test::TempDir tmp("seppia_all_ggml_f32");
    const auto path = tmp.child("all_27_formats.gguf");
    test::GgufWriter w;
    w.header(0, 1);
    w.kv_str("general.architecture", "test_quant_matrix");

    uint64_t seed = 0x5EED20261222ULL;
    struct StoredRef {
        std::string name_1d;
        std::string name_2d;
        std::vector<std::byte> raw_1d;
        std::vector<std::byte> raw_2d;
    };
    std::vector<StoredRef> refs;
    refs.reserve(k_formats.size());

    for (const FormatCase& fc : k_formats) {
        StoredRef sr{};
        sr.name_1d = std::string("t1d_") + fc.name;
        sr.name_2d = std::string("t2d_") + fc.name;
        sr.raw_1d = make_pattern_quant_bytes(fc.storage, fc.cols, 1u, seed);
        sr.raw_2d = make_pattern_quant_bytes(fc.storage, fc.cols, 3u, seed);

        const std::array<uint64_t, 4> ne_1d = {fc.cols, 1u, 1u, 1u};
        const std::array<uint64_t, 4> ne_2d = {fc.cols, 3u, 1u, 1u};
        w.add_tensor(sr.name_1d, ne_1d, fc.ggml_type, sr.raw_1d);
        w.add_tensor(sr.name_2d, ne_2d, fc.ggml_type, sr.raw_2d);
        refs.push_back(std::move(sr));
    }

    const std::array<int32_t, 8> i32_vals = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<uint64_t, 1> ne_i32 = {8u};
    w.add_tensor("unsupported_i32", ne_i32, 26u, std::as_bytes(std::span<const int32_t>(i32_vals)));
    const std::array<int8_t, 8> i8_vals = {1, -2, 3, -4, 5, -6, 7, -8};
    w.add_tensor("unsupported_i8", ne_i32, 24u, std::as_bytes(std::span<const int8_t>(i8_vals)));

    uint8_t q4_exact[18]{};
    store_u16_le(q4_exact, f32_to_f16(0.5f));
    for (int j = 0; j < 16; ++j) {
        q4_exact[2 + j] = static_cast<uint8_t>(j | ((15 - j) << 4));
    }
    const std::array<uint64_t, 4> ne_32 = {32u, 1u, 1u, 1u};
    w.add_tensor("analytical_q4_0", ne_32, 2u, std::as_bytes(std::span<const uint8_t>(q4_exact)));

    uint8_t q8_exact[34]{};
    store_u16_le(q8_exact, f32_to_f16(0.25f));
    for (int j = 0; j < 32; ++j) {
        q8_exact[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j - 16));
    }
    w.add_tensor("analytical_q8_0", ne_32, 8u, std::as_bytes(std::span<const uint8_t>(q8_exact)));

    w.emit_tensors();
    w.write_to(path);

    const weights::checkpoint::Bundle bundle(path);
    std::size_t tested = 0;
    for (std::size_t idx = 0; idx < k_formats.size(); ++idx) {
        const FormatCase& fc = k_formats[idx];
        const StoredRef& sr = refs[idx];

        auto build_expected = [&](const std::vector<std::byte>& raw, std::size_t rows,
                                  float gscale) {
            if (!fc.is_quant) {
                return seppia::decode_scalar_f32(fc.storage, raw.data(), raw.size(), fc.cols * rows,
                                                 fc.name, true);
            }
            const auto rb = weights::storage_bytes(fc.storage, fc.cols, 1);
            SEPPIA_TEST_CHECK(rb.has_value());
            std::vector<float> ref(fc.cols * rows);
            for (std::size_t r = 0; r < rows; ++r) {
                weights::dequant_row_f32(fc.storage, raw.data() + r * *rb, static_cast<int>(fc.cols),
                                       ref.data() + r * fc.cols, gscale);
            }
            return ref;
        };

        const std::vector<float> got_1d = weights::read_tensor_f32(bundle, sr.name_1d);
        const std::vector<float> want_1d = build_expected(sr.raw_1d, 1u, 1.0f);
        check_f32_bits_exact(got_1d, want_1d, sr.name_1d, __LINE__);

        const std::vector<float> got_2d = weights::read_tensor_f32(bundle, sr.name_2d);
        const std::vector<float> want_2d = build_expected(sr.raw_2d, 3u, 1.0f);
        check_f32_bits_exact(got_2d, want_2d, sr.name_2d, __LINE__);

        bool any_nonzero = false;
        for (float v : got_2d) {
            SEPPIA_TEST_CHECK(std::isfinite(v));
            if (v != 0.0f) any_nonzero = true;
        }
        SEPPIA_TEST_CHECK(any_nonzero);

        if (fc.storage == weights::Storage::nvfp4_ggml) {
            const std::vector<float> got_scaled = weights::read_tensor_f32(bundle, sr.name_2d, 2.5f);
            const std::vector<float> want_scaled = build_expected(sr.raw_2d, 3u, 2.5f);
            check_f32_bits_exact(got_scaled, want_scaled, "nvfp4_ggml_scaled", __LINE__);
        }
        ++tested;
    }
    SEPPIA_TEST_EQ(tested, k_formats.size());

    {
        const std::vector<float> q4_vals = weights::read_tensor_f32(bundle, "analytical_q4_0");
        SEPPIA_TEST_EQ(q4_vals.size(), std::size_t{32});
        for (int j = 0; j < 16; ++j) {
            SEPPIA_TEST_NEAR(q4_vals[static_cast<std::size_t>(j)],
                             static_cast<float>(j - 8) * 0.5f, 0.0f);
            SEPPIA_TEST_NEAR(q4_vals[static_cast<std::size_t>(j + 16)],
                             static_cast<float>((15 - j) - 8) * 0.5f, 0.0f);
        }
    }
    {
        const std::vector<float> q8_vals = weights::read_tensor_f32(bundle, "analytical_q8_0");
        SEPPIA_TEST_EQ(q8_vals.size(), std::size_t{32});
        for (int j = 0; j < 32; ++j) {
            SEPPIA_TEST_NEAR(q8_vals[static_cast<std::size_t>(j)],
                             static_cast<float>(j - 16) * 0.25f, 0.0f);
        }
    }

    expect_throws([&] { (void)weights::read_tensor_f32(bundle, "unsupported_i32"); },
                  "unsupported storage", __LINE__);
    expect_throws([&] { (void)weights::read_tensor_f32(bundle, "unsupported_i8"); },
                  "unsupported storage", __LINE__);
}

void test_unsloth_dflash2_4d_quant_gguf() {
    constexpr int k_hidden = 64;
    constexpr int k_inter = 128;
    constexpr int k_layers = 2;
    constexpr int k_q_heads = 2;
    constexpr int k_kv_heads = 1;
    constexpr int k_head_dim = 64;
    constexpr int k_q_dim = k_q_heads * k_head_dim;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_vocab = 16;
    constexpr int k_rank = 32;
    constexpr int k_conv_k = 2;
    constexpr int k_conv_grp = 16;
    constexpr int k_conv_out = 2 * k_conv_k * (k_hidden / k_conv_grp);
    constexpr int k_taps = 2;
    constexpr int k_tap_cols = k_taps * k_hidden;

    test::TempDir tmp("seppia_unsloth_dflash2");
    const auto path = tmp.child("unsloth_dflash2.gguf");
    test::GgufWriter w;
    w.header(0, 15);
    w.kv_str("general.architecture", "dflash");
    w.kv_u32("dflash.embedding_length", k_hidden);
    w.kv_u32("dflash.feed_forward_length", k_inter);
    w.kv_u32("dflash.block_count", k_layers);
    w.kv_u32("dflash.attention.head_count", k_q_heads);
    w.kv_u32("dflash.attention.head_count_kv", k_kv_heads);
    w.kv_u32("dflash.attention.key_length", k_head_dim);
    w.kv_u32("dflash.block_size", 8u);
    w.kv_u32("dflash.mask_token_id", 3u);
    w.kv_u32("dflash.conv_kernel_size", k_conv_k);
    w.kv_u32("dflash.conv_group_size", k_conv_grp);
    w.kv_u32("dflash.selector_rank", k_rank);
    w.kv_u32("dflash.selector_top_k", 8u);
    w.kv_u32("dflash.attention.sliding_window", 512u);
    const std::array<int32_t, 2> target_layers = {1, 2};
    w.kv_i32_array("dflash.target_layers", target_layers);

    uint64_t seed = 0xDF1A542001ULL;
    auto add_norm_4d = [&](std::string_view name, int len) {
        std::vector<float> vals(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) vals[static_cast<std::size_t>(i)] = 1.0f + 0.01f * i;
        w.add_f32_tensor(name, {static_cast<uint64_t>(len), 1u, 1u, 1u}, vals);
    };
    auto add_q4_4d = [&](std::string_view name, int rows, int cols) {
        const std::vector<std::byte> raw =
            make_q4_0_bytes(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), seed);
        const std::array<uint64_t, 4> ne = {
            static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), 1u, 1u};
        w.add_tensor(name, ne, 2u, raw);
        return raw;
    };
    auto add_q8_4d = [&](std::string_view name, int rows, int cols) {
        const std::vector<std::byte> raw =
            make_q8_0_bytes(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), seed);
        const std::array<uint64_t, 4> ne = {
            static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), 1u, 1u};
        w.add_tensor(name, ne, 8u, raw);
        return raw;
    };

    const std::vector<std::byte> fc_raw = add_q8_4d("fc.weight", k_hidden, k_tap_cols);
    add_norm_4d("enc.output_norm.weight", k_hidden);
    add_norm_4d("output_norm.weight", k_hidden);
    (void)add_q4_4d("selector_hidden.weight", k_rank, k_hidden);
    const std::vector<std::byte> pred_raw =
        add_q4_4d("selector_predecessor.weight", k_vocab, k_rank);
    const std::vector<std::byte> succ_raw =
        add_q8_4d("selector_successor.weight", k_vocab, k_rank);

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_norm_4d(p + "attn_norm.weight", k_hidden);
        add_norm_4d(p + "ffn_norm.weight", k_hidden);
        add_norm_4d(p + "attn_q_norm.weight", k_head_dim);
        add_norm_4d(p + "attn_k_norm.weight", k_head_dim);
        (void)add_q8_4d(p + "attn_q.weight", k_q_dim, k_hidden);
        (void)add_q8_4d(p + "attn_k.weight", k_kv_dim, k_hidden);
        (void)add_q8_4d(p + "attn_v.weight", k_kv_dim, k_hidden);
        (void)add_q4_4d(p + "attn_output.weight", k_hidden, k_q_dim);
        (void)add_q4_4d(p + "ffn_gate.weight", k_inter, k_hidden);
        (void)add_q4_4d(p + "ffn_up.weight", k_inter, k_hidden);
        (void)add_q4_4d(p + "ffn_down.weight", k_hidden, k_inter);
        w.add_det_f32_tensor(p + "attn_conv_base", {k_hidden, k_conv_k, 2u, 1u}, seed, 0.5f);
        (void)add_q8_4d(p + "attn_conv_proj.weight", k_conv_out, k_hidden);
        w.add_det_f32_tensor(p + "ffn_conv_base", {k_hidden, k_conv_k, 2u, 1u}, seed, 0.5f);
        (void)add_q8_4d(p + "ffn_conv_proj.weight", k_conv_out, k_hidden);
    }

    w.emit_tensors();
    w.write_to(path);

    const weights::checkpoint::Bundle bundle(path);
    SEPPIA_TEST_CHECK(bundle.gguf() != nullptr);
    const spec::dflash2::Config cfg = spec::dflash2::parse_config_gguf(*bundle.gguf());
    SEPPIA_TEST_EQ(cfg.vocab_size, k_vocab);
    SEPPIA_TEST_EQ(cfg.hidden_size, k_hidden);
    SEPPIA_TEST_EQ(cfg.selector_rank, k_rank);

    spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, "fc.weight"),
                                {k_hidden, k_tap_cols});
    spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, "hidden_norm.weight"), {k_hidden});
    spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, "norm.weight"), {k_hidden});
    spec::dflash2::check_tensor_shape(
        spec::dflash2::require_tensor(bundle, "candidate_selector.hidden_projection.weight"),
        {k_rank, k_hidden});
    spec::dflash2::check_tensor_shape(
        spec::dflash2::require_tensor(bundle, "candidate_selector.predecessor_codebook"),
        {k_vocab, k_rank});
    spec::dflash2::check_tensor_shape(
        spec::dflash2::require_tensor(bundle, "candidate_selector.successor_codebook"),
        {k_vocab, k_rank});
    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, p + "input_layernorm.weight"),
                                    {k_hidden});
        spec::dflash2::check_tensor_shape(
            spec::dflash2::require_tensor(bundle, p + "post_attention_layernorm.weight"), {k_hidden});
        spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, p + "self_attn.q_norm.weight"),
                                    {k_head_dim});
        spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, p + "self_attn.k_norm.weight"),
                                    {k_head_dim});
        spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, p + "self_attn.q_proj.weight"),
                                    {k_q_dim, k_hidden});
        spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, p + "self_attn.o_proj.weight"),
                                    {k_hidden, k_q_dim});
        spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bundle, p + "mlp.gate_proj.weight"),
                                    {k_inter, k_hidden});
        spec::dflash2::check_tensor_shape(
            spec::dflash2::require_tensor(bundle, p + "attention_conv.base_kernel"),
            {2, k_conv_k, k_hidden});
        spec::dflash2::check_tensor_shape(
            spec::dflash2::require_tensor(bundle, p + "mlp_conv.base_kernel"),
            {2, k_conv_k, k_hidden});
    }

    auto verify_bf16_dequant = [&](std::string_view logical_name, weights::Storage storage,
                                   const std::vector<std::byte>& raw, int rows, int cols,
                                   int line) {
        const weights::checkpoint::TensorInfo& ti = spec::dflash2::require_tensor(bundle, logical_name);
        const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        std::vector<uint16_t> got_bf16(elems);
        spec::dflash2::read_tensor_bf16_into(bundle, ti, got_bf16.data(), elems);

        const auto row_b = weights::storage_bytes(storage, static_cast<std::size_t>(cols), 1);
        SEPPIA_TEST_CHECK(row_b.has_value());
        std::vector<float> row_f32(static_cast<std::size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            weights::dequant_row_f32(storage, raw.data() + static_cast<std::size_t>(r) * *row_b, cols,
                                   row_f32.data());
            for (int c = 0; c < cols; ++c) {
                const uint16_t want = f32_to_bf16(row_f32[static_cast<std::size_t>(c)]);
                const uint16_t got =
                    got_bf16[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                             static_cast<std::size_t>(c)];
                if (got != want) {
                    test::fail_at(__FILE__, line,
                                  "dflash2 bf16 mismatch for " + std::string(logical_name));
                }
            }
        }
    };

    verify_bf16_dequant("candidate_selector.predecessor_codebook", weights::Storage::q4_0, pred_raw,
                        k_vocab, k_rank, __LINE__);
    verify_bf16_dequant("candidate_selector.successor_codebook", weights::Storage::q8_0, succ_raw,
                        k_vocab, k_rank, __LINE__);
    verify_bf16_dequant("fc.weight", weights::Storage::q8_0, fc_raw, k_hidden, k_tap_cols,
                        __LINE__);

    {
        const weights::checkpoint::TensorInfo& hnorm = spec::dflash2::require_tensor(bundle, "hidden_norm.weight");
        std::vector<uint16_t> got_bf16(k_hidden);
        spec::dflash2::read_tensor_bf16_into(bundle, hnorm, got_bf16.data(), k_hidden);
        for (int i = 0; i < k_hidden; ++i) {
            SEPPIA_TEST_EQ(got_bf16[static_cast<std::size_t>(i)], f32_to_bf16(1.0f + 0.01f * i));
        }
    }

    const auto bad_path = tmp.child("unsloth_dflash2_bad.gguf");
    test::GgufWriter wb;
    wb.header(0, 1);
    wb.kv_str("general.architecture", "dflash");
    wb.add_det_f32_tensor("output_norm.weight", {k_hidden, 2u, 1u, 1u}, seed, 1.0f);
    wb.add_tensor("selector_predecessor.weight",
                  std::array<uint64_t, 4>{k_rank, k_vocab, 2u, 1u}, 2u,
                  make_q4_0_bytes(static_cast<std::size_t>(k_rank) * k_vocab * 2u, seed));
    wb.add_det_f32_tensor("blk.0.attn_conv_base", {k_hidden, k_conv_k, 2u, 2u}, seed, 1.0f);
    wb.emit_tensors();
    wb.write_to(bad_path);
    const weights::checkpoint::Bundle bad_bundle(bad_path);
    expect_throws(
        [&] {
            spec::dflash2::check_tensor_shape(spec::dflash2::require_tensor(bad_bundle, "norm.weight"),
                                        {k_hidden});
        },
        "rank mismatch", __LINE__);
    expect_throws(
        [&] {
            spec::dflash2::check_tensor_shape(
                spec::dflash2::require_tensor(bad_bundle, "candidate_selector.predecessor_codebook"),
                {k_vocab, k_rank});
        },
        "rank mismatch", __LINE__);
    expect_throws(
        [&] {
            spec::dflash2::check_tensor_shape(
                spec::dflash2::require_tensor(bad_bundle, "layers.0.attention_conv.base_kernel"),
                {2, k_conv_k, k_hidden});
        },
        "rank mismatch", __LINE__);
}

void test_inkling2_quantized_loop_ctrl_and_4d_gguf() {
    using namespace seppia::models::inkling2;
    using seppia::models::inkling2::TensorRole;

    struct CtrlCase {
        TensorRole role;
        uint32_t ggml_type;
        weights::Storage storage;
        std::size_t cols;
        std::size_t rows;
        bool pad_4d;
    };
    constexpr std::size_t k_down_cols = static_cast<std::size_t>(2 * k_hidden);
    constexpr std::size_t k_rank = static_cast<std::size_t>(k_gate_rank);
    constexpr std::size_t k_hid = static_cast<std::size_t>(k_hidden);

    constexpr std::array<CtrlCase, 12> k_ctrl_cases = {{
        {TensorRole::loop_attn_down, 12u, weights::Storage::q4_k, k_down_cols, k_rank, false},
        {TensorRole::loop_attn_forget, 8u, weights::Storage::q8_0, k_rank, k_hid, true},
        {TensorRole::loop_attn_gain, 2u, weights::Storage::q4_0, k_rank, k_hid, true},
        {TensorRole::loop_k_down, 14u, weights::Storage::q6_k, k_down_cols, k_rank, true},
        {TensorRole::loop_k_forget, 20u, weights::Storage::iq4_nl, k_rank, k_hid, false},
        {TensorRole::loop_k_gain, 6u, weights::Storage::q5_0, k_rank, k_hid, true},
        {TensorRole::loop_v_down, 23u, weights::Storage::iq4_xs, k_down_cols, k_rank, false},
        {TensorRole::loop_v_forget, 1u, weights::Storage::f16, k_rank, k_hid, true},
        {TensorRole::loop_v_gain, 30u, weights::Storage::bf16, k_rank, k_hid, true},
        {TensorRole::loop_mlp_down, 13u, weights::Storage::q5_k, k_down_cols, k_rank, true},
        {TensorRole::loop_mlp_forget, 39u, weights::Storage::mxfp4, k_rank, k_hid, false},
        {TensorRole::loop_mlp_gain, 0u, weights::Storage::f32, k_rank, k_hid, true},
    }};

    test::TempDir tmp("seppia_i2_loop_ctrl_quant");
    const auto path = tmp.child("inkling2_loop_ctrl_quant.gguf");
    test::GgufWriter w;
    w.header(0, 1);
    w.kv_str("general.architecture", "inkling2_loop");

    uint64_t seed = 0x1A2B3C4D5E6FULL;
    std::vector<std::vector<std::byte>> ctrl_raws;
    ctrl_raws.reserve(k_ctrl_cases.size());
    for (const CtrlCase& c : k_ctrl_cases) {
        std::vector<std::byte> raw = make_pattern_quant_bytes(c.storage, c.cols, c.rows, seed);
        const std::string name = seppia::models::inkling2::gguf_name(c.role, 6);
        if (c.pad_4d) {
            const std::array<uint64_t, 4> ne = {c.cols, c.rows, 1u, 1u};
            w.add_tensor(name, ne, c.ggml_type, raw);
        } else {
            const std::array<uint64_t, 2> ne = {c.cols, c.rows};
            w.add_tensor(name, ne, c.ggml_type, raw);
        }
        ctrl_raws.push_back(std::move(raw));
    }

    const std::vector<std::byte> rel_raw =
        make_pattern_quant_bytes(weights::Storage::f16, static_cast<std::size_t>(k_d_rel),
                                 static_cast<std::size_t>(k_rel_extent), seed);
    w.add_tensor(seppia::models::inkling2::gguf_name(TensorRole::attn_rel_proj, 0),
                 std::array<uint64_t, 4>{static_cast<uint64_t>(k_d_rel),
                                         static_cast<uint64_t>(k_rel_extent), 1u, 1u},
                 1u, rel_raw);

    std::vector<float> k_static_vals(static_cast<std::size_t>(k_conv_k) * k_kv_dim);
    for (float& v : k_static_vals) v = test::GgufWriter::det_unit_f32(seed);
    w.add_f32_tensor(seppia::models::inkling2::gguf_name(TensorRole::attn_k_sconv_static, 5),
                     {static_cast<uint64_t>(k_conv_k), static_cast<uint64_t>(k_kv_dim), 1u, 1u},
                     k_static_vals);

    std::vector<float> k_slide_vals(static_cast<std::size_t>(k_conv_k) * k_kv_dim);
    for (float& v : k_slide_vals) v = test::GgufWriter::det_unit_f32(seed);
    w.add_f32_tensor(seppia::models::inkling2::gguf_name(TensorRole::attn_k_sconv_weight, 0),
                     {static_cast<uint64_t>(k_conv_k), 1u, static_cast<uint64_t>(k_kv_dim), 1u},
                     k_slide_vals);

    std::vector<std::vector<std::byte>> mq_raws;
    for (int l = k_loop_start; l < k_loop_end; ++l) {
        const bool use_q4_k = ((l % 2) == 0);
        const weights::Storage st = use_q4_k ? weights::Storage::q4_k : weights::Storage::q8_0;
        const uint32_t gt = use_q4_k ? 12u : 8u;
        std::vector<std::byte> raw = make_pattern_quant_bytes(st, k_hid, 4u, seed);
        w.add_tensor(seppia::models::inkling2::gguf_name(TensorRole::loop_msg_query, l),
                     std::array<uint64_t, 4>{k_hid, 4u, 1u, 1u}, gt, raw);
        mq_raws.push_back(std::move(raw));
    }

    w.emit_tensors();
    w.write_to(path);

    const weights::checkpoint::Bundle bundle(path);

    expect_throws([&] { (void)bundle.read_f32("blk.6.loop_q_ctrl_down.weight"); },
                  "cannot be decoded as scalar f32", __LINE__);

    for (std::size_t i = 0; i < k_ctrl_cases.size(); ++i) {
        const CtrlCase& c = k_ctrl_cases[i];
        const std::vector<float> got = read_role_f32(bundle, c.role, 6);
        SEPPIA_TEST_EQ(got.size(), c.cols * c.rows);

        std::vector<float> want;
        if (weights::is_float_storage(c.storage)) {
            want = seppia::decode_scalar_f32(c.storage, ctrl_raws[i].data(), ctrl_raws[i].size(),
                                             c.cols * c.rows, "ctrl_ref", false);
        } else {
            const auto rb = weights::storage_bytes(c.storage, c.cols, 1);
            SEPPIA_TEST_CHECK(rb.has_value());
            want.resize(c.cols * c.rows);
            for (std::size_t r = 0; r < c.rows; ++r) {
                weights::dequant_row_f32(c.storage, ctrl_raws[i].data() + r * *rb,
                                       static_cast<int>(c.cols), want.data() + r * c.cols);
            }
        }
        check_f32_bits_exact(got, want, seppia::models::inkling2::gguf_name(c.role, 6), __LINE__);
    }

    {
        const std::vector<float> got_rel = read_rel_proj_f32(bundle, 0);
        const std::vector<float> deq = seppia::decode_scalar_f32(
            weights::Storage::f16, rel_raw.data(), rel_raw.size(),
            static_cast<std::size_t>(k_d_rel) * k_rel_extent, "rel_ref", false);
        std::vector<float> want_rel(deq.size());
        for (int d = 0; d < k_rel_extent; ++d) {
            for (int c = 0; c < k_d_rel; ++c) {
                want_rel[static_cast<std::size_t>(c) * k_rel_extent + static_cast<std::size_t>(d)] =
                    deq[static_cast<std::size_t>(d) * k_d_rel + static_cast<std::size_t>(c)];
            }
        }
        check_f32_bits_exact(got_rel, want_rel, "attn_rel_proj_4d_f16", __LINE__);
    }

    {
        const std::vector<float> got_static =
            read_sconv_static_f32(bundle, TensorRole::attn_k_sconv_static, 5);
        SEPPIA_TEST_EQ(got_static.size(), static_cast<std::size_t>(k_conv_k) * k_kv_dim);
        const std::vector<float> got_slide =
            read_sconv_weight_f32(bundle, TensorRole::attn_k_sconv_weight, 0, k_kv_dim);
        check_f32_bits_exact(got_slide, k_slide_vals, "attn_k_conv_4d", __LINE__);
    }

    {
        const std::vector<float> got_mq = read_message_queries_f32(bundle);
        constexpr std::size_t k_loop_layers = static_cast<std::size_t>(k_loop_end - k_loop_start);
        SEPPIA_TEST_EQ(got_mq.size(), k_loop_layers * 4u * k_hid);
        for (std::size_t i = 0; i < k_loop_layers; ++i) {
            const int l = k_loop_start + static_cast<int>(i);
            const weights::Storage st =
                ((l % 2) == 0) ? weights::Storage::q4_k : weights::Storage::q8_0;
            const auto rb = weights::storage_bytes(st, k_hid, 1);
            SEPPIA_TEST_CHECK(rb.has_value());
            std::vector<float> want_layer(4u * k_hid);
            for (std::size_t r = 0; r < 4u; ++r) {
                weights::dequant_row_f32(st, mq_raws[i].data() + r * *rb, k_hidden,
                                       want_layer.data() + r * k_hid);
            }
            check_f32_bits_exact(
                std::span<const float>(got_mq).subspan(i * 4u * k_hid, 4u * k_hid), want_layer,
                "loop_msg_query_4d_quant", __LINE__);
        }
    }

    const auto bad_path = tmp.child("inkling2_bad_4d.gguf");
    test::GgufWriter wb;
    wb.header(0, 1);
    wb.kv_str("general.architecture", "inkling2_loop");
    wb.add_det_f32_tensor(seppia::models::inkling2::gguf_name(TensorRole::attn_rel_proj, 0),
                          {static_cast<uint64_t>(k_d_rel), static_cast<uint64_t>(k_rel_extent), 2u,
                           1u},
                          seed, 1.0f);
    wb.add_det_f32_tensor(seppia::models::inkling2::gguf_name(TensorRole::loop_msg_query, k_loop_start),
                          {k_hid, 4u, 2u, 1u}, seed, 1.0f);
    wb.emit_tensors();
    wb.write_to(bad_path);
    const weights::checkpoint::Bundle bad_bundle(bad_path);
    expect_throws([&] { (void)read_rel_proj_f32(bad_bundle, 0); }, "unexpected shape", __LINE__);
    expect_throws([&] { (void)read_message_queries_f32(bad_bundle); }, "unexpected shape",
                  __LINE__);
}

}  // namespace

int main() {
    test_squeeze_trailing_ones_all_ranks();
    test_read_tensor_f32_all_ggml_formats();
    test_unsloth_dflash2_4d_quant_gguf();
    test_inkling2_quantized_loop_ctrl_and_4d_gguf();
    std::printf("PASS gguf_shared_loader\n");
    return 0;
}
