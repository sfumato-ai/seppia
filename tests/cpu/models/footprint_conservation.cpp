#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "models/common/footprint.h"
#include "weights/bundle.h"
#include "models/common/registry.h"
#include "core/layout.h"
#include "models/inkling2/arch.h"
#include "models/qwen4/ple.h"
#include "plan_fixtures.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace seppia;
using namespace seppia::models;

std::vector<std::byte> make_bf16_bytes(std::size_t elems) {
    return std::vector<std::byte>(elems * sizeof(uint16_t), std::byte{0x3Cu});
}

void write_mmproj_gguf(const fs::path& path, int out_hidden) {
    const std::vector<std::byte> payload = make_bf16_bytes(static_cast<std::size_t>(out_hidden * 4));
    test::GgufWriter w;
    w.header(1, 3);
    w.kv_str("general.architecture", "clip");
    w.kv_str("general.type", "mmproj");
    w.kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(out_hidden));
    const std::array<uint64_t, 2> dims = {4u, static_cast<uint64_t>(out_hidden)};
    w.add_tensor("v.proj.weight", dims, test::GgufWriter::k_ggml_bf16, payload);
    w.emit_tensors(32);
    w.write_to(path);
}

struct FamilyFixtureSpec {
    ArchFamily id = ArchFamily::unknown;
    std::string gguf_arch;
    std::string json_config;
    std::string st_embed = "model.embed_tokens.weight";
    std::string st_head = "lm_head.weight";
    std::string st_dense = "model.layers.0.self_attn.q_proj.weight";
    std::string st_vision = "visual.patch_embed.proj.weight";
    std::string st_drafter = "mtp.layers.0.proj.weight";
    std::string st_expert;
    std::string st_host_table;
    std::string gguf_extra_dense = "blk.0.attn_q.weight";
    bool has_experts = false;
    bool has_host_table = false;
    bool auto_mmproj = true;
    bool expect_embed_host = true;
};

FamilyFixtureSpec fixture_for(ArchFamily id) {
    switch (id) {
        case ArchFamily::qwen4:
            return {
                .id = id,
                .gguf_arch = "qwen4exp",
                .json_config =
                    R"({"model_type":"qwen4_moe","ple_layer_ids":[1],"architectures":["Qwen4MoeForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"num_experts":4,"num_experts_per_tok":2})",
                .st_embed = "model.language_model.embed_tokens.weight",
                .st_dense = "model.language_model.layers.0.self_attn.q_proj.weight",
                .st_vision = "model.visual.patch_embed.proj.weight",
                .st_drafter = "mtp.layers.0.self_attn.q_proj.weight",
                .st_expert = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                .st_host_table =
                    "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight",
                .has_experts = true,
                .has_host_table = true,
            };
        case ArchFamily::qwen35:
            return {
                .id = id,
                .gguf_arch = "qwen35moe",
                .json_config =
                    R"({"model_type":"qwen3_5_moe","architectures":["Qwen3_5MoeForCausalLM"],"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"num_experts":4,"num_experts_per_tok":2})",
                .st_drafter = "mtp.fc.weight",
                .st_expert = "model.layers.0.mlp.experts.0.gate_proj.weight",
                .has_experts = true,
            };
        case ArchFamily::nemochonk:
            return {
                .id = id,
                .gguf_arch = "nemochonk",
                .json_config =
                    R"({"model_type":"nemochonk","architectures":["NemochonkForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"hybrid_layer_pattern":"ME","num_experts":4,"num_experts_per_tok":2,"gdp":{"enabled":true},"residual":{"wide_residual":{"enabled":true}}})",
                .st_embed = "mm_embeddings.tok_embeddings.weight",
                .st_head = "output.weight",
                .st_dense = "layers.0.attention.wq.weight",
                .st_vision = "mm_embeddings.vision_language_projection.weight",
                .st_drafter = "mtp.proj.weight",
                .st_expert = "layers.1.experts.0.w1.weight",
                .has_experts = true,
            };
        case ArchFamily::deepseek:
            return {
                .id = id,
                .gguf_arch = "deepseek41",
                .json_config =
                    R"({"model_type":"deepseek_v41","architectures":["DeepseekV41ForCausalLM"],"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"vocab_size":1024,"n_routed_experts":4,"num_experts_per_tok":2,"kv_lora_rank":64,"q_lora_rank":64,"qk_rope_head_dim":32,"qk_nope_head_dim":32,"v_head_dim":32,"compress_ratios":[1,1],"kv_source_layer_ids":[0,1],"index_source_layer_ids":[0,1],"engram_layer_ids":[0]})",
                .st_embed = "language_model.model.embed_tokens.weight",
                .st_head = "language_model.lm_head.weight",
                .st_dense = "language_model.model.layers.0.self_attn.q_a_proj.weight",
                .st_vision = "model.vision_tower.patch.weight",
                .st_drafter = "language_model.mtp.0.proj.weight",
                .st_expert = "model.layers.0.mlp.experts.w13.weight",
                .st_host_table = "language_model.model.layers.0.engram.table.weight",
                .gguf_extra_dense = "blk.0.attn_q_a.weight",
                .has_experts = true,
                .has_host_table = true,
                .auto_mmproj = false,
                .expect_embed_host = false,
            };
        case ArchFamily::inkling2:
            return {
                .id = id,
                .gguf_arch = "inkling2_loop",
                .json_config =
                    R"({"model_type":"inkling2","architectures":["Inkling2ForCausalLM"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":24,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"loop_start":4,"loop_end":20,"loop_passes":2})",
                .st_embed = "model.llm.embed.weight",
                .st_head = "model.llm.unembed.weight",
                .st_dense = "model.llm.layers.0.attn.qkv.weight",
                .st_vision = "model.vision_tower.patch.weight",
                .gguf_extra_dense = "blk.0.attn_qkv.weight",
                .auto_mmproj = false,
            };
        case ArchFamily::muse_glimmer:
            return {
                .id = id,
                .gguf_arch = "muse_glimmer",
                .json_config =
                    R"({"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"sliding_window":128,"layer_types":["sliding_attention","full_attention"]})",
            };
        default:
            return {};
    }
}

constexpr std::size_t expected_aligned(std::size_t bytes) {
    return ((bytes + 255u) / 256u) * 256u;
}

struct PlaneOracle {
    std::size_t data = 0;
    std::size_t scales = 0;
    std::size_t swizzled = 0;

    constexpr std::size_t bytes() const {
        return expected_aligned(data) + expected_aligned(scales) + expected_aligned(swizzled);
    }
};

PlaneOracle stacked_oracle(weights::QuantFormat fmt, std::size_t rows, std::size_t cols) {
    using enum weights::QuantFormat;
    const auto elems = rows * cols;
    if (fmt == mxfp8 && rows >= 32 && cols % 32 == 0) {
        const auto tiles = ((rows + 127) / 128) * ((cols + 127) / 128);
        const bool tiled = rows >= 64 && rows % 16 == 0 && cols >= 256;
        return {elems, elems / 32, tiled ? tiles * 512u : 0u};
    }
    if ((fmt == int8 || fmt == fp8) && rows >= 32 && cols % 16 == 0) return {elems, rows * 4};
    return {2 * elems};
}

void check_dense_allocations(weights::DensePlanes planes, PlaneOracle expected) {
    alignas(256) static std::array<std::byte, 256 * 1024> backing{};
    SEPPIA_TEST_CHECK(expected.bytes() < backing.size());
    std::array<std::size_t, 3> sizes{};
    std::size_t calls = 0;
    auto heap = Bump::over(backing.data(), expected.bytes());
    const auto dst = planes.allocate([&](std::size_t n) {
        sizes.at(calls++) = n;
        return heap.alloc(n);
    });
    SEPPIA_TEST_EQ(calls, 1u + (expected.scales != 0) + (expected.swizzled != 0));
    SEPPIA_TEST_EQ(sizes[0], expected.data);
    SEPPIA_TEST_EQ(sizes[1], expected.scales);
    SEPPIA_TEST_EQ(sizes[2], expected.swizzled);
    SEPPIA_TEST_EQ(dst.data, backing.data());
    auto* scales = backing.data() + expected_aligned(expected.data);
    SEPPIA_TEST_EQ(dst.scales, expected.scales ? scales : nullptr);
    SEPPIA_TEST_EQ(dst.swizzled, expected.swizzled ? scales + expected_aligned(expected.scales)
                                                  : nullptr);
    SEPPIA_TEST_EQ(heap.used_bytes(), expected.bytes());
    SEPPIA_TEST_EQ(planes.reserved_bytes(), expected.bytes());
    SEPPIA_TEST_EQ(planes.payload_bytes(), expected.data + expected.scales + expected.swizzled);
    auto short_heap = Bump::over(backing.data(), heap.offset - 1);
    SEPPIA_TEST_THROWS(planes.bind(short_heap), std::runtime_error);
    auto exact = Bump::over(backing.data(), heap.offset);
    planes.bind(exact);
    SEPPIA_TEST_EQ(exact.offset, heap.offset);
}

void test_dense_allocations() {
    constexpr int sizes[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 80, 127, 128, 129, 144};
    constexpr int widths[] = {1, 15, 16, 17, 31, 32, 33, 127, 128, 224, 240, 255, 256, 257, 288};
    for (const int rows : sizes) {
        for (const int cols : widths) {
            for (const auto& [name, fmt] : weights::k_quant_format_names) {
        if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
                check_dense_allocations(weights::stacked_float_planes(fmt, rows, cols),
                                        stacked_oracle(fmt, rows, cols));
            }
            const auto n = static_cast<std::size_t>(rows) * cols;
            check_dense_allocations(weights::row_quant_planes(rows, cols), {n, 4u * rows});
            if (cols % 16 == 0) {
                check_dense_allocations(weights::nvfp4_planes(rows, cols), {n / 2, n / 16});
            }
            if (cols % 32 == 0) {
                check_dense_allocations(weights::split_q8_planes(rows, cols), {n, n / 16});
                const auto tiles = ((rows + 127) / 128) * ((cols + 127) / 128);
                check_dense_allocations(weights::mxfp8_planes(rows, cols, true),
                                        {n, n / 32, 512u * tiles});
            }
        }
    }
    SEPPIA_TEST_THROWS(weights::matrix_elements(0, 4), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::row_quant_planes(32, -1), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::nvfp4_planes(16, 15), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::mxfp8_planes(32, 16, true), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::split_q8_planes(32, 31), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::add_matrix_rows(-1, 32), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::add_matrix_rows(std::numeric_limits<int>::max(), 1),
                       std::runtime_error);
    const weights::DensePlanes overflow{std::numeric_limits<std::size_t>::max() - 255u, 256u};
    SEPPIA_TEST_THROWS(overflow.reserved_bytes(), std::overflow_error);
    SEPPIA_TEST_THROWS(overflow.payload_bytes(), std::overflow_error);
    auto cursor = Bump::measure();
    cursor.offset = std::numeric_limits<std::size_t>::max() - 3;
    SEPPIA_TEST_THROWS(weights::bump_offset(cursor, 1, 8), std::overflow_error);
    SEPPIA_TEST_EQ(cursor.offset, std::numeric_limits<std::size_t>::max() - 3);
    SEPPIA_TEST_THROWS(weights::bump_offset(cursor, 5, 1), std::overflow_error);
    SEPPIA_TEST_EQ(cursor.offset, std::numeric_limits<std::size_t>::max() - 3);
}

void test_dense_cursor_alignment() {
    alignas(256) std::array<std::byte, 4096> backing{};
    constexpr std::size_t widths[] = {0, 1, 255, 256, 257, 511, 512, 513};
    for (std::size_t prefix = 0; prefix < 256; ++prefix) {
        for (auto data : widths) {
            for (auto scales : widths) {
                for (auto swizzled : widths) {
                    const weights::DensePlanes planes{data, scales, swizzled};
                    const auto start = prefix ? 256u : 0u;
                    const auto scale_at = start + expected_aligned(data);
                    const auto swizzle_at = scale_at + expected_aligned(scales);
                    const auto end = swizzled ? swizzle_at + swizzled
                                            : (scales ? scale_at + scales : start + data);
                    auto measured = Bump::measure();
                    measured.alloc(prefix);
                    planes.bind(measured);
                    SEPPIA_TEST_EQ(measured.offset, end);
                    SEPPIA_TEST_EQ(measured.used_bytes(), expected_aligned(end));
                    auto bounded = Bump::over(backing.data(), end);
                    bounded.alloc(prefix);
                    const auto dst = planes.bind(bounded);
                    SEPPIA_TEST_EQ(dst.data, backing.data() + start);
                    SEPPIA_TEST_EQ(dst.scales, scales ? backing.data() + scale_at : nullptr);
                    SEPPIA_TEST_EQ(dst.swizzled, swizzled ? backing.data() + swizzle_at : nullptr);
                    SEPPIA_TEST_EQ(bounded.offset, end);
                }
            }
        }
    }
}

using weights::Storage;
struct EncodedRow {
    uint32_t ggml;
    Storage storage;
    std::size_t bytes_per_256;
    std::size_t tile_16x32 = 0;

    constexpr std::size_t dense_rows() const { return storage == Storage::nvfp4_ggml ? 17u : 33u; }

    constexpr std::size_t matrix_bytes(std::size_t rows, bool tiled, bool split_q8 = false) const {
        if (storage == Storage::f32) return expected_aligned(rows * 512u);
        if (storage == Storage::nvfp4_ggml) {
            return expected_aligned(rows * 128u) + expected_aligned(rows * 16u);
        }
        if (tiled && tile_16x32) return expected_aligned(((rows + 15u) / 16u) * 8u * tile_16x32);
        if (split_q8 && storage == Storage::q8_0) {
            return expected_aligned(rows * 256u) + expected_aligned(rows * 16u);
        }
        return expected_aligned(rows * bytes_per_256);
    }
};

constexpr EncodedRow k_bf16{30, Storage::bf16, 512};
constexpr EncodedRow k_mxfp4{39, Storage::mxfp4, 136};
constexpr auto k_gguf_rows = std::to_array<EncodedRow>({
    {0, Storage::f32, 1024},       {1, Storage::f16, 512},        {2, Storage::q4_0, 144, 288},
    {3, Storage::q4_1, 160},       {6, Storage::q5_0, 176, 352},  {7, Storage::q5_1, 192},
    {8, Storage::q8_0, 272, 544},  {10, Storage::q2_k, 84},       {11, Storage::q3_k, 110, 256},
    {12, Storage::q4_k, 144, 320}, {13, Storage::q5_k, 176, 384}, {14, Storage::q6_k, 210, 448},
    {16, Storage::iq2_xxs, 66},    {17, Storage::iq2_xs, 74},     {18, Storage::iq3_xxs, 98, 256},
    {19, Storage::iq1_s, 50},      {20, Storage::iq4_nl, 144, 288},
    {21, Storage::iq3_s, 110, 288}, {22, Storage::iq2_s, 82},     {23, Storage::iq4_xs, 136, 320},
    {24, Storage::i8, 256},        {25, Storage::i16, 512},       {26, Storage::i32, 1024},
    {27, Storage::i64, 2048},      {29, Storage::iq1_m, 56},      k_bf16,
    k_mxfp4,                       {40, Storage::nvfp4_ggml, 144},
    {42, Storage::q2_0, 72},       {43, Storage::fp8_e4m3, 256},  {46, Storage::mxfp8_ggml, 264},
});

void test_weight_axes() {
    using C = weights::Container;
    for (const auto& format : k_gguf_rows) {
        for (const auto rows : {1, 15, 16, 17, 127, 128, 129, 512}) {
            const auto payload = format.bytes_per_256 * rows;
            weights::checkpoint::TensorInfo t{.name = "matrix.weight", .storage = format.storage,
                                     .source_container = C::gguf, .shape = {256, rows, 1, 1},
                                     .bytes = payload};
            const auto check = [&] { weights::check_tensor(t, {rows, 256}); };
            const auto embedding = [&] { return weights::host_embedding_layout(t, rows, 256); };
            check();
            const bool is_native = !(format.ggml >= 24 && format.ggml <= 27) &&
                                   format.ggml != 40 && format.ggml != 43 && format.ggml != 46;
            SEPPIA_TEST_EQ(embedding().has_value(), is_native);
            if (is_native) {
                const auto bytes = format.storage == Storage::f32 ? payload / 2 : payload;
                SEPPIA_TEST_EQ(embedding()->bytes, bytes);
            }
            for (const auto bytes : {payload - 1, payload + 1}) {
                t.bytes = bytes;
                SEPPIA_TEST_THROWS(check(), std::runtime_error);
                SEPPIA_TEST_THROWS(DenseTensor(t, DenseRole::dense), std::runtime_error);
                if (is_native) SEPPIA_TEST_THROWS(embedding(), std::runtime_error);
            }
            t.bytes = payload;
            std::swap(t.shape[0], t.shape[1]);
            SEPPIA_TEST_THROWS(check(), std::runtime_error);
            if (is_native) SEPPIA_TEST_THROWS(embedding(), std::runtime_error);
            t.source_container = C::safetensors;
            SEPPIA_TEST_THROWS(check(), std::runtime_error);
            t.shape.resize(2);
            check();
            SEPPIA_TEST_EQ(embedding().has_value(), is_native);
        }
    }
    constexpr auto k_extent = std::numeric_limits<int64_t>::max();
    const weights::checkpoint::TensorInfo overflow{.shape = {k_extent, 3, 1}, .bytes = 1};
    SEPPIA_TEST_THROWS(weights::check_tensor(overflow, {k_extent, 3, 1}), std::overflow_error);
}

std::size_t gguf_experts(const FamilyFixtureSpec& spec) {
    if (spec.id == ArchFamily::inkling2) return inkling2::k_experts;
    return spec.has_experts ? 4u : 0u;
}

constexpr EncodedRow deepseek_expert_row(EncodedRow row) {
    switch (row.storage) {
        case Storage::f32:
        case Storage::f16:
        case Storage::i8:
        case Storage::i16:
        case Storage::i32:
        case Storage::i64:
        case Storage::fp8_e4m3:
        case Storage::mxfp8_ggml:
            return k_bf16;
        default:
            return row;
    }
}

void write_family_gguf(const fs::path& path, const FamilyFixtureSpec& spec,
                       EncodedRow row, std::size_t rows_per_expert = 2) {
    test::GgufWriter w;
    const std::size_t experts = gguf_experts(spec);
    const auto expert_tensors = spec.id == ArchFamily::deepseek ? 4u : (experts > 0 ? 1u : 0u);
    const std::size_t n_tensors = 3u + expert_tensors + (spec.has_host_table ? 1u : 0u);
    std::size_t n_kv = 8u + (spec.has_host_table ? 1u : 0u);
    if (spec.id == ArchFamily::inkling2) n_kv += 6u;
    if (spec.id == ArchFamily::deepseek) n_kv += 5u;
    if (spec.id == ArchFamily::qwen35 || spec.id == ArchFamily::qwen4 ||
        spec.id == ArchFamily::nemochonk) {
        n_kv += 3u;
    }
    if (spec.id == ArchFamily::muse_glimmer) n_kv += 2u;
    w.header(n_tensors, n_kv);
    const std::string pfx = spec.gguf_arch + ".";
    w.kv_str("general.architecture", spec.gguf_arch);
    if (spec.has_host_table) w.kv_i32_array(pfx + "ple.layers", std::array<int32_t, 1>{0});
    if (spec.id == ArchFamily::inkling2) {
        w.kv_u32(pfx + "embedding_length", static_cast<uint32_t>(inkling2::k_hidden));
        w.kv_u32(pfx + "block_count", static_cast<uint32_t>(inkling2::k_layers));
        w.kv_u32(pfx + "attention.head_count", static_cast<uint32_t>(inkling2::k_q_heads));
        w.kv_u32(pfx + "attention.head_count_kv", static_cast<uint32_t>(inkling2::k_kv_heads));
        w.kv_u32(pfx + "attention.key_length", static_cast<uint32_t>(inkling2::k_head_dim));
        w.kv_u32(pfx + "expert_feed_forward_length", static_cast<uint32_t>(inkling2::k_inter));
        w.kv_u32(pfx + "vocab_size", static_cast<uint32_t>(inkling2::k_vocab_padded));
        w.kv_u32(pfx + "expert_count", static_cast<uint32_t>(inkling2::k_experts));
        w.kv_u32(pfx + "expert_used_count", static_cast<uint32_t>(inkling2::k_top_k));
        w.kv_u32(pfx + "loop.start", static_cast<uint32_t>(inkling2::k_loop_start));
        w.kv_u32(pfx + "loop.end", static_cast<uint32_t>(inkling2::k_loop_end));
        w.kv_u32(pfx + "loop.count", static_cast<uint32_t>(inkling2::k_loop_passes));
        w.kv_u32(pfx + "loop.gate_rank", static_cast<uint32_t>(inkling2::k_gate_rank));
    } else {
        w.kv_u32(pfx + "embedding_length", 256u);
        w.kv_u32(pfx + "block_count", 2u);
        const bool is_dsa = spec.id == ArchFamily::nemochonk;
        w.kv_u32(pfx + "attention.head_count", is_dsa ? 1u : 2u);
        w.kv_u32(pfx + "attention.head_count_kv", is_dsa ? 1u : 2u);
        w.kv_u32(pfx + "attention.key_length", is_dsa ? 256u : 128u);
        w.kv_u32(pfx + "feed_forward_length", 512u);
        w.kv_u32(pfx + "vocab_size", 1024u);
    }
    if (spec.id == ArchFamily::qwen35 || spec.id == ArchFamily::qwen4 ||
        spec.id == ArchFamily::nemochonk) {
        w.kv_u32(pfx + "expert_count", 4u);
        w.kv_u32(pfx + "expert_used_count", 2u);
    }
    if (spec.id == ArchFamily::deepseek) {
        w.kv_u32(pfx + "expert_count", 4u);
        w.kv_u32(pfx + "expert_used_count", 2u);
        w.kv_u32(pfx + "attention.kv_lora_rank", 64u);
        w.kv_u32(pfx + "attention.q_lora_rank", 64u);
        w.kv_i32_array(pfx + "attention.compress_ratios", std::array<int32_t, 2>{1, 2});
    } else if (spec.id == ArchFamily::nemochonk) {
        w.kv_str(pfx + "hybrid_layer_pattern", "*EM-");
    } else if (spec.id == ArchFamily::qwen4 || spec.id == ArchFamily::qwen35) {
        w.kv_u32(pfx + "full_attention_interval", 2u);
    } else if (spec.id == ArchFamily::muse_glimmer) {
        w.kv_u32(pfx + "attention.sliding_window", 128u);
        w.kv_bool_array(pfx + "attention.sliding_window_pattern", std::array<bool, 2>{true, false});
    }

    auto add = [&](std::string_view name, std::size_t rows) {
        w.add_tensor(name, std::array<uint64_t, 2>{256, rows}, row.ggml,
                     std::vector<std::byte>(rows * row.bytes_per_256));
    };
    add("token_embd.weight", 32);
    add("output.weight", 24);
    add(spec.gguf_extra_dense, row.dense_rows());
    if (spec.id == ArchFamily::deepseek) {
        const auto ex = deepseek_expert_row(row);
        for (const auto* prefix : {"blk.0.", "blk.1."}) {
            w.add_tensor(std::string(prefix) + "ffn_gate_up_exps.weight",
                         std::array<uint64_t, 3>{256, 1024, experts}, ex.ggml,
                         std::vector<std::byte>(experts * 1024u * ex.bytes_per_256));
            w.add_tensor(std::string(prefix) + "ffn_down_exps.weight",
                         std::array<uint64_t, 3>{512, 256, experts}, ex.ggml,
                         std::vector<std::byte>(experts * 512u * ex.bytes_per_256));
        }
    } else if (experts > 0) {
        w.add_tensor("blk.0.ffn_gate_exps.weight",
                     std::array<uint64_t, 3>{256, rows_per_expert, experts}, row.ggml,
                     std::vector<std::byte>(experts * rows_per_expert * row.bytes_per_256));
    }
    if (spec.has_host_table) {
        w.add_tensor("per_layer_token_embd.weight", std::array<uint64_t, 2>{64, 8},
                     test::GgufWriter::k_ggml_bf16, make_bf16_bytes(64u * 8u));
    }
    w.emit_tensors(32);
    w.write_to(path);
}

constexpr bool qwen_host_embedding(Storage storage) {
    return storage != Storage::i8 && storage != Storage::i16 && storage != Storage::i32 &&
           storage != Storage::i64 && storage != Storage::fp8_e4m3 &&
           storage != Storage::mxfp8_ggml && storage != Storage::nvfp4_ggml;
}

void check_weights(const FamilyFixtureSpec& spec, EncodedRow row,
                   const mem::ModelFootprint& fp, std::size_t rows_per_expert = 2) {
    const bool qwen = spec.id == ArchFamily::qwen4 || spec.id == ArchFamily::qwen35;
    const bool muse = spec.id == ArchFamily::muse_glimmer;
    const bool split_q8 = spec.id == ArchFamily::nemochonk;
    const bool tiled_head = muse || (qwen && row.storage == Storage::q6_k);
    if (qwen) {
        SEPPIA_TEST_EQ(fp.supports_embed_host, qwen_host_embedding(row.storage));
        if (fp.supports_embed_host) {
            const auto raw = row.storage == Storage::f32 ? 32 * 512u : 32 * row.bytes_per_256;
            SEPPIA_TEST_EQ(fp.embed_host_payload_bytes, raw);
            SEPPIA_TEST_EQ(fp.embed_host_bytes(4096), ((raw + 4095u) / 4096u) * 4096u);
        }
    }
    if (spec.id == ArchFamily::nemochonk) SEPPIA_TEST_EQ(fp.embed_host_bytes(4096), 32u * 512u);
    SEPPIA_TEST_EQ(fp.embed_bytes, row.matrix_bytes(32, false, split_q8));
    SEPPIA_TEST_EQ(fp.lm_head_bytes, row.matrix_bytes(24, tiled_head, split_q8));
    SEPPIA_TEST_EQ(fp.static_dense_bytes, row.matrix_bytes(row.dense_rows(), qwen || muse, split_q8));
    SEPPIA_TEST_EQ(fp.has_gguf_quant_dense, qwen && row.storage == Storage::q8_0);
    SEPPIA_TEST_EQ(fp.aux_mmap_bytes, spec.has_host_table ? 1024u : 0u);
    SEPPIA_TEST_EQ(fp.pruned_unembed_bytes, 0u);
    const std::size_t experts = gguf_experts(spec);
    if (spec.id == ArchFamily::deepseek) {
        const auto ex = deepseek_expert_row(row);
        const auto factors = ex.storage == Storage::nvfp4_ggml ? 8u : 0u;
        SEPPIA_TEST_EQ(fp.moe_layers.size(), 2u);
        for (int l = 0; l < 2; ++l) {
            const auto& layer = fp.moe_layers[l];
            SEPPIA_TEST_EQ(layer.layer, l);
            SEPPIA_TEST_EQ(layer.experts, 4);
            SEPPIA_TEST_EQ(layer.expert_slab_bytes, 1536u * ex.bytes_per_256 + factors);
            SEPPIA_TEST_CHECK(layer.resident_only);
        }
        SEPPIA_TEST_CHECK(!fp.supports_cpu_miss_compute);
        return;
    }
    SEPPIA_TEST_EQ(fp.moe_layers.size(), experts > 0 ? 1u : 0u);
    if (experts > 0) {
        const mem::LayerExpertFootprint& layer = fp.moe_layers.front();
        SEPPIA_TEST_EQ(layer.layer, 0);
        SEPPIA_TEST_EQ(layer.experts, static_cast<int>(experts));
        SEPPIA_TEST_EQ(layer.expert_slab_bytes * experts,
                       expected_aligned(row.bytes_per_256 * rows_per_expert * experts));
        const auto expected_fmt =
            row.storage == Storage::nvfp4_ggml
                ? std::optional<weights::QuantFormat>{weights::QuantFormat::nvfp4}
                : weights::storage_to_quant_format(row.storage);
        const bool expect_cpu_miss =
            expected_fmt.has_value() &&
            moe::supports_cpu_miss_compute_format(*expected_fmt, weights::ExpertLayout::row_major);
        SEPPIA_TEST_EQ(fp.supports_cpu_miss_compute, expect_cpu_miss);
        SEPPIA_TEST_EQ(fp.measure_hybrid_stage_bytes != nullptr, expect_cpu_miss);
        if (spec.id == ArchFamily::nemochonk) {
            SEPPIA_TEST_EQ(fp.supports_mmap_experts,
                           expect_cpu_miss && row.storage != Storage::nvfp4_ggml);
        }
    }
}

struct PageCost {
    int tokens = 0;
    std::size_t bytes = 0;
    std::size_t fixed = 0;
};

constexpr PageCost expected_kv(ArchFamily family, kv::Format format) {
    using enum kv::Format;
    if (family == ArchFamily::deepseek) {
        if (format == bf16) return {16, 16u * (1024u + 512u + 512u), 0u};
        if (format == fp8) return {16, 16u * (288u + 144u + 160u), 0u};
        return {};
    }
    const bool is_inkling = family == ArchFamily::inkling2;
    const bool is_dsa = family == ArchFamily::nemochonk;
    const std::size_t heads = is_inkling ? 8u * 8u : is_dsa ? 1u : 2u;
    const std::size_t width = is_dsa ? 256u : 128u;
    const std::size_t pool = family == ArchFamily::qwen4 ? 4u * 128u : is_dsa ? 16u * 128u : 0u;
    constexpr int tokens = 16;
    const std::size_t positions = static_cast<std::size_t>(tokens) * heads;
    switch (format) {
        case bf16: return {tokens, positions * width * 4u + pool};
        case fp8: return {tokens, positions * (2u * width + (is_inkling ? 0u : 8u)) + pool};
        case int8: {
            const std::size_t group = is_inkling ? 128u : 32u;
            return {16, positions * (2u * width + 4u * (width / group)) + pool};
        }
        case seal4:
        case seal42:
        case seal3:
        case seal2: {
            const std::size_t bits = format == seal4 ? 8u : format == seal2 ? 4u : 6u;
            const std::size_t groups = heads * (width / 128u);
            const std::size_t encoded = groups * (256u * bits + 2u * 32u + 144u);
            const std::size_t fixed =
                family == ArchFamily::muse_glimmer ? 128u * 2u * heads * width * 2u : 0u;
            return {16, encoded + pool, fixed};
        }
    }
    return {};
}

mem::PlanRequest fixed_request(kv::Format format) {
    mem::PlanRequest req{};
    req.ctx = {mem::CtxMode::fixed, 2049};
    req.kv_format = format;
    req.is_kv_format_explicit = true;
    req.kv_grow = false;
    req.dense_repack = mem::DenseRepackMode::native;
    req.is_embed_host = false;
    req.ple_io = PleIoPreference::ram;
    req.kv_host_mode = tier::HostMode::disabled;
    return req;
}

auto matrix_devices() {
    using test_fixtures::make_device;
    return std::array{
        make_device(0, 6, 5632, 8, 6, 30, 336),
        make_device(0, 8, 7680, 8, 9, 24, 272, true),
        make_device(0, 12, 11776, 8, 6, 28, 360),
        make_device(0, 16, 15872, 8, 9, 76, 717),
        make_device(0, 24, 24064, 8, 6, 82, 936),
        make_device(0, 24, 24064, 8, 6, 82, 936, true, false, true, 22528),
        make_device(0, 24, 24064, 8, 9, 128, 1008),
        make_device(0, 32, 32256, 12, 0, 170, 1792),
        make_device(0, 48, 48640, 8, 9, 142, 960),
        make_device(0, 96, 97792, 12, 0, 188, 1792),
        make_device(0, 64, 65024, 12, 1, 48, 273, false, true),
    };
}

struct Coverage {
    std::size_t probes = 0;
    std::size_t resident = 0;
    std::size_t unsupported = 0;
    std::size_t auto_fit = 0;
    std::size_t no_vram = 0;
    std::size_t no_pin = 0;
};

void require_feasible(const mem::MemoryPlan& plan) {
    if (!plan.is_feasible) test::fail_at(__FILE__, __LINE__, plan.reject_reason);
    SEPPIA_TEST_CHECK(plan.reject_reason.empty());
}

void check_card(const mem::DeviceSnapshot& card, const mem::HostSnapshot& host,
                const mem::CardAllocation& alloc, std::size_t shared_bytes = 0) {
    std::size_t available = std::min(
        mem::physical_free_vram_bytes(card.cuda_free_bytes, card.nvml_free_bytes,
                                      card.has_nvml_free, card.is_wddm, card.is_unified_memory),
        card.total_vram_bytes);
    if (card.is_unified_memory) {
        available = std::min({available, host.mem.available_bytes, host.mem.commit_available_bytes});
    }
    const std::size_t used = alloc.static_weights_bytes + alloc.expert_vram_bytes +
                             alloc.kv_initial_mapped_bytes + alloc.scratch_and_graph_bytes;
    SEPPIA_TEST_CHECK(alloc.estimated_free_vram_bytes >= alloc.vram_floor_bytes);
    SEPPIA_TEST_EQ(used + shared_bytes + alloc.estimated_free_vram_bytes, available);
}

void check_resident(const mem::ModelFootprint& fp, const mem::DeviceSnapshot& dev,
                    const mem::HostSnapshot& host, const mem::PlanRequest& req,
                    const mem::MemoryPlan& plan, PageCost kv_cost) {
    require_feasible(plan);
    SEPPIA_TEST_EQ(plan.cards.size(), 1u);
    SEPPIA_TEST_EQ(plan.pool.kv.ctx_tokens, req.ctx.tokens);
    SEPPIA_TEST_EQ(plan.resolved_kv_format, req.kv_format);
    SEPPIA_TEST_EQ(plan.is_embed_host, req.is_embed_host.value());
    SEPPIA_TEST_EQ(plan.ple_host_ram_bytes, fp.aux_mmap_bytes);
    SEPPIA_TEST_CHECK(!plan.has_spilled_experts && !plan.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan.expert_ram_bytes + plan.expert_mmap_bytes + plan.host_kv_budget_bytes, 0u);
    const auto& alloc = plan.cards.front();
    const std::size_t shared = plan.is_embed_host ? fp.embed_bytes : 0u;
    SEPPIA_TEST_EQ(alloc.static_weights_bytes,
                   fp.embed_bytes - shared + fp.lm_head_bytes + fp.static_dense_bytes);
    std::size_t expert_bytes = 0;
    for (const auto& layer : fp.moe_layers) {
        expert_bytes += static_cast<std::size_t>(layer.experts) * layer.expert_slab_bytes;
    }
    SEPPIA_TEST_EQ(alloc.expert_vram_bytes, expert_bytes);
    const int tail_pages = kv::checkpoint_tail_pages(
        req.kv_format, fp.format_has_slot_checkpoints(req.kv_format), kv_cost.tokens);
    const int pages = (req.ctx.tokens - 1) / kv_cost.tokens + 1 + tail_pages;
    SEPPIA_TEST_EQ(plan.pool.kv.reserved_pages, pages);
    SEPPIA_TEST_EQ(plan.pool.kv.initial_mapped_pages, pages);
    SEPPIA_TEST_EQ(alloc.kv_reserved_bytes,
                   static_cast<std::size_t>(pages) * kv_cost.bytes + kv_cost.fixed);
    SEPPIA_TEST_EQ(alloc.kv_initial_mapped_bytes, alloc.kv_reserved_bytes);
    const std::size_t base_prefill_bytes =
        (fp.min_prefill_chunk_tokens > 0 &&
         plan.pool.prefill_chunk_tokens <= fp.min_prefill_chunk_tokens)
            ? fp.prefill.minimum_bytes
            : fp.prefill.preferred_bytes;
    const std::size_t prefill_bytes =
        base_prefill_bytes +
        static_cast<std::size_t>(pages) * plan.kv_layout.prefill_scratch_bytes_per_page;
    const std::size_t scratch_bytes =
        fp.aliases_prefill_decode_scratch
            ? std::max(fp.decode_scratch_bytes, prefill_bytes)
            : (fp.decode_scratch_bytes + prefill_bytes);
    const int solo_verify_rows = req.has_drafter ? std::max(1, req.max_decode_m) : 1;
    const std::size_t verify_rows = static_cast<std::size_t>(
        std::max({plan.pool.max_spec_verify_rows, plan.pool.max_slots, solo_verify_rows,
                  fp.min_verify_rows}));
    SEPPIA_TEST_EQ(alloc.scratch_and_graph_bytes,
                   scratch_bytes + fp.bytes_per_slot_state +
                       (fp.has_slot_checkpoints ? fp.bytes_per_checkpoint : 0u) +
                       verify_rows * fp.bytes_per_verify_row);
    const std::size_t host_weights =
        shared + mem::pin_charge(fp.aux_mmap_bytes, host.page_bytes) +
        mem::pin_charge(fp.aux_pinned_ram_bytes, host.page_bytes);
    check_card(dev, host, alloc, dev.is_unified_memory ? host_weights : 0u);
}

constexpr std::array<std::size_t, 11> k_host_gib = {8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256};

void check_budgets(const mem::ModelFootprint& fp, const mem::DeviceSnapshot& dev,
                   mem::PlanRequest req, PageCost kv_cost, Coverage& counts) {
    const auto cards = std::span{&dev, 1u};
    req.is_embed_host = dev.is_wddm && fp.supports_embed_host;
    for (const std::size_t ram : k_host_gib) {
        const auto host = test_fixtures::make_host(ram, ram - 2u, dev.is_wddm, ram - 3u);
        const auto plan = mem::plan(cards, host, fp, req);
        if (!kv_cost.tokens) {
            SEPPIA_TEST_CHECK(!plan.is_feasible);
            SEPPIA_TEST_CHECK(plan.reject_reason.find("unsupported by model") != std::string::npos);
            ++counts.unsupported;
            continue;
        }
        check_resident(fp, dev, host, req, plan, kv_cost);
        ++counts.resident;
        if (ram != k_host_gib.front()) continue;
        auto tight = dev;
        tight.cuda_free_bytes = plan.cards[0].static_weights_bytes - 1u;
        if (tight.has_nvml_free) tight.nvml_free_bytes = tight.cuda_free_bytes;
        const auto refused = mem::plan(std::span{&tight, 1u}, host, fp, req);
        SEPPIA_TEST_CHECK(!refused.is_feasible && refused.reject_reason.find("VRAM") != std::string::npos);
        ++counts.no_vram;
        auto fit = req;
        fit.ctx.mode = mem::CtxMode::auto_fit;
        fit.vram_reserve_bytes = 0;
        fit.moe_host_bytes = 0;
        const auto& alloc = plan.cards.front();
        const std::size_t exact =
            alloc.static_weights_bytes + alloc.expert_vram_bytes + alloc.kv_reserved_bytes +
            alloc.scratch_and_graph_bytes +
            (dev.is_unified_memory
                 ? (mem::pin_charge(fp.aux_mmap_bytes, host.page_bytes) +
                    mem::pin_charge(fp.aux_pinned_ram_bytes, host.page_bytes))
                 : 0u);
        for (const std::size_t bytes : {exact - 1u, exact, exact + 1u}) {
            tight.cuda_free_bytes = bytes;
            if (tight.has_nvml_free) tight.nvml_free_bytes = bytes;
            const auto planned = mem::plan(std::span{&tight, 1u}, host, fp, fit);
            require_feasible(planned);
            SEPPIA_TEST_EQ(planned.pool.kv.ctx_tokens, bytes < exact ? 2048 : 2049);
            SEPPIA_TEST_EQ(planned.cards.front().kv_reserved_bytes,
                           alloc.kv_reserved_bytes - (bytes < exact ? kv_cost.bytes : 0u));
            const std::size_t scratch_delta =
                alloc.scratch_and_graph_bytes - planned.cards.front().scratch_and_graph_bytes;
            const std::size_t step_bytes = kv_cost.bytes + scratch_delta;
            SEPPIA_TEST_EQ(planned.cards.front().estimated_free_vram_bytes,
                           bytes < exact ? step_bytes - 1u : bytes - exact);
            ++counts.auto_fit;
        }
        if (!plan.is_embed_host) continue;
        auto pinned = host;
        pinned.has_pin_limit_override = true;
        const std::size_t ple_pin =
            plan.resolved_ple_io == PleIoPreference::ram
                ? mem::pin_charge(fp.aux_mmap_bytes, host.page_bytes)
                : 0;
        pinned.pin_limit_bytes = plan.runtime_pin_overhead_bytes +
                                 mem::pin_charge(fp.aux_pinned_ram_bytes, host.page_bytes) +
                                 fp.embed_host_bytes(host.page_bytes) + ple_pin;
        check_resident(fp, dev, pinned, req, mem::plan(cards, pinned, fp, req), kv_cost);
        --pinned.pin_limit_bytes;
        const auto over = mem::plan(cards, pinned, fp, req);
        SEPPIA_TEST_CHECK(!over.is_feasible);
        SEPPIA_TEST_CHECK(over.reject_reason.find("host pin budget") != std::string::npos);
        ++counts.no_pin;
    }
}

void test_encoded_checkpoint_matrix() {
    test::TempDir tmp("seppia_encoded_matrix");
    const auto path = tmp.child("checkpoint/matrix.gguf");
    fs::create_directories(path.parent_path());
    const auto devices = matrix_devices();
    std::size_t known = 0;
    for (uint32_t id = 0; id < 256; ++id) {
        const auto storage = weights::gguf::storage_from_ggml_type(id);
        if (!storage) continue;
        SEPPIA_TEST_CHECK(known < k_gguf_rows.size());
        SEPPIA_TEST_EQ(k_gguf_rows[known].ggml, id);
        SEPPIA_TEST_EQ(k_gguf_rows[known].storage, *storage);
        ++known;
    }
    SEPPIA_TEST_EQ(known, k_gguf_rows.size());
    Coverage counts{};
    for (const Family& fam : families()) {
        if (!fam.caps.has_runtime) continue;
        const FamilyFixtureSpec spec = fixture_for(fam.id);
        for (const auto& row : k_gguf_rows) {
            write_family_gguf(path, spec, row);
            const auto detected = detect_model(path);
            SEPPIA_TEST_EQ(detected.family, fam.id);
            for (const auto& dev : devices) {
                FootprintProbeInput in{};
                in.model_path = path;
                in.config = detected.config;
                in.facts = dev.facts;
                in.profile = mem::pick(dev.facts, mem::Preset::auto_pick, {}, detected.config);
                in.use_pruned_unembed = false;
                in.has_drafter = true;
                in.profile.drafter = spec::Kind::suffix;
                auto& precision = in.profile.precision;
                precision.dense =
                    weights::storage_to_quant_format(row.storage).value_or(weights::QuantFormat::bf16);
                precision.w13_expert =
                    weights::storage_to_quant_format(row.storage).value_or(weights::QuantFormat::bf16);
                precision.w2_expert = precision.w13_expert;
                std::optional<std::size_t> unsealed_checkpoint;
                for (const auto& [name, fmt] : kv::k_format_names) {
                    try {
                        precision.kv = fmt;
                        const auto fp = probe_footprint(detected, in);
                        ++counts.probes;
                        check_weights(spec, row, fp);
                        if (row.storage == Storage::q6_k) {
                            const bool tiled = fam.id == ArchFamily::qwen4 ||
                                fam.id == ArchFamily::qwen35 || fam.id == ArchFamily::muse_glimmer;
                            const auto& head = fp.drafter.unembed;
                            SEPPIA_TEST_EQ(head.format, weights::QuantFormat::q6_k);
                            SEPPIA_TEST_EQ(head.rows, 24);
                            SEPPIA_TEST_EQ(head.cols, 256);
                            SEPPIA_TEST_EQ(head.layout, tiled ? weights::DenseLayout::s8tc_16x32
                                                            : weights::DenseLayout::row_major);
                        }
                        const auto& observed = fp.kv_by_format[static_cast<std::size_t>(fmt)];
                        auto cost = expected_kv(fam.id, fmt);
                        if (fam.id == ArchFamily::inkling2) {
                            cost.fixed += models::inkling2::estimate_batch_scratch_base_bytes(
                                models::inkling2::ArchParams::from_config(detected.config),
                                dev.facts.sms);
                        }
                        SEPPIA_TEST_EQ(observed.page_tokens, cost.tokens);
                        SEPPIA_TEST_EQ(observed.bytes_per_page(), cost.bytes);
                        SEPPIA_TEST_EQ(observed.fixed_bytes, cost.fixed);
                        if (cost.tokens > 0 && fam.id != ArchFamily::deepseek) {
                            if (!unsealed_checkpoint && !kv::is_sealed(fmt)) {
                                unsealed_checkpoint = fp.bytes_per_checkpoint;
                            }
                            if (kv::is_sealed(fmt)) {
                                SEPPIA_TEST_CHECK(unsealed_checkpoint.has_value());
                                const std::size_t features =
                                    fam.id == ArchFamily::inkling2 ? 8u * 8u * 128u : 256u;
                                const std::size_t seal_state = features * (128u + 256u) * 4u;
                                SEPPIA_TEST_CHECK(fp.has_slot_checkpoints);
                                SEPPIA_TEST_EQ(fp.bytes_per_checkpoint, *unsealed_checkpoint + seal_state);
                                SEPPIA_TEST_CHECK(fp.bytes_per_slot_state >= fp.bytes_per_checkpoint);
                            }
                        }
                        check_budgets(fp, dev, fixed_request(fmt), cost, counts);
                    } catch (...) {
                        std::fprintf(stderr, "family=%s ggml=%u kv=%s vram=%zu sm=%d%d wddm=%d\n",
                                     spec.gguf_arch.c_str(), row.ggml, name.data(), dev.total_vram_bytes,
                                     dev.facts.cc_major, dev.facts.cc_minor, dev.is_wddm);
                        throw;
                    }
                }
            }
        }
    }
    const std::size_t cross = k_gguf_rows.size() * devices.size();
    SEPPIA_TEST_EQ(counts.probes, 6u * kv::k_format_count * cross);
    SEPPIA_TEST_EQ(counts.resident, (5u * 7u + 2u) * cross * k_host_gib.size());
    SEPPIA_TEST_EQ(counts.unsupported, 5u * cross * k_host_gib.size());
    SEPPIA_TEST_EQ(counts.no_vram, counts.resident / k_host_gib.size());
    SEPPIA_TEST_EQ(counts.auto_fit, 3u * counts.no_vram);
    const auto host_rows = std::count_if(k_gguf_rows.begin(), k_gguf_rows.end(),
                                         [](auto r) { return qwen_host_embedding(r.storage); });
    SEPPIA_TEST_EQ(counts.no_pin, 2u * (3u * 7u * k_gguf_rows.size() + 2u * 7u * host_rows));
    std::printf("GGUF probes=%zu resident=%zu unsupported=%zu auto_fit=%zu vram_refused=%zu pin_refused=%zu\n",
                counts.probes, counts.resident, counts.unsupported, counts.auto_fit, counts.no_vram,
                counts.no_pin);
}

void test_moe_placement_edges() {
    test::TempDir tmp("seppia_moe_edges");
    const auto path = tmp.child("checkpoint/matrix.gguf");
    fs::create_directories(path.parent_path());
    const auto host = test_fixtures::make_host(8, 6);
    constexpr std::size_t k_total_rows = 65536;
    constexpr std::size_t k_experts_bytes = k_total_rows * k_mxfp4.bytes_per_256;
    constexpr std::size_t k_hybrid_layers = 4;
    std::size_t tested = 0;
    for (const Family& fam : families()) {
        if (!fam.caps.has_runtime) continue;
        const FamilyFixtureSpec spec = fixture_for(fam.id);
        const std::size_t experts = gguf_experts(spec);
        if (!experts) continue;
        const std::size_t rows = k_total_rows / experts;
        write_family_gguf(path, spec, k_mxfp4, rows);
        const auto detected = detect_model(path);
        auto dev = test_fixtures::make_device(0, 24, 24064, 8, 6, 82, 936);
        FootprintProbeInput in{};
        in.model_path = path;
        in.config = detected.config;
        in.facts = dev.facts;
        in.profile = mem::pick(dev.facts, mem::Preset::auto_pick, {}, detected.config);
        in.profile.precision.kv = kv::Format::bf16;
        in.profile.precision.dense = weights::QuantFormat::mxfp4;
        in.profile.precision.w13_expert = weights::QuantFormat::mxfp4;
        in.profile.precision.w2_expert = weights::QuantFormat::mxfp4;
        in.use_pruned_unembed = false;
        mem::ModelFootprint fp = probe_footprint(detected, in);
        check_weights(spec, k_mxfp4, fp, rows);
        const bool is_resident_only =
            fam.id == ArchFamily::deepseek || fam.id == ArchFamily::inkling2;
        if (!is_resident_only) {
            const mem::LayerExpertFootprint proto = fp.moe_layers.front();
            fp.moe_layers.clear();
            for (std::size_t l = 0; l < k_hybrid_layers; ++l) {
                mem::LayerExpertFootprint layer = proto;
                layer.layer = static_cast<int>(l);
                fp.moe_layers.push_back(layer);
            }
        }
        const std::size_t total_experts_bytes =
            is_resident_only ? k_experts_bytes : (k_hybrid_layers * k_experts_bytes);
        auto cost = expected_kv(fam.id, kv::Format::bf16);
        if (fam.id == ArchFamily::inkling2) {
            cost.fixed += models::inkling2::estimate_batch_scratch_base_bytes(
                models::inkling2::ArchParams::from_config(detected.config), dev.facts.sms);
        }
        auto req = fixed_request(kv::Format::bf16);
        req.spill_mode = SpillMode::hybrid;
        req.vram_reserve_bytes = 0;
        const auto cards = std::span{&dev, 1u};
        const auto reference = mem::plan(cards, host, fp, req);
        check_resident(fp, dev, host, req, reference, cost);
        dev.cuda_free_bytes -= reference.cards[0].estimated_free_vram_bytes;
        for (std::size_t extra : {1u, 0u}) {
            dev.cuda_free_bytes += extra;
            const auto full = mem::plan(cards, host, fp, req);
            check_resident(fp, dev, host, req, full, cost);
            SEPPIA_TEST_EQ(full.cards[0].estimated_free_vram_bytes, extra);
            dev.cuda_free_bytes -= extra;
        }

        --dev.cuda_free_bytes;
        const auto spill = mem::plan(cards, host, fp, req);
        if (is_resident_only) {
            SEPPIA_TEST_CHECK(!spill.is_feasible && !spill.reject_reason.empty());
            req.spill_mode = SpillMode::gpu;
            const auto narrow = mem::plan(cards, host, fp, req);
            SEPPIA_TEST_CHECK(!narrow.is_feasible);
            if (fam.id == ArchFamily::deepseek) {
                auto peer = test_fixtures::make_device(1, 24, 24064, 8, 9, 128, 1008);
                peer.supports_p2p_to_primary = true;
                req.peer_gpu_ids = {peer.device_id};
                const auto remote = mem::plan(std::array{dev, peer}, host, fp, req);
                SEPPIA_TEST_CHECK(!remote.is_feasible);
            }
            ++tested;
            continue;
        }
        require_feasible(spill);
        SEPPIA_TEST_CHECK(spill.has_spilled_experts);
        SEPPIA_TEST_EQ(spill.resolved_spill_mode, SpillMode::hybrid);
        SEPPIA_TEST_EQ(spill.expert_backing, mem::ExpertBacking::pinned_ram);
        SEPPIA_TEST_EQ(spill.expert_ram_bytes, total_experts_bytes);
        SEPPIA_TEST_EQ(spill.expert_layers.size(), k_hybrid_layers);
        const std::size_t slab = k_experts_bytes / experts;
        const int expected_live = static_cast<int>(experts - 1u);
        for (const auto& lp : spill.expert_layers) {
            SEPPIA_TEST_EQ(lp.primary_vram_slots, expected_live);
        }
        SEPPIA_TEST_EQ(spill.expert_disjoint_host_bytes, k_hybrid_layers * slab);
        SEPPIA_TEST_EQ(spill.cards[0].expert_vram_bytes,
                       k_hybrid_layers * static_cast<std::size_t>(expected_live) * slab);
        check_card(dev, host, spill.cards[0]);

        auto limited = req;
        limited.moe_host_bytes = k_experts_bytes - 1u;
        const auto under = mem::plan(cards, host, fp, limited);
        if (fam.id == ArchFamily::nemochonk) {
            require_feasible(under);
            SEPPIA_TEST_EQ(under.expert_backing, mem::ExpertBacking::file_mmap);
            SEPPIA_TEST_EQ(under.expert_mmap_bytes, total_experts_bytes);
            SEPPIA_TEST_EQ(under.expert_ram_bytes, 0u);
        } else {
            SEPPIA_TEST_CHECK(!under.is_feasible && !under.reject_reason.empty());
        }
        for (const auto& unsuitable : {test_fixtures::make_host(8, 6, false, 0, false),
                                       test_fixtures::make_host(8, 6, false, 0, true, 3)}) {
            const auto unsupported = mem::plan(cards, unsuitable, fp, req);
            SEPPIA_TEST_CHECK(!unsupported.is_feasible);
            SEPPIA_TEST_CHECK(unsupported.reject_reason.starts_with("requested --spill-mode hybrid"));
        }
        auto unified = dev;
        unified.is_unified_memory = true;
        const auto uma = mem::plan(std::span{&unified, 1u}, host, fp, req);
        SEPPIA_TEST_CHECK(!uma.is_feasible && uma.reject_reason.find("unified") != std::string::npos);

        auto peer = test_fixtures::make_device(1, 24, 24064, 8, 9, 128, 1008);
        peer.supports_p2p_to_primary = true;
        peer.cuda_free_bytes = total_experts_bytes;
        req.peer_gpu_ids = {peer.device_id};
        const auto remote = mem::plan(std::array{dev, peer}, host, fp, req);
        require_feasible(remote);
        SEPPIA_TEST_EQ(remote.cards.size(), 2u);
        SEPPIA_TEST_CHECK(!remote.has_spilled_experts);
        SEPPIA_TEST_EQ(remote.cards[0].expert_vram_bytes, 0u);
        SEPPIA_TEST_EQ(remote.cards[1].expert_vram_bytes, total_experts_bytes);
        SEPPIA_TEST_EQ(remote.expert_ram_bytes + remote.expert_mmap_bytes, 0u);
        for (const auto& lp : remote.expert_layers) {
            SEPPIA_TEST_EQ(lp.peer_vram_slots, static_cast<int>(experts));
        }
        check_card(dev, host, remote.cards[0]);
        check_card(peer, host, remote.cards[1]);
        peer.cuda_free_bytes = k_experts_bytes - 1u;
        const auto short_peer = mem::plan(std::array{dev, peer}, host, fp, req);
        require_feasible(short_peer);
        SEPPIA_TEST_CHECK(short_peer.has_spilled_experts);
        SEPPIA_TEST_EQ(short_peer.expert_ram_bytes, total_experts_bytes);
        SEPPIA_TEST_EQ(short_peer.cards[1].expert_vram_bytes, 0u);
        ++tested;
    }
    SEPPIA_TEST_EQ(tested, 5u);
    std::printf("MXFP4 exact residency / hybrid / peer boundaries=%zu families\n", tested);
}

void test_registry_caps_ssot() {
    int runtime_count = 0;
    for (const Family& fam : families()) {
        SEPPIA_TEST_CHECK(fam.id != ArchFamily::unknown);
        SEPPIA_TEST_CHECK(!fam.name.empty());
        SEPPIA_TEST_CHECK(fam.matches_arch != nullptr);
        if (fam.caps.has_runtime) {
            ++runtime_count;
            SEPPIA_TEST_CHECK(fam.default_config != nullptr);
            SEPPIA_TEST_CHECK(fam.parse_json != nullptr);
            SEPPIA_TEST_CHECK(fam.parse_gguf != nullptr);
            SEPPIA_TEST_CHECK(fam.chat_dialect != nullptr);
            SEPPIA_TEST_CHECK(fam.probe_footprint != nullptr);
            SEPPIA_TEST_CHECK(has_runtime(fam.id));
        }
    }
    SEPPIA_TEST_EQ(runtime_count, 6);
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::unknown));
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::llama));
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::qwen3));
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::gemma));
}

void check_safetensors_formats(const FamilyFixtureSpec& spec, const DetectedModel& detected,
                               FootprintProbeInput in, const mem::ModelFootprint& baseline) {
    constexpr auto k_types = std::to_array<std::pair<Storage, std::size_t>>({
        {Storage::u8, 1}, {Storage::i8, 1}, {Storage::i16, 2}, {Storage::i32, 4},
        {Storage::i64, 8}, {Storage::bf16, 2}, {Storage::f16, 2}, {Storage::f32, 4},
        {Storage::fp8_e4m3, 1}, {Storage::fp8_e5m2, 1}, {Storage::fp8_e8m0, 1},
    });
    const auto extra = in.extra_weights.front();
    const auto path = extra.parent_path() / "extra_typed.safetensors";
    in.extra_weights = {path};
    for (const auto& [storage, bytes] : k_types) {
        const std::vector<std::byte> payload(17u * 256u * bytes);
        const std::array<weights::safetensors::WriteTensor, 1> tensors{{
            {"layers.0.extra_proj.weight", storage, {17, 256}, payload},
        }};
        weights::safetensors::write_file(path, tensors);
        const auto fp = probe_footprint(detected, in);
        const std::size_t resident = storage == Storage::f32 ? 17u * 256u * 2u : payload.size();
        SEPPIA_TEST_EQ(fp.static_dense_bytes, 64u * 256u * 2u + expected_aligned(resident));
        SEPPIA_TEST_EQ(fp.embed_bytes, baseline.embed_bytes);
        SEPPIA_TEST_EQ(fp.lm_head_bytes, baseline.lm_head_bytes);
    }

    using enum weights::QuantFormat;
    std::size_t profiles = 0;
    for (const auto& dev : matrix_devices()) {
        in.facts = dev.facts;
        in.profile = mem::pick(dev.facts, mem::Preset::auto_pick, {}, detected.config);
        std::size_t expert_formats = 0;
        for (const auto& [name, fmt] : weights::k_quant_format_names) {
        if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
            const auto expert = weights::parse_expert(name);
            if (expert) ++expert_formats;
            in.profile.precision.dense = fmt;
            in.profile.precision.w13_expert = expert.value_or(weights::QuantFormat::bf16);
            in.profile.precision.w2_expert = in.profile.precision.w13_expert;
            in.extra_weights.clear();
            const auto base = probe_footprint(detected, in);
            in.extra_weights = {extra};
            const auto extended = probe_footprint(detected, in);
            const bool qwen = spec.id == ArchFamily::qwen4 || spec.id == ArchFamily::qwen35;
            const bool inkling = spec.id == ArchFamily::inkling2;
            const bool nemo = spec.id == ArchFamily::nemochonk;
            const bool block = fmt == mxfp8 && dev.facts.has_block_scaled_mma;
            const bool row = fmt == fp8 || fmt == int8;
            auto expected = [&](std::size_t rows, bool gdp) {
                const auto n = rows * 256u;
                if (qwen) return stacked_oracle(fmt == mxfp8 && !block ? fp8 : fmt, rows, 256);
                if ((inkling || spec.id == ArchFamily::muse_glimmer) && row) {
                    return PlaneOracle{n, rows * 4u};
                }
                if (nemo && gdp && block) return PlaneOracle{n, n / 32u, 1024u};
                if (nemo && gdp && (fmt == q8_0 || fmt == q6_k)) return PlaneOracle{n, n / 16u};
                return PlaneOracle{2u * n};
            };
            const auto dense = expected(64, true).bytes();
            SEPPIA_TEST_EQ(base.static_dense_bytes, dense);
            SEPPIA_TEST_EQ(extended.static_dense_bytes, dense + expected(32, false).bytes());
            const PlaneOracle head = inkling && (row || fmt == mxfp8)
                                         ? PlaneOracle{6144, 96}
                                         : nemo && block ? PlaneOracle{6144, 192, 1024}
                                                         : PlaneOracle{12288};
            SEPPIA_TEST_EQ(base.lm_head_bytes, head.bytes());
            SEPPIA_TEST_EQ(base.embed_bytes, 16384u);
            SEPPIA_TEST_EQ(extended.moe_layers.size(), baseline.moe_layers.size());
            if (!baseline.moe_layers.empty()) {
                SEPPIA_TEST_EQ(extended.moe_layers[0].expert_slab_bytes,
                               baseline.moe_layers[0].expert_slab_bytes);
            }
            ++profiles;
        }
        SEPPIA_TEST_EQ(expert_formats, weights::k_expert_format_count);
    }
    SEPPIA_TEST_EQ(profiles, matrix_devices().size() * weights::k_dense_format_count);
    std::printf("%s SafeTensors storages=%zu precision_profiles=%zu\n",
                spec.gguf_arch.c_str(), k_types.size(), profiles);
}

void test_all_families_safetensors_and_gguf_conservation() {
    test::TempDir tmp("seppia_footprint_conservation");

    const std::vector<std::byte> embed_b = make_bf16_bytes(256u * 32u);
    const std::vector<std::byte> head_b = make_bf16_bytes(256u * 24u);
    const std::vector<std::byte> dense_b = make_bf16_bytes(256u * 64u);
    const std::vector<std::byte> vision_b = make_bf16_bytes(256u * 12u);
    const std::vector<std::byte> drafter_b = make_bf16_bytes(256u * 10u);
    const std::vector<std::byte> expert_b = make_bf16_bytes(128u * 16u);
    const std::vector<std::byte> host_b = make_bf16_bytes(64u * 8u);
    const std::vector<std::byte> extra_dense_b = make_bf16_bytes(256u * 32u);

    const fs::path extra_path = tmp.child("extra_dense.safetensors");
    {
        const std::vector<weights::safetensors::WriteTensor> extra_t = {
            {"layers.0.extra_proj.weight", weights::Storage::bf16, {32, 256}, extra_dense_b},
        };
        weights::safetensors::write_file(extra_path, extra_t);
    }

    for (const Family& fam : families()) {
        if (!fam.caps.has_runtime) continue;
        const FamilyFixtureSpec spec = fixture_for(fam.id);
        SEPPIA_TEST_EQ(spec.id, fam.id);

        const fs::path st_dir = tmp.child(std::string(fam.name) + "_st");
        fs::create_directories(st_dir);
        test::write_text_file(st_dir / "config.json", spec.json_config);
        {
            std::vector<weights::safetensors::WriteTensor> tensors = {
                {spec.st_embed, weights::Storage::bf16, {32, 256}, embed_b},
                {spec.st_head, weights::Storage::bf16, {24, 256}, head_b},
                {spec.st_dense, weights::Storage::bf16, {64, 256}, dense_b},
                {spec.st_vision, weights::Storage::bf16, {12, 256}, vision_b},
                {spec.st_drafter, weights::Storage::bf16, {10, 256}, drafter_b},
            };
            std::vector<std::byte> up, down;
            if (fam.id == ArchFamily::deepseek) {
                up = make_bf16_bytes(4u * 256u * 256u);
                down = make_bf16_bytes(4u * 256u * 128u);
                for (const auto* prefix : {"model.layers.0.mlp.experts.", "model.layers.1.mlp.experts."}) {
                    tensors.push_back({std::string(prefix) + "w13.weight", Storage::bf16, {4, 256, 256}, up});
                    tensors.push_back({std::string(prefix) + "w2.weight", Storage::bf16, {4, 256, 128}, down});
                }
            } else if (spec.has_experts) {
                tensors.push_back({spec.st_expert, weights::Storage::bf16, {16, 128}, expert_b});
            }
            if (spec.has_host_table) {
                tensors.push_back({spec.st_host_table, weights::Storage::bf16, {8, 64}, host_b});
            }
            weights::safetensors::write_file(st_dir / "model.safetensors", tensors);
        }

        const DetectedModel det_st = detect_model(st_dir);
        SEPPIA_TEST_EQ(det_st.family, fam.id);

        FootprintProbeInput in_st{};
        in_st.model_path = st_dir;
        in_st.config = det_st.config;
        in_st.profile.precision.dense = weights::QuantFormat::bf16;
        in_st.use_pruned_unembed = false;
        in_st.extra_weights = {extra_path};

        const mem::ModelFootprint fp_st = probe_footprint(det_st, in_st);
        SEPPIA_TEST_EQ(fp_st.supports_embed_host, spec.expect_embed_host);
        SEPPIA_TEST_EQ(fp_st.pruned_unembed_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(fp_st.embed_bytes, expected_aligned(embed_b.size()));
        SEPPIA_TEST_EQ(fp_st.lm_head_bytes, expected_aligned(head_b.size()));
        SEPPIA_TEST_EQ(fp_st.vision_bytes, 0u);
        SEPPIA_TEST_EQ(fp_st.vision_dynamic_peak_bytes, 0u);
        if (spec.has_host_table) {
            SEPPIA_TEST_EQ(fp_st.aux_mmap_bytes, host_b.size());
        }
        std::size_t exp_sum = 0;
        for (const mem::LayerExpertFootprint& le : fp_st.moe_layers) {
            exp_sum += static_cast<std::size_t>(le.experts) * le.expert_slab_bytes;
        }
        if (fam.id == ArchFamily::deepseek) {
            SEPPIA_TEST_EQ(exp_sum, 2u * 4u * 256u * (256u + 128u) * 2u);
        } else if (spec.has_experts) {
            SEPPIA_TEST_EQ(exp_sum, expected_aligned(expert_b.size()));
        } else {
            SEPPIA_TEST_EQ(exp_sum, std::size_t{0});
        }
        const std::size_t expected_dense =
            expected_aligned(dense_b.size()) + expected_aligned(extra_dense_b.size());
        SEPPIA_TEST_EQ(fp_st.static_dense_bytes, expected_dense);

        FootprintProbeInput in_st_draft = in_st;
        in_st_draft.has_drafter = true;
        in_st_draft.profile.drafter = spec::Kind::mtp;
        const mem::ModelFootprint fp_st_draft = probe_footprint(det_st, in_st_draft);
        SEPPIA_TEST_EQ(fp_st_draft.drafter.storage.minimum_bytes, expected_aligned(drafter_b.size()));

        check_safetensors_formats(spec, det_st, in_st, fp_st);

        const fs::path gguf_dir = tmp.child(std::string(fam.name) + "_gguf");
        fs::create_directories(gguf_dir);
        const fs::path gguf_path = gguf_dir / "model-BF16.gguf";
        write_family_gguf(gguf_path, spec, k_bf16);
        if (spec.auto_mmproj) {
            write_mmproj_gguf(gguf_dir / "mmproj-BF16.gguf", 256);
        }

        const DetectedModel det_g = detect_model(gguf_path);
        SEPPIA_TEST_EQ(det_g.family, fam.id);

        FootprintProbeInput in_g{};
        in_g.model_path = gguf_path;
        in_g.config = det_g.config;
        in_g.profile.precision.dense = weights::QuantFormat::bf16;
        in_g.use_pruned_unembed = false;

        const mem::ModelFootprint fp_g = probe_footprint(det_g, in_g);
        check_weights(spec, k_bf16, fp_g);
        SEPPIA_TEST_EQ(fp_g.vision_bytes, 0u);
        SEPPIA_TEST_EQ(fp_g.vision_dynamic_peak_bytes, 0u);
        if (spec.auto_mmproj) {
            auto forced = in_g;
            forced.vision_path = gguf_dir / "mmproj-BF16.gguf";
            SEPPIA_TEST_THROWS((void)probe_footprint(det_g, forced), std::invalid_argument);
        }

        FootprintProbeInput in_pruned = in_g;
        in_pruned.use_pruned_unembed = true;
        const mem::ModelFootprint fp_pruned = probe_footprint(det_g, in_pruned);
        SEPPIA_TEST_CHECK(fp_pruned.pruned_unembed_bytes >= fp_g.pruned_unembed_bytes);
    }
}

void test_tied_and_scale_storage() {
    test::TempDir tmp("seppia_scale_storage");
    FootprintProbeInput in{};
    in.model_path = tmp.child("tied.safetensors");
    in.use_pruned_unembed = false;
    in.config.hidden = 256;
    in.config.num_layers = 1;
    in.config.vocab_size = 71;
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::suffix;
    in.profile.precision.dense = weights::QuantFormat::bf16;
    const auto codes = std::vector<std::byte>(71u * 128u);
    const auto scales = std::vector<std::byte>(71u * 16u);
    const std::array<float, 1> one{1.0f};
    const auto scalar = std::as_bytes(std::span{one});
    for (const int width : {1, 2, 63, 64, 65, 127, 128, 129, 255, 256, 257}) {
        const auto group = std::vector<std::byte>(static_cast<std::size_t>(width) * 4u);
        const std::vector<weights::safetensors::WriteTensor> tensors{
            {"model.embed_tokens.weight_packed", Storage::u8, {71, 128}, codes},
            {"model.embed_tokens.weight_scale", Storage::fp8_e4m3, {71, 16}, scales},
            {"model.embed_tokens.weight_global_scale", Storage::f32, {1}, scalar},
            {"model.embed_tokens.input_global_scale", Storage::f32, {1}, scalar},
            {"layers.0.proj.input_scale", Storage::f32, {1}, scalar},
            {"layers.0.proj.weight_scale_2", Storage::f32, {1}, scalar},
            {"layers.0.proj.scale", Storage::f32, {width}, group},
        };
        weights::safetensors::write_file(in.model_path, tensors);
        const auto fp = probe_standard_footprint(in);
        SEPPIA_TEST_EQ(fp.embed_bytes, 0u);
        SEPPIA_TEST_EQ(fp.lm_head_bytes, expected_aligned(codes.size()) + expected_aligned(scales.size()));
        SEPPIA_TEST_EQ(fp.static_dense_bytes, width == 1 ? 0u : expected_aligned(group.size()));
        SEPPIA_TEST_EQ(fp.drafter.unembed.format, weights::QuantFormat::nvfp4);
        SEPPIA_TEST_EQ(fp.drafter.unembed.rows, 71);
        SEPPIA_TEST_EQ(fp.drafter.unembed.cols, 256);
    }
}

void test_vector_storage() {
    test::TempDir tmp("resident_vectors");
    FootprintProbeInput in{};
    in.model_path = tmp.child("checkpoint");
    fs::create_directories(in.model_path);
    in.profile.precision.dense = weights::QuantFormat::mxfp8;
    in.facts = test_fixtures::make_device(0, 24, 24064, 12, 0, 82, 936).facts;
    const auto file = in.model_path / "model.safetensors";
    std::size_t count = 0;
    for (const auto family : {ArchFamily::qwen4, ArchFamily::qwen35, ArchFamily::nemochonk,
                              ArchFamily::muse_glimmer}) {
        const auto* owner = find_family(family);
        in.config = owner->default_config();
        test::write_text_file(in.model_path / "config.json", fixture_for(family).json_config);
        for (const auto storage : {Storage::bf16, Storage::f16, Storage::f32}) {
            for (const int width : {1, 63, 64, 65, 127, 128, 129, 257}) {
                const auto n = static_cast<std::size_t>(width);
                const std::size_t bytes = storage == Storage::f32 ? 4u : 2u;
                std::vector<std::byte> data(bytes * n * 32u);
                std::vector<weights::safetensors::WriteTensor> tensors;
                std::size_t expected = 0;
                const auto add = [&](std::string name, int rows = 1, bool charge = true) {
                    const auto shape = rows == 1 ? std::vector<int64_t>{width}
                                                 : std::vector<int64_t>{rows, 1, width};
                    tensors.push_back({std::move(name), storage, shape,
                                       std::span(data).first(n * rows * bytes)});
                    if (charge) expected += expected_aligned(n * rows * 4u);
                };
                if (family == ArchFamily::nemochonk) {
                    add("norm.weight");
                    add("layers.0.attention_norm.weight");
                    add("layers.0.attention.indexer.k_norm.bias");
                    add("layers.0.attention.decay.A_log");
                    add("layers.0.attention.decay.dt_bias");
                    add("layers.0.attention.q_conv1d.weight", 2, false);
                    add("layers.0.attention.k_conv1d.weight", 3, false);
                    add("layers.0.attention.v_conv1d.weight", 4, false);
                    expected += expected_aligned(n * 9 * 4u);
                } else if (family == ArchFamily::muse_glimmer) {
                    add("model.language_model.norm.weight");
                    add("model.language_model.layers.0.input_layernorm.weight");
                    add("model.language_model.layers.0.post_feedforward_layernorm.weight");
                } else {
                    add("model.layers.0.self_attn.k_norm.weight");
                    add("model.layers.0.linear_attn.conv1d.weight", 4);
                    add("model.layers.0.linear_attn.A_log");
                    add("model.layers.0.linear_attn.dt_bias");
                    if (family == ArchFamily::qwen4) {
                        add("model.layers.0.attn_hyper_connection.hc_norm.weight");
                        add("model.layers.0.ple.norm_key.weight");
                        add("model.layers.0.ple.norm_conv.weight");
                        add("model.layers.0.ple.conv1d.weight", 3);
                    }
                    tensors.push_back({"model.layers.0.mlp.gate.weight", storage, {32, width}, data});
                    expected += expected_aligned(32u * n * 2u);
                }
                weights::safetensors::write_file(file, tensors);
                const weights::checkpoint::Bundle bundle(file);
                for (const auto& ti : tensors) {
                    if (ti.shape.size() == 2) continue;
                    const auto elements = ti.data.size() / bytes;
                    const auto vals = weights::read_norm_f32(bundle, ti.name, elements, true);
                    SEPPIA_TEST_EQ(vals.size(), elements);
                    SEPPIA_TEST_EQ(vals.front(), 1.f);
                    check_dense_allocations(weights::vector_planes<float>(vals.size()), {elements * 4});
                    SEPPIA_TEST_THROWS(weights::read_norm_f32(bundle, ti.name, elements + 1, false),
                                       std::runtime_error);
                }
                SEPPIA_TEST_EQ(owner->probe_footprint(in).static_dense_bytes, expected);
                ++count;
            }
        }
    }
    SEPPIA_TEST_EQ(count, 96u);
    weights::checkpoint::TensorInfo ti{};
    ti.shape = {INT64_MAX, 3};
    SEPPIA_TEST_THROWS(ti.numel(), std::overflow_error);
    ti.shape = {0, 1};
    SEPPIA_TEST_THROWS(ti.numel(), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::vector_planes<float>(SIZE_MAX / 4), std::runtime_error);
}

void test_host_table_layout() {
    test::TempDir tmp("host_table_layout");
    const auto* family = find_family(ArchFamily::qwen4);
    FootprintProbeInput in{};
    in.config = family->default_config();
    in.config.ple_layer_idx = 0;
    in.config.ple_ngram_size = 2;
    in.config.ple_heads_per_ngram = 1;
    in.model_path = tmp.child("checkpoint/tables.safetensors");
    fs::create_directories(in.model_path.parent_path());
    const std::string base = "model.layers.0.ple.ple_embedding.";
    const std::string table = base + "ngram_embedding.";
    const std::string other = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.";
    const auto data = make_bf16_bytes(512 * 19);
    const auto add_bytes = [&](std::size_t n) { return std::span(data).first(n); };
    std::size_t cases = 0;
    for (const int width : {16, 32, 63, 64, 128, 256}) {
        in.config.ple_embed_dim = width;
        const auto stride = static_cast<std::size_t>(width) * 2u;
        std::vector<weights::safetensors::WriteTensor> tensors = {
            {table + "shard_0.weight", Storage::bf16, {2, width}, add_bytes(2 * stride)},
            {table + "shard_1.weight", Storage::bf16, {3, width}, add_bytes(3 * stride)},
            {base + "layer_multipliers", Storage::i64, {2}, add_bytes(16)},
            {"model.layers.1.ple.ple_embedding.ngram_embedding.weight", Storage::bf16,
             {9, width}, add_bytes(9 * stride)}};
        for (const int rows : {5, 7, 11}) {
            if (rows == 7) tensors.push_back({table + "weight", Storage::bf16, {rows, width},
                                             add_bytes(rows * stride)});
            if (rows == 11) tensors.push_back({other + "weight", Storage::bf16, {rows, width},
                                              add_bytes(rows * stride)});
            weights::safetensors::write_file(in.model_path, tensors);
            const auto fp = family->probe_footprint(in);
            const auto bytes = rows * stride;
            SEPPIA_TEST_EQ(fp.aux_mmap_bytes, bytes);
            SEPPIA_TEST_EQ(fp.supports_ple_ram, (width % 32) == 0);
            SEPPIA_TEST_EQ(fp.static_dense_bytes, 0u);
            const weights::checkpoint::Bundle bundle(in.model_path);
            qwen4::PleTable actual;
            const auto pp = qwen4::PleParams::dimensions(in.config);
            SEPPIA_TEST_CHECK(qwen4::load_ple_table(actual, pp, bundle, false));
            SEPPIA_TEST_EQ(actual.host.total_bytes(), bytes);
            SEPPIA_TEST_EQ(actual.host.total_rows(), static_cast<uint64_t>(rows));
            for (const std::size_t page : {1u, 3u, 256u, 4096u, 16384u, 65536u}) {
                SEPPIA_TEST_EQ(mem::pin_charge(fp.aux_mmap_bytes, page),
                               ((bytes - 1) / page + 1) * page);
                ++cases;
            }
        }
        in.config.ple_layer_idx = -1;
        SEPPIA_TEST_EQ(family->probe_footprint(in).aux_mmap_bytes, 0u);
        in.config.ple_layer_idx = 0;
    }
    SEPPIA_TEST_EQ(cases, 108u);
    using S = Storage;
    for (const auto& row : k_gguf_rows) {
        const auto st = row.storage;
        const bool ok = st == S::f32 || st == S::f16 || st == S::bf16 || st == S::fp8_e4m3 ||
                        st == S::q4_0 || st == S::q4_1 || st == S::q5_0 || st == S::q5_1 ||
                        st == S::q8_0 || st == S::iq4_nl;
        SEPPIA_TEST_EQ(qwen4::can_map_ple(st, 256), ok);
        SEPPIA_TEST_CHECK(!qwen4::can_map_ple(st, 0) && !qwen4::can_map_ple(st, 255));
    }
    mem::ModelFootprint fp{};
    fp.embed_bytes = 768;
    fp.embed_host_payload_bytes = 513;
    for (const std::size_t page : {1u, 3u, 256u, 4096u, 16384u, 65536u}) {
        SEPPIA_TEST_EQ(fp.embed_host_bytes(page), (512u / page + 1) * page);
    }
    fp.aux_mmap_bytes = SIZE_MAX;
    SEPPIA_TEST_EQ(fp.embed_host_bytes(0), SIZE_MAX);
    SEPPIA_TEST_EQ(mem::pin_charge(fp.aux_mmap_bytes, 65536), SIZE_MAX);
}

void test_qwen_gguf_grouping() {
    using Mode = mem::DenseRepackMode;
    using Projection = weights::QuantizedProjection;
    constexpr EncodedRow q8{8, Storage::q8_0, 272, 544};
    constexpr EncodedRow q4{2, Storage::q4_0, 144, 288};
    constexpr EncodedRow q4_1{3, Storage::q4_1, 160};
    test::TempDir tmp("gguf_grouping");
    FootprintProbeInput in{};
    in.model_path = tmp.child("checkpoint/groups.gguf");
    fs::create_directories(in.model_path.parent_path());
    std::size_t cases = 0, larger = 0, smaller = 0;
    for (const auto family : {ArchFamily::qwen4, ArchFamily::qwen35}) {
        const auto* owner = find_family(family);
        in.config = owner->default_config();
        for (const int cols : {32, 128, 256}) {
            const std::size_t groups = static_cast<std::size_t>(cols / 32);
            const bool tiles = family == ArchFamily::qwen35 || cols % 256 == 0;
            for (const auto row : {q8, q4, q4_1}) {
                for (const int q : {1, 15, 16, 17, 31, 32, 33, 64}) {
                    test::GgufWriter w;
                    w.header(14, 1);
                    w.kv_str("general.architecture", family == ArchFamily::qwen4
                                                         ? "qwen4exp" : "qwen35moe");
                    auto add = [&](std::string_view name, int rows, EncodedRow fmt) {
                        const auto n = static_cast<std::size_t>(rows);
                        const auto bytes = n * groups * fmt.bytes_per_256 / 8;
                        w.add_tensor(name, std::array<uint64_t, 2>{static_cast<uint64_t>(cols), n},
                                     fmt.ggml, std::vector<std::byte>(bytes));
                    };
                    add("blk.0.attn_q.weight", q, row);
                    add("blk.0.attn_k.weight", 8, row);
                    add("blk.0.attn_v.weight", 8, row);
                    add("blk.1.attn_qkv_gate.weight", 16, row);
                    add("blk.1.ssm_beta_alpha.weight", 16, row);
                    add("blk.1.ssm_alpha.weight", 8, q8);
                    add("blk.1.ssm_beta.weight", 8, q8);
                    add("blk.1.attn_qkv.weight", 16, q8);
                    add("blk.1.attn_gate.weight", 16, q4);
                    add("blk.2.attn_q.weight", q, row);
                    add("blk.2.attn_k.weight", 8, q4);
                    add("blk.2.attn_v.weight", 8, q8);
                    add("blk.3.ssm_beta_alpha.weight", 32, q8);
                    add("blk.3.ffn_gate_inp.weight", 32, q8);
                    w.emit_tensors(32);
                    w.write_to(in.model_path);
                    const weights::checkpoint::Bundle bundle(in.model_path);
                    const Projection::Part parts[] = {{bundle.find("blk.0.attn_q.weight"), q},
                        {bundle.find("blk.0.attn_k.weight"), 8},
                        {bundle.find("blk.0.attn_v.weight"), 8}};
                    for (const int sm : {86, 89, 120}) {
                        in.facts = test_fixtures::make_device(0, 24, 24064, sm / 10, sm % 10, 82, 936).facts;
                        for (const auto mode : {Mode::native, Mode::auto_pick, Mode::fp8}) {
                            in.dense_repack = mode;
                            const bool fp8 = mode == Mode::fp8 && sm != 86;
                            const auto native = [&](EncodedRow fmt, int rows) {
                                const auto r = static_cast<std::size_t>(rows);
                                if (tiles && fmt.tile_16x32) {
                                    return ((r + 15) / 16) * groups * fmt.tile_16x32;
                                }
                                return r * groups * fmt.bytes_per_256 / 8;
                            };
                            const auto planes = [&](int rows) -> PlaneOracle {
                                if (row.storage != Storage::q8_0 || !fp8 || rows < 32) {
                                    return {native(row, rows)};
                                }
                                const auto r = static_cast<std::size_t>(rows);
                                return {r * cols, r * 4};
                            };
                            const auto layout = Projection::pick(parts, cols,
                                {.allow_tiles = tiles, .repack_fp8 = fp8});
                            SEPPIA_TEST_CHECK(layout.has_value());
                            const auto joined = planes(q + 16);
                            check_dense_allocations(layout->planes, joined);
                            const auto base = expected_aligned(native(row, q + 16));
                            larger += joined.bytes() > base;
                            smaller += joined.bytes() < base;
                            const auto gate = row.storage == Storage::q8_0 ||
                                              (tiles && row.tile_16x32)
                                ? planes(32).bytes() : 2 * planes(16).bytes();
                            const auto mixed = planes(q).bytes() + expected_aligned(native(q4, 8)) +
                                               expected_aligned(native(q8, 8));
                            const auto forced = expected_aligned(native(q8, 32)) + 32 * cols * 2u;
                            const auto fp = owner->probe_footprint(in);
                            SEPPIA_TEST_EQ(fp.static_dense_bytes,
                                           joined.bytes() + gate + mixed + forced);
                            SEPPIA_TEST_EQ(fp.has_gguf_quant_dense, row.storage == Storage::q8_0);
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(cases, 1296u);
    SEPPIA_TEST_CHECK(larger > 0 && smaller > 0);
    weights::checkpoint::TensorInfo ti{.storage = Storage::q8_0, .bytes = 33};
    const Projection::Part malformed[] = {{&ti, 1}};
    SEPPIA_TEST_THROWS(Projection::pick(malformed, 32, {}), std::runtime_error);
    ti.storage = Storage::q4_0;
    ti.bytes = SIZE_MAX;
    const Projection::Part doubled[] = {{&ti, 1}, {&ti, 1}};
    SEPPIA_TEST_THROWS(Projection::pick(doubled, 32, {}), std::runtime_error);
}

void test_dense_boundaries() {
    using F = weights::QuantFormat;
    weights::checkpoint::TensorInfo matrix{};
    matrix.name = "layers.0.proj.weight";
    matrix.storage = Storage::f32;
    matrix.bytes = 33u * 256u * 4u;
    matrix.shape = {33, 256};
    SEPPIA_TEST_EQ(storage_tensor_bytes(matrix, F::fp8), 33u * 256u + 256u);
    matrix.source_container = weights::Container::gguf;
    matrix.shape = {256, 33, 1, 1};
    SEPPIA_TEST_EQ(storage_tensor_bytes(matrix, F::int8), 33u * 256u + 256u);
    matrix.name = "layers.0.proj.weight_scale_inv";
    SEPPIA_TEST_EQ(storage_tensor_bytes(matrix, F::int8), matrix.bytes);
    matrix.name = "layers.0.proj.weight";
    for (const int64_t n : std::array<int64_t, 4>{-1, 0, int64_t{1} << 31, INT64_MAX}) {
        for (const int dim : {0, 1}) {
            matrix.shape = {256, 33};
            matrix.shape[dim] = n;
            SEPPIA_TEST_THROWS(storage_tensor_bytes(matrix, F::int8), std::runtime_error);
        }
    }

    test::TempDir tmp("stacked_layout");
    FootprintProbeInput in{};
    in.model_path = tmp.child("checkpoint/stacked.safetensors");
    fs::create_directories(in.model_path.parent_path());
    in.profile.precision.dense = F::mxfp8;
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::suffix;
    in.facts = test_fixtures::make_device(0, 24, 24064, 8, 6, 82, 936).facts;
    const auto data = make_bf16_bytes(64u * 256u);
    for (const auto family : {ArchFamily::qwen35, ArchFamily::qwen4}) {
        const auto* owner = find_family(family);
        in.config = owner->default_config();
        std::vector<weights::safetensors::WriteTensor> tensors;
        const auto add = [&](std::string suffix, int rows) {
            tensors.push_back({"model.layers.0." + suffix + ".weight", Storage::bf16, {rows, 256},
                               std::span(data).first(static_cast<std::size_t>(rows) * 512u)});
        };
        auto probe = [&] {
            weights::safetensors::write_file(in.model_path, tensors);
            return owner->probe_footprint(in);
        };
        add("self_attn.q_proj", 16);
        add("self_attn.k_proj", 8);
        SEPPIA_TEST_EQ(probe().static_dense_bytes, 24u * 512u);
        add("self_attn.v_proj", 8);
        constexpr auto stacked = 32u * 256u + 256u;
        SEPPIA_TEST_EQ(probe().static_dense_bytes, stacked);
        add("linear_attn.in_proj_a", 4);
        add("linear_attn.in_proj_b", 4);
        SEPPIA_TEST_EQ(probe().static_dense_bytes, stacked + 8u * 512u);
        add("linear_attn.in_proj_qkv", 16);
        add("linear_attn.in_proj_z", 8);
        SEPPIA_TEST_EQ(probe().static_dense_bytes, 2u * stacked);
        if (family == ArchFamily::qwen4) {
            add("self_attn.indexer.index_qk_proj", 64);
            add("ple.key_proj", 64);
            SEPPIA_TEST_EQ(probe().static_dense_bytes, 2u * stacked + 2u * data.size());
        }
        tensors.push_back({"lm_head.weight", Storage::bf16, {64, 256}, data});
        const auto fp = probe();
        SEPPIA_TEST_EQ(fp.drafter.unembed.format, F::int8);
        SEPPIA_TEST_EQ(fp.drafter.unembed.rows, 64);
        SEPPIA_TEST_EQ(fp.drafter.unembed.cols, 256);
        SEPPIA_TEST_EQ(fp.lm_head_bytes, 64u * (256u + 4u));
    }
    const auto* owner = find_family(ArchFamily::inkling2);
    in.config = owner->default_config();
    in.config.hidden = 1;
    in.profile.precision.dense = F::bf16;
    for (const int n : {inkling2::k_vocab_unpadded, inkling2::k_logits_stride, inkling2::k_vocab_padded}) {
        const auto payload = make_bf16_bytes(n);
        const weights::safetensors::WriteTensor head{"model.llm.unembed.weight", Storage::bf16, {n, 1}, payload};
        weights::safetensors::write_file(in.model_path, std::span{&head, 1u});
        const auto fp = owner->probe_footprint(in);
        SEPPIA_TEST_EQ(fp.lm_head_bytes, expected_aligned(200064u * 2u));
        SEPPIA_TEST_EQ(fp.drafter.unembed.rows, 200064);
    }
}

struct PrunedOracle {
    std::size_t index;
    std::size_t scratch;
    std::size_t total() const { return index + scratch; }
};

PrunedOracle pruned_oracle(std::size_t rows, std::size_t cols) {
    const auto padded = (rows + 15) / 16 * 16;
    const auto index = expected_aligned(padded * cols / 4) + 2 * expected_aligned(rows * cols / 8) +
                       expected_aligned(16 * rows) + expected_aligned(8 * rows) +
                       3 * expected_aligned(4 * rows) + 12 * cols;
    const auto b_planes_tiles = std::max<std::size_t>(32, cols / 256);
    const auto scratch = expected_aligned(279744) + b_planes_tiles * 16384 + 2 * 8 * 512 * 64 * 4 +
                         expected_aligned(32 * rows) + 2 * expected_aligned(12 * rows);
    return {index, scratch};
}

void test_pruned_layout() {
    namespace pruned = kernels::head::pruned;
    using F = weights::QuantFormat;
    using L = weights::DenseLayout;
    for (const int width : {256, 511, 512, 513, 768, 2304, 8192, 8320, 8448, 12288}) {
        for (const int rows : {0, 1, 15, 16, 17, 63, 64, 65, 200058, 200064, 201024}) {
            for (const int vocab : {0, 16, 65, 200058, 210000}) {
                for (const auto fmt : {F::fp8, F::fp8_block, F::nvfp4, F::q6_k, F::exl3}) {
                    for (const auto layout : {L::row_major, L::s8tc_16x32}) {
                        const weights::Dense head{.rows = rows, .cols = width, .format = fmt,
                                                  .layout = layout};
                        const auto alloc = pruned::allocation(head, vocab);
                        const bool eligible = width >= 512 && width % 256 == 0 &&
                            (fmt == F::q6_k ||
                             ((fmt == F::fp8 || fmt == F::nvfp4) && layout == L::row_major));
                        const int count = eligible ? std::min(vocab, rows) : 0;
                        const auto expected = count ? pruned_oracle(count, width) : PrunedOracle{};
                        SEPPIA_TEST_EQ(alloc.rows, count);
                        SEPPIA_TEST_EQ(alloc.index_bytes, expected.index);
                        SEPPIA_TEST_EQ(alloc.workspace_bytes, expected.scratch);
                        SEPPIA_TEST_EQ(pruned::reserve_bytes(head, vocab), expected.total());
                    }
                }
            }
        }
    }

    const auto* deepseek = find_family(ArchFamily::deepseek);
    FootprintProbeInput ds{};
    ds.config = deepseek->default_config();
    ds.use_pruned_unembed = true;
    SEPPIA_TEST_EQ(deepseek->probe_footprint(ds).pruned_unembed_bytes, 0u);

    test::TempDir tmp("pruned_ple_host");
    const auto* family = find_family(ArchFamily::qwen4);
    FootprintProbeInput in{};
    in.config = family->default_config();
    in.model_path = tmp.child("checkpoint/head.gguf");
    fs::create_directories(in.model_path.parent_path());
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::suffix;
    in.config.vocab_size = 63;
    const auto width = static_cast<std::size_t>(in.config.hidden);
    const auto dev = test_fixtures::make_device(0, 24, 24064, 8, 6, 82, 936);
    in.facts = dev.facts;
    in.profile.precision.kv = kv::Format::seal3;
    auto req = fixed_request(kv::Format::seal3);
    const auto host = test_fixtures::make_host();
    for (const bool ple : {false, true}) {
        test::GgufWriter w;
        w.header(ple ? 3 : 2, 1);
        w.kv_str("general.architecture", "qwen4");
        w.add_tensor("token_embd.weight", std::array<uint64_t, 2>{width, 64}, 30,
                     std::vector<std::byte>(width * 64 * 2));
        w.add_tensor("output.weight", std::array<uint64_t, 2>{width, 64}, 14,
                     std::vector<std::byte>(width / 256 * 64 * 210));
        if (ple) {
            w.add_tensor("per_layer_token_embd.weight", std::array<uint64_t, 2>{128, 16}, 30,
                         std::vector<std::byte>(4096));
        }
        w.emit_tensors();
        w.write_to(in.model_path);
        for (const bool enabled : {false, true}) {
            in.use_pruned_unembed = enabled;
            const auto fp = family->probe_footprint(in);
            SEPPIA_TEST_EQ(fp.drafter.unembed.format, F::q6_k);
            SEPPIA_TEST_EQ(fp.drafter.unembed.layout, L::s8tc_16x32);
            SEPPIA_TEST_EQ(fp.aux_mmap_bytes, ple ? 4096u : 0u);
            const auto pruned_bytes = enabled ? pruned_oracle(63, width).total() : 0u;
            SEPPIA_TEST_EQ(fp.pruned_unembed_bytes, pruned_bytes);
            for (const bool host_embed : {false, true}) {
                req.is_embed_host = host_embed;
                const auto plan = mem::plan(std::span{&dev, 1u}, host, fp, req);
                require_feasible(plan);
                SEPPIA_TEST_EQ(plan.is_embed_host, host_embed);
                SEPPIA_TEST_EQ(plan.ple_host_ram_bytes, fp.aux_mmap_bytes);
                SEPPIA_TEST_EQ(plan.cards.front().static_weights_bytes,
                               fp.lm_head_bytes + (host_embed ? 0u : fp.embed_bytes) + pruned_bytes);
            }
        }
    }
}

void test_tied_word_tables() {
    using F = weights::QuantFormat;
    using L = weights::DenseLayout;
    test::TempDir tmp("tied_tables");
    const auto gguf = tmp.child("checkpoint/tied.gguf");
    const auto st = tmp.child("checkpoint/tied.safetensors");
    fs::create_directories(gguf.parent_path());
    const auto dev = test_fixtures::make_gpu_by_vram(24);
    const auto host = test_fixtures::make_host();
    FootprintProbeInput in{};
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::suffix;
    in.profile.precision.dense = F::fp8;
    in.profile.precision.kv = kv::Format::seal3;
    in.facts = dev.facts;
    constexpr int cols = 512;
    std::size_t cases = 0;
    for (const auto family : {ArchFamily::qwen4, ArchFamily::qwen35}) {
        const auto* owner = find_family(family);
        in.config = owner->default_config();
        in.config.hidden = cols;
        for (const int rows : {31, 32, 63, 64, 65, 127, 128, 129}) {
            in.config.vocab_size = rows;
            const auto n = static_cast<std::size_t>(rows) * cols;
            const auto check = [&](std::size_t embed_bytes, std::size_t head_bytes, F fmt, L layout,
                                   bool can_host) {
                const auto fp = owner->probe_footprint(in);
                SEPPIA_TEST_EQ(fp.embed_bytes, embed_bytes);
                SEPPIA_TEST_EQ(fp.lm_head_bytes, head_bytes);
                SEPPIA_TEST_EQ(fp.static_dense_bytes, 0u);
                SEPPIA_TEST_EQ(fp.supports_embed_host, can_host);
                SEPPIA_TEST_EQ(fp.drafter.unembed.format, fmt);
                SEPPIA_TEST_EQ(fp.drafter.unembed.layout, layout);
                SEPPIA_TEST_EQ(fp.drafter.unembed.rows, rows);
                SEPPIA_TEST_EQ(fp.drafter.unembed.cols, cols);
                const auto pruned = pruned_oracle(rows, cols).total();
                SEPPIA_TEST_EQ(fp.pruned_unembed_bytes, pruned);
                for (const bool host_requested : {false, true}) {
                    auto req = fixed_request(kv::Format::seal3);
                    req.is_embed_host = host_requested;
                    const auto plan = mem::plan(std::span{&dev, 1u}, host, fp, req);
                    if (host_requested && !can_host) {
                        SEPPIA_TEST_CHECK(!plan.is_feasible);
                        SEPPIA_TEST_CHECK(!plan.reject_reason.empty());
                        ++cases;
                        continue;
                    }
                    require_feasible(plan);
                    SEPPIA_TEST_EQ(plan.is_embed_host, host_requested);
                    SEPPIA_TEST_EQ(plan.cards.front().static_weights_bytes,
                                   head_bytes + pruned + (plan.is_embed_host ? 0u : embed_bytes));
                    ++cases;
                }
            };
            in.model_path = gguf;
            for (const EncodedRow row : {k_bf16, EncodedRow{14, Storage::q6_k, 210, 448},
                                         EncodedRow{8, Storage::q8_0, 272},
                                         EncodedRow{40, Storage::nvfp4_ggml, 144}}) {
                test::GgufWriter w;
                w.header(1, 1);
                w.kv_str("general.architecture", owner->name);
                const auto raw = 2 * row.bytes_per_256 * rows;
                w.add_tensor("token_embd.weight", std::array<uint64_t, 2>{cols, static_cast<uint64_t>(rows)},
                             row.ggml, std::vector<std::byte>(raw));
                w.emit_tensors();
                w.write_to(gguf);
                if (row.storage == Storage::bf16) {
                    check(2 * n, stacked_oracle(F::fp8, rows, cols).bytes(),
                          rows >= 32 ? F::fp8 : F::bf16, L::row_major, true);
                } else if (row.storage == Storage::q6_k) {
                    check(expected_aligned(raw), ((rows + 15) / 16) * 16u * 448u,
                          F::q6_k, L::s8tc_16x32, true);
                } else if (row.storage == Storage::q8_0) {
                    check(expected_aligned(raw), expected_aligned(raw), F::q8_0, L::row_major, true);
                } else {
                    const auto bytes = expected_aligned(n / 2) + expected_aligned(n / 16);
                    check(bytes, bytes, F::nvfp4, L::row_major, false);
                }
            }

            in.model_path = st;
            const std::string prefix = "model.language_model.";
            const std::string embed = prefix + "embed_tokens";
            const std::vector<std::byte> data(2 * n);
            const float scalar = 1.0f;
            const auto global = std::as_bytes(std::span{&scalar, 1u});
            for (const auto& output : {std::string{}, std::string("lm_head"), prefix + "lm_head"}) {
                const bool tied = output.empty();
                const auto& stem = tied ? embed : output;
                std::vector<weights::safetensors::WriteTensor> tensors{
                    {stem + ".weight_packed", Storage::u8, {rows, cols / 2}, std::span(data).first(n / 2)},
                    {stem + ".weight_scale", Storage::fp8_e4m3, {rows, cols / 16}, std::span(data).first(n / 16)},
                    {stem + ".weight_global_scale", Storage::f32, {1}, global}};
                if (!tied) tensors.push_back({embed + ".weight", Storage::bf16, {rows, cols}, data});
                weights::safetensors::write_file(st, tensors);
                const weights::checkpoint::Bundle bundle(st);
                const auto head = weights::output_weight_name(false, prefix, embed + ".weight",
                    [&](std::string_view name) { return weights::has_weight_stem(bundle, name); });
                SEPPIA_TEST_EQ(head, stem + ".weight");
                const auto bytes = expected_aligned(n / 2) + expected_aligned(n / 16);
                check(tied ? bytes : data.size(), bytes, F::nvfp4, L::row_major, !tied);
            }
        }
    }
    SEPPIA_TEST_EQ(cases, 224u);
}

void test_fp8_storage() {
    using F = weights::QuantFormat;
    test::TempDir tmp("fp8_storage");
    const auto* family = find_family(ArchFamily::qwen35);
    FootprintProbeInput in{};
    in.config = family->default_config();
    in.model_path = tmp.child("checkpoint/scaled.safetensors");
    fs::create_directories(in.model_path.parent_path());
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::suffix;
    in.use_pruned_unembed = true;
    const auto cards = matrix_devices();
    const std::vector<std::byte> data(1152u * 1024u);
    std::size_t cases = 0;
    for (const auto& [rows, cols] : std::array<std::pair<int, int>, 10>{
             {{16, 16}, {31, 32}, {32, 48}, {63, 128}, {64, 256}, {65, 288},
              {127, 256}, {128, 128}, {129, 512}, {256, 256}}}) {
        for (const auto storage : {Storage::bf16, Storage::f16, Storage::f32}) {
            for (const auto mode : {0, 1, 2}) {
                const bool block = mode == 2;
                const auto source = block ? F::fp8_block : F::fp8;
                std::vector<weights::safetensors::WriteTensor> tensors;
                const auto add = [&](std::string stem, bool blocks) {
                    const auto n = static_cast<std::size_t>(rows) * cols;
                    const int scale_rows = blocks ? (rows + 127) / 128 : (mode ? rows : 1);
                    const int scale_cols = blocks ? (cols + 127) / 128 : 1;
                    const auto bytes = (storage == Storage::f32 ? 4u : 2u) * scale_rows * scale_cols;
                    tensors.push_back({stem + ".weight", Storage::fp8_e4m3, {rows, cols},
                                       std::span(data).first(n)});
                    tensors.push_back({stem + (blocks ? ".weight_scale_inv" : ".weight_scale"),
                                       storage, {scale_rows, scale_cols}, std::span(data).first(bytes)});
                };
                for (const auto part : {"q_proj", "k_proj", "v_proj"}) {
                    add("model.layers.0.self_attn." + std::string(part), block);
                }
                add("model.layers.0.linear_attn.in_proj_qkv", block);
                add("model.layers.0.linear_attn.in_proj_z", block);
                add("model.layers.1.linear_attn.in_proj_qkv", false);
                add("model.layers.1.linear_attn.in_proj_z", true);
                add("lm_head", block);
                weights::safetensors::write_file(in.model_path, tensors);
                for (const int gpu : {0, 6, 7}) {
                    in.facts = cards[gpu].facts;
                    for (const auto target : {F::bf16, F::fp8, F::mxfp8}) {
                        in.profile.precision.dense = target;
                        const auto fp = family->probe_footprint(in);
                        const auto expected = [&](int parts, bool blocks, bool body) {
                            const std::size_t r = static_cast<std::size_t>(parts) * rows;
                            if (body && gpu == 7 && target == F::mxfp8 && r >= 32 && cols % 32 == 0) {
                                return stacked_oracle(F::mxfp8, r, cols);
                            }
                            const auto scales = blocks ? ((r + 127) / 128) * ((cols + 127) / 128) : r;
                            return PlaneOracle{r * cols, scales * 4};
                        };
                        const bool fuse = !block || (rows % 128 == 0 && cols % 128 == 0);
                        const auto single = expected(1, block, true);
                        const auto head = expected(1, block, false);
                        const auto grouped = fuse ? expected(3, block, true).bytes() +
                                                      expected(2, block, true).bytes()
                                                  : 5 * single.bytes();
                        const auto mixed = expected(1, false, true).bytes() +
                                           expected(1, true, true).bytes();
                        SEPPIA_TEST_EQ(fp.static_dense_bytes, grouped + mixed);
                        SEPPIA_TEST_EQ(fp.lm_head_bytes, head.bytes());
                        SEPPIA_TEST_EQ(fp.drafter.unembed.format, source);
                        SEPPIA_TEST_EQ(fp.drafter.unembed.rows, rows);
                        SEPPIA_TEST_EQ(fp.drafter.unembed.cols, cols);
                        const bool eligible = cols == 512 && !block;
                        SEPPIA_TEST_EQ(fp.pruned_unembed_bytes,
                                       eligible ? pruned_oracle(rows, cols).total() : 0u);
                        const auto requested = gpu == 7 ? target : F::bf16;
                        check_dense_allocations(weights::fp8_layout(source, requested, rows, cols).planes,
                                                single);
                        ++cases;
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(cases, 810u);

    // Crossing 64 block scales changes the aligned FP32 allocation even for BF16 metadata.
    in.profile.precision.dense = F::bf16;
    std::vector<weights::safetensors::WriteTensor> tensors{
        {"model.layers.0.self_attn.o_proj.weight", Storage::fp8_e4m3, {1152, 1024}, data},
        {"model.layers.0.self_attn.o_proj.weight_scale_inv", Storage::bf16, {9, 8},
         std::span(data).first(144)}};
    weights::safetensors::write_file(in.model_path, tensors);
    SEPPIA_TEST_EQ(family->probe_footprint(in).static_dense_bytes, data.size() + 512u);
    tensors.back().shape = {71};
    tensors.back().data = std::span(data).first(142);
    for (const auto suffix : {"weight_scale_inv", "weight_scale"}) {
        tensors.back().name = "model.layers.0.self_attn.o_proj." + std::string(suffix);
        weights::safetensors::write_file(in.model_path, tensors);
        SEPPIA_TEST_THROWS(family->probe_footprint(in), std::runtime_error);
    }
}

void check_nvfp4_upload(const fs::path& path, int rows, int cols, bool ct, float activation) {
    weights::checkpoint::Bundle bundle(path);
    const auto names = weights::probe_nvfp4_dense(bundle, "model.layers.0.self_attn.o_proj");
    SEPPIA_TEST_CHECK(names.has_value());
    const auto src = weights::read_nvfp4_dense_source(bundle, *names, rows, cols);
    const auto layout = weights::nvfp4_layout(rows, cols, src.factors.act_scale, true);
    alignas(256) static std::array<std::byte, 65536> backing{};
    auto heap = Bump::over(backing.data(), backing.size());
    const auto dst = layout.planes.bind(heap);
    std::vector<weights::Nvfp4SwizzleJob> jobs;
    std::size_t offset = 0;
    int calls = 0;
    const auto dense = src.upload(rows, cols, dst, jobs, [&](const auto& t, void* target) {
        SEPPIA_TEST_EQ(t.name, calls++ == 0 ? names->weight : names->weight_scale);
        SEPPIA_TEST_EQ(target, backing.data() + offset);
        offset += expected_aligned(t.bytes);
    });
    SEPPIA_TEST_EQ(calls, 2);
    SEPPIA_TEST_EQ(dense.format, weights::QuantFormat::nvfp4);
    SEPPIA_TEST_EQ(dense.global_scale, ct ? 0.5f : 2.0f);
    SEPPIA_TEST_EQ(dense.act.scale, activation <= 0 ? 0.0f : (ct ? 2.0f : 0.5f));
    SEPPIA_TEST_EQ(dense.data, dst.data);
    SEPPIA_TEST_EQ(dense.scales, dst.scales);
    const bool swizzle = activation > 0 && rows % 16 == 0 && cols % 32 == 0;
    SEPPIA_TEST_EQ(jobs.size(), swizzle ? 1u : 0u);
    SEPPIA_TEST_EQ(dense.swizzled_scales, swizzle ? backing.data() + offset : nullptr);
    if (swizzle) {
        SEPPIA_TEST_EQ(jobs.front().src_scales, dense.scales);
        SEPPIA_TEST_EQ(jobs.front().dst_swizzled, dense.swizzled_scales);
        SEPPIA_TEST_EQ(jobs.front().rows, rows);
        SEPPIA_TEST_EQ(jobs.front().cols, cols);
    }
    SEPPIA_TEST_EQ(heap.used_bytes(), offset + layout.planes.swizzled_bytes);
}

void test_nvfp4_storage() {
    using F = weights::QuantFormat;
    test::TempDir tmp("nvfp4_storage");
    FootprintProbeInput in{};
    in.model_path = tmp.child("checkpoint/packed.safetensors");
    fs::create_directories(in.model_path.parent_path());
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::suffix;
    in.use_pruned_unembed = true;
    in.profile.precision.dense = F::mxfp8;
    const auto cards = matrix_devices();
    const float global = 2.0f;
    const auto weight_scale = std::as_bytes(std::span{&global, 1u});
    std::size_t cases = 0;
    for (const auto& [rows, cols] : std::array<std::pair<int, int>, 10>{
             {{16, 16}, {16, 32}, {31, 32}, {32, 48}, {32, 64}, {63, 96}, {64, 96},
              {127, 128}, {128, 512}, {144, 288}}}) {
        const auto n = static_cast<std::size_t>(rows) * cols;
        const std::vector<std::byte> codes(n / 2);
        const std::vector<std::byte> scales(n / 16);
        const PlaneOracle raw{n / 2, n / 16};
        for (const bool ct : {false, true}) {
            for (const float activation : {-1.0f, 0.0f, 0.5f}) {
                std::vector<weights::safetensors::WriteTensor> tensors;
                for (const std::string stem : {"model.layers.0.self_attn.o_proj",
                                               "model.layers.0.mlp.shared_expert.gate_proj",
                                               "lm_head", "model.embed_tokens"}) {
                    tensors.push_back({stem + (ct ? ".weight_packed" : ".weight"), Storage::u8,
                                       {rows, cols / 2}, codes});
                    tensors.push_back({stem + ".weight_scale", Storage::fp8_e4m3,
                                       {rows, cols / 16}, scales});
                    tensors.push_back({stem + (ct ? ".weight_global_scale" : ".weight_scale_2"),
                                       Storage::f32, {}, weight_scale});
                    if (activation >= 0.0f) {
                        tensors.push_back({stem + (ct ? ".input_global_scale" : ".input_scale"),
                                           Storage::f32, {1}, std::as_bytes(std::span{&activation, 1u})});
                    }
                }
                weights::safetensors::write_file(in.model_path, tensors);
                check_nvfp4_upload(in.model_path, rows, cols, ct, activation);
                for (const auto id : {ArchFamily::qwen4, ArchFamily::qwen35}) {
                    const auto* family = find_family(id);
                    in.config = family->default_config();
                    for (const int gpu : {0, 6, 7}) {
                        in.facts = cards[gpu].facts;
                        const bool repack = id == ArchFamily::qwen35 && gpu == 6 && rows >= 32;
                        const PlaneOracle shared = repack ? PlaneOracle{n, 4u * rows} : raw;
                        for (const bool ready : {false, true}) {
                            in.supports_nvfp4_gemm = ready;
                            const auto fp = family->probe_footprint(in);
                            PlaneOracle linear = raw;
                            if (gpu == 7 && ready && activation > 0 && rows % 16 == 0 && cols % 32 == 0) {
                                linear.swizzled = 512u * ((rows + 127) / 128) * ((cols + 63) / 64);
                            }
                            SEPPIA_TEST_EQ(fp.static_dense_bytes, shared.bytes() + linear.bytes());
                            SEPPIA_TEST_EQ(fp.embed_bytes, raw.bytes());
                            SEPPIA_TEST_EQ(fp.lm_head_bytes, raw.bytes());
                            SEPPIA_TEST_EQ(fp.drafter.unembed.format, F::nvfp4);
                            SEPPIA_TEST_EQ(fp.drafter.unembed.rows, rows);
                            SEPPIA_TEST_EQ(fp.drafter.unembed.cols, cols);
                            SEPPIA_TEST_EQ(fp.pruned_unembed_bytes,
                                           cols == 512 ? pruned_oracle(rows, cols).total() : 0u);
                            const auto layout = weights::nvfp4_layout(rows, cols, activation,
                                                                    gpu == 7 && ready);
                            check_dense_allocations(layout.planes, linear);
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(cases, 720u);
}

void test_exl3_head() {
    test::TempDir tmp("exl3_head");
    FootprintProbeInput in{};
    in.model_path = tmp.child("exl3.safetensors");
    in.config.hidden = 128;
    in.config.vocab_size = 256;
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::suffix;
    const auto suh = make_bf16_bytes(128);
    const auto svh = make_bf16_bytes(256);
    const std::array<uint32_t, 1> marker{weights::k_exl3_mcg_mult};
    using C = weights::Exl3Codebook;
    for (const int bits : {2, 3, 4, 6, 8}) {
        const auto trellis = std::vector<std::byte>(4096u * bits);
        for (const std::string stem : {"lm_head", "model.embed_tokens"}) {
            for (const auto codebook : {C::inst3, C::mcg, C::mul1}) {
                std::vector<weights::safetensors::WriteTensor> tensors{
                    {stem + ".trellis", Storage::i16, {8, 16, 16 * bits}, trellis},
                    {stem + ".suh", Storage::f16, {128}, suh},
                    {stem + ".svh", Storage::f16, {256}, svh},
                };
                if (codebook != C::inst3) {
                    const auto suffix = codebook == C::mcg ? ".mcg" : ".mul1";
                    tensors.push_back({stem + suffix, Storage::i32, {1}, std::as_bytes(std::span(marker))});
                }
                weights::safetensors::write_file(in.model_path, tensors);
                const auto fp = probe_standard_footprint(in);
                SEPPIA_TEST_EQ(fp.lm_head_bytes, trellis.size() + suh.size() + svh.size());
                SEPPIA_TEST_EQ(fp.embed_bytes, 0u);
                const auto& head = fp.drafter.unembed;
                SEPPIA_TEST_EQ(head.format, weights::QuantFormat::exl3);
                SEPPIA_TEST_EQ(head.exl3_bits, bits);
                SEPPIA_TEST_EQ(head.exl3_codebook, static_cast<uint8_t>(codebook));
                SEPPIA_TEST_EQ(head.exl3_flags, weights::k_exl3_flag_strips);
                SEPPIA_TEST_EQ(head.group_elems, 128);
                SEPPIA_TEST_EQ(head.rows, 256);
                SEPPIA_TEST_EQ(head.cols, 128);
            }
        }
    }
    in.config.hidden = 256;
    SEPPIA_TEST_THROWS(probe_standard_footprint(in), std::runtime_error);
}

void test_overlaid_weight_stream() {
    test::TempDir tmp("overlaid_weights");
    FootprintProbeInput in{};
    in.model_path = tmp.child("base.safetensors");
    in.host_table_path = tmp.child("override.safetensors");
    in.config.num_layers = 4097;
    in.config.experts = 2;
    in.config.top_k = 1;
    in.config.hidden = 1;
    in.config.vocab_size = 1;
    in.use_pruned_unembed = false;
    in.profile.precision.dense = weights::QuantFormat::bf16;
    in.has_drafter = true;
    in.profile.drafter = spec::Kind::mtp;

    const auto one = make_bf16_bytes(1);
    const auto two = make_bf16_bytes(129);
    const auto large = make_bf16_bytes(2 * 128);
    const auto small = make_bf16_bytes(2 * 64);
    const std::array<weights::safetensors::WriteTensor, 6> base{{
        {"a.weight", Storage::bf16, {1, 1}, one},
        {"b.weight", Storage::bf16, {1, 1}, one},
        {"mtp.input.weight", Storage::bf16, {1, 1}, one},
        {"mtp.output.weight", Storage::bf16, {129, 1}, two},
        {"model.layers.4096.mlp.experts.up.weight", Storage::bf16, {2, 128, 1}, large},
        {"model.layers.4095.mlp.experts.up.weight", Storage::bf16, {2, 64, 1}, small},
    }};
    const weights::safetensors::WriteTensor overlay{"a.weight", Storage::bf16, {129, 1}, two};
    weights::safetensors::write_file(in.model_path, base);
    weights::safetensors::write_file(*in.host_table_path, std::span{&overlay, 1u});
    weights::checkpoint::Bundle bundle;
    const auto fp = probe_standard_footprint(in, {}, &bundle);
    SEPPIA_TEST_EQ(bundle.tensors().size(), base.size());
    for (const auto& ti : bundle.tensors()) SEPPIA_TEST_EQ(bundle.find(ti.name), &ti);
    SEPPIA_TEST_EQ(bundle.require("a.weight").bytes, two.size());
    SEPPIA_TEST_EQ(fp.static_dense_bytes, 512u + 256u);
    SEPPIA_TEST_EQ(fp.drafter.storage.minimum_bytes, 256u + 512u);
    SEPPIA_TEST_EQ(fp.drafter.storage.preferred_bytes, 256u + 512u);
    SEPPIA_TEST_EQ(fp.moe_layers.size(), 2u);
    SEPPIA_TEST_EQ(fp.moe_layers[0].layer, 4095);
    SEPPIA_TEST_EQ(fp.moe_layers[0].expert_slab_bytes, 128u);
    SEPPIA_TEST_EQ(fp.moe_layers[1].layer, 4096);
    SEPPIA_TEST_EQ(fp.moe_layers[1].expert_slab_bytes, 256u);

    const auto huge = [](DenseTensor&, const FootprintProbeInput&, const weights::checkpoint::Bundle&) {
        return weights::DensePlanes{std::numeric_limits<std::size_t>::max() - 255u};
    };
    SEPPIA_TEST_THROWS(probe_standard_footprint(in, {}, nullptr, huge), std::overflow_error);
    SEPPIA_TEST_EQ(parse_layer_index("layers.2147483647.weight"), std::numeric_limits<int>::max());
    for (auto name : {"layers.2147483648.weight", "layers.-0.weight", "layers..weight",
                      "layers.", "layers.7t.weight", "layers.3"}) {
        SEPPIA_TEST_EQ(parse_layer_index(name), -1);
    }
}

void test_tensor_conservation_zero_silent_drops() {
    test::TempDir tmp("seppia_footprint_zero_drops");
    const fs::path st_path = tmp.child("unknown_name_tensor.safetensors");
    const std::vector<std::byte> a = make_bf16_bytes(256u * 8u);
    const std::vector<std::byte> b = make_bf16_bytes(256u * 4u);
    const std::vector<weights::safetensors::WriteTensor> tensors = {
        {"custom.unexpected.weight", weights::Storage::bf16, {8, 256}, a},
        {"weird_unregistered_scale", weights::Storage::bf16, {4, 256}, b},
    };
    weights::safetensors::write_file(st_path, tensors);

    FootprintProbeInput in{};
    in.model_path = st_path;
    in.config.hidden = 256;
    in.config.num_layers = 2;
    in.config.vocab_size = 1024;
    in.profile.precision.dense = weights::QuantFormat::bf16;
    in.use_pruned_unembed = false;

    const mem::ModelFootprint fp = probe_standard_footprint(in);
    SEPPIA_TEST_EQ(fp.static_dense_bytes,
                   expected_aligned(a.size()) + expected_aligned(b.size()));
}

void test_safetensors_cpu_miss_footprint_matrix() {
    test::TempDir tmp("seppia_st_cpu_miss");
    ModelConfig cfg{};
    cfg.hidden = 256;
    cfg.num_layers = 2;
    cfg.vocab_size = 1024;
    cfg.experts = 4;
    cfg.top_k = 2;

    auto probe_st = [&](const std::string& fname,
                        const std::vector<weights::safetensors::WriteTensor>& tensors) {
        const fs::path p = tmp.child(fname);
        weights::safetensors::write_file(p, tensors);
        FootprintProbeInput in{};
        in.model_path = p;
        in.config = cfg;
        in.profile.precision.dense = weights::QuantFormat::bf16;
        in.use_pruned_unembed = false;
        return probe_standard_footprint(in);
    };

    const std::vector<std::byte> bf16_w(256u * 128u * 2u, std::byte{0});
    const mem::ModelFootprint fp_bf16 = probe_st("bf16.safetensors", {
        {"model.layers.0.mlp.experts.0.gate_proj.weight", Storage::bf16, {128, 256}, bf16_w},
    });
    SEPPIA_TEST_CHECK(fp_bf16.supports_cpu_miss_compute);
    SEPPIA_TEST_CHECK(fp_bf16.measure_hybrid_stage_bytes != nullptr);
    const std::array<int, 1> offloaded{2};
    SEPPIA_TEST_CHECK(fp_bf16.measure_hybrid_stage_bytes(fp_bf16.moe_layers, offloaded) >
                      2u * fp_bf16.moe_layers[0].expert_slab_bytes);

    const std::vector<std::byte> fp8_w(128u * 256u, std::byte{0});
    const std::vector<std::byte> fp8_sc(2u * 4u, std::byte{0});
    const mem::ModelFootprint fp_fp8 = probe_st("fp8_block.safetensors", {
        {"model.layers.0.mlp.experts.0.gate_proj.weight", Storage::fp8_e4m3, {128, 256}, fp8_w},
        {"model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", Storage::f32, {1, 2}, fp8_sc},
    });
    SEPPIA_TEST_CHECK(fp_fp8.supports_cpu_miss_compute);

    const mem::ModelFootprint fp_fp8_unscaled = probe_st("fp8_raw.safetensors", {
        {"model.layers.0.mlp.experts.0.gate_proj.weight", Storage::fp8_e4m3, {128, 256}, fp8_w},
    });
    SEPPIA_TEST_CHECK(!fp_fp8_unscaled.supports_cpu_miss_compute);

    const std::vector<std::byte> nv_w(128u * 128u, std::byte{0});
    const std::vector<std::byte> nv_s2(4u, std::byte{0});
    const mem::ModelFootprint fp_nv = probe_st("nvfp4.safetensors", {
        {"model.layers.0.mlp.experts.0.gate_proj.weight", Storage::u8, {128, 128}, nv_w},
        {"model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", Storage::f32, {1}, nv_s2},
    });
    SEPPIA_TEST_CHECK(fp_nv.supports_cpu_miss_compute);

    const std::vector<std::byte> tr_w(128u * 256u / 2u, std::byte{0});
    const std::vector<std::byte> mcg_b(4u, std::byte{0});
    const mem::ModelFootprint fp_exl3_ok = probe_st("exl3_mcg.safetensors", {
        {"model.layers.0.mlp.experts.0.gate_proj.trellis", Storage::i16, {128, 64}, tr_w},
        {"model.layers.0.mlp.experts.0.gate_proj.mcg", Storage::i32, {1}, mcg_b},
    });
    SEPPIA_TEST_CHECK(fp_exl3_ok.supports_cpu_miss_compute);
    SEPPIA_TEST_CHECK(fp_exl3_ok.has_exl3_split_gu_moe);
    SEPPIA_TEST_CHECK(!fp_bf16.has_exl3_split_gu_moe);

    const mem::ModelFootprint fp_exl3_bad = probe_st("exl3_nomcg.safetensors", {
        {"model.layers.0.mlp.experts.0.gate_proj.trellis", Storage::i16, {128, 64}, tr_w},
    });
    SEPPIA_TEST_CHECK(!fp_exl3_bad.supports_cpu_miss_compute);
    SEPPIA_TEST_CHECK(!fp_exl3_bad.has_exl3_split_gu_moe);

    {
        FootprintProbeInput fin{};
        fin.config.hidden = 2048;
        fin.config.num_layers = 4;
        fin.config.experts = 256;
        fin.config.top_k = 8;
        fin.config.q_heads = 16;
        fin.config.kv_heads = 2;
        fin.config.head_dim = 128;
        fin.facts.vram_bytes = std::size_t{24} << 30;
        fin.facts.has_fp8 = true;

        mem::ModelFootprint fp_base{};
        fp_base.min_prefill_chunk_tokens = 2048;
        fp_base.max_prefill_chunk_tokens = 4096;
        fp_base.prefill = {std::size_t{192} << 20, std::size_t{320} << 20};
        mem::ModelFootprint fp_exl3 = fp_base;
        fp_exl3.has_exl3_split_gu_moe = true;

        const FamilyFootprintSpec fspec{.full_layers = 4};
        finalize_family_footprint(fp_base, fspec, fin);
        finalize_family_footprint(fp_exl3, fspec, fin);
        SEPPIA_TEST_EQ(fp_exl3.prefill.minimum_bytes - fp_base.prefill.minimum_bytes,
                       std::size_t{2048} * 8u * 2048u * sizeof(uint16_t));
        SEPPIA_TEST_EQ(fp_exl3.prefill.preferred_bytes - fp_base.prefill.preferred_bytes,
                       std::size_t{4096} * 8u * 2048u * sizeof(uint16_t));
    }

    {
        const FamilyFixtureSpec ink = fixture_for(ArchFamily::inkling2);
        const std::vector<std::byte> ink_embed = make_bf16_bytes(32u * 256u);
        const std::vector<std::byte> ink_head = make_bf16_bytes(24u * 256u);
        const std::vector<std::byte> ink_dense = make_bf16_bytes(64u * 256u);
        auto probe_ink = [&](const char* dir_name, bool exl3) {
            const fs::path d = tmp.child(dir_name);
            fs::create_directories(d);
            test::write_text_file(d / "config.json", ink.json_config);
            std::vector<weights::safetensors::WriteTensor> ts = {
                {ink.st_embed, Storage::bf16, {32, 256}, ink_embed},
                {ink.st_head, Storage::bf16, {24, 256}, ink_head},
                {ink.st_dense, Storage::bf16, {64, 256}, ink_dense},
            };
            if (exl3) {
                ts.push_back({"model.llm.layers.0.mlp.experts.0.gate_proj.trellis", Storage::i16,
                              {128, 64}, tr_w});
                ts.push_back({"model.llm.layers.0.mlp.experts.0.gate_proj.mcg", Storage::i32, {1},
                              mcg_b});
            } else {
                ts.push_back({"model.llm.layers.0.mlp.experts.0.gate_proj.weight", Storage::bf16,
                              {128, 256}, bf16_w});
            }
            weights::safetensors::write_file(d / "model.safetensors", ts);
            const DetectedModel det = detect_model(d);
            FootprintProbeInput fin{};
            fin.model_path = d;
            fin.config = det.config;
            fin.config.experts = inkling2::k_experts;
            fin.config.top_k = inkling2::k_top_k;
            fin.config.inter_size = inkling2::k_inter;
            fin.facts.vram_bytes = std::size_t{24} << 30;
            fin.facts.sms = 128;
            fin.facts.has_fp8 = true;
            fin.profile = mem::pick(fin.facts, mem::Preset::auto_pick, {}, fin.config);
            return probe_footprint(det, fin);
        };
        const mem::ModelFootprint ink_bf16 = probe_ink("ink_bf16", false);
        const mem::ModelFootprint ink_exl3 = probe_ink("ink_exl3", true);
        SEPPIA_TEST_CHECK(!ink_bf16.has_exl3_split_gu_moe);
        SEPPIA_TEST_CHECK(ink_exl3.has_exl3_split_gu_moe);
        const auto plane = [&](int chunk) {
            return math::align_up(static_cast<std::size_t>(chunk) *
                                      static_cast<std::size_t>(inkling2::k_top_k) *
                                      static_cast<std::size_t>(256) * sizeof(uint16_t),
                                  std::size_t{256});
        };
        SEPPIA_TEST_EQ(ink_exl3.prefill.minimum_bytes - ink_bf16.prefill.minimum_bytes,
                       plane(ink_exl3.min_prefill_chunk_tokens));
        SEPPIA_TEST_EQ(ink_exl3.prefill.preferred_bytes - ink_bf16.prefill.preferred_bytes,
                       plane(ink_exl3.max_prefill_chunk_tokens));
    }
}

void test_inkling2_scratch_ctrl_layout_exact_ssot() {
    namespace i2 = seppia::models::inkling2;
    ModelConfig dyn_cfg = ModelConfig::inkling2_mini();
    dyn_cfg.num_layers = 12;
    dyn_cfg.num_visits = 12;
    dyn_cfg.full_visits = 4;
    dyn_cfg.sliding_visits = 8;
    dyn_cfg.hidden = 512;
    dyn_cfg.inter_size = 1024;
    dyn_cfg.q_heads = 8;
    dyn_cfg.kv_heads = 2;
    dyn_cfg.head_dim = 64;
    dyn_cfg.vocab_size = 2048;
    dyn_cfg.loop_start = 2;
    dyn_cfg.loop_end = 10;
    dyn_cfg.loop_passes = 2;
    const std::array<i2::ArchParams, 2> archs{
        i2::ArchParams::production(),
        i2::ArchParams::from_config(dyn_cfg),
    };

    for (const i2::ArchParams& arch : archs) {
        for (bool enable_spec : {false, true}) {
            const std::size_t ctrl_bytes = i2::measure_ctrl_bytes(arch, enable_spec);
            SEPPIA_TEST_CHECK(ctrl_bytes > 0u);
            std::vector<std::byte> storage(ctrl_bytes + i2::k_scratch_align_bytes);
            const auto raw = reinterpret_cast<std::uintptr_t>(storage.data());
            const auto aligned = math::align_up(raw, i2::k_scratch_align_bytes);
            Bump over = Bump::over(reinterpret_cast<void*>(aligned), ctrl_bytes);
            const i2::CtrlLayout lo = i2::layout_ctrl(over, arch, enable_spec);
            SEPPIA_TEST_EQ(over.used_bytes(i2::k_scratch_align_bytes), ctrl_bytes);
            SEPPIA_TEST_CHECK(lo.host_draft_tokens_dev != nullptr);
            SEPPIA_TEST_CHECK(lo.accept_result_dev != nullptr);
            SEPPIA_TEST_EQ(lo.backup.pos != nullptr, enable_spec);

            constexpr std::size_t k_align = i2::k_scratch_align_bytes;
            const std::size_t counters = 4u * k_align;
            const int max_m = enable_spec ? i2::k_decode_widths.back() : 1;
            const std::size_t active_sets = 1u + (enable_spec ? i2::k_decode_widths.size() : 1u);
            const std::size_t ptr_pool = math::align_up(
                active_sets * i2::count_block_ptrs_per_set(arch) * sizeof(const float*), k_align);
            const std::size_t ckpt_logits = math::align_up(
                static_cast<std::size_t>(arch.logits_stride) * sizeof(float), k_align);
            const std::size_t bm = math::align_up(
                static_cast<std::size_t>(max_m) *
                    seppia::kernels::head::bitmask_stride_words(arch.vocab_unpadded) *
                    sizeof(uint32_t),
                k_align);
            std::array<layout::Slot, 10> slots{};
            slots[0] = {counters, 0, 100, k_align};
            slots[1] = {ctrl_bytes, 0, 100, k_align};
            slots[2] = {ptr_pool, 0, 100, k_align};
            slots[3] = {ckpt_logits, 0, 100, k_align};
            slots[4] = {bm, 0, 100, k_align};
            for (std::size_t s = 0; s < i2::k_decode_widths.size(); ++s) {
                const std::size_t out_b =
                    (s == 0 || enable_spec)
                        ? i2::measure_decode_out(i2::k_decode_widths[s], s > 0, arch)
                        : 0u;
                slots[5u + s] = {out_b, 0, 100, k_align};
            }
            const layout::Placement placed = layout::pack_slots(slots, k_align);
            SEPPIA_TEST_EQ(placed.total_bytes,
                           i2::measure_scratch_fixed_bytes(arch, enable_spec, counters));
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("models_footprint_conservation", [] {
        test_dense_allocations();
        test_dense_cursor_alignment();
        test_weight_axes();
        test_registry_caps_ssot();
        test_all_families_safetensors_and_gguf_conservation();
        test_encoded_checkpoint_matrix();
        test_moe_placement_edges();
        test_tied_and_scale_storage();
        test_dense_boundaries();
        test_vector_storage();
        test_qwen_gguf_grouping();
        test_host_table_layout();
        test_pruned_layout();
        test_tied_word_tables();
        test_fp8_storage();
        test_nvfp4_storage();
        test_exl3_head();
        test_overlaid_weight_stream();
        test_tensor_conservation_zero_silent_drops();
        test_safetensors_cpu_miss_footprint_matrix();
        test_inkling2_scratch_ctrl_layout_exact_ssot();
    });
}
