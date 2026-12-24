#pragma once

#include "core/checkpoint.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "models/common/registry.h"
#include "models/common/weight_layout.h"
#include "pack_v3_writer.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::test::owner_shapes {

using Storage = weights::Storage;
using Shape = std::vector<std::int64_t>;
namespace fs = std::filesystem;

template <class Action>
void require_invalid(std::string_view name, Action&& action) {
    try {
        action();
    } catch (const Failure&) {
        throw;
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(name) != std::string_view::npos) return;
        throw;
    }
    fail_at(__FILE__, __LINE__, "expected source rejection for " + std::string(name));
}

inline void check_scaled_fp8(const fs::path& path) {
    const std::string projection = "model.layers.0.self_attn.o_proj.weight";
    const auto* family = models::find_family(models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(family && family->probe_footprint);
    models::FootprintProbeInput input{};
    input.model_path = path;
    input.config = family->default_config();
    input.profile.precision.dense = weights::DenseFormat::fp8;
    const auto probe = [&] { return family->probe_footprint(input); };
    for (const auto& [rows, cols] :
         std::array<std::pair<int, int>, 4>{{{384, 256}, {257, 144}, {640, 384}, {1152, 1024}}}) {
        const std::int64_t block_rows = (rows + 127) / 128;
        const std::int64_t block_cols = (cols + 127) / 128;
        const std::size_t count = static_cast<std::size_t>(block_rows * block_cols);
        const std::vector<std::byte> bytes(static_cast<std::size_t>(rows) * cols, std::byte{0x38});
        for (auto storage : {Storage::f32, Storage::bf16, Storage::f16}) {
            const std::size_t size = storage == Storage::f32 ? 4u : 2u;
            const std::vector<std::byte> scales(static_cast<std::size_t>(rows) * size,
                                                std::byte{0x3c});
            std::array<safetensors::WriteTensor, 2> weights{{
                {projection, Storage::fp8_e4m3, {rows, cols}, bytes},
                {projection + "_scale_inv", storage, {block_rows, block_cols},
                 std::span(scales).first(count * size)},
            }};
            const auto write = [&] { safetensors::write_file(path, weights); };
            write();
            const auto aligned = [](std::size_t n) { return ((n + 255u) / 256u) * 256u; };
            SEPPIA_TEST_EQ(probe().static_dense_bytes, aligned(bytes.size()) + aligned(count * 4u));
            for (const auto& axes : {Shape{rows * cols}, Shape{rows, cols, 1}, Shape{1, rows, cols}}) {
                weights[0].shape = axes;
                write();
                require_invalid(projection, probe);
            }
            weights[0].shape = {rows, cols};
            for (const auto& axes : {Shape{block_cols, block_rows}, Shape{block_cols * block_rows, 1}}) {
                weights[1].shape = axes;
                write();
                require_invalid(projection, probe);
            }
            weights[1].shape = {block_rows, block_cols};
            weights[0].shape = {cols, rows};
            write();
            {
                const checkpoint::Bundle bundle(path);
                require_invalid(projection, [&] {
                    (void)model::detect_fp8_dense(bundle, bundle.require(projection), rows, cols);
                });
            }
            weights[0].shape = {rows, cols};
            weights[1] = {projection + "_scale", storage, {rows, 1}, scales};
            write();
            const auto expected = aligned(bytes.size()) + aligned(static_cast<std::size_t>(rows) * 4u);
            SEPPIA_TEST_EQ(probe().static_dense_bytes, expected);
            weights[1].shape = {1, rows};
            write();
            require_invalid(projection, probe);
            for (const auto& axes : {Shape{}, Shape{1}, Shape{1, 1}}) {
                weights[1].shape = axes;
                weights[1].data = std::span(scales).first(size);
                write();
                SEPPIA_TEST_EQ(probe().static_dense_bytes, expected);
            }
        }
    }
}

inline void check_fp8_dispatch(const fs::path& path) {
    const std::string name = "model.language_model.layers.0.self_attn.o_proj.weight";
    const std::vector<std::byte> data(384u * 256u * 2u, std::byte{0x3c});
    const std::array<float, 6> scales{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    const auto* family = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(family && family->probe_footprint);
    models::FootprintProbeInput input{};
    input.model_path = path;
    input.config = family->default_config();
    input.profile.precision.dense = weights::DenseFormat::bf16;
    std::array<safetensors::WriteTensor, 2> tensors{{
        {name, Storage::bf16, {384, 256}, data},
        {name + "_scale_inv", Storage::f32, {3, 2}, std::as_bytes(std::span(scales))},
    }};
    safetensors::write_file(path, std::span(tensors).first(1));
    SEPPIA_TEST_EQ(family->probe_footprint(input).static_dense_bytes, data.size());
    tensors[0].storage = Storage::fp8_e4m3;
    tensors[0].data = std::span(data).first(data.size() / 2);
    safetensors::write_file(path, tensors);
    require_invalid("unsupported native FP8 dense", [&] { (void)family->probe_footprint(input); });
}

inline void check_packed_nvfp4(const fs::path& path) {
    constexpr int k_rows = 96;
    constexpr int k_cols = 512;
    const std::string module = "model.layers.0.mlp.down_proj";
    const std::vector<std::byte> packed(k_rows * k_cols / 2, std::byte{0x21});
    const std::vector<std::byte> scales(k_rows * k_cols / 16, std::byte{0x38});
    const std::array<float, 1> global{1.f};
    const auto* family = models::find_family(models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(family && family->probe_footprint);
    models::FootprintProbeInput input{};
    input.model_path = path;
    input.config = family->default_config();
    input.profile.precision.dense = weights::DenseFormat::bf16;
    const auto probe = [&] { return family->probe_footprint(input); };
    for (const bool modelopt : {true, false}) {
        std::array<safetensors::WriteTensor, 3> tensors{{
            {module + (modelopt ? ".weight" : ".weight_packed"), Storage::u8,
             {k_rows, k_cols / 2}, packed},
            {module + ".weight_scale", Storage::fp8_e4m3, {k_rows, k_cols / 16}, scales},
            {module + (modelopt ? ".weight_scale_2" : ".weight_global_scale"),
             Storage::f32, {}, std::as_bytes(std::span(global))},
        }};
        const auto inspect = [&] {
            safetensors::write_file(path, tensors);
            const checkpoint::Bundle bundle(path);
            const auto names = model::detect_nvfp4_dense(bundle, module);
            SEPPIA_TEST_CHECK(names);
            const auto src = model::read_nvfp4_dense_source(bundle, *names, k_rows, k_cols);
            SEPPIA_TEST_EQ(src.packed.bytes, packed.size());
            SEPPIA_TEST_EQ(src.scales.bytes, scales.size());
        };
        inspect();
        SEPPIA_TEST_CHECK(probe().static_dense_bytes > 0);
        for (const auto& axes : {Shape{k_rows * k_cols / 2}, Shape{k_rows, k_cols / 2, 1},
                                 Shape{1, k_rows, k_cols / 2}}) {
            tensors[0].shape = axes;
            safetensors::write_file(path, tensors);
            require_invalid(module, probe);
        }
        tensors[0].shape = {k_rows, k_cols / 2};
        for (auto index : {0, 1}) {
            auto& dims = tensors[index].shape;
            std::swap(dims[0], dims[1]);
            require_invalid(module, inspect);
            std::swap(dims[0], dims[1]);
        }
        inspect();
    }
}

inline void check_gguf(const fs::path& dir) {
    constexpr std::string_view name = "blk.0.attn_q.weight";
    constexpr int k_rows = 64;
    constexpr int k_cols = 256;
    const std::vector<std::byte> codes(k_rows * (k_cols / 32) * 34u, std::byte{0x3a});
    for (const auto& axes : {std::vector<uint64_t>{k_cols, k_rows},
                             std::vector<uint64_t>{k_cols, k_rows, 1, 1},
                             std::vector<uint64_t>{k_rows, k_cols},
                             std::vector<uint64_t>{k_cols, k_rows / 2, 2},
                             std::vector<uint64_t>{16, 1024}}) {
        GgufWriter source;
        source.header(1, 1);
        source.kv_str("general.architecture", "qwen35moe");
        source.add_tensor(name, axes, 8, codes);
        source.emit_tensors();
        for (const bool pack : {false, true}) {
            const auto path = dir / (pack ? "source.seppia" : "source.gguf");
            if (pack) write_pack_v3_fixture(path, {{"gguf", source.buf}});
            else source.write_to(path);
            if (axes[0] == 16) {
                require_invalid("incompatible with ggml_type", [&] { checkpoint::Bundle file(path); });
                continue;
            }
            const checkpoint::Bundle bundle(path);
            SEPPIA_TEST_EQ(bundle.pack() != nullptr, pack);
            if (pack) SEPPIA_TEST_CHECK(bundle.verify_all_packs());
            const auto& weight = bundle.require(name);
            const bool valid = axes[0] == k_cols && axes[1] == k_rows;
            SEPPIA_TEST_EQ(weight.bytes, codes.size());
            SEPPIA_TEST_EQ(model::tensor_shape_matches(weight, {k_rows, k_cols}), valid);
            const std::array parts{model::QuantizedProjection::Part{&weight, k_rows}};
            const auto select = [&] { return model::QuantizedProjection::select(parts, k_cols, {}); };
            if (valid) {
                const auto projection = select();
                SEPPIA_TEST_CHECK(projection && projection->raw_bytes == codes.size());
            } else {
                require_invalid(name, select);
            }
        }
    }
}

inline void check_overlays(const fs::path& dir) {
    constexpr std::string_view name = "model.layers.0.self_attn.o_proj.weight";
    const auto base = dir / "base.safetensors";
    const std::vector<std::uint16_t> dense(96 * 64, 0x3f80);
    const auto write = [&](const fs::path& path, std::string key, std::uint16_t value) {
        const std::vector<std::uint16_t> values(17 * 64, value);
        const std::array<safetensors::WriteTensor, 1> tensors{{
            {key, Storage::bf16, {17, 64}, std::as_bytes(std::span(values))},
        }};
        safetensors::write_file(path, tensors);
    };
    const std::array<safetensors::WriteTensor, 1> payload{{
        {std::string(name), Storage::bf16, {96, 64}, std::as_bytes(std::span(dense))},
    }};
    safetensors::write_file(base, payload);
    const auto extra = dir / "extra.safetensors";
    const auto first = dir / "first.safetensors";
    const auto second = dir / "second.safetensors";
    write(extra, "model.layers.1.self_attn.o_proj.weight", 0x4060);
    write(first, std::string(name), 0x4000);
    write(second, std::string(name), 0x4040);
    const auto* family = models::find_family(models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(family && family->probe_footprint);
    models::FootprintProbeInput input{};
    input.model_path = base;
    input.config = family->default_config();
    input.profile.precision.dense = weights::DenseFormat::bf16;
    const auto probe = [&] { return family->probe_footprint(input); };
    SEPPIA_TEST_EQ(probe().static_dense_bytes, 96u * 64 * 2);
    input.extra_weights = {extra};
    SEPPIA_TEST_EQ(probe().static_dense_bytes, 96u * 64 * 2 + 9 * 256);
    input.extra_weights = {extra, extra, base};
    SEPPIA_TEST_EQ(probe().static_dense_bytes, 96u * 64 * 2 + 9 * 256);
    input.extra_weights = {first};
    require_invalid("duplicate tensor", probe);
    for (const bool reverse : {false, true}) {
        const std::array overlays = reverse ? std::array{second, first} : std::array{first, second};
        const checkpoint::Bundle selected(base, overlays, {.allow_override = true});
        SEPPIA_TEST_EQ(selected.size(), 1u);
        SEPPIA_TEST_EQ(selected.require(name).shape, (Shape{17, 64}));
        const auto actual = selected.read_f32(name);
        SEPPIA_TEST_EQ(actual.size(), 17u * 64);
        for (const auto value : actual) SEPPIA_TEST_EQ(value, reverse ? 2.f : 3.f);
    }
}

inline void check() {
    TempDir tmp("seppia_owner_shapes");
    check_scaled_fp8(tmp.child("scaled.safetensors"));
    check_fp8_dispatch(tmp.child("dispatch.safetensors"));
    check_packed_nvfp4(tmp.child("packed.safetensors"));
    check_gguf(tmp.path());
    check_overlays(tmp.path());
}

}  // namespace seppia::test::owner_shapes
