#pragma once

#include "core/checkpoint.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "lora/lora.h"
#include "owner_shapes.h"
#include "models/common/registry.h"
#include "models/qwen35/adapters.h"
#include "models/qwen4/adapters.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace seppia::test::owner_qwen_adapters {

inline void check_alias_axes(const models::DetectedModel& model, bool fused,
                             std::span<const safetensors::WriteTensor> alpha) {
    TempDir tmp("seppia_owner_qwen_axes");
    const auto adapter = tmp.child("alpha.safetensors");
    safetensors::write_file(adapter, alpha);
    models::FootprintProbeInput input{};
    input.model_path = tmp.child(fused ? "source.gguf" : "source.safetensors");
    input.config = model.config;
    input.profile.precision.dense = weights::DenseFormat::bf16;
    input.loras.emplace_back(adapter, 1.f);
    const auto* family = models::find_family(model.family);
    SEPPIA_TEST_CHECK(family && family->probe_footprint);
    const auto probe = [&] { return family->probe_footprint(input); };
    const std::string target = fused ? "blk.0.ssm_beta_alpha.weight"
                                     : "layers.0.linear_attn.in_proj_a.weight";
    for (bool transposed : {false, true}) {
        if (fused) {
            GgufWriter source;
            source.header(1, 1);
            source.kv_str("general.architecture", "qwen4exp");
            const auto shape = transposed ? std::array<uint64_t, 2>{64, 2048}
                                          : std::array<uint64_t, 2>{2048, 64};
            const std::vector<std::byte> codes(64 * 2048 / 32 * 34, std::byte{0x3a});
            source.add_tensor(target, shape, GgufWriter::k_ggml_q8_0, codes);
            source.emit_tensors();
            source.write_to(input.model_path);
        } else {
            using Shape = std::vector<std::int64_t>;
            const auto shape = transposed ? Shape{2048, 32} : Shape{32, 2048};
            const std::vector<std::uint16_t> codes(32 * 2048, 0x3e00);
            const std::array<safetensors::WriteTensor, 1> source{{
                {target, weights::Storage::bf16, shape, std::as_bytes(std::span(codes))},
            }};
            safetensors::write_file(input.model_path, source);
        }
        if (transposed) {
            owner_shapes::require_invalid("weight shape mismatch for " + target, probe);
        } else {
            SEPPIA_TEST_EQ(probe().static_dense_bytes, (fused ? 64u : 32u) * 2048 * 2);
        }
    }
}

inline void check(const std::filesystem::path& path, const models::DetectedModel& model) {
    TempDir tmp("seppia_owner_qwen");
    const auto adapter = tmp.child("adapter.safetensors");
    const bool fused = model.family == models::ArchFamily::qwen4;
    SEPPIA_TEST_CHECK(fused || model.family == models::ArchFamily::qwen35);
    const checkpoint::Bundle bundle(path);
    const auto* family = models::find_family(model.family);
    SEPPIA_TEST_CHECK(family && family->probe_footprint);
    const std::string hf = "model.language_model.layers.0.linear_attn.";
    const std::string gate = fused ? "blk.0.attn_qkv_gate.weight" : hf + "in_proj_z.weight";
    const std::string alpha = fused ? "blk.0.ssm_beta_alpha.weight" : hf + "in_proj_a.weight";
    using Shape = std::vector<std::int64_t>;
    SEPPIA_TEST_EQ(bundle.require(gate).shape, (fused ? Shape{2048, 12288} : Shape{4096, 2048}));
    SEPPIA_TEST_EQ(bundle.require(alpha).shape, (fused ? Shape{2048, 64} : Shape{32, 2048}));
    const std::string a_key = fused ? "layers.0.linear_attn.in_proj_z" : "blk.0.attn_gate";
    const std::string b_key = fused ? "layers.0.linear_attn.in_proj_a" : "blk.0.ssm_alpha";
    const std::vector<float> left(3 * 2048, 0.125f);
    const std::vector<float> z(4096 * 3, 0.25f);
    const std::vector<float> a(32 * 3, 0.5f);
    using Storage = weights::Storage;
    const std::array<safetensors::WriteTensor, 4> tensors{{
        {a_key + ".lora_A.weight", Storage::f32, {3, 2048}, std::as_bytes(std::span(left))},
        {a_key + ".lora_B.weight", Storage::f32, {4096, 3}, std::as_bytes(std::span(z))},
        {b_key + ".lora_A.weight", Storage::f32, {3, 2048}, std::as_bytes(std::span(left))},
        {b_key + ".lora_B.weight", Storage::f32, {32, 3}, std::as_bytes(std::span(a))},
    }};
    check_alias_axes(model, fused, std::span(tensors).last(2));
    safetensors::write_file(adapter, tensors);
    models::FootprintProbeInput input{};
    input.model_path = path;
    input.config = model.config;
    input.profile.precision.dense = weights::DenseFormat::bf16;
    input.loras.emplace_back(adapter, 1.f);
    const auto stack = fused ? models::qwen4::open_adapters(bundle, model.config, input.loras, false)
                             : models::qwen35::open_adapters(bundle, model.config, input.loras, false);
    const auto verify = [&](const std::string& target, int rows, int offset) {
        const auto host = lora::read_host(stack, lora::Apply::fold, target);
        SEPPIA_TEST_EQ(host.items.size(), 1u);
        SEPPIA_TEST_EQ(host.items.front().out_rows, rows);
        SEPPIA_TEST_EQ(host.items.front().row_offset, offset);
        SEPPIA_TEST_EQ(host.storage.size(), (2048u + rows) * 8 * 2);
    };
    verify(gate, 4096, fused ? 8192 : 0);
    verify(alpha, 32, fused ? 32 : 0);
    const auto layout = lora::factor_layout(stack);
    SEPPIA_TEST_EQ(layout.resident_bytes, 0u);
    SEPPIA_TEST_EQ(layout.stage_bytes, (2048u + 4096) * 8 * 2);
    using F = weights::DenseFormat;
    using R = gpu::DenseRepackMode;
    // Independent source checks. Q4 gate is Q5_K packed to 16x32 tiles (384),
    // alpha is Q8_0 (544). Q35 z is E4M3, promoted from scalar to row scales.
    SEPPIA_TEST_EQ(bundle.require(gate).storage, fused ? Storage::q5_k : Storage::fp8_e4m3);
    SEPPIA_TEST_EQ(bundle.require(alpha).storage, fused ? Storage::q8_0 : Storage::bf16);
    const auto before = fused ? (12288u / 16 * 64 * 384 + 64u / 16 * 64 * 544)
                              : (4096u * (2048 + 4) + 32u * 2048 * 2);
    for (const auto req : {F::bf16, F::int8, F::fp8}) {
        for (const bool repack : {false, true}) {
            input.profile.precision.dense = req;
            input.facts.has_fp8 = repack;
            input.dense_repack = repack ? R::fp8 : R::auto_pick;
            input.loras.front().second = 0.f;
            const auto off = family->probe_footprint(input);
            input.loras.front().second = 1.f;
            const auto on = family->probe_footprint(input);
            const auto after = fused
                ? ((repack ? 12288u * (2048 + 4) : 12288u * 2048 / 32 * 34) + 64u * 2048 * 2)
                : ((req == F::bf16 ? 4096u * 2048 * 2 : 4096u * (2048 + 4)) + 32u * 2048 * 2);
            SEPPIA_TEST_CHECK(on.static_dense_bytes >= off.static_dense_bytes);
            SEPPIA_TEST_EQ(on.static_dense_bytes - off.static_dense_bytes, after - before);
            SEPPIA_TEST_EQ(off.lora_stage_bytes, 0u);
            SEPPIA_TEST_EQ(on.lora_stage_bytes, (2048u + 4096) * 8 * 2);
        }
    }
}

}  // namespace seppia::test::owner_qwen_adapters
