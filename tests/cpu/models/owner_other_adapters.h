#pragma once

#include "core/checkpoint.h"
#include "core/safetensors.h"
#include "models/common/registry.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test::owner_other_adapters {

struct Projection {
    std::string_view slot;
    std::string_view payload;
    std::string_view alias;
    int rows;
    int cols;
    std::vector<std::int64_t> shape;
};

const auto k_targets = std::to_array<Projection>({
    {"mistral5_mxfp4", "layers.0.attention.wq.weight", "blk.0.attn_q", 3072, 3072, {3072, 3072}},
    {"mistral5_q4kxl", "blk.0.attn_q.weight", "blk.0.attn_q", 3072, 3072, {3072, 3072, 1, 1}},
    {"deepseek_checkpoint", "blk.0.attn_q_a.weight", "layers.0.self_attn.q_a_proj",
     1280, 5120, {5120, 1280}},
    {"muse_glimmer_checkpoint", "blk.0.attn_output.weight", "layers.0.o_proj",
     6656, 4096, {4096, 6656}},
});

inline void check(const Projection& target, const std::filesystem::path& path,
                  const models::DetectedModel& model) {
    TempDir tmp("seppia_owner_adapter");
    const auto adapter = tmp.child("adapter.safetensors");
    const std::string key(target.alias);
    const checkpoint::Bundle bundle(path);
    SEPPIA_TEST_EQ(bundle.require(target.payload).shape, target.shape);
    const std::vector<float> left(3 * target.cols, 0.125f);
    const std::vector<float> right(target.rows * 3, 0.25f);
    const std::array<safetensors::WriteTensor, 2> tensors{{
        {key + ".lora_A.weight", weights::Storage::f32, {3, target.cols},
         std::as_bytes(std::span(left))},
        {key + ".lora_B.weight", weights::Storage::f32, {target.rows, 3},
         std::as_bytes(std::span(right))},
    }};
    safetensors::write_file(adapter, tensors);
    const auto* family = models::find_family(model.family);
    SEPPIA_TEST_CHECK(family && family->probe_footprint);
    models::FootprintProbeInput input{};
    input.model_path = path;
    input.config = model.config;
    input.profile.precision.dense = weights::DenseFormat::bf16;
    input.loras.emplace_back(adapter, 1.f);
    const auto expected = static_cast<std::size_t>(target.rows + target.cols) * 8 * 2;
    SEPPIA_TEST_EQ(family->probe_footprint(input).lora_stage_bytes, expected);
    input.loras.front().second = 0.f;
    SEPPIA_TEST_EQ(family->probe_footprint(input).lora_stage_bytes, 0u);
}

}  // namespace seppia::test::owner_other_adapters
