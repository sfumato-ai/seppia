#include "models/common/vision/probe.h"

#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "models/common/registry.h"
#include "models/common/vision/vit_merger_layout.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

namespace seppia::models::vision {
namespace {

constexpr std::array<std::string_view, 3> k_out_hidden_kv_keys = {
    "clip.vision.projection_dim",
    "clip.vision.out_hidden_size",
    "clip.projector.embedding_length",
};

constexpr std::array<std::string_view, 10> k_projector_2d_names = {
    "mm.2.weight",
    "mm.proj_out.weight",
    "model.visual.merger.linear_fc2.weight",
    "visual.merger.linear_fc2.weight",
    "model.vision_projection.weight",
    "vision_projection.weight",
    "vision_language_adapter.w_out.weight",
    "vision_language_projection.2.weight",
    "aligner.fc2.weight",
    "mm.model.mlp.2.weight",
};

constexpr std::array<std::string_view, 3> k_projector_1d_names = {
    "mm.2.bias",
    "model.visual.merger.linear_fc2.bias",
    "visual.merger.linear_fc2.bias",
};

constexpr std::array<std::string_view, 11> k_vision_tensor_prefixes = {
    "v.",
    "mm.",
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "vision_tower.",
    "vision_encoder.",
    "vision_language_adapter.",
    "vision_language_projection.",
    "model.vision_projection",
    "aligner.",
};

bool has_vision_markers(const weights::gguf::File& file) noexcept {
    if (file.kv_bool("clip.has_vision_encoder").value_or(false)) return true;
    if (const auto blocks = file.kv_i64("clip.vision.block_count"); blocks.has_value() && *blocks > 0) {
        return true;
    }
    for (const weights::gguf::TensorInfo& ti : file.tensors()) {
        for (const std::string_view pfx : k_vision_tensor_prefixes) {
            if (ti.name.starts_with(pfx)) return true;
        }
    }
    return false;
}

}  // namespace

vision_host::Layout probe_merger(const weights::checkpoint::Bundle& bundle, const FootprintProbeInput& in) {
    if (!has_merger(bundle, in.config.hidden)) return {};
    const weights::QuantFormat fmt = in.profile.precision.vision.value_or(
        in.facts.has_fp8 ? weights::QuantFormat::fp8 : weights::QuantFormat::int8);
    return plan_vision_weights(fmt).footprint();
}

int mmproj_out_hidden_size(const weights::gguf::File& file) noexcept {
    for (const std::string_view key : k_out_hidden_kv_keys) {
        if (const auto v = file.kv_i64(key);
            v.has_value() && *v > 0 && *v <= std::numeric_limits<int>::max()) {
            return static_cast<int>(*v);
        }
    }
    for (const std::string_view name : k_projector_2d_names) {
        if (const weights::gguf::TensorInfo* ti = file.find(name);
            ti != nullptr && ti->ne.size() == 2 && ti->ne[1] > 0 &&
            ti->ne[1] <= std::numeric_limits<int>::max()) {
            return static_cast<int>(ti->ne[1]);
        }
    }
    for (const std::string_view name : k_projector_1d_names) {
        if (const weights::gguf::TensorInfo* ti = file.find(name);
            ti != nullptr && ti->ne.size() == 1 && ti->ne[0] > 0 &&
            ti->ne[0] <= std::numeric_limits<int>::max()) {
            return static_cast<int>(ti->ne[0]);
        }
    }
    return 0;
}

bool is_compatible_mmproj(const weights::gguf::File& file, const ModelConfig& model_cfg) noexcept {
    if (!has_vision_markers(file)) return false;
    const int out_hidden = mmproj_out_hidden_size(file);
    if (out_hidden <= 0) return false;
    if (model_cfg.hidden > 0 && out_hidden != model_cfg.hidden) return false;
    return true;
}

std::optional<std::filesystem::path> find_compatible_mmproj(
    const std::filesystem::path& model_path, const ModelConfig& model_cfg) {
    if (model_path.empty()) return std::nullopt;
    const std::vector<std::filesystem::path> candidates =
        weights::checkpoint::discover_sidecar_ggufs(model_path, &weights::checkpoint::is_mmproj_gguf, true);
    for (const std::filesystem::path& cand : candidates) {
        try {
            const weights::gguf::File gf(cand);
            if (is_compatible_mmproj(gf, model_cfg)) return cand;
        } catch (...) {
        }
    }
    return std::nullopt;
}

}  // namespace seppia::models::vision
