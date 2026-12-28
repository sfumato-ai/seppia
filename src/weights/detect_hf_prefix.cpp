#include "weights/detect_hf_prefix.h"

#include "weights/exl3.h"
#include "weights/weight_layout.h"

#include <string_view>

namespace seppia::weights {
namespace {

constexpr std::string_view strip_weight_suffix(std::string_view name) noexcept {
    constexpr std::string_view k_suffix = ".weight";
    if (name.ends_with(k_suffix) && name.size() > k_suffix.size()) {
        return name.substr(0, name.size() - k_suffix.size());
    }
    return name;
}

}  // namespace

std::string detect_hf_prefix(const checkpoint::Bundle& bundle) {
    if (bundle.container() == Container::gguf) return {};
    const auto has = [&](std::string_view name) {
        return has_dense_weight(bundle, name) || has_exl3_module(bundle, strip_weight_suffix(name));
    };
    if (has("model.language_model.embed_tokens.weight") ||
        bundle.contains("model.language_model.layers.0.input_layernorm.weight")) {
        return "model.language_model.";
    }
    if (has("model.embed_tokens.weight") ||
        bundle.contains("model.layers.0.input_layernorm.weight")) {
        return "model.";
    }
    return {};
}

}  // namespace seppia::weights
