#include "models/muse_glimmer/names.h"

#include "models/common/nvfp4_reorder.h"
#include "models/common/weight_layout.h"

#include <charconv>
#include <stdexcept>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

bool parse_prefix_index(std::string_view key, std::string_view prefix, int& out_idx,
                        std::string_view& out_rest) noexcept {
    if (!key.starts_with(prefix)) return false;
    key.remove_prefix(prefix.size());
    const std::size_t dot = key.find('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    int value = -1;
    const auto [ptr, ec] = std::from_chars(key.data(), key.data() + dot, value);
    if (ec != std::errc{} || ptr != key.data() + dot || value < 0) return false;
    out_idx = value;
    out_rest = key.substr(dot + 1);
    return true;
}

struct TensorSuffix {
    std::string_view stem;
    std::string_view suffix;
    bool is_scale = false;
    bool is_input_scale = false;
};

std::optional<TensorSuffix> split_weight_suffix(std::string_view name) noexcept {
    constexpr std::string_view k_weight = ".weight";
    constexpr std::string_view k_scale = ".weight_scale";
    constexpr std::string_view k_scale_2 = ".weight_scale_2";
    constexpr std::string_view k_scale_inv = ".weight_scale_inv";
    constexpr std::string_view k_input_scale = ".input_scale";

    if (name.ends_with(k_weight)) {
        return TensorSuffix{name.substr(0, name.size() - k_weight.size()), k_weight, false, false};
    }
    if (name.ends_with(k_scale_2)) {
        return TensorSuffix{name.substr(0, name.size() - k_scale_2.size()), k_scale_2, true, false};
    }
    if (name.ends_with(k_scale_inv)) {
        return TensorSuffix{name.substr(0, name.size() - k_scale_inv.size()), k_scale_inv, true,
                            false};
    }
    if (name.ends_with(k_scale)) {
        return TensorSuffix{name.substr(0, name.size() - k_scale.size()), k_scale, true, false};
    }
    if (name.ends_with(k_input_scale)) {
        return TensorSuffix{name.substr(0, name.size() - k_input_scale.size()), k_input_scale, true,
                            true};
    }
    return std::nullopt;
}

std::optional<MappedKey> map_layer_rest(int layer_idx, std::string_view rest, HfNormLayout layout) {
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";

    if (rest == "input_layernorm.weight" || rest == "attn_norm.weight") {
        return MappedKey{
            .canonical = pfx + "attn_norm.weight",
            .layer_idx = layer_idx,
            .norm_role = NormRole::pre_attn,
        };
    }
    if (rest == "post_attn_norm.weight" || rest == "post_attention_norm.weight") {
        return MappedKey{
            .canonical = pfx + "post_attention_norm.weight",
            .layer_idx = layer_idx,
            .norm_role = NormRole::post_attn,
        };
    }
    if (rest == "pre_feedforward_layernorm.weight" || rest == "ffn_norm.weight") {
        return MappedKey{
            .canonical = pfx + "ffn_norm.weight",
            .layer_idx = layer_idx,
            .norm_role = NormRole::pre_ffn,
        };
    }
    if (rest == "post_feedforward_layernorm.weight" || rest == "post_ffn_norm.weight" ||
        rest == "post_ffw_norm.weight") {
        return MappedKey{
            .canonical = pfx + "post_ffw_norm.weight",
            .layer_idx = layer_idx,
            .norm_role = NormRole::post_ffn,
        };
    }
    if (rest == "post_attention_layernorm.weight") {
        if (layout == HfNormLayout::legacy) {
            return MappedKey{
                .canonical = pfx + "ffn_norm.weight",
                .layer_idx = layer_idx,
                .norm_role = NormRole::pre_ffn,
            };
        }
        return MappedKey{
            .canonical = pfx + "post_attention_norm.weight",
            .layer_idx = layer_idx,
            .norm_role = NormRole::post_attn,
        };
    }
    if (rest == "attn_q_norm.weight") {
        return MappedKey{
            .canonical = pfx + "attn_q_norm.weight",
            .layer_idx = layer_idx,
            .norm_role = NormRole::q_norm,
        };
    }
    if (rest == "attn_k_norm.weight") {
        return MappedKey{
            .canonical = pfx + "attn_k_norm.weight",
            .layer_idx = layer_idx,
            .norm_role = NormRole::k_norm,
        };
    }

    const auto split = split_weight_suffix(rest);
    if (!split.has_value()) return std::nullopt;

    std::string_view dst_stem;
    if (split->stem == "self_attn.q_proj" || split->stem == "attn_q") {
        dst_stem = "attn_q";
    } else if (split->stem == "self_attn.k_proj" || split->stem == "attn_k") {
        dst_stem = "attn_k";
    } else if (split->stem == "self_attn.v_proj" || split->stem == "attn_v") {
        dst_stem = "attn_v";
    } else if (split->stem == "self_attn.gate_proj" || split->stem == "attn_gate") {
        dst_stem = "attn_gate";
    } else if (split->stem == "self_attn.o_proj" || split->stem == "attn_output") {
        dst_stem = "attn_output";
    } else if (split->stem == "mlp.gate_proj" || split->stem == "ffn_gate") {
        dst_stem = "ffn_gate";
    } else if (split->stem == "mlp.up_proj" || split->stem == "ffn_up") {
        dst_stem = "ffn_up";
    } else if (split->stem == "mlp.down_proj" || split->stem == "ffn_down") {
        dst_stem = "ffn_down";
    } else {
        return std::nullopt;
    }

    return MappedKey{
        .canonical = pfx + std::string(dst_stem) + std::string(split->suffix),
        .layer_idx = layer_idx,
        .norm_role = NormRole::none,
        .is_scale = split->is_scale,
        .is_input_scale = split->is_input_scale,
    };
}

}  // namespace

bool is_ignored_key(std::string_view key) noexcept {
    return key.ends_with(".rotary_emb.inv_freq");
}

bool is_vision_key(std::string_view key) noexcept {
    return key.starts_with("model.vision_tower.") || key.starts_with("model.vision_adapter.") ||
           key.starts_with("model.vision_projection.") || key == "model.vision_projection" ||
           key.starts_with("v.") || key.starts_with("mm.");
}

HfNormLayout detect_hf_norm_layout(std::span<const std::string_view> keys) noexcept {
    bool has_canonical_prefix = false;
    bool has_legacy_prefix = false;
    for (const std::string_view key : keys) {
        if (key.find(".pre_feedforward_layernorm.") != std::string_view::npos ||
            key.find(".post_feedforward_layernorm.") != std::string_view::npos) {
            return HfNormLayout::canonical;
        }
        if (key.find(".post_attn_norm.") != std::string_view::npos ||
            key.find(".post_ffn_norm.") != std::string_view::npos) {
            return HfNormLayout::legacy;
        }
        if (key.starts_with("model.language_model.layers.")) has_canonical_prefix = true;
        if (key.starts_with("model.layers.")) has_legacy_prefix = true;
    }
    if (has_canonical_prefix) return HfNormLayout::canonical;
    if (has_legacy_prefix) return HfNormLayout::legacy;
    return HfNormLayout::canonical;
}

std::optional<MappedKey> map_key(std::string_view key, const ArchParams& params,
                                 std::optional<HfNormLayout> layout_override) {
    if (key.empty()) return std::nullopt;
    if (is_ignored_key(key)) {
        return MappedKey{.canonical = {}, .is_ignored = true};
    }

    if (is_vision_key(key)) {
        const auto split = split_weight_suffix(key);
        return MappedKey{
            .canonical = std::string(key),
            .layer_idx = -1,
            .norm_role = NormRole::none,
            .is_scale = split.has_value() && split->is_scale,
            .is_input_scale = split.has_value() && split->is_input_scale,
            .is_vision = true,
        };
    }

    if (key == "model.language_model.norm.weight" || key == "model.norm.weight" ||
        key == "output_norm.weight") {
        return MappedKey{
            .canonical = "output_norm.weight",
            .layer_idx = -1,
            .norm_role = NormRole::final_norm,
        };
    }

    if (const auto split = split_weight_suffix(key); split.has_value()) {
        if (split->stem == "model.language_model.embed_tokens" ||
            split->stem == "model.embed_tokens" || split->stem == "token_embd") {
            return MappedKey{
                .canonical = "token_embd" + std::string(split->suffix),
                .layer_idx = -1,
                .norm_role = NormRole::none,
                .is_scale = split->is_scale,
                .is_input_scale = split->is_input_scale,
            };
        }
        if (split->stem == "lm_head" || split->stem == "output") {
            return MappedKey{
                .canonical = "output" + std::string(split->suffix),
                .layer_idx = -1,
                .norm_role = NormRole::none,
                .is_scale = split->is_scale,
                .is_input_scale = split->is_input_scale,
            };
        }
    }

    int layer_idx = -1;
    std::string_view rest;
    HfNormLayout effective_layout = HfNormLayout::canonical;
    bool matched_layer = false;

    if (parse_prefix_index(key, "model.language_model.layers.", layer_idx, rest)) {
        effective_layout = layout_override.value_or(HfNormLayout::canonical);
        matched_layer = true;
    } else if (parse_prefix_index(key, "model.layers.", layer_idx, rest)) {
        effective_layout = layout_override.value_or(HfNormLayout::legacy);
        matched_layer = true;
    } else if (parse_prefix_index(key, "blk.", layer_idx, rest)) {
        effective_layout = HfNormLayout::canonical;
        matched_layer = true;
    }

    if (!matched_layer) return std::nullopt;
    if (layer_idx < 0 || (params.num_layers > 0 && layer_idx >= params.num_layers)) {
        throw std::invalid_argument("muse_glimmer: layer index out of range in key '" +
                                    std::string(key) + "'");
    }
    return map_layer_rest(layer_idx, rest, effective_layout);
}

std::unordered_map<std::string, std::string> build_safetensors_key_map(
    std::span<const std::string_view> keys, const ArchParams& params) {
    const HfNormLayout layout = detect_hf_norm_layout(keys);
    std::unordered_map<std::string, std::string> out;
    out.reserve(keys.size());
    for (const std::string_view key : keys) {
        const auto mapped = map_key(key, params, layout);
        if (!mapped.has_value() || mapped->is_ignored) continue;
        const auto [it, inserted] = out.emplace(mapped->canonical, std::string(key));
        if (!inserted) {
            throw std::invalid_argument("muse_glimmer: duplicate mapped tensor key '" +
                                        mapped->canonical + "' from '" + it->second + "' and '" +
                                        std::string(key) + "'");
        }
    }
    return out;
}

std::string gguf_block_key(int layer_idx, std::string_view suffix) {
    return "blk." + std::to_string(layer_idx) + "." + std::string(suffix);
}

bool can_fuse_parts(const checkpoint::Bundle& bundle, std::span<const std::string> names,
                    bool check_input_scale) {
    if (names.size() < 2) return false;
    auto strip_stem = [](std::string_view n) noexcept -> std::string_view {
        return n.ends_with(".weight") ? n.substr(0, n.size() - 7u) : n;
    };
    const bool is_gguf = bundle.container() == weights::Container::gguf;
    if (!is_gguf) {
        const auto m0 = model::detect_modelopt_nvfp4(bundle, strip_stem(names[0]));
        if (m0.has_value()) {
            const float s2_0 = model::read_scalar_f32(bundle, m0->weight_scale_2);
            const bool has_in0 = !m0->input_scale.empty();
            const float in0 = has_in0 ? model::read_scalar_f32(bundle, m0->input_scale) : 0.0f;
            for (std::size_t i = 1; i < names.size(); ++i) {
                const auto mi = model::detect_modelopt_nvfp4(bundle, strip_stem(names[i]));
                if (!mi.has_value()) return false;
                if (model::read_scalar_f32(bundle, mi->weight_scale_2) != s2_0) return false;
                if (check_input_scale) {
                    const bool has_ini = !mi->input_scale.empty();
                    if (has_ini != has_in0) return false;
                    if (has_ini && model::read_scalar_f32(bundle, mi->input_scale) != in0) {
                        return false;
                    }
                }
            }
            return true;
        }
        const auto c0 = model::detect_ct_nvfp4(bundle, strip_stem(names[0]));
        if (c0.has_value()) {
            const float g0 = model::read_scalar_f32(bundle, c0->weight_global_scale);
            for (std::size_t i = 1; i < names.size(); ++i) {
                const auto ci = model::detect_ct_nvfp4(bundle, strip_stem(names[i]));
                if (!ci.has_value()) return false;
                if (model::read_scalar_f32(bundle, ci->weight_global_scale) != g0) return false;
            }
            return true;
        }
    }
    const checkpoint::TensorInfo* t0 = bundle.find(names[0]);
    if (t0 == nullptr) return false;
    for (std::size_t i = 1; i < names.size(); ++i) {
        const checkpoint::TensorInfo* ti = bundle.find(names[i]);
        if (ti == nullptr || ti->storage != t0->storage) return false;
    }
    if (t0->storage == weights::Storage::nvfp4_ggml) {
        const float g0 = model::read_gguf_nvfp4_dense_scale(bundle, names[0]);
        for (std::size_t i = 1; i < names.size(); ++i) {
            if (model::read_gguf_nvfp4_dense_scale(bundle, names[i]) != g0) return false;
        }
    }
    return true;
}

}  // namespace seppia::models::muse_glimmer
