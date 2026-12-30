#include "models/muse_glimmer/names.h"

#include "models/common/schema.h"
#include "weights/bundle.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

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

    if (models::parse_layer_index_prefix(key, "model.language_model.layers.", layer_idx, rest)) {
        effective_layout = layout_override.value_or(HfNormLayout::canonical);
        matched_layer = true;
    } else if (models::parse_layer_index_prefix(key, "model.layers.", layer_idx, rest)) {
        effective_layout = layout_override.value_or(HfNormLayout::legacy);
        matched_layer = true;
    } else if (models::parse_layer_index_prefix(key, "blk.", layer_idx, rest)) {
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

WeightNames::WeightNames(const weights::checkpoint::Bundle& bundle, const ArchParams& arch)
    : gguf(bundle.container() == weights::Container::gguf) {
    if (!gguf) {
        const auto all_names = bundle.names();
        keys_ = build_safetensors_key_map(all_names, arch);
        has_vision = std::ranges::any_of(all_names, is_vision_key);
    }
    for (int l = 0; l < arch.num_layers; ++l) {
        const std::array<std::string, 4> qkvg_names{
            layer(l, "self_attn.q_proj.weight", "attn_q.weight"),
            layer(l, "self_attn.k_proj.weight", "attn_k.weight"),
            layer(l, "self_attn.v_proj.weight", "attn_v.weight"),
            layer(l, "self_attn.gate_proj.weight", "attn_gate.weight"),
        };
        if (!models::can_fuse_dense_parts(bundle, qkvg_names, false)) fuse_qkvg = false;
        const std::array<std::string, 2> gu_names{
            layer(l, "mlp.gate_proj.weight", "ffn_gate.weight"),
            layer(l, "mlp.up_proj.weight", "ffn_up.weight"),
        };
        if (!models::can_fuse_dense_parts(bundle, gu_names, true)) fuse_gate_up = false;
    }
}

std::string WeightNames::resolve(std::string_view hf, std::string_view gguf_name) const {
    if (gguf) return std::string(gguf_name);
    if (const auto it = keys_.find(std::string(gguf_name)); it != keys_.end()) return it->second;
    if (const auto it = keys_.find(std::string(hf)); it != keys_.end()) return it->second;
    return std::string(hf);
}

std::string WeightNames::layer(int index, std::string_view hf_suffix,
                               std::string_view gguf_suffix) const {
    return resolve("model.language_model.layers." + std::to_string(index) + "." +
                       std::string(hf_suffix),
                   gguf_block_key(index, gguf_suffix));
}

lora::Stack open_adapters(const ArchParams& arch, const WeightNames& names,
                          std::span<const lora::File> files) {
    std::vector<lora::Linear> linears;
    const int h = arch.hidden;
    const int q = arch.q_dim();
    const int kv = arch.kv_dim();
    const int inter = arch.inter_size;
    linears.reserve(static_cast<std::size_t>(arch.num_layers) * 8u + 2u);
    lora::AliasTable aliases{};
    const std::string embed_key =
        names.resolve("model.language_model.embed_tokens.weight", "token_embd.weight");
    const std::string head_key = names.resolve("lm_head.weight", "output.weight");
    aliases.globals = {
        {"embed_tokens", embed_key, 0, false},
        {"token_embd", embed_key, 0, false},
        {"lm_head", head_key, 0, false},
        {"output", head_key, 0, false},
    };
    linears.push_back({embed_key, arch.vocab_size, h, arch.vocab_size, false, 0});
    linears.push_back({head_key, arch.vocab_size, h, arch.vocab_size, false, 0});
    auto add_layer_proj = [&](int l, std::string_view hf_stem, std::string_view gguf_stem, int rows,
                              int cols) {
        const std::string target = names.layer(l, std::string(hf_stem) + ".weight",
                                               std::string(gguf_stem) + ".weight");
        linears.push_back({target, rows, cols, rows, false, 0});
        const std::string lp = "layers." + std::to_string(l) + ".";
        const std::string gp = "blk." + std::to_string(l) + ".";
        aliases.exact_aliases[lp + std::string(hf_stem)] = lora::Alias{target, 0, false};
        aliases.exact_aliases[gp + std::string(gguf_stem)] = lora::Alias{target, 0, false};
    };
    for (int l = 0; l < arch.num_layers; ++l) {
        add_layer_proj(l, "self_attn.q_proj", "attn_q", q, h);
        add_layer_proj(l, "self_attn.k_proj", "attn_k", kv, h);
        add_layer_proj(l, "self_attn.v_proj", "attn_v", kv, h);
        add_layer_proj(l, "self_attn.gate_proj", "attn_gate", q, h);
        add_layer_proj(l, "self_attn.o_proj", "attn_output", h, q);
        add_layer_proj(l, "mlp.gate_proj", "ffn_gate", inter, h);
        add_layer_proj(l, "mlp.up_proj", "ffn_up", inter, h);
        add_layer_proj(l, "mlp.down_proj", "ffn_down", h, inter);
    }
    return lora::open(files, linears, &aliases);
}

}  // namespace seppia::models::muse_glimmer
