#include "models/common/schema.h"

#include "weights/bundle.h"

#include <charconv>
#include <stdexcept>
#include <utility>
#include <variant>

namespace seppia::models {

bool parse_layer_index_prefix(std::string_view key, std::string_view prefix, int& out_idx,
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

std::optional<WeightSuffixSplit> split_weight_suffix(std::string_view name) noexcept {
    constexpr std::string_view k_weight = ".weight";
    constexpr std::string_view k_scale = ".weight_scale";
    constexpr std::string_view k_scale_2 = ".weight_scale_2";
    constexpr std::string_view k_scale_inv = ".weight_scale_inv";
    constexpr std::string_view k_input_scale = ".input_scale";

    if (name.ends_with(k_weight)) {
        return WeightSuffixSplit{name.substr(0, name.size() - k_weight.size()), k_weight, false,
                                 false};
    }
    if (name.ends_with(k_scale_2)) {
        return WeightSuffixSplit{name.substr(0, name.size() - k_scale_2.size()), k_scale_2, true,
                                 false};
    }
    if (name.ends_with(k_scale_inv)) {
        return WeightSuffixSplit{name.substr(0, name.size() - k_scale_inv.size()), k_scale_inv,
                                 true, false};
    }
    if (name.ends_with(k_scale)) {
        return WeightSuffixSplit{name.substr(0, name.size() - k_scale.size()), k_scale, true,
                                 false};
    }
    if (name.ends_with(k_input_scale)) {
        return WeightSuffixSplit{name.substr(0, name.size() - k_input_scale.size()), k_input_scale,
                                 true, true};
    }
    return std::nullopt;
}

bool can_fuse_dense_parts(const weights::checkpoint::Bundle& bundle,
                          std::span<const std::string> names, bool check_input_scale) {
    if (names.size() < 2) return false;
    auto strip_stem = [](std::string_view n) noexcept -> std::string_view {
        return n.ends_with(".weight") ? n.substr(0, n.size() - 7u) : n;
    };
    const bool is_gguf = bundle.container() == weights::Container::gguf;
    if (!is_gguf) {
        const auto m0 = weights::probe_modelopt_nvfp4(bundle, strip_stem(names[0]));
        if (m0.has_value()) {
            const float s2_0 = weights::read_scalar_f32(bundle, m0->weight_global_scale);
            const bool has_in0 = !m0->input_scale.empty();
            const float in0 = has_in0 ? weights::read_scalar_f32(bundle, m0->input_scale) : 0.0f;
            for (std::size_t i = 1; i < names.size(); ++i) {
                const auto mi = weights::probe_modelopt_nvfp4(bundle, strip_stem(names[i]));
                if (!mi.has_value()) return false;
                if (weights::read_scalar_f32(bundle, mi->weight_global_scale) != s2_0) return false;
                if (check_input_scale) {
                    const bool has_ini = !mi->input_scale.empty();
                    if (has_ini != has_in0) return false;
                    if (has_ini && weights::read_scalar_f32(bundle, mi->input_scale) != in0) {
                        return false;
                    }
                }
            }
            return true;
        }
        const auto c0 = weights::probe_ct_nvfp4(bundle, strip_stem(names[0]));
        if (c0.has_value()) {
            const float g0 = weights::read_scalar_f32(bundle, c0->weight_global_scale);
            for (std::size_t i = 1; i < names.size(); ++i) {
                const auto ci = weights::probe_ct_nvfp4(bundle, strip_stem(names[i]));
                if (!ci.has_value()) return false;
                if (weights::read_scalar_f32(bundle, ci->weight_global_scale) != g0) return false;
            }
            return true;
        }
    }
    const weights::checkpoint::TensorInfo* t0 = bundle.find(names[0]);
    if (t0 == nullptr) return false;
    for (std::size_t i = 1; i < names.size(); ++i) {
        const weights::checkpoint::TensorInfo* ti = bundle.find(names[i]);
        if (ti == nullptr || ti->storage != t0->storage) return false;
    }
    if (t0->storage == weights::Storage::nvfp4_ggml) {
        const float g0 = weights::read_gguf_nvfp4_dense_scale(bundle, names[0]);
        for (std::size_t i = 1; i < names.size(); ++i) {
            if (weights::read_gguf_nvfp4_dense_scale(bundle, names[i]) != g0) return false;
        }
    }
    return true;
}

void append_lora_alias_pairs(lora::AliasTable& table, std::span<const AliasPairSpec> specs) {
    table.layer_rules.reserve(table.layer_rules.size() + specs.size() * 2u);
    for (const AliasPairSpec& sp : specs) {
        const bool fuse = !sp.fused_gguf.empty();
        for (const std::string_view alias : {sp.gguf_alias, sp.hf_alias}) {
            table.layer_rules.push_back(lora::LayerAliasRule{
                .alias = std::string(alias),
                .gguf_name = std::string(sp.gguf_leaf),
                .hf_name = std::string(sp.hf_leaf),
                .fused_name = std::string(sp.fused_gguf),
                .fused_row_offset = sp.fused_row_offset,
                .fuse_on_gguf = fuse,
                .fuse_on_hf = false,
                .layer_mask_bit = sp.layer_mask_bit,
            });
        }
    }
}

void append_lora_expert_aliases(lora::AliasTable& table, std::span<const ExpertAliasSpec> specs) {
    table.layer_rules.reserve(table.layer_rules.size() + specs.size());
    for (const ExpertAliasSpec& sp : specs) {
        table.layer_rules.push_back(lora::LayerAliasRule{
            .alias = std::string(sp.alias),
            .gguf_name = std::string(sp.leaf),
            .hf_name = std::string(sp.leaf),
            .force_gguf_prefix = true,
        });
    }
}

void append_present_linear(std::vector<lora::Linear>& out,
                           const weights::checkpoint::Bundle& bundle, bool is_gguf,
                           std::string name, int rows, int cols) {
    if (bundle.contains(name) ||
        (!is_gguf && weights::probe_ct_nvfp4(bundle, lora::strip_weight_suffix(name)).has_value())) {
        out.push_back(lora::Linear{std::move(name), rows, cols});
    }
}

std::vector<std::uint8_t> parse_gguf_u8_flag_array(const weights::gguf::File& file,
                                                   std::string_view prefix,
                                                   std::string_view suffix, int expected_len,
                                                   std::string_view family_label) {
    const weights::gguf::Array* arr = file.kv_array(std::string(prefix) + std::string(suffix));
    if (arr == nullptr) return {};
    if (arr->size() != static_cast<std::size_t>(expected_len)) {
        throw std::invalid_argument(std::string(family_label) + ": gguf " + std::string(suffix) +
                                    " length mismatch");
    }
    std::vector<std::uint8_t> flags(static_cast<std::size_t>(expected_len), 0u);
    if (const auto* bv = std::get_if<std::vector<bool>>(&arr->data)) {
        for (int i = 0; i < expected_len; ++i) {
            flags[static_cast<std::size_t>(i)] = (*bv)[static_cast<std::size_t>(i)] ? 1u : 0u;
        }
        return flags;
    }
    if (const auto* u8v = std::get_if<std::vector<std::uint8_t>>(&arr->data)) {
        for (int i = 0; i < expected_len; ++i) {
            const std::uint8_t v = (*u8v)[static_cast<std::size_t>(i)];
            if (v > 1u) {
                throw std::invalid_argument(std::string(family_label) + ": gguf " +
                                            std::string(suffix) + " value out of range");
            }
            flags[static_cast<std::size_t>(i)] = v;
        }
        return flags;
    }
    if (const auto* u32v = std::get_if<std::vector<std::uint32_t>>(&arr->data)) {
        for (int i = 0; i < expected_len; ++i) {
            const std::uint32_t v = (*u32v)[static_cast<std::size_t>(i)];
            if (v > 1u) {
                throw std::invalid_argument(std::string(family_label) + ": gguf " +
                                            std::string(suffix) + " value out of range");
            }
            flags[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(v);
        }
        return flags;
    }
    throw std::invalid_argument(std::string(family_label) + ": unsupported gguf " +
                                std::string(suffix) + " element type");
}

}  // namespace seppia::models
