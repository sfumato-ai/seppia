#include "models/inkling2/names.h"
#include "core/check.h"
#include "core/checked.h"
#include "models/inkling2/prompt.h"
#include "weights/layout.h"
#include "weights/nvfp4_reorder.h"

#include <array>
#include <charconv>
#include <stdexcept>
#include <utility>

namespace seppia::models::inkling2 {
namespace {

using seppia::models::inkling2::is_full_layer;
using seppia::models::inkling2::is_loop_layer;

struct GlobalEntry {
    TensorRole role;
    std::string_view canonical;
    std::string_view safetensors;
    std::string_view gguf;
};

struct LayerEntry {
    TensorRole role;
    std::string_view canonical_suffix;
    std::string_view safetensors_suffix;
    std::string_view gguf_suffix;
};

inline constexpr auto k_global_entries = std::to_array<GlobalEntry>({
    {TensorRole::embed, "embed", "model.llm.embed.weight", "token_embd.weight"},
    {TensorRole::embed_norm, "embed_norm", "model.llm.embed_norm.weight", "token_embd_norm.weight"},
    {TensorRole::final_query, "final_query", "model.llm.attn_res.output_query",
     "output_res_query.weight"},
    {TensorRole::final_norm, "final_norm", "model.llm.norm.weight", "output_norm.weight"},
    {TensorRole::unembed, "unembed", "model.llm.unembed.weight", "output.weight"},
    {TensorRole::loop_cross_pass_queries, "loop.cross_pass_queries",
     "model.llm.middle_cycle_cross_pass_queries", {}},
    {TensorRole::loop_cross_pass_kv_queries, "loop.cross_pass_kv_queries",
     "model.llm.middle_cycle_cross_pass_kv_queries", {}},
});

inline constexpr auto k_layer_entries = std::to_array<LayerEntry>({
    {TensorRole::attn_norm, "attn_norm", "attn_norm.weight", "attn_norm.weight"},
    {TensorRole::q_input_norm, "q_input_norm", "q_input_norm.weight", "attn_q_inp_norm.weight"},
    {TensorRole::k_input_norm, "k_input_norm", "k_input_norm.weight", "attn_k_inp_norm.weight"},
    {TensorRole::v_input_norm, "v_input_norm", "v_input_norm.weight", "attn_v_inp_norm.weight"},
    {TensorRole::mlp_norm, "mlp_norm", "mlp_norm.weight", "ffn_norm.weight"},

    {TensorRole::attn_wproj, "attn.wproj", {}, "attn_qkv.weight"},
    {TensorRole::attn_wq, "attn.wq", "attn.wq_du.weight", "attn_q.weight"},
    {TensorRole::attn_wgate, "attn.wgate", "attn.gate_attn.weight", "attn_gate.weight"},
    {TensorRole::attn_wr, "attn.wr", "attn.wr_du.weight", "attn_rel.weight"},
    {TensorRole::attn_wsink, "attn.wsink", "attn.attn_sink_proj.weight", "attn_sink_proj.weight"},
    {TensorRole::attn_wk, "attn.wk", "attn.wk_dv.weight", "attn_k.weight"},
    {TensorRole::attn_wv, "attn.wv", "attn.wv_dv.weight", "attn_v.weight"},
    {TensorRole::attn_wk_dyn, "attn.wk_dyn", "attn.k_sconv.weight_proj", "attn_k_conv_proj.weight"},
    {TensorRole::attn_wv_dyn, "attn.wv_dyn", "attn.v_sconv.weight_proj", "attn_v_conv_proj.weight"},
    {TensorRole::attn_wo, "attn.wo", "attn.wo_ud.weight", "attn_output.weight"},

    {TensorRole::attn_q_scale, "attn.q_scale", "attn.q_l2_clip.scale", "attn_q_clip.weight"},
    {TensorRole::attn_r_scale, "attn.r_scale", "attn.rel_l2_clip.scale", "attn_rel_clip.weight"},
    {TensorRole::attn_rel_proj, "attn.rel_proj", "attn.rel_logits_proj.proj",
     "attn_rel_bias.weight"},
    {TensorRole::attn_k_sconv_static, "attn.k_sconv_static", "attn.k_sconv.static_w",
     "attn_k_conv.weight"},
    {TensorRole::attn_v_sconv_static, "attn.v_sconv_static", "attn.v_sconv.static_w",
     "attn_v_conv.weight"},
    {TensorRole::attn_k_sconv_weight, "attn.k_sconv_weight", "attn.k_sconv.weight",
     "attn_k_conv.weight"},
    {TensorRole::attn_v_sconv_weight, "attn.v_sconv_weight", "attn.v_sconv.weight",
     "attn_v_conv.weight"},
    {TensorRole::attn_sconv_weight, "attn_sconv", "attn_sconv.weight", "attn_post_conv.weight"},
    {TensorRole::mlp_sconv_weight, "mlp_sconv", "mlp_sconv.weight", "ffn_post_conv.weight"},

    {TensorRole::router_weight, "mlp.router.weight", "mlp.gate.weight", "ffn_gate_inp.weight"},
    {TensorRole::router_bias, "mlp.router.bias", "mlp.gate.bias", "exp_probs_b.bias"},
    {TensorRole::attn_res_query, "attn_res_query", {}, "attn_res_query.weight"},
    {TensorRole::mlp_res_query, "mlp_res_query", {}, "ffn_res_query.weight"},

    {TensorRole::loop_msg_query, "loop.msg_query", {}, "loop_msg_query.weight"},
    {TensorRole::loop_attn_down, "loop.attn.down", "controllers.attn.down_weight",
     "loop_q_ctrl_down.weight"},
    {TensorRole::loop_attn_forget, "loop.attn.forget", "controllers.attn.forget_weight",
     "loop_q_ctrl_forget.weight"},
    {TensorRole::loop_attn_gain, "loop.attn.gain", "controllers.attn.gain_weight",
     "loop_q_ctrl_gain.weight"},
    {TensorRole::loop_k_down, "loop.k.down", "controllers.k.down_weight",
     "loop_k_ctrl_down.weight"},
    {TensorRole::loop_k_forget, "loop.k.forget", "controllers.k.forget_weight",
     "loop_k_ctrl_forget.weight"},
    {TensorRole::loop_k_gain, "loop.k.gain", "controllers.k.gain_weight",
     "loop_k_ctrl_gain.weight"},
    {TensorRole::loop_v_down, "loop.v.down", "controllers.v.down_weight",
     "loop_v_ctrl_down.weight"},
    {TensorRole::loop_v_forget, "loop.v.forget", "controllers.v.forget_weight",
     "loop_v_ctrl_forget.weight"},
    {TensorRole::loop_v_gain, "loop.v.gain", "controllers.v.gain_weight",
     "loop_v_ctrl_gain.weight"},
    {TensorRole::loop_mlp_down, "loop.mlp.down", "controllers.mlp.down_weight",
     "loop_ffn_ctrl_down.weight"},
    {TensorRole::loop_mlp_forget, "loop.mlp.forget", "controllers.mlp.forget_weight",
     "loop_ffn_ctrl_forget.weight"},
    {TensorRole::loop_mlp_gain, "loop.mlp.gain", "controllers.mlp.gain_weight",
     "loop_ffn_ctrl_gain.weight"},

    {TensorRole::experts_w13, "mlp.experts.w13", "mlp.experts.w13_weight",
     "ffn_gate_up_exps.weight"},
    {TensorRole::experts_w13_scale, "mlp.experts.w13_scale", "mlp.experts.w13_weight_scale", {}},
    {TensorRole::experts_w13_amax, "mlp.experts.w13_amax", "mlp.experts.w13_weight_amax", {}},
    {TensorRole::experts_w13_outer_scale_denom, "mlp.experts.w13_outer_scale_denom",
     "mlp.experts.w13_weight_outer_scale_denominator", {}},
    {TensorRole::experts_w13_factor, "mlp.experts.w13_factor", {}, "ffn_gate_up_exps.scale"},
    {TensorRole::experts_w2, "mlp.experts.w2", "mlp.experts.w2_weight", "ffn_down_exps.weight"},
    {TensorRole::experts_w2_scale, "mlp.experts.w2_scale", "mlp.experts.w2_weight_scale", {}},
    {TensorRole::experts_w2_amax, "mlp.experts.w2_amax", "mlp.experts.w2_weight_amax", {}},
    {TensorRole::experts_w2_outer_scale_denom, "mlp.experts.w2_outer_scale_denom",
     "mlp.experts.w2_weight_outer_scale_denominator", {}},
    {TensorRole::experts_w2_factor, "mlp.experts.w2_factor", {}, "ffn_down_exps.scale"},
});

bool is_loop_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::loop_msg_query:
        case TensorRole::loop_attn_down:
        case TensorRole::loop_attn_forget:
        case TensorRole::loop_attn_gain:
        case TensorRole::loop_k_down:
        case TensorRole::loop_k_forget:
        case TensorRole::loop_k_gain:
        case TensorRole::loop_v_down:
        case TensorRole::loop_v_forget:
        case TensorRole::loop_v_gain:
        case TensorRole::loop_mlp_down:
        case TensorRole::loop_mlp_forget:
        case TensorRole::loop_mlp_gain:
            return true;
        default:
            return false;
    }
}

bool is_full_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::q_input_norm:
        case TensorRole::k_input_norm:
        case TensorRole::v_input_norm:
        case TensorRole::attn_wk_dyn:
        case TensorRole::attn_wv_dyn:
        case TensorRole::attn_k_sconv_static:
        case TensorRole::attn_v_sconv_static:
            return true;
        default:
            return false;
    }
}

bool is_sliding_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::attn_norm:
        case TensorRole::attn_k_sconv_weight:
        case TensorRole::attn_v_sconv_weight:
            return true;
        default:
            return false;
    }
}

bool is_valid_key(TensorRole role, int layer,
                  const ArchParams& arch) noexcept {
    if (!is_layer_role(role)) return layer == -1;
    if (layer < 0 || layer >= arch.layers) return false;
    if (role == TensorRole::attn_res_query && layer == 0) return false;
    if (is_loop_only_role(role) && !arch.is_loop_layer(layer)) return false;
    if (is_full_only_role(role) && !arch.is_full_layer(layer)) return false;
    if (is_sliding_only_role(role) && arch.is_full_layer(layer)) return false;
    return true;
}

bool is_valid_key(TensorRole role, int layer) noexcept {
    return is_valid_key(role, layer, ArchParams::production());
}

void require_valid_key(TensorRole role, int layer,
                       const ArchParams& arch) {
    if (!is_valid_key(role, layer, arch)) {
        throw std::invalid_argument("name_map: invalid layer " + std::to_string(layer) + " for role");
    }
}

const GlobalEntry& find_global(TensorRole role) {
    for (const auto& entry : k_global_entries) {
        if (entry.role == role) return entry;
    }
    throw std::invalid_argument("name_map: unknown global role");
}

const LayerEntry& find_layer(TensorRole role) {
    for (const auto& entry : k_layer_entries) {
        if (entry.role == role) return entry;
    }
    throw std::invalid_argument("name_map: unknown layer role");
}

std::optional<int> parse_non_negative_int(std::string_view text) noexcept {
    if (text.empty()) return std::nullopt;
    int value = 0;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end || value < 0) return std::nullopt;
    return value;
}

std::optional<std::pair<int, std::string_view>> split_layer_prefix(
    std::string_view name, std::string_view prefix) noexcept {
    if (!name.starts_with(prefix)) return std::nullopt;
    const std::string_view rest = name.substr(prefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return std::nullopt;
    const std::optional<int> layer = parse_non_negative_int(rest.substr(0, dot));
    if (!layer || *layer >= seppia::models::inkling2::k_layers) return std::nullopt;
    return std::pair{*layer, rest.substr(dot + 1)};
}

std::optional<GptqPart> parse_gptq_part(std::string_view part) noexcept {
    if (part == "qweight") return GptqPart::qweight;
    if (part == "scales") return GptqPart::scales;
    if (part == "qzeros") return GptqPart::qzeros;
    return std::nullopt;
}

}  // namespace

void validate_gguf_arch(std::string_view arch) {
    if (arch == k_gguf_arch) return;
    if (arch == k_legacy_gguf_arch) {
        throw std::runtime_error(
            "legacy 'inkling2' GGUF architecture is unsupported; re-export with arch 'inkling2_loop'");
    }
    throw std::runtime_error("unsupported GGUF architecture '" + std::string(arch) +
                             "'; expected 'inkling2_loop'");
}

std::string canonical_name(TensorRole role, int layer,
                           const ArchParams& arch) {
    require_valid_key(role, layer, arch);
    if (!is_layer_role(role)) return std::string(find_global(role).canonical);
    return "layers." + std::to_string(layer) + "." + std::string(find_layer(role).canonical_suffix);
}

std::string canonical_name(TensorRole role, int layer) {
    return canonical_name(role, layer, ArchParams::production());
}

std::string safetensors_name(TensorRole role, int layer,
                             const ArchParams& arch) {
    require_valid_key(role, layer, arch);
    if (!is_layer_role(role)) return std::string(find_global(role).safetensors);
    if (role == TensorRole::attn_res_query) {
        return "model.llm.attn_res.attn_queries." + std::to_string(layer - 1);
    }
    if (role == TensorRole::mlp_res_query) {
        return "model.llm.attn_res.mlp_queries." + std::to_string(layer);
    }
    const std::string_view suffix = find_layer(role).safetensors_suffix;
    if (suffix.empty()) {
        throw std::invalid_argument("name_map: role has no Safetensors tensor name");
    }
    return "model.llm.layers." + std::to_string(layer) + "." + std::string(suffix);
}

std::string safetensors_name(TensorRole role, int layer) {
    return safetensors_name(role, layer, ArchParams::production());
}

std::string gguf_name(TensorRole role, int layer,
                      const ArchParams& arch) {
    require_valid_key(role, layer, arch);
    if (!is_layer_role(role)) {
        const std::string_view name = find_global(role).gguf;
        if (name.empty()) {
            throw std::invalid_argument("name_map: role has no GGUF tensor name");
        }
        return std::string(name);
    }
    const std::string_view suffix = find_layer(role).gguf_suffix;
    if (suffix.empty()) {
        throw std::invalid_argument("name_map: role has no GGUF tensor name");
    }
    return "blk." + std::to_string(layer) + "." + std::string(suffix);
}

std::string gguf_name(TensorRole role, int layer) {
    return gguf_name(role, layer, ArchParams::production());
}

std::string gguf_scale_name(std::string_view tensor_name) {
    if (tensor_name.empty()) {
        throw std::invalid_argument("name_map: empty GGUF tensor name for scale");
    }
    constexpr std::string_view k_weight_suffix = ".weight";
    if (tensor_name.size() > k_weight_suffix.size() && tensor_name.ends_with(k_weight_suffix)) {
        tensor_name.remove_suffix(k_weight_suffix.size());
    }
    return std::string(tensor_name) + ".scale";
}

GptqNames gptq_names(TensorRole role, int layer,
                     const ArchParams& arch) {
    std::string base;
    if (role == TensorRole::unembed) {
        if (layer != -1) throw std::invalid_argument("name_map: unembed GPTQ role takes layer = -1");
        base = "unembed";
    } else if (role == TensorRole::attn_wproj || role == TensorRole::attn_wo) {
        require_valid_key(role, layer, arch);
        base = "layers." + std::to_string(layer) +
               (role == TensorRole::attn_wproj ? ".attn.wproj" : ".attn.wo");
    } else {
        throw std::invalid_argument("name_map: role does not support GPTQ override");
    }
    return GptqNames{base + ".qweight", base + ".scales", base + ".qzeros"};
}

GptqNames gptq_names(TensorRole role, int layer) {
    return gptq_names(role, layer, ArchParams::production());
}

std::optional<TensorKey> parse_canonical(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (entry.canonical == name) return TensorKey{entry.role, -1};
    }
    const auto split = split_layer_prefix(name, "layers.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (entry.canonical_suffix == split->second && is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<TensorKey> parse_safetensors(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (entry.safetensors == name) return TensorKey{entry.role, -1};
    }
    constexpr std::string_view k_attn_res_prefix = "model.llm.attn_res.attn_queries.";
    if (name.starts_with(k_attn_res_prefix)) {
        const auto idx = parse_non_negative_int(name.substr(k_attn_res_prefix.size()));
        if (idx && *idx + 1 < seppia::models::inkling2::k_layers) {
            return TensorKey{TensorRole::attn_res_query, *idx + 1};
        }
        return std::nullopt;
    }
    constexpr std::string_view k_mlp_res_prefix = "model.llm.attn_res.mlp_queries.";
    if (name.starts_with(k_mlp_res_prefix)) {
        const auto idx = parse_non_negative_int(name.substr(k_mlp_res_prefix.size()));
        if (idx && *idx < seppia::models::inkling2::k_layers) {
            return TensorKey{TensorRole::mlp_res_query, *idx};
        }
        return std::nullopt;
    }
    const auto split = split_layer_prefix(name, "model.llm.layers.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (!entry.safetensors_suffix.empty() && entry.safetensors_suffix == split->second &&
            is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<TensorKey> parse_gguf(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (!entry.gguf.empty() && entry.gguf == name) return TensorKey{entry.role, -1};
    }
    const auto split = split_layer_prefix(name, "blk.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (!entry.gguf_suffix.empty() && entry.gguf_suffix == split->second &&
            is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<GptqKey> parse_gptq(std::string_view name) {
    constexpr std::string_view k_unembed_prefix = "unembed.";
    if (name.starts_with(k_unembed_prefix)) {
        const auto part = parse_gptq_part(name.substr(k_unembed_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::unembed, -1, *part};
    }
    const auto split = split_layer_prefix(name, "layers.");
    if (!split) return std::nullopt;
    constexpr std::string_view k_wproj_prefix = "attn.wproj.";
    if (split->second.starts_with(k_wproj_prefix)) {
        const auto part = parse_gptq_part(split->second.substr(k_wproj_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::attn_wproj, split->first, *part};
    }
    constexpr std::string_view k_wo_prefix = "attn.wo.";
    if (split->second.starts_with(k_wo_prefix)) {
        const auto part = parse_gptq_part(split->second.substr(k_wo_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::attn_wo, split->first, *part};
    }
    return std::nullopt;
}

std::optional<std::string> safetensors_to_canonical(std::string_view name) {
    const auto key = parse_safetensors(name);
    if (!key) return std::nullopt;
    return canonical_name(key->role, key->layer);
}

std::optional<std::string> gguf_to_canonical(std::string_view name) {
    const auto key = parse_gguf(name);
    if (!key) return std::nullopt;
    return canonical_name(key->role, key->layer);
}

std::optional<std::string> canonical_to_safetensors(std::string_view name) {
    const auto key = parse_canonical(name);
    if (!key) return std::nullopt;
    if (is_layer_role(key->role) && key->role != TensorRole::attn_res_query &&
        key->role != TensorRole::mlp_res_query && find_layer(key->role).safetensors_suffix.empty()) {
        return std::nullopt;
    }
    return safetensors_name(key->role, key->layer);
}

std::optional<std::string> canonical_to_gguf(std::string_view name) {
    const auto key = parse_canonical(name);
    if (!key) return std::nullopt;
    if (!is_layer_role(key->role)) {
        if (find_global(key->role).gguf.empty()) return std::nullopt;
    } else if (find_layer(key->role).gguf_suffix.empty()) {
        return std::nullopt;
    }
    return gguf_name(key->role, key->layer);
}


std::string lora_expert_key(int layer, std::string_view proj) {
    return "layers." + std::to_string(layer) + ".mlp.experts." + std::string(proj);
}

std::vector<lora::Linear> lora_linears(int emb_rows, const ArchParams& arch) {
    std::vector<lora::Linear> out;
    out.reserve(static_cast<std::size_t>(arch.layers) * 12 + 2);
    const int eff_emb_rows = emb_rows > 0 ? emb_rows : arch.vocab_padded;
    out.push_back({canonical_name(TensorRole::embed, -1, arch), eff_emb_rows, arch.hidden,
                   eff_emb_rows > arch.vocab_unpadded ? arch.vocab_unpadded : 0});
    out.push_back({canonical_name(TensorRole::unembed, -1, arch),
                   std::max(arch.vocab_padded, arch.logits_stride), arch.hidden,
                   arch.vocab_unpadded});

    for (int l = 0; l < arch.layers; ++l) {
        out.push_back({canonical_name(TensorRole::attn_wproj, l, arch),
                       arch.proj_rows(arch.is_full_layer(l)), arch.hidden});
        out.push_back({canonical_name(TensorRole::attn_wo, l, arch), arch.hidden, arch.q_dim()});
        out.push_back(
            {canonical_name(TensorRole::router_weight, l, arch), arch.experts, arch.hidden});
        out.push_back({lora_expert_key(l, "w1"), arch.inter, arch.hidden, 0, false, arch.experts});
        out.push_back({lora_expert_key(l, "w3"), arch.inter, arch.hidden, 0, false, arch.experts});
        out.push_back({lora_expert_key(l, "w2"), arch.hidden, arch.inter, 0, false, arch.experts});
        if (arch.is_loop_layer(l)) {
            constexpr std::array<TensorRole, 4> k_down = {
                TensorRole::loop_attn_down,
                TensorRole::loop_k_down,
                TensorRole::loop_v_down,
                TensorRole::loop_mlp_down,
            };
            constexpr std::array<TensorRole, 8> k_up = {
                TensorRole::loop_attn_forget, TensorRole::loop_attn_gain,
                TensorRole::loop_k_forget,    TensorRole::loop_k_gain,
                TensorRole::loop_v_forget,    TensorRole::loop_v_gain,
                TensorRole::loop_mlp_forget,  TensorRole::loop_mlp_gain,
            };
            for (TensorRole r : k_down) {
                out.push_back(
                    {canonical_name(r, l, arch), arch.gate_rank, 2 * arch.hidden});
            }
            for (TensorRole r : k_up) {
                out.push_back({canonical_name(r, l, arch), arch.hidden, arch.gate_rank});
            }
        }
    }
    return out;
}

lora::AliasTable lora_aliases(std::string expected_arch, const ArchParams& arch) {
    constexpr uint32_t k_bit_full = 1u << 0;
    constexpr uint32_t k_bit_loop = 1u << 1;

    lora::AliasTable t{};
    t.is_gguf = false;
    t.num_layers = arch.layers;
    t.expected_arch = std::move(expected_arch);
    t.layer_kinds.resize(static_cast<std::size_t>(std::max(0, arch.layers)));
    for (int l = 0; l < arch.layers; ++l) {
        uint32_t bits = 0u;
        if (arch.is_full_layer(l)) bits |= k_bit_full;
        if (arch.is_loop_layer(l)) bits |= k_bit_loop;
        t.layer_kinds[static_cast<std::size_t>(l)] = bits;
    }

    const std::string unembed = canonical_name(TensorRole::unembed, -1, arch);
    const std::string embed = canonical_name(TensorRole::embed, -1, arch);
    t.globals = {
        {"unembed", unembed, 0, false},
        {"lm_head", unembed, 0, false},
        {"output", unembed, 0, false},
        {"embed", embed, 0, false},
        {"embed_tokens", embed, 0, false},
        {"token_embd", embed, 0, false},
    };

    auto add_rules = [&](std::initializer_list<std::string_view> aliases, std::string_view leaf,
                         int row_off = 0, uint32_t mask = 0u) {
        for (std::string_view a : aliases) {
            t.layer_rules.push_back(lora::LayerAliasRule{
                .alias = std::string(a),
                .gguf_name = std::string(leaf),
                .hf_name = std::string(leaf),
                .layer_mask_bit = mask,
                .row_offset = row_off,
            });
        }
    };

    add_rules({"attn.wproj", "attn_qkv"}, "attn.wproj", 0);
    add_rules({"attn.wq_du", "attn.wq", "attn_q"}, "attn.wproj", arch.seg_begin_of(Seg::q));
    add_rules({"attn.gate_attn", "attn.wgate", "attn_gate"}, "attn.wproj",
              arch.seg_begin_of(Seg::gate));
    add_rules({"attn.wr_du", "attn.wr", "attn_rel"}, "attn.wproj", arch.seg_begin_of(Seg::rel));
    add_rules({"attn.attn_sink_proj", "attn.wsink", "attn_sink_proj"}, "attn.wproj",
              arch.seg_begin_of(Seg::sink));
    add_rules({"attn.wk_dv", "attn.wk", "attn_k"}, "attn.wproj", arch.seg_begin_of(Seg::k));
    add_rules({"attn.wv_dv", "attn.wv", "attn_v"}, "attn.wproj", arch.seg_begin_of(Seg::v));
    add_rules({"attn.k_sconv.weight_proj", "attn.wk_dyn", "attn_k_conv_proj"}, "attn.wproj",
              arch.seg_begin_of(Seg::k_dyn), k_bit_full);
    add_rules({"attn.v_sconv.weight_proj", "attn.wv_dyn", "attn_v_conv_proj"}, "attn.wproj",
              arch.seg_begin_of(Seg::v_dyn), k_bit_full);
    add_rules({"attn.wo_ud", "attn.wo", "attn_output"}, "attn.wo");
    add_rules({"mlp.gate", "mlp.router", "ffn_gate_inp"}, "mlp.router.weight");
    add_rules({"mlp.experts.w1", "mlp.experts.gate_proj", "ffn_gate_exps"}, "mlp.experts.w1");
    add_rules({"mlp.experts.w3", "mlp.experts.up_proj", "ffn_up_exps"}, "mlp.experts.w3");
    add_rules({"mlp.experts.w2", "mlp.experts.down_proj", "ffn_down_exps"}, "mlp.experts.w2");

    add_rules({"controllers.attn.down_weight", "loop.attn.down", "loop_q_ctrl_down"},
              "loop.attn.down", 0, k_bit_loop);
    add_rules({"controllers.attn.forget_weight", "loop.attn.forget", "loop_q_ctrl_forget"},
              "loop.attn.forget", 0, k_bit_loop);
    add_rules({"controllers.attn.gain_weight", "loop.attn.gain", "loop_q_ctrl_gain"},
              "loop.attn.gain", 0, k_bit_loop);
    add_rules({"controllers.k.down_weight", "loop.k.down", "loop_k_ctrl_down"}, "loop.k.down", 0,
              k_bit_loop);
    add_rules({"controllers.k.forget_weight", "loop.k.forget", "loop_k_ctrl_forget"},
              "loop.k.forget", 0, k_bit_loop);
    add_rules({"controllers.k.gain_weight", "loop.k.gain", "loop_k_ctrl_gain"}, "loop.k.gain", 0,
              k_bit_loop);
    add_rules({"controllers.v.down_weight", "loop.v.down", "loop_v_ctrl_down"}, "loop.v.down", 0,
              k_bit_loop);
    add_rules({"controllers.v.forget_weight", "loop.v.forget", "loop_v_ctrl_forget"},
              "loop.v.forget", 0, k_bit_loop);
    add_rules({"controllers.v.gain_weight", "loop.v.gain", "loop_v_ctrl_gain"}, "loop.v.gain", 0,
              k_bit_loop);
    add_rules({"controllers.mlp.down_weight", "loop.mlp.down", "loop_ffn_ctrl_down"},
              "loop.mlp.down", 0, k_bit_loop);
    add_rules({"controllers.mlp.forget_weight", "loop.mlp.forget", "loop_ffn_ctrl_forget"},
              "loop.mlp.forget", 0, k_bit_loop);
    add_rules({"controllers.mlp.gain_weight", "loop.mlp.gain", "loop_ffn_ctrl_gain"},
              "loop.mlp.gain", 0, k_bit_loop);
    return t;
}

namespace {

std::string tensor_name(const weights::checkpoint::Bundle& bundle, TensorRole role, int layer,
                        const ArchParams& arch) {
    return bundle.container() == weights::Container::gguf ? gguf_name(role, layer, arch)
                                                          : safetensors_name(role, layer, arch);
}

bool is_gguf_conv_shape(std::span<const int64_t> raw_shape, int channels, int conv_k) noexcept {
    const std::span<const int64_t> shape = weights::squeeze_trailing_ones(raw_shape, 2);
    if (shape.size() == 2) return shape[0] == conv_k && shape[1] == channels;
    if (shape.size() == 3) return shape[0] == conv_k && shape[1] == 1 && shape[2] == channels;
    return false;
}

std::string describe_dims(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out.push_back(']');
    return out;
}

}  // namespace

ArchParams resolve_arch(const weights::checkpoint::Bundle& bundle, const ModelConfig& cfg) {
    std::vector<bool> swa_pattern;
    int block_layers_override = 0;
    int32_t img_placeholder_override = -1;
    if (const weights::gguf::File* file = bundle.gguf()) {
        const std::string arch_str(file->kv_string("general.architecture").value_or(""));
        const std::string pfx = arch_str.empty() ? std::string() : arch_str + ".";
        if (const auto bl = file->kv_i64(pfx + "attn_res.block_size");
            bl.has_value() && *bl > 0) {
            block_layers_override = static_cast<int>(*bl);
        }
        if (const weights::gguf::Array* arr = file->kv_array(pfx + "attention.sliding_window_pattern")) {
            if (const auto* bits = std::get_if<std::vector<bool>>(&arr->data)) {
                swa_pattern = *bits;
            }
        }
        if (const auto* toks = file->kv_string_array("tokenizer.ggml.tokens")) {
            for (std::size_t i = 0; i < toks->size(); ++i) {
                if ((*toks)[i] == k_image_placeholder) {
                    img_placeholder_override = static_cast<int32_t>(i);
                    break;
                }
            }
        }
    }
    return ArchParams::from_config(cfg, swa_pattern, block_layers_override,
                                   img_placeholder_override);
}

EmbeddingShape embedding_shape(const weights::checkpoint::TensorInfo& src, const ArchParams& arch) {
    const auto row = weights::storage_bytes(src.storage, static_cast<std::size_t>(arch.hidden));
    SEPPIA_CHECK(row && *row && src.bytes % *row == 0, "weights: invalid embed block size");
    return {*row, checked::narrow<int>(src.bytes / *row)};
}

lora::Stack open_adapters(const weights::checkpoint::Bundle& bundle, int embed_rows,
                          std::span<const lora::File> files, const ArchParams& arch) {
    std::string arch_str;
    if (const auto* file = bundle.gguf()) {
        arch_str = file->kv_string("general.architecture").value_or("");
    }
    const lora::AliasTable aliases = lora_aliases(std::move(arch_str), arch);
    return lora::open(files, lora_linears(embed_rows, arch), &aliases);
}

const weights::checkpoint::TensorInfo* find_tensor(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                          int layer, const ArchParams& arch) {
    return bundle.find(tensor_name(bundle, role, layer, arch));
}

const weights::checkpoint::TensorInfo& require_tensor(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                             int layer, const ArchParams& arch) {
    return bundle.require(tensor_name(bundle, role, layer, arch));
}

std::vector<float> read_role_f32(const weights::checkpoint::Bundle& bundle, TensorRole role, int layer,
                                 const ArchParams& arch) {
    return seppia::weights::read_tensor_f32(bundle, require_tensor(bundle, role, layer, arch));
}

std::vector<float> read_rel_proj_f32(const weights::checkpoint::Bundle& bundle, int layer,
                                     const ArchParams& arch) {
    const weights::checkpoint::TensorInfo& t = require_tensor(bundle, TensorRole::attn_rel_proj, layer, arch);
    const bool is_gguf = t.source_container == weights::Container::gguf;
    if (is_gguf) {
        const std::span<const int64_t> shape = weights::squeeze_trailing_ones(t.shape, 2);
        SEPPIA_CHECK(shape.size() == 2 && shape[0] == arch.d_rel && shape[1] == arch.rel_extent,
                     "inkling2 gguf: unexpected shape " + describe_dims(t.shape) + " for " +
                         t.name + " (expected [" + std::to_string(arch.d_rel) + ", " +
                         std::to_string(arch.rel_extent) + "])");
    }
    const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
    const std::size_t expected =
        static_cast<std::size_t>(arch.d_rel) * static_cast<std::size_t>(arch.rel_extent);
    SEPPIA_CHECK(vals.size() == expected,
                 "inkling2 load: attn_rel_proj numel mismatch for " + t.name);
    if (!is_gguf) return vals;

    std::vector<float> out(expected);
    for (int d = 0; d < arch.rel_extent; ++d) {
        const auto du = static_cast<std::size_t>(d);
        for (int c = 0; c < arch.d_rel; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            out[cu * static_cast<std::size_t>(arch.rel_extent) + du] =
                vals[du * static_cast<std::size_t>(arch.d_rel) + cu];
        }
    }
    return out;
}

std::vector<float> read_sconv_static_f32(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                         int layer, const ArchParams& arch) {
    SEPPIA_CHECK((role == TensorRole::attn_k_sconv_static ||
                  role == TensorRole::attn_v_sconv_static) &&
                     arch.is_full_layer(layer),
                 "inkling2 load: read_sconv_static_f32 expects full-layer k/v static role");
    const weights::checkpoint::TensorInfo& t = require_tensor(bundle, role, layer, arch);
    const bool is_gguf = t.source_container == weights::Container::gguf;
    const int kv_dim = arch.kv_dim();
    if (is_gguf) {
        SEPPIA_CHECK(is_gguf_conv_shape(t.shape, kv_dim, arch.conv_k),
                     "inkling2 gguf: unexpected shape " + describe_dims(t.shape) +
                         " for full-layer conv " + t.name);
    }
    const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
    const std::size_t expected =
        static_cast<std::size_t>(arch.conv_k) * static_cast<std::size_t>(kv_dim);
    SEPPIA_CHECK(vals.size() == expected,
                 "inkling2 load: sconv static numel mismatch for " + t.name);
    if (!is_gguf) return vals;

    std::vector<float> out(expected);
    for (int lag = 0; lag < arch.conv_k; ++lag) {
        const auto lu = static_cast<std::size_t>(lag);
        const auto src_k = static_cast<std::size_t>(arch.conv_k - 1 - lag);
        for (int c = 0; c < kv_dim; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            out[lu * static_cast<std::size_t>(kv_dim) + cu] =
                vals[cu * static_cast<std::size_t>(arch.conv_k) + src_k];
        }
    }
    return out;
}

std::vector<float> read_sconv_weight_f32(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                         int layer, int expected_channels, const ArchParams& arch) {
    SEPPIA_CHECK(expected_channels > 0, "inkling2 load: expected_channels must be positive");
    const weights::checkpoint::TensorInfo& t = require_tensor(bundle, role, layer, arch);
    if (t.source_container == weights::Container::gguf) {
        SEPPIA_CHECK(is_gguf_conv_shape(t.shape, expected_channels, arch.conv_k),
                     "inkling2 gguf: unexpected conv shape " + describe_dims(t.shape) + " for " +
                         t.name);
    }
    const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
    const std::size_t expected =
        static_cast<std::size_t>(expected_channels) * static_cast<std::size_t>(arch.conv_k);
    SEPPIA_CHECK(vals.size() == expected, "inkling2 load: conv numel mismatch for " + t.name);
    return vals;
}

std::vector<float> read_message_queries_f32(const weights::checkpoint::Bundle& bundle,
                                            const ArchParams& arch) {
    const std::size_t loop_layers = static_cast<std::size_t>(arch.loop_layer_count());
    const std::size_t row = static_cast<std::size_t>(arch.hidden);
    std::vector<float> mq(loop_layers * 4u * row);

    if (bundle.container() == weights::Container::gguf) {
        for (std::size_t i = 0; i < loop_layers; ++i) {
            const int layer = arch.loop_start + static_cast<int>(i);
            const weights::checkpoint::TensorInfo& t =
                require_tensor(bundle, TensorRole::loop_msg_query, layer, arch);
            const std::span<const int64_t> shape = weights::squeeze_trailing_ones(t.shape, 2);
            SEPPIA_CHECK(shape.size() == 2 && shape[0] == arch.hidden && shape[1] == 4,
                         "inkling2 gguf: unexpected shape " + describe_dims(t.shape) + " for " +
                             t.name);
            const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
            SEPPIA_CHECK(vals.size() == 4u * row,
                         "inkling2 gguf: loop_msg_query numel mismatch for " + t.name);
            std::copy(vals.begin(), vals.end(),
                      mq.begin() + static_cast<std::ptrdiff_t>(i * 4u * row));
        }
        return mq;
    }

    const std::vector<float> queries =
        bundle.read_f32(require_tensor(bundle, TensorRole::loop_cross_pass_queries, -1, arch).name);
    const std::vector<float> kv_queries = bundle.read_f32(
        require_tensor(bundle, TensorRole::loop_cross_pass_kv_queries, -1, arch).name);
    const std::size_t expected = loop_layers * 2u * row;
    SEPPIA_CHECK(queries.size() == expected && kv_queries.size() == expected,
                 "weights: cross-pass message queries shape mismatch");
    for (std::size_t i = 0; i < loop_layers; ++i) {
        const float* rows[4] = {
            &queries[(2u * i) * row],
            &kv_queries[(2u * i) * row],
            &kv_queries[(2u * i + 1u) * row],
            &queries[(2u * i + 1u) * row],
        };
        for (std::size_t j = 0; j < 4u; ++j) {
            std::copy(rows[j], rows[j] + row,
                      mq.begin() + static_cast<std::ptrdiff_t>((i * 4u + j) * row));
        }
    }
    return mq;
}

bool can_fuse_wproj_segments(const weights::checkpoint::Bundle& bundle,
                             std::span<const weights::checkpoint::TensorInfo* const> segs) {
    if (segs.empty() || segs[0] == nullptr) return false;
    const weights::Storage first_st = segs[0]->storage;
    if (weights::is_float_storage(first_st)) return false;
    for (std::size_t i = 1; i < segs.size(); ++i) {
        if (segs[i] == nullptr || segs[i]->storage != first_st) return false;
    }
    if (first_st == weights::Storage::nvfp4_ggml) {
        const float s0 = weights::read_gguf_nvfp4_dense_scale(bundle, segs[0]->name);
        for (std::size_t i = 1; i < segs.size(); ++i) {
            if (weights::read_gguf_nvfp4_dense_scale(bundle, segs[i]->name) != s0) return false;
        }
    }
    return true;
}


}  // namespace seppia::models::inkling2
