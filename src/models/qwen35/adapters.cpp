#include "models/qwen35/adapters.h"

#include "core/checked.h"
#include "models/common/weight_layout.h"
#include "models/qwen35/arch.h"

#include <optional>
#include <utility>
#include <vector>

namespace seppia::models::qwen35 {

std::string detect_hf_prefix(const checkpoint::Bundle& b) {
    if (model::has_dense_weight(b, "model.language_model.embed_tokens.weight") ||
        b.contains("model.language_model.layers.0.input_layernorm.weight")) {
        return "model.language_model.";
    }
    if (model::has_dense_weight(b, "model.embed_tokens.weight") ||
        b.contains("model.layers.0.input_layernorm.weight")) {
        return "model.";
    }
    return {};
}

namespace {

struct LoraAliasCtx {
    const checkpoint::Bundle* bundle = nullptr;
    bool is_gguf = false;
    std::string hf_prefix;
    std::string embed_name;
    std::string head_name;
    int num_layers = 0;
    int full_iv = 0;
    int q_rows = 0;
    int kv_rows = 0;
    int gdn_qkv_dim = 0;
    int gdn_v_heads = 0;
};

std::optional<lora::Alias> resolve_lora_alias(const void* ctx, std::string_view raw_key) {
    const auto& m = *static_cast<const LoraAliasCtx*>(ctx);
    const std::string_view key = lora::strip_weight_suffix(raw_key);
    if (key == "lm_head" || key == "output") return lora::Alias{m.head_name, 0, false};
    if (key == "embed_tokens" || key == "token_embd") return lora::Alias{m.embed_name, 0, false};

    int il = 0;
    std::string_view part;
    if (!lora::parse_layer_key(key, m.num_layers, il, part)) return std::nullopt;
    const std::string gp = "blk." + std::to_string(il) + ".";
    const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
    auto target = [&](std::string_view g, std::string_view h) -> std::string {
        return m.is_gguf ? (gp + std::string(g)) : (hp + std::string(h));
    };

    if (is_full_layer(il, m.full_iv)) {
        const bool fused_qkv = m.is_gguf && m.bundle->contains(gp + "attn_qkv.weight");
        if (part == "attn_q" || part == "self_attn.q_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_q.weight", "self_attn.q_proj.weight"),
                               0, false};
        }
        if (part == "attn_k" || part == "self_attn.k_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_k.weight", "self_attn.k_proj.weight"),
                               fused_qkv ? m.q_rows : 0, false};
        }
        if (part == "attn_v" || part == "self_attn.v_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_v.weight", "self_attn.v_proj.weight"),
                               fused_qkv ? (m.q_rows + m.kv_rows) : 0, false};
        }
        if (part == "attn_output" || part == "self_attn.o_proj") {
            return lora::Alias{target("attn_output.weight", "self_attn.o_proj.weight"), 0, false};
        }
    } else {
        const bool fused_qkv_z = m.is_gguf && m.bundle->contains(gp + "attn_qkv_gate.weight");
        const bool fused_ba = m.is_gguf && m.bundle->contains(gp + "ssm_beta_alpha.weight");
        if (part == "attn_qkv" || part == "linear_attn.in_proj_qkv") {
            return lora::Alias{fused_qkv_z
                                   ? (gp + "attn_qkv_gate.weight")
                                   : target("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
                               0, false};
        }
        if (part == "attn_gate" || part == "linear_attn.in_proj_z") {
            return lora::Alias{fused_qkv_z
                                   ? (gp + "attn_qkv_gate.weight")
                                   : target("attn_gate.weight", "linear_attn.in_proj_z.weight"),
                               fused_qkv_z ? m.gdn_qkv_dim : 0, false};
        }
        if (part == "ssm_beta" || part == "linear_attn.in_proj_b") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_beta.weight", "linear_attn.in_proj_b.weight"),
                               0, false};
        }
        if (part == "ssm_alpha" || part == "linear_attn.in_proj_a") {
            return lora::Alias{fused_ba
                                   ? (gp + "ssm_beta_alpha.weight")
                                   : target("ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
                               fused_ba ? m.gdn_v_heads : 0, false};
        }
        if (part == "ssm_out" || part == "linear_attn.out_proj") {
            return lora::Alias{target("ssm_out.weight", "linear_attn.out_proj.weight"), 0, false};
        }
    }
    if (part == "ffn_gate_shexp" || part == "mlp.shared_expert.gate_proj") {
        return lora::Alias{target("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"), 0,
                           false};
    }
    if (part == "ffn_up_shexp" || part == "mlp.shared_expert.up_proj") {
        return lora::Alias{target("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"), 0,
                           false};
    }
    if (part == "ffn_down_shexp" || part == "mlp.shared_expert.down_proj") {
        return lora::Alias{target("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"), 0,
                           false};
    }
    if (part == "ffn_gate_exps" || part == "mlp.experts.gate_proj" || part == "mlp.experts.w1") {
        return lora::Alias{gp + "ffn_gate_exps.weight", 0, false};
    }
    if (part == "ffn_up_exps" || part == "mlp.experts.up_proj" || part == "mlp.experts.w3") {
        return lora::Alias{gp + "ffn_up_exps.weight", 0, false};
    }
    if (part == "ffn_down_exps" || part == "mlp.experts.down_proj" || part == "mlp.experts.w2") {
        return lora::Alias{gp + "ffn_down_exps.weight", 0, false};
    }
    return std::nullopt;
}

std::vector<lora::Linear> collect_dense_linears(const LoraAliasCtx& m, const ModelConfig& model,
                                                bool embed_on_host) {
    std::vector<lora::Linear> out;
    const int hidden = model.hidden;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int gdn_val_dim = m.gdn_v_heads * (model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim);
    auto add = [&](std::string name, int rows, int cols) {
        if (m.bundle->contains(name) ||
            (!m.is_gguf &&
             model::detect_ct_nvfp4(*m.bundle, lora::strip_weight_suffix(name)).has_value())) {
            out.push_back(lora::Linear{std::move(name), rows, cols});
        }
    };
    if (!embed_on_host) add(m.embed_name, model.vocab_size, hidden);
    if (m.head_name != m.embed_name) add(m.head_name, model.vocab_size, hidden);
    for (int il = 0; il < m.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
        if (is_full_layer(il, m.full_iv)) {
            if (m.is_gguf) {
                add(gp + "attn_qkv.weight", m.q_rows + 2 * m.kv_rows, hidden);
                add(gp + "attn_q.weight", m.q_rows, hidden);
                add(gp + "attn_k.weight", m.kv_rows, hidden);
                add(gp + "attn_v.weight", m.kv_rows, hidden);
                add(gp + "attn_output.weight", hidden, model.q_heads * model.head_dim);
            } else {
                add(hp + "self_attn.q_proj.weight", m.q_rows, hidden);
                add(hp + "self_attn.k_proj.weight", m.kv_rows, hidden);
                add(hp + "self_attn.v_proj.weight", m.kv_rows, hidden);
                add(hp + "self_attn.o_proj.weight", hidden, model.q_heads * model.head_dim);
            }
        } else if (m.is_gguf) {
            add(gp + "attn_qkv_gate.weight", m.gdn_qkv_dim + gdn_val_dim, hidden);
            add(gp + "attn_qkv.weight", m.gdn_qkv_dim, hidden);
            add(gp + "attn_gate.weight", gdn_val_dim, hidden);
            add(gp + "ssm_beta_alpha.weight", 2 * m.gdn_v_heads, hidden);
            add(gp + "ssm_beta.weight", m.gdn_v_heads, hidden);
            add(gp + "ssm_alpha.weight", m.gdn_v_heads, hidden);
            add(gp + "ssm_out.weight", hidden, gdn_val_dim);
        } else {
            add(hp + "linear_attn.in_proj_qkv.weight", m.gdn_qkv_dim, hidden);
            add(hp + "linear_attn.in_proj_z.weight", gdn_val_dim, hidden);
            add(hp + "linear_attn.in_proj_b.weight", m.gdn_v_heads, hidden);
            add(hp + "linear_attn.in_proj_a.weight", m.gdn_v_heads, hidden);
            add(hp + "linear_attn.out_proj.weight", hidden, gdn_val_dim);
        }
        if (m.is_gguf) {
            add(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
            add(gp + "ffn_up_shexp.weight", sh_inter, hidden);
            add(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        } else {
            add(hp + "mlp.shared_expert.gate_proj.weight", sh_inter, hidden);
            add(hp + "mlp.shared_expert.up_proj.weight", sh_inter, hidden);
            add(hp + "mlp.shared_expert.down_proj.weight", hidden, sh_inter);
        }
        if (model.experts > 0) {
            const int moe_inter = model.inter_size;
            out.push_back(
                {gp + "ffn_gate_exps.weight", moe_inter, hidden, 0, false, model.experts});
            out.push_back({gp + "ffn_up_exps.weight", moe_inter, hidden, 0, false, model.experts});
            out.push_back(
                {gp + "ffn_down_exps.weight", hidden, moe_inter, 0, false, model.experts});
        }
    }
    return out;
}

}  // namespace

lora::Stack open_adapters(const checkpoint::Bundle& bundle, const ModelConfig& model,
                          lora::AdapterFiles files, bool embed_host) {
    const bool gguf = bundle.container() == weights::Container::gguf;
    const auto prefix = gguf ? std::string{} : detect_hf_prefix(bundle);
    const auto embed = gguf ? std::string("token_embd.weight") : prefix + "embed_tokens.weight";
    const auto head = model::output_weight_name(
        gguf, prefix, embed, [&](std::string_view name) { return model::has_dense_weight(bundle, name); });
    const auto gdn_k = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const auto gdn_v = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const auto gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const auto gdn_heads = checked::add(checked::mul(2, gdn_k), gdn_v);
    const LoraAliasCtx aliases{
        .bundle = &bundle,
        .is_gguf = gguf,
        .hf_prefix = prefix,
        .embed_name = embed,
        .head_name = head,
        .num_layers = model.num_layers,
        .full_iv = effective_full_interval(model),
        .q_rows = checked::narrow<int>(checked::mul(2, checked::mul(model.q_heads, model.head_dim))),
        .kv_rows = checked::narrow<int>(checked::mul(model.kv_heads, model.head_dim)),
        .gdn_qkv_dim = checked::narrow<int>(checked::mul(gdn_heads, gdn_hd)),
        .gdn_v_heads = gdn_v,
    };
    const auto linears = collect_dense_linears(aliases, model, embed_host);
    lora::KeyPolicy policy{};
    policy.ctx = &aliases;
    policy.alias = &resolve_lora_alias;
    if (const auto* file = bundle.gguf()) {
        policy.expected_arch = file->kv_string("general.architecture").value_or("");
    }
    return lora::open_folded(files, linears, std::move(policy));
}

}  // namespace seppia::models::qwen35
