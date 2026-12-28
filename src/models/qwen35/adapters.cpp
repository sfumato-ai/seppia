#include "models/qwen35/adapters.h"

#include "core/checked.h"
#include "models/common/adapter_stage.h"
#include "models/common/footprint.h"
#include "weights/weight_layout.h"
#include "models/qwen35/arch.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

constexpr std::uint32_t k_layer_bit_full = 1u << 0;
constexpr std::uint32_t k_layer_bit_gdn = 1u << 1;

lora::AliasTable build_alias_table(const weights::checkpoint::Bundle& bundle, bool gguf,
                                   const std::string& hf_prefix, const std::string& embed_name,
                                   const std::string& head_name, int num_layers, int full_iv,
                                   int q_rows, int kv_rows, int gdn_qkv_dim, int gdn_v_heads) {
    lora::AliasTable t{};
    t.bundle = &bundle;
    t.is_gguf = gguf;
    t.hf_prefix = hf_prefix;
    t.num_layers = num_layers;
    t.layer_kinds.resize(static_cast<std::size_t>(std::max(0, num_layers)));
    for (int il = 0; il < num_layers; ++il) {
        t.layer_kinds[static_cast<std::size_t>(il)] =
            is_full_layer(il, full_iv) ? k_layer_bit_full : k_layer_bit_gdn;
    }
    t.globals = {
        {"lm_head", head_name, 0, false},
        {"output", head_name, 0, false},
        {"embed_tokens", embed_name, 0, false},
        {"token_embd", embed_name, 0, false},
    };
    auto add_pair = [&](std::string_view g_alias, std::string_view h_alias,
                        std::string_view g_leaf, std::string_view h_leaf,
                        std::string_view fused = {}, int fused_off = 0,
                        std::uint32_t mask = 0u) {
        t.layer_rules.push_back(lora::LayerAliasRule{
            .alias = std::string(g_alias),
            .gguf_name = std::string(g_leaf),
            .hf_name = std::string(h_leaf),
            .fused_name = std::string(fused),
            .fused_row_offset = fused_off,
            .fuse_on_gguf = !fused.empty(),
            .fuse_on_hf = false,
            .layer_mask_bit = mask,
        });
        t.layer_rules.push_back(lora::LayerAliasRule{
            .alias = std::string(h_alias),
            .gguf_name = std::string(g_leaf),
            .hf_name = std::string(h_leaf),
            .fused_name = std::string(fused),
            .fused_row_offset = fused_off,
            .fuse_on_gguf = !fused.empty(),
            .fuse_on_hf = false,
            .layer_mask_bit = mask,
        });
    };

    add_pair("attn_q", "self_attn.q_proj", "attn_q.weight", "self_attn.q_proj.weight",
             "attn_qkv.weight", 0, k_layer_bit_full);
    add_pair("attn_k", "self_attn.k_proj", "attn_k.weight", "self_attn.k_proj.weight",
             "attn_qkv.weight", q_rows, k_layer_bit_full);
    add_pair("attn_v", "self_attn.v_proj", "attn_v.weight", "self_attn.v_proj.weight",
             "attn_qkv.weight", q_rows + kv_rows, k_layer_bit_full);
    add_pair("attn_output", "self_attn.o_proj", "attn_output.weight", "self_attn.o_proj.weight", {},
             0, k_layer_bit_full);

    add_pair("attn_qkv", "linear_attn.in_proj_qkv", "attn_qkv.weight",
             "linear_attn.in_proj_qkv.weight", "attn_qkv_gate.weight", 0, k_layer_bit_gdn);
    add_pair("attn_gate", "linear_attn.in_proj_z", "attn_gate.weight",
             "linear_attn.in_proj_z.weight", "attn_qkv_gate.weight", gdn_qkv_dim, k_layer_bit_gdn);
    add_pair("ssm_beta", "linear_attn.in_proj_b", "ssm_beta.weight", "linear_attn.in_proj_b.weight",
             "ssm_beta_alpha.weight", 0, k_layer_bit_gdn);
    add_pair("ssm_alpha", "linear_attn.in_proj_a", "ssm_alpha.weight",
             "linear_attn.in_proj_a.weight", "ssm_beta_alpha.weight", gdn_v_heads, k_layer_bit_gdn);
    add_pair("ssm_out", "linear_attn.out_proj", "ssm_out.weight", "linear_attn.out_proj.weight", {},
             0, k_layer_bit_gdn);

    add_pair("ffn_gate_shexp", "mlp.shared_expert.gate_proj", "ffn_gate_shexp.weight",
             "mlp.shared_expert.gate_proj.weight");
    add_pair("ffn_up_shexp", "mlp.shared_expert.up_proj", "ffn_up_shexp.weight",
             "mlp.shared_expert.up_proj.weight");
    add_pair("ffn_down_shexp", "mlp.shared_expert.down_proj", "ffn_down_shexp.weight",
             "mlp.shared_expert.down_proj.weight");

    auto add_expert = [&](std::string_view alias, std::string_view leaf) {
        t.layer_rules.push_back(lora::LayerAliasRule{
            .alias = std::string(alias),
            .gguf_name = std::string(leaf),
            .hf_name = std::string(leaf),
            .force_gguf_prefix = true,
        });
    };
    add_expert("ffn_gate_exps", "ffn_gate_exps.weight");
    add_expert("mlp.experts.gate_proj", "ffn_gate_exps.weight");
    add_expert("mlp.experts.w1", "ffn_gate_exps.weight");
    add_expert("ffn_up_exps", "ffn_up_exps.weight");
    add_expert("mlp.experts.up_proj", "ffn_up_exps.weight");
    add_expert("mlp.experts.w3", "ffn_up_exps.weight");
    add_expert("ffn_down_exps", "ffn_down_exps.weight");
    add_expert("mlp.experts.down_proj", "ffn_down_exps.weight");
    add_expert("mlp.experts.w2", "ffn_down_exps.weight");
    return t;
}

std::vector<lora::Linear> collect_dense_linears(const weights::checkpoint::Bundle& bundle, bool gguf,
                                                const std::string& hf_prefix,
                                                const std::string& embed_name,
                                                const std::string& head_name,
                                                const ModelConfig& model, int full_iv, int q_rows,
                                                int kv_rows, int gdn_qkv_dim, int gdn_v_heads,
                                                bool embed_on_host) {
    std::vector<lora::Linear> out;
    const int hidden = model.hidden;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int gdn_val_dim =
        gdn_v_heads * (model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim);
    auto add = [&](std::string name, int rows, int cols) {
        if (bundle.contains(name) ||
            (!gguf && weights::detect_ct_nvfp4(bundle, lora::strip_weight_suffix(name)).has_value())) {
            out.push_back(lora::Linear{std::move(name), rows, cols});
        }
    };
    if (!embed_on_host) add(embed_name, model.vocab_size, hidden);
    if (head_name != embed_name) add(head_name, model.vocab_size, hidden);
    for (int il = 0; il < model.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = hf_prefix + "layers." + std::to_string(il) + ".";
        if (is_full_layer(il, full_iv)) {
            if (gguf) {
                add(gp + "attn_qkv.weight", q_rows + 2 * kv_rows, hidden);
                add(gp + "attn_q.weight", q_rows, hidden);
                add(gp + "attn_k.weight", kv_rows, hidden);
                add(gp + "attn_v.weight", kv_rows, hidden);
                add(gp + "attn_output.weight", hidden, model.q_heads * model.head_dim);
            } else {
                add(hp + "self_attn.q_proj.weight", q_rows, hidden);
                add(hp + "self_attn.k_proj.weight", kv_rows, hidden);
                add(hp + "self_attn.v_proj.weight", kv_rows, hidden);
                add(hp + "self_attn.o_proj.weight", hidden, model.q_heads * model.head_dim);
            }
        } else if (gguf) {
            add(gp + "attn_qkv_gate.weight", gdn_qkv_dim + gdn_val_dim, hidden);
            add(gp + "attn_qkv.weight", gdn_qkv_dim, hidden);
            add(gp + "attn_gate.weight", gdn_val_dim, hidden);
            add(gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads, hidden);
            add(gp + "ssm_beta.weight", gdn_v_heads, hidden);
            add(gp + "ssm_alpha.weight", gdn_v_heads, hidden);
            add(gp + "ssm_out.weight", hidden, gdn_val_dim);
        } else {
            add(hp + "linear_attn.in_proj_qkv.weight", gdn_qkv_dim, hidden);
            add(hp + "linear_attn.in_proj_z.weight", gdn_val_dim, hidden);
            add(hp + "linear_attn.in_proj_b.weight", gdn_v_heads, hidden);
            add(hp + "linear_attn.in_proj_a.weight", gdn_v_heads, hidden);
            add(hp + "linear_attn.out_proj.weight", hidden, gdn_val_dim);
        }
        if (gguf) {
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
            out.push_back({gp + "ffn_gate_exps.weight", moe_inter, hidden, 0, false, model.experts});
            out.push_back({gp + "ffn_up_exps.weight", moe_inter, hidden, 0, false, model.experts});
            out.push_back({gp + "ffn_down_exps.weight", hidden, moe_inter, 0, false, model.experts});
        }
    }
    return out;
}

}  // namespace

lora::Stack open_adapters(const weights::checkpoint::Bundle& bundle, const ModelConfig& model,
                          lora::AdapterFiles files, bool embed_host) {
    const bool gguf = bundle.container() == weights::Container::gguf;
    const std::string prefix = gguf ? std::string{} : weights::detect_hf_prefix(bundle);
    const std::string embed = gguf ? std::string("token_embd.weight") : prefix + "embed_tokens.weight";
    const std::string head = weights::output_weight_name(
        gguf, prefix, embed,
        [&](std::string_view name) { return weights::has_dense_weight(bundle, name); });
    const int full_iv = effective_full_interval(model);
    const int gdn_k = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int gdn_heads = checked::add(checked::mul(2, gdn_k), gdn_v);
    const int q_rows = checked::narrow<int>(checked::mul(2, checked::mul(model.q_heads, model.head_dim)));
    const int kv_rows = checked::narrow<int>(checked::mul(model.kv_heads, model.head_dim));
    const int gdn_qkv_dim = checked::narrow<int>(checked::mul(gdn_heads, gdn_hd));

    lora::AliasTable aliases = build_alias_table(
        bundle, gguf, prefix, embed, head, model.num_layers, full_iv, q_rows, kv_rows, gdn_qkv_dim,
        gdn_v);
    if (const auto* file = bundle.gguf()) {
        aliases.expected_arch = file->kv_string("general.architecture").value_or("");
    }
    const auto linears = collect_dense_linears(bundle, gguf, prefix, embed, head, model, full_iv,
                                               q_rows, kv_rows, gdn_qkv_dim, gdn_v, embed_host);
    return lora::open_folded(files, linears, &aliases);
}

}  // namespace seppia::models::qwen35
