#include "models/qwen4/names.h"

#include "core/check.h"
#include "core/checked.h"
#include "models/common/adapter_stage.h"
#include "models/common/footprint.h"
#include "models/common/schema.h"
#include "models/qwen4/arch.h"
#include "weights/exl3.h"
#include "weights/bundle.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::qwen4 {

bool has_hf_linear(const weights::checkpoint::Bundle& bundle, std::string_view weight_name) {
    return weights::has_weight_stem(bundle, weight_name);
}

namespace {

constexpr std::uint32_t k_layer_full = 1u << 0;
constexpr std::uint32_t k_layer_gdn = 1u << 1;

struct AdapterDims {
    int num_layers = 0;
    int full_iv = 0;
    int q_rows = 0;
    int kv_rows = 0;
    int gdn_qkv_dim = 0;
    int gdn_val_dim = 0;
    int gdn_v_heads = 0;
    int idx_q_rows = 0;
    int hc_lowrank = 0;
};

lora::AliasTable build_alias_table(const weights::checkpoint::Bundle& bundle, bool is_gguf,
                                   const std::string& hf_prefix, const std::string& embed_name,
                                   const std::string& head_name, const AdapterDims& d,
                                   bool fuse_attn) {
    lora::AliasTable t{};
    t.always_fuse = fuse_attn;
    t.bundle = &bundle;
    t.is_gguf = is_gguf;
    t.hf_prefix = hf_prefix;
    t.num_layers = d.num_layers;
    t.layer_kinds.resize(static_cast<std::size_t>(std::max(0, d.num_layers)));
    for (int il = 0; il < d.num_layers; ++il) {
        t.layer_kinds[static_cast<std::size_t>(il)] =
            is_full_attn(il, d.full_iv) ? k_layer_full : k_layer_gdn;
    }

    const std::string hc_up =
        is_gguf ? std::string("output_hc_up.weight")
                : (hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight");
    const std::string hc_dn =
        is_gguf ? std::string("output_hc_down.weight")
                : (hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight");
    t.globals = {
        {"lm_head", head_name, 0, false},
        {"output", head_name, 0, false},
        {"embed_tokens", embed_name, 0, false},
        {"token_embd", embed_name, 0, false},
        {"output_hc_up", hc_up, 0, false},
        {"hyper_connection_mixer.input_mix_weight_up", hc_up, 0, false},
        {"output_hc_down", hc_dn, 0, false},
        {"hyper_connection_mixer.input_mix_weight_down", hc_dn, 0, false},
    };

    const std::array<models::AliasPairSpec, 20> pairs = {{
        {"attn_q", "self_attn.q_proj", "attn_q.weight", "self_attn.q_proj.weight",
         "attn_qkv.weight", 0, k_layer_full, d.q_rows},
        {"attn_k", "self_attn.k_proj", "attn_k.weight", "self_attn.k_proj.weight",
         "attn_qkv.weight", d.q_rows, k_layer_full, d.kv_rows},
        {"attn_v", "self_attn.v_proj", "attn_v.weight", "self_attn.v_proj.weight",
         "attn_qkv.weight", d.q_rows + d.kv_rows, k_layer_full, d.kv_rows},
        {"attn_output", "self_attn.o_proj", "attn_output.weight", "self_attn.o_proj.weight", {}, 0,
         k_layer_full},
        {"indexer.q_proj", "self_attn.indexer.q_proj", "indexer.q_proj.weight",
         "self_attn.indexer.index_qk_proj.weight", {}, 0, k_layer_full},
        {"attn_qkv", "linear_attn.in_proj_qkv", "attn_qkv.weight",
         "linear_attn.in_proj_qkv.weight", "attn_qkv_gate.weight", 0, k_layer_gdn, d.gdn_qkv_dim},
        {"attn_gate", "linear_attn.in_proj_z", "attn_gate.weight", "linear_attn.in_proj_z.weight",
         "attn_qkv_gate.weight", d.gdn_qkv_dim, k_layer_gdn, d.gdn_val_dim},
        {"ssm_beta", "linear_attn.in_proj_b", "ssm_beta.weight", "linear_attn.in_proj_b.weight",
         "ssm_beta_alpha.weight", 0, k_layer_gdn},
        {"ssm_alpha", "linear_attn.in_proj_a", "ssm_alpha.weight", "linear_attn.in_proj_a.weight",
         "ssm_beta_alpha.weight", d.gdn_v_heads, k_layer_gdn},
        {"ssm_out", "linear_attn.out_proj", "ssm_out.weight", "linear_attn.out_proj.weight", {}, 0,
         k_layer_gdn},
        {"ffn_gate_shexp", "mlp.shared_expert.gate_proj", "ffn_gate_shexp.weight",
         "mlp.shared_expert.gate_proj.weight"},
        {"ffn_up_shexp", "mlp.shared_expert.up_proj", "ffn_up_shexp.weight",
         "mlp.shared_expert.up_proj.weight"},
        {"ffn_down_shexp", "mlp.shared_expert.down_proj", "ffn_down_shexp.weight",
         "mlp.shared_expert.down_proj.weight"},
        {"ffn_gate_inp_shexp", "mlp.shared_expert_gate", "ffn_gate_inp_shexp.weight",
         "mlp.shared_expert_gate.weight"},
        {"hc_attn_up", "attn_hyper_connection.input_mix_weight_up", "hc_attn_up.weight",
         "attn_hyper_connection.input_mix_weight_up.weight"},
        {"hc_attn_down", "attn_hyper_connection.input_mix_weight_down", "hc_attn_down.weight",
         "attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down_inject.weight", 0},
        {"hc_attn_inject", "attn_hyper_connection.block_inject_weight", "hc_attn_inject.weight",
         "attn_hyper_connection.block_inject_weight.weight", "hc_attn_down_inject.weight",
         d.hc_lowrank},
        {"hc_ffn_up", "mlp_hyper_connection.input_mix_weight_up", "hc_ffn_up.weight",
         "mlp_hyper_connection.input_mix_weight_up.weight"},
        {"hc_ffn_down", "mlp_hyper_connection.input_mix_weight_down", "hc_ffn_down.weight",
         "mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down_inject.weight", 0},
        {"hc_ffn_inject", "mlp_hyper_connection.block_inject_weight", "hc_ffn_inject.weight",
         "mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_down_inject.weight",
         d.hc_lowrank},
    }};
    models::append_lora_alias_pairs(t, pairs);

    for (std::string_view a : {"indexer.k_proj", "self_attn.indexer.k_proj"}) {
        t.layer_rules.push_back(lora::LayerAliasRule{
            .alias = std::string(a),
            .gguf_name = "indexer.k_proj.weight",
            .hf_name = "self_attn.indexer.index_qk_proj.weight",
            .fused_name = "self_attn.indexer.index_qk_proj.weight",
            .fused_row_offset = d.idx_q_rows,
            .fuse_on_gguf = false,
            .fuse_on_hf = true,
            .layer_mask_bit = k_layer_full,
        });
    }
    t.layer_rules.push_back(lora::LayerAliasRule{
        .alias = "linear_attn.in_proj_qkvz",
        .fused_name = "attn_qkv_gate.weight",
        .fuse_on_gguf = true,
        .layer_mask_bit = k_layer_gdn,
    });
    for (const auto& [alias, gguf_n, hf_n] :
         std::array<std::array<std::string_view, 3>, 3>{{
             {"mlp.gate_proj", "ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"},
             {"mlp.up_proj", "ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"},
             {"mlp.down_proj", "ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"},
         }}) {
        t.layer_rules.push_back(lora::LayerAliasRule{
            .alias = std::string(alias),
            .gguf_name = std::string(gguf_n),
            .hf_name = std::string(hf_n),
        });
    }
    constexpr std::array<models::ExpertAliasSpec, 9> k_expert_aliases = {{
        {"ffn_gate_exps", "ffn_gate_exps.weight"},
        {"mlp.experts.gate_proj", "ffn_gate_exps.weight"},
        {"mlp.experts.w1", "ffn_gate_exps.weight"},
        {"ffn_up_exps", "ffn_up_exps.weight"},
        {"mlp.experts.up_proj", "ffn_up_exps.weight"},
        {"mlp.experts.w3", "ffn_up_exps.weight"},
        {"ffn_down_exps", "ffn_down_exps.weight"},
        {"mlp.experts.down_proj", "ffn_down_exps.weight"},
        {"mlp.experts.w2", "ffn_down_exps.weight"},
    }};
    models::append_lora_expert_aliases(t, k_expert_aliases);
    if (fuse_attn) {
        std::erase_if(t.layer_rules, [](const lora::LayerAliasRule& rule) {
            return rule.alias.starts_with("linear_attn.");
        });
    }
    return t;
}

std::vector<lora::Linear> collect_dense_linears(const weights::checkpoint::Bundle& bundle, bool is_gguf,
                                                const std::string& hf_prefix,
                                                const std::string& embed_name,
                                                const std::string& head_name, const AdapterDims& d,
                                                const ModelConfig& model, bool is_embed_host,
                                                bool fuse_attn) {
    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int head_dim = model.head_dim;
    const int idx_kv_heads = model.indexer_kv_heads > 0 ? model.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int ple_embed_dim = model.ple_embed_dim > 0 ? model.ple_embed_dim : k_ple_embed_dim;

    std::vector<lora::Linear> out;
    out.reserve(static_cast<std::size_t>(d.num_layers) * 16 + 8);
    if (!is_embed_host || head_name == embed_name) {
        out.push_back({embed_name, vocab, hidden});
    }
    if (head_name != embed_name) {
        out.push_back({head_name, vocab, hidden});
    }
    if (is_gguf) {
        out.push_back({"output_hc_up.weight", hc_dim, d.hc_lowrank});
        out.push_back({"output_hc_down.weight", d.hc_lowrank, hc_dim});
    } else {
        out.push_back({hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight", hc_dim,
                       d.hc_lowrank});
        out.push_back({hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight",
                       d.hc_lowrank, hc_dim});
    }

    for (int il = 0; il < d.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = hf_prefix + "layers." + std::to_string(il) + ".";
        auto add_hc = [&](std::string_view g_pfx, std::string_view h_pfx) {
            if (is_gguf) {
                const std::string p = gp + std::string(g_pfx);
                out.push_back({p + "_up.weight", hc_dim, d.hc_lowrank});
                if (bundle.contains(p + "_down_inject.weight")) {
                    out.push_back({p + "_down_inject.weight", d.hc_lowrank + hc_count, hc_dim});
                } else {
                    out.push_back({p + "_down.weight", d.hc_lowrank, hc_dim});
                    out.push_back({p + "_inject.weight", hc_count, hc_dim});
                }
            } else {
                const std::string p = hp + std::string(h_pfx) + ".";
                out.push_back({p + "input_mix_weight_up.weight", hc_dim, d.hc_lowrank});
                out.push_back({p + "input_mix_weight_down.weight", d.hc_lowrank, hc_dim});
                out.push_back({p + "block_inject_weight.weight", hc_count, hc_dim});
            }
        };
        add_hc("hc_attn", "attn_hyper_connection");
        add_hc("hc_ffn", "mlp_hyper_connection");

        if (is_full_attn(il, d.full_iv)) {
            if (is_gguf) {
                if (fuse_attn || bundle.contains(gp + "attn_qkv.weight")) {
                    out.push_back({gp + "attn_qkv.weight", d.q_rows + 2 * d.kv_rows, hidden});
                } else {
                    out.push_back({gp + "attn_q.weight", d.q_rows, hidden});
                    out.push_back({gp + "attn_k.weight", d.kv_rows, hidden});
                    out.push_back({gp + "attn_v.weight", d.kv_rows, hidden});
                }
                out.push_back({gp + "attn_output.weight", hidden, q_heads * head_dim});
                out.push_back({gp + "indexer.q_proj.weight", d.idx_q_rows, hidden});
                out.push_back({gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd, hidden});
            } else {
                const std::string ap = hp + "self_attn.";
                out.push_back({ap + "q_proj.weight", d.q_rows, hidden});
                out.push_back({ap + "k_proj.weight", d.kv_rows, hidden});
                out.push_back({ap + "v_proj.weight", d.kv_rows, hidden});
                out.push_back({ap + "o_proj.weight", hidden, q_heads * head_dim});
                out.push_back({ap + "indexer.index_qk_proj.weight",
                               d.idx_q_rows + idx_kv_heads * idx_hd, hidden});
            }
        } else {
            if (is_gguf) {
                if (bundle.contains(gp + "attn_qkv_gate.weight")) {
                    const int qkvz_rows = d.gdn_qkv_dim + d.gdn_val_dim;
                    const int stacked_ba_rows = fuse_attn ? 2 * d.gdn_v_heads : 0;
                    out.push_back({gp + "attn_qkv_gate.weight", qkvz_rows + stacked_ba_rows, hidden,
                                   qkvz_rows});
                } else {
                    out.push_back({gp + "attn_qkv.weight", d.gdn_qkv_dim, hidden});
                    out.push_back({gp + "attn_gate.weight", d.gdn_val_dim, hidden});
                }
                if (bundle.contains(gp + "ssm_beta_alpha.weight")) {
                    out.push_back({gp + "ssm_beta_alpha.weight", 2 * d.gdn_v_heads, hidden});
                } else {
                    out.push_back({gp + "ssm_beta.weight", d.gdn_v_heads, hidden});
                    out.push_back({gp + "ssm_alpha.weight", d.gdn_v_heads, hidden});
                }
                out.push_back({gp + "ssm_out.weight", hidden, d.gdn_val_dim});
            } else {
                const std::string lp = hp + "linear_attn.";
                out.push_back({lp + "in_proj_qkv.weight", d.gdn_qkv_dim, hidden});
                out.push_back({lp + "in_proj_z.weight", d.gdn_val_dim, hidden});
                out.push_back({lp + "in_proj_b.weight", d.gdn_v_heads, hidden});
                out.push_back({lp + "in_proj_a.weight", d.gdn_v_heads, hidden});
                out.push_back({lp + "out_proj.weight", hidden, d.gdn_val_dim});
            }
        }

        if (il == model.ple_layer_idx) {
            if (is_gguf && bundle.contains(gp + "ple_key.weight")) {
                out.push_back({gp + "ple_key.weight", hc_dim, ple_embed_dim});
                out.push_back({gp + "ple_value.weight", hidden, ple_embed_dim});
            } else if (!is_gguf && has_hf_linear(bundle, hp + "ple.key_proj.weight")) {
                out.push_back({hp + "ple.key_proj.weight", hc_dim, ple_embed_dim});
                out.push_back({hp + "ple.value_proj.weight", hidden, ple_embed_dim});
            }
        }

        if (is_gguf) {
            out.push_back({gp + "ffn_gate_shexp.weight", sh_inter, hidden});
            out.push_back({gp + "ffn_up_shexp.weight", sh_inter, hidden});
            out.push_back({gp + "ffn_down_shexp.weight", hidden, sh_inter});
            out.push_back({gp + "ffn_gate_inp_shexp.weight", 1, hidden});
        } else {
            const std::string mp = hp + "mlp.";
            out.push_back({mp + "shared_expert.gate_proj.weight", sh_inter, hidden});
            out.push_back({mp + "shared_expert.up_proj.weight", sh_inter, hidden});
            out.push_back({mp + "shared_expert.down_proj.weight", hidden, sh_inter});
            out.push_back({mp + "shared_expert_gate.weight", 1, hidden});
        }
        if (model.experts > 0) {
            const int moe_inter = model.inter_size > 0 ? model.inter_size : k_moe_inter;
            out.push_back({gp + "ffn_gate_exps.weight", moe_inter, hidden, 0, false, model.experts});
            out.push_back({gp + "ffn_up_exps.weight", moe_inter, hidden, 0, false, model.experts});
            out.push_back({gp + "ffn_down_exps.weight", hidden, moe_inter, 0, false, model.experts});
        }
    }
    return out;
}

}  // namespace

lora::Stack open_adapters(const weights::checkpoint::Bundle& bundle, const ModelConfig& model,
                          std::span<const lora::File> files, bool embed_host, bool is_dynamic) {
    const bool gguf = bundle.container() == weights::Container::gguf;
    std::string prefix = gguf ? std::string{} : weights::probe_hf_prefix(bundle);
    if (!gguf && prefix.empty() && !has_hf_linear(bundle, "embed_tokens.weight") &&
        !bundle.contains("layers.0.input_layernorm.weight")) {
        prefix = "model.";
    }
    const auto embed = gguf ? std::string("token_embd.weight") : prefix + "embed_tokens.weight";
    const auto head = weights::output_weight_name(
        gguf, prefix, embed, [&](std::string_view name) { return has_hf_linear(bundle, name); });
    const auto gdn_k = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const auto gdn_v = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const auto gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const auto gdn_heads = checked::add(checked::mul(2, gdn_k), gdn_v);
    const int idx_q = model.indexer_q_heads > 0 ? model.indexer_q_heads : k_idx_q_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const AdapterDims dims{
        .num_layers = model.num_layers,
        .full_iv = model.full_attn_interval > 0 ? model.full_attn_interval : k_full_interval,
        .q_rows = checked::narrow<int>(checked::mul(2, checked::mul(model.q_heads, model.head_dim))),
        .kv_rows = checked::narrow<int>(checked::mul(model.kv_heads, model.head_dim)),
        .gdn_qkv_dim = checked::narrow<int>(checked::mul(gdn_heads, gdn_hd)),
        .gdn_val_dim = checked::narrow<int>(checked::mul(gdn_v, gdn_hd)),
        .gdn_v_heads = gdn_v,
        .idx_q_rows = checked::narrow<int>(checked::mul(idx_q, idx_hd)),
        .hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank,
    };
    lora::AliasTable aliases =
        build_alias_table(bundle, gguf, prefix, embed, head, dims, is_dynamic);
    auto linears = collect_dense_linears(bundle, gguf, prefix, embed, head, dims, model, embed_host,
                                         is_dynamic);
    if (is_dynamic) {
        for (int il = 0; il < model.num_layers; ++il) {
            const std::string gp = "blk." + std::to_string(il) + ".";
            const std::array<weights::QuantizedProjection::Part, 3> qkv{{
                {bundle.find(gp + "attn_q.weight"), dims.q_rows},
                {bundle.find(gp + "attn_k.weight"), dims.kv_rows},
                {bundle.find(gp + "attn_v.weight"), dims.kv_rows},
            }};
            const bool is_fused =
                is_full_attn(il, dims.full_iv)
                    ? bundle.contains(gp + "attn_qkv.weight") ||
                          weights::QuantizedProjection::pick(qkv, model.hidden, {}).has_value()
                    : bundle.contains(gp + "attn_qkv_gate.weight");
            SEPPIA_CHECK(gguf && is_fused,
                         "qwen4: dynamic LoRA needs a GGUF with attn_qkv_gate, and with attn_qkv or "
                         "attn_q/k/v in one quantized type; layer " + std::to_string(il) +
                             " has neither");
        }
        std::erase_if(linears, [](const lora::Linear& linear) {
            return std::ranges::none_of(
                std::array{".attn_qkv.weight", ".attn_qkv_gate.weight", ".attn_output.weight",
                           ".ssm_out.weight"},
                [&](std::string_view suffix) { return linear.key.ends_with(suffix); });
        });
    }
    if (const auto* file = bundle.gguf()) {
        aliases.expected_arch = file->kv_string("general.architecture").value_or("");
    }
    lora::Stack stack = lora::open(files, linears, &aliases, is_dynamic);
    for (const lora::FileStats& stats : stack.stats) {
        SEPPIA_CHECK(!is_dynamic || stats.skipped_tensors == 0,
                     "qwen4: dynamic LoRA covers the attention projections only, and linear_attn.* only from "
                     "a GGUF adapter, which orders the value heads as the base does; the adapter has " +
                         stats.skipped_samples.front());
    }
    return stack;
}

}  // namespace seppia::models::qwen4
