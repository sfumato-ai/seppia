#include "models/qwen4/adapters.h"

#include "core/check.h"
#include "core/checked.h"
#include "models/common/exl3_host.h"
#include "models/common/weight_layout.h"
#include "models/qwen4/arch.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::qwen4 {

bool has_hf_linear(const checkpoint::Bundle& bundle, std::string_view weight_name) {
    return model::has_dense_weight(bundle, weight_name) ||
           model::has_exl3_module(bundle, lora::strip_weight_suffix(weight_name));
}

std::string detect_hf_prefix(const checkpoint::Bundle& bundle) {
    if (bundle.container() == weights::Container::gguf) return {};
    return has_hf_linear(bundle, "model.language_model.embed_tokens.weight")
               ? "model.language_model." : "model.";
}

namespace {

struct LoraMap {
    const checkpoint::Bundle* bundle = nullptr;
    bool is_gguf = false;
    bool fuse_attn = false;
    std::string hf_prefix;
    std::string embed_name;
    std::string head_name;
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

std::optional<lora::Alias> resolve_lora_alias(const void* ctx, std::string_view raw_key) {
    const auto& m = *static_cast<const LoraMap*>(ctx);
    const std::string_view key = lora::strip_weight_suffix(raw_key);

    if (key == "lm_head" || key == "output") return lora::Alias{m.head_name, 0, false};
    if (key == "embed_tokens" || key == "token_embd") return lora::Alias{m.embed_name, 0, false};
    if (key == "output_hc_up" || key == "hyper_connection_mixer.input_mix_weight_up") {
        return lora::Alias{m.is_gguf ? std::string("output_hc_up.weight")
                                     : (m.hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight"),
                           0, false};
    }
    if (key == "output_hc_down" || key == "hyper_connection_mixer.input_mix_weight_down") {
        return lora::Alias{m.is_gguf ? std::string("output_hc_down.weight")
                                     : (m.hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight"),
                           0, false};
    }

    int il = 0;
    std::string_view part;
    if (!lora::parse_layer_key(key, m.num_layers, il, part)) return std::nullopt;
    const std::string gp = "blk." + std::to_string(il) + ".";
    const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
    auto target = [&](std::string_view g, std::string_view h) -> std::string {
        return m.is_gguf ? (gp + std::string(g)) : (hp + std::string(h));
    };

    if (is_full_attn(il, m.full_iv)) {
        const bool fused_qkv =
            m.fuse_attn || (m.is_gguf && m.bundle->contains(gp + "attn_qkv.weight"));
        if (part == "attn_q" || part == "self_attn.q_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_q.weight", "self_attn.q_proj.weight"),
                               0, false, m.fuse_attn ? m.q_rows : 0};
        }
        if (part == "attn_k" || part == "self_attn.k_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_k.weight", "self_attn.k_proj.weight"),
                               fused_qkv ? m.q_rows : 0, false, m.fuse_attn ? m.kv_rows : 0};
        }
        if (part == "attn_v" || part == "self_attn.v_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_v.weight", "self_attn.v_proj.weight"),
                               fused_qkv ? (m.q_rows + m.kv_rows) : 0, false,
                               m.fuse_attn ? m.kv_rows : 0};
        }
        if (part == "attn_output" || part == "self_attn.o_proj") {
            return lora::Alias{target("attn_output.weight", "self_attn.o_proj.weight"), 0, false};
        }
        if (part == "indexer.q_proj" || part == "self_attn.indexer.q_proj") {
            return lora::Alias{target("indexer.q_proj.weight", "self_attn.indexer.index_qk_proj.weight"),
                               0, false};
        }
        if (part == "indexer.k_proj" || part == "self_attn.indexer.k_proj") {
            return lora::Alias{target("indexer.k_proj.weight", "self_attn.indexer.index_qk_proj.weight"),
                               m.is_gguf ? 0 : m.idx_q_rows, false};
        }
    } else {
        const bool fused_qkv_z = m.is_gguf && m.bundle->contains(gp + "attn_qkv_gate.weight");
        const bool fused_ba = m.is_gguf && m.bundle->contains(gp + "ssm_beta_alpha.weight");
        SEPPIA_CHECK(!m.fuse_attn || !part.starts_with("linear_attn."),
                     "qwen4: a GGUF orders the value heads differently than a PEFT adapter; convert "
                     "the adapter to GGUF: " + std::string(raw_key));
        if (part == "attn_qkv" || part == "linear_attn.in_proj_qkv") {
            return lora::Alias{fused_qkv_z ? (gp + "attn_qkv_gate.weight")
                                           : target("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
                               0, false, m.fuse_attn ? m.gdn_qkv_dim : 0};
        }
        if (part == "attn_gate" || part == "linear_attn.in_proj_z") {
            return lora::Alias{fused_qkv_z ? (gp + "attn_qkv_gate.weight")
                                           : target("attn_gate.weight", "linear_attn.in_proj_z.weight"),
                               fused_qkv_z ? m.gdn_qkv_dim : 0, false,
                               m.fuse_attn ? m.gdn_val_dim : 0};
        }
        if (part == "linear_attn.in_proj_qkvz" && fused_qkv_z) {
            return lora::Alias{gp + "attn_qkv_gate.weight", 0, false};
        }
        if (part == "ssm_beta" || part == "linear_attn.in_proj_b") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_beta.weight", "linear_attn.in_proj_b.weight"),
                               0, false};
        }
        if (part == "ssm_alpha" || part == "linear_attn.in_proj_a") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
                               fused_ba ? m.gdn_v_heads : 0, false};
        }
        if (part == "ssm_out" || part == "linear_attn.out_proj") {
            return lora::Alias{target("ssm_out.weight", "linear_attn.out_proj.weight"), 0, false};
        }
    }

    if (part == "ffn_gate_shexp" || part == "mlp.shared_expert.gate_proj" ||
        part == "mlp.gate_proj") {
        return lora::Alias{target("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                           0, false};
    }
    if (part == "ffn_up_shexp" || part == "mlp.shared_expert.up_proj" || part == "mlp.up_proj") {
        return lora::Alias{target("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                           0, false};
    }
    if (part == "ffn_down_shexp" || part == "mlp.shared_expert.down_proj" ||
        part == "mlp.down_proj") {
        return lora::Alias{target("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
                           0, false};
    }
    if (part == "ffn_gate_inp_shexp" || part == "mlp.shared_expert_gate") {
        return lora::Alias{target("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
                           0, false};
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
    auto map_hc = [&](std::string_view g_pfx, std::string_view h_pfx) -> std::optional<lora::Alias> {
        const std::string fused_name = gp + std::string(g_pfx) + "_down_inject.weight";
        const bool fused_di = m.is_gguf && m.bundle->contains(fused_name);
        if (part == std::string(g_pfx) + "_up" ||
            part == std::string(h_pfx) + ".input_mix_weight_up") {
            return lora::Alias{target(std::string(g_pfx) + "_up.weight",
                                      std::string(h_pfx) + ".input_mix_weight_up.weight"),
                               0, false};
        }
        if (part == std::string(g_pfx) + "_down" ||
            part == std::string(h_pfx) + ".input_mix_weight_down") {
            return lora::Alias{fused_di ? fused_name
                                        : target(std::string(g_pfx) + "_down.weight",
                                                 std::string(h_pfx) + ".input_mix_weight_down.weight"),
                               0, false};
        }
        if (part == std::string(g_pfx) + "_inject" ||
            part == std::string(h_pfx) + ".block_inject_weight") {
            return lora::Alias{fused_di ? fused_name
                                        : target(std::string(g_pfx) + "_inject.weight",
                                                 std::string(h_pfx) + ".block_inject_weight.weight"),
                               fused_di ? m.hc_lowrank : 0, false};
        }
        return std::nullopt;
    };
    if (auto a = map_hc("hc_attn", "attn_hyper_connection")) return a;
    if (auto a = map_hc("hc_ffn", "mlp_hyper_connection")) return a;
    return std::nullopt;
}

std::vector<lora::Linear> collect_dense_linears(const LoraMap& m, const ModelConfig& model,
                                                bool is_embed_host) {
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
    out.reserve(static_cast<std::size_t>(m.num_layers) * 16 + 8);
    if (!is_embed_host || m.head_name == m.embed_name) {
        out.push_back({m.embed_name, vocab, hidden});
    }
    if (m.head_name != m.embed_name) {
        out.push_back({m.head_name, vocab, hidden});
    }
    if (m.is_gguf) {
        out.push_back({"output_hc_up.weight", hc_dim, m.hc_lowrank});
        out.push_back({"output_hc_down.weight", m.hc_lowrank, hc_dim});
    } else {
        out.push_back({m.hf_prefix + "hyper_connection_mixer.input_mix_weight_up.weight", hc_dim,
                       m.hc_lowrank});
        out.push_back({m.hf_prefix + "hyper_connection_mixer.input_mix_weight_down.weight",
                       m.hc_lowrank, hc_dim});
    }

    for (int il = 0; il < m.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
        auto add_hc = [&](std::string_view g_pfx, std::string_view h_pfx) {
            if (m.is_gguf) {
                const std::string p = gp + std::string(g_pfx);
                out.push_back({p + "_up.weight", hc_dim, m.hc_lowrank});
                if (m.bundle->contains(p + "_down_inject.weight")) {
                    out.push_back({p + "_down_inject.weight", m.hc_lowrank + hc_count, hc_dim});
                } else {
                    out.push_back({p + "_down.weight", m.hc_lowrank, hc_dim});
                    out.push_back({p + "_inject.weight", hc_count, hc_dim});
                }
            } else {
                const std::string p = hp + std::string(h_pfx) + ".";
                out.push_back({p + "input_mix_weight_up.weight", hc_dim, m.hc_lowrank});
                out.push_back({p + "input_mix_weight_down.weight", m.hc_lowrank, hc_dim});
                out.push_back({p + "block_inject_weight.weight", hc_count, hc_dim});
            }
        };
        add_hc("hc_attn", "attn_hyper_connection");
        add_hc("hc_ffn", "mlp_hyper_connection");

        if (is_full_attn(il, m.full_iv)) {
            if (m.is_gguf) {
                if (m.fuse_attn || m.bundle->contains(gp + "attn_qkv.weight")) {
                    out.push_back({gp + "attn_qkv.weight", m.q_rows + 2 * m.kv_rows, hidden});
                } else {
                    out.push_back({gp + "attn_q.weight", m.q_rows, hidden});
                    out.push_back({gp + "attn_k.weight", m.kv_rows, hidden});
                    out.push_back({gp + "attn_v.weight", m.kv_rows, hidden});
                }
                out.push_back({gp + "attn_output.weight", hidden, q_heads * head_dim});
                out.push_back({gp + "indexer.q_proj.weight", m.idx_q_rows, hidden});
                out.push_back({gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd, hidden});
            } else {
                const std::string ap = hp + "self_attn.";
                out.push_back({ap + "q_proj.weight", m.q_rows, hidden});
                out.push_back({ap + "k_proj.weight", m.kv_rows, hidden});
                out.push_back({ap + "v_proj.weight", m.kv_rows, hidden});
                out.push_back({ap + "o_proj.weight", hidden, q_heads * head_dim});
                out.push_back({ap + "indexer.index_qk_proj.weight",
                               m.idx_q_rows + idx_kv_heads * idx_hd, hidden});
            }
        } else {
            if (m.is_gguf) {
                if (m.bundle->contains(gp + "attn_qkv_gate.weight")) {
                    const int qkvz_rows = m.gdn_qkv_dim + m.gdn_val_dim;
                    const int stacked_ba_rows = m.fuse_attn ? 2 * m.gdn_v_heads : 0;
                    out.push_back({gp + "attn_qkv_gate.weight", qkvz_rows + stacked_ba_rows, hidden,
                                   qkvz_rows});
                } else {
                    out.push_back({gp + "attn_qkv.weight", m.gdn_qkv_dim, hidden});
                    out.push_back({gp + "attn_gate.weight", m.gdn_val_dim, hidden});
                }
                if (m.bundle->contains(gp + "ssm_beta_alpha.weight")) {
                    out.push_back({gp + "ssm_beta_alpha.weight", 2 * m.gdn_v_heads, hidden});
                } else {
                    out.push_back({gp + "ssm_beta.weight", m.gdn_v_heads, hidden});
                    out.push_back({gp + "ssm_alpha.weight", m.gdn_v_heads, hidden});
                }
                out.push_back({gp + "ssm_out.weight", hidden, m.gdn_val_dim});
            } else {
                const std::string lp = hp + "linear_attn.";
                out.push_back({lp + "in_proj_qkv.weight", m.gdn_qkv_dim, hidden});
                out.push_back({lp + "in_proj_z.weight", m.gdn_val_dim, hidden});
                out.push_back({lp + "in_proj_b.weight", m.gdn_v_heads, hidden});
                out.push_back({lp + "in_proj_a.weight", m.gdn_v_heads, hidden});
                out.push_back({lp + "out_proj.weight", hidden, m.gdn_val_dim});
            }
        }

        if (il == model.ple_layer_idx) {
            if (m.is_gguf && m.bundle->contains(gp + "ple_key.weight")) {
                out.push_back({gp + "ple_key.weight", hc_dim, ple_embed_dim});
                out.push_back({gp + "ple_value.weight", hidden, ple_embed_dim});
            } else if (!m.is_gguf && has_hf_linear(*m.bundle, hp + "ple.key_proj.weight")) {
                out.push_back({hp + "ple.key_proj.weight", hc_dim, ple_embed_dim});
                out.push_back({hp + "ple.value_proj.weight", hidden, ple_embed_dim});
            }
        }

        if (m.is_gguf) {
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
            out.push_back({gp + "ffn_gate_exps.weight", moe_inter, hidden, 0, false,
                           model.experts});
            out.push_back({gp + "ffn_up_exps.weight", moe_inter, hidden, 0, false,
                           model.experts});
            out.push_back({gp + "ffn_down_exps.weight", hidden, moe_inter, 0, false,
                           model.experts});
        }
    }
    return out;
}

}  // namespace

lora::Stack open_adapters(const checkpoint::Bundle& bundle, const ModelConfig& model,
                          lora::AdapterFiles files, bool embed_host, lora::Apply apply) {
    const bool gguf = bundle.container() == weights::Container::gguf;
    const auto prefix = gguf ? std::string{} : detect_hf_prefix(bundle);
    const auto embed = gguf ? std::string("token_embd.weight") : prefix + "embed_tokens.weight";
    const auto head = model::output_weight_name(
        gguf, prefix, embed, [&](std::string_view name) { return has_hf_linear(bundle, name); });
    const auto gdn_k = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const auto gdn_v = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const auto gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const auto gdn_heads = checked::add(checked::mul(2, gdn_k), gdn_v);
    const int idx_q = model.indexer_q_heads > 0 ? model.indexer_q_heads : k_idx_q_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const LoraMap aliases{
        .bundle = &bundle,
        .is_gguf = gguf,
        .fuse_attn = apply == lora::Apply::dynamic,
        .hf_prefix = prefix,
        .embed_name = embed,
        .head_name = head,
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
    auto linears = collect_dense_linears(aliases, model, embed_host);
    if (aliases.fuse_attn) {
        for (int il = 0; il < model.num_layers; ++il) {
            const std::string gp = "blk." + std::to_string(il) + ".";
            const std::array<model::QuantizedProjection::Part, 3> qkv{{
                {bundle.find(gp + "attn_q.weight"), aliases.q_rows},
                {bundle.find(gp + "attn_k.weight"), aliases.kv_rows},
                {bundle.find(gp + "attn_v.weight"), aliases.kv_rows},
            }};
            const bool is_fused =
                is_full_attn(il, aliases.full_iv)
                    ? bundle.contains(gp + "attn_qkv.weight") ||
                          model::QuantizedProjection::select(qkv, model.hidden, {}).has_value()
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
    lora::KeyOps policy{};
    policy.ctx = &aliases;
    policy.alias = &resolve_lora_alias;
    if (const auto* file = bundle.gguf()) {
        policy.expected_arch = file->kv_string("general.architecture").value_or("");
    }
    std::vector<lora::File> sources;
    for (const auto& [path, scale] : files) sources.push_back({path, scale, apply});
    lora::Stack stack = lora::open(sources, linears, std::move(policy));
    for (const lora::FileStats& stats : stack.stats) {
        SEPPIA_CHECK(!aliases.fuse_attn || stats.skipped_tensors == 0,
                     "qwen4: dynamic LoRA covers the attention projections only, but the adapter has " +
                         stats.skipped_samples.front());
    }
    return stack;
}

}  // namespace seppia::models::qwen4
