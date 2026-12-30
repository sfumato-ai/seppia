#include "synthetic/qwen35.h"

#include "core/math.h"
#include "gguf_writer.h"
#include "models/qwen35/arch.h"
#include "models/qwen35/prompt.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace seppia::test::synthetic {
namespace {

constexpr int k_hidden = 256;
constexpr int k_vocab_size = 1024;
constexpr int k_shortlist_size = 256;
constexpr int k_num_layers = 2;
constexpr int k_full_interval = 2;
constexpr int k_q_heads = 4;
constexpr int k_kv_heads = 2;
constexpr int k_head_dim = 128;
constexpr int k_rotary_dim = 64;
constexpr int k_gdn_k_heads = 2;
constexpr int k_gdn_v_heads = 4;
constexpr int k_gdn_head_dim = 128;
constexpr int k_gdn_conv_k = 4;
constexpr int k_inter_size = 256;
constexpr int k_shared_inter_size = 256;
constexpr int k_experts = 4;
constexpr int k_top_k = 2;
constexpr int k_context_tokens = 4096;
constexpr int32_t k_eos_token_id = 2;
constexpr int32_t k_mask_token_id = 3;
constexpr int k_lora_rank = 4;
constexpr int k_dflash_layers = 2;
constexpr int k_dflash_block_size = 8;
constexpr int k_dflash_selector_rank = 128;
constexpr int k_dflash_selector_top_k = 16;

Geometry qwen35_geometry() noexcept {
    Geometry g{};
    g.hidden = k_hidden;
    g.vocab_size = k_vocab_size;
    g.shortlist_size = k_shortlist_size;
    g.num_layers = k_num_layers;
    g.num_visits = k_num_layers;
    g.q_heads = k_q_heads;
    g.kv_heads = k_kv_heads;
    g.head_dim = k_head_dim;
    g.inter_size = k_inter_size;
    g.experts = k_experts;
    g.top_k = k_top_k;
    g.min_long_prompt_tokens = k_min_long_prompt_tokens;
    g.max_vram_bytes = k_max_synthetic_vram_bytes;
    return g;
}

void write_qwen35_gguf(const std::filesystem::path& path, bool with_mtp, uint64_t seed) {
    const uint32_t nextn_layers = with_mtp ? 1u : 0u;
    GgufWriter w;
    w.header(0, 22);
    w.kv_str("general.architecture", "qwen35moe");
    w.kv_u32("qwen35moe.embedding_length", static_cast<uint32_t>(k_hidden));
    w.kv_u32("qwen35moe.block_count", static_cast<uint32_t>(k_num_layers) + nextn_layers);
    w.kv_u32("qwen35moe.attention.head_count", static_cast<uint32_t>(k_q_heads));
    w.kv_u32("qwen35moe.attention.head_count_kv", static_cast<uint32_t>(k_kv_heads));
    w.kv_u32("qwen35moe.attention.key_length", static_cast<uint32_t>(k_head_dim));
    w.kv_u32("qwen35moe.expert_feed_forward_length", static_cast<uint32_t>(k_inter_size));
    w.kv_u32("qwen35moe.expert_shared_feed_forward_length",
             static_cast<uint32_t>(k_shared_inter_size));
    w.kv_u32("qwen35moe.expert_count", static_cast<uint32_t>(k_experts));
    w.kv_u32("qwen35moe.expert_used_count", static_cast<uint32_t>(k_top_k));
    w.kv_u32("qwen35moe.vocab_size", static_cast<uint32_t>(k_vocab_size));
    w.kv_u32("qwen35moe.rope.dimension_count", static_cast<uint32_t>(k_rotary_dim));
    w.kv_f32("qwen35moe.rope.freq_base", 10000000.0f);
    w.kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32("qwen35moe.full_attention_interval", static_cast<uint32_t>(k_full_interval));
    w.kv_u32("qwen35moe.ssm.group_count", static_cast<uint32_t>(k_gdn_k_heads));
    w.kv_u32("qwen35moe.ssm.time_step_rank", static_cast<uint32_t>(k_gdn_v_heads));
    w.kv_u32("qwen35moe.ssm.state_size", static_cast<uint32_t>(k_gdn_head_dim));
    w.kv_u32("qwen35moe.ssm.conv_kernel", static_cast<uint32_t>(k_gdn_conv_k));
    w.kv_u32("qwen35moe.nextn_predict_layers", nextn_layers);
    w.kv_u32("qwen35moe.context_length", static_cast<uint32_t>(k_context_tokens));
    w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(k_eos_token_id));

    const auto h_dim = static_cast<uint64_t>(k_hidden);
    const auto v_dim = static_cast<uint64_t>(k_vocab_size);
    const auto q_dim = static_cast<uint64_t>(k_q_heads * k_head_dim);
    const auto kv_dim = static_cast<uint64_t>(k_kv_heads * k_head_dim);
    const auto hd_dim = static_cast<uint64_t>(k_head_dim);
    const auto e_cnt = static_cast<uint64_t>(k_experts);
    const auto mi_dim = static_cast<uint64_t>(k_inter_size);
    const auto si_dim = static_cast<uint64_t>(k_shared_inter_size);
    const auto gdn_qkv = static_cast<uint64_t>((2 * k_gdn_k_heads + k_gdn_v_heads) * k_gdn_head_dim);
    const auto gdn_val = static_cast<uint64_t>(k_gdn_v_heads * k_gdn_head_dim);
    const auto gdn_vh = static_cast<uint64_t>(k_gdn_v_heads);
    const auto gdn_hd = static_cast<uint64_t>(k_gdn_head_dim);
    const auto gdn_ck = static_cast<uint64_t>(k_gdn_conv_k);

    w.add_det_bf16_tensor("token_embd.weight", {h_dim, v_dim}, seed, 0.15f);
    w.add_det_f32_tensor("output_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
    {
        std::vector<uint16_t> head_vals(static_cast<std::size_t>(v_dim * h_dim));
        for (uint64_t r = 0; r < v_dim; ++r) {
            seed = math::splitmix64(seed);
            const float u = static_cast<float>(seed >> 40) * (1.0f / static_cast<float>(1 << 24));
            const float u2 = u * u;
            const float row_scale = 0.04f + 0.55f * u2 * u2;
            for (uint64_t c = 0; c < h_dim; ++c) {
                head_vals[static_cast<std::size_t>(r * h_dim + c)] =
                    f32_to_bf16(GgufWriter::det_unit_f32(seed) * row_scale);
            }
        }
        w.add_bf16_tensor("output.weight", {h_dim, v_dim}, head_vals);
    }

    const auto add_moe = [&](const std::string& gp) {
        w.add_det_bf16_tensor(gp + "ffn_gate_inp.weight", {h_dim, e_cnt}, seed, 0.08f);
        w.add_det_bf16_tensor(gp + "ffn_gate_exps.weight", {h_dim, mi_dim, e_cnt}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_exps.weight", {h_dim, mi_dim, e_cnt}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_exps.weight", {mi_dim, h_dim, e_cnt}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_shexp.weight", {h_dim, si_dim}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_up_shexp.weight", {h_dim, si_dim}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_down_shexp.weight", {si_dim, h_dim}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ffn_gate_inp_shexp.weight", {h_dim, 1}, seed, 0.04f);
    };

    const auto add_gdn_layer = [&](int layer_idx) {
        const std::string gp = "blk." + std::to_string(layer_idx) + ".";
        w.add_det_f32_tensor(gp + "attn_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "post_attention_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "attn_qkv.weight", {h_dim, gdn_qkv}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "attn_gate.weight", {h_dim, gdn_val}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ssm_beta.weight", {h_dim, gdn_vh}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "ssm_alpha.weight", {h_dim, gdn_vh}, seed, 0.04f);
        w.add_det_f32_tensor(gp + "ssm_conv1d.weight", {gdn_ck, gdn_qkv}, seed, 0.05f);
        w.add_det_f32_tensor(gp + "ssm_a", {gdn_vh}, seed, 0.1f, -0.5f);
        w.add_det_f32_tensor(gp + "ssm_dt.bias", {gdn_vh}, seed, 0.05f);
        w.add_det_f32_tensor(gp + "ssm_norm.weight", {gdn_hd}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "ssm_out.weight", {gdn_val, h_dim}, seed, 0.04f);
        add_moe(gp);
    };

    const auto add_full_layer = [&](int layer_idx) {
        const std::string gp = "blk." + std::to_string(layer_idx) + ".";
        w.add_det_f32_tensor(gp + "attn_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "post_attention_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "attn_qkv.weight", {h_dim, q_dim * 2 + 2 * kv_dim}, seed, 0.04f);
        w.add_det_bf16_tensor(gp + "attn_output.weight", {q_dim, h_dim}, seed, 0.04f);
        w.add_det_f32_tensor(gp + "attn_q_norm.weight", {hd_dim}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(gp + "attn_k_norm.weight", {hd_dim}, seed, 0.1f, 1.0f);
        add_moe(gp);
    };

    for (int layer_idx = 0; layer_idx < k_num_layers; ++layer_idx) {
        if (models::qwen35::is_full_layer(layer_idx, k_full_interval)) {
            add_full_layer(layer_idx);
        } else {
            add_gdn_layer(layer_idx);
        }
    }

    if (with_mtp) {
        const std::string mp = "blk." + std::to_string(k_num_layers) + ".";
        w.add_det_f32_tensor(mp + "nextn.enorm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(mp + "nextn.hnorm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_q8_0_tensor(mp + "nextn.eh_proj.weight", {2 * h_dim, h_dim}, seed, 0.04f);
        w.add_det_f32_tensor(mp + "nextn.shared_head_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
        add_full_layer(k_num_layers);
    }

    w.emit_tensors(32);
    w.write_to(path);
}

void write_qwen35_dflash2_q8_gguf(const std::filesystem::path& path, uint64_t seed) {
    std::filesystem::create_directories(path.parent_path());
    constexpr std::array<int32_t, 2> k_target_layers_1based = {1, 2};
    GgufWriter w;
    w.header(0, 19);
    w.kv_str("general.architecture", "dflash");
    w.kv_str("dflash.target_architecture", "qwen35");
    w.kv_u32("dflash.block_count", static_cast<uint32_t>(k_dflash_layers));
    w.kv_u32("dflash.embedding_length", static_cast<uint32_t>(k_hidden));
    w.kv_u32("dflash.feed_forward_length", static_cast<uint32_t>(k_inter_size));
    w.kv_u32("dflash.attention.head_count", static_cast<uint32_t>(k_q_heads));
    w.kv_u32("dflash.attention.head_count_kv", static_cast<uint32_t>(k_kv_heads));
    w.kv_u32("dflash.attention.key_length", static_cast<uint32_t>(k_head_dim));
    w.kv_u32("dflash.attention.sliding_window", 0u);
    w.kv_bool("dflash.attention.causal", false);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32("dflash.rope.freq_base", 10000000.0f);
    w.kv_u32("dflash.block_size", static_cast<uint32_t>(k_dflash_block_size));
    w.kv_u32("dflash.selector_rank", static_cast<uint32_t>(k_dflash_selector_rank));
    w.kv_u32("dflash.selector_top_k", static_cast<uint32_t>(k_dflash_selector_top_k));
    w.kv_u32("dflash.vocab_size", static_cast<uint32_t>(k_vocab_size));
    w.kv_u32("dflash.num_target_layers", static_cast<uint32_t>(k_num_layers));
    w.kv_u32("dflash.mask_token_id", static_cast<uint32_t>(k_mask_token_id));
    w.kv_i32_array("dflash.target_layers", k_target_layers_1based);

    const auto h_dim = static_cast<uint64_t>(k_hidden);
    const auto tap_cols = static_cast<uint64_t>(k_target_layers_1based.size() * k_hidden);
    const auto v_dim = static_cast<uint64_t>(k_vocab_size);
    const auto rank_dim = static_cast<uint64_t>(k_dflash_selector_rank);
    const auto q_dim = static_cast<uint64_t>(k_q_heads * k_head_dim);
    const auto kv_dim = static_cast<uint64_t>(k_kv_heads * k_head_dim);
    const auto hd_dim = static_cast<uint64_t>(k_head_dim);
    const auto inter_dim = static_cast<uint64_t>(k_inter_size);

    w.add_det_q8_0_tensor("fc.weight", {tap_cols, h_dim}, seed, 0.04f);
    w.add_det_bf16_tensor("enc.output_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
    w.add_det_bf16_tensor("output_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
    w.add_det_q8_0_tensor("selector_hidden.weight", {h_dim, rank_dim}, seed, 0.04f);
    w.add_det_bf16_tensor("selector_predecessor.weight", {rank_dim, v_dim}, seed, 0.06f);
    w.add_det_bf16_tensor("selector_successor.weight", {rank_dim, v_dim}, seed, 0.06f);

    for (int layer_idx = 0; layer_idx < k_dflash_layers; ++layer_idx) {
        const std::string gp = "blk." + std::to_string(layer_idx) + ".";
        w.add_det_bf16_tensor(gp + "attn_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "ffn_norm.weight", {h_dim}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "attn_q_norm.weight", {hd_dim}, seed, 0.1f, 1.0f);
        w.add_det_bf16_tensor(gp + "attn_k_norm.weight", {hd_dim}, seed, 0.1f, 1.0f);
        w.add_det_q8_0_tensor(gp + "attn_q.weight", {h_dim, q_dim}, seed, 0.04f);
        w.add_det_q8_0_tensor(gp + "attn_k.weight", {h_dim, kv_dim}, seed, 0.04f);
        w.add_det_q8_0_tensor(gp + "attn_v.weight", {h_dim, kv_dim}, seed, 0.04f);
        w.add_det_q8_0_tensor(gp + "attn_output.weight", {q_dim, h_dim}, seed, 0.04f);
        w.add_det_q8_0_tensor(gp + "ffn_gate.weight", {h_dim, inter_dim}, seed, 0.04f);
        w.add_det_q8_0_tensor(gp + "ffn_up.weight", {h_dim, inter_dim}, seed, 0.04f);
        w.add_det_q8_0_tensor(gp + "ffn_down.weight", {inter_dim, h_dim}, seed, 0.04f);
    }

    w.emit_tensors(32);
    w.write_to(path);
}

void write_qwen35_lora_gguf(const std::filesystem::path& path, float alpha, uint64_t seed,
                            float scale) {
    GgufWriter w;
    w.header(0, 4);
    w.kv_str("general.type", "adapter");
    w.kv_str("adapter.type", "lora");
    w.kv_str("general.architecture", "qwen35moe");
    w.kv_f32("adapter.lora.alpha", alpha);

    const auto rank = static_cast<uint64_t>(k_lora_rank);
    const auto h_dim = static_cast<uint64_t>(k_hidden);
    const auto gdn_val = static_cast<uint64_t>(k_gdn_v_heads * k_gdn_head_dim);
    const auto q_dim = static_cast<uint64_t>(k_q_heads * k_head_dim);
    const auto sh_dim = static_cast<uint64_t>(k_shared_inter_size);

    w.add_det_f32_tensor("blk.0.ssm_out.weight.lora_a", {gdn_val, rank}, seed, scale);
    w.add_det_f32_tensor("blk.0.ssm_out.weight.lora_b", {rank, h_dim}, seed, scale);
    w.add_det_f32_tensor("blk.0.ffn_down_shexp.weight.lora_a", {sh_dim, rank}, seed, scale);
    w.add_det_f32_tensor("blk.0.ffn_down_shexp.weight.lora_b", {rank, h_dim}, seed, scale);
    w.add_det_f32_tensor("blk.1.attn_output.weight.lora_a", {q_dim, rank}, seed, scale);
    w.add_det_f32_tensor("blk.1.attn_output.weight.lora_b", {rank, h_dim}, seed, scale);

    w.emit_tensors(32);
    w.write_to(path);
}

CheckpointPaths qwen35_write_checkpoint(const std::filesystem::path& out_dir,
                                        const BuildOptions& opts) {
    std::filesystem::create_directories(out_dir);
    CheckpointPaths cp{};
    cp.model_path = out_dir / "qwen35.gguf";
    cp.eos_token_id = k_eos_token_id;
    cp.image_placeholder_token_id = -1;

    uint64_t s = opts.seed ? opts.seed : 0x5E991A35ULL;
    write_qwen35_gguf(cp.model_path, opts.with_native_drafter, s);

    if (opts.with_quantized_drafter) {
        const std::filesystem::path qpath = out_dir / "quant_drafter" / "qwen35_dflash2_q8_0.gguf";
        write_qwen35_dflash2_q8_gguf(qpath, math::splitmix64(s ^ 0xD7A542001ULL));
        cp.dflash2_drafter_path = qpath;
        cp.quantized_drafter_path = qpath;
        cp.quantized_drafter_kind = spec::Kind::dflash2;
    }

    if (opts.with_lora) {
        const std::filesystem::path lora_a = out_dir / "lora_a.gguf";
        const std::filesystem::path lora_b = out_dir / "lora_b.gguf";
        write_qwen35_lora_gguf(lora_a, 8.0f, math::splitmix64(s ^ 0x107AA001ULL), 0.08f);
        write_qwen35_lora_gguf(lora_b, 16.0f, math::splitmix64(s ^ 0x107AB002ULL), 0.14f);
        cp.lora_a_path = lora_a;
        cp.lora_b_path = lora_b;
    }

    cp.prompt_seed_tokens.reserve(64);
    uint64_t tok_seed = math::splitmix64(s ^ 0x900DF00DULL);
    for (int i = 0; i < 64; ++i) {
        tok_seed = math::splitmix64(tok_seed);
        const int32_t tok = static_cast<int32_t>(32u + (tok_seed % static_cast<uint64_t>(k_vocab_size - 64)));
        cp.prompt_seed_tokens.push_back(tok);
    }
    return cp;
}

ChatSamples qwen35_chat_samples() {
    const text::ChatDialect& dialect = models::qwen35::chat_dialect();
    ChatSamples out{};
    out.chat_template = std::string(dialect.fallback_template);
    out.special_tokens = {
        std::string(models::qwen35::k_im_start),
        std::string(models::qwen35::k_im_end),
        std::string(models::qwen35::k_endoftext),
        std::string(models::qwen35::k_think_open),
        std::string(models::qwen35::k_think_close),
        std::string(models::qwen35::k_tool_open),
        std::string(models::qwen35::k_tool_close),
        "<|vision_start|>",
        "<|vision_end|>",
        std::string(models::qwen35::k_image_pad),
        "<|video_pad|>",
    };
    out.think_commentary_tool_raw =
        "Need to look up Rome weather first.\n"
        "</think>\n\n"
        "Checking the weather in Rome now.\n"
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\n"
        "Rome\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>";
    out.no_think_tool_raw =
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\n"
        "Rome\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>";
    out.expected_tool_name = "get_weather";
    out.expected_tool_arg_val = "Rome";
    out.expected_think_substr = "Need to look up Rome weather";
    out.expected_commentary_substr = "Checking the weather in Rome";
    out.has_recipient_xml_binding = false;
    return out;
}

}  // namespace

const SyntheticFamily& qwen35_synthetic() noexcept {
    static constexpr SyntheticFamily k_family{
        .id = models::ArchFamily::qwen35,
        .name = "qwen35",
        .ready = true,
        .geometry = &qwen35_geometry,
        .write_checkpoint = &qwen35_write_checkpoint,
        .chat_samples = &qwen35_chat_samples,
        .max_observe_rows = 32,
    };
    return k_family;
}

}  // namespace seppia::test::synthetic
