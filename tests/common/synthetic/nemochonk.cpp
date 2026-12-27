#include "synthetic/nemochonk.h"

#include "core/math.h"
#include "gguf_writer.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/prompt.h"
#include "nemochonk_chat_fixture.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test::synthetic {
namespace {

namespace nc = seppia::models::nemochonk;

constexpr int k_hidden = 256;
constexpr int k_vocab = 1024;
constexpr int k_trunk_blocks = 2;
constexpr int k_q_heads = 2;
constexpr int k_kv_heads = 1;
constexpr int k_head_dim = nc::k_head_dim;
constexpr int k_dense_inter = 256;
constexpr int k_moe_inter = 256;
constexpr int k_moe_latent = 256;
constexpr int k_experts = 4;
constexpr int k_top_k = 2;
constexpr int k_gdp_heads = 1;
constexpr int k_gdp_qk = nc::k_gdp_qk_dim;
constexpr int k_gdp_v = nc::k_gdp_v_dim;
constexpr int k_gdp_r = nc::k_gdp_householder;
constexpr int k_conv_k = nc::k_gdp_conv_k;
constexpr int k_ch_gdp = nc::gdp_channels(k_gdp_heads, k_gdp_qk, k_gdp_v, k_gdp_r);
constexpr int k_idx_heads = 2;
constexpr int k_idx_dim = nc::k_idx_dim;
constexpr int k_idx_topk = 128;

constexpr int k_vis_layers = 1;
constexpr int k_vis_hidden = 256;
constexpr int k_vis_heads = 4;
constexpr int k_vis_ffn = 256;
constexpr int k_vis_patch = nc::k_vision_patch_size;
constexpr int k_vis_merge = nc::k_vision_spatial_merge;
constexpr int k_vis_max_img = 224;

Geometry nemochonk_geometry() noexcept {
    Geometry g{};
    g.hidden = k_hidden;
    g.vocab_size = k_vocab;
    g.shortlist_size = 256;
    g.num_layers = k_trunk_blocks;
    g.num_visits = k_trunk_blocks;
    g.q_heads = k_q_heads;
    g.kv_heads = k_kv_heads;
    g.head_dim = k_head_dim;
    g.inter_size = k_moe_inter;
    g.experts = k_experts;
    g.top_k = k_top_k;
    g.min_long_prompt_tokens = k_min_long_prompt_tokens;
    g.max_vram_bytes = k_max_synthetic_vram_bytes;
    return g;
}

void patch_kv_count(GgufWriter& w, uint64_t kv_count) noexcept {
    std::memcpy(w.buf.data() + 16, &kv_count, sizeof(kv_count));
}

void add_const_f32(GgufWriter& w, std::string_view name, std::initializer_list<uint64_t> ne,
                   float val) {
    const std::vector<float> vals(GgufWriter::ne_elems(ne), val);
    w.add_f32_tensor(name, ne, vals);
}

void add_wide_hc(GgufWriter& w, const std::string& pfx, std::string_view kind) {
    const std::array<float, 3> rw{0.33f, 0.33f, 0.34f};
    w.add_f32_tensor(pfx + "hc_" + std::string(kind) + "_read.weight", {3}, rw);
    w.add_f32_tensor(pfx + "hc_" + std::string(kind) + "_write.weight", {3}, rw);
    const std::array<float, 9> mix{
        0.95f, 0.0f, 0.0f,
        0.0f, 0.95f, 0.0f,
        0.0f, 0.0f, 0.95f,
    };
    w.add_f32_tensor(pfx + "hc_" + std::string(kind) + "_mix.weight", {3, 3}, mix);
}

void add_matrix(GgufWriter& w, std::string_view name, std::initializer_list<uint64_t> ne,
                uint64_t& seed, float scale, bool quantized) {
    if (quantized) {
        w.add_det_q8_0_tensor(name, ne, seed, scale);
    } else {
        w.add_det_bf16_tensor(name, ne, seed, scale);
    }
}

void add_token_embd_bf16(GgufWriter& w, uint64_t& seed) {
    std::vector<uint16_t> vals(static_cast<std::size_t>(k_vocab) * k_hidden);
    for (int r = 0; r < k_vocab; ++r) {
        const int grp = (r * 7 + 3) % 64;
        for (int c = 0; c < k_hidden; ++c) {
            float v = GgufWriter::det_unit_f32(seed) * 0.08f;
            if (c >= grp * 4 && c < grp * 4 + 4) {
                v += 0.85f;
            }
            vals[static_cast<std::size_t>(r) * k_hidden + static_cast<std::size_t>(c)] =
                f32_to_bf16(v);
        }
    }
    w.add_bf16_tensor("token_embd.weight", {k_hidden, k_vocab}, vals);
}

void add_lm_head_bf16(GgufWriter& w, uint64_t& seed) {
    std::vector<uint16_t> vals(static_cast<std::size_t>(k_vocab) * k_hidden);
    for (int r = 0; r < k_vocab; ++r) {
        for (int c = 0; c < k_hidden; ++c) {
            float v = GgufWriter::det_unit_f32(seed) * 0.02f;
            vals[static_cast<std::size_t>(r) * k_hidden + static_cast<std::size_t>(c)] =
                f32_to_bf16(v);
        }
    }
    for (int k = 0; k < 64; ++k) {
        const int row = 16 + k * 15;
        const float boost = 0.75f + 0.01f * static_cast<float>(k);
        for (int j = 0; j < 4; ++j) {
            const int col = (k * 4 + j) % k_hidden;
            const std::size_t idx =
                static_cast<std::size_t>(row) * k_hidden + static_cast<std::size_t>(col);
            vals[idx] = f32_to_bf16(bf16_to_f32(vals[idx]) + boost);
        }
    }
    w.add_bf16_tensor("output.weight", {k_hidden, k_vocab}, vals);
}

void add_gdp_block(GgufWriter& w, int b, uint64_t& seed) {
    const std::string p = "blk." + std::to_string(b) + ".";
    add_wide_hc(w, p, "attn");
    add_const_f32(w, p + "attn_norm.weight", {k_hidden}, 1.0f);
    w.add_det_bf16_tensor(p + "attn_q.weight", {k_hidden, k_gdp_heads * k_gdp_qk}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "attn_k.weight", {k_hidden, k_gdp_r * k_gdp_heads * k_gdp_qk}, seed,
                          0.04f);
    w.add_det_bf16_tensor(p + "attn_v.weight", {k_hidden, k_gdp_r * k_gdp_heads * k_gdp_v}, seed,
                          0.04f);
    w.add_det_bf16_tensor(p + "attn_gate.weight", {k_hidden, k_gdp_heads * k_gdp_v}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "ssm_alpha.weight", {k_hidden, k_gdp_heads}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "ssm_beta.weight", {k_hidden, k_gdp_r * k_gdp_heads}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "attn_output.weight", {k_gdp_heads * k_gdp_v, k_hidden}, seed, 0.04f);
    w.add_det_f32_tensor(p + "ssm_conv1d.weight", {k_conv_k, k_ch_gdp}, seed, 0.05f, 0.05f);
    add_const_f32(w, p + "ssm_a.weight", {k_gdp_heads}, -0.5f);
    add_const_f32(w, p + "ssm_dt.bias", {k_gdp_heads}, 0.1f);
    add_const_f32(w, p + "ssm_norm.weight", {k_gdp_heads * k_gdp_v}, 1.0f);
}

void add_dsa_block(GgufWriter& w, int b, uint64_t& seed) {
    const std::string p = "blk." + std::to_string(b) + ".";
    add_wide_hc(w, p, "attn");
    add_const_f32(w, p + "attn_norm.weight", {k_hidden}, 1.0f);
    w.add_det_bf16_tensor(p + "attn_q.weight", {k_hidden, k_q_heads * k_head_dim}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "attn_k.weight", {k_hidden, k_kv_heads * k_head_dim}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "attn_v.weight", {k_hidden, k_kv_heads * k_head_dim}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "attn_output.weight", {k_q_heads * k_head_dim, k_hidden}, seed,
                          0.04f);
    w.add_det_bf16_tensor(p + "indexer.attn_q_b.weight", {k_hidden, k_idx_heads * k_idx_dim}, seed,
                          0.04f);
    w.add_det_bf16_tensor(p + "indexer.attn_k.weight", {k_hidden, k_idx_dim}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "indexer.proj.weight", {k_hidden, k_idx_heads}, seed, 0.04f);
    add_const_f32(w, p + "indexer.q_norm.weight", {k_hidden}, 1.0f);
    add_const_f32(w, p + "indexer.q_norm.bias", {k_hidden}, 0.0f);
    add_const_f32(w, p + "indexer.k_norm.weight", {k_idx_dim}, 1.0f);
    add_const_f32(w, p + "indexer.k_norm.bias", {k_idx_dim}, 0.0f);
}

void add_dense_ffn(GgufWriter& w, int b, uint64_t& seed) {
    const std::string p = "blk." + std::to_string(b) + ".";
    add_wide_hc(w, p, "ffn");
    add_const_f32(w, p + "ffn_norm.weight", {k_hidden}, 1.0f);
    w.add_det_bf16_tensor(p + "ffn_up.weight", {k_hidden, k_dense_inter}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "ffn_down.weight", {k_dense_inter, k_hidden}, seed, 0.04f);
}

void add_moe_ffn(GgufWriter& w, int b, uint64_t& seed) {
    const std::string p = "blk." + std::to_string(b) + ".";
    add_wide_hc(w, p, "ffn");
    add_const_f32(w, p + "ffn_norm.weight", {k_hidden}, 1.0f);
    const std::array<float, 3> moe_rd{0.33f, 0.33f, 0.34f};
    w.add_f32_tensor(p + "hc_moe_read.weight", {3}, moe_rd);
    add_const_f32(w, p + "ffn_pre_exp_norm.weight", {k_hidden}, 1.0f);
    add_const_f32(w, p + "ffn_routed_norm.weight", {k_moe_latent}, 1.0f);
    w.add_det_bf16_tensor(p + "ffn_gate_inp.weight", {k_hidden, k_experts}, seed, 0.03f);
    add_const_f32(w, p + "exp_probs_b.bias", {k_experts}, 0.0f);
    w.add_det_bf16_tensor(p + "ffn_latent_down.weight", {k_hidden, k_moe_latent}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "ffn_latent_up.weight", {k_moe_latent, k_hidden}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "ffn_up_shexp.weight", {k_hidden, k_moe_inter}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "ffn_down_shexp.weight", {k_moe_inter, k_hidden}, seed, 0.04f);
    w.add_det_bf16_tensor(p + "ffn_up_exps.weight", {k_moe_latent, k_moe_inter, k_experts}, seed,
                          0.04f);
    w.add_det_bf16_tensor(p + "ffn_down_exps.weight", {k_moe_inter, k_moe_latent, k_experts}, seed,
                          0.04f);
}

void add_mtp_block(GgufWriter& w, int b, uint64_t& seed, bool quantized) {
    const std::string p = "blk." + std::to_string(b) + ".";
    add_const_f32(w, p + "nextn.enorm.weight", {k_hidden}, 1.0f);
    add_const_f32(w, p + "nextn.hnorm.weight", {k_hidden}, 1.0f);
    add_matrix(w, p + "nextn.eh_proj.weight", {2 * k_hidden, k_hidden}, seed, 0.04f, quantized);
    add_const_f32(w, p + "nextn.shared_head_norm.weight", {k_hidden}, 1.0f);
    add_const_f32(w, p + "attn_norm.weight", {k_hidden}, 1.0f);
    add_matrix(w, p + "attn_q.weight", {k_hidden, k_q_heads * k_head_dim}, seed, 0.04f, quantized);
    add_matrix(w, p + "attn_k.weight", {k_hidden, k_kv_heads * k_head_dim}, seed, 0.04f, quantized);
    add_matrix(w, p + "attn_v.weight", {k_hidden, k_kv_heads * k_head_dim}, seed, 0.04f, quantized);
    add_matrix(w, p + "attn_output.weight", {k_q_heads * k_head_dim, k_hidden}, seed, 0.04f,
               quantized);
    add_matrix(w, p + "indexer.attn_q_b.weight", {k_hidden, k_idx_heads * k_idx_dim}, seed, 0.04f,
               quantized);
    add_matrix(w, p + "indexer.attn_k.weight", {k_hidden, k_idx_dim}, seed, 0.04f, quantized);
    add_matrix(w, p + "indexer.proj.weight", {k_hidden, k_idx_heads}, seed, 0.04f, quantized);
    add_const_f32(w, p + "indexer.q_norm.weight", {k_hidden}, 1.0f);
    add_const_f32(w, p + "indexer.q_norm.bias", {k_hidden}, 0.0f);
    add_const_f32(w, p + "indexer.k_norm.weight", {k_idx_dim}, 1.0f);
    add_const_f32(w, p + "indexer.k_norm.bias", {k_idx_dim}, 0.0f);
    add_const_f32(w, p + "ffn_norm.weight", {k_hidden}, 1.0f);
    add_const_f32(w, p + "ffn_pre_exp_norm.weight", {k_hidden}, 1.0f);
    w.add_det_bf16_tensor(p + "ffn_gate_inp.weight", {k_hidden, k_experts}, seed, 0.03f);
    add_const_f32(w, p + "exp_probs_b.bias", {k_experts}, 0.0f);
    add_const_f32(w, p + "ffn_routed_norm.weight", {k_moe_latent}, 1.0f);
    add_matrix(w, p + "ffn_latent_down.weight", {k_hidden, k_moe_latent}, seed, 0.04f, quantized);
    add_matrix(w, p + "ffn_latent_up.weight", {k_moe_latent, k_hidden}, seed, 0.04f, quantized);
    add_matrix(w, p + "ffn_up_shexp.weight", {k_hidden, k_moe_inter}, seed, 0.04f, quantized);
    add_matrix(w, p + "ffn_down_shexp.weight", {k_moe_inter, k_hidden}, seed, 0.04f, quantized);
    add_matrix(w, p + "ffn_up_exps.weight", {k_moe_latent, k_moe_inter, k_experts}, seed, 0.04f,
               quantized);
    add_matrix(w, p + "ffn_down_exps.weight", {k_moe_inter, k_moe_latent, k_experts}, seed, 0.04f,
               quantized);
}

void write_main_model_gguf(const std::filesystem::path& path, bool with_embedded_mtp,
                           uint64_t& seed) {
    GgufWriter w;
    w.header(0, 0);
    uint64_t kv_cnt = 0;
    auto add_str = [&](std::string_view k, std::string_view v) {
        w.kv_str(k, v);
        ++kv_cnt;
    };
    auto add_u32 = [&](std::string_view k, uint32_t v) {
        w.kv_u32(k, v);
        ++kv_cnt;
    };
    auto add_f32 = [&](std::string_view k, float v) {
        w.kv_f32(k, v);
        ++kv_cnt;
    };
    auto add_u32_arr = [&](std::string_view k, std::span<const uint32_t> vals) {
        w.kv_u32_array(k, vals);
        ++kv_cnt;
    };

    const uint32_t total_blocks = static_cast<uint32_t>(k_trunk_blocks + (with_embedded_mtp ? 1 : 0));
    add_str("general.architecture", "nemochonk");
    add_u32("general.alignment", 32u);
    add_u32("nemochonk.block_count", total_blocks);
    if (with_embedded_mtp) {
        add_u32("nemochonk.nextn_predict_layers", 1u);
    }
    add_u32("nemochonk.context_length", 4096u);
    add_u32("nemochonk.embedding_length", k_hidden);
    add_u32("nemochonk.vocab_size", k_vocab);
    add_u32("nemochonk.attention.head_count", k_q_heads);
    const std::array<uint32_t, k_trunk_blocks> kv_arr{0u, k_kv_heads};
    const std::array<uint32_t, k_trunk_blocks> ffn_arr{k_dense_inter, 0u};
    const std::array<uint32_t, k_trunk_blocks> exp_arr{0u, k_moe_inter};
    add_u32_arr("nemochonk.attention.head_count_kv", kv_arr);
    add_u32_arr("nemochonk.feed_forward_length", ffn_arr);
    add_u32_arr("nemochonk.expert_feed_forward_length", exp_arr);
    add_u32("nemochonk.attention.key_length", k_head_dim);
    add_u32("nemochonk.attention.value_length", k_head_dim);
    add_f32("nemochonk.attention.layer_norm_rms_epsilon", nc::k_rms_norm_eps);
    add_f32("nemochonk.attention.layer_norm_epsilon", nc::k_indexer_norm_eps);
    add_u32("nemochonk.expert_count", k_experts);
    add_u32("nemochonk.expert_used_count", k_top_k);
    add_u32("nemochonk.expert_shared_count", 1u);
    add_f32("nemochonk.expert_weights_scale", nc::k_routed_scale);
    add_u32("nemochonk.moe_latent_size", k_moe_latent);
    add_str("nemochonk.router_bias_space", "score");
    add_u32("nemochonk.hyper_connection.count", nc::k_hc_count);
    add_u32("nemochonk.attention.indexer.head_count", k_idx_heads);
    add_u32("nemochonk.attention.indexer.key_length", k_idx_dim);
    add_u32("nemochonk.attention.indexer.top_k", k_idx_topk);
    add_u32("nemochonk.ssm.conv_kernel", k_conv_k);
    add_u32("nemochonk.ssm.group_count", k_gdp_heads);
    add_u32("nemochonk.ssm.state_size", k_gdp_qk);
    add_u32("nemochonk.ssm.time_step_rank", k_gdp_heads);
    add_u32("nemochonk.ssm.inner_size", k_gdp_heads * k_gdp_v);
    add_u32("clip.vision.block_count", k_vis_layers);
    add_u32("clip.vision.embedding_length", k_vis_hidden);
    add_u32("clip.vision.attention.head_count", k_vis_heads);
    add_u32("clip.vision.feed_forward_length", k_vis_ffn);
    add_u32("clip.vision.patch_size", k_vis_patch);
    add_u32("clip.vision.spatial_merge_size", k_vis_merge);
    add_u32("clip.vision.image_size", k_vis_max_img);
    add_f32("clip.vision.attention.layer_norm_epsilon", nc::k_vision_norm_eps);
    add_f32("clip.rope.freq_base", nc::k_vision_rope_theta);
    patch_kv_count(w, kv_cnt);

    add_token_embd_bf16(w, seed);
    add_lm_head_bf16(w, seed);
    add_const_f32(w, "output_norm.weight", {k_hidden}, 1.0f);
    const std::array<float, 3> head_rd{0.33f, 0.33f, 0.34f};
    w.add_f32_tensor("hc_head_read.weight", {3}, head_rd);

    add_gdp_block(w, 0, seed);
    add_dense_ffn(w, 0, seed);
    add_dsa_block(w, 1, seed);
    add_moe_ffn(w, 1, seed);

    if (with_embedded_mtp) {
        add_mtp_block(w, k_trunk_blocks, seed, false);
    }

    w.emit_tensors(32);
    w.write_to(path);
}

void write_quantized_mtp_gguf(const std::filesystem::path& path, uint64_t& seed) {
    GgufWriter w;
    w.header(0, 3);
    w.kv_str("general.architecture", "nemochonk");
    w.kv_u32("general.alignment", 32u);
    w.kv_u32("nemochonk.nextn_predict_layers", 1u);
    add_mtp_block(w, k_trunk_blocks, seed, true);
    w.emit_tensors(32);
    w.write_to(path);
}

void write_lora_gguf(const std::filesystem::path& path, uint64_t& seed) {
    constexpr int k_rank = 4;
    GgufWriter w;
    w.header(0, 4);
    w.kv_str("general.type", "adapter");
    w.kv_str("adapter.type", "lora");
    w.kv_str("general.architecture", "nemochonk");
    w.kv_f32("adapter.lora.alpha", 8.0f);
    w.add_det_f32_tensor("blk.0.ffn_up.lora_a", {k_hidden, k_rank}, seed, 0.05f);
    w.add_det_f32_tensor("blk.0.ffn_up.lora_b", {k_rank, k_dense_inter}, seed, 0.05f);
    w.add_det_f32_tensor("blk.1.attn_q.lora_a", {k_hidden, k_rank}, seed, 0.05f);
    w.add_det_f32_tensor("blk.1.attn_q.lora_b", {k_rank, k_q_heads * k_head_dim}, seed, 0.05f);
    w.emit_tensors(32);
    w.write_to(path);
}

void write_vision_mmproj_gguf(const std::filesystem::path& path, uint64_t& seed) {
    GgufWriter w;
    w.header(0, 12);
    w.kv_str("general.architecture", "clip");
    w.kv_u32("general.alignment", 32u);
    w.kv_u32("clip.vision.block_count", k_vis_layers);
    w.kv_u32("clip.vision.embedding_length", k_vis_hidden);
    w.kv_u32("clip.vision.attention.head_count", k_vis_heads);
    w.kv_u32("clip.vision.feed_forward_length", k_vis_ffn);
    w.kv_u32("clip.vision.patch_size", k_vis_patch);
    w.kv_u32("clip.vision.spatial_merge_size", k_vis_merge);
    w.kv_u32("clip.vision.image_size", k_vis_max_img);
    w.kv_u32("clip.vision.projection_dim", k_hidden);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", nc::k_vision_norm_eps);
    w.kv_f32("clip.rope.freq_base", nc::k_vision_rope_theta);

    const uint64_t patch_in = static_cast<uint64_t>(3 * k_vis_patch * k_vis_patch);
    const uint64_t merge_in =
        static_cast<uint64_t>(k_vis_merge * k_vis_merge * k_vis_hidden);

    w.add_det_bf16_tensor("v.patch_embd.weight", {patch_in, k_vis_hidden}, seed, 0.04f);
    add_const_f32(w, "v.pre_ln.weight", {k_vis_hidden}, 1.0f);
    for (int l = 0; l < k_vis_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_const_f32(w, p + "ln1.weight", {k_vis_hidden}, 1.0f);
        add_const_f32(w, p + "ln2.weight", {k_vis_hidden}, 1.0f);
        w.add_det_bf16_tensor(p + "attn_q.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.04f);
        w.add_det_bf16_tensor(p + "attn_k.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.04f);
        w.add_det_bf16_tensor(p + "attn_v.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.04f);
        w.add_det_bf16_tensor(p + "attn_out.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.04f);
        w.add_det_bf16_tensor(p + "ffn_gate.weight", {k_vis_hidden, k_vis_ffn}, seed, 0.04f);
        w.add_det_bf16_tensor(p + "ffn_up.weight", {k_vis_hidden, k_vis_ffn}, seed, 0.04f);
        w.add_det_bf16_tensor(p + "ffn_down.weight", {k_vis_ffn, k_vis_hidden}, seed, 0.04f);
    }
    add_const_f32(w, "v.post_ln.weight", {k_vis_hidden}, 1.0f);
    w.add_det_bf16_tensor("mm.patch_merger.weight", {merge_in, k_vis_hidden}, seed, 0.04f);
    w.add_det_bf16_tensor("mm.0.weight", {k_vis_hidden, k_hidden}, seed, 0.04f);
    w.add_det_bf16_tensor("mm.2.weight", {k_hidden, k_hidden}, seed, 0.04f);

    w.emit_tensors(32);
    w.write_to(path);
}

CheckpointPaths write_nemochonk_checkpoint(const std::filesystem::path& out_dir,
                                           const BuildOptions& opts) {
    std::filesystem::create_directories(out_dir);
    uint64_t seed = opts.seed ? opts.seed : 0x5E991A0042ULL;

    CheckpointPaths cp{};
    cp.model_path = out_dir / "nemochonk.gguf";
    cp.eos_token_id = 2;
    cp.image_placeholder_token_id = nc::k_img_token_id;

    write_main_model_gguf(cp.model_path, opts.with_native_drafter, seed);

    if (opts.with_quantized_drafter) {
        cp.quantized_drafter_path = out_dir / "nemochonk_mtp_q8_0.gguf";
        write_quantized_mtp_gguf(*cp.quantized_drafter_path, seed);
    }

    if (opts.with_lora) {
        cp.lora_a_path = out_dir / "lora_a.gguf";
        cp.lora_b_path = out_dir / "lora_b.gguf";
        uint64_t seed_a = math::splitmix64(seed ^ 0xA11CE001ULL);
        uint64_t seed_b = math::splitmix64(seed ^ 0xB0B00002ULL);
        write_lora_gguf(*cp.lora_a_path, seed_a);
        write_lora_gguf(*cp.lora_b_path, seed_b);
    }

    if (opts.with_vision) {
        write_vision_mmproj_gguf(out_dir / "mmproj-nemochonk.gguf", seed);
    }

    return cp;
}

ChatSamples nemochonk_chat_samples() {
    const text::ChatDialect& dial = nc::chat_dialect();
    ChatSamples s{};
    s.chat_template = std::string(dial.fallback_template);
    s.special_tokens.reserve(k_nemochonk_specials.size());
    for (std::string_view tok : k_nemochonk_specials) {
        s.special_tokens.emplace_back(tok);
    }
    s.think_commentary_tool_raw =
        "[THINK]Need weather data for Rome.[/THINK]\nChecking Rome forecast now."
        "[TOOL_CALLS]get_weather[CALL_ID]abc123def[ARGS]{\"city\":\"Rome\"}</s>";
    s.no_think_tool_raw =
        "[TOOL_CALLS]get_weather[CALL_ID]abc123def[ARGS]{\"city\":\"Rome\"}</s>";
    s.expected_tool_name = "get_weather";
    s.expected_tool_arg_val = "Rome";
    s.expected_think_substr = "weather data";
    s.expected_commentary_substr = "Rome forecast";
    s.has_recipient_xml_binding = false;
    return s;
}

}  // namespace

const SyntheticFamily& nemochonk_synthetic() noexcept {
    static constexpr SyntheticFamily k_family{
        .id = models::ArchFamily::nemochonk,
        .name = "nemochonk",
        .ready = true,
        .geometry = &nemochonk_geometry,
        .write_checkpoint = &write_nemochonk_checkpoint,
        .chat_samples = &nemochonk_chat_samples,
        .max_observe_rows = 32,
    };
    return k_family;
}

}  // namespace seppia::test::synthetic
