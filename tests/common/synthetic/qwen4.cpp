#include "synthetic/qwen4.h"

#include "core/math.h"
#include "gguf_writer.h"
#include "vision/kernels.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/prompt.h"
#include "qwen4_chat_fixture.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test::synthetic {
namespace {

namespace q4 = models::qwen4;
namespace vk = vision::kernels;

constexpr int k_hidden = vk::k_llm_hidden;
constexpr int k_vocab = 1024;
constexpr int k_shortlist = 256;
constexpr int k_num_layers = 2;
constexpr int k_full_interval = 2;
constexpr int k_q_heads = 2;
constexpr int k_kv_heads = 1;
constexpr int k_head_dim = 256;
constexpr int k_rotary_dim = 64;
constexpr int k_hc_count = 4;
constexpr int k_hc_lowrank = q4::k_hc_lowrank;
constexpr int k_ple_layer_idx = 1;
constexpr int k_ple_ngram_size = 3;
constexpr int k_ple_heads_per_ngram = 2;
constexpr int k_ple_n_heads = (k_ple_ngram_size - 1) * k_ple_heads_per_ngram;
constexpr int k_ple_head_dim = 32;
constexpr int k_ple_embed_dim = k_ple_n_heads * k_ple_head_dim;
constexpr int k_ple_conv_k = 4;
constexpr int k_ple_head_vocab = 61;
constexpr int k_ple_total_rows = k_ple_n_heads * k_ple_head_vocab;
constexpr int k_gdn_k_heads = 1;
constexpr int k_gdn_v_heads = 2;
constexpr int k_gdn_head_dim = q4::k_gdn_head_dim;
constexpr int k_gdn_conv_k = q4::k_gdn_conv_k;
constexpr int k_idx_q_heads = 2;
constexpr int k_idx_kv_heads = 1;
constexpr int k_idx_head_dim = q4::k_idx_head_dim;
constexpr int k_idx_budget = q4::k_idx_budget;
constexpr int k_idx_compress = q4::k_idx_compress;
constexpr int k_experts = 4;
constexpr int k_top_k = 2;
constexpr int k_inter = 128;
constexpr int k_shared_inter = 128;
constexpr int k_ctx_len = 4096;
constexpr int32_t k_eos_token_id = 0;
constexpr int32_t k_mask_token_id = 1;
constexpr int32_t k_image_pad_token_id = 20;
constexpr float k_rope_theta = 10000000.0f;
constexpr float k_rms_eps = 1e-6f;
constexpr std::string_view k_arch_name = "qwen4exp";

void patch_kv_count(GgufWriter& w, uint64_t kv_count) noexcept {
    if (w.buf.size() >= 24u) {
        std::memcpy(w.buf.data() + 16u, &kv_count, sizeof(kv_count));
    }
}

void add_hc_tensors(GgufWriter& w, const std::string& pfx, bool with_inject, uint64_t& seed) {
    const uint64_t hc = static_cast<uint64_t>(k_hc_count);
    const uint64_t hd = hc * static_cast<uint64_t>(k_hidden);
    const uint64_t lr = static_cast<uint64_t>(k_hc_lowrank);
    w.add_det_f32_tensor(pfx + "_norm.weight", {hd}, seed, 0.1f, 1.0f);
    w.add_det_q8_0_tensor(pfx + "_up.weight", {lr, hd}, seed, 0.04f);
    w.add_det_q8_0_tensor(pfx + "_down.weight", {hd, lr}, seed, 0.04f);
    if (with_inject) {
        w.add_det_bf16_tensor(pfx + "_inject.weight", {hd, hc}, seed, 0.04f);
    }
}

void add_moe_tensors(GgufWriter& w, const std::string& bp, uint64_t& seed) {
    const uint64_t h = static_cast<uint64_t>(k_hidden);
    const uint64_t e = static_cast<uint64_t>(k_experts);
    const uint64_t mi = static_cast<uint64_t>(k_inter);
    const uint64_t si = static_cast<uint64_t>(k_shared_inter);
    w.add_det_bf16_tensor(bp + "ffn_gate_inp.weight", {h, e}, seed, 0.08f);
    w.add_det_q8_0_tensor(bp + "ffn_gate_exps.weight", {h, mi, e}, seed, 0.03f);
    w.add_det_q8_0_tensor(bp + "ffn_up_exps.weight", {h, mi, e}, seed, 0.03f);
    w.add_det_q8_0_tensor(bp + "ffn_down_exps.weight", {mi, h, e}, seed, 0.03f);
    w.add_det_q8_0_tensor(bp + "ffn_gate_shexp.weight", {h, si}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "ffn_up_shexp.weight", {h, si}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "ffn_down_shexp.weight", {si, h}, seed, 0.04f);
    w.add_det_bf16_tensor(bp + "ffn_gate_inp_shexp.weight", {h, 1}, seed, 0.04f);
}

void add_full_layer_tensors(GgufWriter& w, int layer_idx, bool with_indexer, uint64_t& seed) {
    const std::string bp = "blk." + std::to_string(layer_idx) + ".";
    const uint64_t h = static_cast<uint64_t>(k_hidden);
    const uint64_t qh = static_cast<uint64_t>(k_q_heads);
    const uint64_t kvh = static_cast<uint64_t>(k_kv_heads);
    const uint64_t d = static_cast<uint64_t>(k_head_dim);
    add_hc_tensors(w, bp + "hc_attn", true, seed);
    add_hc_tensors(w, bp + "hc_ffn", true, seed);
    w.add_det_q8_0_tensor(bp + "attn_qkv.weight", {h, qh * d * 2u + 2u * kvh * d}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "attn_output.weight", {qh * d, h}, seed, 0.04f);
    w.add_det_f32_tensor(bp + "attn_q_norm.weight", {d}, seed, 0.1f, 1.0f);
    w.add_det_f32_tensor(bp + "attn_k_norm.weight", {d}, seed, 0.1f, 1.0f);
    if (with_indexer) {
        w.add_det_bf16_tensor(bp + "indexer.q_proj.weight",
                              {h, static_cast<uint64_t>(k_idx_q_heads * k_idx_head_dim)}, seed,
                              0.04f);
        w.add_det_bf16_tensor(bp + "indexer.k_proj.weight",
                              {h, static_cast<uint64_t>(k_idx_kv_heads * k_idx_head_dim)}, seed,
                              0.04f);
        w.add_det_f32_tensor(bp + "indexer.q_norm.weight", {static_cast<uint64_t>(k_idx_head_dim)},
                             seed, 0.1f, 1.0f);
        w.add_det_f32_tensor(bp + "indexer.k_norm.weight", {static_cast<uint64_t>(k_idx_head_dim)},
                             seed, 0.1f, 1.0f);
    }
    add_moe_tensors(w, bp, seed);
}

void add_gdn_layer_tensors(GgufWriter& w, int layer_idx, uint64_t& seed) {
    const std::string bp = "blk." + std::to_string(layer_idx) + ".";
    const uint64_t h = static_cast<uint64_t>(k_hidden);
    const uint64_t gdn_k = static_cast<uint64_t>(k_gdn_k_heads * k_gdn_head_dim);
    const uint64_t gdn_v = static_cast<uint64_t>(k_gdn_v_heads * k_gdn_head_dim);
    const uint64_t gdn_qkv = 2u * gdn_k + gdn_v;
    add_hc_tensors(w, bp + "hc_attn", true, seed);
    add_hc_tensors(w, bp + "hc_ffn", true, seed);
    w.add_det_q8_0_tensor(bp + "attn_qkv_gate.weight", {h, gdn_qkv + gdn_v}, seed, 0.04f);
    w.add_det_bf16_tensor(bp + "ssm_beta_alpha.weight", {h, static_cast<uint64_t>(2 * k_gdn_v_heads)},
                          seed, 0.04f);
    w.add_det_f32_tensor(bp + "ssm_conv1d.weight",
                         {static_cast<uint64_t>(k_gdn_conv_k), gdn_qkv}, seed, 0.1f);
    w.add_det_f32_tensor(bp + "ssm_a", {static_cast<uint64_t>(k_gdn_v_heads)}, seed, 0.1f, -0.5f);
    w.add_det_f32_tensor(bp + "ssm_dt.bias", {static_cast<uint64_t>(k_gdn_v_heads)}, seed, 0.1f);
    w.add_det_f32_tensor(bp + "ssm_norm.weight", {static_cast<uint64_t>(k_gdn_head_dim)}, seed,
                         0.1f, 1.0f);
    w.add_det_q8_0_tensor(bp + "ssm_out.weight", {gdn_v, h}, seed, 0.04f);
    add_moe_tensors(w, bp, seed);
}

void add_ple_layer_tensors(GgufWriter& w, int layer_idx, uint64_t& seed) {
    const std::string bp = "blk." + std::to_string(layer_idx) + ".";
    const uint64_t h = static_cast<uint64_t>(k_hidden);
    const uint64_t hc_dim = static_cast<uint64_t>(k_hc_count) * h;
    const uint64_t ple_dim = static_cast<uint64_t>(k_ple_embed_dim);
    w.add_det_bf16_tensor(bp + "ple_key.weight", {ple_dim, hc_dim}, seed, 0.04f);
    w.add_det_bf16_tensor(bp + "ple_value.weight", {ple_dim, h}, seed, 0.04f);
    w.add_det_f32_tensor(bp + "ple_norm_key.weight", {hc_dim}, seed, 0.1f, 1.0f);
    w.add_det_f32_tensor(bp + "ple_norm_query.weight", {hc_dim}, seed, 0.1f, 1.0f);
    w.add_det_f32_tensor(bp + "ple_norm_conv.weight", {hc_dim}, seed, 0.1f, 1.0f);
    w.add_det_f32_tensor(bp + "ple_conv1d.weight",
                         {static_cast<uint64_t>(k_ple_conv_k), hc_dim}, seed, 0.1f);
}

void add_token_embd_bf16(GgufWriter& w, uint64_t& seed) {
    std::vector<uint16_t> vals(static_cast<std::size_t>(k_vocab) * k_hidden);
    for (int r = 0; r < k_vocab; ++r) {
        const int grp = (r * 7 + 3) % 64;
        for (int c = 0; c < k_hidden; ++c) {
            float v = GgufWriter::det_unit_f32(seed) * 0.08f;
            if (c >= grp * 4 && c < grp * 4 + 4) v += 0.85f;
            vals[static_cast<std::size_t>(r) * k_hidden + static_cast<std::size_t>(c)] =
                f32_to_bf16(v);
        }
    }
    w.add_bf16_tensor("token_embd.weight",
                      {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_vocab)}, vals);
}

void add_lm_head_bf16(GgufWriter& w, uint64_t& seed) {
    std::vector<uint16_t> vals(static_cast<std::size_t>(k_vocab) * k_hidden);
    for (int r = 0; r < k_vocab; ++r) {
        for (int c = 0; c < k_hidden; ++c) {
            vals[static_cast<std::size_t>(r) * k_hidden + static_cast<std::size_t>(c)] =
                f32_to_bf16(GgufWriter::det_unit_f32(seed) * 0.02f);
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
    w.add_bf16_tensor("output.weight",
                      {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_vocab)}, vals);
}

void add_mtp_layer_tensors(GgufWriter& w, int layer_idx, bool quantized_eh, uint64_t& seed) {
    const std::string mp = "blk." + std::to_string(layer_idx) + ".";
    const uint64_t h = static_cast<uint64_t>(k_hidden);
    const uint64_t hd = static_cast<uint64_t>(k_hc_count) * h;
    w.add_det_f32_tensor(mp + "nextn.enorm.weight", {h}, seed, 0.1f, 1.0f);
    w.add_det_f32_tensor(mp + "nextn.hnorm.weight", {hd}, seed, 0.1f, 1.0f);
    if (quantized_eh) {
        w.add_det_q8_0_tensor(mp + "nextn.eh_proj.weight", {2u * h, h}, seed, 0.04f);
    } else {
        w.add_det_bf16_tensor(mp + "nextn.eh_proj.weight", {2u * h, h}, seed, 0.04f);
    }
    add_hc_tensors(w, mp + "nextn.hc_head", false, seed);
    add_full_layer_tensors(w, layer_idx, false, seed);
}

void write_qwen4_model_gguf(const std::filesystem::path& path, bool with_mtp, bool quantized_eh,
                            uint64_t seed) {
    GgufWriter w;
    w.header(0, 0);
    const std::string pfx = std::string(k_arch_name) + ".";
    uint64_t kv_count = 0;
    auto kv_str = [&](std::string_view key, std::string_view val) {
        w.kv_str(key, val);
        ++kv_count;
    };
    auto kv_u32 = [&](std::string_view key, uint32_t val) {
        w.kv_u32(key, val);
        ++kv_count;
    };
    auto kv_f32 = [&](std::string_view key, float val) {
        w.kv_f32(key, val);
        ++kv_count;
    };
    auto kv_u64_arr = [&](std::string_view key, std::span<const uint64_t> vals) {
        w.kv_u64_array(key, vals);
        ++kv_count;
    };

    const uint32_t nextn = with_mtp ? 1u : 0u;
    const std::array<uint64_t, 1> compress_ratios = {static_cast<uint64_t>(k_idx_compress)};
    const std::array<uint64_t, 1> ple_layers = {static_cast<uint64_t>(k_ple_layer_idx)};
    const std::array<uint64_t, 3> ple_multipliers = {131u, 257u, 521u};
    const std::array<uint64_t, 4> ple_head_offsets = {0u, 61u, 122u, 183u};
    const std::array<uint64_t, 4> ple_head_vocab_sizes = {61u, 61u, 61u, 61u};
    kv_str("general.architecture", k_arch_name);
    kv_u32(pfx + "embedding_length", static_cast<uint32_t>(k_hidden));
    kv_u32(pfx + "block_count", static_cast<uint32_t>(k_num_layers) + nextn);
    kv_u32(pfx + "attention.head_count", static_cast<uint32_t>(k_q_heads));
    kv_u32(pfx + "attention.head_count_kv", static_cast<uint32_t>(k_kv_heads));
    kv_u32(pfx + "attention.key_length", static_cast<uint32_t>(k_head_dim));
    kv_u32(pfx + "expert_feed_forward_length", static_cast<uint32_t>(k_inter));
    kv_u32(pfx + "expert_shared_feed_forward_length", static_cast<uint32_t>(k_shared_inter));
    kv_u32(pfx + "expert_count", static_cast<uint32_t>(k_experts));
    kv_u32(pfx + "expert_used_count", static_cast<uint32_t>(k_top_k));
    kv_u32(pfx + "vocab_size", static_cast<uint32_t>(k_vocab));
    kv_u32(pfx + "rope.dimension_count", static_cast<uint32_t>(k_rotary_dim));
    kv_f32(pfx + "rope.freq_base", k_rope_theta);
    kv_f32(pfx + "attention.layer_norm_rms_epsilon", k_rms_eps);
    kv_u32(pfx + "full_attention_interval", static_cast<uint32_t>(k_full_interval));
    kv_u32(pfx + "hyper_connection.count", static_cast<uint32_t>(k_hc_count));
    kv_u32(pfx + "hyper_connection.low_rank", static_cast<uint32_t>(k_hc_lowrank));
    kv_u32(pfx + "ssm.conv_kernel", static_cast<uint32_t>(k_gdn_conv_k));
    kv_u32(pfx + "ssm.state_size", static_cast<uint32_t>(k_gdn_head_dim));
    kv_u32(pfx + "ssm.group_count", static_cast<uint32_t>(k_gdn_k_heads));
    kv_u32(pfx + "ssm.time_step_rank", static_cast<uint32_t>(k_gdn_v_heads));
    kv_u32(pfx + "ssm.inner_size", static_cast<uint32_t>(k_gdn_v_heads * k_gdn_head_dim));
    kv_u32(pfx + "attention.indexer.head_count", static_cast<uint32_t>(k_idx_q_heads));
    kv_u32(pfx + "attention.indexer.head_count_kv", static_cast<uint32_t>(k_idx_kv_heads));
    kv_u32(pfx + "attention.indexer.key_length", static_cast<uint32_t>(k_idx_head_dim));
    kv_u32(pfx + "attention.indexer.top_k", static_cast<uint32_t>(k_idx_budget));
    kv_u64_arr(pfx + "attention.compress_ratios", compress_ratios);
    kv_u64_arr(pfx + "ple.layers", ple_layers);
    kv_u32(pfx + "ple.ngram_size", static_cast<uint32_t>(k_ple_ngram_size));
    kv_u32(pfx + "ple.heads_per_ngram", static_cast<uint32_t>(k_ple_heads_per_ngram));
    kv_u32(pfx + "ple.conv_kernel", static_cast<uint32_t>(k_ple_conv_k));
    kv_u32(pfx + "ple.eos_token_id", static_cast<uint32_t>(k_eos_token_id));
    kv_u32(pfx + "ple.image_token_id", static_cast<uint32_t>(k_image_pad_token_id));
    kv_u32(pfx + "embedding_length_per_layer_input", static_cast<uint32_t>(k_ple_head_dim));
    kv_u64_arr(pfx + "ple.layer_multipliers", ple_multipliers);
    kv_u64_arr(pfx + "ple.head_offsets", ple_head_offsets);
    kv_u64_arr(pfx + "ple.head_vocab_sizes", ple_head_vocab_sizes);
    kv_u32(pfx + "context_length", static_cast<uint32_t>(k_ctx_len));
    if (with_mtp) kv_u32(pfx + "nextn_predict_layers", nextn);
    patch_kv_count(w, kv_count);

    add_token_embd_bf16(w, seed);
    add_lm_head_bf16(w, seed);
    add_hc_tensors(w, "output_hc", false, seed);
    w.add_det_bf16_tensor(
        "per_layer_token_embd.weight",
        {static_cast<uint64_t>(k_ple_head_dim), static_cast<uint64_t>(k_ple_total_rows)}, seed,
        0.08f);

    for (int l = 0; l < k_num_layers; ++l) {
        if (q4::is_full_attn(l, k_full_interval)) {
            add_full_layer_tensors(w, l, true, seed);
        } else {
            add_gdn_layer_tensors(w, l, seed);
        }
        if (l == k_ple_layer_idx) {
            add_ple_layer_tensors(w, l, seed);
        }
    }
    if (with_mtp) {
        add_mtp_layer_tensors(w, k_num_layers, quantized_eh, seed);
    }

    w.emit_tensors();
    w.write_to(path);
}

void write_dflash2_gguf(const std::filesystem::path& path, uint64_t seed) {
    constexpr int k_df_layers = 1;
    constexpr int k_df_inter = 128;
    constexpr int k_df_q_heads = 2;
    constexpr int k_df_kv_heads = 1;
    constexpr int k_df_head_dim = 128;
    constexpr int k_df_block_size = 8;
    constexpr int k_df_conv_k = 2;
    constexpr int k_df_conv_grp = 16;
    constexpr int k_df_sel_rank = 128;
    constexpr int k_df_sel_top_k = 16;
    constexpr int k_df_conv_proj = 2 * k_df_conv_k * (k_hidden / k_df_conv_grp);

    GgufWriter w;
    w.header(0, 0);
    uint64_t kv_count = 0;
    auto kv_str = [&](std::string_view key, std::string_view val) {
        w.kv_str(key, val);
        ++kv_count;
    };
    auto kv_u32 = [&](std::string_view key, uint32_t val) {
        w.kv_u32(key, val);
        ++kv_count;
    };
    auto kv_f32 = [&](std::string_view key, float val) {
        w.kv_f32(key, val);
        ++kv_count;
    };
    auto kv_bool = [&](std::string_view key, bool val) {
        w.kv_bool(key, val);
        ++kv_count;
    };
    auto kv_u32_arr = [&](std::string_view key, std::span<const uint32_t> vals) {
        w.kv_u32_array(key, vals);
        ++kv_count;
    };
    auto kv_bool_arr = [&](std::string_view key, std::span<const bool> vals) {
        w.kv_bool_array(key, vals);
        ++kv_count;
    };

    const std::array<uint32_t, 2> target_layers_1based = {1u, 2u};
    const std::array<bool, 1> sliding_pattern = {true};
    kv_str("general.architecture", "dflash");
    kv_str("dflash.target_architecture", "qwen4");
    kv_u32("dflash.embedding_length", static_cast<uint32_t>(k_hidden));
    kv_u32("dflash.feed_forward_length", static_cast<uint32_t>(k_df_inter));
    kv_u32("dflash.block_count", static_cast<uint32_t>(k_df_layers));
    kv_u32("dflash.attention.head_count", static_cast<uint32_t>(k_df_q_heads));
    kv_u32("dflash.attention.head_count_kv", static_cast<uint32_t>(k_df_kv_heads));
    kv_u32("dflash.attention.key_length", static_cast<uint32_t>(k_df_head_dim));
    kv_u32("dflash.num_target_layers", static_cast<uint32_t>(k_num_layers));
    kv_u32("dflash.attention.sliding_window", 2048u);
    kv_bool("dflash.attention.use_sliding_window", true);
    kv_bool("dflash.attention.causal", true);
    kv_f32("dflash.attention.layer_norm_rms_epsilon", k_rms_eps);
    kv_f32("dflash.rope.freq_base", k_rope_theta);
    kv_u32("dflash.block_size", static_cast<uint32_t>(k_df_block_size));
    kv_u32("dflash.conv_kernel_size", static_cast<uint32_t>(k_df_conv_k));
    kv_u32("dflash.conv_group_size", static_cast<uint32_t>(k_df_conv_grp));
    kv_u32("dflash.selector_rank", static_cast<uint32_t>(k_df_sel_rank));
    kv_u32("dflash.selector_top_k", static_cast<uint32_t>(k_df_sel_top_k));
    kv_u32("dflash.vocab_size", static_cast<uint32_t>(k_vocab));
    kv_u32("dflash.mask_token_id", static_cast<uint32_t>(k_mask_token_id));
    kv_u32_arr("dflash.target_layers", target_layers_1based);
    kv_bool_arr("dflash.attention.sliding_window_pattern", sliding_pattern);
    patch_kv_count(w, kv_count);

    const uint64_t h = static_cast<uint64_t>(k_hidden);
    const uint64_t qd = static_cast<uint64_t>(k_df_q_heads * k_df_head_dim);
    const uint64_t kvd = static_cast<uint64_t>(k_df_kv_heads * k_df_head_dim);
    const uint64_t inter = static_cast<uint64_t>(k_df_inter);
    const uint64_t rank = static_cast<uint64_t>(k_df_sel_rank);
    const uint64_t vocab = static_cast<uint64_t>(k_vocab);

    w.add_det_q8_0_tensor("fc.weight", {static_cast<uint64_t>(target_layers_1based.size()) * h, h},
                          seed, 0.04f);
    w.add_det_bf16_tensor("enc.output_norm.weight", {h}, seed, 0.1f, 1.0f);
    w.add_det_bf16_tensor("output_norm.weight", {h}, seed, 0.1f, 1.0f);
    w.add_det_q8_0_tensor("selector_hidden.weight", {h, rank}, seed, 0.04f);
    w.add_det_bf16_tensor("selector_predecessor.weight", {rank, vocab}, seed, 0.05f);
    w.add_det_bf16_tensor("selector_successor.weight", {rank, vocab}, seed, 0.05f);

    const std::string bp = "blk.0.";
    w.add_det_bf16_tensor(bp + "attn_norm.weight", {h}, seed, 0.1f, 1.0f);
    w.add_det_bf16_tensor(bp + "ffn_norm.weight", {h}, seed, 0.1f, 1.0f);
    w.add_det_bf16_tensor(bp + "attn_q_norm.weight", {static_cast<uint64_t>(k_df_head_dim)}, seed,
                          0.1f, 1.0f);
    w.add_det_bf16_tensor(bp + "attn_k_norm.weight", {static_cast<uint64_t>(k_df_head_dim)}, seed,
                          0.1f, 1.0f);
    w.add_det_q8_0_tensor(bp + "attn_q.weight", {h, qd}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "attn_k.weight", {h, kvd}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "attn_v.weight", {h, kvd}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "attn_output.weight", {qd, h}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "ffn_gate.weight", {h, inter}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "ffn_up.weight", {h, inter}, seed, 0.04f);
    w.add_det_q8_0_tensor(bp + "ffn_down.weight", {inter, h}, seed, 0.04f);
    w.add_det_bf16_tensor(bp + "attn_conv_base", {h, static_cast<uint64_t>(k_df_conv_k), 2u}, seed,
                          0.05f);
    w.add_det_q8_0_tensor(bp + "attn_conv_proj.weight", {h, static_cast<uint64_t>(k_df_conv_proj)},
                          seed, 0.04f);
    w.add_det_bf16_tensor(bp + "ffn_conv_base", {h, static_cast<uint64_t>(k_df_conv_k), 2u}, seed,
                          0.05f);
    w.add_det_q8_0_tensor(bp + "ffn_conv_proj.weight", {h, static_cast<uint64_t>(k_df_conv_proj)},
                          seed, 0.04f);

    w.emit_tensors();
    w.write_to(path);
}

void write_lora_gguf(const std::filesystem::path& path, uint64_t seed) {
    constexpr uint64_t k_rank = 4u;
    const uint64_t h = static_cast<uint64_t>(k_hidden);
    const uint64_t gdn_v = static_cast<uint64_t>(k_gdn_v_heads * k_gdn_head_dim);
    const uint64_t q_out = static_cast<uint64_t>(k_q_heads * k_head_dim);
    const uint64_t si = static_cast<uint64_t>(k_shared_inter);

    GgufWriter w;
    w.header(0, 4);
    w.kv_str("general.type", "adapter");
    w.kv_str("adapter.type", "lora");
    w.kv_str("general.architecture", k_arch_name);
    w.kv_f32("adapter.lora.alpha", 8.0f);

    w.add_det_f32_tensor("blk.0.ssm_out.weight.lora_a", {gdn_v, k_rank}, seed, 0.05f);
    w.add_det_f32_tensor("blk.0.ssm_out.weight.lora_b", {k_rank, h}, seed, 0.05f);
    w.add_det_f32_tensor("blk.1.attn_output.weight.lora_a", {q_out, k_rank}, seed, 0.05f);
    w.add_det_f32_tensor("blk.1.attn_output.weight.lora_b", {k_rank, h}, seed, 0.05f);
    w.add_det_f32_tensor("blk.1.ffn_down_shexp.weight.lora_a", {si, k_rank}, seed, 0.05f);
    w.add_det_f32_tensor("blk.1.ffn_down_shexp.weight.lora_b", {k_rank, h}, seed, 0.05f);

    w.emit_tensors();
    w.write_to(path);
}

struct AliasedGgufTensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t ggml_type = 0;
    uint64_t rel_off = 0;
};

void write_vision_mmproj_gguf(const std::filesystem::path& path, uint64_t seed) {
    constexpr std::size_t k_align = 32u;
    constexpr uint64_t k_vh = static_cast<uint64_t>(vk::k_hidden);
    constexpr uint64_t k_patch = static_cast<uint64_t>(vk::k_patch_dim);
    constexpr uint64_t k_pos = static_cast<uint64_t>(vk::k_pos_grid * vk::k_pos_grid);
    constexpr uint64_t k_mlp = static_cast<uint64_t>(vk::k_mlp_dim);
    constexpr uint64_t k_merged = static_cast<uint64_t>(vk::k_merged);
    constexpr uint64_t k_llm = static_cast<uint64_t>(vk::k_llm_hidden);

    GgufWriter w;
    w.header(0, 4);
    w.kv_str("general.architecture", "clip");
    w.kv_bool("clip.has_vision_encoder", true);
    w.kv_u32("clip.vision.block_count", static_cast<uint32_t>(vk::k_layers));
    w.kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(vk::k_llm_hidden));

    std::vector<std::byte> data_blob;
    std::vector<AliasedGgufTensor> metas;

    auto append_f32_blob = [&](std::size_t elems, float scale, float offset) -> uint64_t {
        const uint64_t off = static_cast<uint64_t>(data_blob.size());
        const std::size_t bytes = elems * sizeof(float);
        data_blob.resize(math::align_up(data_blob.size() + bytes, k_align), std::byte{0});
        auto* dst = reinterpret_cast<float*>(data_blob.data() + off);
        for (std::size_t i = 0; i < elems; ++i) {
            dst[i] = GgufWriter::det_unit_f32(seed) * scale + offset;
        }
        return off;
    };

    auto append_bf16_blob = [&](std::size_t elems, float scale) -> uint64_t {
        const uint64_t off = static_cast<uint64_t>(data_blob.size());
        const std::size_t bytes = elems * sizeof(uint16_t);
        data_blob.resize(math::align_up(data_blob.size() + bytes, k_align), std::byte{0});
        auto* dst = reinterpret_cast<uint16_t*>(data_blob.data() + off);
        for (std::size_t i = 0; i < elems; ++i) {
            dst[i] = f32_to_bf16(GgufWriter::det_unit_f32(seed) * scale);
        }
        return off;
    };

    auto push_meta = [&](std::string name, std::vector<uint64_t> ne, uint32_t type,
                         uint64_t rel_off) {
        metas.push_back(AliasedGgufTensor{std::move(name), std::move(ne), type, rel_off});
    };

    push_meta("v.patch_embd.weight", {k_patch, k_vh}, GgufWriter::k_ggml_bf16,
              append_bf16_blob(static_cast<std::size_t>(k_patch * k_vh), 0.04f));
    push_meta("v.patch_embd.bias", {k_vh}, GgufWriter::k_ggml_f32,
              append_f32_blob(static_cast<std::size_t>(k_vh), 0.02f, 0.0f));
    push_meta("v.position_embd.weight", {k_vh, k_pos}, GgufWriter::k_ggml_bf16,
              append_bf16_blob(static_cast<std::size_t>(k_vh * k_pos), 0.04f));

    const uint64_t off_ln_w = append_f32_blob(static_cast<std::size_t>(k_vh), 0.1f, 1.0f);
    const uint64_t off_ln_b = append_f32_blob(static_cast<std::size_t>(k_vh), 0.02f, 0.0f);
    const uint64_t off_wqkv = append_bf16_blob(static_cast<std::size_t>(3u * k_vh * k_vh), 0.03f);
    const uint64_t off_bqkv = append_f32_blob(static_cast<std::size_t>(3u * k_vh), 0.02f, 0.0f);
    const uint64_t off_wo = append_bf16_blob(static_cast<std::size_t>(k_vh * k_vh), 0.03f);
    const uint64_t off_bo = append_f32_blob(static_cast<std::size_t>(k_vh), 0.02f, 0.0f);
    const uint64_t off_fc1 = append_bf16_blob(static_cast<std::size_t>(k_mlp * k_vh), 0.03f);
    const uint64_t off_bfc1 = append_f32_blob(static_cast<std::size_t>(k_mlp), 0.02f, 0.0f);
    const uint64_t off_fc2 = append_bf16_blob(static_cast<std::size_t>(k_vh * k_mlp), 0.03f);
    const uint64_t off_bfc2 = append_f32_blob(static_cast<std::size_t>(k_vh), 0.02f, 0.0f);

    for (int i = 0; i < vk::k_layers; ++i) {
        const std::string gp = "v.blk." + std::to_string(i) + ".";
        push_meta(gp + "ln1.weight", {k_vh}, GgufWriter::k_ggml_f32, off_ln_w);
        push_meta(gp + "ln1.bias", {k_vh}, GgufWriter::k_ggml_f32, off_ln_b);
        push_meta(gp + "ln2.weight", {k_vh}, GgufWriter::k_ggml_f32, off_ln_w);
        push_meta(gp + "ln2.bias", {k_vh}, GgufWriter::k_ggml_f32, off_ln_b);
        push_meta(gp + "attn_qkv.weight", {k_vh, 3u * k_vh}, GgufWriter::k_ggml_bf16, off_wqkv);
        push_meta(gp + "attn_qkv.bias", {3u * k_vh}, GgufWriter::k_ggml_f32, off_bqkv);
        push_meta(gp + "attn_out.weight", {k_vh, k_vh}, GgufWriter::k_ggml_bf16, off_wo);
        push_meta(gp + "attn_out.bias", {k_vh}, GgufWriter::k_ggml_f32, off_bo);
        push_meta(gp + "ffn_up.weight", {k_vh, k_mlp}, GgufWriter::k_ggml_bf16, off_fc1);
        push_meta(gp + "ffn_up.bias", {k_mlp}, GgufWriter::k_ggml_f32, off_bfc1);
        push_meta(gp + "ffn_down.weight", {k_mlp, k_vh}, GgufWriter::k_ggml_bf16, off_fc2);
        push_meta(gp + "ffn_down.bias", {k_vh}, GgufWriter::k_ggml_f32, off_bfc2);
    }

    push_meta("v.post_ln.weight", {k_vh}, GgufWriter::k_ggml_f32, off_ln_w);
    push_meta("v.post_ln.bias", {k_vh}, GgufWriter::k_ggml_f32, off_ln_b);
    push_meta("mm.0.weight", {k_merged, k_merged}, GgufWriter::k_ggml_bf16,
              append_bf16_blob(static_cast<std::size_t>(k_merged * k_merged), 0.02f));
    push_meta("mm.0.bias", {k_merged}, GgufWriter::k_ggml_f32,
              append_f32_blob(static_cast<std::size_t>(k_merged), 0.02f, 0.0f));
    push_meta("mm.2.weight", {k_merged, k_llm}, GgufWriter::k_ggml_bf16,
              append_bf16_blob(static_cast<std::size_t>(k_merged * k_llm), 0.02f));
    push_meta("mm.2.bias", {k_llm}, GgufWriter::k_ggml_f32,
              append_f32_blob(static_cast<std::size_t>(k_llm), 0.02f, 0.0f));

    const uint64_t tensor_count = static_cast<uint64_t>(metas.size());
    std::memcpy(w.buf.data() + 8u, &tensor_count, sizeof(tensor_count));
    for (const AliasedGgufTensor& t : metas) {
        w.str(t.name);
        w.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (uint64_t dim : t.ne) w.pod<uint64_t>(dim);
        w.pod<uint32_t>(t.ggml_type);
        w.pod<uint64_t>(t.rel_off);
    }
    w.pad_to(k_align);
    w.raw(data_blob.data(), data_blob.size());
    w.write_to(path);
}

Geometry qwen4_geometry() noexcept {
    Geometry g{};
    g.hidden = k_hidden;
    g.vocab_size = k_vocab;
    g.shortlist_size = k_shortlist;
    g.num_layers = k_num_layers;
    g.num_visits = k_num_layers;
    g.q_heads = k_q_heads;
    g.kv_heads = k_kv_heads;
    g.head_dim = k_head_dim;
    g.inter_size = k_inter;
    g.experts = k_experts;
    g.top_k = k_top_k;
    g.min_long_prompt_tokens = k_min_long_prompt_tokens;
    g.max_vram_bytes = k_max_synthetic_vram_bytes;
    return g;
}

CheckpointPaths qwen4_write_checkpoint(const std::filesystem::path& out_dir,
                                       const BuildOptions& opts) {
    std::filesystem::create_directories(out_dir);
    CheckpointPaths cp{};
    cp.model_path = out_dir / "qwen4_synthetic.gguf";
    cp.eos_token_id = k_eos_token_id;
    cp.image_placeholder_token_id = k_image_pad_token_id;

    const bool with_mtp = opts.with_native_drafter || opts.with_quantized_drafter;
    write_qwen4_model_gguf(cp.model_path, with_mtp, true, opts.seed ^ 0x51340001ULL);

    if (opts.with_native_drafter || opts.with_quantized_drafter) {
        const auto df_path = out_dir / "dflash2_q8.gguf";
        write_dflash2_gguf(df_path, opts.seed ^ 0x5134DF02ULL);
        cp.dflash2_drafter_path = df_path;
        if (opts.with_quantized_drafter) {
            cp.quantized_drafter_path = df_path;
            cp.quantized_drafter_kind = spec::Kind::dflash2;
        }
    }
    if (opts.with_lora) {
        const auto lora_a = out_dir / "lora_a.gguf";
        const auto lora_b = out_dir / "lora_b.gguf";
        write_lora_gguf(lora_a, opts.seed ^ 0xA11CE001ULL);
        write_lora_gguf(lora_b, opts.seed ^ 0xB0B00002ULL);
        cp.lora_a_path = lora_a;
        cp.lora_b_path = lora_b;
    }
    if (opts.with_vision) {
        const auto vis_path = out_dir / "mmproj-qwen4.gguf";
        write_vision_mmproj_gguf(vis_path, opts.seed ^ 0x5134B150ULL);
        cp.vision_path = vis_path;
    }
    return cp;
}

ChatSamples qwen4_chat_samples() {
    ChatSamples s{};
    s.chat_template = std::string(k_qwen4_chat_template);
    s.special_tokens.reserve(k_qwen4_specials.size());
    for (std::string_view tok : k_qwen4_specials) {
        s.special_tokens.emplace_back(tok);
    }
    s.think_commentary_tool_raw =
        "Checking Rome forecast first.</think>Let me look up Rome weather.\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
        "</parameter>\n</function>\n</tool_call><|im_end|>";
    s.no_think_tool_raw =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
        "</parameter>\n</function>\n</tool_call><|im_end|>";
    s.expected_tool_name = "get_weather";
    s.expected_tool_arg_val = "Rome";
    s.expected_think_substr = "Rome forecast";
    s.expected_commentary_substr = "Rome weather";
    s.has_recipient_xml_binding = false;
    return s;
}

}  // namespace

const SyntheticFamily& qwen4_synthetic() noexcept {
    static constexpr SyntheticFamily k_family{
        .id = models::ArchFamily::qwen4,
        .name = "qwen4",
        .ready = true,
        .geometry = &qwen4_geometry,
        .write_checkpoint = &qwen4_write_checkpoint,
        .chat_samples = &qwen4_chat_samples,
        .max_observe_rows = 32,
    };
    return k_family;
}

}  // namespace seppia::test::synthetic
