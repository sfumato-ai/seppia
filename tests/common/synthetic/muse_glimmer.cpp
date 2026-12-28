#include "synthetic/muse_glimmer.h"

#include "core/convert.h"
#include "core/math.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/vision_layout.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::test::synthetic {
namespace {

namespace mg = seppia::models::muse_glimmer;

constexpr int k_hidden = 256;
constexpr int k_vocab = 1024;
constexpr int k_layers = 4;
constexpr int k_q_heads = 4;
constexpr int k_kv_heads = 2;
constexpr int k_head_dim = 128;
constexpr int k_inter = 512;
constexpr int k_swa_window = 64;
constexpr int k_max_pos = 2048;
constexpr int32_t k_eos_id = 257;
constexpr int32_t k_image_placeholder_id = 269;
constexpr int32_t k_dflash_mask_id = 1020;

constexpr int k_vis_layers = 2;
constexpr int k_vis_hidden = 192;
constexpr int k_vis_heads = 2;
constexpr int k_vis_head_dim = 96;
constexpr int k_vis_inter = 256;
constexpr int k_vis_patch = 14;
constexpr int k_vis_merge = 2;
constexpr int k_vis_pos_emb = 16;
constexpr int k_vis_max_tokens = 256;
constexpr int k_vis_adapter_dim = 128;

constexpr int k_df_layers = 2;
constexpr int k_df_heads = 4;
constexpr int k_df_kv_heads = 2;
constexpr int k_df_head_dim = 64;
constexpr int k_df_inter = 256;
constexpr int k_df_block = 8;
constexpr int k_df_conv_taps = 2;
constexpr int k_df_conv_group = 16;
constexpr int k_df_sel_rank = 128;
constexpr int k_df_sel_topk = 16;

struct TensorBuilder {
    std::deque<std::vector<uint16_t>> bf16_bufs;
    std::deque<std::vector<float>> f32_bufs;
    std::vector<weights::safetensors::WriteTensor> tensors;

    static std::size_t elem_count(std::initializer_list<int64_t> shape) noexcept {
        std::size_t n = 1;
        for (int64_t d : shape) n *= static_cast<std::size_t>(d);
        return n;
    }

    void add_bf16(std::string name, std::initializer_list<int64_t> shape, uint64_t& seed,
                  float scale, float offset = 0.0f) {
        const std::size_t n = elem_count(shape);
        auto& vals = bf16_bufs.emplace_back(n);
        for (uint16_t& v : vals) {
            v = f32_to_bf16(GgufWriter::det_unit_f32(seed) * scale + offset);
        }
        tensors.push_back({std::move(name), weights::Storage::bf16, std::vector<int64_t>(shape),
                           std::as_bytes(std::span<const uint16_t>(vals))});
    }

    void add_bf16_embed(std::string name, int vocab, int hidden, uint64_t& seed) {
        auto& vals = bf16_bufs.emplace_back(static_cast<std::size_t>(vocab) *
                                            static_cast<std::size_t>(hidden));
        constexpr int k_bands = 32;
        const int band = std::max(1, hidden / k_bands);
        for (int r = 0; r < vocab; ++r) {
            const int target_band = (r * 7 + 3) % k_bands;
            for (int c = 0; c < hidden; ++c) {
                float w = GgufWriter::det_unit_f32(seed) * 0.08f;
                if ((c / band) == target_band) {
                    w += ((c & 1) == 0 ? 0.90f : -0.90f);
                }
                vals[static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden) +
                     static_cast<std::size_t>(c)] = f32_to_bf16(w);
            }
        }
        tensors.push_back({std::move(name), weights::Storage::bf16, {vocab, hidden},
                           std::as_bytes(std::span<const uint16_t>(vals))});
    }

    void add_bf16_lm_head(std::string name, int vocab, int hidden, uint64_t& seed) {
        auto& vals = bf16_bufs.emplace_back(static_cast<std::size_t>(vocab) *
                                            static_cast<std::size_t>(hidden));
        constexpr int k_hot_base = 16;
        constexpr int k_hot_count = 32;
        const int band = std::max(1, hidden / k_hot_count);
        for (int r = 0; r < vocab; ++r) {
            const bool is_hot = (r >= k_hot_base && r < k_hot_base + k_hot_count);
            const int band_idx = r - k_hot_base;
            for (int c = 0; c < hidden; ++c) {
                float w = GgufWriter::det_unit_f32(seed) * (is_hot ? 0.35f : 0.20f);
                if (is_hot && (c / band) == band_idx) {
                    w += ((c & 1) == 0 ? 4.5f : -4.5f);
                }
                vals[static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden) +
                     static_cast<std::size_t>(c)] = f32_to_bf16(w);
            }
        }
        tensors.push_back({std::move(name), weights::Storage::bf16, {vocab, hidden},
                           std::as_bytes(std::span<const uint16_t>(vals))});
    }

    void add_f32_const(std::string name, std::initializer_list<int64_t> shape, float val) {
        const std::size_t n = elem_count(shape);
        auto& vals = f32_bufs.emplace_back(n, val);
        tensors.push_back({std::move(name), weights::Storage::f32, std::vector<int64_t>(shape),
                           std::as_bytes(std::span<const float>(vals))});
    }

    void write(const std::filesystem::path& path) const {
        if (path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
        }
        weights::safetensors::write_file(path, tensors);
    }
};

nlohmann::json make_vision_config_json() {
    return {
        {"model_type", "muse_glimmer_vision"},
        {"hidden_size", k_vis_hidden},
        {"num_hidden_layers", k_vis_layers},
        {"num_attention_heads", k_vis_heads},
        {"head_dim", k_vis_head_dim},
        {"intermediate_size", k_vis_inter},
        {"patch_size", k_vis_patch},
        {"spatial_merge_size", k_vis_merge},
        {"pos_emb_size", k_vis_pos_emb},
        {"window_patches", k_vis_pos_emb},
        {"max_tokens", k_vis_max_tokens},
        {"adapter_dim", k_vis_adapter_dim},
        {"rope_theta", mg::k_vision_rope_theta},
        {"norm_eps", mg::k_vision_norm_eps},
        {"use_ij_pos_encoding", true},
    };
}

void append_vision_tensors(TensorBuilder& tb, uint64_t& seed) {
    constexpr int k_patch_t2 = 2 * 3 * k_vis_patch * k_vis_patch;
    constexpr int k_pos_rows = k_vis_pos_emb * k_vis_pos_emb;
    constexpr int k_merge_in = k_vis_merge * k_vis_merge * k_vis_hidden;

    tb.add_bf16("model.vision_tower.patch_embedder.patch_embedding.weight",
                {k_vis_hidden, k_patch_t2}, seed, 0.03f);
    tb.add_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight",
                {k_pos_rows, k_vis_hidden}, seed, 0.02f);
    tb.add_f32_const("model.vision_tower.ln_pre.weight", {k_vis_hidden}, 1.0f);
    tb.add_f32_const("model.vision_tower.ln_pre.bias", {k_vis_hidden}, 0.0f);
    tb.add_f32_const("model.vision_tower.ln_post.weight", {k_vis_hidden}, 1.0f);
    tb.add_f32_const("model.vision_tower.ln_post.bias", {k_vis_hidden}, 0.0f);

    for (int l = 0; l < k_vis_layers; ++l) {
        const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        tb.add_f32_const(p + "norm1.weight", {k_vis_hidden}, 1.0f);
        tb.add_f32_const(p + "norm1.bias", {k_vis_hidden}, 0.0f);
        tb.add_f32_const(p + "norm2.weight", {k_vis_hidden}, 1.0f);
        tb.add_f32_const(p + "norm2.bias", {k_vis_hidden}, 0.0f);
        tb.add_bf16(p + "attn.q_proj.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.03f);
        tb.add_bf16(p + "attn.q_proj.bias", {k_vis_hidden}, seed, 0.002f);
        tb.add_bf16(p + "attn.k_proj.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.03f);
        tb.add_bf16(p + "attn.k_proj.bias", {k_vis_hidden}, seed, 0.002f);
        tb.add_bf16(p + "attn.v_proj.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.03f);
        tb.add_bf16(p + "attn.v_proj.bias", {k_vis_hidden}, seed, 0.002f);
        tb.add_bf16(p + "attn.proj.weight", {k_vis_hidden, k_vis_hidden}, seed, 0.03f);
        tb.add_bf16(p + "attn.proj.bias", {k_vis_hidden}, seed, 0.002f);
        tb.add_bf16(p + "mlp.fc1.weight", {k_vis_inter, k_vis_hidden}, seed, 0.03f);
        tb.add_bf16(p + "mlp.fc1.bias", {k_vis_inter}, seed, 0.002f);
        tb.add_bf16(p + "mlp.fc2.weight", {k_vis_hidden, k_vis_inter}, seed, 0.03f);
        tb.add_bf16(p + "mlp.fc2.bias", {k_vis_hidden}, seed, 0.002f);
    }

    tb.add_bf16("model.vision_adapter.fc1.weight", {k_vis_adapter_dim, k_merge_in}, seed, 0.03f);
    tb.add_bf16("model.vision_adapter.fc2.weight", {k_vis_adapter_dim, k_vis_adapter_dim}, seed,
                0.03f);
    tb.add_bf16("model.vision_projection.weight", {k_hidden, k_vis_adapter_dim}, seed, 0.03f);
}

void write_model_checkpoint(const std::filesystem::path& model_dir, bool include_vision,
                            uint64_t seed) {
    nlohmann::json layer_types = nlohmann::json::array();
    nlohmann::json layer_rope_theta = nlohmann::json::array();
    for (int l = 0; l < k_layers; ++l) {
        const bool is_sliding = mg::is_default_sliding_layer(l);
        layer_types.push_back(is_sliding ? "sliding_attention" : "full_attention");
        layer_rope_theta.push_back(is_sliding ? mg::k_default_rope_theta : 0.0f);
    }

    nlohmann::json root = {
        {"architectures", nlohmann::json::array({"MuseGlimmerForConditionalGeneration"})},
        {"model_type", "muse_glimmer"},
        {"image_token_id", k_image_placeholder_id},
        {"video_token_id", 268},
        {"text_config",
         {
             {"model_type", "muse_glimmer_text"},
             {"hidden_size", k_hidden},
             {"num_hidden_layers", k_layers},
             {"num_attention_heads", k_q_heads},
             {"num_key_value_heads", k_kv_heads},
             {"head_dim", k_head_dim},
             {"intermediate_size", k_inter},
             {"vocab_size", k_vocab},
             {"sliding_window", k_swa_window},
             {"max_position_embeddings", k_max_pos},
             {"rms_norm_eps", mg::k_default_rms_norm_eps},
             {"post_norm_eps", mg::k_default_post_norm_eps},
             {"qk_scale_factor", mg::k_default_qk_scale_factor},
             {"output_multiplier", mg::k_default_output_multiplier},
             {"final_logit_softcapping", mg::k_default_final_logit_softcapping},
             {"rope_parameters",
              {{"rope_theta", mg::k_default_rope_theta}, {"rope_type", "default"}}},
             {"layer_types", std::move(layer_types)},
             {"layer_rope_theta", std::move(layer_rope_theta)},
         }},
    };
    if (include_vision) root["vision_config"] = make_vision_config_json();
    write_text_file(model_dir / "config.json", root.dump(2));

    constexpr int k_q_dim = k_q_heads * k_head_dim;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;

    TensorBuilder tb;
    tb.add_bf16_embed("model.language_model.embed_tokens.weight", k_vocab, k_hidden, seed);
    tb.add_f32_const("model.language_model.norm.weight", {k_hidden}, 1.0f);
    tb.add_bf16_lm_head("lm_head.weight", k_vocab, k_hidden, seed);

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        tb.add_f32_const(p + "input_layernorm.weight", {k_hidden}, 0.0f);
        tb.add_f32_const(p + "post_attention_layernorm.weight", {k_hidden}, 0.0f);
        tb.add_f32_const(p + "pre_feedforward_layernorm.weight", {k_hidden}, 0.0f);
        tb.add_f32_const(p + "post_feedforward_layernorm.weight", {k_hidden}, 0.0f);
        tb.add_bf16(p + "self_attn.q_proj.weight", {k_q_dim, k_hidden}, seed, 0.025f);
        tb.add_bf16(p + "self_attn.k_proj.weight", {k_kv_dim, k_hidden}, seed, 0.025f);
        tb.add_bf16(p + "self_attn.v_proj.weight", {k_kv_dim, k_hidden}, seed, 0.025f);
        tb.add_bf16(p + "self_attn.gate_proj.weight", {k_q_dim, k_hidden}, seed, 0.025f);
        tb.add_bf16(p + "self_attn.o_proj.weight", {k_hidden, k_q_dim}, seed, 0.025f);
        tb.add_bf16(p + "mlp.gate_proj.weight", {k_inter, k_hidden}, seed, 0.025f);
        tb.add_bf16(p + "mlp.up_proj.weight", {k_inter, k_hidden}, seed, 0.025f);
        tb.add_bf16(p + "mlp.down_proj.weight", {k_hidden, k_inter}, seed, 0.025f);
    }
    if (include_vision) {
        uint64_t vis_seed = seed ^ 0x2222ULL;
        append_vision_tensors(tb, vis_seed);
    }
    tb.write(model_dir / "model.safetensors");
}

void write_dflash2_bf16_checkpoint(const std::filesystem::path& df_dir, uint64_t seed) {
    constexpr int k_q_dim = k_df_heads * k_df_head_dim;
    constexpr int k_kv_dim = k_df_kv_heads * k_df_head_dim;
    constexpr int k_num_taps = 2;
    constexpr int k_tap_cols = k_num_taps * k_hidden;
    constexpr int k_conv_proj = 2 * k_df_conv_taps * (k_hidden / k_df_conv_group);

    nlohmann::json cfg = {
        {"architectures", nlohmann::json::array({"MuseGlimmerDFlash2DraftModel"})},
        {"hidden_size", k_hidden},
        {"intermediate_size", k_df_inter},
        {"num_hidden_layers", k_df_layers},
        {"num_attention_heads", k_df_heads},
        {"num_key_value_heads", k_df_kv_heads},
        {"head_dim", k_df_head_dim},
        {"vocab_size", k_vocab},
        {"num_target_layers", k_layers},
        {"rms_norm_eps", 1e-5f},
        {"rope_theta", 10000.0f},
        {"sliding_window", k_swa_window},
        {"use_sliding_window", true},
        {"is_causal", true},
        {"layer_types", nlohmann::json::array({"sliding_attention", "full_attention"})},
        {"dflash_config",
         {
             {"block_size", k_df_block},
             {"target_layer_ids", nlohmann::json::array({0, 2})},
             {"mask_token_id", k_dflash_mask_id},
             {"conv_kernel_size", k_df_conv_taps},
             {"conv_group_size", k_df_conv_group},
             {"selector_rank", k_df_sel_rank},
             {"selector_top_k", k_df_sel_topk},
             {"valid_vocab_size", k_vocab},
             {"target_architecture", "muse_glimmer"},
         }},
    };
    write_text_file(df_dir / "config.json", cfg.dump(2));

    TensorBuilder tb;
    tb.add_bf16("fc.weight", {k_hidden, k_tap_cols}, seed, 0.05f);
    tb.add_bf16("hidden_norm.weight", {k_hidden}, seed, 0.03f, 1.0f);
    tb.add_bf16("norm.weight", {k_hidden}, seed, 0.03f, 1.0f);
    tb.add_bf16("candidate_selector.hidden_projection.weight", {k_df_sel_rank, k_hidden}, seed,
                0.05f);
    tb.add_bf16("candidate_selector.predecessor_codebook", {k_vocab, k_df_sel_rank}, seed, 0.15f);
    tb.add_bf16("candidate_selector.successor_codebook", {k_vocab, k_df_sel_rank}, seed, 0.15f);

    for (int l = 0; l < k_df_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        tb.add_bf16(p + "input_layernorm.weight", {k_hidden}, seed, 0.03f, 1.0f);
        tb.add_bf16(p + "post_attention_layernorm.weight", {k_hidden}, seed, 0.03f, 1.0f);
        tb.add_bf16(p + "self_attn.q_norm.weight", {k_df_head_dim}, seed, 0.03f, 1.0f);
        tb.add_bf16(p + "self_attn.k_norm.weight", {k_df_head_dim}, seed, 0.03f, 1.0f);
        tb.add_bf16(p + "self_attn.q_proj.weight", {k_q_dim, k_hidden}, seed, 0.05f);
        tb.add_bf16(p + "self_attn.k_proj.weight", {k_kv_dim, k_hidden}, seed, 0.05f);
        tb.add_bf16(p + "self_attn.v_proj.weight", {k_kv_dim, k_hidden}, seed, 0.05f);
        tb.add_bf16(p + "self_attn.o_proj.weight", {k_hidden, k_q_dim}, seed, 0.05f);
        tb.add_bf16(p + "mlp.gate_proj.weight", {k_df_inter, k_hidden}, seed, 0.05f);
        tb.add_bf16(p + "mlp.up_proj.weight", {k_df_inter, k_hidden}, seed, 0.05f);
        tb.add_bf16(p + "mlp.down_proj.weight", {k_hidden, k_df_inter}, seed, 0.05f);
        tb.add_bf16(p + "attention_conv.base_kernel", {2, k_df_conv_taps, k_hidden}, seed, 0.05f);
        tb.add_bf16(p + "attention_conv.kernel_projection.weight", {k_conv_proj, k_hidden}, seed,
                    0.05f);
        tb.add_bf16(p + "mlp_conv.base_kernel", {2, k_df_conv_taps, k_hidden}, seed, 0.05f);
        tb.add_bf16(p + "mlp_conv.kernel_projection.weight", {k_conv_proj, k_hidden}, seed, 0.05f);
    }
    tb.write(df_dir / "model.safetensors");
}

void write_dflash2_q8_gguf(const std::filesystem::path& path, uint64_t seed) {
    constexpr uint64_t k_q_dim = static_cast<uint64_t>(k_df_heads * k_df_head_dim);
    constexpr uint64_t k_kv_dim = static_cast<uint64_t>(k_df_kv_heads * k_df_head_dim);
    constexpr uint64_t k_tap_cols = 2u * static_cast<uint64_t>(k_hidden);
    constexpr uint64_t k_conv_proj =
        static_cast<uint64_t>(2 * k_df_conv_taps * (k_hidden / k_df_conv_group));

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    GgufWriter w;
    w.header(0, 24);
    w.kv_str("general.architecture", "dflash");
    w.kv_u32("dflash.embedding_length", static_cast<uint32_t>(k_hidden));
    w.kv_u32("dflash.feed_forward_length", static_cast<uint32_t>(k_df_inter));
    w.kv_u32("dflash.block_count", static_cast<uint32_t>(k_df_layers));
    w.kv_u32("dflash.attention.head_count", static_cast<uint32_t>(k_df_heads));
    w.kv_u32("dflash.attention.head_count_kv", static_cast<uint32_t>(k_df_kv_heads));
    w.kv_u32("dflash.attention.key_length", static_cast<uint32_t>(k_df_head_dim));
    w.kv_u32("dflash.num_target_layers", static_cast<uint32_t>(k_layers));
    w.kv_u32("dflash.vocab_size", static_cast<uint32_t>(k_vocab));
    w.kv_u32("dflash.valid_vocab_size", static_cast<uint32_t>(k_vocab));
    w.kv_u32("dflash.attention.sliding_window", static_cast<uint32_t>(k_swa_window));
    w.kv_bool("dflash.attention.use_sliding_window", true);
    w.kv_bool("dflash.attention.causal", true);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("dflash.rope.freq_base", 10000.0f);
    w.kv_u32("dflash.block_size", static_cast<uint32_t>(k_df_block));
    w.kv_u32("dflash.mask_token_id", static_cast<uint32_t>(k_dflash_mask_id));
    w.kv_u32("dflash.conv_kernel_size", static_cast<uint32_t>(k_df_conv_taps));
    w.kv_u32("dflash.conv_group_size", static_cast<uint32_t>(k_df_conv_group));
    w.kv_u32("dflash.selector_rank", static_cast<uint32_t>(k_df_sel_rank));
    w.kv_u32("dflash.selector_top_k", static_cast<uint32_t>(k_df_sel_topk));
    constexpr std::array<uint32_t, 2> k_one_based_targets = {1u, 3u};
    w.kv_u32_array("dflash.target_layers", k_one_based_targets);
    constexpr std::array<bool, 2> k_swa_pat = {true, false};
    w.kv_bool_array("dflash.attention.sliding_window_pattern", k_swa_pat);
    w.kv_str("dflash.target_architecture", "muse_glimmer");

    w.add_det_q8_0_tensor("fc.weight", {k_tap_cols, static_cast<uint64_t>(k_hidden)}, seed, 0.05f);
    w.add_det_bf16_tensor("enc.output_norm.weight", {static_cast<uint64_t>(k_hidden)}, seed, 0.03f,
                          1.0f);
    w.add_det_bf16_tensor("output_norm.weight", {static_cast<uint64_t>(k_hidden)}, seed, 0.03f,
                          1.0f);
    w.add_det_q8_0_tensor("selector_hidden.weight",
                          {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_df_sel_rank)},
                          seed, 0.05f);
    w.add_det_bf16_tensor("selector_predecessor.weight",
                          {static_cast<uint64_t>(k_df_sel_rank), static_cast<uint64_t>(k_vocab)},
                          seed, 0.15f);
    w.add_det_bf16_tensor("selector_successor.weight",
                          {static_cast<uint64_t>(k_df_sel_rank), static_cast<uint64_t>(k_vocab)},
                          seed, 0.15f);

    for (int l = 0; l < k_df_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        w.add_det_bf16_tensor(p + "attn_norm.weight", {static_cast<uint64_t>(k_hidden)}, seed,
                              0.03f, 1.0f);
        w.add_det_bf16_tensor(p + "ffn_norm.weight", {static_cast<uint64_t>(k_hidden)}, seed, 0.03f,
                              1.0f);
        w.add_det_bf16_tensor(p + "attn_q_norm.weight", {static_cast<uint64_t>(k_df_head_dim)},
                              seed, 0.03f, 1.0f);
        w.add_det_bf16_tensor(p + "attn_k_norm.weight", {static_cast<uint64_t>(k_df_head_dim)},
                              seed, 0.03f, 1.0f);
        w.add_det_q8_0_tensor(p + "attn_q.weight", {static_cast<uint64_t>(k_hidden), k_q_dim}, seed,
                              0.05f);
        w.add_det_q8_0_tensor(p + "attn_k.weight", {static_cast<uint64_t>(k_hidden), k_kv_dim},
                              seed, 0.05f);
        w.add_det_q8_0_tensor(p + "attn_v.weight", {static_cast<uint64_t>(k_hidden), k_kv_dim},
                              seed, 0.05f);
        w.add_det_q8_0_tensor(p + "attn_output.weight", {k_q_dim, static_cast<uint64_t>(k_hidden)},
                              seed, 0.05f);
        w.add_det_q8_0_tensor(p + "ffn_gate.weight",
                              {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_df_inter)},
                              seed, 0.05f);
        w.add_det_q8_0_tensor(p + "ffn_up.weight",
                              {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_df_inter)},
                              seed, 0.05f);
        w.add_det_q8_0_tensor(p + "ffn_down.weight",
                              {static_cast<uint64_t>(k_df_inter), static_cast<uint64_t>(k_hidden)},
                              seed, 0.05f);
        w.add_det_bf16_tensor(
            p + "attn_conv_base",
            {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_df_conv_taps), 2u}, seed,
            0.05f);
        w.add_det_q8_0_tensor(p + "attn_conv_proj.weight",
                              {static_cast<uint64_t>(k_hidden), k_conv_proj}, seed, 0.05f);
        w.add_det_bf16_tensor(
            p + "ffn_conv_base",
            {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_df_conv_taps), 2u}, seed,
            0.05f);
        w.add_det_q8_0_tensor(p + "ffn_conv_proj.weight",
                              {static_cast<uint64_t>(k_hidden), k_conv_proj}, seed, 0.05f);
    }

    w.emit_tensors();
    w.write_to(path);
}

std::filesystem::path write_lora_adapter(const std::filesystem::path& dir, uint64_t seed) {
    constexpr int k_rank = 4;
    constexpr int k_q_dim = k_q_heads * k_head_dim;

    const nlohmann::json cfg = {{"lora_alpha", 8.0}, {"r", k_rank}};
    write_text_file(dir / "adapter_config.json", cfg.dump(2));

    TensorBuilder tb;
    tb.add_bf16("model.language_model.layers.0.self_attn.q_proj.lora_A.weight", {k_rank, k_hidden},
                seed, 0.06f);
    tb.add_bf16("model.language_model.layers.0.self_attn.q_proj.lora_B.weight", {k_q_dim, k_rank},
                seed, 0.06f);
    tb.add_bf16("model.language_model.layers.0.mlp.down_proj.lora_A.weight", {k_rank, k_inter},
                seed, 0.06f);
    tb.add_bf16("model.language_model.layers.0.mlp.down_proj.lora_B.weight", {k_hidden, k_rank},
                seed, 0.06f);
    const auto weights_path = dir / "adapter_model.safetensors";
    tb.write(weights_path);
    return weights_path;
}

Geometry muse_glimmer_geometry() noexcept {
    Geometry g{};
    g.hidden = k_hidden;
    g.vocab_size = k_vocab;
    g.shortlist_size = 256;
    g.num_layers = k_layers;
    g.num_visits = k_layers;
    g.q_heads = k_q_heads;
    g.kv_heads = k_kv_heads;
    g.head_dim = k_head_dim;
    g.inter_size = k_inter;
    g.experts = 0;
    g.top_k = 0;
    g.min_long_prompt_tokens = k_min_long_prompt_tokens;
    g.max_vram_bytes = k_max_synthetic_vram_bytes;
    return g;
}

CheckpointPaths muse_glimmer_write_checkpoint(const std::filesystem::path& out_dir,
                                              const BuildOptions& opts) {
    CheckpointPaths cp{};
    const auto model_dir = out_dir / "model";
    write_model_checkpoint(model_dir, opts.with_vision, opts.seed ^ 0x1111ULL);
    cp.model_path = model_dir;
    cp.eos_token_id = k_eos_id;
    cp.image_placeholder_token_id = k_image_placeholder_id;

    if (opts.with_native_drafter) {
        const auto df_dir = out_dir / "dflash2";
        write_dflash2_bf16_checkpoint(df_dir, opts.seed ^ 0x3333ULL);
        cp.drafter_path = df_dir;
    }
    if (opts.with_quantized_drafter) {
        const auto q8_path = out_dir / "dflash-muse_glimmer-q8_0.gguf";
        write_dflash2_q8_gguf(q8_path, opts.seed ^ 0x4444ULL);
        cp.quantized_drafter_path = q8_path;
    }
    if (opts.with_lora) {
        cp.lora_a_path = write_lora_adapter(out_dir / "lora_a", opts.seed ^ 0x5555ULL);
        cp.lora_b_path = write_lora_adapter(out_dir / "lora_b", opts.seed ^ 0x6666ULL);
    }
    return cp;
}

constexpr std::array<std::string_view, 2> k_template_parts = {
    R"mg_jinja({%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set cutoff_date = cutoff_date | default('2026-02-28') -%}
{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: low, medium, high, xhigh.') -}}
{%- endif -%}
{%- set deferred_render_mode = deferred_render_mode | default('tool_name_and_description') -%}
{%- macro esc(value) -%}
    {{- value | string
        | replace('<|', '< |')
        | replace('<image>', '< image>')
        | replace('<video>', '< video>') -}}
{%- endmacro -%}
{%- macro esc_header(value) -%}
    {{- esc(value) | replace('\r', ' ') | replace('\n', ' ') -}}
{%- endmacro -%}
{%- macro esc_attr(value) -%}
    {{- esc_header(value)
        | replace('&', '&amp;')
        | replace('"', '&quot;')
        | replace("'", '&#39;')
        | replace('<', '&lt;')
        | replace('>', '&gt;') -}}
{%- endmacro -%}
{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- esc(content) -}}
    {%- elif content is not none -%}
        {%- for part in content -%}
            {%- set part_type = part.get('type', '') -%}
            {%- if part_type in ['image', 'input_image', 'image_url'] -%}
                {{- '<|patch|>' -}}
            {%- elif part_type in ['video', 'input_video', 'video_url'] -%}
                {{- '<|video|>' -}}
            {%- elif part_type in ['text', 'input_text', 'output_text'] -%}
                {{- esc(part.get('text', '')) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_atem(tc) -%}
    {%- set args = tc.function.arguments -%}
    {%- if args is not mapping -%}
        {{- raise_exception('tool_call.function.arguments must be a dict') -}}
    {%- endif -%}
    {{- '<atem:function_calls>\n<atem:invoke name="' -}}{{- esc_attr(tc.function.name) -}}{{- '">\n' -}}
    {%- for k, v in args.items() -%}
        {{- '<atem:parameter name="' -}}{{- esc_attr(k) -}}{{- '">' -}}
        {%- if v is boolean -%}
            {{- 'true' if v else 'false' -}}
        {%- elif v is none -%}
            null
        {%- elif v is mapping or (v is iterable and v is not string) -%}
            {{- esc(v | tojson) -}}
        {%- else -%}
            {{- esc(v) -}}
        {%- endif -%}
        {{- '</atem:parameter>\n' -}}
    {%- endfor -%}
    {{- '</atem:invoke>\n</atem:function_calls>' -}}
{%- endmacro -%}
{%- macro fn_line(name, fn, deferred) -%}
    {%- set desc = fn.description if fn.description is defined and fn.description else '' -%}
    {%- set p = fn.parameters if fn.parameters is defined and fn.parameters else {} -%}
    {%- if deferred -%}
        {%- set desc = ('' if deferred_render_mode == 'tool_name_only' else desc ~ ' ') ~ '[deferred: use tool_search to load full schema]' -%}
        {{- '\n{"name": ' ~ esc(name | tojson) ~ ', "description": ' ~ esc(desc | tojson) ~ ', "defer_loading": true}' -}}
    {%- else -%}
        {%- if p is mapping and p | length == 0 -%}
            {%- set p = '{"type": "object", "properties": {}, "additionalProperties": false}' -%}
        {%- elif p is mapping and 'additionalProperties' not in p -%}
            {%- set p = (p | tojson)[:-1] ~ ', "additionalProperties": false}' -%}
        {%- else -%}
            {%- set p = p | tojson -%}
        {%- endif -%}
        {{- '\n{"name": ' ~ esc(name | tojson) ~ ', "description": ' ~ esc(desc | tojson) ~ ', "parameters": ' ~ esc(p) ~ '}' -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tool_defs(tools) -%}
    {{- 'In this environment you have access to a set of tools.\n\n' -}}
    {{- 'Here are the functions available in JSONSchema format:\n' -}}
    {%- set td = namespace(meta='', fns='', loose=false) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set td.meta = td.meta ~ ('' if td.loose else '\n{"name": "", "description": ""}') -%}
        {%- set td.loose = true -%}
        {%- set td.fns = td.fns ~ fn_line(fn.name, fn, fn.defer_loading is defined and fn.defer_loading) -%}
    {%- endfor -%}
    {{- '// Tool metadata' ~ td.meta ~ '\n// Function schemas' ~ td.fns -}}
{%- endmacro -%})mg_jinja",
    R"mg_jinja(
{%- macro render_valid_recipients(tools) -%}
    {%- set rns = namespace(recipients=['"self"', '"commentary"']) -%}
    {%- if tools -%}
        {%- set rt = namespace(first=none, names=[]) -%}
        {%- for tool in tools -%}
            {%- if rt.first is none -%}
                {%- set rt.first = (tool.function if tool.function is defined else tool).name -%}
                {%- set rt.names = rt.names + ['[func_name] (e.g., ' ~ rt.first ~ ')'] -%}
            {%- endif -%}
        {%- endfor -%}
        {%- for name in rt.names | unique(case_sensitive=true) | sort(case_sensitive=true) -%}
            {%- set rns.recipients = rns.recipients + ['"' ~ esc_header(name) ~ '"'] -%}
        {%- endfor -%}
    {%- endif -%}
    {%- set rns.recipients = rns.recipients + ['"user"'] -%}
    {{- '# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.' -}}
{%- endmacro -%}
{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = render_content(messages[0]['content']) -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{%- set sys = namespace(parts=['Knowledge cutoff: ' ~ cutoff_date ~ '.']) -%}
{%- if current_date -%}
    {%- set sys.parts = sys.parts + ['Current date: ' ~ current_date ~ '.'] -%}
{%- endif -%}
{%- if ns.instructions -%}
    {%- set sys.parts = sys.parts + [ns.instructions] -%}
{%- endif -%}
{%- if tools -%}
    {%- set sys.parts = sys.parts + [render_tool_defs(tools) | trim] -%}
{%- endif -%}
{%- if response_format is defined and response_format is mapping and response_format.get('type') == 'json_schema' and response_format.get('json_schema') is mapping and response_format.json_schema.get('schema') is mapping -%}
    {%- set sys.parts = sys.parts + ["In your final response to the user's latest message the output must adhere to the following json schema: " ~ esc(response_format.json_schema.schema | tojson)] -%}
{%- endif -%}
{%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}
{%- set sys.parts = sys.parts + [render_valid_recipients(tools) | trim] -%}
{{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
{%- for message in ns.rest -%}
    {%- set role = message['role'] -%}
    {%- set end_token = '<|eom|>' if (not loop.last and ns.rest[loop.index0 + 1]['role'] == role) else '<|eot|>' -%}
    {%- if role == 'user' -%}
        {{- '<|start|>user<|message|>' -}}{{- render_content(message['content']) -}}{{- '<|eot|>' -}}
    {%- elif role == 'tool' -%}
        {%- set tname = message.get('name') or message.get('tool_call_id') or 'tool' -%}
        {{- '<|start|>tool ' -}}{{- esc_header(tname) -}}{{- '<|message|><tool_output name="' -}}{{- esc_attr(tname) -}}{{- '">\n' -}}{{- render_content(message['content']) -}}{{- '\n</tool_output><|eot|>' -}}
    {%- elif role == 'assistant' -%}
        {%- generation %}
        {%- set reasoning = message.get('reasoning_content') or message.get('reasoning') -%}
        {%- if reasoning -%}
            {{- '<|start|>assistant to=self<|message|>' -}}{{- esc(reasoning) -}}{{- '<|eom|>' -}}
        {%- endif -%}
        {%- set body = render_content(message.get('content')) -%}
        {%- if message.get('tool_calls') -%}
            {%- if body -%}
                {{- '<|start|>assistant to=commentary<|message|>' + body + '<|eom|>' -}}
            {%- endif -%}
            {%- for tc in message['tool_calls'] -%}
                {{- '<|start|>assistant to=' -}}{{- esc_header(tc.function.name) -}}{{- '<|message|>' -}}
                {{- render_atem(tc) -}}
                {{- (end_token if loop.last else '<|eom|>') -}}
            {%- endfor -%}
        {%- elif body or not reasoning -%}
            {%- set recipient = message.get('recipient') or 'user' -%}
            {{- '<|start|>assistant to=' -}}{{- esc_header(recipient) -}}{{- '<|message|>' -}}{{- body -}}{{- ('<|eot|>' if recipient == 'user' else '<|eom|>') -}}
        {%- endif -%}
        {%- endgeneration %}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%}
)mg_jinja",
};

ChatSamples muse_glimmer_chat_samples() {
    ChatSamples s{};
    s.chat_template.reserve(k_template_parts[0].size() + k_template_parts[1].size());
    for (const std::string_view part : k_template_parts) s.chat_template.append(part);
    s.special_tokens = {
        "<|begin_of_text|>", "<|end_of_text|>", "<|eom|>",        "<|eot|>",
        "<|pad|>",           "<|start|>",       "<|message|>",    "<|image_start|>",
        "<|image_end|>",     "<|video_start|>", "<|video_end|>",  "<|video_sep|>",
        "<|video|>",         "<|patch|>",       "<|mask|>",
    };
    s.think_commentary_tool_raw =
        " to=self<|message|>Need weather for Rome.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking Rome weather now.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Rome</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>";
    s.no_think_tool_raw =
        "Checking Rome.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Rome</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>";
    s.expected_tool_name = "get_weather";
    s.expected_tool_arg_val = "Rome";
    s.expected_think_substr = "Need weather";
    s.expected_commentary_substr = "Checking Rome";
    s.mismatched_recipient_xml_raw =
        " to=get_weather<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_time\">\n"
        "<atem:parameter name=\"city\">Rome</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>";
    s.has_recipient_xml_binding = true;
    return s;
}

}  // namespace

const SyntheticFamily& muse_glimmer_synthetic() noexcept {
    static constexpr SyntheticFamily k_family{
        .id = models::ArchFamily::muse_glimmer,
        .name = "muse_glimmer",
        .ready = true,
        .geometry = &muse_glimmer_geometry,
        .write_checkpoint = &muse_glimmer_write_checkpoint,
        .chat_samples = &muse_glimmer_chat_samples,
        .max_observe_rows = 32,
    };
    return k_family;
}

}  // namespace seppia::test::synthetic
