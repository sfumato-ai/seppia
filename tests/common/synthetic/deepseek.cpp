#include "synthetic/deepseek.h"

#include "core/convert.h"
#include "core/math.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/prompt.h"
#include "test_chat_format.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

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

constexpr int k_hidden = 256;
constexpr int k_vocab = 1024;
constexpr int k_shortlist = 256;
constexpr int k_layers = 4;
constexpr int k_q_heads = 4;
constexpr int k_kv_heads = 1;
constexpr int k_head_dim = 512;
constexpr int k_rope_dim = 64;
constexpr int k_q_lora = 128;
constexpr int k_o_lora = 64;
constexpr int k_o_groups = 2;
constexpr int k_experts = 4;
constexpr int k_top_k = 2;
constexpr int k_inter = 256;
constexpr int k_hc = 4;
constexpr int k_hc_rows = 24;
constexpr int k_idx_heads = 8;
constexpr int k_idx_head_dim = 128;
constexpr int k_idx_topk = 64;
constexpr int k_mtp_layers = 2;
constexpr int k_mtp_experts = 4;
constexpr int k_mtp_top_k = 2;
constexpr int k_markov_rank = 256;
constexpr int k_vit_layers = 2;
constexpr int k_vit_hidden = 128;
constexpr int k_vit_heads = 2;
constexpr int k_vit_inter = 256;
constexpr int k_vit_patch = 14;
constexpr int k_vit_merge = 3;
constexpr int k_lora_rank = 8;

struct OwnedTensor {
    std::string name;
    weights::Storage storage = weights::Storage::bf16;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

std::size_t shape_numel(const std::vector<int64_t>& shape) noexcept {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    return n;
}

float det_unit(uint64_t& state) noexcept {
    state = math::splitmix64(state);
    return static_cast<float>(static_cast<int32_t>(state >> 40) - (1 << 23)) *
           (1.0f / static_cast<float>(1 << 23));
}

OwnedTensor make_f32_const(std::string name, std::vector<int64_t> shape, float value) {
    const std::size_t n = shape_numel(shape);
    std::vector<float> vals(n, value);
    std::vector<std::byte> raw(n * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    return {std::move(name), weights::Storage::f32, std::move(shape), std::move(raw)};
}

OwnedTensor make_f32_det(std::string name, std::vector<int64_t> shape, uint64_t& seed, float scale) {
    const std::size_t n = shape_numel(shape);
    std::vector<float> vals(n);
    for (float& v : vals) v = det_unit(seed) * scale;
    std::vector<std::byte> raw(n * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    return {std::move(name), weights::Storage::f32, std::move(shape), std::move(raw)};
}

OwnedTensor make_bf16_det(std::string name, std::vector<int64_t> shape, uint64_t& seed,
                          float scale) {
    const std::size_t n = shape_numel(shape);
    std::vector<std::byte> raw(n * sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(raw.data());
    for (std::size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(det_unit(seed) * scale);
    return {std::move(name), weights::Storage::bf16, std::move(shape), std::move(raw)};
}

void write_owned_safetensors(const std::filesystem::path& path,
                             const std::vector<OwnedTensor>& owned) {
    std::vector<weights::safetensors::WriteTensor> views;
    views.reserve(owned.size());
    for (const OwnedTensor& t : owned) {
        views.push_back(weights::safetensors::WriteTensor{t.name, t.storage, t.shape, t.bytes});
    }
    weights::safetensors::write_file(path, views);
}

void append_native_dspark_tensors(std::vector<OwnedTensor>& ts, uint64_t& seed) {
    const int group_in = (k_q_heads * k_head_dim) / k_o_groups;
    const int conf_in_dim = k_hidden + k_markov_rank;

    ts.push_back(make_bf16_det("mtp.main_proj.weight", {k_hidden, 3 * k_hidden}, seed, 0.02f));
    ts.push_back(make_f32_const("mtp.main_norm.weight", {k_hidden}, 1.0f));
    ts.push_back(make_f32_const("mtp.norm.weight", {k_hidden}, 1.0f));
    ts.push_back(make_bf16_det("mtp.markov_w1.weight", {k_vocab, k_markov_rank}, seed, 0.02f));
    ts.push_back(make_bf16_det("mtp.markov_w2.weight", {k_vocab, k_markov_rank}, seed, 0.02f));
    ts.push_back(make_bf16_det("mtp.conf_proj.weight", {1, conf_in_dim}, seed, 0.02f));

    for (int l = 0; l < k_mtp_layers; ++l) {
        const std::string p = "mtp." + std::to_string(l) + ".";
        ts.push_back(make_bf16_det(p + "hc_attn.fn.weight", {k_hc_rows, k_hc * k_hidden}, seed,
                                   0.005f));
        ts.push_back(make_f32_const(p + "hc_attn.bias", {k_hc_rows}, 0.0f));
        ts.push_back(make_f32_const(p + "hc_attn.scale", {k_hc_rows}, 1.0f));
        ts.push_back(
            make_bf16_det(p + "hc_ffn.fn.weight", {k_hc_rows, k_hc * k_hidden}, seed, 0.005f));
        ts.push_back(make_f32_const(p + "hc_ffn.bias", {k_hc_rows}, 0.0f));
        ts.push_back(make_f32_const(p + "hc_ffn.scale", {k_hc_rows}, 1.0f));
        ts.push_back(make_f32_const(p + "input_layernorm.weight", {k_hidden}, 1.0f));
        ts.push_back(make_f32_const(p + "post_attention_layernorm.weight", {k_hidden}, 1.0f));
        ts.push_back(
            make_bf16_det(p + "self_attn.wq_a.weight", {k_q_lora, k_hidden}, seed, 0.015f));
        ts.push_back(make_f32_const(p + "self_attn.q_norm.weight", {k_q_lora}, 1.0f));
        ts.push_back(make_bf16_det(p + "self_attn.wq_b.weight", {k_q_heads * k_head_dim, k_q_lora},
                                   seed, 0.015f));
        ts.push_back(
            make_bf16_det(p + "self_attn.wkv_a.weight", {k_head_dim, k_hidden}, seed, 0.015f));
        ts.push_back(make_f32_const(p + "self_attn.kv_norm.weight", {k_head_dim}, 1.0f));
        ts.push_back(make_bf16_det(p + "self_attn.wo_a.weight", {k_o_groups * k_o_lora, group_in},
                                   seed, 0.015f));
        ts.push_back(make_bf16_det(p + "self_attn.wo_b.weight", {k_hidden, k_o_groups * k_o_lora},
                                   seed, 0.015f));
        ts.push_back(make_f32_const(p + "self_attn.attn_sink", {k_q_heads}, 0.1f));
        ts.push_back(
            make_bf16_det(p + "mlp.gate.weight", {k_mtp_experts, k_hidden}, seed, 0.015f));
        ts.push_back(make_f32_const(p + "mlp.gate.e_score_correction_bias", {k_mtp_experts}, 0.0f));
        ts.push_back(make_bf16_det(p + "mlp.experts.w13.weight",
                                   {k_mtp_experts, 2 * k_inter, k_hidden}, seed, 0.015f));
        ts.push_back(make_bf16_det(p + "mlp.experts.w2.weight", {k_mtp_experts, k_hidden, k_inter},
                                   seed, 0.015f));
    }
}

void write_quantized_dspark_gguf(const std::filesystem::path& path, uint64_t seed) {
    std::filesystem::create_directories(path.parent_path());
    const int group_in = (k_q_heads * k_head_dim) / k_o_groups;
    const int conf_in_dim = k_hidden + k_markov_rank;

    GgufWriter w;
    w.header(0, 1);
    w.kv_str("general.architecture", "deepseek_v41");

    w.add_det_q8_0_tensor("mtp.main_proj.weight",
                          {static_cast<uint64_t>(3 * k_hidden), static_cast<uint64_t>(k_hidden)},
                          seed, 0.02f);
    w.add_f32_tensor("mtp.main_norm.weight", {static_cast<uint64_t>(k_hidden)},
                     std::vector<float>(static_cast<std::size_t>(k_hidden), 1.0f));
    w.add_f32_tensor("mtp.norm.weight", {static_cast<uint64_t>(k_hidden)},
                     std::vector<float>(static_cast<std::size_t>(k_hidden), 1.0f));
    w.add_det_bf16_tensor("mtp.markov_w1.weight",
                          {static_cast<uint64_t>(k_markov_rank), static_cast<uint64_t>(k_vocab)},
                          seed, 0.02f);
    w.add_det_bf16_tensor("mtp.markov_w2.weight",
                          {static_cast<uint64_t>(k_markov_rank), static_cast<uint64_t>(k_vocab)},
                          seed, 0.02f);
    w.add_det_bf16_tensor("mtp.conf_proj.weight",
                          {static_cast<uint64_t>(conf_in_dim), uint64_t{1}}, seed, 0.02f);

    const std::vector<float> hc_bias(static_cast<std::size_t>(k_hc_rows), 0.0f);
    const std::vector<float> hc_scale(static_cast<std::size_t>(k_hc_rows), 1.0f);
    const std::vector<float> h_ones(static_cast<std::size_t>(k_hidden), 1.0f);
    const std::vector<float> ql_ones(static_cast<std::size_t>(k_q_lora), 1.0f);
    const std::vector<float> hd_ones(static_cast<std::size_t>(k_head_dim), 1.0f);
    const std::vector<float> sink_vals(static_cast<std::size_t>(k_q_heads), 0.1f);
    const std::vector<float> exp_zeros(static_cast<std::size_t>(k_mtp_experts), 0.0f);

    for (int l = 0; l < k_mtp_layers; ++l) {
        const std::string p = "mtp." + std::to_string(l) + ".";
        w.add_det_bf16_tensor(
            p + "hc_attn.fn.weight",
            {static_cast<uint64_t>(k_hc * k_hidden), static_cast<uint64_t>(k_hc_rows)}, seed,
            0.005f);
        w.add_f32_tensor(p + "hc_attn.bias", {static_cast<uint64_t>(k_hc_rows)}, hc_bias);
        w.add_f32_tensor(p + "hc_attn.scale", {static_cast<uint64_t>(k_hc_rows)}, hc_scale);
        w.add_det_bf16_tensor(
            p + "hc_ffn.fn.weight",
            {static_cast<uint64_t>(k_hc * k_hidden), static_cast<uint64_t>(k_hc_rows)}, seed,
            0.005f);
        w.add_f32_tensor(p + "hc_ffn.bias", {static_cast<uint64_t>(k_hc_rows)}, hc_bias);
        w.add_f32_tensor(p + "hc_ffn.scale", {static_cast<uint64_t>(k_hc_rows)}, hc_scale);
        w.add_f32_tensor(p + "input_layernorm.weight", {static_cast<uint64_t>(k_hidden)}, h_ones);
        w.add_f32_tensor(p + "post_attention_layernorm.weight", {static_cast<uint64_t>(k_hidden)},
                         h_ones);
        w.add_det_q8_0_tensor(p + "self_attn.wq_a.weight",
                              {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_q_lora)},
                              seed, 0.015f);
        w.add_f32_tensor(p + "self_attn.q_norm.weight", {static_cast<uint64_t>(k_q_lora)}, ql_ones);
        w.add_det_q8_0_tensor(
            p + "self_attn.wq_b.weight",
            {static_cast<uint64_t>(k_q_lora), static_cast<uint64_t>(k_q_heads * k_head_dim)}, seed,
            0.015f);
        w.add_det_q8_0_tensor(p + "self_attn.wkv_a.weight",
                              {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_head_dim)},
                              seed, 0.015f);
        w.add_f32_tensor(p + "self_attn.kv_norm.weight", {static_cast<uint64_t>(k_head_dim)},
                         hd_ones);
        w.add_det_q8_0_tensor(
            p + "self_attn.wo_a.weight",
            {static_cast<uint64_t>(group_in), static_cast<uint64_t>(k_o_groups * k_o_lora)}, seed,
            0.015f);
        w.add_det_q8_0_tensor(
            p + "self_attn.wo_b.weight",
            {static_cast<uint64_t>(k_o_groups * k_o_lora), static_cast<uint64_t>(k_hidden)}, seed,
            0.015f);
        w.add_f32_tensor(p + "self_attn.attn_sink", {static_cast<uint64_t>(k_q_heads)}, sink_vals);
        w.add_det_q8_0_tensor(
            p + "mlp.gate.weight",
            {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(k_mtp_experts)}, seed, 0.015f);
        w.add_f32_tensor(p + "mlp.gate.e_score_correction_bias",
                         {static_cast<uint64_t>(k_mtp_experts)}, exp_zeros);
        w.add_det_q8_0_tensor(p + "mlp.experts.w13.weight",
                              {static_cast<uint64_t>(k_hidden), static_cast<uint64_t>(2 * k_inter),
                               static_cast<uint64_t>(k_mtp_experts)},
                              seed, 0.015f);
        w.add_det_q8_0_tensor(p + "mlp.experts.w2.weight",
                              {static_cast<uint64_t>(k_inter), static_cast<uint64_t>(k_hidden),
                               static_cast<uint64_t>(k_mtp_experts)},
                              seed, 0.015f);
    }

    w.emit_tensors(32);
    w.write_to(path);
}

void append_vision_tensors(std::vector<OwnedTensor>& ts, uint64_t& seed) {
    const int patch_in = 3 * k_vit_patch * k_vit_patch;
    const int merge_in = k_vit_merge * k_vit_merge * k_vit_hidden;

    ts.push_back(make_bf16_det("vision_model.patch_embed.proj.weight", {k_vit_hidden, patch_in},
                               seed, 0.08f));
    for (int l = 0; l < k_vit_layers; ++l) {
        const std::string p = "vision_model.layers." + std::to_string(l) + ".";
        ts.push_back(make_f32_const(p + "norm1.weight", {k_vit_hidden}, 1.0f));
        ts.push_back(make_f32_const(p + "norm2.weight", {k_vit_hidden}, 1.0f));
        ts.push_back(
            make_bf16_det(p + "attn.qkv.weight", {3 * k_vit_hidden, k_vit_hidden}, seed, 0.08f));
        ts.push_back(
            make_bf16_det(p + "attn.proj.weight", {k_vit_hidden, k_vit_hidden}, seed, 0.08f));
        ts.push_back(make_bf16_det(p + "mlp.gate_up_proj.weight", {2 * k_vit_inter, k_vit_hidden},
                                   seed, 0.08f));
        ts.push_back(make_bf16_det(p + "mlp.down_proj.weight", {k_vit_hidden, k_vit_inter}, seed,
                                   0.08f));
    }
    ts.push_back(make_f32_const("vision_model.post_norm.weight", {k_vit_hidden}, 1.0f));
    ts.push_back(make_bf16_det("aligner.fc1.weight", {k_hidden, merge_in}, seed, 0.08f));
    ts.push_back(make_bf16_det("aligner.fc2.weight", {k_hidden, k_hidden}, seed, 0.08f));
    ts.push_back(make_bf16_det("image_start", {1, k_hidden}, seed, 0.05f));
    ts.push_back(make_bf16_det("image_newline", {1, k_hidden}, seed, 0.05f));
    ts.push_back(make_bf16_det("image_end", {1, k_hidden}, seed, 0.05f));
}

void write_peft_lora_dir(const std::filesystem::path& dir, uint64_t seed) {
    std::filesystem::create_directories(dir);
    write_text_file(dir / "adapter_config.json",
                    R"({"r": 8, "lora_alpha": 16, "use_rslora": false})");
    std::vector<OwnedTensor> ts;
    ts.push_back(make_f32_det("base_model.model.model.layers.0.self_attn.wq_a.lora_A.weight",
                              {k_lora_rank, k_hidden}, seed, 0.05f));
    ts.push_back(make_f32_det("base_model.model.model.layers.0.self_attn.wq_a.lora_B.weight",
                              {k_q_lora, k_lora_rank}, seed, 0.05f));
    ts.push_back(make_f32_det("base_model.model.model.layers.0.self_attn.wo_b.lora_A.weight",
                              {k_lora_rank, k_o_groups * k_o_lora}, seed, 0.05f));
    ts.push_back(make_f32_det("base_model.model.model.layers.0.self_attn.wo_b.lora_B.weight",
                              {k_hidden, k_lora_rank}, seed, 0.05f));
    write_owned_safetensors(dir / "adapter_model.safetensors", ts);
}

std::vector<std::string> deepseek_special_tokens() {
    return {
        std::string(models::deepseek::k_bos_token),
        std::string(models::deepseek::k_eos_token),
        std::string(models::deepseek::k_user_token),
        std::string(models::deepseek::k_assistant_token),
        std::string(models::deepseek::k_think_open),
        std::string(models::deepseek::k_think_close),
        std::string(models::deepseek::k_dsml_calls_open),
        std::string(models::deepseek::k_dsml_calls_close),
        "<｜DSML｜function_response>",
        "</｜DSML｜function_response>",
        std::string(models::deepseek::k_image_placeholder),
    };
}

Geometry deepseek_geometry() noexcept {
    Geometry g{};
    g.hidden = k_hidden;
    g.vocab_size = k_vocab;
    g.shortlist_size = k_shortlist;
    g.num_layers = k_layers;
    g.num_visits = k_layers;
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

CheckpointPaths deepseek_write_checkpoint(const std::filesystem::path& out_dir,
                                          const BuildOptions& opts) {
    const std::filesystem::path model_dir = out_dir / "model";
    std::filesystem::create_directories(model_dir);

    nlohmann::json cfg = {
        {"architectures", {"DeepseekV41ForCausalLM"}},
        {"model_type", "deepseek_v41"},
        {"vocab_size", k_vocab},
        {"hidden_size", k_hidden},
        {"num_hidden_layers", k_layers},
        {"num_attention_heads", k_q_heads},
        {"head_dim", k_head_dim},
        {"qk_rope_head_dim", k_rope_dim},
        {"q_lora_rank", k_q_lora},
        {"o_lora_rank", k_o_lora},
        {"o_groups", k_o_groups},
        {"sliding_window", 128},
        {"n_routed_experts", k_experts},
        {"num_experts_per_tok", k_top_k},
        {"moe_intermediate_size", k_inter},
        {"shared_intermediate_size", k_inter},
        {"hc_count", k_hc},
        {"hc_sinkhorn_iters", 20},
        {"hc_eps", 1e-6},
        {"routed_scaling_factor", 1.5},
        {"swiglu_limit", 10.0},
        {"rms_norm_eps", 1e-6},
        {"rope_theta", 10000.0},
        {"yarn_rope_theta", 160000.0},
        {"orig_max_position_embeddings", 65536},
        {"max_position_embeddings", 4096},
        {"indexer_n_heads", k_idx_heads},
        {"indexer_head_dim", k_idx_head_dim},
        {"indexer_topk", k_idx_topk},
        {"candidate_block_size", 8},
        {"candidate_topk_blocks", 64},
        {"compress_ratios", {0, 0, 2, 0}},
        {"kv_source_layer_ids", {-1, -1, 2, 2}},
        {"index_source_layer_ids", {-1, -1, 2, 2}},
        {"engram_layer_ids", nlohmann::json::array()},
        {"engram_vocab_base", 64},
        {"has_vision", opts.with_vision},
        {"num_nextn_predict_layers", opts.with_native_drafter ? k_mtp_layers : 0},
        {"mtp_num_routed_experts", k_mtp_experts},
        {"mtp_num_experts_per_tok", k_mtp_top_k},
    };
    if (opts.with_vision) {
        cfg["vision_config"] = {
            {"hidden_size", k_vit_hidden},
            {"num_hidden_layers", k_vit_layers},
            {"num_attention_heads", k_vit_heads},
            {"intermediate_size", k_vit_inter},
            {"patch_size", k_vit_patch},
            {"spatial_merge_size", k_vit_merge},
            {"rms_norm_eps", 1e-6},
            {"rope_theta", 10000.0},
        };
    }
    write_text_file(model_dir / "config.json", cfg.dump(2));

    const auto specials = deepseek_special_tokens();
    std::vector<std::string_view> special_views;
    special_views.reserve(specials.size());
    for (const std::string& tok : specials) special_views.push_back(tok);
    write_text_file(model_dir / "tokenizer.json", make_byte_tokenizer_json(special_views));
    write_text_file(model_dir / "chat_template.jinja",
                    models::deepseek::chat_dialect().fallback_template);

    uint64_t seed = opts.seed ? opts.seed : 0xD5415E991AULL;
    const int group_in = (k_q_heads * k_head_dim) / k_o_groups;

    std::vector<OwnedTensor> ts;
    {
        OwnedTensor emb = make_bf16_det("model.embed_tokens.weight", {k_vocab, k_hidden}, seed,
                                        0.18f);
        auto* dst = reinterpret_cast<uint16_t*>(emb.bytes.data());
        for (int r = 0; r < k_vocab; ++r) {
            const int bucket = ((r * 7 + 3) % 16);
            const int c0 = bucket * 16;
            for (int j = 0; j < 16; ++j) {
                dst[static_cast<std::size_t>(r) * k_hidden + (c0 + j)] = f32_to_bf16(0.55f);
            }
        }
        ts.push_back(std::move(emb));
    }
    ts.push_back(make_f32_const("model.norm.weight", {k_hidden}, 1.0f));
    {
        OwnedTensor lm = make_bf16_det("lm_head.weight", {k_vocab, k_hidden}, seed, 0.025f);
        auto* dst = reinterpret_cast<uint16_t*>(lm.bytes.data());
        for (int b = 0; b < 16; ++b) {
            const int r = 32 + b * 16;
            const int c0 = b * 16;
            const float gain = 0.45f + 0.02f * static_cast<float>(b);
            for (int j = 0; j < 16; ++j) {
                dst[static_cast<std::size_t>(r) * k_hidden + (c0 + j)] = f32_to_bf16(gain);
            }
        }
        ts.push_back(std::move(lm));
    }

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        ts.push_back(make_bf16_det(p + "hc_attn.fn.weight", {k_hc_rows, k_hc * k_hidden}, seed,
                                   0.005f));
        ts.push_back(make_f32_const(p + "hc_attn.bias", {k_hc_rows}, 0.0f));
        ts.push_back(make_f32_const(p + "hc_attn.scale", {k_hc_rows}, 1.0f));
        ts.push_back(
            make_bf16_det(p + "hc_ffn.fn.weight", {k_hc_rows, k_hc * k_hidden}, seed, 0.005f));
        ts.push_back(make_f32_const(p + "hc_ffn.bias", {k_hc_rows}, 0.0f));
        ts.push_back(make_f32_const(p + "hc_ffn.scale", {k_hc_rows}, 1.0f));
        ts.push_back(make_f32_const(p + "input_layernorm.weight", {k_hidden}, 1.0f));
        ts.push_back(make_f32_const(p + "post_attention_layernorm.weight", {k_hidden}, 1.0f));
        ts.push_back(
            make_bf16_det(p + "self_attn.wq_a.weight", {k_q_lora, k_hidden}, seed, 0.015f));
        ts.push_back(make_f32_const(p + "self_attn.q_norm.weight", {k_q_lora}, 1.0f));
        ts.push_back(make_bf16_det(p + "self_attn.wq_b.weight", {k_q_heads * k_head_dim, k_q_lora},
                                   seed, 0.015f));
        ts.push_back(
            make_bf16_det(p + "self_attn.wkv_a.weight", {k_head_dim, k_hidden}, seed, 0.015f));
        ts.push_back(make_f32_const(p + "self_attn.kv_norm.weight", {k_head_dim}, 1.0f));
        ts.push_back(make_bf16_det(p + "self_attn.wo_a.weight", {k_o_groups * k_o_lora, group_in},
                                   seed, 0.015f));
        ts.push_back(make_bf16_det(p + "self_attn.wo_b.weight", {k_hidden, k_o_groups * k_o_lora},
                                   seed, 0.015f));
        ts.push_back(make_f32_const(p + "self_attn.attn_sink", {k_q_heads}, 0.1f));
        if (l == 2) {
            ts.push_back(make_f32_const(p + "self_attn.compress_gate.weight", {k_head_dim}, 0.05f));
            ts.push_back(make_f32_const(p + "self_attn.compress_norm.weight", {k_head_dim}, 1.0f));
            ts.push_back(make_bf16_det(p + "self_attn.indexer.wq.weight",
                                       {k_idx_heads * k_idx_head_dim, k_q_lora}, seed, 0.015f));
            ts.push_back(make_bf16_det(p + "self_attn.indexer.wk.weight",
                                       {k_idx_head_dim, k_head_dim}, seed, 0.015f));
            ts.push_back(make_bf16_det(p + "self_attn.indexer.weights_proj.weight",
                                       {k_idx_heads, k_hidden}, seed, 0.015f));
            ts.push_back(
                make_f32_const(p + "self_attn.indexer.k_norm.weight", {k_idx_head_dim}, 1.0f));
            ts.push_back(
                make_f32_const(p + "self_attn.indexer.k_norm.bias", {k_idx_head_dim}, 0.0f));
        }
        ts.push_back(make_bf16_det(p + "mlp.gate.weight", {k_experts, k_hidden}, seed, 0.015f));
        ts.push_back(make_f32_const(p + "mlp.gate.e_score_correction_bias", {k_experts}, 0.0f));
        ts.push_back(make_bf16_det(p + "mlp.shared_experts.gate_proj.weight", {k_inter, k_hidden},
                                   seed, 0.015f));
        ts.push_back(make_bf16_det(p + "mlp.shared_experts.up_proj.weight", {k_inter, k_hidden},
                                   seed, 0.015f));
        ts.push_back(make_bf16_det(p + "mlp.shared_experts.down_proj.weight", {k_hidden, k_inter},
                                   seed, 0.015f));
        ts.push_back(make_bf16_det(p + "mlp.experts.w13.weight", {k_experts, 2 * k_inter, k_hidden},
                                   seed, 0.015f));
        ts.push_back(
            make_bf16_det(p + "mlp.experts.w2.weight", {k_experts, k_hidden, k_inter}, seed, 0.015f));
    }

    if (opts.with_native_drafter) {
        append_native_dspark_tensors(ts, seed);
    }
    if (opts.with_vision) {
        append_vision_tensors(ts, seed);
    }
    write_owned_safetensors(model_dir / "model.safetensors", ts);

    CheckpointPaths cp{};
    cp.model_path = model_dir;
    cp.eos_token_id = 1;
    cp.image_placeholder_token_id = models::deepseek::k_image_token_id;

    if (opts.with_quantized_drafter) {
        const std::filesystem::path qpath = out_dir / "quant_drafter" / "dspark-q8_0.gguf";
        write_quantized_dspark_gguf(qpath, math::splitmix64(seed ^ 0xA5A50001ULL));
        cp.quantized_drafter_path = qpath;
    }
    if (opts.with_lora) {
        const std::filesystem::path lora_a = out_dir / "lora_a";
        const std::filesystem::path lora_b = out_dir / "lora_b";
        write_peft_lora_dir(lora_a, math::splitmix64(seed ^ 0xA5A50003ULL));
        write_peft_lora_dir(lora_b, math::splitmix64(seed ^ 0xA5A50004ULL));
        cp.lora_a_path = lora_a;
        cp.lora_b_path = lora_b;
    }
    return cp;
}

ChatSamples deepseek_chat_samples() {
    ChatSamples s{};
    s.chat_template = std::string(models::deepseek::chat_dialect().fallback_template);
    s.special_tokens = deepseek_special_tokens();
    s.think_commentary_tool_raw =
        "Need current Rome weather.</think>Checking Rome weather now.\n"
        "<｜DSML｜function_calls>\n"
        "<｜DSML｜invoke name=\"get_weather\">\n"
        "<｜DSML｜parameter name=\"city\" string=\"true\">Rome</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>";
    s.no_think_tool_raw =
        "<｜DSML｜function_calls>\n"
        "<｜DSML｜invoke name=\"get_weather\">\n"
        "<｜DSML｜parameter name=\"city\" string=\"true\">Rome</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls><｜end▁of▁sentence｜>";
    s.expected_tool_name = "get_weather";
    s.expected_tool_arg_val = "Rome";
    s.expected_think_substr = "Need current Rome weather.";
    s.expected_commentary_substr = "Checking Rome weather now.";
    s.has_recipient_xml_binding = false;
    return s;
}

}  // namespace

const SyntheticFamily& deepseek_synthetic() noexcept {
    static constexpr SyntheticFamily k_family{
        .id = models::ArchFamily::deepseek,
        .name = "deepseek",
        .ready = true,
        .geometry = &deepseek_geometry,
        .write_checkpoint = &deepseek_write_checkpoint,
        .chat_samples = &deepseek_chat_samples,
        .max_observe_rows = 32,
    };
    return k_family;
}

}  // namespace seppia::test::synthetic
