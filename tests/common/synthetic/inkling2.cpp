#include "synthetic/inkling2.h"

#include "core/convert.h"
#include "core/math.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "inkling2_chat_fixture.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/prompt.h"
#include "test_support.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test::synthetic {
namespace {

inline constexpr std::string_view k_inkling2_chat_template =
    "{%- for m in messages -%}"
    "{%- if m.role == 'system' -%}"
    "<|message_system|><|content_text|>{{ m.content }}<|end_message|>"
    "{%- elif m.role == 'user' -%}"
    "<|message_user|>"
    "{%- if m.content is string -%}<|content_text|>{{ m.content }}"
    "{%- else -%}{%- for p in m.content -%}"
    "{%- if p.type == 'text' -%}<|content_text|>{{ p.text }}"
    "{%- elif p.type == 'image_url' -%}<|content_image|><|unused_200054|>"
    "{%- endif -%}{%- endfor -%}{%- endif -%}"
    "<|end_message|>"
    "{%- elif m.role == 'assistant' -%}"
    "<|message_model|><|content_text|>{{ m.content }}<|end_message|>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{%- if not enable_thinking -%}<|message_model|><|content_text|>{%- endif -%}"
    "{%- endif -%}";

inline constexpr int k_syn_hidden = 256;
inline constexpr int k_syn_vocab = 1024;
inline constexpr int k_syn_shortlist = 256;
inline constexpr int k_syn_layers = 4;
inline constexpr int k_syn_visits = 6;
inline constexpr int k_syn_q_heads = 8;
inline constexpr int k_syn_kv_heads = 2;
inline constexpr int k_syn_head_dim = 64;
inline constexpr int k_syn_q_dim = k_syn_q_heads * k_syn_head_dim;
inline constexpr int k_syn_kv_dim = k_syn_kv_heads * k_syn_head_dim;
inline constexpr int k_syn_inter = 256;
inline constexpr int k_syn_experts = 4;
inline constexpr int k_syn_top_k = 2;
inline constexpr int k_syn_d_rel = 16;
inline constexpr int k_syn_rel_extent = 256;
inline constexpr int k_syn_gate_rank = 64;
inline constexpr int k_syn_conv_k = 4;
inline constexpr int k_syn_window = 256;
inline constexpr int k_syn_loop_start = 1;
inline constexpr int k_syn_loop_end = 3;
inline constexpr int k_syn_loop_passes = 2;
inline constexpr int k_syn_block_layers = 1;
inline constexpr int k_syn_dspark_layers = 3;
inline constexpr int k_syn_dspark_rank = 64;
inline constexpr int k_syn_dflash_layers = 2;
inline constexpr int k_syn_dflash_rank = 128;
inline constexpr int k_syn_vision_hidden = 256;
inline constexpr int k_syn_vision_mlp = 512;
inline constexpr int k_syn_vision_merged = 4 * k_syn_vision_hidden;
inline constexpr int k_syn_vision_layers = 2;
inline constexpr int k_syn_vision_pos_grid = 4;
inline constexpr int k_syn_vision_patch_dim = 1200;
inline constexpr int k_syn_lora_rank = 4;

inline constexpr std::array<bool, k_syn_layers> k_syn_swa = {true, false, true, false};

inline constexpr int32_t k_syn_image_placeholder_id = 256 + 7;
inline constexpr int32_t k_syn_eos_token_id = 256 + 8;
inline constexpr int32_t k_syn_dflash_mask_id = 256 + 13;

Geometry inkling2_geometry() noexcept {
    Geometry g{};
    g.hidden = k_syn_hidden;
    g.vocab_size = k_syn_vocab;
    g.shortlist_size = k_syn_shortlist;
    g.num_layers = k_syn_layers;
    g.num_visits = k_syn_visits;
    g.q_heads = k_syn_q_heads;
    g.kv_heads = k_syn_kv_heads;
    g.head_dim = k_syn_head_dim;
    g.inter_size = k_syn_inter;
    g.experts = k_syn_experts;
    g.top_k = k_syn_top_k;
    g.min_long_prompt_tokens = k_min_long_prompt_tokens;
    g.max_vram_bytes = k_max_synthetic_vram_bytes;
    return g;
}

struct OwnedStTensor {
    std::string name;
    weights::Storage storage = weights::Storage::bf16;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

struct StBuilder {
    std::vector<OwnedStTensor> items;

    static std::size_t shape_elems(const std::vector<int64_t>& shape) noexcept {
        std::size_t n = 1;
        for (int64_t d : shape) n *= static_cast<std::size_t>(d);
        return n;
    }

    void add_bf16(std::string name, std::vector<int64_t> shape, uint64_t& seed, float scale,
                  float offset = 0.0f) {
        const std::size_t n = shape_elems(shape);
        std::vector<std::byte> buf(n * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(buf.data());
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = f32_to_bf16(GgufWriter::det_unit_f32(seed) * scale + offset);
        }
        items.push_back(OwnedStTensor{std::move(name), weights::Storage::bf16, std::move(shape),
                                      std::move(buf)});
    }

    void add_f32(std::string name, std::vector<int64_t> shape, uint64_t& seed, float scale,
                 float offset = 0.0f) {
        const std::size_t n = shape_elems(shape);
        std::vector<std::byte> buf(n * sizeof(float));
        auto* dst = reinterpret_cast<float*>(buf.data());
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = GgufWriter::det_unit_f32(seed) * scale + offset;
        }
        items.push_back(OwnedStTensor{std::move(name), weights::Storage::f32, std::move(shape),
                                      std::move(buf)});
    }

    void write_to(const std::filesystem::path& path) const {
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
        std::vector<weights::safetensors::WriteTensor> views;
        views.reserve(items.size());
        for (const OwnedStTensor& t : items) {
            views.push_back(weights::safetensors::WriteTensor{t.name, t.storage, t.shape, t.bytes});
        }
        weights::safetensors::write_file(path, views);
    }
};

std::vector<std::string> build_vocab_tokens() {
    std::vector<std::string> toks;
    toks.reserve(static_cast<std::size_t>(k_syn_vocab));
    int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        toks.push_back(text::unicode::codepoint_to_utf8(visible ? b : next_cp++));
    }
    for (std::string_view sp : k_inkling2_specials) toks.emplace_back(sp);
    while (static_cast<int>(toks.size()) < k_syn_vocab) {
        toks.push_back("tok_" + std::to_string(toks.size()));
    }
    return toks;
}

std::vector<int32_t> build_token_types() {
    std::vector<int32_t> types(static_cast<std::size_t>(k_syn_vocab), 1);
    for (std::size_t i = 0; i < k_inkling2_specials.size(); ++i) {
        types[256u + i] = 3;
    }
    return types;
}

std::vector<float> make_conv_weights(int channels, uint64_t& seed) {
    std::vector<float> vals(static_cast<std::size_t>(channels) * k_syn_conv_k);
    for (int c = 0; c < channels; ++c) {
        for (int k = 0; k < k_syn_conv_k; ++k) {
            const float center = (k == k_syn_conv_k - 1) ? 1.0f : 0.0f;
            vals[static_cast<std::size_t>(c) * k_syn_conv_k + static_cast<std::size_t>(k)] =
                center + GgufWriter::det_unit_f32(seed) * 0.03f;
        }
    }
    return vals;
}

void add_lm_head_bf16(GgufWriter& w, uint64_t& seed) {
    std::vector<uint16_t> vals(static_cast<std::size_t>(k_syn_vocab) * k_syn_hidden);
    for (int r = 0; r < k_syn_vocab; ++r) {
        for (int c = 0; c < k_syn_hidden; ++c) {
            vals[static_cast<std::size_t>(r) * k_syn_hidden + static_cast<std::size_t>(c)] =
                f32_to_bf16(GgufWriter::det_unit_f32(seed) * 0.04f);
        }
    }
    constexpr int k_hot_count = 32;
    const int band = k_syn_hidden / k_hot_count;
    for (int k = 0; k < k_hot_count; ++k) {
        const int row = 16 + k * 7;
        const float amp = 2.0f + 0.02f * static_cast<float>(k);
        for (int j = 0; j < band; ++j) {
            const int col = k * band + j;
            const std::size_t idx =
                static_cast<std::size_t>(row) * k_syn_hidden + static_cast<std::size_t>(col);
            vals[idx] = f32_to_bf16(bf16_to_f32(vals[idx]) + ((j & 1) == 0 ? amp : -amp));
        }
    }
    w.add_bf16_tensor("output.weight",
                      {static_cast<uint64_t>(k_syn_hidden), static_cast<uint64_t>(k_syn_vocab)},
                      vals);
}

void write_main_gguf(const std::filesystem::path& path, uint64_t seed) {
    const std::vector<std::string> vocab_tokens = build_vocab_tokens();
    const std::vector<int32_t> token_types = build_token_types();
    const std::string pfx = "inkling2_loop.";

    GgufWriter w;
    w.header(0, 32u);
    w.kv_str("general.architecture", "inkling2_loop");
    w.kv_str("general.name", "inkling2-synthetic-4l6v");
    w.kv_u32(pfx + "block_count", static_cast<uint32_t>(k_syn_layers));
    w.kv_u32(pfx + "embedding_length", static_cast<uint32_t>(k_syn_hidden));
    w.kv_u32(pfx + "attention.head_count", static_cast<uint32_t>(k_syn_q_heads));
    w.kv_u32(pfx + "attention.head_count_kv", static_cast<uint32_t>(k_syn_kv_heads));
    w.kv_u32(pfx + "attention.key_length", static_cast<uint32_t>(k_syn_head_dim));
    w.kv_u32(pfx + "attention.value_length", static_cast<uint32_t>(k_syn_head_dim));
    w.kv_u32(pfx + "attention.key_length_swa", static_cast<uint32_t>(k_syn_head_dim));
    w.kv_u32(pfx + "attention.value_length_swa", static_cast<uint32_t>(k_syn_head_dim));
    w.kv_u32(pfx + "attention.sliding_window", static_cast<uint32_t>(k_syn_window));
    w.kv_bool_array(pfx + "attention.sliding_window_pattern", k_syn_swa);
    w.kv_u32(pfx + "attention.relative_length", static_cast<uint32_t>(k_syn_d_rel));
    w.kv_u32(pfx + "attention.relative_extent", static_cast<uint32_t>(k_syn_rel_extent));
    w.kv_u32(pfx + "feed_forward_length", static_cast<uint32_t>(k_syn_inter));
    w.kv_u32(pfx + "expert_feed_forward_length", static_cast<uint32_t>(k_syn_inter));
    w.kv_u32(pfx + "expert_count", static_cast<uint32_t>(k_syn_experts));
    w.kv_u32(pfx + "expert_used_count", static_cast<uint32_t>(k_syn_top_k));
    w.kv_u32(pfx + "loop.start", static_cast<uint32_t>(k_syn_loop_start));
    w.kv_u32(pfx + "loop.end", static_cast<uint32_t>(k_syn_loop_end));
    w.kv_u32(pfx + "loop.count", static_cast<uint32_t>(k_syn_loop_passes));
    w.kv_u32(pfx + "loop.gate_rank", static_cast<uint32_t>(k_syn_gate_rank));
    w.kv_u32(pfx + "shortconv.l_cache", static_cast<uint32_t>(k_syn_conv_k));
    w.kv_u32(pfx + "attn_res.block_size", static_cast<uint32_t>(k_syn_block_layers));
    w.kv_u32(pfx + "vocab_size", static_cast<uint32_t>(k_syn_vocab));
    w.kv_u32(pfx + "vocab_size_unpadded", static_cast<uint32_t>(k_syn_vocab));
    w.kv_u32(pfx + "context_length", 4096u);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str_array("tokenizer.ggml.tokens", vocab_tokens);
    w.kv_i32_array("tokenizer.ggml.token_type", token_types);
    w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(k_syn_eos_token_id));
    w.kv_str("tokenizer.chat_template", k_inkling2_chat_template);

    constexpr uint64_t k_h = static_cast<uint64_t>(k_syn_hidden);
    constexpr uint64_t k_v = static_cast<uint64_t>(k_syn_vocab);
    constexpr uint64_t k_q = static_cast<uint64_t>(k_syn_q_dim);
    constexpr uint64_t k_kv = static_cast<uint64_t>(k_syn_kv_dim);
    constexpr uint64_t k_r = static_cast<uint64_t>(k_syn_q_heads * k_syn_d_rel);
    constexpr uint64_t k_qh = static_cast<uint64_t>(k_syn_q_heads);
    constexpr uint64_t k_dyn = static_cast<uint64_t>(k_syn_kv_heads * k_syn_conv_k);
    constexpr uint64_t k_ck = static_cast<uint64_t>(k_syn_conv_k);
    constexpr uint64_t k_e = static_cast<uint64_t>(k_syn_experts);
    constexpr uint64_t k_i = static_cast<uint64_t>(k_syn_inter);
    constexpr uint64_t k_gr = static_cast<uint64_t>(k_syn_gate_rank);

    w.add_det_bf16_tensor("token_embd.weight", {k_h, k_v}, seed, 0.25f);
    w.add_det_f32_tensor("token_embd_norm.weight", {k_h}, seed, 0.02f, 1.0f);
    w.add_det_f32_tensor("output_res_query.weight", {k_h}, seed, 0.05f);
    w.add_det_f32_tensor("output_norm.weight", {k_h}, seed, 0.02f, 1.0f);
    add_lm_head_bf16(w, seed);

    for (int l = 0; l < k_syn_layers; ++l) {
        const std::string lp = "blk." + std::to_string(l) + ".";
        const bool is_full = !k_syn_swa[static_cast<std::size_t>(l)];
        const bool is_loop = (l >= k_syn_loop_start && l < k_syn_loop_end);

        if (is_full) {
            w.add_det_f32_tensor(lp + "attn_q_inp_norm.weight", {k_h}, seed, 0.02f, 1.0f);
            w.add_det_f32_tensor(lp + "attn_k_inp_norm.weight", {k_h}, seed, 0.02f, 1.0f);
            w.add_det_f32_tensor(lp + "attn_v_inp_norm.weight", {k_h}, seed, 0.02f, 1.0f);
        } else {
            w.add_det_f32_tensor(lp + "attn_norm.weight", {k_h}, seed, 0.02f, 1.0f);
        }
        w.add_det_f32_tensor(lp + "ffn_norm.weight", {k_h}, seed, 0.02f, 1.0f);

        w.add_det_bf16_tensor(lp + "attn_q.weight", {k_h, k_q}, seed, 0.04f);
        w.add_det_bf16_tensor(lp + "attn_gate.weight", {k_h, k_q}, seed, 0.04f);
        w.add_det_bf16_tensor(lp + "attn_rel.weight", {k_h, k_r}, seed, 0.04f);
        w.add_det_bf16_tensor(lp + "attn_sink_proj.weight", {k_h, k_qh}, seed, 0.04f);
        w.add_det_bf16_tensor(lp + "attn_k.weight", {k_h, k_kv}, seed, 0.04f);
        w.add_det_bf16_tensor(lp + "attn_v.weight", {k_h, k_kv}, seed, 0.04f);
        if (is_full) {
            w.add_det_bf16_tensor(lp + "attn_k_conv_proj.weight", {k_h, k_dyn}, seed, 0.03f);
            w.add_det_bf16_tensor(lp + "attn_v_conv_proj.weight", {k_h, k_dyn}, seed, 0.03f);
        }
        w.add_det_bf16_tensor(lp + "attn_output.weight", {k_q, k_h}, seed, 0.04f);

        w.add_det_f32_tensor(lp + "attn_q_clip.weight", {k_q}, seed, 0.02f, 1.0f);
        w.add_det_f32_tensor(lp + "attn_rel_clip.weight", {k_r}, seed, 0.02f, 1.0f);
        w.add_det_f32_tensor(lp + "attn_rel_bias.weight",
                             {static_cast<uint64_t>(k_syn_d_rel),
                              static_cast<uint64_t>(k_syn_rel_extent)},
                             seed, 0.03f);

        const std::vector<float> k_conv = make_conv_weights(k_syn_kv_dim, seed);
        const std::vector<float> v_conv = make_conv_weights(k_syn_kv_dim, seed);
        const std::vector<float> attn_conv = make_conv_weights(k_syn_hidden, seed);
        const std::vector<float> mlp_conv = make_conv_weights(k_syn_hidden, seed);
        w.add_f32_tensor(lp + "attn_k_conv.weight", {k_ck, k_kv}, k_conv);
        w.add_f32_tensor(lp + "attn_v_conv.weight", {k_ck, k_kv}, v_conv);
        w.add_f32_tensor(lp + "attn_post_conv.weight", {k_ck, k_h}, attn_conv);
        w.add_f32_tensor(lp + "ffn_post_conv.weight", {k_ck, k_h}, mlp_conv);

        w.add_det_bf16_tensor(lp + "ffn_gate_inp.weight", {k_h, k_e}, seed, 0.06f);
        w.add_det_f32_tensor(lp + "exp_probs_b.bias", {k_e}, seed, 0.02f);
        w.add_det_bf16_tensor(lp + "ffn_gate_up_exps.weight", {k_h, 2u * k_i, k_e}, seed, 0.04f);
        w.add_det_bf16_tensor(lp + "ffn_down_exps.weight", {k_i, k_h, k_e}, seed, 0.04f);

        if (l > 0) {
            if (is_full) {
                w.add_det_f32_tensor(lp + "attn_res_query.weight", {k_h, 3u}, seed, 0.05f);
            } else {
                w.add_det_f32_tensor(lp + "attn_res_query.weight", {k_h}, seed, 0.05f);
            }
        }
        w.add_det_f32_tensor(lp + "ffn_res_query.weight", {k_h}, seed, 0.05f);

        if (is_loop) {
            w.add_det_f32_tensor(lp + "loop_msg_query.weight", {k_h, 4u}, seed, 0.05f);
            for (const char* ctrl : {"q", "k", "v", "ffn"}) {
                const std::string cp = lp + "loop_" + ctrl + "_ctrl_";
                w.add_det_bf16_tensor(cp + "down.weight", {2u * k_h, k_gr}, seed, 0.03f);
                w.add_det_bf16_tensor(cp + "forget.weight", {k_gr, k_h}, seed, 0.03f);
                w.add_det_bf16_tensor(cp + "gain.weight", {k_gr, k_h}, seed, 0.03f);
            }
        }
    }

    w.emit_tensors();
    w.write_to(path);
}

void write_dspark_safetensors(const std::filesystem::path& path, uint64_t seed) {
    StBuilder b;
    const int rnn_in = 2 * k_syn_dspark_rank + 2 * k_syn_hidden;
    const int rnn_out = 3 * k_syn_dspark_rank;

    b.add_bf16("fuse_weight", {4, 4}, seed, 0.10f);
    for (int l = 0; l < k_syn_dspark_layers; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        const std::string ap = lp + "self_attn.";
        b.add_bf16(lp + "input_layernorm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
        b.add_bf16(lp + "post_attention_layernorm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
        b.add_bf16(lp + "dflare_norm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
        b.add_bf16(ap + "q_norm.weight", {k_syn_head_dim}, seed, 0.02f, 1.0f);
        b.add_bf16(ap + "k_norm.weight", {k_syn_head_dim}, seed, 0.02f, 1.0f);
        b.add_bf16(ap + "k_norm_ctx.weight", {k_syn_head_dim}, seed, 0.02f, 1.0f);
        b.add_bf16(ap + "k_proj_ctx.weight", {k_syn_kv_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "v_proj_ctx.weight", {k_syn_kv_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "q_proj.weight", {k_syn_q_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "k_proj.weight", {k_syn_kv_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "v_proj.weight", {k_syn_kv_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "o_proj.weight", {k_syn_hidden, k_syn_q_dim}, seed, 0.04f);
        b.add_bf16(lp + "mlp.gate_proj.weight", {k_syn_inter, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(lp + "mlp.up_proj.weight", {k_syn_inter, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(lp + "mlp.down_proj.weight", {k_syn_hidden, k_syn_inter}, seed, 0.04f);
    }
    b.add_bf16("norm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
    b.add_bf16("mask_embed", {k_syn_hidden}, seed, 0.05f);
    b.add_bf16("markov_head.markov_w1.weight", {k_syn_vocab, k_syn_dspark_rank}, seed, 0.04f);
    b.add_bf16("markov_head.rnn_proj.weight", {rnn_out, rnn_in}, seed, 0.03f);
    b.add_bf16("markov_head.rnn_proj.bias", {rnn_out}, seed, 0.02f);
    b.add_bf16("markov_head.dflare_norm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
    b.add_bf16("markov_head.hidden_out.weight", {k_syn_hidden, k_syn_dspark_rank}, seed, 0.04f);
    b.add_bf16("markov_head.hidden_out.bias", {k_syn_hidden}, seed, 0.02f);
    b.write_to(path);
}

void write_dspark_q8_gguf(const std::filesystem::path& path, uint64_t seed) {
    constexpr uint64_t k_h = static_cast<uint64_t>(k_syn_hidden);
    constexpr uint64_t k_q = static_cast<uint64_t>(k_syn_q_dim);
    constexpr uint64_t k_kv = static_cast<uint64_t>(k_syn_kv_dim);
    constexpr uint64_t k_hd = static_cast<uint64_t>(k_syn_head_dim);
    constexpr uint64_t k_i = static_cast<uint64_t>(k_syn_inter);
    constexpr uint64_t k_v = static_cast<uint64_t>(k_syn_vocab);
    constexpr uint64_t k_rk = static_cast<uint64_t>(k_syn_dspark_rank);
    constexpr uint64_t k_rnn_in = 2u * k_rk + 2u * k_h;
    constexpr uint64_t k_rnn_out = 3u * k_rk;

    GgufWriter w;
    w.header(0, 1u);
    w.kv_str("general.architecture", "inkling2_dspark");

    w.add_det_bf16_tensor("fuse_weight", {4u, 4u}, seed, 0.10f);
    for (int l = 0; l < k_syn_dspark_layers; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        const std::string ap = lp + "self_attn.";
        w.add_det_bf16_tensor(lp + "input_layernorm.weight", {k_h}, seed, 0.02f, 1.0f);
        w.add_det_bf16_tensor(lp + "post_attention_layernorm.weight", {k_h}, seed, 0.02f, 1.0f);
        w.add_det_bf16_tensor(lp + "dflare_norm.weight", {k_h}, seed, 0.02f, 1.0f);
        w.add_det_bf16_tensor(ap + "q_norm.weight", {k_hd}, seed, 0.02f, 1.0f);
        w.add_det_bf16_tensor(ap + "k_norm.weight", {k_hd}, seed, 0.02f, 1.0f);
        w.add_det_bf16_tensor(ap + "k_norm_ctx.weight", {k_hd}, seed, 0.02f, 1.0f);
        w.add_det_q8_0_tensor(ap + "k_proj_ctx.weight", {k_h, k_kv}, seed, 0.04f);
        w.add_det_q8_0_tensor(ap + "v_proj_ctx.weight", {k_h, k_kv}, seed, 0.04f);
        w.add_det_q8_0_tensor(ap + "q_proj.weight", {k_h, k_q}, seed, 0.04f);
        w.add_det_q8_0_tensor(ap + "k_proj.weight", {k_h, k_kv}, seed, 0.04f);
        w.add_det_q8_0_tensor(ap + "v_proj.weight", {k_h, k_kv}, seed, 0.04f);
        w.add_det_q8_0_tensor(ap + "o_proj.weight", {k_q, k_h}, seed, 0.04f);
        w.add_det_q8_0_tensor(lp + "mlp.gate_proj.weight", {k_h, k_i}, seed, 0.04f);
        w.add_det_q8_0_tensor(lp + "mlp.up_proj.weight", {k_h, k_i}, seed, 0.04f);
        w.add_det_q8_0_tensor(lp + "mlp.down_proj.weight", {k_i, k_h}, seed, 0.04f);
    }
    w.add_det_bf16_tensor("norm.weight", {k_h}, seed, 0.02f, 1.0f);
    w.add_det_bf16_tensor("mask_embed", {k_h}, seed, 0.05f);
    w.add_det_q8_0_tensor("markov_head.markov_w1.weight", {k_rk, k_v}, seed, 0.04f);
    w.add_det_q8_0_tensor("markov_head.rnn_proj.weight", {k_rnn_in, k_rnn_out}, seed, 0.03f);
    w.add_det_bf16_tensor("markov_head.rnn_proj.bias", {k_rnn_out}, seed, 0.02f);
    w.add_det_bf16_tensor("markov_head.dflare_norm.weight", {k_h}, seed, 0.02f, 1.0f);
    w.add_det_q8_0_tensor("markov_head.hidden_out.weight", {k_rk, k_h}, seed, 0.04f);
    w.add_det_bf16_tensor("markov_head.hidden_out.bias", {k_h}, seed, 0.02f);

    w.emit_tensors();
    w.write_to(path);
}

void write_dflash2_checkpoint(const std::filesystem::path& dir, uint64_t seed) {
    const nlohmann::json cfg = {
        {"architectures", nlohmann::json::array({"Inkling2DFlash2DraftModel"})},
        {"hidden_size", k_syn_hidden},
        {"intermediate_size", k_syn_inter},
        {"num_hidden_layers", k_syn_dflash_layers},
        {"num_attention_heads", k_syn_q_heads},
        {"num_key_value_heads", k_syn_kv_heads},
        {"head_dim", k_syn_head_dim},
        {"vocab_size", k_syn_vocab},
        {"num_target_layers", k_syn_visits},
        {"rms_norm_eps", 1e-6},
        {"rope_theta", 10000.0},
        {"dflash_config",
         {{"block_size", 8},
          {"mask_token_id", k_syn_dflash_mask_id},
          {"selector_rank", k_syn_dflash_rank},
          {"selector_top_k", 16},
          {"target_layer_ids", nlohmann::json::array({0, 2, 4, 6})},
          {"valid_vocab_size", k_syn_vocab},
          {"tap_mode", "hidden"},
          {"target_architecture", "inkling2"}}},
    };
    write_text_file(dir / "config.json", cfg.dump(2));

    StBuilder b;
    const int tap_cols = models::inkling2::k_num_taps * k_syn_hidden;
    b.add_bf16("fc.weight", {k_syn_hidden, tap_cols}, seed, 0.04f);
    b.add_bf16("hidden_norm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
    b.add_bf16("norm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
    b.add_bf16("candidate_selector.hidden_projection.weight", {k_syn_dflash_rank, k_syn_hidden},
               seed, 0.04f);
    b.add_bf16("candidate_selector.predecessor_codebook", {k_syn_vocab, k_syn_dflash_rank}, seed,
               0.04f);
    b.add_bf16("candidate_selector.successor_codebook", {k_syn_vocab, k_syn_dflash_rank}, seed,
               0.04f);
    for (int l = 0; l < k_syn_dflash_layers; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        const std::string ap = lp + "self_attn.";
        b.add_bf16(lp + "input_layernorm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
        b.add_bf16(lp + "post_attention_layernorm.weight", {k_syn_hidden}, seed, 0.02f, 1.0f);
        b.add_bf16(ap + "q_norm.weight", {k_syn_head_dim}, seed, 0.02f, 1.0f);
        b.add_bf16(ap + "k_norm.weight", {k_syn_head_dim}, seed, 0.02f, 1.0f);
        b.add_bf16(ap + "q_proj.weight", {k_syn_q_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "k_proj.weight", {k_syn_kv_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "v_proj.weight", {k_syn_kv_dim, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(ap + "o_proj.weight", {k_syn_hidden, k_syn_q_dim}, seed, 0.04f);
        b.add_bf16(lp + "mlp.gate_proj.weight", {k_syn_inter, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(lp + "mlp.up_proj.weight", {k_syn_inter, k_syn_hidden}, seed, 0.04f);
        b.add_bf16(lp + "mlp.down_proj.weight", {k_syn_hidden, k_syn_inter}, seed, 0.04f);
    }
    b.write_to(dir / "model.safetensors");
}

void write_lora_adapter(const std::filesystem::path& path, uint64_t seed,
                        bool include_peft_aliases_and_gates = false) {
    StBuilder b;
    for (int l = 0; l < 2; ++l) {
        const std::string stem =
            "language_model.layers." + std::to_string(l) + ".attn.wo_ud";
        b.add_bf16(stem + ".lora_A.weight", {k_syn_lora_rank, k_syn_q_dim}, seed, 0.08f);
        b.add_bf16(stem + ".lora_B.weight", {k_syn_hidden, k_syn_lora_rank}, seed, 0.08f);
    }
    if (include_peft_aliases_and_gates) {
        const std::string rel =
            "base_model.model.model.language_model.layers.0.self_attn.relative_position_bias.linear";
        b.add_bf16(rel + ".lora_A.weight", {k_syn_lora_rank, k_syn_hidden}, seed, 0.06f);
        b.add_bf16(rel + ".lora_B.weight", {k_syn_q_heads * k_syn_d_rel, k_syn_lora_rank}, seed,
                   0.06f);

        const std::string gp = "base_model.model.model.language_model.layers.1.q_message_gate.";
        b.add_bf16(gp + "down_proj.lora_A.weight", {k_syn_lora_rank, 2 * k_syn_hidden}, seed,
                   0.05f);
        b.add_bf16(gp + "down_proj.lora_B.weight", {k_syn_gate_rank, k_syn_lora_rank}, seed, 0.05f);
        b.add_bf16(gp + "forget_gate_proj.lora_A.weight", {k_syn_lora_rank, k_syn_gate_rank}, seed,
                   0.05f);
        b.add_bf16(gp + "forget_gate_proj.lora_B.weight", {k_syn_hidden, k_syn_lora_rank}, seed,
                   0.05f);
        b.add_bf16(gp + "message_gate_proj.lora_A.weight", {k_syn_lora_rank, k_syn_gate_rank}, seed,
                   0.05f);
        b.add_bf16(gp + "message_gate_proj.lora_B.weight", {k_syn_hidden, k_syn_lora_rank}, seed,
                   0.05f);
    }
    b.write_to(path);
}

void write_vision_mmproj_gguf(const std::filesystem::path& path, uint64_t seed) {
    constexpr uint64_t k_vh = static_cast<uint64_t>(k_syn_vision_hidden);
    constexpr uint64_t k_vm = static_cast<uint64_t>(k_syn_vision_mlp);
    constexpr uint64_t k_vmg = static_cast<uint64_t>(k_syn_vision_merged);
    constexpr uint64_t k_vp = static_cast<uint64_t>(k_syn_vision_patch_dim);
    constexpr uint64_t k_llm = static_cast<uint64_t>(k_syn_hidden);
    constexpr uint64_t k_pos =
        static_cast<uint64_t>(k_syn_vision_pos_grid * k_syn_vision_pos_grid);

    GgufWriter w;
    w.header(0, 4u);
    w.kv_str("general.architecture", "clip");
    w.kv_bool("clip.has_vision_encoder", true);
    w.kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(k_syn_hidden));
    w.kv_u32("clip.vision.block_count", static_cast<uint32_t>(k_syn_vision_layers));

    w.add_det_bf16_tensor("v.patch_embd.weight", {k_vp, k_vh}, seed, 0.03f);
    w.add_det_f32_tensor("v.position_embd.weight", {k_vh, k_pos}, seed, 0.02f);
    w.add_det_f32_tensor("v.class_embd", {k_vh}, seed, 0.02f);
    w.add_det_f32_tensor("v.cls_position_embd", {k_vh}, seed, 0.02f);
    w.add_det_f32_tensor("v.pre_ln.weight", {k_vh}, seed, 0.02f, 1.0f);
    w.add_det_f32_tensor("v.pre_ln.bias", {k_vh}, seed, 0.01f);

    for (int i = 0; i < k_syn_vision_layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        w.add_det_f32_tensor(p + "ln1.weight", {k_vh}, seed, 0.02f, 1.0f);
        w.add_det_f32_tensor(p + "ln1.bias", {k_vh}, seed, 0.01f);
        w.add_det_f32_tensor(p + "ln2.weight", {k_vh}, seed, 0.02f, 1.0f);
        w.add_det_f32_tensor(p + "ln2.bias", {k_vh}, seed, 0.01f);
        w.add_det_f32_tensor(p + "ls1.gamma", {k_vh}, seed, 0.02f, 0.5f);
        w.add_det_f32_tensor(p + "ls2.gamma", {k_vh}, seed, 0.02f, 0.5f);
        for (const char* proj : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            const std::string ap = p + proj;
            w.add_det_bf16_tensor(ap + ".weight", {k_vh, k_vh}, seed, 0.04f);
            w.add_det_f32_tensor(ap + ".bias", {k_vh}, seed, 0.01f);
        }
        w.add_det_bf16_tensor(p + "ffn_up.weight", {k_vh, k_vm}, seed, 0.04f);
        w.add_det_f32_tensor(p + "ffn_up.bias", {k_vm}, seed, 0.01f);
        w.add_det_bf16_tensor(p + "ffn_down.weight", {k_vm, k_vh}, seed, 0.04f);
        w.add_det_f32_tensor(p + "ffn_down.bias", {k_vh}, seed, 0.01f);
    }
    w.add_det_bf16_tensor("mm.proj_in.weight", {k_vmg, k_vmg}, seed, 0.04f);
    w.add_det_bf16_tensor("mm.proj_out.weight", {k_vmg, k_llm}, seed, 0.04f);
    w.emit_tensors();
    w.write_to(path);
}

CheckpointPaths write_inkling2_checkpoint(const std::filesystem::path& out_dir,
                                          const BuildOptions& opts) {
    std::filesystem::create_directories(out_dir);
    CheckpointPaths cp{};
    cp.model_path = out_dir / "inkling2_syn.gguf";
    write_main_gguf(cp.model_path, opts.seed ^ 0x11111111ULL);

    if (opts.with_native_drafter) {
        const std::filesystem::path dspark_path = out_dir / "mtp.safetensors";
        write_dspark_safetensors(dspark_path, opts.seed ^ 0x22222222ULL);
        const std::filesystem::path df_dir = out_dir / "dflash2";
        write_dflash2_checkpoint(df_dir, opts.seed ^ 0x33333333ULL);
        cp.drafter_path = dspark_path;
        cp.dflash2_drafter_path = df_dir;
    }
    if (opts.with_quantized_drafter) {
        const std::filesystem::path qpath = out_dir / "dspark-q8_0.gguf";
        write_dspark_q8_gguf(qpath, opts.seed ^ 0x44444444ULL);
        cp.quantized_drafter_path = qpath;
        cp.quantized_drafter_kind = spec::Kind::dspark;
    }
    if (opts.with_lora) {
        const std::filesystem::path la = out_dir / "lora_a.safetensors";
        const std::filesystem::path lb = out_dir / "lora_b.safetensors";
        write_lora_adapter(la, opts.seed ^ 0x55555555ULL, false);
        write_lora_adapter(lb, opts.seed ^ 0x66666666ULL, true);
        cp.lora_a_path = la;
        cp.lora_b_path = lb;
    }
    if (opts.with_vision) {
        write_vision_mmproj_gguf(out_dir / "mmproj-inkling2.gguf", opts.seed ^ 0x77777777ULL);
    }

    cp.image_placeholder_token_id = k_syn_image_placeholder_id;
    cp.eos_token_id = k_syn_eos_token_id;
    cp.prompt_seed_tokens = {65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80};
    return cp;
}

ChatSamples inkling2_chat_samples() {
    ChatSamples s{};
    s.chat_template = std::string(k_inkling2_chat_template);
    s.special_tokens.reserve(k_inkling2_specials.size());
    for (std::string_view sp : k_inkling2_specials) s.special_tokens.emplace_back(sp);
    s.think_commentary_tool_raw =
        "<|message_model|><|content_thinking|>Checking Rome forecast.<|end_message|>"
        "<|message_model|><|content_text|>Looking up weather now.<|end_message|>"
        "<|message_model|><|content_invoke_tool_json|>"
        "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}"
        "<|end_message|><|content_model_end_sampling|>";
    s.no_think_tool_raw =
        "<|end_message|><|message_model|><|content_invoke_tool_json|>"
        "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}"
        "<|end_message|><|content_model_end_sampling|>";
    s.expected_tool_name = "get_weather";
    s.expected_tool_arg_val = "Rome";
    s.expected_think_substr = "Rome forecast";
    s.expected_commentary_substr = "weather now";
    s.has_recipient_xml_binding = false;
    return s;
}

}  // namespace

const SyntheticFamily& inkling2_synthetic() noexcept {
    static constexpr SyntheticFamily k_family{
        .id = models::ArchFamily::inkling2,
        .name = "inkling2",
        .ready = true,
        .geometry = &inkling2_geometry,
        .write_checkpoint = &write_inkling2_checkpoint,
        .chat_samples = &inkling2_chat_samples,
        .max_observe_rows = 32,
    };
    return k_family;
}

}  // namespace seppia::test::synthetic
