#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "inkling2_chat_fixture.h"
#include "models/common/registry.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/gguf_load.h"
#include "models/inkling2/name_map.h"
#include "models/inkling2/probe.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::inkling2;
using seppia::model::TensorRole;

template <class Fn>
void expect_runtime_error(Fn&& fn, std::string_view expected_substr, int line) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(expected_substr) != std::string_view::npos) return;
        test::fail_at(__FILE__, line, std::string("unexpected error: ") + e.what());
    } catch (...) {
        test::fail_at(__FILE__, line, "wrong exception type (expected std::runtime_error)");
    }
    test::fail_at(__FILE__, line,
                  "expected std::runtime_error containing '" + std::string(expected_substr) + "'");
}

void check_f32_bit_exact(std::span<const float> got, std::span<const float> want, int line) {
    if (got.size() != want.size()) {
        test::fail_at(__FILE__, line,
                      "size mismatch: got " + std::to_string(got.size()) + ", want " +
                          std::to_string(want.size()));
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        uint32_t ga = 0;
        uint32_t wa = 0;
        std::memcpy(&ga, &got[i], sizeof(ga));
        std::memcpy(&wa, &want[i], sizeof(wa));
        if (ga != wa) {
            test::fail_at(__FILE__, line,
                          "bit mismatch at index " + std::to_string(i) + ": got " +
                              std::to_string(got[i]) + ", want " + std::to_string(want[i]));
        }
    }
}

struct Inkling2MetadataOpts {
    std::string arch = "inkling2_loop";
    uint32_t block_count = static_cast<uint32_t>(k_layers);
    uint32_t hidden = static_cast<uint32_t>(k_hidden);
    uint32_t q_heads = static_cast<uint32_t>(k_q_heads);
    uint32_t kv_heads = static_cast<uint32_t>(k_kv_heads);
    bool head_count_as_array = true;
    bool vary_layer1_heads = false;
    uint32_t head_dim = static_cast<uint32_t>(k_head_dim);
    uint32_t inter = static_cast<uint32_t>(k_inter);
    uint32_t experts = static_cast<uint32_t>(k_experts);
    uint32_t top_k = static_cast<uint32_t>(k_top_k);
    uint32_t d_rel = static_cast<uint32_t>(k_d_rel);
    uint32_t rel_extent = static_cast<uint32_t>(k_rel_extent);
    uint32_t sliding_window = static_cast<uint32_t>(k_window);
    uint32_t conv_k = static_cast<uint32_t>(k_conv_k);
    uint32_t block_layers = static_cast<uint32_t>(k_block_layers);
    uint32_t vocab_padded = static_cast<uint32_t>(k_vocab_padded);
    uint32_t vocab_unpadded = static_cast<uint32_t>(k_vocab_unpadded);
    uint32_t loop_start = static_cast<uint32_t>(k_loop_start);
    uint32_t loop_end = static_cast<uint32_t>(k_loop_end);
    uint32_t loop_count = static_cast<uint32_t>(k_loop_passes);
    uint32_t gate_rank = static_cast<uint32_t>(k_gate_rank);
    bool loop_varying = false;
    bool corrupt_sliding_pattern = false;
};

void write_inkling2_metadata_gguf(const std::filesystem::path& path,
                                  const Inkling2MetadataOpts& opt) {
    test::GgufWriter w;
    w.header(0, 27);
    const std::string pfx = opt.arch + ".";
    w.kv_str("general.architecture", opt.arch);
    w.kv_u32(pfx + "block_count", opt.block_count);
    w.kv_u32(pfx + "embedding_length", opt.hidden);
    if (opt.head_count_as_array) {
        std::vector<int32_t> hq(opt.block_count, static_cast<int32_t>(opt.q_heads));
        std::vector<int32_t> hkv(opt.block_count, static_cast<int32_t>(opt.kv_heads));
        if (opt.vary_layer1_heads && hq.size() > 1) hq[1] = static_cast<int32_t>(opt.q_heads) - 8;
        w.kv_i32_array(pfx + "attention.head_count", hq);
        w.kv_i32_array(pfx + "attention.head_count_kv", hkv);
    } else {
        w.kv_u32(pfx + "attention.head_count", opt.q_heads);
        w.kv_u32(pfx + "attention.head_count_kv", opt.kv_heads);
    }
    w.kv_u32(pfx + "attention.key_length", opt.head_dim);
    w.kv_u32(pfx + "attention.value_length", opt.head_dim);
    w.kv_u32(pfx + "attention.key_length_swa", opt.head_dim);
    w.kv_u32(pfx + "attention.value_length_swa", opt.head_dim);
    w.kv_f32(pfx + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32(pfx + "feed_forward_length", opt.inter);
    w.kv_u32(pfx + "expert_feed_forward_length", opt.inter);
    w.kv_u32(pfx + "expert_count", opt.experts);
    w.kv_u32(pfx + "expert_used_count", opt.top_k);
    w.kv_u32(pfx + "attention.relative_length", opt.d_rel);
    w.kv_u32(pfx + "attention.relative_extent", opt.rel_extent);
    w.kv_u32(pfx + "attention.sliding_window", opt.sliding_window);
    std::array<bool, k_layers> swa_pattern{};
    for (int l = 0; l < k_layers; ++l) {
        swa_pattern[static_cast<std::size_t>(l)] = !is_full_layer(l);
    }
    if (opt.corrupt_sliding_pattern) swa_pattern[5] = true;
    w.kv_bool_array(pfx + "attention.sliding_window_pattern", swa_pattern);
    w.kv_u32(pfx + "shortconv.l_cache", opt.conv_k);
    w.kv_u32(pfx + "attn_res.block_size", opt.block_layers);
    w.kv_u32(pfx + "vocab_size", opt.vocab_padded);
    w.kv_u32(pfx + "vocab_size_unpadded", opt.vocab_unpadded);
    w.kv_u32(pfx + "loop.start", opt.loop_start);
    w.kv_u32(pfx + "loop.end", opt.loop_end);
    w.kv_u32(pfx + "loop.count", opt.loop_count);
    w.kv_u32(pfx + "loop.gate_rank", opt.gate_rank);
    w.kv_bool(pfx + "loop.varying", opt.loop_varying);
    w.pad_to(32);
    w.write_to(path);
}

void test_llamacpp_name_resolution() {
    test::TempDir tmp("seppia_i2_gguf_names");
    const std::array<float, 4> dummy = {1.0f, 2.0f, 3.0f, 4.0f};

    const auto llama_path = tmp.child("llamacpp.gguf");
    {
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "inkling2_loop");
        w.add_f32_tensor("token_embd.weight", {4}, dummy);
        w.add_f32_tensor("token_embd_norm.weight", {4}, dummy);
        w.add_f32_tensor("output_res_query.weight", {4}, dummy);
        w.add_f32_tensor("output_norm.weight", {4}, dummy);
        w.add_f32_tensor("output.weight", {4}, dummy);

        const auto add_layer = [&](int l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            w.add_f32_tensor(p + "ffn_norm.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_q.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_gate.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_rel.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_sink_proj.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_k.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_v.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_output.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_q_clip.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_rel_clip.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_rel_bias.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_k_conv.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_v_conv.weight", {4}, dummy);
            w.add_f32_tensor(p + "attn_post_conv.weight", {4}, dummy);
            w.add_f32_tensor(p + "ffn_post_conv.weight", {4}, dummy);
            w.add_f32_tensor(p + "ffn_gate_inp.weight", {4}, dummy);
            w.add_f32_tensor(p + "exp_probs_b.bias", {4}, dummy);
            if (l > 0) w.add_f32_tensor(p + "attn_res_query.weight", {4}, dummy);
            w.add_f32_tensor(p + "ffn_res_query.weight", {4}, dummy);
            w.add_f32_tensor(p + "ffn_gate_up_exps.weight", {4}, dummy);
            w.add_f32_tensor(p + "ffn_gate_up_exps.scale", {4}, dummy);
            w.add_f32_tensor(p + "ffn_down_exps.weight", {4}, dummy);
            w.add_f32_tensor(p + "ffn_down_exps.scale", {4}, dummy);
            if (is_full_layer(l)) {
                w.add_f32_tensor(p + "attn_q_inp_norm.weight", {4}, dummy);
                w.add_f32_tensor(p + "attn_k_inp_norm.weight", {4}, dummy);
                w.add_f32_tensor(p + "attn_v_inp_norm.weight", {4}, dummy);
                w.add_f32_tensor(p + "attn_k_conv_proj.weight", {4}, dummy);
                w.add_f32_tensor(p + "attn_v_conv_proj.weight", {4}, dummy);
            } else {
                w.add_f32_tensor(p + "attn_norm.weight", {4}, dummy);
            }
            if (is_loop_layer(l)) {
                w.add_f32_tensor(p + "loop_msg_query.weight", {4}, dummy);
                for (const char* kind : {"q", "k", "v", "ffn"}) {
                    for (const char* op : {"down", "forget", "gain"}) {
                        w.add_f32_tensor(p + "loop_" + kind + "_ctrl_" + op + ".weight", {4},
                                         dummy);
                    }
                }
            }
        };
        for (int l : {0, 5, 6, 11}) add_layer(l);
        w.emit_tensors();
        w.write_to(llama_path);
    }

    const checkpoint::Bundle llama_bundle(llama_path);
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::final_query).name,
                   std::string("output_res_query.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::attn_wsink, 0).name,
                   std::string("blk.0.attn_sink_proj.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::attn_k_sconv_weight, 0).name,
                   std::string("blk.0.attn_k_conv.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::attn_k_sconv_static, 5).name,
                   std::string("blk.5.attn_k_conv.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::q_input_norm, 5).name,
                   std::string("blk.5.attn_q_inp_norm.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::attn_wk_dyn, 5).name,
                   std::string("blk.5.attn_k_conv_proj.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::router_bias, 5).name,
                   std::string("blk.5.exp_probs_b.bias"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::attn_res_query, 5).name,
                   std::string("blk.5.attn_res_query.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::mlp_res_query, 5).name,
                   std::string("blk.5.ffn_res_query.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::loop_attn_down, 6).name,
                   std::string("blk.6.loop_q_ctrl_down.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::loop_mlp_gain, 11).name,
                   std::string("blk.11.loop_ffn_ctrl_gain.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::loop_msg_query, 11).name,
                   std::string("blk.11.loop_msg_query.weight"));
    SEPPIA_TEST_EQ(require_tensor(llama_bundle, TensorRole::experts_w13_factor, 0).name,
                   std::string("blk.0.ffn_gate_up_exps.scale"));

    expect_runtime_error([&] { (void)require_tensor(llama_bundle, TensorRole::attn_wsink, 1); },
                         "blk.1.attn_sink_proj.weight", __LINE__);
}

void test_rel_proj_inverse_transpose() {
    test::TempDir tmp("seppia_i2_rel_proj");
    constexpr std::size_t k_numel = static_cast<std::size_t>(k_d_rel) * k_rel_extent;
    std::vector<float> orig(k_numel);
    for (int c = 0; c < k_d_rel; ++c) {
        for (int d = 0; d < k_rel_extent; ++d) {
            orig[static_cast<std::size_t>(c) * k_rel_extent + static_cast<std::size_t>(d)] =
                static_cast<float>(c * 2048 + d) * 0.25f - 10.0f;
        }
    }

    std::vector<float> transposed(k_numel);
    for (int d = 0; d < k_rel_extent; ++d) {
        for (int c = 0; c < k_d_rel; ++c) {
            transposed[static_cast<std::size_t>(d) * k_d_rel + static_cast<std::size_t>(c)] =
                orig[static_cast<std::size_t>(c) * k_rel_extent + static_cast<std::size_t>(d)];
        }
    }

    const auto st_dir = tmp.child("st");
    std::filesystem::create_directories(st_dir);
    safetensors::write_file(
        st_dir / "model.safetensors",
        std::vector<safetensors::WriteTensor>{
            {"model.llm.layers.0.attn.rel_logits_proj.proj", weights::Storage::f32,
             {static_cast<uint64_t>(k_d_rel), static_cast<uint64_t>(k_rel_extent)},
             std::as_bytes(std::span<const float>(orig))},
        });
    const checkpoint::Bundle st_bundle(st_dir);
    check_f32_bit_exact(read_rel_proj_f32(st_bundle, 0), orig, __LINE__);

    const auto llama_path = tmp.child("llama_rel.gguf");
    {
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "inkling2_loop");
        w.add_f32_tensor("blk.0.attn_rel_bias.weight",
                         {static_cast<uint64_t>(k_d_rel), static_cast<uint64_t>(k_rel_extent)},
                         transposed);
        w.emit_tensors();
        w.write_to(llama_path);
    }
    const checkpoint::Bundle llama_bundle(llama_path);
    check_f32_bit_exact(read_rel_proj_f32(llama_bundle, 0), orig, __LINE__);

    const auto bad_path = tmp.child("bad_rel.gguf");
    {
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "inkling2_loop");
        w.add_f32_tensor("blk.0.attn_rel_bias.weight",
                         {static_cast<uint64_t>(k_rel_extent), static_cast<uint64_t>(k_d_rel)},
                         transposed);
        w.emit_tensors();
        w.write_to(bad_path);
    }
    const checkpoint::Bundle bad_bundle(bad_path);
    expect_runtime_error([&] { (void)read_rel_proj_f32(bad_bundle, 0); }, "unexpected shape",
                         __LINE__);
}

void test_sconv_static_and_sliding_transforms() {
    test::TempDir tmp("seppia_i2_sconv");
    constexpr std::size_t k_kv_numel = static_cast<std::size_t>(k_conv_k) * k_kv_dim;
    constexpr std::size_t k_h_numel = static_cast<std::size_t>(k_conv_k) * k_hidden;

    std::vector<float> k_static_orig(k_kv_numel);
    std::vector<float> v_static_orig(k_kv_numel);
    for (int lag = 0; lag < k_conv_k; ++lag) {
        for (int c = 0; c < k_kv_dim; ++c) {
            const std::size_t idx =
                static_cast<std::size_t>(lag) * k_kv_dim + static_cast<std::size_t>(c);
            k_static_orig[idx] = static_cast<float>((lag + 1) * 4096 + c) * 0.125f;
            v_static_orig[idx] = -static_cast<float>((lag + 2) * 2048 + c) * 0.0625f;
        }
    }

    auto apply_llamacpp_static_transform = [](std::span<const float> static_w) {
        std::vector<float> out(k_kv_numel);
        for (int c = 0; c < k_kv_dim; ++c) {
            for (int k = 0; k < k_conv_k; ++k) {
                const int src_lag = k_conv_k - 1 - k;
                out[static_cast<std::size_t>(c) * k_conv_k + static_cast<std::size_t>(k)] =
                    static_w[static_cast<std::size_t>(src_lag) * k_kv_dim +
                             static_cast<std::size_t>(c)];
            }
        }
        return out;
    };
    const std::vector<float> k_flipped_t = apply_llamacpp_static_transform(k_static_orig);
    const std::vector<float> v_flipped_t = apply_llamacpp_static_transform(v_static_orig);

    std::vector<float> slide_k(k_kv_numel);
    for (std::size_t i = 0; i < k_kv_numel; ++i) slide_k[i] = static_cast<float>(i) * 0.5f - 3.0f;
    std::vector<float> post_conv(k_h_numel);
    for (std::size_t i = 0; i < k_h_numel; ++i) post_conv[i] = static_cast<float>(i) * 0.25f + 1.0f;

    const auto st_dir = tmp.child("st");
    std::filesystem::create_directories(st_dir);
    safetensors::write_file(
        st_dir / "model.safetensors",
        std::vector<safetensors::WriteTensor>{
            {"model.llm.layers.5.attn.k_sconv.static_w", weights::Storage::f32,
             {static_cast<uint64_t>(k_conv_k), static_cast<uint64_t>(k_kv_dim)},
             std::as_bytes(std::span<const float>(k_static_orig))},
            {"model.llm.layers.5.attn.v_sconv.static_w", weights::Storage::f32,
             {static_cast<uint64_t>(k_conv_k), static_cast<uint64_t>(k_kv_dim)},
             std::as_bytes(std::span<const float>(v_static_orig))},
        });
    const checkpoint::Bundle st_bundle(st_dir);
    check_f32_bit_exact(read_sconv_static_f32(st_bundle, TensorRole::attn_k_sconv_static, 5),
                        k_static_orig, __LINE__);
    check_f32_bit_exact(read_sconv_static_f32(st_bundle, TensorRole::attn_v_sconv_static, 5),
                        v_static_orig, __LINE__);

    const auto gguf_path = tmp.child("sconv.gguf");
    {
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "inkling2_loop");
        w.add_f32_tensor("blk.5.attn_k_conv.weight",
                         {static_cast<uint64_t>(k_conv_k), static_cast<uint64_t>(k_kv_dim)},
                         k_flipped_t);
        w.add_f32_tensor("blk.5.attn_v_conv.weight",
                         {static_cast<uint64_t>(k_conv_k), 1u, static_cast<uint64_t>(k_kv_dim)},
                         v_flipped_t);
        w.add_f32_tensor("blk.0.attn_k_conv.weight",
                         {static_cast<uint64_t>(k_conv_k), static_cast<uint64_t>(k_kv_dim)},
                         slide_k);
        w.add_f32_tensor("blk.0.attn_post_conv.weight",
                         {static_cast<uint64_t>(k_conv_k), static_cast<uint64_t>(k_hidden)},
                         post_conv);
        w.add_f32_tensor("blk.0.ffn_post_conv.weight",
                         {static_cast<uint64_t>(k_conv_k), 1u, static_cast<uint64_t>(k_hidden)},
                         post_conv);
        w.add_f32_tensor("blk.1.attn_k_conv.weight",
                         {static_cast<uint64_t>(k_kv_dim), static_cast<uint64_t>(k_conv_k)},
                         slide_k);
        w.emit_tensors();
        w.write_to(gguf_path);
    }
    const checkpoint::Bundle gguf_bundle(gguf_path);
    check_f32_bit_exact(read_sconv_static_f32(gguf_bundle, TensorRole::attn_k_sconv_static, 5),
                        k_static_orig, __LINE__);
    check_f32_bit_exact(read_sconv_static_f32(gguf_bundle, TensorRole::attn_v_sconv_static, 5),
                        v_static_orig, __LINE__);
    check_f32_bit_exact(
        read_sconv_weight_f32(gguf_bundle, TensorRole::attn_k_sconv_weight, 0, k_kv_dim), slide_k,
        __LINE__);
    check_f32_bit_exact(
        read_sconv_weight_f32(gguf_bundle, TensorRole::attn_sconv_weight, 0, k_hidden), post_conv,
        __LINE__);
    check_f32_bit_exact(
        read_sconv_weight_f32(gguf_bundle, TensorRole::mlp_sconv_weight, 0, k_hidden), post_conv,
        __LINE__);
    expect_runtime_error(
        [&] {
            (void)read_sconv_weight_f32(gguf_bundle, TensorRole::attn_k_sconv_weight, 1, k_kv_dim);
        },
        "unexpected conv shape", __LINE__);
}

void test_loop_msg_query_unpack_and_pack() {
    test::TempDir tmp("seppia_i2_loop_msg");
    constexpr std::size_t k_loop_layers = static_cast<std::size_t>(k_loop_end - k_loop_start);
    constexpr std::size_t k_row = static_cast<std::size_t>(k_hidden);
    std::vector<float> q_orig(k_loop_layers * 2u * k_row);
    std::vector<float> kv_orig(k_loop_layers * 2u * k_row);
    for (std::size_t r = 0; r < k_loop_layers * 2u; ++r) {
        for (std::size_t c = 0; c < k_row; ++c) {
            q_orig[r * k_row + c] = static_cast<float>(r * 4096u + c) * 0.01f + 1.0f;
            kv_orig[r * k_row + c] = -static_cast<float>(r * 4096u + c) * 0.02f - 0.5f;
        }
    }

    const auto st_dir = tmp.child("st");
    std::filesystem::create_directories(st_dir);
    safetensors::write_file(
        st_dir / "model.safetensors",
        std::vector<safetensors::WriteTensor>{
            {"model.llm.middle_cycle_cross_pass_queries", weights::Storage::f32,
             {static_cast<uint64_t>(k_loop_layers * 2u), static_cast<uint64_t>(k_hidden)},
             std::as_bytes(std::span<const float>(q_orig))},
            {"model.llm.middle_cycle_cross_pass_kv_queries", weights::Storage::f32,
             {static_cast<uint64_t>(k_loop_layers * 2u), static_cast<uint64_t>(k_hidden)},
             std::as_bytes(std::span<const float>(kv_orig))},
        });
    const checkpoint::Bundle st_bundle(st_dir);
    const std::vector<float> st_mq = read_message_queries_f32(st_bundle);

    const auto llama_path = tmp.child("llama_msg.gguf");
    {
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "inkling2_loop");
        for (std::size_t i = 0; i < k_loop_layers; ++i) {
            std::vector<float> stacked(4u * k_row);
            const float* q_ptr = q_orig.data();
            const float* kv_ptr = kv_orig.data();
            std::copy(q_ptr + (2u * i) * k_row, q_ptr + (2u * i + 1u) * k_row,
                      stacked.begin() + static_cast<std::ptrdiff_t>(0u * k_row));
            std::copy(kv_ptr + (2u * i) * k_row, kv_ptr + (2u * i + 1u) * k_row,
                      stacked.begin() + static_cast<std::ptrdiff_t>(1u * k_row));
            std::copy(kv_ptr + (2u * i + 1u) * k_row, kv_ptr + (2u * i + 2u) * k_row,
                      stacked.begin() + static_cast<std::ptrdiff_t>(2u * k_row));
            std::copy(q_ptr + (2u * i + 1u) * k_row, q_ptr + (2u * i + 2u) * k_row,
                      stacked.begin() + static_cast<std::ptrdiff_t>(3u * k_row));
            w.add_f32_tensor("blk." + std::to_string(k_loop_start + static_cast<int>(i)) +
                                 ".loop_msg_query.weight",
                             {static_cast<uint64_t>(k_hidden), 4u}, stacked);
        }
        w.emit_tensors();
        w.write_to(llama_path);
    }
    const checkpoint::Bundle llama_bundle(llama_path);
    const CrossPassQueries split = unpack_loop_msg_queries(llama_bundle);
    check_f32_bit_exact(split.queries, q_orig, __LINE__);
    check_f32_bit_exact(split.kv_queries, kv_orig, __LINE__);
    check_f32_bit_exact(read_message_queries_f32(llama_bundle), st_mq, __LINE__);

    const auto incomplete_path = tmp.child("incomplete_msg.gguf");
    {
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "inkling2_loop");
        const std::vector<float> zeros(4u * k_row, 0.0f);
        for (int l = k_loop_start; l < k_loop_end; ++l) {
            if (l == 12) continue;
            w.add_f32_tensor("blk." + std::to_string(l) + ".loop_msg_query.weight",
                             {static_cast<uint64_t>(k_hidden), 4u}, zeros);
        }
        w.emit_tensors();
        w.write_to(incomplete_path);
    }
    const checkpoint::Bundle incomplete_bundle(incomplete_path);
    expect_runtime_error([&] { (void)read_message_queries_f32(incomplete_bundle); },
                         "blk.12.loop_msg_query.weight", __LINE__);
}

void test_nvfp4_scale_lookup_and_fail_closed() {
    test::TempDir tmp("seppia_i2_nvfp4_scale");
    std::vector<float> per_exp(static_cast<std::size_t>(k_experts));
    for (int e = 0; e < k_experts; ++e) {
        per_exp[static_cast<std::size_t>(e)] = 0.001f * static_cast<float>(e + 1);
    }
    const std::array<float, 1> scalar = {0.375f};
    const std::vector<float> bad_len(17u, 1.0f);
    std::vector<float> neg_scale = per_exp;
    neg_scale[7] = -0.1f;
    std::vector<float> nan_scale = per_exp;
    nan_scale[3] = std::numeric_limits<float>::quiet_NaN();

    const auto path = tmp.child("nvfp4_scales.gguf");
    {
        test::GgufWriter w;
        w.header(0, 1);
        w.kv_str("general.architecture", "inkling2_loop");
        w.add_f32_tensor("blk.0.ffn_gate_up_exps.scale", {static_cast<uint64_t>(k_experts)},
                         per_exp);
        w.add_f32_tensor("blk.0.ffn_down_exps.weight.scale", {static_cast<uint64_t>(k_experts)},
                         per_exp);
        w.add_f32_tensor("blk.1.ffn_gate_up_exps.scale", {1u}, scalar);
        w.add_f32_tensor("blk.3.ffn_gate_up_exps.scale", {17u}, bad_len);
        w.add_f32_tensor("blk.4.ffn_gate_up_exps.scale", {static_cast<uint64_t>(k_experts)},
                         neg_scale);
        w.add_f32_tensor("blk.5.ffn_gate_up_exps.scale", {static_cast<uint64_t>(k_experts)},
                         nan_scale);
        w.emit_tensors();
        w.write_to(path);
    }

    const checkpoint::Bundle bundle(path);
    check_f32_bit_exact(read_gguf_nvfp4_factors_f32(bundle, "blk.0.ffn_gate_up_exps.weight"),
                        per_exp, __LINE__);
    const std::vector<float> broadcast_want(static_cast<std::size_t>(k_experts), 0.375f);
    check_f32_bit_exact(read_gguf_nvfp4_factors_f32(bundle, "blk.1.ffn_gate_up_exps.weight"),
                        broadcast_want, __LINE__);

    expect_runtime_error(
        [&] { (void)read_gguf_nvfp4_factors_f32(bundle, "blk.0.ffn_down_exps.weight"); },
        "missing NVFP4 scale tensor 'blk.0.ffn_down_exps.scale'", __LINE__);
    expect_runtime_error(
        [&] { (void)read_gguf_nvfp4_factors_f32(bundle, "blk.2.ffn_gate_up_exps.weight"); },
        "missing NVFP4 scale tensor", __LINE__);
    expect_runtime_error(
        [&] { (void)read_gguf_nvfp4_factors_f32(bundle, "blk.3.ffn_gate_up_exps.weight"); },
        "has length 17", __LINE__);
    expect_runtime_error(
        [&] { (void)read_gguf_nvfp4_factors_f32(bundle, "blk.4.ffn_gate_up_exps.weight"); },
        "non-finite or negative scale", __LINE__);
    expect_runtime_error(
        [&] { (void)read_gguf_nvfp4_factors_f32(bundle, "blk.5.ffn_gate_up_exps.weight"); },
        "non-finite or negative scale", __LINE__);
}

void test_parse_gguf_metadata_and_rejections() {
    test::TempDir tmp("seppia_i2_probe_gguf");

    const auto valid_path = tmp.child("valid.gguf");
    write_inkling2_metadata_gguf(valid_path, Inkling2MetadataOpts{});
    const models::DetectedModel det = models::detect_model(valid_path);
    SEPPIA_TEST_EQ(det.family, models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(det.arch_name, std::string("inkling2_loop"));
    SEPPIA_TEST_EQ(det.config.num_layers, k_layers);
    SEPPIA_TEST_EQ(det.config.hidden, k_hidden);
    SEPPIA_TEST_EQ(det.config.q_heads, k_q_heads);
    SEPPIA_TEST_EQ(det.config.kv_heads, k_kv_heads);
    SEPPIA_TEST_EQ(det.config.head_dim, k_head_dim);
    SEPPIA_TEST_EQ(det.config.inter_size, k_inter);
    SEPPIA_TEST_EQ(det.config.experts, k_experts);
    SEPPIA_TEST_EQ(det.config.top_k, k_top_k);
    SEPPIA_TEST_EQ(det.config.vocab_size, k_vocab_unpadded);
    SEPPIA_TEST_EQ(det.config.vocab_padded, k_vocab_padded);
    SEPPIA_TEST_EQ(det.config.loop_start, k_loop_start);
    SEPPIA_TEST_EQ(det.config.loop_end, k_loop_end);
    SEPPIA_TEST_EQ(det.config.loop_passes, k_loop_passes);
    SEPPIA_TEST_EQ(det.config.gate_rank, k_gate_rank);
    SEPPIA_TEST_EQ(det.config.num_visits, k_visits);
    SEPPIA_TEST_EQ(det.config.full_visits, k_full_visits);
    SEPPIA_TEST_EQ(det.config.sliding_visits, k_sliding_visits);
    SEPPIA_TEST_EQ(det.config.rope_kind, RopeKind::alibi_rel);

    const gguf::File valid_gf(valid_path);
    validate_gguf_metadata(valid_gf);

    const auto expect_bad = [&](const char* name, auto mutator, std::string_view substr, int line) {
        Inkling2MetadataOpts opt{};
        mutator(opt);
        const auto p = tmp.child(name);
        write_inkling2_metadata_gguf(p, opt);
        expect_runtime_error([&] { (void)models::detect_model(p); }, substr, line);
    };

    expect_bad("varloop.gguf", [](auto& o) { o.loop_varying = true; }, "loop.varying=true",
               __LINE__);
    expect_bad("loop_count.gguf", [](auto& o) { o.loop_count = 4u; }, "loop.count=4", __LINE__);
    expect_bad("loop_start.gguf", [](auto& o) { o.loop_start = 4u; }, "loop.start=4", __LINE__);
    expect_bad("loop_end.gguf", [](auto& o) { o.loop_end = 16u; }, "loop.end=16", __LINE__);
    expect_bad("gate_rank.gguf", [](auto& o) { o.gate_rank = 32u; }, "loop.gate_rank=32", __LINE__);
    expect_bad("blocks.gguf", [](auto& o) { o.block_count = 32u; }, "block_count=32", __LINE__);
    expect_bad("hidden.gguf", [](auto& o) { o.hidden = 4096u; }, "embedding_length=4096", __LINE__);
    expect_bad("experts.gguf", [](auto& o) { o.experts = 64u; }, "expert_count=64", __LINE__);
    expect_bad("topk.gguf", [](auto& o) { o.top_k = 4u; }, "expert_used_count=4", __LINE__);
    expect_bad("nonuniform_heads.gguf", [](auto& o) { o.vary_layer1_heads = true; },
               "non-uniform per-layer", __LINE__);
    expect_bad("bad_swa.gguf", [](auto& o) { o.corrupt_sliding_pattern = true; },
               "sliding_window_pattern", __LINE__);
    expect_bad("legacy_arch.gguf", [](auto& o) { o.arch = "inkling2"; }, "legacy 'inkling2'",
               __LINE__);
}

void test_gguf_tokenizer_and_chat_format() {
    test::TempDir tmp("seppia_i2_gguf_tok");
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    tokens.reserve(256u + test::k_inkling2_specials.size());
    token_types.reserve(256u + test::k_inkling2_specials.size());

    int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        tokens.push_back(text::unicode::codepoint_to_utf8(visible ? b : next_cp++));
        token_types.push_back(1);
    }
    uint32_t eos_id = 0;
    for (std::string_view sp : test::k_inkling2_specials) {
        if (sp == k_end_sampling) eos_id = static_cast<uint32_t>(tokens.size());
        tokens.emplace_back(sp);
        token_types.push_back(3);
    }

    constexpr std::string_view k_tmpl =
        "{%- for m in messages -%}"
        "<|message_{{ 'model' if m.role == 'assistant' else m.role }}|>"
        "<|content_text|>{{ m.content }}<|end_message|>"
        "{%- endfor -%}";

    const auto path = tmp.child("inkling2_tok.gguf");
    {
        test::GgufWriter w;
        w.header(0, 7);
        w.kv_str("general.architecture", "inkling2_loop");
        w.kv_str("tokenizer.ggml.model", "gpt2");
        w.kv_str("tokenizer.ggml.pre", "inkling2");
        w.kv_str_array("tokenizer.ggml.tokens", tokens);
        w.kv_i32_array("tokenizer.ggml.token_type", token_types);
        w.kv_u32("tokenizer.ggml.eos_token_id", eos_id);
        w.kv_str("tokenizer.chat_template", k_tmpl);
        w.pad_to(32);
        w.write_to(path);
    }

    const text::ChatFormat fmt = models::load_chat_format(path);
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("inkling2"));
    SEPPIA_TEST_EQ(fmt.tokenizer().pre_tokenizer(), std::string_view("inkling2"));
    SEPPIA_TEST_EQ(fmt.tokenizer().split_rule(), text::Tokenizer::SplitRule::gpt4_o200k);
    SEPPIA_TEST_CHECK(fmt.tokenizer().eos_token_id() == static_cast<int32_t>(eos_id));

    const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({
        {{"role", "user"}, {"content", "Hello, world!"}},
    });
    text::ChatOptions opts{};
    opts.enable_thinking = false;
    const text::RenderedPrompt rendered = fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_CHECK(
        rendered.text.find("<|message_user|><|content_text|>Hello, world!<|end_message|>") !=
        std::string::npos);
    SEPPIA_TEST_CHECK(!rendered.ids.empty());
    SEPPIA_TEST_EQ(fmt.tokenizer().decode(rendered.ids), rendered.text);
}

}  // namespace

int main() {
    return test::run("model_inkling2_gguf", [] {
        test_llamacpp_name_resolution();
        test_rel_proj_inverse_transpose();
        test_sconv_static_and_sliding_transforms();
        test_loop_msg_query_unpack_and_pack();
        test_nvfp4_scale_lookup_and_fail_closed();
        test_parse_gguf_metadata_and_rejections();
        test_gguf_tokenizer_and_chat_format();
    });
}
