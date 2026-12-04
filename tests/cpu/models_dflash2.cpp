#include "models/common/dflash2.h"
#include "seppia/draft.h"
#include "test_support.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;

constexpr const char* k_inkling_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "final_logit_softcapping": 30.0,
    "mask_token_id": 200056,
    "selector_rank": 256,
    "selector_softcap_mode": "after_correction",
    "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]
  },
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 6912,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 48,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "sliding_window": 2048,
  "tie_word_embeddings": false,
  "use_sliding_window": true,
  "vocab_size": 201024
})";

void test_enum_and_config() {
    static_assert(draft::name_of(draft::Kind::dflash2) == "dflash2");
    static_assert(draft::parse("dflash2") == draft::Kind::dflash2);

    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    SEPPIA_TEST_EQ(cfg.hidden_size, 2304);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 6912);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 201024);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(!cfg.is_causal);
    SEPPIA_TEST_NEAR(cfg.rms_norm_eps, 1e-6, 1e-12);
    SEPPIA_TEST_NEAR(cfg.rope_theta, 10000.0, 1e-6);
    SEPPIA_TEST_EQ(cfg.block_size, 8);
    SEPPIA_TEST_EQ(cfg.num_draft_tokens(), 7);
    SEPPIA_TEST_EQ(cfg.mask_token_id, 200056);
    SEPPIA_TEST_EQ(cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(cfg.conv_num_groups(), 144);
    SEPPIA_TEST_EQ(cfg.conv_proj_out(), 576);
    SEPPIA_TEST_EQ(cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(cfg.final_logit_softcapping, 30.0, 1e-6);
    SEPPIA_TEST_CHECK(cfg.softcap_mode == SoftcapMode::after_correction);
    SEPPIA_TEST_EQ(cfg.num_taps(), 4);
    SEPPIA_TEST_EQ(cfg.effective_ring_slots(65536), 2048);

    const std::filesystem::path real_dir("/home/lurenss/inkling-lab/Inkling-2-Mini-DFlash2");
    if (std::filesystem::exists(real_dir / "config.json")) {
        SEPPIA_TEST_CHECK(is_dflash2_checkpoint(real_dir));
        SEPPIA_TEST_CHECK(is_dflash2_checkpoint(real_dir / "config.json"));
        const Config disk_cfg = load_config(real_dir);
        SEPPIA_TEST_EQ(disk_cfg.hidden_size, 2304);
        SEPPIA_TEST_EQ(disk_cfg.num_layers, 5);
        SEPPIA_TEST_EQ(disk_cfg.mask_token_id, 200056);
        SEPPIA_TEST_CHECK(disk_cfg.softcap_mode == SoftcapMode::after_correction);
    }
}

void test_checkpoint_detection() {
    test::TempDir tmp("dflash2_detect");
    const std::filesystem::path df_dir = tmp.path() / "df";
    const std::filesystem::path other_dir = tmp.path() / "other";
    std::filesystem::create_directories(df_dir);
    std::filesystem::create_directories(other_dir);

    {
        std::ofstream out(df_dir / "config.json");
        out << k_inkling_dflash2_json;
    }
    {
        std::ofstream out(other_dir / "config.json");
        out << R"({"architectures":["Inkling2ForCausalLM"],"hidden_size":2304})";
    }
    {
        std::ofstream out(tmp.path() / "mtp.safetensors");
        out << "stub";
    }

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir));
    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir / "config.json"));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(other_dir));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.path() / "mtp.safetensors"));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.path() / "nonexistent"));
}

void test_grouped_conv_reference() {
    const int tokens = 4;
    const int hidden = 4;
    const int block_size = 2;
    const int taps = 2;
    const int group_size = 2;
    const int num_groups = hidden / group_size;
    const int row_stride = 2 * taps * num_groups;

    const std::vector<double> x = {
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        2.0, 1.0, 0.5, -1.0,
        3.0, 2.0, 1.0, 0.0,
    };
    const std::vector<double> base = {
        1.0, 1.0, 1.0, 1.0,
        0.5, 0.25, -0.5, 0.0,
    };
    std::vector<double> delta(static_cast<std::size_t>(tokens * row_stride), 0.0);
    delta[0 * row_stride + 0] = 0.2;
    delta[0 * row_stride + 1] = -0.1;
    delta[1 * row_stride + 0] = 0.0;
    delta[1 * row_stride + 2] = 0.5;
    delta[1 * row_stride + 3] = 0.25;
    delta[2 * row_stride + 2] = 99.0;
    delta[3 * row_stride + 4 + 0] = 0.5;

    const auto out0 = grouped_conv_ref(x, delta, base, tokens, hidden, block_size, taps, group_size,
                                       row_stride, 0);
    SEPPIA_TEST_NEAR(out0[0], 1.2 * 1.0, 1e-12);
    SEPPIA_TEST_NEAR(out0[1], 1.2 * 2.0, 1e-12);
    SEPPIA_TEST_NEAR(out0[2], 0.9 * 3.0, 1e-12);
    SEPPIA_TEST_NEAR(out0[3], 0.9 * 4.0, 1e-12);

    SEPPIA_TEST_NEAR(out0[4], 1.0 * 5.0 + (0.5 + 0.5) * 1.0, 1e-12);
    SEPPIA_TEST_NEAR(out0[5], 1.0 * 6.0 + (0.25 + 0.5) * 2.0, 1e-12);
    SEPPIA_TEST_NEAR(out0[6], 1.0 * 7.0 + (-0.5 + 0.25) * 3.0, 1e-12);
    SEPPIA_TEST_NEAR(out0[7], 1.0 * 8.0 + (0.0 + 0.25) * 4.0, 1e-12);

    SEPPIA_TEST_NEAR(out0[8], 1.0 * 2.0, 1e-12);
    SEPPIA_TEST_NEAR(out0[12], 1.0 * 3.0 + 0.5 * 2.0, 1e-12);

    const auto out1 = grouped_conv_ref(x, delta, base, tokens, hidden, block_size, taps, group_size,
                                       row_stride, taps * num_groups);
    SEPPIA_TEST_NEAR(out1[12], 1.5 * 3.0 + 0.5 * 2.0, 1e-12);
}

void test_block_attention_reference() {
    const int block_size = 2;
    const int q_heads = 2;
    const int kv_heads = 1;
    const int head_dim = 4;
    const int ring_slots = 4;
    const int sliding_window = 3;
    const int64_t prefix_len = 5;

    std::vector<double> q(block_size * q_heads * head_dim, 0.0);
    std::vector<double> k_blk(block_size * kv_heads * head_dim, 0.0);
    std::vector<double> v_blk(block_size * kv_heads * head_dim, 0.0);
    std::vector<double> k_ring(ring_slots * kv_heads * head_dim, 0.0);
    std::vector<double> v_ring(ring_slots * kv_heads * head_dim, 0.0);

    q[0] = 10.0;
    q[q_heads * head_dim + 0] = 10.0;
    k_blk[1 * head_dim + 0] = 10.0;
    v_blk[1 * head_dim + 2] = 7.5;
    k_ring[(3 % ring_slots) * head_dim + 0] = 1.0;
    v_ring[(3 % ring_slots) * head_dim + 2] = -3.0;

    const auto out = block_attention_ref(q, k_blk, v_blk, k_ring, v_ring, block_size, q_heads,
                                         kv_heads, head_dim, prefix_len, ring_slots,
                                         sliding_window);
    SEPPIA_TEST_NEAR(out[2], 7.5, 1e-6);
    SEPPIA_TEST_NEAR(out[q_heads * head_dim + 2], 7.5, 1e-6);
}

void test_selector_walk_reference() {
    const int slots = 3;
    const int top_k = 4;
    const int rank = 4;
    const int vocab = 12;
    const int32_t anchor = 2;

    const std::vector<int32_t> cand_ids = {
        1, 3, 5, 7,
        2, 4, 6, 8,
        0, 9, 10, 11,
    };
    const std::vector<double> unary = {
        1.0, 2.0, 0.5, 0.1,
        1.5, 0.5, 0.2, 0.0,
        0.0, 0.0, 0.0, 0.0,
    };
    const std::vector<double> h_sel(slots * rank, 1.0);
    std::vector<double> pred_cb(vocab * rank, 0.0);
    std::vector<double> succ_cb(vocab * rank, 0.0);

    for (int r = 0; r < rank; ++r) {
        pred_cb[anchor * rank + r] = 1.0;
        succ_cb[5 * rank + r] = 2.0;
        pred_cb[5 * rank + r] = 1.0;
        succ_cb[8 * rank + r] = 3.0;
        pred_cb[8 * rank + r] = 1.0;
        succ_cb[11 * rank + r] = 4.0;
    }

    const auto res = selector_walk_ref(cand_ids, unary, h_sel, pred_cb, succ_cb, anchor, slots,
                                       top_k, rank, 30.0, 0.0, 0);
    SEPPIA_TEST_EQ(res.tokens.size(), std::size_t{3});
    SEPPIA_TEST_EQ(res.tokens[0], 5);
    SEPPIA_TEST_EQ(res.tokens[1], 8);
    SEPPIA_TEST_EQ(res.tokens[2], 11);
    SEPPIA_TEST_NEAR(res.scores[2], 30.0 * std::tanh((0.5 + 8.0) / 30.0), 1e-12);
    SEPPIA_TEST_NEAR(res.scores[1 * top_k + 3], 30.0 * std::tanh((0.0 + 12.0) / 30.0), 1e-12);
    SEPPIA_TEST_NEAR(res.scores[2 * top_k + 3], 30.0 * std::tanh((0.0 + 16.0) / 30.0), 1e-12);

    const auto samp_a = selector_walk_ref(cand_ids, unary, h_sel, pred_cb, succ_cb, anchor, slots,
                                          top_k, rank, 30.0, 0.8, 42);
    const auto samp_b = selector_walk_ref(cand_ids, unary, h_sel, pred_cb, succ_cb, anchor, slots,
                                          top_k, rank, 30.0, 0.8, 42);
    SEPPIA_TEST_CHECK(samp_a.tokens == samp_b.tokens);
}

#ifdef SEPPIA_HAS_CUDA
void test_nn_ctx_measure_sizing() {
    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    const std::size_t draft_bf16 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::bf16, 200064);
    const std::size_t draft_int8 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::int8, 200064);
    const std::size_t commit_bf16 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::bf16, k_ctx_chunk_rows);
    const std::size_t commit_int8 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::int8, k_ctx_chunk_rows);

    SEPPIA_TEST_CHECK(draft_bf16 > (5u << 20) && draft_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(draft_int8 >= draft_bf16 && draft_int8 < (96u << 20));
    SEPPIA_TEST_CHECK(commit_bf16 > (4u << 20) && commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(commit_int8 >= commit_bf16 && commit_int8 < (128u << 20));
    SEPPIA_TEST_EQ(draft_bf16 % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(commit_int8 % 256u, std::size_t{0});
}
#endif

}

int main() {
    return seppia::test::run("models_dflash2", [] {
        test_enum_and_config();
        test_checkpoint_detection();
        test_grouped_conv_reference();
        test_block_attention_reference();
        test_selector_walk_reference();
#ifdef SEPPIA_HAS_CUDA
        test_nn_ctx_measure_sizing();
#endif
    });
}
