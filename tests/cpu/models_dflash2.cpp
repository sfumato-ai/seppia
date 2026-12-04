#include "models/common/dflash2.h"
#ifdef SEPPIA_HAS_CUDA
#include "kernels/dense/dense.h"
#endif
#include "seppia/draft.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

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

    SEPPIA_TEST_CHECK(draft_bf16 > (256u << 10) && draft_bf16 < (8u << 20));
    SEPPIA_TEST_CHECK(draft_int8 == draft_bf16);
    SEPPIA_TEST_CHECK(commit_bf16 > (4u << 20) && commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(commit_int8 >= commit_bf16 && commit_int8 < (128u << 20));
    SEPPIA_TEST_EQ(draft_bf16 % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(commit_int8 % 256u, std::size_t{0});

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                     weights::DenseFormat::int8}) {
        const weights::Dense w_o{nullptr, nullptr, nullptr, nullptr, 2304, 4096, 0, fmt};
        const weights::Dense w_d{nullptr, nullptr, nullptr, nullptr, 2304, 6912, 0, fmt};
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_o, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_d, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_o, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_h, 9, 16));
    }
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(200064),
                   seppia::kernels::dense::k_gemv_topk_max_blocks);
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(100), 2);
}
#endif

}

int main() {
    return seppia::test::run("models_dflash2", [] {
        test_enum_and_config();
        test_checkpoint_detection();
#ifdef SEPPIA_HAS_CUDA
        test_nn_ctx_measure_sizing();
#endif
    });
}
