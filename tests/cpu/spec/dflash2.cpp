#include "weights/io/checkpoint.h"
#include "core/convert.h"
#include "weights/io/gguf.h"
#include "core/os.h"
#include "weights/io/safetensors.h"
#include "gguf_writer.h"
#include "spec/dflash2/config.h"
#include "models/common/footprint.h"
#include "spec/plan/verify.h"
#include "weights/bundle.h"
#include "weights/layout.h"
#ifdef SEPPIA_HAS_CUDA
#include "kernels/dense/dense.h"
#include "spec/dflash2/dflash2.h"
#include "spec/verify.h"
#endif
#include "seppia/spec.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::spec::dflash2;

constexpr const char* k_qwen4_dflash2_json = R"({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "rope_theta": 10000000,
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default"
  },
  "attention_sink_bias": false,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16"
})";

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

constexpr const char* k_mixed_ring_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "hidden_size": 3072,
  "intermediate_size": 12288,
  "num_hidden_layers": 5,
  "num_attention_heads": 24,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "vocab_size": 262144,
  "rms_norm_eps": 1e-05,
  "rope_theta": 1000000.0,
  "sliding_window": 4096,
  "use_sliding_window": true,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention"
  ],
  "no_rope_layers": [4],
  "dflash_config": {
    "block_size": 16,
    "mask_token_id": 999,
    "conv_kernel_size": 4,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 32,
    "tap_mode": "block_readout",
    "target_layer_ids": [0, 10, 19, 29, 39]
  }
})";

void test_enum_and_config() {
    static_assert(spec::name_of(spec::Kind::dflash2) == "dflash2");
    static_assert(spec::parse("dflash2") == spec::Kind::dflash2);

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

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    SEPPIA_TEST_EQ(q4_cfg.hidden_size, 2048);
    SEPPIA_TEST_EQ(q4_cfg.intermediate_size, 6144);
    SEPPIA_TEST_EQ(q4_cfg.num_layers, 5);
    SEPPIA_TEST_EQ(q4_cfg.num_attention_heads, 16);
    SEPPIA_TEST_EQ(q4_cfg.num_kv_heads, 2);
    SEPPIA_TEST_EQ(q4_cfg.head_dim, 128);
    SEPPIA_TEST_EQ(q4_cfg.vocab_size, 248320);
    SEPPIA_TEST_EQ(q4_cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(q4_cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(q4_cfg.is_causal);
    SEPPIA_TEST_NEAR(q4_cfg.rope_theta, 1e7, 1.0);
    SEPPIA_TEST_EQ(q4_cfg.block_size, 8);
    SEPPIA_TEST_EQ(q4_cfg.mask_token_id, 248077);
    SEPPIA_TEST_EQ(q4_cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(q4_cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(q4_cfg.conv_proj_out(), 512);
    SEPPIA_TEST_EQ(q4_cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(q4_cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(q4_cfg.final_logit_softcapping, 0.0, 1e-6);
    SEPPIA_TEST_EQ(q4_cfg.num_taps(), 5);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[0], 19);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[4], 35);
}

void test_checkpoint_detection() {
    test::TempDir tmp("dflash2_detect");
    const std::filesystem::path df_dir = tmp.child("df");
    const std::filesystem::path q4_dir = tmp.child("q4");
    const std::filesystem::path other_dir = tmp.child("other");

    test::write_text_file(df_dir / "config.json", k_inkling_dflash2_json);
    test::write_text_file(q4_dir / "config.json", k_qwen4_dflash2_json);
    test::write_text_file(other_dir / "config.json",
                          R"({"architectures":["Inkling2ForCausalLM"],"hidden_size":2304})");
    test::write_text_file(tmp.child("mtp.safetensors"), "stub");

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir));
    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir / "config.json"));
    const Config disk_ink = load_config(df_dir);
    SEPPIA_TEST_EQ(disk_ink.hidden_size, 2304);
    SEPPIA_TEST_EQ(disk_ink.mask_token_id, 200056);
    SEPPIA_TEST_CHECK(disk_ink.softcap_mode == SoftcapMode::after_correction);

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(q4_dir));
    const Config disk_q4 = load_config(q4_dir);
    SEPPIA_TEST_EQ(disk_q4.hidden_size, 2048);
    SEPPIA_TEST_EQ(disk_q4.mask_token_id, 248077);
    SEPPIA_TEST_CHECK(disk_q4.is_causal);

    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(other_dir));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.child("mtp.safetensors")));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.child("nonexistent")));

    const std::filesystem::path bad_dir = tmp.child("bad_json");
    test::write_text_file(bad_dir / "config.json", "{ broken");
    SEPPIA_TEST_THROWS((void)is_dflash2_checkpoint(bad_dir), std::runtime_error);
}

void test_codebook_layout_and_vram_policy() {
    const CodebookLayout i4 = plan_codebook_layout(248320, 256, weights::QuantFormat::int4);
    const CodebookLayout i8 = plan_codebook_layout(248320, 256, weights::QuantFormat::int8);
    SEPPIA_TEST_EQ(i4.total_bytes, std::size_t{65556480});
    SEPPIA_TEST_EQ(i8.total_bytes, std::size_t{129126400});
    const double i4_mib = static_cast<double>(i4.total_bytes) / (1024.0 * 1024.0);
    const double i8_mib = static_cast<double>(i8.total_bytes) / (1024.0 * 1024.0);
    SEPPIA_TEST_NEAR(i4_mib, 62.52, 0.05);
    SEPPIA_TEST_NEAR(i8_mib, 123.14, 0.05);
}

void test_dflash2_discovery_and_suffix_policy() {
    test::TempDir tmp("dflash2_discover");
    const std::filesystem::path model_dir = tmp.child("Qwen4-35B");
    const std::filesystem::path upper_df = model_dir / "DFlash2";
    test::write_text_file(model_dir / "config.json", R"({"architectures":["Qwen4ForCausalLM"]})");
    test::write_text_file(upper_df / "config.json", k_qwen4_dflash2_json);

    const auto found = discover_checkpoint(model_dir);
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_EQ(found->filename().string(), std::string("DFlash2"));

    const std::filesystem::path sib_model = tmp.child("Inkling-2-Mini");
    const std::filesystem::path sib_df = tmp.child("Inkling-2-Mini-DFlash2");
    test::write_text_file(sib_model / "config.json", R"({"architectures":["Inkling2ForCausalLM"]})");
    test::write_text_file(sib_df / "config.json", k_inkling_dflash2_json);
    const auto found_sib = discover_checkpoint(sib_model);
    SEPPIA_TEST_CHECK(found_sib.has_value());
    SEPPIA_TEST_EQ(found_sib->filename().string(), std::string("Inkling-2-Mini-DFlash2"));

    const std::filesystem::path plain_model = tmp.child("PlainModel");
    test::write_text_file(plain_model / "config.json", R"({"architectures":["Other"]})");
    SEPPIA_TEST_CHECK(!discover_checkpoint(plain_model).has_value());

    spec::Settings default_s{};
    SEPPIA_TEST_CHECK(default_s.has_dflash2_suffix);
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(spec::Kind::dflash2, default_s, model_dir));
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(spec::Kind::hybrid, default_s, model_dir));
    SEPPIA_TEST_CHECK(!wants_hybrid_dflash2(spec::Kind::hybrid, default_s, plain_model));

    spec::Settings no_suf{};
    no_suf.has_dflash2_suffix = false;
    SEPPIA_TEST_CHECK(!wants_hybrid_dflash2(spec::Kind::dflash2, no_suf, model_dir));
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(spec::Kind::hybrid, no_suf, model_dir));

    spec::Settings explicit_path{};
    explicit_path.weights_path = upper_df;
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(spec::Kind::hybrid, explicit_path, plain_model));
}

void test_shortlist_tier_plan_and_compact_q4_policy() {
    static_assert(k_shortlist_tier0 == 98304);
    static_assert(k_max_shortlist_tiers == 4);

    const ShortlistTierPlan p_qwen = plan_shortlist_tiers(248320, 16);
    SEPPIA_TEST_EQ(p_qwen.count, 4);
    SEPPIA_TEST_EQ(p_qwen.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_qwen.vocabs[1], 196608);
    SEPPIA_TEST_EQ(p_qwen.vocabs[2], 221184);
    SEPPIA_TEST_EQ(p_qwen.vocabs[3], 248320);

    const ShortlistTierPlan p_ink = plan_shortlist_tiers(200064, 16);
    SEPPIA_TEST_EQ(p_ink.count, 3);
    SEPPIA_TEST_EQ(p_ink.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_ink.vocabs[1], 147456);
    SEPPIA_TEST_EQ(p_ink.vocabs[2], 200064);

    const ShortlistTierPlan p_mid = plan_shortlist_tiers(129280, 16);
    SEPPIA_TEST_EQ(p_mid.count, 3);
    SEPPIA_TEST_EQ(p_mid.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_mid.vocabs[1], 110592);
    SEPPIA_TEST_EQ(p_mid.vocabs[2], 129280);

    const ShortlistTierPlan p_110k = plan_shortlist_tiers(110592, 16);
    SEPPIA_TEST_EQ(p_110k.count, 2);
    SEPPIA_TEST_EQ(p_110k.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_110k.vocabs[1], 110592);

    const ShortlistTierPlan p_boundary = plan_shortlist_tiers(102400, 16);
    SEPPIA_TEST_EQ(p_boundary.count, 1);
    SEPPIA_TEST_EQ(p_boundary.vocabs[0], 102400);

    const ShortlistTierPlan p_small = plan_shortlist_tiers(64000, 16);
    SEPPIA_TEST_EQ(p_small.count, 1);
    SEPPIA_TEST_EQ(p_small.vocabs[0], 64000);

    for (int v : {32000, 40960, 68000, 129280, 200064, 248320, 524288}) {
        const ShortlistTierPlan p = plan_shortlist_tiers(v, 16);
        SEPPIA_TEST_CHECK(p.count >= 1 && p.count <= k_max_shortlist_tiers);
        SEPPIA_TEST_EQ(p.vocabs[static_cast<std::size_t>(p.count - 1)], v);
        for (int i = 1; i < p.count; ++i) {
            SEPPIA_TEST_CHECK(p.vocabs[static_cast<std::size_t>(i)] >
                              p.vocabs[static_cast<std::size_t>(i - 1)]);
        }
    }

    const std::size_t q4_2304 = q4_lm_head_bytes(65024, 2304);
    const std::size_t q4_3072 = q4_lm_head_bytes(32256, 3072);
    SEPPIA_TEST_EQ(q4_2304, std::size_t{4064} * 72u * 288u);
    SEPPIA_TEST_EQ(q4_3072, std::size_t{2016} * 96u * 288u);

    constexpr std::size_t k_reserve = std::size_t{512} << 20;
    const std::size_t exact = k_reserve + q4_2304;
    SEPPIA_TEST_CHECK(!should_build_compact_q4(exact, k_reserve, 0));
    SEPPIA_TEST_CHECK(should_build_compact_q4(exact, k_reserve, q4_2304));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(exact - 1, k_reserve, q4_2304));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(k_reserve / 2, k_reserve, q4_2304));

    static_assert(is_boundary_shortlist_tier(0, 1));
    static_assert(is_boundary_shortlist_tier(0, 2));
    static_assert(is_boundary_shortlist_tier(1, 2));
    static_assert(is_boundary_shortlist_tier(0, 4));
    static_assert(!is_boundary_shortlist_tier(1, 4));
    static_assert(!is_boundary_shortlist_tier(2, 4));
    static_assert(is_boundary_shortlist_tier(3, 4));

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    SEPPIA_TEST_CHECK(should_warm_middle_shortlist_tiers(4, 67u * k_gib, 30, 66));
    SEPPIA_TEST_CHECK(should_warm_middle_shortlist_tiers(4, 4u * k_gib, 10, 40));
    const std::size_t exact_mid = 10u * k_shortlist_graph_headroom_bytes;
    SEPPIA_TEST_CHECK(should_warm_middle_shortlist_tiers(4, exact_mid, 10, 10));
    SEPPIA_TEST_CHECK(!should_warm_middle_shortlist_tiers(4, exact_mid - 1u, 10, 10));
    SEPPIA_TEST_CHECK(!should_warm_middle_shortlist_tiers(4, exact_mid, 10, 9));
    SEPPIA_TEST_CHECK(!should_warm_middle_shortlist_tiers(2, 67u * k_gib, 10, 66));
    SEPPIA_TEST_CHECK(!should_warm_middle_shortlist_tiers(4, 67u * k_gib, 0, 66));
}

void check_shortlist_budget(int vocab, int top_k, int cols, int override_rows, bool mapped) {
    constexpr std::size_t k_max_bytes = std::numeric_limits<std::size_t>::max();
    const auto mode = mapped ? ShortlistMode::full : ShortlistMode::compact_q4;
    const auto plan = plan_shortlist_tiers(vocab, top_k, cols, override_rows, mode);
    const bool pruned = !mapped && override_rows == 0 && vocab > 102400;
    const int base = vocab >= 200704 ? 196608 : 98304;
    const int mid = static_cast<int>((int64_t{vocab} + base) / 8192) * 4096;
    const int tail = mid >= base + 8192 ? mid : 0;
    const int tiers = pruned ? 1 + (base == 196608) + (tail != 0) : 0;
    SEPPIA_TEST_EQ(plan.count, tiers + 1);
    const int final_rows = override_rows > 0 ? std::clamp(override_rows, top_k, vocab) : vocab;
    SEPPIA_TEST_EQ(plan.vocabs[static_cast<std::size_t>(tiers)], final_rows);
    const auto elems =
        pruned ? 98304u + (base == 196608 ? 196608u : 0u) + static_cast<std::size_t>(tail) : 0u;
    SEPPIA_TEST_EQ(plan.map_bytes(), elems * 4u);
    const bool enabled = pruned && cols > 0 && cols % 32 == 0 && top_k <= 32;
    const int preferred = enabled ? std::min(tiers - 1, 1) : -1;
    SEPPIA_TEST_EQ(plan.preferred().tier, preferred);
    const auto row_bytes = static_cast<std::size_t>(cols / 32) * 18u;
    const int first_rows = enabled ? 97792 : 0;
    const int second_rows = preferred == 1 ? (base == 196608 ? base : tail) - 512 : 0;
    const auto first = static_cast<std::size_t>(first_rows) * row_bytes;
    const auto second = static_cast<std::size_t>(second_rows) * row_bytes;
    SEPPIA_TEST_EQ(plan.compact[0].bytes, first);
    SEPPIA_TEST_EQ(plan.compact[1].bytes, second);
    SEPPIA_TEST_EQ(plan.preferred(k_max_bytes, k_max_bytes).tier, -1);
    for (const auto reserve : {std::size_t{0}, std::size_t{1} << 30}) {
        for (const auto bound : {reserve, reserve + first, reserve + second}) {
            for (const auto free : {bound ? bound - 1 : 0, bound, bound + 1}) {
                const auto chosen = plan.preferred(free, reserve);
                const int expected = second && free >= reserve + second ? 1
                                   : first && free >= reserve + first   ? 0
                                                                     : -1;
                SEPPIA_TEST_EQ(chosen.tier, expected);
                SEPPIA_TEST_EQ(chosen.bytes, expected == 1 ? second : expected == 0 ? first : 0u);
                SEPPIA_TEST_EQ(chosen.rows, expected == 1 ? second_rows
                                                          : expected == 0 ? first_rows : 0);
            }
        }
    }
}

void test_shortlist_layout_boundaries() {
    constexpr int k_max = std::numeric_limits<int>::max();
    constexpr auto k_full = plan_shortlist_tiers(262144, 16, 2048);
    static_assert(k_full.compact[0].bytes == 112656384);
    static_assert(k_full.compact[1].bytes - k_full.compact[0].bytes == (108u << 20));
    static_assert(k_full.preferred().tier == 1);
    static_assert(q4_lm_head_bytes(k_max, 32) == (std::size_t{1} << 27) * 288u);
    static_assert(q4_topk_blocks(k_max) == k_q4_topk_max_blocks);
    static_assert(q4_hot_tail_blocks(k_max) == 128);
    static_assert(plan_shortlist_tiers(0, 16).count == 0);
    static_assert(plan_shortlist_tiers(8, 16).count == 0);
    static_assert(plan_shortlist_tiers(262144, 0).count == 0);
    static_assert(plan_shortlist_tiers(262144, k_max).count == 0);
    for (int vocab : {102399, 102400, 102401, 114687, 114688, 114689, 200703, 200704,
                      200705, 212991, 212992, 212993, 248320, 262144, k_max}) {
        for (int top_k : {1, 16, 32, 33}) {
            for (int cols : {0, 31, 32, 63, 128, 2048, 2304, 3072, 6656}) {
                for (int override_rows : {0, 1, 32768, k_max}) {
                    for (bool mapped : {false, true}) {
                        check_shortlist_budget(vocab, top_k, cols, override_rows, mapped);
                    }
                }
            }
        }
    }
}

void test_shortlist_map_payloads() {
    const auto cfg = parse_config_json(k_qwen4_dflash2_json);
    const auto baseline = estimate_dflash2_runtime_footprint(
        cfg, weights::QuantFormat::int8, ShortlistMode::full);
    for (int vocab : {45568, 45569, 86016, 86017, 102400, 102401, 151551, 151552, 151553,
                      200704, 212992, 248320}) {
        for (const auto mode : {ShortlistMode::full, ShortlistMode::rows,
                                ShortlistMode::compact_q4, ShortlistMode::strips}) {
            const bool strips = mode == ShortlistMode::strips;
            const auto plan = plan_shortlist_tiers(vocab, 16, 2048, 0, mode);
            const auto rf = estimate_dflash2_runtime_footprint(
                cfg, weights::QuantFormat::int8, mode, 0, vocab);
            SEPPIA_TEST_EQ(rf.bytes - baseline.bytes, plan.map_bytes());
            SEPPIA_TEST_EQ(plan.hot_pin_bytes(),
                           static_cast<std::size_t>(plan.count - 1) * (strips ? 512u : 2048u));
            if (strips) {
                const auto expected = (vocab > 45568 ? 324u : 0u) +
                                      (vocab > 86016 ? 640u : 0u) +
                                      (vocab > 151552 ? 1152u : 0u);
                SEPPIA_TEST_EQ(plan.map_elems, expected);
                SEPPIA_TEST_EQ(plan.total_strips, (vocab + 127) / 128);
                SEPPIA_TEST_EQ(plan.preferred().bytes, 0u);
            }
            const auto override_plan = plan_shortlist_tiers(vocab, 16, 2048, 32768, mode);
            SEPPIA_TEST_EQ(override_plan.map_bytes(), 0u);
            SEPPIA_TEST_EQ(override_plan.hot_pin_bytes(), 0u);
            SEPPIA_TEST_EQ(override_plan.vocabs[0], 32768);
            std::vector<int32_t> backing(plan.map_elems + 2, -1);
            SEPPIA_TEST_THROWS(plan.fill_map(backing), std::runtime_error);
            auto map = std::span(backing).subspan(1, plan.map_elems);
            if (!map.empty()) {
                SEPPIA_TEST_THROWS(plan.fill_map(map.subspan(1)), std::runtime_error);
            }
            plan.fill_map(map);
            SEPPIA_TEST_EQ(backing.front(), -1);
            SEPPIA_TEST_EQ(backing.back(), -1);
            std::size_t pos = 0;
            for (int t = 0; t < plan.count - 1; ++t) {
                const int rows = plan.vocabs[static_cast<std::size_t>(t)];
                const int entries = strips ? rows / 128 : rows;
                for (int i = 0; i < entries; ++i) {
                    int key = i;
                    if (strips && i >= entries - 68) {
                        key = i >= entries - 64 ? i - 4
                                               : (vocab + 127) / 128 + i - entries + 64;
                    }
                    SEPPIA_TEST_EQ(map[pos], key);
                    ++pos;
                }
            }
            SEPPIA_TEST_EQ(pos, plan.map_elems);
        }
    }
}

void test_solo_linear_step_cost_ratio_policy() {
    static_assert(solo_linear_step_cost_ratio(true, k_default_step_cost_ratio) == 0.0f);
    static_assert(solo_linear_step_cost_ratio(true, 0.25f) == 0.0f);
    static_assert(solo_linear_step_cost_ratio(false, k_default_step_cost_ratio) ==
                  k_default_step_cost_ratio);
    static_assert(solo_linear_step_cost_ratio(false, 0.0f) == 0.0f);

    const Config tree_cfg = parse_config_json(k_qwen4_dflash2_json);
    SEPPIA_TEST_CHECK(tree_cfg.supports_tree_mode());
    SEPPIA_TEST_EQ(solo_linear_step_cost_ratio(tree_cfg.supports_tree_mode(),
                                               k_default_step_cost_ratio),
                   0.0f);

    Config non_tree_cfg = tree_cfg;
    non_tree_cfg.selector_rank = 0;
    SEPPIA_TEST_CHECK(!non_tree_cfg.supports_tree_mode());
    SEPPIA_TEST_EQ(solo_linear_step_cost_ratio(non_tree_cfg.supports_tree_mode(),
                                               k_default_step_cost_ratio),
                   k_default_step_cost_ratio);

    Config small_block_cfg = tree_cfg;
    small_block_cfg.block_size = 3;
    SEPPIA_TEST_CHECK(!small_block_cfg.supports_tree_mode());
    SEPPIA_TEST_EQ(solo_linear_step_cost_ratio(small_block_cfg.supports_tree_mode(),
                                               k_default_step_cost_ratio),
                   k_default_step_cost_ratio);
}

#ifdef SEPPIA_HAS_CUDA
enum class CheckpointKind { bf16, packed, split, mixed, malformed };

void write_placement_checkpoint(const test::TempDir& dir, int vocab, int rank, int hidden = 256,
                                CheckpointKind kind = CheckpointKind::bf16) {
    test::write_text_file(dir.child("config.json"),
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":)" + std::to_string(hidden) +
        R"(,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":2,)"
        R"("num_key_value_heads":1,"head_dim":128,"vocab_size":)" + std::to_string(vocab) +
        R"(,"dflash_config":{"block_size":8,"target_layer_ids":[0],"mask_token_id":1,)"
        R"("selector_rank":)" + std::to_string(rank) + R"(,"selector_top_k":16}})");
    std::vector<std::byte> data(static_cast<std::size_t>(std::max(vocab * rank, 512 * hidden)) * 2u);
    std::vector<weights::safetensors::WriteTensor> tensors;
    const auto add = [&](const char* name, std::vector<int64_t> shape) {
        std::size_t bytes = 2;
        for (auto dim : shape) bytes *= static_cast<std::size_t>(dim);
        tensors.push_back({name, weights::Storage::bf16, shape, std::span(data).first(bytes)});
    };
    add("fc.weight", {hidden, hidden});
    add("hidden_norm.weight", {hidden});
    add("norm.weight", {hidden});
    add("candidate_selector.hidden_projection.weight", {rank, hidden});
    add("candidate_selector.predecessor_codebook", {vocab, rank});
    add("candidate_selector.successor_codebook", {vocab, rank});
    add("layers.0.input_layernorm.weight", {hidden});
    add("layers.0.post_attention_layernorm.weight", {hidden});
    add("layers.0.self_attn.q_norm.weight", {128});
    add("layers.0.self_attn.k_norm.weight", {128});
    const std::array<float, 2> scales{1.0f, 2.0f};
    const auto dense = [&](const std::string& module, int rows, int cols, bool second = false) {
        const auto key = "layers.0." + module;
        if (kind == CheckpointKind::bf16 || (second && kind == CheckpointKind::mixed)) {
            add((key + ".weight").c_str(), {rows, cols});
            return;
        }
        const int packed = cols / 2 - (kind == CheckpointKind::malformed ? 1 : 0);
        const auto size = static_cast<std::size_t>(rows * packed);
        const auto scale_size = static_cast<std::size_t>(rows * cols / 16);
        const auto index = static_cast<std::size_t>(second && kind == CheckpointKind::split);
        tensors.push_back({key + ".weight", weights::Storage::u8, {rows, packed},
                           std::span(data).first(size)});
        tensors.push_back({key + ".weight_scale", weights::Storage::fp8_e4m3, {rows, cols / 16},
                           std::span(data).first(scale_size)});
        tensors.push_back({key + ".weight_scale_2", weights::Storage::f32, {1},
                           std::as_bytes(std::span(scales).subspan(index, 1))});
    };
    dense("self_attn.q_proj", 256, hidden);
    dense("self_attn.k_proj", 128, hidden, true);
    dense("self_attn.v_proj", 128, hidden);
    dense("self_attn.o_proj", hidden, 256);
    dense("mlp.gate_proj", 512, hidden);
    dense("mlp.up_proj", 512, hidden, true);
    dense("mlp.down_proj", hidden, 512);
    weights::safetensors::write_file(dir.child("model.safetensors"), tensors);
}

void check_rejected_grant(const PlacementInput& in, spec::Placement choice) {
    alignas(256) static constexpr std::byte k_weight[256]{};
    spec::SharedWeights shared{};
    shared.valid_vocab_size = in.target_vocab;
    shared.unembed = in.unembed;
    shared.unembed.data = k_weight;
    shared.embed = shared.unembed;
    spec::Settings settings{};
    settings.weights_path = in.drafter_path;
    settings.weight_format = in.format;
    settings.placement = choice;
    try {
        DFlash2 d(settings, in.facts, false, {}, shared, in.max_ctx_tokens, nullptr);
    } catch (const std::runtime_error& e) {
        SEPPIA_TEST_CHECK(std::string_view(e.what()).find("placement does not match") !=
                           std::string_view::npos);
        return;
    }
    SEPPIA_TEST_CHECK(false);
}

void test_measured_placements() {
    using F = weights::QuantFormat;
    constexpr int k_vocab = 202752;
    constexpr int k_rank = 8;
    test::TempDir dir("dflash2_placements");
    write_placement_checkpoint(dir, k_vocab, k_rank);
    PlacementInput in{};
    in.drafter_path = dir.path();
    in.unembed = {nullptr, nullptr, nullptr, nullptr, k_vocab, 256, 0, F::bf16};
    in.target_vocab = k_vocab;
    in.max_ctx_tokens = 65536;
    in.facts.cc_major = 8;
    in.facts.cc_minor = 6;
    in.facts.sms = 82;
    for (const auto fmt : {F::bf16, F::int8, F::int4}) {
        in.format = fmt;
        const auto all = measure_placements(in);
        SEPPIA_TEST_EQ(all.size(), 6u);
        const auto cb = fmt == F::bf16 ? F::bf16 : F::int8;
        const auto cb_bytes = plan_codebook_layout(k_vocab, k_rank, cb).total_bytes;
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& device = all[i];
            const auto& host = all[i + 3];
            SEPPIA_TEST_EQ(device.compact_tier, 1 - static_cast<int>(i));
            SEPPIA_TEST_EQ(host.compact_tier, device.compact_tier);
            SEPPIA_TEST_CHECK(device.format == fmt && host.format == fmt);
            SEPPIA_TEST_CHECK(device.codebook_format == cb && host.codebook_format == cb);
            SEPPIA_TEST_CHECK(!device.host_codebooks && host.host_codebooks);
            SEPPIA_TEST_EQ(device.device_bytes - host.device_bytes, cb_bytes);
            SEPPIA_TEST_EQ(host.pinned_host_bytes - device.pinned_host_bytes, cb_bytes);
            SEPPIA_TEST_EQ(device.neural_slot_bytes, 4096u * 512u);
            SEPPIA_TEST_EQ(host.neural_slot_bytes, device.neural_slot_bytes);
            SEPPIA_TEST_EQ(host.max_neural_slots, k_max_batch_draft_slots);
            const auto stage = fmt != F::bf16 && i == 2 ? k_vocab * k_rank * 2u : 0u;
            SEPPIA_TEST_EQ(device.load_peak_bytes, device.device_bytes + stage);
            SEPPIA_TEST_EQ(host.load_peak_bytes, host.device_bytes + (stage ? 524288u : 0u));
        }
        for (bool host : {false, true}) {
            in.host_codebooks = host;
            const auto forced = measure_placements(in);
            SEPPIA_TEST_EQ(forced.size(), 3u);
            for (std::size_t i = 0; i < forced.size(); ++i) {
                SEPPIA_TEST_CHECK(forced[i] == all[i + (host ? 3 : 0)]);
            }
        }
        in.host_codebooks.reset();
        in.embed_on_host = true;
        const auto staged = measure_placements(in);
        in.embed_on_host = false;
        in.full_ring_cap = 0;
        const auto uncapped = measure_placements(in);
        in.full_ring_cap = k_min_full_ring_tokens;
        SEPPIA_TEST_EQ(staged.size(), all.size());
        SEPPIA_TEST_EQ(uncapped.size(), all.size());
        for (std::size_t i = 0; i < all.size(); ++i) {
            SEPPIA_TEST_EQ(staged[i].device_bytes - all[i].device_bytes, 128u * 256u * 2u);
            SEPPIA_TEST_EQ(uncapped[i].neural_slot_bytes, 65536u * 512u);
            SEPPIA_TEST_EQ(uncapped[i].device_bytes - all[i].device_bytes,
                           2u * (65536u - 4096u) * 512u);
        }
    }
    const auto cfg = load_config(in.drafter_path);
    for (const int cap : {0, 7, 4096, 4097, 65535}) {
        in.full_ring_cap = cap;
        in.max_ctx_tokens = 65536;
        const auto all = measure_placements(in);
        for (const int ctx : {1, 7, 8, 9, 15, 16, 17, 4095, 4096, 4097, 65536}) {
            in.max_ctx_tokens = ctx;
            const auto measured = measure_placements(in);
            SEPPIA_TEST_EQ(measured.size(), all.size());
            for (std::size_t i = 0; i < all.size(); ++i) {
                SEPPIA_TEST_CHECK(resize_placement(cfg, all[i], ctx) == measured[i]);
                SEPPIA_TEST_CHECK(resize_placement(cfg, measured[i], 65536) == all[i]);
            }
        }
    }
    in.full_ring_cap = k_min_full_ring_tokens;
    const auto original = measure_placements(in).front();
    auto other_gpu = in;
    ++other_gpu.facts.sms;
    check_rejected_grant(other_gpu, original);
    auto stale = original;
    stale.source_id ^= 1u;
    check_rejected_grant(in, stale);
    stale = original;
    --stale.load_peak_bytes;
    check_rejected_grant(in, stale);
    stale = original;
    ++stale.device_bytes;
    check_rejected_grant(in, stale);
    stale = original;
    --stale.pinned_host_bytes;
    check_rejected_grant(in, stale);

    SEPPIA_TEST_THROWS(resize_placement(cfg, original, 0), std::runtime_error);
    SEPPIA_TEST_THROWS(resize_placement(cfg, {}, 1), std::runtime_error);
    stale = original;
    stale.neural_slot_bytes += 1;
    SEPPIA_TEST_THROWS(resize_placement(cfg, stale, 1), std::runtime_error);
    stale = original;
    stale.device_bytes = 2u * stale.neural_slot_bytes - 1u;
    SEPPIA_TEST_THROWS(resize_placement(cfg, stale, 1), std::runtime_error);
    stale = original;
    stale.load_peak_bytes = stale.device_bytes - 1;
    SEPPIA_TEST_THROWS(resize_placement(cfg, stale, 1), std::runtime_error);
    stale = original;
    stale.full_ring_cap = 0;
    stale.load_peak_bytes = SIZE_MAX;
    SEPPIA_TEST_THROWS(resize_placement(cfg, stale, 65536), std::runtime_error);

    alignas(256) static constexpr std::byte k_weight[256]{};
    in.format = F::int8;
    for (const auto fmt : {F::bf16, F::q6_k, F::q8_0, F::int8, F::fp8, F::nvfp4, F::exl3}) {
        in.unembed = {nullptr, nullptr, nullptr, nullptr, k_vocab, 256, 0, fmt};
        if (fmt == F::exl3) {
            in.unembed.exl3_bits = 4;
            in.unembed.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        }
        for (const auto layout : {weights::DenseLayout::row_major, weights::DenseLayout::s8tc_16x32}) {
            if (layout == weights::DenseLayout::s8tc_16x32 && fmt != F::q6_k) continue;
            in.unembed.layout = layout;
            const auto planned = measure_placements(in);
            SEPPIA_TEST_EQ(planned.size(), fmt == F::exl3 ? 2u : 6u);
            if (fmt == F::exl3) {
                in.max_tokens = 128;
                SEPPIA_TEST_CHECK(measure_placements(in) == planned);
                in.max_tokens = 0;
            }
            if (layout == weights::DenseLayout::s8tc_16x32) {
                auto full = in;
                full.vocab_override = full.target_vocab;
                const auto full_choices = measure_placements(full);
                SEPPIA_TEST_EQ(full_choices.size(), 2u);
                SEPPIA_TEST_EQ(planned[2].device_bytes, full_choices[0].device_bytes);
                SEPPIA_TEST_EQ(planned[5].device_bytes, full_choices[1].device_bytes);
            }
            in.unembed.data = k_weight;
            if (weights::format_spec(fmt).needs_scales) in.unembed.scales = k_weight;
            SEPPIA_TEST_CHECK(measure_placements(in) == planned);
            in.unembed.data = in.unembed.scales = nullptr;
        }
    }
    in.unembed = {nullptr, nullptr, nullptr, nullptr, k_vocab, 256, 0, F::bf16};
    in.vocab_override = 32768;
    const auto fixed = measure_placements(in);
    SEPPIA_TEST_EQ(fixed.size(), 2u);
    SEPPIA_TEST_EQ(fixed.front().compact_tier, -1);
    in.format = F::fp8;
    SEPPIA_TEST_CHECK(measure_placements(in).empty());
    in.format = F::int4;
    in.vocab_override = 0;
    test::TempDir small("dflash2_placement_small");
    write_placement_checkpoint(small, 512, 128);
    in.drafter_path = small.path();
    in.unembed.rows = in.target_vocab = 512;
    const auto small_choices = measure_placements(in);
    SEPPIA_TEST_EQ(small_choices.size(), 2u);
    SEPPIA_TEST_CHECK(small_choices.front().codebook_format == F::int4);
    in.unembed.cols = 192;
    SEPPIA_TEST_THROWS(measure_placements(in), std::runtime_error);
    test::TempDir odd("dflash2_unaligned");
    write_placement_checkpoint(odd, 512, 128, 192);
    in.drafter_path = odd.path();
    SEPPIA_TEST_CHECK(measure_placements(in).empty());
    in.format = F::int8;
    SEPPIA_TEST_EQ(measure_placements(in).size(), 2u);
    in.unembed.cols = 256;
    for (const auto kind : {CheckpointKind::packed, CheckpointKind::split, CheckpointKind::mixed,
                            CheckpointKind::malformed}) {
        test::TempDir nv("dflash2_placement_nvfp4");
        write_placement_checkpoint(nv, 512, 128, 256, kind);
        in.drafter_path = nv.path();
        if (kind == CheckpointKind::malformed) {
            SEPPIA_TEST_THROWS(measure_placements(in), std::runtime_error);
            continue;
        }
        for (const auto cc : {86, 89, 90, 120}) {
            in.facts.cc_major = cc / 10;
            in.facts.cc_minor = cc % 10;
            in.facts.has_fp8 = cc >= 89;
            const auto choices = measure_placements(in);
            SEPPIA_TEST_EQ(choices.size(), 4u);
            for (std::size_t i = 0; i < choices.size(); ++i) {
                SEPPIA_TEST_CHECK(choices[i].codebook_format == (i % 2 ? F::int8 : F::bf16));
                SEPPIA_TEST_EQ(choices[i].host_codebooks, i >= 2u);
                SEPPIA_TEST_CHECK(choices[i].load_peak_bytes >= choices[i].device_bytes);
            }
        }
    }
    in.drafter_path = small.path();
    in.max_ctx_tokens = 0;
    SEPPIA_TEST_THROWS(measure_placements(in), std::runtime_error);
}

void test_codebook_placement_boundaries() {
    using F = weights::QuantFormat;
    const auto align = [](std::size_t n, std::size_t size = 256) {
        return ((n + size - 1) / size) * size;
    };
    for (const int vocab : {16383, 16384, 16385}) {
        for (const int rank : {127, 128, 129}) {
            test::TempDir dir("dflash2_codebook_edges");
            write_placement_checkpoint(dir, vocab, rank);
            PlacementInput in{};
            in.drafter_path = dir.path();
            in.unembed = {nullptr, nullptr, nullptr, nullptr, vocab, 256, 0, F::bf16};
            in.max_ctx_tokens = 4096;
            in.facts.cc_major = 8;
            in.facts.cc_minor = 6;
            in.facts.sms = 82;
            const auto rows = static_cast<std::size_t>(vocab);
            const auto cols = static_cast<std::size_t>(rank);
            const auto chunk = static_cast<std::size_t>(std::min(vocab, 16384));
            for (const auto fmt : {F::bf16, F::int8, F::int4}) {
                in.format = fmt;
                const auto all = measure_placements(in);
                SEPPIA_TEST_EQ(all.size(), 2u);
                const auto& device = all.front();
                const auto& host = all.back();
                const auto cb_fmt = fmt == F::int4 && rank != 128 ? F::int8 : fmt;
                SEPPIA_TEST_CHECK(device.codebook_format == cb_fmt && host.codebook_format == cb_fmt);
                const auto data_row = cb_fmt == F::bf16 ? cols * 2 : cb_fmt == F::int4 ? cols / 2 : cols;
                const auto scale_row = cb_fmt == F::bf16 ? 0u : cb_fmt == F::int4 ? 2u : 4u;
                const auto cb = 2u * (align(rows * data_row) + align(rows * scale_row));
                SEPPIA_TEST_EQ(device.device_bytes - host.device_bytes, cb);
                SEPPIA_TEST_EQ(host.pinned_host_bytes - device.pinned_host_bytes,
                               align(cb, os::page_size_bytes()));
                const auto stage = align(chunk * cols * 2u) + align(chunk * data_row) +
                                   align(chunk * scale_row);
                SEPPIA_TEST_EQ(device.load_peak_bytes - device.device_bytes,
                               fmt == F::bf16 ? 0u : rows * cols * 2u);
                SEPPIA_TEST_EQ(host.load_peak_bytes - host.device_bytes, fmt == F::bf16 ? 0u : stage);
            }
        }
    }
}

void test_nn_ctx_measure_sizing() {
    const auto* aligned_ptr = reinterpret_cast<const void*>(std::uintptr_t{0x1000});
    const auto* unaligned_ptr = reinterpret_cast<const void*>(std::uintptr_t{0x1002});
    auto make_unembed = [&](int rows, int cols,
                            weights::QuantFormat fmt = weights::QuantFormat::bf16,
                            const void* ptr = nullptr) {
        return weights::Dense{ptr, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    };

    auto make_test_weights = [&](const Config& c, weights::QuantFormat fmt) {
        const int hidden = c.hidden_size;
        const int q_dim = c.q_dim();
        const int kv_dim = c.kv_dim();
        const int conv_proj = c.conv_proj_out();
        const bool use_int4_g32_heavy =
            fmt != weights::QuantFormat::bf16 &&
            seppia::kernels::dense::is_native_format(fmt) && (hidden % 128) == 0 &&
            (q_dim % 128) == 0 && (c.intermediate_size % 128) == 0;
        const weights::QuantFormat heavy_fmt =
            use_int4_g32_heavy ? weights::QuantFormat::int4 : fmt;
        const int heavy_grp = use_int4_g32_heavy ? 32 : 128;
        auto mk = [&](int r, int k, weights::QuantFormat f, int g = 128) {
            nn::Linear lin{};
            lin.w = weights::Dense{nullptr, nullptr, nullptr, nullptr, r, k,
                                   f == weights::QuantFormat::int4 ? g : 0, f};
            lin.chunk_rows = k_ctx_chunk_rows;
            lin.blas_workspace_bytes = std::size_t{4} << 20;
            return lin;
        };
        WeightSet ws{};
        ws.fc = mk(hidden, c.num_taps() * hidden, fmt);
        ws.hidden_norm = {nullptr, c.rms_norm_eps};
        ws.final_norm = {nullptr, c.rms_norm_eps};
        ws.selector_proj = mk(c.selector_rank, hidden, fmt);
        ws.layers.resize(static_cast<std::size_t>(c.num_layers));
        for (int l = 0; l < c.num_layers; ++l) {
            LayerWeights& ly = ws.layers[static_cast<std::size_t>(l)];
            ly.input_norm = {nullptr, c.rms_norm_eps};
            ly.post_attn_norm = {nullptr, c.rms_norm_eps};
            ly.q_norm = {nullptr, c.rms_norm_eps};
            ly.k_norm = {nullptr, c.rms_norm_eps};
            ly.qkv_proj = mk(q_dim + 2 * kv_dim, hidden, fmt);
            ly.kv_proj = mk(2 * kv_dim, hidden, fmt);
            ly.o_proj = mk(hidden, q_dim, heavy_fmt, heavy_grp);
            ly.mlp.fc1 = mk(2 * c.intermediate_size, hidden, heavy_fmt, heavy_grp);
            ly.mlp.fc2 = mk(hidden, c.intermediate_size, heavy_fmt, heavy_grp);
            ly.mlp.act = Activation::swiglu;
            ly.mlp.chunk_rows = k_ctx_chunk_rows;
            if (c.conv_kernel_size > 0) {
                ly.attn_conv_proj = mk(conv_proj, hidden, fmt);
                ly.mlp_conv_proj = mk(conv_proj, hidden, fmt);
            }
        }
        return ws;
    };

    auto run_measure = [&](const Config& c, weights::QuantFormat fmt, const weights::Dense& unembed,
                           bool compact_q4 = false) {
        const WeightSet ws = make_test_weights(c, fmt);
        PlacementInput pin{};
        pin.unembed = unembed;
        pin.format = fmt;
        pin.target_vocab = unembed.rows;
        ShortlistTierPlan plan = plan_shortlist_tiers(
            unembed.rows, c.selector_top_k, c.hidden_size, 0,
            unembed.format == weights::QuantFormat::exl3 ? ShortlistMode::strips
                                                         : ShortlistMode::compact_q4);
        CompactQ4 cq{};
        if (compact_q4 && spec::dflash2::kernels::supports_compact_q4_head(unembed)) {
            cq.tier = plan.count - 1;
        }
        return measure_scratch(c, ws, pin, plan, cq);
    };

    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    const weights::Dense ink_unembed = make_unembed(200064, cfg.hidden_size);
    const Scratch sc_bf16 = run_measure(cfg, weights::QuantFormat::bf16, ink_unembed);
    const Scratch sc_int8 = run_measure(cfg, weights::QuantFormat::int8, ink_unembed);
    const Scratch sc_int4 = run_measure(cfg, weights::QuantFormat::int4, ink_unembed);

    SEPPIA_TEST_CHECK(sc_bf16.draft > (256u << 10) && sc_bf16.draft < (64u << 20));
    SEPPIA_TEST_CHECK(sc_int8.draft > (256u << 10) && sc_int8.draft < (64u << 20));
    SEPPIA_TEST_CHECK(sc_int4.draft > (256u << 10) && sc_int4.draft < (64u << 20));
    SEPPIA_TEST_CHECK(sc_int4.commit > (1u << 20) && sc_int4.commit < (128u << 20));
    SEPPIA_TEST_CHECK(sc_bf16.commit > (4u << 20) && sc_bf16.commit < (64u << 20));
    SEPPIA_TEST_CHECK(sc_int8.commit >= sc_bf16.commit && sc_int8.commit < (128u << 20));
    SEPPIA_TEST_EQ(sc_bf16.draft % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(sc_int8.commit % 256u, std::size_t{0});

    for (weights::QuantFormat fmt : {weights::QuantFormat::bf16, weights::QuantFormat::fp8,
                                     weights::QuantFormat::int8}) {
        const weights::Dense w_o{nullptr, nullptr, nullptr, nullptr, 2304, 4096, 0, fmt};
        const weights::Dense w_d{nullptr, nullptr, nullptr, nullptr, 2304, 6912, 0, fmt};
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_o, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_d, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 32, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_o, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_h, 33, 16));
    }
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(200064),
                   seppia::kernels::dense::k_gemv_topk_max_blocks);
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(100), 2);

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    const Scratch q4_sc_bf16 =
        run_measure(q4_cfg, weights::QuantFormat::bf16, make_unembed(248320, q4_cfg.hidden_size));
    const Scratch q4_sc_q6k = run_measure(
        q4_cfg, weights::QuantFormat::bf16,
        make_unembed(248320, q4_cfg.hidden_size, weights::QuantFormat::q6_k, aligned_ptr));
    const Scratch q4_sc_int8 =
        run_measure(q4_cfg, weights::QuantFormat::int8, make_unembed(248320, q4_cfg.hidden_size));
    SEPPIA_TEST_CHECK(q4_sc_bf16.draft > (256u << 10) && q4_sc_bf16.draft < (64u << 20));
    SEPPIA_TEST_CHECK(q4_sc_q6k.draft > (256u << 10) && q4_sc_q6k.draft < (64u << 20));
    SEPPIA_TEST_CHECK(q4_sc_bf16.commit > (4u << 20) && q4_sc_bf16.commit < (64u << 20));
    SEPPIA_TEST_CHECK(q4_sc_int8.commit >= q4_sc_bf16.commit && q4_sc_int8.commit < (128u << 20));

    for (weights::QuantFormat fmt : {weights::QuantFormat::bf16, weights::QuantFormat::fp8,
                                     weights::QuantFormat::int8}) {
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
    }
    const weights::Dense w_q6k{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0,
                               weights::QuantFormat::q6_k};
    SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 64, 16));
    SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 65, 16));
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_q6k, 7));
    const weights::Dense w_i4{nullptr, nullptr, nullptr, nullptr, 2048, 10240, 128,
                              weights::QuantFormat::int4};
    SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_int4_gemv(w_i4, 8));
    SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_int4_gemv(w_i4, 32));
    SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_int4_gemv(w_i4, 64));
    SEPPIA_TEST_CHECK(
        spec::dflash2::kernels::supports_int4_gemv(w_i4, spec::dflash2::k_max_batch_draft_rows));
    SEPPIA_TEST_CHECK(
        !spec::dflash2::kernels::supports_int4_gemv(w_i4, spec::dflash2::k_max_batch_draft_rows + 1));
    const weights::Dense w_fc1_g128{nullptr, nullptr, nullptr, nullptr, 13824, 2304, 128,
                                    weights::QuantFormat::int4};
    const weights::Dense w_fc1_g32{nullptr, nullptr, nullptr, nullptr, 12288, 2048, 32,
                                   weights::QuantFormat::int4};
    const weights::Dense w_fc1_odd{nullptr, nullptr, nullptr, nullptr, 1025, 2048, 128,
                                   weights::QuantFormat::int4};
    SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_g128, 7));
    SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_g32, 32));
    SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_odd, 7));

    const auto* dummy_map = reinterpret_cast<const int32_t*>(std::uintptr_t{0x2000});
    for (int cols : {2048, 2304, 3072}) {
        for (weights::QuantFormat fmt :
             {weights::QuantFormat::bf16, weights::QuantFormat::fp8, weights::QuantFormat::int8,
              weights::QuantFormat::q8_0, weights::QuantFormat::q4_k, weights::QuantFormat::q6_k,
              weights::QuantFormat::nvfp4}) {
            const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, cols, 0, fmt};
            SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_compact_q4_head(w_h));
            SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q4_lm_head_topk(w_h, 1, 16));
            SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q4_lm_head_topk(w_h, 7, 16));
            SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q4_lm_head_topk(w_h, 7, 32));
            SEPPIA_TEST_CHECK(
                spec::dflash2::kernels::supports_q4_lm_head_topk(w_h, spec::dflash2::k_max_batch_draft_rows, 32));
            SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_q4_lm_head_topk(w_h, 0, 16));
            SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_q4_lm_head_topk(
                w_h, spec::dflash2::k_max_batch_draft_rows + 1, 16));
            SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_q4_lm_head_topk(w_h, 7, 33));
            weights::Dense w_mapped = w_h;
            w_mapped.row_map = dummy_map;
            SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_compact_q4_head(w_mapped));
            SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q4_lm_head_topk(w_mapped, 7, 32));
        }
    }
    for (weights::QuantFormat fmt : {weights::QuantFormat::bf16, weights::QuantFormat::fp8,
                                     weights::QuantFormat::int8}) {
        const weights::Dense w_3072{nullptr, nullptr, nullptr, nullptr, 262144, 3072, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_3072, 7, 32));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_3072, 15, 32));
    }
    for (weights::QuantFormat fmt :
         {weights::QuantFormat::q8_0, weights::QuantFormat::q4_k, weights::QuantFormat::q6_k}) {
        weights::Dense w_s8{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        w_s8.layout = weights::DenseLayout::s8tc_16x32;
        SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_compact_q4_head(w_s8));
        SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q4_lm_head_topk(w_s8, 7, 16));
    }
    const weights::Dense w_bad_cols{nullptr, nullptr, nullptr, nullptr, 200064, 2032, 0,
                                    weights::QuantFormat::bf16};
    SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_compact_q4_head(w_bad_cols));
    const weights::Dense w_bad_kquant{nullptr, nullptr, nullptr, nullptr, 200064, 224, 0,
                                      weights::QuantFormat::q6_k};
    SEPPIA_TEST_CHECK(!spec::dflash2::kernels::supports_compact_q4_head(w_bad_kquant));

    const Scratch ink_q4_sc = run_measure(cfg, weights::QuantFormat::bf16, ink_unembed, true);
    SEPPIA_TEST_CHECK(ink_q4_sc.draft > (256u << 10) && ink_q4_sc.draft < (64u << 20));

    constexpr std::size_t k_max_draft_ws = std::size_t{64} << 20;
    for (weights::QuantFormat fmt :
         {weights::QuantFormat::bf16, weights::QuantFormat::fp8, weights::QuantFormat::int8,
          weights::QuantFormat::q8_0, weights::QuantFormat::q4_k, weights::QuantFormat::q5_k,
          weights::QuantFormat::q6_k, weights::QuantFormat::nvfp4, weights::QuantFormat::mxfp8,
          weights::QuantFormat::mxfp8_block32, weights::QuantFormat::fp8_block}) {
        weights::Dense w = make_unembed(248320, 2048, fmt, aligned_ptr);
        if (fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::int8 ||
            fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::mxfp8 ||
            fmt == weights::QuantFormat::mxfp8_block32 || fmt == weights::QuantFormat::fp8_block) {
            w.scales = aligned_ptr;
        }
        const Scratch sc = run_measure(q4_cfg, weights::QuantFormat::int8, w, true);
        SEPPIA_TEST_CHECK(sc.draft < k_max_draft_ws);
        SEPPIA_TEST_CHECK(sc.commit < (128u << 20));
    }

    weights::Dense exl3_unaligned{};
    exl3_unaligned.data = aligned_ptr;
    exl3_unaligned.rows = 201024;
    exl3_unaligned.cols = 2304;
    exl3_unaligned.format = weights::QuantFormat::exl3;
    exl3_unaligned.exl3_bits = 4;
    exl3_unaligned.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    Config exl3_cfg = cfg;
    exl3_cfg.vocab_size = 201024;
    exl3_cfg.valid_vocab_size = 201024;
    const Scratch exl3_sc = run_measure(exl3_cfg, weights::QuantFormat::int8, exl3_unaligned);
    SEPPIA_TEST_CHECK(exl3_sc.draft < k_max_draft_ws);
    (void)unaligned_ptr;
}
#endif

void test_shared_weights_vocab_and_anchor_validation() {
    const Config cfg = parse_config_json(k_qwen4_dflash2_json);
    alignas(16) std::byte dummy_buf[16]{};

    spec::SharedWeights sw{};
    sw.embed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, cfg.vocab_size, cfg.hidden_size,
                              0, weights::QuantFormat::bf16};
    sw.unembed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, cfg.vocab_size,
                                cfg.hidden_size, 0, weights::QuantFormat::bf16};
    validate_shared_weights(cfg, sw);

    spec::SharedWeights smaller_unembed = sw;
    smaller_unembed.unembed.rows = cfg.vocab_size - 128;
    validate_shared_weights(cfg, smaller_unembed);

    spec::SharedWeights oversized_unembed = sw;
    oversized_unembed.unembed.rows = cfg.vocab_size + 1;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, oversized_unembed), std::runtime_error);

    spec::SharedWeights tiny_embed = sw;
    tiny_embed.embed.rows = cfg.mask_token_id;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, tiny_embed), std::runtime_error);

    spec::SharedWeights wrong_hidden = sw;
    wrong_hidden.unembed.cols = cfg.hidden_size / 2;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, wrong_hidden), std::runtime_error);

    spec::SharedWeights null_embed = sw;
    null_embed.embed.data = nullptr;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, null_embed), std::runtime_error);

    spec::SharedWeights uva_quant_embed = sw;
    uva_quant_embed.embed.format = weights::QuantFormat::q4_k;
    uva_quant_embed.embed_on_host = false;
    validate_shared_weights(cfg, uva_quant_embed);

    spec::SharedWeights pinned_quant_embed = uva_quant_embed;
    pinned_quant_embed.embed_on_host = true;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, pinned_quant_embed), std::runtime_error);

    constexpr int k_vocab = 248320;
    for (int32_t valid_tok : {0, 1, k_vocab / 2, k_vocab - 1}) {
        spec::validate_sampled_token(valid_tok, k_vocab);
    }
    const std::array<int32_t, 5> bad_toks{
        -1, std::numeric_limits<int32_t>::min(), k_vocab, k_vocab + 1,
        std::numeric_limits<int32_t>::max()};
    for (int32_t bad_tok : bad_toks) {
        bool caught = false;
        try {
            spec::validate_sampled_token(bad_tok, k_vocab);
        } catch (const std::runtime_error& e) {
            caught = (std::string_view(e.what()) == "invalid_logits");
        }
        SEPPIA_TEST_CHECK(caught);

        const std::array<int32_t, 3> seq{42, bad_tok, 7};
        SEPPIA_TEST_THROWS(spec::validate_sampled_tokens(seq, k_vocab), std::runtime_error);
    }
}

void test_weight_layout_modelopt_nvfp4() {
    test::TempDir tmp("dflash2_modelopt_nvfp4");
    const std::vector<std::byte> packed(32 * 16, std::byte{0x12});
    const std::vector<std::byte> bad_bf16(32 * 16 * 2, std::byte{0x12});
    const std::vector<std::byte> scale(32 * 2, std::byte{0x38});

    auto f32_bytes = [](float v) {
        std::vector<std::byte> b(sizeof(float));
        std::memcpy(b.data(), &v, sizeof(float));
        return b;
    };
    auto bf16_bytes = [](float v) {
        const uint16_t h = f32_to_bf16(v);
        std::vector<std::byte> b(sizeof(uint16_t));
        std::memcpy(b.data(), &h, sizeof(uint16_t));
        return b;
    };

    const std::vector<std::byte> s2_f32 = f32_bytes(0.00025f);
    const std::vector<std::byte> s2_bf16 = bf16_bytes(0.5f);
    const std::vector<std::byte> s2_nan = f32_bytes(std::numeric_limits<float>::quiet_NaN());
    const std::vector<std::byte> vec2_f32(2 * sizeof(float), std::byte{0});

    const std::array<weights::safetensors::WriteTensor, 12> tensors{{
        {"fc.weight", weights::Storage::u8, {32, 16}, packed},
        {"fc.weight_scale", weights::Storage::fp8_e4m3, {32, 2}, scale},
        {"fc.weight_scale_2", weights::Storage::f32, {}, s2_f32},
        {"fc.input_scale", weights::Storage::f32, {1}, s2_f32},
        {"layers.0.self_attn.q_proj.weight", weights::Storage::u8, {32, 16}, packed},
        {"layers.0.self_attn.q_proj.weight_scale", weights::Storage::fp8_e4m3, {32, 2}, scale},
        {"layers.0.self_attn.q_proj.weight_scale_2", weights::Storage::bf16, {1}, s2_bf16},
        {"bad.weight", weights::Storage::bf16, {32, 16}, bad_bf16},
        {"bad.weight_scale", weights::Storage::fp8_e4m3, {32, 2}, scale},
        {"bad.weight_scale_2", weights::Storage::f32, {}, s2_f32},
        {"nan_scalar", weights::Storage::f32, {}, s2_nan},
        {"vec2_scalar", weights::Storage::f32, {2}, vec2_f32},
    }};
    weights::safetensors::write_file(tmp.child("model.safetensors"), tensors);

    const weights::checkpoint::Bundle bundle(tmp.path());
    const auto fc = weights::probe_modelopt_nvfp4(bundle, "fc");
    SEPPIA_TEST_CHECK(fc.has_value());
    SEPPIA_TEST_EQ(fc->weight, std::string("fc.weight"));
    SEPPIA_TEST_EQ(fc->weight_scale, std::string("fc.weight_scale"));
    SEPPIA_TEST_EQ(fc->weight_global_scale, std::string("fc.weight_scale_2"));
    SEPPIA_TEST_EQ(fc->input_scale, std::string("fc.input_scale"));
    SEPPIA_TEST_NEAR(weights::read_scalar_f32(bundle, fc->weight_global_scale), 0.00025, 1e-7);
    SEPPIA_TEST_NEAR(weights::read_scalar_f32(bundle, fc->input_scale), 0.00025, 1e-7);

    const auto q = weights::probe_modelopt_nvfp4(bundle, "layers.0.self_attn.q_proj.");
    SEPPIA_TEST_CHECK(q.has_value());
    SEPPIA_TEST_CHECK(q->input_scale.empty());
    SEPPIA_TEST_NEAR(weights::read_scalar_f32(bundle, q->weight_global_scale), 0.5, 1e-3);

    SEPPIA_TEST_CHECK(!weights::probe_modelopt_nvfp4(bundle, "").has_value());
    SEPPIA_TEST_CHECK(!weights::probe_modelopt_nvfp4(bundle, "bad").has_value());
    SEPPIA_TEST_CHECK(!weights::probe_modelopt_nvfp4(bundle, "missing").has_value());
    SEPPIA_TEST_THROWS(weights::read_scalar_f32(bundle, "nan_scalar"), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::read_scalar_f32(bundle, "vec2_scalar"), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::read_scalar_f32(bundle, "fc.weight"), std::runtime_error);
}

std::filesystem::path write_synthetic_dflash_gguf(const test::TempDir& tmp,
                                                  std::string_view rel_name,
                                                  std::string_view arch,
                                                  std::span<const int32_t> target_layers) {
    const std::filesystem::path out = tmp.child(rel_name);
    test::GgufWriter w;
    w.header(0, 17);
    w.kv_str("general.architecture", arch);
    w.kv_u32("dflash.block_count", 5);
    w.kv_u32("dflash.embedding_length", 6656);
    w.kv_u32("dflash.feed_forward_length", 19968);
    w.kv_u32("dflash.attention.head_count", 32);
    w.kv_u32("dflash.attention.head_count_kv", 8);
    w.kv_u32("dflash.attention.key_length", 128);
    w.kv_u32("dflash.attention.sliding_window", 2048);
    w.kv_bool("dflash.attention.causal", false);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("dflash.rope.freq_base", 500000.0f);
    w.kv_u32("dflash.block_size", 16);
    w.kv_u32("dflash.conv_kernel_size", 2);
    w.kv_u32("dflash.conv_group_size", 16);
    w.kv_u32("dflash.selector_rank", 256);
    w.kv_u32("dflash.selector_top_k", 16);
    w.kv_i32_array("dflash.target_layers", target_layers);
    w.emit_tensors();
    w.write_to(out);
    return out;
}

std::filesystem::path write_full_dflash_gguf(const test::TempDir& tmp, std::string_view rel_name,
                                             std::span<const int32_t> target_layers) {
    const std::filesystem::path out = tmp.child(rel_name);
    test::GgufWriter w;
    w.header(0, 19);
    w.kv_str("general.architecture", "dflash");
    w.kv_u32("dflash.block_count", 5);
    w.kv_u32("dflash.embedding_length", 6656);
    w.kv_u32("dflash.feed_forward_length", 19968);
    w.kv_u32("dflash.attention.head_count", 32);
    w.kv_u32("dflash.attention.head_count_kv", 8);
    w.kv_u32("dflash.attention.key_length", 128);
    w.kv_u32("dflash.attention.sliding_window", 2048);
    w.kv_bool("dflash.attention.causal", false);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("dflash.rope.freq_base", 500000.0f);
    w.kv_u32("dflash.block_size", 16);
    w.kv_u32("dflash.conv_kernel_size", 2);
    w.kv_u32("dflash.conv_group_size", 16);
    w.kv_u32("dflash.selector_rank", 256);
    w.kv_u32("dflash.selector_top_k", 16);
    w.kv_u32("dflash.vocab_size", 202048);
    w.kv_u32("tokenizer.ggml.mask_token_id", 201818);
    w.kv_i32_array("dflash.target_layers", target_layers);
    w.emit_tensors();
    w.write_to(out);
    return out;
}

void test_gguf_dflash2_config_and_discovery() {
    test::TempDir tmp("dflash2_gguf");
    const std::array<int32_t, 5> good_layers{2, 14, 26, 38, 50};
    const std::array<int32_t, 5> zero_layers{0, 14, 26, 38, 50};
    const std::filesystem::path model_gguf =
        write_synthetic_dflash_gguf(tmp, "MyDense-30B-Q4_K.gguf", "llama", good_layers);
    const std::filesystem::path draft_gguf =
        write_full_dflash_gguf(tmp, "dflash-MyDense-30B-Q4_K.gguf", good_layers);
    const std::filesystem::path bad_zero_gguf =
        write_full_dflash_gguf(tmp, "bad-zero-layer.gguf", zero_layers);

    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(model_gguf));
    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(draft_gguf));
    const auto meta = weights::checkpoint::try_read_meta(draft_gguf);
    SEPPIA_TEST_CHECK(meta.has_value() && std::holds_alternative<weights::checkpoint::GgufMeta>(*meta) &&
                      std::get<weights::checkpoint::GgufMeta>(*meta).path == draft_gguf);

    const Config cfg = load_config(draft_gguf);
    SEPPIA_TEST_EQ(cfg.hidden_size, 6656);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 19968);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 202048);
    SEPPIA_TEST_EQ(cfg.mask_token_id, 201818);
    SEPPIA_TEST_EQ(cfg.block_size, 16);
    SEPPIA_TEST_EQ(cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(cfg.selector_top_k, 16);
    SEPPIA_TEST_EQ(cfg.num_taps(), 5);
    SEPPIA_TEST_EQ(cfg.target_layer_ids[0], 1);
    SEPPIA_TEST_EQ(cfg.target_layer_ids[1], 13);
    SEPPIA_TEST_EQ(cfg.target_layer_ids[2], 25);
    SEPPIA_TEST_EQ(cfg.target_layer_ids[3], 37);
    SEPPIA_TEST_EQ(cfg.target_layer_ids[4], 49);

    SEPPIA_TEST_THROWS(load_config(bad_zero_gguf), std::runtime_error);

    const auto discovered_gguf = discover_checkpoint(model_gguf);
    SEPPIA_TEST_CHECK(discovered_gguf.has_value());
    SEPPIA_TEST_EQ(discovered_gguf->filename().string(),
                   std::string("dflash-MyDense-30B-Q4_K.gguf"));

    const std::filesystem::path assistant_model = tmp.child("DenseModel-NVFP4");
    const std::filesystem::path assistant_df = tmp.child("DenseModel-NVFP4-assistant");
    test::write_text_file(assistant_model / "config.json", R"({"architectures":["DenseLM"]})");
    test::write_text_file(assistant_df / "config.json", k_qwen4_dflash2_json);
    const auto discovered_asst = discover_checkpoint(assistant_model);
    SEPPIA_TEST_CHECK(discovered_asst.has_value());
    SEPPIA_TEST_EQ(discovered_asst->filename().string(), std::string("DenseModel-NVFP4-assistant"));
}

void test_ring_slot_layout() {
    Config cfg = parse_config_json(k_mixed_ring_dflash2_json);
    constexpr auto fmt = weights::QuantFormat::int8;
    constexpr int k_max = std::numeric_limits<int>::max();
    const auto probe = [&](int ctx, int cap) {
        return estimate_dflash2_runtime_footprint(cfg, fmt, ShortlistMode::full, 0, 0, ctx, cap);
    };
    std::array<int, 5> slots{};
    std::array<RingOffsets, 5> offsets{};
    SEPPIA_TEST_THROWS(cfg.total_kv_ring_bytes(8192, 0, slots), std::runtime_error);
    SEPPIA_TEST_THROWS(cfg.total_kv_ring_bytes(8192, 0, std::span(slots).first(4),
                                              std::span(offsets).first(4)), std::runtime_error);
    const auto check_shape = [&](std::size_t row, std::size_t weight_bytes, std::size_t base,
                                 int ctx, int cap) {
        const int count = std::max(cfg.block_size, cap && cap < ctx ? cap : ctx);
        const auto bytes = cfg.total_kv_ring_bytes(ctx, cap, slots, offsets);
        std::size_t end = 0;
        int max_slots = cfg.block_size;
        for (std::size_t l = 0; l < slots.size(); ++l) {
            const int n = cfg.layer_is_sliding[l] ? cfg.sliding_window : count;
            const auto plane = static_cast<std::size_t>(n) * row;
            SEPPIA_TEST_EQ(slots[l], n);
            SEPPIA_TEST_EQ(offsets[l].k, end);
            SEPPIA_TEST_EQ(offsets[l].v, end + plane);
            end += 2u * plane;
            max_slots = std::max(max_slots, n);
        }
        const auto rf = probe(ctx, cap);
        SEPPIA_TEST_EQ(cfg.effective_ring_slots(ctx, cap), max_slots);
        SEPPIA_TEST_EQ(bytes, end);
        SEPPIA_TEST_EQ(rf.neural_slot_bytes, end);
        SEPPIA_TEST_EQ(rf.max_neural_slots, k_max_batch_draft_slots);
        SEPPIA_TEST_EQ(rf.bytes, base + 2u * end);
        const spec::Placement choice{.full_ring_cap = cap,
                                      .device_bytes = base + 2u * end,
                                      .load_peak_bytes = base + 2u * end + 37u,
                                      .pinned_host_bytes = 19,
                                      .neural_slot_bytes = end,
                                      .max_neural_slots = k_max_batch_draft_slots,
                                      .source_id = 2026};
        const auto resized = resize_placement(cfg, choice, 1);
        SEPPIA_TEST_EQ(resized.device_bytes, base + 2u * resized.neural_slot_bytes);
        SEPPIA_TEST_EQ(resized.load_peak_bytes, resized.device_bytes + 37u);
        SEPPIA_TEST_CHECK(resize_placement(cfg, resized, ctx) == choice);
        SEPPIA_TEST_EQ(estimate_dflash2_vram_bytes(cfg, fmt, ctx, false, cap), weight_bytes + 2u * end);
    };
    std::size_t cases = 0;
    for (int dim : {64, 128}) {
        cfg.head_dim = dim;
        for (int heads : {1, 2, 4, 8}) {
            cfg.num_kv_heads = heads;
            const auto row = static_cast<std::size_t>(dim * heads) * 2u;
            const auto weight_bytes = estimate_dflash2_vram_bytes(cfg, fmt, 0, false);
            for (int block : {2, 8, 16}) {
                cfg.block_size = block;
                cfg.layer_is_sliding.assign(5, 0u);
                const auto base = probe(1, 0).bytes - 20u * row * static_cast<std::size_t>(block);
                for (unsigned mask = 0; mask < 32; ++mask) {
                    std::size_t full = 0;
                    for (std::size_t l = 0; l < slots.size(); ++l) {
                        cfg.layer_is_sliding[l] = static_cast<uint8_t>((mask >> l) & 1u);
                        if (!cfg.layer_is_sliding[l]) ++full;
                    }
                    SEPPIA_TEST_EQ(cfg.full_attention_ring_bytes_per_token(), 4u * row * full);
                    for (int window : {1, 17, 2048, 4096, 8193}) {
                        cfg.sliding_window = window;
                        for (int ctx : {1, 7, 8, 15, 16, 17, 4095, 4096, 4097, 65536, k_max}) {
                            for (int cap : {0, 1, 7, 4095, 4096, 4097, k_max}) {
                                check_shape(row, weight_bytes, base, ctx, cap);
                                ++cases;
                            }
                        }
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(cases, 295680u);
    cfg.layer_is_sliding.assign(5, 0u);
    cfg.num_kv_heads = cfg.num_attention_heads = 1 << 22;
    SEPPIA_TEST_THROWS(cfg.total_kv_ring_bytes(k_max), std::runtime_error);
    cfg.num_layers = 3;
    SEPPIA_TEST_THROWS(probe(k_max, 0), std::runtime_error);
    cfg.num_layers = 5;
    cfg.num_kv_heads = cfg.num_attention_heads = k_max;
    SEPPIA_TEST_THROWS(cfg.validate(), std::runtime_error);
    SEPPIA_TEST_THROWS(cfg.total_kv_ring_bytes(1), std::runtime_error);
}

void test_external_ring_cap() {
    constexpr std::size_t k_row = 8192;
    constexpr int k_ctx = 16384;
    for (std::size_t tokens : {0u, 1u, 4095u, 4096u, 5119u, 5120u, 16383u, 16384u, 16385u}) {
        const auto free = 4u * tokens * k_row;
        for (auto bytes : {free ? free - 1 : 0, free, free + 1}) {
            const auto fit = bytes / (4u * k_row);
            const int cap = fit >= k_ctx ? 0 : std::max(4096, static_cast<int>(fit / 1024) * 1024);
            SEPPIA_TEST_EQ(default_full_ring_cap(bytes, k_row, k_ctx), cap);
        }
    }
    test::TempDir tmp("dflash2_ring_probe");
    test::write_text_file(tmp.child("config.json"), k_mixed_ring_dflash2_json);
    mem::Profile profile{};
    profile.precision.draft = weights::QuantFormat::int8;
    for (int ctx : {0, 1, 15, 16, 17, 2048, 4095, 4096, 4097, 1048576}) {
        profile.ctx.tokens = ctx;
        const auto rf = models::probe_external_drafter_footprint(
            tmp.path(), profile, 0, false, 0, nullptr, std::nullopt,
            &spec::dflash2::probe_draft_footprint);
        const auto rows = static_cast<std::size_t>(ctx > 0 ? std::clamp(ctx, 16, 4096) : 4096);
        SEPPIA_TEST_EQ(rf.neural_slot_bytes, (4u * 4096u + rows) * 4096u);
        SEPPIA_TEST_EQ(rf.max_neural_slots, k_max_batch_draft_slots);
    }
    SEPPIA_TEST_THROWS(models::probe_external_drafter_footprint({}, profile), std::runtime_error);
    SEPPIA_TEST_THROWS(models::probe_external_drafter_footprint(tmp.child("missing"), profile),
                       std::exception);
    const auto malformed = tmp.child("invalid.gguf");
    test::write_text_file(malformed, "GGUF");
    SEPPIA_TEST_THROWS(models::probe_external_drafter_footprint(malformed, profile),
                       std::exception);
}

void test_mixed_rings_nope_and_vram_ssot() {
    const Config cfg = parse_config_json(k_mixed_ring_dflash2_json);
    SEPPIA_TEST_EQ(cfg.hidden_size, 3072);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 12288);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 24);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 262144);
    SEPPIA_TEST_EQ(cfg.block_size, 16);
    SEPPIA_TEST_EQ(cfg.conv_kernel_size, 4);
    SEPPIA_TEST_EQ(cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(cfg.conv_proj_out(), 1536);
    SEPPIA_TEST_EQ(cfg.selector_top_k, 32);
    SEPPIA_TEST_CHECK(cfg.tap_mode == TapMode::block_readout);
    SEPPIA_TEST_CHECK(cfg.has_full_attention_layer());
    for (int l = 0; l < 4; ++l) {
        SEPPIA_TEST_CHECK(cfg.is_sliding_layer(l));
        SEPPIA_TEST_EQ(cfg.sliding_window_for(l), 4096);
        SEPPIA_TEST_CHECK(cfg.uses_rope(l));
        SEPPIA_TEST_EQ(cfg.effective_ring_slots_for(l, 65536, 0), 4096);
    }
    SEPPIA_TEST_CHECK(!cfg.is_sliding_layer(4));
    SEPPIA_TEST_EQ(cfg.sliding_window_for(4), 0);
    SEPPIA_TEST_CHECK(!cfg.uses_rope(4));
    SEPPIA_TEST_EQ(cfg.effective_ring_slots_for(4, 65536, 0), 65536);
    SEPPIA_TEST_EQ(cfg.effective_ring_slots_for(4, 65536, 16384), 16384);
    SEPPIA_TEST_EQ(cfg.effective_ring_slots(65536, 0), 65536);
    SEPPIA_TEST_EQ(cfg.effective_ring_slots(65536, 16384), 16384);

    constexpr double k_mib = 1024.0 * 1024.0;
    SEPPIA_TEST_NEAR(static_cast<double>(cfg.total_kv_ring_bytes(16384, 0)) / k_mib, 128.0, 0.01);
    SEPPIA_TEST_NEAR(static_cast<double>(cfg.total_kv_ring_bytes(32768, 0)) / k_mib, 192.0, 0.01);
    SEPPIA_TEST_NEAR(static_cast<double>(cfg.total_kv_ring_bytes(65536, 0)) / k_mib, 320.0, 0.01);

    const double bf16_vram =
        static_cast<double>(estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::bf16, 0, false)) /
        k_mib;
    const double bf16_uva =
        static_cast<double>(estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::bf16, 0, true)) /
        k_mib;
    const double i8_vram =
        static_cast<double>(estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::int8, 0, false)) /
        k_mib;
    const double i8_uva =
        static_cast<double>(estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::int8, 0, true)) /
        k_mib;
    const double i4_vram =
        static_cast<double>(estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::int4, 0, false)) /
        k_mib;
    const double i4_uva =
        static_cast<double>(estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::int4, 0, true)) /
        k_mib;
    SEPPIA_TEST_NEAR(bf16_vram, 1758.0, 17.5);
    SEPPIA_TEST_NEAR(bf16_uva, 1502.0, 15.0);
    SEPPIA_TEST_NEAR(i8_vram, 625.5, 6.3);
    SEPPIA_TEST_NEAR(i8_uva, 495.5, 5.0);
    SEPPIA_TEST_NEAR(i4_vram, 481.1, 4.9);
    SEPPIA_TEST_NEAR(i4_uva, 415.1, 4.2);

    const std::size_t bf16_b = estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::bf16, 0, false);
    const std::size_t i8_b = estimate_dflash2_vram_bytes(cfg, weights::QuantFormat::int8, 0, false);
    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    const std::size_t q4_static =
        estimate_dflash2_vram_bytes(q4_cfg, weights::QuantFormat::int8, 0, false);
    const RuntimeFootprint q4_rf =
        estimate_dflash2_runtime_footprint(q4_cfg, weights::QuantFormat::int8);
    const RuntimeFootprint q4_rf_no_q4 =
        estimate_dflash2_runtime_footprint(q4_cfg, weights::QuantFormat::int8, ShortlistMode::rows);
    const RuntimeFootprint q4_single =
        estimate_dflash2_runtime_footprint(q4_cfg, weights::QuantFormat::int8,
                                           ShortlistMode::compact_q4, 32768);
    SEPPIA_TEST_CHECK(q4_single.bytes > q4_static + 2u * q4_cfg.total_kv_ring_bytes(2048, 0));
    SEPPIA_TEST_EQ(q4_rf.bytes - q4_single.bytes, (98304u + 196608u + 221184u) * sizeof(int32_t));
    SEPPIA_TEST_EQ(q4_rf.bytes, q4_rf_no_q4.bytes);
    SEPPIA_TEST_EQ(q4_rf.headroom_bytes, 196096u * 64u * 18u);
    SEPPIA_TEST_EQ(q4_rf_no_q4.headroom_bytes, 0u);
    const RuntimeFootprint wide = estimate_dflash2_runtime_footprint(cfg, weights::QuantFormat::int8);
    SEPPIA_TEST_EQ(wide.headroom_bytes, 196096u * 96u * 18u);
    const auto choices = spec::dflash2_formats(weights::QuantFormat::bf16, false);
    SEPPIA_TEST_EQ(choices.size(), 3u);
    SEPPIA_TEST_EQ(estimate_dflash2_vram_bytes(cfg, choices[0], 0, false), bf16_b);
    SEPPIA_TEST_EQ(estimate_dflash2_vram_bytes(cfg, choices[1], 0, false), i8_b);
    const auto i4_b = estimate_dflash2_vram_bytes(cfg, choices[2], 0, false);
    SEPPIA_TEST_CHECK(i4_b > 0 && i4_b < i8_b && i8_b < bf16_b);
    const auto forced = spec::dflash2_formats(weights::QuantFormat::int8, true);
    SEPPIA_TEST_EQ(forced.size(), 1u);
    SEPPIA_TEST_EQ(estimate_dflash2_vram_bytes(cfg, forced.front(), 0, false), i8_b);

    SEPPIA_TEST_THROWS(
        parse_config_json(R"({
            "hidden_size": 3072, "intermediate_size": 12288, "num_hidden_layers": 2,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 32000, "sliding_window": 4096,
            "layer_types": ["sliding_attention"],
            "dflash_config": {"block_size": 8, "mask_token_id": 1, "selector_rank": 256,
                              "selector_top_k": 16, "target_layer_ids": [0]}
        })"),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        parse_config_json(R"({
            "hidden_size": 3072, "intermediate_size": 12288, "num_hidden_layers": 2,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 32000, "sliding_window": 4096,
            "layer_types": ["sliding_attention", "bogus_attention"],
            "dflash_config": {"block_size": 8, "mask_token_id": 1, "selector_rank": 256,
                              "selector_top_k": 16, "target_layer_ids": [0]}
        })"),
        std::invalid_argument);
    SEPPIA_TEST_THROWS(
        parse_config_json(R"({
            "hidden_size": 3072, "intermediate_size": 12288, "num_hidden_layers": 2,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 32000, "no_rope_layers": [2],
            "dflash_config": {"block_size": 8, "mask_token_id": 1, "selector_rank": 256,
                              "selector_top_k": 16, "target_layer_ids": [0]}
        })"),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        parse_config_json(R"({
            "hidden_size": 3072, "intermediate_size": 12288, "num_hidden_layers": 2,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 32000,
            "dflash_config": {"block_size": 8, "mask_token_id": 1, "selector_rank": 256,
                              "selector_top_k": 16, "tap_mode": "unknown_tap",
                              "target_layer_ids": [0]}
        })"),
        std::invalid_argument);
}

void test_concurrent_dflash2_config_and_discovery() {
    test::TempDir tmp("dflash2_mt");
    const std::array<int32_t, 5> layers{2, 14, 26, 38, 50};
    const std::filesystem::path gguf_path =
        write_full_dflash_gguf(tmp, "dflash-MtModel.gguf", layers);
    const std::filesystem::path model_path =
        write_synthetic_dflash_gguf(tmp, "MtModel.gguf", "llama", layers);

    constexpr int k_threads = 8;
    std::barrier sync_point(k_threads);
    std::array<std::exception_ptr, k_threads> errors{};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t]() {
            try {
                sync_point.arrive_and_wait();
                for (int iter = 0; iter < 8; ++iter) {
                    const Config jc = parse_config_json(k_qwen4_dflash2_json);
                    SEPPIA_TEST_EQ(jc.hidden_size, 2048);
                    const weights::gguf::File gf(gguf_path);
                    const Config gc = parse_config_gguf(gf);
                    SEPPIA_TEST_EQ(gc.target_layer_ids[0], 1);
                    const auto disc = discover_checkpoint(model_path);
                    SEPPIA_TEST_CHECK(disc.has_value());
                }
            } catch (...) {
                errors[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }
    for (auto& th : workers) th.join();
    for (const auto& ep : errors) {
        if (ep) std::rethrow_exception(ep);
    }
}

#ifdef SEPPIA_HAS_CUDA
void test_run_verify_spec_gate_plain_rounds_and_kv_sync() {
    struct FakeMtpDrafter final : public spec::Drafter {
        int32_t dummy_toks[4]{1, 2, 3, 4};
        int pending_h_pos = -1;
        int propose_calls = 0;
        int advance_calls = 0;
        int finish_calls = 0;
        int plain_rounds_remaining = 0;
        std::vector<int> kv_positions;

        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::mtp;
            c.has_taps = true;
            c.max_tokens = 2;
            c.fingerprint_hash = 1u;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {
            pending_h_pos = -1;
            kv_positions.clear();
        }
        void note_prompt(std::span<const int32_t> tokens, const uint16_t*, int start_pos,
                         Stream) override {
            const int n = static_cast<int>(tokens.size());
            for (int i = 0; i + 1 < n; ++i) kv_positions.push_back(start_pos + i);
            pending_h_pos = start_pos + n - 1;
        }
        spec::Proposal propose(int32_t, int token_pos, const spec::DraftArgs& args,
                               Stream) override {
            ++propose_calls;
            const int abs_pos0 = token_pos - 1;
            SEPPIA_TEST_EQ(pending_h_pos, abs_pos0);
            kv_positions.push_back(abs_pos0);
            pending_h_pos = -1;
            spec::Proposal p{};
            if (args.commit_only || plain_rounds_remaining > 0) {
                if (plain_rounds_remaining > 0) --plain_rounds_remaining;
                p.max_tokens = 0;
                p.host_count = 0;
                return p;
            }
            p.tokens_dev = dummy_toks;
            p.max_tokens = 2;
            p.host_count = 2;
            return p;
        }
        spec::Proposal advance(std::span<const int32_t> verified, const int32_t*,
                               const uint16_t*, int first_verified_pos, const spec::DraftArgs& args,
                               Stream) override {
            ++advance_calls;
            const int accepted = static_cast<int>(verified.size()) - 1;
            const int abs_pos0 = first_verified_pos - 1;
            for (int i = 0; i < accepted; ++i) kv_positions.push_back(abs_pos0 + i);
            kv_positions.push_back(abs_pos0 + accepted);
            pending_h_pos = -1;
            spec::Proposal p{};
            if (args.commit_only || plain_rounds_remaining > 0) {
                if (plain_rounds_remaining > 0) --plain_rounds_remaining;
                p.max_tokens = 0;
                p.host_count = 0;
                return p;
            }
            p.tokens_dev = dummy_toks;
            p.max_tokens = 2;
            p.host_count = 2;
            return p;
        }
        void finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                          const uint16_t*, int first_accepted_pos, Stream) override {
            ++finish_calls;
            const int keep_acc = static_cast<int>(accepted_tokens.size());
            const int cell0 = first_accepted_pos - 1;
            for (int i = 0; i < keep_acc; ++i) kv_positions.push_back(cell0 + i);
            pending_h_pos = cell0 + keep_acc;
        }
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    };

    struct ClockSink final : public spec::RoundSink {
        std::chrono::steady_clock::time_point cur{};
        void advance_ms(int ms) { cur += std::chrono::milliseconds(ms); }
        std::chrono::steady_clock::time_point now() override { return cur; }
    };

    struct StubVerifyModel final : public spec::VerifyModel {
        ClockSink& sink;
        float dummy_logit = 0.0f;
        int verify_calls = 0;
        int m1_calls = 0;
        int spec_ms = 10;
        int cold_spec_rounds = 0;
        int cold_spec_ms = 50;
        int plain_ms = 3;
        int accepted_per_spec = 1;

        explicit StubVerifyModel(ClockSink& s) : sink(s) {}
        spec::VerifyCaps caps(const Sampling&, bool) const noexcept override {
            return spec::VerifyCaps::device_draft_handoff;
        }
        spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                            spec::Drafter*) override {
            ++verify_calls;
            const int dur = (verify_calls <= cold_spec_rounds) ? cold_spec_ms : spec_ms;
            sink.advance_ms(dur);
            spec::VerifyStepOutcome out{};
            out.verified_rows = req.m;
            const int acc = std::min(accepted_per_spec, std::max(0, req.m - 1));
            out.accepted = acc;
            for (int i = 0; i <= acc; ++i) {
                out.emitted[static_cast<std::size_t>(i)] =
                    req.forced_tokens[static_cast<std::size_t>(req.generated_tokens + i)];
            }
            out.emitted_filled = true;
            out.next_token = out.emitted[static_cast<std::size_t>(acc)];
            out.rng_counter_after = req.rng.counter;
            return out;
        }
        void commit_and_overlap(const spec::StateCommit&, FunctionRef<void()> overlap_fn) override {
            if (overlap_fn) overlap_fn();
        }
        const float* decode_logits(int32_t, int) override {
            ++m1_calls;
            sink.advance_ms(plain_ms);
            return &dummy_logit;
        }
    };

    {
        ClockSink sink;
        StubVerifyModel vm(sink);
        vm.spec_ms = 5;
        FakeMtpDrafter drafter;
        drafter.plain_rounds_remaining = 4;
        const std::array<int32_t, 4> prompt{1, 2, 3, 4};
        drafter.note_prompt(prompt, nullptr, 0, nullptr);

        std::vector<int32_t> forced(64);
        for (int i = 0; i < 64; ++i) forced[static_cast<std::size_t>(i)] = 100 + i;
        Sampling sampling{};
        sampling.temperature = 0.0f;
        sampling.forced = forced;

        spec::Timing timing{};
        spec::DraftBudget budget{.timing = &timing};
        int cur_pos = 4;
        int slot0_pos = 4;
        const spec::VerifyConfig vcfg{
            .budget = &budget,
            .slot0_pos = &slot0_pos,
            .cur_pos = &cur_pos,
            .vocab_size = 1024,
            .max_ctx_tokens = 256,
            .max_decode_m = 4,
            .use_decode_logits_for_m1 = true,
        };
        const spec::Stats st =
            spec::run_verify(vm, vcfg, nullptr, 4, 25, sampling, {},
                             spec::Sources{.neural = &drafter}, {}, CancelToken{}, {}, &sink);
        SEPPIA_TEST_EQ(st.generated_tokens, 25);
        SEPPIA_TEST_EQ(vm.m1_calls, 4);
        SEPPIA_TEST_EQ(vm.verify_calls, 10);
        SEPPIA_TEST_EQ(st.rounds, 10);
        SEPPIA_TEST_EQ(st.plain_rounds, 4);
        SEPPIA_TEST_EQ(st.accepted_tokens, 10);
        SEPPIA_TEST_EQ(static_cast<int>(drafter.kv_positions.size()), cur_pos - 1);
        for (int i = 0; i < cur_pos - 1; ++i) {
            SEPPIA_TEST_EQ(drafter.kv_positions[static_cast<std::size_t>(i)], i);
        }
        SEPPIA_TEST_EQ(drafter.pending_h_pos, cur_pos - 1);
    }

    {
        ClockSink sink;
        StubVerifyModel vm(sink);
        vm.cold_spec_rounds = 4;
        vm.cold_spec_ms = 50;
        vm.spec_ms = 8;
        vm.plain_ms = 6;
        FakeMtpDrafter drafter;
        const std::array<int32_t, 4> prompt{1, 2, 3, 4};
        drafter.note_prompt(prompt, nullptr, 0, nullptr);

        std::vector<int32_t> forced(64);
        for (int i = 0; i < 64; ++i) forced[static_cast<std::size_t>(i)] = 200 + i;
        Sampling sampling{};
        sampling.temperature = 0.0f;
        sampling.forced = forced;

        spec::Timing timing{};
        spec::DraftBudget budget{.timing = &timing};
        int cur_pos = 4;
        int slot0_pos = 4;
        const spec::VerifyConfig vcfg{
            .budget = &budget,
            .slot0_pos = &slot0_pos,
            .cur_pos = &cur_pos,
            .vocab_size = 1024,
            .max_ctx_tokens = 256,
            .max_decode_m = 4,
            .has_offloaded_experts = true,
            .use_decode_logits_for_m1 = true,
        };
        const spec::Stats st =
            spec::run_verify(vm, vcfg, nullptr, 4, 26, sampling, {},
                             spec::Sources{.neural = &drafter}, {}, CancelToken{}, {}, &sink);
        SEPPIA_TEST_EQ(st.generated_tokens, 26);
        SEPPIA_TEST_CHECK(timing.verify_ms(1, 4, false) < 15.0f);
        SEPPIA_TEST_EQ(static_cast<int>(drafter.kv_positions.size()), cur_pos - 1);
        for (int i = 0; i < cur_pos - 1; ++i) {
            SEPPIA_TEST_EQ(drafter.kv_positions[static_cast<std::size_t>(i)], i);
        }
    }
}

void test_run_verify_selects_mega_path_across_qsa_boundary() {
    struct FakeTreeDrafter final : public spec::Drafter {
        std::array<int32_t, 7> linear_toks{11, 12, 13, 14, 15, 16, 17};
        seppia::kernels::TreeSpec tree_spec = seppia::kernels::make_linear_tree_spec(8);
        int enable_tree_calls = 0;

        spec::Caps caps() const noexcept override {
            spec::Caps c{};
            c.kind = spec::Kind::dflash2;
            c.has_taps = true;
            c.max_tokens = 7;
            c.supports_tree = true;
            c.fingerprint_hash = 2u;
            return c;
        }
        spec::Proposal proposal_buffers() const noexcept override { return {}; }
        void reset(Stream) override {}
        void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
        spec::Proposal make_prop(const spec::DraftArgs& args) {
            spec::Proposal p{};
            p.tokens_dev = linear_toks.data();
            p.max_tokens = 7;
            p.host_count = 7;
            if (args.tree_cut.target_nodes >= 4) {
                ++enable_tree_calls;
                SEPPIA_TEST_EQ(args.tree_cut.target_nodes, 8);
                SEPPIA_TEST_EQ(args.tree_cut.alt_nodes, 5);
                p.tree_spec_dev = &tree_spec;
            }
            return p;
        }
        spec::Proposal propose(int32_t, int, const spec::DraftArgs& args, Stream) override {
            return make_prop(args);
        }
        spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                               const spec::DraftArgs& args, Stream) override {
            return make_prop(args);
        }
        void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                          Stream) override {}
        void save_checkpoint(Stream) override {}
        void restore_checkpoint(Stream) override {}
        spec::CheckpointSpans checkpoint_spans() override { return {}; }
        bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
    };

    struct TreeVerifyModel final : public spec::VerifyModel {
        bool allow_branch = true;
        std::vector<spec::VerifyPath> step_paths;
        std::vector<spec::VerifyPath> commit_paths;
        std::vector<int> step_positions;

        explicit TreeVerifyModel(bool allow) noexcept : allow_branch(allow) {}

        spec::VerifyCaps caps(const Sampling&, bool) const noexcept override {
            return spec::VerifyCaps::tree_greedy | spec::VerifyCaps::solo_mega_graph;
        }
        bool allow_branching_tree(int) const noexcept override { return allow_branch; }
        spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                            spec::Drafter*) override {
            step_paths.push_back(req.path);
            step_positions.push_back(req.pos);
            spec::VerifyStepOutcome out{};
            out.verified_rows = req.m;
            out.accepted = 2;
            out.emitted[0] = 21;
            out.emitted[1] = 22;
            out.emitted[2] = 23;
            out.next_token = 23;
            out.emitted_filled = true;
            out.is_tree_actual = spec::is_tree_path(req.path);
            out.rng_counter_after = req.rng.counter;
            return out;
        }
        void commit_and_overlap(const spec::StateCommit& sc,
                                FunctionRef<void()> overlap_fn) override {
            commit_paths.push_back(sc.path);
            if (overlap_fn) overlap_fn();
        }
    };

    std::array<float, 64> host_logits{};
    host_logits[7] = 10.0f;
    Sampling sampling{};
    sampling.temperature = 0.0f;

    {
        TreeVerifyModel vm(true);
        FakeTreeDrafter drafter;
        spec::Timing timing{};
        spec::DraftBudget budget{.timing = &timing};
        budget.stops = spec::make_stop_config(spec::SpecMode::auto_pick, 8);
        int cur_pos = 3923;
        int slot0_pos = 3923;
        const spec::VerifyConfig vcfg{
            .budget = &budget,
            .slot0_pos = &slot0_pos,
            .cur_pos = &cur_pos,
            .vocab_size = static_cast<int>(host_logits.size()),
            .max_ctx_tokens = 8192,
            .max_decode_m = 8,
            .max_tree_nodes = 8,
            .evict_tree_nodes = 5,
        };
        const spec::Stats st =
            spec::run_verify(vm, vcfg, host_logits.data(), 3923, 20, sampling, {},
                             spec::Sources{.neural = &drafter}, {}, CancelToken{});
        SEPPIA_TEST_EQ(st.generated_tokens, 20);
        SEPPIA_TEST_CHECK(drafter.enable_tree_calls >= 1);
        SEPPIA_TEST_CHECK(vm.step_paths.size() >= std::size_t{4});
        SEPPIA_TEST_EQ(vm.step_positions[0], 3923);
        SEPPIA_TEST_EQ(vm.step_positions[1], 3926);
        SEPPIA_TEST_EQ(vm.step_positions[2], 3929);
        SEPPIA_TEST_EQ(vm.step_positions[3], 3932);
        for (std::size_t i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(vm.step_paths[i] == spec::VerifyPath::mega);
            SEPPIA_TEST_CHECK(vm.commit_paths[i] == spec::VerifyPath::mega);
        }
    }

    {
        TreeVerifyModel vm(false);
        FakeTreeDrafter drafter;
        spec::Timing timing{};
        spec::DraftBudget budget{.timing = &timing};
        budget.stops = spec::make_stop_config(spec::SpecMode::auto_pick, 8);
        int cur_pos = 3923;
        int slot0_pos = 3923;
        const spec::VerifyConfig vcfg{
            .budget = &budget,
            .slot0_pos = &slot0_pos,
            .cur_pos = &cur_pos,
            .vocab_size = static_cast<int>(host_logits.size()),
            .max_ctx_tokens = 8192,
            .max_decode_m = 8,
            .max_tree_nodes = 8,
            .evict_tree_nodes = 5,
        };
        const spec::Stats st =
            spec::run_verify(vm, vcfg, host_logits.data(), 3923, 20, sampling, {},
                             spec::Sources{.neural = &drafter}, {}, CancelToken{});
        SEPPIA_TEST_EQ(st.generated_tokens, 20);
        SEPPIA_TEST_EQ(drafter.enable_tree_calls, 0);
        SEPPIA_TEST_CHECK(!vm.step_paths.empty());
        for (spec::VerifyPath p : vm.step_paths) {
            SEPPIA_TEST_CHECK(p == spec::VerifyPath::linear);
        }
    }
}
#endif

void test_pick_placement_embed_on_host() {
    auto make_p = [](bool host_cb, bool embed_host, int tier, std::size_t dev_b,
                     std::size_t peak_b, std::size_t pin_b) {
        return spec::Placement{
            .format = weights::QuantFormat::bf16,
            .codebook_format = weights::QuantFormat::bf16,
            .host_codebooks = host_cb,
            .embed_on_host = embed_host,
            .compact_tier = tier,
            .full_ring_cap = 4096,
            .device_bytes = dev_b,
            .load_peak_bytes = peak_b,
            .pinned_host_bytes = pin_b,
            .neural_slot_bytes = 4096u * 1024u,
            .max_neural_slots = 64,
            .source_id = 0x12345678ULL,
        };
    };

    const std::array<spec::Placement, 2> gpu_layout{{
        make_p(false, false, 1, 100u << 20, 110u << 20, 4u << 20),
        make_p(true, false, 0, 80u << 20, 90u << 20, 20u << 20),
    }};
    const std::array<spec::Placement, 2> host_layout{{
        make_p(false, true, 1, 104u << 20, 114u << 20, 8u << 20),
        make_p(true, true, 0, 84u << 20, 94u << 20, 24u << 20),
    }};

    {
        const auto m = pick_placement(gpu_layout, host_layout, gpu_layout[0], false);
        SEPPIA_TEST_EQ(m.kind, PlacementMatchKind::exact);
        SEPPIA_TEST_EQ(m.index, std::size_t{0});
    }
    {
        const auto m = pick_placement(host_layout, gpu_layout, host_layout[1], true);
        SEPPIA_TEST_EQ(m.kind, PlacementMatchKind::exact);
        SEPPIA_TEST_EQ(m.index, std::size_t{1});
    }
    {
        const auto m = pick_placement(gpu_layout, host_layout, host_layout[0], false);
        SEPPIA_TEST_EQ(m.kind, PlacementMatchKind::uva_subset);
        SEPPIA_TEST_EQ(m.index, std::size_t{0});
    }
    {
        const std::array<spec::Placement, 1> wide_gpu{{
            make_p(false, false, 1, 120u << 20, 130u << 20, 16u << 20),
        }};
        const auto m = pick_placement(host_layout, wide_gpu, wide_gpu[0], true);
        SEPPIA_TEST_EQ(m.kind, PlacementMatchKind::embed_stage_readmit);
        SEPPIA_TEST_EQ(m.index, std::size_t{0});
    }
    {
        const auto m = pick_placement(host_layout, gpu_layout, gpu_layout[0], true);
        SEPPIA_TEST_EQ(m.kind, PlacementMatchKind::none);
    }

    auto assert_tampered_rejected = [&](auto mutate) {
        spec::Placement bad = host_layout[0];
        mutate(bad);
        SEPPIA_TEST_EQ(pick_placement(gpu_layout, host_layout, bad, false).kind,
                       PlacementMatchKind::none);
        SEPPIA_TEST_EQ(pick_placement(host_layout, gpu_layout, bad, true).kind,
                       PlacementMatchKind::none);
    };
    assert_tampered_rejected([](spec::Placement& p) { p.source_id ^= 1ULL; });
    assert_tampered_rejected([](spec::Placement& p) { p.format = weights::QuantFormat::int8; });
    assert_tampered_rejected(
        [](spec::Placement& p) { p.codebook_format = weights::QuantFormat::int8; });
    assert_tampered_rejected([](spec::Placement& p) { p.host_codebooks = true; });
    assert_tampered_rejected([](spec::Placement& p) { p.compact_tier = 0; });
    assert_tampered_rejected([](spec::Placement& p) { p.full_ring_cap = 2048; });
    assert_tampered_rejected([](spec::Placement& p) { p.neural_slot_bytes += 256u; });
    assert_tampered_rejected([](spec::Placement& p) { p.max_neural_slots = 32; });
    assert_tampered_rejected([](spec::Placement& p) { p.device_bytes -= 4096u; });
    assert_tampered_rejected([](spec::Placement& p) { p.load_peak_bytes -= 4096u; });
    assert_tampered_rejected([](spec::Placement& p) { p.pinned_host_bytes -= 4096u; });

    SEPPIA_TEST_EQ(pick_placement(gpu_layout, {}, host_layout[0], false).kind,
                   PlacementMatchKind::none);
    SEPPIA_TEST_CHECK(!readmit_placement(gpu_layout, gpu_layout[1], false).has_value());
    SEPPIA_TEST_EQ(readmit_placement(gpu_layout, gpu_layout[1], true).value_or(99u),
                   std::size_t{1});
}

void test_effective_draft_row_cap_and_ring_prefix_overwritten() {
    for (int exec_slots : {1, 2, 4, 5, 6, 8, 16}) {
        for (int cap : {0, 16, 24, 32, 48, 64, 128}) {
            const int eff = effective_draft_row_cap(exec_slots, cap);
            SEPPIA_TEST_CHECK(eff > 0 && eff <= k_max_batch_draft_rows);
            if (exec_slots >= 5) {
                SEPPIA_TEST_CHECK(eff <= 32);
            }
            const int block = batch_block_size(exec_slots, eff, 16);
            SEPPIA_TEST_CHECK(exec_slots * block <= k_max_batch_draft_rows);
        }
    }
    SEPPIA_TEST_EQ(effective_draft_row_cap(4, 64), 64);
    SEPPIA_TEST_EQ(effective_draft_row_cap(5, 64), 32);
    SEPPIA_TEST_EQ(effective_draft_row_cap(8, 64), 32);
    SEPPIA_TEST_EQ(effective_draft_row_cap(8, 0), 32);
    SEPPIA_TEST_EQ(effective_draft_row_cap(8, 24), 24);
    SEPPIA_TEST_EQ(batch_block_size(8, effective_draft_row_cap(8, 64), 16), 4);

    SEPPIA_TEST_CHECK(ring_prefix_overwritten(0, 0, 8));
    SEPPIA_TEST_CHECK(ring_prefix_overwritten(4, 0, 8));
    SEPPIA_TEST_CHECK(ring_prefix_overwritten(4, 4, 0));
    SEPPIA_TEST_CHECK(!ring_prefix_overwritten(4, 4, 8));
    SEPPIA_TEST_CHECK(!ring_prefix_overwritten(8, 4, 8));
    SEPPIA_TEST_CHECK(ring_prefix_overwritten(9, 4, 8));
    SEPPIA_TEST_CHECK(!ring_prefix_overwritten(12, 12, 8));
    SEPPIA_TEST_CHECK(ring_prefix_overwritten(13, 12, 8));
    SEPPIA_TEST_CHECK(ring_prefix_overwritten(20, 4, 8));
}

void test_bg_ctx_proj_max_rows_matrix() {
    alignas(256) static constexpr std::byte k_dummy[256]{};
    auto make_w = [&](weights::QuantFormat fmt, int rows, int cols) {
        weights::Dense w{};
        w.data = k_dummy;
        w.scales = (fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::int4)
                       ? k_dummy
                       : nullptr;
        w.rows = rows;
        w.cols = cols;
        w.group_elems = (fmt == weights::QuantFormat::int4) ? 128 : 0;
        w.format = fmt;
        w.layout = weights::DenseLayout::row_major;
        return w;
    };

    for (weights::QuantFormat fmt : {weights::QuantFormat::fp8, weights::QuantFormat::int4,
                                     weights::QuantFormat::int8, weights::QuantFormat::bf16}) {
        const bool expect_bg =
            (fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::int4);
        for (bool split_qkv : {false, true}) {
            for (bool hetero_bad_l1 : {false, true}) {
                const weights::Dense fc = make_w(fmt, 256, 512);
                std::array<BgCtxLayerSpec, 2> layers{};
                for (int l = 0; l < 2; ++l) {
                    const weights::QuantFormat lfmt =
                        (hetero_bad_l1 && l == 1) ? weights::QuantFormat::int8 : fmt;
                    layers[static_cast<std::size_t>(l)].split_qkv = split_qkv;
                    if (split_qkv) {
                        layers[static_cast<std::size_t>(l)].k_proj = make_w(lfmt, 128, 256);
                        layers[static_cast<std::size_t>(l)].v_proj = make_w(lfmt, 128, 256);
                    } else {
                        layers[static_cast<std::size_t>(l)].kv_proj = make_w(lfmt, 256, 256);
                    }
                }
                const int bg_max = compute_bg_ctx_proj_max_rows(fc, false, layers, 64, true);
                const int want_max = (expect_bg && !hetero_bad_l1) ? 64 : 0;
                SEPPIA_TEST_EQ(bg_max, want_max);
                for (int r : {1, 4, 8, 16, 32, 64}) {
                    const bool ok =
                        can_bg_ctx_proj_weight(fc, false, r, true) &&
                        std::all_of(layers.begin(), layers.end(), [&](const BgCtxLayerSpec& ly) {
                            return ly.split_qkv
                                       ? (can_bg_ctx_proj_weight(ly.k_proj, false, r, true) &&
                                          can_bg_ctx_proj_weight(ly.v_proj, false, r, true))
                                       : can_bg_ctx_proj_weight(ly.kv_proj, false, r, true);
                        });
                    SEPPIA_TEST_EQ(r <= bg_max, ok);
                }
            }
        }
    }
}

}

static_assert(spec::dflash2::pick_commit_proj_bucket(1, 128) == 4);
static_assert(spec::dflash2::pick_commit_proj_bucket(4, 128) == 4);
static_assert(spec::dflash2::pick_commit_proj_bucket(5, 128) == 8);
static_assert(spec::dflash2::pick_commit_proj_bucket(13, 128) == 16);
static_assert(spec::dflash2::pick_commit_proj_bucket(17, 16) == 16);
static_assert(spec::dflash2::pick_commit_proj_bucket(128, 128) == 128);
static_assert(spec::dflash2::pick_commit_proj_bucket(200, 96) == 96);

int main() {
    return seppia::test::run("models_dflash2", [] {
        test_enum_and_config();
        test_checkpoint_detection();
        test_codebook_layout_and_vram_policy();
        test_dflash2_discovery_and_suffix_policy();
        test_shortlist_tier_plan_and_compact_q4_policy();
        test_shortlist_layout_boundaries();
        test_shortlist_map_payloads();
        test_shared_weights_vocab_and_anchor_validation();
        test_weight_layout_modelopt_nvfp4();
        test_gguf_dflash2_config_and_discovery();
        test_ring_slot_layout();
        test_external_ring_cap();
        test_mixed_rings_nope_and_vram_ssot();
        test_concurrent_dflash2_config_and_discovery();
        test_solo_linear_step_cost_ratio_policy();
        test_pick_placement_embed_on_host();
        test_effective_draft_row_cap_and_ring_prefix_overwritten();
        test_bg_ctx_proj_max_rows_matrix();
#ifdef SEPPIA_HAS_CUDA
        test_nn_ctx_measure_sizing();
        test_measured_placements();
        test_codebook_placement_boundaries();
        test_run_verify_spec_gate_plain_rounds_and_kv_sync();
        test_run_verify_selects_mega_path_across_qsa_boundary();
#endif
    });
}
