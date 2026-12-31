#include "kernels/moe/moe.h"
#include "weights/tile_layout.h"
#include "core/os.h"
#include "weights/io/safetensors.h"
#include "seppia/weights.h"
#include "models/common/footprint.h"
#include "models/common/registry.h"
#include "weights/bundle.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/names.h"
#include "nn/dispatch.h"
#include "spec/window.h"
#include "models/qwen4/ple.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "mem/plan.h"
#include "gguf_writer.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace seppia;
namespace q4 = seppia::models::qwen4;

void write_synthetic_qwen4_gguf(const std::filesystem::path& path) {
    test::GgufWriter w;
    w.header(0, 27);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", 2048);
    w.kv_u32("qwen4exp.block_count", 40);
    w.kv_u32("qwen4exp.attention.head_count", 16);
    w.kv_u32("qwen4exp.attention.head_count_kv", 2);
    w.kv_u32("qwen4exp.attention.key_length", 256);
    w.kv_u32("qwen4exp.expert_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_count", 256);
    w.kv_u32("qwen4exp.expert_used_count", 8);
    w.kv_u32("qwen4exp.vocab_size", 248320);
    w.kv_u32("qwen4exp.rope.dimension_count", 64);
    w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32("qwen4exp.full_attention_interval", 4);
    w.kv_u32("qwen4exp.hyper_connection.count", 4);
    w.kv_u32("qwen4exp.hyper_connection.low_rank", 256);
    w.kv_u32("qwen4exp.ssm.group_count", 16);
    w.kv_u32("qwen4exp.ssm.time_step_rank", 32);
    w.kv_u32("qwen4exp.ssm.state_size", 128);
    w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
    w.kv_u32("qwen4exp.attention.indexer.head_count", 4);
    w.kv_u32("qwen4exp.attention.indexer.key_length", 128);
    w.kv_u32("qwen4exp.attention.indexer.top_k", 2048);
    const std::array<uint32_t, 4> cr{0, 0, 0, 4};
    w.kv_u32_array("qwen4exp.attention.compress_ratios", cr);
    const std::array<uint32_t, 1> ple_l{1};
    w.kv_u32_array("qwen4exp.ple.layers", ple_l);
    w.kv_u32("qwen4exp.embedding_length_per_layer_input", 128);
    w.pad_to(32);
    w.write_to(path);
}

void verify_qwen4_config(const ModelConfig& cfg) {
    SEPPIA_TEST_EQ(cfg.hidden, 2048);
    SEPPIA_TEST_EQ(cfg.num_layers, 40);
    SEPPIA_TEST_EQ(cfg.full_visits, 10);
    SEPPIA_TEST_EQ(cfg.q_heads, 16);
    SEPPIA_TEST_EQ(cfg.kv_heads, 2);
    SEPPIA_TEST_EQ(cfg.head_dim, 256);
    SEPPIA_TEST_EQ(cfg.rotary_dim, 64);
    SEPPIA_TEST_EQ(cfg.inter_size, 512);
    SEPPIA_TEST_EQ(cfg.shared_inter_size, 512);
    SEPPIA_TEST_EQ(cfg.experts, 256);
    SEPPIA_TEST_EQ(cfg.top_k, 8);
    SEPPIA_TEST_EQ(cfg.vocab_size, 248320);
    SEPPIA_TEST_EQ(cfg.hc_count, 4);
    SEPPIA_TEST_EQ(cfg.hc_lowrank, 256);
    SEPPIA_TEST_EQ(cfg.full_attn_interval, 4);
    SEPPIA_TEST_EQ(cfg.gdn_k_heads, 16);
    SEPPIA_TEST_EQ(cfg.gdn_v_heads, 32);
    SEPPIA_TEST_EQ(cfg.gdn_head_dim, 128);
    SEPPIA_TEST_EQ(cfg.gdn_conv_k, 4);
    SEPPIA_TEST_EQ(cfg.indexer_q_heads, 4);
    SEPPIA_TEST_EQ(cfg.indexer_head_dim, 128);
    SEPPIA_TEST_EQ(cfg.indexer_budget, 2048);
    SEPPIA_TEST_EQ(cfg.indexer_compress_ratio, 4);
    SEPPIA_TEST_EQ(cfg.ple_layer_idx, 1);
    SEPPIA_TEST_EQ(cfg.ple_embed_dim, 2048);
    SEPPIA_TEST_EQ(cfg.ple_ngram_size, 3);
    SEPPIA_TEST_EQ(cfg.ple_heads_per_ngram, 8);
    SEPPIA_TEST_EQ(cfg.ple_conv_k, 4);
    SEPPIA_TEST_CHECK(cfg.rope_theta > 9999000.0f && cfg.rope_theta < 10001000.0f);
    SEPPIA_TEST_CHECK(cfg.rms_norm_eps > 0.9e-6f && cfg.rms_norm_eps < 1.1e-6f);
}

void test_classify_and_detect() {
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4_moe") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4_moe_text") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4moe") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4exp") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("Qwen4MoeForConditionalGeneration") ==
                      models::ArchFamily::qwen4);

    test::TempDir tmp("seppia_qwen4_detect");
    const std::filesystem::path meta_dir = tmp.child("meta");
    test::write_text_file(
        meta_dir / "config.json",
        R"({"model_type":"qwen4_moe","image_token_id":248056,"text_config":{"model_type":"qwen4_moe_text",
            "hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,
            "head_dim":256,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
            "num_experts":256,"num_experts_per_tok":8,"vocab_size":248320,"rope_theta":10000000.0,
            "partial_rotary_factor":0.25,"rms_norm_eps":1e-6,"full_attention_interval":4,
            "hc_count":4,"hc_lowrank":256,"linear_num_key_heads":16,"linear_num_value_heads":32,
            "linear_key_head_dim":128,"linear_conv_kernel_dim":4,"indexer_n_heads":4,
            "indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
            "ple_layer_ids":[2],"ple_embed_dim":2048,"ngram_size":3,"heads_per_ngram":8,
            "ple_conv_kernel_size":4,"eos_token_id":[248044]}})");
    const models::DetectedModel det = models::detect_model(meta_dir);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen4);
    verify_qwen4_config(det.config);
    SEPPIA_TEST_EQ(det.config.ple_eos_token_id, 248044);
    SEPPIA_TEST_EQ(det.config.ple_image_token_id, 248056);

    const std::filesystem::path gguf_path = tmp.child("qwen4_synth.gguf");
    write_synthetic_qwen4_gguf(gguf_path);
    const models::DetectedModel gg = models::detect_model(gguf_path);
    SEPPIA_TEST_CHECK(gg.family == models::ArchFamily::qwen4);
    verify_qwen4_config(gg.config);
}

void test_layer_pattern() {
    int n_full = 0;
    int n_gdn = 0;
    for (int l = 0; l < 40; ++l) {
        if (q4::is_full_attn(l)) {
            SEPPIA_TEST_EQ(q4::full_attn_index(l), n_full);
            SEPPIA_TEST_EQ((l + 1) % 4, 0);
            ++n_full;
        } else {
            SEPPIA_TEST_EQ(q4::gdn_index(l), n_gdn);
            ++n_gdn;
        }
    }
    SEPPIA_TEST_EQ(n_full, 10);
    SEPPIA_TEST_EQ(n_gdn, 30);
}

void test_ple_hash_parity() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    SEPPIA_TEST_EQ(pp.n_heads, 16);
    SEPPIA_TEST_EQ(pp.head_dim, 128);
    SEPPIA_TEST_EQ(pp.multipliers[0], 29530122731463ULL);
    SEPPIA_TEST_EQ(pp.multipliers[1], 34567581377701ULL);
    SEPPIA_TEST_EQ(pp.multipliers[2], 28039637850985ULL);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[0], 10000019u);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[1], 10000079u);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[15], 10000339u);
    SEPPIA_TEST_EQ(pp.head_offsets[0], 0u);
    SEPPIA_TEST_EQ(pp.head_offsets[1], 10000019u);
    SEPPIA_TEST_EQ(pp.head_offsets[15], 150002747u);
    SEPPIA_TEST_EQ(pp.total_rows, 160003584ULL);

    const std::array<int32_t, 6> toks{100, 200, 300, 248044, 400, 500};
    std::array<int32_t, 6 * 16> rows{};
    q4::hash_tokens(pp, toks, {}, rows);

    SEPPIA_TEST_EQ(rows[0 * 16 + 0], 2913731);
    SEPPIA_TEST_EQ(rows[0 * 16 + 7], 79490590);
    SEPPIA_TEST_EQ(rows[0 * 16 + 8], 81114071);
    SEPPIA_TEST_EQ(rows[0 * 16 + 15], 150935214);

    SEPPIA_TEST_EQ(rows[1 * 16 + 0], 681080);
    SEPPIA_TEST_EQ(rows[1 * 16 + 15], 153009237);

    SEPPIA_TEST_EQ(rows[2 * 16 + 0], 7521405);
    SEPPIA_TEST_EQ(rows[2 * 16 + 15], 155698908);

    SEPPIA_TEST_EQ(rows[3 * 16 + 0], 6455991);
    SEPPIA_TEST_EQ(rows[3 * 16 + 15], 156871535);

    SEPPIA_TEST_EQ(rows[4 * 16 + 0], 2397995);
    SEPPIA_TEST_EQ(rows[4 * 16 + 15], 156627850);

    SEPPIA_TEST_EQ(rows[5 * 16 + 0], 822562);
    SEPPIA_TEST_EQ(rows[5 * 16 + 15], 154627477);

    std::array<int32_t, 6 * 16> step_rows{};
    for (std::size_t i = 0; i < toks.size(); ++i) {
        const std::span<const int32_t> prev(toks.data(), i);
        const std::span<const int32_t> cur(toks.data() + i, 1);
        const std::span<int32_t> dst(step_rows.data() + i * 16, 16);
        q4::hash_tokens(pp, cur, prev, dst);
    }
    SEPPIA_TEST_CHECK(step_rows == rows);

    const std::array<int8_t, 6> linear_parents{-1, 0, 1, 2, 3, 4};
    std::array<int32_t, 6 * 16> linear_tree_rows{};
    q4::hash_tokens(pp, toks, {}, linear_tree_rows, linear_parents);
    SEPPIA_TEST_CHECK(linear_tree_rows == rows);

    const std::array<int32_t, 2> tree_prev{11, 22};
    const std::array<int32_t, 5> tree_toks{100, 200, 300, 400, 500};
    const std::array<int8_t, 5> tree_parents{-1, 0, 1, 0, 3};
    std::array<int32_t, 5 * 16> tree_rows{};
    q4::hash_tokens(pp, tree_toks, tree_prev, tree_rows, tree_parents);

    const std::array<int32_t, 3> branch_a{100, 200, 300};
    const std::array<int32_t, 3> branch_b{100, 400, 500};
    std::array<int32_t, 3 * 16> exp_a{};
    std::array<int32_t, 3 * 16> exp_b{};
    q4::hash_tokens(pp, branch_a, tree_prev, exp_a);
    q4::hash_tokens(pp, branch_b, tree_prev, exp_b);
    SEPPIA_TEST_CHECK(std::equal(exp_a.begin(), exp_a.begin() + 3 * 16, tree_rows.begin()));
    SEPPIA_TEST_CHECK(std::equal(exp_b.begin() + 16, exp_b.begin() + 3 * 16,
                                 tree_rows.begin() + 3 * 16));
}

void test_memory_math_and_profiles() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const std::size_t gdn_b = cfg.gdn_state_bytes();
    SEPPIA_TEST_EQ(gdn_b, std::size_t{30} * (3 * 8192 + 32 * 128 * 128) * sizeof(float));

    const std::size_t ple_conv_b = q4::ple_conv_state_bytes(cfg);
    SEPPIA_TEST_EQ(ple_conv_b, std::size_t{9} * 8192 * sizeof(float));

    const std::size_t kv_bf16 = q4::kv_cache_bytes(kv::Format::bf16, 4096, cfg);
    const std::size_t kv_fp8 = q4::kv_cache_bytes(kv::Format::fp8, 4096, cfg);
    const std::size_t kv_int8 = q4::kv_cache_bytes(kv::Format::int8, 4096, cfg);
    const std::size_t kv_seal2 = q4::kv_cache_bytes(kv::Format::seal2, 4096, cfg);
    SEPPIA_TEST_EQ(kv_bf16, std::size_t{10} * 4096 * 2 * 256 * 2 * 2);
    SEPPIA_TEST_EQ(kv_fp8, std::size_t{10} * 4096 * 2 * (256 + 256 + 8));
    SEPPIA_TEST_EQ(kv_int8, std::size_t{10} * 4096 * 2 * (256 + 256 + 32));
    SEPPIA_TEST_CHECK(kv_seal2 < kv_fp8 && kv_fp8 < kv_int8);

    for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
                           kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        SEPPIA_TEST_CHECK(kv::is_supported_format(fmt));
        SEPPIA_TEST_CHECK(kv::match_format(fmt) == fmt);
        SEPPIA_TEST_CHECK(kv::require_format(fmt, "qwen4") == fmt);
        SEPPIA_TEST_CHECK(q4::kv_cache_bytes(fmt, 4096, cfg) > 0);
    }
    for (kv::Format fmt : {kv::Format::k8v4, kv::Format::int4, kv::Format::fp4, kv::Format::tq4,
                           kv::Format::tq3}) {
        SEPPIA_TEST_CHECK(!kv::is_supported_format(fmt));
        SEPPIA_TEST_CHECK(!kv::match_format(fmt).has_value());
        SEPPIA_TEST_THROWS((void)kv::require_format(fmt, "qwen4"), std::invalid_argument);
        SEPPIA_TEST_EQ(q4::kv_cache_bytes(fmt, 4096, cfg), std::size_t{0});
    }

    const std::size_t qsa_b = q4::qsa_index_bytes(65536, cfg);
    SEPPIA_TEST_EQ(qsa_b, std::size_t{10} * (4 * 128 * sizeof(float) + 16384 * 128));
    SEPPIA_TEST_EQ(q4::qsa_pool_bytes_per_token(cfg), std::size_t{320});
    const q4::KvLayerBytes fp8_page = q4::single_layer_kv_bytes(kv::Format::fp8, 16, cfg);
    SEPPIA_TEST_EQ(fp8_page.k, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(fp8_page.v, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(fp8_page.aux, std::size_t{16} * 2 * 8);
    SEPPIA_TEST_EQ(fp8_page.pool, std::size_t{4} * 128);
    SEPPIA_TEST_EQ(std::size_t{10} * fp8_page.sum(), std::size_t{16} * (10400 + 320));
    const q4::KvLayerBytes i8_page = q4::single_layer_kv_bytes(kv::Format::int8, 16, cfg);
    SEPPIA_TEST_EQ(i8_page.k, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(i8_page.v, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(i8_page.aux, std::size_t{16} * 2 * 32);
    SEPPIA_TEST_EQ(i8_page.pool, std::size_t{4} * 128);
    SEPPIA_TEST_EQ(std::size_t{10} * i8_page.sum(), std::size_t{16} * (10880 + 320));

    gpu::Facts f3090{};
    f3090.cc_major = 8;
    f3090.cc_minor = 6;
    f3090.sms = 82;
    f3090.vram_bytes = std::size_t{24} << 30;
    f3090.l2_bytes = std::size_t{6} << 20;
    f3090.has_fp8 = false;
    const mem::Profile p3090 = mem::pick(f3090, mem::Preset::auto_pick, {}, cfg);
    SEPPIA_TEST_CHECK(p3090.precision.dense == weights::QuantFormat::int8);

    models::DetectedModel det_q4{};
    det_q4.family = models::ArchFamily::qwen4;
    det_q4.config = cfg;
    models::FootprintProbeInput q4_fp_in{};
    q4_fp_in.config = cfg;
    q4_fp_in.facts = f3090;
    q4_fp_in.profile = p3090;
    const mem::ModelFootprint fp_q4_sm86 = models::probe_footprint(det_q4, q4_fp_in);
    SEPPIA_TEST_EQ(fp_q4_sm86.default_kv_format, kv::Format::int8);
    SEPPIA_TEST_EQ(fp_q4_sm86.kv_fallback[static_cast<std::size_t>(kv::Format::k8v4)],
                   kv::Format::int8);

    gpu::Facts f5090 = f3090;
    f5090.cc_major = 12;
    f5090.cc_minor = 0;
    f5090.sms = 170;
    f5090.vram_bytes = std::size_t{32} << 30;
    f5090.has_fp8 = true;
    q4_fp_in.facts = f5090;
    q4_fp_in.profile = mem::pick(f5090, mem::Preset::auto_pick, {}, cfg);
    const mem::ModelFootprint fp_q4_sm120 = models::probe_footprint(det_q4, q4_fp_in);
    SEPPIA_TEST_EQ(fp_q4_sm120.default_kv_format, kv::Format::fp8);
    SEPPIA_TEST_EQ(fp_q4_sm120.kv_fallback[static_cast<std::size_t>(kv::Format::k8v4)],
                   kv::Format::fp8);

    gpu::Facts f4090 = f3090;
    f4090.cc_major = 8;
    f4090.cc_minor = 9;
    f4090.sms = 128;
    f4090.has_fp8 = true;
    q4_fp_in.facts = f4090;
    q4_fp_in.profile = mem::pick(f4090, mem::Preset::auto_pick, {}, cfg);
    const mem::ModelFootprint fp_q4_sm89 = models::probe_footprint(det_q4, q4_fp_in);
    SEPPIA_TEST_EQ(fp_q4_sm89.default_kv_format, kv::Format::fp8);

    const std::size_t q4_seal2_fixed = kv::fixed_bytes(kv::Format::seal2, cfg) + q4::qsa_index_bytes(0, cfg);
    const mem::KvFormatFootprint q4_seal2{
        16, (q4::kv_cache_bytes(kv::Format::seal2, 16, cfg) -
                           kv::fixed_bytes(kv::Format::seal2, cfg)) +
                          (q4::qsa_index_bytes(16, cfg) - q4::qsa_index_bytes(0, cfg)), q4_seal2_fixed,
    };
    const int fitted_4090 =
        q4_seal2.fitting_pages((std::size_t{4} << 30) - (std::size_t{320} << 20), 131072 / 16) * 16;
    SEPPIA_TEST_EQ(fitted_4090, 131072);
}

std::size_t write_bf16_ple_safetensors(const std::filesystem::path& path, int rows, int cols) {
    const std::size_t data_bytes = static_cast<std::size_t>(rows) * cols * sizeof(uint16_t);
    const std::string header =
        "{\"model.layers.1.ple.ple_embedding.ngram_embedding.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[" +
        std::to_string(rows) + "," + std::to_string(cols) + "],\"data_offsets\":[0," +
        std::to_string(data_bytes) + "]}}";
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    std::vector<uint16_t> raw(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            raw[static_cast<std::size_t>(r) * cols + c] =
                static_cast<uint16_t>((r << 8) | (c & 0xFF));
        }
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(data_bytes));
    return data_bytes;
}

q4::PleParams make_small_ple_params(int total_rows, int head_dim = 128) {
    q4::PleParams pp = q4::PleParams::from_config(ModelConfig::qwen4_35b_a3b());
    pp.head_dim = head_dim;
    pp.n_heads = 1;
    pp.embed_dim = head_dim;
    pp.total_rows = static_cast<uint64_t>(total_rows);
    pp.head_offsets.fill(0u);
    pp.head_vocab_sizes.fill(0u);
    pp.head_vocab_sizes[0] = static_cast<uint32_t>(total_rows);
    return pp;
}

void test_ple_host_table_gather_and_pretouch() {
    const test::ScopedEnv force_prefault("SEPPIA_PLE_PREFAULT", "1");
    const seppia::test::TempDir tmp("seppia_ple_test");
    constexpr int k_rows = 32;
    constexpr int k_cols = 128;
    const std::size_t data_bytes =
        write_bf16_ple_safetensors(tmp.child("model.safetensors"), k_rows, k_cols);

    const weights::checkpoint::Bundle bundle(tmp.path());
    const q4::PleParams pp = make_small_ple_params(k_rows, k_cols);
    q4::PleTable table;
    SEPPIA_TEST_CHECK(q4::load_ple_table(table, pp, bundle));
    SEPPIA_TEST_EQ(table.host.total_rows(), uint64_t{k_rows});
    SEPPIA_TEST_EQ(table.host.row_bytes(), static_cast<std::size_t>(k_cols) * sizeof(uint16_t));

    const std::array<int32_t, 5> ids{31, 0, 17, 5, 29};
    table.host.gather_rows_raw(ids, nullptr);

    std::vector<uint16_t> gathered(ids.size() * k_cols, 0);
    table.host.gather_rows_raw(ids, reinterpret_cast<std::byte*>(gathered.data()));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (int c = 0; c < k_cols; ++c) {
            const uint16_t expect = static_cast<uint16_t>((ids[i] << 8) | (c & 0xFF));
            SEPPIA_TEST_EQ(gathered[i * k_cols + c], expect);
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!table.host.prefault_done() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    SEPPIA_TEST_CHECK(table.host.prefault_done());
    SEPPIA_TEST_EQ(table.host.prefaulted_bytes(), data_bytes);

    q4::PleTable moved(std::move(table));
    SEPPIA_TEST_CHECK(moved.loaded());
    SEPPIA_TEST_CHECK(moved.host.prefault_done());

    q4::PleTable reassigned;
    SEPPIA_TEST_CHECK(q4::load_ple_table(reassigned, pp, bundle));
    reassigned = std::move(moved);
    SEPPIA_TEST_CHECK(reassigned.loaded());
    reassigned.host.stop_prefault();
}

std::filesystem::path pick_direct_test_root() {
#ifdef __linux__
    std::error_code ec;
    const std::filesystem::path var_tmp("/var/tmp");
    if (std::filesystem::is_directory(var_tmp, ec) && !ec) return var_tmp;
#endif
    return std::filesystem::temp_directory_path();
}

void write_ple_gguf(const std::filesystem::path& path, int rows, int cols, uint32_t ggml_type,
                    std::size_t row_bytes) {
    test::GgufWriter w;
    w.header(1, 1);
    w.kv_str("general.architecture", "qwen4exp");
    w.str("per_layer_token_embd.weight");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(static_cast<uint64_t>(cols));
    w.pod<uint64_t>(static_cast<uint64_t>(rows));
    w.pod<uint32_t>(ggml_type);
    w.pod<uint64_t>(0u);
    w.pad_to(32);

    std::vector<std::byte> payload(static_cast<std::size_t>(rows) * row_bytes);
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < row_bytes; ++b) {
            payload[static_cast<std::size_t>(r) * row_bytes + b] =
                static_cast<std::byte>(((r * 131u) ^ (b * 17u) ^ (r >> 3)) & 0xFFu);
        }
    }
    w.raw(payload.data(), payload.size());
    w.write_to(path);
}

q4::PleTable load_direct_ple(const q4::PleParams& pp, const weights::checkpoint::Bundle& bundle,
                             std::size_t cache_bytes) {
    q4::PleTable tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(tbl, pp, bundle, false));
    (void)tbl.host.enable_direct_io(cache_bytes);
    return tbl;
}

void verify_direct_vs_mmap_parity(const q4::PleParams& pp, const weights::checkpoint::Bundle& bundle,
                                  const std::vector<int32_t>& ids, bool expect_single_shard) {
    q4::PleTable mmap_tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(mmap_tbl, pp, bundle, false));
    SEPPIA_TEST_EQ(mmap_tbl.host.is_single_shard(), expect_single_shard);
    SEPPIA_TEST_CHECK(mmap_tbl.host.io_mode() == weights::HostTableIoMode::mmap);

    q4::PleTable direct_tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(direct_tbl, pp, bundle, false));
    const bool unbuffered = direct_tbl.host.enable_direct_io();
    SEPPIA_TEST_CHECK(direct_tbl.host.io_mode() == weights::HostTableIoMode::direct);
    SEPPIA_TEST_EQ(direct_tbl.host.is_unbuffered_direct(), unbuffered);
    direct_tbl.host.start_prefault();
    SEPPIA_TEST_CHECK(!direct_tbl.host.prefault_done());
    SEPPIA_TEST_EQ(direct_tbl.host.prefaulted_bytes(), std::size_t{0});

    direct_tbl.host.gather_rows_raw(ids, nullptr);

    const std::size_t rb = mmap_tbl.host.row_bytes();
    SEPPIA_TEST_EQ(direct_tbl.host.row_bytes(), rb);
    SEPPIA_TEST_EQ(direct_tbl.host.total_rows(), mmap_tbl.host.total_rows());

    std::vector<std::byte> ref(ids.size() * rb, std::byte{0xAA});
    std::vector<std::byte> got(ids.size() * rb, std::byte{0x55});
    mmap_tbl.host.gather_rows_raw(ids, ref.data());
    direct_tbl.host.gather_rows_raw(ids, got.data());
    SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got.data(), ref.size()) == 0);

    q4::PleTable cached_tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(cached_tbl, pp, bundle, false));
    (void)cached_tbl.host.enable_direct_io(std::size_t{1} << 20);
    SEPPIA_TEST_CHECK(cached_tbl.host.io_mode() == weights::HostTableIoMode::direct);
    SEPPIA_TEST_CHECK(cached_tbl.host.has_ram_cache());
    SEPPIA_TEST_CHECK(cached_tbl.host.ram_cache_slots() >= 1024);
    SEPPIA_TEST_CHECK(cached_tbl.host.ram_cache_bytes() <= (std::size_t{1} << 20));
    std::vector<std::byte> got_cached(ids.size() * rb, std::byte{0x77});
    cached_tbl.host.gather_rows_raw(ids, got_cached.data());
    SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got_cached.data(), ref.size()) == 0);

    const std::array<int32_t, 1> oob{static_cast<int32_t>(direct_tbl.host.total_rows())};
    const std::array<int32_t, 2> neg{0, -1};
    std::vector<std::byte> two(2 * rb);
    const uint64_t reads_before_oob = cached_tbl.host.cache_stats().disk_reads;
    SEPPIA_TEST_THROWS(direct_tbl.host.gather_rows_raw(oob, two.data()), std::exception);
    SEPPIA_TEST_THROWS(cached_tbl.host.gather_rows_raw(oob, two.data()), std::exception);
    SEPPIA_TEST_THROWS(cached_tbl.host.gather_rows_raw(neg, two.data()), std::exception);
    SEPPIA_TEST_EQ(cached_tbl.host.cache_stats().disk_reads, reads_before_oob);

    q4::PleTable moved(std::move(cached_tbl));
    SEPPIA_TEST_CHECK(moved.host.io_mode() == weights::HostTableIoMode::direct);
    SEPPIA_TEST_CHECK(moved.host.has_ram_cache());
    std::vector<std::byte> got_moved(ids.size() * rb, std::byte{0x33});
    moved.host.gather_rows_raw(ids, got_moved.data());
    SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got_moved.data(), ref.size()) == 0);
}

void test_ple_direct_io_parity() {
    const test::TempDir tmp("seppia_ple_direct", pick_direct_test_root());
    const std::filesystem::path& root = tmp.path();

    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::q4_1, 128), std::size_t{80});
    SEPPIA_TEST_THROWS(q4::storage_row_bytes(weights::Storage::q4_1, 48), std::exception);

    for (const auto& [filename, st, ggml_type, want_rb] : {
             std::tuple{"ple_iq4nl.gguf", weights::Storage::iq4_nl, uint32_t{20}, std::size_t{72}},
             std::tuple{"ple_q4_1.gguf", weights::Storage::q4_1, uint32_t{3}, std::size_t{80}},
             std::tuple{"ple_q8_0.gguf", weights::Storage::q8_0, uint32_t{8}, std::size_t{136}},
         }) {
        const std::filesystem::path gguf_path = root / filename;
        constexpr int k_rows = 300;
        constexpr int k_cols = 128;
        const q4::PleParams pp = make_small_ple_params(k_rows, k_cols);
        const std::size_t rb = q4::storage_row_bytes(st, k_cols);
        SEPPIA_TEST_EQ(rb, want_rb);

        write_ple_gguf(gguf_path, k_rows, k_cols, ggml_type, rb);

        const os::MappedFile probe(gguf_path);
        const std::size_t align = probe.direct_align_bytes();
        const weights::checkpoint::Bundle bundle(gguf_path);

        std::vector<int32_t> small_ids{0, 1, 55, 56, 57, 113, 114, 170, 227, 298, 299};
        verify_direct_vs_mmap_parity(pp, bundle, small_ids, true);

        std::vector<int32_t> parallel_ids(2048);
        for (std::size_t i = 0; i < parallel_ids.size(); ++i) {
            parallel_ids[i] = static_cast<int32_t>((i * 37u + 13u) % k_rows);
        }
        verify_direct_vs_mmap_parity(pp, bundle, parallel_ids, true);

        if (align > 0) {
            q4::PleTable tbl;
            SEPPIA_TEST_CHECK(q4::load_ple_table(tbl, pp, bundle, false));
            SEPPIA_TEST_CHECK(tbl.host.enable_direct_io());
            SEPPIA_TEST_CHECK(tbl.host.is_unbuffered_direct());
        }
    }

    {
        const std::filesystem::path st_dir = root / "sharded";
        std::filesystem::create_directories(st_dir);
        constexpr int k_cols = 128;
        const std::size_t rb = static_cast<std::size_t>(k_cols) * sizeof(uint16_t);
        auto make_rows = [&](int row_base, int count) {
            std::vector<std::byte> out(static_cast<std::size_t>(count) * rb);
            for (int r = 0; r < count; ++r) {
                for (std::size_t b = 0; b < rb; ++b) {
                    out[static_cast<std::size_t>(r) * rb + b] =
                        static_cast<std::byte>(((row_base + r) * 29u + b * 7u + 3u) & 0xFFu);
                }
            }
            return out;
        };

        const std::string pfx = "model.layers.1.ple.ple_embedding.ngram_embedding.";
        const auto s0 = make_rows(0, 45);
        const auto s1 = make_rows(45, 37);
        const auto s2 = make_rows(82, 61);
        const std::vector<weights::safetensors::WriteTensor> p0_tensors = {
            {pfx + "shard_0.weight", weights::Storage::bf16, {45, k_cols}, s0},
            {pfx + "shard_1.weight", weights::Storage::bf16, {37, k_cols}, s1},
        };
        const weights::safetensors::WriteTensor p1_tensor{
            pfx + "shard_2.weight", weights::Storage::bf16, {61, k_cols}, s2};
        weights::safetensors::write_file(st_dir / "part0.safetensors", p0_tensors);
        weights::safetensors::write_file(st_dir / "part1.safetensors", std::span(&p1_tensor, 1));
        {
            std::ofstream idx(st_dir / "model.safetensors.index.json", std::ios::trunc);
            idx << "{\"weight_map\":{\"" << pfx << "shard_0.weight\":\"part0.safetensors\",\""
                << pfx << "shard_1.weight\":\"part0.safetensors\",\"" << pfx
                << "shard_2.weight\":\"part1.safetensors\"}}";
            SEPPIA_TEST_CHECK(idx.good());
        }

        const weights::checkpoint::Bundle bundle(st_dir);
        constexpr int k_total_rows = 45 + 37 + 61;
        const q4::PleParams pp = make_small_ple_params(k_total_rows, k_cols);

        std::vector<int32_t> boundary_ids{0, 14, 15, 16, 44, 45, 60, 81, 82, 97, 98, 141, 142};
        verify_direct_vs_mmap_parity(pp, bundle, boundary_ids, false);

        std::vector<int32_t> parallel_ids(1536);
        for (std::size_t i = 0; i < parallel_ids.size(); ++i) {
            parallel_ids[i] = static_cast<int32_t>((i * 53u + 11u) % k_total_rows);
        }
        verify_direct_vs_mmap_parity(pp, bundle, parallel_ids, false);
    }

    {
        test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "64");
        SEPPIA_TEST_CHECK(q4::pick_ple_host_io_mode(std::size_t{32} << 20) ==
                          weights::HostTableIoMode::direct);
        SEPPIA_TEST_EQ(q4::pick_ple_cache_bytes(std::size_t{1} << 30, std::nullopt),
                       std::size_t{0});
        SEPPIA_TEST_EQ(q4::pick_ple_cache_bytes(std::size_t{1} << 30, std::size_t{512} << 20),
                       std::size_t{0});
    }
    SEPPIA_TEST_EQ(q4::pick_ple_cache_bytes(std::size_t{1} << 30, std::size_t{0}),
                   std::size_t{0});
    if (os::host_mem_info().effective_available_bytes() > (std::size_t{8} << 30)) {
        SEPPIA_TEST_CHECK(q4::pick_ple_host_io_mode(std::size_t{1} << 20) ==
                          weights::HostTableIoMode::mmap);
        SEPPIA_TEST_EQ(q4::pick_ple_cache_bytes(std::size_t{32} << 20, std::size_t{1} << 30),
                       std::size_t{32} << 20);
        const std::size_t auto_b = q4::pick_ple_cache_bytes(std::size_t{8} << 30, std::nullopt);
        SEPPIA_TEST_CHECK(auto_b >= (std::size_t{64} << 20) && auto_b <= (std::size_t{8} << 30));
    }
}

void test_ple_direct_cache_dedup_collision_and_concurrency() {
    const test::TempDir tmp("seppia_ple_cache_stress", pick_direct_test_root());
    const std::filesystem::path gguf_path = tmp.child("ple_stress.gguf");

    constexpr int k_rows = 4096;
    constexpr int k_cols = 128;
    const q4::PleParams pp = make_small_ple_params(k_rows, k_cols);
    const std::size_t rb = q4::storage_row_bytes(weights::Storage::iq4_nl, k_cols);

    write_ple_gguf(gguf_path, k_rows, k_cols, 20u, rb);

    {
        const os::MappedFile mf(gguf_path);
        std::array<std::byte, 64> buf{};
        const std::array<os::DirectReadOp, 2> zero_ops{
            os::DirectReadOp{0, nullptr, 0},
            os::DirectReadOp{0, buf.data(), 0},
        };
        mf.read_direct_batch(zero_ops);
        const std::array<os::DirectReadOp, 2> null_ops{
            os::DirectReadOp{0, buf.data(), 0},
            os::DirectReadOp{0, nullptr, 4096},
        };
        SEPPIA_TEST_THROWS(mf.read_direct_batch(null_ops), std::invalid_argument);
        const std::array<os::DirectReadOp, 2> oob_ops{
            os::DirectReadOp{0, buf.data(), 0},
            os::DirectReadOp{mf.size(), buf.data(), 4096},
        };
        SEPPIA_TEST_THROWS(mf.read_direct_batch(oob_ops), std::out_of_range);
    }

    const weights::checkpoint::Bundle bundle(gguf_path);
    q4::PleTable ref_tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(ref_tbl, pp, bundle, false));

    const std::array<int32_t, 4> dups{5, 5, 5, 5};
    std::vector<std::byte> dup_ref(dups.size() * rb);
    ref_tbl.host.gather_rows_raw(dups, dup_ref.data());

    {
        q4::PleTable uncached = load_direct_ple(pp, bundle, 0);
        SEPPIA_TEST_CHECK(!uncached.host.has_ram_cache());
        std::vector<std::byte> out(dups.size() * rb);
        uncached.host.gather_rows_raw(dups, out.data());
        SEPPIA_TEST_CHECK(std::memcmp(dup_ref.data(), out.data(), dup_ref.size()) == 0);
        const weights::HostTableCacheStats st = uncached.host.cache_stats();
        SEPPIA_TEST_EQ(st.disk_reads, uint64_t{1});
        SEPPIA_TEST_EQ(st.dedup_hits, uint64_t{3});

        const std::array<int32_t, 5> adj{55, 56, 57, 113, 114};
        std::vector<std::byte> adj_ref(adj.size() * rb);
        std::vector<std::byte> adj_out(adj.size() * rb);
        ref_tbl.host.gather_rows_raw(adj, adj_ref.data());
        uncached.host.gather_rows_raw(adj, adj_out.data());
        SEPPIA_TEST_CHECK(std::memcmp(adj_ref.data(), adj_out.data(), adj_ref.size()) == 0);
        SEPPIA_TEST_EQ(uncached.host.cache_stats().disk_reads, uint64_t{2});
    }

    {
        q4::PleTable cached = load_direct_ple(pp, bundle, std::size_t{1} << 20);
        SEPPIA_TEST_CHECK(cached.host.has_ram_cache());

        std::vector<std::byte> out(dups.size() * rb);
        cached.host.gather_rows_raw(dups, out.data());
        SEPPIA_TEST_CHECK(std::memcmp(dup_ref.data(), out.data(), dup_ref.size()) == 0);
        const weights::HostTableCacheStats s1 = cached.host.cache_stats();
        SEPPIA_TEST_EQ(s1.hits, uint64_t{0});
        SEPPIA_TEST_EQ(s1.dedup_hits, uint64_t{3});
        SEPPIA_TEST_EQ(s1.disk_reads, uint64_t{1});

        std::fill(out.begin(), out.end(), std::byte{0});
        cached.host.gather_rows_raw(dups, out.data());
        SEPPIA_TEST_CHECK(std::memcmp(dup_ref.data(), out.data(), dup_ref.size()) == 0);
        const weights::HostTableCacheStats s2 = cached.host.cache_stats();
        SEPPIA_TEST_EQ(s2.hits, uint64_t{4});
        SEPPIA_TEST_EQ(s2.disk_reads, uint64_t{1});

        const std::array<int32_t, 6> warm_ids{10, 11, 12, 200, 1500, 4095};
        cached.host.gather_rows_raw(warm_ids, nullptr);
        const uint64_t reads_after_warm = cached.host.cache_stats().disk_reads;
        SEPPIA_TEST_EQ(reads_after_warm - s2.disk_reads, uint64_t{4});
        std::vector<std::byte> warm_out(warm_ids.size() * rb);
        std::vector<std::byte> warm_ref(warm_ids.size() * rb);
        ref_tbl.host.gather_rows_raw(warm_ids, warm_ref.data());
        cached.host.gather_rows_raw(warm_ids, warm_out.data());
        SEPPIA_TEST_CHECK(std::memcmp(warm_ref.data(), warm_out.data(), warm_ref.size()) == 0);
        SEPPIA_TEST_EQ(cached.host.cache_stats().disk_reads, reads_after_warm);
    }

    {
        const std::size_t tiny_bytes = std::size_t{1024} * (rb + sizeof(uint32_t));
        q4::PleTable tiny = load_direct_ple(pp, bundle, tiny_bytes);
        SEPPIA_TEST_EQ(tiny.host.ram_cache_slots(), std::size_t{1024});

        std::vector<int32_t> all_ids(k_rows);
        for (int i = 0; i < k_rows; ++i) all_ids[static_cast<std::size_t>(i)] = i;
        std::vector<std::byte> ref_all(all_ids.size() * rb);
        ref_tbl.host.gather_rows_raw(all_ids, ref_all.data());
        std::vector<std::byte> got_all(all_ids.size() * rb);

        for (int round = 0; round < 10; ++round) {
            std::vector<int32_t> perm(k_rows);
            for (int i = 0; i < k_rows; ++i) {
                perm[static_cast<std::size_t>(i)] = (i * 257 + round * 97) % k_rows;
            }
            tiny.host.gather_rows_raw(perm, got_all.data());
            for (int i = 0; i < k_rows; ++i) {
                const std::size_t id = static_cast<std::size_t>(perm[static_cast<std::size_t>(i)]);
                SEPPIA_TEST_CHECK(std::memcmp(got_all.data() + static_cast<std::size_t>(i) * rb,
                                              ref_all.data() + id * rb, rb) == 0);
            }
        }

        std::atomic<bool> failed{false};
        std::thread pretoucher([&] {
            std::vector<int32_t> batch(512);
            for (int r = 0; r < 24; ++r) {
                for (int i = 0; i < 512; ++i) {
                    batch[static_cast<std::size_t>(i)] = (r * 173 + i * 31) % k_rows;
                }
                tiny.host.gather_rows_raw(batch, nullptr);
            }
        });
        std::thread reader([&] {
            std::vector<int32_t> batch(512);
            std::vector<std::byte> out(batch.size() * rb);
            for (int r = 0; r < 24; ++r) {
                for (int i = 0; i < 512; ++i) {
                    batch[static_cast<std::size_t>(i)] = (r * 131 + i * 29) % k_rows;
                }
                tiny.host.gather_rows_raw(batch, out.data());
                for (int i = 0; i < 512; ++i) {
                    const std::size_t id =
                        static_cast<std::size_t>(batch[static_cast<std::size_t>(i)]);
                    if (std::memcmp(out.data() + static_cast<std::size_t>(i) * rb,
                                    ref_all.data() + id * rb, rb) != 0) {
                        failed.store(true, std::memory_order_release);
                    }
                }
            }
        });
        pretoucher.join();
        reader.join();
        SEPPIA_TEST_CHECK(!failed.load(std::memory_order_acquire));
    }
}

void test_mtp_window() {
    using spec::MtpWindow;
    MtpWindow w{32768, 0};

    SEPPIA_TEST_EQ(w.reanchor_for_prompt(0, 2048), 0);
    SEPPIA_TEST_EQ(w.pos_base, 0);
    SEPPIA_TEST_EQ(w.cell_of(0), 0);
    SEPPIA_TEST_EQ(w.cell_of(2047), 2047);
    SEPPIA_TEST_CHECK(w.contains(32767));
    SEPPIA_TEST_CHECK(!w.contains(32768));

    SEPPIA_TEST_EQ(w.reanchor_for_prompt(32768, 2048), 0);
    SEPPIA_TEST_EQ(w.pos_base, 32768);
    SEPPIA_TEST_CHECK(!w.contains(32767));
    SEPPIA_TEST_EQ(w.cell_of(32768), 0);
    SEPPIA_TEST_EQ(w.cell_of(34815), 2047);

    SEPPIA_TEST_EQ(w.reanchor_for_prompt(119100, 24), 0);
    SEPPIA_TEST_EQ(w.pos_base, 119100);
    const auto meta = w.encode_meta(119123);
    SEPPIA_TEST_EQ(meta[0], 119123);
    SEPPIA_TEST_EQ(meta[1], 119100);

    MtpWindow restored{32768, 0};
    SEPPIA_TEST_CHECK(restored.can_adopt_meta(meta));
    int pos = -1;
    int base = 0;
    SEPPIA_TEST_CHECK(restored.decode_meta(meta, pos, base));
    SEPPIA_TEST_EQ(pos, 119123);
    SEPPIA_TEST_EQ(base, 119100);
    restored.pos_base = base;
    SEPPIA_TEST_EQ(restored.cell_of(119123), 23);
    SEPPIA_TEST_EQ(restored.reanchor_for_prompt(119124, 24), 0);
    SEPPIA_TEST_EQ(restored.pos_base, 119100);

    const std::array<int32_t, 1> short_meta{5000};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(short_meta));
    SEPPIA_TEST_CHECK(!restored.decode_meta(short_meta, pos, base));

    const std::array<int32_t, 2> bad_span{119123, 50000};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(bad_span));

    const std::array<int32_t, 2> bad_neg_base{100, -1};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(bad_neg_base));

    const std::array<int32_t, 2> empty_ok{-1, 0};
    SEPPIA_TEST_CHECK(restored.can_adopt_meta(empty_ok));
    const std::array<int32_t, 2> empty_bad{-1, 100};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(empty_bad));

    MtpWindow tiny{64, 0};
    const int skip = tiny.reanchor_for_prompt(1000, 200);
    SEPPIA_TEST_EQ(skip, 168);
    SEPPIA_TEST_EQ(tiny.pos_base, 1168);
    SEPPIA_TEST_CHECK(tiny.contains(1199));
    SEPPIA_TEST_EQ(tiny.cell_of(1199), 31);
    SEPPIA_TEST_EQ(tiny.remaining_from(1199), 33);

    tiny.reanchor_at(200000);
    SEPPIA_TEST_EQ(tiny.pos_base, 200000);
    SEPPIA_TEST_EQ(tiny.cell_of(200000), 0);
    SEPPIA_TEST_EQ(tiny.remaining_from(200000), 64);

    constexpr int k_chunk = 128;
    const auto probes = spec::mtp_kv_scratch_probe_tokens(k_chunk);
    const std::vector<int> widths(probes.begin(), probes.end());
    SEPPIA_TEST_EQ(widths.size(), static_cast<std::size_t>(k_chunk));
    for (int n = 1; n <= k_chunk; ++n) {
        SEPPIA_TEST_EQ(widths[static_cast<std::size_t>(n - 1)], n);
    }
    SEPPIA_TEST_CHECK(spec::mtp_kv_scratch_probe_tokens(0).empty());
    auto fp8_kv_scratch_bytes = [](int m) -> std::size_t {
        const std::size_t k_blas_ws = std::size_t{32} << 20;
        const std::size_t m_pad = static_cast<std::size_t>((m + 15) & ~15);
        const std::size_t qkv_rows = 1024;
        const std::size_t hidden = 2048;
        const std::size_t io = (m_pad * hidden + m_pad * qkv_rows) * 2u;
        const std::size_t w_dequant =
            (m > 8 && m < 64) ? (qkv_rows * hidden * 2u) : std::size_t{0};
        const std::size_t eh_m = static_cast<std::size_t>(m * 4);
        const std::size_t eh_dequant =
            (eh_m > 8 && eh_m < 64) ? (hidden * (2u * hidden) * 2u) : std::size_t{0};
        return k_blas_ws + std::max(io + w_dequant, eh_m * hidden * 4u + eh_dequant);
    };
    std::size_t probed_peak = 0;
    for (int p : probes) {
        if (p > 0) probed_peak = std::max(probed_peak, fp8_kv_scratch_bytes(p));
    }
    SEPPIA_TEST_CHECK(probed_peak > fp8_kv_scratch_bytes(k_chunk));
    constexpr auto short_kv_tail_bytes = [](int m) -> std::size_t {
        return m == 27 ? 52322304 : 51585024;
    };
    std::size_t short_tail_peak = 0;
    for (int m : probes) short_tail_peak = std::max(short_tail_peak, short_kv_tail_bytes(m));
    SEPPIA_TEST_EQ(short_tail_peak, std::size_t{52322304});
    for (int m = 1; m <= k_chunk; ++m) {
        SEPPIA_TEST_CHECK(probed_peak >= fp8_kv_scratch_bytes(m));
    }
}

void test_ple_fp8_sharded_and_planes() {
    const q4::Fp8BlockExpertPlanes pl = q4::fp8_block_expert_planes(256, 512, 2048);
    SEPPIA_TEST_EQ(pl.gate_w_bytes, std::size_t{1048576});
    SEPPIA_TEST_EQ(pl.gate_sc_bytes, std::size_t{256});
    SEPPIA_TEST_EQ(pl.down_w_bytes, std::size_t{1048576});
    SEPPIA_TEST_EQ(pl.down_sc_bytes, std::size_t{256});
    SEPPIA_TEST_EQ(pl.w13_total_bytes, std::size_t{536870912});
    SEPPIA_TEST_EQ(pl.w13_scale_total_bytes, std::size_t{131072});
    SEPPIA_TEST_EQ(pl.w2_total_bytes, std::size_t{268435456});
    SEPPIA_TEST_EQ(pl.w2_scale_total_bytes, std::size_t{65536});
    SEPPIA_TEST_EQ(pl.aligned_total_bytes(), std::size_t{805502976});
    SEPPIA_TEST_EQ(pl.aligned_total_bytes() * std::size_t{40}, std::size_t{32220119040});
    SEPPIA_TEST_EQ(q4::fp8_block_expert_planes(256, 100, 2048).aligned_total_bytes(),
                   std::size_t{0});

    const test::ScopedEnv force_prefault("SEPPIA_PLE_PREFAULT", "1");
    const q4::PleParams pp_sharded = make_small_ple_params(3 * 16, 128);
    const q4::PleParams pp_small = make_small_ple_params(8, 128);

    auto write_st = [](const std::filesystem::path& path, const std::string& header,
                       const std::vector<std::byte>& payload) {
        const uint64_t hlen = static_cast<uint64_t>(header.size());
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    };

    const std::string pfx =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    {
        const seppia::test::TempDir tmp("seppia_ple_fp8_sharded");
        constexpr int k_shards = 3;
        constexpr int k_rows_per = 16;
        constexpr int k_cols = 128;
        constexpr std::size_t k_shard_bytes = static_cast<std::size_t>(k_rows_per) * k_cols;
        const uint16_t scale_bf16 = 0x3ba8u;
        std::vector<std::byte> expected(k_shards * k_shard_bytes);
        for (int s = 0; s < k_shards; ++s) {
            std::vector<std::byte> payload(k_shard_bytes + (s == 0 ? 2u : 0u));
            for (std::size_t i = 0; i < k_shard_bytes; ++i) {
                uint8_t v = static_cast<uint8_t>((s * 73u + i * 19u) & 0xFFu);
                if ((v & 0x7Fu) == 0x7Fu) v ^= 1u;
                payload[i] = static_cast<std::byte>(v);
                expected[static_cast<std::size_t>(s) * k_shard_bytes + i] = payload[i];
            }
            std::string hdr = "{\"" + pfx + "shard_" + std::to_string(s) +
                              ".weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[16,128],"
                              "\"data_offsets\":[0," +
                              std::to_string(k_shard_bytes) + "]}";
            if (s == 0) {
                std::memcpy(payload.data() + k_shard_bytes, &scale_bf16, sizeof(scale_bf16));
                hdr += ",\"" + pfx + "weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],"
                       "\"data_offsets\":[" +
                       std::to_string(k_shard_bytes) + "," + std::to_string(k_shard_bytes + 2u) +
                       "]}";
            }
            hdr += "}";
            write_st(tmp.child("model-0000" + std::to_string(s + 1) + "-of-00003.safetensors"), hdr,
                     payload);
        }
        {
            std::string idx = "{\"weight_map\":{";
            idx += "\"" + pfx + "weight_scale\":\"model-00001-of-00003.safetensors\"";
            for (int s = 0; s < k_shards; ++s) {
                idx += ",\"" + pfx + "shard_" + std::to_string(s) + ".weight\":\"model-0000" +
                       std::to_string(s + 1) + "-of-00003.safetensors\"";
            }
            idx += "}}";
            std::ofstream out(tmp.child("model.safetensors.index.json"), std::ios::binary);
            out.write(idx.data(), static_cast<std::streamsize>(idx.size()));
        }

        const weights::checkpoint::Bundle bundle(tmp.path());
        q4::PleTable tbl;
        SEPPIA_TEST_CHECK(q4::load_ple_table(tbl, pp_sharded, bundle, true));
        SEPPIA_TEST_CHECK(!tbl.host.is_single_shard());
        SEPPIA_TEST_CHECK(tbl.storage == weights::Storage::fp8_e4m3);
        SEPPIA_TEST_EQ(tbl.host.total_rows(), uint64_t{k_shards * k_rows_per});
        SEPPIA_TEST_EQ(tbl.host.row_bytes(), std::size_t{k_cols});
        SEPPIA_TEST_EQ(tbl.host.total_bytes(), expected.size());
        SEPPIA_TEST_EQ(tbl.fp8_scale, 0.005126953125f);

        std::vector<std::byte> contiguous(tbl.host.total_bytes(), std::byte{0xFF});
        tbl.host.copy_all_shards_to(contiguous.data());
        SEPPIA_TEST_CHECK(std::memcmp(contiguous.data(), expected.data(), expected.size()) == 0);

        tbl.host.adopt_external_contiguous(contiguous.data());
        SEPPIA_TEST_CHECK(tbl.host.is_single_shard());
        SEPPIA_TEST_CHECK(tbl.host.io_mode() == weights::HostTableIoMode::ram);
        std::vector<int32_t> all_ids(k_shards * k_rows_per);
        for (int i = 0; i < k_shards * k_rows_per; ++i) {
            all_ids[static_cast<std::size_t>(i)] = i;
        }
        std::vector<std::byte> gathered(expected.size(), std::byte{0xAA});
        tbl.host.gather_rows_raw(all_ids, gathered.data());
        SEPPIA_TEST_CHECK(std::memcmp(gathered.data(), expected.data(), expected.size()) == 0);
    }

    {
        const seppia::test::TempDir tmp("seppia_ple_fp8_missing_scale");
        constexpr std::size_t k_bytes = 8u * 128u;
        std::vector<std::byte> payload(k_bytes, std::byte{0x38});
        const std::string hdr = "{\"" + pfx +
                                "weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[8,128],"
                                "\"data_offsets\":[0," +
                                std::to_string(k_bytes) + "]}}";
        write_st(tmp.child("model.safetensors"), hdr, payload);
        const weights::checkpoint::Bundle bundle(tmp.path());
        q4::PleTable tbl;
        SEPPIA_TEST_THROWS(q4::load_ple_table(tbl, pp_small, bundle, false), std::exception);
    }

    {
        const seppia::test::TempDir tmp("seppia_ple_fp8_zero_scale");
        constexpr std::size_t k_bytes = 8u * 128u;
        std::vector<std::byte> payload(k_bytes + 2u, std::byte{0});
        const std::string hdr = "{\"" + pfx +
                                "weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[8,128],"
                                "\"data_offsets\":[0," +
                                std::to_string(k_bytes) + "]},\"" + pfx +
                                "weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],"
                                "\"data_offsets\":[" +
                                std::to_string(k_bytes) + "," + std::to_string(k_bytes + 2u) +
                                "]}}";
        write_st(tmp.child("model.safetensors"), hdr, payload);
        const weights::checkpoint::Bundle bundle(tmp.path());
        q4::PleTable tbl;
        SEPPIA_TEST_THROWS(q4::load_ple_table(tbl, pp_small, bundle, false), std::exception);
    }
}

void test_ple_prefetch_worker_lifecycle() {
    const seppia::test::TempDir tmp("seppia_ple_prefetch_worker");
    constexpr int k_rows = 64;
    constexpr int k_cols = 128;
    constexpr int k_batch_rows = 16;
    const std::size_t row_bytes = static_cast<std::size_t>(k_cols) * sizeof(uint16_t);
    write_bf16_ple_safetensors(tmp.child("model.safetensors"), k_rows, k_cols);

    const weights::checkpoint::Bundle bundle(tmp.path());
    q4::PleTable tbl;
    SEPPIA_TEST_CHECK(q4::load_ple_table(tbl, make_small_ple_params(k_rows, k_cols), bundle, false));

    std::array<std::vector<std::byte>, 2> host_slots = {
        std::vector<std::byte>(k_batch_rows * row_bytes),
        std::vector<std::byte>(k_batch_rows * row_bytes),
    };
    std::array<std::vector<std::byte>, 2> dev_slots = {
        std::vector<std::byte>(k_batch_rows * row_bytes),
        std::vector<std::byte>(k_batch_rows * row_bytes),
    };

    {
        auto stage_fn = [](const weights::HostTablePrefetchJob& job, bool after_gather) {
            if (!after_gather) {
                if (job.host_dst != nullptr && job.copy_bytes > 0) {
                    std::memset(job.host_dst, 0xAA, job.copy_bytes);
                }
            } else if (job.dev_dst != nullptr && job.host_dst != nullptr && job.copy_bytes > 0) {
                std::memcpy(job.dev_dst, job.host_dst, job.copy_bytes);
            }
        };
        weights::HostTablePrefetchWorker worker(stage_fn);
        auto submit_chunk = [&](int slot, int chunk_idx) {
            std::vector<int32_t> ids(k_batch_rows);
            for (int i = 0; i < k_batch_rows; ++i) {
                ids[static_cast<std::size_t>(i)] = (chunk_idx * 7 + i * 3) % k_rows;
            }
            const auto s = static_cast<std::size_t>(slot);
            weights::HostTablePrefetchJob job{};
            job.slot = slot;
            job.table = &tbl.host;
            job.row_ids = ids;
            job.host_dst = host_slots[s].data();
            job.dev_dst = dev_slots[s].data();
            job.copy_bytes = host_slots[s].size();
            worker.submit(std::move(job));
            return ids;
        };

        std::array<std::vector<int32_t>, 2> expected_ids;
        expected_ids[0] = submit_chunk(0, 0);
        for (int chunk = 0; chunk < 16; ++chunk) {
            const int cur = chunk & 1;
            worker.wait_slot(cur);
            if (chunk + 1 < 16) {
                expected_ids[static_cast<std::size_t>(cur ^ 1)] = submit_chunk(cur ^ 1, chunk + 1);
            }
            const auto* got =
                reinterpret_cast<const uint16_t*>(dev_slots[static_cast<std::size_t>(cur)].data());
            const auto& ids = expected_ids[static_cast<std::size_t>(cur)];
            for (int i = 0; i < k_batch_rows; ++i) {
                for (int c = 0; c < k_cols; ++c) {
                    SEPPIA_TEST_EQ(
                        got[static_cast<std::size_t>(i) * k_cols + c],
                        static_cast<uint16_t>((ids[static_cast<std::size_t>(i)] << 8) | (c & 0xFF)));
                }
            }
        }
        worker.drain();

        weights::HostTablePrefetchJob oob_job{};
        oob_job.slot = 0;
        oob_job.table = &tbl.host;
        oob_job.row_ids = {k_rows + 5};
        oob_job.host_dst = host_slots[0].data();
        worker.submit(std::move(oob_job));
        SEPPIA_TEST_THROWS(worker.wait_slot(0), std::exception);

        const auto ok_ids = submit_chunk(0, 3);
        worker.wait_slot(0);
        SEPPIA_TEST_EQ(reinterpret_cast<const uint16_t*>(dev_slots[0].data())[0],
                       static_cast<uint16_t>(ok_ids[0] << 8));
        SEPPIA_TEST_THROWS(worker.wait_slot(2), std::exception);
    }

    for (int iter = 0; iter < 32; ++iter) {
        weights::HostTablePrefetchWorker ephemeral;
        const int s = iter & 1;
        weights::HostTablePrefetchJob job{};
        job.slot = s;
        job.table = &tbl.host;
        job.row_ids = {iter % k_rows, (iter + 1) % k_rows};
        job.host_dst = host_slots[static_cast<std::size_t>(s)].data();
        ephemeral.submit(std::move(job));
    }
}

void test_ple_params_split_gguf_reads_shard0_metadata() {
    test::TempDir tmp("seppia_ple_split_gguf");
    const std::filesystem::path s1 = tmp.child("qwen4-00001-of-00002.gguf");
    const std::filesystem::path s2 = tmp.child("qwen4-00002-of-00002.gguf");

    const std::array<uint64_t, 3> custom_mults{111111111ULL, 222222222ULL, 333333333ULL};
    std::array<uint64_t, 16> custom_offs{};
    std::array<uint64_t, 16> custom_vocs{};
    for (std::size_t h = 0; h < 16; ++h) {
        custom_offs[h] = h * 4096ULL;
        custom_vocs[h] = 4093ULL;
    }

    auto write_u64_arr = [](test::GgufWriter& w, std::string_view key,
                            std::span<const uint64_t> vals) {
        w.kv_header(key, weights::gguf::ValueType::array);
        w.pod<uint32_t>(static_cast<uint32_t>(weights::gguf::ValueType::uint64));
        w.pod<uint64_t>(static_cast<uint64_t>(vals.size()));
        for (uint64_t v : vals) w.pod<uint64_t>(v);
    };

    test::GgufWriter w1;
    w1.header(1, 6);
    w1.kv_str("general.architecture", "qwen4exp");
    w1.kv_u32("split.no", 0);
    w1.kv_u32("split.count", 2);
    write_u64_arr(w1, "qwen4exp.ple.layer_multipliers", custom_mults);
    write_u64_arr(w1, "qwen4exp.ple.head_offsets", custom_offs);
    write_u64_arr(w1, "qwen4exp.ple.head_vocab_sizes", custom_vocs);
    const std::array<float, 4> dummy_w{1.0f, 2.0f, 3.0f, 4.0f};
    w1.add_f32_tensor("token_embd.weight", {4}, dummy_w);
    w1.emit_tensors();
    w1.write_to(s1);

    test::GgufWriter w2;
    w2.header(1, 2);
    w2.kv_u32("split.no", 1);
    w2.kv_u32("split.count", 2);
    w2.add_f32_tensor("per_layer_token_embd.weight", {4}, dummy_w);
    w2.emit_tensors();
    w2.write_to(s2);

    const weights::checkpoint::Bundle bundle(s1);
    ModelConfig cfg{};
    cfg.vocab_size = 248320;
    cfg.ple_layer_idx = 1;
    cfg.ple_embed_dim = 2048;
    cfg.ple_ngram_size = 3;
    cfg.ple_heads_per_ngram = 8;
    const q4::PleParams pp = q4::PleParams::from_bundle(cfg, bundle);
    for (int i = 0; i < 3; ++i) {
        SEPPIA_TEST_EQ(pp.multipliers[static_cast<std::size_t>(i)],
                       custom_mults[static_cast<std::size_t>(i)]);
    }
    for (int h = 0; h < 16; ++h) {
        SEPPIA_TEST_EQ(pp.head_offsets[static_cast<std::size_t>(h)],
                       static_cast<uint32_t>(custom_offs[static_cast<std::size_t>(h)]));
        SEPPIA_TEST_EQ(pp.head_vocab_sizes[static_cast<std::size_t>(h)],
                       static_cast<uint32_t>(custom_vocs[static_cast<std::size_t>(h)]));
    }
}

void test_ct_nvfp4_and_storage_u8_guard() {
    SEPPIA_TEST_CHECK(!weights::storage_to_quant_format(weights::Storage::u8).has_value());
    SEPPIA_TEST_CHECK(!weights::storage_to_quant_format(weights::Storage::u8).has_value());

    test::TempDir tmp("seppia_qwen4_ct_nvfp4");
    const std::filesystem::path sf = tmp.child("model.safetensors");
    const std::string hdr =
        R"({"model.layers.0.self_attn.o_proj.weight_packed":{"dtype":"U8","shape":[16,8],"data_offsets":[0,128]},)"
        R"("model.layers.0.self_attn.o_proj.weight_scale":{"dtype":"F8_E4M3","shape":[16,1],"data_offsets":[128,144]},)"
        R"("model.layers.0.self_attn.o_proj.weight_global_scale":{"dtype":"F32","shape":[1],"data_offsets":[144,148]}})";
    std::ofstream out(sf, std::ios::binary);
    const uint64_t hdr_len = hdr.size();
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    std::vector<uint8_t> payload(148, 0u);
    const float gs = 4.0f;
    std::memcpy(payload.data() + 144, &gs, sizeof(gs));
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
    out.close();

    const weights::checkpoint::Bundle bundle(sf);
    const auto ct = weights::probe_ct_nvfp4(bundle, "model.layers.0.self_attn.o_proj");
    SEPPIA_TEST_CHECK(ct.has_value());
    SEPPIA_TEST_EQ(ct->weight, "model.layers.0.self_attn.o_proj.weight_packed");
    SEPPIA_TEST_EQ(ct->weight_scale, "model.layers.0.self_attn.o_proj.weight_scale");
    SEPPIA_TEST_EQ(ct->weight_global_scale, "model.layers.0.self_attn.o_proj.weight_global_scale");
    SEPPIA_TEST_CHECK(!weights::probe_ct_nvfp4(bundle, "model.layers.0.self_attn.q_proj").has_value());
}

void test_ple_path_override_duplicate_tensor() {
    test::TempDir tmp("seppia_qwen4_ple_override");
    const std::filesystem::path base_gguf = tmp.child("qwen4_base.gguf");
    const std::filesystem::path ple_gguf = tmp.child("qwen4_ple_override.gguf");

    const std::array<float, 4> embed_vals{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<float, 4> base_ple_vals{5.0f, 6.0f, 7.0f, 8.0f};
    const std::array<float, 8> ext_ple_vals{10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};

    {
        test::GgufWriter w;
        w.header(2, 1);
        w.kv_str("general.architecture", "qwen4exp");
        w.add_f32_tensor("token_embd.weight", {4}, embed_vals);
        w.add_f32_tensor("per_layer_token_embd.weight", {4}, base_ple_vals);
        w.emit_tensors();
        w.write_to(base_gguf);
    }
    {
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", "qwen4exp");
        w.add_f32_tensor("per_layer_token_embd.weight", {8}, ext_ple_vals);
        w.emit_tensors();
        w.write_to(ple_gguf);
    }

    const std::array<std::filesystem::path, 1> extras{ple_gguf};
    SEPPIA_TEST_THROWS(
        (void)weights::checkpoint::Bundle(base_gguf, extras, weights::checkpoint::BundleOptions{.allow_override = false}),
        std::runtime_error);

    const weights::checkpoint::Bundle overridden(base_gguf, extras,
                                        weights::checkpoint::BundleOptions{.allow_override = true});
    const weights::checkpoint::TensorInfo* ple = overridden.find("per_layer_token_embd.weight");
    SEPPIA_TEST_CHECK(ple != nullptr);
    SEPPIA_TEST_EQ(ple->bytes, ext_ple_vals.size() * sizeof(float));
    SEPPIA_TEST_CHECK(ple->external);
    const std::vector<float> got_ple = overridden.read_f32("per_layer_token_embd.weight");
    SEPPIA_TEST_EQ(got_ple.size(), ext_ple_vals.size());
    for (std::size_t i = 0; i < ext_ple_vals.size(); ++i) {
        SEPPIA_TEST_EQ(got_ple[i], ext_ple_vals[i]);
    }
    SEPPIA_TEST_CHECK(overridden.contains("token_embd.weight"));

    models::DetectedModel det{};
    det.family = models::ArchFamily::qwen4;
    det.config = ModelConfig::qwen4_35b_a3b();
    models::FootprintProbeInput in{};
    in.model_path = base_gguf;
    in.config = det.config;
    in.profile = mem::pick(gpu::Facts{}, mem::Preset::auto_pick, {}, det.config);
    in.host_table_path = ple_gguf;
    const mem::ModelFootprint fp = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp.aux_mmap_bytes, ext_ple_vals.size() * sizeof(float));
}

void test_spilled_moe_decode_routing_sweep() {
    constexpr int k_exp = q4::k_experts;
    constexpr int k_tk = q4::k_top_k;
    for (int live_slots : {0, 19, 40, 64, 120, 191, 192, 255, 256}) {
        for (int fetch_scratch : {8, 64}) {
            const bool active = live_slots < k_exp || fetch_scratch > 0;
            for (int tokens : {1, 8, 16, 20, 24, 32, 48}) {
                for (int decode_limit : {8, 32}) {
                    const bool use_prefill = nn::use_prefill_moe_path({
                        .is_prefill = false,
                        .tokens = tokens,
                        .decode_limit = decode_limit,
                        .cache_active = active,
                        .live_slots = live_slots,
                        .fetch_scratch_slots = fetch_scratch,
                        .experts = k_exp,
                        .top_k = k_tk,
                        .max_chunked_tokens = 128,
                    });
                    if (!use_prefill) {
                        SEPPIA_TEST_CHECK(!active || live_slots >= k_exp ||
                                          tokens * k_tk <= live_slots + fetch_scratch);
                    }
                    if (live_slots == 19 && fetch_scratch == 64) {
                        SEPPIA_TEST_EQ(use_prefill, tokens > 8);
                    }
                    if (live_slots == k_exp) {
                        SEPPIA_TEST_EQ(use_prefill, tokens > decode_limit);
                    }
                }
            }
        }
    }
    const bool q4_s8tc = weights::supports_s8tc_decode_shape(
        weights::QuantFormat::iq4_xs, weights::QuantFormat::q4_k, weights::GateUpLayout::split, 8,
        q4::k_hidden, q4::k_moe_inter, k_exp, k_tk);
    SEPPIA_TEST_CHECK(q4_s8tc);
    SEPPIA_TEST_CHECK(kernels::moe::can_split_moe_fill(
        8, 96, k_exp, 2, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(kernels::moe::can_split_moe_fill(
        5, 0, k_exp, 2, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        1, 96, k_exp, 2, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        16, 96, k_exp, 2, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, k_exp, k_exp, 2, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, k_exp, 1, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, k_exp, 4, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, k_exp, 2, {.fused_s8tc = false, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, k_exp, 2, {.fused_s8tc = q4_s8tc, .aux_ready = false, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, k_exp, 2, {.fused_s8tc = q4_s8tc, .aux_ready = true, .pdl = true}));
    auto check_prefill = [&](bool is_prefill, int tokens, int decode_limit, bool cache_active,
                             int live_slots, int fetch_scratch, bool allow_chunked = false) {
        return nn::use_prefill_moe_path({
            .is_prefill = is_prefill,
            .tokens = tokens,
            .decode_limit = decode_limit,
            .cache_active = cache_active,
            .live_slots = live_slots,
            .fetch_scratch_slots = fetch_scratch,
            .experts = k_exp,
            .top_k = k_tk,
            .allow_chunked_decode = allow_chunked,
            .max_chunked_tokens = 128,
        });
    };
    SEPPIA_TEST_CHECK(check_prefill(true, 1, 32, false, 256, 0));
    SEPPIA_TEST_CHECK(!check_prefill(false, 16, 32, false, 256, 0));
    SEPPIA_TEST_CHECK(check_prefill(false, 16, 32, true, 19, 64));
    SEPPIA_TEST_CHECK(check_prefill(false, 32, 32, true, 191, 64));
    SEPPIA_TEST_CHECK(!check_prefill(false, 32, 32, true, 192, 64));
    SEPPIA_TEST_CHECK(check_prefill(false, 64, 32, false, 256, 0, false));
    SEPPIA_TEST_CHECK(!check_prefill(false, 64, 32, false, 256, 0, true));
    SEPPIA_TEST_CHECK(!check_prefill(false, 128, 32, false, 256, 0, true));
    SEPPIA_TEST_CHECK(check_prefill(false, 129, 32, false, 256, 0, true));
    SEPPIA_TEST_CHECK(check_prefill(true, 64, 32, false, 256, 0, true));
}

void test_device_drafts_need_gpu_side_token_tables() {
    SEPPIA_TEST_CHECK(q4::supports_device_drafts(false, false, false));
    SEPPIA_TEST_CHECK(q4::supports_device_drafts(false, true, true));
    SEPPIA_TEST_CHECK(!q4::supports_device_drafts(false, true, false));
    SEPPIA_TEST_CHECK(!q4::supports_device_drafts(true, false, false));
    SEPPIA_TEST_CHECK(!q4::supports_device_drafts(true, true, true));
}

void test_qwen4_mtp_window_and_batch_keys() {
    alignas(16) uint8_t dummy_data[64]{};
    alignas(16) float dummy_scales[4]{1.0f, 1.0f, 1.0f, 1.0f};
    gpu::Facts sm86{};
    sm86.cc_major = 8;
    sm86.cc_minor = 6;
    gpu::Facts sm75{};
    sm75.cc_major = 7;
    sm75.cc_minor = 5;

    weights::Dense q8_split{};
    q8_split.data = dummy_data;
    q8_split.scales = dummy_scales;
    q8_split.rows = 2048;
    q8_split.cols = 2048;
    q8_split.format = weights::QuantFormat::q8_0;
    q8_split.layout = weights::DenseLayout::row_major;
    SEPPIA_TEST_CHECK(weights::supports_q8_tc_gemm_shape(q8_split, sm86));
    SEPPIA_TEST_CHECK(!weights::supports_q8_tc_gemm_shape(q8_split, sm75));

    weights::Dense q8_raw = q8_split;
    q8_raw.scales = nullptr;
    SEPPIA_TEST_CHECK(weights::supports_q8_tc_gemm_shape(q8_raw, sm86));

    weights::Dense q8_raw_bad_align = q8_raw;
    q8_raw_bad_align.data = dummy_data + 2;
    SEPPIA_TEST_CHECK(!weights::supports_q8_tc_gemm_shape(q8_raw_bad_align, sm86));

    weights::Dense q8_bad_align = q8_split;
    q8_bad_align.data = dummy_data + 1;
    SEPPIA_TEST_CHECK(!weights::supports_q8_tc_gemm_shape(q8_bad_align, sm86));

    weights::Dense q8_bad_cols = q8_split;
    q8_bad_cols.cols = 288;
    SEPPIA_TEST_CHECK(!weights::supports_q8_tc_gemm_shape(q8_bad_cols, sm86));

    SEPPIA_TEST_CHECK(weights::wgemm_q8_supported_shape(
        weights::QuantFormat::q6_k, weights::GateUpLayout::interleaved, true, 17, 512, 2048));
    SEPPIA_TEST_CHECK(weights::wgemm_q8_supported_shape(
        weights::QuantFormat::q3_k, weights::GateUpLayout::split, true, 64, 512, 256));
    SEPPIA_TEST_CHECK(weights::wgemm_q8_supported_shape(
        weights::QuantFormat::q8_0, weights::GateUpLayout::interleaved, false, 33, 256, 128));
    SEPPIA_TEST_CHECK(!weights::wgemm_q8_supported_shape(
        weights::QuantFormat::q8_0, weights::GateUpLayout::nongated, true, 33, 256, 256));
    SEPPIA_TEST_CHECK(weights::wgemm_q8_supported_shape(
        weights::QuantFormat::mxfp4, weights::GateUpLayout::split, true, 33, 3072, 4096, true));
    SEPPIA_TEST_CHECK(weights::wgemm_q8_supported_shape(
        weights::QuantFormat::mxfp4, weights::GateUpLayout::interleaved, true, 33, 3072, 4096,
        true));
    SEPPIA_TEST_CHECK(weights::wgemm_q8_supported_shape(
        weights::QuantFormat::mxfp4, weights::GateUpLayout::nongated, true, 33, 1536, 4096,
        false));
    SEPPIA_TEST_CHECK(!weights::wgemm_q8_supported_shape(
        weights::QuantFormat::mxfp4, weights::GateUpLayout::nongated, true, 33, 1536, 4096, true));
    SEPPIA_TEST_CHECK(!weights::wgemm_q8_supported_shape(
        weights::QuantFormat::mxfp4, weights::GateUpLayout::split, true, 33, 3072, 4096, false));
    SEPPIA_TEST_CHECK(weights::wgemm_q8_supported_shape(
        weights::QuantFormat::mxfp4, weights::GateUpLayout::interleaved, false, 33, 4096, 1536,
        false));
    SEPPIA_TEST_CHECK(!weights::wgemm_q8_supported_shape(
        weights::QuantFormat::mxfp4, weights::GateUpLayout::split, true, 33, 3072, 192, true));
    SEPPIA_TEST_CHECK(weights::supports_s8tc_decode_shape(
        weights::QuantFormat::iq4_xs, weights::QuantFormat::iq4_xs,
        weights::GateUpLayout::interleaved, 64, 2048, 512, 256, 8));
    SEPPIA_TEST_CHECK(!weights::supports_s8tc_decode_shape(
        weights::QuantFormat::iq4_xs, weights::QuantFormat::iq4_xs,
        weights::GateUpLayout::interleaved, 65, 2048, 512, 256, 8));
    SEPPIA_TEST_CHECK(!weights::supports_s8tc_decode_shape(
        weights::QuantFormat::iq4_xs, weights::QuantFormat::iq4_xs,
        weights::GateUpLayout::nongated, 32, 2048, 512, 256, 8));

    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(0), 1);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(1), 1);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(2), 2);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(3), 4);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(4), 4);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(5), 8);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(8), 8);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(9), 12);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(12), 12);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(13), 16);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(16), 16);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(17), 24);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(25), 32);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(33), 48);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(49), 64);
    SEPPIA_TEST_EQ(spec::bucket_mtp_batch_slots(64), 64);
    SEPPIA_TEST_EQ(q4::k_max_step_rows, 128);
    SEPPIA_TEST_EQ(q4::pick_step_row_bucket(64), 64);
    SEPPIA_TEST_EQ(q4::pick_step_row_bucket(65), 80);
    SEPPIA_TEST_EQ(q4::pick_step_row_bucket(96), 96);
    SEPPIA_TEST_EQ(q4::pick_step_row_bucket(128), 128);
    SEPPIA_TEST_CHECK(q4::valid_solo_commit(128, 64));
    SEPPIA_TEST_CHECK(q4::should_chunk_fp8_decode_a16(false, true, 96, 32));

    SEPPIA_TEST_EQ(spec::mtp_slot_caps_bytes(100, 200, 0, 50, 256), std::size_t{768});
    SEPPIA_TEST_EQ(spec::mtp_slot_caps_bytes(100, 200, 12, 50, 256), std::size_t{1024});

    spec::MtpWindow w{.max_ctx = 64, .pos_base = 100};
    SEPPIA_TEST_EQ(w.remaining_from(99), 0);
    SEPPIA_TEST_EQ(w.remaining_from(100), 64);
    SEPPIA_TEST_EQ(w.remaining_from(160), 4);
    SEPPIA_TEST_EQ(w.remaining_from(163), 1);
    SEPPIA_TEST_EQ(w.remaining_from(164), 0);

    const spec::MtpGraphKey base{
        .mode = spec::MtpGraphMode::batch_propose,
        .accepted = 0,
        .steps = 4,
        .draft_vocab = 248320,
        .taps_ptr = nullptr,
        .exec_slots = 4,
        .stochastic = false,
    };
    spec::MtpGraphKey diff_mode = base;
    diff_mode.mode = spec::MtpGraphMode::propose_full;
    spec::MtpGraphKey diff_acc = base;
    diff_acc.accepted = 2;
    spec::MtpGraphKey diff_steps = base;
    diff_steps.steps = 3;
    spec::MtpGraphKey diff_vocab = base;
    diff_vocab.draft_vocab = 16384;
    spec::MtpGraphKey diff_slots = base;
    diff_slots.exec_slots = 8;
    spec::MtpGraphKey diff_stoch = base;
    diff_stoch.stochastic = true;
    SEPPIA_TEST_CHECK(base == base);
    SEPPIA_TEST_CHECK(!(base == diff_mode));
    SEPPIA_TEST_CHECK(!(base == diff_acc));
    SEPPIA_TEST_CHECK(!(base == diff_steps));
    SEPPIA_TEST_CHECK(!(base == diff_vocab));
    SEPPIA_TEST_CHECK(!(base == diff_slots));
    SEPPIA_TEST_CHECK(!(base == diff_stoch));
}

void test_mrope_positions_and_incremental_delta() {
    const std::array<q4::MropeImageSpan, 1> img_256{{{.token_pos = 10, .grid_h = 8, .grid_w = 8}}};
    const q4::MropePositions p256 = q4::build_mrope_positions(0, 102, 0, img_256);
    SEPPIA_TEST_EQ(p256.base_pos, 0);
    SEPPIA_TEST_EQ(p256.rope_pos_delta, -56);
    SEPPIA_TEST_EQ(p256.thw.size(), std::size_t{102} * 3u);
    SEPPIA_TEST_EQ(p256.thw[9u * 3u + 0u], 9);
    SEPPIA_TEST_EQ(p256.thw[10u * 3u + 0u], 10);
    SEPPIA_TEST_EQ(p256.thw[10u * 3u + 1u], 10);
    SEPPIA_TEST_EQ(p256.thw[10u * 3u + 2u], 10);
    SEPPIA_TEST_EQ(p256.thw[73u * 3u + 0u], 10);
    SEPPIA_TEST_EQ(p256.thw[73u * 3u + 1u], 17);
    SEPPIA_TEST_EQ(p256.thw[73u * 3u + 2u], 17);
    SEPPIA_TEST_EQ(p256.thw[74u * 3u + 0u], 18);
    SEPPIA_TEST_EQ(p256.thw[101u * 3u + 0u], 45);

    const std::array<q4::MropeImageSpan, 1> img_wide{
        {{.token_pos = 10, .grid_h = 2, .grid_w = 94}}};
    const q4::MropePositions pwide = q4::build_mrope_positions(0, 227, 0, img_wide);
    SEPPIA_TEST_EQ(pwide.base_pos, 0);
    SEPPIA_TEST_EQ(pwide.rope_pos_delta, -94);

    const std::array<q4::MropeImageSpan, 2> both_imgs{{
        {.token_pos = 10, .grid_h = 8, .grid_w = 8},
        {.token_pos = 110, .grid_h = 2, .grid_w = 94},
    }};
    const q4::MropePositions single = q4::build_mrope_positions(0, 320, 0, both_imgs);
    SEPPIA_TEST_EQ(single.rope_pos_delta, -150);

    const q4::MropePositions turn1 = q4::build_mrope_positions(0, 96, 0, img_256);
    SEPPIA_TEST_EQ(turn1.rope_pos_delta, -56);
    const std::array<q4::MropeImageSpan, 1> img2_only{
        {{.token_pos = 110, .grid_h = 2, .grid_w = 94}}};
    const q4::MropePositions turn2 =
        q4::build_mrope_positions(96, 320 - 96, turn1.rope_pos_delta, img2_only);
    SEPPIA_TEST_EQ(turn2.base_pos, 96);
    SEPPIA_TEST_EQ(turn2.rope_pos_delta, single.rope_pos_delta);
    SEPPIA_TEST_EQ(turn2.thw.size(), std::size_t{320 - 96} * 3u);
    for (int pos = 96; pos < 320; ++pos) {
        for (std::size_t axis = 0; axis < 3u; ++axis) {
            SEPPIA_TEST_EQ(turn2.thw[static_cast<std::size_t>(pos - 96) * 3u + axis],
                           single.thw[static_cast<std::size_t>(pos) * 3u + axis]);
        }
    }

    const q4::MropePositions text_followup =
        q4::build_mrope_positions(96, 24, turn1.rope_pos_delta, {});
    SEPPIA_TEST_EQ(text_followup.base_pos, 96);
    SEPPIA_TEST_EQ(text_followup.rope_pos_delta, turn1.rope_pos_delta);
    SEPPIA_TEST_EQ(text_followup.thw.size(), std::size_t{24} * 3u);
    SEPPIA_TEST_EQ(text_followup.thw[0], 40);

    const q4::MropePositions full_list_resumed =
        q4::build_mrope_positions(96, 320 - 96, 0, both_imgs);
    SEPPIA_TEST_EQ(full_list_resumed.base_pos, 0);
    SEPPIA_TEST_EQ(full_list_resumed.rope_pos_delta, single.rope_pos_delta);
    SEPPIA_TEST_CHECK(full_list_resumed.thw == single.thw);
}

void test_qwen4_prefill_scratch_probe_finalize_allocate_parity() {
    const models::Family* fam = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(fam != nullptr);
    SEPPIA_TEST_EQ(fam->caps.max_dflash2_cascade_passes, 2);

    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    models::FootprintProbeInput pin{};
    pin.config = cfg;
    pin.profile.prefill_chunk_tokens = 4096;
    pin.profile.precision.kv = kv::Format::int8;
    const mem::ModelFootprint fp = fam->probe_footprint(pin);
    const std::size_t expected_2k = std::size_t{2048} * static_cast<std::size_t>(cfg.hidden) * 56u;
    const std::size_t expected_4k = std::size_t{4096} * static_cast<std::size_t>(cfg.hidden) * 56u;
    SEPPIA_TEST_EQ(fp.prefill.minimum_bytes, expected_2k);
    SEPPIA_TEST_EQ(fp.prefill.preferred_bytes - fp.prefill.minimum_bytes,
                   expected_4k - expected_2k);

    models::FootprintProbeInput pin2k = pin;
    pin2k.profile.prefill_chunk_tokens = 2048;
    const mem::ModelFootprint fp2k = fam->probe_footprint(pin2k);
    SEPPIA_TEST_EQ(models::step_down_prefill_chunk(4096, 512), 3072);
    SEPPIA_TEST_EQ(models::step_down_prefill_chunk(3072, 512), 2048);
    SEPPIA_TEST_EQ(models::step_down_prefill_chunk(2048, 512), 1024);
    SEPPIA_TEST_EQ(models::step_down_prefill_chunk(1024, 512), 512);
    SEPPIA_TEST_EQ(models::step_down_prefill_chunk(3500, 512), 3072);
    SEPPIA_TEST_EQ(models::step_down_prefill_chunk(1024, 2048), 2048);
}

void test_modelopt_nvfp4_radixark_qwen4_bundle() {
    const test::TempDir tmp("seppia_qwen4_radixark_nvfp4");
    const std::filesystem::path dir = tmp.child("ckpt");
    test::write_text_file(
        dir / "config.json",
        R"({"model_type":"qwen4_moe","image_token_id":248056,"text_config":{"model_type":"qwen4_moe_text",
            "hidden_size":256,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,
            "head_dim":64,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,
            "num_experts":4,"num_experts_per_tok":2,"vocab_size":512,"rope_theta":10000000.0,
            "partial_rotary_factor":0.25,"rms_norm_eps":1e-6,"full_attention_interval":4,
            "hc_count":4,"hc_lowrank":64,"linear_num_key_heads":4,"linear_num_value_heads":8,
            "linear_key_head_dim":32,"linear_conv_kernel_dim":4,"indexer_n_heads":2,
            "indexer_head_dim":32,"indexer_budget":256,"indexer_compress_ratio":4,
            "ple_layer_ids":[2],"ple_embed_dim":256,"ngram_size":3,"heads_per_ngram":8,
            "ple_conv_kernel_size":4,"eos_token_id":[248044],"mtp":{"num_hidden_layers":1}}})");

    const std::vector<std::byte> embed_bf16(std::size_t{512} * 256 * 2, std::byte{0});
    const std::vector<std::byte> head_bf16(std::size_t{512} * 256 * 2, std::byte{0});
    const std::vector<std::byte> dense_u8(std::size_t{256} * 128, std::byte{0x12});
    const std::vector<std::byte> dense_sc(std::size_t{256} * 16, std::byte{0x38});
    const float f_w2 = 0.25f;
    const float f_in = 0.5f;
    const std::span<const std::byte> b_w2(reinterpret_cast<const std::byte*>(&f_w2), sizeof(f_w2));
    const std::span<const std::byte> b_in(reinterpret_cast<const std::byte*>(&f_in), sizeof(f_in));

    const std::vector<std::byte> exp_u8(std::size_t{64} * 128, std::byte{0x34});
    const std::vector<std::byte> exp_sc(std::size_t{64} * 16, std::byte{0x38});
    const std::vector<std::byte> exp_down_u8(std::size_t{256} * 32, std::byte{0x56});
    const std::vector<std::byte> exp_down_sc(std::size_t{256} * 4, std::byte{0x38});

    const std::vector<std::byte> ple_s0(std::size_t{16} * 128, std::byte{0x38});
    const std::vector<std::byte> ple_s1(std::size_t{16} * 128, std::byte{0x38});
    const uint16_t ple_sc_bf16 = 0x3ba8u;
    const std::span<const std::byte> ple_sc_bytes(
        reinterpret_cast<const std::byte*>(&ple_sc_bf16), sizeof(ple_sc_bf16));

    const std::vector<std::byte> mtp_bf16(std::size_t{64} * 256 * 2, std::byte{0});

    std::vector<weights::safetensors::WriteTensor> tensors;
    tensors.push_back({"model.language_model.embed_tokens.weight", weights::Storage::bf16,
                       {512, 256}, embed_bf16});
    tensors.push_back({"lm_head.weight", weights::Storage::bf16, {512, 256}, head_bf16});

    const std::string q_pfx = "model.language_model.layers.0.self_attn.q_proj.";
    tensors.push_back({q_pfx + "input_scale", weights::Storage::f32, {}, b_in});
    tensors.push_back({q_pfx + "weight", weights::Storage::u8, {256, 128}, dense_u8});
    tensors.push_back({q_pfx + "weight_scale", weights::Storage::fp8_e4m3, {256, 16}, dense_sc});
    tensors.push_back({q_pfx + "weight_scale_2", weights::Storage::f32, {}, b_w2});

    for (int e = 0; e < 4; ++e) {
        const std::string ep =
            "model.language_model.layers.0.mlp.experts." + std::to_string(e) + ".";
        for (const char* proj : {"gate_proj", "up_proj"}) {
            const std::string pp = ep + proj + ".";
            tensors.push_back({pp + "input_scale", weights::Storage::f32, {}, b_in});
            tensors.push_back({pp + "weight", weights::Storage::u8, {64, 128}, exp_u8});
            tensors.push_back({pp + "weight_scale", weights::Storage::fp8_e4m3, {64, 16}, exp_sc});
            tensors.push_back({pp + "weight_scale_2", weights::Storage::f32, {}, b_w2});
        }
        const std::string dp = ep + "down_proj.";
        tensors.push_back({dp + "input_scale", weights::Storage::f32, {}, b_in});
        tensors.push_back({dp + "weight", weights::Storage::u8, {256, 32}, exp_down_u8});
        tensors.push_back({dp + "weight_scale", weights::Storage::fp8_e4m3, {256, 4}, exp_down_sc});
        tensors.push_back({dp + "weight_scale_2", weights::Storage::f32, {}, b_w2});
    }

    const std::string ple_pfx =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    tensors.push_back({ple_pfx + "shard_0.weight", weights::Storage::fp8_e4m3, {16, 128}, ple_s0});
    tensors.push_back({ple_pfx + "shard_1.weight", weights::Storage::fp8_e4m3, {16, 128}, ple_s1});
    tensors.push_back({ple_pfx + "weight_scale", weights::Storage::bf16, {1}, ple_sc_bytes});

    tensors.push_back({"mtp.fc.weight", weights::Storage::bf16, {64, 256}, mtp_bf16});
    tensors.push_back(
        {"mtp.layers.0.mlp.experts.0.gate_proj.weight", weights::Storage::bf16, {64, 256}, mtp_bf16});

    weights::safetensors::write_file(dir / "model.safetensors", tensors);

    const models::DetectedModel det = models::detect_model(dir);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(det.config.has_mtp);

    const weights::checkpoint::Bundle bundle(dir);
    const auto nv_dense =
        weights::probe_nvfp4_dense(bundle, "model.language_model.layers.0.self_attn.q_proj");
    SEPPIA_TEST_CHECK(nv_dense.has_value());
    SEPPIA_TEST_CHECK(!nv_dense->invert_global);
    const weights::Nvfp4DenseScales sc = weights::read_nvfp4_dense_scales(bundle, *nv_dense);
    SEPPIA_TEST_EQ(sc.global_scale, f_w2);
    SEPPIA_TEST_EQ(sc.act_scale, f_in);

    for (int e = 0; e < 4; ++e) {
        const std::string ep =
            "model.language_model.layers.0.mlp.experts." + std::to_string(e) + ".";
        for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
            const auto mo = weights::probe_modelopt_nvfp4(bundle, ep + proj);
            SEPPIA_TEST_CHECK(mo.has_value());
            SEPPIA_TEST_EQ(weights::read_scalar_f32(bundle, mo->weight_global_scale), f_w2);
            SEPPIA_TEST_EQ(weights::read_nvfp4_input_scale(bundle, mo->input_scale, false), f_in);
        }
    }

    gpu::Facts facts{};
    facts.cc_major = 8;
    facts.cc_minor = 9;
    facts.sms = 128;
    facts.vram_bytes = std::size_t{24} << 30;
    facts.has_fp8 = true;
    models::FootprintProbeInput fp_in{};
    fp_in.model_path = dir;
    fp_in.config = det.config;
    fp_in.facts = facts;
    fp_in.profile = mem::pick(facts, mem::Preset::auto_pick, {}, det.config);
    const mem::ModelFootprint fp = models::probe_footprint(det, fp_in);
    SEPPIA_TEST_CHECK(!fp.moe_layers.empty());
    SEPPIA_TEST_CHECK(fp.moe_layers[0].expert_slab_bytes > 0);
    SEPPIA_TEST_EQ(fp.aux_mmap_bytes, ple_s0.size() + ple_s1.size());
    SEPPIA_TEST_EQ(fp_in.profile.precision.dense, weights::QuantFormat::int8);
    SEPPIA_TEST_EQ(fp.lm_head_bytes, 512u * 256u + 512u * sizeof(float));

    q4::PleTable ple_tbl;
    const q4::PleParams pp = make_small_ple_params(32, 128);
    SEPPIA_TEST_CHECK(q4::load_ple_table(ple_tbl, pp, bundle, false));
    SEPPIA_TEST_CHECK(ple_tbl.storage == weights::Storage::fp8_e4m3);
    SEPPIA_TEST_EQ(ple_tbl.host.total_rows(), uint64_t{32});
    SEPPIA_TEST_EQ(ple_tbl.fp8_scale, 0.005126953125f);
    SEPPIA_TEST_EQ(ple_tbl.host.total_bytes(), fp.aux_mmap_bytes);
}

void test_fp8_decode_a16_chunk_policy() {
    constexpr int k_fp8_a16_max_m = 32;
    SEPPIA_TEST_CHECK(!q4::should_chunk_fp8_decode_a16(true, true, 48, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(!q4::should_chunk_fp8_decode_a16(true, true, 64, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(!q4::should_chunk_fp8_decode_a16(false, false, 48, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(!q4::should_chunk_fp8_decode_a16(false, true, 1, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(!q4::should_chunk_fp8_decode_a16(false, true, 16, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(!q4::should_chunk_fp8_decode_a16(false, true, 32, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(q4::should_chunk_fp8_decode_a16(false, true, 33, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(q4::should_chunk_fp8_decode_a16(false, true, 48, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(q4::should_chunk_fp8_decode_a16(false, true, 64, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(q4::should_chunk_fp8_decode_a16(false, true, 128, k_fp8_a16_max_m));
    SEPPIA_TEST_CHECK(!q4::should_chunk_fp8_decode_a16(false, true, 129, k_fp8_a16_max_m));
}

void test_qwen4_probe_mega_rollback_and_sampler_parity() {
    test::TempDir tmp("seppia_q4_probe_mega");
    const auto gguf_path = tmp.child("qwen4.gguf");
    write_synthetic_qwen4_gguf(gguf_path);

    const models::DetectedModel det = models::detect_model(gguf_path);
    SEPPIA_TEST_EQ(det.family, models::ArchFamily::qwen4);
    const ModelConfig& cfg = det.config;
    const bool has_ple = cfg.ple_layer_idx >= 0;

    gpu::Facts facts{};
    facts.cc_major = 8;
    facts.cc_minor = 6;
    facts.sms = 82;
    facts.vram_bytes = std::size_t{24} << 30;
    facts.has_fp8 = false;

    const auto probe_for = [&](kv::Format fmt) {
        models::FootprintProbeInput in{};
        in.model_path = gguf_path;
        in.config = cfg;
        in.facts = facts;
        in.profile = mem::pick(facts, mem::Preset::auto_pick, {}, cfg);
        in.profile.precision.kv = fmt;
        return models::probe_footprint(det, in);
    };

    const mem::ModelFootprint fp_int8 = probe_for(kv::Format::int8);
    const mem::ModelFootprint fp_seal4 = probe_for(kv::Format::seal4);

    const q4::MegaRollbackLayout layout_int8 =
        q4::plan_mega_rollback_arena(cfg, kv::Format::int8, has_ple);
    const q4::MegaRollbackLayout layout_seal4 =
        q4::plan_mega_rollback_arena(cfg, kv::Format::seal4, has_ple);
    SEPPIA_TEST_EQ(layout_int8.total_bytes,
                   q4::mega_rollback_arena_bytes(cfg, kv::Format::int8, has_ple));
    SEPPIA_TEST_EQ(layout_seal4.total_bytes,
                   q4::mega_rollback_arena_bytes(cfg, kv::Format::seal4, has_ple));
    SEPPIA_TEST_EQ(layout_seal4.total_bytes % q4::MegaRollbackLayout::k_align_bytes,
                   std::size_t{0});
    SEPPIA_TEST_EQ(layout_seal4.seal_offset % q4::MegaRollbackLayout::k_align_bytes,
                   std::size_t{0});
    SEPPIA_TEST_CHECK(layout_seal4.total_bytes > layout_int8.total_bytes);
    SEPPIA_TEST_EQ(fp_seal4.decode_scratch_bytes - fp_int8.decode_scratch_bytes,
                   layout_seal4.total_bytes - layout_int8.total_bytes);

    SEPPIA_TEST_EQ(
        fp_int8.bytes_per_verify_row,
        q4::estimate_spec_verify_row_bytes(cfg, kv::Format::int8, has_ple, 0) +
            nn::sampler_per_verify_row_bytes(cfg.vocab_size));
    SEPPIA_TEST_EQ(
        fp_seal4.bytes_per_verify_row,
        q4::estimate_spec_verify_row_bytes(cfg, kv::Format::seal4, has_ple, 0) +
            nn::sampler_per_verify_row_bytes(cfg.vocab_size));
    SEPPIA_TEST_EQ(
        fp_int8.bytes_per_slot_state,
        fp_int8.bytes_per_checkpoint + nn::sampler_per_slot_state_bytes(cfg.vocab_size));
    SEPPIA_TEST_EQ(
        fp_seal4.bytes_per_slot_state,
        fp_seal4.bytes_per_checkpoint + nn::sampler_per_slot_state_bytes(cfg.vocab_size));
}

void test_q8_workspace_and_gdn_stash_footprint_accounting() {
    const std::size_t q8_ws = kernels::dense::q8_workspace_bytes();
    SEPPIA_TEST_CHECK(q8_ws > (std::size_t{4} << 20));

    models::FootprintProbeInput pin{};
    pin.config = ModelConfig::qwen4_35b_a3b();
    pin.profile.prefill_chunk_tokens = 4096;
    pin.profile.precision.kv = kv::Format::fp8;
    const mem::ModelFootprint std_fp = models::probe_standard_footprint(pin);
    SEPPIA_TEST_CHECK(std_fp.decode_scratch_bytes >= (std::size_t{64} << 20) + q8_ws);

    const models::Family* q4_fam = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(q4_fam != nullptr);
    const mem::ModelFootprint q4_fp = q4_fam->probe_footprint(pin);
    const std::size_t q4_base = std::max<std::size_t>(
        std::size_t{144} << 20, static_cast<std::size_t>(pin.config.hidden) * 16384u);
    const std::size_t sampler_logits_extra =
        static_cast<std::size_t>(pin.config.vocab_size) * sizeof(float);
    SEPPIA_TEST_CHECK(q4_fp.decode_scratch_bytes >= q4_base + q8_ws + sampler_logits_extra);
    const mem::PoolConfig solo_pool{.max_slots = 1, .max_spec_verify_rows = 48};
    const mem::PoolConfig batch_pool{.max_slots = 8, .max_spec_verify_rows = 128};
    SEPPIA_TEST_CHECK(!q4_fp.warm_graphs.empty());
    SEPPIA_TEST_EQ(q4_fp.warm_graphs,
                   q4::warm_graph_profile({.has_sparse_attn = true, .staged_ple = true}));
    SEPPIA_TEST_EQ(q4_fp.min_verify_rows, 0);

    models::FootprintProbeInput pin_drafter = pin;
    pin_drafter.has_drafter = true;
    const mem::ModelFootprint q4_fp_draft = q4_fam->probe_footprint(pin_drafter);
    SEPPIA_TEST_EQ(q4_fp_draft.decode_scratch_bytes - q4_fp.decode_scratch_bytes,
                   static_cast<std::size_t>(q4::k_max_decode_m + 1) * sampler_logits_extra);
    SEPPIA_TEST_EQ(q4_fp_draft.warm_graphs,
                   q4::warm_graph_profile({.has_drafter = true,
                                           .record_taps = true,
                                           .use_trees = true,
                                           .has_sparse_attn = true,
                                           .staged_ple = true}));
    SEPPIA_TEST_CHECK(mem::count_warm_graphs(q4_fp_draft.warm_graphs, batch_pool, true) >
                      mem::count_warm_graphs(q4_fp.warm_graphs, batch_pool, false));
    SEPPIA_TEST_EQ(q4_fp_draft.min_verify_rows, q4::k_tight_gdn_stash_rows);

    const models::Family* q35_fam = models::find_family(models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(q35_fam != nullptr);
    models::FootprintProbeInput q35_in{};
    q35_in.config = ModelConfig::qwen35_35b_a3b();
    q35_in.profile.prefill_chunk_tokens = 2048;
    q35_in.profile.precision.kv = kv::Format::fp8;
    const mem::ModelFootprint q35_fp = q35_fam->probe_footprint(q35_in);
    SEPPIA_TEST_CHECK(q35_fp.decode_scratch_bytes >= (std::size_t{128} << 20) + q8_ws);
    SEPPIA_TEST_CHECK(!q35_fp.warm_graphs.empty());
    models::FootprintProbeInput q35_draft_in = q35_in;
    q35_draft_in.has_drafter = true;
    const mem::ModelFootprint q35_fp_draft = q35_fam->probe_footprint(q35_draft_in);
    SEPPIA_TEST_CHECK(mem::count_warm_graphs(q35_fp_draft.warm_graphs, batch_pool, true) >
                      mem::count_warm_graphs(q35_fp.warm_graphs, batch_pool, false));

    const models::Family* mg_fam = models::find_family(models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(mg_fam != nullptr);
    models::FootprintProbeInput mg_in{};
    mg_in.config = mg_fam->default_config();
    mg_in.profile.prefill_chunk_tokens = 1;
    const mem::ModelFootprint mg_fp = mg_fam->probe_footprint(mg_in);
    SEPPIA_TEST_CHECK(mg_fp.aliases_prefill_decode_scratch);
    SEPPIA_TEST_CHECK(mg_fp.prefill.minimum_bytes >= (std::size_t{128} << 20) + q8_ws);
    SEPPIA_TEST_CHECK(!mg_fp.warm_graphs.empty());
    models::FootprintProbeInput mg_draft_in = mg_in;
    mg_draft_in.has_drafter = true;
    const mem::ModelFootprint mg_fp_draft = mg_fam->probe_footprint(mg_draft_in);
    SEPPIA_TEST_CHECK(mem::count_warm_graphs(mg_fp_draft.warm_graphs, solo_pool, true) >
                      mem::count_warm_graphs(mg_fp.warm_graphs, solo_pool, false));

    for (models::ArchFamily fam_id :
         {models::ArchFamily::inkling2, models::ArchFamily::nemochonk,
          models::ArchFamily::deepseek}) {
        const models::Family* fam = models::find_family(fam_id);
        SEPPIA_TEST_CHECK(fam != nullptr);
        models::FootprintProbeInput fin{};
        fin.config = fam->default_config();
        fin.profile.prefill_chunk_tokens = 2048;
        const mem::ModelFootprint fp_base = fam->probe_footprint(fin);
        SEPPIA_TEST_CHECK(!fp_base.warm_graphs.empty());
        fin.has_drafter = true;
        const mem::ModelFootprint fp_draft = fam->probe_footprint(fin);
        SEPPIA_TEST_CHECK(mem::count_warm_graphs(fp_draft.warm_graphs, solo_pool, true) >
                          mem::count_warm_graphs(fp_base.warm_graphs, solo_pool, false));
    }
}

void test_issue663c_gdn_stash_ssot_no_cliff_or_double_count() {
    const models::Family* q4_fam = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(q4_fam != nullptr);
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();

    for (const int max_slots : {1, 4, 8}) {
        for (const int fitted_verify : {0, 1, 8, 48, 128}) {
            const int no_draft = q4::resolve_gdn_stash_rows(max_slots, fitted_verify, false);
            const int with_draft = q4::resolve_gdn_stash_rows(max_slots, fitted_verify, true);
            SEPPIA_TEST_EQ(no_draft, std::min(q4::k_max_step_rows, std::max(max_slots, fitted_verify)));
            SEPPIA_TEST_EQ(with_draft, std::min(q4::k_max_step_rows,
                                                std::max({max_slots, fitted_verify,
                                                          q4::k_tight_gdn_stash_rows})));
        }
    }
    SEPPIA_TEST_EQ(q4::resolve_gdn_stash_rows(1, 0, false), 1);
    SEPPIA_TEST_EQ(q4::resolve_gdn_stash_rows(1, 0, true), 48);
    SEPPIA_TEST_EQ(q4::resolve_gdn_stash_rows(8, 128, true), 128);

    const std::size_t row_fp8 = q4::gdn_stash_row_bytes(cfg, kv::Format::fp8, true);
    const std::size_t row_seal4 = q4::gdn_stash_row_bytes(cfg, kv::Format::seal4, true);
    SEPPIA_TEST_CHECK(row_fp8 > 0);
    SEPPIA_TEST_CHECK(row_seal4 > row_fp8);
    const std::size_t scratch_row = q4::decode_scratch_row_bytes(cfg);
    SEPPIA_TEST_EQ(q4::estimate_spec_verify_row_bytes(cfg, kv::Format::fp8, true, 0),
                   row_fp8 + static_cast<std::size_t>(cfg.vocab_size) * sizeof(float) +
                       scratch_row);
    SEPPIA_TEST_EQ(q4::estimate_spec_verify_row_bytes(cfg, kv::Format::fp8, true, 5),
                   row_fp8 + static_cast<std::size_t>(cfg.vocab_size) * sizeof(float) +
                       scratch_row +
                       std::size_t{5} * static_cast<std::size_t>(cfg.hidden) * sizeof(uint16_t));

    std::size_t prev_decode_scratch = 0;
    for (const std::size_t vram_gib : {std::size_t{12}, std::size_t{16}, std::size_t{24},
                                       std::size_t{96}}) {
        models::FootprintProbeInput pin{};
        pin.config = cfg;
        pin.facts.vram_bytes = vram_gib << 30;
        pin.profile.prefill_chunk_tokens = 4096;
        pin.profile.precision.kv = kv::Format::fp8;
        pin.has_drafter = true;
        const mem::ModelFootprint fp = q4_fam->probe_footprint(pin);
        if (prev_decode_scratch == 0) {
            prev_decode_scratch = fp.decode_scratch_bytes;
        } else {
            SEPPIA_TEST_EQ(fp.decode_scratch_bytes, prev_decode_scratch);
        }
        SEPPIA_TEST_EQ(fp.min_verify_rows, q4::k_tight_gdn_stash_rows);
        SEPPIA_TEST_EQ(fp.max_prefill_chunk_tokens, 4096);
        SEPPIA_TEST_EQ(fp.min_prefill_chunk_tokens, q4::k_min_vram_clamped_chunk);
        models::FootprintProbeInput pin_min = pin;
        pin_min.profile.prefill_chunk_tokens = fp.min_prefill_chunk_tokens;
        const mem::ModelFootprint fp_min = q4_fam->probe_footprint(pin_min);
        SEPPIA_TEST_EQ(fp.prefill.minimum_bytes, fp_min.prefill.preferred_bytes);
    }

    models::FootprintProbeInput pin_nodraft{};
    pin_nodraft.config = cfg;
    pin_nodraft.facts.vram_bytes = std::size_t{24} << 30;
    pin_nodraft.profile.prefill_chunk_tokens = 4096;
    pin_nodraft.profile.precision.kv = kv::Format::fp8;
    pin_nodraft.has_drafter = false;
    const mem::ModelFootprint fp_nodraft = q4_fam->probe_footprint(pin_nodraft);
    SEPPIA_TEST_EQ(fp_nodraft.warm_graphs,
                   q4::warm_graph_profile({.has_sparse_attn = true, .staged_ple = true}));
    SEPPIA_TEST_EQ(fp_nodraft.min_verify_rows, 0);
}

void test_dense_no_splitk_non_fp8_m1_guard() {
    weights::Dense qkv_w{};
    qkv_w.format = weights::QuantFormat::bf16;
    qkv_w.layout = weights::DenseLayout::row_major;
    qkv_w.rows = 1536;
    qkv_w.cols = 5120;
    SEPPIA_TEST_CHECK(!q4::dense_no_splitk_non_fp8(qkv_w, 1, 128));
    SEPPIA_TEST_CHECK(!q4::dense_no_splitk_non_fp8(qkv_w, 4, 128));

    weights::Dense ba_w = qkv_w;
    ba_w.rows = 64;
    SEPPIA_TEST_CHECK(!q4::dense_no_splitk_non_fp8(ba_w, 1, 128));
    SEPPIA_TEST_CHECK(!q4::dense_no_splitk_non_fp8(ba_w, 1, 82));

    weights::Dense wide_w = qkv_w;
    wide_w.rows = 4096;
    SEPPIA_TEST_CHECK(q4::dense_no_splitk_non_fp8(wide_w, 1, 128));
}

void test_qwen4_exl3_indexer_k_proj_lora_and_hybrid_spill_moe_lora() {
    test::TempDir tmp("seppia_qwen4_707_708");
    ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    cfg.num_layers = 4;
    cfg.full_attn_interval = 4;
    cfg.hidden = 128;
    cfg.inter_size = 64;
    cfg.shared_inter_size = 64;
    cfg.experts = 8;
    cfg.top_k = 2;
    cfg.vocab_size = 256;
    cfg.ple_layer_idx = -1;

    const int full_layer = 3;
    const int idx_q_rows =
        (cfg.indexer_q_heads > 0 ? cfg.indexer_q_heads : q4::k_idx_q_heads) *
        (cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : q4::k_idx_head_dim);
    const int idx_k_rows =
        (cfg.indexer_kv_heads > 0 ? cfg.indexer_kv_heads : q4::k_idx_kv_heads) *
        (cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : q4::k_idx_head_dim);
    SEPPIA_TEST_EQ(idx_q_rows, 512);
    SEPPIA_TEST_EQ(idx_k_rows, 128);

    const auto make_peft_dir = [&](const std::string& name, std::string_view suffix, int out_rows) {
        const std::filesystem::path dir = tmp.child(name);
        std::filesystem::create_directories(dir);
        test::write_text_file(dir / "adapter_config.json",
                              R"({"r": 8, "lora_alpha": 8, "use_rslora": false})");
        const std::vector<std::byte> a_bytes(
            static_cast<std::size_t>(8) * static_cast<std::size_t>(cfg.hidden) * 2u,
            std::byte{0x3F});
        const std::vector<std::byte> b_bytes(
            static_cast<std::size_t>(out_rows) * static_cast<std::size_t>(8) * 2u,
            std::byte{0x3F});
        const std::string stem =
            "base_model.model.model.layers." + std::to_string(full_layer) + "." + std::string(suffix);
        const std::vector<weights::safetensors::WriteTensor> ts = {
            {stem + ".lora_A.weight", weights::Storage::bf16,
             {int64_t{8}, static_cast<int64_t>(cfg.hidden)}, a_bytes},
            {stem + ".lora_B.weight", weights::Storage::bf16,
             {static_cast<int64_t>(out_rows), int64_t{8}}, b_bytes},
        };
        weights::safetensors::write_file(dir / "adapter_model.safetensors", ts);
        return dir;
    };

    const std::filesystem::path lora_q = make_peft_dir("lora_q", "self_attn.indexer.q_proj", idx_q_rows);
    const std::filesystem::path lora_k = make_peft_dir("lora_k", "self_attn.indexer.k_proj", idx_k_rows);
    const std::vector<std::byte> stub(16, std::byte{0});

    const std::filesystem::path bf16_dir = tmp.child("qwen4_bf16");
    std::filesystem::create_directories(bf16_dir);
    const std::vector<weights::safetensors::WriteTensor> bf16_ts = {
        {"model.embed_tokens.weight", weights::Storage::bf16, {2, 4}, stub},
        {"model.layers.3.self_attn.indexer.index_qk_proj.weight", weights::Storage::bf16, {2, 4},
         stub},
    };
    weights::safetensors::write_file(bf16_dir / "model.safetensors", bf16_ts);
    const std::filesystem::path exl3_dir = tmp.child("qwen4_exl3");
    std::filesystem::create_directories(exl3_dir);
    const std::vector<std::byte> suh_b(8, std::byte{0});
    const std::vector<weights::safetensors::WriteTensor> exl3_ts = {
        {"model.embed_tokens.weight", weights::Storage::bf16, {2, 4}, stub},
        {"model.layers.3.self_attn.indexer.index_qk_proj.trellis", weights::Storage::i16, {2, 4},
         stub},
        {"model.layers.3.self_attn.indexer.index_qk_proj.suh", weights::Storage::f16, {4}, suh_b},
        {"model.layers.3.self_attn.indexer.index_qk_proj.svh", weights::Storage::f16, {4}, suh_b},
    };
    weights::safetensors::write_file(exl3_dir / "model.safetensors", exl3_ts);

    for (const std::filesystem::path& ckpt : {bf16_dir, exl3_dir}) {
        const weights::checkpoint::Bundle bundle(ckpt);
        const std::string key = "model.layers.3.self_attn.indexer.index_qk_proj.weight";
        {
            const lora::File files[] = {{lora_q, 1.0f}};
            const lora::Stack st = q4::open_adapters(bundle, cfg, files, false);
            const lora::HostFactors hf = lora::read_host(st, key);
            SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
            SEPPIA_TEST_EQ(hf.items[0].row_offset, 0);
            SEPPIA_TEST_EQ(hf.items[0].out_rows, idx_q_rows);
        }
        {
            const lora::File files[] = {{lora_k, 1.0f}};
            const lora::Stack st = q4::open_adapters(bundle, cfg, files, false);
            const lora::HostFactors hf = lora::read_host(st, key);
            SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
            SEPPIA_TEST_EQ(hf.items[0].row_offset, 512);
            SEPPIA_TEST_EQ(hf.items[0].out_rows, idx_k_rows);
        }
    }

    const std::filesystem::path gguf_path = tmp.child("qwen4_tiny.gguf");
    write_synthetic_qwen4_gguf(gguf_path);
    {
        const weights::checkpoint::Bundle bundle(gguf_path);
        const lora::File files[] = {{lora_k, 1.0f}};
        const lora::Stack st = q4::open_adapters(bundle, cfg, files, false);
        const lora::HostFactors hf = lora::read_host(st, "blk.3.indexer.k_proj.weight");
        SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
        SEPPIA_TEST_EQ(hf.items[0].row_offset, 0);
        SEPPIA_TEST_EQ(hf.items[0].out_rows, idx_k_rows);
    }

    const std::filesystem::path moe_gguf = tmp.child("qwen4_moe_spill.gguf");
    {
        const std::vector<std::byte> embed_b(
            static_cast<std::size_t>(cfg.vocab_size) * static_cast<std::size_t>(cfg.hidden) * 2u,
            std::byte{0});
        const std::vector<std::byte> q8_w13(
            static_cast<std::size_t>(cfg.experts) * static_cast<std::size_t>(2 * cfg.inter_size) *
                static_cast<std::size_t>(cfg.hidden / 32) * 34u,
            std::byte{0});
        const std::vector<std::byte> q8_w2(
            static_cast<std::size_t>(cfg.experts) * static_cast<std::size_t>(cfg.hidden) *
                static_cast<std::size_t>(cfg.inter_size / 32) * 34u,
            std::byte{0});
        test::GgufWriter w;
        w.header(1u + 2u * static_cast<uint64_t>(cfg.num_layers), 12);
        w.kv_str("general.architecture", "qwen4exp");
        w.kv_u32("qwen4exp.embedding_length", static_cast<uint32_t>(cfg.hidden));
        w.kv_u32("qwen4exp.block_count", static_cast<uint32_t>(cfg.num_layers));
        w.kv_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(cfg.q_heads));
        w.kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(cfg.kv_heads));
        w.kv_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(cfg.head_dim));
        w.kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(cfg.experts));
        w.kv_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(cfg.top_k));
        w.kv_u32("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(cfg.inter_size));
        w.kv_u32("qwen4exp.expert_shared_feed_forward_length",
                 static_cast<uint32_t>(cfg.shared_inter_size));
        w.kv_u32("qwen4exp.full_attention_interval", static_cast<uint32_t>(cfg.full_attn_interval));
        w.kv_u32("qwen4exp.vocab_size", static_cast<uint32_t>(cfg.vocab_size));
        const std::array<uint64_t, 2> emb_ne{static_cast<uint64_t>(cfg.hidden),
                                             static_cast<uint64_t>(cfg.vocab_size)};
        w.add_tensor("token_embd.weight", emb_ne, test::GgufWriter::k_ggml_bf16, embed_b);
        const std::array<uint64_t, 3> w13_ne{static_cast<uint64_t>(cfg.hidden),
                                             static_cast<uint64_t>(2 * cfg.inter_size),
                                             static_cast<uint64_t>(cfg.experts)};
        const std::array<uint64_t, 3> w2_ne{static_cast<uint64_t>(cfg.inter_size),
                                            static_cast<uint64_t>(cfg.hidden),
                                            static_cast<uint64_t>(cfg.experts)};
        for (int il = 0; il < cfg.num_layers; ++il) {
            const std::string gp = "blk." + std::to_string(il) + ".";
            w.add_tensor(gp + "ffn_gate_up_exps.weight", w13_ne, test::GgufWriter::k_ggml_q8_0,
                         q8_w13);
            w.add_tensor(gp + "ffn_down_exps.weight", w2_ne, test::GgufWriter::k_ggml_q8_0, q8_w2);
        }
        w.emit_tensors();
        w.write_to(moe_gguf);
    }

    const std::filesystem::path moe_lora_dir = tmp.child("moe_lora_3d");
    std::filesystem::create_directories(moe_lora_dir);
    test::write_text_file(moe_lora_dir / "adapter_config.json",
                          R"({"r": 4, "lora_alpha": 4, "use_rslora": false})");
    {
        const std::vector<std::byte> a3d(
            static_cast<std::size_t>(cfg.experts) * 4u * static_cast<std::size_t>(cfg.hidden) * 2u,
            std::byte{0x3F});
        const std::vector<std::byte> b3d(
            static_cast<std::size_t>(cfg.experts) * static_cast<std::size_t>(cfg.inter_size) * 4u * 2u,
            std::byte{0x3F});
        const std::vector<weights::safetensors::WriteTensor> moe_ts = {
            {"base_model.model.model.layers.0.mlp.experts.gate_proj.lora_A.weight",
             weights::Storage::bf16,
             {static_cast<int64_t>(cfg.experts), int64_t{4}, static_cast<int64_t>(cfg.hidden)}, a3d},
            {"base_model.model.model.layers.0.mlp.experts.gate_proj.lora_B.weight",
             weights::Storage::bf16,
             {static_cast<int64_t>(cfg.experts), static_cast<int64_t>(cfg.inter_size), int64_t{4}}, b3d},
        };
        weights::safetensors::write_file(moe_lora_dir / "adapter_model.safetensors", moe_ts);
    }

    const models::Family* q4_fam = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(q4_fam != nullptr);
    models::FootprintProbeInput pin{};
    pin.model_path = moe_gguf;
    pin.config = cfg;
    pin.facts.cc_major = 8;
    pin.facts.cc_minor = 9;
    pin.facts.has_fp8 = true;
    pin.facts.vram_bytes = std::size_t{24} << 30;
    pin.profile = mem::pick(pin.facts, mem::Preset::auto_pick);
    pin.profile.vision_mode = gpu::VisionMode::off;
    pin.loras = {{moe_lora_dir, 1.0f}};
    mem::ModelFootprint fp_moe = q4_fam->probe_footprint(pin);
    SEPPIA_TEST_CHECK(fp_moe.supports_cpu_miss_compute);
    SEPPIA_TEST_CHECK(fp_moe.has_moe_lora);

    pin.loras = {{lora_k, 1.0f}};
    mem::ModelFootprint fp_dense = q4_fam->probe_footprint(pin);
    SEPPIA_TEST_CHECK(fp_dense.supports_cpu_miss_compute);
    SEPPIA_TEST_CHECK(!fp_dense.has_moe_lora);

    for (auto& layer : fp_moe.moe_layers) {
        layer.expert_slab_bytes = std::size_t{128} << 20;
    }
    for (auto& layer : fp_dense.moe_layers) {
        layer.expert_slab_bytes = std::size_t{128} << 20;
    }
    mem::HostSnapshot host{};
    host.mem.total_bytes = std::size_t{64} << 30;
    host.mem.available_bytes = std::size_t{48} << 30;
    host.mem.commit_available_bytes = std::size_t{48} << 30;
    host.pin_limit_bytes = std::size_t{32} << 30;
    host.pin_headroom_bytes = std::size_t{32} << 30;
    host.usable_physical_cores = 16;
    host.supports_avx2 = true;
    mem::DeviceSnapshot gpu_snap{};
    gpu_snap.device_id = 0;
    gpu_snap.total_vram_bytes = std::size_t{4} << 30;
    gpu_snap.cuda_free_bytes = std::size_t{3} << 30;
    gpu_snap.vmm_granularity_bytes = std::size_t{2} << 20;
    gpu_snap.facts = pin.facts;
    gpu_snap.facts.vram_bytes = gpu_snap.total_vram_bytes;
    const std::array<mem::DeviceSnapshot, 1> gpus{gpu_snap};

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 2048};
    req.max_batch_slots = 1;
    req.kv_format = kv::Format::fp8;
    req.has_dynamic_moe_lora = false;

    req.spill_mode = SpillMode::auto_pick;
    const mem::MemoryPlan p_auto_moe = mem::plan(gpus, host, fp_moe, req);
    SEPPIA_TEST_CHECK(p_auto_moe.is_feasible);
    SEPPIA_TEST_EQ(p_auto_moe.resolved_spill_mode, SpillMode::gpu);

    req.spill_mode = SpillMode::hybrid;
    const mem::MemoryPlan p_hyb_moe = mem::plan(gpus, host, fp_moe, req);
    SEPPIA_TEST_CHECK(!p_hyb_moe.is_feasible);
    SEPPIA_TEST_CHECK(p_hyb_moe.reject_reason.find("dynamic MoE LoRA") != std::string::npos);

    const mem::MemoryPlan p_hyb_dense = mem::plan(gpus, host, fp_dense, req);
    SEPPIA_TEST_CHECK(p_hyb_dense.is_feasible);
    SEPPIA_TEST_EQ(p_hyb_dense.resolved_spill_mode, SpillMode::hybrid);
}

void test_gqa_dense_slot_and_balanced_s8tc_chunks_and_warm_profile() {
    for (int rows : {16, 24, 32, 48}) {
        const auto plan = kernels::attn::plan_gqa_decode_paged(8, rows, 0, false, false);
        SEPPIA_TEST_CHECK(plan.use_dense_slot);
    }
    SEPPIA_TEST_CHECK(!kernels::attn::plan_gqa_decode_paged(8, 24, 24, false, false).use_dense_slot);

    SEPPIA_TEST_EQ(q4::balanced_chunk_count(32, 31), 2);
    SEPPIA_TEST_EQ(q4::balanced_chunk_size(32, 31, 0), 16);
    SEPPIA_TEST_EQ(q4::balanced_chunk_size(32, 31, 1), 16);
    for (int cap : {3, 4, 16, 31, 32}) {
        for (int tokens = 2; tokens <= 128; ++tokens) {
            const int n = q4::balanced_chunk_count(tokens, cap);
            SEPPIA_TEST_CHECK(n >= 1);
            int sum = 0;
            for (int ci = 0; ci < n; ++ci) {
                const int cm = q4::balanced_chunk_size(tokens, cap, ci);
                SEPPIA_TEST_CHECK(cm >= 2);
                SEPPIA_TEST_CHECK(cm <= cap);
                sum += cm;
            }
            SEPPIA_TEST_EQ(sum, tokens);
        }
    }

    const mem::WarmGraphProfile uva_prof = q4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
        .staged_ple = false,
    });
    const mem::WarmGraphProfile staged_prof = q4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
        .staged_ple = true,
    });
    SEPPIA_TEST_CHECK(uva_prof.extra_solo_graphs > staged_prof.extra_solo_graphs);
    SEPPIA_TEST_CHECK(staged_prof.extra_verify_solo_graphs > uva_prof.extra_verify_solo_graphs);
}

void test_decode_linear_chunk_rows_and_dispatch_parity() {
    constexpr int k_fp8_strip = kernels::dense::k_fp8_decode_strip_m;
    constexpr int k_batch_strip = kernels::dense::k_max_batch_decode_m;
    static_assert(k_fp8_strip == 16);
    static_assert(k_batch_strip == 32);

    const std::array<weights::QuantFormat, 7> formats = {
        weights::QuantFormat::fp8,    weights::QuantFormat::q8_0,  weights::QuantFormat::q5_k,
        weights::QuantFormat::bf16,   weights::QuantFormat::int8,  weights::QuantFormat::mxfp8,
        weights::QuantFormat::nvfp4,
    };
    for (weights::QuantFormat fmt : formats) {
        for (int rows : {0, 1, 8, 16, 17, 32, 33, 48, 64, 96, 128, 129, 256}) {
            SEPPIA_TEST_EQ(q4::decode_linear_chunk_rows(true, fmt, rows), 0);
        }
        SEPPIA_TEST_EQ(q4::decode_linear_chunk_rows(false, fmt, 0), 0);
        SEPPIA_TEST_EQ(q4::decode_linear_chunk_rows(false, fmt, q4::k_max_step_rows + 1), 0);
    }

    for (int rows : {1, 8, 16}) {
        SEPPIA_TEST_EQ(q4::decode_linear_chunk_rows(false, weights::QuantFormat::fp8, rows), 0);
    }
    for (int rows : {17, 24, 32, 48, 64, 96, 128}) {
        SEPPIA_TEST_EQ(q4::decode_linear_chunk_rows(false, weights::QuantFormat::fp8, rows),
                       k_fp8_strip);
    }

    for (weights::QuantFormat fmt :
         {weights::QuantFormat::q8_0, weights::QuantFormat::q5_k, weights::QuantFormat::bf16,
          weights::QuantFormat::int8, weights::QuantFormat::mxfp8, weights::QuantFormat::nvfp4}) {
        for (int rows : {1, 8, 16, 32}) {
            SEPPIA_TEST_EQ(q4::decode_linear_chunk_rows(false, fmt, rows), 0);
        }
        for (int rows : {33, 48, 64, 96, 128}) {
            SEPPIA_TEST_EQ(q4::decode_linear_chunk_rows(false, fmt, rows), k_batch_strip);
        }
    }

    alignas(16) static constexpr std::byte k_weight_buf[64]{};
    alignas(16) static constexpr std::byte k_scale_buf[64]{};
    auto make_weight = [&](weights::QuantFormat fmt, weights::DenseLayout layout, int out_rows,
                           int in_cols) {
        weights::Dense w{};
        w.data = k_weight_buf;
        w.scales =
            (fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::int8 ||
             fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::nvfp4)
                ? k_scale_buf
                : nullptr;
        w.rows = out_rows;
        w.cols = in_cols;
        w.format = fmt;
        w.layout = layout;
        if (fmt == weights::QuantFormat::nvfp4) {
            w.act.scale = 1.0f;
        }
        return w;
    };

    const std::array<weights::Dense, 7> test_weights = {
        make_weight(weights::QuantFormat::q8_0, weights::DenseLayout::row_major, 9216, 2048),
        make_weight(weights::QuantFormat::q5_k, weights::DenseLayout::s8tc_16x32, 12288, 2048),
        make_weight(weights::QuantFormat::fp8, weights::DenseLayout::row_major, 9216, 2048),
        make_weight(weights::QuantFormat::int8, weights::DenseLayout::row_major, 9216, 2048),
        make_weight(weights::QuantFormat::mxfp8, weights::DenseLayout::row_major, 9216, 2048),
        make_weight(weights::QuantFormat::nvfp4, weights::DenseLayout::row_major, 9216, 2048),
        make_weight(weights::QuantFormat::bf16, weights::DenseLayout::row_major, 9216, 2048),
    };

    auto make_facts = [](int cc_major, int cc_minor, int sms) {
        gpu::Facts facts{};
        facts.cc_major = cc_major;
        facts.cc_minor = cc_minor;
        facts.sms = sms;
        facts.smem_block_optin_bytes = 101376;
        facts.vram_bytes = std::size_t{24} << 30;
        facts.has_fp8 = (cc_major > 8) || (cc_major == 8 && cc_minor >= 9);
        facts.has_block_scaled_mma = (cc_major >= 12);
        return facts;
    };

    const std::array<gpu::Facts, 3> gpu_profiles = {
        make_facts(8, 6, 82),
        make_facts(8, 9, 128),
        make_facts(12, 0, 170),
    };

    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    for (const gpu::Facts& facts : gpu_profiles) {
        const gpu::Paths paths =
            mem::pick(facts, mem::Preset::auto_pick, {}, cfg).precision.paths;
        for (const weights::Dense& weight : test_weights) {
            const int ref_rows =
                (weight.format == weights::QuantFormat::fp8) ? k_fp8_strip : k_batch_strip;
            const nn::LinearPath ref_path = nn::pick_linear_path({.w = weight,
                                                                  .rows = ref_rows,
                                                                  .facts = facts,
                                                                  .paths = paths,
                                                                  .prefer_a16_decode = true});
            const nn::LinearStepPlan ref_step = nn::pick_linear_step(
                {.w = weight,
                 .rows = ref_rows,
                 .facts = facts,
                 .paths = paths,
                 .prefer_a16_decode = true},
                0);
            SEPPIA_TEST_CHECK(ref_path != nn::LinearPath::fp8_dequant);
            SEPPIA_TEST_CHECK(ref_step.path != nn::LinearPath::fp8_dequant);

            for (int rows : {48, 64, 96, 128}) {
                const int chunk = q4::decode_linear_chunk_rows(false, weight.format, rows);
                SEPPIA_TEST_EQ(chunk, ref_rows);
                const nn::LinearPath chunk_path = nn::pick_linear_path({.w = weight,
                                                                        .rows = chunk,
                                                                        .facts = facts,
                                                                        .paths = paths,
                                                                        .prefer_a16_decode = true});
                SEPPIA_TEST_EQ(chunk_path, ref_path);
                SEPPIA_TEST_CHECK(chunk_path != nn::LinearPath::fp8_dequant);

                const nn::LinearStepPlan step_plan = nn::pick_linear_step(
                    {.w = weight,
                     .rows = rows,
                     .facts = facts,
                     .paths = paths,
                     .prefer_a16_decode = true},
                    chunk);
                SEPPIA_TEST_EQ(step_plan.path, ref_step.path);
                SEPPIA_TEST_CHECK(step_plan.step <= chunk);
                SEPPIA_TEST_CHECK(step_plan.path != nn::LinearPath::fp8_dequant);
            }
        }

        if (facts.has_fp8) {
            const weights::Dense& q8_row_major = test_weights[0];
            const nn::LinearPath unchunked_64 =
                nn::pick_linear_path({.w = q8_row_major,
                                      .rows = 64,
                                      .facts = facts,
                                      .paths = paths,
                                      .prefer_a16_decode = true});
            SEPPIA_TEST_EQ(unchunked_64, nn::LinearPath::fp8_dequant);
            const nn::LinearPath chunked_64 = nn::pick_linear_path(
                {.w = q8_row_major,
                 .rows = q4::decode_linear_chunk_rows(false, q8_row_major.format, 64),
                 .facts = facts,
                 .paths = paths,
                 .prefer_a16_decode = true});
            SEPPIA_TEST_EQ(chunked_64, nn::LinearPath::bf16_dequant);
        }
    }
}

void test_solo_verify_mode_sparse_qsa_linear_guard() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const int ratio = cfg.indexer_compress_ratio;
    const int budget = cfg.indexer_budget;
    SEPPIA_TEST_EQ(ratio, 4);
    SEPPIA_TEST_EQ(budget, 2048);
    SEPPIA_TEST_EQ(q4::k_max_decode_m, 8);

    for (int pos : {0, 2040}) {
        const bool sparse_qsa = (pos + q4::k_max_decode_m) > budget;
        SEPPIA_TEST_CHECK(!sparse_qsa);
        const spec::VerifyMode greedy_mode = q4::plan_solo_verify_mode(q4::SoloVerifyModeInput{
            .supports_tree = true,
            .fast_greedy = true,
            .fast_topk = false,
            .dense_tree = true,
            .sealed_kv_wide_ready = true,
            .pos = pos,
            .indexer_compress_ratio = ratio,
            .wants_sparse_qsa = sparse_qsa,
        });
        SEPPIA_TEST_CHECK(greedy_mode.allow_branching_tree);
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::tree_greedy));
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::tree_dense));
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::solo_mega_graph));
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::wide_linear_verify));
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::sealed_kv_wide));
        SEPPIA_TEST_EQ(greedy_mode.prepared_wide_rows, -1);
    }

    for (int pos : {2041, 2048, 3920, 3923, 3924, 32768}) {
        const bool sparse_qsa = (pos + q4::k_max_decode_m) > budget;
        SEPPIA_TEST_CHECK(sparse_qsa);
        const spec::VerifyMode greedy_mode = q4::plan_solo_verify_mode(q4::SoloVerifyModeInput{
            .supports_tree = true,
            .fast_greedy = true,
            .fast_topk = false,
            .dense_tree = true,
            .sealed_kv_wide_ready = true,
            .pos = pos,
            .indexer_compress_ratio = ratio,
            .wants_sparse_qsa = sparse_qsa,
        });
        SEPPIA_TEST_CHECK(!greedy_mode.allow_branching_tree);
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::tree_greedy));
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::solo_mega_graph));
        SEPPIA_TEST_CHECK(spec::has_cap(greedy_mode.caps, spec::VerifyCaps::wide_linear_verify));
        SEPPIA_TEST_EQ(greedy_mode.prepared_wide_rows, -1);

        const spec::VerifyMode sampled_mode = q4::plan_solo_verify_mode(q4::SoloVerifyModeInput{
            .supports_tree = true,
            .fast_greedy = false,
            .fast_topk = true,
            .dense_tree = true,
            .sealed_kv_wide_ready = false,
            .pos = pos,
            .indexer_compress_ratio = ratio,
            .wants_sparse_qsa = sparse_qsa,
        });
        SEPPIA_TEST_CHECK(!sampled_mode.allow_branching_tree);
        SEPPIA_TEST_CHECK(spec::has_cap(sampled_mode.caps, spec::VerifyCaps::tree_topk));
        SEPPIA_TEST_CHECK(spec::has_cap(sampled_mode.caps, spec::VerifyCaps::wide_sampled));
        SEPPIA_TEST_CHECK(!spec::has_cap(sampled_mode.caps, spec::VerifyCaps::sealed_kv_wide));
        SEPPIA_TEST_EQ(sampled_mode.prepared_wide_rows, mem::k_max_pruned_batch_rows);

        const spec::VerifyMode no_tree_mode = q4::plan_solo_verify_mode(q4::SoloVerifyModeInput{
            .supports_tree = false,
            .fast_greedy = true,
            .fast_topk = false,
            .dense_tree = true,
            .sealed_kv_wide_ready = true,
            .pos = pos,
            .indexer_compress_ratio = ratio,
            .wants_sparse_qsa = sparse_qsa,
        });
        SEPPIA_TEST_CHECK(!no_tree_mode.allow_branching_tree);
        SEPPIA_TEST_CHECK(!spec::has_cap(no_tree_mode.caps, spec::VerifyCaps::tree_greedy));
        SEPPIA_TEST_CHECK(!spec::has_cap(no_tree_mode.caps, spec::VerifyCaps::solo_mega_graph));
        SEPPIA_TEST_CHECK(spec::has_cap(no_tree_mode.caps, spec::VerifyCaps::wide_linear_verify));
    }

    const spec::VerifyMode wide_ratio_far = q4::plan_solo_verify_mode(q4::SoloVerifyModeInput{
        .supports_tree = true,
        .fast_greedy = true,
        .fast_topk = false,
        .dense_tree = true,
        .sealed_kv_wide_ready = true,
        .pos = 2048,
        .indexer_compress_ratio = 16,
        .wants_sparse_qsa = true,
    });
    SEPPIA_TEST_CHECK(wide_ratio_far.allow_branching_tree);

    const spec::VerifyMode wide_ratio_boundary = q4::plan_solo_verify_mode(q4::SoloVerifyModeInput{
        .supports_tree = true,
        .fast_greedy = true,
        .fast_topk = false,
        .dense_tree = true,
        .sealed_kv_wide_ready = true,
        .pos = 2056,
        .indexer_compress_ratio = 16,
        .wants_sparse_qsa = true,
    });
    SEPPIA_TEST_CHECK(!wide_ratio_boundary.allow_branching_tree);
}

void test_qwen4_solo_tree_capability_seam_and_embed_host_parity() {
    const nn::HeadSampleQuery pruned_q{
        .m = q4::k_max_decode_m,
        .top_k = 1,
        .pruned_max_m = 8,
        .pruned_max_k = 64,
        .has_pruned = true,
    };
    const q4::SoloTreeVerifyInput base{
        .kv_resident_active = false,
        .drafter_supports_tree = true,
        .embed_on_host = false,
        .tree_ple_ok = true,
        .tree_kv_ok = true,
        .has_modifiers = false,
        .head_query = pruned_q,
        .dense_tree = true,
    };

    SEPPIA_TEST_CHECK(q4::can_solo_tree_verify(base));
    SEPPIA_TEST_CHECK(q4::allows_solo_fastpath(base));

    {
        q4::SoloTreeVerifyInput host_embed = base;
        host_embed.embed_on_host = true;
        SEPPIA_TEST_CHECK(!q4::can_solo_tree_verify(host_embed));
        SEPPIA_TEST_CHECK(!q4::allows_solo_fastpath(host_embed));
    }
    {
        q4::SoloTreeVerifyInput with_modifiers = base;
        with_modifiers.has_modifiers = true;
        with_modifiers.dense_tree = false;
        SEPPIA_TEST_CHECK(!q4::can_solo_tree_verify(with_modifiers));
        SEPPIA_TEST_CHECK(!q4::allows_solo_fastpath(with_modifiers));
    }
    {
        q4::SoloTreeVerifyInput no_ple_ring = base;
        no_ple_ring.tree_ple_ok = false;
        SEPPIA_TEST_CHECK(!q4::can_solo_tree_verify(no_ple_ring));
        SEPPIA_TEST_CHECK(!q4::allows_solo_fastpath(no_ple_ring));
    }
    {
        q4::SoloTreeVerifyInput bad_kv = base;
        bad_kv.tree_kv_ok = false;
        SEPPIA_TEST_CHECK(!q4::can_solo_tree_verify(bad_kv));
        SEPPIA_TEST_CHECK(!q4::allows_solo_fastpath(bad_kv));
    }
    {
        q4::SoloTreeVerifyInput no_head = base;
        no_head.dense_tree = false;
        no_head.head_query.has_pruned = false;
        SEPPIA_TEST_CHECK(!q4::can_solo_tree_verify(no_head));
        SEPPIA_TEST_CHECK(!q4::allows_solo_fastpath(no_head));
    }
    {
        q4::SoloTreeVerifyInput kv_res = base;
        kv_res.kv_resident_active = true;
        SEPPIA_TEST_CHECK(!q4::can_solo_tree_verify(kv_res));
        SEPPIA_TEST_CHECK(!q4::allows_solo_fastpath(kv_res));
    }
    {
        q4::SoloTreeVerifyInput wide_suffix = base;
        wide_suffix.drafter_supports_tree = false;
        wide_suffix.embed_on_host = true;
        wide_suffix.has_modifiers = true;
        SEPPIA_TEST_CHECK(!q4::can_solo_tree_verify(wide_suffix));
        SEPPIA_TEST_CHECK(q4::allows_solo_fastpath(wide_suffix));

        wide_suffix.kv_resident_active = true;
        SEPPIA_TEST_CHECK(!q4::allows_solo_fastpath(wide_suffix));
    }

    for (bool embed_on_host : {false, true}) {
        for (bool has_modifiers : {false, true}) {
            q4::SoloTreeVerifyInput in = base;
            in.embed_on_host = embed_on_host;
            in.has_modifiers = has_modifiers;
            in.dense_tree = !has_modifiers;
            const bool can_tree = q4::can_solo_tree_verify(in);
            const spec::VerifyMode mode = q4::plan_solo_verify_mode(q4::SoloVerifyModeInput{
                .supports_tree = can_tree,
                .fast_greedy = !has_modifiers,
                .fast_topk = false,
                .dense_tree = in.dense_tree,
                .sealed_kv_wide_ready = true,
                .pos = 2048,
                .indexer_compress_ratio = 4,
                .wants_sparse_qsa = true,
            });
            SEPPIA_TEST_EQ(q4::allows_solo_fastpath(in), can_tree);
            SEPPIA_TEST_EQ(spec::has_cap(mode.caps, spec::VerifyCaps::tree_greedy), can_tree);
            SEPPIA_TEST_EQ(spec::has_cap(mode.caps, spec::VerifyCaps::solo_mega_graph), can_tree);
        }
    }
}

void test_s2_single_logits_exact_warm_graph_count_and_wide_solo_buckets() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const std::size_t expected_scratch =
        static_cast<std::size_t>(cfg.hidden) * q4::k_decode_scratch_bf16_hidden_vecs *
        sizeof(uint16_t);
    SEPPIA_TEST_EQ(q4::decode_scratch_row_bytes(cfg), expected_scratch);
    ModelConfig double_vocab = cfg;
    double_vocab.vocab_size = cfg.vocab_size * 2;
    SEPPIA_TEST_EQ(q4::decode_scratch_row_bytes(double_vocab), expected_scratch);
    const std::size_t single_vocab_bytes =
        static_cast<std::size_t>(cfg.vocab_size) * sizeof(float);
    SEPPIA_TEST_EQ(q4::estimate_spec_verify_row_bytes(double_vocab, kv::Format::fp8, true, 0) -
                       q4::estimate_spec_verify_row_bytes(cfg, kv::Format::fp8, true, 0),
                   single_vocab_bytes);

    for (const mem::SoloWideMode mode :
         {mem::SoloWideMode::none, mem::SoloWideMode::cascade_16,
          mem::SoloWideMode::wide_suffix}) {
        const auto buckets = mem::solo_wide_warm_buckets(mode);
        for (const int raw_cap : {8, 16, 32, 48, 64, 96, 128}) {
            const int snapped =
                mem::floor_solo_wide_bucket_rows(mode, raw_cap, q4::k_max_decode_m);
            SEPPIA_TEST_CHECK(snapped <= raw_cap);
            SEPPIA_TEST_CHECK(snapped >= q4::k_max_decode_m);
            if (mode == mem::SoloWideMode::wide_suffix && raw_cap == 48) {
                SEPPIA_TEST_EQ(snapped, 32);
            }
            if (mode == mem::SoloWideMode::cascade_16 && raw_cap == 48) {
                SEPPIA_TEST_EQ(snapped, 16);
            }
            if (mode == mem::SoloWideMode::none) {
                SEPPIA_TEST_EQ(snapped, q4::k_max_decode_m);
            }
            if (snapped > q4::k_max_decode_m) {
                SEPPIA_TEST_CHECK(std::ranges::find(buckets, snapped) != buckets.end());
                for (int rows = q4::k_max_decode_m + 1; rows <= snapped; ++rows) {
                    const int picked = mem::pick_wide_solo_bucket_rows(rows, snapped);
                    SEPPIA_TEST_CHECK(picked >= rows);
                    SEPPIA_TEST_CHECK(picked <= snapped);
                    SEPPIA_TEST_CHECK(picked <= raw_cap);
                    SEPPIA_TEST_CHECK(std::ranges::find(buckets, picked) != buckets.end());
                    SEPPIA_TEST_EQ(static_cast<int>(q4::pick_solo_verify_rows(rows, snapped)),
                                   picked);
                }
            }
        }
    }

    for (const bool use_trees : {false, true}) {
        for (const bool staged_ple : {false, true}) {
            for (const mem::SoloWideMode solo_wide :
                 {mem::SoloWideMode::none, mem::SoloWideMode::cascade_16,
                  mem::SoloWideMode::wide_suffix}) {
                for (const int suffix_slots : {0, 2}) {
                    for (const int verify_rows : {16, 48, 128}) {
                        const mem::WarmGraphProfile prof = q4::warm_graph_profile({
                            .fast_head = true,
                            .has_drafter = true,
                            .record_taps = use_trees,
                            .use_trees = use_trees,
                            .has_sparse_attn = true,
                            .staged_ple = staged_ple,
                        });
                        mem::PoolConfig pool{};
                        pool.max_slots = 4;
                        pool.max_spec_verify_rows = verify_rows;
                        pool.neural_slots = 4;
                        pool.suffix_slots = suffix_slots;

                        const std::array<int, 3> slot_buckets{1, 2, 4};
                        std::vector<int> verify_buckets;
                        for (int r : mem::k_verify_bucket_rows) {
                            if (r > 1 && r <= verify_rows) verify_buckets.push_back(r);
                        }

                        std::vector<std::uint64_t> batch_keys;
                        mem::WarmFlags wf =
                            prof.flags | mem::k_warm_graphs_enabled | mem::k_warm_pool_ready;
                        if (suffix_slots > 0) wf |= mem::k_warm_suffix_burst;
                        const mem::WarmGraphPlan wplan{
                            .flags = wf,
                            .max_slots = pool.max_slots,
                            .max_verify_rows = verify_rows,
                            .max_decode_m = q4::k_max_decode_m,
                        };
                        const auto record_batch = [&](const mem::WarmBatch& b) {
                            batch_keys.push_back(mem::warm_batch_graph_key(b, prof));
                        };
                        mem::for_each_warm_graph(wplan, slot_buckets, verify_buckets, record_batch);
                        std::sort(batch_keys.begin(), batch_keys.end());
                        batch_keys.erase(std::unique(batch_keys.begin(), batch_keys.end()),
                                         batch_keys.end());

                        std::size_t short_prefill_count = 0;
                        if (!staged_ple) {
                            for (std::uint8_t br : q4::k_step_row_buckets) {
                                const int rows = static_cast<int>(br);
                                if (rows > q4::k_short_prefill_tokens || rows > verify_rows) break;
                                ++short_prefill_count;
                            }
                            ++short_prefill_count;
                        }

                        std::size_t solo_count = 0;
                        const q4::SoloWarmConfig solo_cfg{
                            .fast_head = true,
                            .has_drafter = true,
                            .supports_tree = use_trees,
                            .warm_sparse_qsa = true,
                            .warm_ple_slot1 = staged_ple,
                            .kv_resident = false,
                            .linear_limit = q4::k_max_decode_m,
                            .solo_cap = verify_rows,
                            .can_overlap_ctx = use_trees,
                            .solo_wide = solo_wide,
                        };
                        const auto wants_sparse = [](int rows) noexcept {
                            return rows > q4::k_idx_budget;
                        };
                        const auto can_overlap = [](int rows) noexcept {
                            return rows <= q4::k_max_decode_m;
                        };
                        const auto record_solo = [&](const q4::SoloWarmSpec&) { ++solo_count; };
                        q4::for_each_solo_warm_spec(solo_cfg, wants_sparse, can_overlap,
                                                    record_solo);

                        const std::size_t emitted_total =
                            batch_keys.size() * std::size_t{2} + short_prefill_count + solo_count;
                        const std::size_t counted_total = mem::count_warm_graphs(
                            prof, pool, true, {.solo_wide = solo_wide});
                        SEPPIA_TEST_EQ(counted_total, emitted_total);
                    }
                }
            }
        }
    }

    const mem::WarmGraphProfile q4_mtp = q4::warm_graph_profile({
        .fast_head = true,
        .has_drafter = true,
        .record_taps = false,
        .use_trees = false,
        .has_sparse_attn = true,
        .staged_ple = false,
    });
    mem::PoolConfig mtp_pool{};
    mtp_pool.max_slots = 4;
    mtp_pool.max_spec_verify_rows = 128;
    mtp_pool.neural_slots = 4;
    mtp_pool.suffix_slots = 0;
    mem::PoolConfig hybrid_pool = mtp_pool;
    hybrid_pool.suffix_slots = 4;
    const std::size_t mtp_none_count =
        mem::count_warm_graphs(q4_mtp, mtp_pool, true, {.solo_wide = mem::SoloWideMode::none});
    const std::size_t cascade_count = mem::count_warm_graphs(
        q4_mtp, mtp_pool, true, {.solo_wide = mem::SoloWideMode::cascade_16});
    const std::size_t wide_suffix_count = mem::count_warm_graphs(
        q4_mtp, hybrid_pool, true, {.solo_wide = mem::SoloWideMode::wide_suffix});
    SEPPIA_TEST_EQ(cascade_count, mtp_none_count + 4u);
    SEPPIA_TEST_CHECK(wide_suffix_count > cascade_count);
}

}  // namespace

int main() {
    return seppia::test::run("models_qwen4", [] {
        test_classify_and_detect();
        test_layer_pattern();
        test_ple_hash_parity();
        test_ple_params_split_gguf_reads_shard0_metadata();
        test_ple_host_table_gather_and_pretouch();
        test_ple_direct_io_parity();
        test_ple_direct_cache_dedup_collision_and_concurrency();
        test_ple_fp8_sharded_and_planes();
        test_ple_prefetch_worker_lifecycle();
        test_memory_math_and_profiles();
        test_mtp_window();
        test_ct_nvfp4_and_storage_u8_guard();
        test_ple_path_override_duplicate_tensor();
        test_spilled_moe_decode_routing_sweep();
        test_device_drafts_need_gpu_side_token_tables();
        test_qwen4_mtp_window_and_batch_keys();
        test_mrope_positions_and_incremental_delta();
        test_qwen4_prefill_scratch_probe_finalize_allocate_parity();
        test_modelopt_nvfp4_radixark_qwen4_bundle();
        test_fp8_decode_a16_chunk_policy();
        test_qwen4_probe_mega_rollback_and_sampler_parity();
        test_q8_workspace_and_gdn_stash_footprint_accounting();
        test_issue663c_gdn_stash_ssot_no_cliff_or_double_count();
        test_dense_no_splitk_non_fp8_m1_guard();
        test_qwen4_exl3_indexer_k_proj_lora_and_hybrid_spill_moe_lora();
        test_gqa_dense_slot_and_balanced_s8tc_chunks_and_warm_profile();
        test_decode_linear_chunk_rows_and_dispatch_parity();
        test_solo_verify_mode_sparse_qsa_linear_guard();
        test_qwen4_solo_tree_capability_seam_and_embed_host_parity();
        test_s2_single_logits_exact_warm_graph_count_and_wide_solo_buckets();
    });
}
