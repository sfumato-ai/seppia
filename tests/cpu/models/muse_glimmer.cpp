#include "weights/io/gguf.h"
#include "gguf_writer.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/registry.h"
#include "models/common/schema.h"
#include "mem/graph_cost.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/names.h"
#include "models/muse_glimmer/probe.h"
#include "models/muse_glimmer/prompt.h"
#include "muse_glimmer_chat_fixture.h"
#include "seppia/kv.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/jinja.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
namespace mg = seppia::models::muse_glimmer;

nlohmann::json make_muse_glimmer_config_json(int num_layers = mg::k_default_layers,
                                             bool include_vision = true) {
    nlohmann::json layer_types = nlohmann::json::array();
    nlohmann::json layer_rope_theta = nlohmann::json::array();
    for (int i = 0; i < num_layers; ++i) {
        const bool sliding = mg::is_default_sliding_layer(i);
        layer_types.push_back(sliding ? "sliding_attention" : "full_attention");
        layer_rope_theta.push_back(sliding ? mg::k_default_rope_theta : 0.0f);
    }

    nlohmann::json root = {
        {"architectures", nlohmann::json::array({"MuseGlimmerForConditionalGeneration"})},
        {"model_type", "muse_glimmer"},
        {"image_token_id", mg::k_image_token_id},
        {"video_token_id", mg::k_video_token_id},
        {"text_config",
         {
             {"model_type", "muse_glimmer_text"},
             {"hidden_size", mg::k_default_hidden},
             {"num_hidden_layers", num_layers},
             {"num_attention_heads", mg::k_default_q_heads},
             {"num_key_value_heads", mg::k_default_kv_heads},
             {"head_dim", mg::k_default_head_dim},
             {"intermediate_size", mg::k_default_inter_size},
             {"vocab_size", mg::k_default_vocab_size},
             {"sliding_window", mg::k_default_sliding_window_tokens},
             {"max_position_embeddings", mg::k_default_max_pos_tokens},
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
    if (include_vision) {
        root["vision_config"] = {
            {"model_type", "muse_glimmer_vision"},
            {"hidden_size", mg::k_vision_hidden},
            {"num_hidden_layers", mg::k_vision_layers},
            {"num_attention_heads", mg::k_vision_heads},
            {"intermediate_size", mg::k_vision_inter_size},
            {"patch_size", mg::k_vision_patch_size},
            {"use_ij_pos_encoding", true},
        };
    }
    return root;
}

void write_synthetic_muse_glimmer_gguf(const std::filesystem::path& path,
                                       int num_layers = mg::k_default_layers,
                                       int pattern_len_override = -1,
                                       bool bad_pattern_type = false) {
    test::GgufWriter w;
    w.header(0, 16);
    w.kv_str("general.architecture", "muse-glimmer");
    w.kv_u32("muse-glimmer.block_count", static_cast<uint32_t>(num_layers));
    w.kv_u32("muse-glimmer.embedding_length", static_cast<uint32_t>(mg::k_default_hidden));
    w.kv_u32("muse-glimmer.feed_forward_length", static_cast<uint32_t>(mg::k_default_inter_size));
    w.kv_u32("muse-glimmer.attention.head_count", static_cast<uint32_t>(mg::k_default_q_heads));
    w.kv_u32("muse-glimmer.attention.head_count_kv",
             static_cast<uint32_t>(mg::k_default_kv_heads));
    w.kv_u32("muse-glimmer.attention.key_length", static_cast<uint32_t>(mg::k_default_head_dim));
    w.kv_u32("muse-glimmer.vocab_size", static_cast<uint32_t>(mg::k_default_vocab_size));
    w.kv_u32("muse-glimmer.context_length", static_cast<uint32_t>(mg::k_default_max_pos_tokens));
    w.kv_u32("muse-glimmer.attention.sliding_window",
             static_cast<uint32_t>(mg::k_default_sliding_window_tokens));
    w.kv_f32("muse-glimmer.rope.freq_base", mg::k_default_rope_theta);
    w.kv_f32("muse-glimmer.rope.freq_base_swa", mg::k_default_rope_theta);
    w.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", mg::k_default_rms_norm_eps);
    w.kv_f32("muse-glimmer.logit_scale", mg::k_default_output_multiplier);
    w.kv_f32("muse-glimmer.final_logit_softcapping", mg::k_default_final_logit_softcapping);

    const int plen = pattern_len_override >= 0 ? pattern_len_override : num_layers;
    if (bad_pattern_type) {
        std::vector<std::string> bad(static_cast<std::size_t>(plen), "swa");
        w.kv_str_array("muse-glimmer.attention.sliding_window_pattern", bad);
    } else {
        std::vector<bool> pattern(static_cast<std::size_t>(plen), false);
        for (int i = 0; i < plen; ++i) {
            pattern[static_cast<std::size_t>(i)] = mg::is_default_sliding_layer(i);
        }
        std::vector<uint8_t> raw_bools(pattern.size());
        for (std::size_t i = 0; i < pattern.size(); ++i) raw_bools[i] = pattern[i] ? 1u : 0u;
        w.kv_header("muse-glimmer.attention.sliding_window_pattern", weights::gguf::ValueType::array);
        w.pod<uint32_t>(static_cast<uint32_t>(weights::gguf::ValueType::bool_));
        w.pod<uint64_t>(static_cast<uint64_t>(raw_bools.size()));
        w.raw(raw_bools.data(), raw_bools.size());
    }

    w.pad_to(32);
    w.write_to(path);
}

void test_arch_defaults_and_validation() {
    const mg::ArchParams arch = mg::default_arch_params();
    arch.validate();

    SEPPIA_TEST_EQ(arch.hidden, 6656);
    SEPPIA_TEST_EQ(arch.num_layers, 52);
    SEPPIA_TEST_EQ(arch.q_heads, 32);
    SEPPIA_TEST_EQ(arch.kv_heads, 2);
    SEPPIA_TEST_EQ(arch.head_dim, 128);
    SEPPIA_TEST_EQ(arch.gqa(), 16);
    SEPPIA_TEST_EQ(arch.q_dim(), 4096);
    SEPPIA_TEST_EQ(arch.kv_dim(), 256);
    SEPPIA_TEST_EQ(arch.qkvg_dim(), 8704);
    SEPPIA_TEST_EQ(arch.inter_size, 19968);
    SEPPIA_TEST_EQ(arch.vocab_size, 202048);
    SEPPIA_TEST_EQ(arch.sliding_window_tokens, 2048);
    SEPPIA_TEST_EQ(arch.num_sliding_layers(), 39);
    SEPPIA_TEST_EQ(arch.num_full_layers(), 13);
    SEPPIA_TEST_NEAR(arch.rms_norm_eps, 1e-5f, 1e-10f);
    SEPPIA_TEST_NEAR(arch.post_norm_eps, 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(arch.qk_scale_factor, 3.87f, 1e-6f);
    SEPPIA_TEST_NEAR(arch.output_multiplier, 1.0f / std::sqrt(26.0f), 1e-6f);
    SEPPIA_TEST_NEAR(arch.final_logit_softcapping, 20.0f, 1e-6f);
    SEPPIA_TEST_EQ(arch.rope_kind, RopeKind::neox);
    SEPPIA_TEST_CHECK(arch.has_centered_layer_norms);
    SEPPIA_TEST_CHECK(!mg::k_final_norm_is_centered);
    SEPPIA_TEST_EQ(mg::swa_ring_slot_bytes(arch), std::size_t{81788928});
    SEPPIA_TEST_EQ(mg::swa_ring_slot_bytes(arch), std::size_t{78} << 20);

    for (int i = 0; i < arch.num_layers; ++i) {
        const bool expected_sliding = (i % 4) != 3;
        SEPPIA_TEST_EQ(arch.layer_is_sliding(i), expected_sliding);
        SEPPIA_TEST_EQ(arch.layer_uses_rope(i), expected_sliding);
        SEPPIA_TEST_NEAR(arch.rope_theta_for(i), expected_sliding ? 500000.0f : 0.0f, 1e-6f);
    }

    SEPPIA_TEST_CHECK(kv::is_supported_format(kv::Format::bf16));
    SEPPIA_TEST_CHECK(kv::is_supported_format(kv::Format::fp8));
    SEPPIA_TEST_CHECK(kv::is_supported_format(kv::Format::int8));
    SEPPIA_TEST_CHECK(kv::is_supported_format(kv::Format::seal4));
    SEPPIA_TEST_CHECK(kv::is_supported_format(kv::Format::seal42));
    SEPPIA_TEST_CHECK(kv::is_supported_format(kv::Format::seal3));
    SEPPIA_TEST_CHECK(kv::is_supported_format(kv::Format::seal2));
    SEPPIA_TEST_CHECK(!kv::is_supported_format(static_cast<kv::Format>(kv::k_format_count)));

    auto expect_invalid = [](auto mutate) {
        mg::ArchParams bad = mg::default_arch_params();
        mutate(bad);
        SEPPIA_TEST_THROWS(bad.validate(), std::invalid_argument);
    };
    expect_invalid([](mg::ArchParams& a) { a.hidden = 0; });
    expect_invalid([](mg::ArchParams& a) { a.q_heads = 31; });
    expect_invalid([](mg::ArchParams& a) { a.head_dim = 127; });
    expect_invalid([](mg::ArchParams& a) { a.rms_norm_eps = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.rms_norm_eps = std::numeric_limits<float>::quiet_NaN(); });
    expect_invalid([](mg::ArchParams& a) { a.post_norm_eps = -1e-8f; });
    expect_invalid([](mg::ArchParams& a) { a.qk_scale_factor = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.output_multiplier = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.final_logit_softcapping = -1.0f; });
    expect_invalid([](mg::ArchParams& a) { a.rope_kind = RopeKind::alibi_rel; });
    expect_invalid([](mg::ArchParams& a) { a.is_sliding.pop_back(); });
    expect_invalid([](mg::ArchParams& a) { a.layer_rope_theta.pop_back(); });
    expect_invalid([](mg::ArchParams& a) { a.sliding_window_tokens = 0; });
    expect_invalid([](mg::ArchParams& a) { a.layer_rope_theta[0] = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.layer_rope_theta[3] = 500000.0f; });
}

void test_json_and_gguf_probe() {
    const models::Family& fam = mg::family();
    SEPPIA_TEST_EQ(fam.id, models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(fam.name, std::string_view("muse_glimmer"));
    const models::Family* found = models::find_family(models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(found != nullptr);
    SEPPIA_TEST_EQ(found->id, fam.id);
    SEPPIA_TEST_EQ(found->name, fam.name);
    SEPPIA_TEST_EQ(models::classify_arch("muse_glimmer"), models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(models::classify_arch("muse_glimmer_text"), models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(models::classify_arch("MuseGlimmerForConditionalGeneration"),
                   models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(models::classify_arch("muse-glimmer"), models::ArchFamily::muse_glimmer);

    SEPPIA_TEST_CHECK(fam.default_sampling != nullptr);
    const Sampling def_sampling = fam.default_sampling();
    SEPPIA_TEST_NEAR(def_sampling.temperature, 1.0f, 1e-6f);
    SEPPIA_TEST_NEAR(def_sampling.top_p, 0.95f, 1e-6f);
    SEPPIA_TEST_EQ(def_sampling.top_k, 64);

    test::TempDir tmp("seppia_test_mg_probe");

    const auto hf_dir = tmp.child("hf");
    test::write_text_file(hf_dir / "config.json", make_muse_glimmer_config_json().dump());
    const models::DetectedModel det_hf = models::detect_model(hf_dir);
    SEPPIA_TEST_EQ(det_hf.family, models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(det_hf.config.hidden, 6656);
    SEPPIA_TEST_EQ(det_hf.config.num_layers, 52);
    SEPPIA_TEST_EQ(det_hf.config.full_visits, 13);
    SEPPIA_TEST_EQ(det_hf.config.sliding_visits, 39);
    SEPPIA_TEST_EQ(det_hf.config.sliding_window, 2048);
    SEPPIA_TEST_EQ(det_hf.config.rope_kind, RopeKind::neox);
    SEPPIA_TEST_CHECK(det_hf.config.has_vision);

    const mg::ArchParams hf_arch = mg::load_arch_params(hf_dir);
    SEPPIA_TEST_EQ(hf_arch.rope_kind, RopeKind::neox);
    SEPPIA_TEST_CHECK(hf_arch.has_centered_layer_norms);
    SEPPIA_TEST_NEAR(hf_arch.post_norm_eps, 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(hf_arch.qk_scale_factor, 3.87f, 1e-6f);

    {
        nlohmann::json bad = make_muse_glimmer_config_json(8);
        bad["text_config"]["layer_types"].push_back("sliding_attention");
        SEPPIA_TEST_THROWS(
            mg::parse_arch_json(models::JsonProbeView{bad, bad["text_config"]}),
            std::invalid_argument);
    }
    {
        nlohmann::json bad = make_muse_glimmer_config_json(8);
        bad["text_config"]["layer_types"][0] = "linear_attention";
        SEPPIA_TEST_THROWS(
            mg::parse_arch_json(models::JsonProbeView{bad, bad["text_config"]}),
            std::invalid_argument);
    }
    {
        nlohmann::json bad = make_muse_glimmer_config_json(8);
        bad["text_config"]["layer_rope_theta"][3] = 500000.0f;
        SEPPIA_TEST_THROWS(
            mg::parse_arch_json(models::JsonProbeView{bad, bad["text_config"]}),
            std::invalid_argument);
    }

    const auto gguf_path = tmp.child("muse_glimmer.gguf");
    write_synthetic_muse_glimmer_gguf(gguf_path);
    const models::DetectedModel det_gguf = models::detect_model(gguf_path);
    SEPPIA_TEST_EQ(det_gguf.family, models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(det_gguf.config.hidden, 6656);
    SEPPIA_TEST_EQ(det_gguf.config.num_layers, 52);
    SEPPIA_TEST_EQ(det_gguf.config.full_visits, 13);
    SEPPIA_TEST_EQ(det_gguf.config.sliding_visits, 39);
    SEPPIA_TEST_EQ(det_gguf.config.rope_kind, RopeKind::interleaved);

    const mg::ArchParams gguf_arch = mg::load_arch_params(gguf_path);
    SEPPIA_TEST_EQ(gguf_arch.rope_kind, RopeKind::interleaved);
    SEPPIA_TEST_CHECK(!gguf_arch.has_centered_layer_norms);
    SEPPIA_TEST_EQ(gguf_arch.num_sliding_layers(), 39);
    SEPPIA_TEST_EQ(gguf_arch.num_full_layers(), 13);
    SEPPIA_TEST_NEAR(gguf_arch.output_multiplier, mg::k_default_output_multiplier, 1e-6f);
    SEPPIA_TEST_NEAR(gguf_arch.final_logit_softcapping, 20.0f, 1e-6f);

    const auto bad_len_gguf = tmp.child("bad_len.gguf");
    write_synthetic_muse_glimmer_gguf(bad_len_gguf, 8, 7, false);
    SEPPIA_TEST_THROWS(mg::load_arch_params(bad_len_gguf), std::invalid_argument);

    const auto bad_type_gguf = tmp.child("bad_type.gguf");
    write_synthetic_muse_glimmer_gguf(bad_type_gguf, 8, 8, true);
    SEPPIA_TEST_THROWS(mg::load_arch_params(bad_type_gguf), std::invalid_argument);

    models::FootprintProbeInput fpin{};
    fpin.config = det_hf.config;
    fpin.facts.cc_major = 12;
    fpin.facts.has_fp8 = true;
    fpin.profile.precision.kv = kv::Format::fp8;
    const mem::ModelFootprint fp = models::probe_footprint(det_hf, fpin);

    SEPPIA_TEST_EQ(fp.default_kv_format, kv::Format::fp8);
    SEPPIA_TEST_CHECK(fp.prefer_default_kv_format);
    SEPPIA_TEST_CHECK(fp.has_slot_checkpoints);
    const std::size_t expected_sampler_slot =
        nn::sampler_per_slot_state_bytes(det_hf.config.vocab_size);
    SEPPIA_TEST_EQ(fp.bytes_per_slot_state, (std::size_t{78} << 20) + expected_sampler_slot);
    SEPPIA_TEST_EQ(fp.bytes_per_checkpoint, std::size_t{78} << 20);
    SEPPIA_TEST_EQ(fp.vision_dynamic_peak_bytes, 0u);
    SEPPIA_TEST_EQ(fp.vision_bytes, 0u);

    models::FootprintProbeInput gguf_fpin = fpin;
    gguf_fpin.model_path = gguf_path;
    gguf_fpin.config = det_gguf.config;
    const mem::ModelFootprint fp_gguf = models::probe_footprint(det_gguf, gguf_fpin);
    SEPPIA_TEST_EQ(fp_gguf.bytes_per_slot_state,
                   (std::size_t{78} << 20) +
                       nn::sampler_per_slot_state_bytes(det_gguf.config.vocab_size));
    SEPPIA_TEST_EQ(fp_gguf.bytes_per_checkpoint, std::size_t{78} << 20);

    const auto fp8_idx = static_cast<std::size_t>(kv::Format::fp8);
    const std::size_t expected_fp8_page =
        std::size_t{13} *
        kernels::attn::gqa_visit_bytes(kv::Format::fp8, kernels::attn::k_kv_page_tokens, 2, 128);
    SEPPIA_TEST_EQ(fp.kv_by_format[fp8_idx].bytes_per_page(), expected_fp8_page);
    SEPPIA_TEST_CHECK(fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)].bytes_per_page() > 0u);
    SEPPIA_TEST_CHECK(fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)].bytes_per_page() > 0u);

    fpin.profile.precision.kv = kv::Format::seal4;
    const mem::ModelFootprint fp_seal = models::probe_footprint(det_hf, fpin);
    SEPPIA_TEST_CHECK(fp_seal.bytes_per_checkpoint > (std::size_t{78} << 20));

    for (const kv::Format fmt :
         {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        SEPPIA_TEST_EQ(mg::batch_branch_mode(0, fmt), nn::BranchMode::checkpointed);
        SEPPIA_TEST_CHECK(mg::batch_checkpoint_slots(false, 0, 0, fmt) > 0);
        SEPPIA_TEST_EQ(mg::batch_branch_mode(39, fmt), nn::BranchMode::checkpointed);
    }
    for (const kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8}) {
        SEPPIA_TEST_EQ(mg::batch_branch_mode(0, fmt), nn::BranchMode::any_page);
        SEPPIA_TEST_EQ(mg::batch_checkpoint_slots(false, 0, 0, fmt), 0);
        SEPPIA_TEST_EQ(mg::batch_branch_mode(39, fmt), nn::BranchMode::checkpointed);
        SEPPIA_TEST_CHECK(mg::batch_checkpoint_slots(false, 0, 39, fmt) > 0);
    }

    const auto full_only_dir = tmp.child("hf_full_only");
    nlohmann::json full_only_cfg = make_muse_glimmer_config_json(4, false);
    full_only_cfg["text_config"]["layer_types"] = {
        "full_attention", "full_attention", "full_attention", "full_attention"};
    full_only_cfg["text_config"]["layer_rope_theta"] = {0.0f, 0.0f, 0.0f, 0.0f};
    test::write_text_file(full_only_dir / "config.json", full_only_cfg.dump());
    const models::DetectedModel det_full_only = models::detect_model(full_only_dir);
    SEPPIA_TEST_EQ(det_full_only.config.sliding_visits, 0);
    SEPPIA_TEST_EQ(det_full_only.config.full_visits, 4);
    models::FootprintProbeInput fpin_full{};
    fpin_full.config = det_full_only.config;
    fpin_full.facts.cc_major = 12;
    fpin_full.facts.has_fp8 = true;
    fpin_full.profile.precision.kv = kv::Format::seal4;
    const mem::ModelFootprint fp_full_seal = models::probe_footprint(det_full_only, fpin_full);
    SEPPIA_TEST_CHECK(fp_full_seal.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(fp_full_seal.bytes_per_checkpoint > 0);
    fpin_full.profile.precision.kv = kv::Format::fp8;
    const mem::ModelFootprint fp_full_fp8 = models::probe_footprint(det_full_only, fpin_full);
    SEPPIA_TEST_CHECK(!fp_full_fp8.has_slot_checkpoints);
    SEPPIA_TEST_EQ(fp_full_fp8.bytes_per_checkpoint, std::size_t{0});
}

void test_hf_canonical_legacy_and_gguf_names() {
    const mg::ArchParams params = mg::default_arch_params();

    const std::array<std::string_view, 19> canonical_keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight_scale",
        "model.language_model.embed_tokens.weight_scale_2",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.pre_feedforward_layernorm.weight",
        "model.language_model.layers.0.post_feedforward_layernorm.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.0.self_attn.gate_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.input_scale",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
        "model.vision_tower.layers.0.attn.q_proj.weight_scale_inv",
    };
    SEPPIA_TEST_EQ(mg::detect_hf_norm_layout(canonical_keys), mg::HfNormLayout::canonical);
    const auto cmap = mg::build_safetensors_key_map(canonical_keys, params);
    SEPPIA_TEST_EQ(cmap.at("token_embd.weight"),
                   std::string("model.language_model.embed_tokens.weight"));
    SEPPIA_TEST_EQ(cmap.at("token_embd.weight_scale_2"),
                   std::string("model.language_model.embed_tokens.weight_scale_2"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.attn_norm.weight"),
                   std::string("model.language_model.layers.0.input_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.post_attention_norm.weight"),
                   std::string("model.language_model.layers.0.post_attention_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.ffn_norm.weight"),
                   std::string("model.language_model.layers.0.pre_feedforward_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.post_ffw_norm.weight"),
                   std::string("model.language_model.layers.0.post_feedforward_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.attn_gate.weight"),
                   std::string("model.language_model.layers.0.self_attn.gate_proj.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.ffn_gate.input_scale"),
                   std::string("model.language_model.layers.0.mlp.gate_proj.input_scale"));
    SEPPIA_TEST_EQ(cmap.at("output_norm.weight"), std::string("model.language_model.norm.weight"));
    SEPPIA_TEST_EQ(cmap.at("output.weight"), std::string("lm_head.weight"));

    const auto pre_attn = mg::map_key("model.language_model.layers.0.input_layernorm.weight", params);
    const auto post_attn =
        mg::map_key("model.language_model.layers.0.post_attention_layernorm.weight", params);
    const auto pre_ffn =
        mg::map_key("model.language_model.layers.0.pre_feedforward_layernorm.weight", params);
    const auto post_ffn =
        mg::map_key("model.language_model.layers.0.post_feedforward_layernorm.weight", params);
    const auto final_norm = mg::map_key("model.language_model.norm.weight", params);
    SEPPIA_TEST_CHECK(pre_attn.has_value() && post_attn.has_value() && pre_ffn.has_value() &&
                      post_ffn.has_value() && final_norm.has_value());
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(pre_attn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(post_attn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(pre_ffn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(post_ffn->norm_role));
    SEPPIA_TEST_CHECK(!mg::is_centered_hf_norm(final_norm->norm_role));
    SEPPIA_TEST_NEAR(mg::norm_eps_for(pre_attn->norm_role, params), 1e-5f, 1e-10f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(post_attn->norm_role, params), 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(pre_ffn->norm_role, params), 1e-5f, 1e-10f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(post_ffn->norm_role, params), 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(final_norm->norm_role, params), 1e-5f, 1e-10f);

    const std::array<std::string_view, 5> legacy_keys = {
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attn_norm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.post_ffn_norm.weight",
        "model.norm.weight",
    };
    SEPPIA_TEST_EQ(mg::detect_hf_norm_layout(legacy_keys), mg::HfNormLayout::legacy);
    const auto lmap = mg::build_safetensors_key_map(legacy_keys, params);
    SEPPIA_TEST_EQ(lmap.at("blk.0.attn_norm.weight"),
                   std::string("model.layers.0.input_layernorm.weight"));
    SEPPIA_TEST_EQ(lmap.at("blk.0.post_attention_norm.weight"),
                   std::string("model.layers.0.post_attn_norm.weight"));
    SEPPIA_TEST_EQ(lmap.at("blk.0.ffn_norm.weight"),
                   std::string("model.layers.0.post_attention_layernorm.weight"));
    SEPPIA_TEST_EQ(lmap.at("blk.0.post_ffw_norm.weight"),
                   std::string("model.layers.0.post_ffn_norm.weight"));
    SEPPIA_TEST_EQ(lmap.at("output_norm.weight"), std::string("model.norm.weight"));

    const auto qn = mg::map_key(mg::gguf_block_key(3, "attn_q_norm.weight"), params);
    const auto kn = mg::map_key(mg::gguf_block_key(3, "attn_k_norm.weight"), params);
    SEPPIA_TEST_CHECK(qn.has_value() && qn->norm_role == mg::NormRole::q_norm);
    SEPPIA_TEST_CHECK(kn.has_value() && kn->norm_role == mg::NormRole::k_norm);
    SEPPIA_TEST_CHECK(!mg::is_centered_hf_norm(qn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_vision_key("model.vision_projection.weight"));
    SEPPIA_TEST_CHECK(mg::is_vision_key("mm.0.weight"));
    SEPPIA_TEST_CHECK(mg::is_ignored_key("model.language_model.layers.0.self_attn.rotary_emb.inv_freq"));

    SEPPIA_TEST_THROWS(
        mg::map_key("model.language_model.layers.52.input_layernorm.weight", params),
        std::invalid_argument);
    const std::array<std::string_view, 2> dup_keys = {
        "model.language_model.norm.weight",
        "model.norm.weight",
    };
    SEPPIA_TEST_THROWS(mg::build_safetensors_key_map(dup_keys, params), std::invalid_argument);
}

void test_jinja_sameas_and_unique() {
    using Json = nlohmann::ordered_json;
    const text::JinjaTemplate sameas_tmpl(
        "{{ f is sameas false }}|"
        "{{ t is sameas true }}|"
        "{{ n is sameas none }}|"
        "{{ z is sameas false }}|"
        "{{ one is sameas true }}|"
        "{{ empty is sameas false }}|"
        "{{ n is sameas false }}|"
        "{{ missing is sameas false }}|"
        "{{ missing is not sameas false }}|"
        "{{ arr is sameas arr }}|"
        "{{ arr is sameas [1] }}");
    const Json ctx = {
        {"f", false},
        {"t", true},
        {"n", nullptr},
        {"z", 0},
        {"one", 1},
        {"empty", ""},
        {"arr", Json::array({1})},
    };
    SEPPIA_TEST_EQ(sameas_tmpl.render(ctx),
                   std::string("True|True|True|False|False|False|False|False|True|True|False"));

    const text::JinjaTemplate unique_tmpl(
        "{{ items | unique(case_sensitive=true) | join(',') }}|"
        "{{ items | unique(case_sensitive=false) | join(',') }}");
    const Json uctx = {{"items", Json::array({"Alpha", "beta", "Alpha", "alpha", "beta"})}};
    SEPPIA_TEST_EQ(unique_tmpl.render(uctx), std::string("Alpha,beta,alpha|Alpha,beta"));
}

void test_verbatim_chat_template_and_prompt_metadata() {
    using Json = nlohmann::ordered_json;

    const text::ChatDialect& dialect = mg::chat_dialect();
    SEPPIA_TEST_EQ(dialect.recipient_prefix, std::string_view(" to="));
    SEPPIA_TEST_EQ(dialect.message_sep, std::string_view("<|message|>"));
    SEPPIA_TEST_EQ(dialect.structured_output_header, std::string_view("to=user<|message|>"));
    SEPPIA_TEST_EQ(dialect.required_stops[0], mg::k_eos_token);
    SEPPIA_TEST_EQ(dialect.required_stops[1], mg::k_eot_token);
    SEPPIA_TEST_CHECK(dialect.allow_bare_recipient_switch);
    SEPPIA_TEST_CHECK(dialect.inject_json_schema_in_system);
    SEPPIA_TEST_EQ(dialect.effort_mode, text::EffortMode::four_tier_lmhx);

    const text::ChatFormat fmt = test::make_muse_glimmer_chat_format();
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("muse_glimmer"));
    SEPPIA_TEST_EQ(fmt.dialect().effort_mode, text::EffortMode::four_tier_lmhx);

    const auto bos_id = fmt.tokenizer().bos_token_id();
    const auto eos_id = fmt.tokenizer().token_id("<|end_of_text|>");
    const auto eot_id = fmt.tokenizer().token_id("<|eot|>");
    SEPPIA_TEST_CHECK(bos_id.has_value() && eos_id.has_value() && eot_id.has_value());

    const std::vector<int32_t> stops = fmt.stop_ids();
    SEPPIA_TEST_CHECK(std::find(stops.begin(), stops.end(), *eos_id) != stops.end());
    SEPPIA_TEST_CHECK(std::find(stops.begin(), stops.end(), *eot_id) != stops.end());
    const text::ChatFormat::GrammarSpec gspec = fmt.grammar_spec();
    SEPPIA_TEST_CHECK(std::find(gspec.hard_stop_ids.begin(), gspec.hard_stop_ids.end(), *eos_id) !=
                      gspec.hard_stop_ids.end());
    SEPPIA_TEST_CHECK(std::find(gspec.hard_stop_ids.begin(), gspec.hard_stop_ids.end(), *eot_id) !=
                      gspec.hard_stop_ids.end());

    const Json basic_msgs = Json::array({
        {{"role", "system"}, {"content", "Reasoning effort should stay focused."}},
        {{"role", "user"}, {"content", "Test <|escape|> and <image> and <video>"}},
    });
    text::ChatOptions def_opts{};
    def_opts.template_kwargs = Json{{"current_date", "2026-12-20"}};
    const text::RenderedPrompt def_rendered = fmt.render(basic_msgs, nullptr, def_opts);

    SEPPIA_TEST_CHECK(def_rendered.text.starts_with(mg::k_bos_token));
    SEPPIA_TEST_CHECK(!def_rendered.text.starts_with("<|begin_of_text|><|begin_of_text|>"));
    SEPPIA_TEST_CHECK(def_rendered.ids.size() >= 2);
    SEPPIA_TEST_EQ(def_rendered.ids[0], *bos_id);
    SEPPIA_TEST_CHECK(def_rendered.ids[1] != *bos_id);
    SEPPIA_TEST_CHECK(def_rendered.text.find("Reasoning strength should stay focused.") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("Reasoning strength: 512.") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("< |escape|>") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("< image>") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("< video>") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.ends_with("<|start|>assistant"));

    for (const auto& [effort, strength] :
         std::array<std::pair<std::string_view, std::string_view>, 4>{{
             {"low", "Reasoning strength: 8."},
             {"medium", "Reasoning strength: 32."},
             {"high", "Reasoning strength: 256."},
             {"xhigh", "Reasoning strength: 512."},
         }}) {
        text::ChatOptions opts = def_opts;
        opts.enable_thinking = true;
        opts.reasoning_effort = std::string(effort);
        const text::RenderedPrompt rendered = fmt.render(basic_msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(rendered.text.find(strength) != std::string::npos);
        SEPPIA_TEST_CHECK(rendered.text.ends_with("<|start|>assistant"));
        SEPPIA_TEST_CHECK(rendered.prefill_ids.empty());
    }

    {
        text::ChatOptions no_think = def_opts;
        no_think.enable_thinking = false;
        const text::RenderedPrompt rendered = fmt.render(basic_msgs, nullptr, no_think);
        SEPPIA_TEST_CHECK(rendered.text.find("Reasoning strength: 8.") != std::string::npos);
        SEPPIA_TEST_CHECK(rendered.text.ends_with("<|start|>assistant to=user<|message|>"));
        SEPPIA_TEST_CHECK(rendered.prefill_ids == fmt.no_thinking_prefill());
        const text::Completion parsed =
            fmt.parse(fmt.tokenizer().encode("Direct answer.<|eot|>", true), rendered.prefill_ids);
        SEPPIA_TEST_EQ(parsed.reasoning_content, "");
        SEPPIA_TEST_EQ(parsed.content, "Direct answer.");

        text::ChatOptions no_think_json = no_think;
        no_think_json.constrain_json = true;
        const text::RenderedPrompt rendered_json = fmt.render(basic_msgs, nullptr, no_think_json);
        SEPPIA_TEST_CHECK(rendered_json.text.find("Reasoning strength: 8.") != std::string::npos);
        SEPPIA_TEST_CHECK(rendered_json.text.ends_with("<|start|>assistant to=user<|message|>"));

        for (const std::string_view off_effort : {"none", "off"}) {
            text::ChatOptions off_opts = def_opts;
            off_opts.reasoning_effort = std::string(off_effort);
            const text::RenderedPrompt rendered_off = fmt.render(basic_msgs, nullptr, off_opts);
            SEPPIA_TEST_CHECK(rendered_off.text.find("Reasoning strength: 8.") != std::string::npos);
            SEPPIA_TEST_CHECK(rendered_off.text.ends_with("<|start|>assistant to=user<|message|>"));
            SEPPIA_TEST_CHECK(rendered_off.prefill_ids == fmt.no_thinking_prefill());
        }

        text::ChatOptions bad_opts = def_opts;
        bad_opts.reasoning_effort = "bogus";
        SEPPIA_TEST_THROWS(fmt.render(basic_msgs, nullptr, bad_opts), text::ChatError);
    }

    const Json tools = Json::array({
        {
            {"type", "function"},
            {"function",
             {
                 {"name", "get_weather"},
                 {"description", "Fetch weather"},
                 {"parameters",
                  {{"type", "object"},
                   {"properties", {{"city", {{"type", "string"}}}}},
                   {"required", Json::array({"city"})}}},
             }},
        },
        {
            {"type", "namespace"},
            {"name", "files"},
            {"description", "Workspace files"},
            {"defer_loading", true},
            {"tools",
             Json::array({
                 {{"type", "function"},
                  {"function",
                   {{"name", "read"},
                    {"description", "Read file"},
                    {"defer_loading", false},
                    {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
                 {{"type", "function"},
                  {"function",
                   {{"name", "search"},
                    {"description", "Search files"},
                    {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
             })},
        },
        {
            {"type", "namespace"},
            {"name", "files"},
            {"description", "Duplicate namespace recipient check"},
            {"defer_loading", false},
            {"tools", Json::array()},
        },
    });

    const Json tool_msgs = Json::array({
        {{"role", "user"}, {"content", "Check weather in Rome"}},
        {
            {"role", "assistant"},
            {"reasoning_content", "Call weather first."},
            {"content", "Checking now."},
            {"tool_calls",
             Json::array({{{"id", "call_1"},
                           {"type", "function"},
                           {"function",
                            {{"name", "get_weather"}, {"arguments", R"({"city":"Rome"})"}}}}})},
        },
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "Sunny 22C"}},
    });

    text::ChatOptions schema_opts = def_opts;
    schema_opts.reasoning_effort = "medium";
    schema_opts.template_kwargs["response_format"] = {
        {"type", "json_schema"},
        {"json_schema",
         {{"name", "weather_reply"},
          {"schema",
           {{"type", "object"}, {"properties", {{"temp_c", {{"type", "integer"}}}}}}}}},
    };
    const text::RenderedPrompt tool_rendered = fmt.render(tool_msgs, tools, schema_opts);

    SEPPIA_TEST_CHECK(tool_rendered.text.find("\"files.read\"") != std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("\"files.search\"") == std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("\"has_deferred_functions\": true") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(
        tool_rendered.text.find(
            "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"files.*\", \"user\".") !=
        std::string::npos);
    SEPPIA_TEST_CHECK(
        tool_rendered.text.find(
            "In your final response to the user's latest message the output must adhere to the following json schema:") !=
        std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<|start|>assistant to=self<|message|>Call weather first.<|eom|>") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<|start|>assistant to=commentary<|message|>Checking now.<|eom|>") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<atem:invoke name=\"get_weather\">") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<atem:parameter name=\"city\">Rome</atem:parameter>") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<tool_output name=\"get_weather\">\nSunny 22C\n</tool_output><|eot|>") !=
                      std::string::npos);
}

void test_concurrent_probe_and_chat_tsan() {
    using Json = nlohmann::ordered_json;

    test::TempDir tmp("seppia_test_mg_tsan");
    const auto hf_dir = tmp.child("hf");
    test::write_text_file(hf_dir / "config.json", make_muse_glimmer_config_json().dump());
    const auto gguf_path = tmp.child("mg.gguf");
    write_synthetic_muse_glimmer_gguf(gguf_path);

    const text::ChatFormat fmt = test::make_muse_glimmer_chat_format();
    const mg::ArchParams default_params = mg::default_arch_params();
    const std::array<std::string_view, 5> sample_keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.pre_feedforward_layernorm.weight",
        "model.language_model.norm.weight",
    };

    const Json tools = Json::array({
        {{"type", "namespace"},
         {"name", "calc"},
         {"description", "Math"},
         {"defer_loading", true},
         {"tools",
          Json::array({
              {{"type", "function"},
               {"function",
                {{"name", "add"},
                 {"description", "Add"},
                 {"defer_loading", false},
                 {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
              {{"type", "function"},
               {"function",
                {{"name", "mul"},
                 {"description", "Mul"},
                 {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
          })}},
    });

    constexpr int k_threads = 12;
    constexpr int k_iters = 12;
    std::barrier start_gate(k_threads);
    std::vector<std::exception_ptr> errors(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                start_gate.arrive_and_wait();
                constexpr std::array<std::string_view, 4> k_efforts = {"low", "medium", "high",
                                                                       "xhigh"};
                for (int it = 0; it < k_iters; ++it) {
                    const models::DetectedModel det_hf = models::detect_model(hf_dir);
                    SEPPIA_TEST_EQ(det_hf.family, models::ArchFamily::muse_glimmer);
                    const models::DetectedModel det_gguf = models::detect_model(gguf_path);
                    SEPPIA_TEST_EQ(det_gguf.family, models::ArchFamily::muse_glimmer);
                    SEPPIA_TEST_EQ(det_gguf.config.rope_kind, RopeKind::interleaved);

                    models::FootprintProbeInput fpin{};
                    fpin.model_path = gguf_path;
                    fpin.config = det_gguf.config;
                    fpin.facts.cc_major = 12;
                    fpin.facts.has_fp8 = true;
                    const mem::ModelFootprint fp = models::probe_footprint(det_gguf, fpin);
                    SEPPIA_TEST_EQ(fp.bytes_per_slot_state,
                                   (std::size_t{78} << 20) +
                                       nn::sampler_per_slot_state_bytes(
                                           det_gguf.config.vocab_size));

                    const auto mapped = mg::build_safetensors_key_map(sample_keys, default_params);
                    SEPPIA_TEST_EQ(mapped.size(), sample_keys.size());

                    const Json msgs = Json::array({
                        {{"role", "user"},
                         {"content", "Thread " + std::to_string(t) + " iter " + std::to_string(it)}},
                    });
                    text::ChatOptions opts{};
                    opts.reasoning_effort =
                        std::string(k_efforts[static_cast<std::size_t>((t + it) % 4)]);
                    opts.template_kwargs = Json{
                        {"current_date", "2026-12-20"},
                        {"response_format",
                         {{"type", "json_schema"},
                          {"json_schema",
                           {{"schema",
                             {{"type", "object"},
                              {"properties", {{"ok", {{"type", "boolean"}}}}}}}}}}},
                    };
                    const text::RenderedPrompt out = fmt.render(msgs, tools, opts);
                    SEPPIA_TEST_CHECK(out.text.starts_with(mg::k_bos_token));
                    SEPPIA_TEST_CHECK(out.text.find("\"calc.add\"") != std::string::npos);
                    SEPPIA_TEST_CHECK(out.text.find("\"calc.mul\"") == std::string::npos);
                }
            } catch (...) {
                errors[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }

    for (std::thread& worker : workers) worker.join();
    for (const std::exception_ptr& ep : errors) {
        if (ep) std::rethrow_exception(ep);
    }
}

std::string base64_encode_bytes(std::string_view input) {
    static constexpr char k_b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((input.size() + 2u) / 3u) * 4u);
    std::size_t i = 0;
    while (i + 3u <= input.size()) {
        const uint32_t v = (static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8) |
                           static_cast<uint32_t>(static_cast<unsigned char>(input[i + 2]));
        out.push_back(k_b64[(v >> 18) & 0x3Fu]);
        out.push_back(k_b64[(v >> 12) & 0x3Fu]);
        out.push_back(k_b64[(v >> 6) & 0x3Fu]);
        out.push_back(k_b64[v & 0x3Fu]);
        i += 3u;
    }
    const std::size_t rem = input.size() - i;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16;
        out.push_back(k_b64[(v >> 18) & 0x3Fu]);
        out.push_back(k_b64[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t v = (static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8);
        out.push_back(k_b64[(v >> 18) & 0x3Fu]);
        out.push_back(k_b64[(v >> 12) & 0x3Fu]);
        out.push_back(k_b64[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

text::ChatFormat make_bpe_recipient_format(const text::ChatDialect& dialect,
                                           std::string_view chat_template) {
    std::string tiktoken;
    int32_t next_id = 0;
    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        tiktoken += base64_encode_bytes(std::string_view(&ch, 1));
        tiktoken += ' ';
        tiktoken += std::to_string(next_id++);
        tiktoken += '\n';
    }
    constexpr std::array<std::string_view, 9> k_merged_pieces = {
        "ass", "istant", "assistant", "to", " to", " to=user", "user", "self", "commentary",
    };
    for (const std::string_view piece : k_merged_pieces) {
        tiktoken += base64_encode_bytes(piece);
        tiktoken += ' ';
        tiktoken += std::to_string(next_id++);
        tiktoken += '\n';
    }

    nlohmann::json added = nlohmann::json::object();
    for (const std::string_view tok : test::k_muse_glimmer_specials) {
        added[std::to_string(next_id++)] = {
            {"content", std::string(tok)},
            {"special", true},
        };
    }
    const nlohmann::json cfg = {
        {"bos_token", "<|begin_of_text|>"},
        {"eos_token", "<|end_of_text|>"},
        {"added_tokens_decoder", std::move(added)},
    };
    text::Tokenizer tok = text::Tokenizer::from_tiktoken(tiktoken, cfg.dump());
    return text::ChatFormat::from_parts(std::move(tok), std::string(chat_template), dialect);
}

struct StreamedOutput {
    std::string reasoning;
    std::string content;
    text::Completion final_result;
};

StreamedOutput run_stream_tokens(const text::ChatFormat& fmt,
                                 std::span<const int32_t> token_ids,
                                 std::span<const int32_t> prefill_ids = {}) {
    text::StreamParser parser = fmt.parser(prefill_ids);
    StreamedOutput out;
    std::vector<text::Delta> deltas;
    for (const int32_t id : token_ids) {
        deltas.clear();
        parser.feed(id, deltas);
        for (const text::Delta& d : deltas) {
            out.reasoning += d.reasoning_content;
            out.content += d.content;
        }
    }
    deltas.clear();
    parser.finish(deltas);
    for (const text::Delta& d : deltas) {
        out.reasoning += d.reasoning_content;
        out.content += d.content;
    }
    out.final_result = parser.result();
    return out;
}

void test_repeated_invoke_names_resolve_to_declared_tool() {
    using Json = nlohmann::ordered_json;

    const auto declare = [](std::string_view name) {
        return Json{{"type", "function"},
                    {"function",
                     {{"name", name},
                      {"parameters",
                       {{"type", "object"},
                        {"properties", {{"command", {{"type", "string"}}}}}}}}}};
    };
    const Json search_namespace = {
        {"type", "namespace"},
        {"name", "search"},
        {"tools", Json::array({declare("search"), Json{{"name", "open"}}})},
    };
    const Json declared = Json::array({declare("Bash"), declare("ToolSearch"), declare("fs.read"),
                                       declare("ns"), declare("ns.ns"), search_namespace});
    Json reversed = declared;
    std::reverse(reversed.begin(), reversed.end());

    struct Case {
        std::string_view emitted;
        std::string_view expected;
        bool has_schema;
    };
    constexpr std::array k_cases = {
        Case{"Bash", "Bash", true},
        Case{"Bash.Bash", "Bash", true},
        Case{"Bash.Bash.Bash", "Bash", true},
        Case{"ToolSearch.ToolSearch", "ToolSearch", true},
        Case{"fs.read", "fs.read", true},
        Case{"fs.read.fs.read", "fs.read", true},
        Case{"ns.ns", "ns.ns", true},
        Case{"ns.ns.ns", "ns", true},
        Case{"ns.ns.ns.ns", "ns.ns", true},
        Case{"search.search", "search.search", false},
        Case{"search.search.search.search", "search.search", false},
        Case{"search.open.search.open", "search.open", false},
        Case{"Bash.ToolSearch", "Bash.ToolSearch", false},
        Case{"Bash.", "Bash.", false},
        Case{"Bash.Bas", "Bash.Bas", false},
        Case{"BashBash", "BashBash", false},
        Case{"Bash.Bashful", "Bash.Bashful", false},
        Case{"Other.Other", "Other.Other", false},
    };

    const auto check = [](const text::ChatFormat& fmt, const Json& tools, std::string_view emitted,
                          std::string_view expected, std::string_view expected_args) {
        const std::string raw =
            " to=self<|message|>Plan.<|eom|><|start|>assistant to=Bash<|message|>"
            "<atem:function_calls>\n<atem:invoke name=\"" + std::string(emitted) +
            "\">\n<atem:parameter name=\"command\">123</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        text::StreamOptions opts;
        opts.tools = tools;
        text::StreamParser parser = fmt.parser({}, opts);
        std::vector<text::Delta> deltas;
        for (const int32_t id : fmt.tokenizer().encode(raw, true)) parser.feed(id, deltas);
        parser.finish(deltas);

        std::vector<std::string> streamed_names;
        for (const text::Delta& d : deltas) {
            if (d.tool_call.has_value() && d.tool_call->name.has_value()) {
                streamed_names.push_back(*d.tool_call->name);
            }
        }
        SEPPIA_TEST_EQ(streamed_names.size(), std::size_t{1});
        SEPPIA_TEST_EQ(streamed_names[0], std::string(expected));

        const text::Completion result = parser.result();
        SEPPIA_TEST_EQ(result.reasoning_content, std::string("Plan."));
        SEPPIA_TEST_EQ(result.content, std::string(""));
        SEPPIA_TEST_EQ(result.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(result.tool_calls[0].name, std::string(expected));
        SEPPIA_TEST_EQ(result.tool_calls[0].arguments, std::string(expected_args));
    };

    constexpr std::string_view k_string_args = R"({"command":"123"})";
    constexpr std::string_view k_untyped_args = R"({"command":123})";
    const text::ChatFormat byte_fmt = test::make_muse_glimmer_chat_format();
    const text::ChatFormat bpe_fmt =
        make_bpe_recipient_format(mg::chat_dialect(), test::muse_glimmer_chat_template());
    for (const text::ChatFormat* fmt : {&byte_fmt, &bpe_fmt}) {
        for (const Json& tools : {std::cref(declared), std::cref(reversed)}) {
            for (const Case& c : k_cases) {
                check(*fmt, tools, c.emitted, c.expected,
                      c.has_schema ? k_string_args : k_untyped_args);
            }
        }
    }

    const Json memberless = {{"type", "namespace"}, {"name", "search"}};
    Json empty_members = memberless;
    empty_members["tools"] = Json::array();
    for (const Json& opaque : {std::cref(memberless), std::cref(empty_members)}) {
        for (const Json& tools : {Json::array({declare("search"), declare("Bash"), opaque}),
                                  Json::array({opaque, declare("Bash"), declare("search")})}) {
            check(bpe_fmt, tools, "search", "search", k_string_args);
            check(bpe_fmt, tools, "search.search", "search.search", k_untyped_args);
            check(bpe_fmt, tools, "Bash.Bash", "Bash", k_string_args);
        }
    }

    text::ChatDialect verbatim_dialect = mg::chat_dialect();
    verbatim_dialect.tag_tools.collapse_repeated_invoke_name = false;
    const text::ChatFormat verbatim_fmt =
        make_bpe_recipient_format(verbatim_dialect, test::muse_glimmer_chat_template());
    check(verbatim_fmt, declared, "Bash.Bash", "Bash.Bash", k_untyped_args);
}

void test_recipient_turn_open_and_no_thinking_prefill() {
    using Json = nlohmann::ordered_json;

    const text::ChatFormat byte_fmt = test::make_muse_glimmer_chat_format();
    const text::ChatFormat bpe_fmt =
        make_bpe_recipient_format(mg::chat_dialect(), test::muse_glimmer_chat_template());

    for (const text::ChatFormat* fmt_ptr : {&byte_fmt, &bpe_fmt}) {
        const text::ChatFormat& fmt = *fmt_ptr;
        const std::vector<int32_t> no_think_ids = fmt.no_thinking_prefill();
        const std::string no_think_text = fmt.decode(no_think_ids);
        SEPPIA_TEST_EQ(no_think_text, std::string(" to=user<|message|>"));
        SEPPIA_TEST_EQ(std::string("<|start|>assistant") + no_think_text,
                       std::string("<|start|>assistant to=user<|message|>"));

        const Json msgs = Json::array({{{"role", "user"}, {"content", "What is 6 * 7?"}}});
        text::ChatOptions opts{};
        opts.enable_thinking = false;
        opts.template_kwargs = Json{{"current_date", "2026-12-20"}};
        const text::RenderedPrompt rendered = fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(rendered.text.ends_with("<|start|>assistant to=user<|message|>"));
        SEPPIA_TEST_CHECK(rendered.prefill_ids == no_think_ids);
        SEPPIA_TEST_CHECK(rendered.ids.size() >= no_think_ids.size());
        for (std::size_t i = 0; i < no_think_ids.size(); ++i) {
            SEPPIA_TEST_EQ(rendered.ids[rendered.ids.size() - no_think_ids.size() + i],
                           no_think_ids[i]);
        }

        const std::vector<int32_t> think_to_answer = fmt.tokenizer().encode(
            " to=self<|message|>6 * 7 = 42.<|eom|><|start|>assistant to=user<|message|>42<|eot|>",
            true);
        const text::Completion sync_ans = fmt.parse(think_to_answer);
        SEPPIA_TEST_EQ(sync_ans.reasoning_content, std::string("6 * 7 = 42."));
        SEPPIA_TEST_EQ(sync_ans.content, std::string("42"));
        SEPPIA_TEST_EQ(sync_ans.finish_reason.value_or(""), std::string("stop"));

        const StreamedOutput sse_ans = run_stream_tokens(fmt, think_to_answer);
        SEPPIA_TEST_EQ(sse_ans.reasoning, std::string("6 * 7 = 42."));
        SEPPIA_TEST_EQ(sse_ans.content, std::string("42"));
        SEPPIA_TEST_EQ(sse_ans.final_result.content, std::string("42"));

        const std::vector<int32_t> post_tool_answer = fmt.tokenizer().encode(
            " to=self<|message|>Weather received.<|eom|><|start|>assistant to=user<|message|>"
            "The weather in Tokyo is 22C.<|eot|>",
            true);
        const StreamedOutput post_tool = run_stream_tokens(fmt, post_tool_answer);
        SEPPIA_TEST_EQ(post_tool.reasoning, std::string("Weather received."));
        SEPPIA_TEST_EQ(post_tool.content, std::string("The weather in Tokyo is 22C."));
        SEPPIA_TEST_EQ(post_tool.final_result.content, std::string("The weather in Tokyo is 22C."));

        const std::vector<int32_t> think_to_tool = fmt.tokenizer().encode(
            " to=self<|message|>Check Tokyo.<|eom|><|start|>assistant "
            "to=functions.get_weather<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|><|eot|>",
            true);
        const StreamedOutput tool_out = run_stream_tokens(fmt, think_to_tool);
        SEPPIA_TEST_EQ(tool_out.reasoning, std::string("Check Tokyo."));
        SEPPIA_TEST_EQ(tool_out.content, std::string(""));
        SEPPIA_TEST_EQ(tool_out.final_result.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(tool_out.final_result.tool_calls[0].name, std::string("get_weather"));
        SEPPIA_TEST_EQ(Json::parse(tool_out.final_result.tool_calls[0].arguments).at("city")
                           .get<std::string>(),
                       std::string("Tokyo"));
        SEPPIA_TEST_EQ(tool_out.final_result.finish_reason.value_or(""), std::string("tool_calls"));
    }

    {
        const text::Tokenizer& tok = bpe_fmt.tokenizer();
        const int32_t eom = *tok.token_id("<|eom|>");
        const int32_t start = *tok.token_id("<|start|>");
        const int32_t msg = *tok.token_id("<|message|>");
        const int32_t eot = *tok.token_id("<|eot|>");
        const auto find_vocab_id = [&](std::string_view piece) -> int32_t {
            for (std::size_t idx = 0; idx < tok.vocab_size(); ++idx) {
                const auto id = static_cast<int32_t>(idx);
                if (tok.token_bytes_view(id) == piece) return id;
            }
            throw std::runtime_error("missing vocab piece");
        };
        const int32_t tok_ass = find_vocab_id("ass");
        const int32_t tok_istant = find_vocab_id("istant");
        const int32_t tok_to_user = find_vocab_id(" to=user");

        std::vector<int32_t> split_role_ids = tok.encode(" to=self<|message|>step", true);
        split_role_ids.push_back(eom);
        split_role_ids.push_back(start);
        split_role_ids.push_back(tok_ass);
        split_role_ids.push_back(tok_istant);
        split_role_ids.push_back(tok_to_user);
        split_role_ids.push_back(msg);
        for (const int32_t id : tok.encode("42", false)) split_role_ids.push_back(id);
        split_role_ids.push_back(eot);

        const StreamedOutput split_sse = run_stream_tokens(bpe_fmt, split_role_ids);
        SEPPIA_TEST_EQ(split_sse.reasoning, std::string("step"));
        SEPPIA_TEST_EQ(split_sse.content, std::string("42"));
        SEPPIA_TEST_EQ(split_sse.final_result.content, std::string("42"));
    }

    {
        text::ChatDialect json_tool_dialect = mg::chat_dialect();
        json_tool_dialect.tool_framing = text::ToolFraming::structured_channel;
        json_tool_dialect.tool_open = {};
        json_tool_dialect.tool_close = {};
        json_tool_dialect.tag_tools = {};
        const text::ChatFormat json_tool_fmt = make_bpe_recipient_format(
            json_tool_dialect, "<|start|>user<|message|>{{ messages[0].content }}<|eot|><|start|>assistant");
        const std::vector<int32_t> ids = json_tool_fmt.tokenizer().encode(
            " to=self<|message|>Plan.<|eom|><|start|>assistant to=functions.get_weather<|message|>"
            R"({"arguments":{"city":"Tokyo"}})"
            "<|eom|><|eot|>",
            true);
        const StreamedOutput out = run_stream_tokens(json_tool_fmt, ids);
        SEPPIA_TEST_EQ(out.reasoning, std::string("Plan."));
        SEPPIA_TEST_EQ(out.content, std::string(""));
        SEPPIA_TEST_EQ(out.final_result.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(out.final_result.tool_calls[0].name, std::string("functions.get_weather"));
        SEPPIA_TEST_EQ(Json::parse(out.final_result.tool_calls[0].arguments)
                           .at("city")
                           .get<std::string>(),
                       std::string("Tokyo"));
    }

    {
        const text::ChatFormat trailing_space_fmt = make_bpe_recipient_format(
            mg::chat_dialect(),
            "<|start|>user<|message|>{{ messages[0].content }}<|eot|><|start|>assistant ");
        const Json msgs = Json::array({{{"role", "user"}, {"content", "Hi"}}});
        text::ChatOptions opts{};
        opts.enable_thinking = false;
        const text::RenderedPrompt rendered = trailing_space_fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(rendered.text.ends_with("<|start|>assistant to=user<|message|>"));
        SEPPIA_TEST_CHECK(rendered.text.find("assistant  to=") == std::string::npos);
        const auto& nt = trailing_space_fmt.no_thinking_prefill();
        SEPPIA_TEST_CHECK(rendered.ids.size() >= nt.size());
        for (std::size_t i = 0; i < nt.size(); ++i) {
            SEPPIA_TEST_EQ(rendered.ids[rendered.ids.size() - nt.size() + i], nt[i]);
        }
    }

    {
        const auto check_fallback = [&](std::string_view raw, std::string_view expected_content) {
            const std::vector<int32_t> ids = bpe_fmt.tokenizer().encode(std::string(raw), true);
            const StreamedOutput out = run_stream_tokens(bpe_fmt, ids);
            SEPPIA_TEST_EQ(out.content, std::string(expected_content));
            SEPPIA_TEST_EQ(out.final_result.content, std::string(expected_content));
        };
        check_fallback("<|start|>Hello world<|eot|>", "Hello world");
        check_fallback("<|start|>assistant<|eot|>", "assistant");
        check_fallback("<|start|>!hello<|eot|>", "!hello");
        check_fallback("<|start|>\xF0\x9F\x8E\x89hello<|eot|>", "\xF0\x9F\x8E\x89hello");
        check_fallback("<|start|>to=user<|message|>direct<|eot|>", "direct");
        check_fallback("<|start|> to=user<|message|>spaced<|eot|>", "spaced");
        check_fallback("<|start|>tool to=user<|message|>role_t<|eot|>", "role_t");
    }
}

void test_issue598_commentary_backtick_and_grammar() {
    using Json = nlohmann::ordered_json;

    const text::ChatDialect& dialect = mg::chat_dialect();
    SEPPIA_TEST_EQ(dialect.tool_text_channel, std::string_view("commentary"));

    const text::ChatFormat byte_fmt = test::make_muse_glimmer_chat_format();
    const text::ChatFormat bpe_fmt =
        make_bpe_recipient_format(mg::chat_dialect(), test::muse_glimmer_chat_template());

    const Json tools = Json::array({
        {{"type", "function"},
         {"function",
          {{"name", "get_weather"},
           {"description", "Fetch weather"},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"city", {{"type", "string"}}}}},
             {"required", Json::array({"city"})}}}}}},
    });

    for (const text::ChatFormat* fmt_ptr : {&byte_fmt, &bpe_fmt}) {
        const text::ChatFormat& fmt = *fmt_ptr;
        const std::string raw =
            " to=self<|message|>Need weather for Rome.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking Rome weather now.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Rome</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        const std::vector<int32_t> ids = fmt.tokenizer().encode(raw, true);
        const text::Completion sync = fmt.parse(ids);
        const StreamedOutput sse = run_stream_tokens(fmt, ids);

        SEPPIA_TEST_EQ(sync.reasoning_content, std::string("Need weather for Rome."));
        SEPPIA_TEST_EQ(sync.content, std::string("Checking Rome weather now."));
        SEPPIA_TEST_EQ(sync.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(sync.tool_calls[0].name, std::string("get_weather"));
        SEPPIA_TEST_EQ(Json::parse(sync.tool_calls[0].arguments).at("city").get<std::string>(),
                       std::string("Rome"));
        SEPPIA_TEST_EQ(sync.finish_reason.value_or(""), std::string("tool_calls"));
        SEPPIA_TEST_EQ(sse.reasoning, sync.reasoning_content);
        SEPPIA_TEST_EQ(sse.content, sync.content);
        SEPPIA_TEST_EQ(sse.final_result.tool_calls.size(), sync.tool_calls.size());
        SEPPIA_TEST_EQ(sse.final_result.tool_calls[0].name, sync.tool_calls[0].name);
        SEPPIA_TEST_EQ(sse.final_result.tool_calls[0].arguments, sync.tool_calls[0].arguments);

        const Json roundtrip_msgs = Json::array({
            {{"role", "user"}, {"content", "Check Rome weather"}},
            {{"role", "assistant"},
             {"reasoning_content", sync.reasoning_content},
             {"content", sync.content},
             {"tool_calls",
              Json::array({{{"id", "call_rt_1"},
                            {"type", "function"},
                            {"function",
                             {{"name", sync.tool_calls[0].name},
                              {"arguments", sync.tool_calls[0].arguments}}}}})}},
            {{"role", "tool"}, {"tool_call_id", "call_rt_1"}, {"content", "Sunny 22C"}},
        });
        text::ChatOptions opts{};
        opts.template_kwargs = Json{{"current_date", "2026-12-25"}};
        const text::RenderedPrompt rendered = fmt.render(roundtrip_msgs, tools, opts);
        const std::string needle_self = "<|start|>assistant to=self<|message|>";
        const std::size_t assistant_pos = rendered.text.find(needle_self);
        SEPPIA_TEST_CHECK(assistant_pos != std::string::npos);
        const std::size_t tool_pos = rendered.text.find("<|start|>tool ", assistant_pos);
        SEPPIA_TEST_CHECK(tool_pos != std::string::npos);
        const std::string rendered_assistant =
            rendered.text.substr(assistant_pos, tool_pos - assistant_pos);
        const text::Completion reparsed =
            fmt.parse(fmt.tokenizer().encode(rendered_assistant, true));
        SEPPIA_TEST_EQ(reparsed.reasoning_content, sync.reasoning_content);
        SEPPIA_TEST_EQ(reparsed.content, sync.content);
        SEPPIA_TEST_EQ(reparsed.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(reparsed.tool_calls[0].name, std::string("get_weather"));

        const std::string quoted_inline =
            " to=self<|message|>Remember `to=user<|message|>` and ` to=user<|message|>` stay private.<|eom|>"
            "<|start|>assistant to=user<|message|>Visible reply.<|eot|>";
        const StreamedOutput inline_out =
            run_stream_tokens(fmt, fmt.tokenizer().encode(quoted_inline, true));
        SEPPIA_TEST_EQ(inline_out.reasoning,
                       std::string("Remember `to=user<|message|>` and ` to=user<|message|>` stay private."));
        SEPPIA_TEST_EQ(inline_out.content, std::string("Visible reply."));

        const std::string quoted_fence =
            " to=self<|message|>Example:\n```\nto=user<|message|>inside fence\n```\nStill thinking.<|eom|>"
            "<|start|>assistant to=user<|message|>After fence.<|eot|>";
        const StreamedOutput fence_out =
            run_stream_tokens(fmt, fmt.tokenizer().encode(quoted_fence, true));
        SEPPIA_TEST_EQ(fence_out.reasoning,
                       std::string("Example:\n```\nto=user<|message|>inside fence\n```\nStill thinking."));
        SEPPIA_TEST_EQ(fence_out.content, std::string("After fence."));
    }

    {
        const text::Tokenizer& tok = byte_fmt.tokenizer();
        const std::vector<int32_t> bare_switch =
            tok.encode(" to=self<|message|>abc to=user<|message|>xyz<|eot|>", true);
        const text::Completion parsed = byte_fmt.parse(bare_switch);
        SEPPIA_TEST_EQ(parsed.reasoning_content, std::string("abc"));
        SEPPIA_TEST_EQ(parsed.content, std::string("xyz"));
        SEPPIA_TEST_EQ(parsed.reasoning_tokens, 3);
    }

    {
        text::GrammarCache engine(byte_fmt);
        const text::Tokenizer& tok = byte_fmt.tokenizer();
        const std::string weather_xml =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Rome</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        const auto accept_str = [&](TokenConstraint& c, std::string_view s) {
            for (const int32_t id : tok.encode(std::string(s), true)) {
                if (!c.try_accept(id)) return false;
            }
            return true;
        };

        const text::ToolChoice req{.kind = text::ToolChoiceKind::required};
        auto c_think = engine.create_tool_constraint(req, tools, true, true, {});
        SEPPIA_TEST_CHECK(c_think != nullptr);
        const int mark = c_think->checkpoint();
        SEPPIA_TEST_CHECK(accept_str(
            *c_think,
            " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>" +
                weather_xml + "<|eot|>"));
        SEPPIA_TEST_CHECK(!c_think->is_active());

        c_think->rollback_to(mark);
        SEPPIA_TEST_CHECK(accept_str(
            *c_think,
            " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>" +
                weather_xml + "<|eot|>"));
        SEPPIA_TEST_CHECK(!c_think->is_active());

        c_think->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accept_str(*c_think, " to=commentary<|message|>Only commentary.<|eot|>"));
        c_think->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accept_str(
            *c_think,
            " to=commentary<|message|>One.<|eom|><|start|>assistant to=commentary<|message|>Two.<|eom|>"));

        auto c_no_think = engine.create_tool_constraint(req, tools, false, false, {});
        SEPPIA_TEST_CHECK(c_no_think != nullptr);
        const int nt_mark = c_no_think->checkpoint();
        SEPPIA_TEST_CHECK(!accept_str(*c_no_think, " to=self<|message|>blocked"));
        c_no_think->rollback_to(nt_mark);
        SEPPIA_TEST_CHECK(accept_str(
            *c_no_think,
            " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>" +
                weather_xml + "<|eot|>"));
        SEPPIA_TEST_CHECK(!c_no_think->is_active());
    }
}

void test_can_fuse_parts_nvfp4_ggml_scale_guard() {
    test::TempDir tmp("seppia_mg_nvfp4_fuse");
    const auto path = tmp.child("fuse.gguf");
    const std::vector<uint8_t> nv_raw(4u * 36u, 0u);
    const std::array<float, 1> s_a = {0.25f};
    const std::array<float, 1> s_b = {0.5f};
    test::GgufWriter w;
    w.header(6, 1);
    w.kv_str("general.architecture", "muse_glimmer");
    const std::array<uint64_t, 2> ne{64u, 4u};
    w.add_tensor("blk.0.attn_q.weight", ne, 40u,
                 std::as_bytes(std::span<const uint8_t>(nv_raw)));
    w.add_f32_tensor("blk.0.attn_q.scale", {1u}, s_a);
    w.add_tensor("blk.0.attn_k.weight", ne, 40u,
                 std::as_bytes(std::span<const uint8_t>(nv_raw)));
    w.add_f32_tensor("blk.0.attn_k.scale", {1u}, s_a);
    w.add_tensor("blk.0.attn_v.weight", ne, 40u,
                 std::as_bytes(std::span<const uint8_t>(nv_raw)));
    w.add_f32_tensor("blk.0.attn_v.scale", {1u}, s_b);
    w.emit_tensors();
    w.write_to(path);

    weights::checkpoint::Bundle bundle(path);
    const std::array<std::string, 2> same_names{"blk.0.attn_q.weight", "blk.0.attn_k.weight"};
    const std::array<std::string, 2> diff_names{"blk.0.attn_q.weight", "blk.0.attn_v.weight"};
    SEPPIA_TEST_CHECK(models::can_fuse_dense_parts(bundle, same_names, false));
    SEPPIA_TEST_CHECK(!models::can_fuse_dense_parts(bundle, diff_names, false));
}

void test_issue648b_muse_glimmer_bound_arena_ssot() {
    const mg::ArchParams arch = mg::default_arch_params();
    SEPPIA_TEST_EQ(mg::estimate_seal_stash_arena_bytes(arch, kv::Format::fp8), std::size_t{0});
    const std::size_t seal4_stash = mg::estimate_seal_stash_arena_bytes(arch, kv::Format::seal4);
    SEPPIA_TEST_CHECK(seal4_stash > 0);
    SEPPIA_TEST_EQ(seal4_stash, mg::estimate_seal_stash_arena_bytes(arch, kv::Format::seal2));

    const std::size_t swa_stash = mg::estimate_swa_stash_arena_bytes(arch);
    const std::size_t fixed_io = mg::estimate_fixed_io_arena_bytes(arch);
    const std::size_t prefill_io = mg::layout_prefill_io(2048, arch.hidden).total_bytes;
    const std::size_t taps_0 = mg::estimate_taps_arena_bytes(arch, 0);
    const std::size_t taps_5 = mg::estimate_taps_arena_bytes(arch, 5);
    const std::size_t ptaps_5 = mg::estimate_prefill_taps_arena_bytes(arch, 2048, 5);
    SEPPIA_TEST_CHECK(swa_stash > 0);
    SEPPIA_TEST_CHECK(fixed_io > (std::size_t{15} << 20));
    SEPPIA_TEST_CHECK(prefill_io > (std::size_t{20} << 20));
    SEPPIA_TEST_EQ(taps_0, std::size_t{0});
    SEPPIA_TEST_CHECK(taps_5 > (std::size_t{8} << 20));
    SEPPIA_TEST_CHECK(ptaps_5 > (std::size_t{120} << 20));

    const std::size_t bound_0 = mg::estimate_bound_arena_bytes(arch, 2048, 0);
    const std::size_t bound_5 = mg::estimate_bound_arena_bytes(arch, 2048, 5);
    SEPPIA_TEST_EQ(bound_5 - bound_0, taps_5 + ptaps_5);

    const models::Family* fam = models::find_family(models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(fam != nullptr);
    SEPPIA_TEST_EQ(fam->caps.max_verify_nodes, 16);
    SEPPIA_TEST_EQ(mg::max_solo_tree_nodes(kv::Format::fp8), 16);
    SEPPIA_TEST_EQ(mg::max_solo_tree_nodes(kv::Format::bf16), 16);
    SEPPIA_TEST_EQ(mg::max_solo_tree_nodes(kv::Format::seal4), 16);
    SEPPIA_TEST_EQ(mg::max_solo_tree_nodes(kv::Format::seal2), 16);
    models::DetectedModel det{};
    det.family = models::ArchFamily::muse_glimmer;
    det.config = arch.to_model_config();

    models::FootprintProbeInput pin{};
    pin.config = det.config;
    pin.facts.cc_major = 8;
    pin.facts.cc_minor = 9;
    pin.facts.has_fp8 = true;
    pin.profile.precision.kv = kv::Format::fp8;
    pin.profile.prefill_chunk_tokens = 2048;
    const mem::ModelFootprint fp0 = models::probe_footprint(det, pin);

    SEPPIA_TEST_CHECK(fp0.aliases_prefill_decode_scratch);
    SEPPIA_TEST_EQ(fp0.min_verify_rows, mg::k_max_decode_m);
    SEPPIA_TEST_EQ(fp0.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)].fixed_bytes,
                   std::size_t{0});
    SEPPIA_TEST_EQ(fp0.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)].fixed_bytes,
                   seal4_stash);
    const std::size_t bound_dec_0 = mg::estimate_bound_arena_bytes(arch, mg::k_max_decode_m, 0);
    const std::size_t bound_min_0 = mg::estimate_bound_arena_bytes(arch, 512, 0);
    const std::size_t ptaps_dec_5 =
        mg::estimate_prefill_taps_arena_bytes(arch, mg::k_max_decode_m, 5);
    const std::size_t ptaps_min_5 = mg::estimate_prefill_taps_arena_bytes(arch, 512, 5);
    SEPPIA_TEST_CHECK(fp0.decode_scratch_bytes > bound_dec_0);
    SEPPIA_TEST_CHECK(fp0.prefill.minimum_bytes > bound_min_0);
    SEPPIA_TEST_CHECK(fp0.prefill.preferred_bytes > bound_0);

    models::FootprintProbeInput pin_dflash = pin;
    pin_dflash.has_drafter = true;
    pin_dflash.drafter_tap_count = 5;
    const mem::ModelFootprint fp5 = models::probe_footprint(det, pin_dflash);
    SEPPIA_TEST_EQ(fp5.drafter.tap_count, 5);
    SEPPIA_TEST_EQ(fp5.decode_scratch_bytes - fp0.decode_scratch_bytes, taps_5 + ptaps_dec_5);
    SEPPIA_TEST_EQ(fp5.prefill.minimum_bytes - fp0.prefill.minimum_bytes, taps_5 + ptaps_min_5);
    SEPPIA_TEST_EQ(fp5.prefill.preferred_bytes - fp0.prefill.preferred_bytes, taps_5 + ptaps_5);
}

void test_prefill_scratch_and_embed_host_payload_ssot() {
    const models::Family* fam = models::find_family(models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(fam != nullptr && fam->probe_footprint != nullptr);

    auto probe_for = [&](const mg::ArchParams& arch, int chunk,
                         const std::filesystem::path& model_path = {}) {
        models::FootprintProbeInput pin{};
        pin.model_path = model_path;
        pin.config = arch.to_model_config();
        pin.facts.cc_major = 8;
        pin.facts.cc_minor = 9;
        pin.facts.has_fp8 = true;
        pin.profile.precision.kv = kv::Format::fp8;
        pin.profile.prefill_chunk_tokens = chunk;
        return fam->probe_footprint(pin);
    };

    const mg::ArchParams def_arch = mg::default_arch_params();
    std::size_t prev_chunk_bytes = 0;
    for (int chunk : {1, 64, 512, 4096}) {
        const mem::ModelFootprint fp = probe_for(def_arch, chunk);
        if (chunk <= 512) {
            SEPPIA_TEST_EQ(fp.prefill.minimum_bytes, fp.prefill.preferred_bytes);
        } else {
            SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes < fp.prefill.preferred_bytes);
        }
        SEPPIA_TEST_CHECK(fp.prefill.preferred_bytes >= prev_chunk_bytes);
        prev_chunk_bytes = fp.prefill.preferred_bytes;
    }
    SEPPIA_TEST_CHECK(probe_for(def_arch, 4096).prefill.preferred_bytes >
                      probe_for(def_arch, 64).prefill.preferred_bytes);

    mg::ArchParams swa_arch = def_arch;
    swa_arch.kv_heads = 16;
    swa_arch.head_dim = 128;
    std::size_t prev_win_bytes = 0;
    for (int win : {0, 2048, 8192, 32768}) {
        swa_arch.sliding_window_tokens = win;
        const mem::ModelFootprint fp = probe_for(swa_arch, 64);
        SEPPIA_TEST_CHECK(fp.prefill.preferred_bytes >= prev_win_bytes);
        prev_win_bytes = fp.prefill.preferred_bytes;
    }
    swa_arch.sliding_window_tokens = 32768;
    const std::size_t win_32k = probe_for(swa_arch, 64).prefill.preferred_bytes;
    swa_arch.sliding_window_tokens = 0;
    const std::size_t win_0 = probe_for(swa_arch, 64).prefill.preferred_bytes;
    SEPPIA_TEST_CHECK(win_32k > win_0);

    mg::ArchParams wide_mlp = def_arch;
    wide_mlp.inter_size = 65536;
    const mem::ModelFootprint fp_wide = probe_for(wide_mlp, 1024);
    const mem::ModelFootprint fp_narrow = probe_for(def_arch, 1024);
    SEPPIA_TEST_CHECK(fp_wide.prefill.preferred_bytes > fp_narrow.prefill.preferred_bytes);

    test::TempDir tmp("seppia_726_mg_embed_payload");
    constexpr int k_vocab = 256;
    constexpr int k_hidden = 128;
    const auto write_cfg = [&](const std::filesystem::path& dir) {
        std::filesystem::create_directories(dir);
        test::write_text_file(
            dir / "config.json",
            "{\n"
            "  \"model_type\": \"muse_glimmer\",\n"
            "  \"text_config\": {\n"
            "    \"model_type\": \"muse_glimmer_text\",\n"
            "    \"hidden_size\": 128,\n"
            "    \"num_hidden_layers\": 2,\n"
            "    \"num_attention_heads\": 2,\n"
            "    \"num_key_value_heads\": 2,\n"
            "    \"head_dim\": 64,\n"
            "    \"intermediate_size\": 256,\n"
            "    \"vocab_size\": 256,\n"
            "    \"sliding_window\": 64,\n"
            "    \"max_position_embeddings\": 512\n"
            "  }\n"
            "}\n");
    };
    const std::vector<std::byte> bf16_buf(
        static_cast<std::size_t>(k_vocab) * k_hidden * sizeof(uint16_t), std::byte{0});
    const std::vector<std::byte> f32_buf(
        static_cast<std::size_t>(k_vocab) * k_hidden * sizeof(float), std::byte{0});

    {
        const auto dir = tmp.child("bf16");
        write_cfg(dir);
        weights::safetensors::write_file(
            dir / "model.safetensors",
            std::array<weights::safetensors::WriteTensor, 2>{{
                {"model.language_model.embed_tokens.weight",
                 weights::Storage::bf16,
                 {k_vocab, k_hidden},
                 bf16_buf},
                {"lm_head.weight", weights::Storage::bf16, {k_vocab, k_hidden}, bf16_buf},
            }});
        const auto fp = probe_for(def_arch, 64, dir);
        SEPPIA_TEST_CHECK(fp.supports_embed_host);
        SEPPIA_TEST_EQ(fp.embed_host_payload_bytes, bf16_buf.size());
    }
    {
        const auto dir = tmp.child("nvfp4");
        write_cfg(dir);
        const std::vector<std::byte> packed(
            static_cast<std::size_t>(k_vocab) * (k_hidden / 2), std::byte{0});
        const std::vector<std::byte> scales(
            static_cast<std::size_t>(k_vocab) * (k_hidden / 16), std::byte{0x38});
        const float one = 1.0f;
        std::vector<std::byte> s2(sizeof(float));
        std::memcpy(s2.data(), &one, sizeof(float));
        weights::safetensors::write_file(
            dir / "model.safetensors",
            std::array<weights::safetensors::WriteTensor, 4>{{
                {"model.language_model.embed_tokens.weight",
                 weights::Storage::u8,
                 {k_vocab, k_hidden / 2},
                 packed},
                {"model.language_model.embed_tokens.weight_scale",
                 weights::Storage::fp8_e4m3,
                 {k_vocab, k_hidden / 16},
                 scales},
                {"model.language_model.embed_tokens.weight_scale_2", weights::Storage::f32, {}, s2},
                {"lm_head.weight", weights::Storage::bf16, {k_vocab, k_hidden}, bf16_buf},
            }});
        const auto fp = probe_for(def_arch, 64, dir);
        SEPPIA_TEST_CHECK(fp.supports_embed_host);
        SEPPIA_TEST_EQ(fp.embed_host_payload_bytes, fp.embed_bytes);
        SEPPIA_TEST_CHECK(fp.embed_host_payload_bytes < bf16_buf.size());
    }
    {
        const auto dir = tmp.child("f32_expand");
        write_cfg(dir);
        weights::safetensors::write_file(
            dir / "model.safetensors",
            std::array<weights::safetensors::WriteTensor, 2>{{
                {"model.language_model.embed_tokens.weight",
                 weights::Storage::f32,
                 {k_vocab, k_hidden},
                 f32_buf},
                {"lm_head.weight", weights::Storage::bf16, {k_vocab, k_hidden}, bf16_buf},
            }});
        const auto fp = probe_for(def_arch, 64, dir);
        SEPPIA_TEST_CHECK(fp.supports_embed_host);
        SEPPIA_TEST_EQ(fp.embed_host_payload_bytes, std::max(fp.embed_bytes, bf16_buf.size()));
    }
}

void test_warm_graph_solo_budget_cartesian_parity() {
    constexpr int k_max_slots = 4;
    const std::array<int, 3> slot_buckets{1, 2, 4};
    const std::array<int, 6> verify_caps{0, 1, 8, 16, 32, nn::k_max_spec_verify_rows + 16};
    for (const bool has_drafter : {false, true}) {
        for (const bool fast_head : {false, true}) {
            for (const bool has_taps : {false, true}) {
                if (has_taps && !has_drafter) continue;
                for (const bool supports_tree : {false, true}) {
                    if (supports_tree && !has_taps) continue;
                    const mem::WarmGraphProfile profile = mg::warm_graph_profile({
                        .fast_head = fast_head,
                        .has_drafter = has_drafter,
                        .record_taps = has_taps,
                        .use_trees = supports_tree,
                    });
                    for (const bool embed_on_host : {false, true}) {
                        for (const bool kv_is_sealed : {false, true}) {
                            for (const mem::SoloWideMode solo_wide :
                                 {mem::SoloWideMode::none, mem::SoloWideMode::wide_suffix}) {
                                for (const int req_verify : verify_caps) {
                                    const int clamped_verify =
                                        std::clamp(req_verify, 0, nn::k_max_spec_verify_rows);
                                    const mem::PoolConfig pool_cfg{
                                        .max_slots = k_max_slots,
                                        .max_spec_verify_rows = clamped_verify,
                                        .suffix_slots = has_drafter ? 1 : 0,
                                    };
                                    const int verify_cap =
                                        mem::floor_verify_bucket_rows(pool_cfg.max_spec_verify_rows);
                                    std::vector<int> verify_buckets;
                                    if (verify_cap > 1) {
                                        for (int rows : mem::k_verify_bucket_rows) {
                                            if (rows > 1 && rows <= verify_cap) {
                                                verify_buckets.push_back(rows);
                                            }
                                        }
                                    }
                                    const mem::WarmGraphPlan plan{
                                        .flags = profile.flags | mem::k_warm_graphs_enabled |
                                                 mem::k_warm_pool_ready |
                                                 (pool_cfg.suffix_slots > 0
                                                      ? mem::k_warm_suffix_burst
                                                      : mem::k_warm_none),
                                        .max_slots = k_max_slots,
                                        .max_verify_rows = verify_cap,
                                        .max_decode_m = profile.max_decode_m,
                                    };
                                    std::set<std::uint64_t> batch_keys;
                                    const auto record_batch = [&](const mem::WarmBatch& b) {
                                        batch_keys.insert(mem::warm_batch_graph_key(b, profile));
                                    };
                                    mem::for_each_warm_graph(plan, slot_buckets, verify_buckets,
                                                             record_batch);
                                    const mg::StepKeyContext key_ctx{
                                        .kv_format =
                                            kv_is_sealed ? kv::Format::seal4 : kv::Format::fp8,
                                        .kv_generation = 1u,
                                    };
                                    const int solo_cap =
                                        verify_buckets.empty()
                                            ? 1
                                            : std::max(verify_buckets.back(), k_max_slots);
                                    const mg::SoloWarmConfig solo_cfg{
                                        .fast_head = fast_head,
                                        .has_drafter = has_drafter && !verify_buckets.empty(),
                                        .has_taps = has_taps,
                                        .supports_tree = supports_tree,
                                        .embed_on_host = embed_on_host,
                                        .kv_is_sealed = kv_is_sealed,
                                        .verify_cap = solo_cap,
                                        .max_ctx = 4096,
                                        .solo_wide = solo_wide,
                                    };
                                    std::size_t emitted_count = 0;
                                    std::size_t emitted_wide = 0;
                                    std::size_t emitted_gpu_embed = 0;
                                    std::vector<nn::StepKey> unique_solo_keys;
                                    const auto record_solo = [&](const mg::SoloWarmSpec& sp) {
                                        ++emitted_count;
                                        if (sp.rows > mg::k_max_decode_m) ++emitted_wide;
                                        if (sp.is_device_handoff || sp.is_tree) {
                                            ++emitted_gpu_embed;
                                        }
                                        const std::uint8_t flags = mg::make_solo_step_flags(
                                            true, false, sp.rows, sp.record_taps, sp.is_tree,
                                            sp.is_device_handoff);
                                        const nn::StepKind sk =
                                            sp.rows > 1 ? nn::StepKind::wide_verify
                                                        : nn::StepKind::linear_decode;
                                        const nn::StepKey key = mg::make_step_key(
                                            key_ctx, sp.rows, 1, sp.head_path, sk, flags);
                                        if (std::ranges::find(unique_solo_keys, key) ==
                                            unique_solo_keys.end()) {
                                            unique_solo_keys.push_back(key);
                                        }
                                    };
                                    mg::for_each_solo_warm_spec(solo_cfg, record_solo);
                                    SEPPIA_TEST_EQ(emitted_count, unique_solo_keys.size());
                                    const mem::GraphCostFlags gflags{
                                        .embed_on_host = embed_on_host,
                                        .kv_is_sealed = kv_is_sealed,
                                        .solo_wide = solo_wide,
                                    };
                                    const std::size_t total_budget = mem::count_warm_graphs(
                                        profile, pool_cfg, has_drafter, gflags);
                                    SEPPIA_TEST_CHECK(total_budget >= batch_keys.size());
                                    const std::size_t budget_solo =
                                        total_budget - batch_keys.size();
                                    if (verify_cap == 0 || verify_cap >= mg::k_max_decode_m) {
                                        SEPPIA_TEST_EQ(unique_solo_keys.size(), budget_solo);
                                    } else {
                                        SEPPIA_TEST_CHECK(unique_solo_keys.size() <= budget_solo);
                                    }
                                    if (kv_is_sealed) {
                                        SEPPIA_TEST_EQ(emitted_wide, std::size_t{0});
                                        if (has_drafter && fast_head && !embed_on_host &&
                                            verify_cap >= mg::k_max_decode_m) {
                                            const std::size_t want_gpu =
                                                static_cast<std::size_t>(mg::k_max_decode_m - 1) +
                                                ((has_taps && supports_tree)
                                                     ? mg::k_solo_tree_widths.size()
                                                     : std::size_t{0});
                                            SEPPIA_TEST_EQ(emitted_gpu_embed, want_gpu);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("models_muse_glimmer", [] {
        test_arch_defaults_and_validation();
        test_json_and_gguf_probe();
        test_hf_canonical_legacy_and_gguf_names();
        test_jinja_sameas_and_unique();
        test_verbatim_chat_template_and_prompt_metadata();
        test_recipient_turn_open_and_no_thinking_prefill();
        test_repeated_invoke_names_resolve_to_declared_tool();
        test_issue598_commentary_backtick_and_grammar();
        test_concurrent_probe_and_chat_tsan();
        test_can_fuse_parts_nvfp4_ggml_scale_guard();
        test_issue648b_muse_glimmer_bound_arena_ssot();
        test_prefill_scratch_and_embed_host_payload_ssot();
        test_warm_graph_solo_budget_cartesian_parity();
    });
}
