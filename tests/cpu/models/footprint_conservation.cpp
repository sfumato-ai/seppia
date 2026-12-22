#include "core/checkpoint.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "models/common/footprint.h"
#include "models/common/registry.h"
#include "models/inkling2/arch.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace seppia;
using namespace seppia::models;

constexpr uint32_t k_ggml_bf16 = 30u;

std::vector<std::byte> make_bf16_bytes(std::size_t elems) {
    return std::vector<std::byte>(elems * sizeof(uint16_t), std::byte{0x3Cu});
}

void write_mmproj_gguf(const fs::path& path, int out_hidden) {
    const std::vector<std::byte> payload = make_bf16_bytes(static_cast<std::size_t>(out_hidden * 4));
    test::GgufWriter w;
    w.header(1, 3);
    w.kv_str("general.architecture", "clip");
    w.kv_str("general.type", "mmproj");
    w.kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(out_hidden));
    const std::array<uint64_t, 2> dims = {4u, static_cast<uint64_t>(out_hidden)};
    w.add_tensor("v.proj.weight", dims, k_ggml_bf16, payload);
    w.emit_tensors(32);
    w.write_to(path);
}

struct FamilyFixtureSpec {
    ArchFamily id = ArchFamily::unknown;
    std::string gguf_arch;
    std::string json_config;
    std::string st_embed;
    std::string st_head;
    std::string st_dense;
    std::string st_vision;
    std::string st_drafter;
    std::string st_expert;
    std::string st_host_table;
    std::string gguf_extra_dense;
    bool has_experts = false;
    bool has_host_table = false;
    bool auto_mmproj = false;
    bool expect_embed_host = true;
};

FamilyFixtureSpec fixture_for(ArchFamily id) {
    switch (id) {
        case ArchFamily::qwen4:
            return {
                .id = id,
                .gguf_arch = "qwen4exp",
                .json_config =
                    R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"num_experts":4,"num_experts_per_tok":2})",
                .st_embed = "model.language_model.embed_tokens.weight",
                .st_head = "lm_head.weight",
                .st_dense = "model.language_model.layers.0.self_attn.q_proj.weight",
                .st_vision = "model.visual.patch_embed.proj.weight",
                .st_drafter = "mtp.layers.0.self_attn.q_proj.weight",
                .st_expert = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                .st_host_table =
                    "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight",
                .gguf_extra_dense = "blk.0.attn_q.weight",
                .has_experts = true,
                .has_host_table = true,
                .auto_mmproj = true,
                .expect_embed_host = true,
            };
        case ArchFamily::qwen35:
            return {
                .id = id,
                .gguf_arch = "qwen35moe",
                .json_config =
                    R"({"model_type":"qwen3_5_moe","architectures":["Qwen3_5MoeForCausalLM"],"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"num_experts":4,"num_experts_per_tok":2})",
                .st_embed = "model.embed_tokens.weight",
                .st_head = "lm_head.weight",
                .st_dense = "model.layers.0.self_attn.q_proj.weight",
                .st_vision = "visual.patch_embed.proj.weight",
                .st_drafter = "mtp.fc.weight",
                .st_expert = "model.layers.0.mlp.experts.0.gate_proj.weight",
                .st_host_table = "",
                .gguf_extra_dense = "blk.0.attn_q.weight",
                .has_experts = true,
                .has_host_table = false,
                .auto_mmproj = true,
                .expect_embed_host = true,
            };
        case ArchFamily::nemochonk:
            return {
                .id = id,
                .gguf_arch = "nemochonk",
                .json_config =
                    R"({"model_type":"nemochonk","architectures":["NemochonkForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"hybrid_layer_pattern":"ME","num_experts":4,"num_experts_per_tok":2,"gdp":{"enabled":true},"residual":{"wide_residual":{"enabled":true}}})",
                .st_embed = "mm_embeddings.tok_embeddings.weight",
                .st_head = "output.weight",
                .st_dense = "layers.0.mixer.in_proj.weight",
                .st_vision = "mm_embeddings.vision_language_projection.weight",
                .st_drafter = "mtp.proj.weight",
                .st_expert = "layers.1.experts.0.w1.weight",
                .st_host_table = "",
                .gguf_extra_dense = "blk.0.attn_q.weight",
                .has_experts = true,
                .has_host_table = false,
                .auto_mmproj = true,
                .expect_embed_host = true,
            };
        case ArchFamily::deepseek:
            return {
                .id = id,
                .gguf_arch = "deepseek41",
                .json_config =
                    R"({"model_type":"deepseek_v41","architectures":["DeepseekV41ForCausalLM"],"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"vocab_size":1024,"n_routed_experts":4,"num_experts_per_tok":2,"kv_lora_rank":64,"q_lora_rank":64,"qk_rope_head_dim":32,"qk_nope_head_dim":32,"v_head_dim":32,"compress_ratios":[1,1],"kv_source_layer_ids":[0,1],"index_source_layer_ids":[0,1],"engram_layer_ids":[0]})",
                .st_embed = "language_model.model.embed_tokens.weight",
                .st_head = "language_model.lm_head.weight",
                .st_dense = "language_model.model.layers.0.self_attn.q_a_proj.weight",
                .st_vision = "model.vision_tower.patch.weight",
                .st_drafter = "language_model.mtp.0.proj.weight",
                .st_expert = "pack.layers.0.experts.0.w1.weight",
                .st_host_table = "language_model.model.layers.0.engram.table.weight",
                .gguf_extra_dense = "blk.0.attn_q_a.weight",
                .has_experts = true,
                .has_host_table = true,
                .auto_mmproj = false,
                .expect_embed_host = false,
            };
        case ArchFamily::inkling2:
            return {
                .id = id,
                .gguf_arch = "inkling2_loop",
                .json_config =
                    R"({"model_type":"inkling2","architectures":["Inkling2ForCausalLM"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":24,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"loop_start":4,"loop_end":20,"loop_passes":2})",
                .st_embed = "model.llm.embed.weight",
                .st_head = "model.llm.unembed.weight",
                .st_dense = "model.llm.layers.0.attn.qkv.weight",
                .st_vision = "model.vision_tower.patch.weight",
                .st_drafter = "mtp.layers.0.proj.weight",
                .st_expert = "",
                .st_host_table = "",
                .gguf_extra_dense = "blk.0.attn_qkv.weight",
                .has_experts = false,
                .has_host_table = false,
                .auto_mmproj = false,
                .expect_embed_host = true,
            };
        case ArchFamily::muse_glimmer:
            return {
                .id = id,
                .gguf_arch = "muse_glimmer",
                .json_config =
                    R"({"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],"hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024,"sliding_window":128,"layer_types":["sliding_attention","full_attention"]})",
                .st_embed = "model.embed_tokens.weight",
                .st_head = "lm_head.weight",
                .st_dense = "model.layers.0.self_attn.q_proj.weight",
                .st_vision = "visual.patch_embed.proj.weight",
                .st_drafter = "mtp.layers.0.proj.weight",
                .st_expert = "",
                .st_host_table = "",
                .gguf_extra_dense = "blk.0.attn_q.weight",
                .has_experts = false,
                .has_host_table = false,
                .auto_mmproj = true,
                .expect_embed_host = true,
            };
        default:
            return {};
    }
}

std::size_t expected_aligned(std::size_t raw_bytes, weights::DenseFormat fmt = weights::DenseFormat::bf16) {
    checkpoint::TensorInfo ti{};
    ti.storage = weights::Storage::bf16;
    ti.bytes = raw_bytes;
    return storage_tensor_bytes(ti, fmt);
}

void write_family_gguf(const fs::path& path, const FamilyFixtureSpec& spec,
                       const std::vector<std::byte>& embed_b,
                       const std::vector<std::byte>& head_b,
                       const std::vector<std::byte>& dense_b,
                       const std::vector<std::byte>& expert_b,
                       const std::vector<std::byte>& host_b) {
    test::GgufWriter w;
    const std::size_t n_tensors = 3u + (spec.has_experts ? 1u : 0u) + (spec.has_host_table ? 1u : 0u);
    std::size_t n_kv = 8u;
    if (spec.id == ArchFamily::inkling2) n_kv += 6u;
    if (spec.id == ArchFamily::deepseek) n_kv += 4u;
    if (spec.id == ArchFamily::qwen35 || spec.id == ArchFamily::qwen4 ||
        spec.id == ArchFamily::nemochonk) {
        n_kv += 2u;
    }
    if (spec.id == ArchFamily::nemochonk) n_kv += 1u;
    if (spec.id == ArchFamily::muse_glimmer) n_kv += 1u;
    w.header(n_tensors, n_kv);
    const std::string pfx = spec.gguf_arch + ".";
    w.kv_str("general.architecture", spec.gguf_arch);
    if (spec.id == ArchFamily::inkling2) {
        w.kv_u32(pfx + "embedding_length", static_cast<uint32_t>(inkling2::k_hidden));
        w.kv_u32(pfx + "block_count", static_cast<uint32_t>(inkling2::k_layers));
        w.kv_u32(pfx + "attention.head_count", static_cast<uint32_t>(inkling2::k_q_heads));
        w.kv_u32(pfx + "attention.head_count_kv", static_cast<uint32_t>(inkling2::k_kv_heads));
        w.kv_u32(pfx + "attention.key_length", static_cast<uint32_t>(inkling2::k_head_dim));
        w.kv_u32(pfx + "expert_feed_forward_length", static_cast<uint32_t>(inkling2::k_inter));
        w.kv_u32(pfx + "vocab_size", static_cast<uint32_t>(inkling2::k_vocab_padded));
        w.kv_u32(pfx + "expert_count", static_cast<uint32_t>(inkling2::k_experts));
        w.kv_u32(pfx + "expert_used_count", static_cast<uint32_t>(inkling2::k_top_k));
        w.kv_u32(pfx + "loop.start", static_cast<uint32_t>(inkling2::k_loop_start));
        w.kv_u32(pfx + "loop.end", static_cast<uint32_t>(inkling2::k_loop_end));
        w.kv_u32(pfx + "loop.count", static_cast<uint32_t>(inkling2::k_loop_passes));
        w.kv_u32(pfx + "loop.gate_rank", static_cast<uint32_t>(inkling2::k_gate_rank));
    } else {
        w.kv_u32(pfx + "embedding_length", 256u);
        w.kv_u32(pfx + "block_count", 2u);
        w.kv_u32(pfx + "attention.head_count", 4u);
        w.kv_u32(pfx + "attention.head_count_kv", 2u);
        w.kv_u32(pfx + "attention.key_length", 64u);
        w.kv_u32(pfx + "feed_forward_length", 512u);
        w.kv_u32(pfx + "vocab_size", 1024u);
    }
    if (spec.id == ArchFamily::qwen35 || spec.id == ArchFamily::qwen4 ||
        spec.id == ArchFamily::nemochonk) {
        w.kv_u32(pfx + "expert_count", 4u);
        w.kv_u32(pfx + "expert_used_count", 2u);
    }
    if (spec.id == ArchFamily::deepseek) {
        w.kv_u32(pfx + "expert_count", 4u);
        w.kv_u32(pfx + "expert_used_count", 2u);
        w.kv_u32(pfx + "attention.kv_lora_rank", 64u);
        w.kv_u32(pfx + "attention.q_lora_rank", 64u);
    } else if (spec.id == ArchFamily::nemochonk) {
        w.kv_str(pfx + "hybrid_layer_pattern", "ME");
    } else if (spec.id == ArchFamily::muse_glimmer) {
        w.kv_u32(pfx + "attention.sliding_window", 128u);
    }

    const std::array<uint64_t, 2> d_embed = {256u, 32u};
    const std::array<uint64_t, 2> d_head = {256u, 24u};
    const std::array<uint64_t, 2> d_dense = {256u, 16u};
    const std::array<uint64_t, 2> d_exp = {128u, 16u};
    const std::array<uint64_t, 2> d_host = {64u, 8u};
    w.add_tensor("token_embd.weight", d_embed, k_ggml_bf16, embed_b);
    w.add_tensor("output.weight", d_head, k_ggml_bf16, head_b);
    w.add_tensor(spec.gguf_extra_dense, d_dense, k_ggml_bf16, dense_b);
    if (spec.has_experts) {
        w.add_tensor("blk.0.ffn_gate_exps.weight", d_exp, k_ggml_bf16, expert_b);
    }
    if (spec.has_host_table) {
        w.add_tensor("per_layer_token_embd.weight", d_host, k_ggml_bf16, host_b);
    }
    w.emit_tensors(32);
    w.write_to(path);
}

void test_registry_caps_ssot() {
    int runtime_count = 0;
    for (const Family& fam : families()) {
        SEPPIA_TEST_CHECK(fam.id != ArchFamily::unknown);
        SEPPIA_TEST_CHECK(!fam.name.empty());
        SEPPIA_TEST_CHECK(fam.matches_arch != nullptr);
        if (fam.caps.has_runtime) {
            ++runtime_count;
            SEPPIA_TEST_CHECK(fam.default_config != nullptr);
            SEPPIA_TEST_CHECK(fam.parse_json != nullptr);
            SEPPIA_TEST_CHECK(fam.parse_gguf != nullptr);
            SEPPIA_TEST_CHECK(fam.chat_dialect != nullptr);
            SEPPIA_TEST_CHECK(fam.probe_footprint != nullptr);
            SEPPIA_TEST_CHECK(has_runtime(fam.id));
        }
    }
    SEPPIA_TEST_EQ(runtime_count, 6);
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::unknown));
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::llama));
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::qwen3));
    SEPPIA_TEST_CHECK(!has_runtime(ArchFamily::gemma));
}

void test_all_families_safetensors_and_gguf_conservation() {
    test::TempDir tmp("seppia_footprint_conservation");

    const std::vector<std::byte> embed_b = make_bf16_bytes(256u * 32u);
    const std::vector<std::byte> head_b = make_bf16_bytes(256u * 24u);
    const std::vector<std::byte> dense_b = make_bf16_bytes(256u * 16u);
    const std::vector<std::byte> vision_b = make_bf16_bytes(256u * 12u);
    const std::vector<std::byte> drafter_b = make_bf16_bytes(256u * 10u);
    const std::vector<std::byte> expert_b = make_bf16_bytes(128u * 16u);
    const std::vector<std::byte> host_b = make_bf16_bytes(64u * 8u);
    const std::vector<std::byte> extra_dense_b = make_bf16_bytes(256u * 6u);

    const fs::path extra_path = tmp.child("extra_dense.safetensors");
    {
        const std::vector<safetensors::WriteTensor> extra_t = {
            {"layers.0.extra_norm.weight", weights::Storage::bf16, {6, 256}, extra_dense_b},
        };
        safetensors::write_file(extra_path, extra_t);
    }

    for (const Family& fam : families()) {
        if (!fam.caps.has_runtime) continue;
        const FamilyFixtureSpec spec = fixture_for(fam.id);
        SEPPIA_TEST_EQ(spec.id, fam.id);

        const fs::path st_dir = tmp.child(std::string(fam.name) + "_st");
        fs::create_directories(st_dir);
        test::write_text_file(st_dir / "config.json", spec.json_config);
        {
            std::vector<safetensors::WriteTensor> tensors = {
                {spec.st_embed, weights::Storage::bf16, {32, 256}, embed_b},
                {spec.st_head, weights::Storage::bf16, {24, 256}, head_b},
                {spec.st_dense, weights::Storage::bf16, {16, 256}, dense_b},
                {spec.st_vision, weights::Storage::bf16, {12, 256}, vision_b},
                {spec.st_drafter, weights::Storage::bf16, {10, 256}, drafter_b},
            };
            if (spec.has_experts) {
                tensors.push_back({spec.st_expert, weights::Storage::bf16, {16, 128}, expert_b});
            }
            if (spec.has_host_table) {
                tensors.push_back({spec.st_host_table, weights::Storage::bf16, {8, 64}, host_b});
            }
            safetensors::write_file(st_dir / "model.safetensors", tensors);
        }

        const DetectedModel det_st = detect_model(st_dir);
        SEPPIA_TEST_EQ(det_st.family, fam.id);

        FootprintProbeInput in_st{};
        in_st.model_path = st_dir;
        in_st.config = det_st.config;
        in_st.profile.precision.dense = weights::DenseFormat::bf16;
        in_st.use_pruned_unembed = false;
        in_st.extra_weights = {extra_path};

        const gpu::ModelFootprint fp_st = probe_footprint(det_st, in_st);
        SEPPIA_TEST_EQ(fp_st.supports_embed_host, spec.expect_embed_host);
        SEPPIA_TEST_EQ(fp_st.pruned_unembed_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(fp_st.embed_bytes, expected_aligned(embed_b.size()));
        SEPPIA_TEST_EQ(fp_st.lm_head_bytes, expected_aligned(head_b.size()));
        SEPPIA_TEST_EQ(fp_st.vision_bytes, expected_aligned(vision_b.size()));
        if (spec.has_host_table) {
            SEPPIA_TEST_EQ(fp_st.aux_mmap_bytes, host_b.size());
        }
        std::size_t exp_sum = 0;
        for (const gpu::LayerExpertFootprint& le : fp_st.moe_layers) {
            exp_sum += static_cast<std::size_t>(le.experts) * le.expert_slab_bytes;
        }
        if (spec.has_experts) {
            SEPPIA_TEST_CHECK(exp_sum >= expected_aligned(expert_b.size()));
        } else {
            SEPPIA_TEST_EQ(exp_sum, std::size_t{0});
        }
        const std::size_t expected_dense =
            expected_aligned(dense_b.size()) + expected_aligned(extra_dense_b.size());
        SEPPIA_TEST_EQ(fp_st.static_dense_bytes, expected_dense);

        FootprintProbeInput in_st_draft = in_st;
        in_st_draft.has_drafter = true;
        in_st_draft.profile.drafter = draft::Kind::mtp;
        const gpu::ModelFootprint fp_st_draft = probe_footprint(det_st, in_st_draft);
        SEPPIA_TEST_EQ(fp_st_draft.drafter_bytes, expected_aligned(drafter_b.size()));

        in_st.profile.precision.dense = weights::DenseFormat::fp8;
        const gpu::ModelFootprint fp_fp8 = probe_footprint(det_st, in_st);
        const std::size_t exp_fp8_dense =
            expected_aligned(dense_b.size(), weights::DenseFormat::fp8) +
            expected_aligned(extra_dense_b.size(), weights::DenseFormat::fp8);
        if (fam.id == ArchFamily::qwen4) {
            SEPPIA_TEST_CHECK(fp_fp8.static_dense_bytes >= exp_fp8_dense);
        } else if (fam.id == ArchFamily::nemochonk) {
            SEPPIA_TEST_EQ(fp_fp8.static_dense_bytes, expected_dense);
        } else {
            SEPPIA_TEST_EQ(fp_fp8.static_dense_bytes, exp_fp8_dense);
            SEPPIA_TEST_CHECK(fp_fp8.static_dense_bytes < fp_st.static_dense_bytes);
        }

        in_st.profile.precision.dense = weights::DenseFormat::nvfp4;
        const gpu::ModelFootprint fp_nvfp4 = probe_footprint(det_st, in_st);
        const std::size_t exp_nvfp4_dense =
            expected_aligned(dense_b.size(), weights::DenseFormat::nvfp4) +
            expected_aligned(extra_dense_b.size(), weights::DenseFormat::nvfp4);
        if (fam.id == ArchFamily::qwen4) {
            SEPPIA_TEST_CHECK(fp_nvfp4.static_dense_bytes >= exp_nvfp4_dense);
        } else if (fam.id == ArchFamily::nemochonk) {
            SEPPIA_TEST_EQ(fp_nvfp4.static_dense_bytes, expected_dense);
        } else {
            SEPPIA_TEST_EQ(fp_nvfp4.static_dense_bytes, exp_nvfp4_dense);
            SEPPIA_TEST_CHECK(fp_nvfp4.static_dense_bytes < fp_fp8.static_dense_bytes);
        }

        const fs::path gguf_dir = tmp.child(std::string(fam.name) + "_gguf");
        fs::create_directories(gguf_dir);
        const fs::path gguf_path = gguf_dir / "model-Q4_K_M.gguf";
        write_family_gguf(gguf_path, spec, embed_b, head_b, dense_b, expert_b, host_b);
        if (spec.auto_mmproj) {
            write_mmproj_gguf(gguf_dir / "mmproj-BF16.gguf", 256);
        }

        const DetectedModel det_g = detect_model(gguf_path);
        SEPPIA_TEST_EQ(det_g.family, fam.id);

        FootprintProbeInput in_g{};
        in_g.model_path = gguf_path;
        in_g.config = det_g.config;
        in_g.profile.precision.dense = weights::DenseFormat::bf16;
        in_g.use_pruned_unembed = false;

        const gpu::ModelFootprint fp_g = probe_footprint(det_g, in_g);
        SEPPIA_TEST_EQ(fp_g.embed_bytes, expected_aligned(embed_b.size()));
        SEPPIA_TEST_EQ(fp_g.lm_head_bytes, expected_aligned(head_b.size()));
        SEPPIA_TEST_EQ(fp_g.static_dense_bytes, expected_aligned(dense_b.size()));
        std::size_t g_exp_sum = 0;
        for (const gpu::LayerExpertFootprint& le : fp_g.moe_layers) {
            g_exp_sum += static_cast<std::size_t>(le.experts) * le.expert_slab_bytes;
        }
        if (spec.has_experts) {
            SEPPIA_TEST_CHECK(g_exp_sum >= expected_aligned(expert_b.size()));
        } else {
            SEPPIA_TEST_EQ(g_exp_sum, std::size_t{0});
        }
        if (spec.auto_mmproj) {
            SEPPIA_TEST_CHECK(fp_g.vision_bytes > 0);
        }

        FootprintProbeInput in_pruned = in_g;
        in_pruned.use_pruned_unembed = true;
        const gpu::ModelFootprint fp_pruned = probe_footprint(det_g, in_pruned);
        SEPPIA_TEST_CHECK(fp_pruned.pruned_unembed_bytes >= fp_g.pruned_unembed_bytes);
    }
}

void test_tensor_conservation_zero_silent_drops() {
    test::TempDir tmp("seppia_footprint_zero_drops");
    const fs::path st_path = tmp.child("unknown_name_tensor.safetensors");
    const std::vector<std::byte> a = make_bf16_bytes(256u * 8u);
    const std::vector<std::byte> b = make_bf16_bytes(256u * 4u);
    const std::vector<safetensors::WriteTensor> tensors = {
        {"custom.unexpected.weight", weights::Storage::bf16, {8, 256}, a},
        {"weird_unregistered_scale", weights::Storage::bf16, {4, 256}, b},
    };
    safetensors::write_file(st_path, tensors);

    FootprintProbeInput in{};
    in.model_path = st_path;
    in.config.hidden = 256;
    in.config.num_layers = 2;
    in.config.vocab_size = 1024;
    in.profile.precision.dense = weights::DenseFormat::bf16;
    in.use_pruned_unembed = false;

    const gpu::ModelFootprint fp = probe_standard_footprint(in);
    SEPPIA_TEST_EQ(fp.static_dense_bytes,
                   expected_aligned(a.size()) + expected_aligned(b.size()));
}

}  // namespace

int main() {
    return seppia::test::run("models_footprint_conservation", [] {
        test_registry_caps_ssot();
        test_all_families_safetensors_and_gguf_conservation();
        test_tensor_conservation_zero_silent_drops();
    });
}
