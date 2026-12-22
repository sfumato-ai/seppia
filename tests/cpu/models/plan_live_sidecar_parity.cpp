#include "cli/plan_core.h"
#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/pack_v3.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "pack_v3_writer.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"
#include "models/common/vision/probe.h"
#include "models/deepseek/probe.h"
#include "models/inkling2/arch.h"
#include "seppia/memory_plan.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace seppia;

constexpr uint32_t k_ggml_bf16 = 30u;

cli::PlanHardware make_hw_24g() {
    gpu::DeviceSnapshot dev{};
    dev.device_id = 0;
    dev.total_vram_bytes = std::size_t{24} << 30;
    dev.cuda_free_bytes = std::size_t{22} << 30;
    dev.is_blas_prewarmed = true;
    dev.facts.cc_major = 8;
    dev.facts.cc_minor = 9;
    dev.facts.sms = 128;
    dev.facts.vram_bytes = dev.total_vram_bytes;
    dev.facts.mem_bw_gbps = 1008;
    dev.facts.has_fp8 = true;

    gpu::HostSnapshot host{};
    host.mem.total_bytes = std::size_t{64} << 30;
    host.mem.available_bytes = std::size_t{48} << 30;
    host.mem.commit_available_bytes = std::size_t{48} << 30;
    host.pin_limit_bytes = std::size_t{32} << 30;
    return cli::PlanHardware{{dev}, host, true};
}

void write_mmproj(const fs::path& path, uint32_t projection_dim) {
    const std::vector<std::byte> buf(static_cast<std::size_t>(projection_dim) * 4u * 2u,
                                     std::byte{0x3Cu});
    test::GgufWriter w;
    w.header(1, 3);
    w.kv_str("general.architecture", "clip");
    w.kv_str("general.type", "mmproj");
    w.kv_u32("clip.vision.projection_dim", projection_dim);
    const std::array<uint64_t, 2> dims = {4u, projection_dim};
    w.add_tensor("v.proj.weight", dims, k_ggml_bf16, buf);
    w.emit_tensors(32);
    w.write_to(path);
}

void write_dflash2_dir(const fs::path& dir, int hidden, int vocab, int num_target_layers,
                       std::string_view target_arch = "") {
    fs::create_directories(dir);
    nlohmann::json j = {
        {"architectures", nlohmann::json::array({"DFlash2DraftModel"})},
        {"hidden_size", hidden},
        {"intermediate_size", hidden * 2},
        {"num_hidden_layers", 2},
        {"num_attention_heads", 4},
        {"num_key_value_heads", 2},
        {"head_dim", hidden / 4},
        {"vocab_size", vocab},
        {"num_target_layers", num_target_layers},
        {"dflash_config",
         {
             {"block_size", 8},
             {"mask_token_id", 1},
             {"selector_rank", 16},
             {"selector_top_k", 16},
             {"target_layer_ids", nlohmann::json::array({0, num_target_layers - 1})},
         }},
    };
    if (!target_arch.empty()) {
        j["dflash_config"]["target_architecture"] = std::string(target_arch);
    }
    test::write_text_file(dir / "config.json", j.dump());
    const std::vector<std::byte> blob(64, std::byte{0});
    const safetensors::WriteTensor t{"fc.weight", weights::Storage::bf16, {4, 8}, blob};
    safetensors::write_file(dir / "model.safetensors", std::span(&t, 1));
}

void test_dflash2_compatibility_and_discovery() {
    test::TempDir tmp("seppia_parity_dflash2");
    const fs::path parent = tmp.child("root");
    const fs::path model_dir = parent / "muse_model";
    fs::create_directories(model_dir);
    test::write_text_file(
        model_dir / "config.json",
        R"({"model_type":"muse_glimmer","architectures":["MuseGlimmerForCausalLM"],
            "hidden_size":256,"intermediate_size":512,"num_hidden_layers":4,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":1024})");
    const std::vector<std::byte> emb(256u * 8u * 2u, std::byte{0});
    const safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16,
                                      {8, 256}, emb};
    safetensors::write_file(model_dir / "model.safetensors", std::span(&wt, 1));

    const models::DetectedModel det = models::detect_model(model_dir);
    const models::Family* fam = models::find_family(det.family);
    SEPPIA_TEST_CHECK(fam != nullptr && fam->id == models::ArchFamily::muse_glimmer);

    write_dflash2_dir(parent / "DFlash2", 512, 1024, 4, "muse_glimmer");
    SEPPIA_TEST_CHECK(
        !dflash2::discover_checkpoint(model_dir, &det.config, fam->matches_arch).has_value());

    write_dflash2_dir(model_dir / "dflash_bad_arch", 256, 1024, 4, "qwen35");
    const dflash2::Config cfg_bad_arch = dflash2::load_config(model_dir / "dflash_bad_arch");
    SEPPIA_TEST_CHECK(!dflash2::is_compatible(cfg_bad_arch, det.config, fam->matches_arch));

    write_dflash2_dir(model_dir / "dflash_bad_vocab", 256, 32768, 4, "muse_glimmer");
    const dflash2::Config cfg_bad_vocab = dflash2::load_config(model_dir / "dflash_bad_vocab");
    SEPPIA_TEST_CHECK(!dflash2::is_compatible(cfg_bad_vocab, det.config, fam->matches_arch));

    write_dflash2_dir(model_dir / "dflash_bad_layers", 256, 1024, 12, "muse_glimmer");
    const dflash2::Config cfg_bad_layers = dflash2::load_config(model_dir / "dflash_bad_layers");
    SEPPIA_TEST_CHECK(!dflash2::is_compatible(cfg_bad_layers, det.config, fam->matches_arch));

    write_dflash2_dir(model_dir / "dflash2", 256, 1024, 4, "muse_glimmer");
    const dflash2::Config cfg_ok = dflash2::load_config(model_dir / "dflash2");
    SEPPIA_TEST_CHECK(dflash2::is_compatible(cfg_ok, det.config, fam->matches_arch));

    const auto found = dflash2::discover_checkpoint(model_dir, &det.config, fam->matches_arch);
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_EQ(*found, model_dir / "dflash2");
}

void test_mmproj_compatibility_and_discovery() {
    test::TempDir tmp("seppia_parity_mmproj");
    const fs::path dir = tmp.child("model");
    fs::create_directories(dir);

    const std::vector<std::byte> emb(256u * 4u * 2u, std::byte{0});
    test::GgufWriter w;
    w.header(1, 5);
    w.kv_str("general.architecture", "qwen35");
    w.kv_u32("qwen35.embedding_length", 256u);
    w.kv_u32("qwen35.block_count", 2u);
    w.kv_u32("qwen35.attention.head_count", 4u);
    w.kv_u32("qwen35.vocab_size", 1024u);
    const std::array<uint64_t, 2> dims = {256u, 4u};
    w.add_tensor("token_embd.weight", dims, k_ggml_bf16, emb);
    w.emit_tensors(32);
    const fs::path model_gguf = dir / "qwen35-Q4_K_M.gguf";
    w.write_to(model_gguf);

    const models::DetectedModel det = models::detect_model(model_gguf);
    const fs::path bad_bf16 = dir / "qwen35-mmproj-BF16.gguf";
    const fs::path good_f16 = dir / "qwen35-mmproj-F16.gguf";
    write_mmproj(bad_bf16, 2048u);
    write_mmproj(good_f16, 256u);

    const gguf::File gf_bad(bad_bf16);
    const gguf::File gf_good(good_f16);
    SEPPIA_TEST_EQ(models::vision::mmproj_out_hidden_size(gf_bad), 2048);
    SEPPIA_TEST_EQ(models::vision::mmproj_out_hidden_size(gf_good), 256);
    SEPPIA_TEST_CHECK(!models::vision::is_compatible_mmproj(gf_bad, det.config));
    SEPPIA_TEST_CHECK(models::vision::is_compatible_mmproj(gf_good, det.config));

    const auto picked = models::vision::find_compatible_mmproj(model_gguf, det.config);
    SEPPIA_TEST_CHECK(picked.has_value());
    SEPPIA_TEST_EQ(*picked, good_f16);
}

void test_inkling2_dspark_auto_degrade_and_sidecar_parity() {
    test::TempDir tmp("seppia_parity_inkling2");
    const fs::path dir = tmp.child("ink");
    fs::create_directories(dir);
    const std::vector<std::byte> emb(static_cast<std::size_t>(models::inkling2::k_hidden) * 4u * 2u,
                                     std::byte{0});
    test::GgufWriter w;
    w.header(1, 14);
    w.kv_str("general.architecture", "inkling2_loop");
    w.kv_u32("inkling2_loop.embedding_length", static_cast<uint32_t>(models::inkling2::k_hidden));
    w.kv_u32("inkling2_loop.block_count", static_cast<uint32_t>(models::inkling2::k_layers));
    w.kv_u32("inkling2_loop.attention.head_count",
             static_cast<uint32_t>(models::inkling2::k_q_heads));
    w.kv_u32("inkling2_loop.attention.head_count_kv",
             static_cast<uint32_t>(models::inkling2::k_kv_heads));
    w.kv_u32("inkling2_loop.attention.key_length",
             static_cast<uint32_t>(models::inkling2::k_head_dim));
    w.kv_u32("inkling2_loop.expert_feed_forward_length",
             static_cast<uint32_t>(models::inkling2::k_inter));
    w.kv_u32("inkling2_loop.expert_count", static_cast<uint32_t>(models::inkling2::k_experts));
    w.kv_u32("inkling2_loop.expert_used_count", static_cast<uint32_t>(models::inkling2::k_top_k));
    w.kv_u32("inkling2_loop.loop.start", static_cast<uint32_t>(models::inkling2::k_loop_start));
    w.kv_u32("inkling2_loop.loop.end", static_cast<uint32_t>(models::inkling2::k_loop_end));
    w.kv_u32("inkling2_loop.loop.count", static_cast<uint32_t>(models::inkling2::k_loop_passes));
    w.kv_u32("inkling2_loop.loop.gate_rank", static_cast<uint32_t>(models::inkling2::k_gate_rank));
    w.kv_u32("inkling2_loop.vocab_size", static_cast<uint32_t>(models::inkling2::k_vocab_padded));
    const std::array<uint64_t, 2> dims = {static_cast<uint64_t>(models::inkling2::k_hidden), 4u};
    w.add_tensor("token_embd.weight", dims, k_ggml_bf16, emb);
    w.emit_tensors(32);
    const fs::path model_gguf = dir / "inkling2-Q4_K_M.gguf";
    w.write_to(model_gguf);

    {
        Options opts{};
        opts.model_path = model_gguf;
        std::ostringstream out;
        std::ostringstream err;
        const int rc = cli::run_plan_options(
            opts, true, [](const Options&) { return make_hw_24g(); }, out, err);
        SEPPIA_TEST_EQ(rc, 0);
        const auto j = nlohmann::json::parse(out.str());
        SEPPIA_TEST_EQ(j.at("spec").at("kind").get<std::string>(), std::string("none"));
    }

    const fs::path dspark_path = dir / "dspark-BF16.gguf";
    {
        const std::vector<std::byte> gate(
            static_cast<std::size_t>(models::inkling2::k_hidden) * 4u * 2u, std::byte{0x3Cu});
        const std::vector<std::byte> fuse(16u * 2u, std::byte{0x3Cu});
        test::GgufWriter dw;
        dw.header(2, 1);
        dw.kv_str("general.architecture", "dspark");
        const std::array<uint64_t, 2> d_gate = {static_cast<uint64_t>(models::inkling2::k_hidden),
                                                4u};
        const std::array<uint64_t, 1> d_fuse = {16u};
        dw.add_tensor("layers.0.mlp.gate_proj.weight", d_gate, k_ggml_bf16, gate);
        dw.add_tensor("fuse_weight", d_fuse, k_ggml_bf16, fuse);
        dw.emit_tensors(32);
        dw.write_to(dspark_path);
    }

    const models::Family* fam = models::find_family(models::ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(fam != nullptr && fam->drafter_for_path != nullptr);
    SEPPIA_TEST_CHECK(fam->drafter_for_path(dspark_path) == draft::Kind::dspark);
    const auto sidecar = models::discover_sidecar_drafter(models::ArchFamily::inkling2, model_gguf);
    SEPPIA_TEST_CHECK(sidecar.has_value() && *sidecar == dspark_path);

    {
        Options opts{};
        opts.model_path = model_gguf;
        std::ostringstream out;
        std::ostringstream err;
        const int rc = cli::run_plan_options(
            opts, true, [](const Options&) { return make_hw_24g(); }, out, err);
        SEPPIA_TEST_EQ(rc, 0);
        const auto j = nlohmann::json::parse(out.str());
        SEPPIA_TEST_CHECK(j.at("spec").at("kind").get<std::string>() != std::string("none"));
    }
}

void test_nemochonk_mtp_sidecar_discovery() {
    test::TempDir tmp("seppia_parity_nemochonk_mtp");
    const fs::path dir = tmp.child("nc");
    fs::create_directories(dir);
    const std::vector<std::byte> buf(256u * 4u * 2u, std::byte{0});

    auto write_nc = [&](const fs::path& p, std::string_view tensor_name) {
        test::GgufWriter w;
        w.header(1, 5);
        w.kv_str("general.architecture", "nemochonk");
        w.kv_u32("nemochonk.embedding_length", 256u);
        w.kv_u32("nemochonk.block_count", 2u);
        w.kv_str("nemochonk.hybrid_layer_pattern", "ME");
        w.kv_u32("nemochonk.vocab_size", 1024u);
        const std::array<uint64_t, 2> dims = {256u, 4u};
        w.add_tensor(tensor_name, dims, k_ggml_bf16, buf);
        w.emit_tensors(32);
        w.write_to(p);
    };

    const fs::path model = dir / "nemochonk-Q4_K_M.gguf";
    const fs::path mtp_f16 = dir / "nemochonk-mtp-F16.gguf";
    const fs::path mtp_bf16 = dir / "nemochonk-mtp-BF16.gguf";
    write_nc(model, "token_embd.weight");
    write_nc(mtp_f16, "mtp.fc.weight");
    write_nc(mtp_bf16, "mtp.fc.weight");

    const auto found = models::discover_sidecar_drafter(models::ArchFamily::nemochonk, model);
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_EQ(*found, mtp_bf16);
}

void test_deepseek_probe_gguf_vision_ple_override_and_embed_host_ssot() {
    test::TempDir tmp("seppia_parity_deepseek");
    const fs::path dir = tmp.child("ds");
    fs::create_directories(dir);
    const std::vector<std::byte> emb(256u * 8u * 2u, std::byte{0x3Cu});
    const std::vector<std::byte> ple_orig(64u * 4u * 2u, std::byte{0x11u});
    const std::vector<std::byte> ple_override(64u * 8u * 2u, std::byte{0x22u});

    const fs::path gguf_path = dir / "deepseek41-Q4_K_M.gguf";
    {
        test::GgufWriter w;
        w.header(2, 16);
        w.kv_str("general.architecture", "deepseek41");
        w.kv_u32("deepseek41.embedding_length", 256u);
        w.kv_u32("deepseek41.block_count", 2u);
        w.kv_u32("deepseek41.attention.head_count", 4u);
        w.kv_u32("deepseek41.attention.head_count_kv", 4u);
        w.kv_u32("deepseek41.attention.kv_lora_rank", 64u);
        w.kv_u32("deepseek41.attention.q_lora_rank", 64u);
        w.kv_u32("deepseek41.expert_count", 4u);
        w.kv_u32("deepseek41.expert_used_count", 2u);
        w.kv_u32("deepseek41.vocab_size", 1024u);
        w.kv_u32("clip.vision.embedding_length", 768u);
        w.kv_u32("clip.vision.block_count", 12u);
        w.kv_u32("clip.vision.attention.head_count", 12u);
        w.kv_u32("clip.vision.feed_forward_length", 3072u);
        w.kv_u32("clip.vision.patch_size", 16u);
        w.kv_u32("clip.vision.spatial_merge_size", 2u);
        const std::array<uint64_t, 2> d_emb = {256u, 8u};
        const std::array<uint64_t, 2> d_ple = {64u, 4u};
        w.add_tensor("token_embd.weight", d_emb, k_ggml_bf16, emb);
        w.add_tensor("per_layer_token_embd.weight", d_ple, k_ggml_bf16, ple_orig);
        w.emit_tensors(32);
        w.write_to(gguf_path);
    }

    const fs::path ple_path = dir / "ple-override.gguf";
    {
        test::GgufWriter pw;
        pw.header(1, 1);
        pw.kv_str("general.architecture", "deepseek41");
        const std::array<uint64_t, 2> d_ple = {64u, 8u};
        pw.add_tensor("per_layer_token_embd.weight", d_ple, k_ggml_bf16, ple_override);
        pw.emit_tensors(32);
        pw.write_to(ple_path);
    }

    const models::DetectedModel det = models::detect_model(gguf_path);
    SEPPIA_TEST_EQ(det.family, models::ArchFamily::deepseek);
    const models::deepseek::Schedule sched =
        models::deepseek::Schedule::from_model_path(gguf_path, det.config);
    SEPPIA_TEST_EQ(sched.vision.hidden_size, 768);
    SEPPIA_TEST_EQ(sched.vision.num_layers, 12);
    SEPPIA_TEST_EQ(sched.vision.num_heads, 12);
    SEPPIA_TEST_EQ(sched.vision.intermediate_size, 3072);
    SEPPIA_TEST_EQ(sched.vision.patch_size, 16);
    SEPPIA_TEST_EQ(sched.vision.merge_size, 2);

    models::FootprintProbeInput in{};
    in.model_path = gguf_path;
    in.ple_path = ple_path;
    in.config = det.config;
    in.use_pruned_unembed = false;
    const gpu::ModelFootprint fp = models::probe_footprint(det, in);
    SEPPIA_TEST_CHECK(!fp.supports_embed_host);
    SEPPIA_TEST_EQ(fp.aux_mmap_bytes, ple_override.size());
    SEPPIA_TEST_CHECK(fp.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(fp.bytes_per_checkpoint > 0);

    gpu::ModelFootprint tight_fp = fp;
    tight_fp.embed_bytes = std::size_t{4} << 30;
    tight_fp.lm_head_bytes = std::size_t{4} << 30;
    tight_fp.static_dense_bytes = std::size_t{10} << 30;
    const auto hw = make_hw_24g();
    gpu::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
    req.vram_budget_bytes = std::size_t{16} << 30;
    const gpu::MemoryPlan plan = gpu::plan_memory(hw.devices, hw.host, tight_fp, req);
    SEPPIA_TEST_CHECK(!plan.is_embed_host);

    const fs::path pack_dir = tmp.child("ds_pack");
    fs::create_directories(pack_dir);
    const fs::path pack_file = pack_dir / "deepseek.seppia";
    {
        test::GgufWriter gw;
        gw.header(1, 12);
        gw.kv_str("general.architecture", "deepseek41");
        gw.kv_u32("deepseek41.embedding_length", 256u);
        gw.kv_u32("deepseek41.block_count", 2u);
        gw.kv_u32("deepseek41.attention.head_count", 4u);
        gw.kv_u32("deepseek41.attention.head_count_kv", 4u);
        gw.kv_u32("deepseek41.attention.kv_lora_rank", 64u);
        gw.kv_u32("deepseek41.attention.q_lora_rank", 64u);
        gw.kv_u32("deepseek41.vocab_size", 1024u);
        const std::array<uint64_t, 2> cr_arr = {2u, 1u};
        const std::array<uint64_t, 2> ks_arr = {0u, 1u};
        const std::array<uint64_t, 1> ple_arr = {1u};
        gw.kv_u64_array("deepseek41.attention.compress_ratios", cr_arr);
        gw.kv_u64_array("deepseek41.attention.kv_source_layers", ks_arr);
        gw.kv_u64_array("deepseek41.ple.layers", ple_arr);
        gw.kv_u32("clip.vision.embedding_length", 512u);
        const std::array<uint64_t, 2> d_emb = {256u, 8u};
        gw.add_tensor("token_embd.weight", d_emb, k_ggml_bf16, emb);
        gw.emit_tensors(32);

        const std::vector<test::PackSectionSpec> secs = {
            {.name = "gguf", .payload = std::move(gw.buf), .part = 0},
        };
        (void)test::write_pack_v3_fixture(pack_file, secs);
    }
    ModelConfig pack_cfg = det.config;
    pack_cfg.num_layers = 2;
    const models::deepseek::Schedule pack_sched =
        models::deepseek::Schedule::from_model_path(pack_file, pack_cfg);
    SEPPIA_TEST_EQ(pack_sched.compress_ratios.size(), std::size_t{2});
    SEPPIA_TEST_EQ(pack_sched.compress_ratios[0], 2);
    SEPPIA_TEST_EQ(pack_sched.compress_ratios[1], 1);
    SEPPIA_TEST_EQ(pack_sched.engram_layer_ids.size(), std::size_t{1});
    SEPPIA_TEST_EQ(pack_sched.engram_layer_ids[0], 1);
    SEPPIA_TEST_EQ(pack_sched.vision.hidden_size, 512);
}

}  // namespace

int main() {
    return seppia::test::run("models_plan_live_sidecar_parity", [] {
        test_dflash2_compatibility_and_discovery();
        test_mmproj_compatibility_and_discovery();
        test_inkling2_dspark_auto_degrade_and_sidecar_parity();
        test_nemochonk_mtp_sidecar_discovery();
        test_deepseek_probe_gguf_vision_ple_override_and_embed_host_ssot();
    });
}
