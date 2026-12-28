#include "weights/repack.h"
#include "weights/tile_layout.h"
#include "core/os.h"
#include "weights/io/safetensors.h"
#include "vision/image.h"
#include "seppia/weights.h"
#include "kernels/dense/dense.h"
#include "models/common/expert_tier_plan.h"
#include "models/common/registry.h"
#include "weights/layout.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/expert_layout.h"
#include "models/deepseek/names.h"
#include "models/deepseek/probe.h"
#include "models/deepseek/prompt.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "gguf_writer.h"
#include "pack_v3_writer.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace seppia;
using namespace seppia::models::deepseek;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        path = fs::temp_directory_path() / (std::string("seppia_ds_probe_") + tag);
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_file(const fs::path& p, const std::string& content) {
    std::ofstream f(p, std::ios::binary);
    SEPPIA_TEST_CHECK(f.good());
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.close();
}

void test_expert_tier_geometry() {
    gpu::LayerExpertFootprint layer{.experts = 384,
                                    .expert_slab_bytes = 6912000,
                                    .plane_strides = {4608000, 0, 0, 2304000},
                                    .fetch_slots = 48,
                                    .measure_tier = models::measure_expert_tier};
    const auto floor = layer.measure_tier(layer, 0, 0, 2097152, 4096);
    constexpr std::size_t k_table = 384 * 4 + 6 * 256;
    SEPPIA_TEST_EQ(floor.device_bytes, (106u + 53u) * 2097152u + k_table);
    SEPPIA_TEST_EQ(floor.pinned_bytes, 0u);
    SEPPIA_TEST_EQ(floor.shared_stage_bytes, 4608000u);
    const auto partial = layer.measure_tier(layer, 2, 1, 0, 4096);
    SEPPIA_TEST_EQ(partial.device_bytes, 50u * 6912000u + k_table);
    SEPPIA_TEST_EQ(partial.pinned_bytes, (1125u + 563u) * 4096u);
    SEPPIA_TEST_THROWS(layer.measure_tier(layer, 336, 0, 0, 4096), std::invalid_argument);
    SEPPIA_TEST_THROWS(layer.measure_tier(layer, 0, 385, 0, 4096), std::invalid_argument);
    SEPPIA_TEST_THROWS(layer.measure_tier(layer, 0, 1, 0, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(layer.measure_tier(layer, 0, 0, 1025, 4096), std::invalid_argument);
    --layer.plane_strides[0];
    SEPPIA_TEST_THROWS(layer.measure_tier(layer, 0, 0, 0, 4096), std::invalid_argument);
    layer.plane_strides[0] = SIZE_MAX;
    SEPPIA_TEST_THROWS(layer.measure_tier(layer, 0, 0, 0, 4096), std::overflow_error);
}

void test_expert_binding() {
    gpu::LayerExpertFootprint layer{.layer = 0, .experts = 384, .fetch_slots = 48};
    gpu::MemoryPlan plan{};
    SEPPIA_TEST_EQ(expert_binding(plan, layer, 1).primary_vram_slots, 384);
    plan.is_feasible = true;
    SEPPIA_TEST_THROWS(expert_binding(plan, layer, 1), std::runtime_error);
    auto& lp = plan.expert_layers.emplace_back();
    lp.fetch_scratch_slots = 48;
    lp.nvme_slots = 384;
    SEPPIA_TEST_EQ(expert_binding(plan, layer, 1).primary_vram_slots, 0);
    lp.primary_vram_slots = 2;
    lp.ram_slots = 106;
    lp.nvme_slots = 278;
    const auto selected = expert_binding(plan, layer, 1);
    SEPPIA_TEST_EQ(selected.primary_vram_slots, 2);
    SEPPIA_TEST_EQ(selected.ram_slots, 106);
    SEPPIA_TEST_EQ(selected.nvme_slots, 278);
    --lp.fetch_scratch_slots;
    SEPPIA_TEST_THROWS(expert_binding(plan, layer, 1), std::runtime_error);
    ++lp.fetch_scratch_slots;
    --lp.ram_slots;
    SEPPIA_TEST_THROWS(expert_binding(plan, layer, 1), std::runtime_error);
    ++lp.ram_slots;
    layer.resident_only = true;
    SEPPIA_TEST_THROWS(expert_binding(plan, layer, 1), std::runtime_error);
    lp = {.primary_vram_slots = 384};
    SEPPIA_TEST_EQ(expert_binding(plan, layer, 1).fetch_scratch_slots, 0);
    lp.peer_device_id = 1;
    SEPPIA_TEST_THROWS(expert_binding(plan, layer, 1), std::runtime_error);
    lp = {.layer = 1, .primary_vram_slots = 384};
    SEPPIA_TEST_THROWS(expert_binding(plan, layer, 1), std::runtime_error);
}

void test_checkpoint_expert_planes() {
    test::TempDir tmp("seppia_ds_tier");
    models::FootprintProbeInput in{};
    in.config = default_config();
    in.config.num_layers = 1;
    in.config.hidden = 512;
    in.config.inter_size = 256;
    in.config.experts = 64;
    in.config.top_k = 6;
    auto probe = [&](const fs::path& path) {
        in.model_path = path;
        const auto fp = family().probe_footprint(in);
        SEPPIA_TEST_EQ(fp.moe_layers.size(), 1u);
        SEPPIA_TEST_CHECK(!fp.supports_cpu_miss_compute);
        return fp.moe_layers.front();
    };
    const auto gguf = [&](bool transposed, bool mismatch) {
        test::GgufWriter w;
        w.header(3, 1);
        w.kv_str("general.architecture", "deepseek41");
        constexpr std::array<uint64_t, 3> k_up{512, 256, 64};
        constexpr std::array<uint64_t, 3> k_down{256, 512, 64};
        w.add_tensor("blk.0.ffn_gate_exps.weight", k_up, 19, std::vector<std::byte>(32768 * 50));
        w.add_tensor("blk.0.ffn_up_exps.weight", k_up, mismatch ? 16 : 19,
                     std::vector<std::byte>(32768 * (mismatch ? 66 : 50)));
        w.add_tensor("blk.0.ffn_down_exps.weight", transposed ? k_up : k_down, 16,
                     std::vector<std::byte>(32768 * 66));
        w.emit_tensors();
        return w;
    };
    const auto path = tmp.child("tier.gguf");
    const auto pack = tmp.child("tier.seppia");
    auto valid = gguf(false, false);
    valid.write_to(path);
    const std::vector<test::PackSectionSpec> sections{{"gguf", std::move(valid.buf)}};
    (void)test::write_pack_v3_fixture(pack, sections);
    for (const auto& source : {path, pack}) {
        const auto layer = probe(source);
        SEPPIA_TEST_EQ(layer.fetch_slots, 48);
        SEPPIA_TEST_EQ(layer.plane_strides[0], 1024u * 50u);
        SEPPIA_TEST_EQ(layer.plane_strides[3], 512u * 66u);
        SEPPIA_TEST_EQ(layer.expert_slab_bytes, 1024u * 50u + 512u * 66u);
        SEPPIA_TEST_CHECK(!layer.resident_only && layer.measure_tier != nullptr);
    }
    gguf(true, false).write_to(path);
    SEPPIA_TEST_THROWS(probe(path), std::runtime_error);
    gguf(false, true).write_to(path);
    SEPPIA_TEST_THROWS(probe(path), std::runtime_error);

    in.config.hidden = 128;
    in.config.inter_size = 64;
    const auto hf = tmp.child("tier.safetensors");
    const std::vector<std::byte> up(64 * 128 * 128 * 2), down(64 * 128 * 64 * 2);
    using S = weights::Storage;
    std::array<weights::safetensors::WriteTensor, 2> tensors{{
        {"model.layers.0.mlp.experts.w13.weight", S::bf16, {64, 128, 128}, up},
        {"model.layers.0.mlp.experts.w2.weight", S::bf16, {64, 128, 64}, down},
    }};
    weights::safetensors::write_file(hf, tensors);
    const auto bf16 = probe(hf);
    SEPPIA_TEST_EQ(bf16.plane_strides[0], 32768u);
    SEPPIA_TEST_EQ(bf16.plane_strides[3], 16384u);
    tensors[1].shape = {64, 64, 128};
    weights::safetensors::write_file(hf, tensors);
    SEPPIA_TEST_THROWS(probe(hf), std::runtime_error);
    weights::safetensors::write_file(hf, std::span{tensors}.first(1));
    SEPPIA_TEST_THROWS(probe(hf), std::runtime_error);
    const std::vector<std::byte> codes(64 * 128 * 64), scales(64 * 128 * 4);
    const std::array<weights::safetensors::WriteTensor, 3> mixed{{
        {"model.layers.0.mlp.experts.w13.weight", S::u8, {64, 128, 64}, codes},
        {"model.layers.0.mlp.experts.w13.weight_scale", S::u8, {64, 128, 4}, scales},
        {"model.layers.0.mlp.experts.w2.weight", S::bf16, {64, 128, 64}, down},
    }};
    weights::safetensors::write_file(hf, mixed);
    const auto repack = probe(hf);
    SEPPIA_TEST_CHECK(repack.resident_only);
    SEPPIA_TEST_EQ(repack.fetch_slots, 0);
    SEPPIA_TEST_EQ(repack.plane_strides[0], 128u * 4u * 17u);
    SEPPIA_TEST_EQ(repack.expert_slab_bytes, 128u * 4u * 17u + 16384u);
}

void test_arch_detection_and_kv_math() {
    SEPPIA_TEST_EQ(models::classify_arch("DeepseekV41ForCausalLM"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v41"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek41"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("DeepseekV3ForCausalLM"), models::ArchFamily::unknown);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v3"), models::ArchFamily::unknown);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v2"), models::ArchFamily::unknown);

    TempDir td("hf_valid");
    nlohmann::json cfg = {
        {"model_type", "deepseek_v41"},
        {"architectures", {"DeepseekV41ForCausalLM"}},
        {"hidden_size", 5120},
        {"num_hidden_layers", 40},
        {"num_attention_heads", 64},
        {"kv_lora_rank", 512},
        {"qk_rope_head_dim", 64},
        {"q_lora_rank", 1280},
        {"o_lora_rank", 1024},
        {"o_groups", 8},
        {"moe_intermediate_size", 2304},
        {"shared_expert_intermediate_size", 2304},
        {"n_routed_experts", 384},
        {"num_experts_per_tok", 6},
        {"vocab_size", 129280},
        {"hc_count", 4},
        {"hc_sinkhorn_iters", 20},
        {"routed_scaling_factor", 1.5},
        {"swiglu_limit", 10.0},
        {"num_nextn_predict_layers", 3},
    };
    write_file(td.path / "config.json", cfg.dump(2));

    const auto det = models::detect_model(td.path);
    SEPPIA_TEST_EQ(det.family, models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(det.config.hidden, 5120);
    SEPPIA_TEST_EQ(det.config.num_layers, 40);
    SEPPIA_TEST_EQ(det.config.experts, 384);
    SEPPIA_TEST_EQ(det.config.top_k, 6);
    SEPPIA_TEST_EQ(det.config.router_score, RouterScore::softplus_sqrt);
    SEPPIA_TEST_EQ(det.config.rope_kind, RopeKind::interleaved);
    SEPPIA_TEST_EQ(det.config.kv_bytes_per_token_fp8, 920);
    SEPPIA_TEST_EQ(det.config.kv_bytes_per_token_fp16, 3200);

    const std::size_t fp8_1m = kv::total_bytes(kv::Format::fp8, 1048576, det.config);
    const std::size_t fp16_1m = kv::total_bytes(kv::Format::bf16, 1048576, det.config);
    SEPPIA_TEST_EQ(fp8_1m, 1048576ULL * 920ULL);
    SEPPIA_TEST_EQ(fp16_1m, 1048576ULL * 3200ULL);

    {
        std::ofstream sf(td.path / "model.safetensors", std::ios::binary | std::ios::trunc);
        const uint64_t hlen = 2;
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write("{}", 2);
    }
    models::FootprintProbeInput fpin{};
    fpin.model_path = td.path;
    fpin.config = det.config;
    const gpu::ModelFootprint fp = models::probe_footprint(det, fpin);
    const auto& fp8_kv = fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    const auto& bf16_kv = fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)];
    SEPPIA_TEST_EQ(fp8_kv.kv_planes_extent(1, 1), std::size_t{3} * 2304u + 4608u);
    SEPPIA_TEST_EQ(fp8_kv.index_plane_extent(1, 1), std::size_t{4} * 1280u);
    SEPPIA_TEST_EQ(fp8_kv.bytes_per_page(), std::size_t{3} * 2304u + 4608u + std::size_t{4} * 1280u);
    SEPPIA_TEST_EQ(bf16_kv.kv_planes_extent(1, 1), std::size_t{3} * 8192u + 16384u);
    SEPPIA_TEST_EQ(bf16_kv.index_plane_extent(1, 1), std::size_t{4} * 4096u);
    SEPPIA_TEST_EQ(bf16_kv.bytes_per_page(),
                   std::size_t{3} * 8192u + 16384u + std::size_t{4} * 4096u);
    SEPPIA_TEST_CHECK(fp.supports_kv_grow());
    SEPPIA_TEST_CHECK(fp.supports_tier_parking);
    {
        models::FootprintProbeInput fpin_512k = fpin;
        fpin_512k.config.max_position_embeddings = 512000;
        const gpu::ModelFootprint fp_512k = models::probe_footprint(det, fpin_512k);
        const std::size_t unbounded_score_scratch =
            static_cast<std::size_t>(k_prefill_chunk_tokens) * std::size_t{512000} * sizeof(float);
        SEPPIA_TEST_CHECK(fp_512k.prefill.minimum_bytes < unbounded_score_scratch);
    }
    for (kv::Format fmt : {kv::Format::int8, kv::Format::k8v4, kv::Format::int4, kv::Format::fp4,
                           kv::Format::tq4, kv::Format::tq3, kv::Format::seal4, kv::Format::seal42,
                           kv::Format::seal3, kv::Format::seal2}) {
        SEPPIA_TEST_EQ(fp.kv_by_format[static_cast<std::size_t>(fmt)].bytes_per_page(),
                       std::size_t{0});
    }

    const Schedule sched = Schedule::from_model_path(td.path, det.config);
    SEPPIA_TEST_EQ(sched.kv_bytes_per_token(false), 920);
    SEPPIA_TEST_EQ(sched.kv_bytes_per_token(true), 3200);
    SEPPIA_TEST_CHECK(sched.is_kv_source(2));
    SEPPIA_TEST_CHECK(sched.is_kv_source(8));
    SEPPIA_TEST_CHECK(sched.is_kv_source(14));
    SEPPIA_TEST_CHECK(sched.is_kv_source(20));
    SEPPIA_TEST_CHECK(!sched.is_kv_source(0));
    SEPPIA_TEST_CHECK(sched.is_engram_layer(1));
    SEPPIA_TEST_CHECK(sched.is_engram_layer(14));
}

void test_unhappy_configs() {
    {
        TempDir td("bad_hc");
        nlohmann::json cfg = {
            {"model_type", "deepseek_v41"},
            {"num_hidden_layers", 4},
            {"hc_count", 2},
        };
        write_file(td.path / "config.json", cfg.dump());
        SEPPIA_TEST_THROWS(models::detect_model(td.path), std::exception);
    }
    {
        TempDir td("bad_ratios");
        nlohmann::json cfg = {
            {"model_type", "deepseek_v41"},
            {"num_hidden_layers", 4},
            {"hc_count", 4},
            {"compress_ratios", {0, 2}},
        };
        write_file(td.path / "config.json", cfg.dump());
        SEPPIA_TEST_THROWS(models::detect_model(td.path), std::exception);
    }
    {
        TempDir td("corrupt_json");
        write_file(td.path / "config.json", "{not_json");
        SEPPIA_TEST_THROWS(models::detect_model(td.path), std::exception);
    }
}

void test_vision_grid_spec() {
    const int n_h = 6;
    const int n_w = 8;
    const int h_px = n_h * k_vision_grid.tile_px;
    const int w_px = n_w * k_vision_grid.tile_px;
    SEPPIA_TEST_EQ(k_vision_grid.tokens(h_px, w_px), n_h * (n_w + 1) + 2);
    SEPPIA_TEST_EQ(vision::tokens(h_px, w_px, k_vision_grid), n_h * (n_w + 1) + 2);

    const auto [fit_h, fit_w] = vision::fit(2000, 1000, k_vision_grid);
    SEPPIA_TEST_CHECK(fit_h % k_vision_grid.tile_px == 0);
    SEPPIA_TEST_CHECK(fit_w % k_vision_grid.tile_px == 0);
    SEPPIA_TEST_CHECK(k_vision_grid.tokens(fit_h, fit_w) <= k_vision_grid.max_tokens);
}

void test_mxfp4_repack_oracle() {
    constexpr int rows = 2;
    constexpr int cols = 64;
    constexpr std::size_t n_blk = rows * (cols / 32);
    std::vector<uint8_t> hf_codes(n_blk * 16u);
    std::vector<uint8_t> hf_scales(n_blk);
    for (std::size_t b = 0; b < n_blk; ++b) {
        hf_scales[b] = static_cast<uint8_t>(120u + b);
        for (int i = 0; i < 16; ++i) {
            const uint8_t lo = static_cast<uint8_t>((2 * i + b) & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>((2 * i + 1 + b) & 0x0Fu);
            hf_codes[b * 16u + static_cast<std::size_t>(i)] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    std::vector<uint8_t> ggml(n_blk * 17u, 0u);
    weights::repack_mxfp4_hf_to_ggml(hf_codes, hf_scales, ggml, rows, cols);

    for (std::size_t b = 0; b < n_blk; ++b) {
        const uint8_t* blk = ggml.data() + b * 17u;
        SEPPIA_TEST_EQ(blk[0], hf_scales[b]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t expected_lo = static_cast<uint8_t>((j + b) & 0x0Fu);
            const uint8_t expected_hi = static_cast<uint8_t>((j + 16 + b) & 0x0Fu);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(blk[1 + j] & 0x0Fu), expected_lo);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(blk[1 + j] >> 4), expected_hi);
        }
    }
}

void test_tokenizer_split_and_dsml_chat() {
    nlohmann::json vocab = nlohmann::json::object();
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const uint32_t cp = direct ? static_cast<uint32_t>(b) : (256u + static_cast<uint32_t>(extra++));
        std::string s;
        if (cp < 0x80u) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        vocab[s] = b;
    }
    nlohmann::json tj = {
        {"version", "1.0"},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           {{{"type", "Split"}, {"pattern", {{"Regex", "\\p{N}{1,3}"}}}, {"behavior", "Isolated"}},
            {{"type", "Split"},
             {"pattern", {{"Regex", "[\\p{Han}\\p{Hiragana}\\p{Katakana}]+"}}},
             {"behavior", "Isolated"}},
            {{"type", "Split"},
             {"pattern", {{"Regex", "\\s+|\\w+|[^\\s\\w]+"}}},
             {"behavior", "Isolated"}},
            {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}}}}},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"vocab", vocab},
          {"merges", nlohmann::json::array()}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", nlohmann::json::array()},
    };
    const text::Tokenizer tok = text::Tokenizer::from_json(tj.dump());
    SEPPIA_TEST_EQ(tok.split_rule(), text::Tokenizer::SplitRule::cjk_numeric_v1);
    const auto ids = tok.encode("Hello 1234567!", false);
    SEPPIA_TEST_EQ(tok.decode(ids), std::string("Hello 1234567!"));

    const text::ChatDialect& d = chat_dialect();
    SEPPIA_TEST_CHECK(d.tag_tools.active());
    SEPPIA_TEST_EQ(d.tag_tools.invoke_open, "<｜DSML｜invoke name=\"");
    SEPPIA_TEST_EQ(d.tag_tools.param_string_true_attr, "\" string=\"true");
    SEPPIA_TEST_EQ(d.tag_tools.param_string_false_attr, "\" string=\"false");
    SEPPIA_TEST_EQ(d.fallback_image_placeholder_id, 129264);
}

void test_v41_schedule_gguf_aliases_quant_and_suffix_bounds() {
    const Schedule def = Schedule::default_schedule(40);
    for (int l : {2, 8, 14, 20}) {
        SEPPIA_TEST_CHECK(def.is_kv_source(l));
        SEPPIA_TEST_CHECK(def.is_index_source(l));
    }
    for (int l : {24, 28, 32, 36}) {
        SEPPIA_TEST_CHECK(!def.is_kv_source(l));
        SEPPIA_TEST_CHECK(def.is_index_source(l));
        SEPPIA_TEST_EQ(def.index_source_of(l), l);
        SEPPIA_TEST_EQ(def.kv_source_of(l), 20);
    }
    SEPPIA_TEST_EQ(def.index_source_of(25), 24);
    SEPPIA_TEST_EQ(def.index_source_of(39), 36);
    SEPPIA_TEST_EQ(k_candidate_topk_blocks, 2048);

    TempDir td_names("v41_gguf_names");
    auto write_st_names = [&](const fs::path& p, const std::vector<std::string>& names) {
        nlohmann::json hdr = nlohmann::json::object();
        std::size_t off = 0;
        for (const auto& n : names) {
            hdr[n] = {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {off, off + 4}}};
            off += 4;
        }
        const std::string hstr = hdr.dump();
        const uint64_t hlen = static_cast<uint64_t>(hstr.size());
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&hlen), 8);
        out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        const std::vector<char> zeros(off, 0);
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    };
    std::vector<std::string> gguf_names = {
        "blk.2.hc_attn_fn.weight",
        "blk.2.hc_attn_base.weight",
        "blk.2.hc_ffn_fn.weight",
        "blk.2.hc_ffn_base.weight",
        "blk.2.attn_norm.weight",
        "blk.2.ffn_norm.weight",
        "blk.2.attn_q_a.weight",
        "blk.2.attn_q_a_norm.weight",
        "blk.2.attn_q_b.weight",
        "blk.2.attn_kv.weight",
        "blk.2.attn_kv_a_norm.weight",
        "blk.2.attn_output_a.weight",
        "blk.2.attn_output_b.weight",
        "blk.2.attn_compressor_kv.weight",
        "blk.2.attn_compressor_gate.weight",
        "blk.2.attn_compressor_norm.weight",
        "blk.2.indexer.attn_q_b.weight",
        "blk.2.indexer.attn_k.weight",
        "blk.2.indexer.proj.weight",
        "blk.2.indexer.k_norm.weight",
        "blk.2.ffn_gate_inp.weight",
        "blk.2.exp_probs_b.bias",
        "blk.2.ffn_gate_exps.weight",
        "blk.2.ffn_up_exps.weight",
        "blk.2.ffn_down_exps.weight",
        "blk.24.indexer.attn_q_b.weight",
        "blk.24.indexer.proj.weight",
        "blk.1.engram_kv.weight",
        "blk.1.engram_gate.weight",
        "per_layer_token_embd.weight",
    };
    write_st_names(td_names.path / "split.safetensors", gguf_names);
    const weights::checkpoint::Bundle b_split(td_names.path / "split.safetensors");
    const LayerTensorMap l2 = resolve_layer_tensors(b_split, 2, true, true, false);
    SEPPIA_TEST_EQ(l2.hc_attn_fn.weight, "blk.2.hc_attn_fn.weight");
    SEPPIA_TEST_EQ(l2.hc_attn_bias.weight, "blk.2.hc_attn_base.weight");
    SEPPIA_TEST_EQ(l2.wkv_a.weight, "blk.2.attn_kv.weight");
    SEPPIA_TEST_EQ(l2.wo_a.weight, "blk.2.attn_output_a.weight");
    SEPPIA_TEST_EQ(l2.wo_b.weight, "blk.2.attn_output_b.weight");
    SEPPIA_TEST_EQ(l2.compress_kv.weight, "blk.2.attn_compressor_kv.weight");
    SEPPIA_TEST_EQ(l2.compress_gate.weight, "blk.2.attn_compressor_gate.weight");
    SEPPIA_TEST_EQ(l2.compress_norm.weight, "blk.2.attn_compressor_norm.weight");
    SEPPIA_TEST_EQ(l2.indexer_wq.weight, "blk.2.indexer.attn_q_b.weight");
    SEPPIA_TEST_EQ(l2.indexer_wk.weight, "blk.2.indexer.attn_k.weight");
    SEPPIA_TEST_EQ(l2.indexer_w_proj.weight, "blk.2.indexer.proj.weight");
    SEPPIA_TEST_EQ(l2.router_bias.weight, "blk.2.exp_probs_b.bias");
    SEPPIA_TEST_EQ(l2.experts_w1_packed, "blk.2.ffn_gate_exps.weight");
    SEPPIA_TEST_EQ(l2.experts_w3_packed, "blk.2.ffn_up_exps.weight");
    SEPPIA_TEST_CHECK(l2.experts_w13_packed.empty());

    const LayerTensorMap l24 = resolve_layer_tensors(b_split, 24, false, true, false);
    SEPPIA_TEST_EQ(l24.indexer_wq.weight, "blk.24.indexer.attn_q_b.weight");
    SEPPIA_TEST_EQ(l24.indexer_w_proj.weight, "blk.24.indexer.proj.weight");

    const LayerTensorMap l1 = resolve_layer_tensors(b_split, 1, false, false, true);
    SEPPIA_TEST_EQ(l1.engram_wkv.weight, "blk.1.engram_kv.weight");
    SEPPIA_TEST_EQ(l1.engram_gate.weight, "blk.1.engram_gate.weight");
    SEPPIA_TEST_EQ(l1.engram_table_shards.size(), 1u);
    SEPPIA_TEST_EQ(l1.engram_table_shards[0], "per_layer_token_embd.weight");
    SEPPIA_TEST_CHECK(l1.engram_table_is_concat);

    gguf_names.push_back("blk.2.ffn_gate_up_exps.weight");
    write_st_names(td_names.path / "fused.safetensors", gguf_names);
    const weights::checkpoint::Bundle b_fused(td_names.path / "fused.safetensors");
    const LayerTensorMap l2_fused = resolve_layer_tensors(b_fused, 2, true, true, false);
    SEPPIA_TEST_EQ(l2_fused.experts_w13_packed, "blk.2.ffn_gate_up_exps.weight");

    write_st_names(td_names.path / "nvfp4_in.safetensors",
                   {
                       "model.layers.0.self_attn.wq_a.weight",
                       "model.layers.0.self_attn.wq_a.weight_scale",
                       "model.layers.0.self_attn.wq_a.weight_scale_2",
                       "model.layers.0.self_attn.wq_a.input_scale",
                   });
    const weights::checkpoint::Bundle b_nv_in(td_names.path / "nvfp4_in.safetensors");
    const LayerTensorMap l0_nv = resolve_layer_tensors(b_nv_in, 0, false, false, false);
    SEPPIA_TEST_EQ(l0_nv.wq_a.factor, "model.layers.0.self_attn.wq_a.weight_scale_2");
    SEPPIA_TEST_EQ(l0_nv.wq_a.input_scale, "model.layers.0.self_attn.wq_a.input_scale");

    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::iq1_s), weights::QuantFormat::iq1_s);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::iq2_xxs), weights::QuantFormat::iq2_xxs);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::q6_k), weights::QuantFormat::q6_k);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::iq1_s), weights::QuantFormat::iq1_s);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::iq2_xxs),
                   weights::QuantFormat::iq2_xxs);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::iq2_xs), weights::QuantFormat::iq2_xs);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::iq3_s), weights::QuantFormat::iq3_s);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::mxfp4), weights::QuantFormat::mxfp4);
    SEPPIA_TEST_EQ(weights::storage_to_quant_format(weights::Storage::q4_k), weights::QuantFormat::q4_k);

    const auto b20 = compute_decoder_suffix_bounds(4096, 20, 40, 20, 128, 1);
    SEPPIA_TEST_EQ(b20.full_start, 0);
    SEPPIA_TEST_EQ(b20.full_rows, 4096);
    SEPPIA_TEST_EQ(b20.warm_rows, 0);

    const auto b39 = compute_decoder_suffix_bounds(4096, 39, 40, 20, 128, 1);
    SEPPIA_TEST_EQ(b39.full_start, 4095);
    SEPPIA_TEST_EQ(b39.full_rows, 1);
    SEPPIA_TEST_EQ(b39.warm_start, 3968);
    SEPPIA_TEST_EQ(b39.warm_rows, 127);

    const auto b38 = compute_decoder_suffix_bounds(4096, 38, 40, 20, 128, 1);
    SEPPIA_TEST_EQ(b38.full_start, 3968);
    SEPPIA_TEST_EQ(b38.full_rows, 128);
    SEPPIA_TEST_EQ(b38.warm_start, 3841);
    SEPPIA_TEST_EQ(b38.warm_rows, 127);

    const auto b21 = compute_decoder_suffix_bounds(4096, 21, 40, 20, 128, 1);
    SEPPIA_TEST_EQ(b21.full_rows, 1 + 18 * 127);
    SEPPIA_TEST_EQ(b21.full_start, 4096 - b21.full_rows);
    SEPPIA_TEST_EQ(b21.warm_rows, 127);

    const auto b_short = compute_decoder_suffix_bounds(100, 39, 40, 20, 128, 1);
    SEPPIA_TEST_EQ(b_short.full_start, 99);
    SEPPIA_TEST_EQ(b_short.full_rows, 1);
    SEPPIA_TEST_EQ(b_short.warm_start, 0);
    SEPPIA_TEST_EQ(b_short.warm_rows, 99);
}

void test_spilled_moe_split_fill_eligibility() {
    const ModelConfig cfg = default_config();
    const bool s8tc_m2 = weights::supports_s8tc_decode_shape(
        weights::QuantFormat::q4_k, weights::QuantFormat::q4_k, weights::GateUpLayout::split, 2,
        cfg.hidden, cfg.inter_size, cfg.experts, cfg.top_k);
    const bool s8tc_m8 = weights::supports_s8tc_decode_shape(
        weights::QuantFormat::iq4_xs, weights::QuantFormat::q2_k, weights::GateUpLayout::split, 8,
        cfg.hidden, cfg.inter_size, cfg.experts, cfg.top_k);
    const bool s8tc_q6k = weights::supports_s8tc_decode_shape(
        weights::QuantFormat::iq4_xs, weights::QuantFormat::q6_k, weights::GateUpLayout::split, 8,
        cfg.hidden, cfg.inter_size, cfg.experts, cfg.top_k);
    SEPPIA_TEST_CHECK(s8tc_m2 && s8tc_m8 && !s8tc_q6k);

    weights::Expert ex{};
    ex.w13_format = weights::QuantFormat::q4_k;
    ex.w2_format = weights::QuantFormat::q4_k;
    ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
    ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
    ex.gate_up = weights::GateUpLayout::split;
    const weights::MoeShape shape{.hidden = cfg.hidden,
                                  .inter = cfg.inter_size,
                                  .experts = cfg.experts,
                                  .top_k = cfg.top_k};
    SEPPIA_TEST_CHECK(kernels::moe::decode_chunk_limit(ex, shape) >= kernels::moe::k_max_decode_m);

    SEPPIA_TEST_CHECK(kernels::moe::can_split_moe_fill(
        2, 96, cfg.experts, 2, {.fused_s8tc = s8tc_m2, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(kernels::moe::can_split_moe_fill(
        8, 96, cfg.experts, 2, {.fused_s8tc = s8tc_m8, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(kernels::moe::can_split_moe_fill(
        6, 0, cfg.experts, 2, {.fused_s8tc = s8tc_m2, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        1, 96, cfg.experts, 2, {.fused_s8tc = s8tc_m2, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        9, 96, cfg.experts, 2, {.fused_s8tc = s8tc_m8, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, cfg.experts, cfg.experts, 2, {.fused_s8tc = s8tc_m8, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, cfg.experts, 4, {.fused_s8tc = s8tc_m8, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, cfg.experts, 2, {.fused_s8tc = s8tc_q6k, .aux_ready = true, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, cfg.experts, 2, {.fused_s8tc = s8tc_m8, .aux_ready = false, .pdl = false}));
    SEPPIA_TEST_CHECK(!kernels::moe::can_split_moe_fill(
        8, 96, cfg.experts, 2, {.fused_s8tc = s8tc_m8, .aux_ready = true, .pdl = true}));
}

void test_gguf_nvfp4_scale_slot_routing() {
    test::TempDir tmp("seppia_ds_nvfp4_scale");
    const auto path = tmp.child("ds_nvfp4.gguf");
    const std::vector<uint8_t> nv_raw(4u * 36u, 0u);
    const std::array<float, 1> s1 = {0.25f};
    const std::array<float, 2> s2 = {0.25f, 0.5f};
    test::GgufWriter w;
    w.header(6, 1);
    w.kv_str("general.architecture", "deepseek2");
    const std::array<uint64_t, 2> ne2{64u, 4u};
    const std::array<uint64_t, 3> ne3{64u, 2u, 2u};
    w.add_tensor("blk.0.attn_q_a.weight", ne2, 40u,
                 std::as_bytes(std::span<const uint8_t>(nv_raw)));
    w.add_f32_tensor("blk.0.attn_q_a.scale", {1u}, s1);
    w.add_tensor("blk.0.ffn_gate_exps.weight", ne3, 40u,
                 std::as_bytes(std::span<const uint8_t>(nv_raw)));
    w.add_f32_tensor("blk.0.ffn_gate_exps.scale", {2u}, s2);
    w.add_tensor("blk.0.ffn_up_exps.weight", ne3, 40u,
                 std::as_bytes(std::span<const uint8_t>(nv_raw)));
    w.add_f32_tensor("blk.0.ffn_up_exps.scale", {2u}, s2);
    w.emit_tensors();
    w.write_to(path);

    weights::checkpoint::Bundle bundle(path);
    const LayerTensorMap lm = resolve_layer_tensors(bundle, 0, false, false, false);
    SEPPIA_TEST_EQ(lm.wq_a.weight, std::string("blk.0.attn_q_a.weight"));
    SEPPIA_TEST_CHECK(lm.wq_a.scale.empty());
    SEPPIA_TEST_EQ(lm.wq_a.factor, std::string("blk.0.attn_q_a.scale"));
    SEPPIA_TEST_EQ(lm.experts_w1_packed, std::string("blk.0.ffn_gate_exps.weight"));
    SEPPIA_TEST_CHECK(lm.experts_w1_scale.empty());
    SEPPIA_TEST_EQ(lm.experts_w1_factor, std::string("blk.0.ffn_gate_exps.scale"));
    SEPPIA_TEST_EQ(lm.experts_w3_packed, std::string("blk.0.ffn_up_exps.weight"));
    SEPPIA_TEST_CHECK(lm.experts_w3_scale.empty());
    SEPPIA_TEST_EQ(lm.experts_w3_factor, std::string("blk.0.ffn_up_exps.scale"));
}

void test_yarn_mscale_hf_and_gguf_parity() {
    {
        TempDir td("yarn_default");
        nlohmann::json cfg = {
            {"model_type", "deepseek_v41"},
            {"rope_scaling", {{"type", "yarn"}, {"factor", 16.0}}},
        };
        write_file(td.path / "config.json", cfg.dump());
        const auto det = models::detect_model(td.path);
        SEPPIA_TEST_NEAR(det.config.yarn_mscale, 1.0f, 1e-6f);
    }
    {
        TempDir td("yarn_mscale");
        nlohmann::json cfg = {
            {"model_type", "deepseek_v41"},
            {"rope_scaling", {{"type", "yarn"}, {"factor", 16.0}, {"mscale", 1.0}}},
        };
        write_file(td.path / "config.json", cfg.dump());
        const auto det = models::detect_model(td.path);
        const float expected = 0.1f * std::log(16.0f) + 1.0f;
        SEPPIA_TEST_NEAR(det.config.yarn_mscale, expected, 1e-5f);

        test::TempDir gtmp("seppia_ds_yarn_gguf");
        const fs::path gpath = gtmp.child("yarn.gguf");
        test::GgufWriter w;
        w.header(0, 3);
        w.kv_str("general.architecture", "deepseek41");
        w.kv_f32("deepseek41.rope.scaling.factor", 16.0f);
        w.kv_f32("deepseek41.rope.scaling.yarn_log_multiplier", 0.1f);
        w.emit_tensors();
        w.write_to(gpath);
        const auto gdet = models::detect_model(gpath);
        SEPPIA_TEST_NEAR(gdet.config.yarn_mscale, det.config.yarn_mscale, 1e-5f);
    }
    {
        TempDir td("yarn_mscale_all_dim");
        nlohmann::json cfg = {
            {"model_type", "deepseek_v41"},
            {"rope_scaling",
             {{"type", "yarn"}, {"factor", 16.0}, {"mscale", 1.0}, {"mscale_all_dim", 1.0}}},
        };
        write_file(td.path / "config.json", cfg.dump());
        const auto det = models::detect_model(td.path);
        SEPPIA_TEST_NEAR(det.config.yarn_mscale, 1.0f, 1e-6f);
    }
}

void test_working_set_conservation_and_chunk_cap() {
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(0), k_prefill_chunk_tokens);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(-1), k_prefill_chunk_tokens);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(128), 128);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(k_max_prefill_chunk_tokens),
                   k_max_prefill_chunk_tokens);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(8192), k_max_prefill_chunk_tokens);
    SEPPIA_TEST_EQ(resolve_prefill_chunk_tokens(16384), k_max_prefill_chunk_tokens);

    TempDir td("ws_conservation");
    nlohmann::json cfg_json = {
        {"model_type", "deepseek_v41"},
        {"architectures", {"DeepseekV41ForCausalLM"}},
        {"hidden_size", 5120},
        {"num_hidden_layers", 40},
        {"num_attention_heads", 64},
        {"kv_lora_rank", 512},
        {"qk_rope_head_dim", 64},
        {"q_lora_rank", 1280},
        {"o_lora_rank", 1024},
        {"o_groups", 8},
        {"moe_intermediate_size", 2304},
        {"shared_expert_intermediate_size", 2304},
        {"n_routed_experts", 384},
        {"num_experts_per_tok", 6},
        {"vocab_size", 129280},
        {"hc_count", 4},
        {"max_position_embeddings", 1048576},
    };
    write_file(td.path / "config.json", cfg_json.dump(2));
    {
        std::ofstream sf(td.path / "model.safetensors", std::ios::binary | std::ios::trunc);
        const uint64_t hlen = 2;
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write("{}", 2);
    }

    const auto det = models::detect_model(td.path);
    const Schedule sched = Schedule::from_model_path(td.path, det.config);

    models::FootprintProbeInput in_1m{};
    in_1m.model_path = td.path;
    in_1m.config = det.config;
    in_1m.facts.cc_major = 8;
    in_1m.facts.cc_minor = 9;
    in_1m.facts.has_fp8 = true;
    in_1m.profile.prefill_chunk_tokens = 8192;
    const gpu::ModelFootprint fp_1m = models::probe_footprint(det, in_1m);

    SEPPIA_TEST_EQ(fp_1m.max_prefill_chunk_tokens, k_max_prefill_chunk_tokens);
    const WorkingSetEstimate ws_1m = estimate_working_set_bytes(
        det.config, sched, k_max_prefill_chunk_tokens, 1048576, true, 0);
    SEPPIA_TEST_EQ(fp_1m.prefill.minimum_bytes, ws_1m.total_vram_bytes);
    SEPPIA_TEST_CHECK(ws_1m.q8_workspace_bytes == 2u * kernels::dense::q8_workspace_bytes());
    SEPPIA_TEST_CHECK(ws_1m.engram_stage_bytes > 0);
    SEPPIA_TEST_CHECK(ws_1m.prefill_io_bytes > 0);
    SEPPIA_TEST_CHECK(fp_1m.aux_pinned_ram_bytes >= (std::size_t{64} << 20) + ws_1m.engram_stage_bytes);

    models::FootprintProbeInput in_32k = in_1m;
    in_32k.config.max_position_embeddings = 32768;
    const gpu::ModelFootprint fp_32k = models::probe_footprint(det, in_32k);
    const WorkingSetEstimate ws_32k = estimate_working_set_bytes(
        in_32k.config, sched, k_max_prefill_chunk_tokens, 32768, true, 0);
    SEPPIA_TEST_EQ(fp_32k.prefill.minimum_bytes, ws_32k.total_vram_bytes);
    SEPPIA_TEST_CHECK(ws_32k.mask_bytes < ws_1m.mask_bytes);
    SEPPIA_TEST_CHECK(fp_32k.prefill.minimum_bytes < fp_1m.prefill.minimum_bytes);

    const WorkingSetEstimate ws_offload = estimate_working_set_bytes(
        det.config, sched, k_max_prefill_chunk_tokens, 32768, true, 80u, std::size_t{2} << 20);
    SEPPIA_TEST_EQ(ws_offload.expert_vmm_slack_bytes, std::size_t{160} << 20);
    SEPPIA_TEST_EQ(ws_offload.total_vram_bytes - ws_32k.total_vram_bytes, std::size_t{160} << 20);

    const auto& fp8_1m = fp_1m.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    const auto& fp8_32k = fp_32k.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    SEPPIA_TEST_CHECK(fp8_1m.bytes_per_slot_state > fp8_32k.bytes_per_slot_state);
    SEPPIA_TEST_CHECK(fp8_1m.bytes_per_slot_state > fp8_1m.bytes_per_checkpoint);
}

}  // namespace

int main() {
    test_expert_tier_geometry();
    test_expert_binding();
    test_checkpoint_expert_planes();
    test_arch_detection_and_kv_math();
    test_unhappy_configs();
    test_vision_grid_spec();
    test_mxfp4_repack_oracle();
    test_tokenizer_split_and_dsml_chat();
    test_v41_schedule_gguf_aliases_quant_and_suffix_bounds();
    test_spilled_moe_split_fill_eligibility();
    test_gguf_nvfp4_scale_slot_routing();
    test_yarn_mscale_hf_and_gguf_parity();
    test_working_set_conservation_and_chunk_cap();
    return 0;
}
